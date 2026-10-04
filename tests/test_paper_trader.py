"""Paper-trading engine and price feed (src/execution/paper_trader.py, src/execution/price_feed.py, DOCUMENTATION.md §4v).

Offline: signals come from the real event engine, prices from a fixed in-memory series (a deliberately leaky one: it
also returns quotes after the decision time, which the engine must not use) or from synthetic yfinance-shaped bars.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.execution import paper_trader as pt
from src.execution import price_feed as pf
from src.signals import event_engine as ee

ROOT = Path(__file__).resolve().parents[1]
T0 = pd.Timestamp("2026-10-05T10:00:00Z")                       # Monday
H = pd.Timedelta(hours=1)
SIZE = pt.PAPER_SPEC.size_mwh
SLIP = pt.PAPER_SPEC.slippage_eur_per_mwh


# =====================================================================================================================
# Helpers
# =====================================================================================================================
def series(points: Sequence[tuple[pd.Timestamp | str, float]], ticker: str = "TTF=F") -> pf.PriceSeries:
    index = pd.DatetimeIndex([pd.Timestamp(t) for t, _ in points])
    if index.tz is None:
        index = index.tz_localize("UTC")
    frame = pd.DataFrame({"price": [p for _, p in points], "source": ["intraday"] * len(points)}, index=index)
    return pf.PriceSeries(ticker, frame)


class FakeFeed:
    """A price source that returns its whole series - including quotes after ``end`` (leaky on purpose)."""

    def __init__(self, points: Sequence[tuple[pd.Timestamp | str, float]] = (), *, fail: bool = False) -> None:
        self.points = list(points)
        self.fail = fail
        self.calls: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []

    def history(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pf.PriceSeries:
        self.calls.append((ticker, start, end))
        if self.fail:
            raise pf.PriceFeedError("Yahoo 429")
        if not self.points:
            raise pf.PriceFeedError("keine Kurse")
        return series(self.points, ticker)

    def latest_quote(self, ticker: str, now: pd.Timestamp | None = None) -> pf.PriceQuote:
        quote = series(self.points, ticker).asof(now if now is not None else T0)
        if quote is None or self.fail:
            raise pf.PriceFeedError("kein Kurs")
        return quote


class Clock:
    def __init__(self, now: pd.Timestamp) -> None:
        self.now = now

    def __call__(self) -> pd.Timestamp:
        return self.now


def ais_sell(at: pd.Timestamp = T0, *, sti: float = 0.02, vessel: int = 1, terminal: str = "NL_GATE") -> ee.TradeSignal:
    engine = ee.EventEngine(clock=lambda: at, kill_switch=lambda: False)
    signal = engine.process_ais_discrepancy(terminal, -2.1, 300.0, current_sti=sti, vessel_ref=vessel)
    assert signal is not None
    return signal


def remit_buy(at: pd.Timestamp = T0, *, asset_class: str = "gas_supply", zone: str | None = None,
              country: str | None = "NL", event_id: str = "gas-1") -> ee.TradeSignal:
    engine = ee.EventEngine(clock=lambda: at, kill_switch=lambda: False)
    event: dict[str, Any] = {
        "event_id": event_id, "status": "Active", "unavailability_type": "unplanned", "asset_class": asset_class,
        "capacity_mw": 900.0, "start_utc": at.isoformat(), "end_utc": (at + 10 * H).isoformat(),
        "published_at_utc": at.isoformat(), "country": country}
    if zone is not None:
        event["bidding_zone"] = zone
    signal = engine.process_remit_event(event, current_sti=0.02)
    assert signal is not None
    return signal


def engine_at(now: pd.Timestamp, feed: FakeFeed, ledger: pt.PaperLedger | None = None) -> tuple[pt.PaperTradingEngine,
                                                                                             Clock]:
    clock = Clock(now)
    return pt.PaperTradingEngine(feed=feed, ledger=ledger, clock=clock), clock


# =====================================================================================================================
# Frozen protocol
# =====================================================================================================================
def test_paper_spec_is_frozen_and_pinned() -> None:
    assert pt.PAPER_SPEC.sha256() == pt.FROZEN_PAPER_SPEC_SHA256 == \
        "d0a22d8fffeacb8139725c847f70a4f2dcd9ebbe927aeac42e8b4703ff466a47"
    assert pt.verify_spec() == []
    assert (SLIP, SIZE, pt.PAPER_SPEC.holding_window_h) == (0.05, 720.0, 72.0)
    assert pt.PAPER_SPEC.instrument_tickers == (("TTF_PROMPT", "TTF=F"),)
    assert pt.PAPER_SPEC.execute_risk_gated is False
    moved = dataclasses.replace(pt.PAPER_SPEC, slippage_eur_per_mwh=0.04)
    assert pt.verify_spec(moved) and "neue Version" in pt.verify_spec(moved)[0]


@pytest.mark.parametrize("changes", [
    {"slippage_eur_per_mwh": -0.01}, {"slippage_eur_per_mwh": math.nan}, {"size_mwh": 0.0}, {"size_mwh": math.inf},
    {"holding_window_h": 0.0}, {"max_quote_age_h": -1.0},
    {"instrument_tickers": (("TTF_PROMPT", "TTF=F"), ("TTF_PROMPT", "TTE.PA"))},
])
def test_spec_rejects_invalid_settings(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(pt.PAPER_SPEC, **changes)


# =====================================================================================================================
# Slippage (mission part 3) and PnL
# =====================================================================================================================
@pytest.mark.parametrize(("action", "side", "expected"), [
    ("BUY", "entry", 70.05),      # long entry pays the slippage
    ("SELL", "entry", 69.95),     # short entry receives less
    ("BUY", "exit", 69.95),       # closing a long sells lower
    ("SELL", "exit", 70.05),      # closing a short buys back higher
])
def test_slippage_is_always_adverse(action: str, side: pt.Side, expected: float) -> None:
    assert pt.apply_slippage(70.0, action, 0.05, side=side) == pytest.approx(expected, abs=1e-12)


def test_slippage_default_side_is_entry_and_zero_slippage_is_the_market() -> None:
    assert pt.apply_slippage(70.0, "BUY", SLIP) == 70.05
    assert pt.apply_slippage(70.0, "SELL", 0.0) == 70.0 == pt.apply_slippage(70.0, "BUY", 0.0, side="exit")


def test_slippage_is_rounded_without_float_noise() -> None:
    raw = 74.76000213623047                                     # a real Yahoo close of TTF=F (2026-10-02)
    assert pt.apply_slippage(raw, "BUY", SLIP) == round(raw + 0.05, 6) == 74.810002
    assert pt.apply_slippage(0.1 + 0.2, "SELL", 0.1) == 0.2


@pytest.mark.parametrize(("price", "action", "slippage", "side"), [
    (0.0, "BUY", 0.05, "entry"), (-70.0, "BUY", 0.05, "entry"), (math.nan, "BUY", 0.05, "entry"),
    (math.inf, "SELL", 0.05, "entry"), (True, "BUY", 0.05, "entry"), (70.0, "BUY", -0.05, "entry"),
    (70.0, "BUY", math.nan, "entry"), (70.0, "NEUTRAL", 0.05, "entry"), (70.0, "HOLD", 0.05, "entry"),
    (70.0, "BUY", 0.05, "mid"), (0.03, "SELL", 0.05, "entry"),
])
def test_slippage_refuses_invalid_input(price: Any, action: str, slippage: Any, side: Any) -> None:
    with pytest.raises(pt.PaperTradingError):
        pt.apply_slippage(price, action, slippage, side=side)


@pytest.mark.parametrize("action", ["BUY", "SELL"])
def test_round_trip_at_an_unchanged_market_costs_two_slippages(action: str) -> None:
    entry = pt.apply_slippage(70.0, action, SLIP, side="entry")
    exit_ = pt.apply_slippage(70.0, action, SLIP, side="exit")
    assert pt.position_pnl(entry, 70.0, action, SIZE) == -SLIP * SIZE == -36.0       # MTM right after the fill
    assert pt.position_pnl(entry, exit_, action, SIZE) == -2 * SLIP * SIZE == -72.0   # realised round trip


def test_position_pnl_follows_the_direction() -> None:
    assert pt.position_pnl(70.05, 71.05, "BUY", SIZE) == 720.0
    assert pt.position_pnl(69.95, 71.05, "SELL", SIZE) == -792.0
    assert pt.position_pnl(69.95, 68.95, "SELL", SIZE) == 720.0


# =====================================================================================================================
# Registration and eligibility
# =====================================================================================================================
@pytest.mark.parametrize(("make", "reason"), [
    (lambda: ais_sell(sti=-0.172), "Risk Gate"),                                       # STI deficit → gated SELL
    (lambda: remit_buy(asset_class="power_plant", zone="DE_LU", country=None), "Kein Preis-Proxy für DE_POWER_BASE"),
    (lambda: remit_buy(country="GB"), "Kein Preis-Proxy für NBP_PROMPT"),
    (lambda: ee.EventEngine(clock=lambda: T0, kill_switch=lambda: False).process_storage_regime(-0.172), "NEUTRAL"),
])
def test_ineligible_signals_are_rejected_without_a_price_request(make: Any, reason: str) -> None:
    feed = FakeFeed([(T0 + H, 70.0)])
    engine, _ = engine_at(T0 + 2 * H, feed)
    record = engine.execute_signal(make())
    assert record.status == pt.REJECTED and reason in record.reason and record.ticker is None
    assert record.entry_price is None and record.pnl_eur is None and feed.calls == []


def test_eligible_signals_buy_and_sell_ttf() -> None:
    feed = FakeFeed([(T0 + H, 70.0)])
    engine, _ = engine_at(T0 + 2 * H, feed)
    sell = engine.execute_signal(ais_sell())
    buy = engine.execute_signal(remit_buy())
    assert (sell.status, sell.direction, sell.ticker, sell.entry_price) == (pt.OPEN, -1, "TTF=F", 69.95)
    assert (buy.status, buy.direction, buy.ticker, buy.entry_price) == (pt.OPEN, 1, "TTF=F", 70.05)
    assert sell.size_mwh == buy.size_mwh == 720.0 and sell.paper_spec == pt.PAPER_SPEC.version


def test_execute_signal_is_idempotent() -> None:
    feed = FakeFeed([(T0 + H, 70.0), (T0 + 2 * H, 71.0)])
    engine, _ = engine_at(T0 + 3 * H, feed)
    signal = ais_sell()
    first = engine.execute_signal(signal)
    again = engine.execute_signal(signal)
    assert first == again and len(engine.records) == 1


# =====================================================================================================================
# Causal fill, marks, exit
# =====================================================================================================================
def test_fill_is_the_first_quote_strictly_after_t0_never_the_price_known_at_t0() -> None:
    feed = FakeFeed([(T0 - H, 69.0), (T0, 69.5), (T0 + 30 * pd.Timedelta(minutes=1), 70.0), (T0 + H, 72.0)])
    engine, _ = engine_at(T0 + 45 * pd.Timedelta(minutes=1), feed)
    record = engine.execute_signal(ais_sell())
    assert (record.t0_reference_price, record.t0_reference_time) == (69.5, ee.iso_utc(T0))   # known at T0: info only
    assert record.fill_market_price == 70.0 and record.entry_price == 69.95
    assert record.fill_time == ee.iso_utc(T0 + 30 * pd.Timedelta(minutes=1))
    assert record.marks == ((record.fill_time, 70.0),)            # the 72.0 at T0 + 1 h is after the clock
    assert record.pnl_eur == -36.0 and record.last_price == 70.0


def test_a_leaky_feed_cannot_leak_the_future_into_a_fill() -> None:
    feed = FakeFeed([(T0 - H, 69.0), (T0 + 2 * H, 80.0)])         # the feed returns a quote after the clock
    engine, clock = engine_at(T0 + H, feed)
    record = engine.execute_signal(ais_sell())
    assert record.status == pt.PENDING and record.entry_price is None and record.t0_reference_price == 69.0
    clock.now = T0 + 3 * H
    engine.update_marks()
    assert engine.records[0].status == pt.OPEN and engine.records[0].fill_market_price == 80.0


def test_weekend_signal_waits_for_monday_and_is_not_filled_at_the_friday_close() -> None:
    friday_close = pd.Timestamp("2026-10-03T04:00:00Z")           # daily close of Fri 10-02, observed Sat 00:00 NY
    saturday = pd.Timestamp("2026-10-03T12:00:00Z")
    monday_print = pd.Timestamp("2026-10-05T07:05:00Z")
    feed = FakeFeed([(friday_close, 74.76), (monday_print, 79.0)])
    engine, clock = engine_at(pd.Timestamp("2026-10-04T10:00:00Z"), feed)   # Sunday
    record = engine.execute_signal(ais_sell(saturday))
    assert record.status == pt.PENDING and record.t0_reference_price == 74.76 and record.entry_price is None
    assert engine.market_quotes[0].price == 74.76 and engine.market_quotes[0].weekend_fallback is True
    clock.now = pd.Timestamp("2026-10-05T08:00:00Z")
    engine.update_marks()
    filled = engine.records[0]
    assert filled.status == pt.OPEN and filled.fill_market_price == 79.0 and filled.entry_price == 78.95
    assert filled.pnl_eur == -36.0                                 # the weekend gap (74.76 → 79) is not booked


def test_marks_are_append_only_and_give_the_mtm() -> None:
    feed = FakeFeed([(T0 + H, 70.0), (T0 + 2 * H, 69.0), (T0 + 3 * H, 68.5)])
    engine, clock = engine_at(T0 + 2.5 * H, feed)
    engine.execute_signal(ais_sell())
    record = engine.records[0]
    assert [p for _, p in record.marks] == [70.0, 69.0] and record.pnl_eur == pt.position_pnl(69.95, 69.0, "SELL", SIZE)
    feed.points[0] = (T0 + H, 75.0)                                # Yahoo rewrites history …
    feed.points[1] = (T0 + 2 * H, 74.0)
    clock.now = T0 + 4 * H
    engine.update_marks()
    record = engine.records[0]
    assert record.fill_market_price == 70.0 and record.entry_price == 69.95       # … the fill is not revised
    assert [p for _, p in record.marks] == [70.0, 69.0, 68.5]                    # … stored marks neither
    assert record.pnl_eur == round((68.5 - 69.95) * -1 * SIZE, 2) == 1044.0 and record.last_price == 68.5


def test_exit_after_72h_at_the_first_quote_after_the_window_with_exit_slippage() -> None:
    horizon = T0 + 72 * H
    feed = FakeFeed([(T0 + H, 70.0), (T0 + 71 * H, 67.0), (horizon, 66.0), (horizon + H, 65.0), (horizon + 2 * H, 1.0)])
    engine, clock = engine_at(horizon + 30 * pd.Timedelta(minutes=1), feed)
    engine.execute_signal(ais_sell())
    waiting = engine.records[0]
    assert waiting.status == pt.OPEN and "Exit wartet" in waiting.reason        # no quote after the window yet
    assert waiting.marks[-1] == (ee.iso_utc(horizon), 66.0)                       # a quote at the horizon is a mark
    clock.now = horizon + 3 * H
    engine.update_marks()
    closed = engine.records[0]
    assert closed.status == pt.CLOSED and closed.exit_market_price == 65.0 and closed.exit_price == 65.05
    assert closed.exit_time == ee.iso_utc(horizon + H) and closed.last_price == 65.0
    assert closed.pnl_eur == round((65.05 - 69.95) * -1 * SIZE, 2) == 3528.0
    path = closed.pnl_path()
    assert path[0] == (T0 + H, -36.0) and path[-1] == (horizon + H, 3528.0)
    assert all(t <= horizon + H for t, _ in path)                                # the 1.0 print is never used
    clock.now = horizon + 10 * H
    assert engine.update_marks() == 0 and engine.records[0] == closed            # a closed record is frozen


def test_order_without_a_quote_inside_the_window_expires() -> None:
    feed = FakeFeed([(T0 - H, 70.0), (T0 + 80 * H, 71.0)])
    engine, _ = engine_at(T0 + 81 * H, feed)
    record = engine.execute_signal(ais_sell())
    assert record.status == pt.EXPIRED and "nie ausgeführt" in record.reason and record.entry_price is None


def test_price_feed_failure_keeps_the_order_pending_and_retries() -> None:
    feed = FakeFeed([(T0 + H, 70.0)], fail=True)
    engine, clock = engine_at(T0 + 2 * H, feed)
    record = engine.execute_signal(ais_sell())
    assert record.status == pt.PENDING and "TTF=F" in engine.last_errors
    feed.fail = False
    clock.now = T0 + 3 * H
    engine.update_marks()
    assert engine.records[0].status == pt.OPEN and engine.last_errors == {}


def test_one_price_request_per_ticker_and_cycle() -> None:
    feed = FakeFeed([(T0 + H, 70.0)])
    engine, _ = engine_at(T0 + 2 * H, feed)
    for vessel in range(3):
        engine._register(ais_sell(vessel=vessel, terminal="NL_GATE"), None)
    engine.update_marks()
    assert len(feed.calls) == 1 and feed.calls[0][1] == T0 - pd.Timedelta(days=1)
    assert all(r.status == pt.OPEN for r in engine.records)


# =====================================================================================================================
# Ledger and main loop
# =====================================================================================================================
def test_ledger_round_trip_is_atomic(tmp_path: Path) -> None:
    ledger = pt.PaperLedger(tmp_path / "paper_trades.json")
    feed = FakeFeed([(T0 + H, 70.0), (T0 + 2 * H, 71.0)])
    engine, _ = engine_at(T0 + 3 * H, feed, ledger)
    engine.execute_signal(ais_sell())
    engine.execute_signal(remit_buy(asset_class="power_plant", zone="FR", country=None))
    snapshot = ledger.read()
    assert snapshot.executions == tuple(engine.records) and snapshot.paper_spec == pt.PAPER_SPEC.version
    assert snapshot.updated_at == ee.iso_utc(T0 + 3 * H)
    assert snapshot.market_quotes == (("TTF=F", 71.0, ee.iso_utc(T0 + 2 * H), False),)
    payload = json.loads(ledger.path.read_text(encoding="utf-8"))
    assert payload["paper_spec_sha256"] == pt.FROZEN_PAPER_SPEC_SHA256
    assert sorted(p.name for p in tmp_path.iterdir()) == ["paper_trades.json", "paper_trades.json.lock"]
    reloaded = pt.PaperTradingEngine(feed=feed, ledger=ledger, clock=Clock(T0 + 3 * H))
    assert reloaded.records == engine.records


@pytest.mark.parametrize("content", ["{", "[]", '{"schema_version": 2, "executions": []}',
                                     '{"schema_version": 1, "executions": [{"signal_id": "x"}]}'])
def test_corrupt_ledger_is_quarantined_and_rebuilt_from_the_signal_log(tmp_path: Path, content: str,
                                                                        caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "paper_trades.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(pt.PaperLedgerError):
        pt.PaperLedger(path).read()
    log = ee.SignalLog(tmp_path / "signals_log.json")
    log.append([ais_sell()])
    engine, _ = engine_at(T0 + 2 * H, FakeFeed([(T0 + H, 70.0)]), pt.PaperLedger(path))
    assert engine.records == [] and "beschädigt" in caplog.text
    quarantined = [p for p in tmp_path.iterdir() if p.name.startswith("paper_trades.json.corrupt-")]
    assert len(quarantined) == 1 and quarantined[0].read_text(encoding="utf-8") == content
    pt.run_paper_cycle(engine, log)
    assert [r.status for r in pt.PaperLedger(path).read().executions] == [pt.OPEN]


def test_follow_loop_executes_every_logged_signal_once(tmp_path: Path) -> None:
    log = ee.SignalLog(tmp_path / "signals_log.json")
    future = ais_sell(T0 + 5 * H, vessel=9, terminal="DE_WHV1")
    log.append([ais_sell(), ais_sell(sti=-0.172, vessel=2), remit_buy(asset_class="power_plant", zone="DE_LU",
                                                                       country=None), future])
    ledger = pt.PaperLedger(tmp_path / "paper_trades.json")
    engine, clock = engine_at(T0 + 2 * H, FakeFeed([(T0 + H, 70.0), (T0 + 6 * H, 71.0)]), ledger)
    assert pt.run_paper_follow(engine, log=log, max_cycles=2, sleeper=lambda _: None) == 3
    statuses = sorted(r.status for r in ledger.read().executions)
    assert statuses == [pt.OPEN, pt.REJECTED, pt.REJECTED]                       # the future signal waits
    clock.now = T0 + 7 * H
    assert pt.run_paper_follow(engine, log=log, max_cycles=1, sleeper=lambda _: None) == 1
    by_id = {r.signal_id: r for r in ledger.read().executions}
    assert by_id[future.signal_id].status == pt.OPEN and by_id[future.signal_id].fill_market_price == 71.0
    assert by_id[future.signal_id].engine_spec == ee.SPEC.version


def test_unreadable_signal_log_does_not_stop_the_marks(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    log_path = tmp_path / "signals_log.json"
    log_path.write_text("{", encoding="utf-8")
    engine, clock = engine_at(T0 + 2 * H, FakeFeed([(T0 + H, 70.0), (T0 + 3 * H, 69.0)]))
    engine.execute_signal(ais_sell())
    clock.now = T0 + 4 * H
    assert pt.run_paper_cycle(engine, ee.SignalLog(log_path)) == 0
    assert "Signal-Log nicht lesbar" in caplog.text and engine.records[0].last_price == 69.0


def test_cli_verify_status_and_one_cycle(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    assert pt.main(["--verify-spec"]) == pt.EXIT_OK and "intakt" in capsys.readouterr().out
    past = pd.Timestamp("2026-09-29T10:00:00Z")                   # before the wall clock of any test run
    log = ee.SignalLog(tmp_path / "signals_log.json")
    log.append([ais_sell(past)])
    feed = FakeFeed([(past + H, 70.0)])                            # no quote after the window → stays OPEN
    monkeypatch.setattr(pt, "YahooPriceFeed", lambda **_: feed)
    ledger = tmp_path / "paper_trades.json"
    args = ["--signals-log", str(log.path), "--ledger", str(ledger)]
    assert pt.main(["--once", *args]) == pt.EXIT_OK
    out = capsys.readouterr().out
    assert "SELL" in out and "OPEN" in out and "69.950" in out and "-36.00" in out
    assert pt.main(["--status", "--ledger", str(ledger)]) == pt.EXIT_OK and "OPEN" in capsys.readouterr().out


# =====================================================================================================================
# Price feed
# =====================================================================================================================
def bars(index: Sequence[str], close: Sequence[float], tz: str = "America/New_York",
         opens: Sequence[float] | None = None) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(t) for t in index]).tz_localize(tz)
    return pd.DataFrame({"Open": opens or close, "High": close, "Low": close, "Close": close, "Volume": 0}, index=idx)


def test_intraday_bars_are_observable_at_bar_end_and_invalid_closes_dropped() -> None:
    frame = bars(["2026-10-01 11:25", "2026-10-01 11:50", "2026-10-01 12:00", "2026-10-01 12:05"],
                 [73.36, math.nan, 0.0, 73.0])
    quotes = pf.quotes_from_bars(frame, ticker="TTF=F", interval="5m")
    assert list(quotes.index) == [pd.Timestamp("2026-10-01T15:30Z"), pd.Timestamp("2026-10-01T16:10Z")]
    assert list(quotes["price"]) == [73.36, 73.0] and set(quotes["source"]) == {pf.SOURCE_INTRADAY}


def test_daily_close_is_observable_at_the_end_of_the_exchange_day_and_open_is_ignored() -> None:
    frame = bars(["2026-10-01", "2026-10-02"], [73.938, 74.76], opens=[74.06, 0.0])    # real Yahoo: Open 0.0
    quotes = pf.quotes_from_bars(frame, ticker="TTF=F", interval="1d")
    assert list(quotes.index) == [pd.Timestamp("2026-10-02T04:00Z"), pd.Timestamp("2026-10-03T04:00Z")]
    assert list(quotes["price"]) == [73.938, 74.76] and set(quotes["source"]) == {pf.SOURCE_DAILY}


@pytest.mark.parametrize(("frame", "interval"), [
    (pd.DataFrame({"Close": [1.0]}, index=pd.DatetimeIndex(["2026-10-01 10:00"])), "5m"),     # naive index
    (pd.DataFrame({"Price": [1.0]}, index=pd.DatetimeIndex(["2026-10-01 10:00"], tz="UTC")), "5m"),
    (pd.DataFrame({"Close": [1.0]}, index=pd.DatetimeIndex(["2026-10-01 10:00"], tz="UTC")), "3m"),
])
def test_malformed_bars_are_refused(frame: pd.DataFrame, interval: str) -> None:
    with pytest.raises(pf.PriceFeedError):
        pf.quotes_from_bars(frame, ticker="TTF=F", interval=interval)


def test_multiindex_bars_and_merge_prefers_intraday() -> None:
    frame = bars(["2026-10-01 23:55"], [74.0])
    frame.columns = pd.MultiIndex.from_tuples([(c, "TTF=F") for c in frame.columns])
    intraday = pf.quotes_from_bars(frame, ticker="TTF=F", interval="5m")
    daily = pf.quotes_from_bars(bars(["2026-10-01"], [73.9]), ticker="TTF=F", interval="1d")
    merged = pf.merge_quotes(intraday, daily)
    assert len(merged) == 1 and merged["price"].iloc[0] == 74.0 and merged["source"].iloc[0] == pf.SOURCE_INTRADAY
    assert pf.merge_quotes(pf.empty_quotes(), pf.empty_quotes()).empty


def test_series_reads_are_causal_at_the_boundaries() -> None:
    s = series([(T0, 1.0), (T0 + H, 2.0), (T0 + 2 * H, 3.0)])
    def price(quote: pf.PriceQuote | None) -> float | None:
        return None if quote is None else quote.price

    assert s.asof(T0 - H) is None and price(s.asof(T0)) == 1.0 and price(s.asof(T0 + 0.5 * H)) == 1.0  # ≤
    assert price(s.first_after(T0)) == 2.0 and s.first_after(T0 + 2 * H) is None                       # >
    assert s.first_after(T0, until=T0 + 0.5 * H) is None
    assert [q.price for q in s.between(T0, T0 + 2 * H)] == [2.0, 3.0]                                   # (a, b]
    assert len(s.until(T0 + H)) == 2 and not s.empty
    with pytest.raises(pf.PriceFeedError):
        s.asof(pd.Timestamp("2026-10-05 10:00"))                                                       # naive


class FakeYahoo:
    """yfinance-shaped bars for the TTF week of 2026-09-28 … 10-02 (Friday close 74.76)."""

    def __init__(self, *, intraday_fails: bool = False, empty: bool = False) -> None:
        self.intraday_fails = intraday_fails
        self.empty = empty
        self.requests: list[tuple[str, str]] = []

    def __call__(self, ticker: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        self.requests.append((ticker, interval))
        if self.empty:
            return pd.DataFrame()
        if interval == "1d":
            return bars(["2026-10-01", "2026-10-02"], [73.938, 74.76], opens=[74.06, 0.0])
        if self.intraday_fails:
            raise pf.PriceFeedError("Yahoo 429 Too Many Requests")
        return bars(["2026-10-02 12:35", "2026-10-05 03:05"], [74.76, 76.0])   # the Monday bar is after the clock


def test_latest_quote_on_a_weekend_is_the_friday_close() -> None:
    sunday = pd.Timestamp("2026-10-04T10:00:00Z")
    feed = pf.YahooPriceFeed(downloader=FakeYahoo(), clock=lambda: sunday)
    quote = feed.latest_quote("TTF=F")
    assert quote.price == 74.76 and quote.weekend_fallback is True and quote.source == pf.SOURCE_DAILY
    assert quote.observed_at_utc == pd.Timestamp("2026-10-03T04:00Z")
    assert feed.latest_price("TTF=F") == 74.76
    friday = pd.Timestamp("2026-10-02T18:00:00Z")
    on_friday = pf.YahooPriceFeed(downloader=FakeYahoo(), clock=lambda: friday).latest_quote("TTF=F")
    assert (on_friday.price, on_friday.source, on_friday.weekend_fallback) == (74.76, pf.SOURCE_INTRADAY, False)


def test_intraday_failure_falls_back_to_daily_closes_and_no_data_fails_closed() -> None:
    sunday = pd.Timestamp("2026-10-04T10:00:00Z")
    yahoo = FakeYahoo(intraday_fails=True)
    quote = pf.YahooPriceFeed(downloader=yahoo, clock=lambda: sunday).latest_quote("TTF=F")
    assert quote.price == 74.76 and ("TTF=F", "5m") in yahoo.requests and ("TTF=F", "1d") in yahoo.requests
    with pytest.raises(pf.PriceFeedError, match="keine Kurse"):
        pf.YahooPriceFeed(downloader=FakeYahoo(empty=True), clock=lambda: sunday).latest_quote("TTF=F")


def test_a_stale_feed_is_refused() -> None:
    later = pd.Timestamp("2026-10-09T12:00:00Z")                  # Friday close observed 6.3 days earlier
    feed = pf.YahooPriceFeed(downloader=FakeYahoo(), clock=lambda: later, max_quote_age=pd.Timedelta(days=7))
    assert feed.latest_quote("TTF=F").price == 76.0               # the Monday bar is now known
    stale = pf.YahooPriceFeed(downloader=FakeYahoo(intraday_fails=True), clock=lambda: later)
    with pytest.raises(pf.PriceFeedError, match="veraltet"):
        stale.latest_quote("TTF=F")


@pytest.mark.parametrize(("ts", "weekend"), [
    ("2026-10-02T21:59:00Z", False), ("2026-10-02T22:00:00Z", True),     # Friday 23:59 / Saturday 00:00 CEST
    ("2026-10-04T21:59:00Z", True), ("2026-10-04T22:00:00Z", False),     # Sunday 23:59 / Monday 00:00 CEST
])
def test_weekend_is_defined_in_amsterdam_time(ts: str, weekend: bool) -> None:
    assert pf.is_weekend(pd.Timestamp(ts)) is weekend


def test_feed_settings_are_validated() -> None:
    with pytest.raises(ValueError):
        pf.YahooPriceFeed(intraday_interval="4m")
    with pytest.raises(ValueError):
        pf.YahooPriceFeed(max_quote_age=pd.Timedelta(0))


# =====================================================================================================================
# Guards and wiring
# =====================================================================================================================
def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


MODULES = [ROOT / "src" / "execution" / "paper_trader.py", ROOT / "src" / "execution" / "price_feed.py",
           ROOT / "src" / "dashboard" / "components" / "paper_pnl.py"]


@pytest.mark.parametrize("path", MODULES)
def test_modules_touch_no_trial_log_no_broad_except_env_only_secrets(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert not _imports(path) & {"src.research.dsr_calculator", "src.backtest.holdout_trial"}
    identifiers = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not identifiers & {"DSR_TRIAL_LOG_PATH", "register_trial", "load_trial_log"}
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                and id(n) not in docstrings and "dsr_trial_log" in n.value]
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"{path.name}:{node.lineno}: nacktes except"
            names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
            assert not names & {"Exception", "BaseException"}, f"{path.name}:{node.lineno}: breites except"
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "getenv"]


def test_signal_engine_stays_price_blind_and_the_dashboard_never_fetches_prices() -> None:
    assert not {m for m in _imports(ROOT / "src" / "signals" / "event_engine.py") if m.startswith("src.execution")}
    dashboard = _imports(ROOT / "src" / "dashboard" / "components" / "paper_pnl.py")
    assert not dashboard & {"yfinance", "src.execution.price_feed", "src.data_fetchers.market_data"}
    top_level = {n.names[0].name for n in ast.parse((ROOT / "src" / "execution" / "price_feed.py").read_text(
        encoding="utf-8")).body if isinstance(n, ast.Import)}
    assert "yfinance" not in top_level                             # imported lazily: the module itself stays offline


def test_compose_runs_the_paper_trader_with_the_signal_profile() -> None:
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    block = compose.split("  bot-paper-trader:")[1].split("\n\n")[0]
    assert 'profiles: ["signals"]' in block and "python3 -m src.execution.paper_trader --follow" in block
