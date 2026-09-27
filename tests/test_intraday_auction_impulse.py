"""Frontier 1 - intraday post-auction impulse (src/analysis/intraday_auction_impulse.py).

Offline and synthetic only: no intraday file, no ENTSO-E file and no trial log is read, so the suite never touches
the real power ↔ equity relation (the specification is frozen before the first real run - blind analysis).
"""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis import intraday_auction_impulse as iai
from src.data import intraday_fetcher as f
from src.data.entsoe_fetcher import delivery_window_utc, publication_schedule

MODULE_PATH = Path(iai.__file__)
FROZEN_SPEC_SHA256 = "cfe622f339e882b3e6d305bfff9beacfa2c05c47161031034f3d2e2c5a4ffd99"  # registered 2026-09-27 before the first real run
FAR_FUTURE = pd.Timestamp("2030-01-01", tz="UTC")
XETRA = [f"{h:02d}:00" for h in range(9, 18)]
VIENNA = [f"{h:02d}:55" for h in range(8, 17)]


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic builders
# ---------------------------------------------------------------------------------------------------------------------
def power_prices(first_day: str, last_day: str, daily: Mapping[pd.Timestamp, float] | pd.Series | float = 50.0,
                 ) -> pd.DataFrame:
    """Hourly frame shaped like ``load_power_prices``: every hour of a delivery day carries that day's baseload."""
    start, end = delivery_window_utc(first_day, last_day)
    frame = publication_schedule(pd.date_range(start, end, freq="1h", inclusive="left", tz="UTC"))
    if isinstance(daily, (int, float)):
        frame["price_eur_mwh"] = float(daily)
    else:
        frame["price_eur_mwh"] = frame["delivery_day"].map(pd.Series(daily)).astype(float).fillna(50.0)
    return frame


def make_bars(days: Sequence[pd.Timestamp], stamps: Sequence[str], tz: str = "Europe/Berlin", *, seed: int = 0,
              noise: float = 0.0005, jumps: Mapping[pd.Timestamp, int] | None = None, jump: float = 0.0,
              level: float = 20.0) -> pd.DataFrame:
    """Harmonised 1h bars (random walk). On ``jumps[day] = ±1`` the level shifts by ±``jump`` permanently at the
    close of the first bar starting at or after 13:00 CET/CEST (its open is still pre-shift)."""
    rng = np.random.default_rng(seed)
    rows, index = [], []
    for day in days:
        shifted = False
        for stamp in stamps:
            start = pd.Timestamp(f"{pd.Timestamp(day).date()} {stamp}").tz_localize(tz)
            open_ = level
            level *= float(np.exp(noise * rng.standard_normal()))
            if jumps and day in jumps and not shifted and start.tz_convert("Europe/Berlin").strftime("%H:%M") >= "13:00":
                level *= 1.0 + jumps[day] * jump
                shifted = True
            close = level
            rows.append((open_, max(open_, close) * 1.0002, min(open_, close) * 0.9998, close, close, 1000.0))
            index.append(start)
    raw = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "Adj Close", "Volume"],
                       index=pd.DatetimeIndex(index))
    raw.attrs["currency"] = "EUR"
    return f.harmonise_hourly(raw, "SYN", now_utc=FAR_FUTURE)


def daily_from(hourly: pd.DataFrame, dividends: Mapping[str, float] | None = None,
               auction_offset: float = 0.0) -> pd.DataFrame:
    """Official daily bars consistent with ``hourly`` (open = first 1h open, close = last 1h close × (1 + offset))."""
    session = hourly["session_date"]
    daily = pd.DataFrame({"open": hourly["open"].groupby(session).first(),
                          "high": hourly["high"].groupby(session).max(), "low": hourly["low"].groupby(session).min(),
                          "close": hourly["close"].groupby(session).last() * (1 + auction_offset)})
    daily["high"] = np.maximum(daily["high"], daily["close"])
    daily["volume"], daily["dividend"], daily["split"] = 1e5, 0.0, 0.0
    for day, amount in (dividends or {}).items():
        daily.loc[pd.Timestamp(day), "dividend"] = amount
    daily.index = pd.DatetimeIndex(daily.index).as_unit("ns")
    daily.index.name = "session_date"
    return daily


def baseload_frame(sessions: pd.DatetimeIndex, values: Sequence[float]) -> pd.DataFrame:
    """Baseload frame as ``daily_baseload`` returns it (published D−1 13:00 CET/CEST)."""
    pub = (pd.DatetimeIndex(sessions) - pd.Timedelta(days=1) + pd.Timedelta(hours=13)).tz_localize("Europe/Brussels")
    return pd.DataFrame({"baseload": list(values), "published_by_utc": pub.tz_convert("UTC")},
                        index=pd.DatetimeIndex(sessions))


SMALL_SPEC = iai.ImpulseSpec(tickers=("RWE.DE", "VER.VI"),
                             subperiods=(("a", "2025-01-01", "2025-03-15"), ("b", "2025-03-16", "2025-12-31")))


def synthetic_study(jump: float, seed: int = 1) -> tuple[iai.ImpulseInputs, pd.DatetimeIndex]:
    """Two tickers (full-hour and hh:55 venue), benchmark and two zones; Wednesday deliveries spike (80 vs. 50),
    Thursday deliveries drop (25); on event days the equity level jumps by ``sign × jump`` right after 13:00."""
    days = pd.DatetimeIndex(pd.bdate_range("2025-01-06", "2025-05-30")).as_unit("ns")
    values = {d: (80.0 if d.dayofweek == 2 else 25.0 if d.dayofweek == 3 else 50.0)
              for d in pd.date_range("2024-12-01", "2025-06-05")}
    power = {zone: power_prices("2024-12-01", "2025-06-05", values) for zone in ("DE_LU", "AT")}
    jumps = {d: (1 if d.dayofweek == 1 else -1) for d in days if d.dayofweek in (1, 2)}
    hourly = {"RWE.DE": make_bars(days, XETRA, seed=seed, jumps=jumps, jump=jump),
              "VER.VI": make_bars(days, VIENNA, "Europe/Amsterdam", seed=seed + 1, jumps=jumps, jump=jump),
              f.BENCHMARK_TICKER: make_bars(days, XETRA, seed=seed + 2, level=5000.0)}
    daily = {t: daily_from(h) for t, h in hourly.items()}
    return iai.ImpulseInputs(hourly=hourly, daily=daily, power=power, meta={"synthetic": True}), days


# ---------------------------------------------------------------------------------------------------------------------
# Registry, specification, isolation
# ---------------------------------------------------------------------------------------------------------------------
def test_specification_is_frozen() -> None:
    assert iai.SPEC.sha256() == FROZEN_SPEC_SHA256, "Spezifikation geändert: neue Registrierung nötig"
    assert iai.SPEC.event_threshold == 0.20 and iai.SPEC.ma_window == 10 and iai.SPEC.publication_local == "13:00"
    assert iai.SPEC.commission_bps() == pytest.approx(10.0)          # 2 × 2.50 EUR at 5 000 EUR
    assert iai.SPEC.commission_bps(2_500.0) == pytest.approx(20.0)


def test_universe_is_the_eight_generators_with_registered_zones() -> None:
    table = iai.ticker_table()
    assert table["zone"].to_dict() == {"RWE.DE": "DE_LU", "IBE.MC": "ES", "ENGI.PA": "FR", "ENEL.MI": "IT_NORD",
                                       "EDP.LS": "PT", "FORTUM.HE": "FI", "ELE.MC": "ES", "VER.VI": "AT"}
    with pytest.raises(iai.ImpulseDataError, match="kein Erzeuger"):
        iai.ticker_table(("RED.MC",))


def test_spec_rejects_inconsistent_settings() -> None:
    with pytest.raises(ValueError):
        iai.ImpulseSpec(placebo_end_local="13:30")
    with pytest.raises(ValueError):
        iai.ImpulseSpec(spread_bps_primary=50.0)
    with pytest.raises(ValueError):
        iai.ImpulseSpec(tickers=("RWE.DE", "^STOXX50E"))


def test_module_never_touches_the_trial_log() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not names & {"register_trial", "DSR_TRIAL_LOG_PATH", "TRIAL_LOG_PATH", "load_trial_log"}


# ---------------------------------------------------------------------------------------------------------------------
# Power signal
# ---------------------------------------------------------------------------------------------------------------------
def test_signal_days_need_a_next_calendar_day_session_and_use_ten_prior_sessions() -> None:
    sessions = pd.DatetimeIndex(pd.bdate_range("2025-02-03", "2025-03-14"))
    sessions = sessions[sessions != pd.Timestamp("2025-03-06")]            # holiday on a Thursday
    values = np.arange(len(sessions), dtype=float) + 40.0
    signal = iai.build_signal(baseload_frame(sessions, values), sessions)
    assert not (signal.index.dayofweek == 4).any()                          # Fridays: target is Saturday
    assert pd.Timestamp("2025-03-05") not in signal.index                   # the day before the holiday
    day = pd.Timestamp("2025-03-04")                                        # T; T+1 = Wednesday 03-05
    pos = sessions.get_loc(pd.Timestamp("2025-03-05"))
    expected_ma = values[pos - 10:pos].mean()                               # T, T−1, …, T−9 (sessions)
    assert signal.loc[day, "ma"] == pytest.approx(expected_ma)
    assert signal.loc[day, "x"] == pytest.approx(values[pos] / expected_ma - 1.0)
    assert (signal["ma_inputs_published_max_utc"] < signal["published_by_utc"]).all()


def test_signal_is_invariant_to_later_prices() -> None:
    sessions = pd.DatetimeIndex(pd.bdate_range("2025-01-06", "2025-04-30"))
    rng = np.random.default_rng(3)
    values = 50 + 20 * rng.standard_normal(len(sessions)).clip(-2, 2)
    base = iai.build_signal(baseload_frame(sessions, values), sessions)
    cut = pd.Timestamp("2025-03-12")
    tampered = values.copy()
    tampered[sessions > cut] *= 3.0
    alt = iai.build_signal(baseload_frame(sessions, tampered), sessions)
    early = base.index[base["target_day"] <= cut]
    pd.testing.assert_series_equal(base.loc[early, "x"], alt.loc[early, "x"])
    assert not np.allclose(base.loc[base["target_day"] > cut, "x"], alt.loc[alt["target_day"] > cut, "x"])


def test_events_are_classified_symmetrically_and_floor_blanks_the_signal() -> None:
    x = pd.Series([0.25, 0.20, -0.20, -0.21, 0.0])
    assert iai.classify(x, 0.20).tolist() == [1, 0, 0, -1, 0]
    sessions = pd.DatetimeIndex(pd.bdate_range("2025-01-06", "2025-02-28"))
    signal = iai.build_signal(baseload_frame(sessions, [2.0] * len(sessions)), sessions)
    assert signal.empty                                                     # MA below 5 EUR/MWh


def test_late_publication_is_rejected() -> None:
    sessions = pd.DatetimeIndex(pd.bdate_range("2025-01-06", "2025-02-28"))
    frame = baseload_frame(sessions, [50.0] * len(sessions))
    frame.loc[pd.Timestamp("2025-02-19"), "published_by_utc"] += pd.Timedelta(minutes=30)   # 13:30 on T
    with pytest.raises(iai.ImpulseDataError, match="veröffentlicht"):
        iai.build_signal(frame, sessions)


# ---------------------------------------------------------------------------------------------------------------------
# Price points, benchmark, returns
# ---------------------------------------------------------------------------------------------------------------------
def test_entry_is_the_first_bar_at_or_after_the_publication() -> None:
    days = pd.DatetimeIndex(pd.bdate_range("2025-03-03", "2025-03-05"))
    xetra = make_bars(days, XETRA)
    vienna = make_bars(days, VIENNA, "Europe/Amsterdam")
    p_x = iai.session_points(xetra, daily_from(xetra))
    p_v = iai.session_points(vienna, daily_from(vienna))
    day = pd.Timestamp("2025-03-04")
    bar13 = xetra[(xetra["session_date"] == day) & (xetra.index.strftime("%H:%M") == "13:00")].iloc[0]
    assert p_x.loc[day, "e1_time"].strftime("%H:%M") == "13:00" and p_x.loc[day, "e1_price"] == bar13["open"]
    assert p_x.loc[day, "e2_time"].strftime("%H:%M") == "14:00" and p_x.loc[day, "e2_price"] == bar13["close"]
    assert p_v.loc[day, "e1_time"].strftime("%H:%M") == "13:55"            # never the 12:55 open
    assert p_x.loc[day, "pre_time"].strftime("%H:%M") == "12:00"
    assert p_v.loc[day, "pre_time"].strftime("%H:%M") == "11:55"
    assert np.isnan(p_v.loc[day, "ck_14:00"]) and p_v.loc[day, "ck_15:00_time"].strftime("%H:%M") == "14:55"
    assert p_x.loc[day, "ck_16:00_time"].strftime("%H:%M") == "16:00"
    assert p_x["regular"].all() and p_v["regular"].all()
    assert p_x.loc[day, "next_session"] == pd.Timestamp("2025-03-05")


def test_missing_entry_window_and_early_close_leave_no_trade_price() -> None:
    days = pd.DatetimeIndex([pd.Timestamp("2025-03-03"), pd.Timestamp("2025-12-24")])
    bars = make_bars(days, XETRA)
    keep = ~((bars["session_date"] == days[0]) & bars.index.strftime("%H:%M").isin(["13:00", "14:00"]))
    keep &= ~((bars["session_date"] == days[1]) & (bars.index.strftime("%H:%M") > "13:00"))
    bars = bars[keep]
    points = iai.session_points(bars, daily_from(bars))
    assert pd.isna(points.loc[days[0], "e1_time"])                           # next bar starts 15:00 > 14:00
    assert not points.loc[days[1], "regular"]                                # early close (last bar 13:00)


def test_exit_b_is_total_return_adjusted_for_a_dividend_on_t_plus_1() -> None:
    days = pd.DatetimeIndex(pd.bdate_range("2025-05-05", "2025-05-07"))
    bars = make_bars(days, VIENNA, "Europe/Amsterdam")
    daily = daily_from(bars, dividends={"2025-05-06": 2.8})
    points = iai.session_points(bars, daily)
    day = pd.Timestamp("2025-05-05")
    assert points.loc[day, "next_open_adj"] == pytest.approx(daily.loc["2025-05-06", "open"] + 2.8)
    assert points.loc[pd.Timestamp("2025-05-06"), "next_open_adj"] == pytest.approx(daily.loc["2025-05-07", "open"])


def test_benchmark_is_priced_at_the_first_index_bar_at_or_after_the_ticker_time() -> None:
    days = pd.DatetimeIndex(pd.bdate_range("2025-03-03", "2025-03-04"))
    vienna = make_bars(days, VIENNA, "Europe/Amsterdam")
    index = make_bars(days, XETRA, seed=9, level=5000.0)
    points = iai.session_points(vienna, daily_from(vienna))
    bench = iai.benchmark_prices(index, daily_from(index), points)
    day = pd.Timestamp("2025-03-03")
    bar14 = index[(index["session_date"] == day) & (index.index.strftime("%H:%M") == "14:00")].iloc[0]
    assert bench.loc[day, "e1_price"] == bar14["open"]                      # VER entry 13:55 → index 14:00 open
    assert bench.loc[day, "close_official"] == daily_from(index).loc[day, "close"]


def test_timing_violation_is_caught() -> None:
    inputs, _ = synthetic_study(jump=0.0)
    trades = iai.build_trades(inputs, SMALL_SPEC)
    bad = trades.copy()
    first = bad.index[0]
    bad.loc[first, "e1_time"] = pd.Timestamp(f"{first.date()} 12:00", tz="Europe/Berlin")
    with pytest.raises(iai.ImpulseDataError, match="Look-Ahead"):
        iai.validate_trade_timing(bad.iloc[:1], SMALL_SPEC)


# ---------------------------------------------------------------------------------------------------------------------
# Costs, spread, market model
# ---------------------------------------------------------------------------------------------------------------------
def test_costs_commission_and_overnight_ftt() -> None:
    frame = pd.DataFrame({
        "ticker": ["ENGI.PA", "ENGI.PA", "RWE.DE"], "sign": [1, -1, 1],
        "target_day": pd.to_datetime(["2025-03-28", "2025-03-28", "2025-03-28"]),
        "ftt_long_bps": [30.0, 30.0, 0.0], "ftt_short_bps": [40.0, 40.0, 0.0], "edge_bps": [12.0, 12.0, np.nan],
        **{f"r_{w}": [0.01, -0.01, 0.0] for w in iai.WINDOWS}, **{f"x_{w}": [0.0] * 3 for w in iai.WINDOWS},
    }, index=pd.to_datetime(["2025-03-27"] * 3))
    out = iai.add_trade_metrics(frame)
    assert out["s_E1_A_bps"].tolist() == pytest.approx([100.0, 100.0, 0.0])        # short profits from a fall
    assert out["net_E1→A_primary"].tolist() == pytest.approx([55.0, 55.0, -45.0])  # 35 bps + 10 bps, no FTT
    assert out["net_E1→B_primary"].tolist() == pytest.approx([25.0, 15.0, -45.0])  # long buys T, short covers T+1
    assert out["net_E1→A_edge"].iloc[0] == pytest.approx(100.0 - 12.0 - 10.0)
    assert np.isnan(out["net_E1→A_edge"].iloc[2])


def test_overnight_ftt_follows_the_cost_model_dates() -> None:
    inputs, _ = synthetic_study(jump=0.0)
    trades = iai.build_trades(inputs, SMALL_SPEC)
    assert (trades["ftt_long_bps"] == 0).all() and (trades["ftt_short_bps"] == 0).all()   # DE/AT: no FTT
    from src.analysis.cost_model import DEFAULT_TAX_MODEL
    assert 1e4 * DEFAULT_TAX_MODEL.purchase_rate("ENGI.PA", pd.Timestamp("2025-03-27")) == pytest.approx(30.0)
    assert 1e4 * DEFAULT_TAX_MODEL.purchase_rate("ENGI.PA", pd.Timestamp("2025-03-28")) == pytest.approx(40.0)


def test_edge_estimate_is_causal() -> None:
    days = pd.DatetimeIndex(pd.bdate_range("2025-01-06", "2025-03-28"))
    bars = make_bars(days, XETRA, noise=0.002)
    spread = iai.edge_spread_bps(bars, days)
    assert spread.iloc[: iai.SPEC.edge_min_sessions].isna().all() and spread.iloc[-1] >= 0
    cut = pd.Timestamp("2025-03-10")
    tampered = bars.copy()
    later = tampered["session_date"] >= cut
    tampered.loc[later, ["open", "high", "low", "close"]] *= np.exp(
        np.random.default_rng(5).normal(0, 0.02, (int(later.sum()), 1)))
    tampered["high"] = tampered[["open", "high", "close"]].max(axis=1)
    tampered["low"] = tampered[["open", "low", "close"]].min(axis=1)
    alt = iai.edge_spread_bps(tampered, days)
    assert spread[spread.index <= cut].equals(alt[alt.index <= cut])
    assert not spread[spread.index > cut + pd.Timedelta(days=3)].equals(alt[alt.index > cut + pd.Timedelta(days=3)])


def test_rolling_beta_recovers_the_slope_and_is_lagged() -> None:
    rng = np.random.default_rng(2)
    rm = pd.Series(rng.normal(0, 0.01, 300))
    r = 0.7 * rm + pd.Series(rng.normal(0, 0.002, 300))
    beta = iai.rolling_beta(r, rm)
    assert beta.iloc[: iai.SPEC.beta_min_obs].isna().all()
    assert beta.iloc[-1] == pytest.approx(0.7, abs=0.05)
    shocked = r.copy()
    shocked.iloc[200] = 5.0
    assert iai.rolling_beta(shocked, rm).iloc[200] == beta.iloc[200]        # day 200 not in its own window
    assert iai.rolling_beta(3 * rm, rm).max() == 2.0                        # clipped


# ---------------------------------------------------------------------------------------------------------------------
# Statistics and selection
# ---------------------------------------------------------------------------------------------------------------------
def test_inference_clusters_by_date() -> None:
    idx = pd.to_datetime(["2025-01-06", "2025-01-06", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09"])
    values = pd.Series([10.0, 10.0, 10.0, -5.0, 1.0, 2.0], index=idx)
    res = iai.clustered_mean_test(values)
    assert res["n_obs"] == 6 and res["n_dates"] == 4
    assert res["mean_date"] == pytest.approx((10 - 5 + 1 + 2) / 4)
    assert res["mean_trade"] == pytest.approx(28 / 6)
    assert res["hit_rate"] == pytest.approx(5 / 6)


def test_cap_selection_keeps_the_largest_signals() -> None:
    day = pd.Timestamp("2025-01-07")
    trades = pd.DataFrame({"ticker": ["RWE.DE", "IBE.MC", "ENGI.PA", "VER.VI", "ELE.MC"],
                           "x": [0.25, -0.60, 0.40, 0.25, 0.0], "sign": [1, -1, 1, 1, 0],
                           "signal_day": [day] * 5}, index=[day] * 5)
    kept = iai.cap_selection(trades, 3)
    assert kept["ticker"].tolist() == ["IBE.MC", "ENGI.PA", "RWE.DE"]       # tie 0.25: registry order RWE before VER


# ---------------------------------------------------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------------------------------------------------
def test_injected_post_auction_jump_is_recovered_and_passes() -> None:
    inputs, _ = synthetic_study(jump=0.01)
    result = iai.run_analysis(inputs, SMALL_SPEC)
    trades = result["trades"]
    events = trades[trades["sign"] != 0]
    assert set(events.index.dayofweek) == {1, 2}                             # Tuesday spikes, Wednesday drops
    assert (events.loc[events.index.dayofweek == 1, "sign"] == 1).all()
    path = {(r["measure"], r["sign"]): r for r in result["path_raw"].to_dict(orient="records")}
    assert path[("E1_A", "both")]["mean_trade"] == pytest.approx(100.0, abs=15.0)
    assert path[("E1_B", "both")]["mean_trade"] == pytest.approx(100.0, abs=20.0)
    assert abs(path[("placebo", "both")]["mean_trade"]) < 15.0
    assert abs(path[("pubhour", "both")]["mean_trade"]) < 15.0              # jump happens after the 13:00 open
    assert result["verdicts"]["E1→A"]["passed"]
    ver = trades[trades["ticker"] == "VER.VI"]
    assert ver["ck_14:00"].isna().all()                                      # no VER bar closes 13:55 < t ≤ 14:00
    assert (pd.DatetimeIndex(ver["e1_time"]).strftime("%H:%M") == "13:55").all()


def test_no_effect_fails_the_verdict() -> None:
    inputs, _ = synthetic_study(jump=0.0, seed=4)
    result = iai.run_analysis(inputs, SMALL_SPEC)
    assert not result["verdicts"]["E1→A"]["passed"]
    assert not result["verdicts"]["E1→A"]["conditions"]["net_positive_primary_cost"]


def test_small_effect_below_costs_fails() -> None:
    inputs, _ = synthetic_study(jump=0.002, seed=6)                         # +20 bps < 45 bps round trip
    verdict = iai.run_analysis(inputs, SMALL_SPEC)["verdicts"]["E1→A"]
    assert verdict["gross"]["mean_trade"] > 0 and not verdict["passed"]


def test_report_and_json_round_trip_keep_the_manual_block(tmp_path: Path) -> None:
    inputs, _ = synthetic_study(jump=0.01)
    result = iai.run_analysis(inputs, SMALL_SPEC)
    md = tmp_path / "r.md"
    md.write_text(f"x\n{iai.MANUAL_BEGIN}\n## 0. Befund\nvon Hand\n{iai.MANUAL_END}\ny\n", encoding="utf-8")
    summary = iai.write_outputs(result, tmp_path / "s.json", md, commit="abc123")
    loaded = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert loaded["spec_sha256"] == SMALL_SPEC.sha256() and loaded["code_commit"] == "abc123"
    assert loaded["verdicts"]["E1→A"]["passed"] is True
    assert "no DSR trial" in loaded["status"] and summary["n_tests"]["total"] > 0
    text = md.read_text(encoding="utf-8")
    assert "von Hand" in text and text.count(iai.MANUAL_BEGIN) == 1
    assert "## 4. Intraday-Pfad" in text and "13:55" in text


def test_plumbing_inputs_carry_no_real_prices_or_dividends() -> None:
    inputs, _ = synthetic_study(jump=0.05)
    inputs.daily["VER.VI"].loc[inputs.daily["VER.VI"].index[5], "dividend"] = 3.0
    synth = iai.synthetic_inputs(inputs, seed=1)
    for ticker in inputs.hourly:
        assert not np.allclose(synth.hourly[ticker]["close"].to_numpy(), inputs.hourly[ticker]["close"].to_numpy())
        assert (synth.daily[ticker]["dividend"] == 0).all()
        pd.testing.assert_index_equal(synth.hourly[ticker].index, inputs.hourly[ticker].index)
    assert synth.power is inputs.power
