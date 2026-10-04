"""ENTSOG LNG send-out client (src/data/entsog_client.py) and the AIS discrepancy scan of the event engine (§4u).

Offline: every ENTSOG answer is mocked through the injectable transport - synthetic rows in the API's exact shape and
the real answers of 2026-10-02 pinned in ``tests/fixtures/entsog``. AIS records are synthetic. No price, no return, no
network, no trial-log contact.

The first two tests are the acceptance tests of mission v2.1 (relative baseline delta, event-engine-v2.1-2026-10-02):
a faked AIS draught drop at the Gate terminal at its real base-load level (24 520 MWh/h) with a flat ENTSOG baseline
→ SELL TTF_PROMPT "Physical LNG unloading detected (-2.1m draft) with stagnant ENTSOG nominations (+0 MWh/h vs 24h
base)"; the same drop with the nomination of the next 6 h +3 000 MWh/h above the 24 h baseline → no signal (the market
anticipated the discharge). Since v2.3 (event-engine-v2.3-2026-10-04) the scan anchors the baseline at the berth
arrival of the visit - [⌊A⌋ − 24 h, ⌊A⌋) instead of [⌊τ⌋ − 24 h, ⌊τ⌋) - and the headline reads "… vs 24h anchored
baseline at arrival)"; the decision rule is unchanged. The data-bleed regression itself is
``tests/test_event_engine.py::test_v23_anchored_baseline_prevents_overlap``.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from src.data import ais_ship_tracker as ais
from src.data import entsog_client as ec
from src.data import lng_terminal_registry as reg
from src.data.lng_terminal_registry import VESSEL_CLASSES, lng_m3_to_gwh
from src.features import lng_supply_metrics as lsm
from src.signals import event_engine as ee

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "src" / "data" / "entsog_client.py"
FIXTURES = Path(__file__).parent / "fixtures" / "entsog"
H = pd.Timedelta(hours=1)
NOW = pd.Timestamp("2026-10-02T08:55:00Z")                 # 10:55 CEST, gas day 2026-10-02
GAS_DAY_START = pd.Timestamp("2026-10-02T04:00:00Z")       # 06:00 CEST
PUBLISHED = "2026-10-01T20:19:49+02:00"                    # GTS renomination stamp of the real answer
MODERN = {cls.name: cls for cls in VESSEL_CLASSES}["modern"]
MMSI = 538009876
GATE = "nl-tso-0001lng-00027entry"


# =====================================================================================================================
# ENTSOG answer builders (exact field names of /api/v1/operationalData)
# =====================================================================================================================
def _leg(point_direction: str) -> ec.EntsogLeg:
    for terminal in ec.SPEC.terminals:
        for leg in terminal.legs:
            if leg.point_direction == point_direction:
                return leg
    raise KeyError(point_direction)


def row(start_utc: pd.Timestamp, kwh_h: float | str | None, *, point_direction: str = GATE,
        indicator: str = "Renomination", published: str = PUBLISHED, unit: str = "kWh/h", **overrides: Any) -> dict[str, Any]:
    """One hourly row; periods are written in CEST like the API does."""
    leg = _leg(point_direction)
    start = start_utc.tz_convert("Europe/Brussels")
    out: dict[str, Any] = {
        "id": f"x{indicator}{start_utc}", "dataSet": 1, "indicator": indicator, "periodType": "hour",
        "periodFrom": start.isoformat(), "periodTo": (start + H).isoformat(), "operatorKey": leg.operator_key,
        "operatorLabel": leg.operator_label, "pointKey": leg.point_key, "pointLabel": leg.point_label,
        "tsoItemIdentifier": leg.tso_item_identifier, "directionKey": leg.direction, "unit": unit, "value": kwh_h,
        "lastUpdateDateTime": published, "isNA": None, "flowStatus": "", "isArchived": False}
    out.update(overrides)
    return out


def gas_day_rows(kwh_h: float, *, point_direction: str = GATE, indicator: str = "Renomination",
                 published: str = PUBLISHED, start: pd.Timestamp = GAS_DAY_START, hours: int = 24) -> list[dict[str, Any]]:
    return [row(start + k * H, kwh_h, point_direction=point_direction, indicator=indicator, published=published)
            for k in range(hours)]


BASE_START = GAS_DAY_START - 72 * H                        # gas day 2026-09-29: covers every anchored baseline below
HOUR0 = NOW.floor("h")                                     # 08:00Z: first horizon period, end of the trailing window
GATE_LEVEL = 24_520_000.0                                  # Gate renomination at the freeze, kWh/h
ARRIVED = NOW - 14 * H                                     # berth arrival of the default carrier: 2026-10-01T18:55Z


def nomination_rows(kwh_h: float, *, baseline_kwh_h: float | None = None, point_direction: str = GATE,
                    **kwargs: Any) -> list[dict[str, Any]]:
    """Gas days 2026-09-29 … 10-02 (96 hourly rows): every period before ⌊NOW⌋ at the baseline level (default: flat),
    from ⌊NOW⌋ on at ``kwh_h``. The default carrier arrives at 18:55Z on 10-01, so its anchored baseline window is
    [09-30T18:00Z, 10-01T18:00Z) and the hours 10-01T18:00Z … 10-02T07:00Z belong to neither window."""
    base = kwh_h if baseline_kwh_h is None else baseline_kwh_h
    return [row(BASE_START + k * H, base if BASE_START + k * H < HOUR0 else kwh_h, point_direction=point_direction,
                **kwargs) for k in range(96)]


def index_of(start_utc: pd.Timestamp) -> int:
    """Row index of a period in :func:`nomination_rows`."""
    return int((start_utc - BASE_START) / H)


def edited(rows: list[dict[str, Any]], start_utc: pd.Timestamp, **overrides: Any) -> list[dict[str, Any]]:
    out = [dict(r) for r in rows]
    out[index_of(start_utc)].update(overrides)
    return out


def answer(rows: Sequence[Mapping[str, Any]]) -> tuple[int, bytes]:
    payload = {"meta": {"count": len(rows), "total": len(rows)}, "operationalData": list(rows)}
    return 200, json.dumps(payload).encode("utf-8")


NO_RESULT: tuple[int, bytes] = (404, b'{"message":"No result found"}')


class FakeTransport:
    """Records every request; answers from a function of the params or from a queue."""

    def __init__(self, responder: Callable[[Mapping[str, Any]], tuple[int, bytes]] | None = None,
                 queue: Sequence[tuple[int, bytes] | Exception] = ()) -> None:
        self.calls: list[dict[str, Any]] = []
        self.responder = responder
        self.queue = list(queue)

    def __call__(self, url: str, params: Mapping[str, Any], headers: Mapping[str, str]) -> tuple[int, bytes]:
        self.calls.append({"url": url, "params": dict(params), "headers": dict(headers)})
        if self.queue:
            item = self.queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        assert self.responder is not None, "unexpected request"
        return self.responder(params)


def by_point(table: Mapping[str, list[dict[str, Any]]]) -> Callable[[Mapping[str, Any]], tuple[int, bytes]]:
    """Answer = the rows of every requested leg (404 'No result found' if none)."""
    def respond(params: Mapping[str, Any]) -> tuple[int, bytes]:
        rows = [r for key in str(params["pointDirection"]).split(",") for r in table.get(key, [])]
        return answer(rows) if rows else NO_RESULT
    return respond


class Clock:
    def __init__(self, now: pd.Timestamp) -> None:
        self.now = now

    def __call__(self) -> pd.Timestamp:
        return self.now


def client(transport: FakeTransport, now: pd.Timestamp | Clock = NOW, **kwargs: Any) -> ec.EntsogClient:
    clock = now if isinstance(now, Clock) else Clock(now)
    return ec.EntsogClient(getter=transport, clock=clock, sleeper=lambda _s: None, **kwargs)


# =====================================================================================================================
# AIS record builders (synthetic carrier at the Gate terminal)
# =====================================================================================================================
DIMS = (250, 44, 23, 23)                                   # LOA 294 m → class "modern" (174k m³, 2.2 m range)


def berth(berth_id: str) -> tuple[float, float]:
    for terminal in reg.TERMINALS:
        for b in terminal.berths:
            if b.berth_id == berth_id:
                return b.lat, b.lon
    raise KeyError(berth_id)


def stat(mmsi: int, when: pd.Timestamp, draught: float | None, *, ship_type: int = 84,
         dims: tuple[int, int, int, int] = DIMS, name: str = "LNG TESTER", imo: int = 9876543) -> ais.AisStatic:
    a, b, c, d = dims
    return ais.AisStatic(mmsi, 5, when, when, imo, "D5AB7", name, ship_type, a, b, c, d, draught, "ROTTERDAM", None,
                         None, ais.SOURCE_AISSTREAM)


def pos(mmsi: int, when: pd.Timestamp, where: tuple[float, float], sog: float = 0.1) -> ais.AisPosition:
    return ais.AisPosition(mmsi, 1, when, when, where[0], where[1], sog, 0.0, None, 5, None, ais.SOURCE_AISSTREAM)


def carrier_at_berth(*, berth_id: str = "NL_GATE_J1", start: pd.Timestamp = NOW - 14 * H, until: pd.Timestamp = NOW,
                     arrive: float = 11.5, update: float | None = 9.4, update_at: pd.Timestamp | None = NOW - 3 * H,
                     mmsi: int = MMSI, depart: bool = False, **static_kwargs: Any) -> list[ais.AisRecord]:
    """Approach static, moored positions every 30 min until ``until`` (still at the berth unless ``depart``), optional
    draught update."""
    here = berth(berth_id)
    records: list[ais.AisRecord] = [stat(mmsi, start - 2 * H, arrive, **static_kwargs),
                                    pos(mmsi, start - H, (here[0] + 0.03, here[1]), sog=10.0)]
    k = 0
    while start + k * 0.5 * H <= until:
        records.append(pos(mmsi, start + k * 0.5 * H, here))
        k += 1
    if depart:
        records.append(pos(mmsi, until + 0.5 * H, (here[0] + 0.03, here[1]), sog=8.0))
    if update is not None and update_at is not None:
        records.append(stat(mmsi, update_at, update, **static_kwargs))
    return sorted(records, key=lambda r: r.received_at_utc)


def as_dicts(records: Sequence[ais.AisRecord]) -> list[dict[str, Any]]:
    return [r.to_record() for r in records]


def engine(transport: FakeTransport, now: pd.Timestamp = NOW, *, tripped: bool = False,
           **client_kwargs: Any) -> ee.EventEngine:
    clock = Clock(now)
    return ee.EventEngine(clock=clock, kill_switch=lambda: tripped, nominations=client(transport, clock, **client_kwargs))


# =====================================================================================================================
# Mission acceptance tests (v2.1: relative baseline delta; baseline anchored at the berth arrival since v2.3)
# =====================================================================================================================
def test_mission_flat_baseline_with_draft_drop_triggers_sell() -> None:
    transport = FakeTransport(by_point({GATE: nomination_rows(GATE_LEVEL)}))   # Gate base load, flat for 2 gas days
    eng = engine(transport)
    signals = eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)

    assert len(signals) == 1
    signal = signals[0]
    assert signal.action == "SELL" and signal.target_instrument == "TTF_PROMPT"
    assert signal.trigger_source == "AIS_DISCREPANCY" and signal.risk_gated is False
    assert signal.reasoning.startswith("Physical LNG unloading detected (-2.1m draft) with stagnant ENTSOG nominations "
                                       "(+0 MWh/h vs 24h anchored baseline at arrival)")
    assert "ENTSOG NL_GATE: max 24,520 MWh/h" in signal.reasoning
    assert "ENTSOG NL_GATE 24-h-Basis vor Anker 2026-10-01T18:55:00Z: Ø 24,520 MWh/h" in signal.reasoning
    assert "[2026-09-30T18:00:00Z, 2026-10-01T18:00:00Z)" in signal.reasoning
    assert "Tiefgang am Kai -2.1 m" in signal.reasoning
    assert "verankert bei Ankunft am Liegeplatz 2026-10-01T18:55:00.000000Z" in signal.reasoning
    fraction = 2.1 / MODERN.draught_range_m
    assert signal.volume_mwh == pytest.approx(lng_m3_to_gwh(fraction * MODERN.nominal_capacity_m3) * 1e3, rel=1e-6)
    assert signal.confidence_score == pytest.approx(fraction, abs=1e-6)          # flat → gap 1
    assert signal.event_ref == f"NL_GATE:{MMSI}@20261001T185500Z"
    assert pd.Timestamp(signal.timestamp) == NOW
    # one request for the Gate leg: gas day of the anchored baseline start (09-30) through the horizon end (10-02)
    assert len(transport.calls) == 1
    params = transport.calls[0]["params"]
    assert params == {"pointDirection": GATE, "indicator": "Renomination,Nomination", "periodType": "hour",
                      "from": "2026-09-30", "to": "2026-10-03", "limit": -1}
    assert transport.calls[0]["url"] == "https://transparency.entsog.eu/api/v1/operationalData"
    report = eng.last_scan
    assert report is not None and report.signals == 1 and len(report.candidates) == 1
    assert report.candidates[0].delta_m == pytest.approx(-2.1) and report.candidates[0].drop_onset_utc == NOW - 3 * H


def test_mission_nomination_3000_above_baseline_with_draft_drop_gives_no_signal() -> None:
    rows = nomination_rows(GATE_LEVEL + 3_000_000.0, baseline_kwh_h=GATE_LEVEL)     # +3 000 MWh/h from ⌊NOW⌋ on
    transport = FakeTransport(by_point({GATE: rows}))
    eng = engine(transport)
    assert eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05) == []
    report = eng.last_scan
    assert report is not None and len(report.candidates) == 1 and report.nomination_errors == ()
    assert any("+3,000 MWh/h vs. 24-h-Basis 24,520 MWh/h verankert bei Ankunft 2026-10-01T18:55:00.000000Z" in s
               and "antizipiert" in s for s in report.skipped)
    assert len(transport.calls) == 1


def test_get_latest_terminal_sendout_returns_mwh_per_hour_for_the_next_6_hours() -> None:
    rows = gas_day_rows(12_000_000.0)
    rows[6]["value"] = 14_500_000                                         # 10:00Z: a renominated peak in the horizon
    value = client(FakeTransport(by_point({GATE: rows}))).get_latest_terminal_sendout("NL_GATE")
    assert isinstance(value, float) and value == pytest.approx(14_500.0)  # kWh/h → MWh/h, maximum of the horizon


# =====================================================================================================================
# Nomination cross-check in the scan (relative baseline delta, anchored at the berth arrival)
# =====================================================================================================================
def test_the_v2_idle_terminal_case_still_fires() -> None:
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))   # 300 MWh/h flat - v2 fired here too
    [signal] = eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)
    assert "(+0 MWh/h vs 24h anchored baseline at arrival)" in signal.reasoning
    assert "ENTSOG NL_GATE: max 300 MWh/h" in signal.reasoning


def test_a_running_terminal_with_flat_nominations_fires_where_v2_did_not() -> None:
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(12_000_000.0)})))
    [signal] = eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)
    assert signal.action == "SELL" and "max 12,000 MWh/h vs. 24-h-Basis Ø 12,000 MWh/h" in signal.reasoning


def test_falling_nominations_count_as_stagnant() -> None:
    rows = nomination_rows(9_000_000.0, baseline_kwh_h=12_000_000.0)
    eng = engine(FakeTransport(by_point({GATE: rows})))
    [signal] = eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)
    assert "(-3,000 MWh/h vs 24h anchored baseline at arrival)" in signal.reasoning
    assert signal.confidence_score == pytest.approx(2.1 / MODERN.draught_range_m, abs=1e-6)   # gap clipped at 1


def test_a_ramp_nominated_later_in_the_horizon_counts_maximum_is_fail_closed() -> None:
    rows = nomination_rows(300_000.0)
    last = pd.Timestamp("2026-10-02T14:00Z")                                # last period of [08:55, 14:55)
    eng = engine(FakeTransport(by_point({GATE: edited(rows, last, value=1_300_000)})))   # +1 000 MWh/h → not stagnant
    assert eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05) == []
    eng = engine(FakeTransport(by_point({GATE: edited(rows, last, value=1_299_000)})))   # +999 MWh/h → still a signal
    assert len(eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)) == 1
    after = edited(rows, last + H, value=5_000_000)                         # 15:00Z - outside the horizon
    eng = engine(FakeTransport(by_point({GATE: after})))
    assert len(eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)) == 1


def test_large_terminals_get_the_5_percent_allowance() -> None:
    rows = nomination_rows(31_400_000.0, baseline_kwh_h=30_000_000.0)          # +1 400 MWh/h ≤ 5 % of 30 000
    eng = engine(FakeTransport(by_point({GATE: rows})))
    [signal] = eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)
    assert "(+1,400 MWh/h vs 24h anchored baseline at arrival)" in signal.reasoning
    assert "Spielraum 1,500 MWh/h" in signal.reasoning
    rows = nomination_rows(31_600_000.0, baseline_kwh_h=30_000_000.0)          # +1 600 MWh/h > 5 % and ≥ 1 000
    eng = engine(FakeTransport(by_point({GATE: rows})))
    assert eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05) == []


def test_anchored_baseline_ignores_hours_before_its_window_and_every_hour_after_the_arrival() -> None:
    rows = nomination_rows(10_500_000.0, baseline_kwh_h=10_000_000.0)
    for k in range(index_of(pd.Timestamp("2026-09-30T18:00Z"))):            # before ⌊A⌋ − 24 h: outside the window
        rows[k]["value"] = 50_000_000
    for k in range(index_of(pd.Timestamp("2026-10-01T18:00Z")), index_of(HOUR0)):   # arrival hour (18:55Z) … τ
        rows[k]["value"] = 50_000_000                                       # the discharge must not bleed in
    eng = engine(FakeTransport(by_point({GATE: rows})))
    [signal] = eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)
    assert "(+500 MWh/h vs 24h anchored baseline at arrival)" in signal.reasoning


def test_a_gap_between_the_arrival_and_the_decision_is_in_neither_window() -> None:
    rows = edited(nomination_rows(300_000.0), pd.Timestamp("2026-10-02T03:00Z"), isNA=1)
    eng = engine(FakeTransport(by_point({GATE: rows})))
    [signal] = eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)
    assert signal.action == "SELL" and eng.last_scan is not None and eng.last_scan.nomination_errors == ()


def test_each_visit_is_anchored_at_its_own_arrival() -> None:
    rows = nomination_rows(12_000_000.0)
    for k in range(index_of(pd.Timestamp("2026-10-01T18:00Z"))):            # 10 000 MWh/h until 18:00Z on 10-01
        rows[k]["value"] = 10_000_000
    transport = FakeTransport(by_point({GATE: rows}))
    eng = engine(transport)
    late = carrier_at_berth(berth_id="NL_GATE_J2", mmsi=244700001, start=NOW - 8 * H, update=9.2, update_at=NOW - H)
    two = sorted([*carrier_at_berth(), *late], key=lambda r: r.received_at_utc)
    assert eng.run_ais_discrepancy_scan(as_dicts(two), current_sti=0.05) == []
    assert eng.last_scan is not None and eng.last_scan.nomination_errors == ()
    skipped = eng.last_scan.skipped
    # first carrier, arrival 18:55Z: window [09-30T18:00Z, 10-01T18:00Z) = 10 000 → +2 000 MWh/h
    assert any(s.startswith(f"NL_GATE:{MMSI}@20261001T185500Z") and "+2,000 MWh/h vs. 24-h-Basis 10,000 MWh/h "
               "verankert bei Ankunft 2026-10-01T18:55:00.000000Z" in s for s in skipped)
    # second carrier, arrival 00:55Z: window [10-01T00:00Z, 10-02T00:00Z) = 18 h × 10 000 + 6 h × 12 000 → +1 500 MWh/h
    assert any(s.startswith("NL_GATE:244700001@20261002T005500Z") and "+1,500 MWh/h vs. 24-h-Basis 10,500 MWh/h "
               "verankert bei Ankunft 2026-10-02T00:55:00.000000Z" in s for s in skipped)
    assert len(transport.calls) == 1                                        # both windows inside the first answer


@pytest.mark.parametrize("responder", [
    lambda p: NO_RESULT,                                                                  # nothing published
    lambda p: answer(nomination_rows(300_000.0)[:index_of(pd.Timestamp("2026-10-02T10:00Z"))]),   # horizon ends 10:00Z
    lambda p: answer(edited(nomination_rows(300_000.0), pd.Timestamp("2026-10-02T12:00Z"), value=None)),   # gap
    lambda p: answer(edited(nomination_rows(300_000.0), pd.Timestamp("2026-10-02T13:00Z"), isNA=1)),
    lambda p: answer(edited(nomination_rows(300_000.0), pd.Timestamp("2026-10-01T14:00Z"), value=None)),   # baseline gap
    lambda p: answer(edited(nomination_rows(300_000.0), pd.Timestamp("2026-10-01T17:00Z"), isNA=1)),       # last base h
    lambda p: answer(edited(nomination_rows(300_000.0), pd.Timestamp("2026-09-30T18:00Z"), value="")),     # first base h
    lambda p: answer(nomination_rows(300_000.0)[index_of(pd.Timestamp("2026-09-30T19:00Z")):]),  # window starts late
    lambda p: (503, b"busy"),                                                             # transport down
    lambda p: answer(nomination_rows(300_000.0, unit="kWh/d")),                           # contract breach
    lambda p: answer(edited(nomination_rows(300_000.0), pd.Timestamp("2026-10-01T09:00Z"), unit="kWh/d")),  # in base
])
def test_unknown_nomination_or_baseline_is_never_read_as_zero(
        responder: Callable[[Mapping[str, Any]], tuple[int, bytes]]) -> None:
    eng = engine(FakeTransport(responder), attempts=2)
    assert eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05) == []
    assert eng.last_scan is not None and len(eng.last_scan.nomination_errors) == 1
    assert eng.last_scan.nomination_errors[0].startswith(f"NL_GATE:{MMSI}@")


def test_unmapped_terminal_gives_no_signal_and_no_request() -> None:
    transport = FakeTransport()
    eng = engine(transport)
    records = carrier_at_berth(berth_id="BE_ZEE_EAST")
    assert eng.run_ais_discrepancy_scan(as_dicts(records), current_sti=0.05) == []
    assert transport.calls == []
    assert eng.last_scan is not None and "EntsogUnmappedTerminalError" in eng.last_scan.nomination_errors[0]


def test_nominations_are_read_only_for_candidates() -> None:
    transport = FakeTransport()
    eng = engine(transport)
    assert eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth(update=10.6)), current_sti=0.05) == []   # −0.9 m
    assert eng.run_ais_discrepancy_scan([], current_sti=0.05) == []
    assert transport.calls == []


def test_sti_deficit_gates_the_scan_signal_and_unknown_sti_too() -> None:
    gated = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    [signal] = gated.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=-0.172)
    assert signal.risk_gated is True and "RISK GATE" in signal.reasoning
    assert signal.reasoning.startswith("Physical LNG unloading detected (-2.1m draft)")
    unknown = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    [signal] = unknown.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()))
    assert signal.risk_gated is True and "STI unbekannt" in signal.reasoning
    with pytest.raises(ee.SignalInputError):
        unknown.run_ais_discrepancy_scan([], current_sti=-17.2)


def test_kill_switch_gates_the_scan_signal() -> None:
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})), tripped=True)
    [signal] = eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)
    assert signal.risk_gated is True and "Kill-Switch" in signal.reasoning


# =====================================================================================================================
# Draught-drop candidates
# =====================================================================================================================
@pytest.mark.parametrize("update, expected, delta", [(10.1, 0, None), (10.0, 0, None), (9.96, 0, None),
                                                     (9.94, 1, -1.6), (9.9, 1, -1.6), (9.4, 1, -2.1), (12.4, 0, None)])
def test_drop_threshold_is_strict_after_rounding(update: float, expected: int, delta: float | None) -> None:
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    assert len(eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth(update=update)), current_sti=0.05)) == expected
    assert eng.last_scan is not None and len(eng.last_scan.candidates) == expected       # candidate rule = signal rule
    if delta is not None:
        assert eng.last_scan.candidates[0].delta_m == delta                            # rounded to the 0.1 m grid


def test_drop_must_have_started_within_the_last_12_hours() -> None:
    def scan(update_at: pd.Timestamp) -> int:
        eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
        records = carrier_at_berth(start=NOW - 30 * H, update_at=update_at)
        return len(eng.run_ais_discrepancy_scan(as_dicts(records), current_sti=0.05))

    assert scan(NOW - 11.9 * H) == 1
    assert scan(NOW - 12 * H) == 1                                         # onset exactly 12 h ago: inside
    assert scan(NOW - 12.1 * H) == 0


def test_heartbeats_do_not_refresh_an_old_drop_but_a_correction_resets_it() -> None:
    records = carrier_at_berth(start=NOW - 30 * H, update_at=NOW - 20 * H)
    heartbeats = [stat(MMSI, NOW - k * H, 9.4) for k in range(1, 19)]          # same draught re-sent hourly
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    assert eng.run_ais_discrepancy_scan(as_dicts([*records, *heartbeats]), current_sti=0.05) == []
    corrected = [*records, stat(MMSI, NOW - 6 * H, 11.4), stat(MMSI, NOW - 2 * H, 9.3)]   # back up, then a fresh drop
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    [signal] = eng.run_ais_discrepancy_scan(as_dicts(corrected), current_sti=0.05)
    assert eng.last_scan is not None
    candidate = eng.last_scan.candidates[0]
    assert candidate.drop_onset_utc == NOW - 2 * H and candidate.latest_report_utc == NOW - 2 * H
    assert candidate.draft_now_m == 9.3 and candidate.draft_arrived_m == 11.5
    assert "-2.2 m" in signal.reasoning


def test_a_report_during_the_next_visit_is_not_attributed_to_the_previous_one() -> None:
    eet = "nl-tso-0001lng-00068entry"
    first = carrier_at_berth(start=NOW - 30 * H, until=NOW - 10 * H, depart=True, update=None)   # Gate, no update
    second = carrier_at_berth(berth_id="NL_EET_EEMSHAVEN_LNG", start=NOW - 6 * H, update_at=NOW - 2 * H)
    second = [r for r in second if not (isinstance(r, ais.AisStatic) and r.received_at_utc < NOW - 6 * H)]
    records = sorted([*first, *second], key=lambda r: r.received_at_utc)
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0),
                                         eet: nomination_rows(300_000.0, point_direction=eet)})))
    signals = eng.run_ais_discrepancy_scan(as_dicts(records), current_sti=0.05)
    assert [s.event_ref for s in signals] == [f"NL_EET:{MMSI}@20261002T025500Z"]


def test_records_after_the_decision_time_are_ignored() -> None:
    future = carrier_at_berth(update_at=NOW + 0.5 * H)                     # drop reported only after τ
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    assert eng.run_ais_discrepancy_scan(as_dicts(future), current_sti=0.05) == []
    assert eng.last_scan is not None and eng.last_scan.future_records == 1


def test_recently_departed_carrier_updating_after_sailing_is_a_candidate_old_departure_is_not() -> None:
    sailed = carrier_at_berth(start=NOW - 30 * H, until=NOW - 6 * H, depart=True, update_at=NOW - 4 * H)
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    assert len(eng.run_ais_discrepancy_scan(as_dicts(sailed), current_sti=0.05)) == 1
    long_gone = carrier_at_berth(start=NOW - 50 * H, until=NOW - 13 * H, depart=True, update_at=NOW - 4 * H)
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    assert eng.run_ais_discrepancy_scan(as_dicts(long_gone), current_sti=0.05) == []


@pytest.mark.parametrize("kwargs, reason", [
    ({"ship_type": 70}, "excluded_ship_type"),                                         # cargo ship at an LNG berth
    ({"dims": (60, 20, 8, 8)}, "excluded_small_vessel"),                              # LOA 80 m < 100 m
    ({"mmsi": 257344000, "name": "HOEGH ESPERANZA", "imo": 9780354}, "excluded_stationary_unit"),   # the WHV1 FSRU
])
def test_ineligible_vessels_are_skipped_like_in_the_detector(kwargs: dict[str, Any], reason: str) -> None:
    eng = engine(FakeTransport())
    assert eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth(**kwargs)), current_sti=0.05) == []
    assert eng.last_scan is not None and any(reason in s for s in eng.last_scan.skipped)


def test_malformed_records_are_skipped_and_counted() -> None:
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    records: list[Any] = [*as_dicts(carrier_at_berth()), {"kind": "static", "mmsi": "x"}, {"kind": "alien"}, 42]
    assert len(eng.run_ais_discrepancy_scan(records, current_sti=0.05)) == 1
    assert eng.last_scan is not None and eng.last_scan.rejected_records == 3


def test_parsed_records_are_accepted_as_well_as_dicts() -> None:
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    assert len(eng.run_ais_discrepancy_scan(carrier_at_berth(), current_sti=0.05)) == 1


# =====================================================================================================================
# One signal per berth visit, restart, loop
# =====================================================================================================================
def test_one_signal_per_visit_even_after_the_6h_cooldown() -> None:
    clock = Clock(NOW)
    transport = FakeTransport(by_point({GATE: nomination_rows(300_000.0) + gas_day_rows(300_000.0,
                                                                                          start=GAS_DAY_START + 24 * H)}))
    eng = ee.EventEngine(clock=clock, kill_switch=lambda: False, nominations=client(transport, clock))
    assert len(eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth(until=NOW + 9 * H)), current_sti=0.05)) == 1
    for hours in (0.25, 3.0, 6.5, 8.9):                                    # drop still < 12 h old, cooldown expired
        clock.now = NOW + hours * H
        assert eng.run_ais_discrepancy_scan(as_dicts(carrier_at_berth(until=NOW + 9 * H)), current_sti=0.05) == []
    assert eng.last_scan is not None and any("bereits signalisiert" in s for s in eng.last_scan.skipped)


def test_second_carrier_at_the_same_terminal_gets_its_own_signal() -> None:
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    two = [*carrier_at_berth(), *carrier_at_berth(berth_id="NL_GATE_J2", mmsi=244700001, update=9.2,
                                                  update_at=NOW - 1 * H)]
    signals = eng.run_ais_discrepancy_scan(as_dicts(sorted(two, key=lambda r: r.received_at_utc)), current_sti=0.05)
    assert sorted(s.event_ref or "" for s in signals) == sorted(
        [f"NL_GATE:{MMSI}@20261001T185500Z", "NL_GATE:244700001@20261001T185500Z"])


def test_restart_restores_the_signalled_visits_from_the_log() -> None:
    first = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    signals = first.run_ais_discrepancy_scan(as_dicts(carrier_at_berth()), current_sti=0.05)
    restarted = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})), NOW + 7 * H)
    restarted.seed_from_signals([ee.TradeSignal.from_record(s.to_record()) for s in signals])
    records = carrier_at_berth(until=NOW + 7 * H)
    assert restarted.run_ais_discrepancy_scan(as_dicts(records), current_sti=0.05) == []


def test_follow_loop_reads_the_ais_day_logs_logs_and_alerts_once(tmp_path: Path) -> None:
    record_dir = tmp_path / "ais"
    ais.DailyJsonlLog(record_dir).write(carrier_at_berth())
    assert sorted(p.name for p in record_dir.glob("*.jsonl")) == ["2026-10-01.jsonl", "2026-10-02.jsonl"]
    sent: list[ee.TradeSignal] = []

    class Sink:
        def dispatch(self, signal: ee.TradeSignal) -> None:
            sent.append(signal)

    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    log = ee.SignalLog(tmp_path / "signals_log.json")
    published = ee.run_ais_follow(eng, record_dir=record_dir, log=log, sink=Sink(), interval_s=0.0,
                                  sti_loader=lambda: 0.05, max_cycles=3, sleeper=lambda _s: None)
    assert published == 1 and len(sent) == 1 and len(log.read()) == 1
    assert log.read()[0].reasoning.startswith("Physical LNG unloading detected (-2.1m draft) with stagnant ENTSOG")
    assert log.read_records()[0]["engine_spec"] == "event-engine-v2.3-2026-10-04"


def test_follow_loop_survives_an_sti_unit_error_by_gating(tmp_path: Path) -> None:
    record_dir = tmp_path / "ais"
    ais.DailyJsonlLog(record_dir).write(carrier_at_berth())
    eng = engine(FakeTransport(by_point({GATE: nomination_rows(300_000.0)})))
    eng.set_sti(0.05)
    log = ee.SignalLog(tmp_path / "signals_log.json")
    assert ee.run_ais_follow(eng, record_dir=record_dir, log=log, sink=None, sti_loader=lambda: -17.2, max_cycles=1,
                             sleeper=lambda _s: None) == 1
    assert log.read()[0].risk_gated is True                                # STI reset to unknown → fail-closed


def test_read_ais_window_skips_a_corrupt_day_log(tmp_path: Path) -> None:
    ais.DailyJsonlLog(tmp_path).write(carrier_at_berth())
    (tmp_path / "2026-10-01.jsonl").write_text('{"kind": "static"}\nnot json\n{"kind": "position"}\n')
    records = ee.read_ais_window(tmp_path, now=NOW, window=pd.Timedelta(days=5))
    assert records and {r.received_at_utc.strftime("%Y-%m-%d") for r in records} == {"2026-10-02"}
    assert all(r.received_at_utc <= NOW for r in records)
    assert ee.read_ais_window(tmp_path, now=NOW, window=pd.Timedelta(hours=1)) == [
        r for r in records if r.received_at_utc >= NOW - H]


# =====================================================================================================================
# Client: send-out rule
# =====================================================================================================================
def test_horizon_covers_every_period_overlapping_the_next_6_hours() -> None:
    assert [t.hour for t in ec.horizon_periods(NOW)] == [8, 9, 10, 11, 12, 13, 14]
    assert [t.hour for t in ec.horizon_periods(pd.Timestamp("2026-10-02T09:00Z"))] == [9, 10, 11, 12, 13, 14]


def test_gas_day_window_follows_06_00_brussels_and_crosses_into_tomorrow() -> None:
    assert ec.gas_day(pd.Timestamp("2026-10-02T03:59Z")) == pd.Timestamp("2026-10-01")   # 05:59 CEST
    assert ec.gas_day(pd.Timestamp("2026-10-02T04:00Z")) == pd.Timestamp("2026-10-02")
    assert ec.gas_day(pd.Timestamp("2026-12-02T05:00Z")) == pd.Timestamp("2026-12-02")   # 06:00 CET
    night = pd.Timestamp("2026-10-02T01:00Z")                                            # 03:00 CEST
    transport = FakeTransport(by_point({GATE: gas_day_rows(500_000.0, start=GAS_DAY_START - 48 * H, hours=72)}))
    c = client(transport, night)
    c.get_sendout_profile("NL_GATE")
    # baseline from 2026-10-01T01:00Z = 03:00 CEST → gas day 09-30; horizon to 07:00Z → gas day 10-02 (to exclusive)
    assert transport.calls[0]["params"]["from"] == "2026-09-30" and transport.calls[0]["params"]["to"] == "2026-10-03"
    assert c.get_terminal_baseline_24h("NL_GATE") == pytest.approx(500.0) and len(transport.calls) == 1
    assert ec.request_window(NOW) == (pd.Timestamp("2026-10-01"), pd.Timestamp("2026-10-02"))


# =====================================================================================================================
# Client: 24 h baseline (v1.1)
# =====================================================================================================================
def test_baseline_window_is_the_24_complete_hours_before_the_running_hour() -> None:
    assert ec.baseline_periods(NOW)[0] == pd.Timestamp("2026-10-01T08:00Z")
    assert ec.baseline_periods(NOW)[-1] == pd.Timestamp("2026-10-02T07:00Z") and len(ec.baseline_periods(NOW)) == 24
    assert ec.baseline_periods(pd.Timestamp("2026-10-02T09:00Z"))[-1] == pd.Timestamp("2026-10-02T08:00Z")
    assert not set(ec.baseline_periods(NOW)) & set(ec.horizon_periods(NOW))       # disjoint from the horizon


def test_baseline_is_the_mean_of_the_window_in_mwh_per_hour() -> None:
    rows = [row(GAS_DAY_START - 24 * H + k * H, k * 1_000.0) for k in range(48)]   # value = row index (MWh/h)
    c = client(FakeTransport(by_point({GATE: rows})))
    assert c.get_terminal_baseline_24h("NL_GATE") == pytest.approx((4 + 27) / 2)     # rows 4 … 27 = 10-01T08 … 10-02T07
    baseline = c.last_baseline
    assert baseline is not None and baseline.terminal_id == "NL_GATE" and len(baseline.hours) == 24
    assert (baseline.window_start_utc, baseline.window_end_utc) == (pd.Timestamp("2026-10-01T08:00Z"), HOUR0)
    assert (baseline.min_mwh_h, baseline.max_mwh_h) == (4.0, 27.0) and baseline.spec_version == ec.SPEC.version
    assert baseline.describe().startswith("ENTSOG NL_GATE 24-h-Basis: Ø 16 MWh/h (min 4, max 27)")


def test_horizon_and_baseline_share_one_cached_request() -> None:
    transport = FakeTransport(by_point({GATE: nomination_rows(13_000_000.0, baseline_kwh_h=12_000_000.0)}))
    c = client(transport)
    assert c.get_latest_terminal_sendout("NL_GATE") == pytest.approx(13_000.0)
    assert c.get_terminal_baseline_24h("NL_GATE") == pytest.approx(12_000.0)
    assert len(transport.calls) == 1


def test_baseline_uses_renomination_before_nomination_and_sums_both_dunkerque_legs() -> None:
    whv = "de-tso-0009lng-00083entry"
    rows = nomination_rows(9_000_000.0, point_direction=whv, indicator="Nomination")
    renominated = [row(pd.Timestamp("2026-10-01T20:00Z") + k * H, 3_000_000.0, point_direction=whv,
                       indicator="Renomination", published="2026-10-01T20:30:00+02:00") for k in range(6)]
    value = client(FakeTransport(by_point({whv: rows + renominated}))).get_terminal_baseline_24h("DE_WHV1")
    assert value == pytest.approx((18 * 9_000.0 + 6 * 3_000.0) / 24)
    be, fr = "be-tso-0001itp-00519entry", "fr-tso-0003lng-00003entry"
    both = FakeTransport(by_point({be: nomination_rows(400_000.0, point_direction=be),
                                   fr: nomination_rows(350_000.0, point_direction=fr)}))
    assert client(both).get_terminal_baseline_24h("FR_DKK") == pytest.approx(750.0)
    only_be = FakeTransport(by_point({be: nomination_rows(400_000.0, point_direction=be)}))
    with pytest.raises(ec.EntsogCoverageError, match="Basis unbekannt"):
        client(only_be).get_terminal_baseline_24h("FR_DKK")


@pytest.mark.parametrize("override", [{"value": None}, {"isNA": 1}, {"value": ""}])
def test_a_missing_baseline_hour_is_never_dropped_from_the_mean(override: dict[str, Any]) -> None:
    rows = edited(nomination_rows(300_000.0), pd.Timestamp("2026-10-01T20:00Z"), **override)
    c = client(FakeTransport(by_point({GATE: rows})))
    assert c.get_latest_terminal_sendout("NL_GATE") == 300.0                       # the horizon itself is complete
    with pytest.raises(ec.EntsogCoverageError, match=r"24-h-Basis \[2026-10-01T08:00:00Z, 2026-10-02T08:00:00Z\)"):
        c.get_terminal_baseline_24h("NL_GATE")
    assert c.last_baseline is None


def test_anchored_baseline_window_ends_at_the_running_hour_of_the_anchor() -> None:
    anchor = pd.Timestamp("2026-10-01T18:20Z")
    assert ec.baseline_periods(anchor)[0] == pd.Timestamp("2026-09-30T18:00Z")
    assert ec.baseline_periods(anchor)[-1] == pd.Timestamp("2026-10-01T17:00Z")    # 18:00-19:00 holds the arrival: out
    assert ec.baseline_reference(NOW) == NOW and ec.baseline_reference(NOW, anchor) == anchor
    assert ec.baseline_reference(NOW, NOW) == NOW                                   # A = τ is the trailing window
    assert ec.request_window(NOW, anchor=anchor) == (pd.Timestamp("2026-09-30"), pd.Timestamp("2026-10-02"))
    assert ec.request_window(NOW) == (pd.Timestamp("2026-10-01"), pd.Timestamp("2026-10-02"))


def test_anchored_baseline_is_the_mean_before_the_anchor_from_the_horizon_request() -> None:
    rows = nomination_rows(13_000_000.0, baseline_kwh_h=12_000_000.0)
    for k in range(index_of(pd.Timestamp("2026-10-01T18:00Z")), index_of(HOUR0)):   # nominated after the arrival
        rows[k]["value"] = 40_000_000
    transport = FakeTransport(by_point({GATE: rows}))
    c = client(transport)
    anchor = pd.Timestamp("2026-10-01T20:20:00+02:00")                              # = 18:20Z, any offset accepted
    assert c.get_terminal_baseline_24h("NL_GATE", anchor=anchor) == pytest.approx(12_000.0)
    baseline = c.last_baseline
    assert baseline is not None and baseline.anchor_utc is not None and baseline.anchor_utc == anchor
    assert str(baseline.anchor_utc.tz) == "UTC"
    assert baseline.decision_utc == NOW and len(baseline.hours) == 24
    assert (baseline.window_start_utc, baseline.window_end_utc) == (pd.Timestamp("2026-09-30T18:00Z"),
                                                                    pd.Timestamp("2026-10-01T18:00Z"))
    assert baseline.describe().startswith("ENTSOG NL_GATE 24-h-Basis vor Anker 2026-10-01T18:20:00Z: Ø 12,000 MWh/h "
                                          "(min 12,000, max 12,000) über [2026-09-30T18:00:00Z, 2026-10-01T18:00:00Z)")
    assert c.get_latest_terminal_sendout("NL_GATE") == pytest.approx(13_000.0)     # horizon from the same answer
    assert len(transport.calls) == 1 and transport.calls[0]["params"]["from"] == "2026-09-30"
    trailing = c.get_terminal_baseline_24h("NL_GATE")                              # v2.1 window: 14 h after the arrival
    assert trailing == pytest.approx((10 * 12_000.0 + 14 * 40_000.0) / 24)
    assert c.last_baseline is not None and c.last_baseline.anchor_utc is None


def test_a_gap_in_the_anchored_window_is_never_dropped() -> None:
    rows = edited(nomination_rows(12_000_000.0), pd.Timestamp("2026-10-01T03:00Z"), isNA=1)
    c = client(FakeTransport(by_point({GATE: rows})))
    with pytest.raises(ec.EntsogCoverageError, match="24-h-Basis vor Anker 2026-10-01T18:55:00Z"):
        c.get_terminal_baseline_24h("NL_GATE", anchor=ARRIVED)
    assert c.get_terminal_baseline_24h("NL_GATE") == pytest.approx(12_000.0)       # the trailing window has no gap


@pytest.mark.parametrize("anchor, match", [(NOW + pd.Timedelta(microseconds=1), "nach der Entscheidungszeit"),
                                           (pd.Timestamp("2026-10-01T18:20"), "ohne Zeitzone")])
def test_a_bad_anchor_is_refused_before_any_request(anchor: pd.Timestamp, match: str) -> None:
    transport = FakeTransport()
    with pytest.raises(ec.EntsogAnchorError, match=match):
        client(transport).get_terminal_baseline_24h("NL_GATE", anchor=anchor)
    assert transport.calls == []
    with pytest.raises(ec.EntsogAnchorError, match=match):
        ec.build_baseline("NL_GATE", [], now=NOW, anchor=anchor)
    with pytest.raises(ec.EntsogAnchorError, match=match):
        ec.request_window(NOW, anchor=anchor)
    assert issubclass(ec.EntsogAnchorError, ec.EntsogError)                          # the engine fails closed on it


def test_baseline_of_an_unmapped_terminal_raises_without_request() -> None:
    transport = FakeTransport()
    with pytest.raises(ec.EntsogUnmappedTerminalError):
        client(transport).get_terminal_baseline_24h("BE_ZEE")
    assert transport.calls == []


def test_renomination_overrides_the_nomination_per_period() -> None:
    whv = "de-tso-0009lng-00083entry"
    rows = gas_day_rows(9_000_000.0, point_direction=whv, indicator="Nomination")
    renominated = [row(GAS_DAY_START + k * H, 7_000_000.0, point_direction=whv, indicator="Renomination",
                       published="2026-10-02T06:30:00+02:00") for k in (6, 7)]    # 10:00Z, 11:00Z only
    profile = client(FakeTransport(by_point({whv: rows + renominated}))).get_sendout_profile("DE_WHV1")
    assert [h.mwh_h for h in profile.hours] == [9_000.0, 9_000.0, 7_000.0, 7_000.0, 9_000.0, 9_000.0, 9_000.0]
    assert profile.indicators == ("Nomination", "Renomination") and profile.max_mwh_h == 9_000.0


def test_dunkerque_send_out_is_the_sum_of_both_legs_and_fails_closed_without_the_natran_leg() -> None:
    be, fr = "be-tso-0001itp-00519entry", "fr-tso-0003lng-00003entry"
    only_be = FakeTransport(by_point({be: gas_day_rows(400_000.0, point_direction=be)}))
    with pytest.raises(ec.EntsogCoverageError, match="NaTran LNG-00003"):
        client(only_be).get_latest_terminal_sendout("FR_DKK")
    assert only_be.calls[0]["params"]["pointDirection"] == f"{be},{fr}"
    both = FakeTransport(by_point({be: gas_day_rows(400_000.0, point_direction=be),
                                   fr: gas_day_rows(350_000.0, point_direction=fr)}))
    assert client(both).get_latest_terminal_sendout("FR_DKK") == pytest.approx(750.0)


def test_wilhelmshaven_terminals_share_the_zone_point_and_the_cached_answer() -> None:
    whv = "de-tso-0009lng-00083entry"
    transport = FakeTransport(by_point({whv: gas_day_rows(9_850_000.0, point_direction=whv)}))
    c = client(transport)
    assert c.get_latest_terminal_sendout("DE_WHV1") == c.get_latest_terminal_sendout("DE_WHV2") == 9_850.0
    assert len(transport.calls) == 1


@pytest.mark.parametrize("override, match", [
    ({"unit": "kWh/d"}, "Einheit"),
    ({"value": -5.0}, "ungültig"),
    ({"value": "abc"}, "keine Zahl"),
    ({"value": True}, "ungültig"),
    ({"value": float("inf")}, "ungültig"),
    ({"lastUpdateDateTime": "2026-10-02T11:30:00+02:00"}, "nach der Entscheidungszeit"),    # 09:30Z > 08:55Z + 5 min
    ({"lastUpdateDateTime": None}, "lastUpdateDateTime"),
    ({"tsoItemIdentifier": "21W0000000000999"}, "tsoItemIdentifier"),
    ({"pointKey": "LNG-00068"}, "nicht angefragten Punkt"),
    ({"periodType": "day"}, "periodType"),
    ({"periodTo": "2026-10-02T12:30:00+02:00"}, "keine volle Stunde"),
    ({"periodFrom": "2026-10-02T10:00:00"}, "ohne Zeitzone"),
])
def test_contract_violations_are_refused(override: dict[str, Any], match: str) -> None:
    rows = gas_day_rows(300_000.0)
    rows[6].update(override)
    with pytest.raises(ec.EntsogDataError, match=match):
        client(FakeTransport(by_point({GATE: rows}))).get_sendout_profile("NL_GATE")


def test_a_value_published_within_the_clock_skew_is_accepted() -> None:
    rows = gas_day_rows(300_000.0)
    rows[6]["lastUpdateDateTime"] = "2026-10-02T10:59:00+02:00"           # 4 min after τ
    assert client(FakeTransport(by_point({GATE: rows}))).get_latest_terminal_sendout("NL_GATE") == 300.0


def test_duplicate_rows_keep_the_latest_publication_and_refuse_ambiguity() -> None:
    rows = gas_day_rows(300_000.0)
    later = row(GAS_DAY_START + 6 * H, 2_000_000.0, published="2026-10-02T08:00:00+02:00")
    assert client(FakeTransport(by_point({GATE: [*rows, later]}))).get_latest_terminal_sendout("NL_GATE") == 2_000.0
    clash = row(GAS_DAY_START + 6 * H, 2_000_000.0)                        # same stamp, different value
    with pytest.raises(ec.EntsogDataError, match="gleichem Stempel"):
        client(FakeTransport(by_point({GATE: [*rows, clash]}))).get_sendout_profile("NL_GATE")


def test_indicators_outside_the_registry_are_ignored() -> None:
    rows = [*gas_day_rows(300_000.0), *gas_day_rows(9_000_000.0, indicator="Physical Flow")]
    assert client(FakeTransport(by_point({GATE: rows}))).get_latest_terminal_sendout("NL_GATE") == 300.0


def test_unmapped_terminals_raise() -> None:
    for terminal in ("BE_ZEE", "GB_GRAIN", "DE_BRB", "NOWHERE"):
        with pytest.raises(ec.EntsogUnmappedTerminalError):
            client(FakeTransport()).get_latest_terminal_sendout(terminal)


# =====================================================================================================================
# Client: transport, cache, snapshots
# =====================================================================================================================
def test_retries_timeouts_connection_errors_429_and_5xx_then_succeeds() -> None:
    waits: list[float] = []
    transport = FakeTransport(queue=[requests.Timeout("t"), requests.ConnectionError("c"), (429, b""), (502, b""),
                                     answer(gas_day_rows(300_000.0))])
    c = ec.EntsogClient(getter=transport, clock=Clock(NOW), sleeper=waits.append, attempts=5, backoff_s=1.0)
    assert c.get_latest_terminal_sendout("NL_GATE") == 300.0
    assert waits == [1.0, 2.0, 4.0, 8.0] and c.requests_made == 5


def test_retries_exhausted_and_non_retryable_status_raise_fetch_errors() -> None:
    with pytest.raises(ec.EntsogFetchError, match="nach 3 Versuchen"):
        client(FakeTransport(queue=[(500, b"")] * 3), attempts=3).get_sendout_profile("NL_GATE")
    for status in (400, 401, 403):
        transport = FakeTransport(queue=[(status, b"")])
        with pytest.raises(ec.EntsogFetchError, match="nicht wiederholbar"):
            client(transport, attempts=4).get_sendout_profile("NL_GATE")
        assert len(transport.calls) == 1
    with pytest.raises(ec.EntsogFetchError, match="404"):
        client(FakeTransport(queue=[(404, b"<html>gone</html>")])).get_sendout_profile("NL_GATE")


def test_no_result_found_is_empty_not_a_transport_error() -> None:
    with pytest.raises(ec.EntsogCoverageError, match="Send-out unbekannt"):
        client(FakeTransport(queue=[NO_RESULT])).get_sendout_profile("NL_GATE")


@pytest.mark.parametrize("body", [b"not json", b"[1, 2]", b'{"meta": {}}', b'{"operationalData": [1]}'])
def test_malformed_answers_are_refused(body: bytes) -> None:
    with pytest.raises(ec.EntsogDataError):
        client(FakeTransport(queue=[(200, body)])).get_sendout_profile("NL_GATE")


def test_cache_reuses_an_answer_within_the_ttl_and_refetches_after_it() -> None:
    clock = Clock(NOW)
    transport = FakeTransport(by_point({GATE: gas_day_rows(300_000.0)}))
    c = client(transport, clock, cache_ttl_s=300.0)
    c.get_sendout_profile("NL_GATE")
    clock.now = NOW + pd.Timedelta(seconds=299)
    c.get_sendout_profile("NL_GATE")
    assert len(transport.calls) == 1
    clock.now = NOW + pd.Timedelta(seconds=300)
    c.get_sendout_profile("NL_GATE")
    assert len(transport.calls) == 2
    uncached = FakeTransport(by_point({GATE: gas_day_rows(300_000.0)}))
    c0 = client(uncached, cache_ttl_s=0.0)
    c0.get_sendout_profile("NL_GATE")
    c0.get_sendout_profile("NL_GATE")
    assert len(uncached.calls) == 2


def test_snapshots_record_the_raw_answer_and_a_write_failure_never_raises(tmp_path: Path,
                                                                           caplog: pytest.LogCaptureFixture) -> None:
    c = client(FakeTransport(by_point({GATE: gas_day_rows(300_000.0)})), snapshot_dir=tmp_path / "snap")
    c.get_sendout_profile("NL_GATE")
    [line] = (tmp_path / "snap" / "2026-10-02.jsonl").read_text().splitlines()
    record = json.loads(line)
    assert record["terminal_id"] == "NL_GATE" and record["fetched_at_utc"] == "2026-10-02T08:55:00Z"
    assert record["params"]["pointDirection"] == GATE and len(record["rows"]) == 24
    assert set(record["rows"][0]) == set(ec.SNAPSHOT_FIELDS)
    blocked = tmp_path / "blocked"
    blocked.write_text("a file, not a directory")
    c2 = client(FakeTransport(by_point({GATE: gas_day_rows(300_000.0)})), snapshot_dir=blocked)
    assert c2.get_latest_terminal_sendout("NL_GATE") == 300.0
    assert "Snapshot" in caplog.text


# =====================================================================================================================
# Real answers of 2026-10-02 (pinned fixtures)
# =====================================================================================================================
def _fixture(name: str) -> tuple[int, bytes]:
    body = (FIXTURES / name).read_bytes()
    return (404 if name.endswith("_404.json") else 200), body


@pytest.mark.parametrize("terminal, fixture, expected", [
    ("NL_GATE", "nl_gate_gasday_2026-10-02.json", 24_519.718),
    ("DE_WHV1", "de_whv_zone_gasday_2026-10-02.json", 9_850.0),
    ("DE_WHV2", "de_whv_zone_gasday_2026-10-02.json", 9_850.0),
])
def test_real_answers_parse_to_the_published_send_out(terminal: str, fixture: str, expected: float) -> None:
    profile = client(FakeTransport(queue=[_fixture(fixture)]), pd.Timestamp("2026-10-02T09:00Z")).get_sendout_profile(
        terminal)
    assert profile.max_mwh_h == pytest.approx(expected) and len(profile.hours) == 6
    assert profile.indicators == ("Renomination",)


@pytest.mark.parametrize("terminal, fixture", [("FR_DKK", "fr_dkk_gasday_2026-10-02.json"),
                                               ("FR_MTX", "fr_mtx_gasday_2026-10-02_404.json")])
def test_real_french_terminals_fail_closed(terminal: str, fixture: str) -> None:
    with pytest.raises(ec.EntsogCoverageError, match="NaTran"):
        client(FakeTransport(queue=[_fixture(fixture)]), pd.Timestamp("2026-10-02T09:00Z")).get_sendout_profile(
            terminal)


@pytest.mark.parametrize("terminal, fixture, expected", [
    ("NL_GATE", "nl_gate_gasday_2026-10-02.json", 24_519.718),
    ("DE_WHV1", "de_whv_zone_gasday_2026-10-02.json", 9_850.0),
])
def test_real_answers_give_the_baseline_of_the_complete_gas_day(terminal: str, fixture: str, expected: float) -> None:
    """At τ = 2026-10-03T04:00Z (06:00 CEST) the 24 h window is exactly gas day 2026-10-02 of the pinned answers."""
    c = client(FakeTransport(queue=[_fixture(fixture)]), pd.Timestamp("2026-10-03T04:00Z"))
    assert c.get_terminal_baseline_24h(terminal) == pytest.approx(expected)
    assert c.last_baseline is not None and c.last_baseline.indicators == ("Renomination",)


def test_real_levels_are_far_above_the_frozen_threshold() -> None:
    """Documented v2 observation that motivated v2.1, not a calibration: at the freeze every mapped terminal with hourly
    data sent out ≈ 10-25× the v1 level threshold of 1 000 MWh/h - the level rule fired only at a nearly idle
    terminal."""
    for terminal, fixture in (("NL_GATE", "nl_gate_gasday_2026-10-02.json"),
                              ("DE_WHV1", "de_whv_zone_gasday_2026-10-02.json")):
        value = client(FakeTransport(queue=[_fixture(fixture)]),
                       pd.Timestamp("2026-10-02T09:00Z")).get_latest_terminal_sendout(terminal)
        assert value > 9 * ee.SPEC.ais_nomination_threshold_mwh_h


# =====================================================================================================================
# Freeze and guards
# =====================================================================================================================
def test_entsog_specification_is_frozen_and_pinned() -> None:
    assert ec.SPEC.sha256() == ec.FROZEN_SPEC_SHA256 == \
        "50ce250e1fe72d20846b42e4dbc981b107bb0148c126112f1b7055103dd90e2d"
    assert ec.SPEC.version == "entsog-lng-sendout-v1.1-2026-10-02"
    assert (ec.SPEC.baseline_hours, ec.SPEC.baseline_aggregation) == (24, "mean_of_hourly_terminal_sum")
    assert ec.verify_spec() == [] and ec.main(["--verify-spec"]) == ec.EXIT_OK
    assert ee.SPEC.entsog_spec_sha256 == ec.FROZEN_SPEC_SHA256
    assert ee.SPEC.ais_detector_spec_sha256 == lsm.FROZEN_SPEC_SHA256
    moved = dataclasses.replace(ec.SPEC, horizon_hours=12)
    assert ec.verify_spec(moved) != []


def test_v1_1_keeps_the_v1_point_registry_and_send_out_rule() -> None:
    """v1.1 = v1 + baseline: dropping the baseline fields and restoring the v1 version string re-derives the v1 hash."""
    assert ec.v1_projection_sha256() == ec.V1_SPEC_SHA256 == \
        "bc6cccfce3515be8c6f32cc669bd14c939c4b91deaa56c1cdfa51f3a33ee7517"
    base_moved = dataclasses.replace(ec.SPEC, baseline_hours=12)
    assert ec.v1_projection_sha256(base_moved) == ec.V1_SPEC_SHA256 and len(ec.verify_spec(base_moved)) == 1
    rule_moved = dataclasses.replace(ec.SPEC, horizon_hours=12)
    assert any("v1-Regeln" in p for p in ec.verify_spec(rule_moved))


def test_point_registry_covers_the_mission_terminals_with_verified_keys() -> None:
    mapping = {t.terminal_id: tuple(leg.point_direction for leg in t.legs) for t in ec.SPEC.terminals}
    assert mapping == {
        "NL_GATE": ("nl-tso-0001lng-00027entry",), "NL_EET": ("nl-tso-0001lng-00068entry",),
        "DE_WHV1": ("de-tso-0009lng-00083entry",), "DE_WHV2": ("de-tso-0009lng-00083entry",),
        "FR_DKK": ("be-tso-0001itp-00519entry", "fr-tso-0003lng-00003entry"),
        "FR_MTX": ("fr-tso-0003lng-00024entry",)}
    assert all(t in reg.TERMINALS_BY_ID for t in mapping)


@pytest.mark.parametrize("changes", [
    {"indicators": ()}, {"indicators": ("Physical Flow",)}, {"indicators": ("Nomination", "Nomination")},
    {"horizon_hours": 0}, {"aggregation": "mean"}, {"require_every_leg_every_period": False}, {"unit": "kWh/d"},
    {"direction": "exit"}, {"gas_day_start_hour": 24}, {"baseline_hours": 0}, {"baseline_aggregation": "median"},
    {"terminals": (ec.TerminalPoints("XX_NOWHERE", (ec._GATE,), ""),)},
    {"terminals": (ec.TerminalPoints("NL_GATE", (), ""),)},
    {"terminals": (ec.TerminalPoints("NL_GATE", (ec._GATE,), ""), ec.TerminalPoints("NL_GATE", (ec._GATE,), ""))},
])
def test_spec_rejects_inconsistent_settings(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(ec.SPEC, **changes)


def test_engine_fails_closed_when_the_entsog_registry_or_the_detector_moved(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in ("entsog_spec_sha256", "ais_detector_spec_sha256"):
        changes: dict[str, Any] = {field: "0" * 64}
        moved = dataclasses.replace(ee.SPEC, **changes)
        with pytest.raises(ee.EngineSpecError):
            ee.EventEngine(spec=moved)
        assert ee.verify_spec(moved) != []
    monkeypatch.setattr(ee, "ENTSOG_SPEC", dataclasses.replace(ec.SPEC, horizon_hours=3))
    with pytest.raises(ee.EngineSpecError, match="ENTSOG"):
        ee.EventEngine()


def test_engine_v2_spec_validates_the_scan_settings() -> None:
    for changes in ({"ais_scan_drop_window_s": 0.0}, {"ais_scan_record_window_s": 3_600.0},
                    {"ais_scan_seen_capacity": 0}, {"nomination_source": "alsi"}, {"ais_nomination_rule": "level"},
                    {"ais_min_nomination_increase_mwh_h": 0.0}, {"ais_max_nomination_ratio": 0.99},
                    {"ais_max_nomination_ratio": math.nan}, {"ais_min_nomination_increase_mwh_h": math.inf}):
        with pytest.raises(ValueError):
            dataclasses.replace(ee.SPEC, **changes)


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_client_reads_no_prices_no_trial_log_no_broad_except_no_secrets() -> None:
    forbidden = {"yfinance", "src.data.intraday_fetcher", "src.data.daily_fetcher", "src.data.benchmark_fetcher",
                 "src.data.commodity_fetcher", "src.data.futures_fetcher", "src.data_fetchers.market_data",
                 "src.data_fetchers.gas_fetcher", "src.research.dsr_calculator", "src.signals.event_engine"}
    assert not _imports(MODULE) & forbidden
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None
            assert not {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)} & {"Exception", "BaseException"}
    identifiers = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not identifiers & {"DSR_TRIAL_LOG_PATH", "register_trial", "load_trial_log", "getenv", "environ"}
    assert math.isfinite(ec.HTTP_TIMEOUT_S) and ec.HTTP_TIMEOUT_S > 0
