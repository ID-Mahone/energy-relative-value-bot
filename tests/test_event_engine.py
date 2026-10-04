"""Module 5 - event-driven signal engine (src/signals/event_engine.py, DOCUMENTATION.md §4t).

Offline. REMIT on synthetic flat events and on the pinned real Nord Pool fixtures of module 4 (Olkiluoto 3 trip of
2026-09-09); AIS and AGSI+ synthetic. No price, no return, no network, no trial-log contact.

The first three tests are the acceptance tests of the mission:
    1. 800 MW unplanned gas-plant outage → correct MWh and a BUY signal;
    2. AIS draught drop of −2.1 m at a low send-out nomination → SELL signal;
    3. SELL signal in an STI deficit → the risk gate holds (risk_gated, confidence −70 %).
Mission v2.1 (relative baseline delta, ``event-engine-v2.1-2026-10-02``):
    4. flat 24 h baseline + draught drop → SELL TTF_PROMPT "Physical LNG unloading detected … stagnant ENTSOG
       nominations (+0 MWh/h vs 24h base)";
    5. nomination +3 000 MWh/h above the baseline + draught drop → no signal (the market anticipated the discharge).
Mission v2.3 (anchored baseline, ``event-engine-v2.3-2026-10-04`` = target specification of trial N = 8):
    6. ``test_v23_anchored_baseline_prevents_overlap`` - slow discharge (berth arrival 10:00Z, final trigger 18:00Z) with
       an ENTSOG step-up from the arrival on: the baseline is [10:00Z yesterday, 10:00Z today) and the step-up is read as
       an increase (no signal) instead of being drowned in a trailing window that already contains it (false SELL).
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data import agsi_fetcher as ag
from src.data import ais_ship_tracker as ais
from src.data import eex_direct_remit_client as c
from src.data import entsog_client as ec
from src.data import lng_terminal_registry as reg
from src.data.lng_terminal_registry import VESSEL_CLASSES, lng_m3_to_gwh
from src.features import lng_supply_metrics as lsm
from src.signals import event_engine as ee

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "src" / "signals" / "event_engine.py"
NP = Path(__file__).parent / "fixtures" / "remit_primary" / "nordpool"
NOW = pd.Timestamp("2026-10-01T12:00:00Z")
MODERN = {cls.name: cls for cls in VESSEL_CLASSES}["modern"]


def make_engine(now: pd.Timestamp = NOW, *, tripped: bool = False) -> ee.EventEngine:
    return ee.EventEngine(clock=lambda: now, kill_switch=lambda: tripped)


class Clock:
    """Mutable decision clock."""

    def __init__(self, now: pd.Timestamp) -> None:
        self.now = now

    def __call__(self) -> pd.Timestamp:
        return self.now


def outage(**overrides: Any) -> dict[str, Any]:
    """800 MW unplanned CCGT in DE_LU, 48 h, published at NOW."""
    event: dict[str, Any] = {
        "event_id": "manual:ccgt-irsching-5", "version": 1, "status": "Active", "unavailability_type": "unplanned",
        "asset_class": "power_plant", "fuel": "gas", "bidding_zone": "DE_LU", "unit_name": "CCGT Block 5",
        "capacity_mw": 800.0, "start_utc": "2026-10-01T11:45:00Z", "end_utc": "2026-10-03T11:45:00Z",
        "published_at_utc": NOW.isoformat(), "source": "test",
    }
    event.update(overrides)
    return event


# =====================================================================================================================
# Mission acceptance tests
# =====================================================================================================================
def test_1_unplanned_800mw_gas_plant_outage_gives_buy_with_correct_mwh() -> None:
    signal = make_engine().process_remit_event(outage(), current_sti=-0.172)
    assert signal is not None
    assert signal.action == "BUY"
    assert signal.volume_mwh == pytest.approx(800.0 * 48.0)                  # Capacity_MW × Duration_Hours = 38 400
    assert signal.target_instrument == "DE_POWER_BASE"                       # gas-fired power plant → power (deviation 1)
    assert signal.trigger_source == "REMIT_FASTPATH"
    assert signal.confidence_score == pytest.approx(0.5 + 0.5 * 300 / 1500)  # size 0.6 × freshness 1.0
    assert signal.risk_gated is False                                        # STI gate acts on SELL only
    assert signal.event_ref == "manual:ccgt-irsching-5"
    assert pd.Timestamp(signal.timestamp) == NOW and signal.timestamp.endswith("Z")
    assert "38,400 MWh" in signal.reasoning and "BUY DE_POWER_BASE" in signal.reasoning


def test_2_ais_draft_drop_at_low_nomination_gives_sell() -> None:
    signal = make_engine().process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=0.05)
    assert signal is not None
    assert signal.action == "SELL" and signal.target_instrument == "TTF_PROMPT"
    assert signal.trigger_source == "AIS_DISCREPANCY" and signal.risk_gated is False
    fraction = 2.1 / MODERN.draught_range_m                                   # class prior "modern" (2.2 m range)
    assert signal.volume_mwh == pytest.approx(lng_m3_to_gwh(fraction * MODERN.nominal_capacity_m3) * 1e3, rel=1e-9)
    assert signal.confidence_score == pytest.approx(fraction * (0.5 + 0.5 * 0.7), abs=1e-6)


def test_3_sell_signal_in_sti_deficit_is_risk_gated() -> None:
    free = make_engine().process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=0.05)
    gated = make_engine().process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=-0.15)
    assert free is not None and gated is not None
    assert gated.action == "SELL" and gated.risk_gated is True
    assert gated.confidence_score == pytest.approx(0.3 * free.confidence_score, abs=1e-6)     # −70 %
    assert gated.volume_mwh == free.volume_mwh and gated.target_instrument == free.target_instrument
    assert "RISK GATE" in gated.reasoning and "Speicherdefizit" in gated.reasoning


def test_4_v21_flat_baseline_with_draft_drop_gives_sell() -> None:
    signal = make_engine().process_ais_discrepancy("NL_GATE", -2.1, 24_520.0, baseline_24h_mwh=24_520.0,
                                                   current_sti=0.05)
    assert signal is not None and signal.action == "SELL" and signal.target_instrument == "TTF_PROMPT"
    assert signal.reasoning.startswith("Physical LNG unloading detected (-2.1m draft) with stagnant ENTSOG nominations "
                                       "(+0 MWh/h vs 24h base)")
    fraction = 2.1 / MODERN.draught_range_m
    assert signal.volume_mwh == pytest.approx(lng_m3_to_gwh(fraction * MODERN.nominal_capacity_m3) * 1e3, rel=1e-9)
    assert signal.confidence_score == pytest.approx(fraction, abs=1e-6)            # increase 0 → gap 1
    assert signal.risk_gated is False


def test_5_v21_nomination_3000_above_baseline_gives_no_signal() -> None:
    engine = make_engine()
    assert engine.process_ais_discrepancy("NL_GATE", -2.1, 27_520.0, baseline_24h_mwh=24_520.0,
                                          current_sti=0.05) is None
    assert "+3,000 MWh/h vs. 24-h-Basis 24,520 MWh/h" in engine.last_decision
    assert "Markt hat die Entladung antizipiert" in engine.last_decision


# =====================================================================================================================
# Freeze and guards
# =====================================================================================================================
def test_specification_is_frozen_and_pinned() -> None:
    assert ee.SPEC.sha256() == ee.FROZEN_SPEC_SHA256 == "962b732f0dc6dfd3de1b768a9f9788c0e645fc51f9f3949ccae1ed5bc1dc8d09"
    assert ee.SPEC.version == "event-engine-v2.3-2026-10-04"
    assert ee.verify_spec() == []
    assert ee.SPEC.mode == "alert_paper_only"
    assert ee.main(["--verify-spec"]) == ee.EXIT_OK


def test_trial_n8_target_specification_is_frozen() -> None:
    """The signal rules of trial N = 8 (DOCUMENTATION.md §4u): engine v2.3 - the anchored baseline, decided 2026-10-04
    before any module-5 signal was priced; it supersedes the v2.1 target, which the payload still re-derives - with
    every dependency it embeds."""
    assert (ee.SPEC.version, ee.FROZEN_SPEC_SHA256) == ("event-engine-v2.3-2026-10-04", "962b732f0dc6dfd3de1b768a9f9788c0e645fc51f9f3949ccae1ed5bc1dc8d09")
    assert ee.v21_projection_sha256() == "069e404485cf05cf165318441a73024d5afa27aad585525f71a1c4e87c62b84d"
    assert (ec.SPEC.version, ee.SPEC.entsog_spec_sha256) == (
        "entsog-lng-sendout-v1.1-2026-10-02", "50ce250e1fe72d20846b42e4dbc981b107bb0148c126112f1b7055103dd90e2d")
    assert ee.SPEC.ais_detector_spec_sha256 == lsm.SPEC.sha256() == \
        "fd271b023ed2ad455fd555b8ce4821d7dae81bd5cc2f8eb978cb43d88a72651f"
    assert ee.SPEC.terminal_registry_sha256 == reg.registry_sha256() == \
        "b58817c7a85bf5dc0d28239c7ff1775e751830a331ad5d3d654eeaadc416e98a"
    assert (ee.SPEC.ais_nomination_rule, ee.SPEC.ais_min_nomination_increase_mwh_h, ee.SPEC.ais_max_nomination_ratio,
            ec.SPEC.horizon_hours, ec.SPEC.baseline_hours, ee.SPEC.ais_baseline_anchor) == (
        "max_next_6h_minus_mean_last_24h", 1_000.0, 1.05, 6, 24, "berth_arrival")


def test_v23_keeps_every_v1_v2_and_v21_constant() -> None:
    """v2.3 = v2.1 + anchored baseline: dropping the v2.3 field re-derives the v2.1 hash (the former trial-N = 8 target);
    dropping the v2.1 fields as well re-derives the v2 hash (with the ENTSOG v1 hash, which the ENTSOG v1.1 spec
    re-derives itself); dropping the v2 fields too re-derives the v1 hash."""
    assert ee.v1_projection_sha256() == ee.V1_SPEC_SHA256 == \
        "13f338344b99019cd9a971e807bf915a7026edaf52e81f5b9919f5c0c4c2c575"
    assert ee.v2_projection_sha256() == ee.V2_SPEC_SHA256 == \
        "1d5b5ff14583b1787e820fa2166474a6c252b1e01cd35ceea3c7f1ab755794ae"
    assert ee.v21_projection_sha256() == ee.V21_SPEC_SHA256 == \
        "069e404485cf05cf165318441a73024d5afa27aad585525f71a1c4e87c62b84d"
    assert ee.V21_SPEC_VERSION == "event-engine-v2.1-2026-10-02"
    fields = {f.name for f in dataclasses.fields(ee.SPEC)}
    groups = [set(ee.V2_FIELDS), set(ee.V21_FIELDS), set(ee.V23_FIELDS)]
    assert all(g <= fields for g in groups) and sum(len(g) for g in groups) == len(set().union(*groups))   # disjoint
    moved = dataclasses.replace(ee.SPEC, ais_nomination_threshold_mwh_h=1_500.0)
    assert any("v1-Regeln" in p for p in ee.verify_spec(moved))
    scan_moved = dataclasses.replace(ee.SPEC, ais_scan_drop_window_s=21_600.0)
    problems = ee.verify_spec(scan_moved)
    assert any("v2-Scan-Regeln" in p for p in problems) and not any("v1-Regeln" in p for p in problems)
    delta_moved = dataclasses.replace(ee.SPEC, ais_min_nomination_increase_mwh_h=1_500.0)
    problems = ee.verify_spec(delta_moved)                                         # v2.3 hash + the v2.1 freeze moved,
    assert len(problems) == 2 and any("v2.1-Regeln" in p for p in problems)        # v1 / v2 untouched
    anchor_moved = dataclasses.replace(ee.SPEC)
    object.__setattr__(anchor_moved, "ais_baseline_anchor", "decision_time")       # bypasses __post_init__
    problems = ee.verify_spec(anchor_moved)
    assert len(problems) == 1 and problems[0].startswith("Spezifikation")          # only the v2.3 hash moved


def test_changed_terminal_registry_fails_closed() -> None:
    moved = dataclasses.replace(ee.SPEC, terminal_registry_sha256="0" * 64)
    with pytest.raises(ee.EngineSpecError):
        ee.EventEngine(spec=moved)
    assert any("Terminalregister" in p for p in ee.verify_spec(moved))


@pytest.mark.parametrize("changes", [
    {"remit_min_unavailable_mw": 0.0}, {"remit_full_confidence_mw": 400.0}, {"remit_min_size_score": 0.0},
    {"remit_max_event_age_s": 0.0}, {"ais_draft_drop_threshold_m": 0.0}, {"ais_default_vessel_class": "vlcc"},
    {"sti_deficit_threshold": 0.1}, {"sti_gate_confidence_factor": 1.0}, {"sti_gated_actions": ("NEUTRAL",)},
    {"power_instruments": (("FR", "FR_POWER_BASE"), ("FR", "DE_POWER_BASE"))},
    {"ais_nomination_rule": "max_next_6h_vs_1000"}, {"ais_min_nomination_increase_mwh_h": -1.0},
    {"ais_max_nomination_ratio": 0.95}, {"ais_baseline_anchor": "decision_time"}, {"ais_baseline_anchor": "drop_onset"},
])
def test_spec_rejects_inconsistent_settings(changes: dict[str, Any]) -> None:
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


@pytest.mark.parametrize("path", [MODULE, ROOT / "src" / "notifications" / "alert_manager.py",
                                  ROOT / "src" / "dashboard" / "components" / "signal_feed.py"])
def test_module_reads_no_prices_no_trial_log_no_broad_except_env_only_secrets(path: Path) -> None:
    forbidden = {"yfinance", "src.data.intraday_fetcher", "src.data.daily_fetcher", "src.data.benchmark_fetcher",
                 "src.data.commodity_fetcher", "src.data.futures_fetcher", "src.data_fetchers.market_data",
                 "src.data_fetchers.gas_fetcher", "src.research.dsr_calculator", "src.analysis.remit_event_study",
                 "src.analysis.weather_storage_alpha"}
    assert not _imports(path) & forbidden
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    identifiers = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not identifiers & {"DSR_TRIAL_LOG_PATH", "register_trial", "load_trial_log"}
    literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                and id(n) not in docstrings]
    assert not [s for s in literals if "dsr_trial_log" in s]
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"{path.name}:{node.lineno}: nacktes except"
            names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
            assert not names & {"Exception", "BaseException"}, f"{path.name}:{node.lineno}: breites except"
    getenv = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "getenv"]
    assert all(isinstance(n.args[0], ast.Name) for n in getenv)


# =====================================================================================================================
# TradeSignal
# =====================================================================================================================
def _signal(**overrides: Any) -> ee.TradeSignal:
    fields: dict[str, Any] = {
        "timestamp": "2026-10-01T12:00:00.000000Z", "target_instrument": "TTF_PROMPT", "action": "SELL",
        "volume_mwh": 10.0, "confidence_score": 0.5, "trigger_source": "AIS_DISCREPANCY", "reasoning": "x",
        "risk_gated": False, "event_ref": "NL_GATE:*"}
    fields.update(overrides)
    return ee.TradeSignal(**fields)


@pytest.mark.parametrize("overrides", [
    {"action": "HOLD"}, {"trigger_source": "TWITTER"}, {"target_instrument": "BRENT"}, {"confidence_score": 1.01},
    {"confidence_score": -0.01}, {"confidence_score": math.nan}, {"volume_mwh": -1.0}, {"volume_mwh": math.inf},
    {"timestamp": "2026-10-01T12:00:00"}, {"timestamp": "2026-10-01T14:00:00+02:00"}, {"timestamp": "gestern"},
    {"reasoning": "  "}, {"risk_gated": "no"},
])
def test_trade_signal_validates_every_field(overrides: dict[str, Any]) -> None:
    with pytest.raises(ee.SignalInputError):
        _signal(**overrides)


def test_trade_signal_record_round_trip_and_deterministic_id() -> None:
    signal = _signal()
    record = signal.to_record()
    assert record["engine_spec"] == ee.SPEC.version and record["signal_id"] == signal.signal_id
    assert ee.TradeSignal.from_record(json.loads(json.dumps(record))) == signal
    assert _signal().signal_id == signal.signal_id and len(signal.signal_id) == 16
    assert _signal(timestamp="2026-10-01T12:00:01.000000Z").signal_id != signal.signal_id
    with pytest.raises(ee.SignalLogError):
        ee.TradeSignal.from_record({**record, "action": "HOLD"})
    with pytest.raises(ee.SignalLogError):
        ee.TradeSignal.from_record({k: v for k, v in record.items() if k != "volume_mwh"})


# =====================================================================================================================
# REMIT fast path
# =====================================================================================================================
@pytest.mark.parametrize(("mw", "expected"), [(499.9, None), (500.0, "BUY"), (2_500.0, "BUY")])
def test_remit_capacity_threshold_is_inclusive_500_mw(mw: float, expected: str | None) -> None:
    signal = make_engine().process_remit_event(outage(capacity_mw=mw), current_sti=None)
    assert (signal.action if signal else None) == expected
    if signal is not None:
        assert signal.confidence_score == pytest.approx(min(1.0, 0.5 + 0.5 * (mw - 500) / 1500))


@pytest.mark.parametrize("overrides", [{"unavailability_type": "planned"}, {"status": "Dismissed"}])
def test_remit_planned_or_dismissed_without_signal_gives_nothing(overrides: dict[str, Any]) -> None:
    engine = make_engine()
    assert engine.process_remit_event(outage(**overrides), current_sti=None) is None
    assert engine.last_decision.startswith("skip")


def test_remit_freshness_window_and_future_stamp_guard() -> None:
    old = (NOW - pd.Timedelta(seconds=899)).isoformat()
    signal = make_engine().process_remit_event(outage(published_at_utc=old), current_sti=None)
    assert signal is not None
    assert signal.confidence_score == pytest.approx(0.6 * 0.5 ** (899 / 300), abs=1e-6)
    stale = (NOW - pd.Timedelta(seconds=901)).isoformat()
    engine = make_engine()
    assert engine.process_remit_event(outage(published_at_utc=stale), current_sti=None) is None
    assert "alt" in engine.last_decision
    skew_ok = (NOW + pd.Timedelta(seconds=299)).isoformat()
    signal = make_engine().process_remit_event(outage(published_at_utc=skew_ok), current_sti=None)
    assert signal is not None and signal.confidence_score == pytest.approx(0.6)
    future = (NOW + pd.Timedelta(seconds=301)).isoformat()
    with pytest.raises(ee.SignalInputError, match="Zukunft"):
        make_engine().process_remit_event(outage(published_at_utc=future), current_sti=None)


def test_remit_one_signal_per_message_and_withdrawal_on_dismissal() -> None:
    engine = make_engine()
    first = engine.process_remit_event(outage(), current_sti=None)
    assert first is not None
    assert engine.process_remit_event(outage(version=2, capacity_mw=900.0), current_sti=None) is None
    assert "Update" in engine.last_decision
    withdrawal = engine.process_remit_event(outage(version=3, status="Dismissed"), current_sti=None)
    assert withdrawal is not None
    assert withdrawal.action == "NEUTRAL" and withdrawal.target_instrument == first.target_instrument
    assert withdrawal.volume_mwh == 0.0 and withdrawal.risk_gated is False and withdrawal.event_ref == first.event_ref
    assert engine.process_remit_event(outage(version=4, status="Dismissed"), current_sti=None) is None


def test_remit_later_version_that_first_qualifies_is_signalled() -> None:
    engine = make_engine()
    assert engine.process_remit_event(outage(capacity_mw=300.0), current_sti=None) is None
    signal = engine.process_remit_event(outage(version=2, capacity_mw=700.0), current_sti=None)
    assert signal is not None and signal.volume_mwh == pytest.approx(700.0 * 48)


@pytest.mark.parametrize(("overrides", "instrument"), [
    ({"bidding_zone": "DE_AT_LU"}, "DE_POWER_BASE"), ({"bidding_zone": "FR", "fuel": "nuclear"}, "FR_POWER_BASE"),
    ({"bidding_zone": "BE"}, "BE_POWER_BASE"), ({"bidding_zone": "NL"}, "NL_POWER_BASE"),
    ({"bidding_zone": "SE_3"}, "NORDIC_POWER_BASE"), ({"bidding_zone": "FI"}, "NORDIC_POWER_BASE"),
    ({"bidding_zone": "IT_NORD"}, None), ({"bidding_zone": None}, None),
    ({"asset_class": "gas_supply", "bidding_zone": None, "country": "NO"}, "TTF_PROMPT"),
    ({"asset_class": "gas_supply", "bidding_zone": None, "country": "NL"}, "TTF_PROMPT"),
    ({"asset_class": "gas_supply", "bidding_zone": None, "country": "GB"}, "NBP_PROMPT"),
])
def test_remit_instrument_follows_zone_or_gas_hub(overrides: dict[str, Any], instrument: str | None) -> None:
    signal = make_engine().process_remit_event(outage(**overrides), current_sti=None)
    assert (signal.target_instrument if signal else None) == instrument
    assert signal is None or signal.action == "BUY"


@pytest.mark.parametrize("overrides", [
    {"event_id": ""}, {"status": "open"}, {"unavailability_type": "forced"}, {"asset_class": "refinery"},
    {"capacity_mw": math.nan}, {"capacity_mw": -5.0}, {"capacity_mw": "viel"}, {"start_utc": "2026-10-01T11:45:00"},
    {"end_utc": "2026-10-01T11:00:00Z"}, {"published_at_utc": None}, {"version": 0},
])
def test_remit_malformed_events_are_refused(overrides: dict[str, Any]) -> None:
    with pytest.raises(ee.SignalInputError):
        make_engine().process_remit_event(outage(**overrides), current_sti=None)


def test_kill_switch_gates_every_directional_signal_but_keeps_confidence() -> None:
    free = make_engine().process_remit_event(outage(), current_sti=None)
    frozen = make_engine(tripped=True).process_remit_event(outage(), current_sti=None)
    assert free is not None and frozen is not None
    assert frozen.risk_gated is True and frozen.confidence_score == free.confidence_score
    assert "Kill-Switch" in frozen.reasoning
    sell = make_engine(tripped=True).process_ais_discrepancy("NL_GATE", -2.1, 0.0, current_sti=0.05)
    assert sell is not None and sell.risk_gated


def test_concurrent_peak_is_the_maximum_of_the_summed_profile() -> None:
    t = pd.Timestamp("2026-10-01T00:00Z")
    h = pd.Timedelta(hours=1)
    assert ee._concurrent_peak([(t, t + 2 * h, 300.0), (t + h, t + 3 * h, 300.0)]) == 600.0
    assert ee._concurrent_peak([(t, t + h, 300.0), (t + h, t + 2 * h, 300.0)]) == 300.0      # back to back
    assert ee._concurrent_peak([(t, t + h, 300.0), (t + 2 * h, t + 3 * h, 450.0)]) == 450.0


# --- real Nord Pool fixtures (module 4) --------------------------------------------------------------------------
def _primary_record(name: str, fetched: pd.Timestamp | None = None) -> dict[str, Any]:
    outcome = c.parse_nordpool_single((NP / f"nordpool_message_{name}.json").read_bytes(), fetched_at_utc=fetched)
    assert len(outcome.messages) == 1
    return outcome.messages[0].to_record()


def test_real_olkiluoto3_trip_first_version_gives_nordic_buy_then_updates_are_ignored() -> None:
    v1 = _primary_record("07b66bd4_v1")
    published = pd.Timestamp(v1["publication_timestamp_primary"])
    clock = Clock(published + pd.Timedelta(seconds=2))
    engine = ee.EventEngine(clock=clock, kill_switch=lambda: False)
    signal = engine.process_remit_event(v1, current_sti=-0.172)
    assert signal is not None
    assert signal.action == "BUY" and signal.target_instrument == "NORDIC_POWER_BASE"
    hours = (pd.Timestamp("2026-09-09T21:00Z") - pd.Timestamp("2026-09-09T16:42Z")) / pd.Timedelta(hours=1)
    assert signal.volume_mwh == pytest.approx(1_600 * hours, rel=1e-6)     # 1 600 MW × 4.3 h = 6 880 MWh
    assert signal.confidence_score == pytest.approx((0.5 + 0.5 * 1_100 / 1_500) * 0.5 ** (2 / 300), abs=1e-6)
    assert signal.event_ref is not None and signal.event_ref.startswith("nordpool:07b66bd4")
    assert "nuclear" in signal.reasoning and "FI" in signal.reasoning
    clock.now = pd.Timestamp(_primary_record("07b66bd4_v2")["publication_timestamp_primary"])
    assert engine.process_remit_event(_primary_record("07b66bd4_v2"), current_sti=-0.172) is None


@pytest.mark.parametrize("name", ["8784de6c_v1", "9084c5c8_v1", "7b2d807e_v2"])
def test_real_small_planned_or_dismissed_messages_give_no_signal(name: str) -> None:
    record = _primary_record(name)
    clock = Clock(pd.Timestamp(record["publication_timestamp_primary"]))
    assert ee.EventEngine(clock=clock, kill_switch=lambda: False).process_remit_event(record, None) is None


def test_corrupt_primary_record_is_refused() -> None:
    record = _primary_record("07b66bd4_v1")
    record["schema_version"] = 99
    with pytest.raises(ee.SignalInputError, match="Primärrecord"):
        make_engine().process_remit_event(record, None)


def test_remit_fast_path_is_sub_second() -> None:
    engine = make_engine()
    events = [outage(event_id=f"manual:{i}") for i in range(1_000)]
    started = time.perf_counter()
    signals = [engine.process_remit_event(e, current_sti=-0.15) for e in events]
    elapsed = time.perf_counter() - started
    assert all(s is not None for s in signals)
    assert elapsed < 1.0, f"1 000 Events in {elapsed:.3f} s"
    assert 0 < engine.last_latency_ms < 50


# =====================================================================================================================
# AIS discrepancy
# =====================================================================================================================
@pytest.mark.parametrize(("delta", "expected"), [
    (-1.5, None), (-1.54, None), (-1.56, "SELL"), (-1.6, "SELL"), (-4.0, "SELL"), (0.0, None), (2.3, None)])
def test_ais_draught_threshold_is_strict_after_rounding_to_0_1_m(delta: float, expected: str | None) -> None:
    signal = make_engine().process_ais_discrepancy("DE_WHV1", delta, 0.0, current_sti=0.0)
    assert (signal.action if signal else None) == expected


@pytest.mark.parametrize(("nomination", "expected"), [(0.0, "SELL"), (999.9, "SELL"), (1_000.0, None),
                                                      (5_000.0, None)])
def test_ais_nomination_threshold(nomination: float, expected: str | None) -> None:
    signal = make_engine().process_ais_discrepancy("BE_ZEE", -2.0, nomination, current_sti=0.0)
    assert (signal.action if signal else None) == expected


@pytest.mark.parametrize(("baseline", "nomination", "expected"), [
    (0.0, 0.0, "SELL"), (0.0, 999.9, "SELL"), (0.0, 1_000.0, None),                  # baseline 0 = the v1 level rule
    (10_000.0, 10_999.9, "SELL"), (10_000.0, 11_000.0, None),                         # absolute branch (5 % = 500)
    (10_000.0, 8_000.0, "SELL"),                                                      # falling nomination
    (24_520.0, 24_520.0, "SELL"), (24_520.0, 27_520.0, None),                         # mission: flat / +3 000
    (30_000.0, 31_400.0, "SELL"), (30_000.0, 31_500.0, "SELL"), (30_000.0, 31_501.0, None),   # relative branch, ≤
    (60_000.0, 63_000.0, "SELL"), (60_000.0, 63_001.0, None),                         # +3 000 = 5 % → still stagnant
])
def test_v21_stagnation_is_absolute_or_relative(baseline: float, nomination: float, expected: str | None) -> None:
    signal = make_engine().process_ais_discrepancy("NL_GATE", -2.1, nomination, baseline_24h_mwh=baseline,
                                                   current_sti=0.05)
    assert (signal.action if signal else None) == expected
    assert ee.nominations_stagnant(nomination, baseline) is (expected == "SELL")


@pytest.mark.parametrize(("baseline", "nomination", "gap"), [
    (10_000.0, 10_000.0, 1.0), (10_000.0, 10_500.0, 0.5), (10_000.0, 7_000.0, 1.0),  # allowance 1 000 MWh/h
    (30_000.0, 31_400.0, 1 - 1_400 / 1_500), (40_000.0, 41_000.0, 0.5),             # allowance 5 % of the baseline
])
def test_v21_confidence_shrinks_with_the_increase_inside_the_allowance(baseline: float, nomination: float,
                                                                       gap: float) -> None:
    signal = make_engine().process_ais_discrepancy("NL_GATE", -2.1, nomination, baseline_24h_mwh=baseline,
                                                   current_sti=0.05)
    fraction = 2.1 / MODERN.draught_range_m
    assert signal is not None and signal.confidence_score == pytest.approx(fraction * (0.5 + 0.5 * gap), abs=1e-6)
    assert ee.nomination_allowance(baseline) == pytest.approx(max(1_000.0, 0.05 * baseline))


@pytest.mark.parametrize("nomination", [0.0, 250.0, 500.0, 999.0, 999.9, 1_000.0, 2_500.0])
def test_v1_level_rule_equals_the_v21_rule_at_baseline_zero(nomination: float) -> None:
    v1 = make_engine().process_ais_discrepancy("NL_GATE", -2.1, nomination, current_sti=0.05)
    v21 = make_engine().process_ais_discrepancy("NL_GATE", -2.1, nomination, baseline_24h_mwh=0.0, current_sti=0.05)
    assert (v1 is None) == (v21 is None)
    if v1 is not None and v21 is not None:
        assert (v1.action, v1.volume_mwh, v1.confidence_score) == (v21.action, v21.volume_mwh, v21.confidence_score)
        assert v1.reasoning.startswith("AIS-Diskrepanz") and v21.reasoning.startswith("Physical LNG unloading detected")


@pytest.mark.parametrize(("delta", "increase", "text"), [
    (-2.1, 0.4, "(-2.1m draft) with stagnant ENTSOG nominations (+0 MWh/h vs 24h base)"),
    (-1.6, -0.4, "(-1.6m draft) with stagnant ENTSOG nominations (+0 MWh/h vs 24h base)"),
    (-3.04, 1_234.6, "(-3.0m draft) with stagnant ENTSOG nominations (+1,235 MWh/h vs 24h base)"),
    (-2.0, -150.0, "(-2.0m draft) with stagnant ENTSOG nominations (-150 MWh/h vs 24h base)"),
])
def test_v21_headline_format(delta: float, increase: float, text: str) -> None:
    assert ee.ais_unloading_headline(delta, increase) == f"Physical LNG unloading detected {text}"


@pytest.mark.parametrize("baseline", [math.nan, math.inf, -1.0, "x"])
def test_v21_malformed_baseline_is_refused(baseline: Any) -> None:
    with pytest.raises(ee.SignalInputError, match="baseline_24h_mwh"):
        make_engine().process_ais_discrepancy("NL_GATE", -2.1, 300.0, baseline_24h_mwh=baseline)


def test_v21_signal_is_risk_gated_like_every_sell() -> None:
    free = make_engine().process_ais_discrepancy("NL_GATE", -2.1, 24_520.0, baseline_24h_mwh=24_520.0,
                                                 current_sti=0.05)
    gated = make_engine().process_ais_discrepancy("NL_GATE", -2.1, 24_520.0, baseline_24h_mwh=24_520.0,
                                                  current_sti=-0.172)
    assert free is not None and gated is not None and gated.risk_gated is True
    assert gated.confidence_score == pytest.approx(0.3 * free.confidence_score, abs=1e-6)
    assert gated.reasoning.startswith("Physical LNG unloading detected") and "RISK GATE" in gated.reasoning


def test_ais_full_clipped_discharge_and_class_from_loa() -> None:
    signal = make_engine().process_ais_discrepancy("NL_GATE", -3.3, 0.0, current_sti=0.0, loa_m=345.0)   # Q-Max
    assert signal is not None
    q_max = {cls.name: cls for cls in VESSEL_CLASSES}["q_max"]
    assert signal.volume_mwh == pytest.approx(lng_m3_to_gwh(q_max.nominal_capacity_m3) * 1e3)            # clipped 100 %
    assert signal.confidence_score == pytest.approx(1.0)
    assert "q_max" in signal.reasoning and "LOA 345 m" in signal.reasoning


def test_ais_gb_terminal_trades_nbp_not_ttf() -> None:
    signal = make_engine().process_ais_discrepancy("GB_GRAIN", -2.0, 100.0, current_sti=0.0)
    assert signal is not None and signal.target_instrument == "NBP_PROMPT"


def test_ais_cooldown_per_terminal_and_vessel() -> None:
    clock = Clock(NOW)
    engine = ee.EventEngine(clock=clock, kill_switch=lambda: False)
    assert engine.process_ais_discrepancy("NL_GATE", -2.0, 0.0, current_sti=0.0, vessel_ref=111) is not None
    clock.now = NOW + pd.Timedelta(hours=5, minutes=59)
    assert engine.process_ais_discrepancy("NL_GATE", -2.2, 0.0, current_sti=0.0, vessel_ref=111) is None
    assert "Cooldown" in engine.last_decision
    assert engine.process_ais_discrepancy("NL_GATE", -2.2, 0.0, current_sti=0.0, vessel_ref=222) is not None
    clock.now = NOW + pd.Timedelta(hours=6)
    assert engine.process_ais_discrepancy("NL_GATE", -2.2, 0.0, current_sti=0.0, vessel_ref=111) is not None


@pytest.mark.parametrize(("args", "kwargs"), [
    (("XX_NOWHERE", -2.0, 0.0), {}), (("NL_GATE", math.nan, 0.0), {}), (("NL_GATE", -2.0, -1.0), {}),
    (("NL_GATE", -2.0, math.inf), {}), (("NL_GATE", -2.0, 0.0), {"vessel_class": "vlcc"}),
    (("NL_GATE", -2.0, 0.0), {"current_sti": -17.2}),
])
def test_ais_malformed_inputs_are_refused(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    with pytest.raises(ee.SignalInputError):
        make_engine().process_ais_discrepancy(*args, **kwargs)


# =====================================================================================================================
# AIS anchored baseline (v2.3): the 24 h baseline ends at the berth arrival, not at the decision time
# =====================================================================================================================
H = pd.Timedelta(hours=1)
GATE_POINT = "nl-tso-0001lng-00027entry"                      # GTS · LNG-00027 Gate Terminal (I) · entry
ARRIVAL = pd.Timestamp("2026-10-04T10:00:00Z")                # first moored position at the berth: discharge can start
TRIGGER = pd.Timestamp("2026-10-04T18:00:00Z")                # the drop crosses −1.5 m at 17:30Z → final trigger 18:00Z
GAS_DAY_0310 = pd.Timestamp("2026-10-03T04:00:00Z")           # gas day 2026-10-03 starts 06:00 CEST
SLOW_MMSI = 538001234
BASE_KWH_H = 20_000_000.0                                     # Gate renomination before the arrival: 20 000 MWh/h
STEP_KWH_H = 21_300_000.0                                     # renominated from the arrival hour on: +1 300 MWh/h


def gate_renomination(start_utc: pd.Timestamp, kwh_h: float) -> dict[str, Any]:
    """One hourly Gate renomination row in the exact shape of ``/api/v1/operationalData`` (periods written in CEST)."""
    leg = next(leg for t in ec.SPEC.terminals for leg in t.legs if leg.point_direction == GATE_POINT)
    start = start_utc.tz_convert("Europe/Brussels")
    return {"indicator": "Renomination", "periodType": "hour", "periodFrom": start.isoformat(),
            "periodTo": (start + H).isoformat(), "operatorKey": leg.operator_key, "pointKey": leg.point_key,
            "directionKey": leg.direction, "tsoItemIdentifier": leg.tso_item_identifier, "unit": "kWh/h",
            "value": kwh_h, "isNA": None, "lastUpdateDateTime": "2026-10-04T08:00:00+00:00"}


def step_up_at_arrival() -> list[dict[str, Any]]:
    """Gas days 2026-10-03 and -04 (48 hourly rows): 20 000 MWh/h before the arrival hour, 21 300 MWh/h from it on."""
    return [gate_renomination(GAS_DAY_0310 + k * H, BASE_KWH_H if GAS_DAY_0310 + k * H < ARRIVAL else STEP_KWH_H)
            for k in range(48)]


class GasDayTransport:
    """Fake ENTSOG transport that honours the requested gas days ``[from, to)`` - a request that does not reach back to
    the anchored window gets no baseline rows - and records every query."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, params: Mapping[str, Any], headers: Mapping[str, str]) -> tuple[int, bytes]:
        self.calls.append(dict(params))
        first, end = pd.Timestamp(str(params["from"])), pd.Timestamp(str(params["to"]))
        rows = [r for r in self.rows if first <= ec.gas_day(pd.Timestamp(r["periodFrom"])) < end]
        if not rows:
            return 404, b'{"message":"No result found"}'
        return 200, json.dumps({"operationalData": rows}).encode("utf-8")


def _slow_static(when: pd.Timestamp, draught: float) -> ais.AisStatic:
    """Static report of a modern 174k m³ carrier (LOA 294 m, ship type 84)."""
    return ais.AisStatic(SLOW_MMSI, 5, when, when, 9876543, "D5AB7", "LNG SLOW", 84, 250, 44, 23, 23, draught,
                         "ROTTERDAM", None, None, ais.SOURCE_AISSTREAM)


def _slow_position(when: pd.Timestamp, where: tuple[float, float], sog: float) -> ais.AisPosition:
    return ais.AisPosition(SLOW_MMSI, 1, when, when, where[0], where[1], sog, 0.0, None, 5, None, ais.SOURCE_AISSTREAM)


def slow_discharge_records() -> list[dict[str, Any]]:
    """Carrier moors at Gate berth J1 at 10:00Z (arrival draught 11.5 m) and discharges slowly: the crew reports 10.8 m
    (12:30Z, −0.7 m), 10.2 m (15:00Z, −1.3 m) and 9.4 m (17:30Z, −2.1 m) - only the last report is beyond −1.5 m.
    Moored positions every 30 min until 23:00Z (a scan ignores everything received after its decision time)."""
    lat, lon = next((b.lat, b.lon) for t in reg.TERMINALS for b in t.berths if b.berth_id == "NL_GATE_J1")
    records: list[ais.AisRecord] = [_slow_static(ARRIVAL - 2 * H, 11.5),
                                    _slow_position(ARRIVAL - H, (lat + 0.03, lon), 10.0)]
    records += [_slow_position(ARRIVAL + k * 0.5 * H, (lat, lon), 0.1) for k in range(27)]
    records += [_slow_static(ARRIVAL + 2.5 * H, 10.8), _slow_static(ARRIVAL + 5 * H, 10.2),
                _slow_static(ARRIVAL + 7.5 * H, 9.4)]
    return [r.to_record() for r in sorted(records, key=lambda r: r.received_at_utc)]


def slow_discharge_engine(trigger: pd.Timestamp) -> tuple[ee.EventEngine, ec.EntsogClient, GasDayTransport]:
    clock = Clock(trigger)
    transport = GasDayTransport(step_up_at_arrival())
    client = ec.EntsogClient(getter=transport, clock=clock, sleeper=lambda _s: None)
    return ee.EventEngine(clock=clock, kill_switch=lambda: False, nominations=client), client, transport


def test_v23_anchored_baseline_prevents_overlap() -> None:
    """Data-bleed regression. Berth arrival 10:00Z, slow discharge, the draught drop crosses −1.5 m only at 17:30Z,
    final trigger 18:00Z; the shippers renominated the Gate send-out from 20 000 to 21 300 MWh/h from the arrival hour
    on. v2.3 measures the baseline over [10:00Z yesterday, 10:00Z today) = 20 000 MWh/h → +1 300 MWh/h ≥ the allowance
    of 1 000 → the market anticipated the discharge → no signal. The trailing v2.1 window [18:00Z yesterday, 18:00Z
    today) already holds 8 h of the step-up (mean 20 433) and drowns it to +867 → "stagnant" → a false SELL."""
    engine, client, transport = slow_discharge_engine(TRIGGER)

    assert engine.run_ais_discrepancy_scan(slow_discharge_records(), current_sti=0.05) == []

    report = engine.last_scan
    assert report is not None and report.nomination_errors == ()                 # decided on known numbers, not fail-closed
    [candidate] = report.candidates
    assert candidate.delta_m == pytest.approx(-2.1)
    assert candidate.visit_start_utc == ARRIVAL and candidate.drop_onset_utc == ARRIVAL + 7.5 * H
    assert ee.baseline_anchor(candidate) == ARRIVAL                              # the arrival, not the drop onset
    # the ENTSOG call: baseline exclusively from [anchor − 24 h, anchor) ...
    baseline = client.last_baseline
    assert baseline is not None and baseline.anchor_utc == ARRIVAL and baseline.decision_utc == TRIGGER
    assert (baseline.window_start_utc, baseline.window_end_utc) == (pd.Timestamp("2026-10-03T10:00Z"), ARRIVAL)
    assert len(baseline.hours) == 24 and all(h.period_end_utc <= ARRIVAL for h in baseline.hours)
    assert baseline.mean_mwh_h == pytest.approx(20_000.0)
    # ... the forward check unchanged: the periods overlapping [trigger, trigger + 6 h)
    profile = client.last_profile
    assert profile is not None and profile.hours[0].period_start_utc == TRIGGER
    assert profile.horizon_end_utc == TRIGGER + 6 * H and profile.max_mwh_h == pytest.approx(21_300.0)
    # the step-up after the arrival is read as an increase, not drowned in the baseline
    [reason] = report.skipped
    assert reason.startswith(f"NL_GATE:{SLOW_MMSI}@20261004T100000Z: NL_GATE: Nominierung 21,300 MWh/h = +1,300 MWh/h "
                             "vs. 24-h-Basis 20,000 MWh/h verankert bei Ankunft 2026-10-04T10:00:00.000000Z")
    assert reason.endswith("Markt hat die Entladung antizipiert")
    # one request: from the gas day of the anchored baseline start (10-03) through the horizon end (10-04)
    assert [(q["from"], q["to"]) for q in transport.calls] == [("2026-10-03", "2026-10-05")]

    # counterfactual - the trailing v2.1 window over the same ENTSOG answer would have drowned the step-up
    trailing = client.get_terminal_baseline_24h("NL_GATE")
    assert trailing == pytest.approx(20_000.0 + 1_300.0 * 8 / 24)               # 8 of its 24 hours after the arrival
    assert ee.nominations_stagnant(21_300.0, trailing) and not ee.nominations_stagnant(21_300.0, 20_000.0)
    bled = engine.process_ais_discrepancy("NL_GATE", candidate.delta_m, 21_300.0, baseline_24h_mwh=trailing,
                                          current_sti=0.05, vessel_ref="trailing-v2.1")
    assert bled is not None and bled.action == "SELL" and "(+867 MWh/h vs 24h base)" in bled.reasoning


@pytest.mark.parametrize("trigger", [ARRIVAL + 7.5 * H, TRIGGER, ARRIVAL + 12 * H])
def test_v23_anchored_baseline_does_not_drift_with_the_trigger_time(trigger: pd.Timestamp) -> None:
    """The window is a property of the berth visit: every scan of the same discharge measures the same baseline. The
    trailing window slid further into the step-up with every scan (17:30Z: +921, 18:00Z: +867, 22:00Z: +650 MWh/h - all
    "stagnant")."""
    engine, client, _ = slow_discharge_engine(trigger)
    assert engine.run_ais_discrepancy_scan(slow_discharge_records(), current_sti=0.05) == []
    assert engine.last_scan is not None and engine.last_scan.nomination_errors == ()
    assert client.last_baseline is not None and client.last_baseline.window_end_utc == ARRIVAL
    assert client.last_baseline.mean_mwh_h == pytest.approx(20_000.0)
    assert any("+1,300 MWh/h" in s and "antizipiert" in s for s in engine.last_scan.skipped)
    trailing = client.get_terminal_baseline_24h("NL_GATE")
    assert ee.nominations_stagnant(21_300.0, trailing)                           # v2.1 would have fired here


def test_v23_baseline_anchor_is_the_berth_arrival() -> None:
    candidate = ee.AisDropCandidate("NL_GATE", SLOW_MMSI, None, ARRIVAL, None, 11.5, 9.4, -2.1, ARRIVAL + 7.5 * H,
                                    ARRIVAL + 7.5 * H, 294.0)
    assert ee.baseline_anchor(candidate) == ARRIVAL != candidate.drop_onset_utc
    unregistered = dataclasses.replace(ee.SPEC)
    object.__setattr__(unregistered, "ais_baseline_anchor", "drop_onset")       # bypasses __post_init__
    with pytest.raises(ee.EngineSpecError, match="Basis-Anker"):
        ee.baseline_anchor(candidate, unregistered)


def test_v23_anchored_signal_names_the_anchor_and_keeps_the_v21_numbers() -> None:
    anchor = NOW - 8 * H
    anchored = make_engine().process_ais_discrepancy("NL_GATE", -2.1, 24_520.0, baseline_24h_mwh=24_520.0,
                                                     baseline_anchor_utc=anchor, current_sti=0.05)
    trailing = make_engine().process_ais_discrepancy("NL_GATE", -2.1, 24_520.0, baseline_24h_mwh=24_520.0,
                                                     current_sti=0.05)
    assert anchored is not None and trailing is not None and anchored.action == "SELL"
    assert anchored.reasoning.startswith("Physical LNG unloading detected (-2.1m draft) with stagnant ENTSOG "
                                         "nominations (+0 MWh/h vs 24h anchored baseline at arrival)")
    assert "vs. 24-h-Basis Ø 24,520 MWh/h (verankert bei Ankunft am Liegeplatz 2026-10-01T04:00:00.000000Z" in \
        anchored.reasoning
    assert trailing.reasoning.startswith("Physical LNG unloading detected (-2.1m draft) with stagnant ENTSOG "
                                         "nominations (+0 MWh/h vs 24h base)") and "verankert" not in trailing.reasoning
    assert (anchored.volume_mwh, anchored.confidence_score, anchored.target_instrument) == (
        trailing.volume_mwh, trailing.confidence_score, trailing.target_instrument)     # same rule, same numbers
    assert make_engine().process_ais_discrepancy("NL_GATE", -2.1, 24_520.0, baseline_24h_mwh=24_520.0,
                                                 baseline_anchor_utc=NOW, current_sti=0.05) is not None   # A = τ: ok


@pytest.mark.parametrize(("baseline", "nomination"), [(10_000.0, 10_999.9), (10_000.0, 11_000.0),
                                                      (30_000.0, 31_500.0), (30_000.0, 31_501.0)])
def test_v23_anchor_does_not_change_the_decision_rule(baseline: float, nomination: float) -> None:
    anchored = make_engine().process_ais_discrepancy("NL_GATE", -2.1, nomination, baseline_24h_mwh=baseline,
                                                     baseline_anchor_utc=NOW - 3 * H, current_sti=0.05)
    trailing = make_engine().process_ais_discrepancy("NL_GATE", -2.1, nomination, baseline_24h_mwh=baseline,
                                                     current_sti=0.05)
    assert (anchored is None) == (trailing is None) == (not ee.nominations_stagnant(nomination, baseline))


def test_v23_anchored_headline_format() -> None:
    assert ee.ais_unloading_headline(-3.04, 1_234.6, anchored=True) == (
        "Physical LNG unloading detected (-3.0m draft) with stagnant ENTSOG nominations "
        "(+1,235 MWh/h vs 24h anchored baseline at arrival)")
    assert ee.ais_unloading_headline(-2.0, -150.0, anchored=True).endswith("(-150 MWh/h vs 24h anchored baseline at "
                                                                            "arrival)")


@pytest.mark.parametrize(("baseline", "anchor", "match"), [
    (None, "2026-10-01T04:00:00Z", "ohne baseline_24h_mwh"),                      # an anchor belongs to a baseline
    (24_520.0, "2026-10-01T04:00:00", "ohne Zeitzone"),                           # naive
    (24_520.0, "gestern", "nicht lesbar"),
    (24_520.0, "2026-10-01T12:00:00.000001Z", "nach der Entscheidungszeit"),      # 1 µs after τ = NOW
])
def test_v23_malformed_anchor_is_refused(baseline: float | None, anchor: str, match: str) -> None:
    with pytest.raises(ee.SignalInputError, match=match):
        make_engine().process_ais_discrepancy("NL_GATE", -2.1, 24_520.0, baseline_24h_mwh=baseline,
                                              baseline_anchor_utc=anchor, current_sti=0.05)


# =====================================================================================================================
# STI gate and storage regime
# =====================================================================================================================
@pytest.mark.parametrize(("sti", "gated"), [(0.05, False), (-0.0999, False), (-0.10, False), (-0.1001, True),
                                            (-0.5, True), (None, True), (math.nan, True)])
def test_sti_gate_on_sell_is_strict_and_fail_closed(sti: float | None, gated: bool) -> None:
    signal = make_engine().process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=sti)
    assert signal is not None and signal.risk_gated is gated


def test_sti_in_percentage_points_is_refused_and_conversion_helper() -> None:
    with pytest.raises(ee.SignalInputError, match="Prozentpunkte"):
        make_engine().process_remit_event(outage(), current_sti=-17.2)
    assert ee.sti_fraction_from_pp(-17.2) == pytest.approx(-0.172)
    assert ee.check_sti(None) is None and ee.check_sti(math.nan) is None and ee.check_sti(-1.0) == -1.0


def test_ais_uses_the_last_known_sti_when_none_is_passed() -> None:
    engine = make_engine()
    assert engine.process_storage_regime(-0.172) is not None
    signal = engine.process_ais_discrepancy("NL_GATE", -2.1, 300.0)
    assert signal is not None and signal.risk_gated is True and "−17.2 pp" in signal.reasoning.replace("-", "−")


def test_storage_regime_notices_only_on_state_changes() -> None:
    engine = make_engine()
    first = engine.process_storage_regime(-0.172)
    assert first is not None and first.action == "NEUTRAL" and first.trigger_source == "STORAGE_REGIME"
    assert first.event_ref == "sti:deficit" and first.risk_gated is False and first.confidence_score == 1.0
    assert engine.process_storage_regime(-0.15) is None
    back = engine.process_storage_regime(-0.05)
    assert back is not None and back.event_ref == "sti:normal"
    unknown = engine.process_storage_regime(None)
    assert unknown is not None and unknown.event_ref == "sti:unknown" and unknown.confidence_score == 0.0
    assert engine.regime == "unknown" and engine.last_sti is None


def _agsi_store(directory: Path, first: str = "2018-01-01", last: str = "2024-03-31") -> None:
    def getter(url: str, params: Any, headers: Any) -> tuple[int, bytes]:
        days = pd.date_range(params["from"], params["to"], freq="D")
        level = 40 + days.month.to_numpy() + days.day.to_numpy() / 100 + (days.year.to_numpy() - 2020)
        data = [{"name": params["country"], "code": params["country"], "url": params["country"],
                 "gasDayStart": f"{d:%Y-%m-%d}", "gasInStorage": f"{v:.4f}", "workingGasVolume": "100.0",
                 "injection": "1.5", "withdrawal": "0.5", "full": f"{v:.2f}", "trend": "0.1", "status": "C",
                 "updatedAt": f"{d:%Y-%m-%d} 20:00:00", "info": []} for d, v in zip(days, level, strict=True)]
        return 200, json.dumps({"last_page": 1, "total": len(data), "dataset": "storage", "data": data}).encode()

    ag.download(first, last, directory=directory, key="k", pace_s=0, getter=getter, sleeper=lambda s: None)
    ag.build_store(first, last, directory=directory)


def test_load_current_sti_converts_pp_and_respects_as_of_and_staleness(tmp_path: Path) -> None:
    _agsi_store(tmp_path)
    now = pd.Timestamp("2024-03-20T12:00Z")
    expected = ag.storage_asof(ag.load_storage("EU4", directory=tmp_path), pd.DatetimeIndex([now]))
    sti = ee.load_current_sti(now, directory=tmp_path)
    assert sti is not None and sti == pytest.approx(float(expected["sti_pp"].iloc[0]) / 100)
    assert ee.load_current_sti(pd.Timestamp("2024-06-01T12:00Z"), directory=tmp_path) is None     # stale > 4 d
    assert ee.load_current_sti(now, directory=tmp_path / "missing") is None                     # no table


# =====================================================================================================================
# Signal log, publish, restart state
# =====================================================================================================================
def test_signal_log_round_trip_is_atomic(tmp_path: Path) -> None:
    log = ee.SignalLog(tmp_path / "signals_log.json")
    assert log.read() == []
    first = make_engine().process_remit_event(outage(), current_sti=None)
    second = make_engine().process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=-0.15)
    assert first is not None and second is not None
    assert log.append([first]) == 1 and log.append([second]) == 1 and log.append([]) == 0
    assert log.read() == [first, second]
    payload = json.loads(log.path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1 and len(payload["signals"]) == 2
    assert not list(tmp_path.glob("*.tmp"))


def test_corrupt_signal_log_is_quarantined_not_overwritten(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    log = ee.SignalLog(tmp_path / "signals_log.json")
    log.path.write_text("{kaputt", encoding="utf-8")
    with pytest.raises(ee.SignalLogError):
        log.read()
    signal = make_engine().process_remit_event(outage(), current_sti=None)
    assert signal is not None
    assert log.append([signal]) == 1
    quarantined = list(tmp_path.glob("signals_log.json.corrupt-*"))
    assert len(quarantined) == 1 and quarantined[0].read_text(encoding="utf-8") == "{kaputt"
    assert log.read() == [signal] and "beschädigt" in caplog.text
    log.path.write_text(json.dumps({"schema_version": 2, "signals": []}), encoding="utf-8")
    with pytest.raises(ee.SignalLogError, match="Schema"):
        log.read()


class RecordingSink:
    def __init__(self) -> None:
        self.signals: list[ee.TradeSignal] = []

    def dispatch(self, signal: ee.TradeSignal) -> None:
        self.signals.append(signal)


def test_publish_logs_then_alerts_and_alerts_even_if_the_log_fails(tmp_path: Path) -> None:
    signal = make_engine().process_remit_event(outage(), current_sti=None)
    assert signal is not None
    sink = RecordingSink()
    log = ee.SignalLog(tmp_path / "signals_log.json")
    assert ee.publish([signal], log=log, sink=sink) == 1
    assert log.read() == [signal] and sink.signals == [signal]
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    sink2 = RecordingSink()
    assert ee.publish([signal], log=ee.SignalLog(blocked / "signals_log.json"), sink=sink2) == 1
    assert sink2.signals == [signal]


def test_restart_restores_dedupe_cooldown_and_regime_from_the_log() -> None:
    engine = make_engine()
    signals = [engine.process_storage_regime(-0.172), engine.process_remit_event(outage(), None),
               engine.process_ais_discrepancy("NL_GATE", -2.1, 300.0, vessel_ref=111)]
    restarted = make_engine(NOW + pd.Timedelta(minutes=1))
    restarted.seed_from_signals([s for s in signals if s is not None])
    assert restarted.regime == "deficit" and restarted.process_storage_regime(-0.16) is None
    assert restarted.process_remit_event(outage(), None) is None
    assert restarted.process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=0.0, vessel_ref=111) is None


# =====================================================================================================================
# Live follower and replay
# =====================================================================================================================
def test_jsonl_follower_starts_at_the_end_buffers_partial_lines_and_survives_rewrites(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    path.write_text('{"old": 1}\n', encoding="utf-8")
    follower = ee.JsonlFollower(path)
    assert follower.poll() == []
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"a": 1}\nnot json\n[1, 2]\n{"b": ')
    assert follower.poll() == [{"a": 1}]
    with path.open("a", encoding="utf-8") as handle:
        handle.write('2}\n')
    assert follower.poll() == [{"b": 2}]
    path.write_text('{"c": 3}\n', encoding="utf-8")                      # rewritten, shorter
    assert follower.poll() == [{"c": 3}]
    assert ee.JsonlFollower(tmp_path / "missing.jsonl").poll() == []
    assert ee.JsonlFollower(path, from_start=True).poll() == [{"c": 3}]


def test_follow_loop_turns_new_primary_records_into_logged_and_alerted_signals(tmp_path: Path) -> None:
    primary = tmp_path / "primary_umm_nordpool.jsonl"
    v1 = _primary_record("07b66bd4_v1")
    published = pd.Timestamp(v1["publication_timestamp_primary"])
    engine = ee.EventEngine(clock=lambda: published + pd.Timedelta(seconds=3), kill_switch=lambda: False)
    log, sink = ee.SignalLog(tmp_path / "signals_log.json"), RecordingSink()
    waits: list[float] = []

    def sleeper(seconds: float) -> None:            # the poller appends while the loop sleeps
        waits.append(seconds)
        with primary.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(v1) + "\n" + json.dumps({"schema_version": 1, "units": []}) + "\n")

    published_n = ee.run_remit_follow([primary], engine, log=log, sink=sink, interval_s=2.0, max_cycles=2,
                                      sti_loader=lambda: -0.172, sleeper=sleeper)
    assert published_n == 2 and waits == [2.0]
    kinds = [(s.trigger_source, s.action) for s in sink.signals]
    assert kinds == [("STORAGE_REGIME", "NEUTRAL"), ("REMIT_FASTPATH", "BUY")]
    assert [s.signal_id for s in log.read()] == [s.signal_id for s in sink.signals]


def test_replay_decides_each_record_at_its_arrival(tmp_path: Path) -> None:
    path = tmp_path / "primary.jsonl"
    names = ["6277331e_v6", "07b66bd4_v1", "07b66bd4_v2", "8784de6c_v1"]
    records = []
    for name in names:
        record = _primary_record(name)
        record["fetched_at_utc"] = (pd.Timestamp(record["publication_timestamp_primary"])
                                    + pd.Timedelta(seconds=30)).isoformat()
        records.append(record)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    signals = ee.replay_remit(path, sti=None)
    assert [(s.action, s.target_instrument) for s in signals] == [("BUY", "NORDIC_POWER_BASE")]
    assert pd.Timestamp(signals[0].timestamp) == pd.Timestamp(records[1]["fetched_at_utc"])


def test_primary_record_uses_the_concurrent_peak_not_the_sum_of_periods() -> None:
    record = _primary_record("07b66bd4_v1")
    unit = record["units"][0]
    start, end = pd.Timestamp(unit["periods"][0][0]), pd.Timestamp(unit["periods"][0][1])
    mid = start + (end - start) / 2
    unit["periods"] = [[start.isoformat(), mid.isoformat(), 300.0, 1_300.0, None],
                       [mid.isoformat(), end.isoformat(), 300.0, 1_300.0, None]]
    clock = Clock(pd.Timestamp(record["publication_timestamp_primary"]))
    engine = ee.EventEngine(clock=clock, kill_switch=lambda: False)
    assert engine.process_remit_event(record, None) is None                  # 2 × 300 MW in sequence: peak 300 MW
    assert "300 MW < 500 MW" in engine.last_decision
    event = ee.normalize_outage_event(record)
    assert event.energy_mwh == pytest.approx(300.0 * (end - start) / pd.Timedelta(hours=1))


def test_replay_of_backfill_records_decides_at_publication_plus_one_poll(tmp_path: Path) -> None:
    record = _primary_record("07b66bd4_v1", fetched=pd.Timestamp("2026-10-01T07:32:12Z"))   # backfill run, days later
    live = dict(record)
    record["channel"] = c.CHANNEL_NORDPOOL_BACKFILL
    published = pd.Timestamp(record["publication_timestamp_primary"])
    assert ee.replay_decision_time(record) == published + pd.Timedelta(seconds=60)
    assert ee.replay_decision_time(live) == pd.Timestamp("2026-10-01T07:32:12Z")         # live log: measured arrival
    assert ee.replay_decision_time({"publication_timestamp_primary": published.isoformat()}, poll_delay_s=5) == \
        published + pd.Timedelta(seconds=5)
    with pytest.raises(ee.SignalInputError):
        ee.replay_decision_time({})
    path = tmp_path / "backfill.jsonl"
    path.write_text(json.dumps(record) + "\n" + json.dumps(live) + "\n", encoding="utf-8")
    signals = ee.replay_remit(path)
    assert len(signals) == 1 and pd.Timestamp(signals[0].timestamp) == published + pd.Timedelta(seconds=60)
    assert signals[0].confidence_score == pytest.approx((0.5 + 0.5 * 1_100 / 1_500) * 0.5 ** (60 / 300), abs=1e-6)
