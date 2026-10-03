"""Module 6 - global LNG macro arbitrage & mid-voyage pivot engine (src/macro/*, src/signals/macro_engine.py, §4v).

Offline. Synthetic AIS tracks only (dead reckoning along great circles, one report per 30 min, static reports every
6 h). No price, no return, no network, no trial-log contact.

v2.2 (§4x): the live recorder's 60-s cadence against the 10-min memory bucket - a Härtetest that provokes the v1
floating-storage state leak (30 events / 6 spreads in v1, 1 / 1 now) and bit-identity of 60-s streams with their 10-min
view (aligned subsample and ``thin_positions``, jitter, spikes, missing SOG / position).

Mission acceptance tests (Teil 4):
    1. noise rejection - a laden carrier on the Cape route dodges a storm for 4 h (COG −40°, and the worst case: 4 h
       straight towards NW Europe) and returns → no signal;
    2. arbitrage pivot - COG turns steadily over 12 h from the Cape route to NW Europe, the ETA mismatch explodes →
       ``SELL TTF_PROMPT, BUY JKM_PROMPT``;
    3. floating storage - SOG drops from 17 to 9 kn for 36 h mid-Atlantic, TTF curve in contango →
       ``SELL TTF_PROMPT, BUY TTF_NEXT_MONTH``.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.data.ais_ship_tracker import AisPosition, AisRecord, AisStatic
from src.data.lng_terminal_registry import TERMINALS_BY_ID, VESSEL_CLASSES, lng_m3_to_gwh
from src.macro import pivot_detector as pdx
from src.macro import trajectory_math as tm
from src.signals import event_engine as ee
from src.signals import macro_engine as me

ROOT = Path(__file__).resolve().parents[1]
MMSI = 538_009_999
OTHER = 538_008_888
T0 = pd.Timestamp("2026-09-28T00:00:00Z")
START = (20.0, -45.0)                     # mid-Atlantic, ≈ 1 100 nm from the nearest port reference
CAPE = tm.HUBS_BY_ID[tm.HUB_CAPE].position
NWE = tm.HUBS_BY_ID[tm.HUB_NW_EUROPE].position
TOKYO = tm.HUBS_BY_ID[tm.HUB_EAST_ASIA].position
STI_NORMAL = 0.02
MODERN = {c.name: c for c in VESSEL_CLASSES}["modern"]
FROZEN_DETECTOR_SHA256 = "0b2446b45e60f68e192235eacb8c7ba590a12aca76f0cbde355cd07bd1f3e54c"
FROZEN_ENGINE_SHA256 = "c59f94761acc0b4a35185c26db7429a47cceb64f6620f75f1d1897ba4e81168f"
FROZEN_HUB_SHA256 = "fe57cbe24d972306f2eaa135d615252188e6c7ca75661e5d58d96a77b386998b"
FROZEN_EVENT_ENGINE_SHA256 = "069e404485cf05cf165318441a73024d5afa27aad585525f71a1c4e87c62b84d"   # module 5, unchanged

Course = Callable[[float, float, float], float]


# =====================================================================================================================
# Synthetic AIS
# =====================================================================================================================
def toward(point: tuple[float, float]) -> Course:
    """Steer for a point (great-circle bearing recomputed at every report)."""
    return lambda lat, lon, _h: tm.initial_bearing_deg(lat, lon, point[0], point[1])


def offset(course: Course, delta_deg: float) -> Course:
    return lambda lat, lon, h: (course(lat, lon, h) + delta_deg) % 360.0


def rotate(start: Course, end: Course, hours: float) -> Course:
    """Turn steadily (shortest way) from ``start`` to ``end`` over ``hours``."""
    def course(lat: float, lon: float, h: float) -> float:
        a, b = start(lat, lon, h), end(lat, lon, h)
        return (a + ((b - a + 180.0) % 360.0 - 180.0) * min(1.0, h / hours)) % 360.0
    return course


@dataclass(frozen=True)
class Leg:
    hours: float
    sog: float
    course: Course


def voyage(legs: Sequence[Leg], *, start: tuple[float, float] = START, t0: pd.Timestamp = T0, step_min: int = 30,
           mmsi: int = MMSI) -> list[AisPosition]:
    lat, lon = start
    t = t0
    out: list[AisPosition] = []
    for leg in legs:
        for k in range(int(leg.hours * 60 / step_min)):
            cog = leg.course(lat, lon, k * step_min / 60.0)
            out.append(AisPosition(mmsi, 1, t, None, lat, lon, leg.sog, round(cog, 1), None, 0, "TEST LNG", "test"))
            lat, lon = tm.destination_point(lat, lon, cog, leg.sog * step_min / 60.0)
            t = t + pd.Timedelta(minutes=step_min)
    return out


def declared_eta(*, start: tuple[float, float] = START, sog: float = 17.0, t0: pd.Timestamp = T0) -> pd.Timestamp:
    """The voyage plan the crew declared at t0: Cape route to Tokyo Bay at service speed."""
    return t0 + pd.Timedelta(hours=tm.route_distance_nm(start[0], start[1], [CAPE, TOKYO]) / sog)


ETA = declared_eta()


def statics(*, hours: int = 120, every_h: int = 6, draught: float | None = 11.4, eta: pd.Timestamp | None = ETA,
            mmsi: int = MMSI, dims: tuple[int, int] = (250, 45), ship_type: int | None = 84,
            t0: pd.Timestamp = T0, name: str = "TEST LNG") -> list[AisStatic]:
    """Type-5 reports (heartbeat) - modern class (LOA 295 m), laden 11.4 m, destination Japan."""
    return [AisStatic(mmsi, 5, t0 + pd.Timedelta(hours=h) - pd.Timedelta(seconds=1), None, 9_900_001, "CALL", name,
                      ship_type, dims[0], dims[1], 20, 26, draught, "JP FTT", None, eta, "test")
            for h in range(0, hours, every_h)]


def contango(*, spread: float = 1.4, days: int = 6, t0: pd.Timestamp = T0) -> list[pdx.CalendarSpreadQuote]:
    """TTF M1 / M+1 settlements, published daily 18:00 UTC."""
    return [pdx.CalendarSpreadQuote(t0 + pd.Timedelta(days=d) - pd.Timedelta(hours=6), 31.0, 31.0 + spread, "test")
            for d in range(days)]


STORM_LEGS = [Leg(48, 17, toward(CAPE)), Leg(4, 14, offset(toward(CAPE), -40.0)), Leg(20, 17, toward(CAPE))]
STORM_TO_EUROPE_LEGS = [Leg(48, 17, toward(CAPE)), Leg(4, 14, toward(NWE)), Leg(20, 17, toward(CAPE))]
PIVOT_LEGS = [Leg(48, 17, toward(CAPE)), Leg(12, 17, rotate(toward(CAPE), toward(NWE), 12)),
              Leg(12, 17, toward(NWE))]
FLOATING_LEGS = [Leg(24, 17, toward(CAPE)), Leg(36, 9, toward(CAPE))]


def run(legs: Sequence[Leg], *, quotes: Sequence[pdx.CalendarSpreadQuote] | None = None,
        sti: float | None = STI_NORMAL, start: tuple[float, float] = START, extra: Sequence[AisRecord] = (),
        until: pd.Timestamp | None = None, kill_switch: bool = False, **static_kwargs: Any) -> me.SimulationResult:
    records: list[AisRecord] = [*statics(**static_kwargs), *voyage(legs, start=start), *extra]
    return me.simulate(records, lng_fleet={MMSI}, curve_quotes=contango() if quotes is None else quotes,
                       current_sti=sti, until=until, kill_switch=lambda: kill_switch)


def hours_after_t0(ts: pd.Timestamp) -> float:
    return float((ts - T0) / pd.Timedelta(hours=1))


def sorted_stream(records: Sequence[AisRecord]) -> list[AisRecord]:
    return sorted(records, key=lambda r: (r.received_at_utc, 0 if isinstance(r, AisStatic) else 1))


# =====================================================================================================================
# Mission acceptance tests
# =====================================================================================================================
@pytest.mark.parametrize("legs", [STORM_LEGS, STORM_TO_EUROPE_LEGS], ids=["cog_minus_40deg", "4h_towards_europe"])
def test_1_storm_detour_of_4h_is_rejected_as_noise(legs: list[Leg]) -> None:
    result = run(legs)
    assert result.events == () and result.signals == ()
    assert result.stats.pivots == 0 and result.stats.floating == 0
    # the rejection happens at the window-persistence test - every earlier gate (coverage, laden, scope, baseline,
    # geometry) was passed, so "no signal" is not an artefact of missing data
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI})
    reasons: list[str] = []
    for record in sorted_stream([*statics(), *voyage(legs)]):
        analyzer.ingest(record)
        if isinstance(record, AisPosition) and 48 <= hours_after_t0(record.received_at_utc) <= 60:
            reasons.append(analyzer.last_decision)
    assert reasons and all("Fenster nur" in r and "Europa-Kurs" in r for r in reasons)
    shares = [float(r.split("Fenster nur ")[1].split("%")[0]) for r in reasons]
    assert max(shares) <= 100 * 4.5 / 12                          # at most the storm hours of the 12 h window


def test_2_steady_12h_turn_to_europe_with_exploding_eta_mismatch_triggers_jkm_ttf_spread() -> None:
    result = run(PIVOT_LEGS)
    assert len(result.events) == 1 and len(result.signals) == 1
    event = result.events[0]
    assert isinstance(event, pdx.PivotEvent)
    assert event.origin_route == tm.ROUTE_ASIA_VIA_CAPE and event.target_region == "NW_EUROPE"
    assert 48 + 9 <= hours_after_t0(event.detected_at_utc) <= 48 + 24        # after the turn, within its persistence
    assert event.eta_growth_h >= pdx.SPEC.eta_growth_min_h                     # the ETA mismatch "explodes" …
    assert event.eta_mismatch_h > 10.0 and abs(event.eta_mismatch_start_h) < 3.0   # … from ≈ on-plan
    assert event.course_change_deg > 60.0 and event.window_target_share >= 0.75
    spread = result.signals[0]
    assert spread.action == "SELL TTF_PROMPT, BUY JKM_PROMPT"
    assert spread.reasoning.startswith("Global supply reallocation: Mid-voyage pivot to NW Europe detected")
    assert spread.trigger_source == "MACRO_PIVOT" and not spread.risk_gated
    assert [(leg.action, leg.target_instrument) for leg in spread.legs] == [("SELL", "TTF_PROMPT"),
                                                                             ("BUY", "JKM_PROMPT")]
    assert all(leg.event_ref == event.event_ref and leg.trigger_source == "MACRO_PIVOT" for leg in spread.legs)
    assert spread.volume_mwh == pytest.approx(lng_m3_to_gwh(MODERN.nominal_capacity_m3) * 1_000.0, abs=1e-3)
    assert 0.0 < spread.confidence_score <= 1.0


def test_3_sog_drop_17_to_9kn_for_36h_mid_atlantic_in_contango_triggers_calendar_spread() -> None:
    result = run(FLOATING_LEGS)
    assert len(result.events) == 1 and len(result.signals) == 1
    event = result.events[0]
    assert isinstance(event, pdx.SlowSteamingEvent)
    assert hours_after_t0(event.onset_utc) == pytest.approx(24.0)
    assert 24.0 < event.duration_h <= 25.0                                  # first report after > 24 h
    assert event.max_sog_kn < 11.0 and event.min_port_distance_nm >= 200.0 and not event.onset_truncated
    assert event.curve.spread_eur_mwh > 0
    spread = result.signals[0]
    assert spread.action == "SELL TTF_PROMPT, BUY TTF_NEXT_MONTH"
    assert spread.reasoning.startswith("Floating storage accumulation detected (SOG < 11kn)")
    assert spread.trigger_source == "MACRO_FLOATING_STORAGE" and not spread.risk_gated
    assert [(leg.action, leg.target_instrument) for leg in spread.legs] == [("SELL", "TTF_PROMPT"),
                                                                             ("BUY", "TTF_NEXT_MONTH")]


# =====================================================================================================================
# Trajectory math
# =====================================================================================================================
def test_haversine_known_distances_and_symmetry() -> None:
    one_degree = 2 * math.pi * tm.EARTH_RADIUS_NM / 360.0
    assert tm.haversine_nm(0, 0, 0, 1) == pytest.approx(one_degree) == pytest.approx(60.04, abs=0.01)
    assert tm.haversine_nm(-90, 0, 90, 0) == pytest.approx(math.pi * tm.EARTH_RADIUS_NM)
    assert tm.haversine_nm(10, 20, -10, -160) == pytest.approx(math.pi * tm.EARTH_RADIUS_NM)          # antipodes
    assert tm.haversine_nm(51.97, 4.07, 29.74, -93.87) == pytest.approx(tm.haversine_nm(29.74, -93.87, 51.97, 4.07))
    assert tm.haversine_nm(12.3, 45.6, 12.3, 45.6) == 0.0


def test_initial_bearing_cardinal_directions_and_range() -> None:
    assert tm.initial_bearing_deg(0, 0, 0, 1) == pytest.approx(90.0)
    assert tm.initial_bearing_deg(0, 0, 1, 0) == pytest.approx(0.0)
    assert tm.initial_bearing_deg(0, 0, 0, -1) == pytest.approx(270.0)
    assert tm.initial_bearing_deg(0, 0, -1, 0) == pytest.approx(180.0)
    assert tm.initial_bearing_deg(0, 0, 1, 1) == pytest.approx(44.9956, abs=1e-3)
    rng = np.random.default_rng(7)
    lats, lons = rng.uniform(-80, 80, 200), rng.uniform(-180, 180, 200)
    values = tm.initial_bearing_deg_array(lats[:-1], lons[:-1], lats[1:], lons[1:])
    assert np.all((values >= 0.0) & (values < 360.0))


def test_vectorised_functions_equal_the_scalar_versions() -> None:
    rng = np.random.default_rng(11)
    lat1, lon1 = rng.uniform(-70, 70, 50), rng.uniform(-180, 180, 50)
    lat2, lon2 = rng.uniform(-70, 70, 50), rng.uniform(-180, 180, 50)
    distances = tm.haversine_nm_array(lat1, lon1, lat2, lon2)
    bearings = tm.initial_bearing_deg_array(lat1, lon1, lat2, lon2)
    for i in range(50):
        assert distances[i] == pytest.approx(tm.haversine_nm(lat1[i], lon1[i], lat2[i], lon2[i]), rel=1e-12)
        assert bearings[i] == pytest.approx(tm.initial_bearing_deg(lat1[i], lon1[i], lat2[i], lon2[i]), abs=1e-9)
    assert tm.haversine_nm_array(0.0, 0.0, 0.0, 1.0).shape == (1,)                # scalars → 1-d
    assert tm.haversine_nm_array(np.zeros((3, 1)), 0.0, 0.0, np.arange(4.0)).shape == (3, 4)   # broadcasting


def test_destination_point_round_trip() -> None:
    lat, lon = tm.destination_point(20.0, -45.0, 132.0, 500.0)
    assert tm.haversine_nm(20.0, -45.0, lat, lon) == pytest.approx(500.0, rel=1e-9)
    assert tm.initial_bearing_deg(20.0, -45.0, lat, lon) == pytest.approx(132.0, abs=1e-6)
    lat, lon = tm.destination_point(0.0, 179.5, 90.0, 60.0)
    assert -180.0 <= lon < 180.0 and lon == pytest.approx(-179.5, abs=0.01)        # antimeridian wrap


def test_angles_are_circular() -> None:
    assert tm.angular_difference_deg(350, 10) == pytest.approx(20.0)
    assert tm.angular_difference_deg(0, 180) == pytest.approx(180.0)
    assert tm.angular_difference_deg(-30, 330) == pytest.approx(0.0)
    mean, resultant = tm.circular_mean_deg([350.0, 10.0])
    assert min(mean, 360.0 - mean) == pytest.approx(0.0, abs=1e-9) and resultant == pytest.approx(math.cos(math.radians(10)))
    assert tm.angular_difference_deg_array([350.0, 90.0], [10.0, 270.0]).tolist() == pytest.approx([20.0, 180.0])
    with pytest.raises(tm.TrajectoryMathError):
        tm.circular_mean_deg([])


def test_calculate_eta_mismatch() -> None:
    now = pd.Timestamp("2026-10-01T00:00:00Z")
    lon_170nm = 170.0 / (2 * math.pi * tm.EARTH_RADIUS_NM / 360.0)            # 170 nm due east on the equator
    late = tm.calculate_eta_mismatch(0.0, 0.0, 17.0, 0.0, lon_170nm, now + pd.Timedelta(hours=8), now=now)
    early = tm.calculate_eta_mismatch(0.0, 0.0, 17.0, 0.0, lon_170nm, now + pd.Timedelta(hours=12), now=now)
    assert late == pytest.approx(2.0) and early == pytest.approx(-2.0)        # 10 h to go vs. 8 h / 12 h declared
    via = tm.calculate_eta_mismatch(20, -45, 17, *TOKYO, now, now=now, via=[CAPE])
    assert via == pytest.approx(tm.route_distance_nm(20, -45, [CAPE, TOKYO]) / 17.0)
    assert tm.calculate_eta_mismatch(0, 0, 0.2, 0, 1, now, now=now) == math.inf      # not under way
    assert tm.calculate_eta_mismatch(0, 1, 0.0, 0, 1, now - pd.Timedelta(hours=3), now=now) == pytest.approx(3.0)
    assert isinstance(datetime(2026, 1, 1), datetime)
    with pytest.raises(tm.TrajectoryMathError):
        tm.calculate_eta_mismatch(0, 0, 17, 0, 1, datetime(2026, 10, 1), now=now)             # naive ETA
    with pytest.raises(tm.TrajectoryMathError):
        tm.calculate_eta_mismatch(0, 0, -1.0, 0, 1, now, now=now)
    with pytest.raises(tm.TrajectoryMathError):
        tm.calculate_eta_mismatch(0, 0, 17, 0, 1, now, now=pd.NaT)  # type: ignore[arg-type]


@pytest.mark.parametrize("args", [(91.0, 0.0, 0.0, 0.0), (0.0, 181.0, 0.0, 0.0), (math.nan, 0.0, 0.0, 0.0),
                                  (0.0, 0.0, math.inf, 0.0), (True, 0.0, 0.0, 0.0)])
def test_geometry_rejects_invalid_coordinates(args: tuple[float, float, float, float]) -> None:
    with pytest.raises(tm.TrajectoryMathError):
        tm.haversine_nm(*args)
    with pytest.raises(tm.TrajectoryMathError):
        tm.initial_bearing_deg(*args)


def test_hub_registry_is_frozen_and_bound_to_the_terminal_registry() -> None:
    assert tm.hub_registry_sha256() == FROZEN_HUB_SHA256 == pdx.SPEC.hub_registry_sha256
    gate = TERMINALS_BY_ID["NL_GATE"].centroid
    assert NWE == pytest.approx(gate, abs=1e-4)
    assert {h.hub_id for h in tm.HUBS} == {"US_GULF", "NW_EUROPE", "EAST_ASIA", "CAPE_OF_GOOD_HOPE", "PANAMA_CANAL"}
    assert tm.ROUTES_BY_ID[tm.ROUTE_ASIA_VIA_CAPE].next_point == CAPE
    assert tm.ROUTES_BY_ID[tm.ROUTE_NWE_DIRECT].next_point == NWE
    distance, port = tm.nearest_port_nm(29.743, -93.870)
    assert distance == pytest.approx(0.0, abs=1e-6) and port.port_id == "US_GULF"
    distance, _ = tm.nearest_port_nm(*START)
    assert distance > 1_000.0


# =====================================================================================================================
# Detector: classification, eligibility, scope
# =====================================================================================================================
def test_classify_courses_needs_tolerance_and_margin() -> None:
    classes = pdx.classify_courses([130.0, 40.0, 85.0, 160.0, 70.0], 130.0, 40.0)
    assert classes.tolist() == [pdx.COURSE_ORIGIN, pdx.COURSE_TARGET, pdx.COURSE_OTHER, pdx.COURSE_ORIGIN,
                                pdx.COURSE_TARGET]
    # bearings only 30° apart: nothing is separable by the 20° margin inside a 35° tolerance band around both
    assert pdx.classify_courses([60.0, 75.0, 90.0], 90.0, 60.0).tolist() == [pdx.COURSE_TARGET, pdx.COURSE_OTHER,
                                                                              pdx.COURSE_ORIGIN]


@pytest.mark.parametrize(("point", "inside"), [
    (START, True), ((29.0, -93.0), True), ((50.0, -10.0), True), ((-30.0, 0.0), True),
    ((38.0, 15.0), False),                    # Mediterranean (Tyrrhenian Sea)
    ((10.0, -90.0), False),                   # Pacific off Central America
    ((-10.0, -85.0), False),                  # Pacific off Peru
    ((-30.0, 60.0), False),                   # Indian Ocean
    ((35.0, 140.0), False),                   # Japan
])
def test_scope_is_the_atlantic_basin(point: tuple[float, float], inside: bool) -> None:
    assert pdx.SPEC.in_scope(*point) is inside


def test_laden_thresholds_are_class_priors() -> None:
    assert pdx.SPEC.laden_threshold_m(MODERN) == pytest.approx(9.3 + 0.5 * MODERN.draught_range_m)
    small = {c.name: c for c in VESSEL_CLASSES}["small_scale"]
    assert pdx.SPEC.laden_threshold_m(small) is None


@pytest.mark.parametrize(("kwargs", "reason"), [
    ({"draught": 9.4}, "Ballastfahrt"),
    ({"draught": None}, "Tiefgang unbekannt"),
    ({"dims": (150, 30)}, "keine Hochsee-LNG-Klasse"),
    ({"ship_type": 70}, "kein Tanker"),
])
def test_ineligible_vessels_never_signal(kwargs: dict[str, Any], reason: str) -> None:
    for legs in (PIVOT_LEGS, FLOATING_LEGS):
        assert run(legs, **kwargs).events == ()
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI})
    for record in sorted_stream([*statics(**kwargs), *voyage(PIVOT_LEGS)]):
        analyzer.ingest(record)
    assert reason in analyzer.last_decision


def test_registered_fsru_is_excluded_by_mmsi() -> None:
    fsru_mmsi = 257_344_000                                                       # Höegh Esperanza
    records: list[AisRecord] = [*statics(mmsi=fsru_mmsi), *voyage(FLOATING_LEGS, mmsi=fsru_mmsi)]
    assert me.simulate(records, lng_fleet={fsru_mmsi}, curve_quotes=contango(), current_sti=STI_NORMAL).events == ()


def test_vessels_outside_the_fleet_universe_are_ignored() -> None:
    result = me.simulate([*statics(), *voyage(PIVOT_LEGS)], lng_fleet={OTHER}, curve_quotes=contango(),
                         current_sti=STI_NORMAL)
    assert result.events == () and result.stats.not_in_fleet > 0 and result.stats.accepted == 0
    with pytest.raises(pdx.MacroInputError):
        pdx.LngTrajectoryAnalyzer(lng_fleet=set())


def test_stale_static_data_is_not_used() -> None:
    result = run(PIVOT_LEGS, hours=1)                            # one type-5 report at t0, then silence (> 48 h)
    assert result.events == ()


# =====================================================================================================================
# Detector: pivot edge cases
# =====================================================================================================================
def test_vessel_bound_for_europe_from_the_start_is_no_pivot() -> None:
    assert run([Leg(72, 17, toward(NWE))]).events == ()


def test_pivot_needs_a_declared_eta() -> None:
    result = run(PIVOT_LEGS, eta=None)
    assert result.events == ()


@pytest.mark.parametrize("asia_hours", [8, 12])
def test_pivot_needs_a_sustained_asia_bound_baseline(asia_hours: int) -> None:
    # a baseline must span ≥ 18 h with ≥ 75 % on the Asia route - 8 or 12 h of Asia course are not a voyage plan
    assert run([Leg(asia_hours, 17, toward(CAPE)), Leg(48, 17, toward(NWE))]).events == ()


def test_pivot_needs_baseline_coverage() -> None:
    records = [r for r in voyage(PIVOT_LEGS) if hours_after_t0(r.received_at_utc) >= 40]    # tracking starts late
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI})
    reasons: list[str] = []
    for record in sorted_stream([*statics(), *records]):
        assert analyzer.ingest(record) == []
        reasons.append(analyzer.last_decision)
    assert any("Pivot-Basis: Spanne" in r for r in reasons)


def test_pivot_needs_the_eta_mismatch_to_grow() -> None:
    # in open-ocean geometry (bearings ≥ 90° apart) a Europe course always loses ≥ 6 h against the plan; the gate binds
    # near the 60° separation limit - here it is exercised by a stricter threshold on the same track
    strict = dataclasses.replace(pdx.SPEC, eta_growth_min_h=20.0)
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI}, spec=strict)
    reasons: list[str] = []
    for record in sorted_stream([*statics(), *voyage(PIVOT_LEGS)]):
        assert analyzer.ingest(record) == []
        reasons.append(analyzer.last_decision)
    assert any("ETA-Mismatch wächst nur" in r for r in reasons)


def test_pivot_is_signalled_once_per_cooldown() -> None:
    legs = [*PIVOT_LEGS, Leg(48, 17, toward(NWE))]
    result = run(legs)
    assert [type(e) for e in result.events] == [pdx.PivotEvent]


def test_report_gap_inside_the_window_blocks_the_pivot() -> None:
    records = [r for r in voyage(PIVOT_LEGS) if not 58 <= hours_after_t0(r.received_at_utc) <= 65]
    result = me.simulate([*statics(), *records], lng_fleet={MMSI}, curve_quotes=contango(), current_sti=STI_NORMAL)
    assert all(hours_after_t0(e.detected_at_utc) > 65 for e in result.events)  # nothing decided across the gap


def test_turn_via_panama_route_is_recognised() -> None:
    start = (22.0, -70.0)                                           # north of Hispaniola, bound for Panama
    panama = tm.HUBS_BY_ID[tm.HUB_PANAMA].position
    legs = [Leg(48, 17, toward(panama)), Leg(12, 17, rotate(toward(panama), toward(NWE), 12)),
            Leg(12, 17, toward(NWE))]
    eta = start_eta = pd.Timestamp(T0 + pd.Timedelta(hours=tm.route_distance_nm(*start, [panama, TOKYO]) / 17.0))
    assert eta == start_eta
    result = run(legs, start=start, eta=eta)
    pivots = [e for e in result.events if isinstance(e, pdx.PivotEvent)]
    assert len(pivots) == 1 and pivots[0].origin_route == tm.ROUTE_ASIA_VIA_PANAMA


# =====================================================================================================================
# Detector: floating storage edge cases
# =====================================================================================================================
@pytest.mark.parametrize(("quotes", "expected"), [
    (contango(spread=-0.8), "kein Contango"),                                               # backwardation
    (contango(spread=0.0), "kein Contango"),                                                # flat ≠ contango
    ([], "unbekannt oder veraltet"),                                                        # no curve
    ([pdx.CalendarSpreadQuote(T0 - pd.Timedelta(days=5), 31.0, 32.4)], "unbekannt oder veraltet"),   # stale
    ([pdx.CalendarSpreadQuote(T0 + pd.Timedelta(days=4), 31.0, 32.4)], "unbekannt oder veraltet"),   # future only
])
def test_floating_storage_needs_a_known_contango_curve(quotes: list[pdx.CalendarSpreadQuote], expected: str) -> None:
    assert run(FLOATING_LEGS, quotes=quotes).events == ()
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI})
    for quote in quotes:
        analyzer.update_curve(quote)
    for record in sorted_stream([*statics(), *voyage(FLOATING_LEGS)]):
        analyzer.ingest(record)
    assert expected in analyzer.last_decision


def test_long_replay_feeds_the_curve_incrementally() -> None:
    # 200 daily settlements, most of them after the event: the analyzer keeps only the newest 64 quotes, so a replay
    # that loaded the whole curve up front would have lost the quotes the decision needs
    quotes = [pdx.CalendarSpreadQuote(T0 + pd.Timedelta(days=d) - pd.Timedelta(hours=6), 31.0, 32.4)
              for d in range(-2, 198)]
    assert len(run(FLOATING_LEGS, quotes=quotes).events) == 1


def test_slow_steaming_near_a_port_is_waiting_not_storage() -> None:
    near_sabine = (28.2, -93.6)                                             # ≈ 95 nm off Sabine Pass
    legs = [Leg(24, 17, offset(toward(near_sabine), 0.0)), Leg(36, 2, toward(near_sabine))]
    result = run(legs, start=(27.0, -91.0))
    assert not any(isinstance(e, pdx.SlowSteamingEvent) for e in result.events)


def test_slow_steaming_of_24h_or_less_is_no_event() -> None:
    assert run([Leg(24, 17, toward(CAPE)), Leg(24, 9, toward(CAPE)), Leg(12, 17, toward(CAPE))]).events == ()


def test_report_gap_inside_the_slow_run_blocks_the_event() -> None:
    records = [r for r in voyage(FLOATING_LEGS) if not 30 <= hours_after_t0(r.received_at_utc) <= 37]
    result = me.simulate([*statics(), *records], lng_fleet={MMSI}, curve_quotes=contango(), current_sti=STI_NORMAL)
    assert result.events == ()


def test_floating_storage_is_signalled_once_per_run_and_rearmed_by_a_fast_report() -> None:
    legs = [Leg(24, 17, toward(CAPE)), Leg(30, 9, toward(CAPE)), Leg(2, 15, toward(CAPE)), Leg(30, 8, toward(CAPE))]
    result = run(legs, quotes=contango(days=8))
    floating = [e for e in result.events if isinstance(e, pdx.SlowSteamingEvent)]
    assert len(floating) == 2 and floating[0].onset_utc < floating[1].onset_utc


# =====================================================================================================================
# Memory management & causality
# =====================================================================================================================
def test_memory_per_vessel_is_bounded_by_time_and_bucket() -> None:
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI})
    for record in statics(hours=240, every_h=6):
        analyzer.ingest(record)
    for position in voyage([Leg(240, 17, toward(CAPE))], step_min=1):        # 10 days of 1-min reports
        analyzer.ingest(position)
    horizon = pdx.SPEC.memory_horizon_s / pdx.SPEC.memory_bucket_s
    assert analyzer.track_length(MMSI) <= horizon + 1 <= pdx.SPEC.memory_max_points_per_vessel
    oldest = analyzer.oldest_point_utc(MMSI)
    last = T0 + pd.Timedelta(hours=240) - pd.Timedelta(minutes=10)    # the last committed (bucket-opening) report
    assert oldest is not None and last - oldest <= pd.Timedelta(hours=48)
    assert analyzer.stats.thinned > 10_000 and analyzer.memory_points() == analyzer.track_length(MMSI)


def test_vessel_count_is_bounded_lru_and_silent_vessels_are_evicted() -> None:
    spec = dataclasses.replace(pdx.SPEC, memory_max_vessels=3)
    fleet = {MMSI + i for i in range(5)}
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet=fleet, spec=spec)
    for i, mmsi in enumerate(sorted(fleet)):
        analyzer.ingest(AisPosition(mmsi, 1, T0 + pd.Timedelta(minutes=i), None, 20.0, -45.0, 17.0, 130.0, None, 0,
                                    None, "test"))
    assert analyzer.tracked_vessels == 3 and analyzer.stats.evicted_capacity == 2
    assert analyzer.track_length(min(fleet)) == 0 and analyzer.track_length(max(fleet)) == 1
    later = T0 + pd.Timedelta(hours=49)
    analyzer.ingest(AisPosition(MMSI + 4, 1, later, None, 20.0, -45.0, 17.0, 130.0, None, 0, None, "test"))
    assert analyzer.tracked_vessels == 1 and analyzer.stats.evicted_stale == 3     # all three silent > 48 h
    assert analyzer.evict_stale(later + pd.Timedelta(hours=49)) == 1 and analyzer.tracked_vessels == 0


def test_records_after_the_decision_time_are_refused() -> None:
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI})
    record = voyage([Leg(1, 17, toward(CAPE))])[0]
    assert analyzer.ingest(record, now=record.received_at_utc - pd.Timedelta(seconds=1)) == []
    assert analyzer.stats.future == 1 and analyzer.track_length(MMSI) == 0
    with pytest.raises(pdx.MacroInputError):
        analyzer.ingest(record, now=pd.Timestamp("2026-09-28T00:00:00"))     # naive decision time


def test_out_of_order_positions_never_rewrite_history() -> None:
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI})
    first, second = voyage([Leg(2, 17, toward(CAPE))])[2:4]
    analyzer.ingest(second)
    analyzer.ingest(first)
    assert analyzer.stats.out_of_order == 1 and analyzer.track_length(MMSI) == 1


def test_curve_is_read_strictly_as_of() -> None:
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI})
    for quote in contango(days=3):
        analyzer.update_curve(quote)
    at = T0 + pd.Timedelta(hours=20)
    found = analyzer.curve_asof(at)
    assert found is not None and found.as_of_utc <= at and found.as_of_utc == T0 + pd.Timedelta(hours=18)
    assert analyzer.curve_asof(T0 - pd.Timedelta(hours=7)) is None
    with pytest.raises(pdx.MacroInputError):
        pdx.CalendarSpreadQuote(pd.Timestamp("2026-09-28"), 31.0, 32.0)               # naive
    with pytest.raises(pdx.MacroInputError):
        pdx.CalendarSpreadQuote(T0, math.nan, 32.0)


@pytest.mark.parametrize("legs", [PIVOT_LEGS, FLOATING_LEGS], ids=["pivot", "floating"])
def test_decisions_are_bit_identical_when_later_data_are_scrambled(legs: list[Leg]) -> None:
    clean = run(legs)
    assert clean.events
    cutoff = clean.events[0].detected_at_utc
    rng = np.random.default_rng(3)
    noise: list[AisRecord] = []
    for k in range(400):                     # garbage after the first decision: random positions, courses, speeds
        at = cutoff + pd.Timedelta(minutes=int(rng.integers(1, 3_000)))
        noise.append(AisPosition(MMSI, 1, at, None, float(rng.uniform(-50, 60)), float(rng.uniform(-90, 10)),
                                 float(rng.uniform(0, 25)), float(rng.uniform(0, 360)), None, 0, None, "noise"))
        if k % 50 == 0:
            noise.append(dataclasses.replace(statics()[0], received_at_utc=at, current_draft=7.0, eta_utc=None))
    flipped = pdx.CalendarSpreadQuote(cutoff + pd.Timedelta(minutes=1), 40.0, 20.0)     # curve flips after it
    perturbed = run(legs, extra=noise, quotes=[*contango(), flipped])
    truncated = run(legs, until=cutoff)
    assert [e for e in perturbed.events if e.detected_at_utc <= cutoff] == list(truncated.events) == [clean.events[0]]
    assert [s.to_record() for s in perturbed.signals[:1]] == [s.to_record() for s in truncated.signals]


# =====================================================================================================================
# v2.2 - 60-s live pings vs. the 10-min memory bucket (state leak of macro-pivot-v1, DOCUMENTATION.md §4w finding 1)
# =====================================================================================================================
REARM_LEGS = [Leg(24, 17, toward(CAPE)), Leg(30, 9, toward(CAPE)), Leg(2, 15, toward(CAPE)), Leg(30, 8, toward(CAPE))]
LONG_FLOATING_LEGS = [Leg(24, 17, toward(CAPE)), Leg(54, 9, toward(CAPE))]        # the run outlives the 48 h horizon


def minute_stream(legs: Sequence[Leg]) -> list[AisPosition]:
    """The live recorder's cadence (§4q): one report per 60 s, aligned to the 10-min grid at T0."""
    return voyage(legs, step_min=1)


def with_spikes(positions: Sequence[AisPosition], *, after_h: float, minute: int,
                sog: float = 11.6) -> list[AisPosition]:
    """One report ≥ 11 kn per hour at ``minute`` past the hour once ``after_h`` is reached (the rest unchanged)."""
    out: list[AisPosition] = []
    for position in positions:
        if hours_after_t0(position.received_at_utc) >= after_h and position.received_at_utc.minute == minute:
            position = dataclasses.replace(position, speed_over_ground=sog)
        out.append(position)
    return out


def simulate_positions(positions: Sequence[AisRecord], *,
                       quotes: Sequence[pdx.CalendarSpreadQuote] | None = None) -> me.SimulationResult:
    return me.simulate([*statics(), *positions], lng_fleet={MMSI}, curve_quotes=contango() if quotes is None else quotes,
                       current_sti=STI_NORMAL)


def signal_records(result: me.SimulationResult) -> list[dict[str, Any]]:
    return [s.to_record() for s in result.signals]


def test_haertetest_60s_pings_with_fast_spikes_inside_a_bucket_signal_floating_storage_exactly_once() -> None:
    """The v1 state leak, provoked hard: 54 h at 9 kn reported every 60 s, and once per hour a single 11.6 kn report at
    hh:04 (inside the bucket opened at hh:00), followed by 9 kn at hh:05.

    macro-pivot-v1 re-armed floating storage on every spike, the next report of the same bucket overwrote the spike in
    memory, the unbroken slow run was signalled again at every following report, and once the run's start had left the
    48 h horizon (> 72 h) each re-emission carried a new truncated onset → a new ``event_ref`` → a new spread every hour.
    v2.2 commits only the bucket-opening report, so the spikes never reach memory or state: one event, one spread,
    onset 24 h - bit-identical to the 10-min backtest view of the same stream.
    """
    minutes = with_spikes(minute_stream(LONG_FLOATING_LEGS), after_h=25.0, minute=4)
    spikes = [p for p in minutes if hours_after_t0(p.received_at_utc) > 24.0
              and (p.speed_over_ground or 0.0) >= pdx.SPEC.slow_sog_threshold_kn]
    assert len(spikes) >= 50 and all(p.received_at_utc.minute == 4 for p in spikes)
    live = simulate_positions(minutes)
    assert len(live.events) == 1 and len(live.signals) == 1 and live.stats.floating == 1
    event = live.events[0]
    assert isinstance(event, pdx.SlowSteamingEvent)
    assert hours_after_t0(event.onset_utc) == pytest.approx(24.0) and not event.onset_truncated
    assert event.duration_h == pytest.approx(24.0 + 10 / 60, abs=1e-5)       # first bucket-opening report after > 24 h
    assert live.stats.accepted == len(minutes) and live.stats.thinned == len(minutes) - len(minutes[::10])
    backtest = simulate_positions(minutes[::10])                               # the 10-min recorder view, no spikes
    assert backtest.stats.thinned == 0
    assert live.events == backtest.events and signal_records(live) == signal_records(backtest)


@pytest.mark.parametrize(("legs", "kinds"), [
    (PIVOT_LEGS, [pdx.PivotEvent]),
    (FLOATING_LEGS, [pdx.SlowSteamingEvent]),
    (STORM_LEGS, []),
    (REARM_LEGS, [pdx.SlowSteamingEvent, pdx.SlowSteamingEvent]),
], ids=["pivot", "floating", "storm_noise", "floating_rearmed"])
def test_60s_live_stream_decides_bit_identically_to_its_10min_backtest_view(legs: list[Leg],
                                                                            kinds: list[type]) -> None:
    minutes = minute_stream(legs)
    quotes = contango(days=8)
    live = simulate_positions(minutes, quotes=quotes)
    backtest = simulate_positions(minutes[::10], quotes=quotes)
    assert [type(e) for e in live.events] == kinds
    assert live.events == backtest.events and signal_records(live) == signal_records(backtest)
    assert live.stats.thinned == len(minutes) - len(minutes[::10]) and backtest.stats.thinned == 0
    assert all(e.detected_at_utc.minute % 10 == 0 and e.detected_at_utc.second == 0 for e in live.events)


def test_jittered_live_pings_with_random_spikes_equal_the_thinned_stream() -> None:
    """Receipt jitter inside each minute, SOG noise, random spikes inside buckets, one spike on a bucket-opening report
    (a stored fast report: it legitimately re-arms), reports without SOG and without a position: the analyzer's
    decisions equal those on ``thin_positions(stream)`` - the 10-min view of the same stream."""
    rng = np.random.default_rng(2_210)
    stream: list[AisRecord] = []
    for k, position in enumerate(minute_stream(REARM_LEGS)):
        at = position.received_at_utc + pd.Timedelta(milliseconds=int(rng.integers(0, 59_000)))
        sog = position.speed_over_ground
        draw = rng.random()
        if k == 81 * 60:
            sog = 12.5                                                          # bucket opener at 81 h: committed
        elif draw < 0.04 and k % 10:
            sog = float(rng.uniform(11.0, 14.0))                                # spike inside a bucket: thinned
        elif draw < 0.06:
            sog = None                                                          # SOG not available (102.3)
        elif sog is not None:
            sog = max(0.0, sog + float(rng.normal(0.0, 0.3)))
        blind = rng.random() < 0.01                                             # no position (91° / 181°)
        stream.append(dataclasses.replace(position, received_at_utc=at, speed_over_ground=sog,
                                          latitude=None if blind else position.latitude,
                                          longitude=None if blind else position.longitude))
    quotes = contango(days=8)
    thinned = pdx.thin_positions(stream)
    assert len(stream) // 12 < len(thinned) < len(stream) // 8
    live = simulate_positions(stream, quotes=quotes)
    backtest = simulate_positions(thinned, quotes=quotes)
    assert [type(e) for e in live.events] == [pdx.SlowSteamingEvent, pdx.SlowSteamingEvent]
    assert live.events == backtest.events and signal_records(live) == signal_records(backtest)
    assert live.stats.thinned == len(stream) - len(thinned) and backtest.stats.thinned == 0


def test_reports_inside_an_open_bucket_touch_no_memory_no_state_and_no_decision() -> None:
    noise = [AisPosition(MMSI, 1, T0 + pd.Timedelta(hours=h, seconds=55 * k), None, 1.0 + k, -30.0, 21.0, 45.0, None, 0,
                         "TEST LNG", "noise") for h in range(25, 59) for k in range(1, 10)]   # 9 per bucket, 21 kn
    clean = run(FLOATING_LEGS)
    noisy = run(FLOATING_LEGS, extra=noise)
    assert noisy.events == clean.events and signal_records(noisy) == signal_records(clean)
    assert noisy.stats.thinned == len(noise) and clean.stats.thinned == 0
    analyzer = pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI})
    cut = T0 + pd.Timedelta(hours=40)
    for record in sorted_stream([*statics(), *voyage(FLOATING_LEGS)]):
        if record.received_at_utc <= cut:
            analyzer.ingest(record)
    length, decision, oldest = analyzer.track_length(MMSI), analyzer.last_decision, analyzer.oldest_point_utc(MMSI)
    for position in (p for p in noise if 40 <= hours_after_t0(p.received_at_utc) < 41):
        assert analyzer.ingest(position) == []
        assert (analyzer.track_length(MMSI), analyzer.last_decision, analyzer.oldest_point_utc(MMSI)) == (
            length, decision, oldest)


def test_floating_episode_keeps_its_onset_beyond_the_48h_horizon() -> None:
    # backwardation until a contango quote at T0 + 75 h: the rule can only fire after the run's start (24 h) has left
    # the 48 h memory - the episode keeps its onset (and event_ref), it is not "truncated"
    quotes = [*(pdx.CalendarSpreadQuote(T0 + pd.Timedelta(hours=h), 31.0, 30.2, "test") for h in range(-6, 75, 24)),
              pdx.CalendarSpreadQuote(T0 + pd.Timedelta(hours=75), 31.0, 32.4, "test")]
    result = run(LONG_FLOATING_LEGS, quotes=quotes)
    assert len(result.events) == 1 and len(result.signals) == 1
    event = result.events[0]
    assert isinstance(event, pdx.SlowSteamingEvent)
    assert hours_after_t0(event.detected_at_utc) == pytest.approx(75.0)
    assert hours_after_t0(event.onset_utc) == pytest.approx(24.0) and not event.onset_truncated
    assert event.duration_h == pytest.approx(51.0) and event.event_ref == f"floating:{MMSI}@20260929T000000Z"


def test_report_gap_restarts_the_slow_run_and_never_rearms_the_episode() -> None:
    legs = [Leg(24, 17, toward(CAPE)), Leg(70, 9, toward(CAPE))]
    # (a) a 7.5 h gap inside the run: observation restarts after it, the start is unobserved (onset_truncated)
    records = [r for r in voyage(legs) if not 30 <= hours_after_t0(r.received_at_utc) < 37]
    floating = [e for e in simulate_positions(records).events if isinstance(e, pdx.SlowSteamingEvent)]
    assert len(floating) == 1 and floating[0].onset_truncated
    assert hours_after_t0(floating[0].onset_utc) == pytest.approx(37.0)
    assert hours_after_t0(floating[0].detected_at_utc) == pytest.approx(61.5)
    # (b) a gap after the signal is unknown, never "fast": the episode is not re-armed
    records = [r for r in voyage(legs) if not 50 <= hours_after_t0(r.received_at_utc) < 57]
    floating = [e for e in simulate_positions(records).events if isinstance(e, pdx.SlowSteamingEvent)]
    assert len(floating) == 1 and hours_after_t0(floating[0].onset_utc) == pytest.approx(24.0)


def test_thin_positions_keeps_the_first_report_per_vessel_and_bucket() -> None:
    a = [AisPosition(MMSI, 1, T0 + pd.Timedelta(seconds=s), None, 20.0, -45.0, 9.0, 130.0, None, 0, None, "t")
         for s in (5, 65, 599, 600, 1_199, 1_200)]
    b = [AisPosition(OTHER, 1, T0 + pd.Timedelta(seconds=s), None, 20.0, -45.0, 9.0, 130.0, None, 0, None, "t")
         for s in (30, 90)]
    blind = AisPosition(MMSI, 1, T0, None, None, None, 9.0, 130.0, None, 0, None, "t")       # no position, first
    static = statics()[0]
    kept = pdx.thin_positions(sorted_stream([blind, *a, *b, static]))
    assert kept == [static, blind, a[0], b[0], a[3], a[5]]
    assert pdx.bucket_index(599.999, 600.0) == 0 and pdx.bucket_index(600.0, 600.0) == 1


# =====================================================================================================================
# Macro engine: gates, dedupe, log
# =====================================================================================================================
def _pivot_event() -> pdx.PivotEvent:
    event = run(PIVOT_LEGS).events[0]
    assert isinstance(event, pdx.PivotEvent)
    return event


def _engine(at: pd.Timestamp, *, tripped: bool = False) -> me.MacroSignalEngine:
    return me.MacroSignalEngine(clock=lambda: at, kill_switch=lambda: tripped)


def test_sti_deficit_gates_the_whole_spread_and_cuts_confidence() -> None:
    event = _pivot_event()
    free = _engine(event.detected_at_utc).process_event(event, current_sti=STI_NORMAL)
    gated = _engine(event.detected_at_utc).process_event(event, current_sti=-0.172)
    assert free is not None and gated is not None
    assert not free.risk_gated and gated.risk_gated and all(leg.risk_gated for leg in gated.legs)
    assert gated.confidence_score == pytest.approx(free.confidence_score * 0.3, abs=1e-6)
    assert "RISK GATE" in gated.reasoning and "Speicherdefizit" in gated.reasoning
    unknown = _engine(event.detected_at_utc).process_event(event)
    assert unknown is not None and unknown.risk_gated and "STI unbekannt" in unknown.reasoning


def test_kill_switch_gates_without_touching_confidence() -> None:
    event = _pivot_event()
    free = _engine(event.detected_at_utc).process_event(event, current_sti=STI_NORMAL)
    frozen = _engine(event.detected_at_utc, tripped=True).process_event(event, current_sti=STI_NORMAL)
    assert free is not None and frozen is not None
    assert frozen.risk_gated and frozen.confidence_score == free.confidence_score and "Kill-Switch" in frozen.reasoning


def test_engine_gate_constants_equal_module_5() -> None:
    assert me.MACRO_SPEC.sti_deficit_threshold == ee.SPEC.sti_deficit_threshold
    assert me.MACRO_SPEC.sti_gate_confidence_factor == ee.SPEC.sti_gate_confidence_factor
    assert me.MACRO_SPEC.sti_gated_actions == ee.SPEC.sti_gated_actions
    assert me.MACRO_SPEC.sti_unknown_gates is ee.SPEC.sti_unknown_gates is True


def test_stale_future_and_duplicate_events() -> None:
    event = _pivot_event()
    engine = _engine(event.detected_at_utc + pd.Timedelta(hours=2))
    assert engine.process_event(event, current_sti=STI_NORMAL) is None and "alt" in engine.last_decision
    with pytest.raises(ee.SignalInputError):
        _engine(event.detected_at_utc - pd.Timedelta(hours=1)).process_event(event, current_sti=STI_NORMAL)
    engine = _engine(event.detected_at_utc)
    first = engine.process_event(event, current_sti=STI_NORMAL)
    assert first is not None and engine.process_event(event, current_sti=STI_NORMAL) is None
    restarted = _engine(event.detected_at_utc)
    restarted.seed_from_signals(first.legs)
    assert restarted.process_event(event, current_sti=STI_NORMAL) is None


def test_sti_in_percentage_points_is_refused() -> None:
    event = _pivot_event()
    with pytest.raises(ee.SignalInputError):
        _engine(event.detected_at_utc).process_event(event, current_sti=-17.2)


class _Sink:
    def __init__(self) -> None:
        self.sent: list[ee.TradeSignal] = []

    def dispatch(self, signal: ee.TradeSignal) -> object:
        self.sent.append(signal)
        return None


def test_publish_writes_legs_to_the_macro_log_only_and_round_trips(tmp_path: Path) -> None:
    spreads = [*run(PIVOT_LEGS).signals, *run(FLOATING_LEGS).signals]
    log = ee.SignalLog(tmp_path / "macro_signals_log.json")
    sink = _Sink()
    assert me.publish_spreads(spreads, log=log, sink=sink) == 2
    assert len(sink.sent) == 4
    records = json.loads(log.path.read_text(encoding="utf-8"))["signals"]
    assert {r["engine_spec"] for r in records} == {"macro-engine-v2.2-2026-10-03"}
    assert [s.to_record() for s in me.read_spreads(log)] == [s.to_record() for s in spreads]
    assert me.MACRO_SIGNALS_LOG_PATH.name == "macro_signals_log.json" != ee.SIGNALS_LOG_PATH.name


def test_module_5_records_keep_their_engine_version() -> None:
    signal = ee.TradeSignal(timestamp="2026-10-01T12:00:00.000000Z", target_instrument="TTF_PROMPT", action="SELL",
                            volume_mwh=1.0, confidence_score=0.5, trigger_source="AIS_DISCREPANCY", reasoning="x",
                            risk_gated=False, event_ref="a")
    assert signal.to_record()["engine_spec"] == ee.SPEC.version
    assert signal.to_record("macro-engine-v2.2-2026-10-03")["engine_spec"] == "macro-engine-v2.2-2026-10-03"


def test_spread_signal_rejects_inconsistent_legs() -> None:
    spread = run(PIVOT_LEGS).signals[0]
    odd = dataclasses.replace(spread.legs[1], risk_gated=True, signal_id="")
    with pytest.raises(ee.SignalInputError):
        dataclasses.replace(spread, legs=(spread.legs[0], odd))
    with pytest.raises(ee.SignalInputError):
        dataclasses.replace(spread, legs=(spread.legs[0],))


# =====================================================================================================================
# Freeze, spec validation, code guards
# =====================================================================================================================
def test_specifications_are_frozen() -> None:
    assert (pdx.SPEC.version, me.MACRO_SPEC.version) == ("macro-pivot-v2.2-2026-10-03", "macro-engine-v2.2-2026-10-03")
    assert pdx.SPEC.memory_bucket_sampling == pdx.BUCKET_SAMPLING_FIRST
    assert pdx.SPEC.sha256() == pdx.FROZEN_SPEC_SHA256 == FROZEN_DETECTOR_SHA256
    assert me.MACRO_SPEC.sha256() == me.FROZEN_SPEC_SHA256 == FROZEN_ENGINE_SHA256
    assert me.MACRO_SPEC.detector_spec_sha256 == FROZEN_DETECTOR_SHA256
    assert pdx.verify_spec() == [] and me.verify_spec() == []
    assert me.main(["--verify-spec"]) == me.EXIT_OK


def test_module_5_freeze_is_untouched() -> None:
    assert ee.SPEC.sha256() == ee.FROZEN_SPEC_SHA256 == FROZEN_EVENT_ENGINE_SHA256
    assert ee.verify_spec() == []
    assert "JKM_PROMPT" in ee.INSTRUMENTS and "TTF_NEXT_MONTH" in ee.INSTRUMENTS
    assert ee.SPEC.version == "event-engine-v2.1-2026-10-02"


def test_a_moved_hub_registry_breaks_the_freeze() -> None:
    spec = dataclasses.replace(pdx.SPEC, hub_registry_sha256="0" * 64)
    with pytest.raises(pdx.MacroSpecError):
        pdx.LngTrajectoryAnalyzer(lng_fleet={MMSI}, spec=spec)
    assert pdx.verify_spec(spec)
    engine_spec = dataclasses.replace(me.MACRO_SPEC, detector_spec_sha256="0" * 64)
    with pytest.raises(me.MacroEngineError):
        me.MacroSignalEngine(spec=engine_spec)


@pytest.mark.parametrize("changes", [
    {"memory_horizon_s": 0.0}, {"memory_max_points_per_vessel": 100}, {"pivot_window_s": 172_800.0},
    {"window_min_span_s": 50_000.0}, {"heading_tolerance_deg": 95.0}, {"baseline_min_share": 0.5},
    {"origin_routes": ("NW_EUROPE_DIRECT",)}, {"target_route": "EAST_ASIA_VIA_CAPE"}, {"ship_type_filter": "x"},
    {"ballast_draught_prior_m": (("vlcc", 9.0),)}, {"laden_fraction_of_range": 1.0},
    {"scope_include": ((10.0, 0.0, 5.0, 1.0),)}, {"slow_min_duration_s": 200_000.0}, {"min_moving_sog_kn": math.nan},
    {"memory_bucket_sampling": "latest_report_per_bucket"},
])
def test_detector_spec_rejects_inconsistent_settings(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(pdx.SPEC, **changes)


@pytest.mark.parametrize("changes", [
    {"pivot_legs": (("SELL", "TTF_PROMPT"),)}, {"pivot_legs": (("SELL", "TTF_PROMPT"), ("SELL", "JKM_PROMPT"))},
    {"floating_legs": (("SELL", "TTF_PROMPT"), ("BUY", "BRENT"))}, {"pivot_full_growth_h": 5.0},
    {"floating_full_duration_h": 20.0}, {"sti_gate_confidence_factor": 1.0}, {"pivot_reasoning": " "},
])
def test_engine_spec_rejects_inconsistent_settings(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(me.MACRO_SPEC, **changes)


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("path", [ROOT / "src" / "macro" / "trajectory_math.py",
                                  ROOT / "src" / "macro" / "pivot_detector.py",
                                  ROOT / "src" / "signals" / "macro_engine.py"])
def test_module_reads_no_prices_no_trial_log_no_broad_except(path: Path) -> None:
    forbidden = {"yfinance", "src.data.intraday_fetcher", "src.data.daily_fetcher", "src.data.benchmark_fetcher",
                 "src.data.commodity_fetcher", "src.data.futures_fetcher", "src.data_fetchers.market_data",
                 "src.data_fetchers.gas_fetcher", "src.research.dsr_calculator"}
    assert not _imports(path) & forbidden
    tree = ast.parse(path.read_text(encoding="utf-8"))
    identifiers = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not identifiers & {"DSR_TRIAL_LOG_PATH", "register_trial", "load_trial_log", "getenv", "environ"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"{path.name}:{node.lineno}: nacktes except"
            names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
            assert not names & {"Exception", "BaseException"}, f"{path.name}:{node.lineno}: breites except"


def test_cli_replay_prints_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    records = sorted_stream([*statics(), *voyage(FLOATING_LEGS)])
    log = tmp_path / "extract.jsonl"
    log.write_text("".join(json.dumps(r.to_record()) + "\n" for r in records), encoding="utf-8")
    (tmp_path / "fleet.txt").write_text(f"# test fleet\n{MMSI}\n", encoding="utf-8")
    curve = tmp_path / "curve.csv"
    curve.write_text("as_of_utc,prompt_eur_mwh,next_month_eur_mwh\n"
                     + "".join(f"{q.as_of_utc.isoformat()},{q.prompt_eur_mwh},{q.next_month_eur_mwh}\n"
                               for q in contango()), encoding="utf-8")
    code = me.main(["--replay", str(log), "--fleet-file", str(tmp_path / "fleet.txt"), "--curve-file", str(curve),
                    "--sti", "0.02"])
    assert code == me.EXIT_OK
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [line["action"] for line in lines] == ["SELL TTF_PROMPT, BUY TTF_NEXT_MONTH"]
    (tmp_path / "bad_fleet.txt").write_text("12345\n", encoding="utf-8")
    assert me.main(["--replay", str(log), "--fleet-file", str(tmp_path / "bad_fleet.txt")]) == me.EXIT_INPUT
