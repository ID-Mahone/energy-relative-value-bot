"""Fleet trajectory engine (src/signals/trajectory_engine.py, DOCUMENTATION.md §4x).

Offline and synthetic: tracks are dead-reckoned in the open Atlantic with hourly AIS reports; static reports carry
type, length and destination. Every rule of the module docstring is exercised with a case that fires and one that must
not (persistence, angle, direction, port proximity, causality, eligibility, fleet size, window, cooldown).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data.ais_ship_tracker import AisPosition, AisRecord, AisStatic
from src.signals import event_engine as ee
from src.signals import trajectory_engine as te

FROZEN_TRAJECTORY_SHA256 = "99e1fccd8d72ab73bb97811cddb7f7be76a8794e142e433c76399f891f058f02"
T0 = pd.Timestamp("2026-10-03T00:00:00Z")
H = pd.Timedelta(hours=1)
START = (25.0, -40.0)                                  # open Atlantic, > 700 nm from every reference port
WESTERN_APPROACHES = (49.5, -6.0)


# =====================================================================================================================
# Helpers
# =====================================================================================================================
def step(lat: float, lon: float, course: float, hours: float = 1.0, sog: float = 15.0) -> tuple[float, float]:
    distance = sog * hours                                                     # nm
    lat2 = lat + distance * math.cos(math.radians(course)) / 60.0
    lon2 = lon + distance * math.sin(math.radians(course)) / (60.0 * math.cos(math.radians(lat)))
    return lat2, lon2


def position(mmsi: int, t: pd.Timestamp, lat: float, lon: float, course: float | None, *, sog: float = 15.0,
             received: pd.Timestamp | None = None) -> AisPosition:
    return AisPosition(mmsi, 1, received if received is not None else t + pd.Timedelta(seconds=30), t, lat, lon,
                       sog, course, None, 0, f"LNG {mmsi}", "aisstream")


def static(mmsi: int, t: pd.Timestamp, destination: str | None, *, ship_type: int = 84, loa: int = 290,
           received: pd.Timestamp | None = None) -> AisStatic:
    return AisStatic(mmsi, 5, received if received is not None else t, t, 9_000_000 + mmsi % 1000, "CALL",
                     f"LNG {mmsi}", ship_type, loa - 40, 40, 23, 23, 11.5, destination, None, None, "aisstream")


def track(mmsi: int, legs: Sequence[tuple[float | str, float]], *, start: tuple[float, float] = START,
          t0: pd.Timestamp = T0, sog: float = 15.0) -> list[AisPosition]:
    """Hourly reports along legs of (course, hours); course ``"EU"`` steers each hour toward the Western Approaches."""
    lat, lon = start
    t = t0
    out = []
    for course_spec, hours in legs:
        for _ in range(int(hours)):
            course = (te.initial_bearing_deg(lat, lon, *WESTERN_APPROACHES) if course_spec == "EU"
                      else float(course_spec))
            out.append(position(mmsi, t, lat, lon, course, sog=sog))
            lat, lon = step(lat, lon, course, sog=sog)
            t += H
    return out


def pivoting_vessel(mmsi: int, *, t0: pd.Timestamp = T0, after_h: int = 14,
                    start: tuple[float, float] = START) -> list[AisRecord]:
    """24 h steady on 150° (Cape route), then steering for Europe for ``after_h`` hours."""
    return [static(mmsi, t0 - H, "FOR ORDERS"), *track(mmsi, [(150.0, 24), ("EU", after_h)], start=start, t0=t0)]


@pytest.fixture()
def scanner() -> te.MacroPivotScanner:
    return te.MacroPivotScanner(clock=lambda: T0 + 40 * H)


# =====================================================================================================================
# Freeze, geometry
# =====================================================================================================================
def test_specification_is_frozen_and_pinned() -> None:
    assert te.TRAJECTORY_SPEC.sha256() == te.FROZEN_TRAJECTORY_SPEC_SHA256 == FROZEN_TRAJECTORY_SHA256
    assert te.verify_spec() == []
    spec = te.TRAJECTORY_SPEC
    assert (spec.heading_change_min_deg, spec.persistence_h, spec.fleet_window_h, spec.min_pivot_vessels) == (
        90.0, 12.0, 48.0, 3)
    assert te.verify_spec(te.TrajectorySpec(min_pivot_vessels=2))
    with pytest.raises(te.TrajectoryInputError):
        te.TrajectorySpec(heading_change_min_deg=200.0)
    with pytest.raises(te.TrajectoryInputError):
        te.TrajectorySpec(record_window_h=24.0)


def test_geometry_helpers() -> None:
    assert te.haversine_nm(0.0, 0.0, 1.0, 0.0) == pytest.approx(60.04, abs=0.05)
    assert te.initial_bearing_deg(0.0, 0.0, 1.0, 0.0) == pytest.approx(0.0, abs=1e-9)
    assert te.initial_bearing_deg(0.0, 0.0, 0.0, 1.0) == pytest.approx(90.0, abs=1e-9)
    assert te.angular_difference_deg(350.0, 10.0) == pytest.approx(20.0)
    mean, resultant = te.circular_mean_deg([350.0, 10.0])
    assert min(mean, 360.0 - mean) == pytest.approx(0.0, abs=1e-9)
    assert resultant == pytest.approx(math.cos(math.radians(10)))
    with pytest.raises(te.TrajectoryInputError):
        te.circular_mean_deg([])


def test_destination_normalisation() -> None:
    assert te.normalise_destination("nl rtm>gate") == "NL RTM GATE"
    assert te.is_european_destination("NL RTM") and te.is_european_destination("SOUTH HOOK MILFORD")
    assert te.is_european_destination("UKC FOR ORDERS") and te.is_european_destination("ST NAZAIRE")
    assert not te.is_european_destination("SINGAPORE") and not te.is_european_destination("FOR ORDERS")
    assert not te.is_european_destination(te.normalise_destination(None))


# =====================================================================================================================
# HEADING diversions
# =====================================================================================================================
def test_heading_pivot_is_detected_after_12_hours(scanner: te.MacroPivotScanner) -> None:
    pivots = scanner.detect_pivots(pivoting_vessel(1), now=T0 + 40 * H)
    assert len(pivots) == 1
    pivot = pivots[0]
    assert pivot.kind == te.PIVOT_HEADING and pivot.mmsi == 1
    assert pd.Timestamp(pivot.onset_utc) == T0 + 24 * H
    assert pd.Timestamp(pivot.confirmed_utc) == T0 + 36 * H + pd.Timedelta(seconds=30)     # receipt of the 12 h report
    assert pivot.old_course_deg == pytest.approx(150.0, abs=0.5)
    assert te.angular_difference_deg(cast_float(pivot.new_course_deg), 150.0) > 90.0
    assert pivot.distance_to_port_nm > 200.0 and "Kurs 150°" in pivot.describe()


def cast_float(value: float | None) -> float:
    assert value is not None
    return value


def test_no_pivot_before_the_confirmation_is_observable(scanner: te.MacroPivotScanner) -> None:
    records = pivoting_vessel(1)
    assert scanner.detect_pivots(records, now=T0 + 35 * H) == ()                 # only 11 h after the onset
    late = [r if not isinstance(r, AisPosition) or r.event_time_utc < T0 + 36 * H
            else position(1, r.event_time_utc, r.latitude or 0.0, r.longitude or 0.0, r.course_over_ground,
                          received=T0 + 60 * H) for r in records]                  # 12 h reports arrive late
    assert scanner.detect_pivots(late, now=T0 + 40 * H) == ()
    pivots = scanner.detect_pivots(late, now=T0 + 61 * H)
    assert len(pivots) == 1 and pd.Timestamp(pivots[0].confirmed_utc) == T0 + 60 * H


def test_short_excursion_is_not_a_pivot(scanner: te.MacroPivotScanner) -> None:
    records: list[AisRecord] = [static(2, T0 - H, "FOR ORDERS"), *track(2, [(150.0, 24), ("EU", 8), (150.0, 8)])]
    assert scanner.detect_pivots(records, now=T0 + 40 * H) == ()


def test_turn_of_90_degrees_or_less_is_not_a_pivot(scanner: te.MacroPivotScanner) -> None:
    records: list[AisRecord] = [static(3, T0 - H, "FOR ORDERS"), *track(3, [(120.0, 24), (45.0, 14)])]     # 75°
    assert scanner.detect_pivots(records, now=T0 + 40 * H) == ()


def test_turn_away_from_europe_is_not_an_eu_pivot(scanner: te.MacroPivotScanner) -> None:
    records: list[AisRecord] = [static(4, T0 - H, "FOR ORDERS"), *track(4, [(150.0, 24), (260.0, 14)])]  # 110° → west
    assert scanner.detect_pivots(records, now=T0 + 40 * H) == ()


def test_turn_near_a_port_is_not_mid_ocean(scanner: te.MacroPivotScanner) -> None:
    near_bonny = (3.0, 5.5)                                                       # ≈ 100 nm from Bonny
    assert scanner.distance_to_port_nm(*near_bonny) < 200.0
    start = step(*near_bonny, 330.0, hours=24)                                    # 24 h on 150° end near Bonny
    records = pivoting_vessel(5, start=start)
    turn = next(r for r in records if isinstance(r, AisPosition) and r.event_time_utc == T0 + 24 * H)
    assert scanner.distance_to_port_nm(turn.latitude or 0.0, turn.longitude or 0.0) < 200.0
    assert scanner.detect_pivots(records, now=T0 + 40 * H) == ()


def test_slow_vessel_reports_do_not_count(scanner: te.MacroPivotScanner) -> None:
    records: list[AisRecord] = [static(6, T0 - H, "FOR ORDERS"), *track(6, [(150.0, 24), ("EU", 14)], sog=3.0)]
    assert scanner.detect_pivots(records, now=T0 + 40 * H) == ()


# =====================================================================================================================
# DESTINATION diversions
# =====================================================================================================================
def test_destination_change_to_europe_mid_ocean() -> None:
    scanner = te.MacroPivotScanner()
    records: list[AisRecord] = [*track(7, [(150.0, 30)]), static(7, T0 - H, "FOR ORDERS"),
                                static(7, T0 + 20 * H, "NL RTM")]
    pivots = scanner.detect_pivots(records, now=T0 + 30 * H)
    assert len(pivots) == 1 and pivots[0].kind == te.PIVOT_DESTINATION
    assert (pivots[0].old_destination, pivots[0].new_destination) == ("FOR ORDERS", "NL RTM")
    assert pd.Timestamp(pivots[0].confirmed_utc) == T0 + 20 * H


@pytest.mark.parametrize(("old", "new"), [("SINES", "ROTTERDAM"), (None, "ROTTERDAM"), ("FOR ORDERS", "TOKYO")])
def test_destination_changes_that_are_not_eu_pivots(old: str | None, new: str) -> None:
    records: list[AisRecord] = [*track(8, [(150.0, 30)]), static(8, T0 - H, old), static(8, T0 + 20 * H, new)]
    assert te.MacroPivotScanner().detect_pivots(records, now=T0 + 30 * H) == ()


def test_destination_change_without_a_recent_mid_ocean_fix() -> None:
    records: list[AisRecord] = [*track(9, [(150.0, 10)]), static(9, T0 - H, "FOR ORDERS"),
                                static(9, T0 + 20 * H, "ROTTERDAM")]           # last fix 11 h before the change
    assert te.MacroPivotScanner().detect_pivots(records, now=T0 + 30 * H) == ()


# =====================================================================================================================
# Eligibility
# =====================================================================================================================
def test_ineligible_vessels_are_excluded() -> None:
    now = T0 + 40 * H
    scanner = te.MacroPivotScanner()
    no_static: list[AisRecord] = [r for r in pivoting_vessel(10) if isinstance(r, AisPosition)]
    cargo: list[AisRecord] = [static(11, T0 - H, "FOR ORDERS", ship_type=70), *track(11, [(150.0, 24), ("EU", 14)])]
    small: list[AisRecord] = [static(12, T0 - H, "FOR ORDERS", loa=180), *track(12, [(150.0, 24), ("EU", 14)])]
    for records in (no_static, cargo, small):
        assert scanner.detect_pivots(records, now=now) == ()
    fleet_only = te.MacroPivotScanner(fleet_mmsis=[99])
    assert fleet_only.detect_pivots(pivoting_vessel(13), now=now) == ()
    assert te.MacroPivotScanner(fleet_mmsis=[13]).detect_pivots(pivoting_vessel(13), now=now) != ()


def test_malformed_record_dicts_are_skipped(caplog: pytest.LogCaptureFixture) -> None:
    records: list[dict[str, Any]] = [r.to_record() for r in pivoting_vessel(14)] + [{"kind": "bogus"}]
    pivots = te.MacroPivotScanner().detect_pivots(records, now=T0 + 40 * H)
    assert len(pivots) == 1 and any("übersprungen" in r.message for r in caplog.records)


def test_naive_now_raises() -> None:
    with pytest.raises(te.TrajectoryInputError):
        te.MacroPivotScanner().detect_pivots([], now=pd.Timestamp("2026-10-03T00:00:00"))


# =====================================================================================================================
# Fleet signal
# =====================================================================================================================
def fleet(*mmsis: int, stagger_h: int = 2) -> list[AisRecord]:
    out: list[AisRecord] = []
    for i, mmsi in enumerate(mmsis):
        out.extend(pivoting_vessel(mmsi, t0=T0 + i * stagger_h * H, start=(25.0 - i, -40.0 + i)))
    return out


def test_three_vessels_in_48_hours_fire_fleet_pivot_eu() -> None:
    now = T0 + 45 * H
    report = te.MacroPivotScanner().scan(fleet(21, 22, 23), now=now)
    signal = report.macro_signal
    assert signal is not None and signal.signal_type == te.FLEET_PIVOT_EU and signal.implied_action == "SELL"
    assert signal.pivot_count == 3 and set(signal.vessels) == {21, 22, 23} and signal.target_instrument == "TTF_PROMPT"
    assert pd.Timestamp(signal.timestamp) == now and "3 Tanker" in signal.reasoning
    assert report.eligible_vessels == 3 and report.mid_ocean_positions > 0 and "FEUERT" in report.summary()


def test_two_vessels_are_not_a_fleet() -> None:
    report = te.MacroPivotScanner().scan(fleet(31, 32), now=T0 + 45 * H)
    assert len(report.pivots) == 2 and report.macro_signal is None


def test_pivots_older_than_48_hours_do_not_count() -> None:
    records = fleet(41, 42) + pivoting_vessel(43, t0=T0 - 30 * H, start=(20.0, -45.0))
    report = te.MacroPivotScanner().scan(records, now=T0 + 45 * H)                # 43 confirmed at T0 + 6 h … ok
    assert len(report.pivots) == 3
    late = te.MacroPivotScanner().scan(records, now=T0 + 58 * H)                  # 43's confirmation now > 48 h old
    assert {p.mmsi for p in late.pivots} == {41, 42} and late.macro_signal is None


def test_cooldown_after_a_fleet_signal() -> None:
    scanner = te.MacroPivotScanner()
    records = fleet(51, 52, 53)
    assert scanner.scan(records, now=T0 + 45 * H).macro_signal is not None
    second = scanner.scan(records, now=T0 + 50 * H)
    assert second.macro_signal is None and "Cooldown" in second.note
    recent = te.MacroPivotScanner()
    recent.seed([te.hypothetical_fleet_pivot(T0 + 10 * H)])                      # 35 h before the scan → cooling
    assert recent.scan(records, now=T0 + 45 * H).macro_signal is None
    older = te.MacroPivotScanner()
    older.seed([te.hypothetical_fleet_pivot(T0 - 10 * H)])                       # 55 h before → cooldown over
    assert older.scan(records, now=T0 + 45 * H).macro_signal is not None


def test_berth_near_log_documents_missing_coverage() -> None:
    """Positions inside the Gate geofence only (what the recorder keeps) → no mid-ocean data, stated in the note."""
    records: list[AisRecord] = [static(61, T0, "ROTTERDAM"),
                                *[position(61, T0 + i * H, 51.9722, 4.0757, 10.0, sog=0.1) for i in range(5)]]
    report = te.MacroPivotScanner().scan(records, now=T0 + 6 * H)
    assert report.mid_ocean_positions == 0 and "Satelliten-AIS" in report.note and report.macro_signal is None


# =====================================================================================================================
# MacroSignal and log
# =====================================================================================================================
def test_macro_signal_validation_and_round_trip(tmp_path: Path) -> None:
    signal = te.MacroPivotScanner().scan(fleet(71, 72, 73), now=T0 + 45 * H).macro_signal
    assert signal is not None and len(signal.signal_id) == 16
    assert te.MacroSignal.from_record(json.loads(json.dumps(signal.to_record()))) == signal
    log = te.MacroSignalLog(tmp_path / "macro.json")
    assert log.read() == [] and log.latest(now=T0) is None
    log.append(signal)
    log.append(te.hypothetical_fleet_pivot(T0 + 50 * H))
    assert [s.signal_id for s in log.read()][0] == signal.signal_id
    assert log.latest(now=T0 + 46 * H) == signal                                  # the later one is not visible yet
    with pytest.raises(te.TrajectoryInputError):
        te.MacroSignal(timestamp="2026-10-05T10:00:00", signal_type=te.FLEET_PIVOT_EU, implied_action="SELL",
                       target_instrument="TTF_PROMPT", pivot_count=1, window_h=48.0, vessels=(1,), pivots=(),
                       reasoning="x")
    with pytest.raises(te.TrajectoryInputError):
        te.MacroSignal(timestamp=ee.iso_utc(T0), signal_type=te.FLEET_PIVOT_EU, implied_action="BUY",
                       target_instrument="TTF_PROMPT", pivot_count=1, window_h=48.0, vessels=(1,), pivots=(),
                       reasoning="x")


def test_corrupt_macro_log_raises(tmp_path: Path) -> None:
    path = tmp_path / "macro.json"
    path.write_text("{oops", encoding="utf-8")
    with pytest.raises(te.MacroLogError):
        te.MacroSignalLog(path).read()
    path.write_text(json.dumps({"schema_version": 9, "signals": []}), encoding="utf-8")
    with pytest.raises(te.MacroLogError):
        te.MacroSignalLog(path).read()
    with pytest.raises(te.MacroLogError):
        te.MacroSignalLog(path).append(te.hypothetical_fleet_pivot(T0))          # a corrupt log is never overwritten


def test_cli(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert te.main(["--verify-spec"]) == te.EXIT_OK
    monkeypatch.setattr(te, "read_record_window", lambda now, **_: [])
    assert te.main(["--scan"]) == te.EXIT_OK
    out = capsys.readouterr().out
    assert "intakt" in out and "kein Flottensignal" in out
