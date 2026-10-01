"""Command-center components (src/dashboard/components, DOCUMENTATION.md §4s).

Offline. AIS vessels and AGSI+ storage are synthetic; the REMIT ticker runs on the pinned real Nord Pool / TP fixtures
of module 4 (tests/fixtures/remit_primary). Every ``render_*`` function is executed once in Streamlit's AppTest
runtime against temporary directories (no network, no real logs, no price).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard.components import common as cm
from src.dashboard.components import draft_analytics as da
from src.dashboard.components import maritime_gis as gis
from src.dashboard.components import remit_ticker as rt
from src.dashboard.components import storage_monitor as sm
from src.data import agsi_fetcher as ag
from src.data import eex_direct_remit_client as c
from src.data.ais_ship_tracker import AisPosition, AisRecord, AisStatic, DailyJsonlLog
from src.data.lng_terminal_registry import TERMINALS, haversine_m, registry_sha256
from src.features import exposure_mapper as xm
from src.features import lng_supply_metrics as lsm
from src.features import remit_latency_detector as ld

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ROOT / "src" / "dashboard" / "components"
FIXTURES = Path(__file__).parent / "fixtures" / "remit_primary"
TP_FIXTURE = FIXTURES / "entsoe_tp_fi_a54_2026-08-24_09-23.jsonl"
FETCHED = pd.Timestamp("2026-10-01T07:32:12Z")

T0 = pd.Timestamp("2026-09-28T00:00:00Z")
GATE_J1 = (51.9722, 4.0757)
SEA = (51.80, 3.80)


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic AIS
# ---------------------------------------------------------------------------------------------------------------------
def pos(mmsi: int, hours: float, lat: float, lon: float, sog: float | None, cog: float | None = 90.0, *,
        heading: int | None = None, name: str | None = None) -> AisPosition:
    t = T0 + pd.Timedelta(hours=hours)
    return AisPosition(mmsi, 1, t, t - pd.Timedelta(seconds=2), lat, lon, sog, cog, heading, 5, name, "aisstream")


def static(mmsi: int, hours: float, draft: float | None, *, name: str = "LNG TEST", ship_type: int | None = 84,
           a: int = 250, b: int = 45, imo: int | None = 9000001, dest: str = "ROTTERDAM") -> AisStatic:
    t = T0 + pd.Timedelta(hours=hours)
    return AisStatic(mmsi, 5, t, None, imo, "CALL", name, ship_type, a, b, 20, 20, draft, dest, None, None,
                     "aisstream")


def discharge_log(mmsi: int = 111) -> list[AisRecord]:
    """A modern carrier (295 m) at Gate jetty 1 for ~20 h: 11.5 m on arrival → 10.0 m → 9.3 m, then leaves."""
    records: list[AisRecord] = [static(mmsi, 0, 11.5)]
    records += [pos(mmsi, 1 + 0.5 * i, *GATE_J1, 0.1, 337.0) for i in range(40)]
    records += [static(mmsi, 5, 11.4), static(mmsi, 12, 10.0), static(mmsi, 18, 9.3)]
    records += [pos(mmsi, 22, *SEA, 12.0, 250.0), static(mmsi, 23, 9.3)]
    return sorted(records, key=lambda r: r.received_at_utc)


# =====================================================================================================================
# Guards
# =====================================================================================================================
def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("module", sorted(p.name for p in COMPONENTS.glob("*.py")))
def test_components_read_no_prices_no_broad_except_no_literal_secrets(module: str) -> None:
    path = COMPONENTS / module
    forbidden = {"yfinance", "src.data.intraday_fetcher", "src.data.daily_fetcher", "src.data.benchmark_fetcher",
                 "src.data.commodity_fetcher", "src.data.futures_fetcher", "src.data_fetchers.market_data",
                 "src.data_fetchers.gas_fetcher", "src.analysis.remit_event_study", "src.analysis.weather_storage_alpha"}
    assert not _imports(path) & forbidden
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"{module}:{node.lineno}: nacktes except"
            names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
            assert not names & {"Exception", "BaseException"}, f"{module}:{node.lineno}: breites except"
    getenv = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "getenv"]
    assert all(isinstance(n.args[0], ast.Name) for n in getenv)   # keys only via named constants from the env


def test_frozen_dependencies_unchanged() -> None:
    """The components display frozen layers - they must not have moved them."""
    assert registry_sha256() == lsm.SPEC.registry_sha256
    assert lsm.SPEC.sha256() == lsm.FROZEN_SPEC_SHA256
    ld.check_dependencies()


# =====================================================================================================================
# Common helpers
# =====================================================================================================================
def test_esc_escapes_ais_six_bit_specials_and_marks_missing_values() -> None:
    hostile = "<IMG SRC=X ONERROR=ALERT(1)> & \"'"
    out = cm.esc(hostile)
    assert "<" not in out and ">" not in out and "&amp;" in out and "&quot;" in out and "&#x27;" in out
    for missing in (None, math.nan, pd.NaT, "  ", np.nan):
        assert cm.esc(missing) == cm.MISSING_TEXT
    assert cm.esc(0) == "0" and cm.esc(False) == "False"


def test_rgba_duration_and_utc_formatting() -> None:
    assert cm.rgba("#3987e5", 70) == [57, 135, 229, 70]
    with pytest.raises(ValueError):
        cm.rgba("#12345", 10)
    with pytest.raises(ValueError):
        cm.rgba("#123456", 256)
    assert cm.fmt_duration(30.2) == "30.2 s" and cm.fmt_duration(-90) == "−90.0 s"
    assert cm.fmt_duration(300) == "5.0 min" and cm.fmt_duration(12_960) == "3.6 h"
    assert cm.fmt_duration(259_200) == "3.0 d" and cm.fmt_duration(math.nan) == cm.MISSING_TEXT
    assert cm.fmt_utc(pd.Timestamp("2026-09-09T18:53:53+02:00")) == "2026-09-09 16:53:53 UTC"
    assert cm.fmt_utc(pd.Timestamp("2026-09-09T16:53:53")) == "2026-09-09 16:53:53 UTC"   # naive = UTC
    assert cm.fmt_utc(None) == cm.MISSING_TEXT


def test_file_signature_changes_on_append_and_ignores_missing_files(tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    log.write_text("x\n", encoding="utf-8")
    first = cm.file_signature([log, tmp_path / "missing.jsonl", tmp_path])
    assert len(first) == 1 and first[0][0] == str(log)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("y\n")
    assert cm.file_signature([log]) != first


# =====================================================================================================================
# Maritime GIS
# =====================================================================================================================
def test_geofence_frame_is_the_registry() -> None:
    fences = gis.geofence_frame()
    berths = [(t.terminal_id, b) for t in TERMINALS for b in t.berths]
    assert len(TERMINALS) == 12 and len(fences) == len(berths)
    assert fences["terminal_id"].nunique() == 12
    by_id = fences.set_index("berth_id")
    for terminal_id, berth in berths:
        row = by_id.loc[berth.berth_id]
        assert (row["lat"], row["lon"], row["radius_m"], row["terminal_id"]) == \
               (berth.lat, berth.lon, berth.radius_m, terminal_id)
    assert set(fences["radius_m"]) == {500.0, 600.0}                      # South Hook 600 m, all others 500 m
    assert set(fences.loc[fences["terminal_id"] == "GB_SOUTHHOOK", "radius_m"]) == {600.0}
    assert fences["fill_rgba"].map(lambda c: c[3]).max() < 128             # semi-transparent


@pytest.mark.parametrize(("kwargs", "expected"), [
    ({"ship_type": 84, "loa_m": 295.0}, gis.VESSEL_CARRIER),
    ({"ship_type": 81, "loa_m": 290.0}, gis.VESSEL_CARRIER),               # tanker family 80-89 (registered filter)
    ({"ship_type": 84, "loa_m": None}, gis.VESSEL_CARRIER),                # unknown length stays eligible (detector)
    ({"ship_type": 84, "loa_m": 60.0}, gis.VESSEL_SERVICE),                # bunker tanker < 100 m
    ({"ship_type": 52, "loa_m": 32.0}, gis.VESSEL_SERVICE),                # tug
    ({"ship_type": None, "loa_m": None}, gis.VESSEL_SERVICE),              # no static report yet
    ({"ship_type": 70, "loa_m": 300.0}, gis.VESSEL_SERVICE),               # cargo ship
])
def test_classify_vessel(kwargs: dict[str, Any], expected: str) -> None:
    assert gis.classify_vessel(mmsi=1, imo=None, name="X", **kwargs) == expected


def test_classify_fsru_by_imo_mmsi_or_former_name_and_strict_84() -> None:
    assert gis.classify_vessel(mmsi=1, imo=9757694, name=None, ship_type=81, loa_m=290.0) == gis.VESSEL_FSRU
    assert gis.classify_vessel(mmsi=538007663, imo=None, name=None, ship_type=84, loa_m=294.0) == gis.VESSEL_FSRU
    assert gis.classify_vessel(mmsi=1, imo=None, name="Golar Igloo", ship_type=84, loa_m=287.0) == gis.VESSEL_FSRU
    assert gis.classify_vessel(mmsi=1, imo=None, name="X", ship_type=81, loa_m=290.0,
                               ship_type_filter="strict_84") == gis.VESSEL_SERVICE
    assert gis.classify_vessel(mmsi=1, imo=None, name="X", ship_type=84, loa_m=290.0,
                               ship_type_filter="strict_84") == gis.VESSEL_CARRIER
    with pytest.raises(gis.GisDataError):
        gis.classify_vessel(mmsi=1, imo=None, name="X", ship_type=84, loa_m=290.0, ship_type_filter="type_84")


def test_snapshot_is_causal_latest_state_and_drops_stale_vessels() -> None:
    records = [static(111, 0, 11.5), pos(111, 1, *GATE_J1, 0.2, 337.0),
               pos(111, 2, *GATE_J1, 0.1, 330.0),
               static(111, 3, 9.9), pos(111, 3.5, *SEA, 12.0, 250.0),           # after "now": never visible
               static(222, 0, 11.0, name="OLD", imo=9000002), pos(222, -5, *SEA, 10.0, 10.0)]
    now = T0 + pd.Timedelta(hours=2, minutes=30)
    snap = gis.vessel_snapshot(records, now=now)
    assert list(snap["mmsi"]) == [111]                                           # 222: last position 7.5 h old
    row = snap.iloc[0]
    assert row["draught_m"] == 11.5 and row["cog_deg"] == 330.0 and row["terminal_id"] == "NL_GATE"
    assert bool(row["at_berth"]) and row["category"] == gis.VESSEL_CARRIER and bool(row["ship_type_84"])
    assert row["age_s"] == 1800.0 and row["vessel_class"] == "modern"
    later = gis.vessel_snapshot(records, now=T0 + pd.Timedelta(hours=4))
    moved = later.set_index("mmsi").loc[111]
    assert moved["draught_m"] == 9.9 and moved["terminal_id"] is None and not bool(moved["at_berth"])
    wide = gis.vessel_snapshot(records, now=now, max_age=pd.Timedelta(hours=8))
    assert set(wide["mmsi"]) == {111, 222}
    with pytest.raises(gis.GisDataError):
        gis.vessel_snapshot(records, now=pd.Timestamp("2026-09-28T03:00:00"))
    with pytest.raises(gis.GisDataError):
        gis.vessel_snapshot(records, now=now, max_age=pd.Timedelta(0))


def test_mooring_needs_low_speed_and_heading_is_the_course_fallback() -> None:
    fast = gis.vessel_snapshot([static(111, 0, 11.5), pos(111, 1, *GATE_J1, 3.0, 337.0)],
                               now=T0 + pd.Timedelta(hours=1))
    assert fast.iloc[0]["terminal_id"] == "NL_GATE" and not bool(fast.iloc[0]["at_berth"])
    no_cog = gis.vessel_snapshot([pos(5, 1, *SEA, 4.0, None, heading=123)], now=T0 + pd.Timedelta(hours=1))
    assert no_cog.iloc[0]["course_deg"] == 123.0 and no_cog.iloc[0]["category"] == gis.VESSEL_SERVICE
    nothing = gis.vessel_snapshot([pos(5, 1, *SEA, 4.0, None)], now=T0 + pd.Timedelta(hours=1))
    assert cm.is_missing(nothing.iloc[0]["course_deg"])


def test_velocity_vector_is_sog_times_horizon_along_the_course() -> None:
    end = gis.velocity_vector(52.0, 3.0, 10.0, 0.0)
    assert end is not None
    assert math.isclose(haversine_m(52.0, 3.0, *end), 10 * 1852 * 0.25, rel_tol=1e-9)
    assert end[0] > 52.0 and math.isclose(end[1], 3.0, abs_tol=1e-12)
    east = gis.velocity_vector(52.0, 3.0, 10.0, 90.0)
    assert east is not None and east[1] > 3.0 and math.isclose(east[0], 52.0, abs_tol=1e-3)
    assert gis.velocity_vector(52.0, 3.0, 0.3, 90.0) is None                   # moored / drifting
    assert gis.velocity_vector(52.0, 3.0, 10.0, None) is None
    lat, lon = gis.destination_point(51.0, 179.99, 90.0, 5_000.0)
    assert -180.0 <= lon < -179.9                                               # antimeridian wrap


def test_layer_frame_escapes_tooltips_and_rotates_arrows_by_minus_course() -> None:
    hostile = "<IMG SRC=X ONERROR=1>"
    records = [static(111, 0, 11.5, name=hostile), pos(111, 1, *SEA, 12.0, 45.0),
               pos(333, 1, *SEA, 2.0, None)]
    now = T0 + pd.Timedelta(hours=1)
    frame = gis.vessel_layer_frame(gis.vessel_snapshot(records, now=now), now=now).set_index("mmsi")
    carrier, unknown = frame.loc[111], frame.loc[333]
    tooltip = " ".join(str(carrier[f]) for f in gis.TOOLTIP_FIELDS)
    assert "<IMG" not in tooltip and "&lt;IMG SRC=X ONERROR=1&gt;" == carrier["tt_title"]
    assert "Typ 84" in tooltip and "Tiefgang 11.5 m" in tooltip and "Speed 12.0 kn" in tooltip
    assert "MMSI 111" in tooltip and "ROTTERDAM" in tooltip
    assert carrier["angle"] == -45.0 and carrier["icon_data"] == gis.ARROW_ICON
    assert unknown["icon_data"] == gis.DOT_ICON and unknown["tt_title"] == "(Name unbekannt)"
    empty = gis.vessel_layer_frame(gis.vessel_snapshot([], now=now), now=now)
    assert empty.empty and {"icon_data", *gis.TOOLTIP_FIELDS} <= set(empty.columns)


def _deck_json(frame: pd.DataFrame, **kwargs: Any) -> dict[str, Any]:
    return json.loads(gis.build_deck(frame, **kwargs).to_json())


def test_deck_layers_geofence_cylinders_and_json_safe_literals() -> None:
    now = T0 + pd.Timedelta(hours=1)
    records = [static(111, 0, 11.5), pos(111, 1, *GATE_J1, 0.1, 337.0),
               static(222, 0, 11.0, imo=9000002), pos(222, 1, *SEA, 12.0, 80.0),
               static(333, 0, 4.0, name="TUG", ship_type=52, a=20, b=12, imo=None), pos(333, 1, 51.97, 4.07, 3.0),
               static(205157000, 0, 6.0, name="EEMSHAVEN LNG", ship_type=81, imo=9757694),
               pos(205157000, 1, 53.44461, 6.84885, 0.0, None)]
    frame = gis.vessel_layer_frame(gis.vessel_snapshot(records, now=now), now=now)
    deck = _deck_json(frame)
    layers = {layer["id"]: layer for layer in deck["layers"]}
    assert set(layers) == {"geofence-columns-500", "geofence-columns-600", "geofence-footprints", "terminal-labels",
                           "service-craft", "fsru-units", "carrier-vectors", "carrier-at-berth", "lng-carriers"}
    cols = [layers["geofence-columns-500"], layers["geofence-columns-600"]]
    assert [c["radius"] for c in cols] == [500.0, 600.0] and all(c["extruded"] for c in cols)
    assert sum(len(c["data"]) for c in cols) == sum(len(t.berths) for t in TERMINALS)
    assert all(c["parameters"] == {"depthWriteEnabled": False} for c in cols)
    on_top = [layers[i] for i in ("service-craft", "fsru-units", "carrier-vectors", "carrier-at-berth",
                                  "lng-carriers", "geofence-footprints", "terminal-labels")]
    assert all(layer["parameters"]["depthCompare"] == "always" for layer in on_top)
    assert len(layers["lng-carriers"]["data"]) == 2 and len(layers["carrier-at-berth"]["data"]) == 1
    assert len(layers["carrier-vectors"]["data"]) == 1 and len(layers["service-craft"]["data"]) == 1
    labels = layers["terminal-labels"]
    assert not labels["characterSet"].startswith("@@=") and "ü" in labels["characterSet"]   # quoted literal
    assert labels["fontFamily"] == "monospace" and labels["sizeUnits"] == "meters"
    assert layers["geofence-footprints"]["radiusUnits"] == "meters"
    assert layers["lng-carriers"]["sizeUnits"] == "pixels" and layers["lng-carriers"]["billboard"] is False
    for layer in deck["layers"]:                              # tooltip template fields exist in every pickable row
        for row in layer["data"]:
            assert set(gis.TOOLTIP_FIELDS) <= set(row)
            assert not any(isinstance(v, float) and math.isnan(v) for v in row.values())
    assert deck["mapProvider"] == "carto"
    hidden = {layer["id"] for layer in _deck_json(frame, show_service=False)["layers"]}
    assert "service-craft" not in hidden


def test_view_state_focus_and_map_provider_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = gis.view_state("NL_GATE")
    assert gate.zoom == gis.TERMINAL_ZOOM and gate.pitch > 0
    with pytest.raises(KeyError):
        gis.view_state("XX_NOPE")
    monkeypatch.delenv(gis.MAPBOX_TOKEN_ENV, raising=False)
    assert gis.map_settings()["map_provider"] == "carto"
    monkeypatch.setenv(gis.MAPBOX_TOKEN_ENV, "pk.test-token")
    settings = gis.map_settings()
    assert settings["map_provider"] == "mapbox" and settings["api_keys"] == {"mapbox": "pk.test-token"}


def test_read_recent_records_window_and_corrupt_file_is_skipped(tmp_path: Path) -> None:
    log = DailyJsonlLog(tmp_path)
    log.write([static(111, -30, 11.5), static(111, 0, 11.4), pos(111, 1, *GATE_J1, 0.1, 337.0)])
    (tmp_path / "2026-09-29.jsonl").write_text("{broken\n{\"kind\": \"position\"}\n", encoding="utf-8")
    (tmp_path / "notes.jsonl").write_text("ignored", encoding="utf-8")
    now = T0 + pd.Timedelta(days=1, hours=12)
    records, problems = gis.read_recent_records(tmp_path, now=now, lookback=pd.Timedelta(days=2))
    assert [r.received_at_utc for r in records] == [T0, T0 + pd.Timedelta(hours=1)]   # −30 h is outside
    assert len(problems) == 1 and "2026-09-29.jsonl" in problems[0]
    assert gis.read_recent_records(tmp_path / "none", now=now, lookback=pd.Timedelta(days=2)) == ([], [])
    same_day, _ = gis.read_recent_records(tmp_path, now=T0 + pd.Timedelta(hours=1, minutes=30),
                                          lookback=pd.Timedelta(minutes=45))
    assert [r.received_at_utc for r in same_day] == [T0 + pd.Timedelta(hours=1)]       # 00:00 is too old
    files = gis.record_files(tmp_path, now=now, lookback=pd.Timedelta(hours=1))
    assert [p.name for p in files] == ["2026-09-29.jsonl"]


def test_fleet_summary_counts() -> None:
    now = T0 + pd.Timedelta(hours=1)
    snap = gis.vessel_snapshot([static(111, 0, 11.5), pos(111, 1, *GATE_J1, 0.1, 337.0),
                                pos(333, 1, *SEA, 3.0)], now=now)
    assert gis.fleet_summary(snap) == {"vessels": 2, "lng_carrier": 1, "fsru": 0, "service": 1,
                                       "carriers_at_berth": 1, "type_84": 1}
    assert gis.fleet_summary(snap.iloc[0:0])["vessels"] == 0


# =====================================================================================================================
# Draught analytics
# =====================================================================================================================
def test_calculator_reproduces_the_detector_event_exactly() -> None:
    result = lsm.detect_events(discharge_log(), until=T0 + pd.Timedelta(days=4))
    assert len(result.events) == 1
    event = result.events[0]
    est = da.estimate_injection(event.draft_arrived_m, event.draft_departed_m, loa_m=event.loa_m)
    assert (est.delta_m, est.direction, est.vessel_class) == (event.delta_draft_m, event.direction,
                                                              event.vessel_class)
    for ours, theirs in ((est.discharged_fraction, event.discharged_fraction), (est.volume_lng_m3, event.volume_lng_m3),
                         (est.gas_mcm, event.volume_gas_mcm), (est.energy_gwh, event.energy_gwh),
                         (est.supply_injection_gwh, event.supply_injection_gwh)):
        assert math.isclose(ours, theirs, rel_tol=1e-12)
    assert event.delta_draft_m == -1.5 and not est.clipped and not est.below_threshold


def test_mission_example_11_5_to_8_2_m_is_clipped_and_flagged() -> None:
    est = da.estimate_injection(11.5, 8.2, class_name="modern")
    assert est.delta_m == -3.3 and est.direction == lsm.UNLOAD and est.clipped
    assert est.discharged_fraction == 1.0 and est.volume_lng_m3 == 174_000.0
    assert math.isclose(est.gas_mcm, 174_000 * 585 / 1e6)                      # 101.79 million m³
    assert math.isclose(est.energy_gwh, 174_000 * 24.02 * 0.29307107 / 1e3)   # ≈ 1 225 GWh
    assert math.isclose(est.lng_tonnes, 174_000 * 0.45) and est.supply_injection_gwh == est.energy_gwh


def test_calculator_reload_threshold_no_change_unknown_class_and_validation() -> None:
    reload = da.estimate_injection(9.6, 11.9, loa_m=320.0)                    # Q-Flex, +2.3 m
    assert reload.direction == lsm.RELOAD and reload.vessel_class == "q_flex"
    assert math.isclose(reload.discharged_fraction, 2.3 / 2.6) and reload.supply_injection_gwh < 0
    at_threshold = da.estimate_injection(11.5, 10.5, class_name="modern")         # |ΔD| = 1.0 m is an event
    assert not at_threshold.below_threshold and at_threshold.delta_m == -1.0
    small = da.estimate_injection(11.5, 10.8, class_name="conventional")
    assert small.below_threshold and math.isclose(small.discharged_fraction, 0.7 / 1.9)
    same = da.estimate_injection(11.5, 11.5, class_name="modern")
    assert same.direction == da.NO_CHANGE and same.volume_lng_m3 == 0.0 and same.supply_injection_gwh == 0.0
    unknown = da.estimate_injection(11.5, 9.5)
    assert unknown.vessel_class is None and math.isnan(unknown.volume_lng_m3) and math.isnan(unknown.energy_gwh)
    assert da.estimate_injection(11.54, 9.36, class_name="modern").delta_m == -2.2   # rounded to 0.1 m like the detector
    for bad in ((0.0, 9.0), (11.5, 26.0), (math.nan, 9.0), (11.5, math.inf)):
        with pytest.raises(da.DraftAnalyticsError):
            da.estimate_injection(*bad, class_name="modern")
    with pytest.raises(da.DraftAnalyticsError):
        da.estimate_injection(11.5, 9.3, class_name="vlcc")


def test_directory_series_and_live_estimate_follow_the_latest_report() -> None:
    records = discharge_log()
    result = lsm.detect_events(records, until=T0 + pd.Timedelta(days=4))
    directory = da.vessel_directory(records, result)
    row = directory.iloc[0]
    assert (row["mmsi"], row["n_visits"], row["n_events"], row["last_terminal_id"], row["vessel_class"]) == \
           (111, 1, 1, "NL_GATE", "modern")
    assert not bool(row["at_berth_now"]) and row["last_draught_m"] == 9.3
    series = da.draught_series(records, 111)
    assert list(series["draught_m"]) == [11.5, 11.4, 10.0, 9.3, 9.3]
    assert series["received_at_utc"].is_monotonic_increasing
    live = da.latest_visit_estimate(records, result, 111, loa_m=295.0)
    assert live is not None and (live.arrival_m, live.departure_m, live.delta_m) == (11.5, 9.3, -2.2)
    assert result.events[0].draft_departed_m == 10.0                       # the detector froze the event at 10.0 m
    assert da.latest_visit_estimate(records, result, 999, loa_m=None) is None
    assert da.vessel_directory([], lsm.detect_events([])).empty


def test_live_estimate_needs_a_report_after_berthing() -> None:
    records = [r for r in discharge_log() if r.received_at_utc <= T0 + pd.Timedelta(hours=4)
               and not (isinstance(r, AisStatic) and r.received_at_utc > T0)]
    result = lsm.detect_events(records, until=T0 + pd.Timedelta(hours=4))
    assert da.vessel_directory(records, result).iloc[0]["at_berth_now"]
    assert da.latest_visit_estimate(records, result, 111, loa_m=295.0) is None   # pre-berthing report is no evidence


def test_open_visit_is_shown_at_berth_now() -> None:
    records = [r for r in discharge_log() if r.received_at_utc <= T0 + pd.Timedelta(hours=13)]
    result = lsm.detect_events(records, until=T0 + pd.Timedelta(hours=13))
    row = da.vessel_directory(records, result).iloc[0]
    assert bool(row["at_berth_now"]) and pd.isna(row["last_visit_end_utc"])
    live = da.latest_visit_estimate(records, result, 111, loa_m=295.0)
    assert live is not None and live.delta_m == -1.5


def test_draught_figure_marks_visits_and_events_in_naive_utc() -> None:
    records = discharge_log()
    now = T0 + pd.Timedelta(days=4)
    result = lsm.detect_events(records, until=now)
    fig = da.build_draught_figure(da.draught_series(records, 111), da.all_visits(result), result.events, now=now,
                                  title="test")
    line = fig.data[0]
    assert list(line.y) == [11.5, 11.4, 10.0, 9.3, 9.3] and line.line.shape == "hv"
    assert all(pd.Timestamp(x).tzinfo is None for x in line.x)
    assert pd.Timestamp(line.x[0]) == T0.tz_localize(None)
    assert len(fig.data) == 2 and fig.data[1].y[0] == 10.0                  # event marker at the frozen report
    shapes = [s for s in fig.layout.shapes if s.type == "rect"]
    first_inside = T0 + pd.Timedelta(hours=1) - pd.Timedelta(seconds=2)       # visit = station (event) time
    assert len(shapes) == 1 and pd.Timestamp(shapes[0].x0) == first_inside.tz_localize(None)
    texts = " ".join(a.text for a in fig.layout.annotations)
    assert "ΔD -1.5 m" in texts and "Gate terminal" in texts and "D_arr 11.5 m" in texts
    empty = da.build_draught_figure(da.draught_series([], 1), [], [], now=now)
    assert len(empty.data) == 0


# =====================================================================================================================
# REMIT incident ticker (real Nord Pool + TP fixtures)
# =====================================================================================================================
def fixture_messages() -> list[c.PrimaryUmmMessage]:
    out: list[c.PrimaryUmmMessage] = []
    for path in sorted((FIXTURES / "nordpool").glob("nordpool_message_*.json")):
        out.extend(c.parse_nordpool_single(path.read_bytes(), fetched_at_utc=FETCHED).messages)
    return c.attach_first_publications(c.dedupe_messages(out))


def fixture_inputs(tmp_path: Path) -> rt.RemitInputs:
    primary = tmp_path / "primary_umm_nordpool.jsonl"
    c.write_messages_jsonl(primary, fixture_messages())
    return rt.load_remit_inputs([primary, tmp_path / "missing.jsonl"], [TP_FIXTURE])


NOW = pd.Timestamp("2026-10-01T08:00:00Z")
SINCE = pd.Timestamp("2026-08-01T00:00:00Z")


def test_load_inputs_dedupes_and_reports_corrupt_logs(tmp_path: Path) -> None:
    inputs = fixture_inputs(tmp_path)
    assert len(inputs.messages) == 13 and len(inputs.tp_events) == 7 and inputs.problems == ()
    assert inputs.tp_coverage_end == pd.Timestamp("2026-09-23T06:19:44Z")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n{}\n", encoding="utf-8")
    broken = rt.load_remit_inputs([bad, tmp_path / "primary_umm_nordpool.jsonl"], [bad, TP_FIXTURE, TP_FIXTURE])
    assert len(broken.problems) == 2 and len(broken.messages) == 13 and len(broken.tp_events) == 7   # TP deduped


def test_feed_scope_order_badges_and_latency_on_real_fixtures(tmp_path: Path) -> None:
    feed, matches = rt.build_incident_feed(fixture_inputs(tmp_path), since=SINCE, now=NOW)
    assert len(feed) == 11                                    # unplanned FI versions only (planned / dismissed out)
    assert set(feed["region"]) == {"Nordics"} and set(feed["zone"]) == {"FI"}
    assert feed["published_utc"].is_monotonic_decreasing
    ol3 = feed.set_index("row_id")
    v1 = ol3.loc["nordpool:07b66bd4-95ca-4ea7-89cb-10499f42190f/44W-T-YV-100007Q@1"]
    assert v1["unavailable_mw"] == 1600.0 and v1["mapping_status"] == xm.STATUS_MAPPED
    assert v1["victims"] == (rt.Badge("FORTUM.HE", xm.ROLE_VICTIM, -1, 0.25, 400.0),)
    assert v1["victims"][0].label == "SHORT · Victim" and v1["beneficiaries"] == ()
    assert v1["tp_state"] == rt.TP_NO_MATCH                     # the TP backfill holds revision 2 only (§4r)
    assert math.isclose(v1["outage_lead_s"], 12_967.693123, abs_tol=1e-3)   # 3.6 h before the TP stamp 20:30:01
    v2 = ol3.loc["nordpool:07b66bd4-95ca-4ea7-89cb-10499f42190f/44W-T-YV-100007Q@2"]
    assert v2["tp_state"] == rt.TP_MATCHED and v2["tp_revision"] == 2 and math.isnan(v2["outage_lead_s"])
    matched = feed[feed["tp_state"] == rt.TP_MATCHED].set_index("row_id")["latency_s"]
    expected = matches[matches["match_level"] == ld.LEVEL_EXACT].set_index("primary_event_id")["delta_latency_s"]
    assert len(matched) == 7 and set(matched.index) == set(expected.index)
    for row_id, latency in matched.items():                    # = the frozen detector's Δ_Latenz, sign included
        assert latency == expected[row_id] and latency > 0
    alholmens = ol3.loc["nordpool:35cbfc92-205f-4165-97d4-acf326b79852/44W-T-YT-100021D@1"]
    assert math.isclose(alholmens["latency_s"], 2.002057, abs_tol=1e-6)   # TP 06:15:51 − Nord Pool 06:15:48.998


def test_feed_is_causal_and_marks_missing_tp_coverage(tmp_path: Path) -> None:
    inputs = fixture_inputs(tmp_path)
    early, _ = rt.build_incident_feed(inputs, since=SINCE, now=pd.Timestamp("2026-09-09T16:54:00Z"))
    assert "nordpool:07b66bd4-95ca-4ea7-89cb-10499f42190f/44W-T-YV-100007Q@2" not in set(early["row_id"])  # 16:54:53
    ol3_v1 = early.set_index("row_id").loc["nordpool:07b66bd4-95ca-4ea7-89cb-10499f42190f/44W-T-YV-100007Q@1"]
    assert ol3_v1["tp_state"] == rt.TP_NO_DATA and math.isnan(ol3_v1["outage_lead_s"])   # TP 20:30 lies after "now"
    assert early["published_utc"].max() <= pd.Timestamp("2026-09-09T16:54:00Z")
    later, _ = rt.build_incident_feed(inputs, since=SINCE, now=NOW)
    vub4 = later.set_index("row_id").loc["nordpool:8784de6c-6f8d-4d94-8269-7286a4b730c8/44W-T-YT-1000182@2"]
    assert vub4["tp_state"] == rt.TP_MATCHED
    truncated = rt.RemitInputs(inputs.messages, tuple(e for e in inputs.tp_events
                                                     if e.timestamp_published < pd.Timestamp("2026-09-20T00:00Z")), ())
    feed, _ = rt.build_incident_feed(truncated, since=SINCE, now=NOW)
    states = feed.set_index("row_id")["tp_state"]
    assert states["nordpool:8784de6c-6f8d-4d94-8269-7286a4b730c8/44W-T-YT-1000182@2"] == rt.TP_NO_DATA
    with pytest.raises(rt.TickerDataError):
        rt.build_incident_feed(inputs, since=NOW, now=SINCE)
    with pytest.raises(rt.TickerDataError):
        rt.build_incident_feed(inputs, since=SINCE.tz_localize(None), now=NOW)
    with pytest.raises(rt.TickerDataError):
        rt.build_incident_feed(inputs, since=SINCE, now=NOW, regions=["DE", "Baltics"])
    de_only, _ = rt.build_incident_feed(inputs, since=SINCE, now=NOW, regions=["DE", "FR"])
    assert de_only.empty


def test_filter_and_kpis(tmp_path: Path) -> None:
    feed, _ = rt.build_incident_feed(fixture_inputs(tmp_path), since=SINCE, now=NOW)
    kpis = rt.feed_kpis(feed)
    assert kpis["rows"] == 11 and kpis["matched"] == 7 and kpis["with_badges"] == 1
    assert kpis["new_outages"] == 6 and kpis["new_mw"] == 1600 + 240 + 160 + 80 + 160 + 160
    assert math.isclose(kpis["median_latency_s"], feed.loc[feed["tp_state"] == rt.TP_MATCHED, "latency_s"].median())
    big = rt.filter_feed(feed, min_unavailable_mw=300)
    assert set(big["unavailable_mw"]) == {1600.0, 301.0}
    assert set(rt.filter_feed(feed, min_unavailable_mw=1600)["unavailable_mw"]) == {1600.0}   # ≥, not >
    withdrawn = feed.copy()
    withdrawn.loc[withdrawn["unit_name"] == "B2", "event_status"] = "dismissed"
    assert "B2" in set(rt.filter_feed(withdrawn, min_unavailable_mw=1000)["unit_name"])  # withdrawals always shown
    assert len(rt.filter_feed(feed, only_exposure=True)) == 1
    assert rt.feed_kpis(feed.iloc[0:0])["rows"] == 0


def test_ticker_html_escapes_free_text_and_shows_badges_and_latency(tmp_path: Path) -> None:
    feed, _ = rt.build_incident_feed(fixture_inputs(tmp_path), since=SINCE, now=NOW)
    rows = cm.records(feed)
    hostile = {**rows[0], "unit_name": "<script>x</script>", "reason_text": "a & b <b>", "publisher": "\"P\""}
    card = rt.incident_card_html(hostile)
    assert "<script>" not in card and "&lt;script&gt;" in card and "a &amp; b &lt;b&gt;" in card
    html = rt.feed_html(feed)
    assert html.count("class='rt-card") == 11
    assert "▼ SHORT · Victim FORTUM.HE (s=0.25, 400 MW)" in html
    assert "⚡ Nord Pool 0.0 min (2 s) vor ENTSO-E TP" in html            # Alholmens: Δ 2.0 s
    assert "Erstmeldung 3.6 h vor dem frühesten TP-Stempel" in html
    assert "TP: kein Gegenstück mit gleichem Inhalt" in html
    tp_first = {**rows[0], "tp_state": rt.TP_MATCHED, "latency_s": -22.0, "tp_revision": 1,
                "tp_published_utc": NOW, "source": c.SOURCE_EEX, "outage_lead_s": math.nan}
    assert "ENTSO-E TP 0.4 min (22 s) früher als EEX" in rt.latency_html(tp_first)
    no_data = {**rows[0], "tp_state": rt.TP_NO_DATA, "outage_lead_s": math.nan}
    assert "TP-Daten enden vor dieser Meldung" in rt.latency_html(no_data)
    dismissed = rt.incident_card_html({**rows[0], "event_status": "dismissed"})
    assert "rt-dismissed" in dismissed and "✖ zurückgezogen" in dismissed


def test_badges_split_victims_and_beneficiaries_and_skip_unmapped_rows() -> None:
    group = pd.DataFrame([
        {"role": xm.ROLE_BENEFICIARY, "ticker": "RWE.DE", "direction": 1, "share": math.nan, "attributable_mw": 31.0},
        {"role": xm.ROLE_VICTIM, "ticker": "ENGI.PA", "direction": -1, "share": 0.4, "attributable_mw": 200.0},
        {"role": xm.ROLE_VICTIM, "ticker": "EDF", "direction": -1, "share": 0.6, "attributable_mw": 300.0},
        {"role": None, "ticker": None, "direction": 0, "share": math.nan, "attributable_mw": math.nan},
    ])
    victims, beneficiaries = rt._badges(group)
    assert [b.ticker for b in victims] == ["EDF", "ENGI.PA"]                       # largest share first
    assert beneficiaries == (rt.Badge("RWE.DE", xm.ROLE_BENEFICIARY, 1, None, 31.0),)
    assert beneficiaries[0].label == "LONG · Beneficiary"
    html = rt._badge_html(beneficiaries[0])
    assert "▲ LONG · Beneficiary RWE.DE (31 MW)" in html and cm.STATUS_GOOD in html


def test_ticker_fails_closed_when_a_frozen_dependency_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = fixture_inputs(tmp_path)
    monkeypatch.setattr(ld, "SPEC", ld.LatencySpec(client_spec_sha256="0" * 64))
    monkeypatch.setattr(rt, "match_tp_to_primary",
                        lambda tp, msgs: ld.match_tp_to_primary(tp, msgs, spec=ld.SPEC))
    with pytest.raises(ld.LatencySpecError):
        rt.build_incident_feed(inputs, since=SINCE, now=NOW)


# =====================================================================================================================
# Storage monitor (synthetic AGSI+ store)
# =====================================================================================================================
def _agsi_store(directory: Path, first: str = "2018-01-01", last: str = "2024-03-31") -> None:
    def record(day: str, cc: str, gas: float) -> dict[str, Any]:
        return {"name": cc, "code": cc, "url": cc, "gasDayStart": day, "gasInStorage": f"{gas:.4f}",
                "workingGasVolume": "100.0", "injection": "1.5", "withdrawal": "0.5", "full": f"{gas:.2f}",
                "trend": "0.1", "status": "C", "updatedAt": f"{day} 20:00:00", "info": []}

    def getter(url: str, params: Any, headers: Any) -> tuple[int, bytes]:
        days = pd.date_range(params["from"], params["to"], freq="D")
        offset = {"DE": 0.0, "NL": 2.0, "FR": -1.0, "IT": 1.0}[params["country"]]
        level = 40 + days.month.to_numpy() + days.day.to_numpy() / 100 + (days.year.to_numpy() - 2020) + offset
        data = [record(f"{d:%Y-%m-%d}", params["country"], v) for d, v in zip(days, level, strict=True)]
        return 200, json.dumps({"last_page": 1, "total": len(data), "dataset": "storage", "data": data}).encode()

    ag.download(first, last, directory=directory, key="k", pace_s=0, getter=getter, sleeper=lambda s: None)
    ag.build_store(first, last, directory=directory)


@pytest.fixture(scope="module")
def agsi_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("agsi")
    _agsi_store(directory)
    return directory


def test_seasonal_band_mean_is_the_stored_seasonal_mean(agsi_dir: Path) -> None:
    table = ag.load_storage_table(directory=agsi_dir)
    for zone in ag.ZONES:
        band = sm.seasonal_band(sm.zone_frame(table, zone))
        ok = np.isfinite(band["band_mean"].to_numpy())
        assert ok.sum() > 300
        assert np.allclose(band["band_mean"][ok], band["seasonal_mean_5y_pct"][ok], atol=1e-9)
        assert (band["band_min"][ok] <= band["band_mean"][ok]).all() and (band["band_mean"][ok] <= band["band_max"][ok]).all()
        assert np.isnan(band["band_mean"][~ok]).all() and np.isnan(band["band_min"][~ok]).all()
    eu4 = sm.seasonal_band(sm.zone_frame(table, "EU4")).set_index("gas_day")
    day = pd.Timestamp("2024-03-01")                            # level rises 1 pp per year → band = 2019 … 2023
    assert math.isclose(eu4.loc[day, "band_max"] - eu4.loc[day, "band_min"], 4.0, abs_tol=1e-9)
    assert math.isclose(eu4.loc[day, "sti_pp"], 3.0, abs_tol=1e-9)
    with pytest.raises(sm.StorageMonitorError):
        sm.zone_frame(table, "AT")


def test_headline_is_as_of_now_with_regime_percentile_and_week_change(agsi_dir: Path) -> None:
    table = ag.load_storage_table(directory=agsi_dir)
    now = pd.Timestamp("2024-03-10T12:00:00Z")
    visible = sm.published_before(table, now)
    assert pd.DatetimeIndex(visible["available_from_utc"]).max() < now
    assert visible["gas_day"].max() == pd.Timestamp("2024-03-08")   # gas day 9 is published 10.03. 23:00
    head = sm.storage_headline(visible, now).set_index("zone")
    assert list(head.index) == list(ag.ZONES) and not head["stale"].any()
    eu4 = head.loc["EU4"]
    assert eu4["gas_day"] == pd.Timestamp("2024-03-08") and eu4["regime"] == sm.REGIME_LOOSE
    assert math.isclose(eu4["sti_pp"], 3.0, abs_tol=1e-9) and math.isclose(eu4["fill_change_7d_pp"], 0.07, abs_tol=1e-9)
    assert 0.0 < eu4["sti_percentile"] <= 1.0
    stale = sm.storage_headline(visible, pd.Timestamp("2024-04-30T12:00:00Z"))
    assert stale["stale"].all() and (stale["regime"] == sm.REGIME_NA).all()
    assert sm.regime_of(-0.1) == sm.REGIME_TIGHT and sm.regime_of(0.0) == sm.REGIME_NA
    assert sm.regime_of(math.nan) == sm.REGIME_NA
    with pytest.raises(sm.StorageMonitorError):
        sm.published_before(table, pd.Timestamp("2024-03-10"))


def test_storage_figures(agsi_dir: Path) -> None:
    table = ag.load_storage_table(directory=agsi_dir)
    start = pd.Timestamp("2023-03-31T00:00:00Z")
    fig = sm.build_corridor_figure(sm.seasonal_band(sm.zone_frame(table, "DE")), "DE", start=start)
    assert [t.name for t in fig.data][1:] == ["5-J-Korridor (min-max)", "5-J-Mittel", "Füllstand DE"]
    assert pd.Timestamp(fig.data[3].x[0]) == pd.Timestamp("2023-03-31") and fig.data[1].fill == "tonexty"
    sti = sm.build_sti_figure(table, ["DE", "EU4"], start=start)
    assert [t.name for t in sti.data] == ["DE", "EU4"] and sti.data[1].line.width == 3


# =====================================================================================================================
# Streamlit runtime (AppTest): each tab renders without an exception
# =====================================================================================================================
def _gis_app(record_dir: str, now: str) -> None:
    import pandas as pd
    from pathlib import Path

    from src.dashboard.components.maritime_gis import render_maritime_gis

    render_maritime_gis(record_dir=Path(record_dir), now=pd.Timestamp(now))


def _draft_app(record_dir: str, now: str) -> None:
    import pandas as pd
    from pathlib import Path

    from src.dashboard.components.draft_analytics import render_draft_analytics

    render_draft_analytics(record_dir=Path(record_dir), now=pd.Timestamp(now))


def _remit_app(primary: list[str], tp: list[str], now: str) -> None:
    import pandas as pd
    from pathlib import Path

    from src.dashboard.components.remit_ticker import render_remit_ticker

    render_remit_ticker(primary_paths=[Path(p) for p in primary], tp_paths=[Path(p) for p in tp],
                        now=pd.Timestamp(now), refresh_seconds=None)


def _storage_app(agsi_dir: str, now: str) -> None:
    import pandas as pd
    from pathlib import Path

    from src.dashboard.components.storage_monitor import render_storage_monitor

    render_storage_monitor(agsi_dir=Path(agsi_dir), now=pd.Timestamp(now))


def _run(app: AppTest) -> AppTest:
    app.run(timeout=60)
    assert not app.exception, [e.value for e in app.exception]
    return app


def _metric_values(app: AppTest) -> list[str]:
    return [m.value for m in app.metric]


def test_render_gis_and_draft_tabs_with_and_without_ais_records(tmp_path: Path) -> None:
    empty = _run(AppTest.from_function(_gis_app, args=(str(tmp_path / "none"), "2026-09-28T10:00:00Z")))
    assert _metric_values(empty)[:5] == ["0", "0", "0", "0", "0"]
    assert any("Kein AIS-Record-Log" in i.value for i in empty.info)
    DailyJsonlLog(tmp_path).write(discharge_log())
    live = _run(AppTest.from_function(_gis_app, args=(str(tmp_path), "2026-09-28T10:00:00Z")))
    assert _metric_values(live)[:3] == ["1", "1", "1"]                    # one carrier, moored at Gate
    strict_toggle = live.toggle(key="gis_strict").set_value(True)
    assert strict_toggle is not None
    live.run(timeout=60)
    assert not live.exception and _metric_values(live)[1] == "1"          # the carrier broadcasts type 84
    draft = _run(AppTest.from_function(_draft_app, args=(str(tmp_path), "2026-10-01T00:00:00Z")))
    assert draft.selectbox(key="draft_mmsi").value == 111
    assert "-2.2 m" in _metric_values(draft)                            # live: 11.5 → 9.3 m
    manual = _run(AppTest.from_function(_draft_app, args=(str(tmp_path / "none"), "2026-10-01T00:00:00Z")))
    assert "-3.3 m" in _metric_values(manual) and any("gekappt" in w.value for w in manual.warning)


def test_render_remit_ticker_tab(tmp_path: Path) -> None:
    primary = tmp_path / "primary_umm_nordpool.jsonl"
    c.write_messages_jsonl(primary, fixture_messages())
    app = _run(AppTest.from_function(_remit_app, args=([str(primary)], [str(TP_FIXTURE)], "2026-10-01T08:00:00Z")))
    app.selectbox(key="remit_days").set_value(90)
    app.selectbox(key="remit_min_mw").set_value(0)
    app.run(timeout=60)
    assert not app.exception
    values = _metric_values(app)
    assert values[0] == "11" and values[3] == "7"
    html = " ".join(m.value for m in app.markdown)
    assert "FORTUM.HE" in html and "vor ENTSO-E TP" in html
    empty = _run(AppTest.from_function(_remit_app, args=([str(tmp_path / "none.jsonl")], [], "2026-10-01T08:00:00Z")))
    assert any("Keine Primär-REMIT-Daten" in i.value for i in empty.info)


def test_render_storage_tab(agsi_dir: Path, tmp_path: Path) -> None:
    app = _run(AppTest.from_function(_storage_app, args=(str(agsi_dir), "2024-03-10T12:00:00Z")))
    assert len(app.metric) == 5 and app.metric[4].value == f"{43.08 + 4 + 0.5:.1f} %"
    missing = _run(AppTest.from_function(_storage_app, args=(str(tmp_path), "2024-03-10T12:00:00Z")))
    assert any("AGSI+-Speichertabelle nicht verfügbar" in e.value for e in missing.error)


def test_app_registers_the_terminal_tabs_and_keeps_them_optional() -> None:
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    for name in ("render_maritime_gis", "render_draft_analytics", "render_remit_ticker", "render_storage_monitor"):
        assert source.count(name) == 2                                       # imported once, called once
    tree = ast.parse(source)
    guarded = [n for n in ast.walk(tree) if isinstance(n, ast.Try)
               and any(isinstance(s, ast.ImportFrom) and s.module and s.module.startswith("src.dashboard")
                       for s in n.body)]
    assert len(guarded) == 1 and guarded[0].handlers[0].type is not None
    assert isinstance(guarded[0].handlers[0].type, ast.Name) and guarded[0].handlers[0].type.id == "ImportError"


def test_requirements_list_the_terminal_packages() -> None:
    lines = {line.split(">=")[0].split("==")[0].strip() for line in
             (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")}
    assert {"pydeck", "plotly", "streamlit"} <= lines
