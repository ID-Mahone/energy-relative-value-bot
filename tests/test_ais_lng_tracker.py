"""Alt-data module 3: LNG terminal registry, AIS ship tracker and the unloading-event metric.

Offline and synthetic only - no test touches the network, a real price, a real return or the trial log.

Payload provenance:
* NMEA reference vectors ``REF_*`` are the public AIVDM test vectors of the gpsd / pyais test suites; the expected
  values were decoded independently with ``pyais`` 3.2.3 during development.
* ``LNG_TYPE5`` / ``LNG_TYPE1`` were produced by the test encoder below and decoded independently with ``pyais`` 3.2.3
  (84 = ``Tanker_HazardousCategory_D``, draught 11.6 m, destination "FR MONTOIR").
* ``REAL_POSITION`` is a real aisstream.io message as published (paulfedory.com, 2024-12-09); the static-data
  payloads follow the field list of the aisstream message model (github.com/aisstream/ais-message-models).
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import math
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data import ais_ship_tracker as ais
from src.data import lng_terminal_registry as reg
from src.features import lng_supply_metrics as lsm

ROOT = Path(__file__).resolve().parents[1]
PINNED_SPEC_SHA256 = "fd271b023ed2ad455fd555b8ce4821d7dae81bd5cc2f8eb978cb43d88a72651f"
PINNED_REGISTRY_SHA256 = "b58817c7a85bf5dc0d28239c7ff1775e751830a331ad5d3d654eeaadc416e98a"
PINNED_INGEST_SHA256 = "971dfdd31731a14db6f14504f7eda002b51498cefae1c2bce1371ae1c899375e"
KEY = "sEcReT-aIs-kEy-42"
T0 = pd.Timestamp("2026-10-05 00:00", tz="UTC")
H = pd.Timedelta(hours=1)

REF_TYPE1 = "!AIVDM,1,1,,B,15M67FC000G?ufbE`FepT@3n00Sa,0*5C"
REF_TYPE1_MOORED = "!AIVDM,1,1,,B,177KQJ5000G?tO`K>RA1wUbN0TKH,0*5C"
REF_TYPE2 = "!AIVDM,1,1,,B,25Cjtd0Oj;Jp7ilG7=UkKBoB0<06,0*60"
REF_TYPE3 = "!AIVDM,1,1,,A,38Id705000rRVJhE7cl9n;160000,0*40"
REF_TYPE5 = ("!AIVDM,2,1,1,A,55?MbV02;H;s<HtKR20EHE:0@T4@Dn2222222216L961O5Gf0NSQEp6ClRp8,0*1C",
             "!AIVDM,2,2,1,A,88888888880,2*25")
LNG_TYPE1 = "!AIVDM,1,1,,A,19NSTLEP01On=ipK4=O4lWl00000,0*64"
LNG_TYPE5 = ("\\c:1791180000*5E\\!AIVDM,2,1,3,A,59NSTL@2Fe3tCD4;L00hpN1@E=@E80000000001DO@dGG6SfNM1T`3CkU3jD,0*57",
             "\\c:1791180000*5E\\!AIVDM,2,2,3,A,P0000000000,2*47")
REAL_POSITION = json.dumps({
    "Message": {"PositionReport": {
        "Cog": 91, "CommunicationState": 59916, "Latitude": 42.30840333333333, "Longitude": -83.083435,
        "MessageID": 3, "NavigationalStatus": 5, "PositionAccuracy": True, "Raim": False, "RateOfTurn": 0,
        "RepeatIndicator": 0, "Sog": 0, "Spare": 0, "SpecialManoeuvreIndicator": 0, "Timestamp": 42,
        "TrueHeading": 43, "UserID": 538006783, "Valid": True}},
    "MessageType": "PositionReport",
    "MetaData": {"MMSI": 538006783, "MMSI_String": 538006783, "ShipName": "FEDERAL OSHIMA      ",
                 "latitude": 42.30840333333333, "longitude": -83.083435,
                 "time_utc": "2024-12-09 02:27:43.237370229 +0000 UTC"}})


# =====================================================================================================================
# Test encoders (NMEA 6-bit armour, aisstream JSON)
# =====================================================================================================================
_SIXBIT = "@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_ !\"#$%&'()*+,-./0123456789:;<=>?"


def _u(value: int, length: int) -> str:
    return format(value & ((1 << length) - 1), f"0{length}b")


def _txt(text: str, chars: int) -> str:
    return "".join(_u(_SIXBIT.index(c), 6) for c in text.upper().ljust(chars, "@")[:chars])


def _xor(text: str) -> int:
    value = 0
    for char in text:
        value ^= ord(char)
    return value


def type1_bits(mmsi: int, lat: float, lon: float, sog: float, *, cog: float = 0.0, heading: int = 511,
               status: int = 0, msg_type: int = 1, raw: dict[str, int] | None = None) -> str:
    raw = raw or {}
    return (_u(msg_type, 6) + _u(0, 2) + _u(mmsi, 30) + _u(status, 4) + _u(-128, 8)
            + _u(raw.get("sog", round(sog * 10)), 10) + _u(0, 1) + _u(raw.get("lon", round(lon * 600_000)), 28)
            + _u(raw.get("lat", round(lat * 600_000)), 27) + _u(raw.get("cog", round(cog * 10)), 12)
            + _u(heading, 9) + _u(0, 6) + _u(0, 2) + _u(0, 3) + _u(0, 1) + _u(0, 19))


def type5_bits(mmsi: int, draught: float, *, imo: int = 9876543, call: str = "D5AB7", name: str = "LNG TESTER",
               ship_type: int = 84, dims: tuple[int, int, int, int] = (250, 44, 23, 23),
               eta: tuple[int, int, int, int] = (10, 7, 14, 30), dest: str = "FR MONTOIR") -> str:
    a, b, c, d = dims
    return (_u(5, 6) + _u(0, 2) + _u(mmsi, 30) + _u(0, 2) + _u(imo, 30) + _txt(call, 7) + _txt(name, 20)
            + _u(ship_type, 8) + _u(a, 9) + _u(b, 9) + _u(c, 6) + _u(d, 6) + _u(1, 4) + _u(eta[0], 4)
            + _u(eta[1], 5) + _u(eta[2], 5) + _u(eta[3], 6) + _u(round(draught * 10), 8) + _txt(dest, 20)
            + _u(0, 1) + _u(0, 1))


def nmea(bits: str, *, seq: str = "1", channel: str = "A", when: pd.Timestamp | None = None,
         talker: str = "AIVDM", chunk: int = 60) -> list[str]:
    fill = (-len(bits)) % 6
    bits += "0" * fill
    values = (int(bits[i:i + 6], 2) for i in range(0, len(bits), 6))
    payload = "".join(chr(v + 48 if v < 40 else v + 56) for v in values)
    parts = [payload[i:i + chunk] for i in range(0, len(payload), chunk)]
    out = []
    for number, part in enumerate(parts, start=1):
        body = f"{talker},{len(parts)},{number},{seq if len(parts) > 1 else ''},{channel},{part}," \
               f"{fill if number == len(parts) else 0}"
        sentence = f"!{body}*{_xor(body):02X}"
        if when is not None:
            tag = f"c:{int(when.timestamp())}"
            sentence = f"\\{tag}*{_xor(tag):02X}\\{sentence}"
        out.append(sentence)
    return out


def go_time(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d %H:%M:%S.") + f"{ts.microsecond:06d}000 +0000 UTC"


def stream_position(mmsi: int, when: pd.Timestamp, lat: float, lon: float, sog: float, name: str = "LNG TESTER") -> str:
    return json.dumps({
        "Message": {"PositionReport": {
            "Cog": 90.0, "CommunicationState": 0, "Latitude": lat, "Longitude": lon, "MessageID": 1,
            "NavigationalStatus": 5 if sog < 1 else 0, "PositionAccuracy": True, "Raim": False, "RateOfTurn": 0,
            "RepeatIndicator": 0, "Sog": sog, "Spare": 0, "SpecialManoeuvreIndicator": 0, "Timestamp": 0,
            "TrueHeading": 511, "UserID": mmsi, "Valid": True}},
        "MessageType": "PositionReport",
        "MetaData": {"MMSI": mmsi, "MMSI_String": mmsi, "ShipName": name, "latitude": lat, "longitude": lon,
                     "time_utc": go_time(when)}})


def stream_static(mmsi: int, when: pd.Timestamp, draught: float, *, ship_type: int = 84,
                  dims: tuple[int, int, int, int] = (250, 44, 23, 23), name: str = "LNG TESTER@@@@@@@@@@",
                  imo: int = 9876543, dest: str = "FRMTX@@@", eta: tuple[int, int, int, int] = (10, 7, 14, 30)) -> str:
    return json.dumps({
        "Message": {"ShipStaticData": {
            "AisVersion": 1, "CallSign": "D5AB7", "Destination": dest,
            "Dimension": {"A": dims[0], "B": dims[1], "C": dims[2], "D": dims[3]},
            "Dte": False, "Eta": {"Day": eta[1], "Hour": eta[2], "Minute": eta[3], "Month": eta[0]}, "FixType": 1,
            "ImoNumber": imo, "MaximumStaticDraught": draught, "MessageID": 5, "Name": name, "RepeatIndicator": 0,
            "Spare": False, "Type": ship_type, "UserID": mmsi, "Valid": True}},
        "MessageType": "ShipStaticData",
        "MetaData": {"MMSI": mmsi, "MMSI_String": mmsi, "ShipName": name.replace("@", " "), "latitude": 47.3,
                     "longitude": -2.1, "time_utc": go_time(when)}})


# =====================================================================================================================
# Record-level voyage builder
# =====================================================================================================================
MODERN = (250, 44, 23, 23)          # LOA 294 m, beam 46 m → modern 174k m³
SMALL = (100, 20, 10, 10)           # LOA 120 m → small-scale


def stat(mmsi: int, when: pd.Timestamp, draught: float | None, *, ship_type: int | None = 84,
         dims: tuple[int, int, int, int] | None = MODERN, name: str = "LNG TESTER",
         imo: int | None = 9876543) -> ais.AisStatic:
    a, b, c, d = dims if dims is not None else (None, None, None, None)
    return ais.AisStatic(mmsi, 5, when, when, imo, "D5AB7", name, ship_type, a, b, c, d, draught, "GATE", None, None,
                         ais.SOURCE_AISSTREAM)


def pos(mmsi: int, when: pd.Timestamp, where: tuple[float, float], sog: float = 0.1) -> ais.AisPosition:
    return ais.AisPosition(mmsi, 1, when, when, where[0], where[1], sog, 0.0, None, 5, None, ais.SOURCE_AISSTREAM)


def berth(berth_id: str) -> tuple[float, float]:
    for terminal in reg.TERMINALS:
        for b in terminal.berths:
            if b.berth_id == berth_id:
                return b.lat, b.lon
    raise KeyError(berth_id)


def offset(point: tuple[float, float], km_north: float) -> tuple[float, float]:
    return point[0] + km_north / 111.195, point[1]


def call(mmsi: int, berth_id: str, start: pd.Timestamp, *, dwell_h: float = 24.0, arrive: float | None = 11.6,
         update: float | None = 9.3, update_at_h: float | None = 20.25, step_h: float = 0.5,
         heartbeat_h: float | None = None, arrival_static_h: float = -2.0, **static_kwargs: Any) -> list[ais.AisRecord]:
    """One berth call: approach static, positions inside every ``step_h``, departure, optional draught update."""
    here = berth(berth_id)
    records: list[ais.AisRecord] = []
    if arrive is not None:
        records.append(stat(mmsi, start + arrival_static_h * H, arrive, **static_kwargs))
    records.append(pos(mmsi, start - H, offset(here, 3.0), sog=10.0))
    steps = int(round(dwell_h / step_h))
    records.extend(pos(mmsi, start + k * step_h * H, here) for k in range(steps + 1))
    records.append(pos(mmsi, start + (dwell_h + 0.5) * H, offset(here, 3.0), sog=8.0))
    if heartbeat_h is not None and arrive is not None:
        k = 1
        while k * heartbeat_h < (update_at_h if update_at_h is not None else dwell_h + 80):
            records.append(stat(mmsi, start + k * heartbeat_h * H + pd.Timedelta(minutes=7), arrive, **static_kwargs))
            k += 1
    if update is not None and update_at_h is not None:
        records.append(stat(mmsi, start + update_at_h * H, update, **static_kwargs))
    return sorted(records, key=lambda r: r.received_at_utc)


def run(records: Sequence[ais.AisRecord], spec: lsm.LngSupplySpec = lsm.SPEC,
        until: pd.Timestamp | None = None) -> lsm.DetectionResult:
    return lsm.detect_events(records, spec, until=until)


def outcomes(result: lsm.DetectionResult) -> list[str]:
    return [v.outcome for v in result.visits]


# =====================================================================================================================
# Specification freeze
# =====================================================================================================================
def test_specification_is_frozen() -> None:
    assert lsm.SPEC.sha256() == PINNED_SPEC_SHA256
    assert lsm.FROZEN_SPEC_SHA256 == PINNED_SPEC_SHA256
    assert lsm.SPEC.version == "ais-lng-v1-2026-10-01"
    assert lsm.SPEC.event_threshold_m == 1.0 and lsm.SPEC.sensitivity_thresholds_m == (1.5, 2.0, 3.0)
    assert (lsm.SPEC.min_dwell_hours, lsm.SPEC.max_dwell_days, lsm.SPEC.follow_up_hours) == (6.0, 10.0, 72.0)
    assert lsm.SPEC.ship_type_filter == reg.SHIP_TYPE_FILTER_TANKER and lsm.SPEC.min_loa_m == 100.0
    assert lsm.verify_freeze() == []


def test_registry_and_recorder_hashes_are_pinned_into_the_spec() -> None:
    assert reg.registry_sha256() == PINNED_REGISTRY_SHA256 == lsm.SPEC.registry_sha256
    assert ais.INGEST_SPEC.sha256() == PINNED_INGEST_SHA256 == lsm.SPEC.ingest_spec_sha256
    assert reg.REGISTRY_VERSION == "lng-terminals-v1-2026-10-01"
    assert ais.INGEST_SPEC.version == "ais-ingest-v1-2026-10-01"


def test_spec_changes_change_the_hash_and_invalid_specs_are_refused() -> None:
    assert replace(lsm.SPEC, event_threshold_m=3.0, sensitivity_thresholds_m=(1.5, 2.0)).sha256() != lsm.SPEC.sha256()
    assert replace(lsm.SPEC, min_dwell_hours=8.0).sha256() != lsm.SPEC.sha256()
    assert replace(lsm.SPEC, ship_type_filter=reg.SHIP_TYPE_FILTER_STRICT_84).sha256() != lsm.SPEC.sha256()
    assert replace(ais.INGEST_SPEC, watch_radius_m=6_000.0).sha256() != ais.INGEST_SPEC.sha256()
    for bad in ({"event_threshold_m": 0.2}, {"sensitivity_thresholds_m": (2.0, 1.5)},
                {"sensitivity_thresholds_m": (1.0, 2.0)}, {"arrival_grace_hours": 7.0}, {"follow_up_hours": 96.0},
                {"moored_max_sog_kn": 5.0}, {"ship_type_filter": "all"}, {"aggregation_keys": ("zone",)}):
        with pytest.raises(lsm.LngSupplyError):
            replace(lsm.SPEC, **bad)
    with pytest.raises(ais.AisConfigError):
        replace(ais.INGEST_SPEC, max_follow_up_mmsis=201)
    with pytest.raises(ais.AisConfigError):
        replace(ais.INGEST_SPEC, message_types=("PositionReport",))


def test_changed_registry_or_recorder_fails_closed() -> None:
    with pytest.raises(lsm.LngSupplyError, match="Registry"):
        lsm.UnloadingDetector(replace(lsm.SPEC, registry_sha256="0" * 64))
    with pytest.raises(lsm.LngSupplyError, match="Recorder"):
        lsm.UnloadingDetector(replace(lsm.SPEC, ingest_spec_sha256="0" * 64))
    problems = lsm.verify_freeze(replace(lsm.SPEC, min_dwell_hours=8.0))
    assert len(problems) == 1 and "eingefroren" in problems[0]


def _imports(module: str) -> set[str]:
    tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
    return {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | \
           {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}


MODULES = ("src/data/lng_terminal_registry.py", "src/data/ais_ship_tracker.py", "src/features/lng_supply_metrics.py")


def test_modules_never_read_prices_or_returns() -> None:
    forbidden = ("futures", "daily_fetcher", "intraday", "yfinance", "benchmark", "commodity", "entsoe", "analysis",
                 "backtest", "signals", "portfolio")
    for module in MODULES:
        imported = _imports(module)
        assert not any(word in m for m in imported for word in forbidden), (module, imported)
    assert not any(m.startswith("src.features") for m in _imports("src/data/ais_ship_tracker.py"))


def test_no_broad_exception_handlers() -> None:
    for module in MODULES:
        tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"{module}:{node.lineno} bare except"
                names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
                assert not names & {"Exception", "BaseException"}, f"{module}:{node.lineno} broad except"


# =====================================================================================================================
# Terminal registry
# =====================================================================================================================
def test_registry_covers_the_mission_terminals() -> None:
    names = " ".join(f"{t.name} {t.terminal_id}" for t in reg.TERMINALS)
    for required in ("Gate", "Eems", "Wilhelmshaven", "Brunsbüttel", "Dunkerque", "Montoir", "Zeebrugge", "Grain",
                     "Dragon", "South Hook"):
        assert required in names, required
    assert {t.country for t in reg.TERMINALS} == set(reg.COUNTRIES) == {"NL", "DE", "FR", "BE", "GB"}
    assert "FR_LE_HAVRE" in reg.EXCLUDED_TERMINALS
    assert all(t.kind == reg.FSRU for t in reg.TERMINALS if t.terminal_id.startswith("DE_"))


def test_every_berth_locates_to_its_terminal_and_nothing_else() -> None:
    for terminal in reg.TERMINALS:
        for b in terminal.berths:
            hit = reg.locate(b.lat, b.lon)
            assert hit is not None and hit.terminal.terminal_id == terminal.terminal_id and hit.berth == b
    assert reg.locate(*offset(berth("FR_DKK_JETTY"), 2.0)) is None
    for berth_id in ("FR_DKK_JETTY", "GB_DRAGON_JETTY", "DE_WHV1_ESPERANZA"):     # single-berth terminals
        assert reg.locate(*offset(berth(berth_id), 0.49)) is not None
        assert reg.locate(*offset(berth(berth_id), 0.51)) is None
        assert reg.locate(*offset(berth(berth_id), -0.51)) is None
    assert reg.locate(91.0, 181.0) is None and reg.locate(None, 4.0) is None and reg.locate(math.nan, 4.0) is None


def test_geofences_of_different_terminals_never_overlap() -> None:
    ts = reg.TERMINALS
    gaps = [reg.haversine_m(a.lat, a.lon, b.lat, b.lon) - a.radius_m - b.radius_m
            for i, x in enumerate(ts) for y in ts[i + 1:] for a in x.berths for b in y.berths]
    assert min(gaps) >= reg.MIN_TERMINAL_SEPARATION_M
    dragon, south_hook = berth("GB_DRAGON_JETTY"), berth("GB_SOUTHHOOK_B1")
    assert 5_500 < reg.haversine_m(*dragon, *south_hook) < 6_000
    assert reg.locate(dragon[0], dragon[1] - 0.003).terminal.terminal_id == "GB_DRAGON"  # type: ignore[union-attr]
    east_of_b1 = reg.locate(south_hook[0], south_hook[1] + 0.004)
    assert east_of_b1 is not None and east_of_b1.terminal.terminal_id == "GB_SOUTHHOOK"
    whv1, whv2 = berth("DE_WHV1_ESPERANZA"), berth("DE_WHV2_EXCELSIOR")
    assert reg.locate(*whv1).terminal.terminal_id == "DE_WHV1"  # type: ignore[union-attr]
    assert reg.locate(*whv2).terminal.terminal_id == "DE_WHV2"  # type: ignore[union-attr]


def test_haversine_known_distances() -> None:
    assert reg.haversine_m(0.0, 0.0, 1.0, 0.0) == pytest.approx(111_195.0, rel=1e-4)
    assert reg.haversine_m(51.5074, -0.1278, 48.8566, 2.3522) == pytest.approx(343_550.0, rel=2e-3)


def test_ship_type_filter_accepts_the_tanker_family_and_flags_84() -> None:
    assert reg.SHIP_TYPE_TANKER_HAZARD_OS == 84
    for ship_type in (80, 81, 84, 89):
        assert reg.is_lng_candidate_ship_type(ship_type)
    assert reg.is_lng_candidate_ship_type(84, reg.SHIP_TYPE_FILTER_STRICT_84)
    assert not reg.is_lng_candidate_ship_type(81, reg.SHIP_TYPE_FILTER_STRICT_84)
    for ship_type in (None, 0, 70, 79, 90):
        assert not reg.is_lng_candidate_ship_type(ship_type)
    with pytest.raises(ValueError):
        reg.is_lng_candidate_ship_type(84, "lng_only")


def test_stationary_units_match_by_imo_mmsi_and_name() -> None:
    assert reg.stationary_unit(imo=9780354).name == "HOEGH ESPERANZA"  # type: ignore[union-attr]
    assert reg.stationary_unit(mmsi=538007664).name == "HOEGH ESPERANZA"  # type: ignore[union-attr]
    assert reg.stationary_unit(name="Höegh Gannet").terminal_id == "DE_BRB"  # type: ignore[union-attr]
    assert reg.stationary_unit(name="GOLAR@IGLOO@@@").name == "ENERGOS IGLOO"  # type: ignore[union-attr]
    assert reg.stationary_unit(mmsi=636019825, imo=9876543, name="LNG TESTER") is None
    assert reg.stationary_unit() is None


def test_vessel_classes_by_length_overall() -> None:
    cases = {99.9: None, 100.0: "small_scale", 159.9: "small_scale", 160.0: "mid_scale", 287.9: "conventional",
             288.0: "modern", 294.0: "modern", 299.0: "modern", 315.0: "q_flex", 345.0: "q_max", 350.0: None}
    for loa, expected in cases.items():
        cls = reg.vessel_class_for(loa)
        assert (cls.name if cls else None) == expected, loa
    assert reg.vessel_class_for(None) is None and reg.vessel_class_for(math.nan) is None


def test_conversion_of_a_full_modern_cargo() -> None:
    assert reg.lng_m3_to_gas_mcm(174_000) == pytest.approx(101.79)
    assert reg.lng_m3_to_gwh(174_000) == pytest.approx(174_000 * 24.02 * 0.29307107 / 1_000)
    assert reg.lng_m3_to_gwh(174_000) == pytest.approx(1_224.885, abs=1e-3)


def test_approach_boxes_contain_berths_and_use_the_aisstream_corner_format() -> None:
    for terminal in reg.TERMINALS:
        box = terminal.approach_box()
        assert all(box.contains(b.lat, b.lon) for b in terminal.berths)
        (s, w), (n, e) = box.as_aisstream()
        assert s < n and w < e and n - s == pytest.approx(0.6, abs=1e-3)
    sub = ais.approach_subscription().payload()
    assert len(sub["BoundingBoxes"]) == len(reg.TERMINALS) and "FiltersShipMMSI" not in sub
    assert sub["FilterMessageTypes"] == ["PositionReport", "ShipStaticData"]


# =====================================================================================================================
# NMEA decoder
# =====================================================================================================================
NOW = pd.Timestamp("2026-10-01 12:00", tz="UTC")


def test_reference_position_vectors() -> None:
    asm = ais.NmeaAssembler()
    expected = {REF_TYPE1: (366053209, 1, 37.802118, -122.341618, 0.0, 219.3, 1, 3),
                REF_TYPE1_MOORED: (477553000, 1, 47.582833, -122.345833, 0.0, 51.0, 181, 5),
                REF_TYPE2: (356302000, 2, 40.392358, -71.626143, 13.9, 87.7, 91, 0),
                REF_TYPE3: (563808000, 3, 36.91, -76.327533, 0.0, 252.0, 352, 5)}
    for sentence, (mmsi, msg_type, lat, lon, sog, cog, heading, status) in expected.items():
        record = asm.feed(sentence, NOW)
        assert isinstance(record, ais.AisPosition)
        assert (record.mmsi, record.msg_type, record.latitude, record.longitude, record.speed_over_ground,
                record.course_over_ground, record.true_heading, record.nav_status) == \
               (mmsi, msg_type, lat, lon, sog, cog, heading, status)
        assert record.received_at_utc == NOW and record.station_time_utc is None


def test_reference_static_voyage_vector_two_fragments() -> None:
    asm = ais.NmeaAssembler()
    assert asm.feed(REF_TYPE5[0], NOW) is None
    record = asm.feed(REF_TYPE5[1], NOW)
    assert isinstance(record, ais.AisStatic)
    assert (record.mmsi, record.imo, record.call_sign, record.ship_name, record.ship_type) == \
           (351759000, 9134270, "3FOF8", "EVER DIADEM", 70)
    assert (record.dim_a, record.dim_b, record.dim_c, record.dim_d, record.loa_m, record.beam_m) == \
           (225, 70, 1, 31, 295.0, 32.0)
    assert record.current_draft == 12.2 and record.destination_port == "NEW YORK"
    assert record.eta_raw == (5, 15, 14, 0) and record.eta_utc == pd.Timestamp("2026-05-15 14:00", tz="UTC")


def test_synthetic_lng_carrier_payloads_decode_like_pyais() -> None:
    asm = ais.NmeaAssembler()
    position = asm.feed(LNG_TYPE1, NOW)
    assert isinstance(position, ais.AisPosition)
    assert (position.mmsi, position.latitude, position.longitude, position.speed_over_ground,
            position.course_over_ground, position.true_heading, position.nav_status) == \
           (636019825, 47.3009, -2.1375, 0.1, 123.4, 250, 5)
    assert asm.feed(LNG_TYPE5[0], replay=True) is None
    static = asm.feed(LNG_TYPE5[1], replay=True)
    assert isinstance(static, ais.AisStatic)
    assert (static.ship_name, static.ship_type, static.imo, static.current_draft, static.destination_port) == \
           ("LNG TESTER", 84, 9876543, 11.6, "FR MONTOIR")
    assert static.loa_m == 294.0 and static.beam_m == 46.0
    assert static.received_at_utc == static.station_time_utc == pd.Timestamp(1791180000, unit="s", tz="UTC")
    assert static.source == ais.SOURCE_NMEA_REPLAY
    assert static.eta_utc == pd.Timestamp("2026-10-07 14:30", tz="UTC")


def test_encoder_round_trip_including_southern_and_western_hemispheres() -> None:
    asm = ais.NmeaAssembler()
    for lat, lon in ((-33.8568, 151.2153), (47.2992, -2.1436), (0.0, 0.0), (-0.5, -0.5)):
        record = asm.feed(nmea(type1_bits(123456789, lat, lon, 12.3, cog=359.9, heading=359))[0], NOW)
        assert isinstance(record, ais.AisPosition)
        assert (record.latitude, record.longitude, record.speed_over_ground, record.course_over_ground,
                record.true_heading) == (lat, lon, 12.3, 359.9, 359)


def test_not_available_values_become_none() -> None:
    asm = ais.NmeaAssembler()
    raw = {"lat": 91 * 600_000, "lon": 181 * 600_000, "sog": 1023, "cog": 3600}
    record = asm.feed(nmea(type1_bits(1, 0, 0, 0, heading=511, raw=raw))[0], NOW)
    assert isinstance(record, ais.AisPosition)
    assert (record.latitude, record.longitude, record.speed_over_ground, record.course_over_ground,
            record.true_heading, record.has_position) == (None, None, None, None, None, False)
    lines = nmea(type5_bits(2, 0.0, imo=0, ship_type=0, dims=(0, 0, 0, 0), eta=(0, 0, 24, 60), dest=""), seq="7")
    asm.feed(lines[0], NOW)
    static = asm.feed(lines[1], NOW)
    assert isinstance(static, ais.AisStatic)
    assert (static.current_draft, static.imo, static.ship_type, static.loa_m, static.beam_m, static.eta_utc,
            static.destination_port) == (None, None, None, None, None, None, None)


def test_checksums_tag_blocks_and_malformed_lines_are_refused() -> None:
    asm = ais.NmeaAssembler()
    with pytest.raises(ais.AisPayloadError, match="Prüfsumme"):
        asm.feed(REF_TYPE1[:-2] + "00", NOW)
    with pytest.raises(ais.AisPayloadError, match="Tag-Block-Prüfsumme"):
        asm.feed("\\c:1791180000*00\\" + REF_TYPE1, NOW)
    with pytest.raises(ais.AisPayloadError, match="Replay ohne"):
        asm.feed(REF_TYPE1, replay=True)
    with pytest.raises(ais.AisPayloadError, match="Kein AIVDM"):
        asm.feed("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47", NOW)
    with pytest.raises(ais.AisPayloadError, match="zu kurz|Bits"):
        asm.feed(nmea("000001" + "0" * 30)[0], NOW)
    ms = nmea(type1_bits(3, 51.0, 3.0, 1.0), when=None)[0]
    tag = "c:1791180000123"
    record = asm.feed(f"\\{tag}*{_xor(tag):02X}\\{ms}", replay=True)
    assert record is not None and record.received_at_utc == pd.Timestamp(1791180000123, unit="ms", tz="UTC")
    for talker in ("BSVDM", "AIVDO", "ABVDM"):
        assert asm.feed(nmea(type1_bits(4, 51.0, 3.0, 1.0), talker=talker)[0], NOW) is not None
    assert asm.feed(nmea(_u(18, 6) + "0" * 162)[0], NOW) is None and asm.counters["ignored_type"] == 1


def test_fragments_expire_out_of_order_fragments_assemble() -> None:
    asm = ais.NmeaAssembler()
    lines = nmea(type5_bits(5, 11.6), seq="4")
    assert asm.feed(lines[0], NOW) is None
    assert asm.feed(lines[1], NOW + pd.Timedelta(seconds=61)) is None
    assert asm.counters["fragment_expired"] == 1
    assert asm.feed(lines[1], NOW) is None
    record = asm.feed(lines[0], NOW + pd.Timedelta(seconds=1))
    assert isinstance(record, ais.AisStatic) and record.current_draft == 11.6


def test_station_time_after_receipt_is_refused() -> None:
    asm = ais.NmeaAssembler()
    late = NOW - pd.Timedelta(minutes=10)
    with pytest.raises(ais.AisPayloadError, match="nach dem Empfang"):
        asm.feed(nmea(type1_bits(6, 51.0, 3.0, 1.0), when=NOW)[0], late)
    with pytest.raises(ais.AisPayloadError, match="nach dem Empfang"):
        ais.parse_aisstream_message(REAL_POSITION, pd.Timestamp("2024-12-09 02:20", tz="UTC"))
    ok = ais.parse_aisstream_message(REAL_POSITION, pd.Timestamp("2024-12-09 02:30", tz="UTC"))
    assert ok is not None


def test_eta_resolution_around_the_year_end() -> None:
    dec = pd.Timestamp("2026-12-28 10:00", tz="UTC")
    assert ais.resolve_eta(1, 3, 6, 0, dec) == pd.Timestamp("2027-01-03 06:00", tz="UTC")
    jan = pd.Timestamp("2027-01-02 10:00", tz="UTC")
    assert ais.resolve_eta(12, 30, 6, 0, jan) == pd.Timestamp("2026-12-30 06:00", tz="UTC")
    assert ais.resolve_eta(2, 29, 0, 0, pd.Timestamp("2027-02-20", tz="UTC")) == pd.Timestamp("2028-02-29", tz="UTC")
    for invalid in ((0, 5, 5, 5), (5, 0, 5, 5), (5, 5, 24, 0), (5, 5, 5, 60), (13, 1, 1, 1)):
        assert ais.resolve_eta(*invalid, dec) is None
    assert ais.resolve_eta(2, 31, 0, 0, dec) is None


# =====================================================================================================================
# aisstream.io payloads
# =====================================================================================================================
def test_real_cached_position_payload() -> None:
    received = pd.Timestamp("2024-12-09 02:27:44", tz="UTC")
    record = ais.parse_aisstream_message(REAL_POSITION.encode("utf-8"), received)
    assert isinstance(record, ais.AisPosition)
    assert (record.mmsi, record.msg_type, record.nav_status, record.speed_over_ground, record.true_heading,
            record.course_over_ground, record.ship_name) == (538006783, 3, 5, 0.0, 43, 91.0, "FEDERAL OSHIMA")
    assert record.latitude == pytest.approx(42.308403) and record.longitude == pytest.approx(-83.083435)
    assert record.station_time_utc == pd.Timestamp("2024-12-09 02:27:43.237370229", tz="UTC")
    assert record.received_at_utc == received and record.event_time_utc == record.station_time_utc


def test_static_payload_fields() -> None:
    when = pd.Timestamp("2026-10-05 06:00:00.5", tz="UTC")
    record = ais.parse_aisstream_message(stream_static(636019825, when, 11.6), when + pd.Timedelta(seconds=1))
    assert isinstance(record, ais.AisStatic)
    assert (record.mmsi, record.imo, record.ship_name, record.ship_type, record.current_draft,
            record.destination_port, record.loa_m, record.beam_m) == \
           (636019825, 9876543, "LNG TESTER", 84, 11.6, "FRMTX", 294.0, 46.0)
    assert record.eta_utc == pd.Timestamp("2026-10-07 14:30", tz="UTC") and record.eta_raw == (10, 7, 14, 30)
    none = ais.parse_aisstream_message(stream_static(1, when, 0.0, dims=(0, 0, 0, 0), eta=(0, 0, 24, 60), imo=0,
                                                     ship_type=0, dest="@@@@"), when)
    assert isinstance(none, ais.AisStatic)
    assert (none.current_draft, none.loa_m, none.eta_utc, none.imo, none.ship_type, none.destination_port) == \
           (None, None, None, None, None, None)


def test_payload_variants_and_refusals() -> None:
    obj = json.loads(REAL_POSITION)
    obj["MetaData"] = {"MMSI": 538006783, "ShipName": "X", "Latitude": 1.0, "Longitude": 2.0,
                       "time_utc": "2024-12-09 02:27:43 +0000 UTC"}
    assert ais.parse_aisstream_message(json.dumps(obj), NOW) is not None
    obj["MetaData"]["MMSI"] = 1
    with pytest.raises(ais.AisPayloadError, match="UserID"):
        ais.parse_aisstream_message(json.dumps(obj), NOW)
    invalid = json.loads(REAL_POSITION)
    invalid["Message"]["PositionReport"]["Valid"] = False
    assert ais.parse_aisstream_message(json.dumps(invalid), NOW) is None
    other = {"MessageType": "StandardClassBPositionReport", "MetaData": {}, "Message": {}}
    assert ais.parse_aisstream_message(json.dumps(other), NOW) is None
    for bad in ("not json", "[1, 2]", json.dumps({"MessageType": "PositionReport", "MetaData": {"MMSI": 1}}),
                json.dumps({"MessageType": "PositionReport", "MetaData": {"MMSI": 1, "time_utc": "x"},
                            "Message": {"PositionReport": {"UserID": 1}}}), b"\xff\xfe"):
        with pytest.raises(ais.AisPayloadError):
            ais.parse_aisstream_message(bad, NOW)
    with pytest.raises(ais.AisStreamAuthError, match="Api Key"):
        ais.parse_aisstream_message(json.dumps({"error": "Api Key Is Not Valid"}), NOW)


class MemorySink:
    def __init__(self, fail: int = 0) -> None:
        self.records: list[ais.AisRecord] = []
        self.fail = fail

    def write(self, records: Sequence[ais.AisRecord]) -> None:
        if self.fail:
            self.fail -= 1
            raise OSError("disk full")
        self.records.extend(records)


def test_ingestor_counts_malformed_payloads_and_keeps_the_buffer_on_write_failure() -> None:
    sink = MemorySink(fail=1)
    ingestor = ais.AisIngestor(sink, flush_every=1)
    assert ingestor.handle_aisstream("garbage", NOW) is None and ingestor.counters["payload_error"] == 1
    gate = berth("NL_GATE_J1")
    assert ingestor.handle_aisstream(stream_position(7, NOW, *gate, 0.0), NOW + pd.Timedelta(seconds=1)) is not None
    assert ingestor.pending == 1 and sink.records == []
    assert ingestor.flush() and ingestor.pending == 0 and len(sink.records) == 1
    with pytest.raises(ais.AisStreamAuthError):
        ingestor.handle_aisstream(json.dumps({"error": "Api Key Is Not Valid"}), NOW)


# =====================================================================================================================
# Recording filter, subscription, key handling, log
# =====================================================================================================================
def test_filter_rate_limits_positions_but_always_keeps_geofence_transitions() -> None:
    f = ais.RecordingFilter()
    gate = berth("NL_GATE_J1")
    assert f.admit(stat(10, T0, 11.6))
    near = offset(gate, 3.0)
    assert f.admit(pos(10, T0, near, 10.0))
    assert not f.admit(pos(10, T0 + pd.Timedelta(seconds=30), near, 10.0))
    assert f.admit(pos(10, T0 + pd.Timedelta(seconds=40), gate))          # enters: transition
    assert not f.admit(pos(10, T0 + pd.Timedelta(seconds=50), gate))
    assert f.admit(pos(10, T0 + pd.Timedelta(seconds=101), gate))
    assert f.admit(pos(10, T0 + pd.Timedelta(seconds=105), near, 3.0))    # leaves: transition
    assert f.counters["position_rate_limited"] == 2


def test_filter_drops_far_or_non_tanker_traffic_but_keeps_any_vessel_inside_a_berth() -> None:
    f = ais.RecordingFilter()
    gate = berth("NL_GATE_J1")
    assert not f.admit(stat(20, T0, 8.0, ship_type=70))                 # container ship static
    assert not f.admit(pos(20, T0, offset(gate, 3.0), 10.0))            # near, not a tanker
    assert f.admit(pos(20, T0 + H, gate))                               # inside a berth: always (diagnostics)
    assert f.admit(stat(20, T0 + 2 * H, 8.0, ship_type=70))             # recent berth visitor: static kept
    assert f.admit(stat(21, T0, 11.0))
    assert not f.admit(pos(21, T0, offset(gate, 20.0), 12.0))           # tanker, 20 km away
    assert not f.admit(pos(22, T0, (91.0, 181.0), 0.0)) and f.counters["position_invalid"] == 1


def test_filter_static_heartbeat_and_change() -> None:
    f = ais.RecordingFilter()
    assert f.admit(stat(30, T0, 11.6))
    assert not f.admit(stat(30, T0 + pd.Timedelta(minutes=6), 11.6))
    assert f.admit(stat(30, T0 + pd.Timedelta(minutes=12), 9.4))                  # draught changed
    assert not f.admit(stat(30, T0 + pd.Timedelta(minutes=41), 9.4))
    assert f.admit(stat(30, T0 + pd.Timedelta(minutes=42), 9.4))                  # 30-min heartbeat


def test_follow_up_list_after_departure_expiry_and_cap() -> None:
    f = ais.RecordingFilter()
    gate = berth("NL_GATE_J2")
    for mmsi in (40, 41):
        f.admit(stat(mmsi, T0, 11.6))
        f.admit(pos(mmsi, T0 + H, gate))
    f.admit(pos(40, T0 + 30 * H, offset(gate, 4.0), 12.0))
    assert f.follow_up_mmsis(T0 + 31 * H) == (40,)                      # 41 is still inside
    assert f.follow_up_mmsis(T0 + H + 72 * H) == (40,)
    assert f.follow_up_mmsis(T0 + H + 72 * H + pd.Timedelta(seconds=1)) == ()
    capped = ais.RecordingFilter(replace(ais.INGEST_SPEC, max_follow_up_mmsis=2))
    for k, mmsi in enumerate((50, 51, 52)):
        capped.admit(stat(mmsi, T0, 11.6))
        capped.admit(pos(mmsi, T0 + k * H, gate))
        capped.admit(pos(mmsi, T0 + 10 * H, offset(gate, 4.0), 12.0))
    assert capped.follow_up_mmsis(T0 + 11 * H) == (51, 52)
    assert ais.follow_up_subscription(()) is None
    sub = ais.follow_up_subscription((52, 51))
    assert sub is not None and sub.payload()["FiltersShipMMSI"] == ["51", "52"]
    assert sub.payload()["BoundingBoxes"] == [[[-90.0, -180.0], [90.0, 180.0]]]


def test_filter_state_is_pruned_but_follow_up_vessels_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ais.RecordingFilter, "PRUNE_EVERY", 4)
    f = ais.RecordingFilter()
    gate = berth("NL_GATE_J1")
    f.admit(stat(80, T0, 11.6))
    f.admit(pos(80, T0 + H, gate))
    f.admit(pos(80, T0 + 2 * H, offset(gate, 4.0), 12.0))
    f.admit(stat(81, T0 + 60 * H, 11.0))                                # 4th record: prune, nothing stale yet
    assert f.follow_up_mmsis(T0 + 60 * H) == (80,) and f.counters["pruned"] == 0
    for k in range(4):
        f.admit(stat(82, T0 + (100 + k) * H, 11.0))                    # 8th record at T0+103h: 80 is stale (> 96 h)
    assert f.counters["pruned"] == 1 and f.follow_up_mmsis(T0 + 103 * H) == ()


def test_subscription_guards_and_key_handling() -> None:
    with pytest.raises(ais.AisConfigError, match="Vollstrom"):
        ais.Subscription((ais.GLOBAL_BOX,))
    with pytest.raises(ais.AisConfigError, match="200"):
        ais.Subscription((ais.GLOBAL_BOX,), tuple(range(1, 202)))
    with pytest.raises(ais.AisConfigError):
        ais.Subscription(())
    sub = ais.approach_subscription()
    sent = json.loads(sub.to_json(KEY))
    assert sent["APIKey"] == KEY and set(sent) == {"APIKey", "BoundingBoxes", "FilterMessageTypes"}
    assert KEY not in sub.redacted() and KEY not in repr(sub) and '"APIKey":"***"' in sub.redacted()
    with pytest.raises(ais.AisConfigError):
        sub.to_json("")
    assert ais.api_key_from_env({ais.API_KEY_ENV: f"  {KEY} "}) == KEY
    with pytest.raises(ais.AisConfigError, match="AISSTREAM_API_KEY"):
        ais.api_key_from_env({})


def test_record_log_round_trip_daily_files_and_truncated_last_line(tmp_path: Path) -> None:
    log = ais.DailyJsonlLog(tmp_path)
    records: list[ais.AisRecord] = [
        stat(60, T0 - pd.Timedelta(minutes=5), 11.6),
        pos(60, T0 + pd.Timedelta(minutes=5), berth("BE_ZEE_EAST")),
        ais.parse_aisstream_message(stream_static(61, T0, 9.3),  # type: ignore[list-item]
                                    T0 + pd.Timedelta(seconds=2)),
    ]
    log.write(records)
    assert sorted(p.name for p in tmp_path.glob("*.jsonl")) == ["2026-10-04.jsonl", "2026-10-05.jsonl"]
    assert ais.read_records(tmp_path) == sorted(records, key=lambda r: r.received_at_utc)
    with (tmp_path / "2026-10-05.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"kind": "position", "mm')
    assert len(ais.read_records(tmp_path)) == 3
    (tmp_path / "2026-10-06.jsonl").write_text('{"kind": "x"}\n{"kind": "position"}\n', encoding="utf-8")
    with pytest.raises(ais.AisLogError):
        ais.read_records(tmp_path)
    (tmp_path / "2026-10-06.jsonl").write_text('not json\n{"kind": "position"}\n', encoding="utf-8")
    with pytest.raises(ais.AisLogError, match="Zeile 1"):
        ais.read_records(tmp_path)


# =====================================================================================================================
# WebSocket stream (fake transport)
# =====================================================================================================================
class FakeWS:
    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.sent: list[str] = []

    async def send(self, message: str) -> None:
        self.sent.append(message)

    async def recv(self) -> str:
        if not self.script:
            raise ConnectionResetError("peer closed")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if item is None:
            await asyncio.sleep(1.0)
        return item


class FakeConnect:
    def __init__(self, sessions: list[FakeWS | BaseException]) -> None:
        self.sessions = list(sessions)
        self.opened: list[FakeWS] = []
        self.urls: list[str] = []

    def __call__(self, url: str) -> Any:
        self.urls.append(url)
        session = self.sessions.pop(0)

        @asynccontextmanager
        async def manager() -> AsyncIterator[FakeWS]:
            if isinstance(session, BaseException):
                raise session
            self.opened.append(session)
            yield session

        return manager()


class Clock:
    def __init__(self, start: pd.Timestamp, step_s: float = 1.0) -> None:
        self.now, self.step = start, pd.Timedelta(seconds=step_s)

    def __call__(self) -> pd.Timestamp:
        self.now += self.step
        return self.now


def test_stream_subscribes_first_with_the_key_and_feeds_the_ingestor(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    sink = MemorySink()
    ingestor = ais.AisIngestor(sink, flush_every=1)
    gate = berth("NL_GATE_J1")
    ws = FakeWS([stream_static(70, T0, 11.6), stream_position(70, T0, *gate, 0.0), "garbage"])
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    sub = ais.approach_subscription()
    code = asyncio.run(ais.run_stream(lambda: sub, ingestor.handle_aisstream, api_key=KEY, connect=FakeConnect([ws]),
                                      clock=Clock(T0 + pd.Timedelta(seconds=5)), sleep=fake_sleep,
                                      max_connections=1))
    assert code == ais.EXIT_OK
    assert json.loads(ws.sent[0])["APIKey"] == KEY and len(ws.sent) == 1
    assert [r.kind for r in sink.records] == ["static", "position"] and ingestor.counters["payload_error"] == 1
    assert KEY not in caplog.text


def test_stream_reconnects_with_exponential_backoff() -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    connect = FakeConnect([OSError("dns"), OSError("refused"), FakeWS([REAL_POSITION, ConnectionResetError("x")]),
                           FakeWS([REAL_POSITION])])
    seen: list[str | bytes] = []
    code = asyncio.run(ais.run_stream(lambda: ais.approach_subscription(), lambda p, t: seen.append(p), api_key=KEY,
                                      connect=connect, clock=Clock(T0), sleep=fake_sleep, max_connections=2))
    assert code == ais.EXIT_OK and len(seen) == 2 and len(connect.opened) == 2
    assert sleeps == [1.0, 2.0, 1.0]            # backoff doubles, resets after a received message
    assert connect.urls[0] == ais.AISSTREAM_URL


def test_repeated_empty_sessions_raise_a_key_alert(caplog: pytest.LogCaptureFixture) -> None:
    async def fake_sleep(seconds: float) -> None:
        return None

    connect = FakeConnect([FakeWS([]) for _ in range(6)])     # aisstream closes silently on an invalid key
    code = asyncio.run(ais.run_stream(lambda: ais.approach_subscription(), lambda p, t: None, api_key=KEY,
                                      connect=connect, clock=Clock(T0), sleep=fake_sleep, max_connections=6))
    assert code == ais.EXIT_OK
    alerts = [r for r in caplog.records if r.levelno == logging.ERROR and "AISSTREAM_API_KEY" in r.getMessage()]
    assert len(alerts) == 1 and KEY not in caplog.text


def test_stream_error_answer_stops_with_exit_auth(caplog: pytest.LogCaptureFixture) -> None:
    ingestor = ais.AisIngestor(MemorySink())
    ws = FakeWS([json.dumps({"error": "Api Key Is Not Valid"}), REAL_POSITION])

    async def fake_sleep(seconds: float) -> None:
        raise AssertionError("no reconnect after an auth error")

    code = asyncio.run(ais.run_stream(lambda: ais.approach_subscription(), ingestor.handle_aisstream, api_key=KEY,
                                      connect=FakeConnect([ws]), clock=Clock(T0), sleep=fake_sleep))
    assert code == ais.EXIT_AUTH and KEY not in caplog.text


def test_stream_updates_the_subscription_and_idles_without_targets() -> None:
    targets: list[tuple[int, ...]] = [(1,), (1,), (1, 2), ()]
    calls = {"n": 0}

    def provider() -> ais.Subscription | None:
        calls["n"] += 1
        return ais.follow_up_subscription(targets[min(calls["n"] - 1, len(targets) - 1)])

    ws = FakeWS([REAL_POSITION, REAL_POSITION, REAL_POSITION])
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    code = asyncio.run(ais.run_stream(provider, lambda p, t: None, api_key=KEY, connect=FakeConnect([ws]),
                                      clock=Clock(T0, step_s=61.0), sleep=fake_sleep, refresh_s=60.0,
                                      max_connections=1))
    assert code == ais.EXIT_OK
    assert [json.loads(m).get("FiltersShipMMSI") for m in ws.sent] == [["1"], ["1", "2"]]
    assert all(json.loads(m)["APIKey"] == KEY for m in ws.sent)


def test_silent_stream_is_recycled() -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    connect = FakeConnect([FakeWS([None, None]), FakeWS([REAL_POSITION])])
    code = asyncio.run(ais.run_stream(lambda: ais.approach_subscription(), lambda p, t: None, api_key=KEY,
                                      connect=connect, clock=Clock(T0, step_s=200.0), sleep=fake_sleep,
                                      refresh_s=0.01, silence_timeout_s=300.0, max_connections=2))
    assert code == ais.EXIT_OK and len(connect.opened) == 2 and sleeps[0] == 1.0


# =====================================================================================================================
# Unloading detector
# =====================================================================================================================
def test_full_discharge_event_by_hand() -> None:
    result = run(call(100, "NL_GATE_J1", T0), until=T0 + 200 * H)
    assert len(result.events) == 1
    e = result.events[0]
    assert e.event_type == "LNG_Terminal_Supply_Injection_Event"
    assert (e.terminal_id, e.berth_id, e.country, e.direction, e.vessel_class) == \
           ("NL_GATE", "NL_GATE_J1", "NL", "unload", "modern")
    assert (e.draft_arrived_m, e.draft_departed_m, e.delta_draft_m) == (11.6, 9.3, -2.3)
    assert e.discharged_fraction == 1.0 and e.nominal_capacity_m3 == e.volume_lng_m3 == 174_000.0
    assert e.volume_gas_mcm == pytest.approx(101.79)
    assert e.energy_gwh == pytest.approx(174_000 * 24.02 * 0.29307107 / 1_000)
    assert e.supply_injection_gwh == pytest.approx(e.energy_gwh) and e.sign == 1
    assert e.available_at_utc == e.draught_report_received_utc == T0 + 20.25 * H
    assert e.visit_start_utc == T0 and e.visit_end_utc is None and e.dwell_hours == 20.0
    assert e.ship_type_84 and e.flags == () and e.event_id == "100@NL_GATE@20261005T000000Z"
    assert e.passes_threshold(1.5) and e.passes_threshold(2.0) and not e.passes_threshold(3.0)
    assert outcomes(result) == ["unload_event"] and result.visits[0].event_id == e.event_id


def test_visit_starts_at_the_first_moored_position_and_transits_are_ignored() -> None:
    gate = berth("NL_GATE_J1")
    records = call(170, "NL_GATE_J1", T0) + [pos(170, T0 - 0.25 * H, gate, sog=3.0)]
    (e,) = run(sorted(records, key=lambda r: r.received_at_utc), until=T0 + 200 * H).events
    assert e.visit_start_utc == T0
    transit = [stat(171, T0 - H, 11.6)] + [pos(171, T0 + k * 0.1 * H, gate, sog=8.0) for k in range(100)] \
        + [stat(171, T0 + 5 * H, 9.3), pos(171, T0 + 12 * H, offset(gate, 3.0), 8.0)]
    result = run(transit, until=T0 + 200 * H)
    assert result.events == () and result.visits == () and result.counters.get("visits_opened", 0) == 0


def test_a_corrected_draught_report_cancels_a_pending_crossing() -> None:
    records = call(172, "GB_GRAIN_J10", T0, dwell_h=20.0, update=9.3, update_at_h=3.0)
    records.append(stat(172, T0 + 4 * H, 11.5))                     # crew corrects the typo before the dwell is proven
    result = run(sorted(records, key=lambda r: r.received_at_utc), until=T0 + 200 * H)
    assert result.events == () and outcomes(result) == ["draught_change_below_threshold"]


def test_update_after_departure_within_the_follow_up_window() -> None:
    result = run(call(101, "BE_ZEE_EAST", T0, dwell_h=30.0, update=9.4, update_at_h=60.0), until=T0 + 200 * H)
    (e,) = result.events
    assert e.available_at_utc == T0 + 60 * H and e.visit_end_utc == T0 + 30.5 * H and e.dwell_hours == 30.0
    assert "draught_update_after_departure" in e.flags and e.delta_draft_m == -2.2


def test_update_after_the_follow_up_window_is_no_event() -> None:
    late = run(call(102, "BE_ZEE_WEST", T0, dwell_h=30.0, update=9.4, update_at_h=30.5 + 72.5,
                    heartbeat_h=6.0), until=T0 + 300 * H)
    assert late.events == () and outcomes(late) == ["draught_unchanged"]
    silent = run(call(103, "BE_ZEE_WEST", T0, dwell_h=30.0, update=None, update_at_h=None), until=T0 + 300 * H)
    assert silent.events == () and outcomes(silent) == ["no_draught_update"]
    assert silent.visits[0].statics_after_grace == 0


def test_partial_discharge_and_below_threshold() -> None:
    (e,) = run(call(104, "FR_MTX_NE", T0, update=10.5), until=T0 + 200 * H).events
    assert e.delta_draft_m == -1.1 and e.discharged_fraction == pytest.approx(0.5)
    assert e.volume_lng_m3 == pytest.approx(87_000.0) and "partial_discharge" in e.flags
    below = run(call(105, "FR_MTX_SW", T0, update=11.0), until=T0 + 200 * H)
    assert below.events == () and outcomes(below) == ["draught_change_below_threshold"]
    edge = run(call(106, "FR_MTX_SW", T0, arrive=11.5, update=10.5), until=T0 + 200 * H)
    assert len(edge.events) == 1 and edge.events[0].delta_draft_m == -1.0


def test_reload_is_negative_supply() -> None:
    (e,) = run(call(107, "NL_GATE_J3", T0, dwell_h=8.0, arrive=5.0, update=7.0, update_at_h=7.0, dims=SMALL),
               until=T0 + 200 * H).events
    assert (e.direction, e.vessel_class, e.sign, e.delta_draft_m) == ("reload", "small_scale", -1, 2.0)
    assert e.volume_lng_m3 == 10_000.0 and e.supply_injection_gwh == pytest.approx(-reg.lng_m3_to_gwh(10_000.0))


def test_short_visit_is_never_an_event() -> None:
    result = run(call(108, "GB_GRAIN_J8", T0, dwell_h=4.0, update=9.3, update_at_h=3.0), until=T0 + 200 * H)
    assert result.events == () and outcomes(result) == ["short_visit"]


def test_pending_update_is_emitted_when_the_dwell_is_proven() -> None:
    (e,) = run(call(109, "GB_GRAIN_J10", T0, dwell_h=20.0, update=9.3, update_at_h=3.0), until=T0 + 200 * H).events
    assert e.draught_report_received_utc == T0 + 3 * H
    assert e.available_at_utc == T0 + 6 * H and e.dwell_hours == 6.0


def test_registered_fsru_is_never_an_event() -> None:
    whv = berth("DE_WHV1_ESPERANZA")
    records = [stat(257344000, T0, 11.0, name="HOEGH ESPERANZA", imo=9780354)]
    records += [pos(257344000, T0 + k * H, whv) for k in range(1, 48)]
    records += [stat(257344000, T0 + 30 * H, 8.5, name="HOEGH ESPERANZA", imo=9780354)]
    result = run(sorted(records, key=lambda r: r.received_at_utc), until=T0 + 60 * H)
    assert result.events == () and [v.outcome for v in result.open_visits] == ["open"]
    records.append(pos(257344000, T0 + 49 * H, offset(whv, 3.0), 5.0))
    closed = run(sorted(records, key=lambda r: r.received_at_utc), until=T0 + 200 * H)
    assert closed.events == () and outcomes(closed) == ["excluded_stationary_unit"]


def test_unregistered_stationary_unit_is_caught_by_the_dwell_rule() -> None:
    brb = berth("DE_BRB_GANNET")
    records: list[ais.AisRecord] = [stat(110, T0, 10.0, imo=9000001, name="NEW FSRU")]
    records += [pos(110, T0 + k * 6 * H, brb) for k in range(1, 50)]            # 12 days inside
    records += [stat(110, T0 + 11 * 24 * H, 8.0, imo=9000001, name="NEW FSRU"),
                pos(110, T0 + 13 * 24 * H, offset(brb, 3.0), 6.0)]
    result = run(sorted(records, key=lambda r: r.received_at_utc), until=T0 + 400 * H)
    assert result.events == () and outcomes(result) == ["stationary_dwell"]


def test_ship_type_and_size_exclusions_and_the_strict_84_sensitivity() -> None:
    container = run(call(111, "NL_GATE_J2", T0, ship_type=70), until=T0 + 200 * H)
    assert container.events == () and outcomes(container) == ["excluded_ship_type"]
    small = run(call(112, "NL_GATE_J3", T0, dims=(60, 30, 8, 8)), until=T0 + 200 * H)
    assert small.events == () and outcomes(small) == ["excluded_small_vessel"]
    tanker80 = call(113, "NL_GATE_J2", T0, ship_type=80)
    (e,) = run(tanker80, until=T0 + 200 * H).events
    assert not e.ship_type_84
    strict = replace(lsm.SPEC, ship_type_filter=reg.SHIP_TYPE_FILTER_STRICT_84)
    assert run(tanker80, strict, until=T0 + 200 * H).events == ()
    no_static = [r for r in call(114, "NL_GATE_J2", T0, arrive=None, update=None)]
    assert outcomes(run(no_static, until=T0 + 200 * H)) == ["no_static_data"]


def test_unknown_dimensions_keep_the_event_with_nan_volume() -> None:
    (e,) = run(call(115, "FR_DKK_JETTY", T0, dims=None), until=T0 + 200 * H).events
    assert e.vessel_class is None and "unknown_dimensions" in e.flags
    assert math.isnan(e.volume_lng_m3) and math.isnan(e.supply_injection_gwh)
    frame = lsm.supply_injection_asof([e], [T0 + 30 * H], window=pd.Timedelta(days=1))
    assert frame.loc[0, "n_unknown_volume"] == 1 and frame.loc[0, "supply_injection_gwh"] == 0.0


def test_arrival_draught_rules() -> None:
    two = call(115, "GB_DRAGON_JETTY", T0) + [stat(115, T0 - 30 * H, 12.0)]    # older report, then 11.6 at T0 − 2 h
    (latest,) = run(sorted(two, key=lambda r: r.received_at_utc), until=T0 + 200 * H).events
    assert latest.draft_arrived_m == 11.6 and latest.delta_draft_m == -2.3
    stale = run(call(116, "GB_DRAGON_JETTY", T0, arrival_static_h=-73.0), until=T0 + 200 * H)
    assert stale.events == () and outcomes(stale) == ["no_arrival_draught"]
    late = run(call(117, "GB_DRAGON_JETTY", T0, arrival_static_h=1.5), until=T0 + 200 * H)
    (e,) = late.events
    assert "arrival_draught_after_berthing" in e.flags and e.draft_arrived_m == 11.6
    corrected = call(118, "GB_DRAGON_JETTY", T0, update=9.3, update_at_h=20.25)
    corrected.append(stat(118, T0 + 1.9 * H, 9.4))                  # crew enters ballast draught on arrival
    result = run(sorted(corrected, key=lambda r: r.received_at_utc), until=T0 + 200 * H)
    assert result.events == () and result.visits[0].draft_arrived_m == 9.4


def test_departure_gap_flag() -> None:
    records = [r for r in call(119, "GB_SOUTHHOOK_B2", T0, dwell_h=24.0, update=9.3, update_at_h=40.0)
               if not (isinstance(r, ais.AisPosition) and T0 + 10 * H < r.received_at_utc <= T0 + 24 * H)]
    (e,) = run(records, until=T0 + 200 * H).events
    assert "departure_gap" in e.flags and e.dwell_hours == 10.0


def test_next_berth_closes_the_previous_follow_up() -> None:
    first = call(120, "BE_ZEE_EAST", T0, dwell_h=12.0, update=None, update_at_h=None)
    second = call(120, "FR_DKK_JETTY", T0 + 20 * H, dwell_h=12.0, arrive=None, update=9.3, update_at_h=10.0)
    result = run(sorted(first + second, key=lambda r: r.received_at_utc), until=T0 + 300 * H)
    assert outcomes(result) == ["no_draught_update", "unload_event"]
    (e,) = result.events
    assert e.terminal_id == "FR_DKK" and e.draft_arrived_m == 11.6


def test_milford_haven_terminals_are_told_apart() -> None:
    a = call(121, "GB_DRAGON_JETTY", T0)
    b = call(122, "GB_SOUTHHOOK_B1", T0)
    result = run(sorted(a + b, key=lambda r: r.received_at_utc), until=T0 + 200 * H)
    assert sorted((e.mmsi, e.terminal_id) for e in result.events) == [(121, "GB_DRAGON"), (122, "GB_SOUTHHOOK")]


def test_unsorted_input_is_refused_by_the_online_detector() -> None:
    detector = lsm.UnloadingDetector()
    detector.process(stat(123, T0 + H, 11.6))
    with pytest.raises(lsm.LngSupplyError, match="sortiert"):
        detector.process(stat(123, T0, 11.6))
    shuffled = list(reversed(call(124, "NL_GATE_J1", T0)))
    assert len(lsm.detect_events(shuffled, until=T0 + 200 * H).events) == 1


def _fleet() -> list[ais.AisRecord]:
    records = call(130, "NL_GATE_J1", T0) + call(131, "BE_ZEE_EAST", T0 + 5 * H, update_at_h=50.0, dwell_h=30.0) \
        + call(132, "NL_GATE_J3", T0 + 2 * H, dwell_h=8.0, arrive=5.0, update=7.0, update_at_h=7.0, dims=SMALL) \
        + call(133, "GB_GRAIN_J10", T0 + 1 * H, dwell_h=20.0, update=9.3, update_at_h=3.0) \
        + call(134, "FR_MTX_NE", T0 + 3 * H, update=10.5, update_at_h=26.0)
    return sorted(records, key=lambda r: r.received_at_utc)


def test_prefix_property_no_event_depends_on_later_records() -> None:
    records = _fleet()
    full = run(records, until=T0 + 400 * H).events
    assert len(full) == 5
    for cut_h in (5.0, 7.0, 7.5, 20.0, 21.0, 26.0, 40.0, 55.0, 100.0):
        cut = T0 + cut_h * H
        prefix = run([r for r in records if r.received_at_utc <= cut]).events
        assert [e.to_record() for e in prefix] == \
               [e.to_record() for e in full if e.available_at_utc <= cut], cut_h
        scrambled = [r if r.received_at_utc <= cut else
                     (replace(r, current_draft=13.0) if isinstance(r, ais.AisStatic) else
                      replace(r, latitude=10.0, longitude=10.0)) for r in records]
        again = run(scrambled, until=T0 + 400 * H).events
        assert [e.to_record() for e in again if e.available_at_utc <= cut] == \
               [e.to_record() for e in full if e.available_at_utc <= cut], cut_h


def test_events_are_never_available_before_their_evidence() -> None:
    for e in run(_fleet(), until=T0 + 400 * H).events:
        assert e.available_at_utc >= e.draught_report_received_utc >= e.visit_start_utc
        assert e.available_at_utc >= e.visit_start_utc + pd.Timedelta(hours=lsm.SPEC.min_dwell_hours)
        assert e.visit_end_utc is None or e.visit_end_utc <= e.available_at_utc


# =====================================================================================================================
# Aggregation, IO, reports
# =====================================================================================================================
def test_asof_aggregation_is_strict_and_windowed() -> None:
    events = run(_fleet(), until=T0 + 400 * H).events
    by_id = {e.mmsi: e for e in events}
    tau = by_id[130].available_at_utc
    total = lsm.supply_injection_asof(events, [tau, tau + pd.Timedelta(seconds=1)], window=pd.Timedelta(days=1))
    before, after = total.iloc[0], total.iloc[1]
    assert before["key"] == "NWE" and after["n_events"] == before["n_events"] + 1
    assert after["supply_injection_gwh"] == pytest.approx(before["supply_injection_gwh"] + by_id[130].energy_gwh)
    window_edge = lsm.supply_injection_asof([by_id[130]], [tau + pd.Timedelta(days=1)], window=pd.Timedelta(days=1))
    assert window_edge.loc[0, "n_events"] == 1                     # τ − window is inside the window
    beyond = lsm.supply_injection_asof([by_id[130]], [tau + pd.Timedelta(days=1, seconds=1)],
                                       window=pd.Timedelta(days=1))
    assert beyond.loc[0, "n_events"] == 0
    country = lsm.supply_injection_asof(events, [T0 + 300 * H], window=pd.Timedelta(days=30), key="country")
    assert list(country["key"]) == list(reg.COUNTRIES)
    nl = country.set_index("key").loc["NL"]
    assert (nl["n_unload"], nl["n_reload"]) == (1, 1)
    assert nl["supply_injection_gwh"] == pytest.approx(by_id[130].energy_gwh - by_id[132].energy_gwh)
    terminals = lsm.supply_injection_asof(events, [T0 + 300 * H], window=pd.Timedelta(days=30), key="terminal")
    assert len(terminals) == len(reg.TERMINALS) and terminals["n_events"].sum() == 5
    with pytest.raises(lsm.LngSupplyError):
        lsm.supply_injection_asof(events, [pd.Timestamp("2026-10-05")], window=pd.Timedelta(days=1))
    with pytest.raises(lsm.LngSupplyError):
        lsm.supply_injection_asof(events, [tau], window=pd.Timedelta(days=1), key="zone")


def test_event_file_round_trip(tmp_path: Path) -> None:
    events = list(run(_fleet(), until=T0 + 400 * H).events)
    events.append(run(call(140, "FR_DKK_JETTY", T0, dims=None), until=T0 + 200 * H).events[0])
    path = tmp_path / "events.jsonl"
    assert lsm.write_events_jsonl(path, events) == 6
    back = lsm.read_events_jsonl(path)
    assert [e.to_record() for e in back] == [e.to_record() for e in events]
    assert math.isnan(back[-1].volume_lng_m3) and back[0].visit_start_utc.tzinfo is not None
    frame = lsm.events_to_frame(back)
    assert list(frame["available_at_utc"]) == sorted(frame["available_at_utc"])
    path.write_text('{"event_type": "other"}\n', encoding="utf-8")
    with pytest.raises(lsm.LngSupplyError):
        lsm.read_events_jsonl(path)


def test_visit_quality_report() -> None:
    records = _fleet() + call(150, "NL_GATE_J2", T0, update=None, update_at_h=None) \
        + call(151, "NL_GATE_J2", T0 + 40 * H, dwell_h=3.0)
    result = run(sorted(records, key=lambda r: r.received_at_utc), until=T0 + 400 * H)
    report = lsm.visit_quality_report(result.visits).set_index("terminal_id")
    gate = report.loc["NL_GATE"]
    assert (gate["unload_event"], gate["reload_event"], gate["no_draught_update"], gate["short_visit"]) == (1, 1, 1, 1)
    assert gate["visits"] == 4 and gate["eligible"] == 3 and gate["event_rate"] == pytest.approx(2 / 3)


# =====================================================================================================================
# End to end
# =====================================================================================================================
def test_end_to_end_nmea_replay_detects_the_unloading(tmp_path: Path) -> None:
    mmsi, east = 636019825, berth("BE_ZEE_EAST")
    lines: list[str] = []

    def add_static(when: pd.Timestamp, draught: float, seq: str) -> None:
        lines.extend(nmea(type5_bits(mmsi, draught), seq=seq, when=when))

    add_static(T0 - 3 * H, 11.7, "1")
    for minutes in range(-120, 0, 5):                                   # approach at 10 kn
        here = offset(east, -minutes / 60 * 18.5 / 2)
        lines.extend(nmea(type1_bits(mmsi, *here, 10.0), when=T0 + pd.Timedelta(minutes=minutes)))
    for minutes in range(0, 26 * 60, 3):                                # moored, a report every 3 min
        lines.extend(nmea(type1_bits(mmsi, *east, 0.0, status=5), when=T0 + pd.Timedelta(minutes=minutes)))
        if minutes % 360 == 0 and minutes:
            add_static(T0 + pd.Timedelta(minutes=minutes + 1), 11.7, str(minutes % 9 + 1))
    add_static(T0 + 25 * H, 9.5, "2")
    for minutes in range(26 * 60, 28 * 60, 5):                          # departure
        here = offset(east, (minutes - 26 * 60) / 60 * 18.5)
        lines.extend(nmea(type1_bits(mmsi, *here, 10.0), when=T0 + pd.Timedelta(minutes=minutes)))
    ingestor = ais.AisIngestor(ais.DailyJsonlLog(tmp_path))
    decoded = ais.replay_nmea_lines(lines, ingestor)
    assert decoded == ingestor.counters["parsed_position"] + ingestor.counters["parsed_static"]
    records = ais.read_records(tmp_path)
    assert 0 < len(records) < decoded                                   # the recorder thinned the stream
    result = lsm.detect_events(records, until=T0 + 200 * H)
    (e,) = result.events
    assert (e.mmsi, e.terminal_id, e.berth_id, e.delta_draft_m, e.ship_name, e.vessel_class) == \
           (mmsi, "BE_ZEE", "BE_ZEE_EAST", -2.2, "LNG TESTER", "modern")
    assert e.available_at_utc == T0 + 25 * H and e.visit_start_utc == T0
    assert outcomes(result) == ["unload_event"]


def test_end_to_end_aisstream_payloads_detect_the_unloading(tmp_path: Path) -> None:
    mmsi, ne = 227000001, berth("FR_MTX_NE")
    stream: list[tuple[pd.Timestamp, str]] = [(T0 - 2 * H, stream_static(mmsi, T0 - 2 * H, 11.5))]
    stream += [(T0 + k * 10 * pd.Timedelta(minutes=1), stream_position(mmsi, T0 + k * 10 * pd.Timedelta(minutes=1),
                                                                         *ne, 0.0)) for k in range(0, 6 * 18)]
    stream += [(T0 + 17 * H, stream_static(mmsi, T0 + 17 * H, 9.2)),
               (T0 + 18.5 * H, stream_position(mmsi, T0 + 18.5 * H, *offset(ne, 2.0), 9.0))]
    ingestor = ais.AisIngestor(ais.DailyJsonlLog(tmp_path))
    for station, payload in sorted(stream):
        ingestor.handle_aisstream(payload, station + pd.Timedelta(milliseconds=800))
    ingestor.flush()
    (e,) = lsm.detect_events(ais.read_records(tmp_path), until=T0 + 200 * H).events
    assert (e.terminal_id, e.delta_draft_m, e.direction, e.country) == ("FR_MTX", -2.3, "unload", "FR")
    assert e.available_at_utc == T0 + 17 * H + pd.Timedelta(milliseconds=800)
    assert e.visit_start_utc == T0                                  # event time = aisstream station stamp


def test_cli_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    assert ais.main(["--subscription"]) == ais.EXIT_OK
    out = capsys.readouterr().out
    assert '"APIKey":"***"' in out and "BoundingBoxes" in out
    monkeypatch.delenv(ais.API_KEY_ENV, raising=False)
    assert ais.main(["--stream", "--record-dir", str(tmp_path)]) == ais.EXIT_CONFIG
    nmea_file = tmp_path / "extract.nmea"
    nmea_file.write_text("\n".join([*LNG_TYPE5, "garbage"]) + "\n", encoding="utf-8")
    assert ais.main(["--replay-nmea", str(nmea_file), "--record-dir", str(tmp_path / "rec")]) == ais.EXIT_OK
    assert len(ais.read_records(tmp_path / "rec")) == 1
    cached = tmp_path / "cached.jsonl"
    cached.write_text(REAL_POSITION + "\n{}\n", encoding="utf-8")
    assert ais.main(["--parse-json", str(cached), "--record-dir", str(tmp_path / "rec2")]) == ais.EXIT_OK
    capsys.readouterr()
    assert lsm.main(["--verify-spec"]) == lsm.EXIT_OK
    log = ais.DailyJsonlLog(tmp_path / "rec3")
    log.write(call(160, "NL_GATE_J1", T0))
    assert lsm.main(["--detect", "--record-dir", str(tmp_path / "rec3"), "--out-dir", str(tmp_path / "out")]) == 0
    assert len(lsm.read_events_jsonl(tmp_path / "out" / "lng_supply_events.jsonl")) == 1
    assert (tmp_path / "out" / "berth_visits.csv").exists()
