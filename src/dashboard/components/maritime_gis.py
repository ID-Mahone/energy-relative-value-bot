"""Maritime GIS tracker: NW-European LNG import terminals and the AIS record log on a 3D pydeck map.

Display layer of alt-data module 3 (DOCUMENTATION.md §4q, §4s). It reads the frozen terminal registry
(``src.data.lng_terminal_registry``) and the AIS record log (``data/ais/records/<UTC day>.jsonl``, written by
``src.data.ais_ship_tracker``) - nothing else: no price, no return, no signal.

Layers
------
* **Geofences** - one semi-transparent extruded column per registered berth, radius = the berth's geofence radius
  (500 m; South Hook 600 m), coloured by terminal kind (onshore / FSRU), plus a pixel-floored footprint ring so the
  terminals stay visible at the overview zoom where a 500 m disc is sub-pixel, and a name label per terminal.
* **LNG carriers** - large heading arrows rotated to the course over ground (COG; the true heading if COG is not
  available, a dot if neither is), with a velocity vector = the distance covered in ``VECTOR_HORIZON_MIN`` at the
  current speed over ground (SOG). Carriers moored at a berth (inside a geofence at SOG ≤ 1 kn - the detector's
  mooring rule) get a ring.
* **FSRU / regas units** - registered stationary units (by IMO, MMSI or name).
* **Service craft** - tugs, pilots, bunker vessels and every other vessel: small grey dots.

Classification (display only; it mirrors the detector's eligibility so the map shows what the detector counts):
``fsru`` if the vessel is a registered stationary unit; ``lng_carrier`` if its AIS ship type is in the tanker family
80-89 (strict mode: 84 only) **and** its length overall is unknown or ≥ ``SPEC.min_loa_m`` (100 m); ``service``
otherwise (incl. vessels without a static report yet). Deviation from the mission text ("LNG carrier = type 84"):
type 84 is crew-entered and not used consistently by LNG carriers (§4q, deviation 1); the strict-84 view is the
``ship_type_filter="strict_84"`` toggle. Type 84 is flagged in every tooltip.

Causal timing: the snapshot at ``now`` uses only records *received* at or before ``now`` (``received_at_utc`` is the
availability time of the log) and drops vessels whose latest position was received more than ``max_age`` ago - the
recorder keeps tanker positions only within 5 km of a berth, so an old position is not "still there".

Tooltips substitute values verbatim into HTML; every value is escaped (AIS 6-bit text contains ``<``, ``>``, ``&``).
"""

from __future__ import annotations

import base64
import logging
import math
import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Final

import pandas as pd
import pydeck as pdk

from src.dashboard.components.common import (
    MISSING_TEXT,
    MUTED_GRAY,
    SERIES_AQUA,
    SERIES_BLUE,
    SERIES_ORANGE,
    STATUS_WARNING,
    TEXT_SECONDARY,
    esc,
    fmt_duration,
    fmt_utc,
    is_missing,
    records,
    rgba,
)
from src.data.ais_ship_tracker import RECORD_DIR, AisLogError, AisPosition, AisRecord, AisStatic, read_record_file
from src.data.lng_terminal_registry import (
    FSRU,
    SHIP_TYPE_FILTER_TANKER,
    SHIP_TYPE_FILTERS,
    SHIP_TYPE_TANKER_HAZARD_OS,
    TERMINALS,
    EARTH_RADIUS_M,
    get_terminal,
    is_lng_candidate_ship_type,
    locate,
    stationary_unit,
    vessel_class_for,
)
from src.features.lng_supply_metrics import SPEC as LNG_SPEC

logger = logging.getLogger(__name__)

VESSEL_CARRIER: Final[str] = "lng_carrier"
VESSEL_FSRU: Final[str] = "fsru"
VESSEL_SERVICE: Final[str] = "service"
VESSEL_CATEGORIES: Final[tuple[str, ...]] = (VESSEL_CARRIER, VESSEL_FSRU, VESSEL_SERVICE)
CATEGORY_LABELS: Final[dict[str, str]] = {
    VESSEL_CARRIER: "LNG Carrier", VESSEL_FSRU: "FSRU / Regas-Einheit", VESSEL_SERVICE: "Service / Sonstige",
}

DEFAULT_MAX_AGE: Final[pd.Timedelta] = pd.Timedelta(hours=2)
# Static reports (name, type, size, draught) are older than the latest position: the recorder writes them on change
# or every 30 min, a crew may not touch them for days. The map reads 24 h of log and ages out *positions* only.
STATIC_LOOKBACK: Final[pd.Timedelta] = pd.Timedelta(hours=24)
# deck.gl 9 GPU parameters: the translucent geofence columns write no depth, and every 2D layer is drawn on top -
# otherwise a moored carrier inside a 120 m column is hidden by the column wall in the 3D view.
TRANSLUCENT_3D: Final[dict[str, Any]] = {"depthWriteEnabled": False}
ON_TOP: Final[dict[str, Any]] = {"depthCompare": "always", "depthWriteEnabled": False}
VECTOR_HORIZON_MIN: Final[float] = 15.0          # velocity vector = distance covered in 15 min at the current SOG
MIN_VECTOR_SOG_KN: Final[float] = 0.5
METRES_PER_NM: Final[float] = 1_852.0
GEOFENCE_ELEVATION_M: Final[float] = 120.0
MAPBOX_TOKEN_ENV: Final[str] = "MAPBOX_API_KEY"
MAPBOX_STYLE: Final[str] = "mapbox://styles/mapbox/dark-v11"
OVERVIEW_ZOOM: Final[float] = 5.0
TERMINAL_ZOOM: Final[float] = 13.3

# AIS navigational status (ITU-R M.1371-5, Table 45), for the tooltip only
NAV_STATUS: Final[dict[int, str]] = {
    0: "unter Maschine", 1: "vor Anker", 2: "manövrierunfähig", 3: "manövrierbehindert", 4: "tiefgangbehindert",
    5: "festgemacht", 6: "auf Grund", 7: "Fischerei", 8: "unter Segel", 15: "nicht definiert",
}

SNAPSHOT_COLUMNS: Final[tuple[str, ...]] = (
    "mmsi", "ship_name", "imo", "ship_type", "ship_type_84", "category", "loa_m", "vessel_class", "draught_m",
    "destination", "eta_utc", "latitude", "longitude", "sog_kn", "cog_deg", "heading_deg", "course_deg", "nav_status",
    "position_time_utc", "received_at_utc", "static_received_utc", "age_s", "terminal_id", "terminal", "berth_id",
    "at_berth",
)
TOOLTIP_FIELDS: Final[tuple[str, ...]] = ("tt_title", "tt_l1", "tt_l2", "tt_l3", "tt_l4", "tt_l5")
TOOLTIP_HTML: Final[str] = (
    "<div style='font-family:monospace;font-size:12px;line-height:1.45'>"
    "<b style='font-size:13px'>{tt_title}</b><br/>{tt_l1}<br/>{tt_l2}<br/>{tt_l3}<br/>{tt_l4}<br/>{tt_l5}</div>"
)
_DAY_FILE: Final[re.Pattern[str]] = re.compile(r"^(\d{4}-\d{2}-\d{2})\.jsonl$")


class GisDataError(ValueError):
    """Invalid input to the GIS layer (naive timestamps, unknown filter)."""


# ---------------------------------------------------------------------------------------------------------------------
# Record log
# ---------------------------------------------------------------------------------------------------------------------
def record_files(directory: Path = RECORD_DIR, *, now: pd.Timestamp | None = None,
                 lookback: pd.Timedelta | None = None) -> list[Path]:
    """Daily log files (``YYYY-MM-DD.jsonl``) whose UTC day can contain receipts in ``[now − lookback, now]``."""
    if not directory.is_dir():
        return []
    files: list[Path] = []
    first_day = None if now is None or lookback is None else (now - lookback).tz_convert("UTC").normalize()
    last_day = None if now is None else now.tz_convert("UTC").normalize()
    for path in sorted(directory.glob("*.jsonl")):
        match = _DAY_FILE.match(path.name)
        if match is None:
            continue
        day = pd.Timestamp(match.group(1), tz="UTC")
        if (first_day is not None and day < first_day) or (last_day is not None and day > last_day):
            continue
        files.append(path)
    return files


def read_recent_records(directory: Path = RECORD_DIR, *, now: pd.Timestamp,
                        lookback: pd.Timedelta) -> tuple[list[AisRecord], list[str]]:
    """Records received in ``[now − lookback, now]``, sorted by receipt; plus one problem line per unreadable file.

    A corrupt file is reported and skipped (the dashboard keeps running); a truncated last line is handled by the
    reader itself.
    """
    _require_tz(now)
    records: list[AisRecord] = []
    problems: list[str] = []
    start = now - lookback
    for path in record_files(directory, now=now, lookback=lookback):
        try:
            chunk = read_record_file(path)
        except (AisLogError, OSError, UnicodeDecodeError) as exc:
            logger.error("❌ AIS-Log %s nicht lesbar: %s", path, exc)
            problems.append(f"{path.name}: {exc}")
            continue
        records.extend(r for r in chunk if start <= r.received_at_utc <= now)
    records.sort(key=lambda r: r.received_at_utc)
    return records, problems


# ---------------------------------------------------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------------------------------------------------
def _require_tz(ts: pd.Timestamp) -> None:
    if ts.tzinfo is None:
        raise GisDataError("Zeitpunkte müssen zeitzonenbehaftet sein (UTC).")


def _valid_angle(value: float | int | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) and 0.0 <= number < 360.0 else None


def classify_vessel(*, mmsi: int, imo: int | None, name: str | None, ship_type: int | None, loa_m: float | None,
                    ship_type_filter: str = SHIP_TYPE_FILTER_TANKER,
                    min_loa_m: float = LNG_SPEC.min_loa_m) -> str:
    """``fsru`` / ``lng_carrier`` / ``service`` (see module docstring).

    Raises:
        GisDataError: unknown ship-type filter.
    """
    if ship_type_filter not in SHIP_TYPE_FILTERS:
        raise GisDataError(f"Unbekannter Schiffstyp-Filter {ship_type_filter!r}.")
    if stationary_unit(imo=imo, mmsi=mmsi, name=name) is not None:
        return VESSEL_FSRU
    if is_lng_candidate_ship_type(ship_type, ship_type_filter) and (loa_m is None or loa_m >= min_loa_m):
        return VESSEL_CARRIER
    return VESSEL_SERVICE


def vessel_snapshot(records: Iterable[AisRecord], *, now: pd.Timestamp, max_age: pd.Timedelta = DEFAULT_MAX_AGE,
                    ship_type_filter: str = SHIP_TYPE_FILTER_TANKER) -> pd.DataFrame:
    """Latest known state per vessel as of ``now`` (``SNAPSHOT_COLUMNS``), newest position first.

    Only records received at or before ``now`` are used; a vessel appears if its latest valid position was received
    no more than ``max_age`` before ``now``. Static data (name, type, size, draught, destination) come from the latest
    static report received at or before ``now``.

    Raises:
        GisDataError: naive ``now``, non-positive ``max_age`` or an unknown ship-type filter.
    """
    _require_tz(now)
    if max_age <= pd.Timedelta(0):
        raise GisDataError("max_age muss positiv sein.")
    if ship_type_filter not in SHIP_TYPE_FILTERS:
        raise GisDataError(f"Unbekannter Schiffstyp-Filter {ship_type_filter!r}.")
    positions: dict[int, AisPosition] = {}
    statics: dict[int, AisStatic] = {}
    for record in records:
        if record.received_at_utc > now:
            continue
        if isinstance(record, AisStatic):
            held_static = statics.get(record.mmsi)
            if held_static is None or record.received_at_utc >= held_static.received_at_utc:
                statics[record.mmsi] = record
        elif record.has_position:
            held_position = positions.get(record.mmsi)
            if held_position is None or (record.received_at_utc, record.event_time_utc) >= \
                    (held_position.received_at_utc, held_position.event_time_utc):
                positions[record.mmsi] = record
    rows: list[dict[str, Any]] = []
    for mmsi, pos in positions.items():
        age = now - pos.received_at_utc
        if age > max_age:
            continue
        static = statics.get(mmsi)
        name = (static.ship_name if static and static.ship_name else None) or pos.ship_name
        imo = static.imo if static else None
        ship_type = static.ship_type if static else None
        loa = static.loa_m if static else None
        category = classify_vessel(mmsi=mmsi, imo=imo, name=name, ship_type=ship_type, loa_m=loa,
                                   ship_type_filter=ship_type_filter)
        cog, heading = _valid_angle(pos.course_over_ground), _valid_angle(pos.true_heading)
        course = cog if cog is not None else heading
        assert pos.latitude is not None and pos.longitude is not None  # has_position
        hit = locate(pos.latitude, pos.longitude)
        moored = pos.speed_over_ground is not None and pos.speed_over_ground <= LNG_SPEC.moored_max_sog_kn
        cls = vessel_class_for(loa)
        rows.append({
            "mmsi": mmsi, "ship_name": name, "imo": imo, "ship_type": ship_type,
            "ship_type_84": ship_type == SHIP_TYPE_TANKER_HAZARD_OS, "category": category, "loa_m": loa,
            "vessel_class": cls.name if cls else None,
            "draught_m": static.current_draft if static else None,
            "destination": static.destination_port if static else None,
            "eta_utc": static.eta_utc if static else None,
            "latitude": pos.latitude, "longitude": pos.longitude, "sog_kn": pos.speed_over_ground,
            "cog_deg": cog, "heading_deg": heading, "course_deg": course, "nav_status": pos.nav_status,
            "position_time_utc": pos.event_time_utc, "received_at_utc": pos.received_at_utc,
            "static_received_utc": static.received_at_utc if static else None,
            "age_s": age.total_seconds(),
            "terminal_id": hit.terminal.terminal_id if hit else None, "terminal": hit.terminal.name if hit else None,
            "berth_id": hit.berth.berth_id if hit else None, "at_berth": bool(hit is not None and moored),
        })
    frame = pd.DataFrame(rows, columns=list(SNAPSHOT_COLUMNS))
    if frame.empty:
        return frame
    return frame.sort_values(["received_at_utc", "mmsi"], ascending=[False, True], kind="stable").reset_index(
        drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------------------------------
def destination_point(lat: float, lon: float, bearing_deg: float, distance_m: float) -> tuple[float, float]:
    """Great-circle destination from (lat, lon) after ``distance_m`` on the initial bearing (clockwise from north)."""
    delta = distance_m / EARTH_RADIUS_M
    theta = math.radians(bearing_deg)
    phi1, lmb1 = math.radians(lat), math.radians(lon)
    phi2 = math.asin(math.sin(phi1) * math.cos(delta) + math.cos(phi1) * math.sin(delta) * math.cos(theta))
    lmb2 = lmb1 + math.atan2(math.sin(theta) * math.sin(delta) * math.cos(phi1),
                             math.cos(delta) - math.sin(phi1) * math.sin(phi2))
    return math.degrees(phi2), (math.degrees(lmb2) + 540.0) % 360.0 - 180.0


def velocity_vector(lat: float, lon: float, sog_kn: float | None, course_deg: float | None,
                    horizon_min: float = VECTOR_HORIZON_MIN) -> tuple[float, float] | None:
    """End point of the SOG × horizon vector along the course; None if slower than 0.5 kn or no course."""
    if sog_kn is None or course_deg is None or not math.isfinite(sog_kn) or sog_kn < MIN_VECTOR_SOG_KN:
        return None
    return destination_point(lat, lon, course_deg, sog_kn * METRES_PER_NM * horizon_min / 60.0)


# ---------------------------------------------------------------------------------------------------------------------
# Layer data
# ---------------------------------------------------------------------------------------------------------------------
def _icon(svg_body: str) -> dict[str, Any]:
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64' viewBox='0 0 64 64'>{svg_body}</svg>"
    url = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("ascii")).decode("ascii")
    return {"url": url, "width": 64, "height": 64, "anchorY": 32, "mask": True}


ARROW_ICON: Final[dict[str, Any]] = _icon("<path d='M32 3 L54 60 L32 46 L10 60 Z' fill='#ffffff'/>")
DOT_ICON: Final[dict[str, Any]] = _icon("<circle cx='32' cy='32' r='18' fill='#ffffff'/>")
KIND_COLOURS: Final[dict[str, str]] = {"onshore": SERIES_BLUE, FSRU: SERIES_AQUA}
# deck.gl's TextLayer only rasterises the glyphs of its character set (default ASCII 32-127 - "ü" of Brunsbüttel
# would be blank). pydeck turns every string prop into a JSON expression ("@@=…"), so literals are passed quoted:
# letters, digits, blank, hyphen and every character of the terminal names - never a quote or a backslash.
_LABEL_CHARS: Final[str] = "".join(sorted(
    {*"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 -()."}
    | {ch for t in TERMINALS for ch in t.name if ch not in "'\\\""}))
LABEL_CHARACTER_SET: Final[str] = f"'{_LABEL_CHARS}'"
LABEL_FONT: Final[str] = "'monospace'"
# Labels are sized in metres: legible from zoom ≈ 11 on (where the 500 m columns resolve), invisible at the overview
# zoom, where the German Bight terminals (four within 50 km) would print on top of each other.
LABEL_SIZE_M: Final[float] = 260.0


def _tooltip(title: str, *lines: str) -> dict[str, str]:
    """Pre-escaped tooltip fields (callers pass already-escaped fragments)."""
    padded = (list(lines) + [""] * 5)[:5]
    return {"tt_title": title, **{f"tt_l{i}": text for i, text in enumerate(padded, start=1)}}


def geofence_frame() -> pd.DataFrame:
    """One row per registered berth: position, radius, colour, terminal metadata and tooltip fields."""
    rows: list[dict[str, Any]] = []
    for terminal in TERMINALS:
        colour = KIND_COLOURS.get(terminal.kind, SERIES_BLUE)
        capacity = MISSING_TEXT if terminal.capacity_bcm_y is None else f"{terminal.capacity_bcm_y:.1f} bcm/a"
        for berth in terminal.berths:
            rows.append({
                "terminal_id": terminal.terminal_id, "terminal": terminal.name, "country": terminal.country,
                "kind": terminal.kind, "status": terminal.status, "berth_id": berth.berth_id, "berth": berth.name,
                "lat": berth.lat, "lon": berth.lon, "radius_m": berth.radius_m, "confidence": berth.confidence,
                "elevation_m": GEOFENCE_ELEVATION_M, "fill_rgba": rgba(colour, 70), "line_rgba": rgba(colour, 220),
                **_tooltip(f"{esc(terminal.name)} · {esc(berth.name)}",
                           f"{esc(terminal.country)} · {esc(terminal.kind)} · {esc(terminal.status)}",
                           f"Geofence {berth.radius_m:.0f} m · Konfidenz {esc(berth.confidence)}",
                           f"Kapazität {esc(capacity)} · Betreiber {esc(terminal.operator)}",
                           f"Berth-ID {esc(berth.berth_id)}"),
            })
    return pd.DataFrame(rows)


def terminal_label_frame() -> pd.DataFrame:
    """One label per terminal at its berth centroid."""
    rows = []
    for terminal in TERMINALS:
        lat, lon = terminal.centroid
        rows.append({"terminal_id": terminal.terminal_id, "label": terminal.name, "lat": lat, "lon": lon,
                     **_tooltip(esc(terminal.name), f"{esc(terminal.country)} · {esc(terminal.kind)}")})
    return pd.DataFrame(rows)


def _ship_type_text(ship_type: Any) -> str:
    if is_missing(ship_type):
        return "Typ unbekannt"
    code = int(ship_type)
    suffix = " (Tanker, Gefahrgut OS)" if code == SHIP_TYPE_TANKER_HAZARD_OS else \
        " (Tanker)" if 80 <= code <= 89 else ""
    return f"Typ {code}{suffix}"


def _num(value: Any, fmt: str, unit: str) -> str:
    if is_missing(value):
        return MISSING_TEXT
    return f"{format(float(value), fmt)} {unit}".strip()


def vessel_layer_frame(snapshot: pd.DataFrame, *, now: pd.Timestamp) -> pd.DataFrame:
    """Snapshot plus map fields: icon, angle, vector end point, escaped tooltip fields.

    The arrow lies flat on the map (``billboard=False``) and rotates with it; deck.gl angles are counter-clockwise,
    so ``angle = −course`` (checked by rendering courses 0/45/90/135°).
    """
    _require_tz(now)
    if snapshot.empty:
        return snapshot.assign(**{c: pd.Series(dtype=object) for c in (
            "icon_data", "angle", "vec_lat", "vec_lon", *TOOLTIP_FIELDS)})
    rows: list[dict[str, Any]] = []
    for row in records(snapshot):
        course = row["course_deg"]
        has_course = course is not None and not pd.isna(course)
        end = velocity_vector(row["latitude"], row["longitude"],
                              None if pd.isna(row["sog_kn"]) else row["sog_kn"], course if has_course else None)
        nav = row["nav_status"]
        nav_text = NAV_STATUS.get(int(nav), f"Status {int(nav)}") if nav is not None and not pd.isna(nav) else \
            MISSING_TEXT
        where = f"am Kai {esc(row['terminal'])}" if row["at_berth"] else \
            f"im Geofence {esc(row['terminal'])}" if not is_missing(row["terminal"]) else "auf Anfahrt / See"
        eta = fmt_utc(row["eta_utc"], "%d.%m. %H:%M UTC")
        loa = _num(row["loa_m"], ".0f", "m")
        flag_84 = " · ⚑ Typ 84" if row["ship_type_84"] else ""
        rows.append({
            **row,
            "icon_data": ARROW_ICON if has_course else DOT_ICON,
            "angle": -float(course) if has_course else 0.0,
            "vec_lat": end[0] if end else None, "vec_lon": end[1] if end else None,
            **_tooltip(
                esc(row["ship_name"], "(Name unbekannt)"),
                f"MMSI {esc(row['mmsi'])} · IMO {esc(row['imo'])}",
                f"{esc(_ship_type_text(row['ship_type']))} · {esc(CATEGORY_LABELS[row['category']])} · "
                f"{esc(loa)}{flag_84}",
                f"Ziel {esc(row['destination'])} · ETA {esc(eta)}",
                f"Tiefgang {esc(_num(row['draught_m'], '.1f', 'm'))} · Speed {esc(_num(row['sog_kn'], '.1f', 'kn'))}"
                f" · Kurs {esc(_num(course if has_course else None, '.0f', '°'))} · {esc(nav_text)}",
                f"{where} · Stand {esc(fmt_utc(row['received_at_utc'], '%H:%M UTC'))} "
                f"(vor {esc(fmt_duration(row['age_s']))})"),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Deck
# ---------------------------------------------------------------------------------------------------------------------
def view_state(focus_terminal_id: str | None = None) -> pdk.ViewState:
    """Overview of all terminals, or a close 3D view of one terminal.

    Raises:
        KeyError: unknown terminal id.
    """
    if focus_terminal_id is not None:
        lat, lon = get_terminal(focus_terminal_id).centroid
        return pdk.ViewState(latitude=lat, longitude=lon, zoom=TERMINAL_ZOOM, pitch=52, bearing=-15)
    lats = [b.lat for t in TERMINALS for b in t.berths]
    lons = [b.lon for t in TERMINALS for b in t.berths]
    return pdk.ViewState(latitude=(min(lats) + max(lats)) / 2, longitude=(min(lons) + max(lons)) / 2,
                         zoom=OVERVIEW_ZOOM, pitch=40, bearing=0)


def _payload(frame: pd.DataFrame, *columns: str) -> list[dict[str, Any]]:
    """JSON-safe layer data: only the accessor and tooltip columns (no timestamps, no NaN-only extras)."""
    return records(frame.loc[:, [*columns, *TOOLTIP_FIELDS]])


def build_layers(vessels: pd.DataFrame, *, show_service: bool = True) -> list[pdk.Layer]:
    """Geofence columns + footprints + labels, service dots, FSRUs, carrier vectors, arrows and berth rings."""
    fences = geofence_frame()
    fence_cols = ("lon", "lat", "radius_m", "elevation_m", "fill_rgba", "line_rgba")
    lonlat = ["lon", "lat"]
    position = ["longitude", "latitude"]
    meters, pixels = "'meters'", "'pixels'"         # quoted: pydeck passes bare strings on as JSON expressions
    layers: list[pdk.Layer] = []
    for radius_m in sorted(fences["radius_m"].unique()):                 # ColumnLayer radius is a uniform prop
        group = fences[fences["radius_m"] == radius_m]
        layers.append(pdk.Layer(
            "ColumnLayer", id=f"geofence-columns-{int(radius_m)}", data=_payload(group, *fence_cols),
            get_position=lonlat, radius=float(radius_m), disk_resolution=48, extruded=True,
            get_elevation="elevation_m", elevation_scale=1, get_fill_color="fill_rgba", pickable=True,
            auto_highlight=True, coverage=1.0, parameters=TRANSLUCENT_3D))
    layers.append(pdk.Layer(
        "ScatterplotLayer", id="geofence-footprints", data=_payload(fences, *fence_cols), get_position=lonlat,
        get_radius="radius_m", radius_units=meters, radius_min_pixels=6, filled=False, stroked=True,
        get_line_color="line_rgba", line_width_min_pixels=2, pickable=True, parameters=ON_TOP))
    layers.append(pdk.Layer(
        "TextLayer", id="terminal-labels", data=_payload(terminal_label_frame(), "lon", "lat", "label"),
        get_position=lonlat, get_text="label", get_size=LABEL_SIZE_M, size_units=meters, size_max_pixels=15,
        get_color=rgba(TEXT_SECONDARY, 235), get_pixel_offset=[0, -24], character_set=LABEL_CHARACTER_SET,
        font_family=LABEL_FONT, pickable=False, parameters=ON_TOP))
    if vessels.empty:
        return layers
    service = vessels[vessels["category"] == VESSEL_SERVICE]
    if show_service and not service.empty:
        layers.append(pdk.Layer(
            "ScatterplotLayer", id="service-craft", data=_payload(service, *position), get_position=position,
            get_radius=35, radius_units=meters, radius_min_pixels=2.5, radius_max_pixels=6,
            get_fill_color=rgba(MUTED_GRAY, 170), pickable=True, parameters=ON_TOP))
    fsru = vessels[vessels["category"] == VESSEL_FSRU]
    if not fsru.empty:
        layers.append(pdk.Layer(
            "ScatterplotLayer", id="fsru-units", data=_payload(fsru, *position), get_position=position,
            get_radius=90, radius_units=meters, radius_min_pixels=5, radius_max_pixels=14,
            get_fill_color=rgba(SERIES_AQUA, 230), stroked=True, get_line_color=[255, 255, 255, 200],
            line_width_min_pixels=1, pickable=True, parameters=ON_TOP))
    carriers = vessels[vessels["category"] == VESSEL_CARRIER]
    if not carriers.empty:
        moving = carriers[carriers["vec_lat"].notna()]
        if not moving.empty:
            layers.append(pdk.Layer(
                "LineLayer", id="carrier-vectors", data=_payload(moving, *position, "vec_lon", "vec_lat"),
                get_source_position=position, get_target_position=["vec_lon", "vec_lat"],
                get_color=rgba(SERIES_ORANGE, 210), get_width=2.5, width_units=pixels, pickable=False,
                parameters=ON_TOP))
        moored = carriers[carriers["at_berth"].astype(bool)]
        if not moored.empty:
            layers.append(pdk.Layer(
                "ScatterplotLayer", id="carrier-at-berth", data=_payload(moored, *position), get_position=position,
                get_radius=220, radius_units=meters, radius_min_pixels=16, filled=False, stroked=True,
                get_line_color=rgba(STATUS_WARNING, 230), line_width_min_pixels=2, pickable=False,
                parameters=ON_TOP))
        layers.append(pdk.Layer(
            "IconLayer", id="lng-carriers", data=_payload(carriers, *position, "icon_data", "angle"),
            get_position=position, get_icon="icon_data", get_size=38, size_units=pixels, size_min_pixels=24,
            get_angle="angle", get_color=rgba(SERIES_ORANGE, 255), billboard=False, pickable=True,
            auto_highlight=True, parameters=ON_TOP))
    return layers


def map_settings() -> dict[str, Any]:
    """Carto dark basemap (no key); Mapbox dark if ``MAPBOX_API_KEY`` is set (read from the environment only)."""
    token = os.getenv(MAPBOX_TOKEN_ENV)
    if token:
        return {"map_provider": "mapbox", "map_style": MAPBOX_STYLE, "api_keys": {"mapbox": token}}
    return {"map_provider": "carto", "map_style": pdk.map_styles.CARTO_DARK}


def build_deck(vessels: pd.DataFrame, *, focus_terminal_id: str | None = None, show_service: bool = True,
               height: int = 640) -> pdk.Deck:
    """The pydeck map (``vessels`` = :func:`vessel_layer_frame` output; may be empty)."""
    return pdk.Deck(layers=build_layers(vessels, show_service=show_service),
                    initial_view_state=view_state(focus_terminal_id),
                    tooltip={"html": TOOLTIP_HTML, "style": {"backgroundColor": "#1a1a19", "color": "#ffffff"}},
                    height=height, **map_settings())


def fleet_summary(snapshot: pd.DataFrame) -> dict[str, int]:
    """Counts for the KPI row."""
    if snapshot.empty:
        return {"vessels": 0, VESSEL_CARRIER: 0, VESSEL_FSRU: 0, VESSEL_SERVICE: 0, "carriers_at_berth": 0,
                "type_84": 0}
    carriers = snapshot["category"] == VESSEL_CARRIER
    return {"vessels": int(len(snapshot)),
            **{c: int((snapshot["category"] == c).sum()) for c in VESSEL_CATEGORIES},
            "carriers_at_berth": int((carriers & snapshot["at_berth"].astype(bool)).sum()),
            "type_84": int((carriers & snapshot["ship_type_84"].astype(bool)).sum())}


VESSEL_TABLE_COLUMNS: Final[tuple[str, ...]] = (
    "ship_name", "mmsi", "imo", "category", "ship_type", "loa_m", "draught_m", "sog_kn", "course_deg",
    "destination", "terminal", "at_berth", "received_at_utc")


# ---------------------------------------------------------------------------------------------------------------------
# Streamlit
# ---------------------------------------------------------------------------------------------------------------------
def render_maritime_gis(*, record_dir: Path = RECORD_DIR, now: pd.Timestamp | None = None,
                        key_prefix: str = "gis") -> None:
    """Draw the GIS tab (controls, KPI row, map, vessel table)."""
    import streamlit as st

    now = pd.Timestamp.now(tz="UTC") if now is None else now
    st.subheader("🗺️ Maritime GIS Tracker - NW-Europe LNG Terminals")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    terminal_ids: Sequence[str | None] = [None, *(t.terminal_id for t in TERMINALS)]
    focus = c1.selectbox("Fokus", terminal_ids, key=f"{key_prefix}_focus",
                         format_func=lambda tid: "Übersicht (alle 12 Terminals)" if tid is None
                         else f"{get_terminal(tid).name} ({get_terminal(tid).country})")
    max_age_h = c2.selectbox("Max. Positionsalter", [1, 2, 6, 24], index=1, key=f"{key_prefix}_age",
                             format_func=lambda h: f"{h} h")
    strict = c3.toggle("Nur Typ 84 (strikt)", value=False, key=f"{key_prefix}_strict",
                       help="Sensitivität: LNG Carrier nur bei AIS-Typ 84 statt Tanker-Familie 80-89 (§4q).")
    show_service = c4.toggle("Service-Schiffe", value=True, key=f"{key_prefix}_service")

    lookback = pd.Timedelta(hours=max_age_h)
    records, problems = read_recent_records(record_dir, now=now, lookback=max(lookback, STATIC_LOOKBACK))
    for problem in problems:
        st.error(f"AIS-Log-Datei übersprungen: {problem}")
    snapshot = vessel_snapshot(records, now=now, max_age=lookback,
                               ship_type_filter="strict_84" if strict else SHIP_TYPE_FILTER_TANKER)
    vessels = vessel_layer_frame(snapshot, now=now)
    counts = fleet_summary(snapshot)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Schiffe (≤ Alter)", counts["vessels"])
    k2.metric("LNG Carrier", counts[VESSEL_CARRIER], delta=f"{counts['type_84']}× Typ 84", delta_color="off")
    k3.metric("Carrier am Kai", counts["carriers_at_berth"])
    k4.metric("FSRU / Regas", counts[VESSEL_FSRU])
    k5.metric("Service / Sonstige", counts[VESSEL_SERVICE])
    if not record_files(record_dir):
        st.info(f"ℹ️ Kein AIS-Record-Log unter `{record_dir}` - die Karte zeigt nur die Terminal-Geofences. "
                "Recorder starten: `docker compose --profile ais up -d bot-ais-recorder` "
                "(braucht `AISSTREAM_API_KEY`).")
    elif snapshot.empty:
        st.info(f"ℹ️ Keine Position jünger als {max_age_h} h im Record-Log (Recorder läuft? letzte Dateien prüfen).")
    st.pydeck_chart(build_deck(vessels, focus_terminal_id=focus, show_service=show_service))
    st.caption("▲ orange = LNG Carrier (Pfeil = COG, Linie = Weg in 15 min bei aktueller SOG; Ring = am Kai, "
               "SOG ≤ 1 kn) · ● türkis = FSRU · ● grau = Service · Säulen = Geofence 500 m (South Hook 600 m), "
               "blau onshore / türkis FSRU. Zeitbasis: Empfangszeit des Recorders (UTC).")
    if not snapshot.empty:
        with st.expander(f"Schiffsliste ({len(snapshot)})", expanded=False):
            table = snapshot.loc[:, list(VESSEL_TABLE_COLUMNS)].copy()
            table["category"] = table["category"].map(CATEGORY_LABELS)
            st.dataframe(table, hide_index=True)
