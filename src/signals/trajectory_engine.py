"""Module 6 - fleet trajectory engine: mid-ocean LNG diversions → ``MacroSignal`` ``FLEET_PIVOT_EU``.

Macro layer of the quantamental stat-arb book (DOCUMENTATION.md §4x). **Alert / paper only - no price or return is
read here, and no rule in it has been tested against prices.** The specification (``TrajectorySpec``, SHA-256 pinned in
``FROZEN_TRAJECTORY_SPEC_SHA256`` and in ``tests/test_trajectory_engine.py``) is frozen before any return contact.

Rules (``TrajectorySpec``)
--------------------------
A *mid-ocean diversion* of one deep-sea tanker is either

* **DESTINATION** - the crew-entered AIS destination changes from a non-empty, non-European entry (e.g. ``SINGAPORE``,
  ``FOR ORDERS``) to a European one (registered NW-European terminals, Iberian / Mediterranean / Baltic import ports,
  ``UKC`` / ``EUROPE``; token match on the normalised text) while the vessel's last position (≤ 6 h before the change)
  is mid-ocean; or
* **HEADING** - the course over ground (true heading if no COG; only while SOG ≥ 5 kn) turns by **more than 90°**
  against a steady 12 h baseline course (circular mean, resultant ≥ 0.8, ≥ 3 reports) and **stays** more than 90° off
  for 12 h (every report from the onset to the confirming report ≥ 12 h later, no gap > 6 h), the onset is mid-ocean,
  and the new course (circular mean) points to Europe - within ±30° of the great-circle bearing to the Western
  Approaches (49.5° N, 6° W) or to the Strait of Gibraltar - while the baseline course did not.

*Mid-ocean* = at least 200 nm from every reference port (the 12 registered NW-European LNG terminals plus ~35 Atlantic,
Mediterranean, Arctic and Gulf LNG ports, approximate positions ≤ 10 nm, used only for this distance test).

Eligible vessels: the latest static report ≤ the decision time has an AIS tanker type (80-89) and a length overall
≥ 250 m (deep-sea class; unknown type or length → excluded, fail-closed); with ``fleet_mmsis`` only that fleet counts -
the tanker family also contains crude carriers, so a curated LNG fleet list is the stronger filter.

**Fleet pivot**: more than two vessels (≥ 3 distinct MMSIs) with a diversion *to Europe* whose confirmation became
observable within the last 48 h → one ``MacroSignal(signal_type="FLEET_PIVOT_EU")`` with the implied gas direction SELL
(more cargoes for Europe → bearish TTF). Cooldown 48 h after a fleet signal.

Causal timing: only records *received* ≤ the decision time are used; a diversion counts from the receipt of its
confirming report (HEADING: the report ≥ 12 h after the onset; DESTINATION: the changed static report), never earlier.

Coverage caveat (decisive): the frozen AIS recorder (``ais-ingest-v1``) keeps positions within 5 km of a NW-European
berth plus a 72 h follow-up of tankers that *left* a berth. Inbound tankers in the open Atlantic are therefore not in
the log, and the scanner is silent on it by construction. It needs satellite AIS or a global aisstream subscription
filtered to a fleet MMSI list (≤ 200 MMSIs per subscription) - until then ``--scan`` documents the absence.

Usage::

    python3 -m src.signals.trajectory_engine --scan              # dry run over the AIS record log (last 72 h)
    python3 -m src.signals.trajectory_engine --verify-spec       # exit 5 if the freeze is broken
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

import pandas as pd

from src.config import DATA_DIR
from src.data.ais_ship_tracker import (
    RECORD_DIR,
    AisLogError,
    AisPosition,
    AisRecord,
    AisStatic,
    read_record_file,
    record_from_dict,
)
from src.data.lng_terminal_registry import TERMINALS, is_lng_candidate_ship_type, valid_coordinate
from src.signals.event_engine import INSTRUMENT_TTF, SELL, Action, iso_utc, utc_now

logger = logging.getLogger(__name__)

MacroSignalType = Literal["FLEET_PIVOT_EU"]
FLEET_PIVOT_EU: Final[MacroSignalType] = "FLEET_PIVOT_EU"
MACRO_SIGNAL_TYPES: Final[tuple[str, ...]] = (FLEET_PIVOT_EU,)
PivotKind = Literal["HEADING", "DESTINATION"]
PIVOT_HEADING: Final[PivotKind] = "HEADING"
PIVOT_DESTINATION: Final[PivotKind] = "DESTINATION"

MACRO_LOG_PATH: Final[Path] = DATA_DIR / "macro_fleet_signals.json"
MACRO_LOG_SCHEMA_VERSION: Final[int] = 1
EARTH_RADIUS_NM: Final[float] = 3_440.065
EXIT_OK: Final[int] = 0
EXIT_SPEC: Final[int] = 5

# Approximate positions (≤ 10 nm) - used only for the 200 nm mid-ocean distance test.
_REFERENCE_PORTS: Final[tuple[tuple[str, float, float], ...]] = (
    # US Gulf / East Coast / Caribbean export
    ("SABINE_PASS", 29.73, -93.87), ("CAMERON", 29.78, -93.33), ("CORPUS_CHRISTI", 27.88, -97.27),
    ("FREEPORT_TX", 28.93, -95.31), ("PLAQUEMINES", 29.62, -89.92), ("COVE_POINT", 38.39, -76.38),
    ("ELBA_ISLAND", 32.09, -81.02), ("ALTAMIRA", 22.48, -97.86), ("POINT_FORTIN", 10.18, -61.68),
    ("PANAMA_COLON", 9.38, -79.92),
    # Africa / Mediterranean export
    ("BONNY", 4.42, 7.15), ("PUNTA_EUROPA", 3.78, 8.71), ("KRIBI", 2.94, 9.91), ("SOYO", -6.12, 12.37),
    ("CAPE_TOWN", -33.90, 18.40), ("ARZEW", 35.85, -0.32), ("SKIKDA", 36.88, 6.92), ("IDKU", 31.32, 30.30),
    ("DAMIETTA", 31.47, 31.76),
    # Arctic / Middle East export
    ("HAMMERFEST", 70.69, 23.60), ("SABETTA", 71.27, 72.07), ("RAS_LAFFAN", 25.92, 51.55),
    # European import outside the NW-European registry, straits
    ("SINES", 37.95, -8.87), ("HUELVA", 37.14, -6.95), ("BILBAO", 43.36, -3.09), ("MUGARDOS", 43.46, -8.25),
    ("BARCELONA", 41.34, 2.16), ("SAGUNTO", 39.64, -0.21), ("CARTAGENA", 37.57, -0.97), ("FOS", 43.42, 4.88),
    ("PANIGAGLIA", 44.07, 9.84), ("ADRIATIC_LNG", 45.09, 12.59), ("KRK", 45.23, 14.54),
    ("REVITHOUSSA", 37.96, 23.40), ("SWINOUJSCIE", 53.93, 14.27), ("KLAIPEDA", 55.68, 21.12),
    ("INKOO", 60.04, 24.00), ("GIBRALTAR_STRAIT", 35.95, -5.60),
)
_EUROPEAN_DESTINATION_TOKENS: Final[tuple[str, ...]] = (
    # registered NW-European terminals (names and UN/LOCODEs)
    "ROTTERDAM", "NLRTM", "GATE", "MAASVLAKTE", "EEMSHAVEN", "NLEEM", "WILHELMSHAVEN", "DEWVN", "BRUNSBUETTEL",
    "BRUNSBUTTEL", "DEBRB", "STADE", "DESTA", "DUNKERQUE", "DUNKIRK", "FRDKK", "MONTOIR", "STNAZAIRE", "FRMTX",
    "ZEEBRUGGE", "BEZEE", "GRAIN", "GBIOG", "MILFORD", "GBMLF", "SOUTHHOOK", "DRAGON",
    # other European import ports
    "SINES", "PTSIN", "HUELVA", "ESHUV", "BILBAO", "ESBIO", "MUGARDOS", "FERROL", "BARCELONA", "ESBCN", "SAGUNTO",
    "ESSAG", "CARTAGENA", "ESCAR", "FOS", "FRFOS", "PANIGAGLIA", "LASPEZIA", "ROVIGO", "PORTOVIRO", "PIOMBINO",
    "RAVENNA", "LIVORNO", "KRK", "OMISALJ", "HRKRK", "REVITHOUSSA", "ALEXANDROUPOLIS", "SWINOUJSCIE", "PLSWI",
    "KLAIPEDA", "LTKLJ", "INKOO", "FIINK", "GDANSK",
    # regional orders
    "EUROPE", "NWE", "NWEUROPE", "UKC", "UK", "CONTINENT",
)


class TrajectoryInputError(ValueError):
    """Invalid scanner input (naive time, malformed macro record, inconsistent spec)."""


class MacroLogError(RuntimeError):
    """The macro signal log cannot be read (corrupt JSON, unknown schema, invalid record)."""


# ---------------------------------------------------------------------------------------------------------------------
# Frozen specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TrajectorySpec:
    """Every threshold, reference point and token of the diversion and fleet rules - hashed and pinned."""

    version: str = "trajectory-engine-v1-2026-10-04"
    mode: str = "alert_paper_only"
    heading_change_min_deg: float = 90.0
    persistence_h: float = 12.0
    baseline_h: float = 12.0
    baseline_min_reports: int = 3
    baseline_min_resultant: float = 0.8
    min_sog_kn: float = 5.0
    max_gap_h: float = 6.0
    destination_position_max_age_h: float = 6.0
    mid_ocean_min_distance_nm: float = 200.0
    eu_course_tolerance_deg: float = 30.0
    eu_reference_points: tuple[tuple[str, float, float], ...] = (
        ("WESTERN_APPROACHES", 49.5, -6.0), ("GIBRALTAR", 35.95, -5.6))
    reference_ports: tuple[tuple[str, float, float], ...] = _REFERENCE_PORTS
    european_destination_tokens: tuple[str, ...] = _EUROPEAN_DESTINATION_TOKENS
    ship_type_filter: str = "tanker_80_89"
    min_loa_m: float = 250.0
    fleet_window_h: float = 48.0
    min_pivot_vessels: int = 3
    cooldown_h: float = 48.0
    record_window_h: float = 72.0
    implied_action: str = SELL
    target_instrument: str = INSTRUMENT_TTF

    def __post_init__(self) -> None:
        if not 0.0 < self.heading_change_min_deg < 180.0:
            raise TrajectoryInputError("heading_change_min_deg ∈ (0, 180) verlangt.")
        if min(self.persistence_h, self.baseline_h, self.max_gap_h, self.fleet_window_h, self.cooldown_h,
               self.destination_position_max_age_h) <= 0:
            raise TrajectoryInputError("Zeitfenster müssen > 0 sein.")
        if self.record_window_h < self.fleet_window_h + self.persistence_h + self.baseline_h:
            raise TrajectoryInputError("record_window_h muss Flotten-, Persistenz- und Basisfenster abdecken.")
        if self.min_pivot_vessels < 1 or self.baseline_min_reports < 2:
            raise TrajectoryInputError("min_pivot_vessels ≥ 1 und baseline_min_reports ≥ 2 verlangt.")
        if not (0.0 < self.baseline_min_resultant <= 1.0 and 0.0 < self.eu_course_tolerance_deg < 90.0):
            raise TrajectoryInputError("Resultante ∈ (0, 1], EU-Toleranz ∈ (0, 90) verlangt.")
        if self.mid_ocean_min_distance_nm <= 0 or self.min_sog_kn < 0 or self.min_loa_m < 0:
            raise TrajectoryInputError("Distanz > 0, SOG ≥ 0, LOA ≥ 0 verlangt.")
        for name, lat, lon in (*self.eu_reference_points, *self.reference_ports):
            if not valid_coordinate(lat, lon):
                raise TrajectoryInputError(f"Referenzpunkt {name}: ungültige Koordinate.")
        if self.implied_action != SELL:
            raise TrajectoryInputError("FLEET_PIVOT_EU impliziert SELL (mehr Ladungen für Europa).")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


TRAJECTORY_SPEC: Final[TrajectorySpec] = TrajectorySpec()
FROZEN_TRAJECTORY_SPEC_SHA256: Final[str] = "99e1fccd8d72ab73bb97811cddb7f7be76a8794e142e433c76399f891f058f02"


def verify_spec(spec: TrajectorySpec = TRAJECTORY_SPEC) -> list[str]:
    """Problems with the freeze (empty list = intact)."""
    if spec.sha256() != FROZEN_TRAJECTORY_SPEC_SHA256:
        return [f"Trajectory-Spezifikation {spec.sha256()[:12]}… ≠ eingefroren "
                f"{FROZEN_TRAJECTORY_SPEC_SHA256[:12]}… - neue Version nötig."]
    return []


# ---------------------------------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------------------------------
def haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in nautical miles."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_NM * math.asin(min(1.0, math.sqrt(a)))


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing from point 1 to point 2, degrees in [0, 360)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(x, y)) % 360.0


def angular_difference_deg(a: float, b: float) -> float:
    """Smallest absolute difference of two bearings, degrees in [0, 180]."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def circular_mean_deg(angles: Sequence[float]) -> tuple[float, float]:
    """(mean bearing in [0, 360), resultant length in [0, 1]) of a non-empty bearing sample."""
    if not angles:
        raise TrajectoryInputError("Leere Kursstichprobe.")
    s = sum(math.sin(math.radians(a)) for a in angles) / len(angles)
    c = sum(math.cos(math.radians(a)) for a in angles) / len(angles)
    return math.degrees(math.atan2(s, c)) % 360.0, math.hypot(s, c)


def normalise_destination(raw: str | None) -> str:
    """Upper-case, alphanumeric tokens joined by single spaces (``"nl rtm>gate"`` → ``"NL RTM GATE"``)."""
    if not raw:
        return ""
    return " ".join(re.findall(r"[A-Z0-9]+", raw.upper()))


def is_european_destination(normalised: str, spec: TrajectorySpec = TRAJECTORY_SPEC) -> bool:
    """A token - or two / three adjacent tokens written together (``NL RTM`` → ``NLRTM``) - is a European one."""
    tokens = normalised.split()
    candidates = set(tokens)
    candidates |= {a + b for a, b in zip(tokens, tokens[1:], strict=False)}
    candidates |= {a + b + c for a, b, c in zip(tokens, tokens[1:], tokens[2:], strict=False)}
    return bool(candidates & set(spec.european_destination_tokens))


# ---------------------------------------------------------------------------------------------------------------------
# Events and signals
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class VesselPivot:
    """One confirmed mid-ocean diversion to Europe. ``confirmed_utc`` = receipt of the confirming report."""

    mmsi: int
    kind: PivotKind
    onset_utc: str
    confirmed_utc: str
    latitude: float
    longitude: float
    distance_to_port_nm: float
    old_course_deg: float | None = None
    new_course_deg: float | None = None
    old_destination: str | None = None
    new_destination: str | None = None
    ship_name: str | None = None

    def describe(self) -> str:
        if self.kind == PIVOT_HEADING:
            change = f"Kurs {self.old_course_deg:.0f}° → {self.new_course_deg:.0f}°"
        else:
            change = f"Ziel {self.old_destination!r} → {self.new_destination!r}"
        return (f"{self.ship_name or self.mmsi} ({self.kind}): {change} bei {self.latitude:.1f}°/{self.longitude:.1f}° "
                f"({self.distance_to_port_nm:.0f} nm vom nächsten Hafen), bestätigt {self.confirmed_utc}")

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> VesselPivot:
        kind = str(record["kind"])
        if kind not in (PIVOT_HEADING, PIVOT_DESTINATION):
            raise MacroLogError(f"Pivot-Art {kind!r} unbekannt.")

        def opt_float(key: str) -> float | None:
            value = record.get(key)
            return None if value is None else float(value)

        def opt_str(key: str) -> str | None:
            value = record.get(key)
            return None if value is None else str(value)

        pivot_kind: PivotKind = PIVOT_HEADING if kind == PIVOT_HEADING else PIVOT_DESTINATION
        return cls(mmsi=int(record["mmsi"]), kind=pivot_kind, onset_utc=str(record["onset_utc"]),
                   confirmed_utc=str(record["confirmed_utc"]), latitude=float(record["latitude"]),
                   longitude=float(record["longitude"]), distance_to_port_nm=float(record["distance_to_port_nm"]),
                   old_course_deg=opt_float("old_course_deg"), new_course_deg=opt_float("new_course_deg"),
                   old_destination=opt_str("old_destination"), new_destination=opt_str("new_destination"),
                   ship_name=opt_str("ship_name"))


@dataclass(frozen=True, slots=True)
class MacroSignal:
    """Fleet-level macro regime signal (alert / paper only - never an order).

    ``timestamp`` is the decision time (ISO-8601 UTC); ``implied_action`` the gas direction the regime implies on
    ``target_instrument`` (FLEET_PIVOT_EU → SELL TTF); ``vessels`` the distinct MMSIs that pivoted within ``window_h``.
    """

    timestamp: str
    signal_type: MacroSignalType
    implied_action: Action
    target_instrument: str
    pivot_count: int
    window_h: float
    vessels: tuple[int, ...]
    pivots: tuple[VesselPivot, ...]
    reasoning: str
    spec_version: str = TRAJECTORY_SPEC.version
    signal_id: str = ""

    def __post_init__(self) -> None:
        try:
            stamp = pd.Timestamp(self.timestamp)
        except (TypeError, ValueError) as exc:
            raise TrajectoryInputError(f"MacroSignal.timestamp {self.timestamp!r} unlesbar ({exc}).") from None
        if pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset() != pd.Timedelta(0):
            raise TrajectoryInputError(f"MacroSignal.timestamp {self.timestamp!r}: UTC-Zeitstempel verlangt.")
        if self.signal_type not in MACRO_SIGNAL_TYPES:
            raise TrajectoryInputError(f"MacroSignal.signal_type {self.signal_type!r} ∉ {MACRO_SIGNAL_TYPES}.")
        if self.implied_action != SELL:
            raise TrajectoryInputError("FLEET_PIVOT_EU impliziert SELL.")
        if self.pivot_count != len(set(self.vessels)) or self.pivot_count < 1:
            raise TrajectoryInputError("pivot_count muss der Zahl verschiedener Schiffe entsprechen (≥ 1).")
        if not self.signal_id:
            raw = f"{self.signal_type}|{self.timestamp}|{','.join(str(m) for m in sorted(self.vessels))}"
            object.__setattr__(self, "signal_id", hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16])

    @property
    def time(self) -> pd.Timestamp:
        return pd.Timestamp(self.timestamp)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> MacroSignal:
        """Inverse of :meth:`to_record`.

        Raises:
            MacroLogError: missing or invalid fields.
        """
        try:
            return cls(
                timestamp=str(record["timestamp"]), signal_type=cast(MacroSignalType, record["signal_type"]),
                implied_action=cast(Action, record["implied_action"]),
                target_instrument=str(record["target_instrument"]), pivot_count=int(record["pivot_count"]),
                window_h=float(record["window_h"]), vessels=tuple(int(m) for m in record["vessels"]),
                pivots=tuple(VesselPivot.from_record(p) for p in record["pivots"]),
                reasoning=str(record["reasoning"]), spec_version=str(record.get("spec_version", "")),
                signal_id=str(record.get("signal_id") or ""))
        except (KeyError, TypeError, ValueError) as exc:
            raise MacroLogError(f"Ungültiger Macro-Record: {type(exc).__name__}: {exc}") from None


def hypothetical_fleet_pivot(timestamp: pd.Timestamp, *, vessels: int = 3) -> MacroSignal:
    """A labelled what-if FLEET_PIVOT_EU (dashboard scenario, tests) - never written to the macro log."""
    pivots = tuple(VesselPivot(mmsi=900_000_000 + i, kind=PIVOT_HEADING, onset_utc=iso_utc(timestamp),
                               confirmed_utc=iso_utc(timestamp), latitude=30.0, longitude=-45.0,
                               distance_to_port_nm=900.0, old_course_deg=120.0, new_course_deg=40.0,
                               ship_name=f"SCENARIO-{i + 1}") for i in range(vessels))
    return MacroSignal(timestamp=iso_utc(timestamp), signal_type=FLEET_PIVOT_EU, implied_action=SELL,
                       target_instrument=INSTRUMENT_TTF, pivot_count=vessels, window_h=TRAJECTORY_SPEC.fleet_window_h,
                       vessels=tuple(p.mmsi for p in pivots), pivots=pivots,
                       reasoning="Hypothetisches Szenario (what-if) - kein Scanner-Signal.")


# ---------------------------------------------------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Track:
    """One position report reduced to what the rules read (event time for geometry, receipt for availability)."""

    t: pd.Timestamp
    received: pd.Timestamp
    lat: float
    lon: float
    sog: float | None
    course: float | None


@dataclass(frozen=True, slots=True)
class ScanReport:
    """Outcome of one scan (diagnostics included, so silence can be told apart from absence of data)."""

    decision_time: str
    records_used: int
    vessels_seen: int
    eligible_vessels: int
    mid_ocean_positions: int
    pivots: tuple[VesselPivot, ...]
    macro_signal: MacroSignal | None
    note: str

    def summary(self) -> str:
        fired = f"FEUERT {self.macro_signal.signal_type}" if self.macro_signal else "kein Flottensignal"
        return (f"{self.decision_time}: {self.records_used} Records · {self.vessels_seen} Schiffe · "
                f"{self.eligible_vessels} berechtigt · {self.mid_ocean_positions} Mid-Ocean-Positionen · "
                f"{len(self.pivots)} EU-Pivots → {fired}" + (f" ({self.note})" if self.note else ""))


class MacroPivotScanner:
    """Detects mid-ocean diversions to Europe per vessel and the fleet pivot across vessels (see module docstring).

    Args:
        spec: frozen specification (default ``TRAJECTORY_SPEC``).
        fleet_mmsis: optional allow-list of LNG carrier MMSIs; ``None`` = the ship-type / length filter only.
        clock: decision clock (tz-aware UTC), injectable for replays and tests.
    """

    def __init__(self, spec: TrajectorySpec = TRAJECTORY_SPEC, *, fleet_mmsis: Iterable[int] | None = None,
                 clock: Callable[[], pd.Timestamp] = utc_now) -> None:
        self.spec = spec
        self._fleet = None if fleet_mmsis is None else frozenset(int(m) for m in fleet_mmsis)
        self._clock = clock
        self._last_signal_at: pd.Timestamp | None = None
        self._ports = tuple((lat, lon) for _, lat, lon in spec.reference_ports) + tuple(
            (b.lat, b.lon) for t in TERMINALS for b in t.berths)

    # -- state -----------------------------------------------------------------------------------------------------
    def seed(self, signals: Iterable[MacroSignal]) -> None:
        """Restore the cooldown from earlier fleet signals (e.g. the macro log)."""
        for signal in signals:
            if self._last_signal_at is None or signal.time > self._last_signal_at:
                self._last_signal_at = signal.time

    # -- helpers -----------------------------------------------------------------------------------------------------
    def distance_to_port_nm(self, lat: float, lon: float) -> float:
        """Distance to the nearest reference port / registered berth."""
        return min(haversine_nm(lat, lon, plat, plon) for plat, plon in self._ports)

    def is_mid_ocean(self, lat: float, lon: float) -> bool:
        return self.distance_to_port_nm(lat, lon) >= self.spec.mid_ocean_min_distance_nm

    def _europe_offset_deg(self, lat: float, lon: float, course: float) -> float:
        """Smallest angle between ``course`` and the bearing to a European reference point."""
        return min(angular_difference_deg(course, initial_bearing_deg(lat, lon, rlat, rlon))
                   for _, rlat, rlon in self.spec.eu_reference_points)

    def _eligible(self, mmsi: int, statics: Sequence[AisStatic]) -> bool:
        if self._fleet is not None and mmsi not in self._fleet:
            return False
        if not statics:
            return False
        latest = statics[-1]
        loa = latest.loa_m
        return (is_lng_candidate_ship_type(latest.ship_type, self.spec.ship_type_filter)
                and loa is not None and loa >= self.spec.min_loa_m)

    @staticmethod
    def _parse(records: Iterable[Mapping[str, Any] | AisRecord]) -> list[AisRecord]:
        parsed: list[AisRecord] = []
        for record in records:
            if isinstance(record, (AisPosition, AisStatic)):
                parsed.append(record)
                continue
            try:
                parsed.append(record_from_dict(record))
            except AisLogError as exc:
                logger.warning("AIS-Record übersprungen: %s", exc)
        return parsed

    def _track(self, positions: Sequence[AisPosition]) -> list[_Track]:
        out: list[_Track] = []
        for p in positions:
            if not p.has_position or p.latitude is None or p.longitude is None:
                continue
            course = p.course_over_ground if p.course_over_ground is not None else (
                float(p.true_heading) if p.true_heading is not None else None)
            out.append(_Track(t=p.event_time_utc, received=p.received_at_utc, lat=p.latitude, lon=p.longitude,
                              sog=p.speed_over_ground, course=None if course is None else course % 360.0))
        out.sort(key=lambda r: (r.t, r.received))
        return out

    # -- per-vessel rules ----------------------------------------------------------------------------------------------
    def _heading_pivot(self, mmsi: int, track: Sequence[_Track], name: str | None,
                       now: pd.Timestamp) -> VesselPivot | None:
        spec = self.spec
        moving = [r for r in track if r.course is not None and r.sog is not None and r.sog >= spec.min_sog_kn]
        baseline_span = pd.Timedelta(hours=spec.baseline_h)
        persistence = pd.Timedelta(hours=spec.persistence_h)
        max_gap = pd.Timedelta(hours=spec.max_gap_h)
        window_start = now - pd.Timedelta(hours=spec.fleet_window_h)
        for k, onset in enumerate(moving):
            base = [r for r in moving[:k] if onset.t - baseline_span <= r.t < onset.t]
            if len(base) < spec.baseline_min_reports or onset.t - base[0].t < baseline_span / 2:
                continue
            if onset.t - base[-1].t > max_gap:
                continue
            base_course, resultant = circular_mean_deg([cast(float, r.course) for r in base])
            if resultant < spec.baseline_min_resultant:
                continue
            if angular_difference_deg(cast(float, onset.course), base_course) <= spec.heading_change_min_deg:
                continue
            if not self.is_mid_ocean(onset.lat, onset.lon):
                continue
            confirm_index = next((j for j in range(k, len(moving)) if moving[j].t - onset.t >= persistence), None)
            if confirm_index is None:
                continue
            run = moving[k:confirm_index + 1]
            confirm = run[-1]
            if confirm.received > now or confirm.received <= window_start:
                continue
            if any(b.t - a.t > max_gap for a, b in zip(run, run[1:], strict=False)):
                continue
            if any(angular_difference_deg(cast(float, r.course), base_course) <= spec.heading_change_min_deg
                   for r in run):
                continue
            new_course, _ = circular_mean_deg([cast(float, r.course) for r in run])
            if self._europe_offset_deg(confirm.lat, confirm.lon, new_course) > spec.eu_course_tolerance_deg:
                continue
            if self._europe_offset_deg(onset.lat, onset.lon, base_course) <= spec.eu_course_tolerance_deg:
                continue                                           # already steering for Europe - no pivot
            return VesselPivot(mmsi=mmsi, kind=PIVOT_HEADING, onset_utc=iso_utc(onset.t),
                               confirmed_utc=iso_utc(confirm.received), latitude=onset.lat, longitude=onset.lon,
                               distance_to_port_nm=round(self.distance_to_port_nm(onset.lat, onset.lon), 1),
                               old_course_deg=round(base_course, 1), new_course_deg=round(new_course, 1),
                               ship_name=name)
        return None

    def _destination_pivot(self, mmsi: int, statics: Sequence[AisStatic], track: Sequence[_Track],
                           name: str | None, now: pd.Timestamp) -> VesselPivot | None:
        spec = self.spec
        window_start = now - pd.Timedelta(hours=spec.fleet_window_h)
        max_age = pd.Timedelta(hours=spec.destination_position_max_age_h)
        previous = ""
        for report in statics:
            current = normalise_destination(report.destination_port)
            if not current:
                continue
            if (previous and current != previous and window_start < report.received_at_utc <= now
                    and is_european_destination(current, spec) and not is_european_destination(previous, spec)):
                change_t = report.event_time_utc
                fixes = [r for r in track if change_t - max_age <= r.t <= change_t and r.received <= now]
                if fixes and self.is_mid_ocean(fixes[-1].lat, fixes[-1].lon):
                    fix = fixes[-1]
                    return VesselPivot(mmsi=mmsi, kind=PIVOT_DESTINATION, onset_utc=iso_utc(change_t),
                                       confirmed_utc=iso_utc(report.received_at_utc), latitude=fix.lat,
                                       longitude=fix.lon,
                                       distance_to_port_nm=round(self.distance_to_port_nm(fix.lat, fix.lon), 1),
                                       old_destination=previous, new_destination=current, ship_name=name)
            previous = current
        return None

    # -- scans ---------------------------------------------------------------------------------------------------------
    def detect_pivots(self, records: Iterable[Mapping[str, Any] | AisRecord], *,
                      now: pd.Timestamp) -> tuple[VesselPivot, ...]:
        """Confirmed diversions to Europe (one per vessel, earliest confirmation) observable in (now − 48 h, now]."""
        return self._scan(records, now)[0]

    def _scan(self, records: Iterable[Mapping[str, Any] | AisRecord],
              now: pd.Timestamp) -> tuple[tuple[VesselPivot, ...], int, int, int, int]:
        if now.tzinfo is None:
            raise TrajectoryInputError("now muss zeitzonenbehaftet sein (UTC).")
        now = now.tz_convert("UTC")
        horizon = now - pd.Timedelta(hours=self.spec.record_window_h)
        # positions: the record window only; static reports: every one received ≤ now (eligibility and the destination
        # history need the last known static even when the crew has not re-sent it inside the window)
        used = [r for r in self._parse(records) if r.received_at_utc <= now
                and (isinstance(r, AisStatic) or horizon <= r.received_at_utc)]
        positions: dict[int, list[AisPosition]] = defaultdict(list)
        statics: dict[int, list[AisStatic]] = defaultdict(list)
        for record in used:
            if isinstance(record, AisPosition):
                positions[record.mmsi].append(record)
            else:
                statics[record.mmsi].append(record)
        pivots: list[VesselPivot] = []
        eligible = mid_ocean = 0
        for mmsi in sorted(set(positions) | set(statics)):
            vessel_statics = sorted(statics.get(mmsi, []), key=lambda s: (s.event_time_utc, s.received_at_utc))
            if not self._eligible(mmsi, vessel_statics):
                continue
            eligible += 1
            track = self._track(positions.get(mmsi, []))
            mid_ocean += sum(1 for r in track if self.is_mid_ocean(r.lat, r.lon))
            name = vessel_statics[-1].ship_name if vessel_statics else None
            found = [p for p in (self._heading_pivot(mmsi, track, name, now),
                                 self._destination_pivot(mmsi, vessel_statics, track, name, now)) if p is not None]
            if found:
                pivots.append(min(found, key=lambda p: p.confirmed_utc))
        vessels = len(set(positions) | set(statics))
        return tuple(sorted(pivots, key=lambda p: (p.confirmed_utc, p.mmsi))), len(used), vessels, eligible, mid_ocean

    def scan(self, records: Iterable[Mapping[str, Any] | AisRecord], *,
             now: pd.Timestamp | None = None) -> ScanReport:
        """Pivots of the window and - with ≥ ``min_pivot_vessels`` of them, outside the cooldown - a fleet signal."""
        decision = self._clock() if now is None else now
        pivots, used, vessels, eligible, mid_ocean = self._scan(records, decision)
        decision = decision.tz_convert("UTC")
        signal: MacroSignal | None = None
        note = ""
        if used and not mid_ocean:
            note = "keine Mid-Ocean-Positionen im Fenster (AIS-Log ist liegeplatznah - Satelliten-AIS nötig)"
        if len(pivots) >= self.spec.min_pivot_vessels:
            cooling = (self._last_signal_at is not None
                       and decision - self._last_signal_at < pd.Timedelta(hours=self.spec.cooldown_h))
            if cooling:
                note = f"Cooldown seit {iso_utc(cast(pd.Timestamp, self._last_signal_at))}"
            else:
                signal = MacroSignal(
                    timestamp=iso_utc(decision), signal_type=FLEET_PIVOT_EU, implied_action=SELL,
                    target_instrument=self.spec.target_instrument, pivot_count=len(pivots),
                    window_h=self.spec.fleet_window_h, vessels=tuple(p.mmsi for p in pivots), pivots=pivots,
                    reasoning=(f"{len(pivots)} Tanker mit Mid-Ocean-Diversion nach Europa in "
                               f"{self.spec.fleet_window_h:.0f} h (> {self.spec.min_pivot_vessels - 1}) → mehr "
                               f"Ladungen für Europa → SELL {self.spec.target_instrument}"))
                self._last_signal_at = decision
                logger.warning("🚢 %s", signal.reasoning)
        return ScanReport(decision_time=iso_utc(decision), records_used=used, vessels_seen=vessels,
                          eligible_vessels=eligible, mid_ocean_positions=mid_ocean, pivots=pivots,
                          macro_signal=signal, note=note)


# ---------------------------------------------------------------------------------------------------------------------
# Macro signal log
# ---------------------------------------------------------------------------------------------------------------------
class MacroSignalLog:
    """JSON log ``{"schema_version": 1, "signals": [...]}`` of fleet signals - atomic rewrite under a file lock."""

    def __init__(self, path: Path = MACRO_LOG_PATH) -> None:
        self.path = Path(path)

    def read(self) -> list[MacroSignal]:
        """Validated signals, oldest first (empty if the file does not exist).

        Raises:
            MacroLogError: corrupt JSON, unknown schema or an invalid record.
        """
        if not self.path.exists():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise MacroLogError(f"{self.path}: kein gültiges JSON ({exc}).") from None
        if not isinstance(payload, dict) or payload.get("schema_version") != MACRO_LOG_SCHEMA_VERSION:
            raise MacroLogError(f"{self.path}: unbekanntes Schema.")
        records = payload.get("signals")
        if not isinstance(records, list):
            raise MacroLogError(f"{self.path}: 'signals' ist keine Liste.")
        return sorted((MacroSignal.from_record(r) for r in records), key=lambda s: s.time)

    def latest(self, *, now: pd.Timestamp) -> MacroSignal | None:
        """Newest signal stamped ≤ ``now`` (the router decides whether it is still valid)."""
        eligible = [s for s in self.read() if s.time <= now]
        return eligible[-1] if eligible else None

    def append(self, signal: MacroSignal) -> None:
        """Append one signal (atomic rewrite).

        Raises:
            OSError: the log or its lock cannot be written.
            MacroLogError: the existing log is corrupt (never overwritten).
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_name(self.path.name + ".lock")
        with lock_path.open("a", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                existing = [s.to_record() for s in self.read()]
                payload = {"schema_version": MACRO_LOG_SCHEMA_VERSION, "signals": [*existing, signal.to_record()]}
                tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
                with tmp.open("w", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False, indent=1)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, self.path)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def read_record_window(now: pd.Timestamp, *, directory: Path = RECORD_DIR,
                       spec: TrajectorySpec = TRAJECTORY_SPEC) -> list[AisRecord]:
    """AIS records of the daily log files that can hold receipts in [now − record_window_h, now]."""
    start = (now - pd.Timedelta(hours=spec.record_window_h)).tz_convert("UTC").normalize()
    records: list[AisRecord] = []
    for day in pd.date_range(start, now.tz_convert("UTC").normalize(), freq="D"):
        path = directory / f"{day.strftime('%Y-%m-%d')}.jsonl"
        if path.exists():
            records.extend(read_record_file(path))
    return records


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scan", action="store_true", help="Trockenlauf über das AIS-Record-Log (letzte 72 h)")
    group.add_argument("--verify-spec", action="store_true", help="Exit 5, wenn der Freeze gebrochen ist")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.verify_spec:
        problems = verify_spec()
        for problem in problems:
            print(f"❌ {problem}")
        if not problems:
            print(f"✅ {TRAJECTORY_SPEC.version} intakt ({TRAJECTORY_SPEC.sha256()[:12]}…)")
        return EXIT_SPEC if problems else EXIT_OK
    now = utc_now()
    try:
        records = read_record_window(now)
    except AisLogError as exc:
        logger.error("❌ AIS-Log nicht lesbar: %s", exc)
        return EXIT_SPEC
    report = MacroPivotScanner().scan(records, now=now)
    print(report.summary())
    for pivot in report.pivots:
        print(f"  {pivot.describe()}")
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
