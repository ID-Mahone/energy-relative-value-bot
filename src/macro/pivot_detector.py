"""Module 6 - mid-voyage destination pivot & floating storage detector for laden LNG carriers (global macro layer).

Branch ``feature/macro-pivot-engine`` (DOCUMENTATION.md §4v, v2.2: §4x). **Alert / paper mode - specification frozen before any
contact with prices or returns** (``SPEC``, SHA-256 pinned in ``FROZEN_SPEC_SHA256`` and ``tests/test_macro_pivot.py``).
:class:`LngTrajectoryAnalyzer` consumes a causal AIS stream (``AisPosition`` / ``AisStatic`` of
:mod:`src.data.ais_ship_tracker`, in order of receipt) and keeps a bounded rolling memory per MMSI. After every accepted
position it evaluates both rules for that vessel at the decision time t (= receipt of the report unless an explicit,
later decision time is passed). Signals are made from the events in :mod:`src.signals.macro_engine`.

Destination pivot - Asia → NW Europe (:class:`PivotEvent`)
    * baseline = moving reports (SOG ≥ 5 kn, COG known) received in [t − 48 h, t − 12 h); window = those received in
      [t − 12 h, t]. Coverage: baseline ≥ 12 reports spanning ≥ 18 h, window ≥ 6 reports spanning ≥ 10 h, no gap
      > 6 h inside either or between them (a gap is unknown, never "course unchanged");
    * every report's COG is classified against two bearings from its own position: to the next point of an Asia route
      (Cape of Good Hope or Panama waypoint, :data:`~src.macro.trajectory_math.ROUTES`) and to NW Europe (Gate). ORIGIN
      if within 35° of the Asia bearing and ≥ 20° closer to it than to Europe; TARGET symmetrically; otherwise OTHER;
    * the Asia route is the one with the larger ORIGIN share in the baseline. **Pivot** iff ORIGIN share(baseline)
      ≥ 0.75, TARGET share(window) ≥ 0.75, the two bearings at the latest report differ by ≥ 60° (geometry separable),
      and the ETA mismatch against the declared AIS ETA along the Asia route grew by ≥ 6 h over the window at the
      baseline service speed (median baseline SOG) - hours lost against the voyage plan. A 4-hour storm detour fills at
      most 4 of the 12 window hours (TARGET share ≤ 0.33) and is rejected by construction, whatever its angle;
    * one event per vessel per 72 h.
Floating storage / slow steaming (:class:`SlowSteamingEvent`)
    * the current run of committed reports with SOG < 11 kn (a report without SOG is skipped, one ≥ 11 kn ends the
      run, a gap > 6 h between two SOG reports restarts it) lasts > 24 h; every position of the run still in memory is
      ≥ 200 nm from every port reference (:data:`~src.macro.trajectory_math.PORT_REFERENCES`) and inside the scope; the
      TTF calendar spread as of t (M+1 − M1, published ≤ t, ≤ 96 h old) is in contango (> 0 EUR/MWh). Unknown curve →
      no event (fail-closed);
    * one event per episode (re-armed only by a committed report ≥ 11 kn - never by a gap, never by a thinned report).
Vessel eligibility (both rules, fail-closed)
    * MMSI in the injected LNG fleet universe ``lng_fleet``: AIS ship type 80-89 is every tanker, and away from an LNG
      berth nothing in AIS separates an LNG carrier from an oil tanker;
    * a static report (type 5) received ≤ 48 h before t; no registered FSRU / regas unit; ship type 80-89 if broadcast;
      LOA class conventional / modern / Q-Flex / Q-Max (deep-sea classes of the frozen terminal registry);
    * **laden**: AIS draught ≥ class ballast prior + 0.5 × class draught range - a ballast leg moves no supply and
      floating storage needs cargo. Unknown draught → not eligible;
    * the latest position inside the Atlantic-basin scope (include / exclude boxes): the route geometry and the port
      reference list are defined there only.

Causality and memory
--------------------
A decision at t uses only reports received ≤ t (``received_at_utc`` is the availability time of the AIS layer). A
record received after an explicit decision time is refused; a position older than the vessel's latest stored one is
dropped (the history an earlier decision used is never rewritten); the calendar spread is read strictly as-of. Memory
is bounded three ways: time (reports older than 48 h are trimmed, vessels silent for 48 h evicted), density (one stored
position per vessel and 10-min bucket - the first, see below) and count (``deque`` maxlen per vessel, LRU eviction
beyond 5 000 vessels).

Time buckets and episode state (v2.2)
-------------------------------------
Positions are downsampled onto a fixed grid of ``memory_bucket_s`` = 600 s (:func:`bucket_index` = ⌊POSIX s / 600⌋).
Per vessel only the **first** position received in a bucket is committed; every later position of the same bucket is
thinned - counted, and nothing else: no memory slot, no run or re-arm state, no evaluation, no ``last_decision``.
Decisions are therefore taken once per bucket, at the receipt of its committed report, and every rule sees one report
per 10 min whatever the feed cadence: a 60-s live stream is processed exactly like the 10-min stream of its
bucket-opening reports (:func:`thin_positions`), and a 10-min backtest stream on the grid *is* that stream. The first
report keeps this causal - it is known when the bucket opens; a bucket mean or the last report is only known at its
close (stamping it earlier would be look-ahead, stamping it later adds 10 min latency).

The slow-steaming episode is a persistent per-vessel state machine driven by committed reports with SOG: a report
≥ 11 kn closes the run and re-arms the rule; the first report < 11 kn after it opens a run whose onset is stored and
never moved by the 48 h trim (``onset_truncated`` = its start was not observed: no fast report ≤ 6 h before it); a gap
> 6 h between two SOG reports restarts the onset but does **not** re-arm - an unknown stretch cannot open a second
episode. ``event_ref`` is keyed on that stable onset.

v1 → v2.2 (§4w finding 1): v1 overwrote a bucket's slot with its latest report and re-armed floating storage on every
report. With 60-s reports one report ≥ 11 kn re-armed the rule, the next report of the same bucket erased it from
memory, and the unbroken slow run was signalled again; once the run's start had left the 48 h horizon each
re-emission carried a new truncated onset → a new ``event_ref`` → a duplicate spread (54 h at 9 kn with one 11.6 kn
report per hour: 30 events / 6 spreads in v1, 1 / 1 in v2.2 - ``tests/test_macro_pivot.py``).

Deviations from the mission text (decided before any data contact, DOCUMENTATION.md §4v):
    1. memory horizon 48 h, not 24 h - the pivot rule needs a 48 h baseline, the slow-steaming rule > 24 h;
    2. added fail-closed gates: LNG fleet universe, laden draught, deep-sea class, Atlantic scope, data coverage;
    3. "distance to coast / hubs" is a port-proximity proxy (no coastline data set in the repo);
    4. Suez is not an Asia route (Red Sea avoidance; not separable from NW Europe by course in the mid-Atlantic);
    5. "ETA mismatch explodes" is measured as its growth over the 12 h window (robust to a stale declared ETA).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import logging
import math
from collections import OrderedDict, deque
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass
from typing import Any, ClassVar, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.data.ais_ship_tracker import AisLogError, AisPosition, AisRecord, AisStatic, record_from_dict
from src.data.lng_terminal_registry import (
    SHIP_TYPE_FILTER_TANKER,
    SHIP_TYPE_FILTERS,
    VESSEL_CLASSES,
    VesselClass,
    is_lng_candidate_ship_type,
    lng_m3_to_gwh,
    registry_sha256,
    stationary_unit,
    vessel_class_for,
)
from src.macro.trajectory_math import (
    HUBS_BY_ID,
    PORT_REFERENCES,
    ROUTE_ASIA_VIA_CAPE,
    ROUTE_ASIA_VIA_PANAMA,
    ROUTE_NWE_DIRECT,
    ROUTES_BY_ID,
    FloatArray,
    angular_difference_deg,
    angular_difference_deg_array,
    calculate_eta_mismatch,
    circular_mean_deg,
    hub_registry_sha256,
    initial_bearing_deg_array,
    nearest_port_nm_array,
)

logger = logging.getLogger(__name__)

Box = tuple[float, float, float, float]          # (south, west, north, east) in degrees

COURSE_OTHER: Final[int] = 0
COURSE_ORIGIN: Final[int] = 1
COURSE_TARGET: Final[int] = 2
REGION_EAST_ASIA: Final[str] = "EAST_ASIA"
REGION_NW_EUROPE: Final[str] = "NW_EUROPE"
EVENT_PIVOT: Final[str] = "destination_pivot"
EVENT_FLOATING: Final[str] = "floating_storage"
BUCKET_SAMPLING_FIRST: Final[str] = "first_report_per_bucket"


class MacroInputError(ValueError):
    """Malformed detector input (naive or unparsable time, non-finite quote, empty fleet universe, wrong record type)."""


class MacroSpecError(RuntimeError):
    """The specification or one of its frozen dependencies (hub registry, LNG terminal registry) changed."""


# ---------------------------------------------------------------------------------------------------------------------
# Frozen specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MacroPivotSpec:
    """Every threshold, window and geometry constant of the detector - hashed and pinned before any return contact."""

    version: str = "macro-pivot-v2.2-2026-10-03"
    mode: str = "alert_paper_only"
    # rolling memory
    memory_horizon_s: float = 172_800.0
    memory_bucket_s: float = 600.0
    memory_bucket_sampling: str = BUCKET_SAMPLING_FIRST
    memory_max_points_per_vessel: int = 320
    memory_max_vessels: int = 5_000
    static_max_age_s: float = 172_800.0
    max_report_gap_s: float = 21_600.0
    # Atlantic-basin scope (south, west, north, east)
    scope_include: tuple[Box, ...] = ((-60.0, -98.0, 72.0, 15.0),)
    scope_exclude: tuple[Box, ...] = (
        (30.0, -5.5, 46.5, 36.5),          # Mediterranean east of Gibraltar
        (7.0, -98.0, 16.0, -84.0),         # Pacific coast of Central America
        (5.0, -84.0, 9.0, -77.5),          # Pacific coast of Costa Rica / Panama
        (-60.0, -98.0, 7.0, -77.0),        # Pacific off Colombia / Ecuador / Peru
        (-56.0, -77.0, -17.0, -70.5),      # Pacific off Chile
    )
    # course classification
    min_moving_sog_kn: float = 5.0
    heading_tolerance_deg: float = 35.0
    heading_margin_deg: float = 20.0
    min_bearing_separation_deg: float = 60.0
    origin_routes: tuple[str, ...] = (ROUTE_ASIA_VIA_CAPE, ROUTE_ASIA_VIA_PANAMA)
    target_route: str = ROUTE_NWE_DIRECT
    # destination pivot
    pivot_window_s: float = 43_200.0
    baseline_min_points: int = 12
    baseline_min_span_s: float = 64_800.0
    baseline_min_share: float = 0.75
    window_min_points: int = 6
    window_min_span_s: float = 36_000.0
    window_min_share: float = 0.75
    eta_growth_min_h: float = 6.0
    pivot_cooldown_s: float = 259_200.0
    # floating storage / slow steaming
    slow_sog_threshold_kn: float = 11.0
    slow_min_duration_s: float = 86_400.0
    offshore_min_distance_nm: float = 200.0
    contango_min_eur_mwh: float = 0.0
    curve_max_age_s: float = 345_600.0
    curve_memory: int = 64
    # vessel eligibility
    ship_type_filter: str = SHIP_TYPE_FILTER_TANKER
    require_laden: bool = True
    ballast_draught_prior_m: tuple[tuple[str, float], ...] = (
        ("conventional", 9.55), ("modern", 9.3), ("q_flex", 9.6), ("q_max", 9.6))
    laden_fraction_of_range: float = 0.5
    # frozen dependencies
    hub_registry_sha256: str = "fe57cbe24d972306f2eaa135d615252188e6c7ca75661e5d58d96a77b386998b"
    lng_registry_sha256: str = "b58817c7a85bf5dc0d28239c7ff1775e751830a331ad5d3d654eeaadc416e98a"

    def __post_init__(self) -> None:
        positive = (self.memory_horizon_s, self.memory_bucket_s, self.static_max_age_s, self.max_report_gap_s,
                    self.pivot_window_s, self.baseline_min_span_s, self.window_min_span_s, self.eta_growth_min_h,
                    self.pivot_cooldown_s, self.slow_sog_threshold_kn, self.slow_min_duration_s,
                    self.offshore_min_distance_nm, self.curve_max_age_s, self.min_moving_sog_kn)
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError("Zeit-, Geschwindigkeits- und Distanzkonstanten müssen endlich und > 0 sein.")
        if self.memory_max_points_per_vessel < self.memory_horizon_s / self.memory_bucket_s + 1:
            raise ValueError("memory_max_points_per_vessel muss den Horizont in Buckets abdecken.")
        if self.memory_bucket_sampling != BUCKET_SAMPLING_FIRST:
            raise ValueError(f"memory_bucket_sampling {self.memory_bucket_sampling!r}: nur {BUCKET_SAMPLING_FIRST!r} "
                             "ist kausal und kadenzunabhängig.")
        if self.memory_max_vessels < 1 or self.curve_memory < 1:
            raise ValueError("memory_max_vessels und curve_memory müssen ≥ 1 sein.")
        if not self.pivot_window_s + self.baseline_min_span_s <= self.memory_horizon_s:
            raise ValueError("Fenster + Basis-Mindestspanne müssen in den Gedächtnis-Horizont passen.")
        if not self.window_min_span_s <= self.pivot_window_s:
            raise ValueError("window_min_span_s darf das Pivot-Fenster nicht übersteigen.")
        if not self.slow_min_duration_s < self.memory_horizon_s:
            raise ValueError("slow_min_duration_s muss kleiner als der Gedächtnis-Horizont sein.")
        if not (0 < self.heading_tolerance_deg < 90 and 0 < self.heading_margin_deg < 180
                and 0 < self.min_bearing_separation_deg <= 180):
            raise ValueError("Kurs-Toleranz in (0, 90), Marge in (0, 180), Trennung in (0, 180] verlangt.")
        if not (0.5 < self.baseline_min_share <= 1.0 and 0.5 < self.window_min_share <= 1.0):
            raise ValueError("Anteils-Schwellen müssen in (0.5, 1] liegen (Mehrheit).")
        if self.baseline_min_points < 2 or self.window_min_points < 2:
            raise ValueError("Mindestens 2 Meldungen je Fenster.")
        if not self.origin_routes or any(r not in ROUTES_BY_ID for r in (*self.origin_routes, self.target_route)):
            raise ValueError("Unbekannte Route.")
        if any(ROUTES_BY_ID[r].destination != REGION_EAST_ASIA for r in self.origin_routes):
            raise ValueError("origin_routes müssen nach EAST_ASIA führen.")
        if ROUTES_BY_ID[self.target_route].destination != REGION_NW_EUROPE:
            raise ValueError("target_route muss nach NW_EUROPE führen.")
        if self.ship_type_filter not in SHIP_TYPE_FILTERS:
            raise ValueError(f"Unbekannter Schiffstyp-Filter {self.ship_type_filter!r}.")
        names = {c.name for c in VESSEL_CLASSES}
        prior_names = [name for name, _ in self.ballast_draught_prior_m]
        if not prior_names or len(set(prior_names)) != len(prior_names) or not set(prior_names) <= names:
            raise ValueError("ballast_draught_prior_m: unbekannte oder doppelte Klasse.")
        if not all(math.isfinite(d) and 0 < d < 25 for _, d in self.ballast_draught_prior_m):
            raise ValueError("ballast_draught_prior_m: Tiefgang in (0, 25) m verlangt.")
        if not 0.0 < self.laden_fraction_of_range < 1.0:
            raise ValueError("laden_fraction_of_range muss in (0, 1) liegen.")
        if not math.isfinite(self.contango_min_eur_mwh):
            raise ValueError("contango_min_eur_mwh muss endlich sein.")
        for south, west, north, east in (*self.scope_include, *self.scope_exclude):
            if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
                raise ValueError(f"Ungültige Scope-Box {(south, west, north, east)}.")
        if not self.scope_include:
            raise ValueError("scope_include darf nicht leer sein.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def check_dependencies(self) -> None:
        """Fail closed if the hub / route / port registry or the LNG terminal registry (vessel classes) moved.

        Raises:
            MacroSpecError: a dependency hash differs from the one this specification was frozen with.
        """
        hubs = hub_registry_sha256()
        if hubs != self.hub_registry_sha256:
            raise MacroSpecError(f"Hub-Register {hubs[:12]}… ≠ eingefroren {self.hub_registry_sha256[:12]}… - "
                                 "neue Detektor-Version nötig.")
        lng = registry_sha256()
        if lng != self.lng_registry_sha256:
            raise MacroSpecError(f"LNG-Terminalregister {lng[:12]}… ≠ eingefroren {self.lng_registry_sha256[:12]}… - "
                                 "neue Detektor-Version nötig.")

    def in_scope(self, lat: float, lon: float) -> bool:
        """Inside an include box and outside every exclude box (Atlantic basin approximation)."""
        def inside(box: Box) -> bool:
            south, west, north, east = box
            return south <= lat <= north and west <= lon <= east
        return any(inside(b) for b in self.scope_include) and not any(inside(b) for b in self.scope_exclude)

    def laden_threshold_m(self, vessel_class: VesselClass) -> float | None:
        """Minimum AIS draught of a laden carrier of the class; None = not a deep-sea class (not eligible)."""
        ballast = dict(self.ballast_draught_prior_m).get(vessel_class.name)
        if ballast is None:
            return None
        return ballast + self.laden_fraction_of_range * vessel_class.draught_range_m


SPEC: Final[MacroPivotSpec] = MacroPivotSpec()
FROZEN_SPEC_SHA256: Final[str] = "0b2446b45e60f68e192235eacb8c7ba590a12aca76f0cbde355cd07bd1f3e54c"


def verify_spec(spec: MacroPivotSpec = SPEC) -> list[str]:
    """Problems with the freeze (empty list = intact)."""
    problems: list[str] = []
    if spec.sha256() != FROZEN_SPEC_SHA256:
        problems.append(f"Detektor-Spezifikation {spec.sha256()[:12]}… ≠ eingefroren {FROZEN_SPEC_SHA256[:12]}….")
    try:
        spec.check_dependencies()
    except MacroSpecError as exc:
        problems.append(str(exc))
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Inputs and events
# ---------------------------------------------------------------------------------------------------------------------
def _utc(value: object, what: str) -> pd.Timestamp:
    """Timezone-aware timestamp → UTC.

    Raises:
        MacroInputError: missing, unparsable, NaT or naive.
    """
    if value is None:
        raise MacroInputError(f"{what}: fehlt.")
    try:
        ts = pd.Timestamp(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise MacroInputError(f"{what}: {value!r} nicht lesbar ({exc}).") from None
    if pd.isna(ts):
        raise MacroInputError(f"{what}: leer (NaT).")
    if ts.tzinfo is None:
        raise MacroInputError(f"{what}: {value!r} ohne Zeitzone - UTC-Zeitstempel erwartet.")
    return ts.tz_convert("UTC")


def _from_epoch(seconds: float) -> pd.Timestamp:
    return pd.Timestamp(seconds, unit="s", tz="UTC")


def _stamp(ts: pd.Timestamp) -> str:
    return str(ts.tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ"))


@dataclass(frozen=True, slots=True)
class CalendarSpreadQuote:
    """TTF front month (M1, "prompt") and next month (M+1) as published at ``as_of_utc`` (its availability time).

    ``spread_eur_mwh`` = M+1 − M1; > 0 = contango.
    """

    as_of_utc: pd.Timestamp
    prompt_eur_mwh: float
    next_month_eur_mwh: float
    source: str = "manual"

    def __post_init__(self) -> None:
        object.__setattr__(self, "as_of_utc", _utc(self.as_of_utc, "CalendarSpreadQuote.as_of_utc"))
        for name in ("prompt_eur_mwh", "next_month_eur_mwh"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise MacroInputError(f"CalendarSpreadQuote.{name} {value!r}: endlicher Preis > 0 verlangt.")

    @property
    def spread_eur_mwh(self) -> float:
        return float(self.next_month_eur_mwh - self.prompt_eur_mwh)


@dataclass(frozen=True, slots=True)
class VesselProfile:
    """Eligibility facts of a carrier at decision time (class prior, laden test, cargo energy - not an order size)."""

    vessel_class: str
    loa_m: float
    draught_m: float | None
    laden_threshold_m: float
    cargo_m3: float
    cargo_mwh: float
    imo: int | None
    ship_name: str | None
    declared_destination: str | None
    declared_eta_utc: pd.Timestamp | None


@dataclass(frozen=True, slots=True)
class PivotEvent:
    """Mid-voyage destination pivot of a laden carrier from an Asia route to NW Europe."""

    kind: ClassVar[str] = EVENT_PIVOT
    mmsi: int
    detected_at_utc: pd.Timestamp
    vessel: VesselProfile
    origin_route: str
    latitude: float
    longitude: float
    baseline_origin_share: float
    window_target_share: float
    baseline_cog_deg: float
    window_cog_deg: float
    course_change_deg: float
    bearing_separation_deg: float
    service_speed_kn: float
    eta_mismatch_start_h: float
    eta_mismatch_h: float
    baseline_reports: int
    window_reports: int
    origin_region: str = REGION_EAST_ASIA
    target_region: str = REGION_NW_EUROPE

    @property
    def eta_growth_h(self) -> float:
        """Hours lost against the declared voyage plan over the window."""
        return self.eta_mismatch_h - self.eta_mismatch_start_h

    @property
    def event_ref(self) -> str:
        return f"pivot:{self.mmsi}@{_stamp(self.detected_at_utc)}"

    def describe(self) -> str:
        name = self.vessel.ship_name or str(self.mmsi)
        return (f"{name} (MMSI {self.mmsi}, {self.vessel.vessel_class}, Tiefgang {self.vessel.draught_m} m ≥ "
                f"{self.vessel.laden_threshold_m:.2f} m beladen) bei {self.latitude:.2f}°/{self.longitude:.2f}°: "
                f"Basis {self.baseline_origin_share:.0%} Kurs {self.origin_route} (Ø COG {self.baseline_cog_deg:.0f}°, "
                f"{self.baseline_reports} Meldungen) → Fenster 12 h {self.window_target_share:.0%} Kurs NW-Europa "
                f"(Ø COG {self.window_cog_deg:.0f}°, Δ {self.course_change_deg:.0f}°); ETA-Mismatch vs. deklariertes "
                f"ETA {self.eta_mismatch_start_h:+.1f} h → {self.eta_mismatch_h:+.1f} h (Δ {self.eta_growth_h:+.1f} h "
                f"bei {self.service_speed_kn:.1f} kn), Ziel laut AIS {self.vessel.declared_destination or 'unbekannt'}")


@dataclass(frozen=True, slots=True)
class SlowSteamingEvent:
    """Laden carrier steaming below the threshold far offshore while the TTF curve is in contango."""

    kind: ClassVar[str] = EVENT_FLOATING
    mmsi: int
    detected_at_utc: pd.Timestamp
    vessel: VesselProfile
    onset_utc: pd.Timestamp
    onset_truncated: bool
    latitude: float
    longitude: float
    duration_h: float
    mean_sog_kn: float
    max_sog_kn: float
    reports: int
    min_port_distance_nm: float
    nearest_port: str
    curve: CalendarSpreadQuote

    @property
    def event_ref(self) -> str:
        return f"floating:{self.mmsi}@{_stamp(self.onset_utc)}"

    def describe(self) -> str:
        name = self.vessel.ship_name or str(self.mmsi)
        onset = ("≤ " if self.onset_truncated else "") + _stamp(self.onset_utc)
        return (f"{name} (MMSI {self.mmsi}, {self.vessel.vessel_class}, Tiefgang {self.vessel.draught_m} m beladen) bei "
                f"{self.latitude:.2f}°/{self.longitude:.2f}°: SOG < 11 kn seit {onset} ({self.duration_h:.1f} h, "
                f"Ø {self.mean_sog_kn:.1f} kn, max {self.max_sog_kn:.1f} kn, {self.reports} Meldungen), "
                f"≥ {self.min_port_distance_nm:.0f} nm von jedem Hafen (nächster {self.nearest_port}); TTF M+1 − M1 = "
                f"{self.curve.spread_eur_mwh:+.2f} EUR/MWh (Contango, Stand {_stamp(self.curve.as_of_utc)}, "
                f"{self.curve.source})")


MacroEvent = PivotEvent | SlowSteamingEvent


@dataclass(slots=True)
class AnalyzerStats:
    """Counters of the 24/7 loop (monitoring)."""

    accepted: int = 0                # positions with coordinates, in order (thinned ones included)
    thinned: int = 0                 # … of which not committed: their bucket was already opened (v2.2)
    statics: int = 0
    out_of_order: int = 0
    future: int = 0
    rejected: int = 0
    no_position: int = 0
    not_in_fleet: int = 0
    evicted_stale: int = 0
    evicted_capacity: int = 0
    pivots: int = 0
    floating: int = 0
    slow_run_restarts: int = 0       # slow runs restarted by a gap > max_report_gap_s between SOG reports (v2.2)


# ---------------------------------------------------------------------------------------------------------------------
# Course classification (vectorised)
# ---------------------------------------------------------------------------------------------------------------------
def classify_courses(cog: npt.ArrayLike, bearing_origin: npt.ArrayLike, bearing_target: npt.ArrayLike, *,
                     tolerance_deg: float = SPEC.heading_tolerance_deg,
                     margin_deg: float = SPEC.heading_margin_deg) -> npt.NDArray[np.int8]:
    """COURSE_ORIGIN / COURSE_TARGET / COURSE_OTHER per report: a course belongs to a direction if it lies within
    ``tolerance_deg`` of that bearing and at least ``margin_deg`` closer to it than to the other one.

    Raises:
        TrajectoryMathError: non-finite input.
    """
    to_origin = angular_difference_deg_array(cog, bearing_origin)
    to_target = angular_difference_deg_array(cog, bearing_target)
    out: npt.NDArray[np.int8] = np.full(np.broadcast(to_origin, to_target).shape, COURSE_OTHER, dtype=np.int8)
    out[(to_origin <= tolerance_deg) & (to_origin + margin_deg <= to_target)] = COURSE_ORIGIN
    out[(to_target <= tolerance_deg) & (to_target + margin_deg <= to_origin)] = COURSE_TARGET
    return out


def _coverage_problem(times: FloatArray, *, label: str, min_points: int, min_span_s: float,
                      max_gap_s: float) -> str | None:
    if times.size < min_points:
        return f"{label}: {times.size} Meldungen < {min_points}"
    span = float(times[-1] - times[0])
    if span < min_span_s:
        return f"{label}: Spanne {span / 3600:.1f} h < {min_span_s / 3600:.0f} h"
    largest = float(np.max(np.diff(times)))
    if largest > max_gap_s:
        return f"{label}: Meldelücke {largest / 3600:.1f} h > {max_gap_s / 3600:.0f} h"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Time buckets (v2.2)
# ---------------------------------------------------------------------------------------------------------------------
def bucket_index(seconds: float, bucket_s: float) -> int:
    """Index of the memory bucket of a POSIX time: ⌊seconds / bucket_s⌋ (the fixed grid of the rolling memory)."""
    return math.floor(seconds / bucket_s)


def thin_positions(records: Iterable[AisRecord], *, bucket_s: float = SPEC.memory_bucket_s) -> list[AisRecord]:
    """The stream the analyzer commits: per MMSI only the first position received in each time bucket.

    Statics and positions without coordinates pass unchanged (the analyzer ignores the latter before bucketing); a
    position received before the vessel's latest kept one is dropped, as the analyzer drops it. ``records`` must be in
    replay order (receipt, as ``ingest_many`` / ``macro_engine.simulate`` sort it). The analyzer decides identically
    on the input and on the result - the 10-min backtest view of a 60-s live stream - except after an LRU capacity
    eviction (> ``memory_max_vessels`` vessels) inside a bucket the evicted vessel had already opened.

    Raises:
        MacroInputError: a record that is not an AIS record, or ``bucket_s`` not finite and > 0.
    """
    if not (math.isfinite(bucket_s) and bucket_s > 0):
        raise MacroInputError(f"bucket_s {bucket_s} muss endlich und > 0 sein.")
    latest: dict[int, float] = {}
    kept: list[AisRecord] = []
    for record in records:
        if isinstance(record, AisStatic):
            kept.append(record)
            continue
        if not isinstance(record, AisPosition):
            raise MacroInputError(f"AIS-Record erwartet, nicht {type(record).__name__}.")
        if not record.has_position or record.latitude is None or record.longitude is None:
            kept.append(record)
            continue
        t = record.received_at_utc.timestamp()
        previous = latest.get(record.mmsi)
        if previous is not None and (t < previous or bucket_index(t, bucket_s) == bucket_index(previous, bucket_s)):
            continue
        latest[record.mmsi] = t
        kept.append(record)
    return kept


# ---------------------------------------------------------------------------------------------------------------------
# Rolling memory
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Fix:
    t: float                 # receipt, POSIX seconds (availability time)
    lat: float
    lon: float
    sog: float | None
    cog: float | None


@dataclass(slots=True)
class _Track:
    mmsi: int
    fixes: deque[_Fix]
    last_seen: float
    static: AisStatic | None = None
    last_pivot_t: float | None = None
    # slow-steaming episode (v2.2) - advanced by committed reports with SOG only, never by the 48 h trim
    last_sog_t: float | None = None          # receipt of the latest committed report with SOG
    slow_onset_t: float | None = None        # onset of the current slow run; None = no run
    slow_onset_observed: bool = False        # the run opened ≤ max_report_gap_s after a committed fast report
    floating_signalled: bool = False         # the episode was signalled; re-armed only by a committed fast report


@dataclass(frozen=True, slots=True)
class _TrackArrays:
    t: FloatArray
    lat: FloatArray
    lon: FloatArray
    sog: FloatArray          # NaN = not available
    cog: FloatArray          # NaN = not available

    @classmethod
    def of(cls, fixes: deque[_Fix]) -> _TrackArrays:
        n = len(fixes)
        return cls(t=np.fromiter((f.t for f in fixes), dtype=np.float64, count=n),
                   lat=np.fromiter((f.lat for f in fixes), dtype=np.float64, count=n),
                   lon=np.fromiter((f.lon for f in fixes), dtype=np.float64, count=n),
                   sog=np.fromiter((math.nan if f.sog is None else f.sog for f in fixes), dtype=np.float64, count=n),
                   cog=np.fromiter((math.nan if f.cog is None else f.cog for f in fixes), dtype=np.float64, count=n))


class LngTrajectoryAnalyzer:
    """Stateful, single-threaded detector over a causal AIS stream (module docstring for the rules).

    Args:
        lng_fleet: MMSIs of the LNG carriers to track (the fleet universe - e.g. every vessel seen discharging at a
            registered LNG berth, or a vessel-database export). Every other MMSI is ignored (fail-closed).
        spec: frozen specification (default ``SPEC``).

    Raises:
        MacroInputError: empty fleet universe.
        MacroSpecError: a frozen dependency moved.
    """

    def __init__(self, *, lng_fleet: AbstractSet[int], spec: MacroPivotSpec = SPEC) -> None:
        spec.check_dependencies()
        if not lng_fleet:
            raise MacroInputError("lng_fleet ist leer - ohne Flotten-Universum kein LNG-Carrier erkennbar.")
        self.spec = spec
        self._fleet: frozenset[int] = frozenset(int(m) for m in lng_fleet)
        self._tracks: OrderedDict[int, _Track] = OrderedDict()
        self._curve: list[CalendarSpreadQuote] = []
        self._clock: float = -math.inf
        self._origin_routes = tuple(ROUTES_BY_ID[r] for r in spec.origin_routes)
        self._target_route = ROUTES_BY_ID[spec.target_route]
        self.stats = AnalyzerStats()
        self.last_decision: str = ""

    # -- state -----------------------------------------------------------------------------------------------------
    @property
    def tracked_vessels(self) -> int:
        return len(self._tracks)

    def track_length(self, mmsi: int) -> int:
        track = self._tracks.get(mmsi)
        return 0 if track is None else len(track.fixes)

    def memory_points(self) -> int:
        """Stored positions over all vessels."""
        return sum(len(t.fixes) for t in self._tracks.values())

    def oldest_point_utc(self, mmsi: int) -> pd.Timestamp | None:
        track = self._tracks.get(mmsi)
        return _from_epoch(track.fixes[0].t) if track is not None and track.fixes else None

    def _skip(self, mmsi: int | None, reason: str) -> None:
        self.last_decision = f"skip {mmsi if mmsi is not None else '-'}: {reason}"
        logger.debug("Kein Makro-Event - %s", self.last_decision)

    # -- calendar spread (strict as-of) ------------------------------------------------------------------------------
    def update_curve(self, quote: CalendarSpreadQuote) -> None:
        """Register a published TTF M1 / M+1 quote (kept sorted by publication time, newest ``curve_memory``)."""
        if not isinstance(quote, CalendarSpreadQuote):
            raise MacroInputError(f"update_curve erwartet CalendarSpreadQuote, nicht {type(quote).__name__}.")
        keys = [q.as_of_utc for q in self._curve]
        self._curve.insert(bisect.bisect_right(keys, quote.as_of_utc), quote)
        del self._curve[:-self.spec.curve_memory]

    def curve_asof(self, at: pd.Timestamp) -> CalendarSpreadQuote | None:
        """Newest quote published ≤ ``at`` and at most ``curve_max_age_s`` old; None = unknown (fail-closed)."""
        moment = _utc(at, "at")
        keys = [q.as_of_utc for q in self._curve]
        index = bisect.bisect_right(keys, moment) - 1
        if index < 0:
            return None
        quote = self._curve[index]
        if (moment - quote.as_of_utc).total_seconds() > self.spec.curve_max_age_s:
            return None
        return quote

    # -- ingestion ---------------------------------------------------------------------------------------------------
    def ingest(self, record: AisRecord, *, now: pd.Timestamp | None = None) -> list[MacroEvent]:
        """Feed one AIS record; returns the events it completes for its vessel.

        Args:
            record: ``AisPosition`` or ``AisStatic``.
            now: decision time (default: the record's receipt). A record received after ``now`` is refused (counted
                as ``future``) - strict causality. A position in a bucket its vessel already opened is thinned and
                returns ``[]`` without touching memory, state or ``last_decision`` (module docstring, v2.2).

        Raises:
            MacroInputError: not an AIS record, or ``now`` naive / unparsable.
        """
        if not isinstance(record, (AisPosition, AisStatic)):
            raise MacroInputError(f"AIS-Record erwartet, nicht {type(record).__name__}.")
        decision = record.received_at_utc if now is None else _utc(now, "now")
        if record.received_at_utc > decision:
            self.stats.future += 1
            self._skip(record.mmsi, "Record nach der Entscheidungszeit empfangen (Look-ahead verweigert)")
            return []
        d = decision.timestamp()
        self._advance(d)
        if record.mmsi not in self._fleet:
            self.stats.not_in_fleet += 1
            return []
        if isinstance(record, AisStatic):
            track = self._touch(record.mmsi, d)
            if track.static is None or record.received_at_utc >= track.static.received_at_utc:
                track.static = record
            self.stats.statics += 1
            return []
        return self._ingest_position(record, decision, d)

    def ingest_many(self, records: Iterable[AisRecord | Mapping[str, Any]], *,
                    until: pd.Timestamp) -> list[MacroEvent]:
        """Replay: parse (``AisRecord.to_record()`` dicts or records), drop records received after ``until``, sort by
        receipt (static before position at equal stamps) and ingest each at its own receipt time.

        Raises:
            MacroInputError: ``until`` naive / unparsable.
        """
        limit = _utc(until, "until")
        parsed: list[AisRecord] = []
        for raw in records:
            if isinstance(raw, (AisPosition, AisStatic)):
                record: AisRecord = raw
            elif isinstance(raw, Mapping):
                try:
                    record = record_from_dict(raw)
                except AisLogError as exc:
                    self.stats.rejected += 1
                    logger.error("❌ AIS-Record verworfen: %s", exc)
                    continue
            else:
                self.stats.rejected += 1
                logger.error("❌ AIS-Record verworfen: %s ist kein dict.", type(raw).__name__)
                continue
            if record.received_at_utc > limit:
                self.stats.future += 1
                continue
            parsed.append(record)
        parsed.sort(key=lambda r: (r.received_at_utc, 0 if isinstance(r, AisStatic) else 1))
        events: list[MacroEvent] = []
        for record in parsed:
            events.extend(self.ingest(record))
        return events

    def evict_stale(self, now: pd.Timestamp) -> int:
        """Drop every vessel silent for longer than the memory horizon as of ``now``; returns the number dropped."""
        before = self.stats.evicted_stale
        self._advance(_utc(now, "now").timestamp())
        return self.stats.evicted_stale - before

    def _advance(self, d: float) -> None:
        self._clock = max(self._clock, d)
        horizon = self._clock - self.spec.memory_horizon_s
        while self._tracks:
            mmsi, oldest = next(iter(self._tracks.items()))
            if oldest.last_seen >= horizon:
                break
            del self._tracks[mmsi]
            self.stats.evicted_stale += 1

    def _touch(self, mmsi: int, d: float) -> _Track:
        track = self._tracks.get(mmsi)
        if track is None:
            track = _Track(mmsi=mmsi, fixes=deque(maxlen=self.spec.memory_max_points_per_vessel), last_seen=d)
            self._tracks[mmsi] = track
        track.last_seen = max(track.last_seen, d)
        self._tracks.move_to_end(mmsi)
        while len(self._tracks) > self.spec.memory_max_vessels:
            self._tracks.popitem(last=False)
            self.stats.evicted_capacity += 1
        return track

    def _ingest_position(self, record: AisPosition, decision: pd.Timestamp, d: float) -> list[MacroEvent]:
        if not record.has_position or record.latitude is None or record.longitude is None:
            self.stats.no_position += 1
            return []
        t = record.received_at_utc.timestamp()
        known = self._tracks.get(record.mmsi)
        if known is not None and known.fixes:
            latest = known.fixes[-1].t
            if t < latest:
                self.stats.out_of_order += 1
                self._skip(record.mmsi, "Position älter als die letzte gespeicherte (Historie wird nicht umgeschrieben)")
                return []
            if bucket_index(t, self.spec.memory_bucket_s) == bucket_index(latest, self.spec.memory_bucket_s):
                self.stats.accepted += 1
                self.stats.thinned += 1          # bucket already committed: no memory, no state, no decision (v2.2)
                return []
        track = self._touch(record.mmsi, d)
        fix = _Fix(t, record.latitude, record.longitude, record.speed_over_ground, record.course_over_ground)
        track.fixes.append(fix)
        self.stats.accepted += 1
        horizon = d - self.spec.memory_horizon_s
        while track.fixes and track.fixes[0].t < horizon:
            track.fixes.popleft()
        self._update_run(track, fix)
        if not track.fixes:
            return []
        return self._evaluate(track, decision, d)

    def _update_run(self, track: _Track, fix: _Fix) -> None:
        """Slow-steaming episode state (module docstring) - advanced by committed reports with SOG only."""
        if fix.sog is None:
            return
        spec = self.spec
        gap = math.inf if track.last_sog_t is None else fix.t - track.last_sog_t
        if fix.sog >= spec.slow_sog_threshold_kn:
            track.slow_onset_t = None
            track.slow_onset_observed = False
            track.floating_signalled = False                    # the run ended on a stored report → re-armed
        elif track.slow_onset_t is None:
            track.slow_onset_t = fix.t                          # a run opens
            track.slow_onset_observed = gap <= spec.max_report_gap_s
        elif gap > spec.max_report_gap_s:
            track.slow_onset_t = fix.t                          # unknown stretch → restart the onset, never re-arm
            track.slow_onset_observed = False
            self.stats.slow_run_restarts += 1
        track.last_sog_t = fix.t

    # -- evaluation --------------------------------------------------------------------------------------------------
    def _profile(self, track: _Track, d: float) -> VesselProfile | str:
        static = track.static
        if static is None:
            return "keine Stammdaten (AIS Typ 5)"
        age_s = d - static.received_at_utc.timestamp()
        if age_s > self.spec.static_max_age_s:
            return f"Stammdaten {age_s / 3600:.0f} h alt > {self.spec.static_max_age_s / 3600:.0f} h"
        if stationary_unit(mmsi=track.mmsi, imo=static.imo, name=static.ship_name) is not None:
            return "registrierte FSRU / Regas-Einheit"
        if static.ship_type is not None and not is_lng_candidate_ship_type(static.ship_type,
                                                                           self.spec.ship_type_filter):
            return f"Schiffstyp {static.ship_type} kein Tanker"
        loa = static.loa_m
        cls = vessel_class_for(loa)
        threshold = None if cls is None else self.spec.laden_threshold_m(cls)
        if cls is None or threshold is None or loa is None:
            return f"LOA {loa} m: keine Hochsee-LNG-Klasse"
        draught = static.current_draft
        if self.spec.require_laden:
            if draught is None:
                return "Tiefgang unbekannt - Beladung nicht belegt (fail-closed)"
            if draught < threshold:
                return f"Ballastfahrt (Tiefgang {draught:.1f} m < {threshold:.2f} m)"
        cargo_m3 = cls.nominal_capacity_m3
        return VesselProfile(vessel_class=cls.name, loa_m=loa, draught_m=draught, laden_threshold_m=threshold,
                             cargo_m3=cargo_m3, cargo_mwh=lng_m3_to_gwh(cargo_m3) * 1_000.0, imo=static.imo,
                             ship_name=static.ship_name, declared_destination=static.destination_port,
                             declared_eta_utc=static.eta_utc)

    def _evaluate(self, track: _Track, decision: pd.Timestamp, d: float) -> list[MacroEvent]:
        profile = self._profile(track, d)
        if isinstance(profile, str):
            self._skip(track.mmsi, profile)
            return []
        latest = track.fixes[-1]
        if not self.spec.in_scope(latest.lat, latest.lon):
            self._skip(track.mmsi, f"Position {latest.lat:.2f}°/{latest.lon:.2f}° außerhalb des Atlantik-Scopes")
            return []
        arrays = _TrackArrays.of(track.fixes)
        events: list[MacroEvent] = []
        reasons: list[str] = []
        pivot = self._detect_pivot(track, profile, arrays, decision, d)
        floating = self._detect_floating(track, profile, arrays, decision, d)
        for outcome in (pivot, floating):
            if isinstance(outcome, str):
                reasons.append(outcome)
            else:
                events.append(outcome)
        if reasons and not events:
            self._skip(track.mmsi, " | ".join(reasons))
        return events

    def _detect_pivot(self, track: _Track, profile: VesselProfile, a: _TrackArrays, decision: pd.Timestamp,
                      d: float) -> PivotEvent | str:
        spec = self.spec
        if track.last_pivot_t is not None and d - track.last_pivot_t < spec.pivot_cooldown_s:
            return f"Pivot: Cooldown bis {_stamp(_from_epoch(track.last_pivot_t + spec.pivot_cooldown_s))}"
        moving = np.isfinite(a.sog) & np.isfinite(a.cog) & (np.nan_to_num(a.sog) >= spec.min_moving_sog_kn)
        t, lat, lon = a.t[moving], a.lat[moving], a.lon[moving]
        sog, cog = a.sog[moving], a.cog[moving]
        split = d - spec.pivot_window_s
        base, win = t < split, t >= split
        problem = (_coverage_problem(t[base], label="Pivot-Basis", min_points=spec.baseline_min_points,
                                     min_span_s=spec.baseline_min_span_s, max_gap_s=spec.max_report_gap_s)
                   or _coverage_problem(t[win], label="Pivot-Fenster", min_points=spec.window_min_points,
                                        min_span_s=spec.window_min_span_s, max_gap_s=spec.max_report_gap_s))
        if problem is not None:
            return problem
        i0, i1 = int(np.flatnonzero(base)[-1]), int(np.flatnonzero(win)[-1])
        if float(t[int(np.flatnonzero(win)[0])] - t[i0]) > spec.max_report_gap_s:
            return "Pivot: Meldelücke zwischen Basis und Fenster"
        target_lat, target_lon = self._target_route.next_point
        bearing_target = initial_bearing_deg_array(lat, lon, target_lat, target_lon)
        best: tuple[float, int, FloatArray, npt.NDArray[np.int8]] | None = None
        for position, route in enumerate(self._origin_routes):
            origin_lat, origin_lon = route.next_point
            bearing_origin = initial_bearing_deg_array(lat, lon, origin_lat, origin_lon)
            classes = classify_courses(cog, bearing_origin, bearing_target, tolerance_deg=spec.heading_tolerance_deg,
                                       margin_deg=spec.heading_margin_deg)
            share = float(np.mean(classes[base] == COURSE_ORIGIN))
            if best is None or share > best[0]:
                best = (share, position, bearing_origin, classes)
        assert best is not None                                         # origin_routes is non-empty (spec)
        base_share, position, bearing_origin, classes = best
        route = self._origin_routes[position]
        if base_share < spec.baseline_min_share:
            return f"Pivot: Basis nur {base_share:.0%} auf Asien-Kurs < {spec.baseline_min_share:.0%}"
        separation = angular_difference_deg(float(bearing_origin[i1]), float(bearing_target[i1]))
        if separation < spec.min_bearing_separation_deg:
            return (f"Pivot: Peilungen Asien/Europa nur {separation:.0f}° getrennt < "
                    f"{spec.min_bearing_separation_deg:.0f}° (nicht trennscharf)")
        win_share = float(np.mean(classes[win] == COURSE_TARGET))
        if win_share < spec.window_min_share:
            return f"Pivot: Fenster nur {win_share:.0%} auf Europa-Kurs < {spec.window_min_share:.0%} (kein Pivot)"
        eta = profile.declared_eta_utc
        if eta is None:
            return "Pivot: kein deklariertes ETA (fail-closed)"
        speed = float(np.median(sog[base]))
        destination = HUBS_BY_ID[route.destination]
        via = route.waypoints()
        start_h = calculate_eta_mismatch(float(lat[i0]), float(lon[i0]), speed, destination.lat, destination.lon, eta,
                                         now=_from_epoch(float(t[i0])), via=via)
        now_h = calculate_eta_mismatch(float(lat[i1]), float(lon[i1]), speed, destination.lat, destination.lon, eta,
                                       now=_from_epoch(float(t[i1])), via=via)
        if not now_h - start_h >= spec.eta_growth_min_h:
            return (f"Pivot: ETA-Mismatch wächst nur {now_h - start_h:+.1f} h < {spec.eta_growth_min_h:.0f} h "
                    "(Kursänderung ohne Fahrplanverlust)")
        base_cog, _ = circular_mean_deg(cog[base])
        win_cog, _ = circular_mean_deg(cog[win])
        event = PivotEvent(
            mmsi=track.mmsi, detected_at_utc=decision, vessel=profile, origin_route=route.route_id,
            latitude=float(lat[i1]), longitude=float(lon[i1]), baseline_origin_share=round(base_share, 6),
            window_target_share=round(win_share, 6), baseline_cog_deg=round(base_cog, 3),
            window_cog_deg=round(win_cog, 3), course_change_deg=round(angular_difference_deg(base_cog, win_cog), 3),
            bearing_separation_deg=round(separation, 3), service_speed_kn=round(speed, 3),
            eta_mismatch_start_h=round(start_h, 6), eta_mismatch_h=round(now_h, 6),
            baseline_reports=int(np.count_nonzero(base)), window_reports=int(np.count_nonzero(win)))
        track.last_pivot_t = d
        self.stats.pivots += 1
        logger.info("🔄 Mid-Voyage-Pivot: %s", event.describe())
        return event

    def _detect_floating(self, track: _Track, profile: VesselProfile, a: _TrackArrays, decision: pd.Timestamp,
                         d: float) -> SlowSteamingEvent | str:
        spec = self.spec
        known = np.flatnonzero(np.isfinite(a.sog))
        if known.size == 0:
            return "Floating: keine SOG-Meldung"
        threshold = spec.slow_sog_threshold_kn
        onset = track.slow_onset_t
        if onset is None:                                       # the latest SOG report in memory is fast
            return f"Floating: SOG {float(a.sog[known[-1]]):.1f} kn ≥ {threshold:.0f} kn"
        duration_s = d - onset
        if not duration_s > spec.slow_min_duration_s:
            return (f"Floating: SOG < {threshold:.0f} kn seit {duration_s / 3600:.1f} h ≤ "
                    f"{spec.slow_min_duration_s / 3600:.0f} h")
        run = known[a.t[known] >= onset]                        # the run's SOG reports still in memory
        if run.size == 0:
            return "Floating: Lauf nicht mehr im Gedächtnis (fail-closed)"
        times = np.append(a.t[run], d)
        largest = float(np.max(np.diff(times)))
        if largest > spec.max_report_gap_s:
            return f"Floating: Meldelücke {largest / 3600:.1f} h > {spec.max_report_gap_s / 3600:.0f} h im Lauf"
        if track.floating_signalled:
            return "Floating: Episode bereits gemeldet"
        lats, lons = a.lat[run], a.lon[run]
        if not all(spec.in_scope(float(la), float(lo)) for la, lo in zip(lats, lons, strict=True)):
            return "Floating: Lauf teilweise außerhalb des Atlantik-Scopes"
        distances, index = nearest_port_nm_array(lats, lons)
        closest = int(np.argmin(distances))
        if float(distances[closest]) < spec.offshore_min_distance_nm:
            port = PORT_REFERENCES[int(index[closest])]
            return (f"Floating: {float(distances[closest]):.0f} nm von {port.name} < "
                    f"{spec.offshore_min_distance_nm:.0f} nm (hafennah - Warten auf Liegeplatz, keine Speicherung)")
        quote = self.curve_asof(decision)
        if quote is None:
            return "Floating: TTF-Kalenderspread unbekannt oder veraltet (fail-closed)"
        if not quote.spread_eur_mwh > spec.contango_min_eur_mwh:
            return f"Floating: kein Contango (M+1 − M1 = {quote.spread_eur_mwh:+.2f} EUR/MWh)"
        run_sog = a.sog[run]
        event = SlowSteamingEvent(
            mmsi=track.mmsi, detected_at_utc=decision, vessel=profile, onset_utc=_from_epoch(onset),
            onset_truncated=not track.slow_onset_observed, latitude=float(a.lat[run[-1]]),
            longitude=float(a.lon[run[-1]]),
            duration_h=round(duration_s / 3600.0, 6), mean_sog_kn=round(float(np.mean(run_sog)), 6),
            max_sog_kn=round(float(np.max(run_sog)), 6), reports=int(run.size),
            min_port_distance_nm=round(float(distances[closest]), 3),
            nearest_port=PORT_REFERENCES[int(index[closest])].port_id, curve=quote)
        track.floating_signalled = True
        self.stats.floating += 1
        logger.info("🛢️  Floating Storage: %s", event.describe())
        return event
