"""Physical LNG supply metric: berth visits → draught change → ``LNG_Terminal_Supply_Injection_Event``.

Alt-data module 3 (branch ``feature/ais-lng-tracker``, DOCUMENTATION.md §4q). **Feature layer only, frozen before any
contact with prices or returns** (no price module is imported - AST guard in the tests). The specification
``ais-lng-v1-2026-10-01`` is hashed (:meth:`LngSupplySpec.sha256`), pinned in ``FROZEN_SPEC_SHA256`` and in
``tests/test_ais_lng_tracker.py``; it contains the hashes of the terminal registry and of the recording filter, so a
change to any of the three is a new version. A study that lays this metric against TTF or equity returns is a later,
separately registered trial (N ≥ 8, forward test; paper §6.2) with its own specification.

Unloading event (online, strictly causal)
-----------------------------------------
Records are processed in order of ``received_at_utc`` (the measured availability time); every output is a function
of the records received up to its ``available_at_utc`` only - truncating the log at any time leaves every earlier
event bit-identical (prefix property, tested).

1. **Berth visit.** Opens at the first position report inside a terminal geofence with speed over ground ≤
   ``moored_max_sog_kn``; closes at the first position outside that terminal's geofence. Dwell = last observed position
   inside − first moored position inside (event times).
2. **Arrival draught** D_arr = the latest static draught received ≤ ``arrival_draught_max_age_hours`` before the visit
   opened, overridden by any report received within ``arrival_grace_hours`` after it (flag
   ``arrival_draught_after_berthing`` when it was first known only then). No D_arr → no event.
3. **Departure draught** D_dep = a static report received after the grace period and at the latest
   ``follow_up_hours`` after the visit closed (crews often update after sailing; the recorder follows them).
   ΔD = D_dep − D_arr. *Sign convention*: ΔD < 0 is a loss of draught (the mission's "−3.0 m") = discharge; the
   formula "Draft_Arrived − Draft_Departed" of the mission text has the opposite sign and is not used.
4. **Event** when |ΔD| ≥ ``event_threshold_m`` (1.0 m) **and** dwell ≥ ``min_dwell_hours`` (6 h - a 174k m³ discharge
   takes ≈ 12-16 h plus mooring) **and** the vessel is eligible (tanker type 80-89, length ≥ ``min_loa_m``, not a
   registered FSRU / regas barge, dwell ≤ ``max_dwell_days`` - longer stays are stationary units). ΔD < 0 → ``unload``
   (supply +1), ΔD > 0 → ``reload`` (supply −1: reloads and transshipments take LNG *out* of the terminal). One event
   per visit, emitted at the receipt of the record that completes the evidence (the crossing draught report, or the
   first later position that proves the dwell) = ``available_at_utc``.
   The threshold is 1.0 m, not the mission's example of −3.0 m: the laden-minus-ballast spread of the *reported*
   draught is ≈ 1.9-2.6 m for every carrier class (registry), so −3.0 m would reject nearly every complete discharge;
   1.5 / 2.0 / 3.0 m are carried as report-only sensitivities.
5. **Volume** (registry priors): fraction = min(1, |ΔD| / draught range of the class by length overall), volume =
   fraction × nominal class capacity (m³ LNG) → million m³ gas (× 585 / 10⁶) and GWh (GCV; × 24.02 MMBtu ×
   0.29307107 MWh). A full modern cargo: 174 000 m³ ≈ 101.8 mcm ≈ 1 225 GWh. Unknown dimensions → NaN volume, the
   event is kept (flag ``unknown_dimensions``). ``supply_injection_gwh`` = direction × energy - the scaled signal.

Every closed visit gets exactly one ``outcome`` (``unload_event``, ``reload_event``, ``short_visit``,
``no_arrival_draught``, ``no_draught_update``, ``draught_unchanged``, ``draught_change_below_threshold``,
``excluded_stationary_unit``, ``stationary_dwell``, ``excluded_ship_type``, ``excluded_small_vessel``,
``no_static_data``) - the visit table is the data-quality ledger of the forward test (how many calls produce a
usable draught update at all).

Aggregation (feature for a later study; decision times are the study's choice): :func:`supply_injection_asof` sums
the signed GWh of events with τ − window ≤ ``available_at_utc`` < τ (strict) per country, terminal or NW-Europe total.

Known limitations (documented, not modelled): draught is crew-entered (stale or never updated → no event; wrong →
false volume); terrestrial AIS coverage gaps (no departure seen → ``departure_gap`` flag); a partial discharge
followed by a second discharge at another terminal attributes the first update to the first visit only; ship-to-ship
transfers outside the registered berths are invisible; FSRU send-out is not measured (inventory ≠ send-out).
Ground truth for the detector (not wired): GIE ALSI terminal inventory / send-out (same key as AGSI+).

Usage::

    python3 -m src.features.lng_supply_metrics --detect            # record log → events + visit ledger
    python3 -m src.features.lng_supply_metrics --verify-spec       # frozen-hash check (exit 5 on mismatch)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
from collections import Counter, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar, Final

import pandas as pd

from src.data.ais_ship_tracker import (
    DATA_DIR,
    INGEST_SPEC,
    RECORD_DIR,
    AisPosition,
    AisRecord,
    AisStatic,
    read_records,
)
from src.data.lng_terminal_registry import (
    GAS_M3_PER_LNG_M3,
    MMBTU_PER_LNG_M3,
    MWH_PER_MMBTU,
    REGISTRY_VERSION,
    SHIP_TYPE_FILTER_TANKER,
    SHIP_TYPE_FILTERS,
    SHIP_TYPE_TANKER_HAZARD_OS,
    get_terminal,
    is_lng_candidate_ship_type,
    locate,
    registry_sha256,
    stationary_unit,
    vessel_class_for,
)

logger = logging.getLogger(__name__)

EVENT_TYPE: Final[str] = "LNG_Terminal_Supply_Injection_Event"
DERIVED_DIR: Final[Path] = DATA_DIR / "derived"
EXIT_OK: Final[int] = 0
EXIT_SPEC: Final[int] = 5

UNLOAD: Final[str] = "unload"
RELOAD: Final[str] = "reload"

OUTCOME_UNLOAD: Final[str] = "unload_event"
OUTCOME_RELOAD: Final[str] = "reload_event"
OUTCOME_SHORT: Final[str] = "short_visit"
OUTCOME_NO_ARRIVAL: Final[str] = "no_arrival_draught"
OUTCOME_NO_UPDATE: Final[str] = "no_draught_update"
OUTCOME_UNCHANGED: Final[str] = "draught_unchanged"
OUTCOME_BELOW: Final[str] = "draught_change_below_threshold"
OUTCOME_STATIONARY_UNIT: Final[str] = "excluded_stationary_unit"
OUTCOME_STATIONARY_DWELL: Final[str] = "stationary_dwell"
OUTCOME_SHIP_TYPE: Final[str] = "excluded_ship_type"
OUTCOME_SMALL: Final[str] = "excluded_small_vessel"
OUTCOME_NO_STATIC: Final[str] = "no_static_data"
OUTCOMES: Final[tuple[str, ...]] = (
    OUTCOME_UNLOAD, OUTCOME_RELOAD, OUTCOME_SHORT, OUTCOME_NO_ARRIVAL, OUTCOME_NO_UPDATE, OUTCOME_UNCHANGED,
    OUTCOME_BELOW, OUTCOME_STATIONARY_UNIT, OUTCOME_STATIONARY_DWELL, OUTCOME_SHIP_TYPE, OUTCOME_SMALL,
    OUTCOME_NO_STATIC)

FLAG_ARRIVAL_AFTER_BERTHING: Final[str] = "arrival_draught_after_berthing"
FLAG_DEPARTURE_GAP: Final[str] = "departure_gap"
FLAG_UNKNOWN_DIMENSIONS: Final[str] = "unknown_dimensions"
FLAG_UPDATE_AFTER_DEPARTURE: Final[str] = "draught_update_after_departure"
FLAG_PARTIAL: Final[str] = "partial_discharge"


class LngSupplyError(ValueError):
    """Invalid specification, registry / recorder hash mismatch or unsorted input."""


# ---------------------------------------------------------------------------------------------------------------------
# Specification (frozen 2026-10-01 before any contact with prices or returns)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class LngSupplySpec:
    """Pre-registered specification of the unloading metric (module docstring); ``sha256()`` is pinned."""

    version: str = "ais-lng-v1-2026-10-01"
    registry_version: str = REGISTRY_VERSION
    registry_sha256: str = "b58817c7a85bf5dc0d28239c7ff1775e751830a331ad5d3d654eeaadc416e98a"
    ingest_spec_version: str = INGEST_SPEC.version
    ingest_spec_sha256: str = "971dfdd31731a14db6f14504f7eda002b51498cefae1c2bce1371ae1c899375e"
    # vessel eligibility
    ship_type_filter: str = SHIP_TYPE_FILTER_TANKER
    min_loa_m: float = 100.0
    # berth visit
    moored_max_sog_kn: float = 1.0
    min_dwell_hours: float = 6.0
    max_dwell_days: float = 10.0
    departure_gap_hours: float = 6.0
    # draught evidence
    arrival_draught_max_age_hours: float = 72.0
    arrival_grace_hours: float = 2.0
    follow_up_hours: float = 72.0
    event_threshold_m: float = 1.0
    sensitivity_thresholds_m: tuple[float, ...] = (1.5, 2.0, 3.0)
    # volume (copies of the registry constants, for readability of the hash payload)
    gas_m3_per_lng_m3: float = GAS_M3_PER_LNG_M3
    mmbtu_per_lng_m3: float = MMBTU_PER_LNG_M3
    mwh_per_mmbtu: float = MWH_PER_MMBTU
    # aggregation
    aggregation_windows_days: tuple[int, ...] = (1, 7)
    aggregation_keys: tuple[str, ...] = ("total", "country", "terminal")

    def __post_init__(self) -> None:
        if self.ship_type_filter not in SHIP_TYPE_FILTERS:
            raise LngSupplyError(f"Unbekannter Schiffstyp-Filter {self.ship_type_filter!r}.")
        if not 0 < self.moored_max_sog_kn <= 3.0:
            raise LngSupplyError("moored_max_sog_kn muss in (0, 3] liegen.")
        if not 0 < self.min_dwell_hours < 24 * self.max_dwell_days:
            raise LngSupplyError("0 < min_dwell_hours < max_dwell_days verlangt.")
        if self.event_threshold_m < 0.5:
            raise LngSupplyError("event_threshold_m ≥ 0.5 m (Tiefgangsauflösung 0.1 m, Korrekturen).")
        if list(self.sensitivity_thresholds_m) != sorted(set(self.sensitivity_thresholds_m)) or \
                self.event_threshold_m in self.sensitivity_thresholds_m:
            raise LngSupplyError("Sensitivitäten aufsteigend, ohne die Primärschwelle.")
        if self.arrival_grace_hours < 0 or self.arrival_grace_hours >= self.min_dwell_hours:
            raise LngSupplyError("0 ≤ arrival_grace_hours < min_dwell_hours verlangt.")
        if self.follow_up_hours > INGEST_SPEC.follow_up_hours:
            raise LngSupplyError("follow_up_hours darf das Follow-up des Recorders nicht überschreiten.")
        if self.min_loa_m <= 0 or self.arrival_draught_max_age_hours <= 0:
            raise LngSupplyError("min_loa_m und arrival_draught_max_age_hours > 0 verlangt.")
        if not set(self.aggregation_keys) <= {"total", "country", "terminal"} or \
                any(w < 1 for w in self.aggregation_windows_days):
            raise LngSupplyError("Aggregation: Schlüssel total/country/terminal, Fenster ≥ 1 Tag.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def check_dependencies(self) -> None:
        """Fail closed if the registry or the recording filter changed without a new specification.

        Raises:
            LngSupplyError: hash mismatch.
        """
        if self.registry_sha256 != registry_sha256() or self.registry_version != REGISTRY_VERSION:
            raise LngSupplyError(f"Terminal-Registry {registry_sha256()[:12]}… ≠ Spezifikation "
                                 f"{self.registry_sha256[:12]}… - neue Version nötig.")
        if self.ingest_spec_sha256 != INGEST_SPEC.sha256() or self.ingest_spec_version != INGEST_SPEC.version:
            raise LngSupplyError(f"Recorder-Filter {INGEST_SPEC.sha256()[:12]}… ≠ Spezifikation "
                                 f"{self.ingest_spec_sha256[:12]}… - neue Version nötig.")


SPEC: Final[LngSupplySpec] = LngSupplySpec()
FROZEN_SPEC_SHA256: Final[str] = "fd271b023ed2ad455fd555b8ce4821d7dae81bd5cc2f8eb978cb43d88a72651f"


# ---------------------------------------------------------------------------------------------------------------------
# Output records
# ---------------------------------------------------------------------------------------------------------------------
def _iso(ts: pd.Timestamp | None) -> str | None:
    return None if ts is None else ts.isoformat()


def _ts(value: object) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.Timestamp(value)  # type: ignore[arg-type]
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _num(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else value


def _float(value: object) -> float:
    return math.nan if value is None else float(value)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class LngTerminalSupplyInjectionEvent:
    """One detected discharge (or reload) at a registered LNG berth - the ``LNG_Terminal_Supply_Injection_Event``."""

    event_type: ClassVar[str] = EVENT_TYPE
    event_id: str
    available_at_utc: pd.Timestamp
    draught_report_received_utc: pd.Timestamp
    mmsi: int
    imo: int | None
    ship_name: str | None
    ship_type: int | None
    ship_type_84: bool
    terminal_id: str
    berth_id: str
    country: str
    visit_start_utc: pd.Timestamp
    visit_end_utc: pd.Timestamp | None
    dwell_hours: float
    draft_arrived_m: float
    draft_departed_m: float
    delta_draft_m: float
    direction: str
    vessel_class: str | None
    loa_m: float | None
    beam_m: float | None
    nominal_capacity_m3: float
    discharged_fraction: float
    volume_lng_m3: float
    volume_gas_mcm: float
    energy_gwh: float
    supply_injection_gwh: float
    flags: tuple[str, ...]
    spec_version: str

    @property
    def sign(self) -> int:
        return 1 if self.direction == UNLOAD else -1

    def passes_threshold(self, threshold_m: float) -> bool:
        """Report-only sensitivity: would the event exist at a stricter threshold?"""
        return abs(self.delta_draft_m) >= threshold_m - 1e-9

    def to_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {"event_type": self.event_type}
        for spec_field in fields(self):
            name = spec_field.name
            value = getattr(self, name)
            if isinstance(value, pd.Timestamp):
                value = value.isoformat()
            elif isinstance(value, float):
                value = _num(value)
            elif isinstance(value, tuple):
                value = list(value)
            record[name] = value
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> LngTerminalSupplyInjectionEvent:
        if record.get("event_type") != EVENT_TYPE:
            raise LngSupplyError(f"Kein {EVENT_TYPE}: {record.get('event_type')!r}.")
        ts_fields = {"available_at_utc", "draught_report_received_utc", "visit_start_utc", "visit_end_utc"}
        float_fields = {"dwell_hours", "draft_arrived_m", "draft_departed_m", "delta_draft_m", "nominal_capacity_m3",
                        "discharged_fraction", "volume_lng_m3", "volume_gas_mcm", "energy_gwh",
                        "supply_injection_gwh"}
        values: dict[str, Any] = {}
        for spec_field in fields(cls):
            name = spec_field.name
            value = record[name]
            if name in ts_fields:
                value = _ts(value)
            elif name in float_fields:
                value = _float(value)
            elif name in ("loa_m", "beam_m"):
                value = None if value is None else float(value)
            elif name == "flags":
                value = tuple(value)
            values[name] = value
        return cls(**values)


@dataclass(frozen=True, slots=True)
class BerthVisit:
    """Ledger row of one berth visit (closed, or ``open`` at the end of the processed log)."""

    mmsi: int
    terminal_id: str
    berth_id: str
    visit_start_utc: pd.Timestamp
    visit_end_utc: pd.Timestamp | None
    dwell_hours: float
    draft_arrived_m: float | None
    last_draft_m: float | None
    statics_after_grace: int
    outcome: str
    event_id: str | None
    ship_type: int | None
    loa_m: float | None
    ship_name: str | None
    flags: tuple[str, ...]


# ---------------------------------------------------------------------------------------------------------------------
# Online detector
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Visit:
    terminal_id: str
    berth_id: str
    start: pd.Timestamp
    start_received: pd.Timestamp
    last_inside: pd.Timestamp
    last_inside_received: pd.Timestamp
    arrival_draught: float | None
    arrival_after_berthing: bool = False
    pending: AisStatic | None = None
    statics_after_grace: int = 0
    last_draught: float | None = None
    end: pd.Timestamp | None = None
    end_received: pd.Timestamp | None = None
    departure_gap: bool = False
    stationary: bool = False
    event: LngTerminalSupplyInjectionEvent | None = None

    def dwell(self) -> pd.Timedelta:
        return self.last_inside - self.start


@dataclass(slots=True)
class _Vessel:
    static: AisStatic | None = None
    draughts: deque[tuple[pd.Timestamp, float]] = field(default_factory=deque)
    visit: _Visit | None = None
    awaiting: list[_Visit] = field(default_factory=list)


class UnloadingDetector:
    """Online state machine over the record log (sorted by receipt time). See the module docstring."""

    def __init__(self, spec: LngSupplySpec = SPEC) -> None:
        spec.check_dependencies()
        self.spec = spec
        self._vessels: dict[int, _Vessel] = {}
        self._last_received: pd.Timestamp | None = None
        self._closed: list[BerthVisit] = []
        self._awaiting: set[int] = set()                  # vessels with a visit in its follow-up window
        self.counters: Counter[str] = Counter()
        self._grace = pd.Timedelta(hours=spec.arrival_grace_hours)
        self._max_age = pd.Timedelta(hours=spec.arrival_draught_max_age_hours)
        self._follow_up = pd.Timedelta(hours=spec.follow_up_hours)
        self._min_dwell = pd.Timedelta(hours=spec.min_dwell_hours)
        self._max_dwell = pd.Timedelta(days=spec.max_dwell_days)
        self._gap = pd.Timedelta(hours=spec.departure_gap_hours)

    # -- public -------------------------------------------------------------------------------------------------------
    @property
    def closed_visits(self) -> list[BerthVisit]:
        return list(self._closed)

    def process(self, record: AisRecord) -> list[LngTerminalSupplyInjectionEvent]:
        """Consume one record; returns the events it completes (available at its receipt time).

        Raises:
            LngSupplyError: record older than the previous one (the log must be processed in receipt order).
        """
        received = record.received_at_utc
        if self._last_received is not None and received < self._last_received:
            raise LngSupplyError(f"Record {received.isoformat()} vor {self._last_received.isoformat()} - "
                                 "Log muss nach Empfangszeit sortiert sein.")
        self._last_received = received
        self.advance(received)
        vessel = self._vessels.setdefault(record.mmsi, _Vessel())
        if isinstance(record, AisStatic):
            return self._on_static(record.mmsi, vessel, record)
        return self._on_position(record.mmsi, vessel, record)

    def advance(self, now: pd.Timestamp) -> None:
        """Close every follow-up window that ended before ``now`` (called with each record and at the end)."""
        for mmsi in sorted(self._awaiting):
            vessel = self._vessels[mmsi]
            keep: list[_Visit] = []
            for visit in vessel.awaiting:
                assert visit.end_received is not None
                if now > visit.end_received + self._follow_up:
                    self._finalise(mmsi, vessel, visit)
                else:
                    keep.append(visit)
            vessel.awaiting = keep
            if not keep:
                self._awaiting.discard(mmsi)

    def open_visits(self) -> list[BerthVisit]:
        """Visits not yet closed or still inside their follow-up window (outcome ``open``)."""
        rows: list[BerthVisit] = []
        for mmsi, vessel in self._vessels.items():
            for visit in [*vessel.awaiting, *([vessel.visit] if vessel.visit is not None else [])]:
                rows.append(self._ledger_row(mmsi, vessel, visit, "open"))
        return rows

    # -- statics ------------------------------------------------------------------------------------------------------
    def _on_static(self, mmsi: int, vessel: _Vessel, record: AisStatic) -> list[LngTerminalSupplyInjectionEvent]:
        vessel.static = record
        received = record.received_at_utc
        if record.current_draft is not None:
            vessel.draughts.append((received, record.current_draft))
            horizon = received - self._max_age
            while vessel.draughts and vessel.draughts[0][0] < horizon:
                vessel.draughts.popleft()
        events: list[LngTerminalSupplyInjectionEvent] = []
        visit = vessel.visit
        if visit is not None:
            if received <= visit.start_received + self._grace:
                if record.current_draft is not None:
                    if visit.arrival_draught is None:
                        visit.arrival_after_berthing = True
                    visit.arrival_draught = record.current_draft
            else:
                self._evidence(visit, record)
                events.extend(self._try_emit(mmsi, vessel, visit, received))
        for waiting in list(vessel.awaiting):
            self._evidence(waiting, record)
            emitted = self._try_emit(mmsi, vessel, waiting, received)
            if emitted:
                events.extend(emitted)
                vessel.awaiting.remove(waiting)
                self._finalise(mmsi, vessel, waiting)
        if not vessel.awaiting:
            self._awaiting.discard(mmsi)
        return events

    def _evidence(self, visit: _Visit, record: AisStatic) -> None:
        visit.statics_after_grace += 1
        if record.current_draft is None or visit.event is not None:
            return
        visit.last_draught = record.current_draft
        if visit.arrival_draught is None:
            return
        crossing = abs(record.current_draft - visit.arrival_draught) >= self.spec.event_threshold_m - 1e-9
        visit.pending = record if crossing else None

    # -- positions ----------------------------------------------------------------------------------------------------
    def _on_position(self, mmsi: int, vessel: _Vessel, record: AisPosition) -> list[LngTerminalSupplyInjectionEvent]:
        if not record.has_position:
            self.counters["position_invalid"] += 1
            return []
        received, when = record.received_at_utc, record.event_time_utc
        hit = locate(record.latitude, record.longitude)
        events: list[LngTerminalSupplyInjectionEvent] = []
        visit = vessel.visit
        if visit is not None:
            if hit is not None and hit.terminal.terminal_id == visit.terminal_id:
                visit.last_inside, visit.last_inside_received = max(visit.last_inside, when), received
                if visit.dwell() > self._max_dwell and not visit.stationary:
                    visit.stationary = True
                    visit.pending = None
                events.extend(self._try_emit(mmsi, vessel, visit, received))
                return events
            visit.end, visit.end_received = when, received
            visit.departure_gap = when - visit.last_inside > self._gap
            vessel.visit = None
            events.extend(self._try_emit(mmsi, vessel, visit, received))
            if visit.event is not None or visit.dwell() < self._min_dwell or visit.stationary:
                self._finalise(mmsi, vessel, visit)
            else:
                vessel.awaiting.append(visit)
                self._awaiting.add(mmsi)
        moored = record.speed_over_ground is not None and record.speed_over_ground <= self.spec.moored_max_sog_kn
        if hit is not None and moored:
            for waiting in vessel.awaiting:
                self._finalise(mmsi, vessel, waiting)
            vessel.awaiting = []
            self._awaiting.discard(mmsi)
            vessel.visit = _Visit(hit.terminal.terminal_id, hit.berth.berth_id, when, received, when, received,
                                  self._arrival_draught(vessel, received))
            self.counters["visits_opened"] += 1
        return events

    def _arrival_draught(self, vessel: _Vessel, received: pd.Timestamp) -> float | None:
        for stamp, draught in reversed(vessel.draughts):
            if stamp <= received and received - stamp <= self._max_age:
                return draught
        return None

    # -- eligibility, emission, ledger --------------------------------------------------------------------------------
    def _exclusion(self, mmsi: int, vessel: _Vessel, visit: _Visit) -> str | None:
        static = vessel.static
        if stationary_unit(mmsi=mmsi, imo=static.imo if static else None,
                           name=static.ship_name if static else None) is not None:
            return OUTCOME_STATIONARY_UNIT
        if visit.stationary:
            return OUTCOME_STATIONARY_DWELL
        if static is None:
            return OUTCOME_NO_STATIC
        if static.ship_type is None or not is_lng_candidate_ship_type(static.ship_type, self.spec.ship_type_filter):
            return OUTCOME_SHIP_TYPE
        if static.loa_m is not None and static.loa_m < self.spec.min_loa_m:
            return OUTCOME_SMALL
        return None

    def _try_emit(self, mmsi: int, vessel: _Vessel, visit: _Visit,
                  now: pd.Timestamp) -> list[LngTerminalSupplyInjectionEvent]:
        if visit.event is not None or visit.pending is None or visit.arrival_draught is None:
            return []
        if visit.dwell() < self._min_dwell or visit.stationary:
            return []
        if self._exclusion(mmsi, vessel, visit) is not None:
            return []
        event = self._build_event(mmsi, vessel, visit, visit.pending, now)
        visit.event = event
        self.counters[f"event_{event.direction}"] += 1
        logger.info("🚢 %s %s %s %s ΔD %+.1f m → %.0f GWh (%s)", event.direction, event.terminal_id, event.ship_name,
                    event.mmsi, event.delta_draft_m, event.supply_injection_gwh, event.event_id)
        return [event]

    def _build_event(self, mmsi: int, vessel: _Vessel, visit: _Visit, report: AisStatic,
                     now: pd.Timestamp) -> LngTerminalSupplyInjectionEvent:
        static = vessel.static
        assert static is not None and visit.arrival_draught is not None and report.current_draft is not None
        delta = round(report.current_draft - visit.arrival_draught, 1)
        direction = UNLOAD if delta < 0 else RELOAD
        loa, beam = static.loa_m, static.beam_m
        cls = vessel_class_for(loa)
        flags: list[str] = []
        if visit.arrival_after_berthing:
            flags.append(FLAG_ARRIVAL_AFTER_BERTHING)
        if visit.departure_gap:
            flags.append(FLAG_DEPARTURE_GAP)
        if visit.end_received is not None and report.received_at_utc > visit.end_received:
            flags.append(FLAG_UPDATE_AFTER_DEPARTURE)
        if cls is None:
            flags.append(FLAG_UNKNOWN_DIMENSIONS)
            capacity = fraction = volume = math.nan
        else:
            capacity = cls.nominal_capacity_m3
            fraction = min(1.0, abs(delta) / cls.draught_range_m)
            volume = fraction * capacity
            if fraction < 1.0:
                flags.append(FLAG_PARTIAL)
        gas_mcm = volume * self.spec.gas_m3_per_lng_m3 / 1e6
        energy = volume * self.spec.mmbtu_per_lng_m3 * self.spec.mwh_per_mmbtu / 1e3
        sign = 1.0 if direction == UNLOAD else -1.0
        terminal = get_terminal(visit.terminal_id)
        return LngTerminalSupplyInjectionEvent(
            event_id=f"{mmsi}@{visit.terminal_id}@{visit.start.strftime('%Y%m%dT%H%M%SZ')}",
            available_at_utc=now, draught_report_received_utc=report.received_at_utc, mmsi=mmsi, imo=static.imo,
            ship_name=static.ship_name, ship_type=static.ship_type,
            ship_type_84=static.ship_type == SHIP_TYPE_TANKER_HAZARD_OS, terminal_id=visit.terminal_id,
            berth_id=visit.berth_id, country=terminal.country, visit_start_utc=visit.start,
            visit_end_utc=visit.end if visit.end_received is not None and visit.end_received <= now else None,
            dwell_hours=visit.dwell().total_seconds() / 3600.0, draft_arrived_m=visit.arrival_draught,
            draft_departed_m=report.current_draft, delta_draft_m=delta, direction=direction,
            vessel_class=cls.name if cls else None, loa_m=loa, beam_m=beam, nominal_capacity_m3=capacity,
            discharged_fraction=fraction, volume_lng_m3=volume, volume_gas_mcm=gas_mcm, energy_gwh=energy,
            supply_injection_gwh=sign * energy, flags=tuple(flags), spec_version=self.spec.version)

    def _outcome(self, mmsi: int, vessel: _Vessel, visit: _Visit) -> str:
        exclusion = self._exclusion(mmsi, vessel, visit)
        if exclusion is not None:
            return exclusion
        if visit.event is not None:
            return OUTCOME_UNLOAD if visit.event.direction == UNLOAD else OUTCOME_RELOAD
        if visit.dwell() < self._min_dwell:
            return OUTCOME_SHORT
        if visit.arrival_draught is None:
            return OUTCOME_NO_ARRIVAL
        if visit.statics_after_grace == 0 or visit.last_draught is None:
            return OUTCOME_NO_UPDATE
        if abs(visit.last_draught - visit.arrival_draught) < 0.05:
            return OUTCOME_UNCHANGED
        return OUTCOME_BELOW

    def _ledger_row(self, mmsi: int, vessel: _Vessel, visit: _Visit, outcome: str) -> BerthVisit:
        static = vessel.static
        flags = [FLAG_ARRIVAL_AFTER_BERTHING] if visit.arrival_after_berthing else []
        if visit.departure_gap:
            flags.append(FLAG_DEPARTURE_GAP)
        return BerthVisit(
            mmsi, visit.terminal_id, visit.berth_id, visit.start, visit.end,
            visit.dwell().total_seconds() / 3600.0, visit.arrival_draught, visit.last_draught,
            visit.statics_after_grace, outcome, visit.event.event_id if visit.event else None,
            static.ship_type if static else None, static.loa_m if static else None,
            static.ship_name if static else None, tuple(flags))

    def _finalise(self, mmsi: int, vessel: _Vessel, visit: _Visit) -> None:
        outcome = self._outcome(mmsi, vessel, visit)
        self.counters[f"visit_{outcome}"] += 1
        self._closed.append(self._ledger_row(mmsi, vessel, visit, outcome))


@dataclass(frozen=True, slots=True)
class DetectionResult:
    events: tuple[LngTerminalSupplyInjectionEvent, ...]
    visits: tuple[BerthVisit, ...]
    open_visits: tuple[BerthVisit, ...]
    counters: Mapping[str, int]


def detect_events(records: Iterable[AisRecord], spec: LngSupplySpec = SPEC, *,
                  until: pd.Timestamp | None = None) -> DetectionResult:
    """Run the detector over a record log (sorted stably by receipt time); ``until`` closes expired windows."""
    ordered = sorted(records, key=lambda r: r.received_at_utc)
    detector = UnloadingDetector(spec)
    events: list[LngTerminalSupplyInjectionEvent] = []
    for record in ordered:
        events.extend(detector.process(record))
    if until is not None:
        detector.advance(until)
    return DetectionResult(tuple(events), tuple(detector.closed_visits), tuple(detector.open_visits()),
                           dict(detector.counters))


# ---------------------------------------------------------------------------------------------------------------------
# Aggregation and reports
# ---------------------------------------------------------------------------------------------------------------------
EVENT_FRAME_COLUMNS: Final[tuple[str, ...]] = (
    "event_id", "available_at_utc", "terminal_id", "country", "mmsi", "ship_name", "direction", "delta_draft_m",
    "vessel_class", "volume_lng_m3", "volume_gas_mcm", "energy_gwh", "supply_injection_gwh", "flags")


def events_to_frame(events: Iterable[LngTerminalSupplyInjectionEvent]) -> pd.DataFrame:
    rows = [{**e.to_record(), "available_at_utc": e.available_at_utc, "visit_start_utc": e.visit_start_utc,
             "flags": "|".join(e.flags)} for e in events]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=list(EVENT_FRAME_COLUMNS))
    return frame.sort_values(["available_at_utc", "event_id"], kind="stable").reset_index(drop=True)


def supply_injection_asof(events: Sequence[LngTerminalSupplyInjectionEvent],
                          decision_times_utc: Sequence[pd.Timestamp], *, window: pd.Timedelta,
                          key: str = "total") -> pd.DataFrame:
    """Signed GWh of the events with τ − window ≤ ``available_at_utc`` < τ, per decision time and key.

    ``key``: ``total`` (NW Europe), ``country`` or ``terminal``. Every (τ, key) of the registry is present (0 when no
    event); ``n_unknown_volume`` counts events whose volume is NaN (not added).

    Raises:
        LngSupplyError: unknown key or non-positive window.
    """
    if key not in ("total", "country", "terminal") or window <= pd.Timedelta(0):
        raise LngSupplyError(f"Schlüssel {key!r} / Fenster {window} ungültig.")
    from src.data.lng_terminal_registry import COUNTRIES, TERMINALS

    keys = ["NWE"] if key == "total" else list(COUNTRIES) if key == "country" else [t.terminal_id for t in TERMINALS]

    def key_of(event: LngTerminalSupplyInjectionEvent) -> str:
        return "NWE" if key == "total" else event.country if key == "country" else event.terminal_id

    rows: list[dict[str, Any]] = []
    for tau in decision_times_utc:
        tau = pd.Timestamp(tau)
        if tau.tzinfo is None:
            raise LngSupplyError("Entscheidungszeiten müssen zeitzonenbehaftet sein.")
        inside = [e for e in events if tau - window <= e.available_at_utc < tau]
        for k in keys:
            mine = [e for e in inside if key_of(e) == k]
            known = [e.supply_injection_gwh for e in mine if math.isfinite(e.supply_injection_gwh)]
            rows.append({"decision_utc": tau.tz_convert("UTC"), "key": k, "window_days": window / pd.Timedelta(days=1),
                         "supply_injection_gwh": float(sum(known)), "n_events": len(mine),
                         "n_unload": sum(e.direction == UNLOAD for e in mine),
                         "n_reload": sum(e.direction == RELOAD for e in mine),
                         "n_unknown_volume": len(mine) - len(known)})
    return pd.DataFrame(rows)


def visit_quality_report(visits: Iterable[BerthVisit]) -> pd.DataFrame:
    """Outcome counts per terminal and the event rate among eligible visits (dwell ok, tanker, arrival draught)."""
    frame = pd.DataFrame([asdict(v) for v in visits])
    if frame.empty:
        return pd.DataFrame(columns=["terminal_id", *OUTCOMES, "visits", "eligible", "event_rate"])
    table = frame.pivot_table(index="terminal_id", columns="outcome", values="mmsi", aggfunc="count", fill_value=0)
    table = table.reindex(columns=list(OUTCOMES), fill_value=0)
    table["visits"] = table.sum(axis=1)
    eligible_cols = [OUTCOME_UNLOAD, OUTCOME_RELOAD, OUTCOME_NO_UPDATE, OUTCOME_UNCHANGED, OUTCOME_BELOW]
    table["eligible"] = table[eligible_cols].sum(axis=1)
    events = table[OUTCOME_UNLOAD] + table[OUTCOME_RELOAD]
    table["event_rate"] = (events / table["eligible"]).where(table["eligible"] > 0)
    return table.reset_index()


def write_events_jsonl(path: Path, events: Iterable[LngTerminalSupplyInjectionEvent]) -> int:
    """Write (replace atomically) the derived event file - reproducible from the record log."""
    lines = [json.dumps(e.to_record(), ensure_ascii=False, sort_keys=True) for e in events]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)
    return len(lines)


def read_events_jsonl(path: Path) -> list[LngTerminalSupplyInjectionEvent]:
    """Read a derived event file.

    Raises:
        LngSupplyError: a line that is not a valid event.
    """
    if not path.exists():
        return []
    events: list[LngTerminalSupplyInjectionEvent] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            events.append(LngTerminalSupplyInjectionEvent.from_record(json.loads(line)))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise LngSupplyError(f"{path.name}: Zeile {number}: {exc}") from None
    return events


def verify_freeze(spec: LngSupplySpec = SPEC) -> list[str]:
    """Problems that block use of the metric (empty = frozen and consistent)."""
    problems: list[str] = []
    if spec.sha256() != FROZEN_SPEC_SHA256:
        problems.append(f"Spezifikation {spec.sha256()[:12]}… ≠ eingefroren {FROZEN_SPEC_SHA256[:12]}….")
    try:
        spec.check_dependencies()
    except LngSupplyError as exc:
        problems.append(str(exc))
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LNG terminal supply injection events from the AIS record log.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--detect", action="store_true", help="record log → events + visit ledger")
    mode.add_argument("--verify-spec", action="store_true", help="check the frozen specification hash")
    parser.add_argument("--record-dir", type=Path, default=RECORD_DIR)
    parser.add_argument("--out-dir", type=Path, default=DERIVED_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    problems = verify_freeze()
    if args.verify_spec or problems:
        print(json.dumps({"spec": SPEC.version, "sha256": SPEC.sha256(), "problems": problems}, indent=2))
        return EXIT_SPEC if problems else EXIT_OK
    result = detect_events(read_records(args.record_dir), until=pd.Timestamp.now(tz="UTC"))
    written = write_events_jsonl(args.out_dir / "lng_supply_events.jsonl", result.events)
    ledger = pd.DataFrame([asdict(v) for v in (*result.visits, *result.open_visits)])
    if not ledger.empty:
        ledger["flags"] = ledger["flags"].map("|".join)
        ledger.to_csv(args.out_dir / "berth_visits.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(visit_quality_report(result.visits).to_string(index=False))
    print(json.dumps({"events": written, "closed_visits": len(result.visits), "open_visits": len(result.open_visits),
                      **dict(result.counters)}, indent=2))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
