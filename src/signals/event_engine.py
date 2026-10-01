"""Module 5 - event-driven signal engine: REMIT fast path, AIS draught discrepancy, AGSI+ storage regime → TradeSignal.

Branch ``feature/signal-execution-engine`` (DOCUMENTATION.md §4t). **Alert / paper mode only.** A :class:`TradeSignal` is
a hypothesis with a deterministic, *uncalibrated* confidence score: it is written to ``data/signals_log.json`` and sent
to the alert channels (:mod:`src.notifications.alert_manager`) - it is never routed to a broker. No rule here has been
tested against prices or returns. The specification is frozen before any such contact (``SPEC``, SHA-256 pinned in
``FROZEN_SPEC_SHA256`` and in ``tests/test_event_engine.py``), so a forward test of the signal log can be registered as
a trial (N ≥ 8, paper §6.2) without a threshold fitted to its outcome. ``data/dsr_trial_log.json`` is not touched.

Rules (``EventEngineSpec``)
--------------------------
REMIT fast path - :meth:`EventEngine.process_remit_event`
    * input: a primary REMIT record (``PrimaryUmmMessage.to_record()``, the JSONL written by
      ``src.data.eex_direct_remit_client``) or a flat outage dict (:func:`normalize_outage_event`);
    * qualifies: status *active*, *unplanned*, concurrent unavailable capacity ≥ 500 MW, IIP publication stamp at most
      15 min old at decision time (replayed or late news carries no first-mover information) and not more than 5 min in
      the future (clock / parser error → refused);
    * volume  ``V = Σ unavailable_MW × hours`` over the announced window (= Capacity_MW × Duration_Hours for a flat
      profile);
    * target  a power plant of any fuel → the base-load power instrument of its bidding zone (DE_LU / DE_AT_LU →
      ``DE_POWER_BASE``; FR, NL, BE, AT; Nordic zones → ``NORDIC_POWER_BASE``); a gas *supply* asset (production field,
      LNG regasification, pipeline, storage) → ``TTF_PROMPT`` (GB → ``NBP_PROMPT``). A zone without a registered
      instrument gives no signal (fail-closed, never a default market);
    * action  ``BUY`` (supply loss). One signal per message - later versions of the same message are updates, not news.
      A *dismissed* version of a message that was signalled gives one ``NEUTRAL`` withdrawal;
    * confidence = size × freshness, size = 0.5 + 0.5 · min(1, (C − 500) / (2000 − 500)), freshness = 0.5^(age / 300 s).
AIS discrepancy - :meth:`EventEngine.process_ais_discrepancy`
    * qualifies: draught change at the berth ΔD < −1.5 m (discharge in progress; rounded to the AIS resolution 0.1 m)
      while the terminal's official send-out nomination is still < 1 000 MWh/h - the injection is visible on AIS before
      it reaches the nomination data;
    * volume = the detector's registered volume rule (``src.features.lng_supply_metrics``): fraction = min(1, |ΔD| /
      class draught range) × class capacity, IGU conversion → MWh; class prior ``modern`` if the vessel is unknown;
    * target ``TTF_PROMPT`` (NL / DE / BE / FR terminals), ``NBP_PROMPT`` (GB terminals); action ``SELL``;
    * confidence = fraction × (0.5 + 0.5 · (1 − nomination / 1 000)); cooldown 6 h per terminal (and vessel).
Storage regime - :meth:`EventEngine.process_storage_regime`
    * ``NEUTRAL`` notice on ``TTF_PROMPT`` whenever the gate state changes (deficit: STI < −0.10, normal, unknown).
      It informs; it never opens a position.
Risk gates - applied to every BUY / SELL in :meth:`EventEngine._finalise`
    * STI gate: ``action == SELL`` and STI < −0.10 → ``risk_gated = True`` and confidence × 0.3 (−70 %). The STI here is a
      *fraction* of the working gas volume: AGSI+ ``sti_pp`` (percentage points, §4p) / 100, so −0.10 = −10 pp below the
      5-year seasonal mean. An |STI| > 1 is refused as a unit error. An unknown STI (no AGSI+ table, stale) gates a
      SELL like a deficit (fail-closed).
    * kill switch tripped (``data/kill_switch.flag``) → ``risk_gated = True`` (no new exposure while frozen).

Deviations from the mission text (decided before any data contact, see DOCUMENTATION.md §4t):
    1. "TTF_PROMPT bei Gas/LNG-Kraftwerken": a gas-fired *power plant* outage removes power supply - its first-order
       effect is on power (BUY power of its zone); its effect on gas is second order and of ambiguous sign (less gas
       burn at the unit, more at the replacing marginal units). The plant is therefore routed to power, and
       ``TTF_PROMPT`` is the target of gas *supply* outages, where "supply loss is bullish" holds for gas.
    2. "DE_POWER_BASE bei Strom": the primary REMIT feed covers FI / BE / FR / NL (Nord Pool) and DE only with EEX; an
       FI nuclear trip is not a DE power event, so the instrument follows the bidding zone.
    3. STI units: AGSI+ stores the STI in pp (−17.2 pp on gas day 2026-09-28); the mission's −0.10 is read as a fraction.
    4. The gate applies to SELL only (as specified); REMIT signals are BUY by construction, so in practice it gates the
       AIS SELL signals. An unknown STI gates (fail-closed); a tripped kill switch gates every BUY / SELL.

Usage::

    python3 -m src.signals.event_engine --follow-remit                  # live: primary REMIT log → signals → alerts
    python3 -m src.signals.event_engine --replay data/remit/primary/primary_umm_nordpool.jsonl   # dry run, prints only
    python3 -m src.signals.event_engine --sti                           # current EU4 STI (fraction) used by the gate
    python3 -m src.signals.event_engine --verify-spec                   # exit 5 if the freeze is broken
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Literal, Protocol, cast, get_args

import pandas as pd

from src.config import DATA_DIR
from src.data.agsi_fetcher import AGGREGATE, AGSI_DIR, AgsiDataError, load_storage, storage_asof
from src.data.eex_direct_remit_client import (
    CHANNEL_NORDPOOL_BACKFILL,
    MESSAGE_TYPE_PRODUCTION,
    SOURCES,
    STATUS_ACTIVE,
    STATUS_DISMISSED,
    UNPLANNED,
    PrimaryDataError,
    PrimaryRecordError,
    PrimaryUmmMessage,
    default_primary_log,
)
from src.data.lng_terminal_registry import (
    TERMINALS_BY_ID,
    VESSEL_CLASSES,
    VesselClass,
    lng_m3_to_gwh,
    registry_sha256,
    vessel_class_for,
)
from src.data.remit_umm_scraper import PSR_TYPES
from src.risk.kill_switch import EmergencyKillSwitch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------------------------------------------------
Action = Literal["BUY", "SELL", "NEUTRAL"]
TriggerSource = Literal["REMIT_FASTPATH", "AIS_DISCREPANCY", "STORAGE_REGIME"]
ACTIONS: Final[tuple[str, ...]] = get_args(Action)
TRIGGER_SOURCES: Final[tuple[str, ...]] = get_args(TriggerSource)
BUY: Final[Action] = "BUY"
SELL: Final[Action] = "SELL"
NEUTRAL: Final[Action] = "NEUTRAL"
TRIGGER_REMIT: Final[TriggerSource] = "REMIT_FASTPATH"
TRIGGER_AIS: Final[TriggerSource] = "AIS_DISCREPANCY"
TRIGGER_STORAGE: Final[TriggerSource] = "STORAGE_REGIME"

INSTRUMENT_TTF: Final[str] = "TTF_PROMPT"
INSTRUMENT_NBP: Final[str] = "NBP_PROMPT"
INSTRUMENT_DE_POWER: Final[str] = "DE_POWER_BASE"
INSTRUMENT_FR_POWER: Final[str] = "FR_POWER_BASE"
INSTRUMENT_NL_POWER: Final[str] = "NL_POWER_BASE"
INSTRUMENT_BE_POWER: Final[str] = "BE_POWER_BASE"
INSTRUMENT_AT_POWER: Final[str] = "AT_POWER_BASE"
INSTRUMENT_NORDIC_POWER: Final[str] = "NORDIC_POWER_BASE"
NORDIC_ZONES: Final[tuple[str, ...]] = (
    "NO_1", "NO_2", "NO_3", "NO_4", "NO_5", "SE_1", "SE_2", "SE_3", "SE_4", "DK_1", "DK_2", "FI")

ASSET_POWER: Final[str] = "power_plant"
ASSET_GAS_SUPPLY: Final[str] = "gas_supply"
ASSET_OTHER: Final[str] = "other"
ASSET_CLASSES: Final[frozenset[str]] = frozenset({ASSET_POWER, ASSET_GAS_SUPPLY})

REGIME_DEFICIT: Final[str] = "deficit"
REGIME_NORMAL: Final[str] = "normal"
REGIME_UNKNOWN: Final[str] = "unknown"

SIGNALS_LOG_PATH: Final[Path] = DATA_DIR / "signals_log.json"
SIGNAL_LOG_SCHEMA_VERSION: Final[int] = 1
EXIT_OK: Final[int] = 0
EXIT_SPEC: Final[int] = 5

_STATUS_WORDS: Final[dict[str, str]] = {
    "active": STATUS_ACTIVE, "dismissed": STATUS_DISMISSED, "cancelled": STATUS_DISMISSED,
    "canceled": STATUS_DISMISSED, "withdrawn": STATUS_DISMISSED,
}


class SignalInputError(ValueError):
    """Malformed engine input (missing field, naive or future timestamp, NaN, unknown terminal, STI unit error).

    Distinct from ``None`` (= a valid event that does not qualify): the 24/7 loop logs it and continues.
    """


class SignalLogError(RuntimeError):
    """The signal log cannot be read (corrupt JSON, unknown schema, invalid record)."""


class EngineSpecError(RuntimeError):
    """The specification or one of its frozen dependencies changed without a new version."""


# ---------------------------------------------------------------------------------------------------------------------
# Frozen specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class EventEngineSpec:
    """Every threshold, mapping and score constant of the engine - hashed and pinned before any return contact."""

    version: str = "event-engine-v1-2026-10-01"
    mode: str = "alert_paper_only"
    # REMIT fast path
    remit_min_unavailable_mw: float = 500.0
    remit_full_confidence_mw: float = 2_000.0
    remit_min_size_score: float = 0.5
    remit_max_event_age_s: float = 900.0
    remit_freshness_half_life_s: float = 300.0
    remit_max_clock_skew_s: float = 300.0
    remit_seen_capacity: int = 50_000
    power_instruments: tuple[tuple[str, str], ...] = (
        ("DE_LU", INSTRUMENT_DE_POWER), ("DE_AT_LU", INSTRUMENT_DE_POWER), ("FR", INSTRUMENT_FR_POWER),
        ("NL", INSTRUMENT_NL_POWER), ("BE", INSTRUMENT_BE_POWER), ("AT", INSTRUMENT_AT_POWER),
        *((zone, INSTRUMENT_NORDIC_POWER) for zone in NORDIC_ZONES))
    gas_hub_by_country: tuple[tuple[str, str], ...] = (("GB", INSTRUMENT_NBP),)
    gas_default_hub: str = INSTRUMENT_TTF
    # AIS draught discrepancy
    ais_draft_drop_threshold_m: float = 1.5
    ais_nomination_threshold_mwh_h: float = 1_000.0
    ais_draught_resolution_m: float = 0.1
    ais_default_vessel_class: str = "modern"
    ais_cooldown_s: float = 21_600.0
    terminal_registry_sha256: str = "b58817c7a85bf5dc0d28239c7ff1775e751830a331ad5d3d654eeaadc416e98a"
    # risk gates
    sti_deficit_threshold: float = -0.10
    sti_gate_confidence_factor: float = 0.30
    sti_gated_actions: tuple[str, ...] = (SELL,)
    sti_unknown_gates: bool = True
    sti_zone: str = AGGREGATE
    kill_switch_gates: bool = True

    def __post_init__(self) -> None:
        if not 0 < self.remit_min_unavailable_mw < self.remit_full_confidence_mw:
            raise ValueError("remit_min_unavailable_mw muss in (0, remit_full_confidence_mw) liegen.")
        if not 0.0 < self.remit_min_size_score <= 1.0:
            raise ValueError("remit_min_size_score muss in (0, 1] liegen.")
        if min(self.remit_max_event_age_s, self.remit_freshness_half_life_s, self.ais_cooldown_s) <= 0:
            raise ValueError("Zeitkonstanten müssen > 0 sein.")
        if self.remit_max_clock_skew_s < 0:
            raise ValueError("remit_max_clock_skew_s muss ≥ 0 sein.")
        if not (self.ais_draft_drop_threshold_m > 0 and self.ais_nomination_threshold_mwh_h > 0
                and self.ais_draught_resolution_m > 0):
            raise ValueError("AIS-Schwellen müssen > 0 sein.")
        if self.ais_default_vessel_class not in {c.name for c in VESSEL_CLASSES}:
            raise ValueError(f"Unbekannte Schiffsklasse {self.ais_default_vessel_class!r}.")
        if not (-1.0 < self.sti_deficit_threshold < 0.0 and 0.0 <= self.sti_gate_confidence_factor < 1.0):
            raise ValueError("STI-Gate: Schwelle in (−1, 0), Faktor in [0, 1).")
        if not set(self.sti_gated_actions) <= {BUY, SELL}:
            raise ValueError("sti_gated_actions: nur BUY/SELL.")
        zones = [zone for zone, _ in self.power_instruments]
        if len(zones) != len(set(zones)):
            raise ValueError("power_instruments: Zone doppelt.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def check_dependencies(self) -> None:
        """Fail closed if the LNG terminal registry (terminal ids, countries, vessel classes) moved.

        Raises:
            EngineSpecError: registry hash differs from the one this specification was frozen with.
        """
        current = registry_sha256()
        if current != self.terminal_registry_sha256:
            raise EngineSpecError(f"LNG-Terminalregister {current[:12]}… ≠ eingefroren "
                                  f"{self.terminal_registry_sha256[:12]}… - neue Engine-Version nötig.")

    def power_instrument(self, zone: str | None) -> str | None:
        """Base-load power instrument of a bidding zone (None = not registered → no signal)."""
        return None if zone is None else dict(self.power_instruments).get(zone)

    def gas_hub(self, country: str | None) -> str:
        """Gas hub of a supply asset or terminal by ISO country (GB → NBP, everything else → TTF)."""
        return dict(self.gas_hub_by_country).get((country or "").upper(), self.gas_default_hub)


SPEC: Final[EventEngineSpec] = EventEngineSpec()
FROZEN_SPEC_SHA256: Final[str] = "13f338344b99019cd9a971e807bf915a7026edaf52e81f5b9919f5c0c4c2c575"
INSTRUMENTS: Final[frozenset[str]] = frozenset(
    {instrument for _, instrument in SPEC.power_instruments} | {INSTRUMENT_TTF, INSTRUMENT_NBP})


def verify_spec(spec: EventEngineSpec = SPEC) -> list[str]:
    """Problems with the freeze (empty list = intact)."""
    problems: list[str] = []
    if spec.sha256() != FROZEN_SPEC_SHA256:
        problems.append(f"Spezifikation {spec.sha256()[:12]}… ≠ eingefroren {FROZEN_SPEC_SHA256[:12]}….")
    try:
        spec.check_dependencies()
    except EngineSpecError as exc:
        problems.append(str(exc))
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------------------------------------------------
def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def iso_utc(ts: pd.Timestamp) -> str:
    """ISO-8601 UTC with microseconds and ``Z`` (``2026-10-01T12:00:00.000000Z``)."""
    return str(ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ"))


def _utc(value: object, what: str) -> pd.Timestamp:
    """Timezone-aware timestamp → UTC.

    Raises:
        SignalInputError: missing, unparsable or naive.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        raise SignalInputError(f"{what}: fehlt.")
    try:
        ts = pd.Timestamp(cast(Any, value))
    except (TypeError, ValueError) as exc:
        raise SignalInputError(f"{what}: {value!r} nicht lesbar ({exc}).") from None
    if pd.isna(ts):
        raise SignalInputError(f"{what}: leer (NaT).")
    if ts.tzinfo is None:
        raise SignalInputError(f"{what}: {value!r} ohne Zeitzone - UTC-Zeitstempel erwartet.")
    return ts.tz_convert("UTC")


def _finite(value: object, what: str, *, minimum: float | None = None) -> float:
    """Finite float (optionally ≥ ``minimum``).

    Raises:
        SignalInputError: missing, not numeric, NaN/inf or below ``minimum``.
    """
    if value is None or isinstance(value, bool):
        raise SignalInputError(f"{what}: fehlt oder ungültig ({value!r}).")
    try:
        number = float(cast(Any, value))
    except (TypeError, ValueError):
        raise SignalInputError(f"{what}: {value!r} ist keine Zahl.") from None
    if not math.isfinite(number):
        raise SignalInputError(f"{what}: {value!r} nicht endlich.")
    if minimum is not None and number < minimum:
        raise SignalInputError(f"{what}: {number} < {minimum}.")
    return number


# ---------------------------------------------------------------------------------------------------------------------
# TradeSignal
# ---------------------------------------------------------------------------------------------------------------------
def _signal_id(trigger: str, event_ref: str | None, action: str, instrument: str, timestamp: str) -> str:
    raw = f"{trigger}|{event_ref or ''}|{action}|{instrument}|{timestamp}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class TradeSignal:
    """One engine decision (paper / alert only - never an order).

    ``timestamp`` is the decision time (ISO-8601 UTC); ``volume_mwh`` the affected energy of the triggering event (not an
    order size); ``confidence_score`` a deterministic, uncalibrated score in [0, 1] - not a probability;
    ``risk_gated`` = a risk gate blocks acting on the signal. ``event_ref`` identifies the triggering event
    (REMIT ``source:messageId``, AIS ``terminal:vessel``, storage ``sti:<regime>``); ``signal_id`` is derived.
    """

    timestamp: str
    target_instrument: str
    action: Action
    volume_mwh: float
    confidence_score: float
    trigger_source: TriggerSource
    reasoning: str
    risk_gated: bool
    event_ref: str | None = None
    signal_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, str):
            raise SignalInputError(f"TradeSignal.timestamp {self.timestamp!r}: ISO-UTC-String erwartet.")
        _utc(self.timestamp, "TradeSignal.timestamp")                       # parsable and timezone-aware
        if pd.Timestamp(self.timestamp).utcoffset() != pd.Timedelta(0):
            raise SignalInputError(f"TradeSignal.timestamp {self.timestamp!r}: Offset ≠ UTC.")
        if self.action not in ACTIONS:
            raise SignalInputError(f"TradeSignal.action {self.action!r} ∉ {ACTIONS}.")
        if self.trigger_source not in TRIGGER_SOURCES:
            raise SignalInputError(f"TradeSignal.trigger_source {self.trigger_source!r} ∉ {TRIGGER_SOURCES}.")
        if self.target_instrument not in INSTRUMENTS:
            raise SignalInputError(f"TradeSignal.target_instrument {self.target_instrument!r} nicht registriert.")
        if not (isinstance(self.volume_mwh, (int, float)) and math.isfinite(self.volume_mwh) and self.volume_mwh >= 0):
            raise SignalInputError(f"TradeSignal.volume_mwh {self.volume_mwh!r} ungültig (endlich, ≥ 0).")
        if not (isinstance(self.confidence_score, (int, float)) and 0.0 <= self.confidence_score <= 1.0):
            raise SignalInputError(f"TradeSignal.confidence_score {self.confidence_score!r} ∉ [0, 1].")
        if not isinstance(self.risk_gated, bool):
            raise SignalInputError("TradeSignal.risk_gated muss bool sein.")
        if not isinstance(self.reasoning, str) or not self.reasoning.strip():
            raise SignalInputError("TradeSignal.reasoning leer.")
        if not self.signal_id:
            object.__setattr__(self, "signal_id", _signal_id(self.trigger_source, self.event_ref, self.action,
                                                             self.target_instrument, self.timestamp))

    @property
    def is_directional(self) -> bool:
        return self.action != NEUTRAL

    def to_record(self) -> dict[str, Any]:
        """JSON-serialisable record of the signal log (with the engine version that produced it)."""
        return {**asdict(self), "engine_spec": SPEC.version}

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> TradeSignal:
        """Inverse of :meth:`to_record` (extra keys such as ``engine_spec`` are ignored).

        Raises:
            SignalLogError: missing or invalid fields.
        """
        try:
            return cls(
                timestamp=str(record["timestamp"]), target_instrument=str(record["target_instrument"]),
                action=cast(Action, record["action"]), volume_mwh=float(record["volume_mwh"]),
                confidence_score=float(record["confidence_score"]),
                trigger_source=cast(TriggerSource, record["trigger_source"]), reasoning=str(record["reasoning"]),
                risk_gated=record["risk_gated"], event_ref=record.get("event_ref"),
                signal_id=str(record.get("signal_id") or ""))
        except (KeyError, TypeError, ValueError) as exc:
            raise SignalLogError(f"Ungültiger Signal-Record: {type(exc).__name__}: {exc}") from None


# ---------------------------------------------------------------------------------------------------------------------
# Outage normalisation (primary REMIT record or flat dict)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class OutageEvent:
    """One outage message version, normalised for the fast path."""

    event_key: str                  # stable across versions (``source:messageId`` or the flat ``event_id``)
    version: int
    status: str                     # active | dismissed
    unplanned: bool
    asset_class: str                # power_plant | gas_supply | other
    fuel: str | None                # plant type / fuel label (descriptive)
    zone: str | None                # bidding zone (power); None if unknown or ambiguous
    country: str | None
    unit_name: str | None
    peak_unavailable_mw: float      # maximum *concurrent* unavailable capacity
    energy_mwh: float               # Σ unavailable MW × hours over the announced window
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp
    published_at_utc: pd.Timestamp
    source: str

    @property
    def duration_h(self) -> float:
        return float((self.end_utc - self.start_utc) / pd.Timedelta(hours=1))


def _concurrent_peak(intervals: Sequence[tuple[pd.Timestamp, pd.Timestamp, float]]) -> float:
    """Maximum of the summed step function of ``(start, end, MW)`` intervals (end exclusive)."""
    edges: list[tuple[pd.Timestamp, int, float]] = []
    for start, end, mw in intervals:
        edges.append((start, 1, mw))
        edges.append((end, 0, -mw))      # at equal stamps the end (0) sorts before the start (1)
    level = peak = 0.0
    for _, _, delta in sorted(edges, key=lambda e: (e[0], e[1])):
        level += delta
        peak = max(peak, level)
    return peak


def _from_primary_record(record: Mapping[str, Any]) -> OutageEvent:
    try:
        message = PrimaryUmmMessage.from_record(record)
    except (PrimaryDataError, PrimaryRecordError) as exc:
        raise SignalInputError(f"REMIT-Primärrecord ungültig: {exc}") from None
    intervals = [(p.start_utc, p.end_utc, p.unavailable_mw) for u in message.units for p in u.periods]
    zones = {u.bidding_zone for u in message.units}
    countries = {u.country for u in message.units}
    largest = max(message.units, key=lambda u: u.peak_unavailable_mw)
    names = [u.name or u.production_unit_name or u.series_key for u in message.units]
    return OutageEvent(
        event_key=message.key, version=message.version, status=message.event_status,
        unplanned=message.unavailability_type == UNPLANNED,
        asset_class=ASSET_POWER if message.message_type == MESSAGE_TYPE_PRODUCTION else ASSET_OTHER,
        fuel=largest.plant_type, zone=next(iter(zones)) if len(zones) == 1 else None,
        country=next(iter(countries)) if len(countries) == 1 else None,
        unit_name=" + ".join(dict.fromkeys(n for n in names if n)) or None,
        peak_unavailable_mw=_concurrent_peak(intervals),
        energy_mwh=sum(mw * (end - start) / pd.Timedelta(hours=1) for start, end, mw in intervals),
        start_utc=min(i[0] for i in intervals), end_utc=max(i[1] for i in intervals),
        published_at_utc=message.publication_timestamp_primary.tz_convert("UTC"), source=message.source)


def _from_flat(raw: Mapping[str, Any]) -> OutageEvent:
    event_id = raw.get("event_id")
    if not isinstance(event_id, str) or not event_id.strip():
        raise SignalInputError("Ausfall: event_id fehlt.")
    status_text = str(raw.get("status", "")).strip().lower()
    if status_text not in _STATUS_WORDS:
        raise SignalInputError(f"Ausfall {event_id}: Status {raw.get('status')!r} unbekannt (Active | Dismissed).")
    kind = str(raw.get("unavailability_type", "")).strip().lower()
    if kind not in ("unplanned", "planned"):
        raise SignalInputError(f"Ausfall {event_id}: unavailability_type {raw.get('unavailability_type')!r} "
                               "(unplanned | planned).")
    asset_class = str(raw.get("asset_class", ASSET_POWER)).strip().lower()
    if asset_class not in ASSET_CLASSES:
        raise SignalInputError(f"Ausfall {event_id}: asset_class {asset_class!r} ∉ {sorted(ASSET_CLASSES)}.")
    capacity_key = "capacity_mw" if "capacity_mw" in raw else "unavailable_mw"
    capacity = _finite(raw.get(capacity_key), f"Ausfall {event_id}: capacity_mw", minimum=0.0)
    start = _utc(raw.get("start_utc"), f"Ausfall {event_id}: start_utc")
    end = _utc(raw.get("end_utc"), f"Ausfall {event_id}: end_utc")
    if not end > start:
        raise SignalInputError(f"Ausfall {event_id}: end_utc ≤ start_utc.")
    version = raw.get("version", 1)
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise SignalInputError(f"Ausfall {event_id}: version {version!r} ungültig.")
    fuel = raw.get("fuel") or raw.get("psr_type")
    if isinstance(fuel, str) and fuel in PSR_TYPES:
        fuel = PSR_TYPES[fuel][1]
    zone = raw.get("bidding_zone")
    country = raw.get("country")
    return OutageEvent(
        event_key=event_id.strip(), version=version, status=_STATUS_WORDS[status_text], unplanned=kind == "unplanned",
        asset_class=asset_class, fuel=str(fuel) if fuel else None, zone=str(zone) if zone else None,
        country=str(country).upper() if country else None,
        unit_name=str(raw["unit_name"]) if raw.get("unit_name") else None, peak_unavailable_mw=capacity,
        energy_mwh=capacity * float((end - start) / pd.Timedelta(hours=1)), start_utc=start, end_utc=end,
        published_at_utc=_utc(raw.get("published_at_utc"), f"Ausfall {event_id}: published_at_utc"),
        source=str(raw.get("source", "manual")))


def normalize_outage_event(raw: Mapping[str, Any]) -> OutageEvent:
    """Primary REMIT record (has ``schema_version`` and ``units``) or flat outage dict → :class:`OutageEvent`.

    Flat dict keys: ``event_id`` (stable across versions), ``version`` (default 1), ``status`` (Active | Dismissed),
    ``unavailability_type`` (unplanned | planned), ``asset_class`` (power_plant [default] | gas_supply),
    ``capacity_mw`` (alias ``unavailable_mw``), ``start_utc``, ``end_utc``, ``published_at_utc`` (tz-aware),
    ``bidding_zone`` (power), ``country`` (gas: GB → NBP), ``fuel`` / ``psr_type``, ``unit_name``, ``source``.

    Raises:
        SignalInputError: anything missing or invalid.
    """
    if not isinstance(raw, Mapping):
        raise SignalInputError(f"Ausfall-Event muss ein dict sein, nicht {type(raw).__name__}.")
    if "schema_version" in raw and "units" in raw:
        return _from_primary_record(raw)
    return _from_flat(raw)


# ---------------------------------------------------------------------------------------------------------------------
# STI
# ---------------------------------------------------------------------------------------------------------------------
def sti_fraction_from_pp(sti_pp: float) -> float:
    """AGSI+ ``sti_pp`` (percentage points of working gas volume) → the engine's fraction."""
    return sti_pp / 100.0


def check_sti(value: float | None) -> float | None:
    """Validated STI fraction; None / NaN → None (unknown).

    Raises:
        SignalInputError: |STI| > 1 - a value in percentage points was passed (use :func:`sti_fraction_from_pp`).
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise SignalInputError(f"STI {value!r} ist keine Zahl.") from None
    if not math.isfinite(number):
        return None
    if abs(number) > 1.0:
        raise SignalInputError(f"STI {number} außerhalb [−1, 1] - Prozentpunkte übergeben? sti_pp / 100 verwenden.")
    return number


def load_current_sti(now: pd.Timestamp | None = None, *, zone: str = SPEC.sti_zone,
                     directory: Path = AGSI_DIR) -> float | None:
    """STI fraction of ``zone`` as of ``now`` (strict as-of with the AGSI+ staleness limit); None if unavailable."""
    at = utc_now() if now is None else _utc(now, "now")
    try:
        frame = load_storage(zone, directory=directory)
    except (AgsiDataError, OSError, ValueError) as exc:
        logger.warning("⚠️  STI nicht verfügbar (%s) - SELL-Signale werden fail-closed gesperrt.", exc)
        return None
    row = storage_asof(frame, pd.DatetimeIndex([at])).iloc[0]
    sti_pp = float(row["sti_pp"])
    if not math.isfinite(sti_pp):
        logger.warning("⚠️  STI %s veraltet oder fehlend zum %s - SELL-Signale werden gesperrt.", zone, iso_utc(at))
        return None
    return sti_fraction_from_pp(sti_pp)


# ---------------------------------------------------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------------------------------------------------
def _fmt_mw(value: float) -> str:
    return f"{value:,.0f} MW"


def _fmt_mwh(value: float) -> str:
    return f"{value:,.0f} MWh"


def _fmt_sti(sti: float | None) -> str:
    return "unbekannt" if sti is None else f"{sti * 100:+.1f} pp"


class EventEngine:
    """Stateful, single-threaded event processor (dedupe, cooldowns, regime state); pure apart from its clock.

    Args:
        spec: frozen specification (default ``SPEC``).
        clock: decision clock (tz-aware UTC); injectable for replays and tests.
        kill_switch: returns True while the emergency kill switch is tripped (default: the flag file).
    """

    def __init__(self, *, spec: EventEngineSpec = SPEC, clock: Callable[[], pd.Timestamp] = utc_now,
                 kill_switch: Callable[[], bool] = EmergencyKillSwitch.is_tripped) -> None:
        spec.check_dependencies()
        self.spec = spec
        self._clock = clock
        self._kill_switch = kill_switch
        self._remit_signalled: OrderedDict[str, str] = OrderedDict()   # event_key → instrument of the BUY
        self._ais_last: dict[str, pd.Timestamp] = {}
        self._regime: str | None = None
        self._last_sti: float | None = None
        self.last_decision: str = ""
        self.last_latency_ms: float = math.nan

    # -- state -----------------------------------------------------------------------------------------------------
    @property
    def regime(self) -> str | None:
        return self._regime

    @property
    def last_sti(self) -> float | None:
        return self._last_sti

    def seed_from_signals(self, signals: Iterable[TradeSignal]) -> None:
        """Restore dedupe / cooldown / regime state from an existing signal log (oldest → newest)."""
        for signal in sorted(signals, key=lambda s: _utc(s.timestamp, "timestamp")):
            ref = signal.event_ref
            if ref is None:
                continue
            if signal.trigger_source == TRIGGER_REMIT:
                if signal.action == BUY:
                    self._remember_remit(ref, signal.target_instrument)
                else:
                    self._remit_signalled.pop(ref, None)
            elif signal.trigger_source == TRIGGER_AIS:
                self._ais_last[ref] = _utc(signal.timestamp, "timestamp")
            elif signal.trigger_source == TRIGGER_STORAGE and ref.startswith("sti:"):
                self._regime = ref.removeprefix("sti:")

    def _remember_remit(self, key: str, instrument: str) -> None:
        self._remit_signalled[key] = instrument
        self._remit_signalled.move_to_end(key)
        while len(self._remit_signalled) > self.spec.remit_seen_capacity:
            self._remit_signalled.popitem(last=False)

    def _now(self) -> pd.Timestamp:
        return _utc(self._clock(), "clock")

    def _skip(self, reason: str) -> None:
        self.last_decision = f"skip: {reason}"
        logger.debug("Kein Signal - %s", reason)

    # -- gates -----------------------------------------------------------------------------------------------------
    def _finalise(self, *, now: pd.Timestamp, action: Action, instrument: str, volume_mwh: float, confidence: float,
                  trigger: TriggerSource, reasoning: str, event_ref: str, sti: float | None) -> TradeSignal:
        """Apply the risk gates and build the signal."""
        gated = False
        notes: list[str] = []
        if action != NEUTRAL:
            if self.spec.kill_switch_gates and self._kill_switch():
                gated = True
                notes.append("Kill-Switch aktiv → keine neue Exposure")
            if action in self.spec.sti_gated_actions:
                deficit = sti is not None and sti < self.spec.sti_deficit_threshold
                unknown = sti is None and self.spec.sti_unknown_gates
                if deficit or unknown:
                    gated = True
                    confidence *= self.spec.sti_gate_confidence_factor
                    why = (f"STI {_fmt_sti(sti)} < {self.spec.sti_deficit_threshold * 100:+.1f} pp (Speicherdefizit)"
                           if deficit else "STI unbekannt (fail-closed wie Defizit)")
                    notes.append(f"{why} → {action} gesperrt, Konfidenz −"
                                 f"{(1 - self.spec.sti_gate_confidence_factor) * 100:.0f} %")
        if notes:
            reasoning = f"{reasoning} | RISK GATE: {'; '.join(notes)}."
        self.last_decision = f"signal: {action} {instrument}" + (" (gated)" if gated else "")
        return TradeSignal(timestamp=iso_utc(now), target_instrument=instrument, action=action,
                           volume_mwh=round(float(volume_mwh), 3), confidence_score=round(min(1.0, confidence), 6),
                           trigger_source=trigger, reasoning=reasoning, risk_gated=gated, event_ref=event_ref)

    # -- REMIT fast path ---------------------------------------------------------------------------------------------
    def _remit_instrument(self, event: OutageEvent) -> str | None:
        if event.asset_class == ASSET_GAS_SUPPLY:
            return self.spec.gas_hub(event.country)
        if event.asset_class == ASSET_POWER:
            return self.spec.power_instrument(event.zone)
        return None

    def process_remit_event(self, outage_event: Mapping[str, Any], current_sti: float | None) -> TradeSignal | None:
        """Fast path for one REMIT message version (see module docstring for the rules).

        Args:
            outage_event: primary REMIT record or flat outage dict (:func:`normalize_outage_event`).
            current_sti: STI as a fraction of working gas volume (−0.172 = −17.2 pp); None = unknown.

        Returns:
            A BUY signal for a qualifying new outage, a NEUTRAL withdrawal for a dismissed signalled outage, else None
            (``last_decision`` says why).

        Raises:
            SignalInputError: malformed event, future publication stamp, STI unit error.
        """
        started = time.perf_counter()
        try:
            return self._process_remit(outage_event, current_sti)
        finally:
            self.last_latency_ms = (time.perf_counter() - started) * 1e3

    def _process_remit(self, outage_event: Mapping[str, Any], current_sti: float | None) -> TradeSignal | None:
        sti = check_sti(current_sti)
        if sti is not None:
            self._last_sti = sti
        event = normalize_outage_event(outage_event)
        now = self._now()
        age_s = float((now - event.published_at_utc) / pd.Timedelta(seconds=1))
        if age_s < -self.spec.remit_max_clock_skew_s:
            raise SignalInputError(f"{event.event_key}@{event.version}: Publikation {iso_utc(event.published_at_utc)} "
                                   f"liegt {-age_s:.0f} s in der Zukunft (Uhr/Parser prüfen).")
        label = (f"{event.unit_name or event.event_key} ({event.fuel or 'unbekannt'}, "
                 f"{event.zone or event.country or 'Zone ?'})")

        if event.status == STATUS_DISMISSED:
            instrument = self._remit_signalled.pop(event.event_key, None)
            if instrument is None:
                self._skip(f"{event.event_key}: zurückgezogen, aber nie signalisiert")
                return None
            return self._finalise(
                now=now, action=NEUTRAL, instrument=instrument, volume_mwh=0.0, confidence=1.0,
                trigger=TRIGGER_REMIT, event_ref=event.event_key, sti=sti,
                reasoning=f"REMIT-Meldung zurückgezogen: {label}, Version {event.version} publiziert "
                          f"{iso_utc(event.published_at_utc)} → früheres BUY-Signal auf {instrument} hinfällig.")
        if not event.unplanned:
            self._skip(f"{event.event_key}: geplant (bekannt, keine News)")
            return None
        if event.peak_unavailable_mw < self.spec.remit_min_unavailable_mw:
            self._skip(f"{event.event_key}: {_fmt_mw(event.peak_unavailable_mw)} < "
                       f"{_fmt_mw(self.spec.remit_min_unavailable_mw)}")
            return None
        if age_s > self.spec.remit_max_event_age_s:
            self._skip(f"{event.event_key}: Meldung {age_s:.0f} s alt > {self.spec.remit_max_event_age_s:.0f} s")
            return None
        if event.event_key in self._remit_signalled:
            self._skip(f"{event.event_key}: Version {event.version} ist ein Update eines signalisierten Ausfalls")
            return None
        instrument = self._remit_instrument(event)
        if instrument is None:
            self._skip(f"{event.event_key}: kein Instrument für {event.asset_class} in {event.zone or 'Zone ?'}")
            return None

        span = self.spec.remit_full_confidence_mw - self.spec.remit_min_unavailable_mw
        size = self.spec.remit_min_size_score + (1 - self.spec.remit_min_size_score) * min(
            1.0, (event.peak_unavailable_mw - self.spec.remit_min_unavailable_mw) / span)
        freshness = min(1.0, 0.5 ** (max(age_s, 0.0) / self.spec.remit_freshness_half_life_s))
        what = "Gasversorgungs-Asset" if event.asset_class == ASSET_GAS_SUPPLY else "Kraftwerk"
        reasoning = (f"REMIT ungeplanter Ausfall aktiv ({what}): {label}, {_fmt_mw(event.peak_unavailable_mw)} × "
                     f"{event.duration_h:,.2f} h = {_fmt_mwh(event.energy_mwh)}; {event.source} v{event.version} "
                     f"publiziert {iso_utc(event.published_at_utc)} (Alter {max(age_s, 0.0):.1f} s) → "
                     f"Angebotsverknappung → BUY {instrument}. Konfidenz = Größe {size:.2f} × Frische {freshness:.2f}.")
        signal = self._finalise(now=now, action=BUY, instrument=instrument, volume_mwh=event.energy_mwh,
                                confidence=size * freshness, trigger=TRIGGER_REMIT, reasoning=reasoning,
                                event_ref=event.event_key, sti=sti)
        self._remember_remit(event.event_key, instrument)
        return signal

    # -- AIS discrepancy ---------------------------------------------------------------------------------------------
    def _vessel_class(self, vessel_class: str | None, loa_m: float | None) -> tuple[VesselClass, str]:
        by_name = {c.name: c for c in VESSEL_CLASSES}
        if vessel_class is not None:
            if vessel_class not in by_name:
                raise SignalInputError(f"Unbekannte Schiffsklasse {vessel_class!r} ∉ {sorted(by_name)}.")
            return by_name[vessel_class], "angegeben"
        cls = vessel_class_for(loa_m)
        if cls is not None:
            return cls, f"LOA {loa_m:.0f} m"
        return by_name[self.spec.ais_default_vessel_class], "Prior (Schiff unbekannt)"

    def process_ais_discrepancy(self, terminal_code: str, draft_delta_m: float, nominated_sendout_mwh: float, *,
                                current_sti: float | None = None, vessel_class: str | None = None,
                                loa_m: float | None = None, vessel_ref: str | int | None = None) -> TradeSignal | None:
        """Draught drop at the berth vs. a still-low official send-out nomination → SELL on the terminal's gas hub.

        Args:
            terminal_code: registered terminal id (``NL_GATE``, ``DE_WHV1``, …).
            draft_delta_m: D_now − D_arrival at the berth (m; negative = discharge).
            nominated_sendout_mwh: current official send-out nomination of the terminal (MWh per hour).
            current_sti: STI fraction for the gate; None = the engine's last known STI (unknown if never set).
            vessel_class / loa_m: class name or length overall for the volume rule (else the registered prior).
            vessel_ref: MMSI / IMO / name - the cooldown key together with the terminal.

        Raises:
            SignalInputError: unknown terminal or class, non-finite inputs, negative nomination, STI unit error.
        """
        started = time.perf_counter()
        try:
            return self._process_ais(terminal_code, draft_delta_m, nominated_sendout_mwh, current_sti=current_sti,
                                     vessel_class=vessel_class, loa_m=loa_m, vessel_ref=vessel_ref)
        finally:
            self.last_latency_ms = (time.perf_counter() - started) * 1e3

    def _process_ais(self, terminal_code: str, draft_delta_m: float, nominated_sendout_mwh: float, *,
                     current_sti: float | None, vessel_class: str | None, loa_m: float | None,
                     vessel_ref: str | int | None) -> TradeSignal | None:
        terminal = TERMINALS_BY_ID.get(terminal_code)
        if terminal is None:
            raise SignalInputError(f"Unbekanntes LNG-Terminal {terminal_code!r} ∉ {sorted(TERMINALS_BY_ID)}.")
        raw_delta = _finite(draft_delta_m, "draft_delta_m")
        nomination = _finite(nominated_sendout_mwh, "nominated_sendout_mwh", minimum=0.0)
        loa = None if loa_m is None else _finite(loa_m, "loa_m", minimum=0.0)
        sti = check_sti(current_sti) if current_sti is not None else self._last_sti
        if current_sti is not None and sti is not None:
            self._last_sti = sti
        resolution = self.spec.ais_draught_resolution_m
        delta = round(round(raw_delta / resolution) * resolution, 6)
        now = self._now()
        if not delta < -self.spec.ais_draft_drop_threshold_m - 1e-9:
            self._skip(f"{terminal_code}: ΔD {delta:+.1f} m - keine Löschung > "
                       f"{self.spec.ais_draft_drop_threshold_m:.1f} m")
            return None
        if nomination >= self.spec.ais_nomination_threshold_mwh_h:
            self._skip(f"{terminal_code}: Nominierung {nomination:,.0f} MWh/h zeigt die Einspeisung bereits")
            return None
        key = f"{terminal_code}:{vessel_ref if vessel_ref is not None else '*'}"
        last = self._ais_last.get(key)
        if last is not None and (now - last) < pd.Timedelta(seconds=self.spec.ais_cooldown_s):
            self._skip(f"{key}: Cooldown bis {iso_utc(last + pd.Timedelta(seconds=self.spec.ais_cooldown_s))}")
            return None

        cls, class_basis = self._vessel_class(vessel_class, loa)
        fraction = min(1.0, abs(delta) / cls.draught_range_m)
        volume_mwh = lng_m3_to_gwh(fraction * cls.nominal_capacity_m3) * 1_000.0
        gap = 1.0 - nomination / self.spec.ais_nomination_threshold_mwh_h
        instrument = self.spec.gas_hub(terminal.country)
        reasoning = (f"AIS-Diskrepanz {terminal.name} ({terminal.country}): Tiefgang am Kai {delta:+.1f} m "
                     f"(Löschung läuft), offizielle Send-out-Nominierung erst {nomination:,.0f} MWh/h "
                     f"< {self.spec.ais_nomination_threshold_mwh_h:,.0f} MWh/h → Einspeisung vor der offiziellen "
                     f"Datenlage → SELL {instrument}. Volumen {fraction:.0%} × {cls.nominal_capacity_m3:,.0f} m³ LNG "
                     f"(Klasse {cls.name}, {class_basis}) = {_fmt_mwh(volume_mwh)}. "
                     f"Konfidenz = Löschanteil {fraction:.2f} × (0.5 + 0.5 × Nominierungslücke {gap:.2f}).")
        signal = self._finalise(now=now, action=SELL, instrument=instrument, volume_mwh=volume_mwh,
                                confidence=fraction * (0.5 + 0.5 * gap), trigger=TRIGGER_AIS, reasoning=reasoning,
                                event_ref=key, sti=sti)
        self._ais_last[key] = now
        horizon = now - pd.Timedelta(seconds=self.spec.ais_cooldown_s)
        self._ais_last = {k: t for k, t in self._ais_last.items() if t >= horizon}
        return signal

    # -- storage regime ----------------------------------------------------------------------------------------------
    def regime_of(self, sti: float | None) -> str:
        if sti is None:
            return REGIME_UNKNOWN
        return REGIME_DEFICIT if sti < self.spec.sti_deficit_threshold else REGIME_NORMAL

    def process_storage_regime(self, current_sti: float | None) -> TradeSignal | None:
        """NEUTRAL notice when the STI gate state changes (the first call reports the initial state).

        Raises:
            SignalInputError: STI unit error (|STI| > 1).
        """
        sti = check_sti(current_sti)
        self._last_sti = sti
        state = self.regime_of(sti)
        if state == self._regime:
            self._skip(f"Speicherregime unverändert ({state})")
            return None
        previous, self._regime = self._regime, state
        effect = {REGIME_DEFICIT: "SELL-Signale werden gesperrt (Konfidenz −70 %)",
                  REGIME_NORMAL: "kein Speicher-Gate aktiv",
                  REGIME_UNKNOWN: "SELL-Signale fail-closed gesperrt"}[state]
        reasoning = (f"AGSI+ Speicherregime {previous or 'Start'} → {state}: STI {self.spec.sti_zone} {_fmt_sti(sti)} "
                     f"(Schwelle {self.spec.sti_deficit_threshold * 100:+.1f} pp vs. 5-J-Mittel) → {effect}. "
                     "Hinweis, keine Position.")
        return self._finalise(now=self._now(), action=NEUTRAL, instrument=INSTRUMENT_TTF, volume_mwh=0.0,
                              confidence=0.0 if sti is None else 1.0, trigger=TRIGGER_STORAGE, reasoning=reasoning,
                              event_ref=f"sti:{state}", sti=sti)


# ---------------------------------------------------------------------------------------------------------------------
# Signal log (data/signals_log.json)
# ---------------------------------------------------------------------------------------------------------------------
class SignalLog:
    """JSON signal log ``{"schema_version": 1, "signals": [...]}`` - atomic rewrite under an exclusive file lock.

    Readers (the dashboard) always see a complete file (``os.replace``). A corrupt file is never overwritten: it is
    renamed to ``<name>.corrupt-<UTC>`` and a new log is started (logged as an error).
    """

    def __init__(self, path: Path = SIGNALS_LOG_PATH) -> None:
        self.path = Path(path)

    @property
    def lock_path(self) -> Path:
        return self.path.with_name(self.path.name + ".lock")

    def read_records(self) -> list[dict[str, Any]]:
        """Raw records (empty if the file does not exist).

        Raises:
            SignalLogError: corrupt JSON, unknown schema or wrong structure.
        """
        if not self.path.exists():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SignalLogError(f"{self.path}: kein gültiges JSON ({exc}).") from None
        if not isinstance(payload, dict) or payload.get("schema_version") != SIGNAL_LOG_SCHEMA_VERSION:
            raise SignalLogError(f"{self.path}: unbekanntes Schema "
                                 f"{payload.get('schema_version') if isinstance(payload, dict) else type(payload)}.")
        signals = payload.get("signals")
        if not isinstance(signals, list) or not all(isinstance(r, dict) for r in signals):
            raise SignalLogError(f"{self.path}: 'signals' ist keine Liste von Objekten.")
        return cast(list[dict[str, Any]], signals)

    def read(self) -> list[TradeSignal]:
        """Validated signals, oldest first.

        Raises:
            SignalLogError: see :meth:`read_records`, or an invalid record.
        """
        return [TradeSignal.from_record(r) for r in self.read_records()]

    def append(self, signals: Iterable[TradeSignal]) -> int:
        """Append signals (atomic rewrite).

        Raises:
            OSError: the log or its lock cannot be written - the caller still alerts and logs the signal.
        """
        new = [s.to_record() for s in signals]
        if not new:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                try:
                    existing = self.read_records()
                except SignalLogError as exc:
                    quarantine = self.path.with_name(f"{self.path.name}.corrupt-{utc_now().strftime('%Y%m%dT%H%M%SZ')}")
                    os.replace(self.path, quarantine)
                    logger.error("❌ Signal-Log beschädigt (%s) → nach %s verschoben, neues Log begonnen.", exc,
                                 quarantine.name)
                    existing = []
                payload = {"schema_version": SIGNAL_LOG_SCHEMA_VERSION, "signals": [*existing, *new]}
                tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
                with tmp.open("w", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False, indent=1)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, self.path)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        return len(new)


class SignalSink(Protocol):
    """Anything that delivers a signal (the alert manager); delivery problems are handled inside, never raised."""

    def dispatch(self, signal: TradeSignal) -> object: ...


def publish(signals: Iterable[TradeSignal], *, log: SignalLog | None, sink: SignalSink | None) -> int:
    """Persist, then alert. A failed log write is logged and never suppresses the alert."""
    batch = list(signals)
    if not batch:
        return 0
    if log is not None:
        try:
            log.append(batch)
        except OSError as exc:
            logger.error("❌ Signal-Log %s nicht schreibbar: %s - Alerts werden trotzdem versendet.", log.path, exc)
    for signal in batch:
        logger.info("⚡ %s %s %s conf=%.2f gated=%s | %s", signal.trigger_source, signal.action,
                    signal.target_instrument, signal.confidence_score, signal.risk_gated, signal.signal_id)
        if sink is not None:
            sink.dispatch(signal)
    return len(batch)


# ---------------------------------------------------------------------------------------------------------------------
# Live follower of the primary REMIT log
# ---------------------------------------------------------------------------------------------------------------------
class JsonlFollower:
    """New complete lines of an append-only JSONL file since the previous :meth:`poll` (starts at the end).

    A partial last line stays buffered until its newline arrives; a shrinking file (rotation / rewrite) restarts at 0.
    """

    def __init__(self, path: Path, *, from_start: bool = False) -> None:
        self.path = Path(path)
        self._offset = 0 if from_start or not self.path.exists() else self.path.stat().st_size
        self._buffer = b""

    def poll(self) -> list[dict[str, Any]]:
        """Parsed new records; an unparsable line is logged and skipped.

        Raises:
            OSError: the file exists but cannot be read.
        """
        if not self.path.exists():
            return []
        size = self.path.stat().st_size
        if size < self._offset:
            logger.warning("⚠️  %s ist geschrumpft (%d < %d Bytes) - lese ab Dateianfang.", self.path, size, self._offset)
            self._offset, self._buffer = 0, b""
        with self.path.open("rb") as handle:
            handle.seek(self._offset)
            chunk = handle.read()
        self._offset += len(chunk)
        lines = (self._buffer + chunk).split(b"\n")
        self._buffer = lines.pop()
        out: list[dict[str, Any]] = []
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                logger.error("❌ %s: Zeile nicht lesbar (%s) - übersprungen.", self.path, exc)
                continue
            if isinstance(record, dict):
                out.append(record)
            else:
                logger.error("❌ %s: Zeile ist kein Objekt - übersprungen.", self.path)
        return out


def run_remit_follow(paths: Sequence[Path], engine: EventEngine, *, log: SignalLog | None, sink: SignalSink | None,
                     interval_s: float = 5.0, sti_refresh_s: float = 3_600.0, from_start: bool = False,
                     sti_loader: Callable[[], float | None] = load_current_sti, max_cycles: int | None = None,
                     sleeper: Callable[[float], None] = time.sleep) -> int:
    """24/7 loop: new primary REMIT records → engine → log → alerts; the STI is refreshed every ``sti_refresh_s``.

    Returns the number of signals published (the loop ends only after ``max_cycles`` - tests - or an interrupt).
    """
    followers = [JsonlFollower(p, from_start=from_start) for p in paths]
    published = 0
    sti: float | None = None
    next_sti = 0.0
    cycle = 0
    while max_cycles is None or cycle < max_cycles:
        cycle += 1
        if time.monotonic() >= next_sti:
            try:
                sti = check_sti(sti_loader())
            except SignalInputError as exc:
                logger.error("❌ STI verworfen: %s - SELL-Signale gesperrt.", exc)
                sti = None
            next_sti = time.monotonic() + sti_refresh_s
            notice = engine.process_storage_regime(sti)
            if notice is not None:
                published += publish([notice], log=log, sink=sink)
        for follower in followers:
            try:
                records = follower.poll()
            except OSError as exc:
                logger.error("❌ %s nicht lesbar: %s - nächster Versuch in %.0f s.", follower.path, exc, interval_s)
                continue
            for record in records:
                try:
                    signal = engine.process_remit_event(record, sti)
                except SignalInputError as exc:
                    logger.error("❌ REMIT-Record verworfen: %s", exc)
                    continue
                if signal is not None:
                    published += publish([signal], log=log, sink=sink)
        if max_cycles is None or cycle < max_cycles:
            sleeper(interval_s)
    return published


def replay_decision_time(record: Mapping[str, Any], *, poll_delay_s: float = 60.0) -> pd.Timestamp:
    """When the live loop would have decided a primary record: its measured arrival (``fetched_at_utc``) - except for
    backfill records, whose ``fetched_at_utc`` is the backfill run, not the arrival of the news: publication stamp +
    one poll interval of ``bot-remit-primary``.

    Raises:
        SignalInputError: no usable stamp.
    """
    fetched = record.get("fetched_at_utc")
    if fetched and record.get("channel") != CHANNEL_NORDPOOL_BACKFILL:
        return _utc(fetched, "fetched_at_utc")
    published = _utc(record.get("publication_timestamp_primary"), "publication_timestamp_primary")
    return published + pd.Timedelta(seconds=poll_delay_s)


def replay_remit(path: Path, *, sti: float | None = None, spec: EventEngineSpec = SPEC,
                 poll_delay_s: float = 60.0) -> list[TradeSignal]:
    """Dry run over a primary JSONL log in file order, each record decided at :func:`replay_decision_time` - what the
    live loop would have emitted (kill switch off, constant ``sti``). Descriptive only: nothing is written or sent,
    no price is read."""
    current: list[pd.Timestamp] = [pd.Timestamp("1970-01-01", tz="UTC")]
    engine = EventEngine(spec=spec, clock=lambda: current[0], kill_switch=lambda: False)
    signals: list[TradeSignal] = []
    for record in JsonlFollower(path, from_start=True).poll():
        try:
            current[0] = replay_decision_time(record, poll_delay_s=poll_delay_s)
            signal = engine.process_remit_event(record, sti)
        except SignalInputError as exc:
            logger.warning("Replay: Record verworfen: %s", exc)
            continue
        if signal is not None:
            signals.append(signal)
    return signals


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Module 5 - event-driven signal engine (alert / paper mode).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--follow-remit", action="store_true", help="live: primary REMIT log(s) → signals → alerts")
    mode.add_argument("--replay", type=Path, metavar="JSONL", help="dry run over a primary REMIT log (prints only)")
    mode.add_argument("--sti", action="store_true", help="print the current STI fraction used by the gate")
    mode.add_argument("--verify-spec", action="store_true", help=f"exit {EXIT_SPEC} if the freeze is broken")
    parser.add_argument("--source", choices=[*SOURCES, "all"], default="all")
    parser.add_argument("--interval", type=float, default=5.0, help="poll interval in seconds (follow mode)")
    parser.add_argument("--from-start", action="store_true", help="follow mode: also read the existing log content")
    parser.add_argument("--no-alerts", action="store_true", help="follow mode: log only, no Telegram / webhook")
    parser.add_argument("--signals-log", type=Path, default=SIGNALS_LOG_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.verify_spec:
        problems = verify_spec()
        for problem in problems:
            print(f"❌ {problem}")
        if not problems:
            print(f"✅ {SPEC.version} intakt ({SPEC.sha256()[:12]}…)")
        return EXIT_SPEC if problems else EXIT_OK
    if args.sti:
        sti = load_current_sti()
        print("STI unbekannt" if sti is None else f"STI {SPEC.sti_zone} = {sti:+.4f} ({sti * 100:+.1f} pp)")
        return EXIT_OK
    if args.replay is not None:
        replayed = replay_remit(args.replay, sti=load_current_sti())
        for signal in replayed:
            print(json.dumps(signal.to_record(), ensure_ascii=False))
        counts = pd.Series([f"{s.action} {s.target_instrument}" for s in replayed], dtype="object").value_counts()
        print(f"# {len(replayed)} Signale (Replay, nichts geschrieben/gesendet): "
              + ", ".join(f"{k} × {v}" for k, v in counts.items()), file=sys.stderr)
        return EXIT_OK

    problems = verify_spec()
    if problems:
        for problem in problems:
            logger.error("❌ %s", problem)
        return EXIT_SPEC
    from src.notifications.alert_manager import AlertManager

    log = SignalLog(args.signals_log)
    engine = EventEngine()
    try:
        engine.seed_from_signals(log.read())
    except SignalLogError as exc:
        logger.error("❌ Signal-Log nicht lesbar (%s) - Start ohne Dedupe-Zustand.", exc)
    sources = SOURCES if args.source == "all" else (args.source,)
    paths = [default_primary_log(s) for s in sources]
    logger.info("⚡ Signal-Engine %s (%s) folgt %s", SPEC.version, SPEC.mode, ", ".join(str(p) for p in paths))
    try:
        run_remit_follow(paths, engine, log=log, sink=None if args.no_alerts else AlertManager(),
                         interval_s=args.interval, from_start=args.from_start)
    except KeyboardInterrupt:
        logger.info("Signal-Engine beendet.")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
