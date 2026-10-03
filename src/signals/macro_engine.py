"""Module 6 - macro signal engine: LNG mid-voyage pivots & floating storage → spread TradeSignals (alert / paper).

Branch ``feature/macro-pivot-engine`` (DOCUMENTATION.md §4v). **Alert / paper mode only - no order is routed, no rule
has been tested against prices or returns.** The detector (:mod:`src.macro.pivot_detector`) turns a causal AIS stream
into :class:`~src.macro.pivot_detector.PivotEvent` / :class:`~src.macro.pivot_detector.SlowSteamingEvent`; this module
maps each event to a two-leg spread made of the module-5 :class:`~src.signals.event_engine.TradeSignal` dataclass
(one leg per instrument, both legs share ``event_ref`` = the spread reference, timestamp, confidence and gate state):

=================================  ============================================  =====================================
Event                              Spread (``MacroSpreadSignal.action``)          Reasoning headline
=================================  ============================================  =====================================
Mid-voyage pivot Asia → NW Europe  ``SELL TTF_PROMPT, BUY JKM_PROMPT``            "Global supply reallocation:
                                   (trigger ``MACRO_PIVOT``)                      Mid-voyage pivot to NW Europe
                                                                                  detected"
Floating storage (SOG < 11 kn,     ``SELL TTF_PROMPT, BUY TTF_NEXT_MONTH``        "Floating storage accumulation
> 24 h, offshore, contango)        (trigger ``MACRO_FLOATING_STORAGE``)           detected (SOG < 11kn)"
=================================  ============================================  =====================================

``volume_mwh`` = cargo energy of the carrier's class prior (not an order size). Confidence (uncalibrated, deterministic):
pivot = TARGET share of the window × (0.5 + 0.5 · clip((ETA growth − 6 h) / (24 h − 6 h), 0, 1)); floating storage =
0.5 + 0.5 · clip((duration − 24 h) / (48 h − 24 h), 0, 1).

Risk gates (whole spread, never one leg): kill switch tripped → ``risk_gated``; both spreads contain a SELL TTF leg, so
the module-5 STI gate applies - STI < −0.10 (storage deficit) or unknown → ``risk_gated`` and confidence × 0.3 (same
constants as ``event_engine.SPEC``, asserted in the tests). With EU4 at −17.2 pp (gas day 2026-09-28) every macro
spread would be gated today.

Economic reading - a hypothesis, not a finding (DOCUMENTATION.md §4v): a pivot to Europe is the physical arbitrage that
*closes* a TTF premium over JKM, so SELL TTF / BUY JKM bets on spread compression - but cargoes divert *because* the
spread is already wide, so the AIS pivot may lag the price (reverse causality). Floating storage builds *because* the
curve is in contango; SELL M1 / BUY M+1 bets that the contango widens (glut / tank-top reading), while the carry
arbitrage that floating storage performs tends to narrow it. Both directions are the mission's, frozen here; only a
registered forward test (N ≥ 9) can falsify them.

Logs to ``data/macro_signals_log.json`` (module-5 :class:`~src.signals.event_engine.SignalLog`, records stamped
``macro-engine-v2.2-2026-10-03`` - v2.2 rebinds the unchanged mapping to detector v2.2, DOCUMENTATION.md §4x) - never into ``data/signals_log.json`` (trial N = 8). ``data/dsr_trial_log.json`` is
not touched.

Usage::

    python3 -m src.signals.macro_engine --verify-spec                      # exit 5 if a freeze is broken
    python3 -m src.signals.macro_engine --replay extract.jsonl --fleet-file fleet.txt --curve-file ttf_m1_m2.csv \\
        --sti 0.02                                                          # backtest replay, prints only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd

from src.config import DATA_DIR
from src.data.ais_ship_tracker import AisLogError, AisPosition, AisRecord, AisStatic, read_record_file, record_from_dict
from src.macro.pivot_detector import SPEC as DETECTOR_SPEC
from src.macro.pivot_detector import (
    AnalyzerStats,
    CalendarSpreadQuote,
    LngTrajectoryAnalyzer,
    MacroEvent,
    MacroInputError,
    MacroPivotSpec,
    MacroSpecError,
    PivotEvent,
    SlowSteamingEvent,
)
from src.macro.pivot_detector import verify_spec as verify_detector_spec
from src.risk.kill_switch import EmergencyKillSwitch
from src.signals.event_engine import (
    ACTIONS,
    BUY,
    INSTRUMENT_JKM,
    INSTRUMENT_TTF,
    INSTRUMENT_TTF_NEXT_MONTH,
    INSTRUMENTS,
    NEUTRAL,
    SELL,
    TRIGGER_MACRO_FLOATING,
    TRIGGER_MACRO_PIVOT,
    Action,
    SignalInputError,
    SignalLog,
    SignalLogError,
    SignalSink,
    TradeSignal,
    TriggerSource,
    check_sti,
    iso_utc,
    utc_now,
)

logger = logging.getLogger(__name__)

MACRO_SIGNALS_LOG_PATH: Final[Path] = DATA_DIR / "macro_signals_log.json"
MACRO_TRIGGERS: Final[tuple[TriggerSource, ...]] = (TRIGGER_MACRO_PIVOT, TRIGGER_MACRO_FLOATING)
EXIT_OK: Final[int] = 0
EXIT_INPUT: Final[int] = 2
EXIT_SPEC: Final[int] = 5


class MacroEngineError(RuntimeError):
    """The macro engine specification or its frozen detector dependency changed."""


# ---------------------------------------------------------------------------------------------------------------------
# Frozen specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MacroEngineSpec:
    """Leg mapping, reasoning, confidence and gate constants - hashed and pinned before any return contact."""

    version: str = "macro-engine-v2.2-2026-10-03"
    mode: str = "alert_paper_only"
    pivot_legs: tuple[tuple[str, str], ...] = ((SELL, INSTRUMENT_TTF), (BUY, INSTRUMENT_JKM))
    floating_legs: tuple[tuple[str, str], ...] = ((SELL, INSTRUMENT_TTF), (BUY, INSTRUMENT_TTF_NEXT_MONTH))
    pivot_reasoning: str = "Global supply reallocation: Mid-voyage pivot to NW Europe detected"
    floating_reasoning: str = "Floating storage accumulation detected (SOG < 11kn)"
    pivot_full_growth_h: float = 24.0
    floating_full_duration_h: float = 48.0
    max_event_age_s: float = 3_600.0
    max_clock_skew_s: float = 300.0
    sti_deficit_threshold: float = -0.10
    sti_gate_confidence_factor: float = 0.30
    sti_gated_actions: tuple[str, ...] = (SELL,)
    sti_unknown_gates: bool = True
    kill_switch_gates: bool = True
    seen_capacity: int = 10_000
    detector_spec_sha256: str = "0b2446b45e60f68e192235eacb8c7ba590a12aca76f0cbde355cd07bd1f3e54c"

    def __post_init__(self) -> None:
        for name, legs in (("pivot_legs", self.pivot_legs), ("floating_legs", self.floating_legs)):
            if len(legs) < 2 or len({i for _, i in legs}) != len(legs):
                raise ValueError(f"{name}: mindestens zwei Legs mit verschiedenen Instrumenten.")
            if any(a not in (BUY, SELL) or i not in INSTRUMENTS for a, i in legs):
                raise ValueError(f"{name}: nur BUY/SELL auf registrierten Instrumenten.")
            if {a for a, _ in legs} != {BUY, SELL}:
                raise ValueError(f"{name}: ein Spread braucht BUY- und SELL-Leg.")
        if not (self.pivot_reasoning.strip() and self.floating_reasoning.strip()):
            raise ValueError("Begründungstexte dürfen nicht leer sein.")
        if not (math.isfinite(self.pivot_full_growth_h) and self.pivot_full_growth_h > DETECTOR_SPEC.eta_growth_min_h):
            raise ValueError("pivot_full_growth_h muss über der ETA-Wachstumsschwelle des Detektors liegen.")
        if not (math.isfinite(self.floating_full_duration_h)
                and self.floating_full_duration_h > DETECTOR_SPEC.slow_min_duration_s / 3600.0):
            raise ValueError("floating_full_duration_h muss über der Mindestdauer des Detektors liegen.")
        if not (self.max_event_age_s > 0 and self.max_clock_skew_s >= 0 and self.seen_capacity >= 1):
            raise ValueError("Alter > 0, Uhrenversatz ≥ 0, Kapazität ≥ 1 verlangt.")
        if not (-1.0 < self.sti_deficit_threshold < 0.0 and 0.0 <= self.sti_gate_confidence_factor < 1.0):
            raise ValueError("STI-Gate: Schwelle in (−1, 0), Faktor in [0, 1).")
        if not set(self.sti_gated_actions) <= {BUY, SELL}:
            raise ValueError("sti_gated_actions: nur BUY/SELL.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def check_dependencies(self, detector: MacroPivotSpec = DETECTOR_SPEC) -> None:
        """Fail closed if the detector specification is not the one this engine was frozen with.

        Raises:
            MacroEngineError: detector hash differs, or the floating-storage headline no longer matches its threshold.
        """
        current = detector.sha256()
        if current != self.detector_spec_sha256:
            raise MacroEngineError(f"Pivot-Detektor {current[:12]}… ≠ eingefroren {self.detector_spec_sha256[:12]}… - "
                                   "neue Engine-Version nötig.")
        if f"SOG < {detector.slow_sog_threshold_kn:g}kn" not in self.floating_reasoning:
            raise MacroEngineError("floating_reasoning nennt nicht die SOG-Schwelle des Detektors.")


MACRO_SPEC: Final[MacroEngineSpec] = MacroEngineSpec()
FROZEN_SPEC_SHA256: Final[str] = "c59f94761acc0b4a35185c26db7429a47cceb64f6620f75f1d1897ba4e81168f"


def verify_spec(spec: MacroEngineSpec = MACRO_SPEC) -> list[str]:
    """Problems with the freeze of engine and detector (empty list = intact)."""
    problems: list[str] = []
    if spec.sha256() != FROZEN_SPEC_SHA256:
        problems.append(f"Makro-Engine {spec.sha256()[:12]}… ≠ eingefroren {FROZEN_SPEC_SHA256[:12]}….")
    try:
        spec.check_dependencies()
    except MacroEngineError as exc:
        problems.append(str(exc))
    problems.extend(verify_detector_spec())
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Spread signal
# ---------------------------------------------------------------------------------------------------------------------
def spread_action(legs: Sequence[tuple[str, str]] | Sequence[TradeSignal]) -> str:
    """``"SELL TTF_PROMPT, BUY JKM_PROMPT"`` - the legs in order."""
    parts = [f"{leg.action} {leg.target_instrument}" if isinstance(leg, TradeSignal) else f"{leg[0]} {leg[1]}"
             for leg in legs]
    return ", ".join(parts)


@dataclass(frozen=True, slots=True)
class MacroSpreadSignal:
    """One macro decision = a spread of ≥ 2 :class:`TradeSignal` legs (paper / alert only - never an order)."""

    spread_ref: str
    timestamp: str
    trigger_source: TriggerSource
    legs: tuple[TradeSignal, ...]
    reasoning: str
    confidence_score: float
    risk_gated: bool
    volume_mwh: float

    def __post_init__(self) -> None:
        if len(self.legs) < 2:
            raise SignalInputError("MacroSpreadSignal braucht mindestens zwei Legs.")
        if self.trigger_source not in MACRO_TRIGGERS:
            raise SignalInputError(f"MacroSpreadSignal.trigger_source {self.trigger_source!r} ∉ {MACRO_TRIGGERS}.")
        for leg in self.legs:
            if (leg.event_ref != self.spread_ref or leg.timestamp != self.timestamp
                    or leg.trigger_source != self.trigger_source or leg.risk_gated != self.risk_gated
                    or leg.confidence_score != self.confidence_score or leg.action == NEUTRAL):
                raise SignalInputError(f"Leg {leg.signal_id} passt nicht zum Spread {self.spread_ref}.")

    @property
    def action(self) -> str:
        return spread_action(self.legs)

    def to_record(self) -> dict[str, Any]:
        """JSON-serialisable record (legs stamped with the macro engine version)."""
        return {"spread_ref": self.spread_ref, "timestamp": self.timestamp, "action": self.action,
                "trigger_source": self.trigger_source, "confidence_score": self.confidence_score,
                "risk_gated": self.risk_gated, "volume_mwh": self.volume_mwh, "reasoning": self.reasoning,
                "legs": [leg.to_record(MACRO_SPEC.version) for leg in self.legs], "engine_spec": MACRO_SPEC.version}

    @classmethod
    def from_legs(cls, legs: Sequence[TradeSignal]) -> MacroSpreadSignal:
        """Reassemble a spread from its logged legs (same ``event_ref``, log order).

        Raises:
            SignalInputError: fewer than two legs or inconsistent legs.
        """
        if not legs:
            raise SignalInputError("Keine Legs.")
        first = legs[0]
        if first.event_ref is None:
            raise SignalInputError("Leg ohne event_ref.")
        head, separator, tail = first.reasoning.partition(" (Leg ")
        detail = tail.partition("). ")[2] if separator else ""
        reasoning = f"{head}. {detail}" if detail else head
        return cls(spread_ref=first.event_ref, timestamp=first.timestamp, trigger_source=first.trigger_source,
                   legs=tuple(legs), reasoning=reasoning, confidence_score=first.confidence_score,
                   risk_gated=first.risk_gated, volume_mwh=first.volume_mwh)


def read_spreads(log: SignalLog) -> list[MacroSpreadSignal]:
    """Spreads of a macro signal log, oldest first (legs grouped by ``event_ref``).

    Raises:
        SignalLogError: unreadable log or an inconsistent spread.
    """
    groups: OrderedDict[str, list[TradeSignal]] = OrderedDict()
    for leg in log.read():
        if leg.trigger_source not in MACRO_TRIGGERS or leg.event_ref is None:
            continue
        groups.setdefault(leg.event_ref, []).append(leg)
    try:
        return [MacroSpreadSignal.from_legs(legs) for legs in groups.values()]
    except SignalInputError as exc:
        raise SignalLogError(f"{log.path}: {exc}") from None


# ---------------------------------------------------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------------------------------------------------
def _clip01(value: float) -> float:
    return min(1.0, max(0.0, value))


class MacroSignalEngine:
    """Detector events → gated spread signals; stateful only for dedupe (one spread per event reference).

    Args:
        spec: frozen engine specification.
        clock: decision clock (tz-aware UTC). Live: the wall clock; replay: the receipt time of the triggering report.
        kill_switch: True while the emergency kill switch is tripped.

    Raises:
        MacroEngineError: the detector specification moved.
    """

    def __init__(self, *, spec: MacroEngineSpec = MACRO_SPEC, clock: Callable[[], pd.Timestamp] = utc_now,
                 kill_switch: Callable[[], bool] = EmergencyKillSwitch.is_tripped) -> None:
        spec.check_dependencies()
        self.spec = spec
        self._clock = clock
        self._kill_switch = kill_switch
        self._signalled: OrderedDict[str, None] = OrderedDict()
        self._last_sti: float | None = None
        self.last_decision: str = ""

    def set_sti(self, current_sti: float | None) -> None:
        """STI fraction for later gates (None = unknown → gated, fail-closed).

        Raises:
            SignalInputError: |STI| > 1 (percentage points passed).
        """
        self._last_sti = check_sti(current_sti)

    def seed_from_signals(self, signals: Iterable[TradeSignal]) -> None:
        """Restore the dedupe state from an existing macro signal log."""
        for signal in signals:
            if signal.trigger_source in MACRO_TRIGGERS and signal.event_ref is not None:
                self._remember(signal.event_ref)

    def _remember(self, ref: str) -> None:
        self._signalled[ref] = None
        self._signalled.move_to_end(ref)
        while len(self._signalled) > self.spec.seen_capacity:
            self._signalled.popitem(last=False)

    def _skip(self, reason: str) -> None:
        self.last_decision = f"skip: {reason}"
        logger.debug("Kein Makro-Signal - %s", reason)

    def _now(self) -> pd.Timestamp:
        now = self._clock()
        if not isinstance(now, pd.Timestamp) or now.tzinfo is None:
            raise SignalInputError(f"Uhr liefert {now!r} - tz-aware pd.Timestamp verlangt.")
        return now.tz_convert("UTC")

    def _gates(self, legs: Sequence[tuple[str, str]], confidence: float,
               sti: float | None) -> tuple[bool, float, list[str]]:
        gated, notes = False, []
        if self.spec.kill_switch_gates and self._kill_switch():
            gated = True
            notes.append("Kill-Switch aktiv → keine neue Exposure")
        if any(action in self.spec.sti_gated_actions for action, _ in legs):
            deficit = sti is not None and sti < self.spec.sti_deficit_threshold
            unknown = sti is None and self.spec.sti_unknown_gates
            if deficit or unknown:
                gated = True
                confidence *= self.spec.sti_gate_confidence_factor
                why = (f"STI {sti * 100:+.1f} pp < {self.spec.sti_deficit_threshold * 100:+.1f} pp (Speicherdefizit)"
                       if deficit and sti is not None else "STI unbekannt (fail-closed wie Defizit)")
                notes.append(f"{why} → Spread mit SELL-TTF-Leg gesperrt, Konfidenz −"
                             f"{(1 - self.spec.sti_gate_confidence_factor) * 100:.0f} %")
        return gated, confidence, notes

    def _describe(self, event: MacroEvent) -> tuple[tuple[tuple[str, str], ...], TriggerSource, str, float, str]:
        if isinstance(event, PivotEvent):
            growth_min = DETECTOR_SPEC.eta_growth_min_h
            scale = _clip01((event.eta_growth_h - growth_min) / (self.spec.pivot_full_growth_h - growth_min))
            confidence = event.window_target_share * (0.5 + 0.5 * scale)
            detail = (f"{event.describe()}. Konfidenz = Fenster-Anteil {event.window_target_share:.2f} × "
                      f"(0.5 + 0.5 × ETA-Skala {scale:.2f})")
            return self.spec.pivot_legs, TRIGGER_MACRO_PIVOT, self.spec.pivot_reasoning, confidence, detail
        if isinstance(event, SlowSteamingEvent):
            minimum_h = DETECTOR_SPEC.slow_min_duration_s / 3600.0
            scale = _clip01((event.duration_h - minimum_h) / (self.spec.floating_full_duration_h - minimum_h))
            confidence = 0.5 + 0.5 * scale
            detail = f"{event.describe()}. Konfidenz = 0.5 + 0.5 × Dauer-Skala {scale:.2f}"
            return self.spec.floating_legs, TRIGGER_MACRO_FLOATING, self.spec.floating_reasoning, confidence, detail
        raise SignalInputError(f"Unbekanntes Makro-Event {type(event).__name__}.")

    def process_event(self, event: MacroEvent, *, current_sti: float | None = None) -> MacroSpreadSignal | None:
        """One detector event → a gated spread signal, or None (stale, duplicate; ``last_decision`` says why).

        Args:
            event: :class:`PivotEvent` or :class:`SlowSteamingEvent`.
            current_sti: STI fraction for the gate; None = the engine's last known STI (unknown if never set).

        Raises:
            SignalInputError: unknown event type, event detected in the future (clock), STI unit error.
        """
        sti = check_sti(current_sti) if current_sti is not None else self._last_sti
        if current_sti is not None:
            self._last_sti = sti
        legs, trigger, headline, confidence, detail = self._describe(event)
        now = self._now()
        age_s = (now - event.detected_at_utc).total_seconds()
        if age_s < -self.spec.max_clock_skew_s:
            raise SignalInputError(f"{event.event_ref}: Event {iso_utc(event.detected_at_utc)} liegt {-age_s:.0f} s "
                                   "in der Zukunft (Uhr prüfen).")
        if age_s > self.spec.max_event_age_s:
            self._skip(f"{event.event_ref}: Event {age_s:.0f} s alt > {self.spec.max_event_age_s:.0f} s")
            return None
        ref = event.event_ref
        if ref in self._signalled:
            self._skip(f"{ref}: bereits signalisiert")
            return None
        gated, confidence, notes = self._gates(legs, confidence, sti)
        confidence = round(min(1.0, confidence), 6)
        action_text = spread_action(legs)
        gate_text = f" | RISK GATE: {'; '.join(notes)}." if notes else ""
        timestamp = iso_utc(now)
        volume = round(float(event.vessel.cargo_mwh), 3)
        signals = tuple(
            TradeSignal(timestamp=timestamp, target_instrument=instrument, action=cast(Action, action),
                        volume_mwh=volume, confidence_score=confidence, trigger_source=trigger,
                        reasoning=(f"{headline} → {action_text} (Leg {k}/{len(legs)}: {action} {instrument}). "
                                   f"{detail}{gate_text}"),
                        risk_gated=gated, event_ref=ref)
            for k, (action, instrument) in enumerate(legs, start=1))
        spread = MacroSpreadSignal(spread_ref=ref, timestamp=timestamp, trigger_source=trigger, legs=signals,
                                   reasoning=f"{headline} → {action_text}. {detail}{gate_text}",
                                   confidence_score=confidence, risk_gated=gated, volume_mwh=volume)
        self._remember(ref)
        self.last_decision = f"signal: {action_text}" + (" (gated)" if gated else "")
        return spread


def publish_spreads(spreads: Iterable[MacroSpreadSignal], *, log: SignalLog | None, sink: SignalSink | None) -> int:
    """Persist every leg (stamped with the macro engine version), then alert leg by leg. A failed log write is logged
    and never suppresses the alert. Returns the number of spreads."""
    batch = list(spreads)
    if not batch:
        return 0
    if log is not None:
        try:
            log.append([leg for spread in batch for leg in spread.legs], engine_spec=MACRO_SPEC.version)
        except OSError as exc:
            logger.error("❌ Makro-Signal-Log %s nicht schreibbar: %s - Alerts werden trotzdem versendet.", log.path, exc)
    for spread in batch:
        logger.info("🌐 %s %s conf=%.2f gated=%s | %s", spread.trigger_source, spread.action, spread.confidence_score,
                    spread.risk_gated, spread.spread_ref)
        if sink is not None:
            for leg in spread.legs:
                sink.dispatch(leg)
    return len(batch)


# ---------------------------------------------------------------------------------------------------------------------
# Backtest simulator (causal replay)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SimulationResult:
    """What a replay produced (descriptive only - no price, no return, nothing written)."""

    events: tuple[MacroEvent, ...]
    signals: tuple[MacroSpreadSignal, ...]
    stats: AnalyzerStats


def _parse(records: Iterable[AisRecord | Mapping[str, Any]], stats: AnalyzerStats) -> list[AisRecord]:
    parsed: list[AisRecord] = []
    for raw in records:
        if isinstance(raw, (AisPosition, AisStatic)):
            parsed.append(raw)
        elif isinstance(raw, Mapping):
            try:
                parsed.append(record_from_dict(raw))
            except AisLogError as exc:
                stats.rejected += 1
                logger.error("❌ AIS-Record verworfen: %s", exc)
        else:
            stats.rejected += 1
            logger.error("❌ AIS-Record verworfen: %s ist kein dict.", type(raw).__name__)
    return parsed


def simulate(records: Iterable[AisRecord | Mapping[str, Any]], *, lng_fleet: AbstractSet[int],
             curve_quotes: Iterable[CalendarSpreadQuote] = (), current_sti: float | None = None,
             kill_switch: Callable[[], bool] = lambda: False, until: pd.Timestamp | None = None,
             detector_spec: MacroPivotSpec = DETECTOR_SPEC, spec: MacroEngineSpec = MACRO_SPEC) -> SimulationResult:
    """Causal replay of an AIS record stream through detector and engine - what the live loop would have emitted.

    Records are processed in order of receipt (static before position at equal stamps), each decided at its own
    receipt time; a calendar-spread quote becomes visible once its ``as_of_utc`` ≤ the decision time; records received
    after ``until`` are ignored. Constant STI (None = unknown → every spread gated).

    Raises:
        SignalInputError: STI unit error.
        MacroInputError / MacroSpecError / MacroEngineError: invalid fleet, ``until`` or a broken freeze.
    """
    sti = check_sti(current_sti)
    analyzer = LngTrajectoryAnalyzer(lng_fleet=lng_fleet, spec=detector_spec)
    current: list[pd.Timestamp] = [pd.Timestamp("1970-01-01", tz="UTC")]
    engine = MacroSignalEngine(spec=spec, clock=lambda: current[0], kill_switch=kill_switch)
    stream = _parse(records, analyzer.stats)
    if until is not None:
        limit = until if until.tzinfo is not None else None
        if limit is None:
            raise MacroInputError("until ohne Zeitzone.")
        analyzer.stats.future += sum(1 for r in stream if r.received_at_utc > limit)
        stream = [r for r in stream if r.received_at_utc <= limit]
    stream.sort(key=lambda r: (r.received_at_utc, 0 if isinstance(r, AisStatic) else 1))
    quotes = sorted(curve_quotes, key=lambda q: q.as_of_utc)
    events: list[MacroEvent] = []
    signals: list[MacroSpreadSignal] = []
    next_quote = 0
    for record in stream:
        while next_quote < len(quotes) and quotes[next_quote].as_of_utc <= record.received_at_utc:
            analyzer.update_curve(quotes[next_quote])
            next_quote += 1
        current[0] = record.received_at_utc
        for event in analyzer.ingest(record):
            events.append(event)
            spread = engine.process_event(event, current_sti=sti) if sti is not None else engine.process_event(event)
            if spread is not None:
                signals.append(spread)
    return SimulationResult(tuple(events), tuple(signals), analyzer.stats)


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def load_fleet(path: Path) -> frozenset[int]:
    """MMSIs, one per line (``#`` comments, blank lines ignored).

    Raises:
        MacroInputError: unreadable file or a line that is not a 9-digit MMSI.
    """
    fleet: set[int] = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        text = line.split("#", 1)[0].strip()
        if not text:
            continue
        if not (text.isdigit() and len(text) == 9):
            raise MacroInputError(f"{path}:{number}: {text!r} ist keine 9-stellige MMSI.")
        fleet.add(int(text))
    return frozenset(fleet)


def load_curve(path: Path) -> list[CalendarSpreadQuote]:
    """TTF M1 / M+1 quotes from a CSV with ``as_of_utc,prompt_eur_mwh,next_month_eur_mwh[,source]``.

    Raises:
        MacroInputError: missing columns or an invalid row.
    """
    frame = pd.read_csv(path)
    required = {"as_of_utc", "prompt_eur_mwh", "next_month_eur_mwh"}
    if not required <= set(frame.columns):
        raise MacroInputError(f"{path}: Spalten {sorted(required)} verlangt, gefunden {list(frame.columns)}.")
    quotes: list[CalendarSpreadQuote] = []
    for row in frame.to_dict(orient="records"):
        quotes.append(CalendarSpreadQuote(as_of_utc=pd.Timestamp(str(row["as_of_utc"])),
                                          prompt_eur_mwh=float(row["prompt_eur_mwh"]),
                                          next_month_eur_mwh=float(row["next_month_eur_mwh"]),
                                          source=str(row.get("source") or path.name)))
    return quotes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Module 6 - LNG macro pivot engine (alert / paper mode).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-spec", action="store_true", help=f"exit {EXIT_SPEC} if a freeze is broken")
    mode.add_argument("--replay", type=Path, nargs="+", metavar="JSONL",
                      help="backtest replay over AIS record logs (AisRecord.to_record() lines) - prints only")
    parser.add_argument("--fleet-file", type=Path, help="LNG fleet universe: one MMSI per line (replay)")
    parser.add_argument("--curve-file", type=Path, help="TTF M1/M+1 quotes CSV (replay; without it: no floating events)")
    parser.add_argument("--sti", type=float, default=None, help="constant STI fraction (replay; default unknown → gated)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    problems = verify_spec()
    if args.verify_spec:
        for problem in problems:
            print(f"❌ {problem}")
        if not problems:
            print(f"✅ {MACRO_SPEC.version} + {DETECTOR_SPEC.version} intakt ({MACRO_SPEC.sha256()[:12]}…, "
                  f"{DETECTOR_SPEC.sha256()[:12]}…)")
        return EXIT_SPEC if problems else EXIT_OK
    if problems:
        for problem in problems:
            logger.error("❌ %s", problem)
        return EXIT_SPEC
    if args.fleet_file is None:
        parser.error("--replay verlangt --fleet-file")
    try:
        fleet = load_fleet(args.fleet_file)
        quotes = load_curve(args.curve_file) if args.curve_file is not None else []
        records: list[AisRecord] = []
        for path in args.replay:
            records.extend(read_record_file(path))
        result = simulate(records, lng_fleet=fleet, curve_quotes=quotes, current_sti=args.sti)
    except (OSError, AisLogError, MacroInputError, MacroSpecError, MacroEngineError, SignalInputError,
            ValueError) as exc:
        logger.error("❌ Replay abgebrochen: %s", exc)
        return EXIT_INPUT
    for spread in result.signals:
        print(json.dumps(spread.to_record(), ensure_ascii=False))
    print(f"# {len(result.events)} Event(s), {len(result.signals)} Spread-Signal(e) (Replay, nichts geschrieben/"
          f"gesendet); Statistik: {asdict(result.stats)}", file=sys.stderr)
    return EXIT_OK


__all__ = [
    "ACTIONS", "MACRO_SIGNALS_LOG_PATH", "MACRO_SPEC", "MACRO_TRIGGERS", "MacroEngineError", "MacroEngineSpec",
    "MacroSignalEngine", "MacroSpreadSignal", "SimulationResult", "publish_spreads", "read_spreads", "simulate",
    "spread_action", "verify_spec",
]


if __name__ == "__main__":
    sys.exit(main())
