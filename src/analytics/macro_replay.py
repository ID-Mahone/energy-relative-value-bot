"""Module 6 - streaming causal replay of an AIS record file through the macro pivot engine, sharded by vessel, and the
match of its detections against injected ground truth.

Branch ``feature/macro-pivot-engine`` (DOCUMENTATION.md §4w). :func:`src.signals.macro_engine.simulate` is the
reference replay, but it materialises and sorts every record - impossible for 13 M minute reports. This module runs
the identical loop over a stream that is already in replay order (receipt time, static before position), and checks
that order instead of sorting (fail-closed: :class:`ReplayOrderError`).

Sharding (``workers`` > 1)
--------------------------
The detector keeps state per MMSI; the only cross-vessel couplings are the shared clock (silence eviction after the
48 h horizon), the LRU capacity (5 000 vessels), the as-of curve (read-only) and the engine's dedupe (per event
reference, i.e. per vessel). Each worker replays the records of the MMSIs with ``mmsi % workers == k`` through its own
analyzer (same fleet universe, same curve, same STI) and engine. The result is identical to a single replay iff no
eviction can differ: every worker asserts that no vessel was evicted and that no vessel's receipt gap exceeded half
the memory horizon, and the parent asserts the vessel count is below the LRU capacity - otherwise
:class:`ShardEquivalenceError` (use ``workers=1``). ``tests/test_analytics.py`` pins single = sharded = ``simulate``.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import logging
import multiprocessing
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TextIO

import pandas as pd

from src.data.ais_ship_tracker import AisLogError, AisRecord, AisStatic, record_from_dict
from src.data.synthetic_ais_generator import KIND_PIVOT, KIND_SLOW_STEAMING, InjectedAnomaly
from src.macro.pivot_detector import (
    SPEC as DETECTOR_SPEC,
)
from src.macro.pivot_detector import (
    AnalyzerStats,
    CalendarSpreadQuote,
    LngTrajectoryAnalyzer,
    MacroEvent,
    PivotEvent,
    SlowSteamingEvent,
)
from src.signals.event_engine import TradeSignal
from src.signals.macro_engine import MacroSignalEngine, MacroSpreadSignal

logger = logging.getLogger(__name__)

MATCH_WINDOW_H: Final[float] = 168.0
_MMSI_KEY: Final[str] = '"mmsi": '


class ReplayOrderError(ValueError):
    """The record stream is not in replay order (receipt time, static before position)."""


class ShardEquivalenceError(RuntimeError):
    """A sharded replay could differ from the single replay (eviction, long silence or LRU capacity)."""


# ---------------------------------------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class DetectedEvent:
    """What the detector reported (kind = generator anomaly kind, for matching)."""

    kind: str
    mmsi: int
    detected_at_utc: pd.Timestamp
    event_ref: str
    onset_utc: pd.Timestamp | None

    @classmethod
    def of(cls, event: MacroEvent) -> DetectedEvent:
        if isinstance(event, PivotEvent):
            return cls(KIND_PIVOT, event.mmsi, event.detected_at_utc, event.event_ref, None)
        return cls(KIND_SLOW_STEAMING, event.mmsi, event.detected_at_utc, event.event_ref, event.onset_utc)


@dataclass(frozen=True, slots=True)
class ReplayResult:
    events: tuple[MacroEvent, ...]
    signals: tuple[MacroSpreadSignal, ...]
    stats: AnalyzerStats
    records: int
    seconds: float
    workers: int

    @property
    def legs(self) -> tuple[TradeSignal, ...]:
        return tuple(leg for spread in self.signals for leg in spread.legs)

    @property
    def detections(self) -> tuple[DetectedEvent, ...]:
        return tuple(DetectedEvent.of(e) for e in self.events)


@dataclass(slots=True)
class _StreamOutcome:
    outcomes: list[tuple[tuple[pd.Timestamp, int, int], MacroEvent, MacroSpreadSignal | None]]
    stats: AnalyzerStats
    records: int
    max_gap_s: float
    vessels: int


# ---------------------------------------------------------------------------------------------------------------------
# Single stream (the loop of macro_engine.simulate, without the sort)
# ---------------------------------------------------------------------------------------------------------------------
def _order_key(record: AisRecord) -> tuple[pd.Timestamp, int]:
    return record.received_at_utc, 0 if isinstance(record, AisStatic) else 1


def _replay(records: Iterable[AisRecord], *, lng_fleet: AbstractSet[int], curve_quotes: Sequence[CalendarSpreadQuote],
            current_sti: float | None, kill_switch: Callable[[], bool]) -> _StreamOutcome:
    analyzer = LngTrajectoryAnalyzer(lng_fleet=lng_fleet)
    current: list[pd.Timestamp] = [pd.Timestamp("1970-01-01", tz="UTC")]
    engine = MacroSignalEngine(clock=lambda: current[0], kill_switch=kill_switch)
    quotes = sorted(curve_quotes, key=lambda q: q.as_of_utc)
    outcomes: list[tuple[tuple[pd.Timestamp, int, int], MacroEvent, MacroSpreadSignal | None]] = []
    last_key: tuple[pd.Timestamp, int] | None = None
    last_seen: dict[int, float] = {}
    max_gap = 0.0
    next_quote = n = 0
    for record in records:
        key = _order_key(record)
        if last_key is not None and key < last_key:
            raise ReplayOrderError(f"Record {n + 1} (MMSI {record.mmsi}, {record.received_at_utc}) liegt vor seinem "
                                   "Vorgänger - Strom nicht in Replay-Reihenfolge.")
        last_key = key
        n += 1
        t = record.received_at_utc.timestamp()
        previous = last_seen.get(record.mmsi)
        if previous is not None:
            max_gap = max(max_gap, t - previous)
        last_seen[record.mmsi] = t
        while next_quote < len(quotes) and quotes[next_quote].as_of_utc <= record.received_at_utc:
            analyzer.update_curve(quotes[next_quote])
            next_quote += 1
        current[0] = record.received_at_utc
        for event in analyzer.ingest(record):
            spread = (engine.process_event(event, current_sti=current_sti) if current_sti is not None
                      else engine.process_event(event))
            rank = 0 if isinstance(event, PivotEvent) else 1
            outcomes.append(((event.detected_at_utc, event.mmsi, rank), event, spread))
    return _StreamOutcome(outcomes, analyzer.stats, n, max_gap, len(last_seen))


def replay_stream(records: Iterable[AisRecord], *, lng_fleet: AbstractSet[int],
                  curve_quotes: Sequence[CalendarSpreadQuote] = (), current_sti: float | None = None,
                  kill_switch: Callable[[], bool] = lambda: False) -> ReplayResult:
    """Replay a stream already in replay order - same events and signals as ``macro_engine.simulate`` on it.

    Raises:
        ReplayOrderError: a record precedes its predecessor.
        MacroInputError / MacroSpecError / MacroEngineError / SignalInputError: as ``simulate``.
    """
    began = time.perf_counter()
    out = _replay(records, lng_fleet=lng_fleet, curve_quotes=curve_quotes, current_sti=current_sti,
                  kill_switch=kill_switch)
    return _result([out], time.perf_counter() - began, workers=1)


def _result(parts: Sequence[_StreamOutcome], seconds: float, *, workers: int) -> ReplayResult:
    outcomes = sorted((o for part in parts for o in part.outcomes), key=lambda o: o[0])
    stats = AnalyzerStats()
    for part in parts:
        for name in (f.name for f in dataclasses.fields(AnalyzerStats)):
            setattr(stats, name, getattr(stats, name) + getattr(part.stats, name))
    return ReplayResult(events=tuple(o[1] for o in outcomes),
                        signals=tuple(o[2] for o in outcomes if o[2] is not None), stats=stats,
                        records=sum(p.records for p in parts), seconds=seconds, workers=workers)


# ---------------------------------------------------------------------------------------------------------------------
# File replay, sharded by vessel
# ---------------------------------------------------------------------------------------------------------------------
def _open_text(path: Path) -> TextIO:
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return Path(path).open("r", encoding="utf-8")


def _line_mmsi(line: str, number: int, path: Path) -> int:
    start = line.find(_MMSI_KEY)
    if start < 0:
        raise AisLogError(f"{path.name}: Zeile {number} ohne MMSI.")
    start += len(_MMSI_KEY)
    end = start
    while end < len(line) and line[end].isdigit():
        end += 1
    try:
        return int(line[start:end])
    except ValueError:
        raise AisLogError(f"{path.name}: Zeile {number}: MMSI nicht lesbar.") from None


def iter_shard(path: Path, *, shard: int, shards: int) -> Iterator[AisRecord]:
    """Records of the MMSIs with ``mmsi % shards == shard``, in file order (the MMSI is read before JSON parsing).

    Raises:
        AisLogError: a line without readable MMSI / an invalid record.
        OSError: unreadable file.
    """
    with _open_text(path) as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            if shards > 1 and _line_mmsi(line, number, path) % shards != shard:
                continue
            try:
                yield record_from_dict(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AisLogError(f"{path.name}: Zeile {number} ist kein JSON ({exc}).") from None


@dataclass(frozen=True, slots=True)
class _ShardTask:
    path: str
    shard: int
    shards: int
    fleet: frozenset[int]
    quotes: tuple[CalendarSpreadQuote, ...]
    sti: float | None


def _run_shard(task: _ShardTask) -> _StreamOutcome:
    out = _replay(iter_shard(Path(task.path), shard=task.shard, shards=task.shards), lng_fleet=task.fleet,
                  curve_quotes=task.quotes, current_sti=task.sti, kill_switch=lambda: False)
    logger.info("Shard %d/%d: %d Records, %d Events", task.shard + 1, task.shards, out.records, len(out.outcomes))
    return out


def replay_file(path: Path, *, lng_fleet: AbstractSet[int], curve_quotes: Sequence[CalendarSpreadQuote] = (),
                current_sti: float | None = None, workers: int = 1) -> ReplayResult:
    """Replay an AIS record file (``.jsonl`` / ``.jsonl.gz`` in replay order), optionally sharded by vessel.

    The kill switch is off in a file replay (a backtest has no live kill switch); pass records to
    :func:`replay_stream` for anything else.

    Raises:
        ReplayOrderError: the file is not in replay order.
        ShardEquivalenceError: the sharded result could differ from the single replay.
        AisLogError / OSError: unreadable file or invalid record.
    """
    if workers < 1:
        raise ValueError("workers ≥ 1 verlangt.")
    began = time.perf_counter()
    fleet = frozenset(int(m) for m in lng_fleet)
    tasks = [_ShardTask(str(path), k, workers, fleet, tuple(curve_quotes), current_sti) for k in range(workers)]
    if workers == 1:
        parts = [_run_shard(tasks[0])]
    else:
        context = multiprocessing.get_context("spawn")
        with context.Pool(processes=workers) as pool:
            parts = pool.map(_run_shard, tasks)
        horizon = DETECTOR_SPEC.memory_horizon_s
        vessels = sum(p.vessels for p in parts)
        evicted = sum(p.stats.evicted_stale + p.stats.evicted_capacity for p in parts)
        longest = max(p.max_gap_s for p in parts)
        if evicted or longest > horizon / 2.0 or vessels > DETECTOR_SPEC.memory_max_vessels:
            raise ShardEquivalenceError(
                f"Sharding nicht äquivalent: {evicted} Verdrängungen, längste Meldelücke {longest / 3600:.1f} h "
                f"(Grenze {horizon / 7200:.0f} h), {vessels} Schiffe - workers=1 verwenden.")
    result = _result(parts, time.perf_counter() - began, workers=workers)
    logger.info("Replay: %d Records, %d Events, %d Spreads in %.1f s (%d Worker, %.1f µs/Record)", result.records,
                len(result.events), len(result.signals), result.seconds, workers,
                1e6 * result.seconds / max(result.records, 1))
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Detections vs. ground truth
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class DetectionOutcome:
    anomaly: InjectedAnomaly
    detection: DetectedEvent | None

    @property
    def latency_h(self) -> float | None:
        """Detection time − event time of the anomaly (turn start / slowdown onset), hours."""
        if self.detection is None:
            return None
        return float((self.detection.detected_at_utc - self.anomaly.start_utc) / pd.Timedelta(hours=1))


@dataclass(frozen=True, slots=True)
class DetectionReport:
    outcomes: tuple[DetectionOutcome, ...]
    false_positives: tuple[DetectedEvent, ...]

    def recall(self, kind: str) -> float | None:
        hits = [o.detection is not None for o in self.outcomes if o.anomaly.kind == kind]
        return sum(hits) / len(hits) if hits else None

    def latencies_h(self, kind: str) -> list[float]:
        return [o.latency_h for o in self.outcomes if o.anomaly.kind == kind and o.latency_h is not None]


def match_detections(anomalies: Sequence[InjectedAnomaly], detections: Sequence[DetectedEvent], *,
                     window_h: float = MATCH_WINDOW_H) -> DetectionReport:
    """Each anomaly ↔ the earliest unmatched detection of the same kind and MMSI in [start, start + ``window_h``];
    every unmatched detection is a false positive."""
    used: set[int] = set()
    outcomes: list[DetectionOutcome] = []
    window = pd.Timedelta(hours=window_h)
    for anomaly in sorted(anomalies, key=lambda a: (a.start_utc, a.mmsi)):
        match: DetectionOutcome = DetectionOutcome(anomaly, None)
        for k, detection in sorted(enumerate(detections), key=lambda kd: kd[1].detected_at_utc):
            if k in used or detection.kind != anomaly.kind or detection.mmsi != anomaly.mmsi:
                continue
            if anomaly.start_utc <= detection.detected_at_utc <= anomaly.start_utc + window:
                used.add(k)
                match = DetectionOutcome(anomaly, detection)
                break
        outcomes.append(match)
    false_positives = tuple(d for k, d in enumerate(detections) if k not in used)
    return DetectionReport(tuple(outcomes), false_positives)


__all__ = [
    "MATCH_WINDOW_H", "DetectedEvent", "DetectionOutcome", "DetectionReport", "ReplayOrderError", "ReplayResult",
    "ShardEquivalenceError", "iter_shard", "match_detections", "replay_file", "replay_stream",
]
