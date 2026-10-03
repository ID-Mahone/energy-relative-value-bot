"""Module 6 - synthetic end-to-end backtest of the macro pivot engine: S-AIS generator → causal replay → DSR evaluator.

Branch ``feature/macro-pivot-engine`` (DOCUMENTATION.md §4w; detector v2.2 and event study §4x). **Synthetic data, not a registered trial** - nothing is
written to ``data/dsr_trial_log.json``, ``data/signals_log.json`` or ``data/macro_signals_log.json``; N for the DSR is
an argument (default 9 = the hurdle the registered module-6 forward test will face).

Steps
    1. generate (or reuse, hash-verified) ``data/synthetic_s_ais_6m.jsonl.gz`` + manifest (ground truth);
    2. simulate the TTF / JKM market from the ground-truth pivot times; its daily TTF settlements are the
       ``CalendarSpreadQuote`` stream of the detector;
    3. replay the file chronologically through ``LngTrajectoryAnalyzer`` + ``MacroSignalEngine`` (vessel-sharded
       workers, identical to a single replay; cached by data / spec / curve hash);
    4. detection report: recall, latency and false positives against the injected anomalies;
    5. ``BacktestEvaluator``: Sharpe, max drawdown, hit rate, DSR - overall and per trigger; placebo (no injected
       reaction), cost stress (×2, ×4) and a power curve over resampled price paths;
    6. ``EventStudyEvaluator``: CAR of TTF_PROMPT from T0 − 24 h to T0 + 72 h around every signal, per trigger,
       H0: CAR after T0 = 0 - Student t (primary), BMP, bootstrap interval and sign-flip test at the Šidák level for N
       trials; placebo and an event-study power curve on the same price paths as the DSR power curve. The run closes
       with the **Event-Study Significance Report** - the significance test of record for rare shock events.

What the numbers mean: the pivot P&L is injected by construction (the TTF curve is forced down after every pivot), so a
high Sharpe here only shows that the plumbing transports an edge that exists; the informative outputs are the detection
latency (how much of a 72 h reaction the signal still catches), the placebo (the evaluator must find nothing where
nothing was injected), the floating-storage leg (no injected reaction → negative control) and the power curve (how
large a real effect must be for ~5 events in 6 months to pass DSR at N trials). The event study asks the same question
on the event windows only (no flat days, no dilution by the other trigger); its sign-flip floor 2 / 2^N shows how many
events a distribution-free test needs before it can reject at all.

Usage::

    python3 -m scripts.run_macro_backtest                          # full run (≈ 13 M records; workers = CPU count)
    python3 -m scripts.run_macro_backtest --vessels 10 --days 60 --data /tmp/s_ais.jsonl.gz --power-paths 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Final

if __package__ in (None, ""):                                   # ``python3 scripts/run_macro_backtest.py``
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.analytics.dsr_evaluator import (
    VERDICT_FRAGILE,
    VERDICT_INSUFFICIENT,
    VERDICT_NOT_SIGNIFICANT,
    VERDICT_SIGNIFICANT,
    VERDICT_WRONG_SIGN,
    BacktestEvaluator,
    BacktestReport,
    CarTest,
    EvaluatorInputError,
    EvaluatorSpec,
    EventStudyEvaluator,
    EventStudyPowerPoint,
    EventStudyReport,
    EventStudySpec,
    MarketSimSpec,
    PowerPoint,
    SyntheticMarket,
    TriggerEventStudy,
    event_study_power_curve,
    power_curve,
    simulate_gas_market,
)
from src.analytics.macro_replay import (
    DetectedEvent,
    DetectionReport,
    ReplayOrderError,
    ShardEquivalenceError,
    match_detections,
    replay_file,
)
from src.config import DATA_DIR
from src.data.ais_ship_tracker import AisLogError
from src.data.synthetic_ais_generator import (
    DEFAULT_OUTPUT_PATH,
    KIND_PIVOT,
    KIND_SLOW_STEAMING,
    ROUTINGS,
    SyntheticAisError,
    SyntheticAisSpec,
    SyntheticManifest,
    generate,
    load_manifest,
    manifest_path_for,
    verify_data_file,
)
from src.macro.pivot_detector import SPEC as DETECTOR_SPEC
from src.macro.pivot_detector import MacroInputError, MacroSpecError
from src.signals.event_engine import TRIGGER_MACRO_PIVOT, SignalInputError, SignalLogError, TradeSignal
from src.signals.macro_engine import MACRO_SPEC, MacroEngineError, verify_spec

logger = logging.getLogger("macro_backtest")

REPLAY_CACHE_VERSION: Final[str] = "macro-replay-cache-v1"
DEFAULT_REPORT_PATH: Final[Path] = DATA_DIR / "synthetic_macro_backtest_report.json"
DEFAULT_N_TRIALS: Final[int] = 9
DEFAULT_STI: Final[float] = 0.02
POWER_DRIFTS: Final[tuple[float, ...]] = (0.0, -0.02, -0.04, -0.08, -0.12)
COST_MULTIPLIERS: Final[tuple[float, ...]] = (1.0, 2.0, 4.0)
MARKET_PAD_BEFORE: Final[pd.Timedelta] = pd.Timedelta(days=7)
MARKET_PAD_AFTER: Final[pd.Timedelta] = pd.Timedelta(days=14)
EVENT_PATH_HOURS: Final[tuple[float, ...]] = (-24.0, -12.0, 0.0, 12.0, 24.0, 48.0, 72.0)
VERDICT_ICONS: Final[dict[str, str]] = {VERDICT_SIGNIFICANT: "✅", VERDICT_FRAGILE: "⚠️", VERDICT_WRONG_SIGN: "❌",
                                        VERDICT_NOT_SIGNIFICANT: "❌", VERDICT_INSUFFICIENT: "⏸️"}
EXIT_OK: Final[int] = 0
EXIT_INPUT: Final[int] = 2
EXIT_SPEC: Final[int] = 5


# ---------------------------------------------------------------------------------------------------------------------
# Data set
# ---------------------------------------------------------------------------------------------------------------------
def ensure_dataset(path: Path, spec: SyntheticAisSpec, *, regenerate: bool = False) -> SyntheticManifest:
    """Reuse the data set if its manifest carries ``spec`` and its hash verifies; otherwise (re)generate.

    Raises:
        SyntheticAisError: the existing file does not match its manifest (corrupt / edited - pass ``regenerate``).
        OSError: files cannot be written.
    """
    manifest_path = manifest_path_for(path)
    if not regenerate and path.exists() and manifest_path.exists():
        manifest = load_manifest(manifest_path)
        if manifest.spec_sha256 == spec.sha256():
            verify_data_file(path, manifest)
            logger.info("♻️  Datensatz %s wiederverwendet (Spec %s…, %d Positionen, %d Stammdaten)", path,
                        spec.sha256()[:12], manifest.positions, manifest.statics)
            return manifest
        logger.info("Spec des vorhandenen Datensatzes weicht ab → neu erzeugen.")
    logger.info("🛰️  Erzeuge synthetische S-AIS-Historie: %d Carrier × %d Tage, %d s Meldetakt (%s) …",
                spec.n_vessels, spec.duration_days, spec.step_s, spec.routing)
    generate(spec, path)
    return load_manifest(manifest_path)


def build_market(manifest: SyntheticManifest, spec: MarketSimSpec) -> SyntheticMarket:
    """Market over the AIS window (padded: curve history before, exits after), keyed on ground-truth pivots."""
    pivots = [a.start_utc for a in manifest.anomalies_of(KIND_PIVOT)]
    return simulate_gas_market(manifest.spec.start - MARKET_PAD_BEFORE, manifest.spec.end + MARKET_PAD_AFTER, pivots,
                               spec=spec)


# ---------------------------------------------------------------------------------------------------------------------
# Replay (cached)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ReplaySummary:
    detections: tuple[DetectedEvent, ...]
    legs: tuple[TradeSignal, ...]
    stats: dict[str, int]
    records: int
    seconds: float
    workers: int
    cached: bool


def cache_path_for(data_path: Path) -> Path:
    """``x.jsonl.gz`` → ``x.replay.json`` (next to the manifest)."""
    manifest = manifest_path_for(data_path)
    return manifest.with_name(manifest.name.removesuffix(".manifest.json") + ".replay.json")


def replay_key(manifest: SyntheticManifest, market: SyntheticMarket, sti: float | None) -> dict[str, Any]:
    """Everything the replay output depends on."""
    curve = json.dumps([(q.as_of_utc.isoformat(), round(q.prompt_eur_mwh, 9), round(q.next_month_eur_mwh, 9))
                        for q in market.curve], separators=(",", ":"))
    return {"version": REPLAY_CACHE_VERSION, "data_sha256": manifest.data_sha256,
            "detector_sha256": DETECTOR_SPEC.sha256(), "engine_sha256": MACRO_SPEC.sha256(),
            "curve_sha256": hashlib.sha256(curve.encode("utf-8")).hexdigest(), "sti": sti,
            "fleet": sorted(manifest.fleet_mmsis)}


def _detection_record(d: DetectedEvent) -> dict[str, Any]:
    return {"kind": d.kind, "mmsi": d.mmsi, "detected_at_utc": d.detected_at_utc.isoformat(),
            "event_ref": d.event_ref, "onset_utc": None if d.onset_utc is None else d.onset_utc.isoformat()}


def _detection_from(record: dict[str, Any]) -> DetectedEvent:
    onset = record.get("onset_utc")
    return DetectedEvent(str(record["kind"]), int(record["mmsi"]), pd.Timestamp(record["detected_at_utc"]),
                         str(record["event_ref"]), None if onset is None else pd.Timestamp(onset))


def load_cached_replay(path: Path, key: dict[str, Any]) -> ReplaySummary | None:
    """The cached replay if its key matches; None if absent, stale or unreadable (logged)."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("key") != key:
            logger.info("Replay-Cache %s veraltet (Daten / Spec / Kurve / STI geändert).", path.name)
            return None
        return ReplaySummary(detections=tuple(_detection_from(r) for r in payload["detections"]),
                             legs=tuple(TradeSignal.from_record(r) for r in payload["legs"]),
                             stats={str(k): int(v) for k, v in payload["stats"].items()},
                             records=int(payload["records"]), seconds=float(payload["seconds"]),
                             workers=int(payload["workers"]), cached=True)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, SignalLogError) as exc:
        logger.warning("⚠️  Replay-Cache %s unbrauchbar (%s) - neuer Replay.", path.name, exc)
        return None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_replay(data_path: Path, manifest: SyntheticManifest, market: SyntheticMarket, *, sti: float | None,
               workers: int, use_cache: bool = True) -> ReplaySummary:
    """Replay the data set (or reuse the cache).

    Raises:
        ReplayOrderError / ShardEquivalenceError / AisLogError / OSError: see :func:`replay_file`.
    """
    key = replay_key(manifest, market, sti)
    cache = cache_path_for(data_path)
    if use_cache:
        cached = load_cached_replay(cache, key)
        if cached is not None:
            logger.info("♻️  Replay aus Cache %s (%d Records, ursprünglich %.0f s)", cache.name, cached.records,
                        cached.seconds)
            return cached
    logger.info("▶️  Replay: %d Records chronologisch durch LngTrajectoryAnalyzer (%s) + MacroSignalEngine (%s), "
                "%d Worker …", manifest.positions + manifest.statics, DETECTOR_SPEC.version, MACRO_SPEC.version,
                workers)
    result = replay_file(data_path, lng_fleet=manifest.fleet_mmsis, curve_quotes=market.curve, current_sti=sti,
                         workers=workers)
    summary = ReplaySummary(detections=result.detections, legs=result.legs, stats=asdict(result.stats),
                            records=result.records, seconds=result.seconds, workers=workers, cached=False)
    try:
        _write_json(cache, {"key": key, "detections": [_detection_record(d) for d in summary.detections],
                            "legs": [leg.to_record(MACRO_SPEC.version) for leg in summary.legs],
                            "stats": summary.stats, "records": summary.records, "seconds": summary.seconds,
                            "workers": workers, "note": "SYNTHETIC replay cache - not a signal log, not a trial."})
    except OSError as exc:
        logger.warning("⚠️  Replay-Cache nicht schreibbar (%s) - Ergebnis nur im Speicher.", exc)
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------------------------------------
def _fmt(value: float | None, spec: str = "+.2f") -> str:
    return "n/a" if value is None or not math.isfinite(value) else format(value, spec)


def log_detection(report: DetectionReport) -> None:
    logger.info("── Detektion vs. Ground Truth ─────────────────────────────────────────────")
    for outcome in report.outcomes:
        a = outcome.anomaly
        if outcome.detection is None:
            logger.info("  ❌ %-9s MMSI %d  Ereignis %s  → NICHT erkannt", a.anomaly_id, a.mmsi,
                        a.start_utc.strftime("%Y-%m-%d %H:%M"))
        else:
            logger.info("  ✅ %-9s MMSI %d  Ereignis %s  → erkannt %s  (Latenz %5.1f h)", a.anomaly_id, a.mmsi,
                        a.start_utc.strftime("%Y-%m-%d %H:%M"),
                        outcome.detection.detected_at_utc.strftime("%Y-%m-%d %H:%M"), outcome.latency_h or 0.0)
    for kind, label in ((KIND_PIVOT, "Pivot"), (KIND_SLOW_STEAMING, "Slow Steaming")):
        lat = report.latencies_h(kind)
        recall = report.recall(kind)
        logger.info("  %-14s Recall %s | Latenz Median %s h (min %s, max %s)", label,
                    "n/a" if recall is None else f"{recall:.0%}", _fmt(float(np.median(lat)) if lat else math.nan,
                                                                      ".1f"),
                    _fmt(min(lat) if lat else math.nan, ".1f"), _fmt(max(lat) if lat else math.nan, ".1f"))
    logger.info("  False Positives: %d%s", len(report.false_positives),
                "".join(f"\n      {d.kind} MMSI {d.mmsi} @ {d.detected_at_utc}" for d in report.false_positives))


def log_report(title: str, report: BacktestReport) -> None:
    d = report.deflated
    logger.info("── %s %s", title, "─" * max(3, 72 - len(title)))
    logger.info("  Trades %d (übersprungen: %s) | Netto %s %% | Hit-Rate %.0f %% | Max DD %s %%", report.n_trades,
                dict(report.skipped), _fmt(100 * report.total_net_return), 100 * report.hit_rate,
                _fmt(100 * report.max_drawdown))
    logger.info("  Sharpe ann. %s (T = %d Handelstage, Schiefe %s, Kurtosis %s)", _fmt(d.sharpe_annualized),
                d.n_observations, _fmt(d.skewness), _fmt(d.kurtosis, ".1f"))
    logger.info("  DSR %.1f %% (N = %d, SR0 ann. %s, z %s) | PSR(0) %.1f %% | MinTRL(0) %s Tage%s", 100 * d.dsr,
                d.n_trials, _fmt(d.expected_max_sharpe_annualized), _fmt(d.z_score), 100 * d.psr_zero,
                _fmt(d.min_track_record_obs, ".0f"), "  ✅ DSR ≥ 95 %" if d.passes else "  ❌ DSR < 95 %")
    for trigger, stats in report.by_trigger.items():
        logger.info("    %-24s %2d Trades | Hit %3.0f %% | Ø %s bps | Σ %s %% | Sharpe %s", trigger, stats.trades,
                    100 * stats.hit_rate, _fmt(stats.mean_net_bps, "+.0f"), _fmt(100 * stats.total_net_return),
                    _fmt(stats.sharpe_annualized))


def log_power(points: Sequence[PowerPoint], n_trials: int) -> None:
    logger.info("── Power-Kurve (feste Signale, neu gezogene Preispfade, N = %d) ───────────────", n_trials)
    for p in points:
        logger.info("  erzwungene TTF-Drift %+5.1f %% / 72 h → P(DSR ≥ 95 %%) = %5.1f %% | Median-DSR %5.1f %% | "
                    "Median-Sharpe %s  (%d Pfade)", 100 * p.pivot_drift_total, 100 * p.pass_rate, 100 * p.median_dsr,
                    _fmt(p.median_sharpe), p.paths)


def _pct(value: float | None, spec: str = "+.2f") -> str:
    return _fmt(None if value is None else 100.0 * value, spec)


def _car_line(test: CarTest) -> str:
    return (f"CAR̄ {_pct(test.mean_car)} % (Median {_pct(test.median_car)} %, sd {_pct(test.sd_car, '.2f')} %, "
            f"{100 * test.positive_share:.0f} % > 0) | t {_fmt(test.t_stat)} p {_pct(test.p_value, '.3f')} % | "
            f"BMP t {_fmt(test.bmp_t)} p {_pct(test.bmp_p, '.3f')} % | Patell z {_fmt(test.patell_z)} p "
            f"{_pct(test.patell_p, '.3f')} % | Bootstrap-KI(1 − α*) "
            f"[{_pct(test.bootstrap_ci[0])}, {_pct(test.bootstrap_ci[1])}] % | Sign-Flip p "
            f"{_pct(test.sign_flip_p, '.3f')} % (Untergrenze {_pct(test.sign_flip_floor, '.3f')} %)")


def _verdict_line(study: TriggerEventStudy, alpha_adjusted: float) -> str:
    names = {"bmp": "BMP", "bootstrap_ci_excludes_zero": "Bootstrap-KI", "sign_flip": "Sign-Flip"}
    checks = " ".join(f"{names[k]} {'✅' if ok else '❌'}" for k, ok in study.checks.items())
    note = ""
    if study.post is not None and study.post.sign_flip_floor > alpha_adjusted:
        note = (f" - mit {study.post.n_observations} Beobachtungen kann der verteilungsfreie Test nie unter "
                f"{_pct(study.post.sign_flip_floor, '.2f')} % fallen")
    return f"{VERDICT_ICONS.get(study.verdict, '')} {study.verdict}" + (f" (Robustheit: {checks}{note})" if checks else "")


def log_event_study(report: EventStudyReport, placebo: EventStudyReport, power: Sequence[EventStudyPowerPoint],
                    dsr_power: Sequence[PowerPoint]) -> None:
    """The closing Event-Study Significance Report."""
    spec = report.spec
    logger.info("══ Event-Study Significance Report (%s) %s", spec.version, "═" * 40)
    logger.info("  T0 = Signalzeit | Fenster T−%.0f h … T+%.0f h | CAR = Σ abnormale Log-Renditen %s "
                "(Normalrendite-Modell %s, σ aus %d Schätz-Renditen vor T−%.0f h, Ereignisfenster maskiert; überlappende "
                "Fenster = 1 Beobachtung)", spec.pre_window_h, spec.post_window_h, spec.instrument, spec.normal_model,
                spec.estimation_bars, spec.pre_window_h)
    logger.info("  H0: E[CAR(T0, T+%.0f h]] = 0, zweiseitig | α = %.1f %% → Šidák über N = %d Trials: α* = %.3f %% | "
                "Sign-Flip braucht ≥ %d Beobachtungen | übersprungen: %s", spec.post_window_h, 100 * spec.alpha,
                report.n_trials, 100 * report.alpha_adjusted, report.min_events_distribution_free, dict(report.skipped))
    if not report.by_trigger:
        logger.info("  Keine auswertbaren Ereignisse.")
    for trigger, study in report.by_trigger.items():
        direction = {-1: "CAR < 0 (SELL-Leg)", 1: "CAR > 0 (BUY-Leg)"}.get(study.expected_sign, "ohne Richtung")
        logger.info("  ── %s - Hypothese %s: %d Ereignisse, %d Cluster (gated %d)", trigger, direction,
                    len(study.events), study.clusters, study.gated_events)
        hours = list(study.event_hours)
        logger.info("     Ø CAR-Pfad: %s", " | ".join(f"{h:+.0f} h {_pct(study.mean_car_path[hours.index(h)])} %"
                                                     for h in EVENT_PATH_HOURS if h in hours))
        for label, test in (("nach T0", study.post), ("vor T0", study.pre)):
            logger.info("     %-7s %s", label, "< 2 Beobachtungen" if test is None else _car_line(test))
        logger.info("     Urteil: %s", _verdict_line(study, report.alpha_adjusted))
    for trigger, study in placebo.by_trigger.items():
        post = study.post
        logger.info("  Placebo (keine erzwungene Reaktion) %s: CAR̄ %s %% | p %s %% → %s %s", trigger,
                    _pct(None if post is None else post.mean_car), _pct(None if post is None else post.p_value, ".3f"),
                    VERDICT_ICONS.get(study.verdict, ""), study.verdict)
    if power:
        logger.info("  Power %s (gleiche Preispfade wie die DSR-Power-Kurve, N = %d):", power[0].trigger, report.n_trials)
        dsr = {p.pivot_drift_total: p.pass_rate for p in dsr_power}
        for point in power:
            logger.info("    Drift %+5.1f %% / 72 h → P(SIGNIFICANT) %5.1f %% | P(t-Test bei α*) %5.1f %% | P(Patell bei "
                        "α*) %5.1f %% | Median p %s %% | Median CAR̄ %s %% | zum Vergleich P(DSR ≥ 95 %%) %s %%  (%d Pfade)",
                        100 * point.pivot_drift_total, 100 * point.significant_rate, 100 * point.primary_rate,
                        100 * point.patell_rate, _pct(point.median_p, ".2f"), _pct(point.median_mean_car),
                        _pct(dsr.get(point.pivot_drift_total), ".1f"), point.paths)


# ---------------------------------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PipelineResult:
    manifest: SyntheticManifest
    replay: ReplaySummary
    detection: DetectionReport
    main: BacktestReport
    placebo: BacktestReport
    cost_stress: dict[float, BacktestReport]
    power: tuple[PowerPoint, ...]
    event_study: EventStudyReport
    event_study_placebo: EventStudyReport
    event_study_power: tuple[EventStudyPowerPoint, ...]


def run_pipeline(*, data_path: Path, spec: SyntheticAisSpec, market_spec: MarketSimSpec,
                 evaluator_spec: EvaluatorSpec, n_trials: int, sti: float | None, workers: int,
                 power_paths: int, regenerate: bool = False, use_cache: bool = True,
                 event_study_spec: EventStudySpec = EventStudySpec()) -> PipelineResult:
    """Steps 1-6 of the module docstring (logs every stage; the Event-Study Significance Report comes last)."""
    began = time.perf_counter()
    manifest = ensure_dataset(data_path, spec, regenerate=regenerate)
    market = build_market(manifest, market_spec)
    logger.info("📈 Synthetischer Markt %s: %d Bars, %d TTF-Settlements, erzwungene Drift %+.1f %% / %.0f h nach %d "
                "Pivots (Ground Truth)", market_spec.version, len(market.prices), len(market.curve),
                100 * market_spec.pivot_drift_total, market_spec.pivot_drift_hours, len(market.pivot_times))
    replay = run_replay(data_path, manifest, market, sti=sti, workers=workers, use_cache=use_cache)
    logger.info("  Detektor-Statistik: %s", replay.stats)
    detection = match_detections(manifest.anomalies, replay.detections)
    log_detection(detection)

    def evaluate(prices: pd.DataFrame, espec: EvaluatorSpec) -> BacktestReport:
        return BacktestEvaluator(prices, n_trials=n_trials, spec=espec).evaluate(replay.legs)

    main = evaluate(market.prices, evaluator_spec)
    log_report(f"Backtest (Haltedauer {evaluator_spec.holding_h:.0f} h, Kosten ×1)", main)
    placebo_market = build_market(manifest, replace(market_spec, pivot_drift_total=0.0))
    if not np.allclose(placebo_market.calendar_log_spread.to_numpy(), market.calendar_log_spread.to_numpy()):
        raise EvaluatorInputError("Placebo-Markt hat eine andere Kalenderkurve - Signale wären nicht dieselben.")
    placebo = evaluate(placebo_market.prices, evaluator_spec)
    log_report("Placebo (keine erzwungene Reaktion, gleiche Signale)", placebo)
    stress = {m: (main if m == 1.0 else evaluate(market.prices, evaluator_spec.with_cost_multiplier(m)))
              for m in COST_MULTIPLIERS}
    logger.info("── Kosten-Stress ───────────────────────────────────────────────────────────")
    for factor, report in stress.items():
        logger.info("  Kosten ×%.0f: Netto %s %% | Sharpe %s | DSR %.1f %%", factor, _fmt(100 * report.total_net_return),
                    _fmt(report.sharpe_annualized), 100 * report.deflated.dsr)
    power: tuple[PowerPoint, ...] = ()
    if power_paths > 0:
        power = power_curve(replay.legs, manifest.spec.start - MARKET_PAD_BEFORE, manifest.spec.end + MARKET_PAD_AFTER,
                            market.pivot_times, drifts=POWER_DRIFTS, paths=power_paths, n_trials=n_trials,
                            market=market_spec, spec=evaluator_spec)
        log_power(power, n_trials)

    def study(prices: pd.DataFrame) -> EventStudyReport:
        return EventStudyEvaluator(prices, n_trials=n_trials, spec=event_study_spec).evaluate(replay.legs)

    event_study = study(market.prices)
    event_placebo = study(placebo_market.prices)
    event_power: tuple[EventStudyPowerPoint, ...] = ()
    if power_paths > 0:
        event_power = event_study_power_curve(
            replay.legs, manifest.spec.start - MARKET_PAD_BEFORE, manifest.spec.end + MARKET_PAD_AFTER,
            market.pivot_times, drifts=POWER_DRIFTS, paths=power_paths, n_trials=n_trials, trigger=TRIGGER_MACRO_PIVOT,
            market=market_spec, spec=event_study_spec)
    logger.info("⏱️  Pipeline %.1f s (Replay %.1f s%s)", time.perf_counter() - began, replay.seconds,
                ", aus Cache" if replay.cached else "")
    log_event_study(event_study, event_placebo, event_power, power)
    return PipelineResult(manifest, replay, detection, main, placebo, stress, power, event_study, event_placebo,
                          event_power)


def report_payload(result: PipelineResult, *, market_spec: MarketSimSpec, n_trials: int,
                   sti: float | None) -> dict[str, Any]:
    """JSON report (synthetic - flagged as such)."""
    detection = result.detection
    return {
        "note": "SYNTHETIC backtest - plumbing / detection / power test of module 6; not a registered trial, "
                "the persistent DSR trial log is untouched.",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "dataset": {"spec_sha256": result.manifest.spec_sha256, "data_sha256": result.manifest.data_sha256,
                    "positions": result.manifest.positions, "statics": result.manifest.statics},
        "detector": DETECTOR_SPEC.version, "engine": MACRO_SPEC.version, "market": asdict(market_spec),
        "n_trials": n_trials, "sti": sti,
        "replay": {"records": result.replay.records, "seconds": result.replay.seconds,
                   "workers": result.replay.workers, "stats": result.replay.stats},
        "detection": {
            "recall": {k: detection.recall(k) for k in (KIND_PIVOT, KIND_SLOW_STEAMING)},
            "latency_h": {k: detection.latencies_h(k) for k in (KIND_PIVOT, KIND_SLOW_STEAMING)},
            "false_positives": [_detection_record(d) for d in detection.false_positives],
            "outcomes": [{"anomaly": o.anomaly.to_record(), "latency_h": o.latency_h,
                          "detection": None if o.detection is None else _detection_record(o.detection)}
                         for o in detection.outcomes]},
        "backtest": result.main.summary(), "placebo": result.placebo.summary(),
        "cost_stress": {f"x{m:g}": r.summary() for m, r in result.cost_stress.items()},
        "power": [asdict(p) for p in result.power],
        "event_study": {"main": result.event_study.summary(), "placebo": result.event_study_placebo.summary(),
                        "power": [asdict(p) for p in result.event_study_power]},
        "trades": [{"ref": t.ref, "trigger": t.trigger, "signal": t.signal_time.isoformat(),
                    "entry": t.entry_time.isoformat(), "exit": t.exit_time.isoformat(), "truncated": t.truncated,
                    "gross": t.gross_return, "cost": t.cost, "net": t.net_return} for t in result.main.trades],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Module 6 synthetic backtest (S-AIS → macro engine → DSR).")
    parser.add_argument("--data", type=Path, default=DEFAULT_OUTPUT_PATH, help="synthetic S-AIS .jsonl.gz")
    parser.add_argument("--regenerate", action="store_true", help="always regenerate the data set")
    parser.add_argument("--no-cache", action="store_true", help="ignore the replay cache")
    parser.add_argument("--vessels", type=int, default=SyntheticAisSpec().n_vessels)
    parser.add_argument("--days", type=int, default=SyntheticAisSpec().duration_days)
    parser.add_argument("--step-s", type=int, default=SyntheticAisSpec().step_s)
    parser.add_argument("--routing", choices=ROUTINGS, default=SyntheticAisSpec().routing)
    parser.add_argument("--seed", type=int, default=SyntheticAisSpec().seed, help="AIS generator seed")
    parser.add_argument("--pivots", type=int, default=SyntheticAisSpec().n_pivots, help="injected pivots")
    parser.add_argument("--slow-steaming", type=int, default=SyntheticAisSpec().n_slow_steaming,
                        help="injected slow-steaming runs")
    parser.add_argument("--market-seed", type=int, default=MarketSimSpec().seed)
    parser.add_argument("--pivot-drift", type=float, default=MarketSimSpec().pivot_drift_total,
                        help="forced TTF log move per pivot over 72 h (e.g. -0.08)")
    parser.add_argument("--holding-h", type=float, default=EvaluatorSpec().holding_h)
    parser.add_argument("--n-trials", type=int, default=DEFAULT_N_TRIALS, help="N of the DSR (not registered)")
    parser.add_argument("--sti", type=float, default=DEFAULT_STI, help="constant STI fraction (gate input)")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--power-paths", type=int, default=200, help="price paths per drift (0 = skip)")
    parser.add_argument("--alpha", type=float, default=EventStudySpec().alpha,
                        help="family-wise level of the event study (Šidák-adjusted over --n-trials)")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    problems = verify_spec()
    if problems:
        for problem in problems:
            logger.error("❌ %s", problem)
        return EXIT_SPEC
    try:
        spec = SyntheticAisSpec(seed=args.seed, n_vessels=args.vessels, duration_days=args.days, step_s=args.step_s,
                                routing=args.routing, n_pivots=args.pivots, n_slow_steaming=args.slow_steaming)
        market_spec = MarketSimSpec(seed=args.market_seed, pivot_drift_total=args.pivot_drift)
        evaluator_spec = EvaluatorSpec(holding_h=args.holding_h)
        event_study_spec = EventStudySpec(alpha=args.alpha)
        result = run_pipeline(data_path=args.data, spec=spec, market_spec=market_spec, evaluator_spec=evaluator_spec,
                              n_trials=args.n_trials, sti=args.sti, workers=max(1, args.workers),
                              power_paths=args.power_paths, regenerate=args.regenerate,
                              use_cache=not args.no_cache, event_study_spec=event_study_spec)
        _write_json(args.report, report_payload(result, market_spec=market_spec, n_trials=args.n_trials,
                                                sti=args.sti))
    except (SyntheticAisError, EvaluatorInputError, ReplayOrderError, ShardEquivalenceError, AisLogError,
            MacroInputError, MacroSpecError, MacroEngineError, SignalInputError, OSError, ValueError) as exc:
        logger.error("❌ Backtest abgebrochen: %s", exc)
        return EXIT_INPUT
    logger.info("📝 Report: %s (synthetisch - kein Trial, Trial-Log unberührt)", args.report)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
