"""REMIT UMM event study (intraday): unplanned outages → victim / beneficiary long-short basket - registered trial N = 6.

Chapter 2, module 3, branch ``feature/remit-umm-engine``. The first contact of the REMIT layer (modules 1-2) with
equity returns. Registered as trial **N = 6** of ``data/dsr_trial_log.json`` (prior N = 5 on the research server), run
exactly once with ``--confirm-trial``. The specification ``SPEC`` (``remit-event-v1-2026-09-30``) is hashed, pinned
here (``FROZEN_SPEC_SHA256``) and in ``tests/test_remit_event_study.py``, and committed before the first real run.

Question
--------
Does an unplanned outage (REMIT UMM, ENTSO-E A80 / businessType A54) move its owners (DIRECT VICTIM, short) and the
zone's other flexible producers (INDIRECT BENEFICIARY, long) *after* its publication, within the same session, by more
than the cost of trading it? End-of-day horizons are efficient (paper §4.2-4.4); this tests an intraday impulse.

Data (verified against pinned hashes before use)
------------------------------------------------
* Messages: ``data/remit/backfill`` (``src.data.remit_backfill``; TP vintage 2026-09-30, 34 833 A54 messages, 14
  zones). The historical API serves only the latest revision of an outage, and every message whose latest version
  predates the TP migration carries a batch re-stamp (2025-10-07/08, 2025-11-10) instead of its publication time.
* Zonal load: ENTSO-E A65 actual total load (``src.data.zonal_load_fetcher``) → ``event_metrics.TrailingLoadReference``.
* Prices: Yahoo 1h bars + official daily bars (``src.data.intraday_fetcher``, vintage 2026-09-27) of the 11 stored
  names; benchmark EURO STOXX 50.

Event selection (funnel - every step is counted)
------------------------------------------------
1. Business type A54, status ``new`` (revision 1). Updates carry no known predecessor in the backfill (ΔMW NaN, dropped
   by the mapper rule); revision 1 against 0 gives ΔMW = the announced unavailable capacity.
2. Credible publication stamp: published ≥ ``regime_start_utc`` (2025-11-11, the day after the last batch re-stamp) and
   not on a batch day (UTC day with ≥ 300 messages, ≥ 20 % of them > 30 days after their outage start).
3. Freshness: −168 h ≤ published − outage start ≤ +4 h (announced at most 7 days ahead, or at most 4 h after the unit
   failed; Reg. 543/2013 requires ≤ 1 h - a later TP stamp follows an earlier IIP disclosure and is no news).
4. Grid shock: ΔMW / L_z(τ) > 0.5 %, L_z = mean hourly A65 load over [τ − 365 d, τ), rows published before τ,
   coverage ≥ 90 %.
5. Trading hours: τ (Europe/Berlin) on a weekday in [09:00, 17:30).
6. Exposure mapper ``exposure-v1-2026-09-30`` (frozen): victims (−1, weight = share at τ) and beneficiaries (+1,
   weight = share of the zone's producing flexible MW); ambiguous ownership → no hypothesis.
7. Priced legs: ticker among the 11 stored names, a session on the event day and a full 60-min bar starting at or
   after τ + 5 min (poller interval). VER.VI bars start at hh:55, EDP.LS has no 09:00 bar - each leg enters on its own
   grid; the 17:00-17:30 half bar never serves as entry.

Returns (per leg, bps, same session - never overnight)
------------------------------------------------------
* Entry: open of the entry bar. Exits: ``bar`` = close of the entry bar (one-hour impulse); ``close`` = official
  session close (closing auction, daily bar; the last 1h bar lacks the auction on five venues) - **primary**.
* Abnormal return AR = r − β·r_m; r_m = EURO STOXX 50 over the same clock window (index at the open of its first 1h
  bar starting at or after the time, official index close at the session end); β = OLS of official close-to-close
  total returns over the 60 sessions strictly before the event day (≥ 40 pairs), clipped to [0, 2].
* Basket per event: long leg L = Σ w·AR over beneficiaries, short leg S = Σ w·AR over victims (weights normalised
  within the leg over the priced names); basket = ½·L − ½·S with both legs, else the single signed leg (gross notional
  1). CAR = cumulative abnormal return from the entry to the exit (T+1 bar … close).
* Costs: 5 bps per execution (spread + slippage) × 2 executions = 10 bps per round trip on the gross notional; FTT 0
  (ES/IT/FR tax the net *daily* purchase - an intraday round trip is untaxed; CFD/futures execution). The index hedge
  of the abnormal return is not charged (< 1 bp in futures). Sensitivity 0 / 20 / 45 bps (45 = project reference:
  35 bps spread + 10 bps commission) and the break-even cost.

Inference and verdict (pre-registered)
--------------------------------------
Mean per event and per trading day; t = Newey-West (5 lags) on the day means (the events of one day form one
observation), Wilcoxon on day means. Strategy: daily net return = mean net basket of that day's events, 0 on days
without an event; calendar = sessions of the 11 names from the regime start to the last stored session; Sharpe ×
√252; DSR (Bailey & López de Prado 2014) with N = 6.

PASS ⇔ (a) primary (close) gross day-mean > 0 with t ≥ 1.96; (b) primary mean net per event > 0; (c) victim-short and
beneficiary-long legs each > 0 (gross day-mean); (d) both sub-periods (2025-11-11 → 2026-04-30, 2026-05-01 → end) > 0;
(e) DSR (N = 6) ≥ 95 %; (f) ≥ 50 event days. A PASS qualifies a pre-registered **forward** paper test only (paper
§6.2 - 2024-2026 lies in the consumed holdout of these names), never a live signal. Report-only cells (exit ``bar``,
CAR path, pre-publication placebo and publication gap, shock classes, zone groups, both-leg subset, raw returns) are
BH-adjusted (q = 5 %).

Trial protocol
--------------
Without ``--confirm-trial`` only the pre-flight runs (exit 6): spec hash = pinned, data hashes = pinned, study modules
committed (git), trial log holds exactly ``SPEC.expected_prior_trials`` (5) entries and not this trial, no summary on
disk. It prints the event funnel (counts only - no price is read). With ``--confirm-trial``: study →
``register_trial`` → summary + report → print; a failed registration prints and saves nothing. ``--plumbing K`` runs
the pipeline on K synthetic random-walk price sets on the real bar timestamps (real prices are never used).

Usage::

    python3 -m src.analysis.remit_event_study                        # pre-flight (exit 6) + funnel counts
    python3 -m src.analysis.remit_event_study --plumbing 20          # synthetic prices only
    python3 -m src.analysis.remit_event_study --confirm-trial        # THE trial (once)
    python3 -m src.analysis.remit_event_study --confirm-trial --stale-local-log   # local log copy stale (< 5)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from src.config import DATA_DIR, PROJECT_ROOT
from src.data.intraday_fetcher import DAILY_INTERVAL, HOURLY_INTERVAL, INTRADAY_DIR, load_bars
from src.data.remit_backfill import BACKFILL_DIR, BackfillError, backfill_sha256, load_backfill, publication_audit
from src.data.remit_umm_scraper import UmmEvent
from src.data.zonal_load_fetcher import LOAD_DIR, LoadDataError, load_zonal_load
from src.features import exposure_mapper as em
from src.features.event_metrics import LOAD_OK, LoadReference, TrailingLoadReference, grid_shock_frame
from src.research.dsr_calculator import (
    TRIAL_LOG_PATH,
    TrialLogError,
    calculate_dsr,
    load_trial_log,
    register_trial,
    trial_sr_variance_from_log,
)

logger = logging.getLogger(__name__)

STUDY_TICKERS: Final[tuple[str, ...]] = (
    "RWE.DE", "ENGI.PA", "IBE.MC", "ENEL.MI", "EDP.LS", "VER.VI", "FORTUM.HE", "ELE.MC", "EDPR.LS", "ERG.MI", "SLR.MC",
)
BENCHMARK: Final[str] = "^STOXX50E"
LOCAL_TZ: Final[str] = "Europe/Berlin"
ROLE_VICTIM: Final[str] = em.ROLE_VICTIM
ROLE_BENEFICIARY: Final[str] = em.ROLE_BENEFICIARY
IT_ZONES: Final[tuple[str, ...]] = ("IT_NORD", "IT_CNOR", "IT_CSUD", "IT_SUD", "IT_CALA", "IT_SICI", "IT_SARD")

SUMMARY_PATH: Final[Path] = DATA_DIR / "fundamental" / "remit_event_study_summary.json"
REPORT_PATH: Final[Path] = PROJECT_ROOT / "docs" / "REMIT_EVENT_STUDY_RESULTS.md"
FROZEN_FILES: Final[tuple[str, ...]] = (
    "src/analysis/remit_event_study.py", "src/data/remit_backfill.py", "src/data/zonal_load_fetcher.py",
    "src/features/exposure_mapper.py", "src/features/event_metrics.py", "src/data/plant_ownership_registry.py",
)

EXIT_PASS: Final[int] = 0
EXIT_FAIL: Final[int] = 1
EXIT_DATA: Final[int] = 3
EXIT_SPEC: Final[int] = 4
EXIT_TRIAL_LOG: Final[int] = 5
EXIT_PREFLIGHT_ONLY: Final[int] = 6
EXIT_TRIAL_COUNT: Final[int] = 7
EXIT_CONSUMED: Final[int] = 8

# Set in the commit after the single real run (like ``holdout_trial.HOLDOUT_CONSUMED``); any value blocks a re-run.
TRIAL_CONSUMED: Final[str | None] = "2026-09-30: trial #6 run on 6c70ad3 - FAIL (DSR 0.000); closed, no re-run"

_NS_PER_MINUTE: Final[int] = 60_000_000_000


class RemitStudyError(ValueError):
    """Inputs violate the data contract, the pinned hashes or the causal timing of the study."""


# ---------------------------------------------------------------------------------------------------------------------
# Specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RemitEventSpec:
    """Pre-registered specification (frozen 2026-09-30 before the first run on real equity returns).

    See the module docstring for the meaning of every field; ``sha256()`` is pinned in ``FROZEN_SPEC_SHA256``.
    """

    version: str = "remit-event-v1-2026-09-30"
    trial_number: int = 6
    expected_prior_trials: int = 5
    # frozen inputs
    exposure_spec_sha256: str = "7c05f3a26e41585faa54134b375ac12aaa95867bd0c3d4dc27c8b38e2b02b441"
    registry_sha256: str = em.FROZEN_REGISTRY_SHA256
    backfill_sha256: str = "a20d145ab3eb62fb189b6e100c835223f4628d0ce2bc7c1be0d759cee53308d1"
    load_content_sha256: str = "a51898800d9cfff7fd54bad77677c2946cf779b2043ac93be181d99072456ed4"
    intraday_manifest_sha256: str = "d881c8de780d23ea0243ad7b8aff5801a6812cde968d93659464cf24065644f5"
    # event selection
    business_type: str = "A54"
    event_statuses: tuple[str, ...] = ("new",)
    time_basis: str = "published"
    regime_start_utc: str = "2025-11-11T00:00:00+00:00"
    batch_day_min_messages: int = 300
    batch_day_min_stale_share: float = 0.20
    stale_lag_hours: float = 720.0
    lag_window_hours: tuple[float, float] = (-168.0, 4.0)
    min_delta_load_share: float = 0.005
    load_window_days: int = 365
    load_min_coverage: float = 0.9
    session_open_local: str = "09:00"
    session_close_local: str = "17:30"
    min_entry_latency_minutes: int = 5
    full_bar_minutes: int = 60
    # universe and returns
    tickers: tuple[str, ...] = STUDY_TICKERS
    benchmark: str = BENCHMARK
    primary_exit: str = "close"
    exits: tuple[str, ...] = ("bar", "close")
    path_hours: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
    both_legs_split: float = 0.5
    # costs
    cost_bps_per_execution: float = 5.0
    executions_per_round_trip: int = 2
    ftt_bps: float = 0.0
    sensitivity_round_trip_bps: tuple[float, ...] = (0.0, 20.0, 45.0)
    # market model
    beta_window_sessions: int = 60
    beta_min_obs: int = 40
    beta_bounds: tuple[float, float] = (0.0, 2.0)
    # inference and verdict
    hac_lags: int = 5
    t_critical: float = 1.96
    fdr_q: float = 0.05
    subperiods: tuple[tuple[str, str, str], ...] = (("H1", "2025-11-11", "2026-04-30"), ("H2", "2026-05-01", "2026-12-31"))
    shock_classes: tuple[tuple[str, float, float], ...] = (
        ("0.5-1 %", 0.005, 0.01), ("1-3 %", 0.01, 0.03), (">= 3 %", 0.03, 1e9))
    zone_groups: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("IT", IT_ZONES), ("IBERIA", ("ES", "PT")), ("CENTRAL", ("DE_LU", "AT", "FR", "BE", "FI")))
    min_event_days: int = 50
    dsr_pass_probability: float = 0.95
    trading_days_per_year: int = 252

    def __post_init__(self) -> None:
        if self.trial_number != self.expected_prior_trials + 1:
            raise RemitStudyError("trial_number muss expected_prior_trials + 1 sein.")
        lo, hi = self.lag_window_hours
        if not lo < hi:
            raise RemitStudyError("lag_window_hours: untere Grenze < obere Grenze verlangt.")
        if not (0 < self.min_delta_load_share < 1):
            raise RemitStudyError("min_delta_load_share ∈ (0, 1) verlangt.")
        if not _clock(self.session_open_local) < _clock(self.session_close_local):
            raise RemitStudyError("Sitzungsbeginn < Sitzungsende verlangt.")
        if self.min_entry_latency_minutes < 0 or self.full_bar_minutes <= 0:
            raise RemitStudyError("Latenz ≥ 0 und volle Kerze > 0 min verlangt.")
        if self.primary_exit not in self.exits or not set(self.exits) <= {"bar", "close"}:
            raise RemitStudyError("Exits: bar | close, primärer Exit muss enthalten sein.")
        if self.benchmark in self.tickers:
            raise RemitStudyError("Benchmark darf kein Handelstitel sein.")
        if self.cost_bps_per_execution < 0 or self.executions_per_round_trip < 1 or self.ftt_bps != 0.0:
            raise RemitStudyError("Kosten: ≥ 0 bps je Ausführung, ≥ 1 Ausführung, FTT = 0 (Intraday) registriert.")
        if not self.beta_min_obs <= self.beta_window_sessions:
            raise RemitStudyError("beta_min_obs > beta_window_sessions.")
        if self.both_legs_split != 0.5:
            raise RemitStudyError("Registriert: ½ Long-Bein, ½ Short-Bein.")
        if list(self.path_hours) != sorted(set(self.path_hours)) or self.path_hours[0] != 1:
            raise RemitStudyError("path_hours aufsteigend ab 1.")

    @property
    def round_trip_bps(self) -> float:
        """Primary round-trip cost on the gross notional (bps)."""
        return self.cost_bps_per_execution * self.executions_per_round_trip + self.ftt_bps

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _clock(value: str) -> pd.Timedelta:
    hours, minutes = (int(part) for part in value.split(":"))
    return pd.Timedelta(hours=hours, minutes=minutes)


SPEC: Final[RemitEventSpec] = RemitEventSpec()
FROZEN_SPEC_SHA256: Final[str] = "8953a0fdbc1db4c2368b43aed2b4ae0bbc07e93027ce1e70441c4483c6d772fa"


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StudyInputs:
    """Messages, zonal load and (optionally) the price bars of every study name and the benchmark."""

    events: tuple[UmmEvent, ...]
    load: pd.DataFrame
    hourly: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    daily: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    meta: Mapping[str, Any] = field(default_factory=dict)


def load_content_sha256(load: pd.DataFrame) -> str:
    """Content hash of the zonal load table (independent of the parquet encoding and of the manifest timestamps)."""
    frame = load.loc[:, ["zone", "timestamp_utc", "load_mw", "published_utc"]]
    frame = frame.sort_values(["zone", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
    payload = frame.to_csv(index=False, float_format="%.4f", date_format="%Y-%m-%dT%H:%M:%S%z")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(spec: RemitEventSpec = SPEC, *, with_prices: bool = True, backfill_dir: Path = BACKFILL_DIR,
                load_dir: Path = LOAD_DIR, intraday_dir: Path = INTRADAY_DIR) -> StudyInputs:
    """Checksum-verified inputs. ``with_prices=False`` reads no price file (pre-flight).

    Raises:
        RemitStudyError: a pinned hash differs or an input is missing.
    """
    try:
        events = tuple(load_backfill(backfill_dir))
        got_backfill = backfill_sha256(backfill_dir)
        load = load_zonal_load(directory=load_dir)
    except (BackfillError, LoadDataError, OSError) as exc:
        raise RemitStudyError(f"Eingangsdaten fehlen/defekt: {exc}") from None
    if got_backfill != spec.backfill_sha256:
        raise RemitStudyError(f"Backfill-SHA-256 {got_backfill[:12]}… ≠ Spezifikation {spec.backfill_sha256[:12]}….")
    got_load = load_content_sha256(load)
    if got_load != spec.load_content_sha256:
        raise RemitStudyError(f"Last-Inhaltshash {got_load[:12]}… ≠ Spezifikation {spec.load_content_sha256[:12]}….")
    meta: dict[str, Any] = {"backfill_sha256": got_backfill, "load_content_sha256": got_load}
    hourly: dict[str, pd.DataFrame] = {}
    daily: dict[str, pd.DataFrame] = {}
    if with_prices:
        manifest = intraday_dir / "manifest.json"
        got_intraday = _sha256_file(manifest) if manifest.exists() else "missing"
        if got_intraday != spec.intraday_manifest_sha256:
            raise RemitStudyError(f"Intraday-Manifest {got_intraday[:12]}… ≠ Spezifikation "
                                  f"{spec.intraday_manifest_sha256[:12]}….")
        for name in (*spec.tickers, spec.benchmark):
            hourly[name] = load_bars(name, HOURLY_INTERVAL, directory=intraday_dir)
            daily[name] = load_bars(name, DAILY_INTERVAL, directory=intraday_dir)
        meta["intraday_manifest_sha256"] = got_intraday
    return StudyInputs(events=events, load=load, hourly=hourly, daily=daily, meta=meta)


def load_reference_for(inputs: StudyInputs, spec: RemitEventSpec = SPEC) -> LoadReference:
    """``TrailingLoadReference`` of the registered window and coverage."""
    return TrailingLoadReference(inputs.load, window=pd.Timedelta(days=spec.load_window_days),
                                 min_coverage=spec.load_min_coverage, source="ENTSO-E A65 actual total load")


# ---------------------------------------------------------------------------------------------------------------------
# Event selection (no prices)
# ---------------------------------------------------------------------------------------------------------------------
SELECTION_COLUMNS: Final[tuple[str, ...]] = (
    "event_id", "published_utc", "published_local", "session_day", "zone", "plant_type", "unit_name",
    "outage_start_utc", "lag_hours", "delta_mw", "mean_load_mw", "delta_load_share", "shock_class",
)


def batch_days(events: Sequence[UmmEvent], spec: RemitEventSpec = SPEC) -> set[str]:
    """UTC publication days that carry a batch re-stamp signature (see ``RemitEventSpec``)."""
    audit = publication_audit(events)
    if audit.empty:
        return set()
    grouped = audit.groupby("published_day")
    count = grouped.size()
    stale = grouped["lag_hours"].apply(lambda s: float((s > spec.stale_lag_hours).mean()))
    flagged = count.index[(count >= spec.batch_day_min_messages) & (stale >= spec.batch_day_min_stale_share)]
    return {str(day) for day in flagged}


def _lag_hours(event: UmmEvent) -> float:
    return (event.timestamp_published - event.outage_start_utc) / pd.Timedelta(hours=1)


def shock_class_of(share: float, spec: RemitEventSpec = SPEC) -> str:
    """Registered report class of a load share (``shock_classes``)."""
    for label, lo, hi in spec.shock_classes:
        if lo <= share < hi:
            return label
    return "below"


def select_events(events: Sequence[UmmEvent], load_reference: LoadReference,
                  spec: RemitEventSpec = SPEC) -> tuple[pd.DataFrame, dict[str, int]]:
    """Steps 1-5 of the funnel (module docstring). Returns the selected messages and the funnel counts."""
    funnel: dict[str, int] = {"messages": len(events)}
    step = [e for e in events if e.business_type == spec.business_type and e.event_status.value in spec.event_statuses]
    funnel["a54_new"] = len(step)
    flagged = batch_days(events, spec)
    regime = pd.Timestamp(spec.regime_start_utc)
    # Outages whose latest served version is an update / withdrawal: their first publication is not in the backfill
    # (the API serves only the latest revision) - invisible to the study, counted for the selection-bias record.
    later = [e for e in events if e.business_type == spec.business_type and e.timestamp_published >= regime]
    funnel["regime_latest_is_update"] = sum(1 for e in later if e.event_status.value == "update")
    funnel["regime_latest_is_cancelled_or_withdrawn"] = sum(1 for e in later if e.event_status.removes_outage)
    step = [e for e in step if e.timestamp_published >= regime
            and e.timestamp_published.strftime("%Y-%m-%d") not in flagged]
    funnel["credible_stamp"] = len(step)
    lo, hi = spec.lag_window_hours
    step = [e for e in step if lo <= _lag_hours(e) <= hi]
    funnel["fresh"] = len(step)
    empty = pd.DataFrame(columns=list(SELECTION_COLUMNS))
    if not step:
        funnel.update(load_known=0, shock_above_threshold=0, trading_hours=0)
        return empty, funnel
    by_id = {e.event_id: e for e in step}
    shocks = grid_shock_frame(step, load_reference, basis=spec.time_basis)
    funnel["load_known"] = int((shocks["load_status"] == LOAD_OK).sum())
    share = shocks["delta_load_share"].astype(float)
    shocks = shocks[np.isfinite(share) & (share > spec.min_delta_load_share)]
    funnel["shock_above_threshold"] = len(shocks)
    local = pd.DatetimeIndex(shocks["available_at_utc"]).tz_convert(LOCAL_TZ)
    minutes = local.hour * 60 + local.minute + local.second / 60.0
    open_min = _clock(spec.session_open_local) / pd.Timedelta(minutes=1)
    close_min = _clock(spec.session_close_local) / pd.Timedelta(minutes=1)
    in_hours = (local.weekday < 5) & (minutes >= open_min) & (minutes < close_min)
    shocks = shocks[np.asarray(in_hours)]
    funnel["trading_hours"] = len(shocks)
    if shocks.empty:
        return empty, funnel
    rows = []
    for row in shocks.itertuples(index=False):
        event = by_id[row.event_id]
        tau = pd.Timestamp(row.available_at_utc)
        local_tau = tau.tz_convert(LOCAL_TZ)
        rows.append({
            "event_id": row.event_id, "published_utc": tau, "published_local": local_tau,
            "session_day": pd.Timestamp(local_tau.date()), "zone": row.bidding_zone, "plant_type": row.plant_type,
            "unit_name": row.unit_name, "outage_start_utc": event.outage_start_utc, "lag_hours": _lag_hours(event),
            "delta_mw": float(row.delta_capacity_mw), "mean_load_mw": float(row.mean_load_mw),
            "delta_load_share": float(row.delta_load_share),
            "shock_class": shock_class_of(float(row.delta_load_share), spec),
        })
    frame = pd.DataFrame(rows, columns=list(SELECTION_COLUMNS))
    return frame.sort_values(["published_utc", "event_id"], kind="mergesort").reset_index(drop=True), funnel


def map_selected(selected: pd.DataFrame, events: Sequence[UmmEvent],
                 spec: RemitEventSpec = SPEC) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Step 6-7a: exposure mapper on the selected messages; keeps hypotheses on the study names.

    Raises:
        RemitStudyError: the mapper specification differs from the pinned one.
    """
    if em.SPEC.sha256() != spec.exposure_spec_sha256 or em.SPEC.registry_sha256 != spec.registry_sha256:
        raise RemitStudyError("Exposure-Mapper/Register weichen von der eingefrorenen Spezifikation ab.")
    funnel: dict[str, Any] = {}
    columns = ["event_id", "ticker", "role", "direction", "weight", "share", "attributable_mw", "flags"]
    if selected.empty:
        funnel.update(mapped=0, with_hypothesis=0, with_priced_hypothesis=0, unpriced_hypotheses={})
        return pd.DataFrame(columns=columns), funnel
    by_id = {e.event_id: e for e in events}
    shocks = pd.DataFrame({"event_id": selected["event_id"], "delta_capacity_mw": selected["delta_mw"]})
    hyp = em.map_grid_shocks([by_id[i] for i in selected["event_id"]], shocks, basis=spec.time_basis)
    status = hyp.drop_duplicates("event_id").set_index("event_id")["status"]
    funnel["mapper_status"] = {str(k): int(v) for k, v in status.value_counts().items()}
    funnel["mapped"] = int((status == em.STATUS_MAPPED).sum())
    with_h = hyp[hyp["role"].notna()]
    funnel["with_hypothesis"] = int(with_h["event_id"].nunique())
    priced = with_h[with_h["ticker"].isin(spec.tickers)]
    unpriced = with_h[~with_h["ticker"].isin(spec.tickers)]
    funnel["with_priced_hypothesis"] = int(priced["event_id"].nunique())
    funnel["unpriced_hypotheses"] = {f"{r}:{t}": int(n) for (r, t), n in
                                     unpriced.groupby(["role", "ticker"]).size().items()}
    return priced.loc[:, columns].reset_index(drop=True), funnel


# ---------------------------------------------------------------------------------------------------------------------
# Price points (causal, per leg)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Bars:
    """1h bars of one name as arrays (UTC epoch ns), sorted by start."""

    starts: np.ndarray
    ends: np.ndarray
    opens: np.ndarray
    closes: np.ndarray
    days: np.ndarray


def _bars(hourly: pd.DataFrame) -> _Bars:
    frame = hourly.sort_index(kind="mergesort")
    starts = pd.DatetimeIndex(frame.index)
    if starts.tz is None:
        raise RemitStudyError("1h-Kerzen ohne Zeitzone.")
    return _Bars(starts=starts.tz_convert("UTC").as_unit("ns").asi8.copy(),
                 ends=pd.DatetimeIndex(frame["bar_end"]).tz_convert("UTC").as_unit("ns").asi8.copy(),
                 opens=frame["open"].to_numpy(dtype=float), closes=frame["close"].to_numpy(dtype=float),
                 days=pd.DatetimeIndex(frame["session_date"]).to_numpy(dtype="datetime64[D]"))


def _session(bars: _Bars, day: pd.Timestamp) -> np.ndarray:
    key = np.datetime64(pd.Timestamp(day).date(), "D")
    lo, hi = np.searchsorted(bars.days, key, "left"), np.searchsorted(bars.days, key, "right")
    return np.arange(lo, hi)


def _local_ns(day: pd.Timestamp, clock: str) -> int:
    return int((pd.Timestamp(pd.Timestamp(day).date()).tz_localize(LOCAL_TZ) + _clock(clock)).tz_convert("UTC").value)


def leg_points(bars: _Bars, official_close: float, tau: pd.Timestamp, day: pd.Timestamp,
               spec: RemitEventSpec = SPEC) -> tuple[dict[str, Any] | None, str]:
    """Entry, exits, CAR path and pre-publication window of one name for one message (``None`` + reason if none)."""
    idx = _session(bars, day)
    if idx.size == 0 or not (math.isfinite(official_close) and official_close > 0):
        return None, "no_session"
    tau_ns = int(pd.Timestamp(tau).tz_convert("UTC").value)
    earliest = tau_ns + spec.min_entry_latency_minutes * _NS_PER_MINUTE
    full = (bars.ends[idx] - bars.starts[idx]) == spec.full_bar_minutes * _NS_PER_MINUTE
    candidates = idx[(bars.starts[idx] >= earliest) & full]
    if candidates.size == 0:
        return None, "no_full_entry_bar"
    i = int(candidates[0])
    entry = float(bars.opens[i])
    if not (math.isfinite(entry) and entry > 0 and math.isfinite(bars.closes[i]) and bars.closes[i] > 0):
        return None, "invalid_price"
    session_end = _local_ns(day, spec.session_close_local)
    out: dict[str, Any] = {"entry_ns": int(bars.starts[i]), "entry_price": entry, "bar_end_ns": int(bars.ends[i]),
                           "bar_close": float(bars.closes[i]), "close_official": float(official_close),
                           "session_end_ns": session_end}
    after = idx[idx >= i]
    for h in spec.path_hours:
        t = int(bars.starts[i]) + h * 60 * _NS_PER_MINUTE
        if t >= session_end:
            out[f"path_{h}_price"], out[f"path_{h}_ns"] = float(official_close), session_end
            continue
        done = after[bars.ends[after] <= t]
        j = int(done[-1]) if done.size else i
        out[f"path_{h}_price"], out[f"path_{h}_ns"] = float(bars.closes[j]), int(bars.ends[j])
    before = idx[bars.ends[idx] <= tau_ns]
    if before.size:
        j = int(before[-1])
        out.update(pre_open=float(bars.opens[j]), pre_close=float(bars.closes[j]), pre_start_ns=int(bars.starts[j]),
                   pre_end_ns=int(bars.ends[j]))
    return out, "ok"


def index_price_at(index_bars: _Bars, index_close: float, day: pd.Timestamp, t_ns: int, session_end_ns: int) -> float:
    """Benchmark at ``t``: open of its first 1h bar of the session starting at or after ``t``, else the official
    close (also for every ``t`` at or after the session end)."""
    if t_ns >= session_end_ns:
        return float(index_close)
    idx = _session(index_bars, day)
    later = idx[index_bars.starts[idx] >= t_ns]
    return float(index_bars.opens[int(later[0])]) if later.size else float(index_close)


def rolling_beta(daily: pd.DataFrame, bench_daily: pd.DataFrame, spec: RemitEventSpec = SPEC) -> pd.Series:
    """β per session from official close-to-close total returns of the ``beta_window_sessions`` sessions strictly
    before it (pairwise complete, ≥ ``beta_min_obs``), clipped to ``beta_bounds``."""
    close = daily["close"].astype(float)
    dividend = daily["dividend"].fillna(0.0).astype(float) if "dividend" in daily else 0.0
    r = (close + dividend) / close.shift(1) - 1.0
    bench = bench_daily["close"].astype(float)
    rm = (bench / bench.shift(1) - 1.0).reindex(r.index)
    both = r.notna() & rm.notna()
    y, x = r.where(both), rm.where(both)
    w, m = spec.beta_window_sessions, spec.beta_min_obs
    cov = y.rolling(w, min_periods=m).cov(x)
    var = x.rolling(w, min_periods=m).var()
    beta = (cov / var).where(var > 0).shift(1)
    lo, hi = spec.beta_bounds
    return beta.clip(lo, hi)


def _ret_bps(end: float, start: float) -> float:
    if not (math.isfinite(end) and math.isfinite(start) and start > 0):
        return math.nan
    return 1e4 * (end / start - 1.0)


def leg_frame(priced: pd.DataFrame, selected: pd.DataFrame, inputs: StudyInputs,
              spec: RemitEventSpec = SPEC) -> tuple[pd.DataFrame, dict[str, int]]:
    """Returns of every priced leg (bps): raw and abnormal for both exits, CAR path, pre-window and publication gap."""
    reasons: Counter[str] = Counter()
    if priced.empty:
        return pd.DataFrame(), dict(reasons)
    info = selected.set_index("event_id")
    bench_bars = _bars(inputs.hourly[spec.benchmark])
    bench_daily = inputs.daily[spec.benchmark].copy()
    bench_daily.index = pd.DatetimeIndex(bench_daily.index).normalize()
    bars = {t: _bars(inputs.hourly[t]) for t in sorted(set(priced["ticker"]))}
    daily = {}
    betas = {}
    for t in bars:
        frame = inputs.daily[t].copy()
        frame.index = pd.DatetimeIndex(frame.index).normalize()
        daily[t] = frame
        betas[t] = rolling_beta(frame, bench_daily, spec)
    rows = []
    for hyp in priced.itertuples(index=False):
        ev = info.loc[hyp.event_id]
        day = pd.Timestamp(ev["session_day"])
        close_t = float(daily[hyp.ticker]["close"].get(day, np.nan))
        points, status = leg_points(bars[hyp.ticker], close_t, pd.Timestamp(ev["published_utc"]), day, spec)
        if points is None:
            reasons[status] += 1
            continue
        beta = float(betas[hyp.ticker].get(day, np.nan))
        if not math.isfinite(beta):
            reasons["beta_missing"] += 1
            continue
        close_m = float(bench_daily["close"].get(day, np.nan))
        if not math.isfinite(close_m):
            reasons["benchmark_missing"] += 1
            continue
        end = points["session_end_ns"]
        m_entry = index_price_at(bench_bars, close_m, day, points["entry_ns"], end)
        row: dict[str, Any] = {
            "event_id": hyp.event_id, "session_day": day, "ticker": hyp.ticker, "role": hyp.role,
            "direction": int(hyp.direction), "weight": float(hyp.weight), "beta": beta,
            "entry_utc": pd.Timestamp(points["entry_ns"], tz="UTC"), "entry_price": points["entry_price"],
            "delay_min": (points["entry_ns"] - pd.Timestamp(ev["published_utc"]).value) / _NS_PER_MINUTE,
        }
        exits = {"bar": (points["bar_close"], index_price_at(bench_bars, close_m, day, points["bar_end_ns"], end)),
                 "close": (points["close_official"], close_m)}
        for h in spec.path_hours:
            exits[f"path_{h}"] = (points[f"path_{h}_price"],
                                  index_price_at(bench_bars, close_m, day, points[f"path_{h}_ns"], end))
        for name, (p_exit, m_exit) in exits.items():
            r, rm = _ret_bps(p_exit, points["entry_price"]), _ret_bps(m_exit, m_entry)
            row[f"raw_{name}"] = r
            row[f"ar_{name}"] = r - beta * rm
        if "pre_open" in points:
            m0 = index_price_at(bench_bars, close_m, day, points["pre_start_ns"], end)
            m1 = index_price_at(bench_bars, close_m, day, points["pre_end_ns"], end)
            row["ar_pre"] = _ret_bps(points["pre_close"], points["pre_open"]) - beta * _ret_bps(m1, m0)
            row["ar_gap"] = _ret_bps(points["entry_price"], points["pre_close"]) - beta * _ret_bps(m_entry, m1)
        else:
            row["ar_pre"] = row["ar_gap"] = math.nan
        rows.append(row)
        reasons["ok"] += 1
    return pd.DataFrame(rows), dict(reasons)


# ---------------------------------------------------------------------------------------------------------------------
# Baskets, inference, strategy
# ---------------------------------------------------------------------------------------------------------------------
def value_columns(spec: RemitEventSpec = SPEC) -> list[str]:
    cols = [f"ar_{x}" for x in spec.exits] + [f"raw_{x}" for x in spec.exits]
    cols += [f"ar_path_{h}" for h in spec.path_hours] + ["ar_pre", "ar_gap"]
    return cols


def basket_frame(legs: pd.DataFrame, selected: pd.DataFrame, spec: RemitEventSpec = SPEC) -> pd.DataFrame:
    """One row per event: signed basket, long leg (+L) and short leg (−S) for every value column, net of costs."""
    if legs.empty:
        return pd.DataFrame()
    info = selected.set_index("event_id")
    cols = value_columns(spec)
    rows = []
    for event_id, group in legs.groupby("event_id", sort=False):
        longs = group[group["role"] == ROLE_BENEFICIARY]
        shorts = group[group["role"] == ROLE_VICTIM]
        row: dict[str, Any] = {"event_id": event_id, "session_day": group["session_day"].iloc[0],
                               "n_long": len(longs), "n_short": len(shorts),
                               "long_tickers": "|".join(longs["ticker"]), "short_tickers": "|".join(shorts["ticker"])}
        for col in cols:
            leg_long = _weighted(longs, col)
            leg_short = _weighted(shorts, col)
            if len(longs) and len(shorts):
                basket = spec.both_legs_split * leg_long - (1.0 - spec.both_legs_split) * leg_short
            elif len(longs):
                basket = leg_long
            else:
                basket = -leg_short
            row[f"basket_{col}"] = basket
            row[f"long_{col}"] = leg_long if len(longs) else math.nan
            row[f"short_{col}"] = -leg_short if len(shorts) else math.nan
        for x in spec.exits:
            row[f"net_{x}"] = row[f"basket_ar_{x}"] - spec.round_trip_bps
        rows.append(row)
    frame = pd.DataFrame(rows)
    extra = info.loc[frame["event_id"], ["published_local", "zone", "plant_type", "unit_name", "delta_mw",
                                         "delta_load_share", "shock_class", "lag_hours"]].reset_index(drop=True)
    frame = pd.concat([frame.reset_index(drop=True), extra], axis=1)
    return frame.sort_values(["session_day", "published_local", "event_id"], kind="mergesort").reset_index(drop=True)


def _weighted(group: pd.DataFrame, col: str) -> float:
    if group.empty:
        return math.nan
    values = group[col].to_numpy(dtype=float)
    weights = group["weight"].to_numpy(dtype=float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return math.nan
    return float(np.sum(weights[ok] * values[ok]) / np.sum(weights[ok]))


def hac_mean_test(values: np.ndarray, hac_lags: int) -> tuple[float, float]:
    """Newey-West t and two-sided p of the mean of a time-ordered series (NaN if < 3 obs or zero variance)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 3 or np.std(v) == 0:
        return math.nan, math.nan
    lags = min(hac_lags, len(v) - 2)
    fit = sm.OLS(v, np.ones(len(v))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.tvalues[0]), float(fit.pvalues[0])


def day_clustered(values: pd.Series, days: pd.Series, spec: RemitEventSpec = SPEC) -> dict[str, float]:
    """Mean per event and per day; inference on the day means (Newey-West, Wilcoxon), hit rate, 95 % CI."""
    frame = pd.DataFrame({"v": values.to_numpy(dtype=float), "d": pd.DatetimeIndex(days)}).dropna()
    out = {"n_events": float(len(frame)), "n_days": math.nan, "mean_event": math.nan, "mean_day": math.nan,
           "sd_day": math.nan, "t": math.nan, "p": math.nan, "p_wilcoxon": math.nan, "hit_rate": math.nan,
           "ci_low": math.nan, "ci_high": math.nan}
    if frame.empty:
        return out
    by_day = frame.groupby("d")["v"].mean().sort_index()
    t, p = hac_mean_test(by_day.to_numpy(), spec.hac_lags)
    mean_day = float(by_day.mean())
    out.update(n_days=float(len(by_day)), mean_event=float(frame["v"].mean()), mean_day=mean_day,
               sd_day=float(by_day.std(ddof=1)) if len(by_day) > 1 else math.nan, t=t, p=p,
               hit_rate=float((frame["v"] > 0).mean()))
    if math.isfinite(t) and t != 0:
        se = abs(mean_day / t)
        out.update(ci_low=mean_day - spec.t_critical * se, ci_high=mean_day + spec.t_critical * se)
    if len(by_day) >= 10 and (by_day != 0).any():
        out["p_wilcoxon"] = float(stats.wilcoxon(by_day.to_numpy()).pvalue)
    return out


def study_calendar(inputs: StudyInputs, spec: RemitEventSpec = SPEC) -> pd.DatetimeIndex:
    """Sessions of any study name from the regime start to the last session every name has stored."""
    sets = [set(pd.DatetimeIndex(inputs.daily[t].index).normalize()) for t in spec.tickers if t in inputs.daily]
    if not sets:
        return pd.DatetimeIndex([])
    days = pd.DatetimeIndex(sorted(set().union(*sets)))
    last = min(max(s) for s in sets)
    first = pd.Timestamp(pd.Timestamp(spec.regime_start_utc).tz_convert(LOCAL_TZ).date())
    return days[(days >= first) & (days <= last)]


def strategy_metrics(baskets: pd.DataFrame, calendar: pd.DatetimeIndex, spec: RemitEventSpec = SPEC, *,
                     trial_sr_variance: float | None = None, round_trip_bps: float | None = None) -> dict[str, Any]:
    """Daily strategy (mean net basket per event day, 0 otherwise): Sharpe, moments, drawdown, DSR (N = trial)."""
    cost = spec.round_trip_bps if round_trip_bps is None else round_trip_bps
    col = f"basket_ar_{spec.primary_exit}"
    if baskets.empty or len(calendar) < 3:
        return {"n_days": len(calendar), "n_event_days": 0, "sharpe_annualised": math.nan, "dsr": math.nan}
    net = (baskets[col] - cost) / 1e4
    daily = net.groupby(pd.DatetimeIndex(baskets["session_day"])).mean()
    outside = daily.index.difference(calendar)
    series = daily.reindex(calendar, fill_value=0.0).astype(float)
    mean, sd = float(series.mean()), float(series.std(ddof=1))
    sr_pp = mean / sd if sd > 0 else math.nan
    sr_ann = sr_pp * math.sqrt(spec.trading_days_per_year) if math.isfinite(sr_pp) else math.nan
    skew = float(stats.skew(series, bias=False)) if sd > 0 else 0.0
    kurt = float(stats.kurtosis(series, fisher=False, bias=False)) if sd > 0 else 3.0
    out: dict[str, Any] = {"n_days": int(len(series)), "n_event_days": int((daily.reindex(calendar) .notna()).sum()),
                           "event_days_outside_calendar": int(len(outside)), "mean_daily_bps": 1e4 * mean,
                           "sd_daily_bps": 1e4 * sd, "sharpe_per_period": sr_pp, "sharpe_annualised": sr_ann,
                           "skewness": skew, "kurtosis": kurt, "total_return_pct": 100 * float(np.prod(1 + series) - 1),
                           "max_drawdown_pct": 100 * float(((1 + series).cumprod() / (1 + series).cumprod().cummax()
                                                            - 1).min()),
                           "round_trip_bps": cost}
    if math.isfinite(sr_ann):
        sr0, z, dsr = calculate_dsr(sr_ann, spec.trial_number, len(series), skew, kurt,
                                    periods_per_year=spec.trading_days_per_year, trial_sr_variance=trial_sr_variance)
        out.update(expected_max_sharpe_annualised=sr0, dsr_z=z, dsr=dsr, dsr_trials=spec.trial_number,
                   trial_sr_variance=trial_sr_variance)
    else:
        out.update(dsr=math.nan, dsr_trials=spec.trial_number)
    return out


def verdict(result: Mapping[str, Any], spec: RemitEventSpec = SPEC) -> dict[str, Any]:
    """Pre-registered PASS/FAIL (module docstring, criteria a-f)."""
    primary = result["primary"]
    legs = result["legs"]
    subs = result["subperiods"]
    strat = result["strategy"]
    checks = {
        "a_gross_t": bool(primary["mean_day"] > 0 and primary["t"] >= spec.t_critical),
        "b_net_positive": bool(result["primary_net"]["mean_event"] > 0),
        "c_both_legs_positive": bool(legs["victim_short"]["mean_day"] > 0 and legs["beneficiary_long"]["mean_day"] > 0),
        "d_both_subperiods_positive": bool(all(s["mean_day"] > 0 for s in subs.values()) and len(subs) == 2),
        "e_dsr": bool(strat.get("dsr", math.nan) >= spec.dsr_pass_probability),
        "f_min_event_days": bool(primary["n_days"] >= spec.min_event_days),
    }
    checks = {k: bool(v) if v == v else False for k, v in checks.items()}  # NaN → False
    return {"passed": all(checks.values()), "checks": checks,
            "label": "PASS (qualifies a forward paper test only)" if all(checks.values()) else "FAIL"}


def _bh_cells(cells: Mapping[str, Mapping[str, float]], q: float) -> dict[str, dict[str, float]]:
    names = [n for n, c in cells.items() if math.isfinite(c.get("p", math.nan))]
    out = {n: dict(c) for n, c in cells.items()}
    if names:
        _, p_bh, _, _ = multipletests([cells[n]["p"] for n in names], alpha=q, method="fdr_bh")
        for n, p in zip(names, p_bh, strict=True):
            out[n]["p_bh"] = float(p)
    return out


def run_study(inputs: StudyInputs, spec: RemitEventSpec = SPEC, *,
              trial_sr_variance: float | None = None) -> dict[str, Any]:
    """Every number of the report (pure function of the inputs and the specification)."""
    selected, funnel = select_events(inputs.events, load_reference_for(inputs, spec), spec)
    priced, map_funnel = map_selected(selected, inputs.events, spec)
    legs, leg_reasons = leg_frame(priced, selected, inputs, spec)
    baskets = basket_frame(legs, selected, spec)
    funnel = {**funnel, **{k: v for k, v in map_funnel.items() if not isinstance(v, dict)}}
    funnel["priced_legs"] = int(leg_reasons.get("ok", 0))
    funnel["events_in_study"] = int(len(baskets))
    result: dict[str, Any] = {
        "spec_version": spec.version, "spec_sha256": spec.sha256(), "funnel": funnel,
        "mapper_status": map_funnel.get("mapper_status", {}), "unpriced_hypotheses": map_funnel.get("unpriced_hypotheses", {}),
        "leg_reasons": leg_reasons,
    }
    if baskets.empty:
        empty = day_clustered(pd.Series(dtype=float), pd.Series(dtype="datetime64[ns]"), spec)
        result.update(primary=empty, primary_net=empty, legs={"victim_short": empty, "beneficiary_long": empty},
                      subperiods={}, cells={}, costs={}, strategy={"dsr": math.nan}, baskets=baskets, legs_frame=legs)
        result["verdict"] = verdict(result, spec)
        return result
    days = baskets["session_day"]
    px = spec.primary_exit
    result["primary"] = day_clustered(baskets[f"basket_ar_{px}"], days, spec)
    result["primary_net"] = day_clustered(baskets[f"net_{px}"], days, spec)
    result["legs"] = {"victim_short": day_clustered(baskets[f"short_ar_{px}"], days, spec),
                      "beneficiary_long": day_clustered(baskets[f"long_ar_{px}"], days, spec)}
    subs = {}
    for label, lo, hi in spec.subperiods:
        mask = (days >= pd.Timestamp(lo)) & (days <= pd.Timestamp(hi))
        subs[label] = day_clustered(baskets.loc[mask, f"basket_ar_{px}"], days[mask], spec)
    result["subperiods"] = subs
    cells: dict[str, dict[str, float]] = {}
    for x in spec.exits:
        if x != px:
            cells[f"exit {x} (gross)"] = day_clustered(baskets[f"basket_ar_{x}"], days, spec)
    for h in spec.path_hours:
        cells[f"CAR entry→+{h}h"] = day_clustered(baskets[f"basket_ar_path_{h}"], days, spec)
    cells["placebo: bar before τ"] = day_clustered(baskets["basket_ar_pre"], days, spec)
    cells["publication gap: τ bar close→entry"] = day_clustered(baskets["basket_ar_gap"], days, spec)
    cells["raw (unhedged) close"] = day_clustered(baskets[f"basket_raw_{px}"], days, spec)
    both = (baskets["n_long"] > 0) & (baskets["n_short"] > 0)
    cells["both legs only"] = day_clustered(baskets.loc[both, f"basket_ar_{px}"], days[both], spec)
    for label, _, _ in spec.shock_classes:
        mask = baskets["shock_class"] == label
        cells[f"shock {label}"] = day_clustered(baskets.loc[mask, f"basket_ar_{px}"], days[mask], spec)
    for label, zones in spec.zone_groups:
        mask = baskets["zone"].isin(zones)
        cells[f"zones {label}"] = day_clustered(baskets.loc[mask, f"basket_ar_{px}"], days[mask], spec)
    result["cells"] = _bh_cells(cells, spec.fdr_q)
    gross = float(baskets[f"basket_ar_{px}"].mean())
    result["costs"] = {
        "primary_round_trip_bps": spec.round_trip_bps,
        "break_even_round_trip_bps": gross,
        "net_mean_event_by_cost": {str(c): gross - c for c in (spec.round_trip_bps, *spec.sensitivity_round_trip_bps)},
    }
    calendar = study_calendar(inputs, spec)
    result["strategy"] = strategy_metrics(baskets, calendar, spec, trial_sr_variance=trial_sr_variance)
    result["strategy_by_cost"] = {str(c): {k: v for k, v in strategy_metrics(
        baskets, calendar, spec, trial_sr_variance=trial_sr_variance, round_trip_bps=c).items()
        if k in ("sharpe_annualised", "dsr", "mean_daily_bps")} for c in spec.sensitivity_round_trip_bps}
    result["delay_minutes"] = {q: float(legs["delay_min"].quantile(q)) for q in (0.1, 0.5, 0.9)}
    result["baskets"] = baskets
    result["legs_frame"] = legs
    result["verdict"] = verdict(result, spec)
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic prices (plumbing - never real returns)
# ---------------------------------------------------------------------------------------------------------------------
def synthetic_inputs(inputs: StudyInputs, seed: int, *, bar_sigma: float = 0.004, overnight_sigma: float = 0.01,
                     auction_sigma: float = 0.001) -> StudyInputs:
    """Independent geometric random walks on the real bar timestamps (1h bars chain, official close = last close ×
    auction noise, daily open = first bar open). Keeps every timestamp, session and event."""
    rng = np.random.default_rng(seed)
    hourly: dict[str, pd.DataFrame] = {}
    daily: dict[str, pd.DataFrame] = {}
    for name in inputs.hourly:
        h = inputs.hourly[name].sort_index(kind="mergesort").copy()
        d = inputs.daily[name].copy()
        d_index = pd.DatetimeIndex(d.index).normalize()
        opens = np.empty(len(h))
        closes = np.empty(len(h))
        by_day = {pd.Timestamp(k).normalize(): np.asarray(v) for k, v in
                  h.groupby(pd.DatetimeIndex(h["session_date"]).normalize()).indices.items()}
        level = 100.0
        d_open = np.empty(len(d))
        d_close = np.empty(len(d))
        for k, day in enumerate(d_index):
            level *= math.exp(overnight_sigma * rng.standard_normal())
            d_open[k] = level
            for pos in by_day.get(day, np.array([], dtype=int)):
                opens[pos] = level
                level *= math.exp(bar_sigma * rng.standard_normal())
                closes[pos] = level
            level *= math.exp(auction_sigma * rng.standard_normal())
            d_close[k] = level
        h["open"], h["close"] = opens, closes
        h["high"], h["low"] = np.maximum(opens, closes), np.minimum(opens, closes)
        d["open"], d["close"] = d_open, d_close
        d["high"], d["low"] = np.maximum(d_open, d_close), np.minimum(d_open, d_close)
        if "dividend" in d:
            d["dividend"] = 0.0
        hourly[name], daily[name] = h, d
    return StudyInputs(events=inputs.events, load=inputs.load, hourly=hourly, daily=daily,
                       meta={**inputs.meta, "synthetic_seed": seed})


# ---------------------------------------------------------------------------------------------------------------------
# Pre-flight and trial execution
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Preflight:
    """Outcome of the pre-flight (problems block the trial)."""

    problems: tuple[tuple[int, str], ...]
    warnings: tuple[str, ...]
    prior_trials: int | None
    commit: str | None
    funnel: Mapping[str, Any]

    @property
    def exit_code(self) -> int:
        return self.problems[0][0] if self.problems else EXIT_PREFLIGHT_ONLY


def git_state(files: Sequence[str] = FROZEN_FILES, root: Path = PROJECT_ROOT) -> tuple[str | None, bool | None]:
    """``(HEAD commit, any frozen file uncommitted)``; ``(None, None)`` if git is unavailable."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True,
                              timeout=20).stdout.strip()
        # --no-optional-locks: a read-only check must never leave an index.lock behind (bind mounts without unlink)
        status = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain", "--", *files], cwd=root,
                                capture_output=True, text=True, check=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("⚠️  git nicht verfügbar (%s) - Commit-Stand nicht prüfbar.", exc)
        return None, None
    return head, bool(status)


def preflight(spec: RemitEventSpec = SPEC, *, log_path: Path = TRIAL_LOG_PATH, summary_path: Path = SUMMARY_PATH,
              inputs: StudyInputs | None = None, check_git: bool = True, stale_local_log: bool = False) -> Preflight:
    """Every blocking check of the trial (no price is read; the funnel counts come from messages and load only).

    ``stale_local_log`` (decided 2026-09-30): the repository copy of the trial log is known to be stale (2 entries; the
    authoritative server log holds N = 5). The flag accepts a log with *fewer* than ``expected_prior_trials`` entries -
    never more - and the trial is registered with ``trial_number`` = 6 and a transfer note in its description/metrics.
    """
    problems: list[tuple[int, str]] = []
    warnings: list[str] = []
    if spec.sha256() != FROZEN_SPEC_SHA256:
        problems.append((EXIT_SPEC, f"Spezifikation {spec.sha256()[:12]}… ≠ eingefroren {FROZEN_SPEC_SHA256[:12]}…."))
    if TRIAL_CONSUMED is not None:
        problems.append((EXIT_CONSUMED, f"Trial {spec.trial_number} bereits verbraucht ({TRIAL_CONSUMED})."))
    if summary_path.exists():
        problems.append((EXIT_CONSUMED, f"Ergebnis existiert bereits: {summary_path} (Trial verbraucht)."))
    prior: int | None = None
    try:
        log = load_trial_log(log_path)
        prior = len(log)
        if any(spec.version in str(entry.get("description", "")) for entry in log):
            problems.append((EXIT_CONSUMED, f"{spec.version} steht bereits im Trial-Log {log_path}."))
        if prior != spec.expected_prior_trials and stale_local_log and prior < spec.expected_prior_trials:
            warnings.append(f"Lokale Trial-Log-Kopie veraltet ({prior} < {spec.expected_prior_trials} Einträge): der "
                            f"Trial wird als N = {spec.trial_number} mit Übertragungsvermerk registriert - Eintrag ins "
                            "Server-Log übernehmen.")
        elif prior != spec.expected_prior_trials:
            problems.append((EXIT_TRIAL_COUNT, f"Trial-Log {log_path} enthält {prior} Einträge, erwartet "
                                               f"{spec.expected_prior_trials} (maßgeblich: Server-Log N = 5). Dieser "
                                               f"Trial wäre sonst nicht N = {spec.trial_number}."))
    except TrialLogError as exc:
        problems.append((EXIT_TRIAL_LOG, str(exc)))
    commit: str | None = None
    if check_git:
        commit, dirty = git_state()
        if dirty:
            problems.append((EXIT_SPEC, "Studienmodule nicht committet - Spezifikation erst einfrieren (git commit)."))
        if commit is None:
            warnings.append("git nicht verfügbar - Commit-Stand nicht geprüft.")
    funnel: dict[str, Any] = {}
    try:
        data = inputs if inputs is not None else load_inputs(spec, with_prices=False)
        selected, funnel = select_events(data.events, load_reference_for(data, spec), spec)
        _, map_funnel = map_selected(selected, data.events, spec)
        funnel = {**funnel, **map_funnel}
        if selected.empty:
            problems.append((EXIT_DATA, "Keine Events nach den registrierten Filtern."))
        else:
            days = pd.DatetimeIndex(selected["session_day"]).nunique()
            funnel["selected_event_days"] = int(days)
    except (RemitStudyError, em.ExposureMapperError) as exc:
        problems.append((EXIT_DATA, str(exc)))
    return Preflight(tuple(problems), tuple(warnings), prior, commit, funnel)


def trial_description(result: Mapping[str, Any], spec: RemitEventSpec = SPEC, *, stale_note: str = "") -> str:
    p, s = result["primary"], result["strategy"]
    return (f"{stale_note}REMIT UMM intraday event study {spec.version} (spec {spec.sha256()[:12]}): victim/beneficiary basket "
            f"CAR entry→close {p['mean_event']:+.1f} bps gross (t {p['t']:.2f}, {int(p['n_events'])} events / "
            f"{int(p['n_days'])} days), net {result['primary_net']['mean_event']:+.1f} bps, Sharpe "
            f"{s.get('sharpe_annualised', math.nan):.2f}, DSR {s.get('dsr', math.nan):.3f} → {result['verdict']['label']}")


def trial_metrics(result: Mapping[str, Any], commit: str | None, spec: RemitEventSpec = SPEC) -> dict[str, Any]:
    s = result["strategy"]
    return {"trial_number": spec.trial_number, "spec_version": spec.version, "spec_sha256": spec.sha256(),
            "commit": commit, "sharpe_per_period": s.get("sharpe_per_period"),
            "sharpe_annualised": s.get("sharpe_annualised"), "n_observations": s.get("n_days"),
            "skewness": s.get("skewness"), "kurtosis": s.get("kurtosis"), "dsr": s.get("dsr"),
            "primary_mean_bps": result["primary"]["mean_event"], "primary_t": result["primary"]["t"],
            "n_events": result["primary"]["n_events"], "n_days": result["primary"]["n_days"],
            "verdict": result["verdict"]["label"], "backfill_sha256": spec.backfill_sha256,
            "load_content_sha256": spec.load_content_sha256, "intraday_manifest_sha256": spec.intraday_manifest_sha256}


# ---------------------------------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else round(float(value), 6)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


EVENT_EXPORT_COLUMNS: Final[tuple[str, ...]] = (
    "event_id", "published_local", "zone", "plant_type", "unit_name", "delta_mw", "delta_load_share", "lag_hours",
    "long_tickers", "short_tickers", "basket_ar_bar", "basket_ar_close", "net_close", "long_ar_close", "short_ar_close",
)


def summary_to_json(result: Mapping[str, Any], *, commit: str | None, trial_number: int | None,
                    spec: RemitEventSpec = SPEC) -> dict[str, Any]:
    baskets = result.get("baskets", pd.DataFrame())
    events = [] if baskets.empty else baskets.loc[:, list(EVENT_EXPORT_COLUMNS)].to_dict("records")
    payload = {k: v for k, v in result.items() if k not in ("baskets", "legs_frame")}
    return _jsonable({"generated_utc": datetime.now(timezone.utc), "commit": commit, "trial_number": trial_number,
                      "spec": asdict(spec), **payload, "events": events})


def _f(value: Any, digits: int = 1) -> str:
    return "–" if value is None or not isinstance(value, (int, float)) or not math.isfinite(value) else \
        f"{value:+.{digits}f}"


def _row(name: str, c: Mapping[str, Any]) -> str:
    p_bh = c.get("p_bh")
    return (f"| {name} | {int(c['n_events']) if math.isfinite(c['n_events']) else 0} | "
            f"{int(c['n_days']) if math.isfinite(c.get('n_days', math.nan)) else 0} | {_f(c['mean_event'])} | "
            f"{_f(c['mean_day'])} | {_f(c['t'], 2)} | {_f(c.get('p'), 3).lstrip('+')} | "
            f"{'–' if p_bh is None else f'{p_bh:.3f}'} |")


def render_markdown(result: Mapping[str, Any], *, commit: str | None, trial_number: int | None,
                    spec: RemitEventSpec = SPEC) -> str:
    """Report ``docs/REMIT_EVENT_STUDY_RESULTS.md`` (numbers only; interpretation lives in DOCUMENTATION.md §4o)."""
    p, net, strat, v = result["primary"], result["primary_net"], result["strategy"], result["verdict"]
    head = "| Cell | Events | Days | Mean/event (bps) | Mean/day (bps) | t (NW) | p | p_BH |\n|---|---|---|---|---|---|---|---|"
    lines = [
        "# REMIT UMM Intraday Event Study - Results (trial N = 6)", "",
        f"Specification `{spec.version}` (SHA-256 `{spec.sha256()}`), code `{commit}`, trial #{trial_number}. "
        "Generated by `python3 -m src.analysis.remit_event_study --confirm-trial`; interpretation: DOCUMENTATION.md §4o.",
        "", f"**Verdict: {v['label']}** - checks: " + ", ".join(f"{k} {'✅' if ok else '❌'}" for k, ok in v["checks"].items()),
        "", "## Funnel", "", "| Step | Count |", "|---|---|",
        *[f"| {k} | {val} |" for k, val in result["funnel"].items()], "",
        "## Primary: basket CAR entry → official close (abnormal, bps)", "", head,
        _row("gross", p), _row(f"net ({spec.round_trip_bps:.0f} bps RT)", net),
        _row("victim leg (short)", result["legs"]["victim_short"]),
        _row("beneficiary leg (long)", result["legs"]["beneficiary_long"]),
        *[_row(f"sub-period {k}", c) for k, c in result["subperiods"].items()], "",
        "## Report-only cells (BH-adjusted)", "", head, *[_row(k, c) for k, c in result.get("cells", {}).items()], "",
        "## Costs and strategy", "",
        f"- Break-even round-trip cost: {_f(result.get('costs', {}).get('break_even_round_trip_bps'))} bps "
        f"(primary {spec.round_trip_bps:.0f} bps).",
        *[f"- Net mean per event at {c} bps: {_f(val)} bps" for c, val in
          result.get("costs", {}).get("net_mean_event_by_cost", {}).items()],
        f"- Strategy (daily, {strat.get('n_days')} sessions, {strat.get('n_event_days')} event days): Sharpe "
        f"{_f(strat.get('sharpe_annualised'), 2)}, DSR (N = {spec.trial_number}) {_f(strat.get('dsr'), 3)}, total "
        f"{_f(strat.get('total_return_pct'), 2)} %, max DD {_f(strat.get('max_drawdown_pct'), 2)} %.",
        *[f"- Strategy at {c} bps: Sharpe {_f(m.get('sharpe_annualised'), 2)}, DSR {_f(m.get('dsr'), 3)}"
          for c, m in result.get("strategy_by_cost", {}).items()],
        f"- Entry delay after τ (minutes, p10/p50/p90): "
        + " / ".join(_f(x, 0).lstrip("+") for x in result.get("delay_minutes", {}).values()), "",
        "## Legs dropped", "", *[f"- {k}: {n}" for k, n in result.get("leg_reasons", {}).items()],
        *[f"- unpriced {k}: {n}" for k, n in result.get("unpriced_hypotheses", {}).items()], "",
    ]
    return "\n".join(lines)


def write_outputs(result: Mapping[str, Any], *, commit: str | None, trial_number: int | None,
                  json_path: Path = SUMMARY_PATH, md_path: Path = REPORT_PATH, spec: RemitEventSpec = SPEC) -> None:
    for path, text in ((json_path, json.dumps(summary_to_json(result, commit=commit, trial_number=trial_number,
                                                              spec=spec), indent=1, ensure_ascii=False)),
                       (md_path, render_markdown(result, commit=commit, trial_number=trial_number, spec=spec))):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text + "\n", encoding="utf-8")
        tmp.replace(path)


def execute_trial(*, confirm_trial: bool, spec: RemitEventSpec = SPEC, log_path: Path = TRIAL_LOG_PATH,
                  summary_path: Path = SUMMARY_PATH, report_path: Path = REPORT_PATH,
                  inputs: StudyInputs | None = None, check_git: bool = True, stale_local_log: bool = False) -> int:
    """Pre-flight, then (only with ``confirm_trial``) study → register → save → print. Returns the exit code."""
    plan = preflight(spec, log_path=log_path, summary_path=summary_path, inputs=inputs, check_git=check_git,
                     stale_local_log=stale_local_log)
    print(f"REMIT-Eventstudie {spec.version} | Spec {spec.sha256()[:12]}… | Trial-Log: {plan.prior_trials} Einträge "
          f"(erwartet {spec.expected_prior_trials}) → dieser Trial N = {spec.trial_number} | Commit {plan.commit}")
    print("Funnel (nur Meldungen/Last, keine Preise): " + json.dumps(_jsonable(plan.funnel), ensure_ascii=False))
    for w in plan.warnings:
        print(f"⚠️  {w}")
    for code, msg in plan.problems:
        print(f"❌ [{code}] {msg}")
    if plan.problems:
        return plan.exit_code
    if not confirm_trial:
        print("ℹ️  Nur Pre-flight. Der Trial läuft einmalig mit --confirm-trial.")
        return EXIT_PREFLIGHT_ONLY
    data = load_inputs(spec) if inputs is None else inputs
    try:
        variance = trial_sr_variance_from_log(load_trial_log(log_path))
    except TrialLogError as exc:
        print(f"❌ [{EXIT_TRIAL_LOG}] {exc}")
        return EXIT_TRIAL_LOG
    result = run_study(data, spec, trial_sr_variance=variance)
    stale = plan.prior_trials is not None and plan.prior_trials < spec.expected_prior_trials
    note = (f"[TRIAL #{spec.trial_number} | lokale Log-Kopie veraltet: {plan.prior_trials} statt "
            f"{spec.expected_prior_trials} Einträge, Server-Log maßgeblich - Eintrag dorthin übertragen] ") if stale else ""
    metrics = {**trial_metrics(result, plan.commit, spec), "stale_local_log": stale,
               "local_log_entries_before": plan.prior_trials}
    try:
        position = register_trial(trial_description(result, spec, stale_note=note), metrics=metrics, log_path=log_path)
    except TrialLogError as exc:
        print(f"❌ [{EXIT_TRIAL_LOG}] Registrierung fehlgeschlagen - kein Ergebnis gezeigt: {exc}")
        return EXIT_TRIAL_LOG
    if position != (plan.prior_trials or 0) + 1 or (not stale and position != spec.trial_number):
        logger.error("❌ Trial an Log-Position %d registriert (Trial-Nr. %d).", position, spec.trial_number)
    result = {**result, "trial_log": {"trial_number": spec.trial_number, "local_log_position": position,
                                      "stale_local_log": stale, "log_path": str(log_path)}}
    number = spec.trial_number
    write_outputs(result, commit=plan.commit, trial_number=number, json_path=summary_path, md_path=report_path,
                  spec=spec)
    p, strat = result["primary"], result["strategy"]
    print(f"🧾 Trial #{number} registriert (Log-Position {position}{', Vermerk: lokale Kopie veraltet' if stale else ''}). Basket-CAR entry→close: {p['mean_event']:+.2f} bps/Event gross "
          f"(Tag {p['mean_day']:+.2f}, t {p['t']:.2f}, {int(p['n_events'])} Events / {int(p['n_days'])} Tage), "
          f"netto {result['primary_net']['mean_event']:+.2f} bps | Sharpe {strat.get('sharpe_annualised', math.nan):.2f}"
          f" | DSR {strat.get('dsr', math.nan):.3f} → {result['verdict']['label']}")
    return EXIT_PASS if result["verdict"]["passed"] else EXIT_FAIL


def run_plumbing(n_seeds: int, spec: RemitEventSpec = SPEC) -> dict[str, Any]:
    """The full pipeline on synthetic prices (real timestamps, events, load). Never reads real returns into a result."""
    base = load_inputs(spec)
    rows = []
    for seed in range(n_seeds):
        result = run_study(synthetic_inputs(base, seed), spec)
        p = result["primary"]
        rows.append({"seed": seed, "n_events": p["n_events"], "n_days": p["n_days"], "mean": p["mean_event"],
                     "t": p["t"], "verdict": result["verdict"]["label"]})
    frame = pd.DataFrame(rows)
    return {"seeds": n_seeds, "t_mean": float(frame["t"].mean()), "t_sd": float(frame["t"].std(ddof=1)),
            "share_abs_t_gt_1_96": float((frame["t"].abs() > spec.t_critical).mean()),
            "n_pass": int((frame["verdict"] != "FAIL").sum()), "events": int(frame["n_events"].iloc[0]),
            "days": int(frame["n_days"].iloc[0])}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="REMIT UMM intraday event study (registered trial N = 6).")
    parser.add_argument("--confirm-trial", action="store_true", help="run THE trial (once): study → register → report")
    parser.add_argument("--plumbing", type=int, default=0, metavar="K", help="K synthetic price sets (no real returns)")
    parser.add_argument("--trial-log", type=Path, default=TRIAL_LOG_PATH)
    parser.add_argument("--stale-local-log", action="store_true",
                        help="accept a stale local log (< 5 entries): register as trial 6 with a transfer note")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
    if args.plumbing:
        try:
            print(json.dumps(run_plumbing(args.plumbing), indent=1))
        except RemitStudyError as exc:
            print(f"❌ {exc}")
            return EXIT_DATA
        return EXIT_OK_PLUMBING
    try:
        return execute_trial(confirm_trial=args.confirm_trial, log_path=args.trial_log,
                             stale_local_log=args.stale_local_log)
    except RemitStudyError as exc:
        print(f"❌ [{EXIT_DATA}] {exc}")
        return EXIT_DATA


EXIT_OK_PLUMBING: Final[int] = 0

if __name__ == "__main__":
    sys.exit(main())
