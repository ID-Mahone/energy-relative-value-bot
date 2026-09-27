"""Registered holdout trial of the daily pair strategy - path A1, EUR anchor (rule change #13).

Pre-registration (DOCUMENTATION.md §4d, "Holdout paths" of #11 and rule change #13)
----------------------------------------------------------------------------------
Path B (UK/US breadth) failed in the dev window (inner WF run 7: Sharpe 0.28, G4 ❌) and the stopping rule
of #12 was applied: no further threshold or universe change on 2017-2019. This module runs the one holdout
trial of path A, variant A1, exactly as pre-registered:

* Universe ``HOLDOUT_UNIVERSE`` = the 25-name EUR sleeve (runs 1-5b), within-group test space.
* Annual refit at every year-end 2019 … (Y_end - 1): the frozen scanner spec v3.1 (``SelectionRules()``) on the
  expanding window 2014-01-01 → (Y-1)-12-31 selects the pairs of trading year Y with their train β, α, t½ -
  the procedure the inner walk-forward validated (a core pair may drop out, e.g. on β drift).
* Trading 2020-01-01 → the snapshot's last date: entry ±2.4 / exit ±0.5 / stop ±3.8, time stop 2·t½,
  frozen exit frame, t+1 close fills, max 3 pairs by |Z|, max 2 pairs per ticker, 10 000 EUR gross per
  trade, capital base 20 000 EUR, full cost matrix incl. the purchase taxes of ``DEFAULT_TAX_MODEL``: ES FTT
  (0.2 % from 2021-01-14) and, since rule change #14 (final cost lock), IT FTT (0.1 %, 0.2 % from 2026) and
  FR FTT (0.3 %, 0.4 % from 2025-04-01), each at the rate of the settlement date (T+2).
  Entries of fold Y only inside Y; open positions run with their own model until they exit; everything
  still open on the last date is liquidated there (END_OF_DATA).
* Decision criterion (binding): DSR ≥ 95 % (Bailey & López de Prado 2014) on the net daily MtM returns,
  N = trials in ``data/dsr_trial_log.json`` including this one (pre-registered: 4 prior → N = 5),
  V[SR_n] = 1/(T-1) (the null estimation variance of the pre-registration, not the log's dispersion:
  the logged hourly trials ran on other data). With T ≈ 1 700 this needs an annualised Sharpe ≈ 1.09.
  G5 is recorded as ❌ (knowingly underpowered trial, ≈ 20 expected trades) - not waived, not lowered.
  A DSR fail closes the EUR-only daily hypothesis: no re-run on 2020-2026 with other settings.

Fail-safes
----------
* Without ``--confirm-trial`` only the pre-flight runs (exit code 6): snapshot integrity, all 25 tickers
  present, holdout ≥ 1 year, spec/engine frozen, trial-log count = ``--expected-prior-trials`` (default 4),
  holdout not yet consumed. The pre-flight reads snapshot metadata only - no holdout price.
* Single use: a logged entry with ``metrics.protocol == HOLDOUT_PROTOCOL`` or an existing report file
  blocks every further run (exit code 8).
* Order: simulate → register the trial (``register_trial``) → save the report → print. If the trial cannot
  be registered, no result is shown (exit code 5): every evaluation that was seen is counted.
* The scanner stays locked to the dev window; only this module passes a ``HoldoutUnlock`` to it.

Exit codes: 0 DSR ≥ 95 % · 1 DSR < 95 % · 3 snapshot · 4 spec deviation · 5 trial log · 6 pre-flight only
(no ``--confirm-trial``) · 7 trial count ≠ expected · 8 holdout already consumed.

Usage (research container, on the server - the trial log there carries N = 4)::

    python3 -m src.backtest.holdout_trial --snapshot data/daily/<YYYY-MM-DD>                   # pre-flight only
    python3 -m src.backtest.holdout_trial --snapshot data/daily/<YYYY-MM-DD> --confirm-trial   # THE trial (once)

Status (2026-09-27, DOCUMENTATION.md §4d "Holdout trial A1 - result and closure"): the trial ran once on the
server (branch head 7909ff8; the exact commit is in the server's trial-log entry, N = 5): 7 trades, Sharpe -0.06, net -125.22 EUR, DSR 9.0 % < 95 % → FAIL. The
EUR-only daily hypothesis is closed and the holdout is consumed. ``HOLDOUT_CONSUMED`` locks every further run on
the pinned EUR universe in code (pre-flight exit 8, ``run_holdout`` raises), independent of the trial log of the
machine: a fresh clone carries a stale log, and ``--expected-prior-trials`` must not be bendable to it.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import pandas as pd

from src.analysis.cost_model import PURCHASE_TAX_COUNTRIES, TransactionTaxModel
from src.analysis.daily_scanner import SCANNER_SPEC_VERSION, HoldoutUnlock, SelectionRules, scan_window
from src.backtest.inner_walk_forward import (
    INNER_WF_CAPITAL_EUR, INNER_WF_ENGINE, INNER_WF_RULES, FoldResult, GateThresholds, compute_metrics, fold_models,
    trade_statistics,
)
from src.data.daily_fetcher import DailySnapshot, SnapshotIntegrityError, latest_snapshot_dir, load_snapshot
from src.data.daily_universe import DEV_START, EU_UTILITY_UNIVERSE, HOLDOUT_START, UniverseMember
from src.monitoring.code_version import read_git_commit
from src.portfolio.portfolio_engine import (
    TRADING_DAYS_PER_YEAR, PairSchedule, PortfolioConfig, PortfolioEngine, PortfolioResult,
)
from src.research.dsr_calculator import TRIAL_LOG_PATH, TrialLogError, calculate_dsr, load_trial_log, register_trial
from src.research.performance import return_moments
from src.signals.zscore_engine import EngineConfig, max_hold_bars, pair_frame_from_snapshot, rolling_window_bars

logger = logging.getLogger(__name__)

LINE: Final[str] = "=" * 118

HOLDOUT_PROTOCOL: Final[str] = "daily-holdout-A1-eur-anchor"      # single-use key in the trial log
DESCRIPTION_PREFIX: Final[str] = "HOLDOUT daily path A1"
HOLDOUT_UNIVERSE: Final[tuple[UniverseMember, ...]] = EU_UTILITY_UNIVERSE   # pinned: independent of later defaults
HOLDOUT_RULES: Final[SelectionRules] = INNER_WF_RULES                       # frozen scanner spec v3.1
HOLDOUT_ENGINE: Final[EngineConfig] = INNER_WF_ENGINE                       # entry 2.4, ES/IT/FR FTT (#14)
HOLDOUT_CAPITAL_EUR: Final[float] = INNER_WF_CAPITAL_EUR                    # 20 000 EUR
PREREGISTERED_PRIOR_TRIALS: Final[int] = 4                                  # N before this trial (server log)
DSR_PASS_PROBABILITY: Final[float] = 0.95
MIN_HOLDOUT_YEARS: Final[float] = 1.0
REPORT_FILE: Final[str] = "holdout_trial_A1.json"
# Closure (2026-09-27): the one registered evaluation has been made - every further run on the pinned universe is refused.
HOLDOUT_CONSUMED: Final[str | None] = ("2026-09-27, Server-Lauf (Trial-Log N = 5): 7 Trades, Sharpe -0.06, netto -125.22 EUR, "
                                       "DSR 9.0 % < 95 % - Daily-Hypothese geschlossen")
# Informative count of the pre-registration (#13): trades with an Italian or French leg. Their FTT is priced since
# rule change #14; a member of a purchase-tax country that the engine's tax model does not cover is still counted
# as under-costed (``unmodelled_ftt_tickers``).
IT_FR_COUNTRIES: Final[frozenset[str]] = frozenset({"IT", "FR"})

EXIT_PASS: Final[int] = 0
EXIT_FAIL: Final[int] = 1
EXIT_SNAPSHOT: Final[int] = 3
EXIT_SPEC: Final[int] = 4
EXIT_TRIAL_LOG: Final[int] = 5
EXIT_PREFLIGHT_ONLY: Final[int] = 6
EXIT_TRIAL_COUNT: Final[int] = 7
EXIT_CONSUMED: Final[int] = 8


@dataclass(frozen=True, slots=True)
class PreflightIssue:
    """One blocking problem of the pre-flight and the exit code it maps to."""

    code: int
    message: str


@dataclass(frozen=True, slots=True)
class HoldoutPlan:
    """What the trial would do - derived from snapshot metadata and the trial log only."""

    snapshot_id: str
    fingerprint: str
    data_end: pd.Timestamp
    holdout_years: float
    years: tuple[int, ...]
    universe_size: int
    commit: str | None
    prior_trials: int | None
    expected_prior_trials: int
    problems: tuple[PreflightIssue, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def exit_code(self) -> int:
        """Exit code of the first blocking problem (``EXIT_PREFLIGHT_ONLY`` if there is none)."""
        return self.problems[0].code if self.problems else EXIT_PREFLIGHT_ONLY


@dataclass(frozen=True, slots=True)
class DsrVerdict:
    """Deflated Sharpe Ratio of the holdout returns (per-period moments, N from the trial log)."""

    num_trials: int
    n_obs: int
    sharpe: float
    sharpe_per_period: float
    skewness: float
    kurtosis: float
    sr0_annualised: float
    z_score: float
    probability: float
    psr_probability: float
    required_sharpe: float

    @property
    def passed(self) -> bool:
        return math.isfinite(self.probability) and self.probability >= DSR_PASS_PROBABILITY


@dataclass(slots=True)
class HoldoutResult:
    """Folds, portfolio run and metrics of the holdout trial (DSR is added after registration)."""

    snapshot_id: str
    fingerprint: str
    data_end: pd.Timestamp
    holdout_years: float
    folds: list[FoldResult]
    portfolio: PortfolioResult
    metrics: dict[str, Any]
    rules: SelectionRules
    universe: tuple[UniverseMember, ...]
    pair_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    year_stats: pd.DataFrame = field(default_factory=pd.DataFrame)


# ---------------------------------------------------------------------------
# Plan and pre-flight (metadata only)
# ---------------------------------------------------------------------------
def holdout_end(snapshot: DailySnapshot) -> pd.Timestamp:
    """Last date of the snapshot (manifest calendar; dates only, no prices)."""
    last = snapshot.manifest.get("calendar", {}).get("last")
    if last:
        return pd.Timestamp(last).normalize()
    return pd.Timestamp(snapshot.adjusted["date"].max()).normalize()


def holdout_years_between(end: pd.Timestamp) -> float:
    """Length of the holdout 2020-01-01 → ``end`` in years."""
    return max((pd.Timestamp(end) - HOLDOUT_START).days / 365.25, 0.0)


def trading_years(end: pd.Timestamp) -> tuple[int, ...]:
    """Trading years of the trial (each refit at the end of the previous year)."""
    return tuple(range(HOLDOUT_START.year, pd.Timestamp(end).year + 1))


def holdout_consumed(log: Sequence[dict[str, Any]]) -> bool:
    """True if the log already holds this holdout trial (single use)."""
    for entry in log:
        metrics = entry.get("metrics")
        if isinstance(metrics, dict) and metrics.get("protocol") == HOLDOUT_PROTOCOL:
            return True
        if str(entry.get("description", "")).startswith(DESCRIPTION_PREFIX):
            return True
    return False


class HoldoutConsumedError(RuntimeError):
    """Raised when the consumed holdout of path A1 would be read again."""


def holdout_locked(universe: Sequence[UniverseMember]) -> bool:
    """True if ``universe`` is the pinned holdout universe and the trial has been consumed (``HOLDOUT_CONSUMED``)."""
    return HOLDOUT_CONSUMED is not None and {m.ticker for m in universe} == {m.ticker for m in HOLDOUT_UNIVERSE}


def unmodelled_ftt_tickers(universe: Sequence[UniverseMember],
                           tax_model: TransactionTaxModel = HOLDOUT_ENGINE.tax_model) -> list[str]:
    """Members of a purchase-tax country (``PURCHASE_TAX_COUNTRIES``) that no rule of ``tax_model`` covers.

    Empty for the holdout universe since rule change #14; with the #11 registry (``TAX_MODEL_11``) it lists the
    10 Italian and French names.
    """
    return [m.ticker for m in universe if m.country in PURCHASE_TAX_COUNTRIES and not tax_model.covers(m.ticker)]


def pair_trade_count(trades: pd.DataFrame, tickers: set[str]) -> int:
    """Number of trades whose pair has at least one leg in ``tickers``."""
    if trades.empty:
        return 0
    return int(sum(any(t in tickers for t in str(key).split("/")) for key in trades["pair_key"]))


def preflight(snapshot: DailySnapshot, *, log_path: Path = TRIAL_LOG_PATH,
              expected_prior_trials: int = PREREGISTERED_PRIOR_TRIALS,
              universe: Sequence[UniverseMember] = HOLDOUT_UNIVERSE, rules: SelectionRules = HOLDOUT_RULES,
              engine: EngineConfig = HOLDOUT_ENGINE) -> HoldoutPlan:
    """Check everything that can be checked without touching a holdout price."""
    problems: list[PreflightIssue] = []
    warnings: list[str] = []
    if rules != SelectionRules():
        problems.append(PreflightIssue(EXIT_SPEC, "Scanner-Regeln weichen von der eingefrorenen Spec v3.1 ab."))
    if engine != INNER_WF_ENGINE:
        problems.append(PreflightIssue(EXIT_SPEC, "Engine weicht von der validierten Konfiguration ab (Entry 2.4 …)."))
    present = set(snapshot.tickers)
    missing = [m.ticker for m in universe if m.ticker not in present]
    if missing:
        problems.append(PreflightIssue(EXIT_SNAPSHOT, f"Ticker fehlen im Snapshot: {', '.join(missing)}"))
    end = holdout_end(snapshot)
    years = holdout_years_between(end)
    if years < MIN_HOLDOUT_YEARS:
        problems.append(PreflightIssue(EXIT_SNAPSHOT, f"Holdout nur {years:.2f} Jahre (Snapshot-Ende {end.date()})."))
    report = snapshot.directory / REPORT_FILE
    if report.exists():
        problems.append(PreflightIssue(EXIT_CONSUMED, f"Report existiert bereits: {report} (Holdout verbraucht)."))
    if holdout_locked(universe):
        problems.append(PreflightIssue(EXIT_CONSUMED, f"Holdout A1 verbraucht ({HOLDOUT_CONSUMED}) - kein weiterer Lauf."))
    prior: int | None = None
    try:
        log = load_trial_log(log_path)
        prior = len(log)
        if holdout_consumed(log):
            problems.append(PreflightIssue(EXIT_CONSUMED, f"Holdout-Trial bereits im Trial-Log {log_path}."))
        if prior != expected_prior_trials:
            problems.append(PreflightIssue(
                EXIT_TRIAL_COUNT, f"Trial-Log {log_path} enthält {prior} Einträge, erwartet {expected_prior_trials} "
                                  "- falsches Log (lokale Kopie?) oder unregistrierter Trial."))
    except TrialLogError as exc:
        problems.append(PreflightIssue(EXIT_TRIAL_LOG, str(exc)))
    commit = read_git_commit()
    if commit is None:
        warnings.append("Git-Commit nicht lesbar - wird im Trial-Log als unbekannt vermerkt.")
    ftt = unmodelled_ftt_tickers(universe, engine.tax_model)
    if ftt:
        warnings.append(f"FTT nicht im Kostenmodell ({len(ftt)} Ticker: {', '.join(ftt)}) - ein Paar mit "
                        "solchem Bein ist unterkostet; der Report zählt dessen Trades.")
    return HoldoutPlan(
        snapshot_id=str(snapshot.manifest.get("snapshot_id", snapshot.directory.name)), fingerprint=snapshot.fingerprint,
        data_end=end, holdout_years=years, years=trading_years(end), universe_size=len(universe), commit=commit,
        prior_trials=prior,
        expected_prior_trials=expected_prior_trials, problems=tuple(problems), warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# DSR
# ---------------------------------------------------------------------------
def required_sharpe(num_trials: int, n_obs: int, skewness: float = 0.0, kurtosis: float = 3.0,
                    target: float = DSR_PASS_PROBABILITY) -> float:
    """Smallest annualised Sharpe ratio with DSR ≥ ``target`` (bisection; NaN if not reachable below 20)."""
    if n_obs < 2:
        return float("nan")

    def gap(sharpe: float) -> float:
        return calculate_dsr(sharpe, num_trials, n_obs, skewness, kurtosis)[2] - target

    low, high = 0.0, 20.0
    if gap(high) < 0:
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if gap(mid) < 0 else (low, mid)
    return high


def evaluate_dsr(returns: pd.Series, sharpe: float, num_trials: int) -> DsrVerdict:
    """DSR with V[SR_n] = 1/(T-1) (pre-registered); a flat or empty return series fails."""
    clean = returns.dropna()
    n_obs = int(len(clean))
    skewness, kurtosis = return_moments(clean) if n_obs else (0.0, 3.0)
    if n_obs < 2 or not math.isfinite(sharpe):
        return DsrVerdict(num_trials, n_obs, sharpe, float("nan"), skewness, kurtosis, float("nan"), float("nan"),
                          0.0, 0.0, required_sharpe(num_trials, n_obs))
    sr0, z_value, probability = calculate_dsr(sharpe, num_trials, n_obs, skewness, kurtosis)
    _, _, psr = calculate_dsr(sharpe, 1, n_obs, skewness, kurtosis)
    return DsrVerdict(
        num_trials=num_trials, n_obs=n_obs, sharpe=sharpe, sharpe_per_period=sharpe / math.sqrt(TRADING_DAYS_PER_YEAR),
        skewness=skewness, kurtosis=kurtosis, sr0_annualised=sr0, z_score=z_value, probability=probability,
        psr_probability=psr, required_sharpe=required_sharpe(num_trials, n_obs, skewness, kurtosis),
    )


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def run_holdout(snapshot: DailySnapshot, *, universe: Sequence[UniverseMember] = HOLDOUT_UNIVERSE,
                rules: SelectionRules = HOLDOUT_RULES, portfolio: PortfolioConfig | None = None) -> HoldoutResult:
    """Annual refits and portfolio trading 2020-01-01 → snapshot end (reads the holdout - trial only).

    Raises:
        HoldoutConsumedError: for the pinned universe once the trial has been consumed (``HOLDOUT_CONSUMED``).
        RuntimeError: if a trade violates the holdout window (defensive, cannot happen by design).
    """
    universe = tuple(universe)
    if holdout_locked(universe):
        raise HoldoutConsumedError(f"Holdout A1 verbraucht ({HOLDOUT_CONSUMED}) - Daily-Hypothese geschlossen.")
    portfolio = portfolio or PortfolioConfig(initial_capital_eur=HOLDOUT_CAPITAL_EUR, engine=HOLDOUT_ENGINE)
    data_end = holdout_end(snapshot)
    unlock = HoldoutUnlock(until=data_end, trial=HOLDOUT_PROTOCOL)
    folds: list[FoldResult] = []
    schedules: list[PairSchedule] = []
    for year in trading_years(data_end):
        train_end = pd.Timestamp(f"{year - 1}-12-31")
        report = scan_window(snapshot, DEV_START, train_end, universe=universe, rules=rules,
                             tax_model=portfolio.engine.tax_model, unlock=unlock)
        models = fold_models(report)
        folds.append(FoldResult(year=year, train_window=(DEV_START, train_end), scan=report, models=models))
        entry_start, entry_end = pd.Timestamp(f"{year}-01-01"), min(pd.Timestamp(f"{year}-12-31"), data_end)
        schedules += [PairSchedule(model=m, frame=pair_frame_from_snapshot(snapshot, m, end=data_end),
                                   entry_start=entry_start, entry_end=entry_end, label=str(year)) for m in models]
        logger.info("🔁 Holdout-Fold %d: %d Paare (Train %s → %s)", year, len(models), DEV_START.date(), train_end.date())

    result = PortfolioEngine(schedules, portfolio).run(HOLDOUT_START, data_end)
    trades = result.trades
    if not trades.empty and (pd.to_datetime(trades["entry_signal_date"]).min() < HOLDOUT_START
                             or pd.to_datetime(trades["exit_date"]).max() > data_end):
        raise RuntimeError("Holdout-Fenster verletzt: Trade außerhalb 2020-01-01 → Snapshot-Ende.")
    years = holdout_years_between(data_end)
    metrics = compute_metrics(result, folds, years, GateThresholds())
    n_trades = metrics["n_trades"]
    metrics.pop("projected_holdout_trades", None)                     # dev-only quantity
    metrics["holdout_years"] = years
    metrics["trades_per_year"] = n_trades / years if years > 0 else float("nan")
    metrics["annualised_return"] = metrics["return_on_capital"] / years if years > 0 else float("nan")
    metrics["trades_with_unmodelled_ftt_leg"] = pair_trade_count(
        trades, set(unmodelled_ftt_tickers(universe, portfolio.engine.tax_model)))
    metrics["trades_with_it_fr_leg"] = pair_trade_count(
        trades, {m.ticker for m in universe if m.country in IT_FR_COUNTRIES})
    pair_stats, year_stats = trade_statistics(trades)
    return HoldoutResult(
        snapshot_id=str(snapshot.manifest.get("snapshot_id", snapshot.directory.name)), fingerprint=snapshot.fingerprint,
        data_end=data_end, holdout_years=years, folds=folds, portfolio=result, metrics=metrics, rules=rules,
        universe=universe, pair_stats=pair_stats, year_stats=year_stats,
    )


# ---------------------------------------------------------------------------
# Registration, report
# ---------------------------------------------------------------------------
def trial_description(result: HoldoutResult) -> str:
    years = [f.year for f in result.folds]
    return (f"{DESCRIPTION_PREFIX} (EUR anchor, #13): annual refit v3.1 at year-end {years[0] - 1}-{years[-1] - 1}, "
            f"entry 2.4, {HOLDOUT_START.date()} → {result.data_end.date()}, snapshot {result.snapshot_id} "
            f"({result.fingerprint})")


def trial_metrics(result: HoldoutResult, dsr: DsrVerdict, commit: str | None) -> dict[str, Any]:
    """Entry for the trial log (``sharpe_per_period`` feeds a later empirical V[SR_n])."""
    m = result.metrics
    return {
        "protocol": HOLDOUT_PROTOCOL, "snapshot_id": result.snapshot_id, "fingerprint": result.fingerprint,
        "commit": commit, "data_end": str(result.data_end.date()), "holdout_years": result.holdout_years,
        "sharpe": dsr.sharpe, "sharpe_per_period": dsr.sharpe_per_period, "n_obs": dsr.n_obs,
        "skewness": dsr.skewness, "kurtosis": dsr.kurtosis, "num_trials": dsr.num_trials,
        "dsr_probability": dsr.probability, "dsr_z": dsr.z_score, "sr0_annualised": dsr.sr0_annualised,
        "required_sharpe": dsr.required_sharpe, "passed": dsr.passed,
        "n_trades": m["n_trades"], "net_pnl_eur": m["net_pnl_eur"], "max_drawdown": m["max_drawdown"],
        "pairs_per_fold": {str(f.year): [mdl.pair_id for mdl in f.models] for f in result.folds},
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return str(value)


def to_json_dict(result: HoldoutResult, dsr: DsrVerdict, commit: str | None) -> dict[str, Any]:
    """Complete trial record (trades and daily equity included)."""
    def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return json.loads(frame.to_json(orient="records", date_format="iso")) if not frame.empty else []

    daily = result.portfolio.daily.reset_index() if not result.portfolio.daily.empty else pd.DataFrame()
    engine = result.portfolio.config.engine
    return {
        "protocol": HOLDOUT_PROTOCOL, "snapshot_id": result.snapshot_id, "fingerprint": result.fingerprint,
        "commit": commit, "scanner_spec": SCANNER_SPEC_VERSION, "scanner_rules": asdict(result.rules),
        "universe": [m.ticker for m in result.universe],
        "engine": {**{k: v for k, v in asdict(engine).items() if k != "tax_model"},
                   "tax_model": engine.tax_model.describe()},
        "portfolio": {k: v for k, v in asdict(result.portfolio.config).items() if k != "engine"},
        "window": {"start": str(HOLDOUT_START.date()), "end": str(result.data_end.date()),
                   "years": result.holdout_years},
        "folds": _json_safe([{"year": f.year, "train_end": str(f.train_window[1].date()),
                              "pairs": [asdict(m) | {"ou": None} for m in f.models]} for f in result.folds]),
        "metrics": _json_safe(result.metrics), "dsr": _json_safe(asdict(dsr) | {"passed": dsr.passed}),
        "trades": records(result.portfolio.trades), "blocked": records(result.portfolio.blocked),
        "daily": records(daily[["date", "equity", "drawdown", "gross_exposure", "open_pairs"]]) if not daily.empty else [],
    }


def _fmt(value: Any, pattern: str = "{:.2f}") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return pattern.format(value)


def tax_schedule(model: TransactionTaxModel, universe: Sequence[UniverseMember]) -> str:
    """Rate steps of every tax that touches ``universe`` (for the pre-flight printout), e.g. ``FR_FTT 0.2 % ab …``."""
    tickers = [m.ticker for m in universe]
    parts: list[str] = []
    for name in dict.fromkeys(r.name for r in model.rules):
        steps = [r for r in model.rules if r.name == name and any(r.covers(t) for t in tickers)]
        if steps:
            parts.append(f"{name} " + " / ".join(f"{r.rate:.2%} ab {r.in_force.date()}" for r in steps))
    return " | ".join(parts) or "keine Steuern"


def print_plan(plan: HoldoutPlan) -> None:
    """Pre-flight summary (no result, no holdout price)."""
    print("\n" + LINE)
    print(f"🔒 HOLDOUT-TRIAL PFAD A1 (EUR-Anker) - PRE-FLIGHT | Snapshot {plan.snapshot_id} ({plan.fingerprint})")
    print(LINE)
    print(f"  Fenster {HOLDOUT_START.date()} → {plan.data_end.date()} ({plan.holdout_years:.2f} J.) | Refits Ende "
          f"{plan.years[0] - 1}…{plan.years[-1] - 1} | Handelsjahre {', '.join(map(str, plan.years))}")
    print(f"  Universum: {plan.universe_size} Namen (EUR-Sleeve: {len(HOLDOUT_UNIVERSE)}) | Scanner v3.1 | Entry ±{HOLDOUT_ENGINE.z_entry} / "
          f"Exit ±{HOLDOUT_ENGINE.z_exit} / Stop ±{HOLDOUT_ENGINE.z_stop} | Kapitalbasis {HOLDOUT_CAPITAL_EUR:,.0f} EUR")
    print(f"  Trial-Log: {plan.prior_trials if plan.prior_trials is not None else '?'} Einträge "
          f"(erwartet {plan.expected_prior_trials}) → dieser Trial N = {plan.expected_prior_trials + 1} | "
          f"Commit {plan.commit or 'unbekannt'}")
    print(f"  Kaufsteuern (#14, Stichtag = Settlement T+2): "
          f"{tax_schedule(HOLDOUT_ENGINE.tax_model, HOLDOUT_UNIVERSE)}")
    t_est = int(round(plan.holdout_years * TRADING_DAYS_PER_YEAR))
    print(f"  Kriterium: DSR ≥ {DSR_PASS_PROBABILITY:.0%} → bei T ≈ {t_est}, N = {plan.expected_prior_trials + 1} "
          f"(normal) Sharpe ≥ {_fmt(required_sharpe(plan.expected_prior_trials + 1, t_est))}")
    for warning in plan.warnings:
        print(f"  ⚠️  {warning}")
    for problem in plan.problems:
        print(f"  ❌ [{problem.code}] {problem.message}")
    print("  " + ("✅ Pre-flight bestanden." if plan.ok else "❌ Pre-flight nicht bestanden - kein Trial."))
    print(LINE)


def print_report(result: HoldoutResult, dsr: DsrVerdict) -> None:
    """Human-readable trial report (printed only after registration)."""
    m = result.metrics
    engine = result.portfolio.config.engine
    print("\n" + LINE)
    print(f"🧪 HOLDOUT-TRIAL PFAD A1 | {HOLDOUT_START.date()} → {result.data_end.date()} | Snapshot "
          f"{result.snapshot_id} ({result.fingerprint}) | Trial N = {dsr.num_trials}")
    print(LINE)
    print("🔁 Refits (jeweils Ende des Vorjahres, expandierendes Fenster ab 2014-01-01)")
    for fold in result.folds:
        pairs = ", ".join(
            f"{mdl.pair_id} (β {mdl.beta:.2f}, t½ {mdl.half_life_days:.1f}d, W {rolling_window_bars(mdl.half_life_days, engine)}, "
            f"Hold ≤ {max_hold_bars(mdl.half_life_days, engine)})" for mdl in fold.models) or "keine Paare"
        print(f"  {fold.year}: Train → {fold.train_window[1].date()} | {pairs}")
    if not result.pair_stats.empty:
        print("\n📊 Je Paar")
        print(result.pair_stats.to_string())
        print("\n📅 Je Jahr (Exit-Jahr)")
        print(result.year_stats.to_string())
    costs = m["costs_eur"]
    print("\n📈 Portfolio (netto, täglich, MtM)")
    print(f"  Sharpe {_fmt(m['sharpe'])} | je Jahr " + ", ".join(f"{y}: {_fmt(s)}" for y, s in m["sharpe_by_year"].items()))
    print(f"  Netto-PnL {m['net_pnl_eur']:+,.2f} EUR (brutto {m['gross_pnl_eur']:+,.2f}) = {m['return_on_capital']:+.2%} "
          f"({_fmt(m['annualised_return'] * 100, '{:+.2f}')} % p.a.) | MaxDD {m['max_drawdown']:.2%}, Recovery "
          f"{m['recovery_days']} Tage{'' if m['recovered'] else ' (nicht erholt)'}")
    print(f"  Trades {m['n_trades']} ({_fmt(m['trades_per_year'], '{:.1f}')}/Jahr), Trefferquote "
          f"{_fmt(m['win_rate'] * 100, '{:.1f} %')}, Ø netto {_fmt(m['avg_net_per_trade'], '{:+.2f}')} EUR | Exits "
          f"{m['exit_reasons']}")
    print(f"  Kosten: Spread {costs['spread_cost']:,.2f} | Kommission {costs['commission']:,.2f} | Leihe "
          f"{costs['borrow_cost']:,.2f} | Steuern {costs['transaction_tax']:,.2f} EUR | Trades mit IT/FR-Bein "
          f"{m.get('trades_with_it_fr_leg', 'n/a')} | Trades mit nicht modellierter FTT: "
          f"{m['trades_with_unmodelled_ftt_leg']}")
    print("\n🧮 Deflated Sharpe Ratio (Bailey & López de Prado 2014, V[SR_n] = 1/(T-1))")
    print(f"  T {dsr.n_obs} | Skew {dsr.skewness:+.2f} | Kurtosis {dsr.kurtosis:.2f} | N {dsr.num_trials} | "
          f"SR0 ann. {_fmt(dsr.sr0_annualised)} | benötigte Sharpe {_fmt(dsr.required_sharpe)}")
    print(f"  DSR {_fmt(dsr.probability * 100, '{:.1f} %')} (z {_fmt(dsr.z_score, '{:+.2f}')}σ) | PSR (N = 1) "
          f"{_fmt(dsr.psr_probability * 100, '{:.1f} %')}")
    print("\n📝 Informativ (nicht bindend): G5 ≥ 50 Holdout-Trades "
          f"{'✅' if m['n_trades'] >= 50 else '❌'} ({m['n_trades']}) · G6 MaxDD < 15 % "
          f"{'✅' if abs(m['max_drawdown']) < 0.15 else '❌'}")
    print("\n" + (f"✅ DSR ≥ {DSR_PASS_PROBABILITY:.0%}: Hypothese überlebt den Holdout." if dsr.passed else
                  f"❌ DSR < {DSR_PASS_PROBABILITY:.0%}: EUR-only Daily-Hypothese geschlossen - kein erneuter Lauf auf "
                  "2020-2026 mit anderen Einstellungen."))
    print(LINE)


def execute_trial(snapshot: DailySnapshot, *, confirm_trial: bool, log_path: Path = TRIAL_LOG_PATH,
                  expected_prior_trials: int = PREREGISTERED_PRIOR_TRIALS,
                  universe: Sequence[UniverseMember] = HOLDOUT_UNIVERSE) -> int:
    """Pre-flight, then (only with ``confirm_trial``) simulate → register → save → print. Returns the exit code."""
    plan = preflight(snapshot, log_path=log_path, expected_prior_trials=expected_prior_trials, universe=universe)
    print_plan(plan)
    if not plan.ok:
        return plan.exit_code
    if not confirm_trial:
        logger.info("ℹ️  Nur Pre-flight. Der Trial (einmalig, N %d → %d) läuft ausschließlich mit --confirm-trial.",
                    expected_prior_trials, expected_prior_trials + 1)
        return EXIT_PREFLIGHT_ONLY
    result = run_holdout(snapshot, universe=universe)
    dsr = evaluate_dsr(result.portfolio.daily.get("daily_return", pd.Series(dtype=float)), result.metrics["sharpe"],
                       expected_prior_trials + 1)
    try:
        num_trials = register_trial(trial_description(result), metrics=trial_metrics(result, dsr, plan.commit),
                                    log_path=log_path)
    except TrialLogError as exc:
        logger.error("❌ Trial nicht registriert (%s) - Ergebnis wird nicht angezeigt.", exc)
        return EXIT_TRIAL_LOG
    if num_trials != dsr.num_trials:
        logger.warning("⚠️  Trial-Log hat nach der Registrierung N = %d (erwartet %d) - DSR mit N = %d neu berechnet.",
                       num_trials, dsr.num_trials, num_trials)
        dsr = evaluate_dsr(result.portfolio.daily.get("daily_return", pd.Series(dtype=float)), result.metrics["sharpe"],
                           num_trials)
    path = snapshot.directory / REPORT_FILE
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(to_json_dict(result, dsr, plan.commit), handle, indent=2, ensure_ascii=False, default=str)
        logger.info("💾 Trial-Report gespeichert: %s", path)
    except OSError as exc:
        logger.error("❌ Trial-Report nicht gespeichert (%s) - Trial ist registriert, Ergebnis folgt.", exc)
    print_report(result, dsr)
    return EXIT_PASS if dsr.passed else EXIT_FAIL


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (pre-flight by default; the trial itself only with ``--confirm-trial``)."""
    parser = argparse.ArgumentParser(description="Holdout-Trial Pfad A1 (EUR-Anker) - einmalig, registriert.")
    parser.add_argument("--snapshot", type=Path, default=None, help="Snapshot-Verzeichnis (Default: neuester)")
    parser.add_argument("--trial-log", type=Path, default=TRIAL_LOG_PATH, help="Trial-Log (Default data/dsr_trial_log.json)")
    parser.add_argument("--expected-prior-trials", type=int, default=PREREGISTERED_PRIOR_TRIALS,
                        help="Einträge im Trial-Log vor diesem Trial (vorregistriert: 4)")
    parser.add_argument("--confirm-trial", action="store_true",
                        help="Holdout 2020-heute EINMALIG auswerten und als Trial registrieren")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        snapshot = load_snapshot(args.snapshot or latest_snapshot_dir())
    except SnapshotIntegrityError as exc:
        logger.error("❌ %s", exc)
        return EXIT_SNAPSHOT
    return execute_trial(snapshot, confirm_trial=args.confirm_trial, log_path=args.trial_log,
                         expected_prior_trials=args.expected_prior_trials)


if __name__ == "__main__":
    sys.exit(main())
