"""Inner walk-forward validation 2017-2019 of the daily pair strategy (Phase D4, dev window only).

Protocol
--------
For each validation year Y ∈ {2017, 2018, 2019}:
  1. Refit at the end of Y-1: the frozen scanner (``SCANNER_SPEC_VERSION``,
     spec v3.1 since run 5) with the within-group test space (``INNER_WF_RULES``
     = ``SelectionRules()``; runs 2/3 were cross-group) runs on
     2014-01-01 → (Y-1)-12-31 and selects the pairs with their train-window
     β, α and OU half-life.
  2. Trading year Y: the z-score engine (entry ±2.4 / exit ±0.5 / stop ±3.8,
     ``INNER_WF_ENGINE``, rule change #10) trades the selected pairs inside the
     portfolio constraints (max 3 pairs, |Z| priority, max 2 pairs per ticker,
     10 000 EUR gross per trade, full cost matrix, capital base 20 000 EUR).
     Entries only in year Y;
     positions still open at the end of Y are managed with their own model
     until they exit. Everything open on 2019-12-31 is liquidated there.
Data before each trading year is used only for the rolling z-score warm-up.
Nothing after ``DEV_END`` is read (scanner lock + frames cut at DEV_END).

Gates (definitions fixed before this module was run on real data)
    G4  annualised Sharpe of the net daily returns 2017-2019 > 0.8
    G5  ≥ 30 trades in 2017-2019 and projected holdout trades ≥ 50
        (trade rate per year × length of the holdout window)
    G6  max drawdown < 15 % and recovery (trough → new high) < 120 trading days
Informative checks from the research plan (not binding here): Sharpe > 0 in
≥ 2 of 3 years, no pair > 40 % of the net PnL, Sharpe vs. the ≈ 1.09 the
holdout needs for DSR ≥ 95 % (N = 5, T ≈ 1 700).

Runs (dev window only, no holdout contact; protocol in DOCUMENTATION.md §4d)
    run 1  scanner v1 within-group, entry ±2.4, capital 30 000: 6 trades, win rate 83.3 %,
           Ø net +88 EUR/trade, MaxDD -1.72 %, Sharpe 0.48 → G4 ❌, G5 ❌ (cash drag)
    run 2  scanner v1 cross-group, entry ±2.0, capital 30 000: 11 trades, Ø net +30 EUR/trade,
           costs 32.1 % of gross, 1 pair per fold (RED.MC/ENG.MC) → G5 ❌
    run 3  scanner v2 cross-group (β (0.4, 2.2), stability 30 %), entry ±2.4, capital 20 000:
           β relaxation without effect, stage 2 (BH over m = 153 pairs) blocks
    run 4  scanner v3 within-group (q 0.35, β (0.4, 2.2), stability 45 %), entry ±2.4, capital 20 000
           (rule change #8, derived from the near-miss diagnostics #7): EDP.LS/NTGY.MC 100 % win rate,
           +800.49 EUR net; EDP.LS/ENEL.MI (fold 2017, BH p > 0.25: admitted only by q 0.35) -377.84 EUR
    run 5  scanner v3.1 within-group (q 0.25, β (0.4, 2.2), stability 45 %), entry ±2.1, capital 20 000
           (rule change #9, derived from run 4): EDP.LS/NTGY.MC -957 EUR net (reported)
    run 5b scanner v3.1 within-group, entry ±2.4, capital 20 000 - current defaults (rule change #10):
           reported 9 trades on 2 pairs, +1 329 EUR net, Sharpe ≈ 0.85-0.90 → G4 ✅, G5 ❌
           Runs 1-5 are reproducible via explicit ``rules`` / ``portfolio`` (``SCANNER_SPEC_V1_RULES``,
           ``INNER_WF_RUN3_RULES``, ``INNER_WF_RUN4_RULES`` + ``INNER_WF_RUN4_ENGINE``, ``INNER_WF_RUN5_ENGINE``).
    #11    path B: default universe ``DAILY_RESEARCH_UNIVERSE`` (EUR sleeve + UK sleeve CNA.L/NG.L/SSE.L,
           BH per currency sleeve, no cross-currency pairs) and purchase taxes of ``src.analysis.cost_model``
           (ES FTT 0.2 % from 2021-01-14, UK SDRT 0.5 %) in scanner stage 6 and in the booked trade costs.
           No tax applies to an EUR pair in 2017-2019, so runs 1-5b are unchanged on their snapshots.
    run 6  #11 defaults on the EUR + UK snapshot (reported): UK sleeve 0 pairs, EUR pairs as in run 5b
           (+1 329.57 EUR, win rate 88.9 %). Reproducible with ``universe=DAILY_RESEARCH_UNIVERSE_11`` and
           ``INNER_WF_RUN6_RULES`` (universe stage-0 calendar).
    #12    USD sleeve (11 US utilities, own BH family and own stage-0 calendar per currency sleeve) in the
           default universe; fills stay pair-local (t+1 close of the pair's own market, US close ≈ 22:00 CET),
           the portfolio calendar is the union of all pairs' trading days. Per-sleeve trade table in the report.
    run 7  #12 defaults on the EUR + UK + US snapshot (server, reported): 32 trades, Sharpe 0.28 → G4 ❌; USD sleeve
           23 trades, -646.07 EUR, win rate 39.1 %; EUR sleeve as in run 5b (9 trades, +1 329.57 EUR, 88.9 %).
           Reproducible with ``universe=DAILY_RESEARCH_UNIVERSE_12`` (rules = defaults).
    #13    stopping rule of #12 applied, path B abandoned: default universe = EUR sleeve alone (path A, the universe of
           runs 1-5b). No threshold, engine or gate changed. The holdout trial lives in ``holdout_trial.py``.
    #14    final cost lock before the holdout: IT FTT (0.1 %, 0.2 % from 2026) and FR FTT (0.2 %, 0.3 % from 2017,
           0.4 % from 2025-04-01) join ``DEFAULT_TAX_MODEL`` (stage 6 and booked costs of ``INNER_WF_ENGINE``). Runs
           5b-7 selected no pair with an IT/FR leg, so their results are unchanged; ``INNER_WF_ENGINE_11`` is the engine
           they ran with (tax registry ``TAX_MODEL_11`` of #11-#13). The run-4/5 engines are pinned to ``TAX_MODEL_11``
           (run 4 traded EDP.LS/ENEL.MI); runs 1/2 need ``EngineConfig(z_entry=2.4 / 2.0, tax_model=TAX_MODEL_11)``.

Usage (research container)::

    python3 -m src.backtest.inner_walk_forward --save
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Final

import pandas as pd

from src.analysis.cost_model import TAX_MODEL_11
from src.analysis.daily_scanner import (
    SCANNER_SPEC_V2_RULES, SCANNER_SPEC_V3_RULES, SCANNER_SPEC_VERSION, SELECTED, ScanReport, SelectionRules,
    scan_window,
)
from src.data.daily_fetcher import DailySnapshot, SnapshotIntegrityError, latest_snapshot_dir, load_snapshot
from src.data.daily_universe import (
    DAILY_RESEARCH_UNIVERSE, DEV_END, DEV_START, HOLDOUT_START, INNER_VALIDATION_YEARS, UniverseMember, currency_of,
)
from src.portfolio.portfolio_engine import (
    BLOCK_CAPACITY, BLOCK_TICKER, DEFAULT_CAPITAL_BASE_EUR, TRADING_DAYS_PER_YEAR, PairSchedule, PortfolioConfig,
    PortfolioEngine, PortfolioResult, annualized_sharpe, drawdown_stats,
)
from src.signals.zscore_engine import (
    DAILY_Z_ENTRY, EngineConfig, PairModel, max_hold_bars, pair_frame_from_snapshot, rolling_window_bars,
)

logger = logging.getLogger(__name__)

LINE: Final[str] = "=" * 118

# Defaults since rule change #10 (27.09.2026, run 5b): frozen scanner spec v3.1 as is (within-group test space,
# q = 0.25, β ∈ (0.4, 2.2), β stability 45 %), the daily engine at entry ±2.4 (``DAILY_Z_ENTRY``, = live
# ``Z_ENTRY``) and a capital base of 20 000 EUR. Run 5 (spec v3.1, entry ±2.1) stays reproducible via
# ``INNER_WF_RUN5_ENGINE``, run 4 (spec v3, entry ±2.4) via ``INNER_WF_RUN4_RULES`` and ``INNER_WF_RUN4_ENGINE``,
# run 3 (spec v2, cross-group, entry ±2.4) via ``INNER_WF_RUN3_RULES`` and the same engine.
# Rule change #14: ``INNER_WF_ENGINE`` prices the IT/FR FTT (``DEFAULT_TAX_MODEL``); the historical engines keep the
# tax registry they ran with (``TAX_MODEL_11``: ES FTT, UK SDRT - it taxes no EUR pair in 2017-2019).
INNER_WF_RULES: Final[SelectionRules] = SelectionRules()
INNER_WF_RUN3_RULES: Final[SelectionRules] = replace(SCANNER_SPEC_V2_RULES, within_group_only=False)
INNER_WF_RUN4_RULES: Final[SelectionRules] = SCANNER_SPEC_V3_RULES
INNER_WF_ENGINE: Final[EngineConfig] = EngineConfig(z_entry=DAILY_Z_ENTRY)
INNER_WF_ENGINE_11: Final[EngineConfig] = EngineConfig(z_entry=DAILY_Z_ENTRY, tax_model=TAX_MODEL_11)   # runs 5b-7
INNER_WF_RUN4_ENGINE: Final[EngineConfig] = EngineConfig(z_entry=2.4, tax_model=TAX_MODEL_11)
INNER_WF_RUN5_ENGINE: Final[EngineConfig] = EngineConfig(z_entry=2.1, tax_model=TAX_MODEL_11)
# Run 6 (#11, EUR + UK = ``DAILY_RESEARCH_UNIVERSE_11``) used the universe calendar at stage 0 (#12: per sleeve).
INNER_WF_RUN6_RULES: Final[SelectionRules] = SelectionRules(calendar_family="global")
INNER_WF_CAPITAL_EUR: Final[float] = DEFAULT_CAPITAL_BASE_EUR


@dataclass(frozen=True, slots=True)
class GateThresholds:
    """Pass criteria of the inner walk-forward (binding G4-G6, informative plan checks)."""

    g4_min_sharpe: float = 0.8
    g5_min_trades: int = 30
    g5_min_projected_holdout_trades: float = 50.0
    g6_max_drawdown: float = 0.15
    g6_max_recovery_days: int = 120
    plan_min_positive_years: int = 2
    plan_max_pair_pnl_share: float = 0.40
    plan_required_holdout_sharpe: float = 1.09


@dataclass(frozen=True, slots=True)
class GateResult:
    """One gate: criterion, measured value and verdict."""

    gate: str
    criterion: str
    value: str
    passed: bool
    binding: bool


@dataclass(slots=True)
class FoldResult:
    """Refit of one fold and its in-sample reference run."""

    year: int
    train_window: tuple[pd.Timestamp, pd.Timestamp]
    scan: ScanReport
    models: list[PairModel]
    is_sharpe: float = float("nan")
    is_trades: int = 0


@dataclass(slots=True)
class InnerWalkForwardResult:
    """Everything the report and the gates need."""

    snapshot_id: str
    fingerprint: str
    folds: list[FoldResult]
    portfolio: PortfolioResult
    metrics: dict[str, Any]
    gates: list[GateResult]
    thresholds: GateThresholds
    holdout_years: float
    rules: SelectionRules
    pair_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    year_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    sleeve_stats: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def passed(self) -> bool:
        """True if every binding gate passed."""
        return all(g.passed for g in self.gates if g.binding)


# ---------------------------------------------------------------------------
# Folds and schedules
# ---------------------------------------------------------------------------
def fold_models(report: ScanReport) -> list[PairModel]:
    """Pair models (train-window β, α, t½) of the pairs the scanner selected."""
    if report.pairs.empty:
        return []
    selected = report.pairs[report.pairs["stage"] == SELECTED]
    return [PairModel.from_scan_row(row) for row in selected.to_dict("records")]


def rule_deviations(rules: SelectionRules) -> dict[str, Any]:
    """Selection rules that differ from the frozen scanner spec (``SelectionRules()``; empty dict = frozen)."""
    frozen = asdict(SelectionRules())
    return {name: value for name, value in asdict(rules).items() if frozen[name] != value}


def build_schedules(snapshot: DailySnapshot, models: Sequence[PairModel], entry_start: pd.Timestamp,
                    entry_end: pd.Timestamp, label: str, data_end: pd.Timestamp = DEV_END) -> list[PairSchedule]:
    """One schedule per model; frames end at ``data_end`` (≤ DEV_END) and start with the full history.

    Raises:
        ValueError: if ``data_end`` lies in the holdout.
    """
    if data_end > DEV_END:
        raise ValueError(f"Datenende {data_end.date()} liegt im Holdout (DEV_END {DEV_END.date()}).")
    return [PairSchedule(model=m, frame=pair_frame_from_snapshot(snapshot, m, end=data_end), entry_start=entry_start,
                         entry_end=entry_end, label=label) for m in models]


def holdout_length_years(snapshot: DailySnapshot) -> float:
    """Length of the holdout window in years (from the snapshot calendar, no data values used)."""
    last = snapshot.manifest.get("calendar", {}).get("last")
    end = pd.Timestamp(last) if last else pd.Timestamp.today().normalize()
    return max((end - HOLDOUT_START).days / 365.25, 0.0)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def trade_statistics(trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-pair and per-year trade tables (exit year)."""
    if trades.empty:
        return pd.DataFrame(), pd.DataFrame()

    def table(groups: Any) -> pd.DataFrame:
        return groups.agg(trades=("net_pnl", "size"), net_eur=("net_pnl", "sum"), gross_eur=("gross_pnl", "sum"),
                          win_rate=("net_pnl", lambda s: float((s > 0).mean())), avg_net=("net_pnl", "mean"),
                          avg_bars=("bars_held", "mean"), costs_eur=("cost_total", "sum")).round(3)

    frame = trades.assign(cost_total=trades["spread_cost"] + trades["commission"] + trades["borrow_cost"]
                          + trades["transaction_tax"],
                          year=pd.to_datetime(trades["exit_date"]).dt.year)
    return table(frame.groupby("pair_key")), table(frame.groupby("year"))


def sleeve_statistics(folds: Sequence[FoldResult], trades: pd.DataFrame,
                      universe: Sequence[UniverseMember]) -> pd.DataFrame:
    """Per currency sleeve (#12): selected pairs per fold, trades, net PnL and win rate.

    Pairs never cross currencies, so the sleeve of a pair is the currency of either leg.
    """
    currency = currency_of(tuple(universe))
    sleeves = list(dict.fromkeys(currency.values()))
    trade_sleeve = (trades["pair_key"].map(lambda key: currency.get(str(key).split("/")[0], "?"))
                    if not trades.empty else pd.Series(dtype=object))
    rows: list[dict[str, Any]] = []
    for sleeve in sleeves:
        mine = trades[trade_sleeve == sleeve] if not trades.empty else trades
        n = int(len(mine))
        rows.append({
            "sleeve": sleeve,
            **{str(f.year): sum(currency.get(m.dependent) == sleeve for m in f.models) for f in folds},
            "trades": n, "net_eur": round(float(mine["net_pnl"].sum()), 2) if n else 0.0,
            "win_rate": round(float((mine["net_pnl"] > 0).mean()), 3) if n else float("nan"),
        })
    return pd.DataFrame(rows)


def compute_metrics(result: PortfolioResult, folds: Sequence[FoldResult], holdout_years: float,
                    thresholds: GateThresholds) -> dict[str, Any]:
    """Portfolio, trade and funnel statistics of the validation run."""
    daily, trades, blocked = result.daily, result.trades, result.blocked
    capital = result.config.initial_capital_eur
    returns = daily["daily_return"] if not daily.empty else pd.Series(dtype=float)
    dd = drawdown_stats(daily["equity"]) if not daily.empty else drawdown_stats(pd.Series(dtype=float))
    years = sorted({d.year for d in daily.index}) if not daily.empty else []
    yearly_sharpe = {int(y): annualized_sharpe(returns[returns.index.year == y]) for y in years}
    yearly_pnl = {int(y): float(returns[returns.index.year == y].sum() * capital) for y in years}
    n_trades = int(len(trades))
    n_years = max(len(years), 1)
    pair_years = sum(len(f.models) for f in folds)
    net_total = float(trades["net_pnl"].sum()) if n_trades else 0.0
    pair_net = trades.groupby("pair_key")["net_pnl"].sum() if n_trades else pd.Series(dtype=float)
    max_pair_share = float(pair_net.max() / net_total) if n_trades and net_total > 0 else float("nan")
    costs = {k: float(trades[k].sum()) if n_trades else 0.0
             for k in ("spread_cost", "commission", "borrow_cost", "transaction_tax")}
    gross_abs = float(trades["gross_pnl"].abs().sum()) if n_trades else 0.0
    return {
        "sharpe": annualized_sharpe(returns),
        "sharpe_by_year": yearly_sharpe,
        "net_pnl_by_year": yearly_pnl,
        "net_pnl_eur": net_total,
        "gross_pnl_eur": float(trades["gross_pnl"].sum()) if n_trades else 0.0,
        "return_on_capital": net_total / capital,
        "annualised_return": (net_total / capital) / n_years,
        "max_drawdown": dd.max_drawdown,
        "drawdown_peak": None if dd.peak_date is None else str(dd.peak_date.date()),
        "drawdown_trough": None if dd.trough_date is None else str(dd.trough_date.date()),
        "drawdown_recovery": None if dd.recovery_date is None else str(dd.recovery_date.date()),
        "recovery_days": dd.recovery_bars,
        "recovered": dd.recovered or dd.max_drawdown == 0.0,
        "longest_underwater_days": dd.longest_underwater_bars,
        "n_trades": n_trades,
        "trades_per_year": n_trades / n_years,
        "trades_per_pair_year": n_trades / pair_years if pair_years else float("nan"),
        "projected_holdout_trades": n_trades / n_years * holdout_years,
        "win_rate": float((trades["net_pnl"] > 0).mean()) if n_trades else float("nan"),
        "avg_net_per_trade": float(trades["net_pnl"].mean()) if n_trades else float("nan"),
        "median_bars_held": float(trades["bars_held"].median()) if n_trades else float("nan"),
        "exit_reasons": trades["reason"].value_counts().to_dict() if n_trades else {},
        "costs_eur": costs,
        "cost_share_of_abs_gross": (sum(costs.values()) / gross_abs) if gross_abs > 0 else float("nan"),
        "max_pair_share_of_net": max_pair_share,
        "entry_signal_days": result.entry_signals,
        "blocked_capacity": int((blocked["reason"] == BLOCK_CAPACITY).sum()) if not blocked.empty else 0,
        "blocked_ticker_limit": int((blocked["reason"] == BLOCK_TICKER).sum()) if not blocked.empty else 0,
        "avg_gross_exposure": float(daily["gross_exposure"].mean()) if not daily.empty else 0.0,
        "max_gross_exposure": float(daily["gross_exposure"].max()) if not daily.empty else 0.0,
        "avg_open_pairs": float(daily["open_pairs"].mean()) if not daily.empty else 0.0,
        "pair_years": pair_years,
        "positive_years": sum(1 for s in yearly_sharpe.values() if math.isfinite(s) and s > 0),
    }


def _fmt(value: float, pattern: str = "{:.2f}") -> str:
    return "n/a" if value is None or (isinstance(value, float) and not math.isfinite(value)) else pattern.format(value)


def evaluate_gates(metrics: dict[str, Any], thresholds: GateThresholds) -> list[GateResult]:
    """Binding gates G4-G6 and the informative plan checks."""
    sharpe = metrics["sharpe"]
    recovery_ok = metrics["recovery_days"] < thresholds.g6_max_recovery_days
    return [
        GateResult("G4", f"Sharpe (netto, 2017-2019) > {thresholds.g4_min_sharpe}", _fmt(sharpe),
                   math.isfinite(sharpe) and sharpe > thresholds.g4_min_sharpe, True),
        GateResult("G5", f"≥ {thresholds.g5_min_trades} Trades und ≥ {thresholds.g5_min_projected_holdout_trades:.0f} "
                         "erwartete Holdout-Trades",
                   f"{metrics['n_trades']} Trades, {_fmt(metrics['projected_holdout_trades'], '{:.1f}')} erwartet",
                   metrics["n_trades"] >= thresholds.g5_min_trades
                   and metrics["projected_holdout_trades"] >= thresholds.g5_min_projected_holdout_trades, True),
        GateResult("G6", f"MaxDD < {thresholds.g6_max_drawdown:.0%} und Recovery < {thresholds.g6_max_recovery_days} "
                         "Handelstage",
                   f"{_fmt(metrics['max_drawdown'] * 100, '{:.2f}')} %, Recovery {metrics['recovery_days']} Tage"
                   + ("" if metrics["recovered"] else " (noch nicht erholt)"),
                   abs(metrics["max_drawdown"]) < thresholds.g6_max_drawdown and recovery_ok, True),
        GateResult("Plan", f"Sharpe > 0 in ≥ {thresholds.plan_min_positive_years} von 3 Jahren",
                   f"{metrics['positive_years']} Jahre", metrics["positive_years"] >= thresholds.plan_min_positive_years,
                   False),
        GateResult("Plan", f"kein Paar > {thresholds.plan_max_pair_pnl_share:.0%} des Netto-PnL",
                   _fmt(metrics["max_pair_share_of_net"] * 100, "{:.1f} %"),
                   math.isfinite(metrics["max_pair_share_of_net"])
                   and metrics["max_pair_share_of_net"] <= thresholds.plan_max_pair_pnl_share, False),
        GateResult("Plan", f"Sharpe ≥ {thresholds.plan_required_holdout_sharpe} (nötig für DSR ≥ 95 % im Holdout)",
                   _fmt(sharpe), math.isfinite(sharpe) and sharpe >= thresholds.plan_required_holdout_sharpe, False),
    ]


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_inner_walk_forward(
    snapshot: DailySnapshot, *, rules: SelectionRules | None = None, portfolio: PortfolioConfig | None = None,
    thresholds: GateThresholds | None = None, universe: Sequence[UniverseMember] = DAILY_RESEARCH_UNIVERSE,
    years: Sequence[int] = INNER_VALIDATION_YEARS, include_is_reference: bool = True,
) -> InnerWalkForwardResult:
    """Annual refit (end of Y-1) and portfolio trading in Y for every validation year.

    Defaults are the specification of rule change #10 (run 5b): ``INNER_WF_RULES`` (frozen spec v3.1,
    within-group pairs) and a portfolio with ``INNER_WF_ENGINE`` (entry ±2.4) on ``INNER_WF_CAPITAL_EUR``
    (20 000 EUR). Pass ``rules`` / ``portfolio`` explicitly to reproduce runs 1/2 (``SCANNER_SPEC_V1_RULES``,
    30 000 EUR), run 3 (``INNER_WF_RUN3_RULES``, entry ±2.4), run 4 (``INNER_WF_RUN4_RULES``,
    ``INNER_WF_RUN4_ENGINE``) or run 5 (``INNER_WF_RUN5_ENGINE``, entry ±2.1); ``INNER_WF_ENGINE_11`` is the
    engine of runs 5b-7 (tax registry of #11-#13, without the IT/FR FTT of #14).

    Raises:
        ValueError: if a validation year reaches into the holdout.
    """
    rules = rules or INNER_WF_RULES
    portfolio = portfolio or PortfolioConfig(initial_capital_eur=INNER_WF_CAPITAL_EUR, engine=INNER_WF_ENGINE)
    thresholds = thresholds or GateThresholds()
    if any(pd.Timestamp(f"{y}-12-31") > DEV_END for y in years):
        raise ValueError(f"Validierungsjahre {list(years)} reichen über DEV_END {DEV_END.date()} hinaus.")
    folds: list[FoldResult] = []
    schedules: list[PairSchedule] = []
    for year in years:
        train_end = pd.Timestamp(f"{year - 1}-12-31")
        report = scan_window(snapshot, DEV_START, train_end, universe=universe, rules=rules,
                             tax_model=portfolio.engine.tax_model)
        models = fold_models(report)
        fold = FoldResult(year=year, train_window=(DEV_START, train_end), scan=report, models=models)
        if include_is_reference and models:
            is_run = PortfolioEngine(build_schedules(snapshot, models, DEV_START, train_end, f"IS-{year}",
                                                     data_end=train_end), portfolio).run(DEV_START, train_end)
            fold.is_sharpe = annualized_sharpe(is_run.daily["daily_return"]) if not is_run.daily.empty else float("nan")
            fold.is_trades = len(is_run.trades)
        folds.append(fold)
        schedules += build_schedules(snapshot, models, pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31"),
                                     str(year))
        logger.info("🔁 Fold %d: %d Paare (Train %s → %s)", year, len(models), DEV_START.date(), train_end.date())

    start = pd.Timestamp(f"{min(years)}-01-01")
    result = PortfolioEngine(schedules, portfolio).run(start, DEV_END)
    if not result.trades.empty and pd.to_datetime(result.trades["exit_date"]).max() > DEV_END:
        raise RuntimeError("Holdout-Verletzung: Trade nach DEV_END gebucht.")  # defensive, cannot happen by design
    holdout_years = holdout_length_years(snapshot)
    metrics = compute_metrics(result, folds, holdout_years, thresholds)
    pair_stats, year_stats = trade_statistics(result.trades)
    return InnerWalkForwardResult(
        snapshot_id=str(snapshot.manifest.get("snapshot_id", snapshot.directory.name)), fingerprint=snapshot.fingerprint,
        folds=folds, portfolio=result, metrics=metrics, gates=evaluate_gates(metrics, thresholds),
        thresholds=thresholds, holdout_years=holdout_years, rules=rules, pair_stats=pair_stats,
        year_stats=year_stats, sleeve_stats=sleeve_statistics(folds, result.trades, universe),
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def trade_funnel(result: InnerWalkForwardResult) -> pd.DataFrame:
    """From entry signals to winning trades."""
    m = result.metrics
    trades = result.portfolio.trades
    reasons = m["exit_reasons"]
    rows = [
        ("Einstiegssignale (Signal-Tage, inkl. Wiederholungen blockierter Signale)", m["entry_signal_days"]),
        ("  blockiert: Kapazität (max. Paare)", m["blocked_capacity"]),
        ("  blockiert: Ticker-Limit (max. 2 je Ticker)", m["blocked_ticker_limit"]),
        ("Ausgeführte Trades", m["n_trades"]),
        *[(f"  Exit {reason}", count) for reason, count in sorted(reasons.items())],
        ("Gewinner (netto > 0)", int((trades["net_pnl"] > 0).sum()) if not trades.empty else 0),
        ("Verlierer (netto ≤ 0)", int((trades["net_pnl"] <= 0).sum()) if not trades.empty else 0),
    ]
    return pd.DataFrame(rows, columns=["Stufe", "Anzahl"])


def print_report(result: InnerWalkForwardResult) -> None:
    """Human-readable report of the inner walk-forward."""
    cfg = result.portfolio.config
    engine = cfg.engine
    m = result.metrics
    print("\n" + LINE)
    print(f"🧪 INNERER WALK-FORWARD 2017-2019 | Snapshot {result.snapshot_id} ({result.fingerprint})")
    deviations = rule_deviations(result.rules)
    print(f"Scanner: {SCANNER_SPEC_VERSION} | Testraum: "
          f"{'innerhalb der Gruppen' if result.rules.within_group_only else 'gruppenübergreifend'}"
          + (f" | Abweichung von der Spec: {deviations}" if deviations else ""))
    print(f"Engine: z={engine.zscore_mode} (W={engine.window_half_lives:g}·t½), Exit-Frame {engine.exit_frame}, "
          f"Entry ±{engine.z_entry} / Exit ±{engine.z_exit} / Stop ±{engine.z_stop}, Time-Stop {engine.max_hold_half_lives:g}·t½ "
          f"| {engine.gross_exposure_eur:,.0f} EUR brutto je Trade | Kommission {engine.commission_per_order_eur:.2f} EUR/Order, "
          f"Leihe {engine.borrow_fee_bps_pa:g} bps p.a., Steuern "
          f"{', '.join(sorted({r.name for r in engine.tax_model.rules})) or 'keine'}")
    print(f"Portfolio: max {cfg.max_concurrent_pairs} Paare, max {cfg.max_pairs_per_ticker} je Ticker, "
          f"Kapitalbasis {cfg.initial_capital_eur:,.0f} EUR | Holdout-Länge {result.holdout_years:.1f} J.")
    print(LINE)
    print("🔁 Folds (Refit jeweils Ende des Vorjahres)")
    for fold in result.folds:
        pairs = ", ".join(
            f"{mdl.pair_id} (β {mdl.beta:.2f}, t½ {mdl.half_life_days:.1f}d, W {rolling_window_bars(mdl.half_life_days, engine)}, "
            f"Hold ≤ {max_hold_bars(mdl.half_life_days, engine)})" for mdl in fold.models) or "keine Paare"
        print(f"  {fold.year}: Train {fold.train_window[0].date()} → {fold.train_window[1].date()} | "
              f"IS-Sharpe {_fmt(fold.is_sharpe)} ({fold.is_trades} Trades) | {pairs}")
    print("\n🧮 Trade-Trichter")
    print(trade_funnel(result).to_string(index=False))
    if not result.pair_stats.empty:
        print("\n📊 Je Paar")
        print(result.pair_stats.to_string())
        print("\n📅 Je Jahr (Exit-Jahr)")
        print(result.year_stats.to_string())
    if not result.sleeve_stats.empty:
        print("\n💱 Je Währungs-Sleeve (Paare je Fold, Trades, netto; lokale Renditen auf EUR-Notional = FX-gehedgt "
              "ohne Hedge-Kosten)")
        print(result.sleeve_stats.to_string(index=False))
    print("\n📈 Portfolio 2017-2019 (netto, täglich, MtM)")
    print(f"  Sharpe {_fmt(m['sharpe'])} | je Jahr "
          + ", ".join(f"{y}: {_fmt(s)}" for y, s in m["sharpe_by_year"].items()))
    print(f"  Netto-PnL {m['net_pnl_eur']:+,.2f} EUR (brutto {m['gross_pnl_eur']:+,.2f}) = {m['return_on_capital']:+.2%} "
          f"auf {cfg.initial_capital_eur:,.0f} EUR | je Jahr "
          + ", ".join(f"{y}: {v:+,.0f}" for y, v in m["net_pnl_by_year"].items()))
    print(f"  MaxDD {m['max_drawdown']:.2%} (Hoch {m['drawdown_peak']}, Tief {m['drawdown_trough']}, "
          f"erholt {m['drawdown_recovery'] or ('–' if m['max_drawdown'] == 0 else 'nein')}) | "
          f"Recovery {m['recovery_days']} Tage | "
          f"längste Unterwasserphase {m['longest_underwater_days']} Tage")
    print(f"  Trades {m['n_trades']} ({m['trades_per_year']:.1f}/Jahr, {_fmt(m['trades_per_pair_year'])}/Paar-Jahr), "
          f"Trefferquote {_fmt(m['win_rate'] * 100, '{:.1f} %')}, Ø netto {_fmt(m['avg_net_per_trade'], '{:+.2f}')} EUR, "
          f"Median-Haltedauer {_fmt(m['median_bars_held'], '{:.0f}')} Tage")
    costs = m["costs_eur"]
    print(f"  Kosten: Spread {costs['spread_cost']:,.2f} | Kommission {costs['commission']:,.2f} | Leihe "
          f"{costs['borrow_cost']:,.2f} | Steuern {costs.get('transaction_tax', 0.0):,.2f} EUR = "
          f"{_fmt(m['cost_share_of_abs_gross'] * 100, '{:.1f} %')} des |Brutto-PnL|")
    print(f"  Exposure: Ø brutto {m['avg_gross_exposure']:,.0f} EUR (max {m['max_gross_exposure']:,.0f}), "
          f"Ø offene Paare {m['avg_open_pairs']:.2f}")
    print("\n🚦 Gates")
    gate_rows = [{"Gate": g.gate, "Kriterium": g.criterion, "Wert": g.value,
                  "Ergebnis": ("✅" if g.passed else "❌") + ("" if g.binding else " (informativ)")} for g in result.gates]
    print(pd.DataFrame(gate_rows).to_string(index=False))
    print("\n" + ("✅ G4-G6 bestanden: Holdout-Trial #5 darf vorbereitet werden (Spezifikation vorher einfrieren)."
                  if result.passed else "❌ G4-G6 nicht bestanden: kein Holdout-Trial, N bleibt 4."))
    print(LINE)


def _json_safe(value: Any) -> Any:
    """Recursively replace NaN/inf by None and stringify non-JSON scalars."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return str(value)


def to_json_dict(result: InnerWalkForwardResult) -> dict[str, Any]:
    """JSON-serialisable report (trades and daily equity included)."""
    def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return json.loads(frame.to_json(orient="records", date_format="iso")) if not frame.empty else []

    daily = result.portfolio.daily.reset_index() if not result.portfolio.daily.empty else pd.DataFrame()
    return {
        "snapshot_id": result.snapshot_id, "fingerprint": result.fingerprint, "scanner_spec": SCANNER_SPEC_VERSION,
        "scanner_rules": asdict(result.rules), "scanner_deviations": rule_deviations(result.rules),
        "engine": {**{k: v for k, v in asdict(result.portfolio.config.engine).items() if k != "tax_model"},
                   "tax_model": result.portfolio.config.engine.tax_model.describe()},
        "portfolio": {k: v for k, v in asdict(result.portfolio.config).items() if k != "engine"},
        "thresholds": asdict(result.thresholds), "holdout_years": result.holdout_years,
        "folds": _json_safe([{"year": f.year, "train_end": str(f.train_window[1].date()), "is_sharpe": f.is_sharpe,
                              "is_trades": f.is_trades, "pairs": [asdict(m) | {"ou": None} for m in f.models]}
                             for f in result.folds]),
        "metrics": _json_safe(result.metrics),
        "gates": [asdict(g) for g in result.gates], "passed": result.passed,
        "sleeves": _json_safe(json.loads(result.sleeve_stats.to_json(orient="records"))
                              if not result.sleeve_stats.empty else []),
        "trades": records(result.portfolio.trades), "blocked": records(result.portfolio.blocked),
        "daily": records(daily[["date", "equity", "drawdown", "gross_exposure", "open_pairs"]]) if not daily.empty else [],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (defaults of rule change #10: ``INNER_WF_RULES``, ``INNER_WF_ENGINE``, ``INNER_WF_CAPITAL_EUR``)."""
    parser = argparse.ArgumentParser(description="Inner walk-forward 2017-2019 (dev window only).")
    parser.add_argument("--snapshot", type=Path, default=None, help="Snapshot-Verzeichnis (Default: neuester)")
    parser.add_argument("--capital", type=float, default=INNER_WF_CAPITAL_EUR,
                        help="Kapitalbasis für Renditen und Drawdown (Default 20 000 EUR; Sharpe unabhängig davon)")
    parser.add_argument("--no-is-reference", action="store_true", help="In-Sample-Referenzläufe je Fold auslassen")
    parser.add_argument("--save", action="store_true", help="Report als JSON im Snapshot-Verzeichnis ablegen")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        snapshot = load_snapshot(args.snapshot or latest_snapshot_dir())
    except SnapshotIntegrityError as exc:
        logger.error("❌ %s", exc)
        return 3
    result = run_inner_walk_forward(snapshot, rules=INNER_WF_RULES,
                                    portfolio=PortfolioConfig(initial_capital_eur=args.capital, engine=INNER_WF_ENGINE),
                                    include_is_reference=not args.no_is_reference)
    print_report(result)
    if args.save:
        path = snapshot.directory / "inner_wf_2017-2019.json"
        path.write_text(json.dumps(to_json_dict(result), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        logger.info("💾 Report gespeichert: %s", path)
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
