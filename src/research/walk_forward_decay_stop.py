"""Purged walk-forward study - Trial #4 protocol: frozen entry-frame exits + wall-clock cap.

Research design (pre-registered in code; nothing below is tuned on OOS data)
-----------------------------------------------------------------------------
1. Chronological split: first 60 % of the (causally hour-aligned) grid = TRAIN.
   An EMBARGO of length H (max. holding period) follows the split (López de
   Prado 2018, ch. 7); the OOS TEST window starts after it. Features are causal
   (rolling windows only look back); positions never cross window borders.
2. Pair selection (Engle-Granger) and OU half-life on TRAIN only.
3. Trial #4 hypotheses (fixed, not optimised):
   a) Frozen exit frame (fixes the "mean-drift trap" of trial #3):
          Z_frozen(t) = (R_t - μ_entry) / σ_entry
      REVERSAL, HARD_STOP and DECAY_STOP are evaluated on Z_frozen, so an exit
      "towards the mean" requires the price ratio itself to revert; drift of
      the rolling mean can no longer fake convergence. Entries still use the
      rolling z-score (Z_frozen == Z_rolling at the entry bar).
   b) Holding cap in consistent units (fixes the bars→hours mix-up):
          H = round(2.5 · median t½_bars · h_per_bar)   [wall-clock hours]
      where h_per_bar is the mean wall-clock spacing of the TRAIN grid.
4. In-sample grid for the remaining free parameters (TRAIN only):
       T_decay = m · t½_wall,  m ∈ {off, 0.5, 1.0, 1.5, 2.0}
       γ ∈ {0.80, 0.85, 0.90, 0.95},  W ∈ {1, 6, 12},  guard ∈ {abs 8 bps, IS-q80}
   T_decay is expressed in half-life multiples because under an OU process
   E|Z(t)| = |Z_entry| · 2^(-t/t½): the stop fires only if |Z_frozen| is still
   ≥ γ·|Z_entry| although the OU expectation is 2^(-m) (0.71 / 0.50 / 0.35 / 0.25).
   Objective: MtM business-day Sharpe on TRAIN, neighbourhood-averaged over the
   (m, γ) grid; ≥ MIN_IS_TRADES trades required. "off"/W=1/abs stay in the grid.
5. OOS: the frozen configuration is evaluated ONCE and registered via
   ``register_trial()``; DSR (Bailey & López de Prado 2014) on MtM returns.
   Reference (not a new trial): the registered trial-#3 rule (decay off, W=6,
   8 bps, rolling exits, bars-rule cap) on the same OOS window.

Spread model (``--spread-model``, default ``ratio``):
    ratio: traded series A/B - implicitly β = 1 (legacy, trials #1-#4).
    beta : traded series s_t = ln A − β_IS·ln B with β_IS = OLS slope of ln A on
           ln B on TRAIN (frozen). Z-score, frozen exit frame, half-life/cap and
           the leg weights N_A = 2N/(1+β), N_B = β·2N/(1+β) all refer to s_t.
    Motivation: ln(A/B) = s_t + (β−1)·ln B, i.e. for β ≠ 1 the ratio carries an
    I(1) component - a candidate cause of the mean-drift trap.

``--is-only`` mode: runs steps 1-4 plus (a) the spread specification table
(β_IS, Engle-Granger/ADF p-values and half-lives of A/B vs. s_t), (b) an IS
head-to-head ratio vs. β-spread under identical rules, and (c) the attribution
of exit frame x cap unit (incl. the time-stop / mean-drift decomposition), then
stops. It never simulates the OOS window, never prints OOS statistics and never
writes the trial log.

A full run (OOS evaluation + ``register_trial()``) requires ``--confirm-trial``;
without it the script refuses (exit code 6) so that no trial is registered by
accident.

Usage (inside the research container):
    docker compose --profile research run --rm bot-research \
        python3 -m src.research.walk_forward_decay_stop --is-only
    docker compose --profile research run --rm bot-research \
        python3 -m src.research.walk_forward_decay_stop --is-only --spread-model beta
    docker compose --profile research run --rm bot-research \
        python3 -m src.research.walk_forward_decay_stop --confirm-trial [--spread-model beta]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint

from src.config import (
    CAPITAL_BASE, CAPITAL_PER_LEG, COINT_THRESHOLD, COMMISSION_PER_TRADE, COST_SPREAD_WINDOW_BARS,
    DSR_TRIAL_LOG_PATH, FUNDAMENTAL_VETO_Z, HARD_STOP_LOSS_Z, MAX_ALLOWED_SPREAD_BPS,
    MAX_CONCURRENT_PAIRS, SPREAD_GUARD_IS_QUANTILE, TOP_EU_TICKERS, TRADING_DAYS_PER_YEAR,
    WEATHER_VETO_DELTA_Z, Z_ENTRY, Z_EXIT, ZSCORE_WINDOW_BARS,
)
from src.features.half_life import estimate_ou_half_life
from src.features.microstructure import smooth_spread_frame
from src.features.pair_signals import log_spread
from src.research.compare_subsystems import (
    ExitZReference, MarketData, build_beta_spread_matrices, build_matrices_for_fixed_pairs,
    build_pair_matrices, build_ratio_moment_matrices, build_tradable_matrix, load_market_and_feature_data,
    print_backtest_report, simulate_trades,
)
from src.research.dsr_calculator import (
    TrialLogError, calculate_dsr, legacy_dsr_zscore, load_trial_log, register_trial,
    trial_sr_variance_from_log,
)
from src.research.performance import (
    ReturnStats, daily_mtm_returns, daily_realized_returns, summarize_returns,
)

logger = logging.getLogger(__name__)

SCRIPT_VERSION: str = "walk-forward-decay-stop-v4"
TRAIN_FRACTION: float = 0.6
HALF_LIFE_MULTIPLIER: float = 2.5
DECAY_MULTIPLE_GRID: tuple[float | None, ...] = (None, 0.5, 1.0, 1.5, 2.0)
DECAY_GAMMA_GRID: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95)
SPREAD_WINDOW_GRID: tuple[int, ...] = (1, 6, 12)
GUARD_MODES: tuple[str, ...] = ("abs", "is_quantile")
MIN_IS_TRADES: int = 10
MIN_TRADABLE_TRAIN_BARS: int = 500
DSR_CONFIDENCE: float = 0.95
LINE: str = "=" * 96
CapUnit = Literal["wallclock", "bars"]
SpreadModel = Literal["ratio", "beta"]
STOP_REASONS: tuple[str, ...] = ("DECAY_STOP", "TIME_STOP", "HARD_STOP")


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    """One point of the in-sample grid (T_decay stored in hours and in t½ multiples)."""

    decay_multiple: float | None
    decay_hours: float | None
    decay_gamma: float | None
    spread_window: int
    guard_mode: str

    @property
    def label(self) -> str:
        """Human-readable identifier."""
        if self.decay_hours is None:
            decay = "off"
        else:
            decay = f"{self.decay_multiple:.1f}·t½={self.decay_hours:.0f}h γ={self.decay_gamma:.2f}"
        return f"decay[{decay}] W={self.spread_window} guard={self.guard_mode}"

    @property
    def complexity(self) -> int:
        """Tie-breaker: prefer the simpler configuration."""
        return int(self.decay_hours is not None) + int(self.spread_window > 1) + int(self.guard_mode != "abs")


IS_REFERENCE_CONFIG = StrategyConfig(None, None, None, 1, "abs")      # unfiltered base strategy
TRIAL3_CONFIG = StrategyConfig(None, None, None, 6, "abs")            # registered trial #3 rule


@dataclass(frozen=True, slots=True)
class PurgedSplit:
    """Chronological train / embargo / test partition of the bar index."""

    train_index: pd.DatetimeIndex
    embargo_index: pd.DatetimeIndex
    test_index: pd.DatetimeIndex
    embargo_hours: float


@dataclass(slots=True)
class SignalModel:
    """Traded signal series of one spread model plus what its PnL needs.

    ratio: signal = A/B (implicit β = 1), PnL from the ratio's relative return.
    beta : signal = ln A - β_IS·ln B (β fixed on TRAIN), exact β-weighted two-leg PnL.
    """

    name: str
    pairs: list[str]
    z_matrix: pd.DataFrame
    signal_matrix: pd.DataFrame
    mean_matrix: pd.DataFrame
    std_matrix: pd.DataFrame
    hedge_betas: dict[str, float] | None = None
    leg_a_matrix: pd.DataFrame | None = None
    leg_b_matrix: pd.DataFrame | None = None


@dataclass(slots=True)
class StudyContext:
    """Everything a simulation needs; built once, shared by all grid points."""

    data: MarketData
    pairs: list[str]
    pair_meta: dict[str, dict[str, Any]]
    models: dict[str, SignalModel]
    spread_model: str
    spread_matrix: pd.DataFrame
    cost_spread_matrix: pd.DataFrame
    tradable_matrix: pd.DataFrame
    half_life_bars: float
    hours_per_bar: float
    half_life_wall_hours: float
    wallclock_cap_hours: float
    bars_rule_cap_hours: float
    holding_cap_hours: float
    exit_reference: ExitZReference

    @property
    def model(self) -> SignalModel:
        """Active spread model of the study."""
        return self.models[self.spread_model]


@dataclass(slots=True)
class EvaluationResult:
    """Simulation output plus return statistics for one window."""

    config: StrategyConfig
    trades: pd.DataFrame
    sim_stats: dict[str, Any]
    returns: pd.Series
    stats: ReturnStats
    thresholds: dict[str, float]


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def build_grid(half_life_wall_hours: float, holding_cap_hours: float) -> list[StrategyConfig]:
    """Full in-sample grid.

    Decay 'off' is not crossed with γ; T_decay values at or beyond the holding
    cap are dropped (they can never fire and would duplicate 'off').
    """
    grid: list[StrategyConfig] = []
    for window in SPREAD_WINDOW_GRID:
        for mode in GUARD_MODES:
            for multiple in DECAY_MULTIPLE_GRID:
                if multiple is None:
                    grid.append(StrategyConfig(None, None, None, window, mode))
                    continue
                hours = float(round(multiple * half_life_wall_hours))
                if hours >= holding_cap_hours:
                    continue
                for gamma in DECAY_GAMMA_GRID:
                    grid.append(StrategyConfig(multiple, hours, gamma, window, mode))
    return grid


def purged_split(index: pd.DatetimeIndex, train_fraction: float, embargo_hours: float) -> PurgedSplit:
    """60/40 split with an embargo of ``embargo_hours`` wall-clock hours after TRAIN."""
    split_idx = int(len(index) * train_fraction)
    train_index = index[:split_idx]
    test_start = index[split_idx] + pd.Timedelta(hours=embargo_hours)
    rest = index[split_idx:]
    return PurgedSplit(
        train_index=train_index,
        embargo_index=rest[rest < test_start],
        test_index=rest[rest >= test_start],
        embargo_hours=embargo_hours,
    )


def calibrate_spread_thresholds(
    ctx: StudyContext, train_index: pd.DatetimeIndex, window: int, mode: str,
) -> dict[str, float]:
    """Per-pair spread-guard thresholds (decimal fractions) fixed on TRAIN."""
    if mode == "abs":
        return {pid: MAX_ALLOWED_SPREAD_BPS for pid in ctx.pairs}
    smoothed = smooth_spread_frame(ctx.spread_matrix[ctx.pairs], window, tradable_matrix=ctx.tradable_matrix)
    thresholds: dict[str, float] = {}
    for pid in ctx.pairs:
        tradable = ctx.tradable_matrix[pid].reindex(train_index, fill_value=False).astype(bool)
        values = smoothed[pid].reindex(train_index)[tradable].dropna()
        if values.empty:
            raise RuntimeError(f"No tradable TRAIN bars for {pid} - cannot calibrate spread threshold.")
        thresholds[pid] = float(values.quantile(SPREAD_GUARD_IS_QUANTILE))
    return thresholds


def run_config(
    ctx: StudyContext, config: StrategyConfig, timestamps: pd.DatetimeIndex,
    thresholds: Mapping[str, float], window_start: pd.Timestamp, window_end: pd.Timestamp,
    *, exit_reference: ExitZReference | None = None, cap_hours: float | None = None,
    model: str | None = None,
) -> EvaluationResult:
    """Simulate one configuration on ``timestamps`` and compute MtM statistics.

    ``exit_reference`` / ``cap_hours`` / ``model`` default to the study settings;
    overriding them is used for attribution runs only.
    """
    data = ctx.data
    signal = ctx.models[model] if model is not None else ctx.model
    pairs = signal.pairs
    trades, sim_stats = simulate_trades(
        timestamps, signal.z_matrix, signal.signal_matrix, ctx.spread_matrix, ctx.pair_meta, pairs,
        data["df_css"], data["df_weather_z"], True,
        z_entry=Z_ENTRY, z_exit=Z_EXIT, hard_stop_loss_z=HARD_STOP_LOSS_Z,
        max_holding_period_hours=cap_hours if cap_hours is not None else ctx.holding_cap_hours,
        max_concurrent_pairs=MAX_CONCURRENT_PAIRS,
        max_allowed_spread_bps={p: thresholds[p] for p in pairs}, fundamental_veto_z=FUNDAMENTAL_VETO_Z,
        capital_per_leg=CAPITAL_PER_LEG, commission_per_trade=COMMISSION_PER_TRADE,
        t_decay=config.decay_hours, z_decay_factor=config.decay_gamma,
        spread_smooth_hours=config.spread_window, tradable_matrix=ctx.tradable_matrix,
        cost_spread_matrix=ctx.cost_spread_matrix, close_open_at_end=True,
        block_entries_beyond_hard_stop=True, block_same_bar_reentry=True,
        weather_veto_delta_z=WEATHER_VETO_DELTA_Z,
        ratio_mean_matrix=signal.mean_matrix, ratio_std_matrix=signal.std_matrix,
        exit_z_reference=exit_reference if exit_reference is not None else ctx.exit_reference,
        hedge_betas=signal.hedge_betas, leg_a_matrix=signal.leg_a_matrix, leg_b_matrix=signal.leg_b_matrix,
    )
    returns = daily_mtm_returns(
        trades, signal.signal_matrix, window_start, window_end,
        capital_per_leg=CAPITAL_PER_LEG, commission_per_trade=COMMISSION_PER_TRADE, capital_base=CAPITAL_BASE,
        leg_a_matrix=signal.leg_a_matrix, leg_b_matrix=signal.leg_b_matrix,
    )
    return EvaluationResult(config, trades, sim_stats, returns, summarize_returns(returns), dict(thresholds))


def neighbourhood_scores(grid_df: pd.DataFrame) -> pd.Series:
    """Average IS Sharpe over the adjacent (m, γ) cells of the same (W, guard).

    Ineligible configurations (too few trades) score -inf and are excluded
    from their neighbours' averages.
    """
    multiple_axis = [m for m in DECAY_MULTIPLE_GRID if m is not None]
    scores = pd.Series(-np.inf, index=grid_df.index, dtype=float)
    eligible = grid_df["n_trades"] >= MIN_IS_TRADES
    for idx, row in grid_df.iterrows():
        if not eligible[idx]:
            continue
        multiple = row["decay_multiple"]
        if multiple is None or (isinstance(multiple, float) and math.isnan(multiple)):
            scores[idx] = row["sharpe"]
            continue
        m_pos = multiple_axis.index(multiple)
        g_pos = DECAY_GAMMA_GRID.index(row["decay_gamma"])
        mask = (
            (grid_df["spread_window"] == row["spread_window"]) & (grid_df["guard_mode"] == row["guard_mode"])
            & grid_df["decay_multiple"].isin(multiple_axis[max(0, m_pos - 1): m_pos + 2])
            & grid_df["decay_gamma"].isin(DECAY_GAMMA_GRID[max(0, g_pos - 1): g_pos + 2])
            & eligible
        )
        scores[idx] = float(grid_df.loc[mask, "sharpe"].mean())
    return scores


SCORE_DECIMALS: int = 6


def rank_grid(grid_df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic IS ranking: robust score (rounded) desc, then complexity asc.

    Rounding removes floating-point noise of the neighbourhood means (the mean
    of identical Sharpe values can differ by one ulp), so that true ties are
    broken by the pre-registered rule "prefer the simpler configuration".
    Trial #4 was affected by this: an un-rounded ulp difference ranked a decay
    configuration that never fired IS above "decay off".
    """
    ranked = grid_df.assign(robust_score=grid_df["robust_score"].round(SCORE_DECIMALS))
    return ranked.sort_values(["robust_score", "complexity"], ascending=[False, True], kind="mergesort")


def _bps(value: float) -> float:
    return value * 10_000.0


def _data_fingerprint(df_close: pd.DataFrame) -> str:
    digest = hashlib.sha256(pd.util.hash_pandas_object(df_close, index=True).to_numpy().tobytes())
    return digest.hexdigest()[:16]


def reentries_after_stops(trades: pd.DataFrame, within_hours: float = 24.0) -> int:
    """Count re-entries into the same pair within ``within_hours`` after a stop exit."""
    if trades.empty:
        return 0
    count = 0
    stops = trades[trades["reason"].isin(list(STOP_REASONS))]
    for stop in stops.itertuples(index=False):
        later = trades[(trades["pair"] == stop.pair) & (trades["entry_time"] >= stop.exit_time)
                       & (trades["entry_time"] <= stop.exit_time + pd.Timedelta(hours=within_hours))]
        count += int(not later.empty)
    return count


def drift_trap_mask(trades: pd.DataFrame) -> pd.Series:
    """Trades whose rolling |Z| moved towards 0 while the position lost money (gross).

    This is the "mean-drift trap": the rolling mean followed the price, so the
    rolling z-score signals convergence that never happened in price space.
    """
    if trades.empty:
        return pd.Series(dtype=bool)
    return (trades["exit_z"].abs() < trades["entry_z"].abs()) & (trades["gross_pnl"] < 0)


def exit_reason_breakdown(trades: pd.DataFrame) -> pd.DataFrame:
    """Per exit reason: PnL, holding time and rolling-vs-frozen exit |Z|."""
    if trades.empty:
        return pd.DataFrame()
    frame = trades.assign(
        abs_z_entry=trades["entry_z"].abs(),
        abs_z_exit_roll=trades["exit_z"].abs(),
        abs_z_exit_frozen=trades["exit_z_frozen"].abs(),
        drift_trap=drift_trap_mask(trades),
    )
    grouped = frame.groupby("reason").agg(
        n=("pnl", "size"), gross_sum=("gross_pnl", "sum"), net_sum=("pnl", "sum"), net_mean=("pnl", "mean"),
        hold_h=("holding_hours", "mean"), z_entry=("abs_z_entry", "mean"), z_exit_roll=("abs_z_exit_roll", "mean"),
        z_exit_frozen=("abs_z_exit_frozen", "mean"), drift_trap=("drift_trap", "sum"),
    )
    return grouped.round(2)


def _metrics_row(label: str, result: EvaluationResult, legacy_sharpe: float | None = None) -> dict[str, Any]:
    trades = result.trades
    reasons = trades["reason"].value_counts().to_dict() if not trades.empty else {}
    net_by_reason = trades.groupby("reason")["pnl"].sum().to_dict() if not trades.empty else {}
    row: dict[str, Any] = {
        "run": label,
        "trades": len(trades),
        "net_pnl_eur": round(float(trades["pnl"].sum()), 2) if not trades.empty else 0.0,
        "sharpe_mtm": round(result.stats.sharpe_annualized, 2),
        "skew": round(result.stats.skewness, 2),
        "kurt": round(result.stats.kurtosis, 2),
        "max_dd_pct": round(result.stats.max_drawdown * 100, 2),
    }
    if legacy_sharpe is not None:
        row["sharpe_legacy"] = round(legacy_sharpe, 2)
    for reason in ("REVERSAL", *STOP_REASONS):
        row[f"{reason.split('_')[0].lower()}_n/eur"] = f"{int(reasons.get(reason, 0))}/{net_by_reason.get(reason, 0.0):+.0f}"
    row["drift_trap"] = int(drift_trap_mask(trades).sum()) if not trades.empty else 0
    row["worst_trade_eur"] = round(float(trades["pnl"].min()), 2) if not trades.empty else 0.0
    row["reentry_24h"] = reentries_after_stops(trades)
    return row


# ---------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------
def print_data_diagnostics(data: MarketData) -> None:
    """Grid density, stale-bar share per ticker and feature coverage."""
    df_close, df_live = data["df_close"], data["df_live"]
    weekday_bars = df_close.index[df_close.index.dayofweek < 5]
    bars_per_weekday = float(pd.Series(1, index=weekday_bars).groupby(weekday_bars.normalize()).sum().median())
    print("\n" + LINE)
    print("🧪 DATEN-DIAGNOSTIK (Stale-Bar-Hygiene & Feature-Abdeckung)")
    print(LINE)
    print(f"Grid: {len(df_close)} Bars | {df_close.index[0]} → {df_close.index[-1]} | Median {bars_per_weekday:.1f} Bars/Werktag")
    restamped = data.get("restamped_share", {})
    rows = [{"ticker": t, "live_bars": int(df_live[t].sum()), "stale_share_pct": round((1 - df_live[t].mean()) * 100, 1),
             "restamped_pct": round(restamped.get(str(t), 0.0) * 100, 1)}
            for t in df_live.columns]
    print(pd.DataFrame(rows).to_string(index=False))
    css = data["df_css"]
    css_cov = css.index.isin(df_close.index).sum() / len(df_close) * 100 if not css.empty else 0.0
    print(f"CSS-Quelle: {data['css_source']} | Abdeckung Grid: {css_cov:.1f}%")
    weather_ok = not data["df_weather_z"].empty
    print(f"Weather-Veto: {'aktiv' if weather_ok else 'KEINE DATEN'}"
          + (" | ⚠️ Backtest nutzt realisiertes Wetter als 48h-Prognose (Look-Ahead)" if weather_ok else ""))
    print(LINE)


def build_context(
    data: MarketData, split_fraction: float, *, exit_reference: ExitZReference, cap_unit: CapUnit,
    show_oos_stats: bool, spread_model: SpreadModel = "ratio",
) -> tuple[StudyContext, PurgedSplit] | None:
    """In-sample pair selection, half-life, holding cap (wall-clock) and embargoed split."""
    df_close, df_high, df_low, df_live = data["df_close"], data["df_high"], data["df_low"], data["df_live"]
    provisional_split = int(len(df_close) * split_fraction)
    train_slice = slice(None, provisional_split)
    valid_tickers = [t for t in TOP_EU_TICKERS if t in df_close.columns]

    z_train, _, _, pair_meta = build_pair_matrices(
        df_close.iloc[train_slice], df_high.iloc[train_slice], df_low.iloc[train_slice],
        valid_tickers, COINT_THRESHOLD, df_live=df_live.iloc[train_slice],
    )
    pairs = list(z_train.columns)
    if not pairs:
        logger.error("❌ Keine kointegrierten Paare im Train-Fenster - Studie abgebrochen.")
        return None

    # Fail-safe: a pair needs synchronous (both legs live) TRAIN bars to be priced and traded.
    tradable = build_tradable_matrix(df_live, pair_meta, pairs)
    train_tradable = tradable.iloc[train_slice].sum()
    excluded = [p for p in pairs if int(train_tradable[p]) < MIN_TRADABLE_TRAIN_BARS]
    if excluded:
        logger.warning("⚠️  Paare ohne ausreichend synchrone Train-Bars (< %d) ausgeschlossen: %s",
                       MIN_TRADABLE_TRAIN_BARS, {p: int(train_tradable[p]) for p in excluded})
        pairs = [p for p in pairs if p not in excluded]
        pair_meta = {p: pair_meta[p] for p in pairs}
        tradable = tradable[pairs]
    if not pairs:
        logger.error("❌ Kein Paar mit synchronen Train-Bars - Studie abgebrochen.")
        return None
    half_lives = [pair_meta[p]["half_life_bars"] for p in pairs if not math.isnan(pair_meta[p]["half_life_bars"])]
    if not half_lives:
        logger.error("❌ Keine messbare Train-Halbwertszeit - Studie abgebrochen.")
        return None

    train_grid = df_close.index[train_slice]
    hours_per_bar = (train_grid[-1] - train_grid[0]).total_seconds() / 3600.0 / max(len(train_grid) - 1, 1)
    median_hl_bars = float(np.median(half_lives))
    half_life_wall = median_hl_bars * hours_per_bar
    wallclock_cap = float(round(HALF_LIFE_MULTIPLIER * half_life_wall))
    bars_rule_cap = float(round(HALF_LIFE_MULTIPLIER * median_hl_bars))
    holding_cap = wallclock_cap if cap_unit == "wallclock" else bars_rule_cap

    split = purged_split(df_close.index, split_fraction, embargo_hours=holding_cap)
    train_index = split.train_index

    tuples = [(str(pair_meta[p]["stock_a"]), str(pair_meta[p]["stock_b"])) for p in pairs]
    z_full, ratio_full, spread_full = build_matrices_for_fixed_pairs(
        df_close, df_high, df_low, tuples, df_live=df_live,
    )
    mean_full, std_full = build_ratio_moment_matrices(df_close, tuples)
    models: dict[str, SignalModel] = {
        "ratio": SignalModel("ratio", list(pairs), z_full, ratio_full, mean_full, std_full),
    }
    # β-weighted log spread: β estimated by OLS of ln A on ln B on TRAIN only, then frozen.
    betas = {p: float(pair_meta[p]["hedge_beta"]) for p in pairs}
    beta_pairs = [p for p in pairs if math.isfinite(betas[p]) and betas[p] > 0]
    if len(beta_pairs) < len(pairs):
        logger.warning("⚠️  β ≤ 0 - Paare im β-Modell ausgeschlossen: %s",
                       {p: round(betas[p], 3) for p in pairs if p not in beta_pairs})
    if beta_pairs:
        beta_tuples = [t for t, p in zip(tuples, pairs) if p in beta_pairs]
        beta_mats = build_beta_spread_matrices(df_close, beta_tuples, {p: betas[p] for p in beta_pairs})
        models["beta"] = SignalModel(
            "beta", beta_pairs, beta_mats["z"], beta_mats["spread"], beta_mats["mean"], beta_mats["std"],
            {p: betas[p] for p in beta_pairs}, beta_mats["leg_a"], beta_mats["leg_b"],
        )
    if spread_model not in models:
        logger.error("❌ Spread-Modell %r nicht verfügbar (kein Paar mit β > 0).", spread_model)
        return None
    cost_spread = smooth_spread_frame(spread_full, COST_SPREAD_WINDOW_BARS, tradable_matrix=tradable)
    ctx = StudyContext(
        data=data, pairs=pairs, pair_meta=pair_meta, models=models, spread_model=spread_model,
        spread_matrix=spread_full, cost_spread_matrix=cost_spread, tradable_matrix=tradable,
        half_life_bars=median_hl_bars, hours_per_bar=hours_per_bar, half_life_wall_hours=half_life_wall,
        wallclock_cap_hours=wallclock_cap, bars_rule_cap_hours=bars_rule_cap, holding_cap_hours=holding_cap,
        exit_reference=exit_reference,
    )

    print("\n" + LINE)
    print("📅 PURGED WALK-FORWARD SPLIT")
    print(LINE)
    print(f"Train   : {train_index[0]} → {train_index[-1]} ({len(train_index)} Bars)")
    if len(split.embargo_index):
        print(f"Embargo : {split.embargo_index[0]} → {split.embargo_index[-1]} "
              f"({len(split.embargo_index)} Bars, {holding_cap:.0f}h = max. Haltedauer)")
    if len(split.test_index):
        print(f"Test OOS: {split.test_index[0]} → {split.test_index[-1]} ({len(split.test_index)} Bars)"
              + ("" if show_oos_stats else "  [--is-only: wird NICHT simuliert]"))
    print(LINE)

    print("\n" + LINE)
    print("📐 TRAIN: Pair-Selektion, OU-Halbwertszeit & Spread-Niveau (nur handelbare Bars)")
    print(LINE)
    rows = []
    for pid in pairs:
        hl = pair_meta[pid]["half_life_bars"]
        tradable_train = tradable[pid].reindex(train_index, fill_value=False).astype(bool)
        s_train = spread_full[pid].reindex(train_index)[tradable_train].dropna()
        row: dict[str, Any] = {
            "pair": pid, "coint_p": round(pair_meta[pid]["coint_p_value"], 4),
            "β_IS": round(float(pair_meta[pid]["hedge_beta"]), 3),
            "t½_bars": round(hl, 1) if not math.isnan(hl) else "n/a",
            "t½_wall_h": round(hl * hours_per_bar, 1) if not math.isnan(hl) else "n/a",
            "IS_mean_bps": round(_bps(s_train.mean()), 1), "IS_med_bps": round(_bps(s_train.median()), 1),
            "IS_p80_bps": round(_bps(s_train.quantile(0.8)), 1),
            "IS_>8bps_%": round((s_train > MAX_ALLOWED_SPREAD_BPS).mean() * 100, 1),
        }
        if show_oos_stats:
            test_mask = tradable[pid].reindex(split.test_index, fill_value=False).astype(bool)
            s_test = spread_full[pid].reindex(split.test_index)[test_mask].dropna()
            row["OOS_mean_bps"] = round(_bps(s_test.mean()), 1) if not s_test.empty else "n/a"
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    if excluded:
        print(f"⚠️  Ausgeschlossen (keine synchronen Bars): {', '.join(excluded)}")
    print(f"\nMedian Train-t½: {median_hl_bars:.1f} Bars × {hours_per_bar:.2f} h/Bar = {half_life_wall:.1f} Wall-Clock-h")
    print(f"Holding-Cap (wall-clock) H = round({HALF_LIFE_MULTIPLIER} × {half_life_wall:.1f}h) = {wallclock_cap:.0f}h"
          f"{'  ← AKTIV' if cap_unit == 'wallclock' else ''}")
    print(f"Holding-Cap (Bars-Regel, Trial #2/#3) = round({HALF_LIFE_MULTIPLIER} × {median_hl_bars:.1f}) = "
          f"{bars_rule_cap:.0f}h = {bars_rule_cap / half_life_wall:.2f}·t½{'  ← AKTIV' if cap_unit == 'bars' else ''}")
    print(f"Exit-Referenz  : {exit_reference} "
          + ("(Z_frozen = (R_t − μ_entry)/σ_entry)" if exit_reference == "frozen" else "(rollender Z-Score, Legacy)"))
    print(f"Spread-Modell  : {spread_model} "
          + ("(s_t = ln A − β_IS·ln B, β-gewichtete Legs)" if spread_model == "beta" else "(Ratio A/B, implizit β = 1, Legacy)")
          + " | t½/Cap aus dem log-OLS-Residuum (= β-Spread) auf Train")
    print(LINE)
    return ctx, split


def calibrate_in_sample(
    ctx: StudyContext, split: PurgedSplit, *, full_report: bool,
) -> tuple[pd.DataFrame, StrategyConfig, dict[str, float], dict[tuple[int, str], dict[str, float]]] | None:
    """Evaluate the full grid on TRAIN and select the frozen configuration."""
    timestamps = split.train_index[ZSCORE_WINDOW_BARS:]
    if len(timestamps) < 2:
        logger.error("❌ Train-Fenster zu kurz für die Kalibrierung.")
        return None
    start, end = timestamps[0], timestamps[-1]
    threshold_cache: dict[tuple[int, str], dict[str, float]] = {}
    rows: list[dict[str, Any]] = []
    grid = build_grid(ctx.half_life_wall_hours, ctx.holding_cap_hours)
    logger.info("🔧 In-Sample-Grid: %d Konfigurationen auf %d Train-Bars...", len(grid), len(timestamps))
    for config in grid:
        key = (config.spread_window, config.guard_mode)
        if key not in threshold_cache:
            threshold_cache[key] = calibrate_spread_thresholds(ctx, split.train_index, *key)
        result = run_config(ctx, config, timestamps, threshold_cache[key], start, end)
        trades = result.trades
        reasons = trades["reason"].value_counts() if not trades.empty else pd.Series(dtype=int)
        rows.append({
            "config": config, "label": config.label,
            "decay_multiple": config.decay_multiple, "decay_gamma": config.decay_gamma,
            "spread_window": config.spread_window, "guard_mode": config.guard_mode,
            "n_trades": len(trades), "sharpe": result.stats.sharpe_annualized,
            "net_pnl": float(trades["pnl"].sum()) if not trades.empty else 0.0,
            "max_dd_pct": result.stats.max_drawdown * 100,
            "reversals": int(reasons.get("REVERSAL", 0)), "decay_stops": int(reasons.get("DECAY_STOP", 0)),
            "time_stops": int(reasons.get("TIME_STOP", 0)), "hard_stops": int(reasons.get("HARD_STOP", 0)),
            "spread_vetoes": result.sim_stats["spread_vetoed"],
        })
    grid_df = pd.DataFrame(rows)
    grid_df["robust_score"] = neighbourhood_scores(grid_df)
    grid_df["complexity"] = [c.complexity for c in grid_df["config"]]
    ranked = rank_grid(grid_df)

    columns = ["label", "n_trades", "sharpe", "robust_score", "net_pnl", "max_dd_pct",
               "reversals", "decay_stops", "time_stops", "hard_stops", "spread_vetoes"]
    print("\n" + LINE)
    print(f"🔧 IN-SAMPLE KALIBRIERUNG (nur Train, {len(grid_df)} Konfigurationen, min. {MIN_IS_TRADES} Trades, "
          f"Modell {ctx.spread_model}, Exit-Referenz {ctx.exit_reference}, Cap {ctx.holding_cap_hours:.0f}h)")
    print(LINE)
    view = ranked[columns] if full_report else ranked[columns].head(12)
    print(view.round(2).to_string(index=False))
    if full_report:
        pivot_source = grid_df.assign(
            decay=[("off" if c.decay_multiple is None else f"{c.decay_multiple:.1f}t½ γ{c.decay_gamma:.2f}")
                   for c in grid_df["config"]],
            filter=[f"W{c.spread_window}/{c.guard_mode}" for c in grid_df["config"]],
        )
        for value, title in (("sharpe", "IS-Sharpe (MtM)"), ("n_trades", "IS-Trades")):
            pivot = pivot_source.pivot_table(index="decay", columns="filter", values=value, aggfunc="first")
            print(f"\n{title} je Decay-Konfiguration (Zeilen) × Filter (Spalten):")
            print(pivot.round(2).to_string())
    ref_row = grid_df[[cfg == IS_REFERENCE_CONFIG for cfg in grid_df["config"]]].iloc[0]
    print(f"\nIS-Referenz ({IS_REFERENCE_CONFIG.label}): Trades {ref_row['n_trades']} | Sharpe {ref_row['sharpe']:.2f} | "
          f"Net {ref_row['net_pnl']:+.2f} EUR")
    if not np.isfinite(ranked.iloc[0]["robust_score"]):
        print(f"❌ Keine Konfiguration erreicht {MIN_IS_TRADES} IS-Trades - keine Hypothese, kein OOS-Test.")
        print(LINE)
        return None
    selected: StrategyConfig = ranked.iloc[0]["config"]
    thresholds = threshold_cache[(selected.spread_window, selected.guard_mode)]
    print(LINE)
    return grid_df, selected, thresholds, threshold_cache


def print_is_attribution(
    ctx: StudyContext, split: PurgedSplit, selected: StrategyConfig,
    threshold_cache: Mapping[tuple[int, str], Mapping[str, float]],
) -> None:
    """IS-only: exit frame × cap unit attribution and the time-stop / mean-drift decomposition."""
    timestamps = split.train_index[ZSCORE_WINDOW_BARS:]
    start, end = timestamps[0], timestamps[-1]
    frames: tuple[ExitZReference, ...] = ("rolling", "frozen")
    caps = {"bars": ctx.bars_rule_cap_hours, "wall": ctx.wallclock_cap_hours}
    configs = {"Basis (W1/abs, kein Decay)": IS_REFERENCE_CONFIG, "IS-Auswahl": selected}

    print("\n" + LINE)
    print("🧭 IS-ATTRIBUTION: Exit-Referenz × Cap-Einheit (nur Train, kein OOS-Zugriff)")
    print(LINE)
    rows: list[dict[str, Any]] = []
    details: dict[str, pd.DataFrame] = {}
    for config_name, config in configs.items():
        thresholds = threshold_cache.get((config.spread_window, config.guard_mode)) or \
            calibrate_spread_thresholds(ctx, split.train_index, config.spread_window, config.guard_mode)
        for frame in frames:
            for cap_name, cap_hours in caps.items():
                result = run_config(ctx, config, timestamps, thresholds, start, end,
                                    exit_reference=frame, cap_hours=cap_hours)
                label = f"{config_name} | {frame} | cap {cap_name}={cap_hours:.0f}h"
                rows.append(_metrics_row(label, result))
                if config is IS_REFERENCE_CONFIG:
                    details[label] = exit_reason_breakdown(result.trades)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nLegende: *_n/eur = Anzahl/Netto-PnL je Exit-Grund; drift_trap = rollender |Z| Richtung 0, "
          "aber Brutto-Verlust (Scheinkonvergenz).")

    print("\n" + LINE)
    print("⏱️  TIME-STOP- & MEAN-DRIFT-ZERLEGUNG (Basis-Strategie, Train)")
    print("   z_exit_roll = rollender |Z| beim Exit · z_exit_frozen = |Z| im Entry-Frame (μ_entry, σ_entry)")
    print(LINE)
    for label, table in details.items():
        print(f"\n{label}")
        print(table.to_string() if not table.empty else "  (keine Trades)")
    print(LINE)


def _adf_pvalue(series: pd.Series) -> float:
    """Augmented Dickey-Fuller p-value (constant, AIC lag choice); nan if not computable."""
    clean = series.dropna()
    if len(clean) < 50 or float(clean.std()) < 1e-12:
        return float("nan")
    try:
        with warnings.catch_warnings():
            # statsmodels >= 0.14.5 announces a return-type change (tuple -> ADFullerResult);
            # index [1] is the p-value in both, and older versions reject the opt-in kwarg.
            warnings.simplefilter("ignore", FutureWarning)
            return float(adfuller(clean.to_numpy(dtype=float), autolag="AIC")[1])
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("ADF failed: %s", exc)
        return float("nan")


def _engle_granger_pvalue(y: pd.Series, x: pd.Series) -> float:
    """Engle-Granger cointegration p-value of y on x (estimated β, EG critical values)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return float(coint(y.to_numpy(dtype=float), x.to_numpy(dtype=float))[1])
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("Engle-Granger test failed: %s", exc)
        return float("nan")


def spread_specification_table(ctx: StudyContext, train_index: pd.DatetimeIndex) -> pd.DataFrame:
    """TRAIN-only comparison of the traded ratio A/B with the β-weighted log spread.

    Columns:
        β_IS           OLS slope of ln A on ln B (TRAIN)
        EG_p_level     Engle-Granger p on price levels (current pair-selection rule)
        EG_p_log       Engle-Granger p on log prices (correct test for s_t = ln A − β ln B)
        ADF_p_ratio    ADF p of A/B (β = 1 imposed → standard ADF critical values)
        ADF_p_βspread  ADF p of s_t (optimistic because β is estimated - see EG_p_log)
        t½_*           OU half-life in bars and wall-clock hours
        drift/σ_s      std((β−1)·ln B) / std(s_t): size of the I(1) component that the
                       ratio carries relative to the stationary spread
    """
    df_close = ctx.data["df_close"]
    rows: list[dict[str, Any]] = []
    for pid in ctx.pairs:
        meta = ctx.pair_meta[pid]
        a = df_close[str(meta["stock_a"])].reindex(train_index)
        b = df_close[str(meta["stock_b"])].reindex(train_index)
        valid = a.notna() & b.notna()
        a, b = a[valid], b[valid]
        beta = float(meta["hedge_beta"])
        ratio = a / b
        spread = log_spread(a, b, beta)
        drift = (beta - 1.0) * np.log(b.astype(float))
        hl_ratio, hl_spread = estimate_ou_half_life(ratio), estimate_ou_half_life(spread)

        def _hours(bars: float) -> float | str:
            return round(bars * ctx.hours_per_bar, 1) if math.isfinite(bars) else "n/a"

        rows.append({
            "pair": pid, "β_IS": round(beta, 3),
            "EG_p_level": round(float(meta["coint_p_value"]), 4),
            "EG_p_log": round(_engle_granger_pvalue(np.log(a.astype(float)), np.log(b.astype(float))), 4),
            "ADF_p_ratio": round(_adf_pvalue(ratio), 4),
            "t½_ratio_bars": round(hl_ratio, 1) if math.isfinite(hl_ratio) else "n/a",
            "t½_ratio_h": _hours(hl_ratio),
            "ADF_p_βspread": round(_adf_pvalue(spread), 4),
            "t½_βspread_bars": round(hl_spread, 1) if math.isfinite(hl_spread) else "n/a",
            "t½_βspread_h": _hours(hl_spread),
            "drift/σ_s": round(float(drift.std() / spread.std()), 2) if float(spread.std()) > 0 else "n/a",
        })
    return pd.DataFrame(rows)


def print_spread_specification(ctx: StudyContext, split: PurgedSplit) -> None:
    """IS-only: is the traded ratio the cointegrated series? (β-mismatch diagnostic)."""
    print("\n" + LINE)
    print("🧬 SPREAD-SPEZIFIKATION (nur Train): gehandelte Ratio A/B vs. β-gewichteter Log-Spread")
    print(LINE)
    print(spread_specification_table(ctx, split.train_index).to_string(index=False))
    print("\nLesart: Ratio = Spread mit β = 1 ⇒ ln(A/B) = s_t + (β−1)·ln B. Ist β_IS deutlich ≠ 1 und drift/σ_s > 1,")
    print("dominiert die I(1)-Komponente die gehandelte Ratio (hoher ADF_p_ratio, lange/fehlende t½_ratio).")
    print("EG_p_log ist der maßgebliche Test für den β-Spread; ADF_p_βspread ist wegen geschätztem β zu optimistisch.")
    print(LINE)


def print_model_head_to_head(
    ctx: StudyContext, split: PurgedSplit,
    threshold_cache: Mapping[tuple[int, str], Mapping[str, float]],
) -> None:
    """IS-only: identical rules, cap and filters - only the spread model differs."""
    timestamps = split.train_index[ZSCORE_WINDOW_BARS:]
    start, end = timestamps[0], timestamps[-1]
    configs = {"Basis W1/abs": IS_REFERENCE_CONFIG, "Filter W6/abs": TRIAL3_CONFIG}
    frames: tuple[ExitZReference, ...] = ("rolling", "frozen")
    print("\n" + LINE)
    print(f"⚖️  IS-PERFORMANCE: Ratio vs. β-Spread (Train, kein Decay, Cap {ctx.holding_cap_hours:.0f}h, "
          "Z/t½/Positionsgewichtung je Modell konsistent)")
    print(LINE)
    rows: list[dict[str, Any]] = []
    details: dict[str, pd.DataFrame] = {}
    for config_name, config in configs.items():
        thresholds = threshold_cache.get((config.spread_window, config.guard_mode)) or \
            calibrate_spread_thresholds(ctx, split.train_index, config.spread_window, config.guard_mode)
        for model_name, model in ctx.models.items():
            for frame in frames:
                result = run_config(ctx, config, timestamps, thresholds, start, end,
                                    exit_reference=frame, model=model_name)
                label = f"{config_name} | {model_name} ({len(model.pairs)} Paare) | {frame}"
                rows.append(_metrics_row(label, result))
                if config is IS_REFERENCE_CONFIG and model_name == "beta":
                    details[label] = exit_reason_breakdown(result.trades)
    print(pd.DataFrame(rows).to_string(index=False))
    if "beta" in ctx.models:
        betas = ctx.models["beta"].hedge_betas or {}
        print("\nβ-Legs je 10.000 EUR Brutto: " + ", ".join(
            f"{p}: A {10_000 / (1 + b):,.0f} / B {10_000 * b / (1 + b):,.0f}" for p, b in betas.items()))
    print("Hinweis: β_IS wird auf demselben Train-Fenster geschätzt → der IS-Vergleich ist leicht zugunsten β "
          "verzerrt; OOS bleibt sauber (β eingefroren).")
    for label, table in details.items():
        print(f"\nExit-Zerlegung {label}")
        print(table.to_string() if not table.empty else "  (keine Trades)")
    print(LINE)


def print_frozen_parameters(ctx: StudyContext, split: PurgedSplit, selected: StrategyConfig,
                            thresholds: Mapping[str, float]) -> None:
    """Human-readable summary of the configuration that goes to OOS unchanged."""
    print("\n" + LINE)
    print("🧊 EINGEFRORENE PARAMETER (In-Sample bestimmt, unverändert auf OOS angewendet)")
    print(LINE)
    print(f"Spread-Modell  : {ctx.spread_model} ({len(ctx.model.pairs)} Paare)")
    print(f"Exit-Referenz  : {ctx.exit_reference}")
    if selected.decay_hours is None:
        print("Decay Stop     : DEAKTIVIERT (IS verwirft T_decay/γ gegenüber reinem Holding-Cap)")
    else:
        expected = 2.0 ** (-(selected.decay_multiple or 0.0))
        print(f"T_decay        : {selected.decay_multiple:.1f}·t½ = {selected.decay_hours:.0f}h (Wall-Clock)")
        print(f"γ (Retention)  : {selected.decay_gamma:.2f}  → Exit wenn |Z_{ctx.exit_reference}(t)| ≥ "
              f"{selected.decay_gamma:.2f}·|Z_entry| (OU-Erwartung bei T_decay: {expected:.2f}·|Z_entry|)")
    print(f"W (Glättung)   : {selected.spread_window} handelbare Bars")
    print(f"Guard-Modus    : {selected.guard_mode}")
    print("Threshold/Paar : " + ", ".join(f"{p}={_bps(v):.1f}bps" for p, v in thresholds.items()))
    print(f"Holding-Cap    : {ctx.holding_cap_hours:.0f}h ({ctx.holding_cap_hours / ctx.half_life_wall_hours:.2f}·t½) "
          f"| Embargo: {split.embargo_hours:.0f}h")
    print(LINE)


def run_study(css_source: str, trial_log: Path, *, is_only: bool, exit_reference: ExitZReference,
              cap_unit: CapUnit, spread_model: SpreadModel = "ratio", confirm_trial: bool = False) -> int:
    """Execute the purged walk-forward study (or only its IS part). Returns an exit code."""
    if not is_only and not confirm_trial:
        logger.error("❌ Voller Lauf (OOS + Trial-Registrierung) nur mit --confirm-trial. "
                     "Für Diagnosen ohne Trial: --is-only.")
        return 6
    logger.info("🏷️  SCRIPT VERSION: %s | mode=%s | model=%s | exit=%s | cap=%s", SCRIPT_VERSION,
                "IS-ONLY" if is_only else "FULL (OOS + Trial-Registrierung)", spread_model, exit_reference, cap_unit)
    try:
        data = load_market_and_feature_data(css_source=css_source)  # type: ignore[arg-type]
    except RuntimeError as exc:
        logger.error("❌ Datenbeschaffung fehlgeschlagen: %s", exc)
        return 2
    try:
        registered = len(load_trial_log(trial_log))
    except TrialLogError as exc:
        logger.critical("❌ %s", exc)
        if not is_only:
            return 3
        registered = -1

    print_data_diagnostics(data)
    built = build_context(data, TRAIN_FRACTION, exit_reference=exit_reference, cap_unit=cap_unit,
                          show_oos_stats=not is_only, spread_model=spread_model)
    if built is None:
        return 4
    ctx, split = built
    if len(split.test_index) < 2 and not is_only:
        logger.error("❌ Kein OOS-Fenster nach Embargo übrig.")
        return 4

    calibrated = calibrate_in_sample(ctx, split, full_report=is_only)
    if calibrated is None:
        return 5
    _grid_df, selected, all_thresholds, threshold_cache = calibrated
    # thresholds are calibrated for every selected pair; the active model may trade a subset (β ≤ 0 excluded)
    thresholds = {p: all_thresholds[p] for p in ctx.model.pairs}
    print_frozen_parameters(ctx, split, selected, thresholds)

    if is_only:
        print_spread_specification(ctx, split)
        print_model_head_to_head(ctx, split, threshold_cache)
        print_is_attribution(ctx, split, selected, threshold_cache)
        print("\n" + LINE)
        print(f"🛑 --is-only: OOS-Fenster NICHT simuliert, KEIN Trial registriert "
              f"(Trial-Log unverändert, N = {registered if registered >= 0 else 'n/a'}).")
        print(LINE + "\n")
        return 0

    # ---------------- OOS: exactly one evaluation of the frozen config -----
    test_ts = split.test_index
    oos_start, oos_end = test_ts[0], test_ts[-1]
    oos = run_config(ctx, selected, test_ts, thresholds, oos_start, oos_end)
    legacy_oos = summarize_returns(daily_realized_returns(oos.trades, oos_start, oos_end, CAPITAL_BASE, freq="D"))

    description = (
        f"model={ctx.spread_model} exit={ctx.exit_reference} | {selected.label} | cap={ctx.holding_cap_hours:.0f}h ({cap_unit}) "
        f"| embargo={split.embargo_hours:.0f}h | purged WF 60/40 | MtM business-day returns"
    )
    metrics = {
        "script": SCRIPT_VERSION,
        "sharpe_annualized": oos.stats.sharpe_annualized,
        "sharpe_per_period": oos.stats.sharpe_per_period,
        "n_obs": oos.stats.n_obs, "skewness": oos.stats.skewness, "kurtosis": oos.stats.kurtosis,
        "return_definition": "mtm_business_days", "periods_per_year": TRADING_DAYS_PER_YEAR,
        "n_trades": len(oos.trades), "net_pnl_eur": float(oos.trades["pnl"].sum()) if not oos.trades.empty else 0.0,
        "params": {"spread_model": ctx.spread_model, "hedge_betas": ctx.model.hedge_betas,
                   "exit_z_reference": ctx.exit_reference, "cap_unit": cap_unit,
                   "decay_multiple": selected.decay_multiple, "decay_hours": selected.decay_hours,
                   "decay_gamma": selected.decay_gamma, "spread_window": selected.spread_window,
                   "guard_mode": selected.guard_mode, "thresholds": thresholds,
                   "holding_cap_hours": ctx.holding_cap_hours, "half_life_wall_hours": ctx.half_life_wall_hours},
        "windows": {"train": [str(split.train_index[0]), str(split.train_index[-1])],
                    "test": [str(oos_start), str(oos_end)], "embargo_hours": split.embargo_hours},
        "pairs": ctx.model.pairs, "css_source": data["css_source"],
        "data_fingerprint": _data_fingerprint(data["df_close"]),
    }
    try:
        num_trials = register_trial(description, metrics=metrics, log_path=trial_log)
    except TrialLogError as exc:
        logger.critical("❌ Trial-Registrierung fehlgeschlagen - Ergebnis wird verworfen: %s", exc)
        return 3

    # Reference: registered trial-#3 rule on the same OOS window (attribution only, no new trial)
    trial3 = run_config(ctx, TRIAL3_CONFIG, test_ts, {p: MAX_ALLOWED_SPREAD_BPS for p in ctx.pairs},
                        oos_start, oos_end, exit_reference="rolling", cap_hours=ctx.bars_rule_cap_hours,
                        model="ratio")
    trial3_legacy = summarize_returns(daily_realized_returns(trial3.trades, oos_start, oos_end, CAPITAL_BASE, freq="D"))

    print_backtest_report(f"OOS TEST - model={ctx.spread_model} exit={ctx.exit_reference} | {selected.label}",
                          oos.trades, oos.sim_stats, ctx.model.pairs,
                          spread_guard_label=f"S̄_W={selected.spread_window} > {selected.guard_mode}")
    print_backtest_report(f"OOS REFERENZ (kein neuer Trial) - Trial-#3-Regel | rolling | cap {ctx.bars_rule_cap_hours:.0f}h",
                          trial3.trades, trial3.sim_stats, ctx.models["ratio"].pairs,
                          spread_guard_label="S̄_W=6 > 8 bps")

    print(LINE)
    print("📈 OOS-KENNZAHLEN (Sharpe MtM = Mark-to-Market, Werktage; Legacy = Exit-Datum, Kalendertage)")
    print(LINE)
    table = pd.DataFrame([
        _metrics_row(f"Trial #{num_trials} (registriert)", oos, legacy_oos.sharpe_annualized),
        _metrics_row("Trial-#3-Regel (Referenz)", trial3, trial3_legacy.sharpe_annualized),
    ])
    print(table.to_string(index=False))
    print(f"\nExit-Zerlegung Trial #{num_trials} (OOS):")
    breakdown = exit_reason_breakdown(oos.trades)
    print(breakdown.to_string() if not breakdown.empty else "  (keine Trades)")
    print(LINE)

    # ---------------- DSR ----------------------------------------------------
    log_entries = load_trial_log(trial_log)
    trial_var = trial_sr_variance_from_log(log_entries)
    stats = oos.stats
    expected_sr, dsr_z, dsr_prob = calculate_dsr(
        oos_sharpe=stats.sharpe_annualized, num_trials=num_trials, num_observations=stats.n_obs,
        skewness=stats.skewness, kurtosis=stats.kurtosis, trial_sr_variance=trial_var,
    )
    _, psr_z, psr_prob = calculate_dsr(
        oos_sharpe=stats.sharpe_annualized, num_trials=1, num_observations=stats.n_obs,
        skewness=stats.skewness, kurtosis=stats.kurtosis,
    )
    var_source = "empirisch aus Trial-Log" if trial_var is not None else "Null-Hypothese 1/(T-1)"
    print("\n" + LINE)
    print("🔬 DEFLATED SHARPE RATIO (Bailey & López de Prado 2014) - NUR OOS-Fenster")
    print(LINE)
    print(f"NUM_TRIALS N (Projekt-Log, inkl. dieses Laufs): {num_trials}")
    print(f"OOS-Beobachtungen T (Werktage)              : {stats.n_obs}")
    print(f"Annualisierte OOS Sharpe (MtM)               : {stats.sharpe_annualized:+.2f}  "
          f"(pro Tag {stats.sharpe_per_period:+.4f})")
    print(f"Skewness / Kurtosis (Pearson)                : {stats.skewness:+.2f} / {stats.kurtosis:.2f}")
    print(f"V[SR_n]-Quelle                               : {var_source}")
    print(f"Erwartete max. Sharpe durch Zufall (ann.)    : {expected_sr:+.2f}")
    print(f"PSR ohne Deflation (N = 1)                   : {psr_z:+.2f}σ / {psr_prob:.1%}")
    print(f"Deflated Sharpe Ratio (Z-Wert)               : {dsr_z:+.2f}σ")
    print(f"DSR = P(SR > SR0)                            : {dsr_prob:.1%}")
    print(f"  (Legacy-Formel, nur Abgleich mit alten Logs: "
          f"{legacy_dsr_zscore(stats.sharpe_annualized, num_trials, stats.n_obs, stats.skewness, stats.kurtosis):+.2f}σ)")
    if dsr_prob > DSR_CONFIDENCE and stats.sharpe_annualized > 0:
        print(f"✅ VALIDIERT: DSR {dsr_prob:.1%} > {DSR_CONFIDENCE:.0%}. Live-Übernahme (src/config.py):")
        print(f"   EXIT_Z_REFERENCE = {ctx.exit_reference!r}")
        print(f"   MAX_HOLDING_PERIOD_HOURS = {ctx.holding_cap_hours:.0f}")
        print(f"   DECAY_STOP_HOURS = {selected.decay_hours}")
        print(f"   DECAY_STOP_GAMMA = {selected.decay_gamma}")
        print(f"   SPREAD_SMOOTHING_WINDOW_BARS = {selected.spread_window}")
        print(f"   SPREAD_GUARD_THRESHOLDS = {{{', '.join(f'{p!r}: {v:.6f}' for p, v in thresholds.items())}}}")
        if ctx.spread_model == "beta":
            print(f"   HEDGE_BETAS = {{{', '.join(f'{p!r}: {b:.4f}' for p, b in (ctx.model.hedge_betas or {}).items())}}}")
            print("⚠️  hourly_job handelt aktuell die Ratio A/B (β = 1). Vor einer Live-Übernahme müssen "
                  "β-Spread-Signal und β-gewichtete Legs im Live-Pfad implementiert und getestet werden.")
    else:
        print(f"❌ NICHT VALIDIERT: DSR {dsr_prob:.1%} ≤ {DSR_CONFIDENCE:.0%} - Hypothese verworfen, "
              "Live-Konfiguration bleibt unverändert.")
    print(LINE + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--is-only", action="store_true",
                        help="Nur In-Sample: Grid, Attribution, Time-Stop-Zerlegung. Kein OOS, kein Trial-Log-Eintrag.")
    parser.add_argument("--exit-z", choices=("frozen", "rolling"), default="frozen",
                        help="Exit-Referenz (Trial #4: frozen). 'rolling' = Legacy-Vergleich; ein OOS-Lauf damit "
                             "wird als eigener Trial registriert.")
    parser.add_argument("--cap-unit", choices=("wallclock", "bars"), default="wallclock",
                        help="Holding-Cap-Einheit (Trial #4: wallclock). 'bars' = Legacy-Regel aus Trial #2/#3.")
    parser.add_argument("--spread-model", choices=("ratio", "beta"), default="ratio",
                        help="Gehandelte Serie: 'ratio' = A/B (Legacy, implizit β = 1); 'beta' = ln A − β_IS·ln B "
                             "mit β-gewichteten Legs (β auf Train fixiert).")
    parser.add_argument("--confirm-trial", action="store_true",
                        help="Pflicht für den vollen Lauf: bestätigt die OOS-Auswertung und die Registrierung "
                             "eines neuen Trials im DSR-Log.")
    parser.add_argument("--css-source", choices=("proxy", "entsoe"), default="proxy",
                        help="CSS veto input: legacy equity proxy (default, comparable to trials #1-#3) "
                             "or ENTSO-E day-ahead (live parity, needs ENTSOE_API_KEY).")
    parser.add_argument("--trial-log", type=Path, default=DSR_TRIAL_LOG_PATH,
                        help="Trial registry path (override ONLY for tests).")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    return run_study(css_source=args.css_source, trial_log=args.trial_log, is_only=args.is_only,
                     exit_reference=args.exit_z, cap_unit=args.cap_unit, spread_model=args.spread_model,
                     confirm_trial=args.confirm_trial)


if __name__ == "__main__":
    sys.exit(main())
