"""Purged walk-forward study: Dynamic Z-Score Decay Stop + smoothed spread guard.

Research design (pre-registered in code; nothing below is tuned on OOS data)
-----------------------------------------------------------------------------
1. Chronological split: first 60 % of the hourly grid = TRAIN. An EMBARGO of
   length max(holding period) follows the split (López de Prado 2018, ch. 7);
   the OOS TEST window starts after it. Features are computed causally on the
   full series (rolling windows only look back); simulations never carry
   positions across window borders (open positions are closed END_OF_DATA).
2. Pair selection (Engle-Granger, p < COINT_THRESHOLD) and OU half-life on
   TRAIN only. Outer holding cap H = round(2.5 x median TRAIN half-life), the
   same derivation as registered trial #2, so the decay stop is the only change
   in exit logic.
3. In-sample grid (TRAIN only):
       T_decay ∈ {off, 48, 72, 96, 144} h,  γ ∈ {0.80, 0.85, 0.90, 0.95},
       W ∈ {1, 6, 12} tradable bars,       guard ∈ {abs 8 bps, IS-quantile}
   Decay stop (Leung & Li 2015; Avellaneda & Lee 2010):
       exit if holding ≥ T_decay and |Z(t)| ≥ γ·|Z_entry|
   Smoothed guard (Ardia, Guidotti & Kroencke 2024):
       S̄(t) = (1/W)·Σ_{i<W} S(t-i) over tradable bars; veto if S̄(t) > threshold
       threshold = 8 bps ("abs") or the TRAIN q80 of S̄ per pair ("is_quantile").
   Objective: MtM business-day Sharpe on TRAIN, neighbourhood-averaged over the
   (T_decay, γ) grid to prefer stable plateaus; ≥ MIN_IS_TRADES trades required.
   "off"/W=1/abs are part of the grid, so the IS data can reject the hypothesis.
4. OOS: the frozen configuration is evaluated ONCE, registered via
   ``register_trial()`` immediately, then the DSR (Bailey & López de Prado 2014)
   is computed on MtM business-day returns with N = registered trials.
   A reference run (trial #2 hypothesis under identical mechanics) is printed
   for attribution only; it is not a new hypothesis and not registered.

Execution mechanics (live parity): tradability gate (no fills on stale bars),
Corwin-Schultz on real bars only, no entry at |Z| ≥ hard stop, costs charged on
a fixed 12-bar smoothed spread for every configuration.

Usage (inside the research container):
    docker compose --profile research run --rm bot-research \
        python3 -m src.research.walk_forward_decay_stop
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CAPITAL_BASE, CAPITAL_PER_LEG, COINT_THRESHOLD, COMMISSION_PER_TRADE, COST_SPREAD_WINDOW_BARS,
    DSR_TRIAL_LOG_PATH, FUNDAMENTAL_VETO_Z, HARD_STOP_LOSS_Z, MAX_ALLOWED_SPREAD_BPS,
    MAX_CONCURRENT_PAIRS, SPREAD_GUARD_IS_QUANTILE, TOP_EU_TICKERS, TRADING_DAYS_PER_YEAR,
    WEATHER_VETO_DELTA_Z, Z_ENTRY, Z_EXIT, ZSCORE_WINDOW_BARS,
)
from src.features.microstructure import smooth_spread_frame
from src.research.compare_subsystems import (
    MarketData, build_matrices_for_fixed_pairs, build_pair_matrices, build_tradable_matrix,
    load_market_and_feature_data, print_backtest_report, simulate_trades,
)
from src.research.dsr_calculator import (
    TrialLogError, calculate_dsr, legacy_dsr_zscore, load_trial_log, register_trial,
    trial_sr_variance_from_log,
)
from src.research.performance import (
    ReturnStats, daily_mtm_returns, daily_realized_returns, summarize_returns,
)

logger = logging.getLogger(__name__)

SCRIPT_VERSION: str = "walk-forward-decay-stop-v2"
TRAIN_FRACTION: float = 0.6
HALF_LIFE_MULTIPLIER: float = 2.5
DECAY_HOURS_GRID: tuple[float | None, ...] = (None, 48.0, 72.0, 96.0, 144.0)
DECAY_GAMMA_GRID: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95)
SPREAD_WINDOW_GRID: tuple[int, ...] = (1, 6, 12)
GUARD_MODES: tuple[str, ...] = ("abs", "is_quantile")
MIN_IS_TRADES: int = 10
MIN_TRADABLE_TRAIN_BARS: int = 500
DSR_CONFIDENCE: float = 0.95
LINE: str = "=" * 96


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    """One point of the in-sample grid."""

    decay_hours: float | None
    decay_gamma: float | None
    spread_window: int
    guard_mode: str

    @property
    def label(self) -> str:
        """Human-readable identifier."""
        decay = "off" if self.decay_hours is None else f"T={self.decay_hours:.0f}h γ={self.decay_gamma:.2f}"
        return f"decay[{decay}] W={self.spread_window} guard={self.guard_mode}"

    @property
    def complexity(self) -> int:
        """Tie-breaker: prefer the simpler configuration."""
        return int(self.decay_hours is not None) + int(self.spread_window > 1) + int(self.guard_mode != "abs")


REFERENCE_CONFIG = StrategyConfig(decay_hours=None, decay_gamma=None, spread_window=1, guard_mode="abs")


@dataclass(frozen=True, slots=True)
class PurgedSplit:
    """Chronological train / embargo / test partition of the bar index."""

    train_index: pd.DatetimeIndex
    embargo_index: pd.DatetimeIndex
    test_index: pd.DatetimeIndex
    embargo_hours: float


@dataclass(slots=True)
class StudyContext:
    """Everything a simulation needs; built once, shared by all grid points."""

    data: MarketData
    pairs: list[str]
    pair_meta: dict[str, dict[str, Any]]
    z_matrix: pd.DataFrame
    ratio_matrix: pd.DataFrame
    spread_matrix: pd.DataFrame
    cost_spread_matrix: pd.DataFrame
    tradable_matrix: pd.DataFrame
    holding_cap_hours: float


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
def build_grid(holding_cap_hours: float) -> list[StrategyConfig]:
    """Full in-sample grid.

    Decay 'off' is not crossed with γ, and T_decay values at or beyond the
    holding cap are dropped (they can never fire and would duplicate 'off').
    """
    grid: list[StrategyConfig] = []
    hours_grid = [h for h in DECAY_HOURS_GRID if h is None or h < holding_cap_hours]
    for window in SPREAD_WINDOW_GRID:
        for mode in GUARD_MODES:
            for hours in hours_grid:
                gammas: Sequence[float | None] = (None,) if hours is None else DECAY_GAMMA_GRID
                for gamma in gammas:
                    grid.append(StrategyConfig(hours, gamma, window, mode))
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
) -> EvaluationResult:
    """Simulate one configuration on ``timestamps`` and compute MtM statistics."""
    data = ctx.data
    trades, sim_stats = simulate_trades(
        timestamps, ctx.z_matrix, ctx.ratio_matrix, ctx.spread_matrix, ctx.pair_meta, ctx.pairs,
        data["df_css"], data["df_weather_z"], True,
        z_entry=Z_ENTRY, z_exit=Z_EXIT, hard_stop_loss_z=HARD_STOP_LOSS_Z,
        max_holding_period_hours=ctx.holding_cap_hours, max_concurrent_pairs=MAX_CONCURRENT_PAIRS,
        max_allowed_spread_bps=dict(thresholds), fundamental_veto_z=FUNDAMENTAL_VETO_Z,
        capital_per_leg=CAPITAL_PER_LEG, commission_per_trade=COMMISSION_PER_TRADE,
        t_decay=config.decay_hours, z_decay_factor=config.decay_gamma,
        spread_smooth_hours=config.spread_window, tradable_matrix=ctx.tradable_matrix,
        cost_spread_matrix=ctx.cost_spread_matrix, close_open_at_end=True,
        block_entries_beyond_hard_stop=True, block_same_bar_reentry=True,
        weather_veto_delta_z=WEATHER_VETO_DELTA_Z,
    )
    returns = daily_mtm_returns(
        trades, ctx.ratio_matrix, window_start, window_end,
        capital_per_leg=CAPITAL_PER_LEG, commission_per_trade=COMMISSION_PER_TRADE, capital_base=CAPITAL_BASE,
    )
    return EvaluationResult(config, trades, sim_stats, returns, summarize_returns(returns), dict(thresholds))


def neighbourhood_scores(grid_df: pd.DataFrame) -> pd.Series:
    """Average IS Sharpe over the adjacent (T_decay, γ) cells of the same (W, guard).

    Ineligible configurations (too few trades) score -inf and are excluded
    from their neighbours' averages.
    """
    hours_axis = [h for h in DECAY_HOURS_GRID if h is not None]
    scores = pd.Series(-np.inf, index=grid_df.index, dtype=float)
    eligible = grid_df["n_trades"] >= MIN_IS_TRADES
    for idx, row in grid_df.iterrows():
        if not eligible[idx]:
            continue
        if row["decay_hours"] is None or (isinstance(row["decay_hours"], float) and math.isnan(row["decay_hours"])):
            scores[idx] = row["sharpe"]
            continue
        h_pos = hours_axis.index(row["decay_hours"])
        g_pos = DECAY_GAMMA_GRID.index(row["decay_gamma"])
        mask = (
            (grid_df["spread_window"] == row["spread_window"]) & (grid_df["guard_mode"] == row["guard_mode"])
            & grid_df["decay_hours"].isin(hours_axis[max(0, h_pos - 1): h_pos + 2])
            & grid_df["decay_gamma"].isin(DECAY_GAMMA_GRID[max(0, g_pos - 1): g_pos + 2])
            & eligible
        )
        scores[idx] = float(grid_df.loc[mask, "sharpe"].mean())
    return scores


def _bps(value: float) -> float:
    return value * 10_000.0


def _data_fingerprint(df_close: pd.DataFrame) -> str:
    digest = hashlib.sha256(pd.util.hash_pandas_object(df_close, index=True).to_numpy().tobytes())
    return digest.hexdigest()[:16]


def reentries_after_stops(trades: pd.DataFrame, within_hours: float = 24.0) -> int:
    """Count re-entries into the same pair within ``within_hours`` after a stop exit.

    A high count means stopped-out pairs are immediately re-opened, which
    dilutes the effect of the decay / time stop (candidate follow-up rule:
    re-arm only after |Z| < z_exit).
    """
    if trades.empty:
        return 0
    count = 0
    stops = trades[trades["reason"].isin(["DECAY_STOP", "TIME_STOP", "HARD_STOP"])]
    for stop in stops.itertuples(index=False):
        later = trades[(trades["pair"] == stop.pair) & (trades["entry_time"] >= stop.exit_time)
                       & (trades["entry_time"] <= stop.exit_time + pd.Timedelta(hours=within_hours))]
        count += int(not later.empty)
    return count


def _metrics_row(label: str, result: EvaluationResult, legacy_sharpe: float) -> dict[str, Any]:
    trades = result.trades
    reasons = trades["reason"].value_counts().to_dict() if not trades.empty else {}
    return {
        "run": label,
        "trades": len(trades),
        "net_pnl_eur": round(float(trades["pnl"].sum()), 2) if not trades.empty else 0.0,
        "sharpe_mtm": round(result.stats.sharpe_annualized, 2),
        "skew": round(result.stats.skewness, 2),
        "kurt": round(result.stats.kurtosis, 2),
        "max_dd_pct": round(result.stats.max_drawdown * 100, 2),
        "sharpe_legacy": round(legacy_sharpe, 2),
        "decay_stops": int(reasons.get("DECAY_STOP", 0)),
        "time_stops": int(reasons.get("TIME_STOP", 0)),
        "worst_trade_eur": round(float(trades["pnl"].min()), 2) if not trades.empty else 0.0,
        "reentry_24h_after_stop": reentries_after_stops(trades),
    }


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


def build_context(data: MarketData, split_fraction: float) -> tuple[StudyContext, PurgedSplit] | None:
    """In-sample pair selection, half-life, holding cap and embargoed split."""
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
    median_hl_bars = float(np.median(half_lives))
    holding_cap = float(round(HALF_LIFE_MULTIPLIER * median_hl_bars))

    split = purged_split(df_close.index, split_fraction, embargo_hours=holding_cap)
    train_index = split.train_index
    wallclock_h_per_bar = (train_index[-1] - train_index[0]).total_seconds() / 3600.0 / max(len(train_index) - 1, 1)

    tuples = [(str(pair_meta[p]["stock_a"]), str(pair_meta[p]["stock_b"])) for p in pairs]
    z_full, ratio_full, spread_full = build_matrices_for_fixed_pairs(
        df_close, df_high, df_low, tuples, df_live=df_live,
    )
    cost_spread = smooth_spread_frame(spread_full, COST_SPREAD_WINDOW_BARS, tradable_matrix=tradable)
    ctx = StudyContext(
        data=data, pairs=pairs, pair_meta=pair_meta, z_matrix=z_full, ratio_matrix=ratio_full,
        spread_matrix=spread_full, cost_spread_matrix=cost_spread, tradable_matrix=tradable,
        holding_cap_hours=holding_cap,
    )

    print("\n" + LINE)
    print("📅 PURGED WALK-FORWARD SPLIT")
    print(LINE)
    print(f"Train   : {train_index[0]} → {train_index[-1]} ({len(train_index)} Bars)")
    if len(split.embargo_index):
        print(f"Embargo : {split.embargo_index[0]} → {split.embargo_index[-1]} "
              f"({len(split.embargo_index)} Bars, {holding_cap:.0f}h = max. Haltedauer)")
    if len(split.test_index):
        print(f"Test OOS: {split.test_index[0]} → {split.test_index[-1]} ({len(split.test_index)} Bars)")
    print(LINE)

    print("\n" + LINE)
    print("📐 TRAIN: Pair-Selektion, OU-Halbwertszeit & Spread-Niveau (nur handelbare Bars)")
    print(LINE)
    rows = []
    for pid in pairs:
        hl = pair_meta[pid]["half_life_bars"]
        tradable_train = tradable[pid].reindex(train_index, fill_value=False).astype(bool)
        s_train = spread_full[pid].reindex(train_index)[tradable_train].dropna()
        test_mask = tradable[pid].reindex(split.test_index, fill_value=False).astype(bool)
        s_test = spread_full[pid].reindex(split.test_index)[test_mask].dropna()
        rows.append({
            "pair": pid, "coint_p": round(pair_meta[pid]["coint_p_value"], 4),
            "t½_bars": round(hl, 1) if not math.isnan(hl) else "n/a",
            "t½_wall_h": round(hl * wallclock_h_per_bar, 1) if not math.isnan(hl) else "n/a",
            "IS_mean_bps": round(_bps(s_train.mean()), 1), "IS_med_bps": round(_bps(s_train.median()), 1),
            "IS_p80_bps": round(_bps(s_train.quantile(0.8)), 1),
            "IS_>8bps_%": round((s_train > MAX_ALLOWED_SPREAD_BPS).mean() * 100, 1),
            "OOS_mean_bps": round(_bps(s_test.mean()), 1) if not s_test.empty else "n/a",
        })
    print(pd.DataFrame(rows).to_string(index=False))
    if excluded:
        print(f"⚠️  Ausgeschlossen (keine synchronen Bars): {', '.join(excluded)}")
    print(f"\nMedian Train-t½: {median_hl_bars:.1f} Bars ≈ {median_hl_bars * wallclock_h_per_bar:.1f} Wall-Clock-h "
          f"({wallclock_h_per_bar:.2f} h/Bar)")
    print(f"Holding-Cap H = round({HALF_LIFE_MULTIPLIER} x {median_hl_bars:.1f}) = {holding_cap:.0f}h "
          "(identische Ableitung wie Trial #2; Einheit Bars→h unverändert übernommen)")
    print(LINE)
    return ctx, split


def calibrate_in_sample(ctx: StudyContext, split: PurgedSplit) -> tuple[pd.DataFrame, StrategyConfig, dict[str, float]] | None:
    """Evaluate the full grid on TRAIN and select the frozen configuration."""
    timestamps = split.train_index[ZSCORE_WINDOW_BARS:]
    if len(timestamps) < 2:
        logger.error("❌ Train-Fenster zu kurz für die Kalibrierung.")
        return None
    start, end = timestamps[0], timestamps[-1]
    threshold_cache: dict[tuple[int, str], dict[str, float]] = {}
    rows: list[dict[str, Any]] = []
    grid = build_grid(ctx.holding_cap_hours)
    logger.info("🔧 In-Sample-Grid: %d Konfigurationen auf %d Train-Bars...", len(grid), len(timestamps))
    for config in grid:
        key = (config.spread_window, config.guard_mode)
        if key not in threshold_cache:
            threshold_cache[key] = calibrate_spread_thresholds(ctx, split.train_index, *key)
        result = run_config(ctx, config, timestamps, threshold_cache[key], start, end)
        trades = result.trades
        rows.append({
            "config": config, "label": config.label,
            "decay_hours": config.decay_hours, "decay_gamma": config.decay_gamma,
            "spread_window": config.spread_window, "guard_mode": config.guard_mode,
            "n_trades": len(trades), "sharpe": result.stats.sharpe_annualized,
            "net_pnl": float(trades["pnl"].sum()) if not trades.empty else 0.0,
            "max_dd_pct": result.stats.max_drawdown * 100,
            "decay_stops": int((trades["reason"] == "DECAY_STOP").sum()) if not trades.empty else 0,
            "spread_vetoes": result.sim_stats["spread_vetoed"],
        })
    grid_df = pd.DataFrame(rows)
    grid_df["robust_score"] = neighbourhood_scores(grid_df)
    grid_df["complexity"] = [c.complexity for c in grid_df["config"]]
    ranked = grid_df.sort_values(["robust_score", "complexity"], ascending=[False, True])

    print("\n" + LINE)
    print(f"🔧 IN-SAMPLE KALIBRIERUNG (nur Train, {len(grid_df)} Konfigurationen, min. {MIN_IS_TRADES} Trades)")
    print(LINE)
    view = ranked[["label", "n_trades", "sharpe", "robust_score", "net_pnl", "max_dd_pct", "decay_stops", "spread_vetoes"]].head(12)
    print(view.round(2).to_string(index=False))
    ref_row = grid_df[[cfg == REFERENCE_CONFIG for cfg in grid_df["config"]]].iloc[0]
    print(f"\nIS-Referenz ({REFERENCE_CONFIG.label}): Trades {ref_row['n_trades']} | Sharpe {ref_row['sharpe']:.2f} | "
          f"Net {ref_row['net_pnl']:+.2f} EUR")
    if not np.isfinite(ranked.iloc[0]["robust_score"]):
        print(f"❌ Keine Konfiguration erreicht {MIN_IS_TRADES} IS-Trades - keine Hypothese, kein OOS-Test.")
        print(LINE)
        return None
    selected: StrategyConfig = ranked.iloc[0]["config"]
    thresholds = threshold_cache[(selected.spread_window, selected.guard_mode)]
    print(LINE)
    return grid_df, selected, thresholds


def run_study(css_source: str, trial_log: Path) -> int:
    """Execute the full purged walk-forward study. Returns a process exit code."""
    logger.info("🏷️  SCRIPT VERSION: %s", SCRIPT_VERSION)
    try:
        data = load_market_and_feature_data(css_source=css_source)  # type: ignore[arg-type]
    except RuntimeError as exc:
        logger.error("❌ Datenbeschaffung fehlgeschlagen: %s", exc)
        return 2
    try:
        load_trial_log(trial_log)
    except TrialLogError as exc:
        logger.critical("❌ %s", exc)
        return 3

    print_data_diagnostics(data)
    built = build_context(data, TRAIN_FRACTION)
    if built is None:
        return 4
    ctx, split = built
    if len(split.test_index) < 2:
        logger.error("❌ Kein OOS-Fenster nach Embargo übrig.")
        return 4

    calibrated = calibrate_in_sample(ctx, split)
    if calibrated is None:
        return 5
    _grid_df, selected, thresholds = calibrated

    print("\n" + LINE)
    print("🧊 EINGEFRORENE PARAMETER (In-Sample bestimmt, unverändert auf OOS angewendet)")
    print(LINE)
    if selected.decay_hours is None:
        print("Decay Stop     : DEAKTIVIERT (IS verwirft T_decay/γ gegenüber reinem Holding-Cap)")
    else:
        print(f"T_decay        : {selected.decay_hours:.0f}h (Wall-Clock)")
        print(f"γ (Retention)  : {selected.decay_gamma:.2f}  → Exit wenn |Z(t)| ≥ {selected.decay_gamma:.2f}·|Z_entry|")
    print(f"W (Glättung)   : {selected.spread_window} handelbare Bars")
    print(f"Guard-Modus    : {selected.guard_mode}")
    print("Threshold/Paar : " + ", ".join(f"{p}={_bps(v):.1f}bps" for p, v in thresholds.items()))
    print(f"Holding-Cap    : {ctx.holding_cap_hours:.0f}h | Embargo: {split.embargo_hours:.0f}h")
    print(LINE)

    # ---------------- OOS: exactly one evaluation of the frozen config -----
    test_ts = split.test_index
    oos_start, oos_end = test_ts[0], test_ts[-1]
    oos = run_config(ctx, selected, test_ts, thresholds, oos_start, oos_end)
    legacy_oos = daily_realized_returns(oos.trades, oos_start, oos_end, CAPITAL_BASE, freq="D")
    legacy_stats = summarize_returns(legacy_oos)

    description = (
        f"DecayStop {selected.label} | cap={ctx.holding_cap_hours:.0f}h | embargo={split.embargo_hours:.0f}h "
        f"| purged WF 60/40 | MtM business-day returns"
    )
    metrics = {
        "script": SCRIPT_VERSION,
        "sharpe_annualized": oos.stats.sharpe_annualized,
        "sharpe_per_period": oos.stats.sharpe_per_period,
        "n_obs": oos.stats.n_obs, "skewness": oos.stats.skewness, "kurtosis": oos.stats.kurtosis,
        "return_definition": "mtm_business_days", "periods_per_year": TRADING_DAYS_PER_YEAR,
        "n_trades": len(oos.trades), "net_pnl_eur": float(oos.trades["pnl"].sum()) if not oos.trades.empty else 0.0,
        "params": {"decay_hours": selected.decay_hours, "decay_gamma": selected.decay_gamma,
                   "spread_window": selected.spread_window, "guard_mode": selected.guard_mode,
                   "thresholds": thresholds, "holding_cap_hours": ctx.holding_cap_hours},
        "windows": {"train": [str(split.train_index[0]), str(split.train_index[-1])],
                    "test": [str(oos_start), str(oos_end)], "embargo_hours": split.embargo_hours},
        "pairs": ctx.pairs, "css_source": data["css_source"],
        "data_fingerprint": _data_fingerprint(data["df_close"]),
    }
    try:
        num_trials = register_trial(description, metrics=metrics, log_path=trial_log)
    except TrialLogError as exc:
        logger.critical("❌ Trial-Registrierung fehlgeschlagen - Ergebnis wird verworfen: %s", exc)
        return 3

    # Reference: trial #2 hypothesis under identical mechanics (attribution only)
    reference = run_config(ctx, REFERENCE_CONFIG, test_ts, {p: MAX_ALLOWED_SPREAD_BPS for p in ctx.pairs},
                           oos_start, oos_end)
    reference_legacy = summarize_returns(daily_realized_returns(reference.trades, oos_start, oos_end, CAPITAL_BASE, freq="D"))

    guard_label = f"S̄_W={selected.spread_window} > {selected.guard_mode}"
    print_backtest_report(f"OOS TEST - {selected.label}", oos.trades, oos.sim_stats, ctx.pairs,
                          spread_guard_label=guard_label)
    print_backtest_report(f"OOS REFERENZ (kein neuer Trial) - {REFERENCE_CONFIG.label} | cap {ctx.holding_cap_hours:.0f}h",
                          reference.trades, reference.sim_stats, ctx.pairs, spread_guard_label="> 8 bps instantan")

    print(LINE)
    print("📈 OOS-KENNZAHLEN (Sharpe MtM = Mark-to-Market, Werktage; Legacy = Exit-Datum, Kalendertage)")
    print(LINE)
    table = pd.DataFrame([
        _metrics_row("Decay-Stop (registriert)", oos, legacy_stats.sharpe_annualized),
        _metrics_row(f"Referenz (Cap {ctx.holding_cap_hours:.0f}h, ohne Decay)", reference,
                     reference_legacy.sharpe_annualized),
    ])
    print(table.to_string(index=False))
    print(LINE)

    # ---------------- DSR ----------------------------------------------------
    log_entries = load_trial_log(trial_log)
    trial_var = trial_sr_variance_from_log(log_entries)
    stats = oos.stats
    expected_sr, dsr_z, dsr_prob = calculate_dsr(
        oos_sharpe=stats.sharpe_annualized, num_trials=num_trials, num_observations=stats.n_obs,
        skewness=stats.skewness, kurtosis=stats.kurtosis, trial_sr_variance=trial_var,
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
    print(f"Deflated Sharpe Ratio (Z-Wert)               : {dsr_z:+.2f}σ")
    print(f"DSR = P(SR > SR0)                            : {dsr_prob:.1%}")
    print(f"  (Legacy-Formel, nur Abgleich mit alten Logs: "
          f"{legacy_dsr_zscore(stats.sharpe_annualized, num_trials, stats.n_obs, stats.skewness, stats.kurtosis):+.2f}σ)")
    if dsr_prob > DSR_CONFIDENCE and stats.sharpe_annualized > 0:
        print(f"✅ VALIDIERT: DSR {dsr_prob:.1%} > {DSR_CONFIDENCE:.0%}. Live-Übernahme (src/config.py):")
        print(f"   DECAY_STOP_HOURS = {selected.decay_hours}")
        print(f"   DECAY_STOP_GAMMA = {selected.decay_gamma}")
        print(f"   SPREAD_SMOOTHING_WINDOW_BARS = {selected.spread_window}")
        print(f"   SPREAD_GUARD_THRESHOLDS = {{{', '.join(f'{p!r}: {v:.6f}' for p, v in thresholds.items())}}}")
    else:
        print(f"❌ NICHT VALIDIERT: DSR {dsr_prob:.1%} ≤ {DSR_CONFIDENCE:.0%} - Hypothese verworfen, "
              "Live-Konfiguration bleibt unverändert.")
    print(LINE + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--css-source", choices=("proxy", "entsoe"), default="proxy",
                        help="CSS veto input: legacy equity proxy (default, comparable to trials #1/#2) "
                             "or ENTSO-E day-ahead (live parity, needs ENTSOE_API_KEY).")
    parser.add_argument("--trial-log", type=Path, default=DSR_TRIAL_LOG_PATH,
                        help="Trial registry path (override ONLY for tests).")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    return run_study(css_source=args.css_source, trial_log=args.trial_log)


if __name__ == "__main__":
    sys.exit(main())
