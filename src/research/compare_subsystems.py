"""Comparative backtest engine (research core, synchronised with the live engine).

Provides the building blocks re-used by every walk-forward study:

* :func:`load_market_and_feature_data` - hourly OHLC (+ live mask), CSS and
  weather features.
* :func:`build_pair_matrices` / :func:`build_matrices_for_fixed_pairs` -
  ratio z-scores, ratios and Corwin-Schultz pair spreads.
* :func:`simulate_trades` - event-driven portfolio simulation that uses the
  *same* rule functions as ``src/execution/hourly_job.py``
  (``src/strategies/pair_rules.py``).

``simulate_trades`` is backward compatible: with its legacy arguments only it
reproduces the previous engine bar-for-bar. New keyword-only options add the
dynamic decay stop, the smoothed spread guard and live-parity execution
hygiene (tradability gate, end-of-data close, entry block beyond hard stop).
"""

from __future__ import annotations

import itertools
import logging
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal, NotRequired, TypedDict

import numpy as np
import pandas as pd
import requests
from statsmodels.tsa.stattools import coint

from src.config import (
    CAPITAL_BASE, CAPITAL_PER_LEG, COINT_THRESHOLD, COMMISSION_PER_TRADE,
    DEFAULT_FALLBACK_SPREAD_BPS, EU_GAS_TICKER, FUNDAMENTAL_VETO_Z, HARD_STOP_LOSS_Z,
    MAX_ALLOWED_SPREAD_BPS, MAX_CONCURRENT_PAIRS, MAX_HOLDING_PERIOD_HOURS,
    MIN_PAIR_OBSERVATIONS, TOP_EU_TICKERS, WEATHER_VETO_DELTA_Z, Z_ENTRY, Z_EXIT,
)
from src.data_fetchers.market_data import (
    HourlyOHLC, MarketDataError, download_hourly_ohlc, extract_ohlc_field, tradable_pair_mask,
)
from src.data_fetchers.multi_region_weather import CLUSTERS, apply_turbine_power_curve
from src.features.exposure_matrix import UTILITY_EXPOSURE
from src.features.half_life import estimate_ou_half_life
from src.features.microstructure import (
    corwin_schultz_spread_series, pair_spread_series, smooth_spread_frame,
)
from src.features.pair_signals import (
    frozen_zscore, log_spread, ols_log_spread, ratio_zscore, ratio_zscore_components, rolling_zscore_components,
)
from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.strategies.pair_rules import (
    ExitReason, ExitRuleParams, entry_direction, evaluate_exit, rank_entry_candidates,
)

logger = logging.getLogger(__name__)

__all__ = [
    "MarketData", "beta_leg_notionals", "build_beta_spread_matrices", "build_matrices_for_fixed_pairs",
    "build_pair_matrices", "build_ratio_moment_matrices", "build_tradable_matrix",
    "compute_utility_vectorized_weather_zscores", "corwin_schultz_spread_series",
    "fetch_historical_weather_archive", "load_market_and_feature_data", "print_backtest_report",
    "run_comparative_backtest", "simulate_trades",
]

OPEN_METEO_ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
YF_HISTORY_PERIOD: str = "729d"
CssSource = Literal["proxy", "entsoe"]
ExitZReference = Literal["rolling", "frozen"]

# Backward-compatible aliases (former private helpers of this module)
_extract_ohlc_field = extract_ohlc_field
_calculate_half_life = estimate_ou_half_life


class MarketData(TypedDict):
    """Return type of :func:`load_market_and_feature_data` (dict-compatible)."""

    df_close: pd.DataFrame
    df_high: pd.DataFrame
    df_low: pd.DataFrame
    df_live: pd.DataFrame
    df_css: pd.DataFrame
    df_weather_z: pd.DataFrame
    css_source: str
    restamped_share: NotRequired[dict[str, float]]


# ---------------------------------------------------------------------------
# Feature data
# ---------------------------------------------------------------------------
def fetch_historical_weather_archive(start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    """Download realised hourly weather per cluster from the Open-Meteo archive.

    Returns an empty dict on failure (the weather veto is then inactive).
    """
    logger.info("📥 Downloading historical weather archive from Open-Meteo...")
    cluster_names = list(CLUSTERS.keys())
    params: dict[str, Any] = {
        "latitude": [c["lat"] for c in CLUSTERS.values()],
        "longitude": [c["lon"] for c in CLUSTERS.values()],
        "start_date": start_date, "end_date": end_date,
        "hourly": ["wind_speed_100m", "shortwave_radiation", "temperature_2m"],
        "timezone": "UTC",
    }
    try:
        response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
        response.raise_for_status()
        data_list = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.error("❌ Weather archive fetch failed: %s", exc)
        return {}

    if not isinstance(data_list, list):
        data_list = [data_list]
    cluster_results: dict[str, pd.DataFrame] = {}
    try:
        for idx, data in enumerate(data_list):
            hourly = data["hourly"]
            df = pd.DataFrame({
                "timestamp": pd.to_datetime(hourly["time"], utc=True),
                "wind_100m": hourly["wind_speed_100m"],
                "solar": hourly["shortwave_radiation"],
                "temp_2m": hourly["temperature_2m"],
            }).set_index("timestamp")
            df["wind_power"] = apply_turbine_power_curve(df["wind_100m"].to_numpy(dtype=float))
            df["solar_power"] = (df["solar"] / 1000.0).clip(lower=0.0, upper=1.0)
            df["hdd"] = (18.0 - df["temp_2m"]).clip(lower=0.0)
            cluster_results[cluster_names[idx]] = df
    except (KeyError, IndexError, TypeError) as exc:
        logger.error("❌ Unexpected Open-Meteo archive payload: %s", exc)
        return {}
    logger.info("✅ Historical weather archive downloaded successfully.")
    return cluster_results


def compute_utility_vectorized_weather_zscores(weather_clusters: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-ticker weather z-score: 48h forward mean vs 14d trailing baseline.

    WARNING (look-ahead): the forward window uses *realised* weather as a
    perfect 48h forecast. The live engine uses actual forecasts, so the
    backtest weather veto is optimistic. A causal replacement would use the
    Open-Meteo Previous-Runs API (forecasts issued 1-2 days earlier).
    """
    stock_zscores: dict[str, pd.Series] = {}
    for ticker, exposure in UTILITY_EXPOSURE.items():
        cluster_df = weather_clusters.get(str(exposure["cluster"]))
        if cluster_df is None or cluster_df.empty:
            continue
        gen_idx = (
            cluster_df["wind_power"] * exposure["w_wind"]
            + cluster_df["solar_power"] * exposure["w_solar"]
            - (cluster_df["hdd"] / 15.0) * exposure["w_hdd"]
        )
        hist_mean = gen_idx.rolling(336, min_periods=168).mean()
        hist_std = gen_idx.rolling(336, min_periods=168).std() + 1e-8
        fwd_mean = gen_idx.iloc[::-1].rolling(48, min_periods=24).mean().iloc[::-1]
        stock_zscores[ticker] = ((fwd_mean - hist_mean) / hist_std).fillna(0.0)
    return pd.DataFrame(stock_zscores)


def _css_from_proxy(df_close: pd.DataFrame) -> pd.DataFrame:
    """Legacy CSS proxy: mean(RWE.DE, ENGI.PA) equity price as 'power' vs TTF=F.

    Kept for comparability with registered trials. It is NOT the live CSS
    (live uses ENTSO-E DE-LU day-ahead prices) and is endogenous to the traded
    equities.
    """
    engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.35)
    df_power = df_close[["RWE.DE", "ENGI.PA"]].mean(axis=1).to_frame(name="price")
    df_gas = (df_close[[EU_GAS_TICKER]].rename(columns={EU_GAS_TICKER: "price"})
              if EU_GAS_TICKER in df_close.columns else df_power)
    pl_css = engine.compute_features(df_power=df_power, df_gas=df_gas)
    return pl_css.to_pandas().set_index("timestamp") if not pl_css.is_empty() else pd.DataFrame()


def _css_from_entsoe(df_close: pd.DataFrame) -> pd.DataFrame:
    """Live-parity CSS: ENTSO-E DE-LU day-ahead (known D-1) vs TTF=F hourly close.

    Raises:
        RuntimeError: if ENTSO-E data cannot be obtained.
    """
    from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher, EntsoeFetchError

    if EU_GAS_TICKER not in df_close.columns:
        raise RuntimeError(f"{EU_GAS_TICKER} missing - cannot build ENTSO-E CSS.")
    try:
        df_power = CachedEntsoeFetcher().fetch_day_ahead(df_close.index[0], df_close.index[-1])
    except EntsoeFetchError as exc:
        raise RuntimeError(f"ENTSO-E day-ahead download failed: {exc}") from exc
    df_gas = df_close[[EU_GAS_TICKER]].rename(columns={EU_GAS_TICKER: "price"})
    engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.35)
    pl_css = engine.compute_features(df_power=df_power, df_gas=df_gas)
    return pl_css.to_pandas().set_index("timestamp") if not pl_css.is_empty() else pd.DataFrame()


def load_market_and_feature_data(css_source: CssSource = "proxy") -> MarketData:
    """Download 729 days of hourly bars plus CSS and weather features.

    Args:
        css_source: ``"proxy"`` (legacy, default) or ``"entsoe"`` (live parity).

    Raises:
        RuntimeError: if market data is unavailable or too short.
    """
    all_tickers = TOP_EU_TICKERS + [EU_GAS_TICKER]
    logger.info("📥 Downloading %d tickers over %s (1h)...", len(all_tickers), YF_HISTORY_PERIOD)
    try:
        ohlc: HourlyOHLC = download_hourly_ohlc(all_tickers, period=YF_HISTORY_PERIOD, min_bars=168)
    except MarketDataError as exc:
        raise RuntimeError(str(exc)) from exc

    df_close = ohlc.close
    logger.info(
        "✅ %d clean hourly bars, %s to %s.", len(df_close), df_close.index[0].date(), df_close.index[-1].date(),
    )

    weather_clusters = fetch_historical_weather_archive(
        df_close.index[0].strftime("%Y-%m-%d"), df_close.index[-1].strftime("%Y-%m-%d"),
    )
    df_weather_z = compute_utility_vectorized_weather_zscores(weather_clusters) if weather_clusters else pd.DataFrame()

    df_css = _css_from_entsoe(df_close) if css_source == "entsoe" else _css_from_proxy(df_close)
    if not df_css.empty:
        df_css.index = pd.to_datetime(df_css.index, utc=True)
        df_css = df_css[~df_css.index.duplicated(keep="last")].sort_index()
    if css_source == "proxy":
        logger.warning("⚠️  CSS source = PROXY (equity prices as power price) - not the live ENTSO-E CSS.")

    return MarketData(
        df_close=df_close, df_high=ohlc.high, df_low=ohlc.low, df_live=ohlc.live,
        df_css=df_css, df_weather_z=df_weather_z, css_source=css_source,
        restamped_share=dict(ohlc.restamped_share),
    )


# ---------------------------------------------------------------------------
# Pair matrices
# ---------------------------------------------------------------------------
def _cointegration_p_value(series_a: pd.Series, series_b: pd.Series) -> float:
    """Engle-Granger p-value; 1.0 if the test cannot be computed."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, p_value, _ = coint(series_a.to_numpy(), series_b.to_numpy())
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("Cointegration test failed: %s", exc)
        return 1.0
    return float(p_value) if math.isfinite(p_value) else 1.0


def _pair_spread(
    df_high: pd.DataFrame, df_low: pd.DataFrame, stock_a: str, stock_b: str,
    index: pd.Index, df_live: pd.DataFrame | None,
) -> pd.Series:
    live_a = df_live[stock_a].reindex(index) if df_live is not None else None
    live_b = df_live[stock_b].reindex(index) if df_live is not None else None
    return pair_spread_series(
        df_high[stock_a].reindex(index), df_low[stock_a].reindex(index),
        df_high[stock_b].reindex(index), df_low[stock_b].reindex(index),
        live_a=live_a, live_b=live_b,
    )


def build_pair_matrices(
    df_close: pd.DataFrame,
    df_high: pd.DataFrame,
    df_low: pd.DataFrame,
    valid_tickers: list[str],
    coint_threshold: float,
    *,
    df_live: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    """Select cointegrated pairs and build z-score / ratio / spread matrices.

    Args:
        df_live: optional live mask; if given, Corwin-Schultz spreads are
            computed on real bars only (see ``features/microstructure.py``).

    Returns:
        ``(z_matrix, ratio_matrix, spread_matrix, pair_meta)``. ``pair_meta``
        carries ``half_life_hours`` (legacy key name - the unit is *bars*;
        ``half_life_bars`` holds the same value).
    """
    z_cols: dict[str, pd.Series] = {}
    ratio_cols: dict[str, pd.Series] = {}
    spread_cols: dict[str, pd.Series] = {}
    pair_meta: dict[str, dict[str, Any]] = {}

    for stock_a, stock_b in itertools.combinations(valid_tickers, 2):
        s1, s2 = df_close[stock_a].dropna(), df_close[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < MIN_PAIR_OBSERVATIONS:
            continue
        s1_c, s2_c = s1.loc[common_idx], s2.loc[common_idx]

        p_val = _cointegration_p_value(s1_c, s2_c)
        if p_val >= coint_threshold:
            continue

        pair_id = f"{stock_a}/{stock_b}"
        ratio, z_series = ratio_zscore(s1_c, s2_c)
        pair_spread = _pair_spread(df_high, df_low, stock_a, stock_b, common_idx, df_live)
        ols_spread, hedge_beta, _ = ols_log_spread(s1_c, s2_c)
        half_life = estimate_ou_half_life(ols_spread)

        z_cols[pair_id], ratio_cols[pair_id], spread_cols[pair_id] = z_series, ratio, pair_spread
        pair_meta[pair_id] = {
            "stock_a": stock_a, "stock_b": stock_b,
            "coint_p_value": p_val, "hedge_beta": hedge_beta,
            "half_life_hours": half_life, "half_life_bars": half_life,
            "avg_spread_bps": float(pair_spread.mean() * 10000),
        }

    def _frame(cols: dict[str, pd.Series]) -> pd.DataFrame:
        return pd.DataFrame(cols, index=df_close.index) if cols else pd.DataFrame(index=df_close.index)

    return _frame(z_cols), _frame(ratio_cols), _frame(spread_cols), pair_meta


def build_matrices_for_fixed_pairs(
    df_close: pd.DataFrame,
    df_high: pd.DataFrame,
    df_low: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    *,
    df_live: pd.DataFrame | None = None,
    min_observations: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Z-score / ratio / spread matrices for a pre-selected pair list (no coint test)."""
    z_cols: dict[str, pd.Series] = {}
    ratio_cols: dict[str, pd.Series] = {}
    spread_cols: dict[str, pd.Series] = {}
    for stock_a, stock_b in pairs:
        if stock_a not in df_close.columns or stock_b not in df_close.columns:
            continue
        s1, s2 = df_close[stock_a].dropna(), df_close[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < min_observations:
            continue
        pair_id = f"{stock_a}/{stock_b}"
        ratio, z_series = ratio_zscore(s1.loc[common_idx], s2.loc[common_idx])
        z_cols[pair_id], ratio_cols[pair_id] = z_series, ratio
        spread_cols[pair_id] = _pair_spread(df_high, df_low, stock_a, stock_b, common_idx, df_live)

    def _frame(cols: dict[str, pd.Series]) -> pd.DataFrame:
        return pd.DataFrame(cols, index=df_close.index) if cols else pd.DataFrame(index=df_close.index)

    return _frame(z_cols), _frame(ratio_cols), _frame(spread_cols)


def build_ratio_moment_matrices(
    df_close: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    *,
    min_observations: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling mean and std of each pair ratio (the moments behind the z-score).

    Needed to evaluate exits in the frozen entry frame
    Z_frozen(t) = (R_t - μ_entry) / σ_entry.

    Returns:
        ``(mean_matrix, std_matrix)`` with the same columns as
        :func:`build_matrices_for_fixed_pairs`.
    """
    mean_cols: dict[str, pd.Series] = {}
    std_cols: dict[str, pd.Series] = {}
    for stock_a, stock_b in pairs:
        if stock_a not in df_close.columns or stock_b not in df_close.columns:
            continue
        s1, s2 = df_close[stock_a].dropna(), df_close[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < min_observations:
            continue
        _ratio, _z, mean, std = ratio_zscore_components(s1.loc[common_idx], s2.loc[common_idx])
        mean_cols[f"{stock_a}/{stock_b}"], std_cols[f"{stock_a}/{stock_b}"] = mean, std

    def _frame(cols: dict[str, pd.Series]) -> pd.DataFrame:
        return pd.DataFrame(cols, index=df_close.index) if cols else pd.DataFrame(index=df_close.index)

    return _frame(mean_cols), _frame(std_cols)


class BetaSpreadMatrices(TypedDict):
    """Signal and leg matrices of the β-weighted log-spread model (columns = pair ids)."""

    z: pd.DataFrame
    spread: pd.DataFrame
    mean: pd.DataFrame
    std: pd.DataFrame
    leg_a: pd.DataFrame
    leg_b: pd.DataFrame


def build_beta_spread_matrices(
    df_close: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    betas: Mapping[str, float],
    *,
    min_observations: int = 24,
) -> BetaSpreadMatrices:
    """Rolling z-score of s_t = ln(A) - β·ln(B) with β fixed per pair (estimated on TRAIN).

    The spread (not the ratio) is the traded signal series; ``leg_a``/``leg_b``
    carry the leg prices for the exact β-weighted two-leg PnL.
    """
    cols: dict[str, dict[str, pd.Series]] = {k: {} for k in ("z", "spread", "mean", "std", "leg_a", "leg_b")}
    for stock_a, stock_b in pairs:
        pair_id = f"{stock_a}/{stock_b}"
        if stock_a not in df_close.columns or stock_b not in df_close.columns or pair_id not in betas:
            continue
        s1, s2 = df_close[stock_a].dropna(), df_close[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < min_observations:
            continue
        spread = log_spread(s1.loc[common_idx], s2.loc[common_idx], float(betas[pair_id]))
        z, mean, std = rolling_zscore_components(spread)
        for key, value in (("z", z), ("spread", spread), ("mean", mean), ("std", std),
                           ("leg_a", s1.loc[common_idx]), ("leg_b", s2.loc[common_idx])):
            cols[key][pair_id] = value

    def _frame(series: dict[str, pd.Series]) -> pd.DataFrame:
        return pd.DataFrame(series, index=df_close.index) if series else pd.DataFrame(index=df_close.index)

    return BetaSpreadMatrices(
        z=_frame(cols["z"]), spread=_frame(cols["spread"]), mean=_frame(cols["mean"]),
        std=_frame(cols["std"]), leg_a=_frame(cols["leg_a"]), leg_b=_frame(cols["leg_b"]),
    )


def beta_leg_notionals(beta: float, notional_per_leg: float) -> tuple[float, float]:
    """Leg notionals (N_A, N_B) of a β-weighted pair position.

    N_A = 2N/(1+β), N_B = β·2N/(1+β): gross exposure 2N as in the ratio model
    (β = 1 → N_A = N_B = N), and the position's log return ≈ N_A·Δs_t.

    Raises:
        ValueError: if β <= 0 (both legs would point the same way - no spread trade).
    """
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError(f"Hedge ratio must be positive and finite, got {beta}.")
    gross = 2.0 * notional_per_leg
    return gross / (1.0 + beta), beta * gross / (1.0 + beta)


def build_tradable_matrix(df_live: pd.DataFrame, pair_meta: Mapping[str, Mapping[str, Any]],
                          pairs: Sequence[str]) -> pd.DataFrame:
    """Boolean matrix (bars x pairs): True where both legs printed a real bar."""
    cols = {
        pid: tradable_pair_mask(df_live, str(pair_meta[pid]["stock_a"]), str(pair_meta[pid]["stock_b"]))
        for pid in pairs
    }
    return pd.DataFrame(cols, index=df_live.index)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def _pair_thresholds(max_allowed_spread_bps: float | Mapping[str, float], pairs: Sequence[str]) -> np.ndarray:
    if isinstance(max_allowed_spread_bps, Mapping):
        missing = [p for p in pairs if p not in max_allowed_spread_bps]
        if missing:
            raise ValueError(f"No spread-guard threshold for pairs: {missing}")
        return np.array([float(max_allowed_spread_bps[p]) for p in pairs], dtype=float)
    return np.full(len(pairs), float(max_allowed_spread_bps), dtype=float)


def simulate_trades(
    timestamps: pd.DatetimeIndex,
    z_matrix: pd.DataFrame,
    ratio_matrix: pd.DataFrame,
    spread_matrix: pd.DataFrame,
    pair_meta: Mapping[str, Mapping[str, Any]],
    valid_pairs: list[str],
    df_css: pd.DataFrame,
    df_weather_z: pd.DataFrame,
    use_weather_veto: bool,
    *,
    z_entry: float,
    z_exit: float,
    hard_stop_loss_z: float,
    max_holding_period_hours: float,
    max_concurrent_pairs: int,
    max_allowed_spread_bps: float | Mapping[str, float],
    fundamental_veto_z: float,
    capital_per_leg: float,
    commission_per_trade: float,
    t_decay: float | None = None,
    z_decay_factor: float | None = None,
    spread_smooth_hours: int | None = None,
    tradable_matrix: pd.DataFrame | None = None,
    cost_spread_matrix: pd.DataFrame | None = None,
    close_open_at_end: bool = False,
    block_entries_beyond_hard_stop: bool = False,
    block_same_bar_reentry: bool = False,
    weather_veto_delta_z: float = WEATHER_VETO_DELTA_Z,
    ratio_mean_matrix: pd.DataFrame | None = None,
    ratio_std_matrix: pd.DataFrame | None = None,
    exit_z_reference: ExitZReference = "rolling",
    hedge_betas: Mapping[str, float] | None = None,
    leg_a_matrix: pd.DataFrame | None = None,
    leg_b_matrix: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Event-driven multi-pair portfolio simulation.

    Legacy arguments reproduce the previous engine exactly. Additional
    keyword-only options (all off by default):

    Args:
        t_decay: T_decay in wall-clock hours for the dynamic decay stop.
        z_decay_factor: γ; exit once ``holding >= t_decay`` and
            ``|Z(t)| >= γ·|Z_entry|`` (``DECAY_STOP``). Both or neither.
        spread_smooth_hours: W; the spread guard compares the rolling mean of
            the last W (tradable) bars against the threshold.
        tradable_matrix: bool (bars x pairs); entries and exits are only
            evaluated where both legs printed a real bar.
        cost_spread_matrix: spread estimate charged as cost per crossing
            (default: ``spread_matrix``, i.e. the instantaneous estimate).
        close_open_at_end: close remaining positions at the last valid bar
            (``END_OF_DATA``) instead of silently dropping them.
        block_entries_beyond_hard_stop: no entry at ``|Z| >= hard_stop_loss_z``
            (live ``HARD_STOP_RISK`` behaviour).
        block_same_bar_reentry: a pair closed on bar t cannot be re-entered on
            bar t (live behaviour: one decision per pair and cycle).
        weather_veto_delta_z: weather veto threshold (legacy 1.8).
        max_allowed_spread_bps: scalar (decimal fraction) or per-pair mapping.
        ratio_mean_matrix / ratio_std_matrix: rolling moments of the ratio
            (see :func:`build_ratio_moment_matrices`). If given, every trade
            record carries ``exit_z_frozen`` for diagnostics.
        exit_z_reference: ``"rolling"`` (legacy) evaluates REVERSAL /
            HARD_STOP / DECAY_STOP on the rolling z-score; ``"frozen"`` on
            Z_frozen(t) = (R_t - μ_entry) / σ_entry, which only converges if the
            ratio itself reverts (requires both moment matrices).
        hedge_betas / leg_a_matrix / leg_b_matrix: β-weighted spread model.
            ``ratio_matrix`` then holds the signal series s_t = ln A - β ln B
            (and ``z_matrix`` its z-score); PnL is the exact two-leg PnL
            s·[N_A·(A_t/A_0 - 1) - N_B·(B_t/B_0 - 1)] with
            (N_A, N_B) = :func:`beta_leg_notionals`. Costs use the unchanged
            pair-spread formula (gross exposure is identical to the ratio model).

    Returns:
        ``(trades, stats)``.
    """
    exit_params = ExitRuleParams(
        z_exit=z_exit, hard_stop_z=hard_stop_loss_z, max_holding_hours=max_holding_period_hours,
        decay_hours=t_decay, decay_gamma=z_decay_factor,
    )
    if exit_z_reference not in ("rolling", "frozen"):
        raise ValueError(f"exit_z_reference must be 'rolling' or 'frozen', got {exit_z_reference!r}")
    frozen_exits = exit_z_reference == "frozen"
    if frozen_exits and (ratio_mean_matrix is None or ratio_std_matrix is None):
        raise ValueError("exit_z_reference='frozen' requires ratio_mean_matrix and ratio_std_matrix.")
    beta_mode = hedge_betas is not None
    if beta_mode and (leg_a_matrix is None or leg_b_matrix is None):
        raise ValueError("hedge_betas requires leg_a_matrix and leg_b_matrix.")
    pairs = list(valid_pairs)
    if beta_mode:
        missing_betas = [p for p in pairs if p not in hedge_betas]  # type: ignore[operator]
        if missing_betas:
            raise ValueError(f"No hedge ratio for pairs: {missing_betas}")
    ts_index = pd.DatetimeIndex(timestamps)
    ts_ns = ts_index.as_unit("ns").asi8  # pandas >= 2 may store us/ms resolution
    n_bars = len(ts_index)
    pair_pos = {pid: j for j, pid in enumerate(pairs)}

    z_arr = z_matrix.reindex(index=ts_index, columns=pairs).to_numpy(dtype=float)
    ratio_arr = ratio_matrix.reindex(index=ts_index, columns=pairs).to_numpy(dtype=float)
    mean_arr = (ratio_mean_matrix.reindex(index=ts_index, columns=pairs).to_numpy(dtype=float)
                if ratio_mean_matrix is not None else None)
    std_arr = (ratio_std_matrix.reindex(index=ts_index, columns=pairs).to_numpy(dtype=float)
               if ratio_std_matrix is not None else None)
    leg_a_arr = leg_a_matrix.reindex(index=ts_index, columns=pairs).to_numpy(dtype=float) if beta_mode else None  # type: ignore[union-attr]
    leg_b_arr = leg_b_matrix.reindex(index=ts_index, columns=pairs).to_numpy(dtype=float) if beta_mode else None  # type: ignore[union-attr]
    leg_notionals = ({p: beta_leg_notionals(float(hedge_betas[p]), capital_per_leg * 2) for p in pairs}  # type: ignore[index]
                     if beta_mode else {})
    guard_source = spread_matrix.reindex(columns=pairs)
    if spread_smooth_hours is not None and spread_smooth_hours > 1:
        guard_source = smooth_spread_frame(
            guard_source, int(spread_smooth_hours),
            tradable_matrix=tradable_matrix.reindex(columns=pairs) if tradable_matrix is not None else None,
        )
    guard_arr = guard_source.reindex(index=ts_index).to_numpy(dtype=float)
    cost_source = cost_spread_matrix if cost_spread_matrix is not None else spread_matrix
    cost_arr = cost_source.reindex(index=ts_index, columns=pairs).to_numpy(dtype=float)
    tradable_arr = (
        tradable_matrix.reindex(index=ts_index, columns=pairs, fill_value=False).to_numpy(dtype=bool)
        if tradable_matrix is not None else None
    )
    thresholds = _pair_thresholds(max_allowed_spread_bps, pairs)

    css_arr: np.ndarray | None = None
    if not df_css.empty and "css_zscore" in df_css.columns:
        css_series = df_css["css_zscore"]
        css_series = css_series[~css_series.index.duplicated(keep="last")]
        css_arr = css_series.reindex(ts_index).to_numpy(dtype=float)

    weather_arr: dict[str, np.ndarray] = {}
    weather_active = use_weather_veto and not df_weather_z.empty
    if weather_active:
        tickers = {str(pair_meta[p][k]) for p in pairs for k in ("stock_a", "stock_b")}
        for ticker in tickers:
            if ticker in df_weather_z.columns:
                weather_arr[ticker] = df_weather_z[ticker].reindex(ts_index).fillna(0.0).to_numpy(dtype=float)
            else:
                weather_arr[ticker] = np.zeros(n_bars)

    fallback = DEFAULT_FALLBACK_SPREAD_BPS
    notional = capital_per_leg * 2
    open_positions: dict[str, dict[str, Any]] = {}
    trade_records: list[dict[str, Any]] = []
    css_vetoed = weather_vetoed = spread_vetoed = 0
    counters = {name: {p: 0 for p in pairs} for name in (
        "candidate_counts", "entered_counts", "lost_priority_counts", "spread_veto_by_pair",
        "css_veto_by_pair", "weather_veto_by_pair", "hard_stop_risk_by_pair",
    )}

    def _close(pair_id: str, row: int, z_now: float, ratio_now: float, reason: ExitReason) -> None:
        pos = open_positions.pop(pair_id)
        j = pair_pos[pair_id]
        if beta_mode:
            n_a, n_b = leg_notionals[pair_id]
            leg_pnl = (n_a * (leg_a_arr[row, j] / pos["entry_price_a"] - 1.0)  # type: ignore[index]
                       - n_b * (leg_b_arr[row, j] / pos["entry_price_b"] - 1.0))  # type: ignore[index]
            gross_pnl = leg_pnl if pos["action"] == "BUY_PAIR" else -leg_pnl
        else:
            entry_ratio = pos["entry_ratio"]
            if pos["action"] == "BUY_PAIR":
                rel_return = (ratio_now - entry_ratio) / entry_ratio
            else:
                rel_return = (entry_ratio - ratio_now) / entry_ratio
            gross_pnl = rel_return * notional
        exit_spread = cost_arr[row, j]
        if math.isnan(exit_spread):
            exit_spread = fallback
        total_spread_cost = (pos["entry_spread"] + exit_spread) * notional
        net_pnl = gross_pnl - total_spread_cost - (commission_per_trade * 2)
        exit_z_frozen = (frozen_zscore(ratio_now, pos["entry_mu"], pos["entry_sd"])
                         if not math.isnan(pos["entry_mu"]) and not math.isnan(pos["entry_sd"]) else float("nan"))
        trade_records.append({
            "entry_time": pos["entry_time"], "exit_time": ts_index[row], "pair": pair_id,
            "action": pos["action"], "gross_pnl": round(gross_pnl, 2),
            "spread_cost": round(total_spread_cost, 2), "pnl": round(net_pnl, 2),
            "holding_hours": (ts_ns[row] - pos["entry_ns"]) / 1e9 / 3600.0,
            "entry_z": pos["entry_z"], "exit_z": z_now, "reason": reason.value,
            "entry_spread": pos["entry_spread"], "exit_spread": exit_spread,
            "exit_z_frozen": exit_z_frozen,
            "hedge_beta": float(hedge_betas[pair_id]) if beta_mode else float("nan"),  # type: ignore[index]
        })

    for i in range(n_bars):
        # --- exits ---------------------------------------------------------
        closed_this_bar: set[str] = set()
        for pair_id in list(open_positions):
            j = pair_pos[pair_id]
            if tradable_arr is not None and not tradable_arr[i, j]:
                continue
            current_z, current_ratio = z_arr[i, j], ratio_arr[i, j]
            if math.isnan(current_z) or math.isnan(current_ratio):
                continue
            pos = open_positions[pair_id]
            holding_hours = (ts_ns[i] - pos["entry_ns"]) / 1e9 / 3600.0
            eval_z = (frozen_zscore(current_ratio, pos["entry_mu"], pos["entry_sd"])
                      if frozen_exits else current_z)
            reason = evaluate_exit(pos["action"], eval_z, pos["entry_z"], holding_hours, exit_params)
            if reason is not None:
                _close(pair_id, i, current_z, current_ratio, reason)
                closed_this_bar.add(pair_id)

        if len(open_positions) >= max_concurrent_pairs:
            continue

        # --- entry candidates, ranked by |Z| --------------------------------
        candidates: list[tuple[str, float]] = []
        for j, pair_id in enumerate(pairs):
            if pair_id in open_positions or (block_same_bar_reentry and pair_id in closed_this_bar):
                continue
            if tradable_arr is not None and not tradable_arr[i, j]:
                continue
            z = z_arr[i, j]
            if math.isnan(z) or abs(z) < z_entry:
                continue
            if frozen_exits and (math.isnan(mean_arr[i, j]) or math.isnan(std_arr[i, j])):  # type: ignore[index]
                continue  # no entry-time frame available (warm-up)
            if beta_mode and (math.isnan(leg_a_arr[i, j]) or math.isnan(leg_b_arr[i, j])):  # type: ignore[index]
                continue
            if block_entries_beyond_hard_stop and abs(z) >= hard_stop_loss_z:
                counters["hard_stop_risk_by_pair"][pair_id] += 1
                continue
            counters["candidate_counts"][pair_id] += 1
            candidates.append((pair_id, z))

        for pair_id, z in rank_entry_candidates(candidates):
            if len(open_positions) >= max_concurrent_pairs:
                counters["lost_priority_counts"][pair_id] += 1
                continue
            j = pair_pos[pair_id]
            direction = entry_direction(z, z_entry)
            if direction is None:  # unreachable: |z| >= z_entry was checked above
                continue

            guard_spread = guard_arr[i, j]
            if math.isnan(guard_spread):
                guard_spread = fallback
            if guard_spread > thresholds[j]:
                spread_vetoed += 1
                counters["spread_veto_by_pair"][pair_id] += 1
                continue

            if css_arr is not None and not math.isnan(css_arr[i]):
                css_z = css_arr[i]
                if (direction == "BUY_PAIR" and css_z <= -fundamental_veto_z) or \
                        (direction == "SELL_PAIR" and css_z >= fundamental_veto_z):
                    css_vetoed += 1
                    counters["css_veto_by_pair"][pair_id] += 1
                    continue

            if weather_active:
                meta = pair_meta[pair_id]
                delta_z_w = float(weather_arr[str(meta["stock_a"])][i] - weather_arr[str(meta["stock_b"])][i])
                if (direction == "BUY_PAIR" and delta_z_w >= weather_veto_delta_z) or \
                        (direction == "SELL_PAIR" and delta_z_w <= -weather_veto_delta_z):
                    weather_vetoed += 1
                    counters["weather_veto_by_pair"][pair_id] += 1
                    continue

            entry_spread = cost_arr[i, j]
            if math.isnan(entry_spread):
                entry_spread = fallback
            open_positions[pair_id] = {
                "action": direction.value, "entry_time": ts_index[i], "entry_ns": ts_ns[i],
                "entry_ratio": ratio_arr[i, j], "entry_spread": entry_spread, "entry_z": z,
                "entry_mu": float(mean_arr[i, j]) if mean_arr is not None else float("nan"),
                "entry_sd": float(std_arr[i, j]) if std_arr is not None else float("nan"),
                "entry_price_a": float(leg_a_arr[i, j]) if leg_a_arr is not None else float("nan"),
                "entry_price_b": float(leg_b_arr[i, j]) if leg_b_arr is not None else float("nan"),
            }
            counters["entered_counts"][pair_id] += 1

    open_at_end = len(open_positions)
    end_of_data_closed = 0
    if close_open_at_end:
        for pair_id in list(open_positions):
            j = pair_pos[pair_id]
            entry_row = int(np.searchsorted(ts_ns, open_positions[pair_id]["entry_ns"]))
            for row in range(n_bars - 1, entry_row - 1, -1):
                if tradable_arr is not None and not tradable_arr[row, j]:
                    continue
                if not (math.isnan(z_arr[row, j]) or math.isnan(ratio_arr[row, j])):
                    _close(pair_id, row, z_arr[row, j], ratio_arr[row, j], ExitReason.END_OF_DATA)
                    end_of_data_closed += 1
                    break
        if open_positions:
            logger.warning("⚠️  %d position(s) could not be closed at end of data.", len(open_positions))

    df_executed = pd.DataFrame(trade_records)
    stats: dict[str, Any] = {
        "spread_vetoed": spread_vetoed, "css_vetoed": css_vetoed, "weather_vetoed": weather_vetoed,
        **counters,
        "open_at_end": open_at_end, "end_of_data_closed": end_of_data_closed,
        "exit_z_reference": exit_z_reference,
        "spread_model": "beta" if beta_mode else "ratio",
    }
    return df_executed, stats


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_backtest_report(
    model_name: str,
    df_executed: pd.DataFrame,
    stats: Mapping[str, Any],
    valid_pairs: list[str],
    *,
    spread_guard_label: str = f"> {MAX_ALLOWED_SPREAD_BPS * 10000:.0f} bps",
    capital_base: float = CAPITAL_BASE,
) -> None:
    """Print the standard backtest report (does not mutate ``df_executed``)."""
    trades = df_executed.copy()
    total_trades = len(trades)
    wins = trades[trades["pnl"] > 0] if total_trades else pd.DataFrame()
    losses = trades[trades["pnl"] < 0] if total_trades else pd.DataFrame()

    win_rate = (len(wins) / total_trades * 100) if total_trades else 0.0
    total_pnl = float(trades["pnl"].sum()) if total_trades else 0.0
    expectancy = total_pnl / total_trades if total_trades else 0.0
    gross_profit = float(wins["pnl"].sum()) if not wins.empty else 0.0
    gross_loss = abs(float(losses["pnl"].sum())) if not losses.empty else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0

    print("\n" + "=" * 80)
    print(f"📊 REALITY-SYNCHRONIZED BACKTEST: {model_name}")
    print("=" * 80)
    print(f"Vetoed by Spread Guard ({spread_guard_label}) : {stats['spread_vetoed']}")
    print(f"Vetoed by CSS                  : {stats['css_vetoed']}")
    print(f"Vetoed by Weather              : {stats['weather_vetoed']}")
    if "hard_stop_risk_by_pair" in stats:
        print(f"Blocked |Z| >= Hard Stop       : {sum(stats['hard_stop_risk_by_pair'].values())}")
    print(f"Ausgefuehrte Trades            : {total_trades}")
    print(f"Win Rate                       : {win_rate:.2f}%")
    print(f"Expectancy (Erwartungswert)    : {expectancy:+.2f} EUR")
    print(f"Profit Factor                  : {profit_factor:.2f}")
    print(f"Gesamtrendite ({capital_base:,.0f} base)  : {total_pnl / capital_base * 100:+.2f}% ({total_pnl:+,.2f} EUR)")
    if stats.get("open_at_end"):
        print(f"Offen am Datenende             : {stats['open_at_end']} (END_OF_DATA geschlossen: {stats.get('end_of_data_closed', 0)})")

    if total_trades:
        print("\nPnL by Exit Reason (gross = VOR Spread/Commission, pnl = NETTO):")
        print(trades.groupby("reason")[["gross_pnl", "pnl"]].agg(["count", "mean", "sum"]).round(2).to_string())
        print("\nPnL by Pair (gross = VOR Spread/Commission, pnl = NETTO):")
        print(trades.groupby("pair")[["gross_pnl", "pnl"]].agg(["count", "mean", "sum"]).round(2).to_string())
        print("\nAvg. |Entry Z| vs |Exit Z| by Reason (rolling; frozen = im Entry-Frame μ/σ):")
        trades["abs_entry_z"] = trades["entry_z"].abs()
        trades["abs_exit_z"] = trades["exit_z"].abs()
        z_cols = ["abs_entry_z", "abs_exit_z"]
        if "exit_z_frozen" in trades.columns and trades["exit_z_frozen"].notna().any():
            trades["abs_exit_z_frozen"] = trades["exit_z_frozen"].abs()
            z_cols.append("abs_exit_z_frozen")
        print(trades.groupby("reason")[z_cols].mean().round(2).to_string())

    print("\nCandidacy Breakdown by Pair:")
    rows = []
    for pid in valid_pairs:
        accounted = (
            stats["entered_counts"][pid] + stats["spread_veto_by_pair"][pid] + stats["css_veto_by_pair"][pid]
            + stats["weather_veto_by_pair"][pid] + stats["lost_priority_counts"][pid]
        )
        rows.append({
            "pair": pid, "candidates": stats["candidate_counts"][pid], "entered": stats["entered_counts"][pid],
            "spread_veto": stats["spread_veto_by_pair"][pid], "css_veto": stats["css_veto_by_pair"][pid],
            "weather_veto": stats["weather_veto_by_pair"][pid], "lost_priority": stats["lost_priority_counts"][pid],
            "check_sum_ok": accounted == stats["candidate_counts"][pid],
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print("=" * 80 + "\n")


def run_comparative_backtest() -> None:
    """Full-sample comparison: base model vs. base + weather veto (legacy study)."""
    logger.info("🏷️  SCRIPT VERSION: refactored-for-walkforward-v5")
    try:
        data = load_market_and_feature_data()
    except RuntimeError as exc:
        logger.error("❌ %s", exc)
        return

    df_close, df_high, df_low = data["df_close"], data["df_high"], data["df_low"]
    df_css, df_weather_z = data["df_css"], data["df_weather_z"]
    valid_tickers = [t for t in TOP_EU_TICKERS if t in df_close.columns]
    z_matrix, ratio_matrix, spread_matrix, pair_meta = build_pair_matrices(
        df_close, df_high, df_low, valid_tickers, COINT_THRESHOLD,
    )
    valid_pairs = list(z_matrix.columns)
    logger.info("📈 Master matrix: %d cointegrated pairs ready for simulation.", len(valid_pairs))
    if not valid_pairs:
        logger.error("❌ No cointegrated pairs found - simulation skipped.")
        return

    print("\n" + "=" * 80)
    print("📐 PAIR DIAGNOSTICS (empirische OU-Halbwertszeit in Bars, unabhängig vom Signal)")
    print("=" * 80)
    diag_rows = [{
        "pair": pid, "coint_p": round(pair_meta[pid]["coint_p_value"], 4),
        "half_life_bars": round(pair_meta[pid]["half_life_bars"], 1)
        if not math.isnan(pair_meta[pid]["half_life_bars"]) else "n/a",
        "avg_spread_bps": round(pair_meta[pid]["avg_spread_bps"], 2),
    } for pid in valid_pairs]
    print(pd.DataFrame(diag_rows).to_string(index=False))
    print("=" * 80 + "\n")

    for use_weather_veto in (False, True):
        suffix = " + Weather" if use_weather_veto else ""
        model_name = f"Model (Config-Sync + {MAX_HOLDING_PERIOD_HOURS}h Stop + {MAX_CONCURRENT_PAIRS}-Pair Cap + Spread Guard{suffix})"
        df_executed, stats = simulate_trades(
            z_matrix.index[168:], z_matrix, ratio_matrix, spread_matrix, pair_meta, valid_pairs,
            df_css, df_weather_z, use_weather_veto,
            z_entry=Z_ENTRY, z_exit=Z_EXIT, hard_stop_loss_z=HARD_STOP_LOSS_Z,
            max_holding_period_hours=MAX_HOLDING_PERIOD_HOURS, max_concurrent_pairs=MAX_CONCURRENT_PAIRS,
            max_allowed_spread_bps=MAX_ALLOWED_SPREAD_BPS, fundamental_veto_z=FUNDAMENTAL_VETO_Z,
            capital_per_leg=CAPITAL_PER_LEG, commission_per_trade=COMMISSION_PER_TRADE,
        )
        print_backtest_report(model_name, df_executed, stats, valid_pairs)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    run_comparative_backtest()
