"""Pair signal primitives shared by research and live execution.

One implementation of the rolling ratio z-score and of the OLS hedge-ratio
residual, so that the backtest and the hourly live job compute identical
signals from identical inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ZSCORE_MIN_PERIODS, ZSCORE_WINDOW_BARS

_STD_EPSILON: float = 1e-8


def rolling_zscore_components(
    series: pd.Series,
    window: int = ZSCORE_WINDOW_BARS,
    min_periods: int = ZSCORE_MIN_PERIODS,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Causal rolling z-score of any signal series plus its rolling moments.

    Returns:
        ``(zscore, rolling_mean, rolling_std)``; z is 0.0 during warm-up.
    """
    rolling_mean = series.rolling(window, min_periods=min_periods).mean()
    rolling_std = series.rolling(window, min_periods=min_periods).std()
    zscore = ((series - rolling_mean) / (rolling_std + _STD_EPSILON)).fillna(0.0)
    return zscore, rolling_mean, rolling_std


def log_spread(price_a: pd.Series, price_b: pd.Series, beta: float, alpha: float = 0.0) -> pd.Series:
    """β-weighted log spread s_t = ln(A_t) - β·ln(B_t) - α.

    With β estimated by OLS of ln(A) on ln(B) this is the cointegrating
    residual; the unweighted ratio A/B corresponds to the special case β = 1.
    If β ≠ 1, ln(A/B) = s_t + (β - 1)·ln(B_t) + α carries the I(1) component
    (β - 1)·ln(B_t) and therefore drifts.
    """
    return np.log(price_a.astype(float)) - beta * np.log(price_b.astype(float)) - alpha


def ratio_zscore_components(
    price_a: pd.Series,
    price_b: pd.Series,
    window: int = ZSCORE_WINDOW_BARS,
    min_periods: int = ZSCORE_MIN_PERIODS,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Ratio A/B, rolling z-score and the rolling moments it is built from.

    Returns:
        ``(ratio, zscore, rolling_mean, rolling_std)``; mean/std are NaN during warm-up.
    """
    ratio = price_a / price_b
    zscore, rolling_mean, rolling_std = rolling_zscore_components(ratio, window, min_periods)
    return ratio, zscore, rolling_mean, rolling_std


def ratio_zscore(
    price_a: pd.Series,
    price_b: pd.Series,
    window: int = ZSCORE_WINDOW_BARS,
    min_periods: int = ZSCORE_MIN_PERIODS,
) -> tuple[pd.Series, pd.Series]:
    """Price ratio A/B and its causal rolling z-score.

    Z(t) = (R_t - mean(R_{t-W+1..t})) / (std(R_{t-W+1..t}) + ε); NaNs (warm-up)
    are mapped to 0.0, which never triggers an entry.

    Returns:
        ``(ratio, zscore)`` aligned to the common index of the inputs.
    """
    ratio, zscore, _mean, _std = ratio_zscore_components(price_a, price_b, window, min_periods)
    return ratio, zscore


def frozen_zscore(ratio: float, entry_mean: float, entry_std: float) -> float:
    """Z-score measured in the entry-time frame (μ_entry, σ_entry frozen).

    Z_frozen(t) = (R_t - μ_entry) / (σ_entry + ε). Unlike the rolling z-score it
    cannot converge through drift of the rolling mean ("mean-drift trap"):
    it only returns towards 0 if the *price ratio itself* reverts. At the entry
    bar Z_frozen equals the rolling z-score by construction.
    """
    return (ratio - entry_mean) / (entry_std + _STD_EPSILON)


def ols_log_spread(price_a: pd.Series, price_b: pd.Series) -> tuple[pd.Series, float, float]:
    """Static OLS hedge regression ln(A) = α + β·ln(B) + ε.

    Returns:
        ``(residual_spread, beta, alpha)``.
    """
    log_a = np.log(price_a.astype(float))
    log_b = np.log(price_b.astype(float))
    beta, alpha = np.polyfit(log_b.to_numpy(), log_a.to_numpy(), 1)
    residual = log_a - (alpha + beta * log_b)
    return residual, float(beta), float(alpha)
