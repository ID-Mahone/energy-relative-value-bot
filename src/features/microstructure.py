"""Microstructure-aware effective spread estimation (single implementation).

* Corwin & Schultz (2012) high-low spread estimator on consecutive bars.
* Rolling smoothing of the estimate (Ardia, Guidotti & Kroencke 2024 argue that
  bar-level high-low estimators are noisy and volatility-biased on intraday
  data; averaging over a window W yields a far more stable effective-spread
  estimate):

      S̄(t) = (1/W) · Σ_{i=0}^{W-1} S(t - i)

Stale-bar hygiene
-----------------
The research data set is a *union* hourly grid (equities + TTF=F) that is
forward-filled. On a stale (forward-filled) equity bar, H and L repeat the last
real bar, so β = 2x and γ = x with x = ln(H/L)² and the CS formula collapses to
α = √x, i.e. the "spread" equals the full high-low *range* of the last real
bar. Passing a ``live_mask`` (True where the ticker actually printed a bar)
computes the estimator and the smoothing on real bars only and forward-fills
the result across stale bars.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.config import CS_SPREAD_FLOOR

_CS_DENOMINATOR: float = 3.0 - 2.0 * math.sqrt(2.0)


def corwin_schultz_spread_series(
    high: pd.Series,
    low: pd.Series,
    *,
    floor: float = CS_SPREAD_FLOOR,
    live_mask: pd.Series | None = None,
) -> pd.Series:
    """Bar-level Corwin-Schultz (2012) effective spread as a decimal fraction.

    Args:
        high: Bar highs.
        low: Bar lows (same index as ``high``).
        floor: Lower clip for the estimate; also used for leading NaNs.
            Negative CS estimates (α < 0) are therefore mapped to ``floor``.
        live_mask: Optional boolean series (same index) marking bars on which
            the instrument actually traded. If given, the estimator runs on the
            live sub-series only and is forward-filled across stale bars.

    Returns:
        Spread estimate aligned to ``high.index``.
    """
    if live_mask is not None:
        mask = live_mask.reindex(high.index, fill_value=False).astype(bool)
        live_spread = corwin_schultz_spread_series(high[mask], low[mask], floor=floor)
        return live_spread.reindex(high.index).ffill().fillna(floor)

    high_c = high.astype(float).clip(lower=1e-8)
    low_c = low.astype(float).clip(lower=1e-8)

    log_hl_sq = np.log(high_c / low_c) ** 2
    beta = log_hl_sq + log_hl_sq.shift(1)

    high_2 = high_c.rolling(2).max()
    low_2 = low_c.rolling(2).min()
    gamma = np.log(high_2 / low_2) ** 2

    alpha = (
        (np.sqrt(np.clip(2.0 * beta, 0.0, None)) - np.sqrt(beta)) / _CS_DENOMINATOR
        - np.sqrt(np.clip(gamma / _CS_DENOMINATOR, 0.0, None))
    )
    spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return spread.clip(lower=floor).fillna(floor)


def smooth_spread_series(
    spread: pd.Series,
    window: int,
    *,
    live_mask: pd.Series | None = None,
) -> pd.Series:
    """Causal rolling mean of a spread series over ``window`` (tradable) bars.

    Args:
        spread: Bar-level spread estimate.
        window: W >= 1. ``1`` returns the input unchanged.
        live_mask: Optional tradability mask. If given, the mean is taken over
            the last W *tradable* bars and forward-filled across stale bars, so
            that W is measured in trading hours rather than grid bars.

    Returns:
        Smoothed spread aligned to ``spread.index`` (``min_periods=1``).
    """
    if window < 1:
        raise ValueError(f"Smoothing window must be >= 1, got {window}.")
    if window == 1:
        return spread
    if live_mask is not None:
        mask = live_mask.reindex(spread.index, fill_value=False).astype(bool)
        smoothed_live = spread[mask].rolling(window, min_periods=1).mean()
        return smoothed_live.reindex(spread.index).ffill().fillna(spread)
    return spread.rolling(window, min_periods=1).mean()


def smooth_spread_frame(
    spread_matrix: pd.DataFrame,
    window: int,
    *,
    tradable_matrix: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Column-wise :func:`smooth_spread_series` for a pair spread matrix."""
    if window == 1:
        return spread_matrix
    smoothed: dict[str, pd.Series] = {}
    for column in spread_matrix.columns:
        mask = tradable_matrix[column] if tradable_matrix is not None and column in tradable_matrix else None
        smoothed[column] = smooth_spread_series(spread_matrix[column], window, live_mask=mask)
    return pd.DataFrame(smoothed, index=spread_matrix.index)


def pair_spread_series(
    high_a: pd.Series,
    low_a: pd.Series,
    high_b: pd.Series,
    low_b: pd.Series,
    *,
    live_a: pd.Series | None = None,
    live_b: pd.Series | None = None,
    floor: float = CS_SPREAD_FLOOR,
) -> pd.Series:
    """Average Corwin-Schultz spread of the two legs of a pair."""
    cs_a = corwin_schultz_spread_series(high_a, low_a, floor=floor, live_mask=live_a)
    cs_b = corwin_schultz_spread_series(high_b, low_b, floor=floor, live_mask=live_b)
    return (cs_a + cs_b) / 2.0


def latest_smoothed_pair_spread(
    high_a: pd.Series,
    low_a: pd.Series,
    high_b: pd.Series,
    low_b: pd.Series,
    *,
    window: int,
    live_a: pd.Series | None = None,
    live_b: pd.Series | None = None,
    floor: float = CS_SPREAD_FLOOR,
) -> float:
    """Most recent smoothed pair spread (live-engine helper).

    Returns ``floor`` if fewer than two bars are available.
    """
    if len(high_a) < 2 or len(high_b) < 2:
        return float(floor)
    pair_spread = pair_spread_series(
        high_a, low_a, high_b, low_b, live_a=live_a, live_b=live_b, floor=floor,
    )
    tradable = None
    if live_a is not None and live_b is not None:
        tradable = (live_a.reindex(pair_spread.index, fill_value=False).astype(bool)
                    & live_b.reindex(pair_spread.index, fill_value=False).astype(bool))
    smoothed = smooth_spread_series(pair_spread, window, live_mask=tradable)
    value = float(smoothed.iloc[-1])
    return value if math.isfinite(value) else float(floor)
