"""Ornstein-Uhlenbeck half-life estimation (single implementation).

The discrete-time OU / AR(1) regression

    Δx_t = a + λ · x_{t-1} + ε_t

yields the mean-reversion speed κ = -λ and the half-life t½ = -ln(2) / λ
(Chan 2013; Avellaneda & Lee 2010). The half-life is expressed in *bars* of
the input series; callers are responsible for converting bars into wall-clock
hours if the bar grid is not continuous.

This module replaces three divergent copies that previously lived in
``features/half_life.py`` (which regressed Δx_t on x_{t-2} because of an
off-by-one alignment bug), ``research/universe_scanner.py`` and
``research/compare_subsystems.py``.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_MIN_OBSERVATIONS: int = 50
# |λ| below this is numerical noise (e.g. a pure linear trend yields λ ≈ ±1e-17),
# not mean reversion; without the tolerance t½ would explode to ~1e17 bars.
MIN_REVERSION_SPEED: float = 1e-9


def estimate_ou_half_life(series: pd.Series, min_observations: int = DEFAULT_MIN_OBSERVATIONS) -> float:
    """Estimate the OU half-life of a (spread) series in bars.

    Args:
        series: Spread / residual series. NaNs are dropped.
        min_observations: Minimum number of aligned (x_{t-1}, Δx_t) pairs.

    Returns:
        Half-life in bars, or ``nan`` if the series is too short, degenerate
        or not mean-reverting (λ > -MIN_REVERSION_SPEED).
    """
    clean = series.dropna()
    lagged = clean.shift(1)
    delta = clean.diff()
    aligned = pd.concat([lagged, delta], axis=1, keys=["lag", "delta"]).dropna()

    if len(aligned) < min_observations:
        return float("nan")
    lag_values = aligned["lag"].to_numpy(dtype=float)
    if float(np.std(lag_values)) < 1e-8:
        return float("nan")

    try:
        lam, _intercept = np.polyfit(lag_values, aligned["delta"].to_numpy(dtype=float), 1)
    except (np.linalg.LinAlgError, ValueError) as exc:
        logger.warning("OU half-life regression failed: %s", exc)
        return float("nan")

    if not math.isfinite(lam) or lam > -MIN_REVERSION_SPEED:
        return float("nan")
    return float(-math.log(2.0) / lam)

