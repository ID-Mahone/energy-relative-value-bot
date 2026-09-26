"""Ornstein-Uhlenbeck / AR(1) model of a (β-weighted log) spread with frozen parameters.

The spread s_t = ln A_t - β·ln B_t is modelled in discrete time as

    s_t = a + φ·s_{t-1} + ε_t,   ε ~ (0, σ_ε²)

which is the exact discretisation of an OU process sampled at unit steps:

    μ      = a / (1 - φ)                 long-run mean
    σ_eq   = σ_ε / √(1 - φ²)             stationary standard deviation
    t½     = -ln 2 / ln φ                half-life in steps (0 < φ < 1)

The native OU z-score z_t = (s_t - μ) / σ_eq uses parameters fitted once on
the training window. Unlike a rolling z-score it has no window that follows the
price (no mean-drift) and no window-length bias in σ (a rolling std over 5·t½
recovers only ≈ 70 % of σ_eq).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

MIN_OU_OBSERVATIONS: Final[int] = 30


@dataclass(frozen=True, slots=True)
class OUParams:
    """AR(1)/OU parameters of a spread (units: spread units per step)."""

    phi: float
    intercept: float
    mu: float
    sigma_eps: float
    sigma_eq: float
    half_life: float
    n_obs: int

    @property
    def is_mean_reverting(self) -> bool:
        """True for 0 < φ < 1 (finite, positive half-life)."""
        return 0.0 < self.phi < 1.0

    def expected_holding_steps(self, z_entry: float, z_exit: float) -> float:
        """Expected steps for |z| to decay from ``z_entry`` to ``z_exit`` (E|z(t)| = |z_0|·2^(-t/t½))."""
        if not self.is_mean_reverting or z_entry <= 0 or z_exit <= 0:
            return float("nan")
        return self.half_life * math.log2(z_entry / z_exit)


def fit_ou_ar1(series: pd.Series, min_observations: int = MIN_OU_OBSERVATIONS) -> OUParams:
    """OLS fit of s_t = a + φ·s_{t-1} + ε on consecutive observations of ``series``.

    Raises:
        ValueError: if fewer than ``min_observations`` pairs remain or the series is constant.
    """
    values = pd.Series(series).dropna().to_numpy(dtype=float)
    if len(values) - 1 < min_observations:
        raise ValueError(f"OU-Fit braucht ≥ {min_observations} Beobachtungen, erhalten {len(values) - 1}.")
    lagged, current = values[:-1], values[1:]
    if float(np.std(lagged)) < 1e-12:
        raise ValueError("OU-Fit: Serie ist konstant.")
    design = np.column_stack([np.ones_like(lagged), lagged])
    (intercept, phi), *_ = np.linalg.lstsq(design, current, rcond=None)
    residuals = current - design @ np.array([intercept, phi])
    sigma_eps = float(np.sqrt(residuals @ residuals / max(len(current) - 2, 1)))
    if 0.0 < phi < 1.0:
        mu = float(intercept / (1.0 - phi))
        sigma_eq = sigma_eps / math.sqrt(1.0 - phi * phi)
        half_life = -math.log(2.0) / math.log(phi)
    else:
        mu = float(np.mean(values))
        sigma_eq = float("nan")
        half_life = float("nan")
    return OUParams(phi=float(phi), intercept=float(intercept), mu=mu, sigma_eps=sigma_eps,
                    sigma_eq=float(sigma_eq), half_life=float(half_life), n_obs=len(current))


def ou_zscore(series: pd.Series, params: OUParams) -> pd.Series:
    """Native OU z-score (s_t - μ) / σ_eq with frozen parameters.

    Raises:
        ValueError: if the parameters are not mean-reverting.
    """
    if not params.is_mean_reverting or not params.sigma_eq > 0:
        raise ValueError("OU-z-Score nur für mean-revertierende Parameter (0 < φ < 1).")
    return (series - params.mu) / params.sigma_eq


def count_round_trips(z: np.ndarray, z_entry: float, z_exit: float, z_stop: float) -> int:
    """Number of completed entry → exit cycles of a z path (no time cap, no costs).

    Entry when z_entry ≤ |z| < z_stop; exit when z has reverted to within z_exit
    on the entry side or reached the stop. Used as an in-sample trade-frequency
    estimate for the trial gate.
    """
    trades, side = 0, 0
    for value in z:
        if not math.isfinite(value):
            continue
        if side == 0:
            if z_entry <= abs(value) < z_stop:
                side = 1 if value > 0 else -1
        elif side * value <= z_exit or side * value >= z_stop:
            trades += 1
            side = 0
    return trades
