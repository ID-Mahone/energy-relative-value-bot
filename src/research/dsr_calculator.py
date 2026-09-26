"""Deflated Sharpe Ratio (Bailey & López de Prado 2014) and trial registry.

Definitions (all Sharpe ratios *per observation period*, e.g. per trading day):

    SR^      estimated Sharpe ratio of the evaluated strategy
    T        number of return observations
    γ3, γ4   skewness and (non-excess, Pearson) kurtosis of the returns
    N        number of independent trials evaluated on the same data
    V[SR_n]  cross-sectional variance of the trials' Sharpe ratios

    SR0 = √V[SR_n] · ((1 - γ_E) · Φ⁻¹(1 - 1/N) + γ_E · Φ⁻¹(1 - 1/(N·e)))
    σ(SR^) = √((1 - γ3·SR^ + (γ4 - 1)/4 · SR^²) / (T - 1))
    z_DSR = (SR^ - SR0) / σ(SR^),     DSR = Φ(z_DSR)

γ_E is the Euler-Mascheroni constant. If fewer than ``MIN_TRIALS_FOR_EMPIRICAL_VARIANCE``
logged trials carry a Sharpe ratio, V[SR_n] falls back to the null-hypothesis
estimation variance 1/(T - 1) (all trials have zero true Sharpe; the dispersion
of their estimates is pure estimation noise).

Bugfix note: the previous implementation fed an *annualised* SR into the
per-period variance formula and used √(2·ln N) directly as the SR hurdle
(missing the √V[SR_n] scale). For the 433h trial this reported -13.71σ where
the dimensionally consistent value is ≈ -1.7σ. Historic log entries are left
untouched; only the arithmetic is corrected.

Trial registry: every OOS evaluation must be appended via :func:`register_trial`.
The registry is fail-closed: a corrupt log raises instead of being overwritten.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import scipy.stats as st

from src.config import DSR_TRIAL_LOG_PATH, TRADING_DAYS_PER_YEAR

logger = logging.getLogger(__name__)

EULER_GAMMA: Final[float] = 0.5772156649015329
MIN_TRIALS_FOR_EMPIRICAL_VARIANCE: Final[int] = 5
TRIAL_LOG_PATH: Final[Path] = DSR_TRIAL_LOG_PATH


class TrialLogError(RuntimeError):
    """Raised when the persistent trial log cannot be read or written safely."""


# ---------------------------------------------------------------------------
# Deflated Sharpe Ratio
# ---------------------------------------------------------------------------
def expected_max_sharpe(num_trials: int, trial_sr_variance: float) -> float:
    """Expected maximum of N Sharpe estimates under H0 (per-period units)."""
    if num_trials < 1:
        raise ValueError(f"num_trials must be >= 1, got {num_trials}.")
    if num_trials == 1:
        return 0.0
    if trial_sr_variance < 0:
        raise ValueError(f"trial_sr_variance must be >= 0, got {trial_sr_variance}.")
    quantile_1 = st.norm.ppf(1.0 - 1.0 / num_trials)
    quantile_2 = st.norm.ppf(1.0 - 1.0 / (num_trials * math.e))
    return float(math.sqrt(trial_sr_variance) * ((1.0 - EULER_GAMMA) * quantile_1 + EULER_GAMMA * quantile_2))


def sharpe_estimation_std(sr_per_period: float, num_observations: int, skewness: float, kurtosis: float) -> float:
    """Standard error of a per-period Sharpe estimate (Mertens 2002 / Lo 2002).

    Falls back to the normal-returns approximation if skew/kurtosis make the
    variance term non-positive (numerically impossible moments).
    """
    if num_observations < 2:
        raise ValueError(f"num_observations must be >= 2, got {num_observations}.")
    term = 1.0 - skewness * sr_per_period + (kurtosis - 1.0) / 4.0 * sr_per_period ** 2
    if term <= 0:
        logger.warning(
            "Non-positive SR variance term (skew=%.3f, kurt=%.3f, SR=%.4f) - using normal approximation.",
            skewness, kurtosis, sr_per_period,
        )
        term = 1.0 + 0.5 * sr_per_period ** 2
    return math.sqrt(term / (num_observations - 1))


def calculate_dsr(
    oos_sharpe: float,
    num_trials: int,
    num_observations: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    *,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    trial_sr_variance: float | None = None,
) -> tuple[float, float, float]:
    """Deflated Sharpe Ratio of an *annualised* OOS Sharpe ratio.

    Signature-compatible with the former implementation.

    Args:
        oos_sharpe: Annualised Sharpe ratio (mean/std · √periods_per_year).
        num_trials: N, number of trials registered for this data set.
        num_observations: T, number of return observations used for the SR.
        skewness: γ3 of the returns.
        kurtosis: Pearson (non-excess) kurtosis γ4 of the returns.
        periods_per_year: Annualisation factor used for ``oos_sharpe``.
        trial_sr_variance: V[SR_n] in per-period units; ``None`` → 1/(T-1).

    Returns:
        ``(expected_max_sr_annualised, dsr_z_score, dsr_probability)``.
    """
    if periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be > 0, got {periods_per_year}.")
    sr = oos_sharpe / math.sqrt(periods_per_year)
    variance = trial_sr_variance if trial_sr_variance is not None else 1.0 / (num_observations - 1)
    sr0 = expected_max_sharpe(num_trials, variance)
    sigma = sharpe_estimation_std(sr, num_observations, skewness, kurtosis)
    z_value = (sr - sr0) / sigma
    return sr0 * math.sqrt(periods_per_year), float(z_value), float(st.norm.cdf(z_value))


def legacy_dsr_zscore(oos_sharpe: float, num_trials: int, num_observations: int,
                      skewness: float = 0.0, kurtosis: float = 3.0) -> float:
    """Former (dimensionally inconsistent) z-score, for reconciliation only.

    Do not use for decisions; kept so that new reports can be compared with
    the σ-values stored in older notes.
    """
    expected = 0.0
    if num_trials > 1:
        max_z = math.sqrt(2.0 * math.log(num_trials))
        expected = max_z + EULER_GAMMA / max_z
    variance = (1.0 - skewness * oos_sharpe + (kurtosis - 1.0) / 4.0 * oos_sharpe ** 2) / (num_observations - 1)
    return (oos_sharpe - expected) / math.sqrt(variance) if variance > 0 else 0.0


# ---------------------------------------------------------------------------
# Persistent trial registry
# ---------------------------------------------------------------------------
def load_trial_log(log_path: Path = TRIAL_LOG_PATH) -> list[dict[str, Any]]:
    """Read the trial log. Missing file → empty list; corrupt file → error.

    Raises:
        TrialLogError: if the file exists but is not a JSON list.
    """
    if not log_path.exists():
        return []
    try:
        payload = json.loads(log_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrialLogError(f"Trial log {log_path} is unreadable ({exc}); refusing to continue.") from exc
    if not isinstance(payload, list):
        raise TrialLogError(f"Trial log {log_path} must contain a JSON list, found {type(payload).__name__}.")
    return payload


def _atomic_write_json(path: Path, payload: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except OSError as exc:
        try:
            os.unlink(tmp_name)
        except OSError:
            logger.warning("Could not remove temporary trial-log file %s", tmp_name)
        raise TrialLogError(f"Could not write trial log {path}: {exc}") from exc


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def register_trial(
    description: str,
    *,
    metrics: Mapping[str, Any] | None = None,
    log_path: Path = TRIAL_LOG_PATH,
) -> int:
    """Append one trial to the persistent log and return the new trial count N.

    Existing entries are never modified. ``metrics`` (optional) is stored
    alongside the description so that V[SR_n] can later be estimated
    empirically (key ``sharpe_per_period``).

    Raises:
        TrialLogError: if the existing log is corrupt or cannot be written.
    """
    log = load_trial_log(log_path)
    entry: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "description": description,
    }
    if metrics:
        entry["metrics"] = _json_safe(metrics)
    log.append(entry)
    _atomic_write_json(log_path, log)
    logger.info("🧾 Trial #%d registered in %s: %s", len(log), log_path, description)
    return len(log)


def trial_sr_variance_from_log(
    log: list[dict[str, Any]],
    min_trials: int = MIN_TRIALS_FOR_EMPIRICAL_VARIANCE,
) -> float | None:
    """Empirical V[SR_n] (per period) from logged trials, if enough are available."""
    values: list[float] = []
    for entry in log:
        metrics = entry.get("metrics")
        if isinstance(metrics, dict):
            value = metrics.get("sharpe_per_period")
            if isinstance(value, (int, float)) and math.isfinite(value):
                values.append(float(value))
    if len(values) < min_trials:
        return None
    return float(np.var(values, ddof=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    # Reconciliation of the registered 433h trial (Sharpe -0.70, 355 obs, N=2).
    exp_sr, z_dsr, prob = calculate_dsr(-0.70, 2, 355, skewness=-9.57, kurtosis=132.82)
    print("=" * 80)
    print("🔬 DSR RECONCILIATION - 433h Holding-Cap Trial")
    print("=" * 80)
    print(f"Legacy-Formel (fehlerhaft):   {legacy_dsr_zscore(-0.70, 2, 355, -9.57, 132.82):+.2f}σ")
    print(f"Korrigiert (B&LdP 2014):      {z_dsr:+.2f}σ  (DSR = {prob:.1%}, SR0 ann. = {exp_sr:.2f})")
    print("=" * 80)
