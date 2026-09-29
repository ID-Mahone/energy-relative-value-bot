"""Modul A - LightGBM regime engine on the multi-factor feature store: T+1 excess returns of EUR utilities.

Exploratory dev measurement, **not a DSR trial**. Question: do the fundamental features of the feature store
(``src/features/feature_store.py``: power, spark/dark spreads, cross-zone, weather, grid stress, commodities) carry
**non-linear** information about the next-day return of a utility over the STOXX 600 Utilities ETF - beyond the
equity-only controls, beyond a linear model, out of sample, after costs?

Governance
----------
* The specification ``SPEC`` (hashed into every report, pinned in ``tests/test_ml_alpha_engine.py``) is frozen and
  committed before any model is fitted on the real target. Before the freeze only synthetic targets on the real
  features were used (``--plumbing``, ``--power-check``). Hyperparameters are fixed a priori - **no tuning**, no early
  stopping (a validation set for early stopping is a second, unregistered look at the test data).
* 2018-2026 lies inside the consumed holdout of the EUR sleeve (§4d): this is dev work. Sharpe / PSR / DSR of the
  strategy view are informational (N = ``dsr_reference_trials``); ``data/dsr_trial_log.json`` is never written. A
  PASS would only qualify a pre-registered forward paper trial - never a live signal or veto.

Sample, target, splits
----------------------
* Panel rows (T, ticker) of the feature store with a live close on T and T + 1: 25 names, signal days 2018-01-02 →
  2026-09-24. Target ``y_sector`` = simple return close T → close T + 1 of the stock minus that of ``EXH9.DE``
  (tradeable, total return); label = 1{y > 0}. Secondary target ``y_market`` (vs. ``EXSA.DE``, reported only).
* Chronological 60/40: DEV = first 60 % of signal days, HOLD = the rest after an embargo of ``embargo_days`` grid
  days (López de Prado 2018, ch. 7). DEV: purged k-fold (train on both sides; rows whose label interval overlaps the
  test block are purged, ``embargo_days`` after the block are dropped) **and** a purged group time-series split
  (train strictly before the test block, gap = label horizon + embargo) - both for diagnostics and SHAP. HOLD: expanding
  walk-forward in ``hold_blocks`` blocks, each model trained on every earlier row with exit day before the block
  start and a gap of ``wf_gap_days``. **The verdict is computed on HOLD only.** No random cross-validation anywhere.

Models (fixed parameters, ``lgbm_params``)
------------------------------------------
LightGBM regressor (L2 on the target winsorised at the training fold's 1 %/99 % quantiles), LightGBM classifier
(binary), ridge baseline (median-imputed, winsorised, standardised on the training fold; exposure one-hot) - each on
three feature sets: FUND (fundamentals), CTRL (equity controls), ALL.

Inference
---------
* Daily cross-sectional Spearman IC between prediction and realised ``y_sector`` (≥ ``min_names_ic`` names); mean IC
  with SE = max(Newey-West 5 lags, iid) and Student-t p (as §4k). Pooled AUC and log-loss skill of the classifiers.
* Rotation null (``n_permutations``): the whole target matrix date × ticker is circularly shifted by a random offset
  (≥ ``min_rotation_days``), keeping its cross-sectional and serial structure and the features, but breaking their
  alignment; DEV + HOLD are refitted exactly as in the real run → permutation p of the HOLD mean IC / AUC.
* SHAP (DEV, purged k-fold, ALL): TreeSHAP of every OOS row (LightGBM ``pred_contrib``), mean |SHAP| per feature,
  rank stability over folds, **null importance** from ``n_shap_null`` rotated targets (a feature is informative only
  if its family-wise max-statistic permutation p < 5 % - normalised by its own null mean, so split-rich continuous
  features get no free pass), SHAP interaction values (``shap``) on ``interaction_rows`` rows per fold against the
  same null (family-wise over all pairs), SHAP dependence of the top features.
* Regimes: ``regimes`` (thresholds = DEV quantiles, fixed before HOLD) + the SHAP-discovered regime (top fundamental
  interaction pair on DEV, see below). Per regime × exposure group: direction =
  sign of the DEV mean, HOLD signed mean of the hedged trade (stock vs. sector ETF, one day), BH over the family.
  The SHAP regime is the top fundamental interaction pair on DEV, quadrant (DEV terciles) with the largest joint
  SHAP activity - discovered on DEV, tested once on HOLD.

Pre-registered verdicts (HOLD)
------------------------------
* V1 fundamental information: FUND regressor mean IC > 0, t ≥ 1.96, permutation p < 0.05, both HOLD halves > 0.
* V2 incremental information: ALL − CTRL daily IC difference > 0 with t ≥ 1.96.
* V3 non-linearity: LightGBM ALL − ridge ALL daily IC difference > 0 with t ≥ 1.96.
* V4 tradeability: strategy view (ALL regressor, long top-k / short bottom-k, daily, costs) net mean > 0 and
  DSR ≥ 95 % at N = ``dsr_reference_trials``.
* V5 classifier: FUND classifier AUC > 0.5 with permutation p < 0.05.
* V6 regimes: a regime × group test with p_BH < 5 %, signed gross t ≥ 1.96, net > 0, both HOLD halves > 0.
* Modul A PASS ⇔ V1 ∧ V2 ∧ V4 (qualifies a forward paper trial only).

Usage::

    python3 -m src.analysis.ml_alpha_engine --plumbing 3       # synthetic noise target on the real features
    python3 -m src.analysis.ml_alpha_engine --power-check 5    # injected non-linear effect, rule check
    python3 -m src.analysis.ml_alpha_engine                    # THE real run → JSON + Markdown
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.analysis.cost_model import DEFAULT_TAX_MODEL, TransactionTaxModel
from src.analysis.renewable_imbalance_engine import mean_test
from src.config import DATA_DIR, PROJECT_ROOT
from src.features.feature_store import (
    CATEGORICAL_FEATURES,
    CONFIG as FEATURE_CONFIG,
    EXPOSURE_CODES,
    FEATURE_DIR,
    FEATURE_SETS,
    FEATURES,
    SET_ALL,
    SET_CTRL,
    SET_FUND,
    load_feature_panel,
)
from src.features.feature_store import read_manifest as read_feature_manifest
from src.monitoring.code_version import read_git_commit
from src.research.dsr_calculator import calculate_dsr

logger = logging.getLogger(__name__)

SUMMARY_PATH: Final[Path] = DATA_DIR / "fundamental" / "ml_summary.json"
PREFLIGHT_PATH: Final[Path] = DATA_DIR / "fundamental" / "ml_preflight.json"
REPORT_PATH: Final[Path] = PROJECT_ROOT / "docs" / "ML_FEATURE_STORE_RESULTS.md"
MANUAL_BEGIN: Final[str] = "<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->"
MANUAL_END: Final[str] = "<!-- MANUAL-END -->"

MODEL_REG: Final[str] = "lgbm_reg"
MODEL_CLF: Final[str] = "lgbm_clf"
MODEL_RIDGE: Final[str] = "ridge"
MODELS: Final[tuple[str, ...]] = (MODEL_REG, MODEL_CLF, MODEL_RIDGE)
SETS: Final[tuple[str, ...]] = (SET_FUND, SET_CTRL, SET_ALL)
GROUP_OF_EXPOSURE: Final[dict[str, str]] = {
    "integrated": "integrated", "renewables": "renewables", "grid_retail": "networks", "power_grid": "networks",
    "gas_grid": "networks"}
GROUPS: Final[tuple[str, ...]] = ("integrated", "renewables", "networks")


class MLStudyError(ValueError):
    """The study inputs or a split violate the protocol."""


# ---------------------------------------------------------------------------------------------------------------------
# Specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MLSpec:
    """Pre-registered specification (frozen 2026-09-29 before any fit on the real target).

    Attributes:
        version / feature_config_sha256: Label and the hash of the feature-store configuration it was frozen on.
        target / secondary_target / label_horizon_days: Target columns of the panel and the label horizon (grid days).
        dev_share / embargo_days: Chronological DEV share of signal days and the embargo between DEV and HOLD.
        dev_folds / hold_blocks / wf_gap_days: DEV folds (both CV schemes), HOLD walk-forward blocks, WF gap.
        lgbm_params: Fixed LightGBM parameters (both models; ``objective`` set per model).
        winsor_q: Quantiles of the regressor's training target / ridge features.
        ridge_alpha: Ridge penalty on standardised features.
        min_names_ic: Minimum names per day for a daily IC.
        n_permutations / min_rotation_days / n_shap_null: Rotation nulls (HOLD metrics / DEV SHAP).
        interaction_rows: Rows per DEV fold for SHAP interaction values.
        null_quantile: Quantile of the null importance that is reported (the decision uses the family-wise p).
        top_k / spread_bps / commission_bps / etf_leg_bps: Strategy view and regime-trade costs.
        regimes: (name, definition) - clauses ``feature op q`` with q a DEV quantile (P33 = 0.33) or ``abs`` value.
        regime_min_rows / regime_min_dates: Minimum DEV rows for a direction and HOLD rows / dates for a test.
        t_critical / perm_alpha / fdr_q / dsr_threshold: Verdict thresholds.
        dsr_reference_trials: N of the informational DSR (5 registered + 6 model × set strategy variants).
        hac_lags / trading_days_per_year / seed: Inference and reproducibility.
    """

    version: str = "ml-v1-2026-09-29"
    feature_config_sha256: str = FEATURE_CONFIG.sha256()
    target: str = "y_sector"
    secondary_target: str = "y_market"
    label_horizon_days: int = 1
    dev_share: float = 0.60
    embargo_days: int = 20
    dev_folds: int = 5
    hold_blocks: int = 4
    wf_gap_days: int = 21
    lgbm_params: tuple[tuple[str, Any], ...] = (
        ("n_estimators", 400), ("learning_rate", 0.02), ("num_leaves", 15), ("max_depth", 4),
        ("min_child_samples", 300), ("subsample", 0.7), ("subsample_freq", 1), ("colsample_bytree", 0.7),
        ("reg_lambda", 10.0), ("n_jobs", 2), ("deterministic", True), ("force_row_wise", True), ("verbose", -1))
    winsor_q: tuple[float, float] = (0.01, 0.99)
    ridge_alpha: float = 10.0
    min_names_ic: int = 8
    n_permutations: int = 200
    min_rotation_days: int = 60
    n_shap_null: int = 50
    interaction_rows: int = 500
    null_quantile: float = 0.95
    top_k: int = 3
    spread_bps: float = 35.0
    commission_bps: float = 10.0
    etf_leg_bps: float = 15.0
    regimes: tuple[tuple[str, str], ...] = (
        ("R1_high_vol_cold", "css_gk_rel20 >= q0.67 & temp_anom_5d <= q0.33"),
        ("R2_high_vol_warm", "css_gk_rel20 >= q0.67 & temp_anom_5d >= q0.67"),
        ("R3_spark_compression", "css_zdow <= abs-1.5"),
        ("R4_grid_stress", "grid_stress_x >= q0.90"),
        ("R5_gas_rally", "ttf_ret5 >= q0.90"),
        ("R6_gas_crash", "ttf_ret5 <= q0.10"),
        ("R7_zone_dislocation_up", "xz_diff_z60 >= abs2.0"),
        ("R8_zone_dislocation_down", "xz_diff_z60 <= abs-2.0"),
    )
    regime_min_rows: int = 30
    regime_min_dates: int = 20
    t_critical: float = 1.96
    perm_alpha: float = 0.05
    fdr_q: float = 0.05
    dsr_threshold: float = 0.95
    dsr_reference_trials: int = 11
    hac_lags: int = 5
    trading_days_per_year: int = 252
    seed: int = 20260929

    def __post_init__(self) -> None:
        if not 0.3 <= self.dev_share <= 0.8 or self.embargo_days < self.label_horizon_days:
            raise ValueError("DEV-Anteil/Embargo ungültig.")
        if self.wf_gap_days < self.label_horizon_days + self.embargo_days:
            raise ValueError("WF-Lücke < Label-Horizont + Embargo.")
        if self.dev_folds < 3 or self.hold_blocks < 2 or self.top_k < 1:
            raise ValueError("Folds/Blöcke/top_k ungültig.")
        names = {f.name for f in FEATURES}
        for name, definition in self.regimes:
            for feature, _op, _thr in parse_regime(definition):
                if feature not in names:
                    raise ValueError(f"Regime {name}: unbekanntes Feature {feature!r}.")
        keys = dict(self.lgbm_params)
        if "objective" in keys or "random_state" in keys or "early_stopping_rounds" in keys:
            raise ValueError("objective/random_state/early_stopping sind nicht Teil der festen Parameter.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def round_trip_bps(self) -> float:
        return self.spread_bps + self.commission_bps


def parse_regime(definition: str) -> list[tuple[str, str, tuple[str, float]]]:
    """``"a >= q0.67 & b <= abs-1.5"`` → [(feature, op, ("q"|"abs", value)), …]."""
    clauses = []
    for clause in definition.split("&"):
        parts = clause.split()
        if len(parts) != 3 or parts[1] not in (">=", "<="):
            raise ValueError(f"Regime-Klausel {clause!r} ungültig.")
        feature, op, thr = parts
        if thr.startswith("q"):
            kind, value = "q", float(thr[1:])
            if not 0 < value < 1:
                raise ValueError(f"Quantil {thr} ungültig.")
        elif thr.startswith("abs"):
            kind, value = "abs", float(thr[3:])
        else:
            raise ValueError(f"Schwelle {thr!r} ungültig.")
        clauses.append((feature, op, (kind, value)))
    return clauses


SPEC: Final[MLSpec] = MLSpec()


# ---------------------------------------------------------------------------------------------------------------------
# Splits (purged, embargoed - never random)
# ---------------------------------------------------------------------------------------------------------------------
def dev_hold_days(days: pd.DatetimeIndex, spec: MLSpec = SPEC) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Chronological DEV / HOLD signal days with ``embargo_days`` dropped between them."""
    days = pd.DatetimeIndex(sorted(pd.DatetimeIndex(days).unique()))
    n_dev = int(math.floor(len(days) * spec.dev_share))
    dev = days[:n_dev]
    hold = days[n_dev + spec.embargo_days:]
    if len(dev) < 250 or len(hold) < 250:
        raise MLStudyError("DEV oder HOLD zu kurz.")
    return dev, hold


@dataclass(frozen=True, slots=True)
class Fold:
    """Row positions of one split."""

    name: str
    train: np.ndarray
    test: np.ndarray


class PurgedKFold:
    """López de Prado (2018, §7.4) purged k-fold on grouped (date) observations.

    The unique signal days are cut into ``n_splits`` contiguous test blocks. Training rows are all rows whose label
    interval [date, exit_day] does not overlap the test block's [first date, last exit day] (purging) and whose date
    is not within ``embargo_days`` signal days after the block (embargo). Rows of one date never straddle a split.
    """

    def __init__(self, n_splits: int, embargo_days: int) -> None:
        if n_splits < 2 or embargo_days < 0:
            raise ValueError("n_splits ≥ 2 und embargo_days ≥ 0 verlangt.")
        self.n_splits = n_splits
        self.embargo_days = embargo_days

    def split(self, dates: pd.Series, exit_days: pd.Series) -> Iterator[Fold]:
        d = pd.DatetimeIndex(dates).to_numpy()
        e = pd.DatetimeIndex(exit_days).to_numpy()
        unique = np.unique(d)
        blocks = np.array_split(np.arange(len(unique)), self.n_splits)
        for i, block in enumerate(blocks):
            t0, t1 = unique[block[0]], unique[block[-1]]
            test = (d >= t0) & (d <= t1)
            test_end = e[test].max()
            overlap = (d <= test_end) & (e >= t0)
            emb_end_pos = min(block[-1] + self.embargo_days, len(unique) - 1)
            embargo = (d > t1) & (d <= unique[emb_end_pos]) if self.embargo_days > 0 else np.zeros(len(d), bool)
            train = ~test & ~overlap & ~embargo
            yield Fold(f"pkf{i + 1}", np.flatnonzero(train), np.flatnonzero(test))


class PurgedGroupTimeSeriesSplit:
    """Walk-forward on date groups: the unique days are cut into ``n_splits + 1`` contiguous blocks; fold i tests
    block i + 1 and trains on every earlier row whose date lies ≥ ``gap_days`` signal days before the test block
    and whose exit day lies before the block's first date (no training on the future, purged, embargoed)."""

    def __init__(self, n_splits: int, gap_days: int) -> None:
        if n_splits < 2 or gap_days < 1:
            raise ValueError("n_splits ≥ 2 und gap_days ≥ 1 verlangt.")
        self.n_splits = n_splits
        self.gap_days = gap_days

    def split(self, dates: pd.Series, exit_days: pd.Series) -> Iterator[Fold]:
        d = pd.DatetimeIndex(dates).to_numpy()
        e = pd.DatetimeIndex(exit_days).to_numpy()
        unique = np.unique(d)
        blocks = np.array_split(np.arange(len(unique)), self.n_splits + 1)
        for i, block in enumerate(blocks[1:], start=1):
            t0, t1 = unique[block[0]], unique[block[-1]]
            last_train_pos = block[0] - self.gap_days
            if last_train_pos < 1:
                raise MLStudyError("Walk-Forward: zu wenig Trainingstage vor dem Testblock.")
            train = (d <= unique[last_train_pos - 1]) & (e < t0)
            test = (d >= t0) & (d <= t1)
            yield Fold(f"pgts{i}", np.flatnonzero(train), np.flatnonzero(test))


def hold_walk_forward(dates: pd.Series, exit_days: pd.Series, hold: pd.DatetimeIndex, n_blocks: int,
                      gap_days: int, all_days: pd.DatetimeIndex) -> list[Fold]:
    """HOLD blocks; each trains on every row (DEV + earlier HOLD) dated ≥ ``gap_days`` signal days before the block
    whose exit day precedes the block start."""
    d = pd.DatetimeIndex(dates).to_numpy()
    e = pd.DatetimeIndex(exit_days).to_numpy()
    all_days = pd.DatetimeIndex(sorted(all_days.unique())).to_numpy()
    folds = []
    for i, block in enumerate(np.array_split(np.asarray(hold), n_blocks), start=1):
        t0, t1 = block[0], block[-1]
        pos = int(np.searchsorted(all_days, t0))
        if pos - gap_days < 1:
            raise MLStudyError("HOLD-Walk-Forward: kein Training vor dem Block.")
        last_train = all_days[pos - gap_days - 1]
        train = (d <= last_train) & (e < t0)
        test = (d >= t0) & (d <= t1)
        folds.append(Fold(f"hold{i}", np.flatnonzero(train), np.flatnonzero(test)))
    return folds


def check_fold(fold: Fold, dates: pd.Series, exit_days: pd.Series, embargo_days: int = 0,
               all_days: pd.DatetimeIndex | None = None) -> None:
    """Hard protocol check of one fold: disjoint, no training label overlapping the test span, embargo respected.

    Raises:
        MLStudyError: on any violation.
    """
    if np.intersect1d(fold.train, fold.test).size:
        raise MLStudyError(f"{fold.name}: Train/Test überlappen.")
    d = pd.DatetimeIndex(dates).to_numpy()
    e = pd.DatetimeIndex(exit_days).to_numpy()
    t0, t1 = d[fold.test].min(), d[fold.test].max()
    test_end = e[fold.test].max()
    tr_d, tr_e = d[fold.train], e[fold.train]
    if ((tr_d <= test_end) & (tr_e >= t0)).any():
        raise MLStudyError(f"{fold.name}: Trainingslabel überlappt den Testzeitraum (nicht gepurgt).")
    if embargo_days and all_days is not None:
        u = pd.DatetimeIndex(sorted(pd.DatetimeIndex(all_days).unique())).to_numpy()
        pos = int(np.searchsorted(u, t1))
        emb_end = u[min(pos + embargo_days, len(u) - 1)]
        if ((tr_d > t1) & (tr_d <= emb_end)).any():
            raise MLStudyError(f"{fold.name}: Embargo verletzt.")


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------
def lgbm_params(spec: MLSpec, seed: int) -> dict[str, Any]:
    return {**dict(spec.lgbm_params), "random_state": int(seed)}


def _winsor_bounds(values: np.ndarray, q: tuple[float, float]) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    return float(np.quantile(finite, q[0])), float(np.quantile(finite, q[1]))


@dataclass(slots=True)
class FittedModel:
    """A fitted model and how to predict with it."""

    kind: str
    features: tuple[str, ...]
    model: Any

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        if self.kind == MODEL_REG:
            return np.asarray(self.model.predict(x[list(self.features)]), dtype=float)
        if self.kind == MODEL_CLF:
            return np.asarray(self.model.predict_proba(x[list(self.features)])[:, 1], dtype=float)
        return self.model(x)


def fit_model(kind: str, x: pd.DataFrame, y: np.ndarray, features: Sequence[str], spec: MLSpec,
              seed: int) -> FittedModel:
    """Fit one model on a training fold (no tuning, no early stopping)."""
    feats = tuple(features)
    cats = [c for c in CATEGORICAL_FEATURES if c in feats]
    if kind == MODEL_REG:
        lo, hi = _winsor_bounds(y, spec.winsor_q)
        model = lgb.LGBMRegressor(objective="regression", **lgbm_params(spec, seed))
        model.fit(x[list(feats)], np.clip(y, lo, hi), categorical_feature=cats or "auto")
        return FittedModel(kind, feats, model)
    if kind == MODEL_CLF:
        model = lgb.LGBMClassifier(objective="binary", **lgbm_params(spec, seed))
        model.fit(x[list(feats)], (y > 0).astype(int), categorical_feature=cats or "auto")
        return FittedModel(kind, feats, model)
    if kind == MODEL_RIDGE:
        return FittedModel(kind, feats, _fit_ridge(x, y, feats, spec))
    raise MLStudyError(f"Unbekanntes Modell {kind!r}.")


def _ridge_design(x: pd.DataFrame, feats: Sequence[str], state: Mapping[str, Any]) -> np.ndarray:
    cols = []
    for f in feats:
        if f in CATEGORICAL_FEATURES:
            codes = x[f].to_numpy()
            for code in state["levels"][f][1:]:          # first level = reference
                cols.append((codes == code).astype(float))
            continue
        v = x[f].to_numpy(dtype=float)
        lo, hi, med, mu, sd = state["num"][f]
        v = np.where(np.isfinite(v), v, med)
        v = (np.clip(v, lo, hi) - mu) / sd
        cols.append(v)
    return np.column_stack(cols) if cols else np.empty((len(x), 0))


def _fit_ridge(x: pd.DataFrame, y: np.ndarray, feats: Sequence[str], spec: MLSpec) -> Callable[[pd.DataFrame],
                                                                                             np.ndarray]:
    state: dict[str, Any] = {"num": {}, "levels": {}}
    for f in feats:
        if f in CATEGORICAL_FEATURES:
            state["levels"][f] = sorted(EXPOSURE_CODES.values())
            continue
        v = x[f].to_numpy(dtype=float)
        finite = v[np.isfinite(v)]
        if finite.size == 0:
            state["num"][f] = (0.0, 0.0, 0.0, 0.0, 1.0)
            continue
        lo, hi = np.quantile(finite, spec.winsor_q)
        med = float(np.median(finite))
        filled = np.clip(np.where(np.isfinite(v), v, med), lo, hi)
        sd = float(filled.std()) or 1.0
        state["num"][f] = (float(lo), float(hi), med, float(filled.mean()), sd)
    design = _ridge_design(x, feats, state)
    ylo, yhi = _winsor_bounds(y, spec.winsor_q)
    yc = np.clip(y, ylo, yhi)
    y_mean = float(yc.mean())
    a = design.T @ design + spec.ridge_alpha * np.eye(design.shape[1])
    coef = np.linalg.solve(a, design.T @ (yc - y_mean))

    def predict(frame: pd.DataFrame) -> np.ndarray:
        return _ridge_design(frame, feats, state) @ coef + y_mean

    return predict


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------
def daily_ic(frame: pd.DataFrame, pred_col: str = "pred", y_col: str = "y", min_names: int = SPEC.min_names_ic
             ) -> pd.Series:
    """Spearman rank correlation of prediction and outcome per date (≥ ``min_names`` names, else dropped)."""
    f = frame[["date", pred_col, y_col]].dropna()
    f = f[f.groupby("date")[y_col].transform("size") >= min_names]
    if f.empty:
        return pd.Series(dtype=float)
    g = f.groupby("date")
    rp = g[pred_col].rank().to_numpy()
    ry = g[y_col].rank().to_numpy()
    tmp = pd.DataFrame({"date": f["date"].to_numpy(), "rp": rp, "ry": ry})
    gt = tmp.groupby("date")
    dp = tmp["rp"] - gt["rp"].transform("mean")
    dy = tmp["ry"] - gt["ry"].transform("mean")
    parts = pd.DataFrame({"date": tmp["date"], "cov": dp * dy, "vp": dp * dp, "vy": dy * dy}).groupby("date").sum()
    denom = np.sqrt(parts["vp"] * parts["vy"])
    ic = (parts["cov"] / denom).where(denom > 0)
    return ic.dropna().sort_index()


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney, ties averaged)."""
    s = np.asarray(scores, dtype=float)
    lab = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, lab = s[ok], lab[ok]
    n_pos, n_neg = int(lab.sum()), int((~lab).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[lab].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ic_summary(ic: pd.Series, spec: MLSpec = SPEC) -> dict[str, float]:
    """Mean daily IC with SE = max(Newey-West, iid), Student-t p, halves and hit rate."""
    out = {"n_days": float(len(ic)), "mean_ic": float("nan"), "t": float("nan"), "p": float("nan"),
           "ic_first_half": float("nan"), "ic_second_half": float("nan"), "share_positive": float("nan")}
    if len(ic) < 10:
        return out
    t, p, _, _ = mean_test(ic.to_numpy(), spec.hac_lags)
    half = len(ic) // 2
    out.update(mean_ic=float(ic.mean()), t=t, p=p, ic_first_half=float(ic.iloc[:half].mean()),
               ic_second_half=float(ic.iloc[half:].mean()), share_positive=float((ic > 0).mean()))
    return out


def paired_ic_test(ic_a: pd.Series, ic_b: pd.Series, spec: MLSpec = SPEC) -> dict[str, float]:
    """Mean of the daily IC difference a − b on common days (SE = max(Newey-West, iid))."""
    both = pd.concat([ic_a.rename("a"), ic_b.rename("b")], axis=1).dropna()
    diff = both["a"] - both["b"]
    if len(diff) < 10:
        return {"n_days": float(len(diff)), "mean_diff": float("nan"), "t": float("nan"), "p": float("nan")}
    t, p, _, _ = mean_test(diff.to_numpy(), spec.hac_lags)
    return {"n_days": float(len(diff)), "mean_diff": float(diff.mean()), "t": t, "p": p}


def classifier_summary(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Pooled AUC, log-loss vs. the base rate and hit rate of a probability forecast."""
    ok = np.isfinite(pred) & np.isfinite(y)
    p = np.clip(pred[ok], 1e-6, 1 - 1e-6)
    lab = (y[ok] > 0).astype(float)
    base = float(lab.mean())
    ll = float(-(lab * np.log(p) + (1 - lab) * np.log(1 - p)).mean())
    ll0 = float(-(lab * np.log(base) + (1 - lab) * np.log(1 - base)).mean())
    return {"auc": auc(p, lab.astype(bool)), "logloss": ll, "logloss_base": ll0,
            "logloss_skill": 1.0 - ll / ll0 if ll0 > 0 else float("nan"),
            "hit_rate": float(((p > 0.5) == (lab > 0.5)).mean()), "base_rate": base, "n": float(ok.sum())}


# ---------------------------------------------------------------------------------------------------------------------
# Running folds
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class StudyData:
    """The study sample (rows with a target), its day axis and DEV / HOLD days."""

    panel: pd.DataFrame
    days: pd.DatetimeIndex
    dev: pd.DatetimeIndex
    hold: pd.DatetimeIndex


def study_data(panel: pd.DataFrame, spec: MLSpec = SPEC, target: str | None = None) -> StudyData:
    """Rows with a finite target, sorted (date, ticker), with ``y`` = the target column."""
    col = target or spec.target
    if col not in panel.columns:
        raise MLStudyError(f"Zielspalte {col!r} fehlt.")
    p = panel[np.isfinite(panel[col].to_numpy(dtype=float))].copy()
    p["y"] = p[col].to_numpy(dtype=float)
    p = p.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
    days = pd.DatetimeIndex(sorted(p["date"].unique()))
    dev, hold = dev_hold_days(days, spec)
    return StudyData(panel=p, days=days, dev=dev, hold=hold)


def run_folds(data: StudyData, folds: Sequence[Fold], kind: str, feature_set: str, spec: MLSpec, *,
              y: np.ndarray | None = None, seed_offset: int = 0, keep_models: bool = False
              ) -> tuple[pd.DataFrame, list[FittedModel]]:
    """Out-of-fold predictions (``date``, ``ticker``, ``y``, ``pred``, ``fold``) of one model × feature set."""
    p = data.panel
    target = p["y"].to_numpy(dtype=float) if y is None else y
    feats = FEATURE_SETS[feature_set]
    out, models = [], []
    for i, fold in enumerate(folds):
        fitted = fit_model(kind, p.iloc[fold.train], target[fold.train], feats, spec,
                           spec.seed + 1000 * seed_offset + i)
        pred = fitted.predict(p.iloc[fold.test])
        out.append(pd.DataFrame({"date": p["date"].to_numpy()[fold.test], "ticker": p["ticker"].to_numpy()[fold.test],
                                 "y": target[fold.test], "pred": pred, "fold": fold.name, "row": fold.test}))
        if keep_models:
            models.append(fitted)
    return pd.concat(out, ignore_index=True), models


def dev_folds(data: StudyData, scheme: str, spec: MLSpec = SPEC) -> tuple[list[Fold], pd.Series, pd.Series]:
    """DEV folds of one scheme (``pkf`` or ``pgts``) in positions of ``data.panel``."""
    p = data.panel
    mask = p["date"].isin(data.dev).to_numpy()
    idx = np.flatnonzero(mask)
    dates, exits = p["date"].iloc[idx], p["exit_day"].iloc[idx]
    splitter: PurgedKFold | PurgedGroupTimeSeriesSplit
    if scheme == "pkf":
        splitter = PurgedKFold(spec.dev_folds, spec.embargo_days)
    else:
        splitter = PurgedGroupTimeSeriesSplit(spec.dev_folds, spec.wf_gap_days)
    folds = [Fold(f.name, idx[f.train], idx[f.test]) for f in splitter.split(dates, exits)]
    for fold in folds:
        check_fold(fold, p["date"], p["exit_day"], spec.embargo_days if scheme == "pkf" else 0, data.dev)
    return folds, p["date"], p["exit_day"]


def hold_folds(data: StudyData, spec: MLSpec = SPEC) -> list[Fold]:
    """HOLD walk-forward folds (checked)."""
    p = data.panel
    folds = hold_walk_forward(p["date"], p["exit_day"], data.hold, spec.hold_blocks, spec.wf_gap_days, data.days)
    for fold in folds:
        check_fold(fold, p["date"], p["exit_day"])
        if pd.DatetimeIndex(p["date"].iloc[fold.train]).max() >= pd.DatetimeIndex(p["date"].iloc[fold.test]).min():
            raise MLStudyError(f"{fold.name}: Training nach Testbeginn.")
    return folds


def evaluate(pred: pd.DataFrame, kind: str, spec: MLSpec = SPEC) -> dict[str, Any]:
    """IC summary (all models) and classifier summary (classifier)."""
    ic = daily_ic(pred, min_names=spec.min_names_ic)
    out: dict[str, Any] = {"ic": ic_summary(ic, spec)}
    if kind == MODEL_CLF:
        out["clf"] = classifier_summary(pred["pred"].to_numpy(float), pred["y"].to_numpy(float))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Rotation null
# ---------------------------------------------------------------------------------------------------------------------
def rotate_target(data: StudyData, shift: int) -> np.ndarray:
    """Target vector with the date × ticker matrix circularly shifted by ``shift`` days (NaN where the rotated cell
    is empty - those rows are dropped from fitting and scoring by the caller)."""
    p = data.panel
    wide = p.pivot(index="date", columns="ticker", values="y").reindex(data.days)
    rolled = pd.DataFrame(np.roll(wide.to_numpy(), shift, axis=0), index=wide.index, columns=wide.columns)
    long = rolled.stack(future_stack=True)
    key = pd.MultiIndex.from_arrays([p["date"], p["ticker"]])
    return long.reindex(key).to_numpy(dtype=float)


def rotation_shifts(n_days: int, n: int, spec: MLSpec = SPEC, seed: int | None = None) -> np.ndarray:
    """Random shifts in [min_rotation_days, n_days − min_rotation_days]."""
    rng = np.random.default_rng(spec.seed if seed is None else seed)
    return rng.integers(spec.min_rotation_days, n_days - spec.min_rotation_days + 1, size=n)


def _subset(data: StudyData, keep: np.ndarray) -> StudyData:
    p = data.panel[keep].reset_index(drop=True)
    return StudyData(panel=p, days=data.days, dev=data.dev, hold=data.hold)


def hold_metrics_for_target(data: StudyData, y: np.ndarray, spec: MLSpec, combos: Sequence[tuple[str, str]],
                            seed_offset: int) -> dict[str, dict[str, float]]:
    """Mean HOLD IC (and AUC for classifiers) of each (model, set) for an arbitrary target vector."""
    keep = np.isfinite(y)
    sub = _subset(data, keep)
    sub.panel["y"] = y[keep]
    folds = hold_folds(sub, spec)
    out = {}
    for kind, feature_set in combos:
        pred, _ = run_folds(sub, folds, kind, feature_set, spec, seed_offset=seed_offset)
        metrics = evaluate(pred, kind, spec)
        entry = {"mean_ic": metrics["ic"]["mean_ic"]}
        if kind == MODEL_CLF:
            entry["auc"] = metrics["clf"]["auc"]
        out[f"{kind}|{feature_set}"] = entry
    return out


def permutation_null(data: StudyData, spec: MLSpec, combos: Sequence[tuple[str, str]], n: int,
                     progress: Callable[[int, int], None] | None = None) -> dict[str, list[dict[str, float]]]:
    """HOLD metrics under ``n`` rotated targets (full refit of every walk-forward block)."""
    shifts = rotation_shifts(len(data.days), n, spec)
    y = data.panel["y"].to_numpy(dtype=float)
    null: dict[str, list[dict[str, float]]] = {f"{k}|{s}": [] for k, s in combos}
    for b, shift in enumerate(shifts):
        rotated = rotate_target(data, int(shift))
        if np.isfinite(rotated).sum() < 0.5 * np.isfinite(y).sum():
            raise MLStudyError("Rotation verliert mehr als die Hälfte der Zeilen.")
        res = hold_metrics_for_target(data, rotated, spec, combos, seed_offset=b + 1)
        for key, value in res.items():
            null[key].append(value | {"shift": float(shift)})
        if progress:
            progress(b + 1, n)
    return null


def permutation_p(observed: float, null: Sequence[float]) -> float:
    """(1 + #{null ≥ observed}) / (B + 1); NaN nulls are dropped."""
    values = np.asarray([v for v in null if np.isfinite(v)], dtype=float)
    if not np.isfinite(observed) or values.size == 0:
        return float("nan")
    return float((1 + (values >= observed).sum()) / (values.size + 1))


# ---------------------------------------------------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------------------------------------------------
def shap_values(model: FittedModel, x: pd.DataFrame) -> np.ndarray:
    """TreeSHAP values (LightGBM ``pred_contrib``) without the bias column; classifier in log-odds."""
    contrib = model.model.predict(x[list(model.features)], pred_contrib=True)
    return np.asarray(contrib, dtype=float)[:, :-1]


def shap_importance(data: StudyData, folds: Sequence[Fold], feature_set: str, spec: MLSpec, *,
                    y: np.ndarray | None = None, seed_offset: int = 0, interactions: bool = True,
                    kind: str = MODEL_REG) -> dict[str, Any]:
    """OOS mean |SHAP| per feature (overall and per fold), SHAP dependence deciles and interaction strengths."""
    p = data.panel
    target = p["y"].to_numpy(dtype=float) if y is None else y
    feats = FEATURE_SETS[feature_set]
    per_fold, all_abs, rows, inter = [], [], [], []
    rng = np.random.default_rng(spec.seed + seed_offset)
    for i, fold in enumerate(folds):
        train = fold.train[np.isfinite(target[fold.train])]
        test = fold.test[np.isfinite(target[fold.test])]
        fitted = fit_model(kind, p.iloc[train], target[train], feats, spec, spec.seed + 1000 * seed_offset + i)
        sv = shap_values(fitted, p.iloc[test])
        per_fold.append(np.abs(sv).mean(axis=0))
        all_abs.append(np.abs(sv))
        rows.append((test, sv))
        if interactions:
            import shap

            take = rng.choice(len(test), size=min(spec.interaction_rows, len(test)), replace=False)
            explainer = shap.TreeExplainer(fitted.model.booster_)
            iv = np.asarray(explainer.shap_interaction_values(p.iloc[test[take]][list(feats)]), dtype=float)
            inter.append(np.abs(iv).mean(axis=0))
    importance = np.concatenate(all_abs).mean(axis=0)
    fold_matrix = np.vstack(per_fold)
    out: dict[str, Any] = {"features": list(feats), "mean_abs": importance.tolist(), "per_fold": fold_matrix.tolist(),
                           "rank_stability": rank_stability(fold_matrix)}
    if interactions:
        mat = np.mean(inter, axis=0)
        out["interaction"] = mat.tolist()
    out["_rows"] = rows
    return out


def rank_stability(fold_matrix: np.ndarray) -> float:
    """Mean pairwise Spearman correlation of the feature rankings across folds."""
    k = fold_matrix.shape[0]
    corrs = [stats.spearmanr(fold_matrix[i], fold_matrix[j]).statistic for i in range(k) for j in range(i + 1, k)]
    return float(np.nanmean(corrs)) if corrs else float("nan")


def shap_dependence(data: StudyData, rows: Sequence[tuple[np.ndarray, np.ndarray]], feats: Sequence[str],
                    names: Sequence[str], bins: int = 10) -> dict[str, list[dict[str, float]]]:
    """Mean SHAP per feature decile (OOS rows) - the shape of each feature's contribution."""
    p = data.panel
    idx = np.concatenate([r for r, _ in rows])
    sv = np.vstack([s for _, s in rows])
    out = {}
    for name in names:
        j = list(feats).index(name)
        x = p[name].to_numpy(dtype=float)[idx]
        ok = np.isfinite(x)
        if ok.sum() < bins * 10:
            continue
        edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, bins + 1)))
        which = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
        table = []
        for b in range(len(edges) - 1):
            sel = which == b
            if sel.any():
                table.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": float(sel.sum()),
                              "mean_x": float(x[ok][sel].mean()), "mean_shap": float(sv[ok, j][sel].mean())})
        out[name] = table
    return out


def max_statistic_p(observed: np.ndarray, null: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Family-wise permutation p-values (Westfall-Young max statistic) of importances against their nulls.

    Each importance is normalised by its own null mean (continuous features with many split points collect more
    importance under any target); per null replicate b the maximum normalised value over the family is taken.
    p_fwer(f) = (1 + #{b: max_g r_gb ≥ r_f}) / (B + 1) controls the family-wise error over all features at once.

    Args:
        observed: Importance per member (shape F).
        null: Null importances (shape B × F).

    Returns:
        ``(ratio_to_null_mean, marginal p, family-wise p)``.
    """
    null_mean = null.mean(axis=0)
    safe = np.where(null_mean > 0, null_mean, np.nan)
    ratio = observed / safe
    null_ratio = null / safe
    marginal = (1 + (null >= observed).sum(axis=0)) / (null.shape[0] + 1)
    max_null = np.nanmax(null_ratio, axis=1)
    fwer = np.array([(1 + (max_null >= r).sum()) / (len(max_null) + 1) if np.isfinite(r) else np.nan
                     for r in ratio])
    return ratio, marginal, fwer


def null_importance_table(observed: Mapping[str, Any], nulls: Sequence[Mapping[str, Any]], spec: MLSpec
                          ) -> pd.DataFrame:
    """Observed mean |SHAP| against the rotation null per feature: null mean / quantile, marginal and family-wise
    (max-statistic) p. ``informative`` ⇔ family-wise p < ``perm_alpha`` (with 37 features a marginal q95 rule would
    flag ≈ 2 features under the null)."""
    feats = observed["features"]
    obs = np.asarray(observed["mean_abs"])
    null = np.vstack([np.asarray(n["mean_abs"]) for n in nulls])
    ratio, marginal, fwer = max_statistic_p(obs, null)
    table = pd.DataFrame({"feature": feats, "mean_abs_shap": obs, "null_mean": null.mean(axis=0),
                          "null_q": np.quantile(null, spec.null_quantile, axis=0), "ratio_to_null_mean": ratio,
                          "p_null": marginal, "p_fwer": fwer})
    table["informative"] = table["p_fwer"] < spec.perm_alpha
    families = {f.name: f.family for f in FEATURES}
    table["family"] = table["feature"].map(families)
    return table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def interaction_table(observed: Mapping[str, Any], nulls: Sequence[Mapping[str, Any]], spec: MLSpec, top: int = 15
                      ) -> pd.DataFrame:
    """Off-diagonal mean |interaction| (×2, both halves) against the rotation null (marginal and family-wise p over
    all pairs), strongest pairs first."""
    feats = observed["features"]
    obs = np.asarray(observed["interaction"])
    iu = np.triu_indices(len(feats), k=1)
    values = 2.0 * obs[iu]
    table = pd.DataFrame({"f1": [feats[i] for i in iu[0]], "f2": [feats[j] for j in iu[1]],
                          "mean_abs_interaction": values})
    if nulls:
        null = np.vstack([2.0 * np.asarray(n["interaction"])[iu] for n in nulls])
        ratio, marginal, fwer = max_statistic_p(values, null)
        table["null_q"] = np.quantile(null, spec.null_quantile, axis=0)
        table["ratio_to_null_mean"] = ratio
        table["p_null"] = marginal
        table["p_fwer"] = fwer
        table["informative"] = table["p_fwer"] < spec.perm_alpha
    table = table.sort_values("mean_abs_interaction", ascending=False).reset_index(drop=True)
    return table.head(top) if top else table


# ---------------------------------------------------------------------------------------------------------------------
# Strategy view and regimes
# ---------------------------------------------------------------------------------------------------------------------
def strategy_view(pred: pd.DataFrame, panel: pd.DataFrame, spec: MLSpec = SPEC,
                  tax: TransactionTaxModel = DEFAULT_TAX_MODEL) -> dict[str, Any]:
    """Daily long top-k / short bottom-k by prediction (equal weights 1/k per leg, held close → close), turnover
    costs (half the round trip per traded side) and purchase taxes on every weight increase (long buys, short
    covers). Returns gross/net daily series metrics, DSR and the break-even round-trip cost."""
    f = pred.merge(panel[["date", "ticker", "r_stock", "exit_day"]], on=["date", "ticker"], how="left")
    days = pd.DatetimeIndex(sorted(f["date"].unique()))
    weights: dict[pd.Timestamp, dict[str, float]] = {}
    for day, g in f.groupby("date", sort=True):
        g = g.dropna(subset=["pred", "r_stock"])
        if len(g) < 2 * spec.top_k:
            weights[pd.Timestamp(day)] = {}
            continue
        order = g.sort_values(["pred", "ticker"], kind="stable")
        w = {t: -1.0 / spec.top_k for t in order["ticker"].iloc[:spec.top_k]}
        w.update({t: 1.0 / spec.top_k for t in order["ticker"].iloc[-spec.top_k:]})
        weights[pd.Timestamp(day)] = w
    ret = f.set_index(["date", "ticker"])["r_stock"]
    gross, turnover, taxes = [], [], []
    prev: dict[str, float] = {}
    for day in days:
        w = weights.get(day, {})
        g = sum(wt * float(ret.get((day, t), 0.0)) for t, wt in w.items())
        names = set(w) | set(prev)
        trades = {t: w.get(t, 0.0) - prev.get(t, 0.0) for t in names}
        turn = sum(abs(v) for v in trades.values())
        tx = sum(v * tax.purchase_rate(t, day) for t, v in trades.items() if v > 0)
        gross.append(g)
        turnover.append(turn)
        taxes.append(tx)
        prev = w
    gross_s = pd.Series(gross, index=days)
    turn_s = pd.Series(turnover, index=days)
    tax_s = pd.Series(taxes, index=days)
    half_rt = spec.round_trip_bps / 2.0 / 1e4
    net_s = gross_s - turn_s * half_rt - tax_s
    out = {"gross": _series_metrics(gross_s, spec), "net": _series_metrics(net_s, spec),
           "mean_turnover": float(turn_s.mean()), "mean_tax_bps": float(tax_s.mean() * 1e4)}
    cost_per_unit = float(turn_s.mean())
    out["break_even_round_trip_bps"] = (2.0 * (float(gross_s.mean()) - float(tax_s.mean())) / cost_per_unit * 1e4
                                        if cost_per_unit > 0 else float("nan"))
    out["_daily_net"] = net_s
    return out


def _series_metrics(daily: pd.Series, spec: MLSpec) -> dict[str, float]:
    x = daily.to_numpy(dtype=float)
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    sharpe = mean / sd * math.sqrt(spec.trading_days_per_year) if sd > 0 else float("nan")
    skew = float(stats.skew(x))
    kurt = float(stats.kurtosis(x, fisher=False))
    t, p, _, _ = mean_test(x, spec.hac_lags)
    equity = np.cumsum(x)
    out = {"days": float(len(x)), "mean_bps": mean * 1e4, "t": t, "p": p, "sharpe_ann": sharpe, "skew": skew,
           "kurtosis": kurt, "max_drawdown": float((equity - np.maximum.accumulate(equity)).min()),
           "total_return": float(equity[-1]) if len(equity) else float("nan")}
    if math.isfinite(sharpe):
        _, _, psr = calculate_dsr(sharpe, 1, len(x), skew, kurt, periods_per_year=spec.trading_days_per_year)
        sr0, z, dsr = calculate_dsr(sharpe, spec.dsr_reference_trials, len(x), skew, kurt,
                                    periods_per_year=spec.trading_days_per_year)
        out.update(psr=psr, dsr=dsr, dsr_z=z, dsr_sr0_ann=sr0)
    return out


def regime_masks(panel: pd.DataFrame, dev_mask: np.ndarray, spec: MLSpec,
                 extra: Sequence[tuple[str, str]] = ()) -> dict[str, dict[str, Any]]:
    """Boolean row masks of every regime; quantile thresholds are DEV quantiles of the feature (fixed for HOLD)."""
    out = {}
    for name, definition in (*spec.regimes, *extra):
        mask = np.ones(len(panel), dtype=bool)
        thresholds = []
        for feature, op, (kind, value) in parse_regime(definition):
            x = panel[feature].to_numpy(dtype=float)
            if kind == "q":
                dev_x = x[dev_mask & np.isfinite(x)]
                thr = float(np.quantile(dev_x, value)) if dev_x.size else float("nan")
            else:
                thr = value
            thresholds.append({"feature": feature, "op": op, "threshold": thr, "kind": kind, "value": value})
            cond = (x >= thr) if op == ">=" else (x <= thr)
            mask &= np.isfinite(x) & cond
        out[name] = {"definition": definition, "thresholds": thresholds, "mask": mask}
    return out


def regime_tests(panel: pd.DataFrame, dev_mask: np.ndarray, hold_mask: np.ndarray,
                 regimes: Mapping[str, Mapping[str, Any]], spec: MLSpec = SPEC,
                 tax: TransactionTaxModel = DEFAULT_TAX_MODEL) -> pd.DataFrame:
    """Per regime × exposure group: DEV direction, HOLD signed hedged return (stock vs. sector ETF, one day), date-
    clustered t, net of costs, halves; BH over the family of testable cells."""
    group = panel["exposure_name"].map(GROUP_OF_EXPOSURE).to_numpy()
    y = panel["y"].to_numpy(dtype=float)
    dates = pd.DatetimeIndex(panel["date"])
    hold_days = pd.DatetimeIndex(sorted(dates[hold_mask].unique()))
    mid = hold_days[len(hold_days) // 2] if len(hold_days) else None
    rows = []
    for name, reg in regimes.items():
        for grp in GROUPS:
            sel = reg["mask"] & (group == grp)
            dev_sel, hold_sel = sel & dev_mask, sel & hold_mask
            entry: dict[str, Any] = {"regime": name, "group": grp, "dev_rows": int(dev_sel.sum()),
                                     "hold_rows": int(hold_sel.sum()),
                                     "hold_dates": int(dates[hold_sel].nunique())}
            if entry["dev_rows"] < spec.regime_min_rows or entry["hold_rows"] < spec.regime_min_rows \
                    or entry["hold_dates"] < spec.regime_min_dates:
                rows.append(entry | {"testable": False})
                continue
            direction = 1.0 if float(np.mean(y[dev_sel])) >= 0 else -1.0
            signed = pd.Series(direction * y[hold_sel], index=dates[hold_sel])
            by_date = signed.groupby(level=0).mean().sort_index()
            t, p, _, _ = mean_test(by_date.to_numpy(), spec.hac_lags)
            tickers = panel["ticker"].to_numpy()[hold_sel]
            day_arr = dates[hold_sel]
            exit_arr = pd.DatetimeIndex(panel["exit_day"].to_numpy()[hold_sel])
            buy_day = day_arr if direction > 0 else exit_arr
            ftt = np.array([tax.purchase_rate(tk, d) for tk, d in zip(tickers, buy_day)])
            cost = (spec.round_trip_bps + spec.etf_leg_bps) / 1e4 + ftt
            net = signed.to_numpy() - cost
            first = by_date[by_date.index < mid] if mid is not None else by_date
            second = by_date[by_date.index >= mid] if mid is not None else by_date
            rows.append(entry | {
                "testable": True, "direction": direction, "dev_mean_bps": float(np.mean(y[dev_sel])) * 1e4,
                "hold_signed_bps": float(signed.mean()) * 1e4, "hold_date_mean_bps": float(by_date.mean()) * 1e4,
                "t": t, "p": p, "net_bps": float(net.mean()) * 1e4,
                "first_half_bps": float(first.mean()) * 1e4 if len(first) else float("nan"),
                "second_half_bps": float(second.mean()) * 1e4 if len(second) else float("nan")})
    table = pd.DataFrame(rows)
    testable = table.get("testable", pd.Series(dtype=bool)).fillna(False).astype(bool)
    table["p_bh"] = np.nan
    if testable.any():
        pv = table.loc[testable, "p"].to_numpy(dtype=float)
        ok = np.isfinite(pv)
        adj = np.full(len(pv), np.nan)
        if ok.any():
            adj[ok] = multipletests(pv[ok], alpha=spec.fdr_q, method="fdr_bh")[1]
        table.loc[testable, "p_bh"] = adj
    table["pass"] = (testable & (table["p_bh"] < spec.fdr_q) & (table.get("t", np.nan) >= spec.t_critical)
                     & (table.get("net_bps", np.nan) > 0) & (table.get("first_half_bps", np.nan) > 0)
                     & (table.get("second_half_bps", np.nan) > 0))
    return table


def shap_regime(importance: Mapping[str, Any], data: StudyData, spec: MLSpec) -> tuple[str, str, dict[str, Any]]:
    """The DEV-discovered regime: strongest SHAP interaction pair of two fundamental (non-static) features; of the
    four tercile quadrants (DEV terciles) the one with the largest joint SHAP activity mean(|φ_f1| + |φ_f2|) on the
    DEV out-of-fold rows (≥ ``regime_min_rows``). Uses DEV only; tested once on HOLD."""
    feats = importance["features"]
    fund = {f.name for f in FEATURES if f.feature_set == SET_FUND}
    mat = np.asarray(importance["interaction"])
    best, pair = -1.0, None
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            if feats[i] in fund and feats[j] in fund and mat[i, j] > best:
                best, pair = float(mat[i, j]), (feats[i], feats[j])
    if pair is None:
        raise MLStudyError("Kein fundamentales Interaktionspaar.")
    p = data.panel
    dev = p["date"].isin(data.dev).to_numpy()
    idx = np.concatenate([r for r, _ in importance["_rows"]])
    sv = np.vstack([s for _, s in importance["_rows"]])
    i1, i2 = feats.index(pair[0]), feats.index(pair[1])
    x1, x2 = p[pair[0]].to_numpy(float), p[pair[1]].to_numpy(float)
    q = {}
    for name, x in ((pair[0], x1), (pair[1], x2)):
        v = x[dev & np.isfinite(x)]
        q[name] = (float(np.quantile(v, 0.33)), float(np.quantile(v, 0.67)))
    joint = np.abs(sv[:, i1]) + np.abs(sv[:, i2])   # proxy of the pair's joint activity on all OOS rows
    best_q, best_val = None, -1.0
    for s1, op1 in (("low", "<="), ("high", ">=")):
        for s2, op2 in (("low", "<="), ("high", ">=")):
            t1 = q[pair[0]][0] if s1 == "low" else q[pair[0]][1]
            t2 = q[pair[1]][0] if s2 == "low" else q[pair[1]][1]
            c1 = (x1[idx] <= t1) if op1 == "<=" else (x1[idx] >= t1)
            c2 = (x2[idx] <= t2) if op2 == "<=" else (x2[idx] >= t2)
            sel = c1 & c2 & np.isfinite(x1[idx]) & np.isfinite(x2[idx])
            if sel.sum() >= spec.regime_min_rows and float(joint[sel].mean()) > best_val:
                best_val = float(joint[sel].mean())
                best_q = (op1, 0.33 if s1 == "low" else 0.67, op2, 0.33 if s2 == "low" else 0.67)
    if best_q is None:
        raise MLStudyError("Kein SHAP-Quadrant mit genug Zeilen.")
    definition = f"{pair[0]} {best_q[0]} q{best_q[1]} & {pair[1]} {best_q[2]} q{best_q[3]}"
    return "R9_shap_top_pair", definition, {"pair": list(pair), "mean_abs_interaction": 2 * best,
                                             "quadrant_activity": best_val}


# ---------------------------------------------------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------------------------------------------------
def verdicts(hold: Mapping[str, Any], perm: Mapping[str, Any], paired: Mapping[str, Any], strategy: Mapping[str, Any],
             regimes: pd.DataFrame, spec: MLSpec = SPEC) -> dict[str, Any]:
    """The pre-registered verdicts V1-V6 and the overall Modul A verdict."""
    fund = hold[f"{MODEL_REG}|{SET_FUND}"]["ic"]
    fund_clf = hold[f"{MODEL_CLF}|{SET_FUND}"]["clf"]
    v1_checks = {
        "mean_ic_positive": fund["mean_ic"] > 0, "t_ge_crit": fund["t"] >= spec.t_critical,
        "perm_p_lt_alpha": perm.get(f"{MODEL_REG}|{SET_FUND}", {}).get("p_ic", 1.0) < spec.perm_alpha,
        "both_halves_positive": fund["ic_first_half"] > 0 and fund["ic_second_half"] > 0}
    inc, lin = paired["ALL_minus_CTRL"], paired["LGBM_minus_RIDGE"]
    v2_checks = {"diff_positive": inc["mean_diff"] > 0, "t_ge_crit": inc["t"] >= spec.t_critical}
    v3_checks = {"diff_positive": lin["mean_diff"] > 0, "t_ge_crit": lin["t"] >= spec.t_critical}
    net = strategy["net"]
    v4_checks = {"net_mean_positive": net["mean_bps"] > 0, "dsr_ge_threshold": net.get("dsr", 0.0) >= spec.dsr_threshold}
    v5_checks = {"auc_gt_half": fund_clf["auc"] > 0.5,
                 "perm_p_lt_alpha": perm.get(f"{MODEL_CLF}|{SET_FUND}", {}).get("p_auc", 1.0) < spec.perm_alpha}
    v6_pass = bool(regimes["pass"].any()) if "pass" in regimes else False
    out = {
        "V1_fundamental_information": {"checks": v1_checks, "pass": all(v1_checks.values())},
        "V2_incremental_over_controls": {"checks": v2_checks, "pass": all(v2_checks.values())},
        "V3_nonlinearity_over_ridge": {"checks": v3_checks, "pass": all(v3_checks.values())},
        "V4_tradeable_after_costs": {"checks": v4_checks, "pass": all(v4_checks.values())},
        "V5_classifier": {"checks": v5_checks, "pass": all(v5_checks.values())},
        "V6_regime_alpha": {"pass": v6_pass, "n_pass": int(regimes["pass"].sum()) if "pass" in regimes else 0},
    }
    out["MODUL_A"] = {"pass": out["V1_fundamental_information"]["pass"]
                      and out["V2_incremental_over_controls"]["pass"] and out["V4_tradeable_after_costs"]["pass"]}
    for value in out.values():
        if "checks" in value:
            value["checks"] = {k: bool(v) for k, v in value["checks"].items()}
        value["pass"] = bool(value["pass"])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------------------------------
COMBOS: Final[tuple[tuple[str, str], ...]] = tuple((m, s) for m in MODELS for s in SETS)
PERM_COMBOS: Final[tuple[tuple[str, str], ...]] = ((MODEL_REG, SET_FUND), (MODEL_CLF, SET_FUND),
                                                   (MODEL_REG, SET_ALL), (MODEL_CLF, SET_ALL))


def run_core(data: StudyData, spec: MLSpec = SPEC, *, n_permutations: int | None = None, shap_null: int | None = None,
             with_shap: bool = True, log: Callable[[str], None] = logger.info) -> dict[str, Any]:
    """DEV diagnostics, HOLD walk-forward, nulls, SHAP, regimes, strategy view and verdicts on ``data``."""
    t_start = time.time()
    p = data.panel
    result: dict[str, Any] = {"sample": {
        "rows": int(len(p)), "days": int(len(data.days)), "tickers": int(p["ticker"].nunique()),
        "dev": [str(data.dev[0].date()), str(data.dev[-1].date()), int(len(data.dev))],
        "hold": [str(data.hold[0].date()), str(data.hold[-1].date()), int(len(data.hold))],
        "target_mean_bps": float(p["y"].mean() * 1e4), "target_sd_bps": float(p["y"].std() * 1e4)}}
    # --- DEV diagnostics (both CV schemes) ---
    dev_results: dict[str, Any] = {}
    for scheme in ("pkf", "pgts"):
        folds, _, _ = dev_folds(data, scheme, spec)
        dev_results[scheme] = {"folds": [{"name": f.name, "train": int(len(f.train)), "test": int(len(f.test))}
                                         for f in folds]}
        for kind, feature_set in COMBOS:
            pred, _ = run_folds(data, folds, kind, feature_set, spec)
            dev_results[scheme][f"{kind}|{feature_set}"] = evaluate(pred, kind, spec)
        log(f"DEV {scheme} fertig ({time.time() - t_start:.0f} s)")
    result["dev"] = dev_results
    # --- HOLD walk-forward ---
    folds = hold_folds(data, spec)
    result["hold_folds"] = [{"name": f.name, "train": int(len(f.train)), "test": int(len(f.test)),
                             "test_first": str(pd.Timestamp(p["date"].iloc[f.test].min()).date()),
                             "test_last": str(pd.Timestamp(p["date"].iloc[f.test].max()).date()),
                             "train_last": str(pd.Timestamp(p["date"].iloc[f.train].max()).date())} for f in folds]
    hold: dict[str, Any] = {}
    ticker_group = {t: GROUP_OF_EXPOSURE[e] for t, e in zip(p["ticker"], p["exposure_name"])}
    preds: dict[str, pd.DataFrame] = {}
    ics: dict[str, pd.Series] = {}
    for kind, feature_set in COMBOS:
        pred, _ = run_folds(data, folds, kind, feature_set, spec)
        key = f"{kind}|{feature_set}"
        preds[key] = pred
        hold[key] = evaluate(pred, kind, spec)
        ics[key] = daily_ic(pred, min_names=spec.min_names_ic)
        group_of = pred["ticker"].map(ticker_group)
        hold[key]["per_group_ic"] = {grp: ic_summary(daily_ic(pred[group_of == grp], min_names=4), spec)["mean_ic"]
                                     for grp in GROUPS}
    result["hold"] = hold
    log(f"HOLD fertig ({time.time() - t_start:.0f} s)")
    paired = {
        "ALL_minus_CTRL": paired_ic_test(ics[f"{MODEL_REG}|{SET_ALL}"], ics[f"{MODEL_REG}|{SET_CTRL}"], spec),
        "FUND_minus_CTRL": paired_ic_test(ics[f"{MODEL_REG}|{SET_FUND}"], ics[f"{MODEL_REG}|{SET_CTRL}"], spec),
        "LGBM_minus_RIDGE": paired_ic_test(ics[f"{MODEL_REG}|{SET_ALL}"], ics[f"{MODEL_RIDGE}|{SET_ALL}"], spec),
        "LGBM_minus_RIDGE_FUND": paired_ic_test(ics[f"{MODEL_REG}|{SET_FUND}"], ics[f"{MODEL_RIDGE}|{SET_FUND}"],
                                                spec),
    }
    result["paired"] = paired
    # --- strategy view (informational; V4 on ALL regressor) ---
    strategies = {}
    for kind, feature_set in ((MODEL_REG, SET_ALL), (MODEL_REG, SET_FUND), (MODEL_REG, SET_CTRL),
                              (MODEL_CLF, SET_ALL), (MODEL_CLF, SET_FUND), (MODEL_RIDGE, SET_ALL)):
        view = strategy_view(preds[f"{kind}|{feature_set}"], p, spec)
        view.pop("_daily_net")
        strategies[f"{kind}|{feature_set}"] = view
    result["strategy"] = strategies
    # --- rotation null ---
    n_perm = spec.n_permutations if n_permutations is None else n_permutations
    perm_summary: dict[str, Any] = {}
    if n_perm > 0:
        null = permutation_null(data, spec, PERM_COMBOS, n_perm,
                                progress=lambda b, n: log(f"Rotation {b}/{n}") if b % 10 == 0 else None)
        for key, values in null.items():
            obs_ic = hold[key]["ic"]["mean_ic"]
            ic_null = [v["mean_ic"] for v in values]
            entry = {"n": len(values), "null_mean_ic": float(np.nanmean(ic_null)),
                     "null_q95_ic": float(np.nanquantile(ic_null, 0.95)), "p_ic": permutation_p(obs_ic, ic_null)}
            if key.startswith(MODEL_CLF):
                auc_null = [v["auc"] for v in values]
                entry.update(null_mean_auc=float(np.nanmean(auc_null)), null_q95_auc=float(np.nanquantile(auc_null,
                                                                                                           0.95)),
                             p_auc=permutation_p(hold[key]["clf"]["auc"], auc_null))
            perm_summary[key] = entry
        result["permutation_raw"] = null
    result["permutation"] = perm_summary
    log(f"Rotation-Null fertig ({time.time() - t_start:.0f} s)")
    # --- SHAP (DEV, purged k-fold, ALL) ---
    extra_regimes: list[tuple[str, str]] = []
    if with_shap:
        folds_pkf, _, _ = dev_folds(data, "pkf", spec)
        observed = shap_importance(data, folds_pkf, SET_ALL, spec, seed_offset=0, interactions=True)
        clf_obs = shap_importance(data, folds_pkf, SET_ALL, spec, seed_offset=0, interactions=False, kind=MODEL_CLF)
        n_null = spec.n_shap_null if shap_null is None else shap_null
        nulls = []
        for b, shift in enumerate(rotation_shifts(len(data.days), n_null, spec, seed=spec.seed + 7)):
            rotated = rotate_target(data, int(shift))
            nulls.append(shap_importance(data, folds_pkf, SET_ALL, spec, y=rotated, seed_offset=500 + b,
                                         interactions=True))
            if (b + 1) % 10 == 0:
                log(f"SHAP-Null {b + 1}/{n_null}")
        imp = null_importance_table(observed, nulls, spec) if nulls else pd.DataFrame(
            {"feature": observed["features"], "mean_abs_shap": observed["mean_abs"]})
        clf_imp = pd.DataFrame({"feature": clf_obs["features"], "mean_abs_shap": clf_obs["mean_abs"]}
                               ).sort_values("mean_abs_shap", ascending=False)
        inter = interaction_table(observed, nulls, spec, top=20)
        top_feats = list(imp["feature"].head(6))
        dependence = shap_dependence(data, observed["_rows"], observed["features"], top_feats)
        name, definition, info = shap_regime(observed, data, spec)
        extra_regimes.append((name, definition))
        result["shap"] = {"importance": imp.to_dict(orient="records"), "classifier_importance":
                          clf_imp.to_dict(orient="records"), "rank_stability": observed["rank_stability"],
                          "rank_stability_classifier": clf_obs["rank_stability"],
                          "interactions": inter.to_dict(orient="records"), "dependence": dependence,
                          "n_null": len(nulls), "shap_regime": {"name": name, "definition": definition, **info}}
        log(f"SHAP fertig ({time.time() - t_start:.0f} s)")
    # --- regimes (thresholds from DEV, tested on HOLD) ---
    dev_mask = p["date"].isin(data.dev).to_numpy()
    hold_mask = p["date"].isin(data.hold).to_numpy()
    masks = regime_masks(p, dev_mask, spec, extra_regimes)
    reg_table = regime_tests(p, dev_mask, hold_mask, masks, spec)
    model_ic = {}
    pred_all = preds[f"{MODEL_REG}|{SET_ALL}"].merge(
        p[["date", "ticker"]].assign(_row=np.arange(len(p))), on=["date", "ticker"], how="left")
    for name, reg in masks.items():
        in_reg = reg["mask"][pred_all["_row"].to_numpy()]
        model_ic[name] = ic_summary(daily_ic(pred_all[in_reg], min_names=spec.min_names_ic), spec)
    result["regimes"] = {"definitions": {k: {"definition": v["definition"], "thresholds": v["thresholds"],
                                             "dev_rows": int((v["mask"] & dev_mask).sum()),
                                             "hold_rows": int((v["mask"] & hold_mask).sum())}
                                         for k, v in masks.items()},
                         "tests": reg_table.to_dict(orient="records"), "model_ic_in_regime": model_ic}
    result["verdicts"] = verdicts(hold, perm_summary, paired, strategies[f"{MODEL_REG}|{SET_ALL}"], reg_table, spec)
    result["runtime_s"] = round(time.time() - t_start, 1)
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic targets (before the freeze): plumbing and power
# ---------------------------------------------------------------------------------------------------------------------
def synthetic_effect(panel: pd.DataFrame) -> np.ndarray:
    """A non-linear, regime-type signal from real fundamental features (standardised to unit variance):
    high spread volatility × cold anomaly, plus a saturating cross-zone term - NaN inputs contribute 0."""
    gk = panel["css_gk_rel20"].to_numpy(float)
    temp = panel["temp_anom_5d"].to_numpy(float)
    xz = panel["xz_diff_z60"].to_numpy(float)
    med = np.nanmedian(gk)
    part1 = np.where(np.isfinite(gk) & np.isfinite(temp), (gk > med) * np.clip(-temp / 3.0, -1.0, 1.0), 0.0)
    part2 = np.where(np.isfinite(xz), 0.5 * np.tanh(xz / 2.0), 0.0)
    g = part1 + part2
    return (g - g.mean()) / g.std()


def synthetic_target(panel: pd.DataFrame, seed: int, effect_ic: float = 0.0, sd: float = 0.0132) -> np.ndarray:
    """Synthetic excess return: fat-tailed noise (t, 4 df) with a common daily factor, plus ``effect_ic`` × the
    non-linear signal scaled so that corr(signal, target) ≈ ``effect_ic``. Uses no real return."""
    rng = np.random.default_rng(seed)
    n = len(panel)
    noise = rng.standard_t(4, size=n) / math.sqrt(2.0)
    days = pd.factorize(panel["date"])[0]
    common = rng.standard_t(4, size=days.max() + 1)[days] / math.sqrt(2.0)
    base = (0.9 * noise + 0.435 * common)
    base = base / base.std()
    if effect_ic != 0.0:
        g = synthetic_effect(panel)
        scale = effect_ic / math.sqrt(max(1.0 - effect_ic ** 2, 1e-9))
        base = base + scale * g
        base = base / base.std()
    return sd * base


def synthetic_data(panel: pd.DataFrame, seed: int, effect_ic: float, spec: MLSpec = SPEC) -> StudyData:
    """Study data on the real features with a synthetic target (real target columns removed)."""
    p = panel.copy()
    mask = np.isfinite(p[spec.target].to_numpy(float))
    p = p[mask].reset_index(drop=True)
    for column in ("y_sector", "y_market", "r_stock", "r_sector", "r_market"):
        p[column] = np.nan
    p["y_synthetic"] = synthetic_target(p, seed, effect_ic)
    p["r_stock"] = p["y_synthetic"]
    return study_data(p, spec, target="y_synthetic")


def power_check(panel: pd.DataFrame, seeds: int, spec: MLSpec = SPEC, effects: Sequence[float] = (0.0, 0.02, 0.04),
                log: Callable[[str], None] = logger.info) -> dict[str, Any]:
    """HOLD-only rule check on synthetic targets: V1 (t-part, no permutation), V2, V3 pass rates per effect size."""
    out: dict[str, Any] = {}
    for effect in effects:
        rows = []
        for s in range(seeds):
            data = synthetic_data(panel, spec.seed + 10_000 + s, effect, spec)
            folds = hold_folds(data, spec)
            ics = {}
            for kind, feature_set in ((MODEL_REG, SET_FUND), (MODEL_REG, SET_CTRL), (MODEL_REG, SET_ALL),
                                      (MODEL_RIDGE, SET_ALL)):
                pred, _ = run_folds(data, folds, kind, feature_set, spec, seed_offset=s)
                ics[f"{kind}|{feature_set}"] = daily_ic(pred, min_names=spec.min_names_ic)
            fund = ic_summary(ics[f"{MODEL_REG}|{SET_FUND}"], spec)
            inc = paired_ic_test(ics[f"{MODEL_REG}|{SET_ALL}"], ics[f"{MODEL_REG}|{SET_CTRL}"], spec)
            lin = paired_ic_test(ics[f"{MODEL_REG}|{SET_ALL}"], ics[f"{MODEL_RIDGE}|{SET_ALL}"], spec)
            rows.append({"seed": s, "fund_ic": fund["mean_ic"], "fund_t": fund["t"],
                         "v1_t_part": bool(fund["mean_ic"] > 0 and fund["t"] >= spec.t_critical
                                           and fund["ic_first_half"] > 0 and fund["ic_second_half"] > 0),
                         "inc_t": inc["t"], "v2": bool(inc["mean_diff"] > 0 and inc["t"] >= spec.t_critical),
                         "lin_t": lin["t"], "v3": bool(lin["mean_diff"] > 0 and lin["t"] >= spec.t_critical)})
            log(f"power effect {effect} seed {s}: IC {fund['mean_ic']:.4f} t {fund['t']:.2f}")
        frame = pd.DataFrame(rows)
        out[f"effect_{effect}"] = {"rows": rows, "v1_rate": float(frame["v1_t_part"].mean()),
                                   "v2_rate": float(frame["v2"].mean()), "v3_rate": float(frame["v3"].mean()),
                                   "mean_fund_ic": float(frame["fund_ic"].mean())}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not math.isfinite(v) else round(v, 8)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    return value


def summary_to_json(result: Mapping[str, Any], spec: MLSpec, meta: Mapping[str, Any]) -> dict[str, Any]:
    return _jsonable({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": meta.get("code_commit"), "spec": asdict(spec), "spec_sha256": spec.sha256(),
        "feature_manifest": meta.get("feature_manifest"), "preflight": meta.get("preflight"),
        "trial_log_touched": False, **result})


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    if isinstance(value, bool):
        return "✅" if value else "❌"
    if isinstance(value, (int, np.integer)):
        return f"{int(value)}"
    return f"{float(value):+.{digits}f}".replace("-", "−")


def _md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _manual_block(existing: str | None) -> str:
    if existing and MANUAL_BEGIN in existing and MANUAL_END in existing:
        return existing[existing.index(MANUAL_BEGIN):existing.index(MANUAL_END) + len(MANUAL_END)]
    return (f"{MANUAL_BEGIN}\n## 0. Befund (von Hand)\n\n_Wird nach dem einzigen realen Lauf von Hand ergänzt._\n"
            f"{MANUAL_END}")


def render_markdown(summary: Mapping[str, Any], existing: str | None = None) -> str:
    """The generated report (only the MANUAL block is hand-written and survives regeneration)."""
    s = summary
    spec = s["spec"]
    L: list[str] = []
    L.append("# Modul A: Multi-Factor Feature Store & LightGBM Regime Engine (T+1 Überrendite EUR-Versorger)\n")
    L.append(f"Erzeugt {s['generated_at_utc']} von `src/analysis/ml_alpha_engine.py` · Code-Commit "
             f"`{str(s.get('code_commit'))[:10]}` · Spezifikation `{spec['version']}` (SHA-256 "
             f"`{s['spec_sha256'][:16]}`) · Feature-Store `{s['feature_manifest']['config']['version']}` "
             f"(SHA-256 `{s['feature_manifest']['config_sha256'][:16]}`).\n")
    L.append("**Explorative Dev-Messung, kein DSR-Trial:** 2018-2026 liegt im verbrauchten Holdout des EUR-Sleeves "
             "(§4d). Spezifikation, Hyperparameter (kein Tuning), CV-Design, Regime und Urteilsregel vor dem ersten "
             "Fit auf der echten Zielgröße committet; `data/dsr_trial_log.json` unverändert. Tabellen generiert "
             "(`data/fundamental/ml_summary.json`); nur Abschnitt 0 ist von Hand geschrieben.\n")
    L.append(_manual_block(existing) + "\n")
    sample = s["sample"]
    L.append("## 1. Stichprobe und Protokoll\n")
    L.append(_md_table(["Baustein", "Festlegung"], [
        ["Panel", f"{sample['rows']} Zeilen (Titel × Signaltag), {sample['tickers']} Titel, {sample['days']} Tage"],
        ["Ziel", f"`{spec['target']}` = Rendite Schluss T → Schluss T+1 minus EXH9.DE (Ø {sample['target_mean_bps']:.2f}"
                 f" bps, SD {sample['target_sd_bps']:.1f} bps); Label = 1{{y > 0}}"],
        ["DEV", f"{sample['dev'][0]} → {sample['dev'][1]} ({sample['dev'][2]} Tage): Purged K-Fold "
                f"(k = {spec['dev_folds']}, Embargo {spec['embargo_days']}) und Purged Group TS Split"],
        ["HOLD", f"{sample['hold'][0]} → {sample['hold'][1]} ({sample['hold'][2]} Tage): Walk-Forward in "
                 f"{spec['hold_blocks']} Blöcken, Lücke {spec['wf_gap_days']} Handelstage - **Urteil nur hier**"],
        ["Modelle", "LightGBM Regressor/Classifier (feste Parameter, kein Early Stopping), Ridge-Baseline"],
        ["Feature-Sets", "FUND (Fundamentaldaten), CTRL (Aktien-Kontrollen), ALL"],
        ["Null", f"Rotation der Zielmatrix, {spec['n_permutations']} Neuschätzungen (HOLD), "
                 f"{spec['n_shap_null']} für SHAP (DEV)"],
        ["Kosten", f"Spread {spec['spread_bps']:.0f} bps + Kommission {spec['commission_bps']:.0f} bps je Rundreise "
                   f"+ FTT auf Käufe; Regime-Trades zusätzlich ETF-Bein {spec['etf_leg_bps']:.0f} bps"],
    ]) + "\n")
    L.append("## 2. HOLD Walk-Forward (Out-of-Sample, bindend)\n")
    rows = []
    for key, value in s["hold"].items():
        ic = value["ic"]
        perm = s["permutation"].get(key, {})
        clf = value.get("clf", {})
        rows.append([key.replace("|", " · "), _fmt(ic["mean_ic"], 4), _fmt(ic["t"], 2), _fmt(perm.get("p_ic"), 3),
                     _fmt(ic["ic_first_half"], 4), _fmt(ic["ic_second_half"], 4),
                     _fmt(clf.get("auc"), 4) if clf else "–", _fmt(perm.get("p_auc"), 3) if clf else "–",
                     _fmt(clf.get("logloss_skill"), 4) if clf else "–", int(ic["n_days"])])
    L.append(_md_table(["Modell · Set", "Ø IC", "t", "p_perm", "IC 1. Hälfte", "IC 2. Hälfte", "AUC", "p_perm AUC",
                        "LogLoss-Skill", "Tage"], rows) + "\n")
    prow = [[k, _fmt(v["mean_diff"], 4), _fmt(v["t"], 2), _fmt(v["p"], 3), int(v["n_days"])]
            for k, v in s["paired"].items()]
    L.append("Gepaarte Tagesdifferenzen der IC:\n")
    L.append(_md_table(["Vergleich", "Ø Differenz", "t", "p", "Tage"], prow) + "\n")
    L.append("## 3. DEV-Diagnostik (beide CV-Schemata)\n")
    rows = []
    for scheme in ("pkf", "pgts"):
        for key, value in s["dev"][scheme].items():
            if key == "folds":
                continue
            clf = value.get("clf", {})
            rows.append([scheme, key.replace("|", " · "), _fmt(value["ic"]["mean_ic"], 4), _fmt(value["ic"]["t"], 2),
                         _fmt(clf.get("auc"), 4) if clf else "–"])
    L.append(_md_table(["Schema", "Modell · Set", "Ø IC", "t", "AUC"], rows) + "\n")
    if "shap" in s:
        sh = s["shap"]
        L.append(f"## 4. SHAP (DEV, Purged K-Fold, ALL-Regressor) gegen {sh['n_null']} Null-Importances\n")
        L.append(f"Rangstabilität über die Folds (mittlere paarweise Spearman-Korrelation): "
                 f"{_fmt(sh['rank_stability'], 3)} (Classifier {_fmt(sh['rank_stability_classifier'], 3)}).\n")
        rows = [[r["feature"], r.get("family", ""), f"{r['mean_abs_shap'] * 1e4:.3f}",
                 f"{r['null_mean'] * 1e4:.3f}" if r.get("null_mean") is not None else "–",
                 _fmt(r.get("ratio_to_null_mean"), 2), _fmt(r.get("p_null"), 3), _fmt(r.get("p_fwer"), 3),
                 "✅" if r.get("informative") else "❌"] for r in sh["importance"]]
        L.append(_md_table(["Feature", "Familie", "Ø |SHAP| (bps)", "Null-Ø (bps)", "Verhältnis", "p marginal",
                            "p FWER (max-stat)", "informativ"], rows) + "\n")
        rows = [[r["f1"], r["f2"], f"{r['mean_abs_interaction'] * 1e4:.4f}", _fmt(r.get("ratio_to_null_mean"), 2),
                 _fmt(r.get("p_null"), 3), _fmt(r.get("p_fwer"), 3), "✅" if r.get("informative") else "❌"]
                for r in sh["interactions"]]
        L.append("Stärkste SHAP-Interaktionen (Ø |φ_ij| × 2, FWER über alle 666 Paare):\n")
        L.append(_md_table(["Feature 1", "Feature 2", "Ø |Interaktion| (bps)", "Verhältnis zu Null-Ø", "p marginal",
                            "p FWER", "informativ"], rows) + "\n")
        L.append("SHAP-Abhängigkeit der Top-Features (Ø SHAP je Dezil, bps):\n")
        for name, table in sh["dependence"].items():
            cells = " · ".join(f"{b['mean_x']:.2f}: {b['mean_shap'] * 1e4:+.2f}" for b in table)
            L.append(f"- `{name}`: {cells}")
        L.append("")
    L.append("## 5. Regime-Subsets (Schwellen aus DEV, Test auf HOLD)\n")
    defs = s["regimes"]["definitions"]
    rows = [[k, f"`{v['definition']}`", v["dev_rows"], v["hold_rows"],
             _fmt(s["regimes"]["model_ic_in_regime"][k]["mean_ic"], 4),
             _fmt(s["regimes"]["model_ic_in_regime"][k]["t"], 2)] for k, v in defs.items()]
    L.append(_md_table(["Regime", "Definition", "DEV-Zeilen", "HOLD-Zeilen", "Modell-IC im Regime", "t"], rows) + "\n")
    rows = []
    for r in s["regimes"]["tests"]:
        if not r.get("testable"):
            rows.append([r["regime"], r["group"], r["dev_rows"], r["hold_rows"], "–", "–", "–", "–", "–", "–", "–"])
            continue
        rows.append([r["regime"], r["group"], r["dev_rows"], r["hold_rows"], "long" if r["direction"] > 0 else "short",
                     _fmt(r["hold_signed_bps"], 1), _fmt(r["t"], 2), _fmt(r["p_bh"], 3), _fmt(r["net_bps"], 1),
                     f"{_fmt(r['first_half_bps'], 1)} / {_fmt(r['second_half_bps'], 1)}", "✅" if r["pass"] else "❌"])
    L.append(_md_table(["Regime", "Gruppe", "DEV", "HOLD", "Richtung (DEV)", "HOLD signiert (bps)", "t", "p_BH",
                        "netto (bps)", "Hälften", "PASS"], rows) + "\n")
    L.append("## 6. Strategie-Sicht (informativ; V4 auf ALL-Regressor)\n")
    rows = []
    for key, v in s["strategy"].items():
        rows.append([key.replace("|", " · "), _fmt(v["gross"]["mean_bps"], 2), _fmt(v["gross"]["sharpe_ann"], 2),
                     _fmt(v["net"]["mean_bps"], 2), _fmt(v["net"]["sharpe_ann"], 2), _fmt(v["net"].get("dsr"), 3),
                     _fmt(v["mean_turnover"], 2), _fmt(v["break_even_round_trip_bps"], 1)])
    L.append(_md_table(["Modell · Set", "brutto Ø (bps/Tag)", "brutto Sharpe", "netto Ø (bps/Tag)", "netto Sharpe",
                        f"DSR (N = {spec['dsr_reference_trials']})", "Ø Umschlag", "Break-even Rundreise (bps)"],
                       rows) + "\n")
    L.append("## 7. Urteile (vorab registriert)\n")
    rows = []
    for key, v in s["verdicts"].items():
        checks = ", ".join(f"{k} {'✅' if ok else '❌'}" for k, ok in v.get("checks", {}).items())
        if key == "MODUL_A":
            checks = "V1 ∧ V2 ∧ V4"
        rows.append([key, "✅ PASS" if v["pass"] else "❌ FAIL", checks or f"n_pass {v.get('n_pass', 0)}"])
    L.append(_md_table(["Urteil", "Ergebnis", "Kriterien"], rows) + "\n")
    L.append("## 8. Reproduktion\n")
    L.append("```bash\n"
             "docker compose --profile research run --rm bot-research python3 -m src.data.weather_fetcher --verify\n"
             "docker compose --profile research run --rm bot-research python3 -m src.data.benchmark_fetcher --verify\n"
             "docker compose --profile research run --rm bot-research python3 -m src.features.feature_store --leak-check\n"
             "docker compose --profile research run --rm bot-research python3 -m src.analysis.ml_alpha_engine\n"
             "docker compose --profile research run --rm bot-research python3 -m pytest -q "
             "tests/test_weather_benchmark_fetchers.py tests/test_feature_store.py tests/test_ml_alpha_engine.py\n```\n")
    return "\n".join(L)


def write_outputs(summary: Mapping[str, Any], json_path: Path = SUMMARY_PATH, md_path: Path = REPORT_PATH) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    existing = md_path.read_text(encoding="utf-8") if md_path.exists() else None
    md_path.write_text(render_markdown(summary, existing), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modul A - LightGBM regime engine on the feature store.")
    parser.add_argument("--plumbing", type=int, default=0, help="N synthetic noise targets (no real returns)")
    parser.add_argument("--power-check", type=int, default=0, help="seeds per effect size (synthetic)")
    parser.add_argument("--effects", type=float, nargs="+", default=[0.0, 0.02, 0.04, 0.08],
                        help="row-level corr(signal, target) of the power check")
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--permutations", type=int, default=None, help="override (plumbing only)")
    parser.add_argument("--shap-null", type=int, default=None, help="override (plumbing only)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    panel = load_feature_panel(FEATURE_DIR)
    manifest = read_feature_manifest(FEATURE_DIR)
    feature_meta = {"config": manifest["config"], "config_sha256": manifest["config_sha256"],
                    "files": manifest["files"]}
    if SPEC.feature_config_sha256 != manifest["config_sha256"]:
        raise MLStudyError("Feature-Store-Konfiguration ≠ eingefrorene Spezifikation.")
    if args.plumbing or args.power_check:
        preflight: dict[str, Any] = {"spec_sha256": SPEC.sha256(), "generated_at_utc":
                                     datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if args.plumbing:
            runs = []
            for s in range(args.plumbing):
                data = synthetic_data(panel, SPEC.seed + s, 0.0)
                res = run_core(data, SPEC, n_permutations=args.permutations if args.permutations is not None else 19,
                               shap_null=args.shap_null if args.shap_null is not None else 5)
                runs.append({"seed": s, "verdicts": res["verdicts"],
                             "hold_fund_ic": res["hold"][f"{MODEL_REG}|{SET_FUND}"]["ic"],
                             "hold_all_ic": res["hold"][f"{MODEL_REG}|{SET_ALL}"]["ic"],
                             "permutation": res["permutation"],
                             "informative_features": [r["feature"] for r in res["shap"]["importance"]
                                                      if r.get("informative")],
                             "regime_pass": int(pd.DataFrame(res["regimes"]["tests"])["pass"].sum()),
                             "runtime_s": res["runtime_s"]})
                logger.info("Plumbing %d: %s", s, json.dumps(_jsonable(runs[-1]["verdicts"])))
            preflight["plumbing"] = runs
        if args.power_check:
            preflight["power_check"] = power_check(panel, args.power_check, effects=tuple(args.effects))
        if not args.no_write:
            existing = json.loads(PREFLIGHT_PATH.read_text()) if PREFLIGHT_PATH.exists() else {}
            existing.update(_jsonable(preflight))
            PREFLIGHT_PATH.write_text(json.dumps(existing, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(_jsonable({k: v for k, v in preflight.items() if k != "plumbing"}), indent=1)[:4000])
        return 0
    data = study_data(panel, SPEC)
    result = run_core(data, SPEC)
    secondary = study_data(panel, SPEC, target=SPEC.secondary_target)
    sec_folds = hold_folds(secondary, SPEC)
    pred, _ = run_folds(secondary, sec_folds, MODEL_REG, SET_ALL, SPEC)
    result["secondary_target"] = {"target": SPEC.secondary_target, "lgbm_reg|ALL": evaluate(pred, MODEL_REG, SPEC)}
    meta = {"code_commit": read_git_commit(), "feature_manifest": feature_meta,
            "preflight": json.loads(PREFLIGHT_PATH.read_text()) if PREFLIGHT_PATH.exists() else None}
    summary = summary_to_json(result, SPEC, meta)
    if not args.no_write:
        write_outputs(summary)
    print(json.dumps(summary["verdicts"], indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
