"""Modul A - LightGBM regime engine (src/analysis/ml_alpha_engine.py).

Offline and synthetic only: the panel is generated here (random features on the registered schema, synthetic targets),
so the suite never fits a model on a real return. ``test_specification_is_frozen`` pins the SHA-256 of the
specification committed before the first fit on the real target (blind protocol, as §4g-§4k).
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis import ml_alpha_engine as ml
from src.analysis.cost_model import DEFAULT_TAX_MODEL
from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.power_zone_mapping import assignment_for
from src.features import feature_store as fs

MODULE_PATH = Path(ml.__file__)
FROZEN_SPEC_SHA256 = "709d70e1463182794cfa3afdff6933bdff2b1041e5834306d6ddae33c77c07e8"  # frozen 2026-09-29
TICKERS = [m.ticker for m in EU_UTILITY_UNIVERSE][:12]
SMALL = dataclasses.replace(
    ml.SPEC, lgbm_params=(("n_estimators", 60), ("learning_rate", 0.1), ("num_leaves", 7), ("max_depth", 3),
                          ("min_child_samples", 30), ("subsample", 0.8), ("subsample_freq", 1),
                          ("colsample_bytree", 0.8), ("reg_lambda", 1.0), ("n_jobs", 1), ("deterministic", True),
                          ("force_row_wise", True), ("verbose", -1)),
    dev_folds=3, hold_blocks=2, embargo_days=5, wf_gap_days=6, n_permutations=4, n_shap_null=3,
    interaction_rows=80, regime_min_rows=10, regime_min_dates=5)


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic panel
# ---------------------------------------------------------------------------------------------------------------------
def tiny_panel(n_days: int = 700, effect: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Panel on the registered schema: N(0, 1) features, exposure from the registry, next-day exit; target =
    noise (+ ``effect`` × an XOR-type interaction of ``css_gk_rel20`` and ``temp_anom_5d`` that a linear model
    cannot see)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=n_days + 1)
    rows = []
    for i, day in enumerate(days[:-1]):
        for ticker in TICKERS:
            a = assignment_for(ticker)
            rows.append({"date": day, "ticker": ticker, "zone": a.zone, "exposure_name": a.exposure,
                         "exit_day": days[i + 1]})
    p = pd.DataFrame(rows)
    for name in fs.FEATURE_NAMES:
        p[name] = rng.normal(0.0, 1.0, len(p))
    p["exposure"] = p["exposure_name"].map(fs.EXPOSURE_CODES)
    signal = np.sign(p["css_gk_rel20"].to_numpy()) * np.sign(p["temp_anom_5d"].to_numpy())
    y = 0.01 * rng.standard_normal(len(p)) + effect * 0.01 * signal
    p["y_sector"] = y
    p["y_market"] = y + 0.001 * rng.standard_normal(len(p))
    p["r_stock"] = y + 0.002 * rng.standard_normal(len(p))
    return p


@pytest.fixture(scope="module")
def null_data() -> ml.StudyData:
    return ml.study_data(tiny_panel(seed=1), SMALL)


@pytest.fixture(scope="module")
def effect_data() -> ml.StudyData:
    return ml.study_data(tiny_panel(effect=0.6, seed=2), SMALL)


# ---------------------------------------------------------------------------------------------------------------------
# Specification and isolation
# ---------------------------------------------------------------------------------------------------------------------
def test_specification_is_frozen() -> None:
    assert ml.SPEC.sha256() == FROZEN_SPEC_SHA256
    assert ml.SPEC.feature_config_sha256 == fs.CONFIG.sha256()


def test_spec_rejects_tuning_and_invalid_regimes() -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(ml.SPEC, lgbm_params=ml.SPEC.lgbm_params + (("early_stopping_rounds", 20),))
    with pytest.raises(ValueError):
        dataclasses.replace(ml.SPEC, regimes=(("x", "no_such_feature >= q0.5"),))
    with pytest.raises(ValueError):
        dataclasses.replace(ml.SPEC, wf_gap_days=5)                   # < label horizon + embargo
    assert ml.parse_regime("a >= q0.67 & b <= abs-1.5") == [("a", ">=", ("q", 0.67)), ("b", "<=", ("abs", -1.5))]


def _code_strings(tree: ast.AST) -> list[str]:
    """String constants of the module that are not docstrings."""
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in docstrings]


def test_module_isolation() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not names & {"register_trial", "DSR_TRIAL_LOG_PATH", "TRIAL_LOG_PATH", "KFold", "train_test_split",
                        "ShuffleSplit", "cross_val_score"}
    assert not any(s.strip().endswith("dsr_trial_log.json") for s in _code_strings(tree))   # no path to the log
    keywords = {k.arg for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords}
    assert not keywords & {"shuffle", "early_stopping_rounds", "eval_set", "callbacks"}


# ---------------------------------------------------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------------------------------------------------
def _label_panel(n_days: int = 120, horizon: int = 3) -> pd.DataFrame:
    days = pd.bdate_range("2020-01-01", periods=n_days + horizon)
    rows = [{"date": days[i], "exit_day": days[i + horizon], "ticker": t} for i in range(n_days) for t in "AB"]
    return pd.DataFrame(rows)


def test_purged_kfold_purges_and_embargoes() -> None:
    p = _label_panel(horizon=3)
    folds = list(ml.PurgedKFold(4, embargo_days=5).split(p["date"], p["exit_day"]))
    assert len(folds) == 4
    assert np.array_equal(np.sort(np.concatenate([f.test for f in folds])), np.arange(len(p)))
    days = pd.DatetimeIndex(sorted(p["date"].unique()))
    for fold in folds:
        ml.check_fold(fold, p["date"], p["exit_day"], 5, days)
        test_days = p["date"].iloc[fold.test]
        t0, t1 = test_days.min(), test_days.max()
        train = p.iloc[fold.train]
        assert not ((train["exit_day"] >= t0) & (train["date"] <= t1)).any()      # purged
        pos = days.get_loc(t1)
        embargo = days[pos + 1:pos + 6]
        assert not train["date"].isin(embargo).any()                             # embargoed
        for day, g in p.groupby("date"):
            idx = g.index.to_numpy()
            assert np.isin(idx, fold.test).all() or not np.isin(idx, fold.test).any()   # a date never straddles
    middle = folds[1]
    assert (p["date"].iloc[middle.train] > p["date"].iloc[middle.test].max()).any()  # trains on both sides


def test_unpurged_split_is_rejected() -> None:
    p = _label_panel(horizon=3)
    d = p["date"].to_numpy()
    cut = np.unique(d)[60]
    naive = ml.Fold("naive", np.flatnonzero(d < cut), np.flatnonzero(d >= cut))
    with pytest.raises(ml.MLStudyError):
        ml.check_fold(naive, p["date"], p["exit_day"])
    overlap = ml.Fold("overlap", np.arange(0, 10), np.arange(5, 20))
    with pytest.raises(ml.MLStudyError):
        ml.check_fold(overlap, p["date"], p["exit_day"])


def test_purged_group_time_series_split_trains_on_the_past_only() -> None:
    p = _label_panel(horizon=1)
    folds = list(ml.PurgedGroupTimeSeriesSplit(3, gap_days=6).split(p["date"], p["exit_day"]))
    assert len(folds) == 3
    days = pd.DatetimeIndex(sorted(p["date"].unique()))
    previous_train = 0
    for fold in folds:
        ml.check_fold(fold, p["date"], p["exit_day"])
        t0 = p["date"].iloc[fold.test].min()
        last_train = p["date"].iloc[fold.train].max()
        assert days.get_loc(t0) - days.get_loc(last_train) == 7                   # 6 empty days between
        assert len(fold.train) > previous_train                                   # expanding
        previous_train = len(fold.train)


def test_dev_hold_split_and_hold_walk_forward(null_data: ml.StudyData) -> None:
    dev, hold = null_data.dev, null_data.hold
    assert dev.max() < hold.min()
    gap = null_data.days.get_loc(hold.min()) - null_data.days.get_loc(dev.max()) - 1
    assert gap == SMALL.embargo_days
    folds = ml.hold_folds(null_data, SMALL)
    assert len(folds) == SMALL.hold_blocks
    p = null_data.panel
    for fold in folds:
        test_first = p["date"].iloc[fold.test].min()
        assert p["date"].iloc[fold.test].isin(hold).all()
        assert (p["exit_day"].iloc[fold.train] < test_first).all()
        pos = null_data.days.get_loc(test_first)
        assert p["date"].iloc[fold.train].max() == null_data.days[pos - SMALL.wf_gap_days - 1]
    assert len(folds[1].train) > len(folds[0].train)


# ---------------------------------------------------------------------------------------------------------------------
# Metrics, nulls
# ---------------------------------------------------------------------------------------------------------------------
def test_daily_ic_matches_scipy() -> None:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"date": np.repeat(pd.bdate_range("2021-01-01", periods=5), 10),
                          "pred": rng.normal(size=50), "y": rng.normal(size=50)})
    frame.loc[3, "pred"] = frame.loc[4, "pred"]          # tie
    ic = ml.daily_ic(frame, min_names=8)
    for day, g in frame.groupby("date"):
        assert ic.loc[day] == pytest.approx(stats.spearmanr(g["pred"], g["y"]).statistic)
    assert ml.daily_ic(frame.iloc[:7], min_names=8).empty


def test_auc_matches_pairwise_definition() -> None:
    rng = np.random.default_rng(4)
    s, lab = rng.normal(size=60).round(1), rng.random(60) > 0.4
    pos, neg = s[lab], s[~lab]
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    assert ml.auc(s, lab) == pytest.approx(brute)


def test_rotation_preserves_matrix_and_breaks_alignment(null_data: ml.StudyData) -> None:
    y = null_data.panel["y"].to_numpy()
    assert np.array_equal(ml.rotate_target(null_data, 0), y)
    r = ml.rotate_target(null_data, 37)
    p = null_data.panel
    wide = p.pivot(index="date", columns="ticker", values="y")
    rolled = p.assign(r=r).pivot(index="date", columns="ticker", values="r")
    assert np.allclose(rolled.to_numpy(), np.roll(wide.to_numpy(), 37, axis=0))
    assert np.allclose(np.sort(r), np.sort(y))
    shifts = ml.rotation_shifts(len(null_data.days), 200, SMALL)
    assert shifts.min() >= SMALL.min_rotation_days and shifts.max() <= len(null_data.days) - SMALL.min_rotation_days


def test_permutation_and_max_statistic_p() -> None:
    assert ml.permutation_p(0.5, [0.1, 0.2, 0.6, np.nan]) == pytest.approx(2 / 4)
    rng = np.random.default_rng(5)
    null = rng.gamma(5.0, 1.0, size=(50, 20)) * np.linspace(1, 3, 20)       # feature-specific scale
    obs = null.mean(axis=0).copy()
    obs[7] *= 3.0
    obs[3] = null[:, 3].max() * 1.01                                          # marginally "significant" only
    ratio, marginal, fwer = ml.max_statistic_p(obs, null)
    assert fwer[7] < 0.05 and marginal[7] < 0.05
    assert marginal[3] < 0.05 and fwer[3] > 0.05                                # the family-wise rule keeps it out
    assert np.nanmin(np.delete(fwer, [3, 7])) > 0.3
    assert ratio[7] == pytest.approx(3.0)


def test_ic_summary_uses_the_registered_standard_error() -> None:
    rng = np.random.default_rng(8)
    n = 400
    ic = pd.Series(0.01 + 0.05 * (-1.0) ** np.arange(n) + rng.normal(0, 0.01, n),
                   index=pd.bdate_range("2022-01-03", periods=n))
    summary = ml.ic_summary(ic, SMALL)
    ref = stats.ttest_1samp(ic.to_numpy(), 0.0)                                # iid SE dominates (negative ACF)
    assert summary["t"] == pytest.approx(ref.statistic, rel=1e-9)
    assert summary["p"] == pytest.approx(ref.pvalue, rel=1e-6)
    trending = pd.Series(np.cumsum(rng.normal(0, 0.01, n)) * 0.1 + 0.002, index=ic.index)
    t_iid = stats.ttest_1samp(trending.to_numpy(), 0.0).statistic
    assert abs(ml.ic_summary(trending, SMALL)["t"]) < abs(t_iid)             # Newey-West widens with positive ACF


# ---------------------------------------------------------------------------------------------------------------------
# Models: recovery of a non-linear effect, null behaviour
# ---------------------------------------------------------------------------------------------------------------------
def test_injected_interaction_is_recovered_and_linear_model_misses_it(effect_data: ml.StudyData) -> None:
    folds = ml.hold_folds(effect_data, SMALL)
    lgbm, _ = ml.run_folds(effect_data, folds, ml.MODEL_REG, fs.SET_FUND, SMALL)
    ridge, _ = ml.run_folds(effect_data, folds, ml.MODEL_RIDGE, fs.SET_FUND, SMALL)
    ic_l = ml.ic_summary(ml.daily_ic(lgbm, min_names=8), SMALL)
    ic_r = ml.ic_summary(ml.daily_ic(ridge, min_names=8), SMALL)
    assert ic_l["mean_ic"] > 0.15 and ic_l["t"] > 5
    assert abs(ic_r["mean_ic"]) < 0.05
    ctrl, _ = ml.run_folds(effect_data, folds, ml.MODEL_REG, fs.SET_CTRL, SMALL)
    paired = ml.paired_ic_test(ml.daily_ic(lgbm, min_names=8), ml.daily_ic(ctrl, min_names=8), SMALL)
    assert paired["mean_diff"] > 0.1 and paired["t"] > 5


def test_null_target_has_no_signal(null_data: ml.StudyData) -> None:
    folds = ml.hold_folds(null_data, SMALL)
    pred, _ = ml.run_folds(null_data, folds, ml.MODEL_REG, fs.SET_ALL, SMALL)
    summary = ml.ic_summary(ml.daily_ic(pred, min_names=8), SMALL)
    assert abs(summary["t"]) < 2.5
    clf, _ = ml.run_folds(null_data, folds, ml.MODEL_CLF, fs.SET_ALL, SMALL)
    assert abs(ml.classifier_summary(clf["pred"].to_numpy(), clf["y"].to_numpy())["auc"] - 0.5) < 0.03


def test_regressor_winsorises_only_the_training_target(null_data: ml.StudyData) -> None:
    p = null_data.panel
    y = p["y"].to_numpy().copy()
    y[:5] = 5.0                                               # absurd outliers in the training fold
    model = ml.fit_model(ml.MODEL_REG, p, y, fs.FEATURE_SETS[fs.SET_FUND], SMALL, seed=1)
    assert np.abs(model.predict(p)).max() < 0.1


def test_shap_values_sum_to_prediction(effect_data: ml.StudyData) -> None:
    p = effect_data.panel
    model = ml.fit_model(ml.MODEL_REG, p, p["y"].to_numpy(), fs.FEATURE_SETS[fs.SET_ALL], SMALL, seed=1)
    contrib = model.model.predict(p[list(model.features)].iloc[:50], pred_contrib=True)
    assert np.allclose(contrib.sum(axis=1), model.predict(p.iloc[:50]))
    assert ml.shap_values(model, p.iloc[:50]).shape == (50, len(fs.FEATURE_SETS[fs.SET_ALL]))


# ---------------------------------------------------------------------------------------------------------------------
# Strategy view, regimes, verdicts
# ---------------------------------------------------------------------------------------------------------------------
def test_strategy_view_costs_by_hand() -> None:
    spec = dataclasses.replace(SMALL, top_k=1)
    d1, d2 = pd.Timestamp("2023-03-01"), pd.Timestamp("2023-03-02")
    names = ["RWE.DE", "IBE.MC", "ENGI.PA"]
    pred = pd.DataFrame({"date": [d1] * 3 + [d2] * 3, "ticker": names * 2,
                         "pred": [3.0, 1.0, 2.0, 3.0, 2.0, 1.0], "y": 0.0})
    r = {("RWE.DE", d1): 0.01, ("IBE.MC", d1): -0.02, ("ENGI.PA", d1): 0.0,
         ("RWE.DE", d2): 0.005, ("IBE.MC", d2): 0.0, ("ENGI.PA", d2): 0.01}
    panel = pred[["date", "ticker"]].assign(r_stock=[r[(t, d)] for d, t in zip(pred["date"], pred["ticker"])],
                                            exit_day=pred["date"] + pd.Timedelta(days=1))
    view = ml.strategy_view(pred, panel, spec)
    daily = view["_daily_net"]
    half = spec.round_trip_bps / 2 / 1e4
    tax_d1 = DEFAULT_TAX_MODEL.purchase_rate("RWE.DE", d1)                     # buy RWE (long)
    exp_d1 = (0.01 - (-0.02)) - 2 * half - tax_d1                              # long RWE, short IBE
    tax_d2 = DEFAULT_TAX_MODEL.purchase_rate("IBE.MC", d2)                     # cover IBE (a purchase)
    exp_d2 = (0.005 - 0.01) - 2 * half - tax_d2                                # long RWE (kept), short ENGI
    assert daily.loc[d1] == pytest.approx(exp_d1)
    assert daily.loc[d2] == pytest.approx(exp_d2)
    assert tax_d2 > 0 and view["mean_turnover"] == pytest.approx(2.0)


def test_regime_thresholds_come_from_dev_only(null_data: ml.StudyData) -> None:
    p = null_data.panel.copy()
    dev_mask = p["date"].isin(null_data.dev).to_numpy()
    before = ml.regime_masks(p, dev_mask, SMALL)
    p.loc[~dev_mask, "css_gk_rel20"] += 100.0                                  # HOLD values change
    after = ml.regime_masks(p, dev_mask, SMALL)
    for name in before:
        assert [t["threshold"] for t in before[name]["thresholds"]] == [t["threshold"] for t in after[name]["thresholds"]]
    assert after["R1_high_vol_cold"]["mask"][~dev_mask].sum() >= before["R1_high_vol_cold"]["mask"][~dev_mask].sum()


def test_regime_tests_direction_costs_and_family(effect_data: ml.StudyData) -> None:
    p = effect_data.panel
    dev_mask = p["date"].isin(effect_data.dev).to_numpy()
    hold_mask = p["date"].isin(effect_data.hold).to_numpy()
    masks = ml.regime_masks(p, dev_mask, SMALL, [("X_signal_up", "css_gk_rel20 >= abs0 & temp_anom_5d >= abs0")])
    table = ml.regime_tests(p, dev_mask, hold_mask, masks, SMALL)
    row = table[(table["regime"] == "X_signal_up") & (table["group"] == "integrated")].iloc[0]
    assert row["direction"] == 1.0 and row["hold_signed_bps"] > 40 and row["t"] > 5
    assert row["net_bps"] == pytest.approx(row["hold_signed_bps"] - 60.0, abs=15.0)   # 60 bps + FTT
    testable = table[table["testable"]]
    assert testable["p_bh"].notna().all() and (testable["p_bh"] >= testable["p"] - 1e-12).all()


def _fake_inputs(ic: float, t: float, perm: float, diff_t: float, net: float, dsr: float, auc: float,
                 halves: tuple[float, float] = (0.01, 0.01)) -> tuple:
    ic_block = {"mean_ic": ic, "t": t, "ic_first_half": halves[0], "ic_second_half": halves[1]}
    hold = {"lgbm_reg|FUND": {"ic": ic_block}, "lgbm_clf|FUND": {"ic": ic_block, "clf": {"auc": auc}}}
    perm_d = {"lgbm_reg|FUND": {"p_ic": perm}, "lgbm_clf|FUND": {"p_auc": perm}}
    paired = {"ALL_minus_CTRL": {"mean_diff": 0.01, "t": diff_t}, "LGBM_minus_RIDGE": {"mean_diff": 0.01, "t": diff_t}}
    strategy = {"net": {"mean_bps": net, "dsr": dsr}}
    return hold, perm_d, paired, strategy, pd.DataFrame({"pass": [False]})


def test_verdict_rule() -> None:
    passing = ml.verdicts(*_fake_inputs(0.03, 3.0, 0.01, 2.5, 1.0, 0.97, 0.53), SMALL)
    assert passing["MODUL_A"]["pass"] and all(v["pass"] for k, v in passing.items() if k.startswith("V")
                                               and k != "V6_regime_alpha")
    assert not ml.verdicts(*_fake_inputs(0.03, 3.0, 0.08, 2.5, 1.0, 0.97, 0.53), SMALL)["MODUL_A"]["pass"]  # perm
    assert not ml.verdicts(*_fake_inputs(0.03, 3.0, 0.01, 2.5, -1.0, 0.97, 0.53), SMALL)["MODUL_A"]["pass"]  # net
    assert not ml.verdicts(*_fake_inputs(0.03, 3.0, 0.01, 1.5, 1.0, 0.97, 0.53), SMALL)["MODUL_A"]["pass"]  # incr.
    one_half = ml.verdicts(*_fake_inputs(0.03, 3.0, 0.01, 2.5, 1.0, 0.97, 0.53, (0.05, -0.01)), SMALL)
    assert not one_half["V1_fundamental_information"]["pass"]


# ---------------------------------------------------------------------------------------------------------------------
# End to end (small) and synthetic targets
# ---------------------------------------------------------------------------------------------------------------------
def test_run_core_end_to_end(effect_data: ml.StudyData, tmp_path: Path) -> None:
    result = ml.run_core(effect_data, SMALL, log=lambda _msg: None)
    assert set(result["verdicts"]) == {"V1_fundamental_information", "V2_incremental_over_controls",
                                       "V3_nonlinearity_over_ridge", "V4_tradeable_after_costs", "V5_classifier",
                                       "V6_regime_alpha", "MODUL_A"}
    assert result["verdicts"]["V2_incremental_over_controls"]["pass"]
    assert result["verdicts"]["V3_nonlinearity_over_ridge"]["pass"]
    imp = pd.DataFrame(result["shap"]["importance"])
    assert set(imp["feature"].head(2)) == {"css_gk_rel20", "temp_anom_5d"}
    top = result["shap"]["interactions"][0]
    assert {top["f1"], top["f2"]} == {"css_gk_rel20", "temp_anom_5d"}
    assert set(result["shap"]["shap_regime"]["pair"]) == {"css_gk_rel20", "temp_anom_5d"}
    assert result["permutation"]["lgbm_reg|FUND"]["n"] == SMALL.n_permutations
    meta = {"code_commit": "test", "feature_manifest": {"config": {"version": "x"}, "config_sha256": "0" * 64},
            "preflight": None}
    summary = ml.summary_to_json(result, SMALL, meta)
    json.dumps(summary)
    md = ml.render_markdown(summary)
    assert ml.MANUAL_BEGIN in md and "## 7. Urteile" in md
    kept = ml.render_markdown(summary, md.replace("_Wird nach dem einzigen realen Lauf von Hand ergänzt._", "HAND"))
    assert "HAND" in kept
    ml.write_outputs(summary, tmp_path / "s.json", tmp_path / "r.md")
    assert (tmp_path / "r.md").exists()


def test_synthetic_target_never_uses_real_returns() -> None:
    panel = tiny_panel(seed=6)
    a = ml.synthetic_data(panel, 11, 0.0, SMALL).panel["y"].to_numpy()
    changed = panel.assign(y_sector=panel["y_sector"] * 7.0 + 1.0, r_stock=0.5)
    b = ml.synthetic_data(changed, 11, 0.0, SMALL).panel["y"].to_numpy()
    assert np.array_equal(a, b)
    sd = ml.synthetic_data(panel, 11, 0.0, SMALL).panel
    assert sd[["y_sector", "y_market", "r_sector", "r_market"]].isna().all().all() if "r_sector" in sd else True
    g = ml.synthetic_effect(panel)
    y = ml.synthetic_target(panel, 3, effect_ic=0.2)
    assert stats.pearsonr(g, y).statistic == pytest.approx(0.2, abs=0.03)
    assert math.isclose(float(np.std(y)), 0.0132, rel_tol=1e-6)
