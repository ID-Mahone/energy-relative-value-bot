"""Seven-stage daily pair scanner (Phase D2) on a synthetic snapshot with known ground truth."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.daily_scanner import (
    SCANNER_SPEC_V2_RULES, SELECTED, STAGE_BETA, STAGE_COST, STAGE_CONCENTRATION, STAGE_EG, STAGE_HALF_LIFE,
    STAGE_STABILITY, HoldoutAccessError, SelectionRules, _first_failure, aggregate_eg_pvalues, benjamini_hochberg,
    fold_stability_table, inner_fold_windows, main, scan_window, subwindow_betas,
)
from src.data.daily_fetcher import build_snapshot, load_snapshot, save_snapshot
from src.data.daily_universe import DEV_END, DEV_START, UniverseMember
from src.features.ou_spread import count_round_trips, fit_ou_ar1

DATES = pd.bdate_range("2014-01-01", "2019-12-31")
N = len(DATES)


def _ar1(rng: np.random.Generator, half_life: float, sigma_eq: float, n: int = N) -> np.ndarray:
    phi = 2.0 ** (-1.0 / half_life)
    eps = rng.normal(0.0, sigma_eq * math.sqrt(1.0 - phi * phi), n)
    out = np.empty(n)
    out[0] = eps[0]
    for t in range(1, n):
        out[t] = phi * out[t - 1] + eps[t]
    return out


def _walk(rng: np.random.Generator, n: int = N, vol: float = 0.012) -> np.ndarray:
    return math.log(20.0) + np.cumsum(rng.normal(0.0, vol, n))


def _history(log_close: np.ndarray, rng: np.random.Generator, *, dates: pd.DatetimeIndex = DATES,
             volume: float = 1e6) -> pd.DataFrame:
    close = np.exp(log_close)
    half_range = rng.uniform(0.003, 0.008, len(close))
    frame = pd.DataFrame({
        "open": close, "high": close * (1 + half_range), "low": close * (1 - half_range), "close": close,
        "adj_close": np.nan, "volume": volume, "dividends": 0.0, "splits": 0.0,
    }, index=pd.DatetimeIndex(dates, name="date"))
    return frame


def _synthetic_universe() -> tuple[dict[str, pd.DataFrame], list[UniverseMember]]:
    rng = np.random.default_rng(20260926)
    logs: dict[str, np.ndarray] = {}
    groups: dict[str, str] = {}

    def add(ticker: str, group: str, values: np.ndarray) -> None:
        logs[ticker], groups[ticker] = values, group

    base = _walk(rng)
    add("G_A", "good", 0.4 + 0.8 * base + _ar1(rng, 10, 0.03)); add("G_B", "good", base)
    base = _walk(rng)
    add("N_A", "negbeta", 6.0 - 1.0 * base + _ar1(rng, 5, 0.03)); add("N_B", "negbeta", base)   # long/long "pair"
    base = _walk(rng)
    add("F_A", "fast", 0.2 + 0.9 * base + _ar1(rng, 1, 0.03)); add("F_B", "fast", base)         # t½ = 1 day
    base = _walk(rng)
    add("T_A", "tight", 0.1 + 1.0 * base + _ar1(rng, 10, 0.0008)); add("T_B", "tight", base)    # σ_eq 8 bps
    base = _walk(rng)
    add("X", "cluster", base)
    for i in (1, 2, 3):
        add(f"Y{i}", "cluster", 0.05 * i + base + _ar1(rng, 8, 0.03))
    add("R_A", "indep", _walk(rng)); add("R_B", "indep", _walk(rng))
    add("I_A", "illiquid", _walk(rng)); add("I_B", "illiquid", _walk(rng))
    add("L_B", "late", _walk(rng))

    histories = {t: _history(v, rng, volume=1e3 if t == "I_A" else 1e6) for t, v in logs.items()}
    late_dates = DATES[DATES >= "2017-01-02"]
    histories["L_A"] = _history(_walk(rng, len(late_dates)), rng, dates=late_dates)
    groups["L_A"] = "late"
    histories["M_A"] = _history(_walk(rng, vol=0.005), rng, volume=3e5)   # ≈ 6 m EUR/day: passes 2 m, failed 10 m
    groups["M_A"] = "mid"
    universe = [UniverseMember(t, t, "XX", groups[t]) for t in [
        "G_A", "G_B", "N_A", "N_B", "F_A", "F_B", "T_A", "T_B", "X", "Y1", "Y2", "Y3",
        "R_A", "R_B", "I_A", "I_B", "L_A", "L_B", "M_A"]]
    return histories, universe


def _snapshot(tmp_path: Path):  # type: ignore[no-untyped-def]
    histories, universe = _synthetic_universe()
    directory = tmp_path / "synthetic"
    save_snapshot(build_snapshot(histories), directory, {"tickers": list(histories), "start": "2014-01-01", "end": None})
    return load_snapshot(directory), universe


def test_benjamini_hochberg_reference_example() -> None:
    reject, adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.005, 0.2, float("nan")], q=0.05)
    assert reject.tolist() == [True, True, True, True, False, False]
    np.testing.assert_allclose(adjusted[:5], [0.025, 0.05, 0.05, 0.025, 0.2])
    assert math.isnan(adjusted[5])
    reject, _ = benjamini_hochberg([0.04, 0.045, 0.049], q=0.05)                    # all < q, all rejected
    assert reject.all()
    reject, _ = benjamini_hochberg([0.03, 0.2, 0.4, 0.6, 0.8], q=0.05)              # 0.03 > 1/5·0.05
    assert not reject.any()


def test_ou_fit_recovers_ar1_parameters_and_counts_round_trips() -> None:
    rng = np.random.default_rng(7)
    phi, mu, sigma_eps = 0.9, 0.5, 0.01
    x = np.empty(20_000)
    x[0] = mu
    for t in range(1, len(x)):
        x[t] = mu + phi * (x[t - 1] - mu) + rng.normal(0, sigma_eps)
    ou = fit_ou_ar1(pd.Series(x))
    assert ou.phi == pytest.approx(phi, abs=0.01)
    assert ou.mu == pytest.approx(mu, abs=0.005)
    assert ou.sigma_eq == pytest.approx(sigma_eps / math.sqrt(1 - phi ** 2), rel=0.05)
    assert ou.half_life == pytest.approx(math.log(2) / -math.log(phi), rel=0.1)
    assert ou.expected_holding_steps(2.4, 0.5) == pytest.approx(ou.half_life * math.log2(4.8))
    explosive = 1.01 ** np.arange(500.0) + rng.normal(0, 0.01, 500)
    assert not fit_ou_ar1(pd.Series(explosive)).is_mean_reverting                  # φ > 1: no half-life

    z = np.array([0.0, 2.5, 1.0, 0.4, 0.0, -2.6, -3.9, 0.0, 2.4, 0.5, 4.0, 0.0])
    assert count_round_trips(z, 2.4, 0.5, 3.8) == 3                                # reversal, stop, reversal; 4.0 never entered


def test_subwindow_betas_expose_structural_break() -> None:
    rng = np.random.default_rng(3)
    x = _walk(rng, 900)
    y = np.concatenate([0.6 * x[:450], 1.2 * x[450:] - 0.6 * x[450]]) + rng.normal(0, 0.005, 900)
    betas = subwindow_betas(y, x, 3)
    assert betas[0] == pytest.approx(0.6, abs=0.05) and betas[-1] == pytest.approx(1.2, abs=0.05)
    row = {"n_obs": 900, "eg_p": 0.001, "eg_p_ab": 0.001, "eg_p_ba": 0.002, "fdr_reject": True, "eg_p_bh": 0.002,
           "dependent": "Y", "hedge_leg": "X", "beta": 0.9,
           "beta_sub": betas, "beta_max_rel_dev": max(abs(b / 0.9 - 1) for b in betas)}
    # spec v2 (±30 %) rejects the 0.6 → 1.2 break; v3/v3.1 (±45 %, #8/#9) admit it: the bound is relative to
    # the full-window β, so sub-window betas a factor 2 apart deviate only ≈ 33 % from it.
    assert _first_failure(row, SCANNER_SPEC_V2_RULES)[0] == STAGE_STABILITY
    assert row["beta_max_rel_dev"] < SelectionRules().max_beta_rel_dev
    assert _first_failure(row, SelectionRules())[0] != STAGE_STABILITY


def test_scanner_funnel_on_synthetic_universe(tmp_path: Path) -> None:
    snapshot, universe = _snapshot(tmp_path)
    report = scan_window(snapshot, DEV_START, DEV_END, universe=universe)
    pairs = report.pairs.set_index("pair")
    uni = report.universe.set_index("ticker")

    # stage 0: late listing and illiquid names never form pairs
    assert not uni.at["L_A", "eligible"] and "Historie" in uni.at["L_A", "reason"]
    assert not uni.at["I_A", "eligible"] and "Umsatz" in uni.at["I_A", "reason"]
    assert uni.at["M_A", "eligible"] and 2.0 <= uni.at["M_A", "median_value_m_eur"] < 10.0   # freed by the 2 m rule
    assert not any(p.startswith(("L_", "I_")) for p in pairs.index)

    # true positive with known β and half-life
    good = pairs.loc["G_A/G_B"]
    assert good["stage"] == SELECTED
    # hedge direction = regression with the smaller EG p-value; β is reported in that direction
    assert good["orientation"] == ("A|B" if good["eg_p_ab"] <= good["eg_p_ba"] else "B|A")
    assert good["eg_p"] == pytest.approx(min(1.0, 2.0 * min(good["eg_p_ab"], good["eg_p_ba"])))  # min_bonferroni
    implied_a_on_b = good["beta"] if good["dependent"] == "G_A" else 1.0 / good["beta"]
    assert implied_a_on_b == pytest.approx(0.8, abs=0.06)
    assert 6 <= good["half_life_days"] <= 15
    assert good["target_profit_bps"] >= 3 * good["cost_basis_bps"] and good["cost_basis_bps"] >= 8.0

    # the VER.VI failure mode: significant "cointegration" of a long/long portfolio (β < 0)
    assert pairs.loc["N_A/N_B", "stage"] == STAGE_BETA and pairs.loc["N_A/N_B", "beta"] < 0
    assert pairs.loc["F_A/F_B", "stage"] == STAGE_HALF_LIFE                        # t½ ≈ 1 day < 3
    assert pairs.loc["T_A/T_B", "stage"] == STAGE_COST                             # σ_eq too small for costs
    assert pairs.loc["R_A/R_B", "stage"] != SELECTED                               # independent random walks

    # concentration: X is part of three valid pairs, at most 2 pairs per ticker survive. (Y_i/Y_j pairs can
    # fail stage 4: in sub-windows where the common factor barely moves, OLS β is attenuated.)
    cluster = pairs[pairs["group"] == "cluster"]
    assert set(cluster["stage"]) <= {SELECTED, STAGE_CONCENTRATION, STAGE_STABILITY}
    assert set(cluster.loc[["X/Y1", "X/Y2", "X/Y3"], "stage"]) <= {SELECTED, STAGE_CONCENTRATION}
    assert (cluster["stage"] == STAGE_CONCENTRATION).sum() >= 1
    chosen = [t for p in report.selected for t in p.split("/")]
    assert max(chosen.count(t) for t in set(chosen)) <= 2

    funnel = report.funnel["verbleibend"].tolist()
    assert funnel == sorted(funnel, reverse=True) and funnel[-1] == len(report.selected)
    assert report.to_json_dict()["selected"] == report.selected


def test_hurdle_only_cost_basis_is_the_8_bps_floor(tmp_path: Path) -> None:
    snapshot, universe = _snapshot(tmp_path)
    rules = SelectionRules(cost_basis="hurdle")
    report = scan_window(snapshot, DEV_START, DEV_END, universe=universe, rules=rules)
    tested = report.pairs.dropna(subset=["cost_basis_bps"])
    assert (tested["cost_basis_bps"] == 8.0).all()


def test_holdout_is_unreachable(tmp_path: Path) -> None:
    snapshot, universe = _snapshot(tmp_path)
    with pytest.raises(HoldoutAccessError):
        scan_window(snapshot, DEV_START, DEV_END + pd.Timedelta(days=1), universe=universe)
    assert main(["--snapshot", str(snapshot.directory), "--end", "2020-06-30"]) == 2
    windows = inner_fold_windows()
    assert [w[1] for w in windows] == [pd.Timestamp("2016-12-31"), pd.Timestamp("2017-12-31"),
                                       pd.Timestamp("2018-12-31"), DEV_END]
    assert all(end <= DEV_END for _, end in windows)


def test_fold_stability_table_marks_selection_per_fold(tmp_path: Path) -> None:
    snapshot, universe = _snapshot(tmp_path)
    reports = [scan_window(snapshot, start, end, universe=universe) for start, end in inner_fold_windows()[-2:]]
    table = fold_stability_table(reports)
    assert "G_A/G_B" in table.index
    assert list(table.columns) == ["2014-2018", "2014-2019"]
    assert (table.loc["G_A/G_B"] == "✓").all()


def test_frozen_main_specification() -> None:
    from dataclasses import asdict

    from src.analysis.daily_scanner import (
        SCANNER_SPEC_V1_RULES, SCANNER_SPEC_V2_VERSION, SCANNER_SPEC_V3_RULES, SCANNER_SPEC_V3_VERSION,
        SCANNER_SPEC_VERSION,
    )

    rules = SelectionRules()
    assert rules.within_group_only
    assert rules.eg_pvalue_mode == "min_bonferroni"
    assert rules.min_median_traded_value_eur == 2_000_000.0
    assert rules.fdr_q == 0.25                                                    # spec v3.1 (run 5, #9)
    assert (rules.beta_min, rules.beta_max, rules.max_beta_rel_dev) == (0.4, 2.2, 0.45)
    assert "frozen" in SCANNER_SPEC_VERSION and "v3.1" in SCANNER_SPEC_VERSION and "q=0.25" in SCANNER_SPEC_VERSION
    assert "v3 " in SCANNER_SPEC_V3_VERSION and "q=0.35" in SCANNER_SPEC_V3_VERSION
    assert "v2" in SCANNER_SPEC_V2_VERSION and "q=0.25" in SCANNER_SPEC_V2_VERSION
    v3 = asdict(SCANNER_SPEC_V3_RULES)                                            # run 4: only q differs
    assert (v3["fdr_q"], v3["beta_min"], v3["beta_max"], v3["max_beta_rel_dev"]) == (0.35, 0.4, 2.2, 0.45)
    assert {k for k, v in asdict(rules).items() if v3[k] != v} == {"fdr_q"}
    v2 = asdict(SCANNER_SPEC_V2_RULES)                                            # run 3, diagnostics #7: stage 4
    assert (v2["fdr_q"], v2["beta_min"], v2["beta_max"], v2["max_beta_rel_dev"]) == (0.25, 0.4, 2.2, 0.30)
    assert {k for k, v in asdict(rules).items() if v2[k] != v} == {"max_beta_rel_dev"}
    v1 = asdict(SCANNER_SPEC_V1_RULES)                                            # runs 1/2: stages 3/4
    assert (v1["fdr_q"], v1["beta_min"], v1["beta_max"], v1["max_beta_rel_dev"]) == (0.25, 0.5, 2.0, 0.20)
    assert {k for k, v in asdict(rules).items() if v1[k] != v} == {"beta_min", "beta_max", "max_beta_rel_dev"}


def test_spec_thresholds_v1_to_v3_1() -> None:
    """Stage 3: β ∈ (0.4, 2.2) since v2 (v1: (0.5, 2.0)); stage 4: ±45 % (v3/v3.1), ±30 % (v2), ±20 % (v1);
    stage 1: raw p ≤ q = 0.25 (v3.1, v1/v2) vs. 0.35 (v3)."""
    from src.analysis.daily_scanner import SCANNER_SPEC_V1_RULES, SCANNER_SPEC_V3_RULES

    base = {"n_obs": 900, "eg_p": 0.001, "eg_p_ab": 0.001, "eg_p_ba": 0.002, "fdr_reject": True, "eg_p_bh": 0.002,
            "dependent": "A", "hedge_leg": "B", "beta": 0.9, "beta_sub": [0.9, 0.9, 0.9], "beta_max_rel_dev": 0.0,
            "half_life_days": 12.0, "phi": 0.94, "target_profit_bps": 250.0, "cost_basis_bps": 25.0}
    v31, v3, v2, v1 = SelectionRules(), SCANNER_SPEC_V3_RULES, SCANNER_SPEC_V2_RULES, SCANNER_SPEC_V1_RULES
    for rules in (v31, v3, v2):
        assert _first_failure(base, rules)[0] == ""
        for beta in (0.45, 2.1):
            assert _first_failure({**base, "beta": beta}, rules)[0] == ""
        for beta in (0.4, 2.2, -0.7):                                               # open interval, β < 0 stays out
            assert _first_failure({**base, "beta": beta}, rules)[0] == STAGE_BETA
    for beta in (0.45, 2.1):
        assert _first_failure({**base, "beta": beta}, v1)[0] == STAGE_BETA
    assert _first_failure({**base, "beta_max_rel_dev": 0.25}, v2)[0] == ""
    assert _first_failure({**base, "beta_max_rel_dev": 0.25}, v1)[0] == STAGE_STABILITY
    assert _first_failure({**base, "beta_max_rel_dev": 0.31}, v2)[0] == STAGE_STABILITY
    for rules in (v31, v3):                                                         # β stability ±45 % kept in v3.1
        for dev in (0.31, 0.35, 0.42, 0.45):                                        # drift 35-42 % (diagnostics #7)
            assert _first_failure({**base, "beta_max_rel_dev": dev}, rules)[0] == ""
        assert _first_failure({**base, "beta_max_rel_dev": 0.451}, rules)[0] == STAGE_STABILITY
    assert _first_failure({**base, "eg_p": 0.30}, v3)[0] == ""                      # BH verdict stored in the row
    for rules in (v31, v2):                                                         # q back at 0.25 (#9)
        assert _first_failure({**base, "eg_p": 0.30}, rules)[0] == STAGE_EG
    assert _first_failure({**base, "eg_p": 0.25}, v31)[0] == ""                     # p ≤ q passes at the boundary
    assert _first_failure({**base, "eg_p": 0.36}, v3)[0] == STAGE_EG


def test_eg_direction_aggregation_modes() -> None:
    assert aggregate_eg_pvalues(0.01, 0.20, "min") == (0.01, "A|B")
    assert aggregate_eg_pvalues(0.20, 0.01, "min") == (0.01, "B|A")          # hedge direction follows the smaller p
    assert aggregate_eg_pvalues(0.20, 0.01, "min_bonferroni") == (0.02, "B|A")
    assert aggregate_eg_pvalues(0.60, 0.70, "min_bonferroni")[0] == 1.0
    assert aggregate_eg_pvalues(0.01, 0.20, "max") == (0.20, "A|B")
    assert math.isnan(aggregate_eg_pvalues(float("nan"), 0.01, "min")[0])
    with pytest.raises(ValueError):
        aggregate_eg_pvalues(0.01, 0.02, "mean")  # type: ignore[arg-type]


def test_cross_group_pairs_only_with_flag(tmp_path: Path) -> None:
    snapshot, universe = _snapshot(tmp_path)
    within = scan_window(snapshot, DEV_START, DEV_END, universe=universe)
    groups = {m.ticker: m.group for m in universe}
    assert all(groups[a] == groups[b] for a, b in zip(within.pairs["stock_a"], within.pairs["stock_b"]))

    cross = scan_window(snapshot, DEV_START, DEV_END, universe=universe, rules=SelectionRules(within_group_only=False))
    n_eligible = int(cross.universe["eligible"].sum())
    assert len(cross.pairs) == n_eligible * (n_eligible - 1) // 2
    assert any(groups[a] != groups[b] for a, b in zip(cross.pairs["stock_a"], cross.pairs["stock_b"]))
    assert main(["--snapshot", str(snapshot.directory), "--allow-cross-group", "--eg-pvalue", "min-bonferroni"]) == 0


def test_downstream_verdict_isolates_the_fdr_bottleneck() -> None:
    from src.analysis.daily_scanner import STAGE_FDR, downstream_stage_without_fdr

    good = {"n_obs": 900, "eg_p": 0.01, "eg_p_ab": 0.01, "eg_p_ba": 0.03, "fdr_reject": False, "eg_p_bh": 0.12,
            "dependent": "RED.MC", "hedge_leg": "ENG.MC", "beta": 0.9, "beta_sub": [0.85, 0.9, 0.95],
            "beta_max_rel_dev": 0.056, "half_life_days": 12.0, "phi": 0.94, "target_profit_bps": 250.0,
            "cost_basis_bps": 25.0}
    rules = SelectionRules()
    assert _first_failure(good, rules)[0] == STAGE_FDR
    assert downstream_stage_without_fdr(good, rules) == SELECTED                   # only stage 2 blocks
    assert downstream_stage_without_fdr({**good, "beta": -0.7}, rules) == STAGE_BETA
    assert downstream_stage_without_fdr({**good, "half_life_days": 80.0}, rules) == STAGE_HALF_LIFE


def test_fdr_bottleneck_table_across_folds() -> None:
    from src.analysis.daily_scanner import STAGE_FDR, ScanReport, fdr_bottleneck_table

    def report(end: str, rows: list[dict]) -> ScanReport:  # type: ignore[type-arg]
        return ScanReport(window=(DEV_START, pd.Timestamp(end)), snapshot_id="x", fingerprint="f",
                          rules=SelectionRules(), universe=pd.DataFrame(), pairs=pd.DataFrame(rows),
                          funnel=pd.DataFrame())

    fold_a = report("2017-12-31", [
        {"pair": "RED.MC/ENG.MC", "stage": STAGE_FDR, "stage_ohne_fdr": SELECTED, "eg_p_bh": 0.083},
        {"pair": "A/B", "stage": STAGE_FDR, "stage_ohne_fdr": STAGE_BETA, "eg_p_bh": 0.2}])
    fold_b = report("2018-12-31", [
        {"pair": "RED.MC/ENG.MC", "stage": SELECTED, "stage_ohne_fdr": "", "eg_p_bh": 0.04},
        {"pair": "A/B", "stage": STAGE_BETA, "stage_ohne_fdr": "", "eg_p_bh": 0.01}])
    table = fdr_bottleneck_table([fold_a, fold_b])
    assert table.index.tolist() == ["RED.MC/ENG.MC"]                               # A/B never passes stages 3-6
    assert table.loc["RED.MC/ENG.MC"].tolist() == ["BH 0.083", "✓"]


def test_fdr_q_cli_and_variant_named_reports(tmp_path: Path) -> None:
    import json

    snapshot, _ = _snapshot(tmp_path)
    assert main(["--snapshot", str(snapshot.directory), "--fdr-q", "0.10", "--eg-pvalue", "min-bonferroni",
                 "--save"]) == 0
    saved = list(snapshot.directory.glob("scan_2014-01-01_2019-12-31_within_min_bonferroni_q0.1.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text(encoding="utf-8"))["rules"]["fdr_q"] == 0.10
    report = json.loads(saved[0].read_text(encoding="utf-8"))
    assert report["frozen_spec"] is False                                         # q=0.10 deviates from the freeze
    assert main(["--snapshot", str(snapshot.directory), "--save"]) == 0            # frozen defaults (spec v3.1)
    frozen = json.loads((snapshot.directory / "scan_2014-01-01_2019-12-31_within_min_bonferroni_q0.25.json")
                        .read_text(encoding="utf-8"))
    assert frozen["frozen_spec"] is True and frozen["rules"]["fdr_q"] == 0.25
    assert frozen["rules"]["max_beta_rel_dev"] == 0.45 and "v3.1" in frozen["spec_version"]
    with pytest.raises(SystemExit):
        main(["--snapshot", str(snapshot.directory), "--fdr-q", "1.5"])
