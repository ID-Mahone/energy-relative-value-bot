"""Scanner near-miss diagnostics: stage gaps, exact threshold re-evaluation, unlock thresholds, grid, CLI."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.analysis.daily_scanner import (
    SCANNER_SPEC_V2_RULES, SCANNER_SPEC_V2_VERSION, SCANNER_SPEC_V3_RULES, SCANNER_SPEC_V3_VERSION,
    SCANNER_SPEC_VERSION, SELECTED, STAGE_BETA, STAGE_CONCENTRATION, STAGE_DATA, STAGE_FDR, STAGE_HALF_LIFE,
    STAGE_STABILITY, ScanReport, SelectionRules, inner_fold_windows, scan_window,
)
from src.analysis.scanner_diagnostics import (
    CONTROL_PREFIX, DIAGNOSTIC_VARIANTS, DIAGNOSTIC_VARIANTS_V31, IS_TOXIC_MAX_HARD_STOP_SHARE, IS_VERDICT_CLEAN,
    IS_VERDICT_NO_TRADES, IS_VERDICT_TOXIC, THRESHOLD_FIELDS, admitted_pairs_table, cross_fold_summary,
    diagnostics_filename, g5_arithmetic, main, near_miss_table, print_diagnostics, reevaluate, required_pairs_per_fold,
    run_diagnostics, selected_pairs, spec_label, spec_variants, stage_gaps, to_json_dict, trade_projection,
    unlock_table, variant_grid, variant_rules,
)
from src.backtest.inner_walk_forward import run_inner_walk_forward
from src.data.daily_universe import DEV_START
from test_daily_scanner import _snapshot as scanner_snapshot

RULES = SCANNER_SPEC_V2_RULES     # baseline of #7: q 0.25, β (0.4, 2.2), β stability 30 %, t½ [3, 40], multiple 3


def _row(pair: str, **overrides: Any) -> dict[str, Any]:
    a, b = pair.split("/")
    row: dict[str, Any] = {
        "pair": pair, "stock_a": a, "stock_b": b, "group": "g", "n_obs": 900, "eg_p_ab": 0.0005, "eg_p_ba": 0.004,
        "eg_p": 0.001, "eg_p_bh": 0.01, "orientation": "A|B", "dependent": a, "hedge_leg": b, "beta": 0.9,
        "beta_sub": [0.85, 0.9, 0.95], "beta_max_rel_dev": 0.056, "half_life_days": 12.0, "phi": 0.94,
        "target_profit_bps": 120.0, "cost_basis_bps": 20.0, "profit_cost_ratio": 6.0, "is_trades_per_year": 1.5}
    row.update(overrides)
    return row


def _report(rows: list[dict[str, Any]], end: str = "2016-12-31", rules: SelectionRules = RULES) -> ScanReport:
    report = ScanReport(window=(DEV_START, pd.Timestamp(end)), snapshot_id="t", fingerprint="f", rules=rules,
                        universe=pd.DataFrame(), pairs=pd.DataFrame(rows), funnel=pd.DataFrame())
    report.pairs = reevaluate(report, rules)                                        # verdicts as the scanner sets them
    report.selected = sorted(report.pairs.loc[report.pairs["stage"] == SELECTED, "pair"])
    return report


# one clean pair, six pairs that miss exactly one threshold, one two-stage miss, two unrelaxable pairs
ROWS = [
    _row("A/B"),
    _row("C/D", eg_p=0.02, eg_p_bh=0.2713),                                        # stage 2: q ≥ 0.272
    _row("E/F", beta_max_rel_dev=0.3361),                                          # stage 4: ≥ 33.7 %
    _row("G/H", half_life_days=47.0),                                              # stage 5: max ≥ 47 d
    _row("I/J", eg_p=0.05, eg_p_bh=0.40, beta_max_rel_dev=0.45),                   # stages 2 and 4
    _row("K/L", beta=-0.7),                                                        # β < 0: never admitted
    _row("M/N", n_obs=300),                                                        # too short: never admitted
    _row("O/P", beta=0.38),                                                        # stage 3: β_min ≤ 0.37
    _row("Q/R", half_life_days=2.46),                                              # stage 5: min ≤ 2.4 d
    _row("S/T", target_profit_bps=50.0),                                           # stage 6: multiple ≤ 2.5
]


def test_stage_gaps_cover_every_failed_stage() -> None:
    rows = {r["pair"]: r for r in ROWS}
    assert stage_gaps(rows["A/B"], RULES) == []
    two = stage_gaps(rows["I/J"], RULES)
    assert [(g.stage, g.parameter, g.required) for g in two] == [(STAGE_FDR, "fdr_q", 0.4),
                                                                 (STAGE_STABILITY, "max_beta_rel_dev", 0.45)]
    assert sum(g.gap for g in two) == pytest.approx(0.40 / 0.25 - 1 + 0.45 / 0.30 - 1)
    assert stage_gaps(rows["C/D"], RULES)[0].describe() == "2 FDR: q ≥ 0.272"
    assert stage_gaps(rows["E/F"], RULES)[0].required == 0.337
    assert stage_gaps(rows["O/P"], RULES)[0].required == 0.37                        # strictly below β = 0.38
    assert stage_gaps(rows["Q/R"], RULES)[0].required == 2.4
    assert stage_gaps(rows["S/T"], RULES)[0].required == 2.5
    assert stage_gaps(_row("U/V", beta=2.3), RULES)[0].required == 2.31              # strictly above β = 2.3
    negative, short = stage_gaps(rows["K/L"], RULES), stage_gaps(rows["M/N"], RULES)
    assert negative[0].stage == STAGE_BETA and negative[0].parameter is None and negative[0].gap == float("inf")
    assert short == [short[0]] and short[0].stage == STAGE_DATA and short[0].gap == float("inf")


def test_admitting_value_admits_and_one_tick_tighter_does_not() -> None:
    report = _report(ROWS)
    ticks = {"fdr_q": -0.001, "max_beta_rel_dev": -0.001, "half_life_max_days": -0.1, "half_life_min_days": 0.1,
             "beta_min": 0.01, "profit_multiple": 0.01}
    for record in report.pairs.to_dict("records"):
        gaps = stage_gaps(record, RULES)
        if len(gaps) != 1 or gaps[0].parameter is None:
            continue
        gap = gaps[0]
        assert record["pair"] in selected_pairs(report, replace(RULES, **{gap.parameter: gap.required}))
        tighter = round(gap.required + ticks[gap.parameter], 3)
        assert record["pair"] not in selected_pairs(report, replace(RULES, **{gap.parameter: tighter}))


def test_near_miss_ranking_and_concentration_losers() -> None:
    report = _report(ROWS)
    assert report.selected == ["A/B"]
    table = near_miss_table(report, top=5)
    assert table["pair"].tolist() == ["O/P", "C/D", "E/F", "G/H", "S/T"]            # single misses by relative gap
    assert table.loc[0, "fehlt"] == "3 β: β_min ≤ 0.37" and table.loc[0, "stufe"] == STAGE_BETA
    full = near_miss_table(report, top=20)
    assert full["pair"].tolist()[-1] == "I/J" and full.iloc[-1]["n_stufen"] == 2     # two-stage miss last
    assert not {"K/L", "M/N", "A/B"} & set(full["pair"])                            # unrelaxable / selected excluded

    crowded = _report([_row("A/B"), _row("A/X", eg_p=0.002), _row("A/Y", eg_p=0.003)])
    assert crowded.selected == ["A/B", "A/X"]
    top = near_miss_table(crowded, top=1).iloc[0]
    assert top["pair"] == "A/Y" and top["stufe"] == STAGE_CONCENTRATION and top["abstand"] == 0.0


def test_unlock_table_summary_and_grid() -> None:
    report = _report(ROWS)
    unlock = unlock_table(report, targets=(2, 3)).set_index("parameter")
    assert unlock.at["fdr_q", "für 2"] == 0.272 and unlock.at["fdr_q", "für 3"] == "–"
    assert unlock.at["fdr_q", "neu"] == "C/D" and unlock.at["fdr_q", "max_paare"] == 2
    assert unlock.at["max_beta_rel_dev", "für 2"] == 0.337
    assert unlock.at["half_life_max_days", "für 2"] == 47.0
    assert unlock.at["half_life_min_days", "für 2"] == 2.4
    assert unlock.at["beta_min", "für 2"] == 0.37 and unlock.at["beta_max", "für 2"] == "–"
    assert unlock.at["profit_multiple", "für 2"] == 2.5
    assert (unlock["für 3"] == "–").all()                                          # no single threshold gives 3

    later = _report([*ROWS, _row("W/Z", eg_p=0.03, eg_p_bh=0.29)], end="2017-12-31")
    summary = cross_fold_summary([report, later], [unlock_table(r, (2, 3)) for r in (report, later)], (2, 3))
    q_row = summary[(summary["parameter"] == "fdr_q") & (summary["ziel"] == 2)].iloc[0]
    assert q_row["wert"] == 0.272 and q_row["2017"] == 2 and q_row["2018"] == 2      # loosest fold value, exact counts
    q3 = summary[(summary["parameter"] == "fdr_q") & (summary["ziel"] == 3)]
    assert q3.empty                                                                # fold 2017 never reaches 3 via q
    assert q_row["stabile_paare"] == "A/B, C/D"

    grid = variant_grid([report, later]).set_index("variante")
    assert list(grid.index) == list(DIAGNOSTIC_VARIANTS)
    assert grid.at["v2 (Basis)", "2017"] == 1
    assert grid.at["q 0.30", "2017"] == 2 and grid.at["q 0.30", "2018"] == 3          # W/Z (BH 0.29) only in 2018
    assert grid.at["q 0.30 + β-Stab. 40 %", "2017"] == 3
    assert grid.at["q 0.30 + β-Stab. 40 %", "in_allen_folds"] == 3


def test_spec_labels_and_v3_v3_1_are_threshold_only_changes_of_v2() -> None:
    assert spec_label(SCANNER_SPEC_V2_RULES) == SCANNER_SPEC_V2_VERSION
    assert spec_label(SCANNER_SPEC_V3_RULES) == SCANNER_SPEC_V3_VERSION and "v3 " in SCANNER_SPEC_V3_VERSION
    assert spec_label(SelectionRules()) == SCANNER_SPEC_VERSION and "v3.1" in SCANNER_SPEC_VERSION
    assert spec_label(replace(SCANNER_SPEC_V2_RULES, within_group_only=False)).startswith("abweichend")
    # v3 and v3.1 differ from v2 only in thresholds, so the #7 statistics re-evaluate both exactly (no new scan)
    v3 = replace(SCANNER_SPEC_V2_RULES, fdr_q=0.35, max_beta_rel_dev=0.45)
    v31 = replace(SCANNER_SPEC_V2_RULES, max_beta_rel_dev=0.45)
    assert v3 == SCANNER_SPEC_V3_RULES and v31 == SelectionRules()
    report = _report(ROWS)
    assert "I/J" not in selected_pairs(report, RULES)                              # BH 0.40, β drift 45 %
    assert "E/F" in selected_pairs(report, v3) and "C/D" in selected_pairs(report, v3)
    assert "I/J" not in selected_pairs(report, v3)                                 # BH 0.40 > q 0.35
    # v3.1 keeps the β-drift unlock of v3 (E/F, 34 %) and drops the pair only q 0.35 admits (C/D, BH 0.27)
    assert selected_pairs(report, v3) == ["A/B", "C/D", "E/F"]
    assert selected_pairs(report, v31) == ["A/B", "E/F"]


def test_reevaluation_matches_full_scanner_runs(tmp_path: Path) -> None:
    snapshot, universe = scanner_snapshot(tmp_path)
    start, end = inner_fold_windows()[0]
    base = scan_window(snapshot, start, end, universe=universe)
    assert reevaluate(base, base.rules)["stage"].tolist() == base.pairs["stage"].tolist()
    for record in base.pairs.to_dict("records"):                                   # gaps agree with the verdicts
        assert (not stage_gaps(record, base.rules)) == (record["stage"] in (SELECTED, STAGE_CONCENTRATION))
    variants = [*DIAGNOSTIC_VARIANTS.values(), {"fdr_q": 0.05}, {"beta_min": 0.2, "beta_max": 3.0},
                {"half_life_min_days": 0.5}, {"max_pairs_per_ticker": 1}]
    for changes in variants:
        rules = replace(base.rules, **changes)
        full = sorted(scan_window(snapshot, start, end, universe=universe, rules=rules).selected)
        assert selected_pairs(base, rules) == full, changes
    for statistic_change in ({"within_group_only": False}, {"eg_pvalue_mode": "min"}, {"stability_subwindows": 4}):
        with pytest.raises(ValueError):
            reevaluate(base, replace(base.rules, **statistic_change))


def test_run_diagnostics_end_to_end(tmp_path: Path) -> None:
    snapshot, universe = scanner_snapshot(tmp_path)
    result = run_diagnostics(snapshot, universe=universe, top=3, verify=True)
    assert result.verification == []                                               # grid = full scanner runs
    assert [f.year for f in result.folds] == [2017, 2018, 2019]
    assert [f.report.window[1] for f in result.folds] == [w[1] for w in inner_fold_windows()[:3]]
    assert result.rules == SCANNER_SPEC_V2_RULES and result.rules.within_group_only   # #7 stays reproducible
    for fold in result.folds:
        assert len(fold.near_misses) <= 3 and fold.selected == sorted(fold.report.selected)
        assert not set(fold.near_misses["pair"]) & set(fold.selected)
    base = result.grid.set_index("variante").loc["v2 (Basis)"]
    assert [base[str(f.year)] for f in result.folds] == [len(f.selected) for f in result.folds]
    json.dumps(to_json_dict(result))
    print_diagnostics(result)


def test_cli_saves_json_and_handles_an_empty_universe(tmp_path: Path) -> None:
    snapshot, _ = scanner_snapshot(tmp_path)
    assert main(["--snapshot", str(snapshot.directory), "--save", "--top", "3"]) == 0  # default universe: no pairs
    saved = json.loads((snapshot.directory / "scanner_diagnostics_within_min_bonferroni_q0.25.json")
                       .read_text(encoding="utf-8"))
    assert [f["year"] for f in saved["folds"]] == [2017, 2018, 2019]
    assert all(f["near_misses"] == [] and f["selected"] == [] for f in saved["folds"])
    assert saved["spec_version"] == SCANNER_SPEC_V2_VERSION and saved["rules"]["fdr_q"] == 0.25
    assert saved["rules"]["max_beta_rel_dev"] == 0.30
    with pytest.raises(SystemExit):
        main(["--snapshot", str(snapshot.directory), "--top", "0"])


# --- rule change #10: v3.1 baseline, G5 arithmetic, trade projection, simulation --------------------------------
V31 = SelectionRules()                     # frozen spec v3.1: q 0.25, β (0.4, 2.2), β stability 45 %, t½ [3, 40]


def test_v31_grid_is_pre_registered_and_threshold_only() -> None:
    assert spec_variants(V31) == DIAGNOSTIC_VARIANTS_V31 and spec_variants(SCANNER_SPEC_V2_RULES) == DIAGNOSTIC_VARIANTS
    names = list(DIAGNOSTIC_VARIANTS_V31)
    assert names[0] == "v3.1 (Basis)" and DIAGNOSTIC_VARIANTS_V31[names[0]] == {}
    assert all(set(changes) <= THRESHOLD_FIELDS for changes in DIAGNOSTIC_VARIANTS_V31.values())
    candidates = {k: v for k, v in DIAGNOSTIC_VARIANTS_V31.items() if not k.startswith(CONTROL_PREFIX)}
    assert not any({"fdr_q", "max_beta_rel_dev"} & set(v) for v in candidates.values())   # q and β stability fixed
    assert {"half_life_max_days": 60.0} in candidates.values()
    assert {"beta_min": 0.3, "beta_max": 2.5} in candidates.values()
    assert {"profit_multiple": 2.5} in candidates.values() and {"profit_multiple": 2.0} in candidates.values()
    (control,) = [v for k, v in DIAGNOSTIC_VARIANTS_V31.items() if k.startswith(CONTROL_PREFIX)]
    assert variant_rules(V31, control) == SCANNER_SPEC_V3_RULES                      # control = spec v3 (run 4)


def test_g5_arithmetic_needs_seven_pairs_at_the_reported_rate() -> None:
    assert required_pairs_per_fold(1.5, 6.73) == pytest.approx(30 / 4.5)            # G5a (30 trades) binds
    assert required_pairs_per_fold(1.5, 2.0) == pytest.approx(50 / 3.0)             # short holdout: G5b binds
    with pytest.raises(ValueError):
        required_pairs_per_fold(0.0, 6.73)
    table = g5_arithmetic(1.5, 6.73).set_index("paare_je_fold")
    assert table.at[2, "N_erwartet"] == 9.0 and table.at[2, "holdout_erwartet"] == pytest.approx(20.2, abs=0.05)
    assert [bool(table.at[k, "G5"]) for k in (4, 5, 6, 7)] == [False, False, False, True]
    assert (table.at[4, "N_erwartet"], table.at[6, "N_erwartet"], table.at[7, "N_erwartet"]) == (18.0, 27.0, 31.5)
    assert (table.at[4, "nötige_rate"], table.at[5, "nötige_rate"], table.at[6, "nötige_rate"]) == (2.5, 2.0, 1.67)


def test_trade_projection_and_admitted_pairs_on_the_v31_baseline() -> None:
    reports = [_report(ROWS, end, V31) for end in ("2016-12-31", "2017-12-31")]
    assert reports[0].selected == ["A/B", "E/F"]                                    # β drift 34 % passes ±45 %
    projection = trade_projection(reports, DIAGNOSTIC_VARIANTS_V31, holdout_years=6.73).set_index("variante")
    counts = {name: int(projection.at[name, "2017"]) for name in DIAGNOSTIC_VARIANTS_V31}
    assert counts["v3.1 (Basis)"] == 2
    assert counts["t½ ≤ 60 d"] == counts["β (0.3, 2.5)"] == counts["Multiple 2.5"] == counts["Multiple 2.0"] == 3
    assert counts["t½ ≤ 60 d + β (0.3, 2.5)"] == 4 and counts["t½ ≤ 60 d + β (0.3, 2.5) + Multiple 2.5"] == 5
    base = projection.loc["v3.1 (Basis)"]
    assert base["paar_jahre"] == 4 and base["N_rate"] == 6.0 and base["N_IS"] == 6.0  # 1.5 IS trades/yr per pair
    assert base["holdout_rate"] == pytest.approx(6.0 / 2 * 6.73, abs=0.05) and not base["G5_rate"]
    admitted = admitted_pairs_table(reports, DIAGNOSTIC_VARIANTS_V31)
    half_life = admitted[(admitted["variante"] == "t½ ≤ 60 d") & (admitted["fold"] == 2017)]
    assert half_life[["pair", "status", "basis"]].values.tolist() == [["G/H", "neu", "5 t½: max ≥ 47.0 d"]]
    control = admitted[admitted["variante"].str.startswith(CONTROL_PREFIX)]
    assert set(control["pair"]) == {"C/D"} and set(control["basis"]) == {"2 FDR: q ≥ 0.272"}
    assert "v3.1 (Basis)" not in set(admitted["variante"])

    # a new pair with a smaller EG p takes the ticker slot of a baseline pair at stage 7 (greedy by p)
    crowded = [_report([_row("A/B"), _row("A/X", eg_p=0.002), _row("A/Z", eg_p=0.0001, half_life_days=47.0)],
                       rules=V31)]
    assert crowded[0].selected == ["A/B", "A/X"]
    moved = admitted_pairs_table(crowded, {"t½ ≤ 60 d": {"half_life_max_days": 60.0}}).set_index("pair")
    assert moved.at["A/Z", "status"] == "neu" and moved.at["A/X", "status"] == "verdrängt"
    assert moved.at["A/X", "basis"].startswith(STAGE_CONCENTRATION)


def test_simulated_trade_counts_reproduce_the_inner_walk_forward(tmp_path: Path) -> None:
    snapshot, universe = scanner_snapshot(tmp_path)
    variants = {"Basis": {}, "t½ min 0.5": {"half_life_min_days": 0.5}, "Ticker 3": {"max_pairs_per_ticker": 3}}
    result = run_diagnostics(snapshot, universe=universe, rules=V31, variants=variants, simulate=True)
    assert result.variants == variants and list(result.grid["variante"]) == list(variants)
    sim = result.simulation.set_index("variante")
    for name, changes in variants.items():                                          # same schedules, same count
        wf = run_inner_walk_forward(snapshot, universe=universe, rules=variant_rules(V31, changes),
                                    include_is_reference=False)
        assert sim.at[name, "N_sim"] == wf.metrics["n_trades"], name
        assert sum(result.trades_per_pair[name].values()) == wf.metrics["n_trades"]
        assert [sim.at[name, str(f.year)] for f in wf.folds] == [len(f.models) for f in wf.folds]
    assert not any(k in c.lower() for c in result.simulation.columns for k in ("pnl", "sharpe", "netto", "dd"))
    screen = result.is_screen
    assert set(screen["variante"]) <= {"t½ min 0.5", "Ticker 3"} and not screen.empty
    assert set(screen["pair"]) >= {"F_A/F_B"}                                        # t½ = 1 day: admitted at 0.5
    for rec in screen.to_dict("records"):
        if rec["IS_trades"] == 0:
            assert rec["IS_urteil"] == IS_VERDICT_NO_TRADES
        else:
            toxic = rec["IS_netto_eur"] <= 0 or rec["IS_hs_anteil"] >= IS_TOXIC_MAX_HARD_STOP_SHARE
            assert rec["IS_urteil"] == (IS_VERDICT_TOXIC if toxic else IS_VERDICT_CLEAN)
    json.dumps(to_json_dict(result), ensure_ascii=False)
    print_diagnostics(result)


def test_cli_v31_baseline_has_its_own_report_name(tmp_path: Path) -> None:
    snapshot, _ = scanner_snapshot(tmp_path)
    assert diagnostics_filename(SCANNER_SPEC_V2_RULES) == "scanner_diagnostics_within_min_bonferroni_q0.25.json"
    assert diagnostics_filename(V31) == "scanner_diagnostics_v3.1_within_min_bonferroni_q0.25.json"
    assert main(["--snapshot", str(snapshot.directory), "--spec", "v3.1", "--targets", "4", "5", "6", "7",
                 "--save"]) == 0                                                   # default universe: no pairs
    saved = json.loads((snapshot.directory / diagnostics_filename(V31)).read_text(encoding="utf-8"))
    assert saved["spec_version"] == SCANNER_SPEC_VERSION and saved["rules"]["max_beta_rel_dev"] == 0.45
    assert saved["variants"] == DIAGNOSTIC_VARIANTS_V31 and saved["targets"] == [4, 5, 6, 7]
    assert saved["simulation"] is None and saved["is_screen"] is None                # only with --simulate
    assert not (snapshot.directory / diagnostics_filename(SCANNER_SPEC_V2_RULES)).exists()  # #7 report untouched
    with pytest.raises(SystemExit):
        main(["--snapshot", str(snapshot.directory), "--rate", "0"])
