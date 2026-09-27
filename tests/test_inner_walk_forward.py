"""Inner walk-forward 2017-2019 (Phase D4) on a synthetic snapshot: refits, holdout lock, gates, report."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.cost_model import TAX_MODEL_11
from src.analysis.daily_scanner import SCANNER_SPEC_V1_RULES, SelectionRules
from src.backtest.inner_walk_forward import (
    INNER_WF_ENGINE, INNER_WF_RULES, INNER_WF_RUN3_RULES, INNER_WF_RUN4_ENGINE, INNER_WF_RUN4_RULES,
    INNER_WF_RUN5_ENGINE, GateThresholds, evaluate_gates, main, print_report, run_inner_walk_forward, to_json_dict,
    trade_funnel,
)
from src.data.daily_fetcher import build_snapshot, load_snapshot, save_snapshot
from src.data.daily_universe import DEV_END, UniverseMember
from src.portfolio.portfolio_engine import PortfolioConfig
from src.signals.zscore_engine import EngineConfig

DATES = pd.bdate_range("2014-01-01", "2019-12-31")


def _ar1(rng: np.random.Generator, half_life: float, sigma_eq: float) -> np.ndarray:
    phi = 2.0 ** (-1.0 / half_life)
    eps = rng.normal(0.0, sigma_eq * math.sqrt(1.0 - phi * phi), len(DATES))
    out = np.zeros(len(DATES))
    for t in range(1, len(DATES)):
        out[t] = phi * out[t - 1] + eps[t]
    return out


def _history(log_close: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    close = np.exp(log_close)
    half_range = rng.uniform(0.003, 0.008, len(close))
    return pd.DataFrame({"open": close, "high": close * (1 + half_range), "low": close * (1 - half_range),
                         "close": close, "adj_close": np.nan, "volume": 1e6, "dividends": 0.0, "splits": 0.0},
                        index=pd.DatetimeIndex(DATES, name="date"))


def _snapshot(tmp_path: Path):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(7)
    logs: dict[str, tuple[str, np.ndarray]] = {}
    for g in range(3):                                      # three independent cointegrated pairs
        base = math.log(20.0) + np.cumsum(rng.normal(0.0, 0.012, len(DATES)))
        logs[f"B{g}"] = (f"g{g}", base)
        logs[f"A{g}"] = (f"g{g}", 0.3 + 0.9 * base + _ar1(rng, 8.0, 0.03))
    logs["R1"] = ("noise", math.log(20.0) + np.cumsum(rng.normal(0.0, 0.012, len(DATES))))
    logs["R2"] = ("noise", math.log(20.0) + np.cumsum(rng.normal(0.0, 0.012, len(DATES))))
    histories = {t: _history(v, rng) for t, (_, v) in logs.items()}
    save_snapshot(build_snapshot(histories), tmp_path / "wf", {"tickers": list(histories)})
    universe = [UniverseMember(t, t, "XX", group) for t, (group, _) in logs.items()]
    return load_snapshot(tmp_path / "wf"), universe


def test_inner_walk_forward_end_to_end(tmp_path: Path) -> None:
    snapshot, universe = _snapshot(tmp_path)
    result = run_inner_walk_forward(snapshot, universe=universe)
    assert [f.year for f in result.folds] == [2017, 2018, 2019]
    assert [f.train_window[1] for f in result.folds] == [pd.Timestamp(f"{y}-12-31") for y in (2016, 2017, 2018)]
    assert all(len(f.models) >= 1 for f in result.folds)
    # defaults of rule change #10 (run 5b): frozen scanner spec v3.1 with the within-group test space
    # (4 candidates instead of C(8, 2) = 28 cross-group), entry ±2.4 and a capital base of 20 000 EUR
    assert all(f.scan.rules.within_group_only and len(f.scan.pairs) == 4 for f in result.folds)
    assert result.rules == SelectionRules() == INNER_WF_RULES
    rules = result.rules
    assert (rules.fdr_q, rules.beta_min, rules.beta_max, rules.max_beta_rel_dev) == (0.25, 0.4, 2.2, 0.45)
    assert result.portfolio.config.engine.z_entry == 2.4 and INNER_WF_ENGINE.z_entry == 2.4
    assert result.portfolio.config.initial_capital_eur == 20_000.0
    trades = result.portfolio.trades
    assert not trades.empty
    assert pd.to_datetime(trades["exit_date"]).max() <= DEV_END                       # holdout never touched
    assert pd.to_datetime(trades["entry_signal_date"]).min() >= pd.Timestamp("2017-01-01")
    # every entry lies inside the trading year of the fold that selected the pair
    years = pd.to_datetime(trades["entry_signal_date"]).dt.year.astype(str)
    assert (years == trades["schedule"]).all()
    daily = result.portfolio.daily
    assert daily.index.min() >= pd.Timestamp("2017-01-01") and daily.index.max() <= DEV_END
    assert daily["open_pairs"].max() <= 3
    m = result.metrics
    assert m["n_trades"] == len(trades) and math.isclose(m["net_pnl_eur"], trades["net_pnl"].sum())
    assert [g.gate for g in result.gates if g.binding] == ["G4", "G5", "G6"]
    assert result.passed == all(g.passed for g in result.gates if g.binding)
    funnel = trade_funnel(result).set_index("Stufe")["Anzahl"]
    assert funnel["Ausgeführte Trades"] == len(trades)
    report = to_json_dict(result)
    json.dumps(report)                                                                 # serialisable
    assert report["engine"]["z_entry"] == 2.4 and report["scanner_deviations"] == {}   # frozen spec v3.1 as is
    assert "v3.1" in report["scanner_spec"]
    assert report["portfolio"]["initial_capital_eur"] == 20_000.0
    print_report(result)


def test_run_one_specification_is_reproducible(tmp_path: Path) -> None:
    """Explicit overrides restore run 1: within-group scanner spec v1, entry ±2.4, capital 30 000 EUR."""
    snapshot, universe = _snapshot(tmp_path)
    run1 = run_inner_walk_forward(
        snapshot, universe=universe, rules=SCANNER_SPEC_V1_RULES, include_is_reference=False,
        portfolio=PortfolioConfig(initial_capital_eur=30_000.0, engine=EngineConfig(z_entry=2.4)))
    assert all(f.scan.rules.within_group_only and len(f.scan.pairs) == 4 for f in run1.folds)
    assert run1.portfolio.config.engine.z_entry == 2.4 and run1.portfolio.config.initial_capital_eur == 30_000.0
    assert to_json_dict(run1)["scanner_deviations"] == {"beta_min": 0.5, "beta_max": 2.0, "max_beta_rel_dev": 0.20}


def test_run_three_specification_is_reproducible(tmp_path: Path) -> None:
    """``INNER_WF_RUN3_RULES`` restores run 3: scanner spec v2, cross-group test space (C(8, 2) = 28 candidates),
    entry ±2.4 (``INNER_WF_RUN4_ENGINE``)."""
    snapshot, universe = _snapshot(tmp_path)
    run3 = run_inner_walk_forward(snapshot, universe=universe, rules=INNER_WF_RUN3_RULES, include_is_reference=False,
                                  portfolio=PortfolioConfig(initial_capital_eur=20_000.0, engine=INNER_WF_RUN4_ENGINE))
    assert all(not f.scan.rules.within_group_only and len(f.scan.pairs) == math.comb(8, 2) for f in run3.folds)
    assert run3.portfolio.config.engine.z_entry == 2.4 and run3.portfolio.config.initial_capital_eur == 20_000.0
    assert to_json_dict(run3)["scanner_deviations"] == {"max_beta_rel_dev": 0.30, "within_group_only": False}


def test_run_four_specification_is_reproducible(tmp_path: Path) -> None:
    """``INNER_WF_RUN4_RULES`` + ``INNER_WF_RUN4_ENGINE`` restore run 4: spec v3 (q 0.35), within-group, entry ±2.4."""
    snapshot, universe = _snapshot(tmp_path)
    run4 = run_inner_walk_forward(snapshot, universe=universe, rules=INNER_WF_RUN4_RULES, include_is_reference=False,
                                  portfolio=PortfolioConfig(initial_capital_eur=20_000.0, engine=INNER_WF_RUN4_ENGINE))
    assert all(f.scan.rules.within_group_only and len(f.scan.pairs) == 4 for f in run4.folds)
    assert (run4.rules.fdr_q, run4.rules.max_beta_rel_dev) == (0.35, 0.45)
    report = to_json_dict(run4)
    assert report["scanner_deviations"] == {"fdr_q": 0.35}                             # v3 = v3.1 except q
    assert report["engine"]["z_entry"] == 2.4 and report["portfolio"]["initial_capital_eur"] == 20_000.0


def test_run_five_specification_is_reproducible(tmp_path: Path) -> None:
    """``INNER_WF_RUN5_ENGINE`` restores run 5: spec v3.1 (the unchanged default), within-group, entry ±2.1."""
    snapshot, universe = _snapshot(tmp_path)
    run5 = run_inner_walk_forward(snapshot, universe=universe, include_is_reference=False,
                                  portfolio=PortfolioConfig(initial_capital_eur=20_000.0, engine=INNER_WF_RUN5_ENGINE))
    report = to_json_dict(run5)
    assert report["engine"]["z_entry"] == 2.1 and report["scanner_deviations"] == {}
    run5b = run_inner_walk_forward(snapshot, universe=universe, include_is_reference=False)
    assert [f.models for f in run5.folds] == [f.models for f in run5b.folds]           # same pairs, only the entry differs
    assert run5b.portfolio.config.engine == INNER_WF_ENGINE                            # #10 = entry of run 4
    # #14: the historical engines keep the tax registry of #11-#13, the default prices the IT/FR FTT on top
    assert replace(INNER_WF_RUN4_ENGINE, tax_model=INNER_WF_ENGINE.tax_model) == INNER_WF_ENGINE
    assert INNER_WF_RUN4_ENGINE.tax_model == INNER_WF_RUN5_ENGINE.tax_model == TAX_MODEL_11


def test_validation_years_in_the_holdout_are_refused(tmp_path: Path) -> None:
    snapshot, universe = _snapshot(tmp_path)
    with pytest.raises(ValueError):
        run_inner_walk_forward(snapshot, universe=universe, years=(2020,))


def test_gate_evaluation() -> None:
    base = {"sharpe": 1.2, "n_trades": 40, "projected_holdout_trades": 90.0, "max_drawdown": -0.08,
            "recovery_days": 60, "recovered": True, "positive_years": 3, "max_pair_share_of_net": 0.35}
    gates = {g.gate: g for g in evaluate_gates(base, GateThresholds()) if g.binding}
    assert all(g.passed for g in gates.values())
    assert not {g.gate: g for g in evaluate_gates({**base, "sharpe": 0.79}, GateThresholds())}["G4"].passed
    assert not {g.gate: g for g in evaluate_gates({**base, "n_trades": 29}, GateThresholds())}["G5"].passed
    assert not {g.gate: g for g in evaluate_gates({**base, "projected_holdout_trades": 49.0},
                                                  GateThresholds())}["G5"].passed
    assert not {g.gate: g for g in evaluate_gates({**base, "max_drawdown": -0.151}, GateThresholds())}["G6"].passed
    assert not {g.gate: g for g in evaluate_gates({**base, "recovery_days": 120}, GateThresholds())}["G6"].passed
    plan = [g for g in evaluate_gates({**base, "sharpe": 0.9}, GateThresholds()) if not g.binding]
    assert [g.passed for g in plan] == [True, True, False]                             # 0.9 < 1.09 needed in holdout


def test_cli_saves_report_and_signals_failed_gates(tmp_path: Path) -> None:
    snapshot, _ = _snapshot(tmp_path)
    code = main(["--snapshot", str(snapshot.directory), "--no-is-reference", "--save"])  # default universe: no pairs
    assert code == 1
    report = json.loads((snapshot.directory / "inner_wf_2017-2019.json").read_text(encoding="utf-8"))
    assert report["passed"] is False and report["metrics"]["n_trades"] == 0
    assert report["engine"]["z_entry"] == 2.4 and report["scanner_rules"]["within_group_only"] is True
    assert report["scanner_rules"]["fdr_q"] == 0.25 and report["scanner_rules"]["max_beta_rel_dev"] == 0.45
    assert report["scanner_rules"]["beta_min"] == 0.4 and report["portfolio"]["initial_capital_eur"] == 20_000.0
