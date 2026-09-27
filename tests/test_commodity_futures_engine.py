"""Commodity futures spread engine (Frontier 2): formulas, timing, costs, sizing, metrics, verdict, report.

Offline and synthetic only: no stored futures, commodity or power file is read, so the suite never touches the real
spread series (the specification is frozen before the first real run - blind protocol as in §4g-§4i).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis import commodity_futures_engine as eng
from src.data import futures_fetcher as ff
from src.research.dsr_calculator import calculate_dsr

FROZEN_SPEC_SHA256 = "160a46aaf721ba3a7e532ccd11980e9cafe7c49d3361b2bafc194d9909d2d5ab"  # registered 2026-09-27
SMALL_SPEC = eng.FuturesSpreadSpec(trade_start="2018-01-02", trade_end="2021-12-31", z_windows=(20, 60))


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic builders
# ---------------------------------------------------------------------------------------------------------------------
def engine_frame(days: pd.DatetimeIndex, **prices: np.ndarray) -> pd.DataFrame:
    """Futures frame with the engine's columns; roll flags and neutralised changes from the data layer's rules."""
    days = pd.DatetimeIndex(days, name="date")
    n = len(days)
    defaults = {"ttf": 20.0 + 0.01 * np.arange(n), "eua": 30.0 + 0.01 * np.arange(n),
                "coal": 80.0 + 0.01 * np.arange(n), "power": 60.0 + 0.01 * np.arange(n)}
    frame = pd.DataFrame(index=days)
    for leg, inst in ff.INSTRUMENTS.items():
        price = np.asarray(prices.get(leg, defaults[leg]), dtype=float)
        roll = ff.roll_flags(days, ff.roll_days(inst.roll_offsets, days[0], days[-1]))
        chg, logchg = ff.neutralised_changes(price, roll)
        frame[f"{leg}_price"], frame[f"{leg}_roll"], frame[f"{leg}_chg"], frame[f"{leg}_logchg"] = price, roll, chg, \
            logchg
    return frame


def model_for(frame: pd.DataFrame, family: str, beta: float | None = None, time_stop: int = 50) -> eng.FamilyModel:
    return eng.FamilyModel(family=family, legs=eng.FAMILY_LEGS[family],
                           level=eng.spread_level(frame, family, eng.SPEC, beta),
                           unit_change=eng.unit_change(frame, family, eng.SPEC, beta), beta=beta, alpha=0.0,
                           eg_pvalue=0.01, halflife_bars=10.0, time_stop=time_stop, data_end=frame.index[-1])


def ou_inputs(seed: int = 3, halflife: float = 4.0, sd: float = 0.06) -> eng.StudyInputs:
    """TTF = EUA · exp(0.3 + OU): a tradeable, strongly mean-reverting log spread; power/coal random walks."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2017-10-23", "2021-12-31")
    n = len(days)
    phi = 0.5 ** (1.0 / halflife)
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = phi * ou[i - 1] + rng.normal(0.0, sd * math.sqrt(1 - phi ** 2))
    eua = 25.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))
    ttf = eua * np.exp(0.3 + ou)
    power = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))
    coal = 80.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n)))
    return eng.StudyInputs(frame=engine_frame(days, ttf=ttf, eua=eua, power=power, coal=coal), meta={"synthetic": 1})


def rw_inputs(seed: int = 11) -> eng.StudyInputs:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2017-10-23", "2021-12-31")
    n = len(days)
    walk = {leg: start * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
            for leg, start, vol in (("ttf", 20.0, 0.03), ("eua", 25.0, 0.02), ("coal", 80.0, 0.015),
                                    ("power", 50.0, 0.03))}
    return eng.StudyInputs(frame=engine_frame(days, **walk), meta={"synthetic": 1})


# ---------------------------------------------------------------------------------------------------------------------
# Specification and governance
# ---------------------------------------------------------------------------------------------------------------------
def test_specification_is_frozen() -> None:
    assert eng.SPEC.sha256() == FROZEN_SPEC_SHA256, "Spezifikation geändert: neue Registrierung nötig"
    assert eng.SPEC.z_windows == (20, 60, 120) and eng.SPEC.entry_z == 2.0 and eng.SPEC.stop_z == 3.8
    assert eng.SPEC.commission_per_lot_eur == 1.25 and eng.SPEC.spread_bps_round_trip == 2.0 and eng.SPEC.ftt_bps == 0
    assert eng.SPEC.eta_gas == 0.50 and eng.SPEC.e_gas == 0.375 and eng.SPEC.coal_mwh_th_per_t == pytest.approx(6.978)
    assert eng.SPEC.trade_start == "2018-01-02" and eng.SPEC.dsr_trials == 14 and eng.SPEC.power_zone == ff.POWER_ZONE


def test_spec_rejects_inconsistent_settings() -> None:
    with pytest.raises(ValueError):
        eng.FuturesSpreadSpec(exit_z=2.5)
    with pytest.raises(ValueError):
        eng.FuturesSpreadSpec(z_windows=(60, 20))
    with pytest.raises(ValueError):
        eng.FuturesSpreadSpec(stress_cost_bps=7.0)
    with pytest.raises(ValueError):
        eng.FuturesSpreadSpec(families=("css", "brent"))


def test_module_never_touches_the_trial_log() -> None:
    tree = ast.parse(Path(eng.__file__).read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
        {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not names & {"register_trial", "DSR_TRIAL_LOG_PATH", "TRIAL_LOG_PATH", "load_trial_log"}


# ---------------------------------------------------------------------------------------------------------------------
# Formulas and signal
# ---------------------------------------------------------------------------------------------------------------------
def test_spread_formulas_by_hand() -> None:
    days = pd.bdate_range("2019-07-08", periods=3)
    frame = engine_frame(days, power=np.array([90.0, 100.0, -5.0]), ttf=np.array([20.0, 30.0, 10.0]),
                         eua=np.array([40.0, 80.0, 20.0]), coal=np.array([69.78, 139.56, 0.0]))
    css = eng.spread_level(frame, "css")
    assert css.tolist() == pytest.approx([90 - 40 - 15, 100 - 60 - 30, -5 - 20 - 7.5])
    cds = eng.spread_level(frame, "cds")
    assert cds.iloc[0] == pytest.approx(90 - 10 / 0.38 - 0.85 * 40)            # 69.78 EUR/t = 10 EUR/MWh_th
    s = eng.spread_level(frame, "ttf_eua", beta=0.5)
    assert s.iloc[1] == pytest.approx(math.log(30) - 0.5 * math.log(80))
    w = eng.unit_weights("css")
    assert w == {"power": 1.0, "ttf": -2.0, "eua": -0.375}
    with pytest.raises(eng.FuturesStudyError):
        eng.spread_level(frame, "ttf_eua")


def test_rolling_z_includes_t_and_ignores_later_prices() -> None:
    rng = np.random.default_rng(1)
    level = pd.Series(rng.normal(size=80), index=pd.bdate_range("2019-01-01", periods=80))
    z = eng.rolling_z(level, 20)
    window = level.iloc[40:60]
    assert z.iloc[59] == pytest.approx((level.iloc[59] - window.mean()) / window.std(ddof=1))
    assert z.iloc[:19].isna().all() and np.isfinite(z.iloc[19])
    changed = level.copy()
    changed.iloc[60:] += 100.0
    pd.testing.assert_series_equal(eng.rolling_z(changed, 20).iloc[:60], z.iloc[:60])


def test_entry_and_exit_rules_are_direction_aware() -> None:
    assert eng.entry_direction(2.0) == eng.SHORT and eng.entry_direction(-2.5) == eng.LONG
    assert eng.entry_direction(1.99) == 0 and eng.entry_direction(3.8) == 0 and eng.entry_direction(float("nan")) == 0
    assert eng.exit_reason(eng.LONG, -4.0, 1, 10) == eng.EXIT_HARD_STOP
    assert eng.exit_reason(eng.LONG, -0.5, 1, 10) == eng.EXIT_REVERSAL
    assert eng.exit_reason(eng.LONG, 3.0, 1, 10) == eng.EXIT_REVERSAL        # overshoot is a reversal, not a stop
    assert eng.exit_reason(eng.LONG, 4.0, 1, 10) == eng.EXIT_REVERSAL
    assert eng.exit_reason(eng.SHORT, -4.0, 1, 10) == eng.EXIT_REVERSAL
    assert eng.exit_reason(eng.SHORT, 3.9, 1, 10) == eng.EXIT_HARD_STOP
    assert eng.exit_reason(eng.SHORT, 1.0, 9, 10) is None
    assert eng.exit_reason(eng.SHORT, 1.0, 10, 10) == eng.EXIT_TIME_STOP
    assert eng.exit_reason(eng.LONG, float("nan"), 3, 10) is None
    assert eng.time_stop_from_halflife(10.0) == 25 and eng.time_stop_from_halflife(1.0) == 5
    assert eng.time_stop_from_halflife(float("nan")) == 120 and eng.time_stop_from_halflife(100.0) == 120


# ---------------------------------------------------------------------------------------------------------------------
# Execution, costs, sizing
# ---------------------------------------------------------------------------------------------------------------------
def test_fill_costs_by_hand() -> None:
    costs = eng.fill_costs({"ttf": 1460.0, "eua": -1000.0}, {"ttf": 20.0, "eua": 50.0}, opening=True)
    assert costs["notional"] == pytest.approx(79_200.0)
    assert costs["spread"] == pytest.approx(79_200.0 * 1e-4)                   # half of 2 bps per fill
    assert costs["commission"] == pytest.approx(1.25 * (2.0 + 1.0))            # 2 TTF lots + 1 EUA lot
    assert costs["ftt"] == 0.0
    taxed = eng.FuturesSpreadSpec(ftt_bps=10.0)
    assert eng.fill_costs({"ttf": 1460.0, "eua": -1000.0}, {"ttf": 20.0, "eua": 50.0}, opening=True,
                          spec=taxed)["ftt"] == pytest.approx(29.2)             # bought leg at entry = TTF
    assert eng.fill_costs({"ttf": 1460.0, "eua": -1000.0}, {"ttf": 20.0, "eua": 50.0}, opening=False,
                          spec=taxed)["ftt"] == pytest.approx(50.0)             # bought back at exit = EUA


def test_entry_sizing_hits_the_gross_notional() -> None:
    days = pd.bdate_range("2019-07-08", periods=3)
    frame = engine_frame(days)
    css_model = model_for(frame, "css")
    px = {"power": 60.0, "ttf": 20.0, "eua": 30.0}
    q = eng.entry_quantities("css", eng.SHORT, px, css_model)
    assert sum(abs(q[k]) * px[k] for k in q) == pytest.approx(1_000_000.0)
    assert q["power"] < 0 < q["ttf"] and q["eua"] > 0                           # short spread: short power, long fuel
    assert q["ttf"] / q["power"] == pytest.approx(-2.0) and q["eua"] / q["power"] == pytest.approx(-0.375)
    pair = model_for(frame, "ttf_eua", beta=0.5)
    q2 = eng.entry_quantities("ttf_eua", eng.LONG, {"ttf": 20.0, "eua": 50.0}, pair)
    assert q2["ttf"] * 20.0 == pytest.approx(1e6 / 1.5) and -q2["eua"] * 50.0 == pytest.approx(0.5e6 / 1.5)
    assert eng.entry_quantities("ttf_eua", eng.LONG, {"ttf": 20.0, "eua": 50.0}, model_for(frame, "ttf_eua", -0.2)) \
        is None
    negative = {"power": -10.0, "ttf": 20.0, "eua": 30.0}                     # negative day-ahead price
    q3 = eng.entry_quantities("css", eng.LONG, negative, css_model)
    assert sum(abs(q3[k]) * abs(negative[k]) for k in q3) == pytest.approx(1_000_000.0)


def test_fill_at_next_settlement_and_mark_to_market_timeline() -> None:
    days = pd.bdate_range("2019-07-08", periods=10)                            # no roll day inside
    ttf = np.array([20, 20, 19, 20, 21, 23, 22, 24, 26, 25], dtype=float)    # signal-day ≠ fill-day prices
    eua = np.array([30, 30, 29, 30, 30, 31, 31, 32, 33, 32], dtype=float)
    frame = engine_frame(days, ttf=ttf, eua=eua)
    model = model_for(frame, "ttf_eua", beta=1.0)
    z = pd.Series(0.0, index=days)
    z.iloc[2] = -2.5                                                           # long signal at the close of day 2
    z.iloc[3:6] = -1.5
    z.iloc[6] = 0.0                                                            # reversal at the close of day 6
    sim = eng.simulate(frame, model, z, days[0], days[-1])
    trade = sim.trades.iloc[0]
    assert len(sim.trades) == 1 and trade["entry_day"] == days[3] and trade["exit_day"] == days[7]
    assert trade["signal_day"] == days[2] and trade["exit_signal_day"] == days[6] and trade["exit_reason"] == "reversal"
    q_ttf, q_eua = trade["q_ttf"], trade["q_eua"]
    assert q_ttf * 20.0 == pytest.approx(5e5) and q_eua * 30.0 == pytest.approx(-5e5)
    expected = [0, 0, 0, 0, q_ttf * 1 + 0, q_ttf * 2 + q_eua * 1, q_ttf * -1, q_ttf * 2 + q_eua * 1, 0, 0]
    assert sim.daily["gross"].tolist() == pytest.approx(expected)
    assert (sim.daily["cost"] > 0).tolist() == [False, False, False, True, False, False, False, True, False, False]
    assert trade["gross_pnl"] == pytest.approx(sum(expected))
    assert trade["exit_ttf"] == 24.0 and trade["entry_ttf"] == 20.0 and trade["holding_days"] == 4
    assert trade["net_pnl"] == pytest.approx(sum(expected) - sim.daily["cost"].sum())
    assert sim.daily["net"].sum() == pytest.approx(trade["net_pnl"])


def test_roll_day_change_carries_no_pnl() -> None:
    days = pd.bdate_range("2019-08-20", "2019-09-13")
    ttf = np.where(days >= pd.Timestamp("2019-08-30"), 30.0, 20.0)             # splice on the last weekday of August
    frame = engine_frame(days, ttf=ttf, eua=np.full(len(days), 30.0))
    model = model_for(frame, "ttf_eua", beta=1.0)
    z = pd.Series(-1.0, index=days)
    z.iloc[0] = -2.5
    sim = eng.simulate(frame, model, z, days[0], days[-1])
    assert sim.daily["gross"].abs().sum() == 0.0 and len(sim.trades) == 1


def test_window_end_closes_and_no_entry_on_the_last_two_days() -> None:
    days = pd.bdate_range("2019-07-08", periods=8)
    frame = engine_frame(days)
    model = model_for(frame, "ttf_eua", beta=1.0)
    z = pd.Series(-1.0, index=days)
    z.iloc[1] = -2.5
    sim = eng.simulate(frame, model, z, days[0], days[-1])
    assert sim.trades.iloc[0]["exit_reason"] == eng.EXIT_WINDOW_END and sim.trades.iloc[0]["exit_day"] == days[-1]
    late = pd.Series(0.0, index=days)
    late.iloc[-2] = -2.5
    assert eng.simulate(frame, model, late, days[0], days[-1]).trades.empty


def test_trades_are_invariant_to_prices_after_their_exit() -> None:
    inputs = ou_inputs()
    frame = inputs.frame
    model = eng.fit_family(frame, "ttf_eua", frame.index[50:600])
    z = eng.rolling_z(model.level, 20)
    base = eng.simulate(frame, model, z, frame.index[100], frame.index[-1]).trades
    cut = frame.index[700]
    shocked = frame.copy()
    later = shocked.index > cut
    shocked.loc[later, "ttf_price"] *= 3.0
    shocked_model = eng.FamilyModel(**{**{f: getattr(model, f) for f in model.__dataclass_fields__},
                                       "level": eng.spread_level(shocked, "ttf_eua", beta=model.beta)})
    z2 = eng.rolling_z(shocked_model.level, 20)
    other = eng.simulate(shocked, shocked_model, z2, frame.index[100], frame.index[-1]).trades
    done = base[base["exit_day"] < cut]
    pd.testing.assert_frame_equal(done.reset_index(drop=True), other.iloc[:len(done)].reset_index(drop=True))


# ---------------------------------------------------------------------------------------------------------------------
# Metrics, DSR, selection
# ---------------------------------------------------------------------------------------------------------------------
def test_window_metrics_arithmetic() -> None:
    days = pd.bdate_range("2021-12-27", periods=6)
    daily = pd.DataFrame({"gross": [0, 1000.0, -3000.0, 500.0, 0, 2000.0], "fill_notional": [1e6, 0, 0, 1e6, 1e6, 1e6],
                          "spread": [100.0, 0, 0, 100.0, 100.0, 100.0], "commission": [10.0, 0, 0, 10.0, 10.0, 10.0],
                          "ftt": 0.0, "position": [1, 1, 1, 0, 1, 0]}, index=days)
    daily["cost"] = daily["spread"] + daily["commission"] + daily["ftt"]
    daily["net"] = daily["gross"] - daily["cost"]
    daily["gross_ttf"], daily["gross_eua"] = daily["gross"], 0.0
    trades = pd.DataFrame({"net_pnl": [-2220.0, 1780.0], "holding_days": [3, 2], "exit_reason": ["hard_stop", "reversal"]})
    m = eng.window_metrics(eng.SimResult(trades, daily, days[0], days[-1]), ("ttf", "eua"))
    assert m["n_trades"] == 2 and m["win_rate"] == 0.5 and m["net_pnl"] == pytest.approx(500.0 - 440.0)
    assert m["max_drawdown_eur"] == pytest.approx(-3000.0)                    # peak +890 → trough −2110
    assert m["breakeven_bps_round_trip"] == pytest.approx(2e4 * (500.0 - 40.0) / 4e6)
    assert m["cost_sensitivity"]["0"]["net_pnl"] == pytest.approx(500.0 - 40.0)
    assert m["cost_sensitivity"]["10"]["net_pnl"] == pytest.approx(500.0 - 40.0 - 4e6 * 5e-4)
    assert m["yearly_net_pnl"]["2022"] == pytest.approx(1890.0)               # 2022-01-03 is the only 2022 day
    assert m["net_pnl_ex_crisis"] == pytest.approx(60.0 - 1890.0)
    assert m["gross_non_tradeable"] == 0.0 and m["gross_tradeable"] == pytest.approx(500.0)
    assert m["exposure_share"] == pytest.approx(4 / 6) and m["avg_holding_days"] == pytest.approx(2.5)


def test_dsr_deflates_by_all_variants_with_a_variance_floor() -> None:
    rng = np.random.default_rng(0)
    metrics = {}
    for i, key in enumerate(("a", "b", "c")):
        r = pd.Series(rng.normal(0.0005 * i, 0.01, 500))
        sk, ku = float(r.skew()), float(r.kurt() + 3)
        sr = float(r.mean() / r.std() * math.sqrt(252))
        metrics[key] = {w: {"sharpe_net": sr, "sharpe_per_period": sr / math.sqrt(252), "n_days": 500,
                            "skewness": sk, "kurtosis": ku} for w in eng.WINDOWS}
    info = eng.add_dsr(metrics)
    per = [m["full"]["sharpe_per_period"] for m in metrics.values()]
    var = max(float(np.var(per, ddof=1)), 1 / 499)
    want = calculate_dsr(metrics["b"]["full"]["sharpe_net"], 14, 500, metrics["b"]["full"]["skewness"],
                         metrics["b"]["full"]["kurtosis"], trial_sr_variance=var)[2]
    assert metrics["b"]["full"]["dsr"] == pytest.approx(want) and info["full"]["n_variants"] == 3
    same = {k: {w: {"sharpe_net": 1.0, "sharpe_per_period": 1.0 / math.sqrt(252), "n_days": 500, "skewness": 0.0,
                    "kurtosis": 3.0} for w in eng.WINDOWS} for k in ("a", "b")}
    eng.add_dsr(same)
    assert same["a"]["test"]["dsr_variance"] == pytest.approx(1 / 499)       # floor when the variants agree
    assert same["a"]["test"]["dsr"] == pytest.approx(calculate_dsr(1.0, 14, 500, trial_sr_variance=1 / 499)[2])


def test_selection_prefers_train_sharpe_and_larger_window_on_ties() -> None:
    metrics = {eng.variant_key("css", w): {"train": {"sharpe_net": s}} for w, s in ((20, 0.5), (60, 0.8), (120, 0.3))}
    assert eng.select_window(metrics, "css") == 60
    tie = {eng.variant_key("css", w): {"train": {"sharpe_net": 0.5 + (1e-9 if w == 20 else 0.0)}}
           for w in (20, 60, 120)}
    assert eng.select_window(tie, "css") == 120


# ---------------------------------------------------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------------------------------------------------
def test_injected_tradeable_mean_reversion_is_recovered_and_non_tradeable_power_fails() -> None:
    result = eng.run_analysis(ou_inputs(), SMALL_SPEC)
    ttf_eua = result["verdicts"]["ttf_eua"]
    assert result["params"]["ttf_eua"]["beta"] == pytest.approx(1.0, abs=0.05)
    assert result["params"]["ttf_eua"]["eg_pvalue"] < 0.01
    assert result["params"]["ttf_eua"]["halflife_bars"] == pytest.approx(4.0, abs=1.5)
    checks = ttf_eua["checks"]
    assert checks["tradeable"] and checks["premise"] and checks["oos_sharpe_positive"] and checks["oos_stress_positive"]
    chosen = result["metrics"][ttf_eua["variant"]]
    assert chosen["test"]["sharpe_net"] > 1.0 and chosen["full"]["net_pnl"] > 0 and 0 < chosen["test"]["dsr"] < 1
    assert chosen["full"]["gross_non_tradeable"] == 0.0
    assert "tradeable" in result["verdicts"]["css"]["failed"] and not result["verdicts"]["css"]["passed"]
    assert "tradeable" in result["verdicts"]["cds"]["failed"]
    w = result["windows"]
    assert w.test_start > w.train_end and w.embargo_days == max(p["time_stop"] for p in result["params"].values()) + 1
    trades = result["test_trades"][ttf_eua["variant"]]
    assert (trades["entry_day"] > trades["signal_day"]).all() and (trades["entry_day"] >= w.test_start).all()


def test_verdict_passes_only_when_every_check_holds() -> None:
    days = pd.bdate_range("2019-07-08", periods=3)
    frame = engine_frame(days)
    good = {"test": {"sharpe_net": 1.2, "dsr": 0.97, "cost_sensitivity": {"10": {"net_pnl": 5.0}}},
            "full": {"net_pnl_ex_crisis": 3.0}}
    pair = model_for(frame, "ttf_eua", beta=0.8)
    assert eng.family_verdict("ttf_eua", pair, good)["passed"]
    assert eng.family_verdict("css", model_for(frame, "css"), good)["failed"] == ["tradeable"]
    weak = eng.FamilyModel(**{**{f: getattr(pair, f) for f in pair.__dataclass_fields__}, "eg_pvalue": 0.2})
    assert eng.family_verdict("ttf_eua", weak, good)["failed"] == ["premise"]
    for path, value, name in ((("test", "sharpe_net"), -0.1, "oos_sharpe_positive"), (("test", "dsr"), 0.94, "oos_dsr"),
                              (("full", "net_pnl_ex_crisis"), -1.0, "ex_crisis_positive")):
        bad = {k: dict(v) for k, v in good.items()}
        bad[path[0]][path[1]] = value
        assert eng.family_verdict("ttf_eua", pair, bad)["failed"] == [name]
    stress = {k: dict(v) for k, v in good.items()}
    stress["test"]["cost_sensitivity"] = {"10": {"net_pnl": -1.0}}
    assert eng.family_verdict("ttf_eua", pair, stress)["failed"] == ["oos_stress_positive"]


def test_martingale_prices_do_not_pass() -> None:
    result = eng.run_analysis(rw_inputs(), SMALL_SPEC)
    assert not any(v["passed"] for v in result["verdicts"].values())


def test_power_check_separates_martingales_from_an_injected_edge() -> None:
    table = eng.power_check(ou_inputs(), [1, 2], SMALL_SPEC)
    assert set(table["kind"]) == {"martingale", "injected_ou"} and len(table) == 2 * 2 * 3
    assert not table.loc[table["kind"] == "martingale", "passed"].any()
    assert not table.loc[table["family"] != "ttf_eua", "passed"].any()        # power leg never tradeable
    injected = table[(table["kind"] == "injected_ou") & (table["family"] == "ttf_eua")]
    assert (injected["test_sharpe"] > 0).all()
    summary = eng.power_summary(table)
    assert {"pass_rate", "median_test_sharpe", "median_test_dsr"} <= set(summary.columns)


def test_report_and_json_round_trip_keep_the_manual_block(tmp_path: Path) -> None:
    result = eng.run_analysis(ou_inputs(), SMALL_SPEC)
    result["power_check"] = eng.power_summary(eng.power_check(ou_inputs(), [1], SMALL_SPEC))
    js, md = tmp_path / "s.json", tmp_path / "r.md"
    eng.write_outputs(result, js, md, commit="abc123")
    text = md.read_text(encoding="utf-8")
    assert eng.MANUAL_BEGIN in text and "## 4. Urteil je Familie" in text and "❌ **nein**" in text
    assert "## 10. Teststärke" in text
    md.write_text(text.replace("_Noch nicht kommentiert", "HANDNOTIZ _Noch nicht kommentiert"), encoding="utf-8")
    eng.write_outputs(result, js, md, commit="abc123")
    assert "HANDNOTIZ" in md.read_text(encoding="utf-8")
    loaded = json.loads(js.read_text(encoding="utf-8"))
    assert loaded["spec_sha256"] == SMALL_SPEC.sha256() and loaded["code_commit"] == "abc123"
    assert loaded["instruments"]["power"]["tradeable"] is False
    assert set(loaded["verdicts"]) == {"css", "cds", "ttf_eua"} and "trial" in loaded["status"]
    assert len(loaded["power_check"]) == 6


def test_plumbing_inputs_carry_no_real_prices() -> None:
    real = ou_inputs()
    syn = eng.synthetic_inputs(real, seed=5)
    for leg in ff.INSTRUMENTS:
        a, b = real.frame[f"{leg}_price"].to_numpy(), syn.frame[f"{leg}_price"].to_numpy()
        assert not np.isclose(a, b).any()
        assert np.array_equal(real.frame[f"{leg}_roll"].to_numpy(), syn.frame[f"{leg}_roll"].to_numpy())
    assert syn.meta["synthetic_seed"] == 5
