"""Rule change #14 (final cost lock before the holdout): Italian and French FTT.

Cost model, scanner stage 6 and the D3/D4 engines on synthetic data only - no test reads a real snapshot,
the holdout 2020-2026 stays untouched. Legal basis and dates: ``src/analysis/cost_model.py``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.cost_model import (
    DEFAULT_TAX_MODEL, FR_FTT_RULES, IT_FTT_RULES, NO_TAX_MODEL, PURCHASE_TAX_COUNTRIES, TAX_MODEL_11,
    TransactionTaxRule, round_trip_tax_bps,
)
from src.analysis.daily_scanner import scan_window
from src.backtest import holdout_trial as ht
from src.backtest.inner_walk_forward import (
    INNER_WF_ENGINE, INNER_WF_ENGINE_11, INNER_WF_RUN4_ENGINE, INNER_WF_RUN5_ENGINE, run_inner_walk_forward,
)
from src.data.daily_fetcher import build_snapshot, load_snapshot, save_snapshot
from src.data.daily_universe import DEV_END, DEV_START, EU_UTILITY_UNIVERSE, REGISTERED_MEMBERS, UniverseMember
from src.features.ou_spread import OUParams
from src.portfolio.portfolio_engine import PairSchedule, PortfolioConfig, PortfolioEngine
from src.signals.zscore_engine import EngineConfig, PairModel, simulate_pair
from src.strategies.pair_rules import Direction

TS = pd.Timestamp
SIGMA = 0.01
IT_NAMES = [m.ticker for m in EU_UTILITY_UNIVERSE if m.country == "IT"]


# --- rates: ticker- and settlement-date-exact -------------------------------------------------------
@pytest.mark.parametrize("trade_date, rate", [
    ("2013-02-26", 0.0),        # settles Thu 28.02.2013 - before the IT FTT
    ("2013-06-03", 0.0012),     # 2013: 0.12 % on-exchange (before any data window)
    ("2013-12-27", 0.0012),     # settles Tue 31.12.2013
    ("2013-12-30", 0.001),      # settles 01.01.2014 (T+2 business days, no holiday calendar)
    ("2017-06-01", 0.001),      # dev window
    ("2019-12-30", 0.001),
    ("2025-12-29", 0.001),      # settles Wed 31.12.2025 - last 0.1 % trade date
    ("2025-12-30", 0.002),      # settles 01.01.2026 - L. 199/2025: 0.2 % from 2026
    ("2026-06-01", 0.002),
])
def test_italian_ftt_rate_by_settlement_date(trade_date: str, rate: float) -> None:
    for ticker in IT_NAMES:
        assert DEFAULT_TAX_MODEL.purchase_rate(ticker, TS(trade_date)) == pytest.approx(rate), ticker


@pytest.mark.parametrize("trade_date, rate", [
    ("2012-07-27", 0.0),        # settles Tue 31.07.2012 - before the FR FTT
    ("2012-07-30", 0.002),      # settles 01.08.2012
    ("2014-06-02", 0.002),      # 2014-2016 (train windows of the inner folds)
    ("2016-12-28", 0.002),      # settles Fri 30.12.2016
    ("2016-12-29", 0.003),      # settles Mon 02.01.2017 - LF 2017: 0.3 %
    ("2019-06-03", 0.003),      # dev window
    ("2025-03-27", 0.003),      # settles Mon 31.03.2025 - last 0.3 % trade date
    ("2025-03-28", 0.004),      # settles Tue 01.04.2025 - LF 2025: 0.4 %
    ("2026-06-01", 0.004),
])
def test_french_ftt_rate_by_settlement_date(trade_date: str, rate: float) -> None:
    for ticker in ("ENGI.PA", "VIE.PA", "RUI.PA"):
        assert DEFAULT_TAX_MODEL.purchase_rate(ticker, TS(trade_date)) == pytest.approx(rate), ticker


def test_only_purchases_of_dot_mi_and_dot_pa_names_are_taxed() -> None:
    m = DEFAULT_TAX_MODEL
    assert m.order_tax_eur("ENEL.MI", 10_000.0, TS("2019-06-03")) == pytest.approx(10.0)     # purchase
    assert m.order_tax_eur("ENEL.MI", -10_000.0, TS("2019-06-03")) == 0.0                   # sale
    assert m.order_tax_eur("ENGI.PA", 10_000.0, TS("2019-06-03")) == pytest.approx(30.0)
    assert m.order_tax_eur("ENGI.PA", 10_000.0, TS("2025-06-02")) == pytest.approx(40.0)
    for ticker in ("ENEL", "ENGIE", "EDP.LS", "RWE.DE", "VER.VI", "ELI.BR", "FORTUM.HE", "NEE"):
        assert m.purchase_rate(ticker, TS("2026-06-01")) == 0.0, ticker                      # suffix, not substring
    # #14 touches nothing but .MI/.PA: every other registered name has the #11 rates on every date 2014-2026
    others = [mb.ticker for mb in REGISTERED_MEMBERS if not mb.ticker.endswith((".MI", ".PA"))]
    for day in pd.date_range("2014-01-01", "2026-12-31", freq="7D"):
        for ticker in others:
            assert m.purchase_rate(ticker, day) == TAX_MODEL_11.purchase_rate(ticker, day), (ticker, day)


def test_suffix_rules_match_the_issuer_country_of_every_registered_name() -> None:
    for member in REGISTERED_MEMBERS:
        assert member.ticker.endswith(".MI") == (member.country == "IT"), member.ticker
        assert member.ticker.endswith(".PA") == (member.country == "FR"), member.ticker
    covered = DEFAULT_TAX_MODEL.taxed_tickers(mb.ticker for mb in REGISTERED_MEMBERS)
    for member in REGISTERED_MEMBERS:
        if member.country in ("IT", "FR"):
            assert covered[member.ticker] == [f"{member.country}_FTT"], member.ticker
    # no name of a purchase-tax country is left uncovered in the holdout universe (the pre-flight warning is gone)
    assert "IT" in PURCHASE_TAX_COUNTRIES and "FR" in PURCHASE_TAX_COUNTRIES
    assert ht.unmodelled_ftt_tickers(ht.HOLDOUT_UNIVERSE) == []
    assert len(ht.unmodelled_ftt_tickers(ht.HOLDOUT_UNIVERSE, TAX_MODEL_11)) == 10
    assert ht.HOLDOUT_ENGINE.tax_model == DEFAULT_TAX_MODEL == INNER_WF_ENGINE.tax_model
    schedule = ht.tax_schedule(ht.HOLDOUT_ENGINE.tax_model, ht.HOLDOUT_UNIVERSE)      # pre-flight printout
    assert "IT_FTT" in schedule and "0.20% ab 2026-01-01" in schedule and "0.40% ab 2025-04-01" in schedule
    assert "UK_SDRT" not in schedule                                                   # no .L name in the EUR sleeve


def test_registry_rate_steps_are_contiguous_and_disjoint() -> None:
    for rules in (IT_FTT_RULES, FR_FTT_RULES):
        for old, new in zip(rules, rules[1:]):
            assert old.until == new.in_force and old.until_announced == new.announced
        assert rules[-1].until is None and len({r.name for r in rules}) == 1
    # any settlement date is covered by at most one step
    for day in pd.date_range("2012-01-02", "2027-01-01", freq="3D"):
        for rules, ticker in ((IT_FTT_RULES, "ENEL.MI"), (FR_FTT_RULES, "ENGI.PA")):
            assert sum(r.applies(ticker, day) for r in rules) <= 1


def test_until_announced_validation() -> None:
    with pytest.raises(ValueError):          # an announced end needs an end
        TransactionTaxRule("X", 0.001, TS("2020-01-01"), TS("2019-01-01"), ticker_suffix=".MI",
                           until_announced=TS("2020-06-01"))
    with pytest.raises(ValueError):          # the end cannot be announced after it happened
        TransactionTaxRule("X", 0.001, TS("2020-01-01"), TS("2019-01-01"), until=TS("2021-01-01"),
                           ticker_suffix=".MI", until_announced=TS("2021-02-01"))


# --- stage 6: only enacted law, no look-ahead -------------------------------------------------------
@pytest.mark.parametrize("ticker, known_at, start, end, rate", [
    # refits of the holdout trial (window end = known_at, horizon = the following year)
    ("ENEL.MI", "2024-12-31", "2025-01-01", "2026-01-01", 0.001),
    ("ENEL.MI", "2025-12-31", "2026-01-01", "2027-01-01", 0.002),    # L. 199/2025 published 30.12.2025
    ("ENGI.PA", "2024-12-31", "2025-01-01", "2026-01-01", 0.003),    # 0.4 % published 15.02.2025
    ("ENGI.PA", "2025-12-31", "2026-01-01", "2027-01-01", 0.004),
    # refits of the inner walk-forward (dev window)
    ("ENGI.PA", "2016-12-31", "2017-01-01", "2018-01-01", 0.003),    # LF 2017 published 30.12.2016
    ("ENGI.PA", "2015-12-31", "2016-01-01", "2016-12-31", 0.002),
    ("ENEL.MI", "2016-12-31", "2017-01-01", "2018-01-01", 0.001),
    # before a successor is enacted the old rate is believed to run on - it never drops out early
    ("ENEL.MI", "2025-12-29", "2025-12-30", "2026-12-30", 0.001),
    ("ENGI.PA", "2016-12-29", "2016-12-30", "2017-12-30", 0.002),
    ("ENGI.PA", "2025-02-14", "2025-02-15", "2026-02-15", 0.003),
])
def test_stage6_horizon_prices_only_enacted_rates(ticker: str, known_at: str, start: str, end: str,
                                                  rate: float) -> None:
    assert DEFAULT_TAX_MODEL.max_purchase_rate(ticker, TS(start), TS(end), known_at=TS(known_at)) == \
        pytest.approx(rate)


def test_known_at_belief_versus_the_law_of_the_fill_date() -> None:
    m = DEFAULT_TAX_MODEL
    assert m.purchase_rate("ENGI.PA", TS("2025-06-02"), known_at=TS("2024-12-31")) == pytest.approx(0.003)
    assert m.purchase_rate("ENGI.PA", TS("2025-06-02")) == pytest.approx(0.004)                  # engines: fill date
    assert m.purchase_rate("ENEL.MI", TS("2026-03-02"), known_at=TS("2025-06-30")) == pytest.approx(0.001)
    assert m.purchase_rate("ENEL.MI", TS("2026-03-02")) == pytest.approx(0.002)
    assert m.max_purchase_rate("ENEL.MI", TS("2025-12-30"), TS("2026-12-30")) == pytest.approx(0.002)


def test_round_trip_tax_of_it_fr_pairs_in_bps_of_gross() -> None:
    m = DEFAULT_TAX_MODEL
    y2019, y2026 = (TS("2019-01-01"), TS("2019-12-31")), (TS("2026-01-01"), TS("2026-12-31"))
    assert round_trip_tax_bps(m, "A2A.MI", "ENEL.MI", 1.0, *y2019) == pytest.approx(10.0)
    assert round_trip_tax_bps(m, "A2A.MI", "ENEL.MI", 1.0, *y2026) == pytest.approx(20.0)
    # 1e4 · (0.003 + 0.8 · 0.001) / 1.8 and 1e4 · (0.004 + 0.8 · 0.002) / 1.8
    assert round_trip_tax_bps(m, "ENGI.PA", "ENEL.MI", 0.8, *y2019) == pytest.approx(38.0 / 1.8)
    assert round_trip_tax_bps(m, "ENGI.PA", "ENEL.MI", 0.8, *y2026) == pytest.approx(56.0 / 1.8)
    # run 4's EDP.LS/ENEL.MI: the Italian leg is priced now, under the #11 registry it was not
    assert round_trip_tax_bps(m, "EDP.LS", "ENEL.MI", 1.0, *y2019) == pytest.approx(5.0)
    assert round_trip_tax_bps(TAX_MODEL_11, "EDP.LS", "ENEL.MI", 1.0, *y2019) == 0.0
    # the Iberian core pairs of runs 5b-7: untaxed in every dev year under both registries
    for dep, hedge in (("EDP.LS", "NTGY.MC"), ("ENG.MC", "RED.MC")):
        for year in (2017, 2018, 2019):
            window = (TS(f"{year}-01-01"), TS(f"{year}-12-31"))
            assert round_trip_tax_bps(m, dep, hedge, 0.9, *window) == 0.0
            assert round_trip_tax_bps(TAX_MODEL_11, dep, hedge, 0.9, *window) == 0.0


# --- engines ----------------------------------------------------------------------------------------
def _model(dep: str, hedge: str, beta: float = 0.8, half_life: float = 5.0) -> PairModel:
    phi = 2.0 ** (-1.0 / half_life)
    ou = OUParams(phi=phi, intercept=0.0, mu=0.0, sigma_eps=SIGMA * math.sqrt(1 - phi ** 2), sigma_eq=SIGMA,
                  half_life=half_life, n_obs=500)
    return PairModel(dep, hedge, beta=beta, alpha=0.1, half_life_days=half_life, ou=ou)


def _frame(z_path: list[float], model: PairModel, start: str, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(z_path)
    log_hedge = math.log(20.0) + np.cumsum(rng.normal(0.0, 0.01, n))
    close_hedge = np.exp(log_hedge)
    close_dep = np.exp(model.alpha + model.beta * log_hedge + SIGMA * np.asarray(z_path, dtype=float))
    return pd.DataFrame({"close_dep": close_dep, "close_hedge": close_hedge, "high_dep": close_dep * 1.002,
                         "low_dep": close_dep * 0.998, "high_hedge": close_hedge * 1.002,
                         "low_hedge": close_hedge * 0.998}, index=pd.bdate_range(start, periods=n))


BUY_PATH = [0, 0, 0, 0, 0, -1.0, -2.5, -2.0, -1.5, -1.0, -0.4, 0, 0, 0]
SELL_PATH = [-z for z in BUY_PATH]
CONFIG = EngineConfig(zscore_mode="ou")


@pytest.mark.parametrize("path, direction", [(BUY_PATH, Direction.BUY_PAIR), (SELL_PATH, Direction.SELL_PAIR)])
def test_engine_taxes_french_long_entry_and_italian_short_cover(path: list[float], direction: Direction) -> None:
    model = _model("ENGI.PA", "ENEL.MI")
    frame = _frame(path, model, "2019-03-04")
    t = simulate_pair(frame, model, CONFIG).trades.iloc[0]
    assert t["direction"] == direction.value
    growth_dep = t["price_dep_exit"] / t["price_dep_entry"]
    growth_hedge = t["price_hedge_exit"] / t["price_hedge_entry"]
    if direction == Direction.BUY_PAIR:     # ENGI.PA bought at entry (0.3 %), ENEL.MI short covered at exit (0.1 %)
        expected = 0.003 * t["notional_dep"] + 0.001 * abs(t["notional_hedge"] * growth_hedge)
    else:                                   # ENEL.MI bought at entry (0.1 %), ENGI.PA short covered at exit (0.3 %)
        expected = 0.001 * t["notional_hedge"] + 0.003 * abs(t["notional_dep"] * growth_dep)
    assert t["transaction_tax"] == pytest.approx(expected)
    assert t["net_pnl"] == pytest.approx(t["gross_pnl"] - t["spread_cost"] - t["commission"] - t["borrow_cost"]
                                         - t["transaction_tax"])
    old = simulate_pair(frame, model, replace(CONFIG, tax_model=TAX_MODEL_11)).trades.iloc[0]
    assert old["transaction_tax"] == 0.0                                   # #11 registry: IT/FR gap
    assert old["gross_pnl"] == pytest.approx(t["gross_pnl"]) and old["exit_date"] == t["exit_date"]
    assert old["net_pnl"] - t["net_pnl"] == pytest.approx(t["transaction_tax"])


def test_engine_charges_the_rate_of_each_fill_across_the_2025_french_step() -> None:
    model = _model("ENGI.PA", "VIE.PA", beta=1.0)
    t = simulate_pair(_frame(BUY_PATH, model, "2025-03-17"), model, CONFIG).trades.iloc[0]
    entry, exit_ = TS(t["entry_date"]), TS(t["exit_date"])
    assert DEFAULT_TAX_MODEL.purchase_rate("ENGI.PA", entry) == pytest.approx(0.003)     # fill before 28.03.2025
    assert DEFAULT_TAX_MODEL.purchase_rate("VIE.PA", exit_) == pytest.approx(0.004)      # fill from 28.03.2025
    growth_hedge = t["price_hedge_exit"] / t["price_hedge_entry"]
    expected = 0.003 * t["notional_dep"] + 0.004 * abs(t["notional_hedge"] * growth_hedge)
    assert t["transaction_tax"] == pytest.approx(expected)


def test_engine_charges_the_doubled_italian_rate_in_2026() -> None:
    model = _model("A2A.MI", "ENEL.MI", beta=1.0)
    t25 = simulate_pair(_frame(BUY_PATH, model, "2025-06-02"), model, CONFIG).trades.iloc[0]
    t26 = simulate_pair(_frame(BUY_PATH, model, "2026-06-01"), model, CONFIG).trades.iloc[0]
    assert t25["transaction_tax"] == pytest.approx(10.0, rel=0.05)         # ≈ 0.1 % of 10 000 EUR gross
    assert t26["transaction_tax"] == pytest.approx(20.0, rel=0.05)         # ≈ 0.2 %


def test_portfolio_books_the_same_it_fr_taxes_as_the_pair_engine() -> None:
    model = _model("ENGI.PA", "ENEL.MI")
    frame = _frame(BUY_PATH + SELL_PATH + [0.0] * 6, model, "2018-01-01", seed=4)
    single = simulate_pair(frame, model, CONFIG).trades
    result = PortfolioEngine([PairSchedule(model, frame)], PortfolioConfig(engine=CONFIG)).run(frame.index[0],
                                                                                                frame.index[-1])
    assert len(single) == 2 and (single["transaction_tax"] > 0).all()
    pd.testing.assert_frame_equal(single.reset_index(drop=True),
                                  result.trades[list(single.columns)].reset_index(drop=True), check_dtype=False)


# --- scanner stage 6 and the inner walk-forward on a synthetic EUR snapshot -------------------------
DATES = pd.bdate_range("2014-01-01", "2019-12-31")
PAIRS = {  # group: (dependent, hedge leg, country of the dependent, country of the hedge leg)
    "iberia_int": ("EDP.LS", "NTGY.MC", "PT", "ES"),
    "iberia_net": ("ENG.MC", "RED.MC", "ES", "ES"),
    "italy": ("A2A.MI", "ENEL.MI", "IT", "IT"),
    "france": ("ENGI.PA", "VIE.PA", "FR", "FR"),
}


def _history(log_close: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    close = np.exp(log_close)
    half_range = rng.uniform(0.003, 0.008, len(close))
    return pd.DataFrame({"open": close, "high": close * (1 + half_range), "low": close * (1 - half_range),
                         "close": close, "adj_close": np.nan, "volume": 1e6, "dividends": 0.0, "splits": 0.0},
                        index=pd.DatetimeIndex(DATES, name="date"))


def _ar1(rng: np.random.Generator, half_life: float, sigma_eq: float) -> np.ndarray:
    phi = 2.0 ** (-1.0 / half_life)
    eps = rng.normal(0.0, sigma_eq * math.sqrt(1.0 - phi * phi), len(DATES))
    out = np.empty(len(DATES))
    out[0] = eps[0]
    for t in range(1, len(DATES)):
        out[t] = phi * out[t - 1] + eps[t]
    return out


@pytest.fixture(scope="module")
def eur_snapshot(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(7)
    histories: dict[str, pd.DataFrame] = {}
    universe: list[UniverseMember] = []
    for group, (dep, hedge, c_dep, c_hedge) in PAIRS.items():
        base = math.log(20.0) + np.cumsum(rng.normal(0.0, 0.012, len(DATES)))
        histories[hedge] = _history(base, rng)
        histories[dep] = _history(0.3 + 0.9 * base + _ar1(rng, 8.0, 0.03), rng)
        universe += [UniverseMember(dep, dep, c_dep, group), UniverseMember(hedge, hedge, c_hedge, group)]
    directory = tmp_path_factory.mktemp("ftt14") / "snap"
    save_snapshot(build_snapshot(histories), directory, {"tickers": list(histories)})
    return load_snapshot(directory), universe


def test_stage6_prices_it_fr_legs_and_leaves_the_iberian_pairs_unchanged(eur_snapshot) -> None:  # type: ignore[no-untyped-def]
    snapshot, universe = eur_snapshot
    new = scan_window(snapshot, DEV_START, DEV_END, universe=universe).pairs.set_index("pair")
    old = scan_window(snapshot, DEV_START, DEV_END, universe=universe, tax_model=TAX_MODEL_11).pairs.set_index("pair")
    assert len(new) == len(PAIRS)
    for pair, row in new.iterrows():
        legs = set(str(pair).split("/"))
        if legs & {"A2A.MI", "ENEL.MI"}:
            assert row["tax_bps"] == pytest.approx(10.0)                   # both legs 0.1 %, whatever β
        elif legs & {"ENGI.PA", "VIE.PA"}:
            assert row["tax_bps"] == pytest.approx(30.0)                   # both legs 0.3 % (horizon 2020)
        else:                                                              # Iberian: ES FTT not enacted by 2019
            assert row["tax_bps"] == 0.0
            pd.testing.assert_series_equal(row, old.loc[pair], check_names=False)
        assert old.at[pair, "tax_bps"] == 0.0
        assert row["round_trip_bps"] == pytest.approx(old.at[pair, "round_trip_bps"] + row["tax_bps"])
        assert row["eg_p_bh"] == pytest.approx(old.at[pair, "eg_p_bh"])  # stage 2 does not see costs


def test_inner_walk_forward_iberian_trades_identical_it_fr_trades_taxed(eur_snapshot) -> None:  # type: ignore[no-untyped-def]
    snapshot, universe = eur_snapshot
    new = run_inner_walk_forward(snapshot, universe=universe, include_is_reference=False)
    old = run_inner_walk_forward(snapshot, universe=universe, include_is_reference=False,
                                 portfolio=PortfolioConfig(initial_capital_eur=20_000.0, engine=INNER_WF_ENGINE_11))
    assert new.portfolio.config.engine == INNER_WF_ENGINE and INNER_WF_ENGINE_11.tax_model == TAX_MODEL_11
    t_new, t_old = new.portfolio.trades.reset_index(drop=True), old.portfolio.trades.reset_index(drop=True)
    assert len(t_new) == len(t_old) > 0
    # same signals, fills and gross PnL: taxes never change a trade, only its net
    same = [c for c in t_new.columns if c not in ("transaction_tax", "net_pnl", "net_return")]
    pd.testing.assert_frame_equal(t_new[same], t_old[same], check_dtype=False)
    it_fr = t_new["pair_key"].str.contains(r"\.MI|\.PA", regex=True)
    assert it_fr.any() and (~it_fr).any()
    pd.testing.assert_frame_equal(t_new[~it_fr], t_old[~it_fr], check_dtype=False)     # Iberian: bit-identical
    assert (t_new.loc[~it_fr, "transaction_tax"] == 0.0).all()
    assert (t_new.loc[it_fr, "transaction_tax"] > 0.0).all() and (t_old.loc[it_fr, "transaction_tax"] == 0.0).all()
    assert (t_old["net_pnl"] - t_new["net_pnl"]).sum() == pytest.approx(t_new["transaction_tax"].sum())


def test_historical_engines_keep_the_tax_registry_they_ran_with() -> None:
    assert INNER_WF_ENGINE_11 == replace(INNER_WF_ENGINE, tax_model=TAX_MODEL_11)
    assert INNER_WF_RUN4_ENGINE.tax_model == INNER_WF_RUN5_ENGINE.tax_model == TAX_MODEL_11
    assert set(TAX_MODEL_11.rules) < set(DEFAULT_TAX_MODEL.rules)
    assert {r.name for r in DEFAULT_TAX_MODEL.rules} - {r.name for r in TAX_MODEL_11.rules} == {"IT_FTT", "FR_FTT"}
    assert NO_TAX_MODEL.rules == ()
