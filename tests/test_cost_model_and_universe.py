"""Rule change #11: purchase taxes (ES FTT, UK SDRT), UK sleeve, currency-safe scanner, availability check."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.cost_model import (
    DEFAULT_TAX_MODEL, ES_FTT_TICKERS, NO_TAX_MODEL, TransactionTaxModel, TransactionTaxRule, round_trip_tax_bps,
)
from src.analysis.daily_scanner import SelectionRules, benjamini_hochberg, candidate_pairs, fdr_by_family, scan_window
from src.data.daily_fetcher import (
    build_snapshot, dividend_adjustment_factors, load_snapshot, normalize_history, save_snapshot,
)
from src.data.daily_universe import (
    DAILY_RESEARCH_UNIVERSE, DAILY_RESEARCH_UNIVERSE_12, DEV_END, DEV_START, EU_UTILITY_UNIVERSE, EXTENSION_CANDIDATES,
    GROUP_UK, UK_UTILITY_UNIVERSE, UniverseMember,
)
from src.data.universe_availability import AVAILABILITY_END_EXCLUSIVE, check_availability, summary_by_sleeve
from src.features.ou_spread import OUParams
from src.portfolio.portfolio_engine import PairSchedule, PortfolioConfig, PortfolioEngine
from src.signals.zscore_engine import EngineConfig, PairModel, simulate_pair
from src.strategies.pair_rules import Direction

TS = pd.Timestamp
SIGMA = 0.01


# --- cost model -------------------------------------------------------------------------------
def test_spanish_ftt_is_trade_date_exact_with_t_plus_2_settlement() -> None:
    m = DEFAULT_TAX_MODEL
    assert m.purchase_rate("NTGY.MC", TS("2021-01-13")) == 0.0          # settles Fri 15.01. < in force 16.01.
    assert m.purchase_rate("NTGY.MC", TS("2021-01-14")) == pytest.approx(0.002)   # settles Mon 18.01.
    for ticker in ES_FTT_TICKERS:
        assert m.purchase_rate(ticker, TS("2019-06-03")) == 0.0          # dev window: no FTT
        assert m.purchase_rate(ticker, TS("2024-06-03")) == pytest.approx(0.002)
    assert m.purchase_rate("FER.MC", TS("2023-06-13")) == pytest.approx(0.002)
    assert m.purchase_rate("FER.MC", TS("2023-06-16")) == 0.0            # Dutch seat since 16.06.2023
    assert m.purchase_rate("EDP.LS", TS("2024-06-03")) == 0.0            # Portugal: no FTT
    assert NO_TAX_MODEL.purchase_rate("NTGY.MC", TS("2024-06-03")) == 0.0


def test_uk_stamp_duty_on_every_dot_l_ticker_over_the_whole_dev_window() -> None:
    m = DEFAULT_TAX_MODEL
    for ticker in ("NG.L", "SSE.L", "CNA.L", "UU.L"):
        assert m.purchase_rate(ticker, TS("2014-01-02")) == pytest.approx(0.005)
        assert m.purchase_rate(ticker, TS("2025-01-02")) == pytest.approx(0.005)
    assert m.purchase_rate("NGG", TS("2018-01-02")) == 0.0               # suffix rule, not a substring rule
    assert m.order_tax_eur("NG.L", 1_000.0, TS("2018-01-02")) == pytest.approx(5.0)   # purchase
    assert m.order_tax_eur("NG.L", -1_000.0, TS("2018-01-02")) == 0.0                 # sale


def test_horizon_pricing_counts_only_enacted_taxes() -> None:
    m = DEFAULT_TAX_MODEL
    assert m.max_purchase_rate("RED.MC", TS("2021-01-01"), TS("2021-12-31"), known_at=TS("2020-12-31")) == \
        pytest.approx(0.002)                                             # law published 16.10.2020
    assert m.max_purchase_rate("RED.MC", TS("2021-01-01"), TS("2021-12-31"), known_at=TS("2020-06-30")) == 0.0
    assert m.max_purchase_rate("RED.MC", TS("2017-01-01"), TS("2020-12-31")) == 0.0   # every dev-window scan
    # the boundary inside a horizon is found, not only its end points
    assert m.max_purchase_rate("FER.MC", TS("2023-01-02"), TS("2023-12-29")) == pytest.approx(0.002)
    with pytest.raises(ValueError):
        m.max_purchase_rate("RED.MC", TS("2021-01-02"), TS("2021-01-01"))


def test_round_trip_tax_in_bps_of_gross_exposure() -> None:
    m = DEFAULT_TAX_MODEL
    # both legs taxed: 1e4 · (0.005 + 0.8·0.005) / 1.8 = 50 bps whatever β
    assert round_trip_tax_bps(m, "NG.L", "SSE.L", 0.8, TS("2017-01-01"), TS("2017-12-31")) == pytest.approx(50.0)
    # one Spanish leg after 2021: 1e4 · (0 + 1.0·0.002) / 2 = 10 bps; in the dev window 0
    assert round_trip_tax_bps(m, "EDP.LS", "NTGY.MC", 1.0, TS("2021-01-01"), TS("2021-12-31")) == pytest.approx(10.0)
    assert round_trip_tax_bps(m, "ENG.MC", "RED.MC", 0.9, TS("2018-01-01"), TS("2018-12-31")) == 0.0


def test_tax_rule_validation() -> None:
    with pytest.raises(ValueError):
        TransactionTaxRule("X", 0.2, TS("2021-01-01"), TS("2020-01-01"), tickers=frozenset({"A"}))   # 20 %
    with pytest.raises(ValueError):
        TransactionTaxRule("X", 0.002, TS("2021-01-01"), TS("2021-06-01"), tickers=frozenset({"A"}))  # announced late
    with pytest.raises(ValueError):
        TransactionTaxRule("X", 0.002, TS("2021-01-01"), TS("2020-01-01"))                        # no scope


def test_registry_covers_every_taxed_member_of_the_research_universe() -> None:
    covered = DEFAULT_TAX_MODEL.taxed_tickers(m.ticker for m in DAILY_RESEARCH_UNIVERSE_12)
    for member in DAILY_RESEARCH_UNIVERSE_12:
        expected = {"ES": ["ES_FTT"], "GB": ["UK_SDRT"], "IT": ["IT_FTT"], "FR": ["FR_FTT"]}.get(member.country, [])
        assert covered[member.ticker] == expected, member.ticker          # IT/FR FTT since #14 (gap of #11 closed)


# --- engines ----------------------------------------------------------------------------------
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


@pytest.mark.parametrize("path, direction", [(BUY_PATH, Direction.BUY_PAIR), (SELL_PATH, Direction.SELL_PAIR)])
def test_engine_taxes_the_long_entry_and_the_short_cover(path: list[float], direction: Direction) -> None:
    model = _model("NG.L", "SSE.L")
    frame = _frame(path, model, "2018-01-01")
    config = EngineConfig(zscore_mode="ou")
    t = simulate_pair(frame, model, config).trades.iloc[0]
    assert t["direction"] == direction.value
    growth_dep = t["price_dep_exit"] / t["price_dep_entry"]
    growth_hedge = t["price_hedge_exit"] / t["price_hedge_entry"]
    if direction == Direction.BUY_PAIR:     # long NG.L bought at entry, short SSE.L bought back at exit
        expected = 0.005 * t["notional_dep"] + 0.005 * abs(t["notional_hedge"] * growth_hedge)
    else:                                   # long SSE.L bought at entry, short NG.L bought back at exit
        expected = 0.005 * t["notional_hedge"] + 0.005 * abs(t["notional_dep"] * growth_dep)
    assert t["transaction_tax"] == pytest.approx(expected)
    assert t["transaction_tax"] == pytest.approx(50.0, rel=0.05)          # ≈ 0.5 % of 10 000 EUR gross (drift)
    assert t["net_pnl"] == pytest.approx(t["gross_pnl"] - t["spread_cost"] - t["commission"] - t["borrow_cost"]
                                         - t["transaction_tax"])
    untaxed = simulate_pair(frame, model, EngineConfig(zscore_mode="ou", tax_model=NO_TAX_MODEL)).trades.iloc[0]
    assert untaxed["transaction_tax"] == 0.0
    assert untaxed["net_pnl"] - t["net_pnl"] == pytest.approx(t["transaction_tax"])


def test_spanish_ftt_leaves_dev_trades_unchanged_and_hits_holdout_trades() -> None:
    model = _model("EDP.LS", "NTGY.MC", beta=1.0)
    config = EngineConfig(zscore_mode="ou")
    dev = simulate_pair(_frame(BUY_PATH, model, "2019-03-04"), model, config).trades.iloc[0]
    assert dev["transaction_tax"] == 0.0                                  # 2019: FTT not in force
    holdout = simulate_pair(_frame(BUY_PATH, model, "2022-03-07"), model, config).trades.iloc[0]
    growth_hedge = holdout["price_hedge_exit"] / holdout["price_hedge_entry"]
    # BUY_PAIR: EDP.LS (PT, untaxed) bought at entry, NTGY.MC short covered at exit → 0.2 % of the cover
    assert holdout["transaction_tax"] == pytest.approx(0.002 * abs(holdout["notional_hedge"] * growth_hedge))


def test_portfolio_books_the_same_taxes_as_the_pair_engine() -> None:
    model = _model("NG.L", "SSE.L")
    frame = _frame(BUY_PATH + SELL_PATH + [0.0] * 6, model, "2018-01-01", seed=4)
    config = EngineConfig(zscore_mode="ou")
    single = simulate_pair(frame, model, config).trades
    result = PortfolioEngine([PairSchedule(model, frame)], PortfolioConfig(engine=config)).run(frame.index[0],
                                                                                                frame.index[-1])
    assert len(single) == 2 and (single["transaction_tax"] > 0).all()
    pd.testing.assert_frame_equal(single.reset_index(drop=True),
                                  result.trades[list(single.columns)].reset_index(drop=True), check_dtype=False)
    # the entry tax is part of the unrealized PnL while the position is open (MtM − entry costs)
    first = single.iloc[0]
    day = result.daily.loc[first["entry_date"]]
    assert day["unrealized_pnl"] <= -0.005 * first["notional_dep"] + 1e-9


# --- universe ---------------------------------------------------------------------------------
def test_uk_sleeve_is_separate_and_eur_sleeve_unchanged() -> None:
    assert [m.ticker for m in UK_UTILITY_UNIVERSE] == ["CNA.L", "NG.L", "SSE.L"]
    assert all(m.currency == "GBP" and m.quote_currency == "GBp" and m.group == GROUP_UK for m in UK_UTILITY_UNIVERSE)
    assert len(EU_UTILITY_UNIVERSE) == 25 and all(m.currency == "EUR" for m in EU_UTILITY_UNIVERSE)
    assert DAILY_RESEARCH_UNIVERSE[:25] == EU_UTILITY_UNIVERSE           # order (pair orientation) preserved
    tickers = [m.ticker for m in DAILY_RESEARCH_UNIVERSE_12 + EXTENSION_CANDIDATES]
    assert len(tickers) == len(set(tickers))                             # candidates are not in the universe
    assert UK_UTILITY_UNIVERSE[0].traded_value_to_eur == pytest.approx(0.01 * 1.07)
    with pytest.raises(ValueError):
        UniverseMember("X.L", "X", "GB", GROUP_UK, currency="GBP", quote_currency="EUR")
    with pytest.raises(ValueError):
        UniverseMember("X", "X", "CH", "g", currency="CHF", quote_currency="CHF")


def test_pairs_never_cross_currencies() -> None:
    members = [UniverseMember("A", "A", "DE", "g"), UniverseMember("B", "B", "DE", "g"),
               UniverseMember("C.L", "C", "GB", "g", currency="GBP", quote_currency="GBp"),
               UniverseMember("D.L", "D", "GB", "h", currency="GBP", quote_currency="GBp")]
    within = {(a.ticker, b.ticker) for a, b in candidate_pairs(members, within_group_only=True)}
    cross = {(a.ticker, b.ticker) for a, b in candidate_pairs(members, within_group_only=False)}
    assert within == {("A", "B")}
    assert cross == {("A", "B"), ("C.L", "D.L")}                         # cross-group, never cross-currency


def test_benjamini_hochberg_runs_per_currency_sleeve() -> None:
    p = pd.Series([0.001, 0.02, 0.03, 0.2, 0.004, float("nan")])
    currency = pd.Series(["EUR", "EUR", "EUR", "EUR", "GBP", "GBP"])
    reject, adjusted = fdr_by_family(p, currency, SelectionRules(fdr_q=0.05))
    eur_reject, eur_adj = benjamini_hochberg(p[:4].to_numpy(), 0.05)
    gbp_reject, gbp_adj = benjamini_hochberg(p[4:].to_numpy(), 0.05)
    assert reject.tolist() == eur_reject.tolist() + gbp_reject.tolist()
    np.testing.assert_allclose(adjusted[:5], np.concatenate([eur_adj, gbp_adj])[:5])
    glob_reject, glob_adj = fdr_by_family(p, currency, SelectionRules(fdr_q=0.05, fdr_family="global"))
    ref_reject, ref_adj = benjamini_hochberg(p.to_numpy(), 0.05)
    assert glob_reject.tolist() == ref_reject.tolist()
    # one currency: both families are identical (runs 1-5b are unaffected)
    eur_only = fdr_by_family(p[:4], currency[:4], SelectionRules(fdr_q=0.05))
    np.testing.assert_allclose(eur_only[1], fdr_by_family(p[:4], currency[:4],
                                                          SelectionRules(fdr_q=0.05, fdr_family="global"))[1])


# --- scanner on a synthetic two-sleeve snapshot -----------------------------------------------
DATES = pd.bdate_range("2014-01-01", "2019-12-31")


def _history(log_close: np.ndarray, rng: np.random.Generator, volume: float) -> pd.DataFrame:
    close = np.exp(log_close)
    half_range = rng.uniform(0.003, 0.008, len(close))
    return pd.DataFrame({"open": close, "high": close * (1 + half_range), "low": close * (1 - half_range),
                         "close": close, "adj_close": np.nan, "volume": volume, "dividends": 0.0, "splits": 0.0},
                        index=pd.DatetimeIndex(DATES, name="date"))


def _ar1(rng: np.random.Generator, half_life: float, sigma_eq: float) -> np.ndarray:
    phi = 2.0 ** (-1.0 / half_life)
    eps = rng.normal(0.0, sigma_eq * math.sqrt(1.0 - phi * phi), len(DATES))
    out = np.empty(len(DATES))
    out[0] = eps[0]
    for t in range(1, len(DATES)):
        out[t] = phi * out[t - 1] + eps[t]
    return out


def _two_sleeve_snapshot(tmp_path: Path):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(1111)
    base_es = math.log(20.0) + np.cumsum(rng.normal(0, 0.012, len(DATES)))
    base_uk = math.log(500.0) + np.cumsum(rng.normal(0, 0.012, len(DATES)))       # pence
    histories = {
        "ENG.MC": _history(0.3 + 0.9 * base_es + _ar1(rng, 8, 0.03), rng, 1e6),
        "RED.MC": _history(base_es, rng, 1e6),
        "NG.L": _history(0.2 + 0.9 * base_uk + _ar1(rng, 8, 0.03), rng, 5e6),      # ≈ 2.5 bn GBp ≈ 27 m EUR
        "SSE.L": _history(base_uk, rng, 5e6),
        "CNA.L": _history(base_uk + _ar1(rng, 8, 0.03), rng, 5e4),                 # ≈ 25 m GBp ≈ 0.27 m EUR
    }
    directory = tmp_path / "two_sleeves"
    save_snapshot(build_snapshot(histories), directory, {"tickers": list(histories), "start": "2014-01-01", "end": None})
    universe = [UniverseMember("ENG.MC", "Enagás", "ES", "networks"), UniverseMember("RED.MC", "Redeia", "ES", "networks"),
                *UK_UTILITY_UNIVERSE]
    return load_snapshot(directory), universe


def test_scanner_converts_gbp_liquidity_and_prices_uk_stamp_duty(tmp_path: Path) -> None:
    snapshot, universe = _two_sleeve_snapshot(tmp_path)
    report = scan_window(snapshot, DEV_START, DEV_END, universe=universe)
    uni = report.universe.set_index("ticker")
    # 25 m pence a day is 0.27 m EUR - it would pass the 2 m EUR rule if pence were read as EUR
    assert not uni.at["CNA.L", "eligible"] and "Umsatz" in uni.at["CNA.L", "reason"]
    assert uni.at["NG.L", "median_value_m_eur"] == pytest.approx(500 * 5e6 * 0.0107 / 1e6, rel=0.5)
    pairs = report.pairs.set_index("pair")
    assert set(pairs.index) == {"ENG.MC/RED.MC", "NG.L/SSE.L"}             # no ES/UK pair
    uk, es = pairs.loc["NG.L/SSE.L"], pairs.loc["ENG.MC/RED.MC"]
    assert uk["tax_bps"] == pytest.approx(50.0) and es["tax_bps"] == 0.0     # dev window: ES FTT = 0
    for row in (uk, es):
        assert row["round_trip_bps"] == pytest.approx(row["spread_bps"] + row["commission_bps"] + row["borrow_bps"]
                                                      + row["tax_bps"])
        assert row["cost_basis_bps"] == pytest.approx(max(8.0, row["round_trip_bps"]))
    untaxed = scan_window(snapshot, DEV_START, DEV_END, universe=universe, tax_model=NO_TAX_MODEL)
    assert untaxed.pairs.set_index("pair").at["NG.L/SSE.L", "tax_bps"] == 0.0
    assert report.to_json_dict()["tax_rules"] == ["ES_FTT", "FR_FTT", "IT_FTT", "UK_SDRT"]   # IT/FR since #14


def test_adding_a_sleeve_does_not_change_the_eur_bh_family(tmp_path: Path) -> None:
    snapshot, universe = _two_sleeve_snapshot(tmp_path)
    both = scan_window(snapshot, DEV_START, DEV_END, universe=universe).pairs.set_index("pair")
    eur = scan_window(snapshot, DEV_START, DEV_END, universe=universe[:2]).pairs.set_index("pair")
    assert both.at["ENG.MC/RED.MC", "eg_p_bh"] == pytest.approx(eur.at["ENG.MC/RED.MC", "eg_p_bh"])
    assert both.at["ENG.MC/RED.MC", "stage"] == eur.at["ENG.MC/RED.MC", "stage"]


# --- fetcher unit checks ----------------------------------------------------------------------
def test_quote_currency_mismatch_is_an_error_and_tiny_dividends_are_flagged() -> None:
    index = pd.bdate_range("2024-03-04", periods=80)
    close = 500.0 * np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.01, len(index))))
    yahoo = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                          "Volume": 1e6, "Dividends": 0.0, "Stock Splits": 0.0}, index=index)
    yahoo.attrs["currency"] = "GBP"                                   # declared GBp for NG.L
    raw = normalize_history(yahoo)
    assert raw.attrs["currency"] == "GBP"
    rep = build_snapshot({"NG.L": raw}).plausibility["NG.L"]
    assert rep["status"] == "error" and rep["quote_currency"] == {"reported": "GBP", "expected": "GBp"}
    raw.attrs["currency"] = "GBp"
    assert build_snapshot({"NG.L": raw}).plausibility["NG.L"]["status"] == "ok"
    dividends = pd.Series(0.0, index=raw.index)
    dividends.iloc[40] = 0.15                                         # 0.15 GBP on a ≈ 500 GBp price
    _, events = dividend_adjustment_factors(raw["close"], dividends)
    assert events[0]["status"] == "suspicious_small_yield"


# --- availability check -----------------------------------------------------------------------
def test_availability_check_stays_in_the_dev_window_and_applies_stage_0() -> None:
    requested: dict[str, str | None] = {}
    members = [
        UniverseMember("OLD.L", "Old", "GB", "candidate_uk", currency="GBP", quote_currency="GBp"),
        UniverseMember("NEW.L", "New", "GB", "candidate_uk", currency="GBP", quote_currency="GBp"),
        UniverseMember("THIN.L", "Thin", "GB", "candidate_uk", currency="GBP", quote_currency="GBp"),
        UniverseMember("USX", "US X", "US", "candidate_us", currency="USD", quote_currency="USD"),
        UniverseMember("GONE", "Gone", "US", "candidate_us", currency="USD", quote_currency="USD"),
    ]

    def fetcher(ticker: str, start: str, end: str | None) -> pd.DataFrame:
        requested[ticker] = end
        if ticker == "GONE":
            from src.data.daily_fetcher import DailyDataError
            raise DailyDataError("delisted")
        dates = pd.bdate_range("2016-06-01" if ticker == "NEW.L" else "2014-01-02", "2020-03-31")  # leaks 2020
        price = 400.0 if ticker.endswith(".L") else 50.0
        volume = 1e3 if ticker == "THIN.L" else 1e6
        frame = pd.DataFrame({"Open": price, "High": price * 1.01, "Low": price * 0.99, "Close": price,
                              "Volume": volume, "Dividends": 0.0, "Stock Splits": 0.0}, index=dates)
        frame.attrs["currency"] = "USD" if ticker == "USX" else "GBp"
        return frame

    report = check_availability(members, fetcher=fetcher, retries=1, pause_seconds=0).set_index("ticker")
    assert set(requested.values()) == {AVAILABILITY_END_EXCLUSIVE}      # holdout never requested
    assert report.at["OLD.L", "eligible"] and report.at["USX", "eligible"]
    assert report.at["OLD.L", "median_value_m_eur"] == pytest.approx(400 * 1e6 * 0.0107 / 1e6)
    assert "Historie erst ab 2016-06-01" in report.at["NEW.L", "reason"]
    assert "Umsatz" in report.at["THIN.L", "reason"]
    assert "kein Download" in report.at["GONE", "reason"]
    assert not {"close", "return", "price"} & set(report.columns)        # no price information in the output
    summary = summary_by_sleeve(report.reset_index()).set_index("group")
    assert summary.at["candidate_uk", "eligible"] == 1 and summary.at["candidate_us", "within_group_pairs"] == 0
