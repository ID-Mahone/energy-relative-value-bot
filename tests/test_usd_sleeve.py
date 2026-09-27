"""Rule change #12: USD sleeve - membership, isolated BH family and stage-0 calendar, costs, timing, reporting."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.cost_model import DEFAULT_TAX_MODEL, round_trip_tax_bps
from src.analysis.daily_scanner import (
    SELECTED, ScanReport, SelectionRules, benjamini_hochberg, candidate_pairs, scan_window,
)
from src.analysis.scanner_diagnostics import print_diagnostics, run_diagnostics
from src.analysis.scanner_diagnostics import to_json_dict as diagnostics_json
from src.backtest.inner_walk_forward import (
    INNER_WF_RUN6_RULES, print_report, rule_deviations, run_inner_walk_forward, to_json_dict,
)
from src.data.daily_fetcher import (
    EXPECTED_QUOTE_CURRENCY, UNKNOWN_SLEEVE, DailySnapshot, SnapshotData, build_snapshot, load_snapshot,
    save_snapshot,
)
from src.data.daily_universe import (
    DAILY_RESEARCH_UNIVERSE, DAILY_RESEARCH_UNIVERSE_11, DAILY_RESEARCH_UNIVERSE_12, DEV_END, DEV_START,
    EU_UTILITY_UNIVERSE, EXTENSION_CANDIDATES, GROUP_US, SLEEVES, UK_UTILITY_UNIVERSE, US_CANDIDATES_11,
    US_UTILITY_UNIVERSE,
    UniverseMember, currency_of, universe_tickers,
)
from src.data.universe_availability import DEFAULT_CANDIDATES
from src.portfolio.portfolio_engine import PairSchedule, PortfolioConfig, PortfolioEngine
from src.signals.zscore_engine import EngineConfig, simulate_pair
from test_cost_model_and_universe import BUY_PATH, _frame, _model

TS = pd.Timestamp
US_TICKERS = ["NEE", "SO", "DUK", "AEP", "SRE", "D", "EXC", "XEL", "PEG", "ED", "WEC"]


# --- membership ---------------------------------------------------------------------------------
def test_us_sleeve_is_the_requested_subset_of_the_registered_candidates() -> None:
    assert [m.ticker for m in US_UTILITY_UNIVERSE] == US_TICKERS
    assert set(US_TICKERS) == {"NEE", "DUK", "SO", "AEP", "EXC", "SRE", "XEL", "ED", "WEC", "D", "PEG"}
    positions = [US_CANDIDATES_11.index(t) for t in US_TICKERS]
    assert len(US_CANDIDATES_11) == 29 and positions == sorted(positions)      # registered order (#11)
    for member in US_UTILITY_UNIVERSE:
        assert (member.currency, member.quote_currency, member.group, member.country) == ("USD", "USD", GROUP_US, "US")
        assert member.traded_value_to_eur == pytest.approx(0.71)               # conservative stage-0 FX
    assert DAILY_RESEARCH_UNIVERSE_11 == EU_UTILITY_UNIVERSE + UK_UTILITY_UNIVERSE           # run 6
    assert DAILY_RESEARCH_UNIVERSE_12 == DAILY_RESEARCH_UNIVERSE_11 + US_UTILITY_UNIVERSE     # run 7, order kept
    assert len(DAILY_RESEARCH_UNIVERSE_12) == 39 and universe_tickers(DAILY_RESEARCH_UNIVERSE_12)[-11:] == US_TICKERS
    assert DAILY_RESEARCH_UNIVERSE == EU_UTILITY_UNIVERSE                                     # #13: sleeve deactivated
    assert {c: len(members) for c, members in SLEEVES.items()} == {"EUR": 25, "GBP": 3, "USD": 11}
    currency = currency_of(DAILY_RESEARCH_UNIVERSE_12)
    assert currency["NEE"] == "USD" and currency["NG.L"] == "GBP" and currency["RED.MC"] == "EUR"
    universe = universe_tickers(DAILY_RESEARCH_UNIVERSE_12)
    candidates = [m.ticker for m in EXTENSION_CANDIDATES]
    assert len(set(universe + candidates)) == len(universe) + len(candidates)  # moved, not duplicated
    us_candidates = [m.ticker for m in EXTENSION_CANDIDATES if m.currency == "USD"]
    assert len(us_candidates) == 18 and set(us_candidates) | set(US_TICKERS) == set(US_CANDIDATES_11)
    assert "PCG" in us_candidates                                              # not in the sleeve (#12)
    assert len({m.ticker for m in DEFAULT_CANDIDATES}) == len(DEFAULT_CANDIDATES) == 44   # #11 check reproducible
    assert all(EXPECTED_QUOTE_CURRENCY[t] == "USD" for t in US_TICKERS)       # fetcher checks Yahoo's unit


def test_us_names_carry_no_purchase_tax() -> None:
    model = DEFAULT_TAX_MODEL
    for ticker in US_TICKERS:
        assert model.max_purchase_rate(ticker, TS("2014-01-02"), TS("2026-09-25")) == 0.0
        assert model.order_tax_eur(ticker, 5_000.0, TS("2018-06-01")) == 0.0
    assert round_trip_tax_bps(model, "NEE", "DUK", 0.9, TS("2017-01-01"), TS("2017-12-31")) == 0.0
    assert model.taxed_tickers(US_TICKERS) == {t: [] for t in US_TICKERS}


def test_candidate_pairs_never_mix_the_usd_sleeve_with_eur_or_gbp() -> None:
    for within_group_only in (True, False):
        pairs = candidate_pairs(list(DAILY_RESEARCH_UNIVERSE_12), within_group_only=within_group_only)
        assert all(a.currency == b.currency for a, b in pairs)
        usd = [(a.ticker, b.ticker) for a, b in pairs if a.currency == "USD"]
        assert len(usd) == 55 and usd[0] == ("NEE", "SO")                      # one group, universe orientation
    cross = candidate_pairs(list(DAILY_RESEARCH_UNIVERSE_12), within_group_only=False)
    assert sum(a.currency == "EUR" for a, _ in cross) == 300 and sum(a.currency == "GBP" for a, _ in cross) == 3


def test_run6_reproduction_differs_only_in_the_stage0_calendar() -> None:
    assert rule_deviations(INNER_WF_RUN6_RULES) == {"calendar_family": "global"}
    assert (SelectionRules().calendar_family, SelectionRules().fdr_family) == ("currency", "currency")


# --- synthetic three-sleeve snapshot with sleeve-specific holidays -------------------------------
DATES = pd.bdate_range("2014-01-01", "2019-12-31")
# Stress case: 6.7 % sleeve-only closures each (real: ≈ 1-3 % - Easter Monday, 1 May, 24/26 Dec in Europe;
# MLK, Presidents', Memorial, 4 July, Labor Day, Thanksgiving in the US). Never on the same day.
EUR_HOLIDAYS = DATES[3::15]
USD_HOLIDAYS = DATES[9::15]
NO_HOLIDAYS = pd.DatetimeIndex([])

SYNTH: tuple[UniverseMember, ...] = (
    UniverseMember("EA.MC", "EA", "ES", "g_eur"), UniverseMember("EB.MC", "EB", "ES", "g_eur"),
    UniverseMember("EC.MC", "EC", "ES", "g_eur"),
    UniverseMember("GA.L", "GA", "GB", "g_uk", currency="GBP", quote_currency="GBp"),
    UniverseMember("GB.L", "GB", "GB", "g_uk", currency="GBP", quote_currency="GBp"),
    UniverseMember("UA", "UA", "US", "g_us", currency="USD", quote_currency="USD"),
    UniverseMember("UB", "UB", "US", "g_us", currency="USD", quote_currency="USD"),
    UniverseMember("UC", "UC", "US", "g_us", currency="USD", quote_currency="USD"),
)
EUR_ONLY, EUR_GBP, USD_ONLY = SYNTH[:3], SYNTH[:5], SYNTH[5:]
EXPECTED_UNITS = {m.ticker: m.quote_currency for m in SYNTH}


def _ar1(rng: np.random.Generator, half_life: float, sigma_eq: float) -> np.ndarray:
    phi = 2.0 ** (-1.0 / half_life)
    eps = rng.normal(0.0, sigma_eq * math.sqrt(1.0 - phi * phi), len(DATES))
    out = np.empty(len(DATES))
    out[0] = eps[0]
    for t in range(1, len(DATES)):
        out[t] = phi * out[t - 1] + eps[t]
    return out


def _history(log_close: np.ndarray, rng: np.random.Generator, volume: float,
             closed: pd.DatetimeIndex) -> pd.DataFrame:
    close = np.exp(log_close)
    half_range = rng.uniform(0.003, 0.008, len(close))
    frame = pd.DataFrame({"open": close, "high": close * (1 + half_range), "low": close * (1 - half_range),
                          "close": close, "adj_close": np.nan, "volume": volume, "dividends": 0.0, "splits": 0.0},
                         index=pd.DatetimeIndex(DATES, name="date"))
    return frame.drop(closed)


def _histories() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(1212)

    def walk(level: float) -> np.ndarray:
        return math.log(level) + np.cumsum(rng.normal(0.0, 0.012, len(DATES)))

    eur, gbp, usd = walk(20.0), walk(500.0), walk(50.0)                        # GBp: pence
    return {
        "EA.MC": _history(0.3 + 0.9 * eur + _ar1(rng, 8, 0.03), rng, 1e6, EUR_HOLIDAYS),
        "EB.MC": _history(eur, rng, 1e6, EUR_HOLIDAYS),
        "EC.MC": _history(walk(15.0), rng, 1e6, EUR_HOLIDAYS),
        "GA.L": _history(0.2 + 0.9 * gbp + _ar1(rng, 8, 0.04), rng, 5e6, NO_HOLIDAYS),
        "GB.L": _history(gbp, rng, 5e6, NO_HOLIDAYS),
        "UA": _history(0.1 + 0.9 * usd + _ar1(rng, 8, 0.03), rng, 1e6, USD_HOLIDAYS),
        "UB": _history(usd, rng, 1e6, USD_HOLIDAYS),
        "UC": _history(walk(40.0), rng, 1e6, USD_HOLIDAYS),
    }


@pytest.fixture(scope="module")
def three_sleeves(tmp_path_factory: pytest.TempPathFactory) -> tuple[DailySnapshot, SnapshotData]:
    built = build_snapshot(_histories(), expected_quote_currency=EXPECTED_UNITS)
    directory: Path = tmp_path_factory.mktemp("usd_sleeve") / "three_sleeves"
    save_snapshot(built, directory, {"tickers": list(EXPECTED_UNITS), "start": "2014-01-01", "end": None})
    return load_snapshot(directory), built


def _scan(snapshot: DailySnapshot, universe: tuple[UniverseMember, ...], **rules: str) -> ScanReport:
    return scan_window(snapshot, DEV_START, DEV_END, universe=universe, rules=SelectionRules(**rules))  # type: ignore[arg-type]


def test_fetcher_checks_missing_days_against_the_sleeve_calendar(
        three_sleeves: tuple[DailySnapshot, SnapshotData]) -> None:
    loaded, built = three_sleeves
    for ticker, unit in EXPECTED_UNITS.items():
        report = built.plausibility[ticker]
        assert report["missing_vs_calendar"]["count"] == 0, ticker           # own holidays are not "missing"
        assert report["calendar_sleeve"] == {"EUR": "EUR", "GBp": "GBP", "USD": "USD"}[unit]
    per_sleeve = loaded.manifest["calendar"]["per_sleeve"]
    assert {s: v["n_tickers"] for s, v in per_sleeve.items()} == {"EUR": 3, "GBP": 2, "USD": 3}
    assert per_sleeve["EUR"]["n_days"] == len(DATES) - len(EUR_HOLIDAYS)
    assert per_sleeve["USD"]["n_days"] == len(DATES) - len(USD_HOLIDAYS)
    assert loaded.manifest["calendar"]["n_days"] == len(DATES)                 # universe calendar (holdout length)
    # without declared quote units all tickers share one calendar (behaviour before #12)
    legacy = build_snapshot(_histories(), expected_quote_currency={}).plausibility
    assert legacy["UA"]["calendar_sleeve"] == UNKNOWN_SLEEVE
    assert legacy["UA"]["missing_vs_calendar"]["count"] == len(USD_HOLIDAYS)
    assert legacy["EA.MC"]["missing_vs_calendar"]["count"] == len(EUR_HOLIDAYS)


def test_stage0_coverage_uses_the_currency_sleeve_calendar(three_sleeves: tuple[DailySnapshot, SnapshotData]) -> None:
    snapshot, _ = three_sleeves
    universe = _scan(snapshot, SYNTH).universe.set_index("ticker")
    assert universe["eligible"].all() and (universe["coverage_%"] == 100.0).all()
    glob = _scan(snapshot, SYNTH, calendar_family="global").universe.set_index("ticker")
    for ticker in ("EA.MC", "EB.MC", "EC.MC", "UA", "UB", "UC"):     # universe calendar (runs 1-6): the other
        assert not glob.at[ticker, "eligible"], ticker                  # sleeves' trading days count as missing
        assert "Abdeckung" in glob.at[ticker, "reason"], ticker
    assert glob.loc[["GA.L", "GB.L"], "eligible"].all()
    # with the universe calendar, merely adding the USD sleeve would flip the EUR stage 0
    without_usd = _scan(snapshot, EUR_GBP, calendar_family="global").universe.set_index("ticker")
    assert without_usd.loc[["EA.MC", "EB.MC", "EC.MC"], "eligible"].all()
    with pytest.raises(ValueError):
        _scan(snapshot, SYNTH, calendar_family="sleeve")


def test_calendar_families_coincide_for_a_single_currency_universe(
        three_sleeves: tuple[DailySnapshot, SnapshotData]) -> None:
    snapshot, _ = three_sleeves                                         # EUR-only runs 1-5b are unaffected
    current, glob = _scan(snapshot, EUR_ONLY), _scan(snapshot, EUR_ONLY, calendar_family="global")
    pd.testing.assert_frame_equal(current.universe, glob.universe)
    pd.testing.assert_frame_equal(current.pairs, glob.pairs)


def test_usd_sleeve_leaves_eur_and_gbp_rows_unchanged(three_sleeves: tuple[DailySnapshot, SnapshotData]) -> None:
    snapshot, _ = three_sleeves
    with_usd, without = _scan(snapshot, SYNTH), _scan(snapshot, EUR_GBP)
    a, b = with_usd.pairs.set_index("pair"), without.pairs.set_index("pair")
    shared = sorted(b.index)
    assert shared == ["EA.MC/EB.MC", "EA.MC/EC.MC", "EB.MC/EC.MC", "GA.L/GB.L"]
    assert set(a.index) - set(shared) == {"UA/UB", "UA/UC", "UB/UC"}
    columns = ["eg_p", "eg_p_bh", "beta", "beta_max_rel_dev", "half_life_days", "profit_cost_ratio", "stage", "reason"]
    pd.testing.assert_frame_equal(a.loc[shared, columns], b.loc[shared, columns], check_dtype=False)
    uni_a, uni_b = with_usd.universe.set_index("ticker"), without.universe.set_index("ticker")
    pd.testing.assert_frame_equal(uni_a.loc[uni_b.index], uni_b)


def test_usd_pairs_form_their_own_bh_family(three_sleeves: tuple[DailySnapshot, SnapshotData]) -> None:
    snapshot, _ = three_sleeves
    pairs = _scan(snapshot, SYNTH).pairs.set_index("pair")
    usd = pairs[pairs["currency"] == "USD"]
    assert list(usd.index) == ["UA/UB", "UA/UC", "UB/UC"] and set(usd["group"]) == {"g_us"}
    _, expected = benjamini_hochberg(usd["eg_p"].to_numpy(dtype=float), 0.25)
    np.testing.assert_allclose(usd["eg_p_bh"].to_numpy(dtype=float), expected)
    alone = _scan(snapshot, USD_ONLY).pairs.set_index("pair")
    np.testing.assert_allclose(usd["eg_p_bh"].to_numpy(dtype=float), alone.loc[usd.index, "eg_p_bh"].to_numpy(dtype=float))
    # one global family (m = 7 instead of 3 / 1 / 3) would move the BH-adjusted p of every sleeve
    glob = _scan(snapshot, SYNTH, fdr_family="global").pairs.set_index("pair")
    assert not np.allclose(glob["eg_p_bh"].to_numpy(dtype=float), pairs.loc[glob.index, "eg_p_bh"].to_numpy(dtype=float),
                           rtol=1e-9, atol=0.0)


def test_a_usd_pair_is_selected_untaxed_with_usd_liquidity(three_sleeves: tuple[DailySnapshot, SnapshotData]) -> None:
    snapshot, _ = three_sleeves
    report = _scan(snapshot, SYNTH)
    pair = report.pairs.set_index("pair").loc["UA/UB"]
    assert pair["stage"] == SELECTED and pair["currency"] == "USD" and pair["tax_bps"] == 0.0
    assert pair["round_trip_bps"] == pytest.approx(pair["spread_bps"] + pair["commission_bps"] + pair["borrow_bps"])
    live = snapshot.live()["UB"]
    traded = (snapshot.wide("close", adjusted=False)["UB"] * snapshot.wide("volume", adjusted=False)["UB"])[live]
    expected = float(traded.loc[(traded.index >= DEV_START) & (traded.index <= DEV_END)].median()) * 0.71 / 1e6
    assert report.universe.set_index("ticker").at["UB", "median_value_m_eur"] == pytest.approx(expected, abs=0.006)


# --- timing: pair-local fills on the union calendar ---------------------------------------------
def test_us_pair_fills_on_its_own_next_bar_across_a_us_only_closure() -> None:
    usd_model, eur_model = _model("UA", "UB"), _model("EA.MC", "EB.MC")
    path = BUY_PATH + [0.0] * 4
    full = _frame(path, usd_model, "2018-11-19")
    closure = full.index[7]                                   # bar after the entry signal (z = -2.5 at bar 6)
    usd_frame = full.drop(closure)
    eur_frame = _frame([0.0] * len(path), eur_model, "2018-11-19", seed=3)   # no signal, trades on the closure
    config = EngineConfig(zscore_mode="ou")
    result = PortfolioEngine([PairSchedule(usd_model, usd_frame), PairSchedule(eur_model, eur_frame)],
                             PortfolioConfig(engine=config)).run(full.index[0], full.index[-1])
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["pair"] == usd_model.pair_id and trade["entry_signal_date"] == full.index[6]
    assert trade["entry_date"] == full.index[8]              # the US pair's next bar, not the European one
    assert closure in result.daily.index and result.daily.at[closure, "open_pairs"] == 0   # still pending
    single = simulate_pair(usd_frame, usd_model, config).trades
    pd.testing.assert_frame_equal(single.reset_index(drop=True),
                                  result.trades[list(single.columns)].reset_index(drop=True), check_dtype=False)


# --- reporting: per-sleeve tables add up -----------------------------------------------------------
def test_sleeve_tables_add_up_in_diagnostics_and_inner_walk_forward(
        three_sleeves: tuple[DailySnapshot, SnapshotData], capsys: pytest.CaptureFixture[str]) -> None:
    snapshot, _ = three_sleeves
    diagnostics = run_diagnostics(snapshot, universe=SYNTH, rules=SelectionRules(), variants={"Basis": {}},
                                  simulate=True)
    sleeves = diagnostics.sleeves.set_index("sleeve")
    assert list(sleeves.index) == ["EUR", "GBP", "USD"]
    n_sim = int(diagnostics.simulation.set_index("variante").at["Basis", "N_sim"])
    assert int(sleeves["N_sim"].sum()) == n_sim
    wf = run_inner_walk_forward(snapshot, universe=SYNTH, include_is_reference=False)
    assert wf.metrics["n_trades"] == n_sim                     # count-only simulation = inner walk-forward
    table = wf.sleeve_stats.set_index("sleeve")
    assert (table["trades"] == sleeves["N_sim"]).all()
    for fold in wf.folds:
        assert int(table[str(fold.year)].sum()) == len(fold.models)
        assert (table[str(fold.year)] == sleeves[str(fold.year)]).all()
    assert sleeves.loc["USD", ["2017", "2018", "2019"]].min() >= 1 and sleeves.at["USD", "N_sim"] > 0
    assert not any(k in c.lower() for c in diagnostics.sleeves.columns for k in ("pnl", "sharpe", "netto"))
    json.dumps(diagnostics_json(diagnostics), ensure_ascii=False)
    json.dumps(to_json_dict(wf), ensure_ascii=False, default=str)
    print_diagnostics(diagnostics)
    print_report(wf)
    assert "Je Währungs-Sleeve" in capsys.readouterr().out
