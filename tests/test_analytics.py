"""DSR mathematics, the synthetic S-AIS generator, the streaming replay, the module-6 backtest evaluator (§4w) and
the event study (§4x: CAR by hand, t = scipy, BMP, exact sign-flip by hand, bootstrap, Šidák, verdict table, injected
drift / placebo / wrong sign, null calibration, power curve).

Offline, synthetic only. No network, no real price, no trial-log contact (AST guard below). The DSR is pinned against
the worked example of Bailey & López de Prado (2014), an independent re-implementation of the formula, closed forms
and two Monte-Carlo properties (calibration under H0 and the selection-bias correction it exists for).
"""

from __future__ import annotations

import ast
import dataclasses
import gzip
import json
import logging
import math
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pandas as pd
import pytest
import scipy.stats as st

from scripts import run_macro_backtest as rb
from src.analytics import dsr_evaluator as ev
from src.analytics import macro_replay as mr
from src.data import synthetic_ais_generator as sg
from src.data.ais_ship_tracker import AisPosition, AisStatic, record_from_dict
from src.data.lng_terminal_registry import stationary_unit
from src.macro import trajectory_math as tm
from src.research.dsr_calculator import calculate_dsr, expected_max_sharpe
from src.signals import event_engine as ee
from src.signals import macro_engine as me

ROOT = Path(__file__).resolve().parents[1]
T0 = pd.Timestamp("2026-03-02T00:00:00Z")
TINY = sg.SyntheticAisSpec(seed=1, n_vessels=6, duration_days=36, step_s=600, n_pivots=1, n_slow_steaming=1,
                           anomaly_window_days=(2.0, 16.0))


# =====================================================================================================================
# Fixtures
# =====================================================================================================================
@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, sg.SyntheticManifest]:
    path = tmp_path_factory.mktemp("s_ais") / "tiny.jsonl.gz"
    sg.generate(TINY, path)
    return path, sg.load_manifest(sg.manifest_path_for(path))


@pytest.fixture(scope="module")
def tiny_market(tiny: tuple[Path, sg.SyntheticManifest]) -> ev.SyntheticMarket:
    return rb.build_market(tiny[1], ev.MarketSimSpec())


def _leg(action: str, instrument: str, *, ts: str = "2026-03-03T10:30:00.000000Z", ref: str = "pivot:1@x",
         trigger: str = "MACRO_PIVOT", gated: bool = False, confidence: float = 0.8) -> ee.TradeSignal:
    return ee.TradeSignal(timestamp=ts, target_instrument=instrument, action=action,  # type: ignore[arg-type]
                          volume_mwh=1.0, confidence_score=confidence, trigger_source=trigger,  # type: ignore[arg-type]
                          reasoning="test", risk_gated=gated, event_ref=ref)


def _pivot_spread(**kwargs: Any) -> list[ee.TradeSignal]:
    return [_leg("SELL", ee.INSTRUMENT_TTF, **kwargs), _leg("BUY", ee.INSTRUMENT_JKM, **kwargs)]


def _prices(n_days: int = 6, *, ttf: float = 30.0, jkm: float = 32.0) -> pd.DataFrame:
    bars = ev.trading_bars(T0, T0 + pd.Timedelta(days=n_days))
    return pd.DataFrame({ee.INSTRUMENT_TTF: ttf, ee.INSTRUMENT_TTF_NEXT_MONTH: ttf + 1.0, ee.INSTRUMENT_JKM: jkm},
                        index=bars)


# =====================================================================================================================
# DSR mathematics
# =====================================================================================================================
def test_dsr_reproduces_the_bailey_lopez_de_prado_2014_worked_example() -> None:
    # N = 100 trials, V[SR_n] = 1/2 (annual), SR = 2.5 (annual), T = 1250 days (250 per year), γ3 = −3, γ4 = 10
    sr0_ann, z_value, dsr = calculate_dsr(2.5, 100, 1250, -3.0, 10.0, periods_per_year=250, trial_sr_variance=0.5 / 250)
    assert sr0_ann / math.sqrt(250) == pytest.approx(0.1132, abs=5e-5)          # paper: SR0 = 0.1132 per day
    assert dsr == pytest.approx(0.9004, abs=5e-4)                                # paper: DSR = 0.9004
    assert ev.expected_max_sharpe_annualized(100, 0.5 / 250, 250) == pytest.approx(sr0_ann)
    psr = ev.probabilistic_sharpe_ratio(2.5 / math.sqrt(250), sr0_ann / math.sqrt(250), 1250, -3.0, 10.0)
    assert psr == pytest.approx(dsr, abs=1e-12) and z_value == pytest.approx(st.norm.ppf(dsr), abs=1e-9)


def test_psr_matches_the_closed_form_for_normal_returns() -> None:
    for sr, t in ((0.05, 252), (0.12, 500), (-0.03, 100)):
        expected = st.norm.cdf(sr * math.sqrt(t - 1) / math.sqrt(1.0 + 0.5 * sr * sr))
        assert ev.probabilistic_sharpe_ratio(sr, 0.0, t) == pytest.approx(expected, abs=1e-12)


def test_negative_skew_and_fat_tails_lower_the_psr_of_a_positive_sharpe() -> None:
    normal = ev.probabilistic_sharpe_ratio(0.1, 0.0, 300)
    skewed = ev.probabilistic_sharpe_ratio(0.1, 0.0, 300, skewness=-2.0)
    fat = ev.probabilistic_sharpe_ratio(0.1, 0.0, 300, kurtosis=20.0)
    both = ev.probabilistic_sharpe_ratio(0.1, 0.0, 300, skewness=-2.0, kurtosis=20.0)
    assert both < min(skewed, fat) and max(skewed, fat) < normal
    assert ev.probabilistic_sharpe_ratio(0.1, 0.0, 300, skewness=+2.0) > normal      # right skew helps a long SR


def test_deflated_sharpe_equals_an_independent_implementation() -> None:
    rng = np.random.default_rng(11)
    returns = 0.0004 + 0.01 * rng.standard_t(4, size=400)
    result = ev.deflated_sharpe(returns, n_trials=9)
    # independent re-implementation (numpy + scipy only)
    t = returns.size
    sr = returns.mean() / returns.std(ddof=1)
    g3 = st.skew(returns, bias=False)
    g4 = st.kurtosis(returns, fisher=False, bias=False)
    v = 1.0 / (t - 1)
    gamma = 0.5772156649015329
    sr0 = math.sqrt(v) * ((1 - gamma) * st.norm.ppf(1 - 1 / 9) + gamma * st.norm.ppf(1 - 1 / (9 * math.e)))
    sigma = math.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr * sr) / (t - 1))
    assert result.sharpe_per_period == pytest.approx(sr, rel=1e-12)
    assert result.sharpe_annualized == pytest.approx(sr * math.sqrt(252), rel=1e-12)
    assert (result.skewness, result.kurtosis) == pytest.approx((g3, g4), rel=1e-12)
    assert result.kurtosis > 3.0                                                 # Pearson, not excess
    assert result.expected_max_sharpe_annualized == pytest.approx(sr0 * math.sqrt(252), rel=1e-12)
    assert result.sharpe_std_per_period == pytest.approx(sigma, rel=1e-12)
    assert result.dsr == pytest.approx(st.norm.cdf((sr - sr0) / sigma), abs=1e-12)
    assert result.psr_zero == pytest.approx(st.norm.cdf(sr / sigma), abs=1e-12)
    assert not result.degenerate and result.n_observations == t


def test_dsr_falls_with_the_number_of_trials_and_equals_psr0_for_one_trial() -> None:
    returns = 0.001 + 0.01 * np.random.default_rng(3).standard_normal(300)
    values = [ev.deflated_sharpe(returns, n_trials=n).dsr for n in (1, 2, 5, 9, 50, 1000)]
    assert all(b < a for a, b in zip(values, values[1:]))
    one = ev.deflated_sharpe(returns, n_trials=1)
    assert one.expected_max_sharpe_annualized == 0.0 and one.dsr == pytest.approx(one.psr_zero, abs=1e-15)
    assert expected_max_sharpe(1, 1.0) == 0.0


def test_empirical_trial_variance_raises_the_hurdle() -> None:
    returns = 0.001 + 0.01 * np.random.default_rng(4).standard_normal(300)
    null = ev.deflated_sharpe(returns, n_trials=9)
    wide = ev.deflated_sharpe(returns, n_trials=9, trial_sr_variance=4.0 / 299)
    assert wide.expected_max_sharpe_annualized == pytest.approx(2.0 * null.expected_max_sharpe_annualized)
    assert wide.dsr < null.dsr


def test_min_track_record_length_is_where_psr_crosses_the_confidence() -> None:
    sr, g3, g4 = 0.08, -0.5, 6.0
    trl = ev.min_track_record_length(sr, 0.0, g3, g4)
    z = st.norm.ppf(0.95)
    assert trl == pytest.approx(1.0 + (1 - g3 * sr + (g4 - 1) / 4 * sr * sr) * (z / sr) ** 2)
    assert ev.probabilistic_sharpe_ratio(sr, 0.0, math.ceil(trl), g3, g4) >= 0.95
    assert ev.probabilistic_sharpe_ratio(sr, 0.0, math.floor(trl) - 1, g3, g4) < 0.95
    assert ev.min_track_record_length(0.0, 0.0) == math.inf and ev.min_track_record_length(-0.1, 0.0) == math.inf
    with pytest.raises(ValueError):
        ev.min_track_record_length(0.1, 0.0, confidence=0.4)


@pytest.mark.parametrize("kwargs", [{"returns": [0.01]}, {"returns": [0.01, math.nan, 0.0]},
                                    {"returns": [0.01, 0.0], "n_trials": 0},
                                    {"returns": [0.01, 0.0, 0.02], "trial_sr_variance": -1.0}])
def test_deflated_sharpe_rejects_invalid_input(kwargs: dict[str, Any]) -> None:
    args = {"n_trials": 9, **kwargs}
    with pytest.raises(ev.EvaluatorInputError):
        ev.deflated_sharpe(args.pop("returns"), **args)


def test_a_flat_series_is_degenerate_and_never_passes() -> None:
    result = ev.deflated_sharpe(np.zeros(130), n_trials=9)
    assert result.degenerate and result.sharpe_annualized == 0.0
    assert (result.skewness, result.kurtosis) == (0.0, 3.0)                     # repo convention for flat series
    assert result.dsr < 0.5 and not result.passes


def test_psr_is_calibrated_under_the_null() -> None:
    """iid N(0, σ) returns, one trial: P(PSR(0) ≥ 95 %) ≈ 5 %."""
    rng = np.random.default_rng(2026)
    passes = [ev.deflated_sharpe(rng.standard_normal(250) * 0.01, n_trials=1).passes for _ in range(2000)]
    assert 0.035 <= float(np.mean(passes)) <= 0.065


def test_dsr_corrects_the_selection_bias_of_the_best_of_n_null_strategies() -> None:
    """Pick the best of 10 null strategies: its PSR(0) passes far too often, its DSR(N = 10) about 5 % of the time."""
    rng = np.random.default_rng(7)
    trials, n, t = 400, 10, 500
    returns = 0.01 * rng.standard_normal((trials, n, t))
    sharpe = returns.mean(axis=2) / returns.std(axis=2, ddof=1)
    best = returns[np.arange(trials), sharpe.argmax(axis=1)]
    psr_rate = np.mean([ev.deflated_sharpe(r, n_trials=1).passes for r in best])
    dsr_rate = np.mean([ev.deflated_sharpe(r, n_trials=n).passes for r in best])
    assert psr_rate > 0.25                                     # ≈ 1 − 0.95^10 = 40 % false discoveries without deflation
    assert dsr_rate < 0.10                                     # deflated: back near the nominal 5 %


# =====================================================================================================================
# Synthetic market
# =====================================================================================================================
def test_trading_bars_are_ten_hourly_bars_on_weekdays() -> None:
    bars = ev.trading_bars(T0, T0 + pd.Timedelta(days=7))            # Mon 2026-03-02 … Sun 03-08
    assert len(bars) == 5 * ev.BARS_PER_DAY
    assert set(bars.dayofweek) == {0, 1, 2, 3, 4} and set(bars.hour) == set(range(7, 17))
    assert bars.is_monotonic_increasing and str(bars.tz) == "UTC"


def test_market_forces_the_ttf_curve_down_after_pivots_only() -> None:
    pivot = T0 + pd.Timedelta(days=10, hours=3)
    spec = ev.MarketSimSpec()
    with_drift = ev.simulate_gas_market(T0, T0 + pd.Timedelta(days=30), [pivot], spec=spec)
    placebo = ev.simulate_gas_market(T0, T0 + pd.Timedelta(days=30), [pivot],
                                     spec=dataclasses.replace(spec, pivot_drift_total=0.0))
    again = ev.simulate_gas_market(T0, T0 + pd.Timedelta(days=30), [pivot], spec=spec)
    pd.testing.assert_frame_equal(with_drift.prices, again.prices)                # deterministic
    ratio = with_drift.prices / placebo.prices
    bars = pd.DatetimeIndex(ratio.index)
    gap = pd.DataFrame(np.log(ratio.to_numpy(dtype=float)), index=bars, columns=ratio.columns)
    before = bars < pivot
    after = bars >= pivot + pd.Timedelta(hours=72)
    assert np.allclose(gap.loc[before].to_numpy(), 0.0)
    assert np.allclose(gap.loc[after, ee.INSTRUMENT_TTF], -0.08)
    assert np.allclose(gap.loc[after, ee.INSTRUMENT_TTF_NEXT_MONTH], -0.08)
    assert np.allclose(gap[ee.INSTRUMENT_JKM], 0.0)                               # JKM never reacts
    middle = bars[(bars > pivot) & (bars < pivot + pd.Timedelta(hours=72))]
    hours = (middle - pivot) / pd.Timedelta(hours=1)
    assert np.allclose(gap.loc[middle, ee.INSTRUMENT_TTF], -0.08 * hours / 72.0)  # linear 3-day downtrend
    assert np.allclose(with_drift.calendar_log_spread, placebo.calendar_log_spread)


def test_curve_quotes_are_the_settlements_published_after_the_close() -> None:
    market = ev.simulate_gas_market(T0, T0 + pd.Timedelta(days=14), [])
    assert len(market.curve) == 10
    for quote in market.curve:
        settlement = quote.as_of_utc - pd.Timedelta(minutes=30)
        assert settlement.hour == 16 and settlement in market.prices.index
        assert quote.prompt_eur_mwh == pytest.approx(market.prices.at[settlement, ee.INSTRUMENT_TTF])
        assert quote.next_month_eur_mwh == pytest.approx(market.prices.at[settlement, ee.INSTRUMENT_TTF_NEXT_MONTH])
    spreads = np.array([q.spread_eur_mwh for q in market.curve])
    assert np.mean(spreads > 0) > 0.5                                             # mostly contango by construction


@pytest.mark.parametrize("changes", [{"annual_vol": 0.0}, {"jkm_ttf_correlation": 1.0}, {"pivot_drift_total": -1.5},
                                    {"settlement_hour_utc": 12}, {"calendar_sd": -0.1}])
def test_market_spec_rejects_invalid_settings(changes: dict[str, Any]) -> None:
    with pytest.raises(ev.EvaluatorInputError):
        dataclasses.replace(ev.MarketSimSpec(), **changes)


# =====================================================================================================================
# Evaluator
# =====================================================================================================================
def test_spread_pnl_costs_and_daily_mark_to_market_by_hand() -> None:
    prices = _prices()
    bars = prices.index
    prices.loc[bars >= bars[12], ee.INSTRUMENT_TTF] = 27.0           # TTF −10 % from bar 12 on
    prices.loc[bars >= bars[20], ee.INSTRUMENT_JKM] = 33.6           # JKM +5 % from bar 20 on (exit: bar 24)
    signal_time = bars[3] + pd.Timedelta(minutes=30)                 # between bar 3 and bar 4
    spec = ev.EvaluatorSpec(holding_h=48.0)
    report = ev.BacktestEvaluator(prices, n_trials=9, spec=spec).evaluate(
        _pivot_spread(ts=ee.iso_utc(signal_time)))
    (trade,) = report.trades
    assert trade.entry_time == bars[4]                                           # first bar strictly after the signal
    assert trade.exit_time == bars[bars.searchsorted(bars[4] + pd.Timedelta(hours=48))]
    assert trade.gross_return == pytest.approx(0.5 * 0.10 + 0.5 * 0.05)          # short TTF + long JKM
    assert trade.cost == pytest.approx(2 * 0.5 * (1.5 + 7.5) / 1e4)
    assert report.total_net_return == pytest.approx(trade.gross_return - trade.cost)
    assert float(report.daily_returns.sum()) == pytest.approx(trade.net_return, abs=1e-15)
    assert report.daily_returns.index.equals(pd.DatetimeIndex(pd.DatetimeIndex(bars).normalize().unique()))
    assert report.daily_returns.iloc[0] == pytest.approx(-trade.cost / 2)          # entry day: half the cost, no move
    assert report.hit_rate == 1.0 and report.max_drawdown == pytest.approx(-trade.cost / 2)
    assert report.by_trigger["MACRO_PIVOT"].trades == 1


def test_a_signal_exactly_on_a_bar_enters_on_the_next_bar() -> None:
    prices = _prices()
    report = ev.BacktestEvaluator(prices, n_trials=1).evaluate(_pivot_spread(ts=ee.iso_utc(prices.index[5])))
    assert report.trades[0].entry_time == prices.index[6]


def test_gated_signals_are_not_traded_and_the_portfolio_is_capped() -> None:
    prices = _prices(10)
    legs: list[ee.TradeSignal] = []
    for k in range(5):
        legs += _pivot_spread(ts=ee.iso_utc(prices.index[2] + pd.Timedelta(minutes=k)), ref=f"pivot:{k}@x",
                              confidence=0.5 + 0.1 * k)
    legs += _pivot_spread(ts=ee.iso_utc(prices.index[45]), ref="pivot:gated@x", gated=True)  # after the 3 exits
    report = ev.BacktestEvaluator(prices, n_trials=9).evaluate(legs)
    assert report.n_trades == 3 and report.skipped == {"risk_gated": 1, "capacity": 2, "no_price_after_signal": 0}
    included = ev.BacktestEvaluator(prices, n_trials=9, spec=ev.EvaluatorSpec(include_gated=True)).evaluate(legs)
    assert included.skipped["risk_gated"] == 0 and included.n_trades == 4
    late = ev.BacktestEvaluator(prices, n_trials=9).evaluate(_pivot_spread(ts=ee.iso_utc(prices.index[-1])))
    assert late.n_trades == 0 and late.skipped["no_price_after_signal"] == 1
    assert late.deflated.degenerate and late.hit_rate == 0.0


def test_hit_rate_and_drawdown_over_a_winner_and_a_loser() -> None:
    prices = _prices(12)
    bars = prices.index
    prices.loc[bars >= bars[10], ee.INSTRUMENT_TTF] = 27.0          # winner for the short TTF leg
    prices.loc[bars >= bars[60], ee.INSTRUMENT_TTF] = 33.0          # +22 % → loser for the second spread
    legs = _pivot_spread(ts=ee.iso_utc(bars[1]), ref="pivot:a@x") + _pivot_spread(ts=ee.iso_utc(bars[45]),
                                                                                    ref="pivot:b@x")
    report = ev.BacktestEvaluator(prices, n_trials=9, spec=ev.EvaluatorSpec(holding_h=48.0)).evaluate(legs)
    assert report.n_trades == 2 and report.hit_rate == 0.5
    winner, loser = report.trades
    assert winner.net_return > 0 > loser.net_return
    equity = report.daily_returns.cumsum()
    assert report.max_drawdown == pytest.approx(float((equity - np.maximum.accumulate(
        np.concatenate([[0.0], equity.to_numpy()]))[1:]).min()))
    assert report.max_drawdown <= loser.net_return + 1e-12


@pytest.mark.parametrize("legs", [
    [_leg("SELL", ee.INSTRUMENT_TTF)],
    [_leg("SELL", ee.INSTRUMENT_TTF), _leg("BUY", ee.INSTRUMENT_JKM, ts="2026-03-03T11:00:00.000000Z")],
    [_leg("SELL", ee.INSTRUMENT_TTF), _leg("BUY", ee.INSTRUMENT_JKM, gated=True)],
    [_leg("SELL", ee.INSTRUMENT_TTF), _leg("NEUTRAL", ee.INSTRUMENT_JKM)],
    [_leg("SELL", ee.INSTRUMENT_TTF), _leg("BUY", ee.INSTRUMENT_TTF)],
    [_leg("SELL", ee.INSTRUMENT_TTF), _leg("BUY", ee.INSTRUMENT_DE_POWER)],          # no price column
], ids=["one_leg", "time", "gate", "neutral", "duplicate", "unpriced"])
def test_inconsistent_or_unpriced_spreads_are_refused(legs: list[ee.TradeSignal]) -> None:
    with pytest.raises(ev.EvaluatorInputError):
        ev.BacktestEvaluator(_prices(), n_trials=9).evaluate(legs)


def test_legs_without_event_ref_are_refused() -> None:
    legs = [dataclasses.replace(leg, event_ref=None) for leg in _pivot_spread()]
    with pytest.raises(ev.EvaluatorInputError):
        ev.group_spreads(legs)


def test_evaluator_rejects_invalid_price_frames() -> None:
    prices = _prices()
    with pytest.raises(ev.EvaluatorInputError):
        ev.BacktestEvaluator(prices.tz_localize(None), n_trials=9)
    with pytest.raises(ev.EvaluatorInputError):
        ev.BacktestEvaluator(prices.iloc[::-1], n_trials=9)
    bad = prices.copy()
    bad.iloc[3, 0] = 0.0
    with pytest.raises(ev.EvaluatorInputError):
        ev.BacktestEvaluator(bad, n_trials=9)
    with pytest.raises(ev.EvaluatorInputError):
        ev.BacktestEvaluator(prices, n_trials=0)
    with pytest.raises(ev.EvaluatorInputError):
        ev.EvaluatorSpec(leg_notional=1.5)


def test_cost_multiplier_scales_only_costs() -> None:
    prices = _prices()
    base = ev.BacktestEvaluator(prices, n_trials=9).evaluate(_pivot_spread())
    stressed = ev.BacktestEvaluator(prices, n_trials=9, spec=ev.EvaluatorSpec().with_cost_multiplier(4.0)).evaluate(
        _pivot_spread())
    assert stressed.trades[0].gross_return == base.trades[0].gross_return
    assert stressed.trades[0].cost == pytest.approx(4.0 * base.trades[0].cost)


# =====================================================================================================================
# Synthetic S-AIS generator
# =====================================================================================================================
def test_vectorised_direct_problem_equals_the_scalar_reference() -> None:
    rng = np.random.default_rng(5)
    lat, lon = rng.uniform(-60, 60, 50), rng.uniform(-179, 179, 50)
    bearing, distance = rng.uniform(0, 360, 50), rng.uniform(-500, 3000, 50)
    vlat, vlon = sg.destination_points(lat, lon, bearing, distance)
    for k in range(50):
        d, b = float(distance[k]), float(bearing[k])
        slat, slon = tm.destination_point(float(lat[k]), float(lon[k]), (b + 180.0) % 360 if d < 0 else b, abs(d))
        assert (vlat[k], vlon[k]) == pytest.approx((slat, slon), abs=1e-9)


def test_polyline_positions_lie_on_the_great_circle_legs() -> None:
    line = sg.Polyline.of(sg.laden_route(sg.ROUTING_GREAT_CIRCLE))
    s = np.linspace(0, line.total_nm, 400)
    lat, lon, bearing = line.at(s)
    steps = tm.haversine_nm_array(lat[:-1], lon[:-1], lat[1:], lon[1:])
    same_leg = np.searchsorted(line.cum_nm, s[:-1], side="right") == np.searchsorted(line.cum_nm, s[1:], side="right")
    assert steps[same_leg] == pytest.approx(np.diff(s)[same_leg], rel=1e-6)      # arc length = distance parameter
    assert bool(np.all(steps[~same_leg] <= np.diff(s)[~same_leg] + 1e-9))        # a corner cuts the chord
    cape = tm.HUBS_BY_ID[tm.HUB_CAPE].position
    first_leg = s < line.cum_nm[1] - 1.0
    to_cape = tm.initial_bearing_deg_array(lat[first_leg], lon[first_leg], cape[0], cape[1])
    assert np.all(tm.angular_difference_deg_array(bearing[first_leg], to_cape) < 1e-6)


def test_speed_profile_distance_is_the_exact_integral() -> None:
    profile = sg.plan_speed(5_000.0, 18.0, ramp_h=2.0, accelerate=True, decelerate=True,
                            slow=(100.0, 1.0, 48.0, 9.0))
    tau = np.linspace(0, profile.duration_h, 200_001)
    numeric = np.concatenate([[0.0], np.cumsum(np.diff(tau) * (profile.speed(tau)[1:] + profile.speed(tau)[:-1]) / 2)])
    assert profile.distance(tau) == pytest.approx(numeric, abs=1e-4)             # trapezoid error only at kinks
    assert float(profile.distance(np.array([profile.duration_h]))[0]) == pytest.approx(5_000.0)
    assert profile.duration_h == pytest.approx(5_000.0 / 18.0 + 2.0 + 9.0 * 49.0 / 18.0)
    with pytest.raises(sg.SyntheticAisError):
        sg.plan_speed(100.0, 18.0, ramp_h=2.0, accelerate=True, decelerate=True, slow=(1.0, 1.0, 48.0, 9.0))


def test_generator_is_byte_deterministic_and_writes_the_recorder_format(tmp_path: Path,
                                                                         tiny: tuple[Path, sg.SyntheticManifest]) -> None:
    again = tmp_path / "again.jsonl.gz"
    sg.generate(TINY, again)
    assert again.read_bytes() == tiny[0].read_bytes()
    with gzip.open(tiny[0], "rt", encoding="utf-8") as handle:
        lines = [next(handle) for _ in range(3_000)]
    kinds = set()
    for line in lines:
        record = record_from_dict(json.loads(line))
        kinds.add(type(record))
        assert json.dumps(record.to_record(), ensure_ascii=False, sort_keys=True) + "\n" == line
        assert record.source == sg.SOURCE_TAG
        assert record.station_time_utc is not None
        assert record.received_at_utc - record.station_time_utc == pd.Timedelta(seconds=TINY.receipt_latency_s)
    assert kinds == {AisPosition, AisStatic}


def test_stream_is_in_replay_order_and_counts_match_the_manifest(tiny: tuple[Path, sg.SyntheticManifest]) -> None:
    path, manifest = tiny
    keys = [(r.received_at_utc, 0 if isinstance(r, AisStatic) else 1, r.mmsi) for r in sg.iter_records(path)]
    assert keys == sorted(keys)
    assert sum(1 for k in keys if k[1] == 1) == manifest.positions == 6 * 36 * 144
    assert sum(1 for k in keys if k[1] == 0) == manifest.statics == 6 * 36 * 4
    assert {k[2] for k in keys} == manifest.fleet_mmsis


def test_synthetic_fleet_is_eligible_and_never_a_registered_fsru(tiny: tuple[Path, sg.SyntheticManifest]) -> None:
    statics = [r for r in sg.iter_records(tiny[0]) if isinstance(r, AisStatic)]
    for report in statics:
        assert stationary_unit(mmsi=report.mmsi, imo=report.imo, name=report.ship_name) is None
        assert report.ship_type == 84 and report.loa_m is not None and 250 <= report.loa_m < 350
        assert report.eta_utc is not None and report.destination_port in (sg.DEST_ASIA, sg.DEST_GULF, sg.DEST_EUROPE)
    draughts = {r.current_draft for r in statics}
    assert draughts <= {d for pair in sg.CLASS_DRAUGHT_M.values() for d in pair}


def _track(path: Path, mmsi: int, start: pd.Timestamp, end: pd.Timestamp) -> list[AisPosition]:
    return [r for r in sg.iter_records(path) if isinstance(r, AisPosition) and r.mmsi == mmsi
            and r.station_time_utc is not None and start <= r.station_time_utc < end]


def test_injected_pivot_turns_hard_to_europe_after_three_days(tiny: tuple[Path, sg.SyntheticManifest]) -> None:
    path, manifest = tiny
    (pivot,) = manifest.anomalies_of(sg.KIND_PIVOT)
    assert pivot.start_utc - pivot.departure_utc == pd.Timedelta(hours=72)
    track = _track(path, pivot.mmsi, pivot.start_utc - pd.Timedelta(hours=6), pivot.start_utc + pd.Timedelta(hours=6))
    before = [p.course_over_ground for p in track if p.course_over_ground is not None
              and p.station_time_utc is not None and p.station_time_utc < pivot.start_utc]
    after = [p.course_over_ground for p in track if p.course_over_ground is not None
             and p.station_time_utc is not None and p.station_time_utc >= pivot.end_utc]
    assert before and after
    assert abs(float(np.median(before)) - pivot.details["course_before_deg"]) < 3.0
    assert abs(float(np.median(after)) - pivot.details["course_after_deg"]) < 3.0
    gate = tm.HUBS_BY_ID[tm.HUB_NW_EUROPE].position
    last = track[-1]
    assert last.latitude is not None and last.longitude is not None
    assert tm.angular_difference_deg(pivot.details["course_after_deg"],
                                     tm.initial_bearing_deg(last.latitude, last.longitude, *gate)) < 5.0
    statics = [r for r in sg.iter_records(path) if isinstance(r, AisStatic) and r.mmsi == pivot.mmsi
               and pivot.start_utc <= r.event_time_utc <= pivot.start_utc + pd.Timedelta(hours=36)]
    assert {s.destination_port for s in statics} == {sg.DEST_ASIA, sg.DEST_EUROPE}    # crew update after 24 h


def test_injected_slow_steaming_is_18_to_9_kn_for_48h_far_offshore(tiny: tuple[Path, sg.SyntheticManifest]) -> None:
    path, manifest = tiny
    (slow,) = manifest.anomalies_of(sg.KIND_SLOW_STEAMING)
    track = _track(path, slow.mmsi, slow.start_utc - pd.Timedelta(hours=12), slow.end_utc + pd.Timedelta(hours=12))
    hold = [p for p in track if slow.start_utc + pd.Timedelta(hours=1) <= p.station_time_utc  # type: ignore[operator]
            <= slow.end_utc - pd.Timedelta(hours=1)]
    outside = [p for p in track if not slow.start_utc <= p.station_time_utc <= slow.end_utc]  # type: ignore[operator]
    assert len(hold) in (48 * 6, 48 * 6 + 1)                                      # 10-min grid vs. onset second
    assert abs(float(np.mean([p.speed_over_ground for p in hold])) - 9.0) < 0.1
    assert abs(float(np.mean([p.speed_over_ground for p in outside])) - 18.0) < 0.1
    assert max(p.speed_over_ground or 0.0 for p in hold) < 11.0
    lat = np.array([p.latitude for p in hold], dtype=float)
    lon = np.array([p.longitude for p in hold], dtype=float)
    assert float(sg.offshore_distance_nm(lat, lon).min()) >= TINY.slow_min_port_distance_nm - 10.0  # ± weather offset
    assert slow.details["min_offshore_distance_nm"] >= TINY.slow_min_port_distance_nm


def test_weather_noise_stays_within_ten_degrees_of_the_track(tiny: tuple[Path, sg.SyntheticManifest]) -> None:
    spec = TINY
    fleet = sg.build_fleet(spec)
    plans = sg.plan_anomalies(spec, fleet)
    vessel = next(v for v in fleet if v.index not in plans)
    phases = sg.build_schedule(spec, vessel)
    sail = next(p for p in phases if isinstance(p, sg.SailPhase) and p.excursions)
    tau = np.arange(3.0, sail.profile.duration_h - 3.0, 1 / 60)
    lat, lon, sog, cog = sg._sail_state(sail, tau)
    _, _, track = sg.Polyline.of(sail.points).at(sail.profile.distance(tau))
    deviation = tm.angular_difference_deg_array(cog, track)
    assert float(deviation.max()) <= 10.0 + 1e-6 and float(deviation.max()) >= 3.0
    longest = max(e.leg_h for e in sail.excursions)
    assert 2 * longest <= 6.0                                                   # "for a few hours"
    on_track = sg.Polyline.of(sail.points).at(sail.profile.distance(tau))
    offset = tm.haversine_nm_array(lat, lon, on_track[0], on_track[1])
    assert float(offset.max()) <= 18.0 * 3.0 * math.sin(math.radians(10.0)) + 1e-6


def test_manifest_and_data_hash_fail_closed(tmp_path: Path, tiny: tuple[Path, sg.SyntheticManifest]) -> None:
    path, manifest = tiny
    sg.verify_data_file(path, manifest)
    tampered = tmp_path / "tampered.jsonl.gz"
    tampered.write_bytes(path.read_bytes()[:-10] + b"0123456789")
    with pytest.raises(sg.SyntheticAisError):
        sg.verify_data_file(tampered, manifest)
    payload = json.loads(sg.manifest_path_for(path).read_text(encoding="utf-8"))
    payload["spec"]["seed"] = 2
    edited = tmp_path / "edited.manifest.json"
    edited.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(sg.SyntheticAisError):
        sg.load_manifest(edited)


@pytest.mark.parametrize("changes", [{"weather_deviation_deg": (3.0, 12.0)}, {"weather_leg_h": (1.0, 5.0)},
                                    {"n_pivots": 30, "n_slow_steaming": 30}, {"step_s": 7}, {"routing": "suez"},
                                    {"slow_sog_kn": 20.0}, {"start_utc": "2026-03-02T00:00:00"}])
def test_generator_spec_rejects_invalid_settings(changes: dict[str, Any]) -> None:
    with pytest.raises(sg.SyntheticAisError):
        dataclasses.replace(sg.DEFAULT_SPEC, **changes)


# =====================================================================================================================
# Streaming / sharded replay
# =====================================================================================================================
def test_streaming_and_sharded_replay_equal_macro_engine_simulate(tiny: tuple[Path, sg.SyntheticManifest],
                                                                   tiny_market: ev.SyntheticMarket) -> None:
    path, manifest = tiny
    records = list(sg.iter_records(path))
    reference = me.simulate(records, lng_fleet=manifest.fleet_mmsis, curve_quotes=tiny_market.curve,
                            current_sti=0.02)
    stream = mr.replay_stream(iter(records), lng_fleet=manifest.fleet_mmsis, curve_quotes=tiny_market.curve,
                              current_sti=0.02)
    sharded = mr.replay_file(path, lng_fleet=manifest.fleet_mmsis, curve_quotes=tiny_market.curve, current_sti=0.02,
                             workers=2)
    assert len(reference.events) == 2 and len(reference.signals) == 2
    assert reference.events == stream.events == sharded.events
    assert reference.signals == stream.signals == sharded.signals
    assert reference.stats == stream.stats == sharded.stats
    assert sharded.records == len(records) and sharded.workers == 2


def test_replay_refuses_a_stream_out_of_order(tiny: tuple[Path, sg.SyntheticManifest]) -> None:
    path, manifest = tiny
    records = list(sg.iter_records(path))[:200]
    records[100], records[150] = records[150], records[100]
    with pytest.raises(mr.ReplayOrderError):
        mr.replay_stream(iter(records), lng_fleet=manifest.fleet_mmsis)


def test_sharded_replay_refuses_silence_that_could_change_evictions(tmp_path: Path,
                                                                    tiny: tuple[Path, sg.SyntheticManifest]) -> None:
    path, manifest = tiny
    mmsi = min(manifest.fleet_mmsis)
    silent_from = manifest.spec.start + pd.Timedelta(days=5)
    silent_to = silent_from + pd.Timedelta(hours=30)
    gappy = tmp_path / "gappy.jsonl"
    with gzip.open(path, "rt", encoding="utf-8") as src, gappy.open("w", encoding="utf-8") as dst:
        for line in src:
            record = record_from_dict(json.loads(line))
            if record.mmsi == mmsi and silent_from <= record.received_at_utc < silent_to:
                continue
            dst.write(line)
    with pytest.raises(mr.ShardEquivalenceError):
        mr.replay_file(gappy, lng_fleet=manifest.fleet_mmsis, workers=2)


def _detection(kind: str, mmsi: int, at: pd.Timestamp) -> mr.DetectedEvent:
    return mr.DetectedEvent(kind, mmsi, at, f"{kind}:{mmsi}@{at}", None)


def test_detection_matching_counts_recall_latency_and_false_positives() -> None:
    def anomaly(anomaly_id: str, kind: str, mmsi: int, start: pd.Timestamp) -> sg.InjectedAnomaly:
        return sg.InjectedAnomaly(anomaly_id, kind, mmsi, 0, start - pd.Timedelta(days=3), start,
                                  start + pd.Timedelta(hours=1), 0.0, 0.0, {})

    a1 = anomaly("pivot-01", sg.KIND_PIVOT, 1, T0)
    a2 = anomaly("slow-01", sg.KIND_SLOW_STEAMING, 2, T0 + pd.Timedelta(days=2))
    a3 = anomaly("pivot-02", sg.KIND_PIVOT, 3, T0 + pd.Timedelta(days=4))
    detections = [_detection(sg.KIND_PIVOT, 1, T0 + pd.Timedelta(hours=10)),                # hit
                  _detection(sg.KIND_SLOW_STEAMING, 2, T0 + pd.Timedelta(days=2, hours=25)),  # hit
                  _detection(sg.KIND_PIVOT, 2, T0 + pd.Timedelta(days=2, hours=5)),          # wrong kind → FP
                  _detection(sg.KIND_PIVOT, 3, T0 + pd.Timedelta(days=3)),                   # before the event → FP
                  _detection(sg.KIND_PIVOT, 9, T0 + pd.Timedelta(days=1))]                   # unknown vessel → FP
    report = mr.match_detections([a3, a2, a1], detections)
    assert [o.anomaly.anomaly_id for o in report.outcomes] == ["pivot-01", "slow-01", "pivot-02"]
    assert report.recall(sg.KIND_PIVOT) == 0.5 and report.recall(sg.KIND_SLOW_STEAMING) == 1.0
    assert report.latencies_h(sg.KIND_PIVOT) == [pytest.approx(10.0)]
    assert report.latencies_h(sg.KIND_SLOW_STEAMING) == [pytest.approx(25.0)]
    assert len(report.false_positives) == 3 and report.outcomes[2].latency_h is None


# =====================================================================================================================
# Event study (§4x): CAR of TTF around every signal, Šidák-adjusted t / BMP / bootstrap / sign-flip
# =====================================================================================================================
ES_START = pd.Timestamp("2026-01-05T00:00:00Z")                      # a Monday
ES_SPACING_DAYS = 12


def _es_spread(ts: pd.Timestamp, ref: str, *, trigger: str = "MACRO_PIVOT", ttf_side: str = "SELL",
               gated: bool = False) -> list[ee.TradeSignal]:
    stamp = ts.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    other = "BUY" if ttf_side == "SELL" else "SELL"
    return [_leg(ttf_side, ee.INSTRUMENT_TTF, ts=stamp, ref=ref, trigger=trigger, gated=gated),
            _leg(other, ee.INSTRUMENT_JKM, ts=stamp, ref=ref, trigger=trigger, gated=gated)]


def _es_window(n_events: int) -> tuple[pd.Timestamp, pd.Timestamp, list[pd.Timestamp]]:
    pivots = [ES_START + pd.Timedelta(days=20 + ES_SPACING_DAYS * k, hours=5) for k in range(n_events)]
    return ES_START, ES_START + pd.Timedelta(days=40 + ES_SPACING_DAYS * n_events), pivots


def _es_market(n_events: int, drift: float, *, seed: int = ev.MarketSimSpec().seed,
               ttf_side: str = "SELL") -> tuple[ev.SyntheticMarket, list[ee.TradeSignal]]:
    """Synthetic market with ``n_events`` pivots 12 days apart; signals 9.3 h after each (the detector's latency)."""
    start, end, pivots = _es_window(n_events)
    market = ev.simulate_gas_market(start, end, pivots,
                                    spec=dataclasses.replace(ev.MarketSimSpec(), seed=seed, pivot_drift_total=drift))
    signals = [leg for k, p in enumerate(pivots)
               for leg in _es_spread(p + pd.Timedelta(hours=9.3), f"pivot:{k}", ttf_side=ttf_side)]
    return market, signals


def test_sidak_level_and_the_sign_flip_floor() -> None:
    assert ev.sidak_alpha(0.05, 1) == pytest.approx(0.05)
    alpha9 = ev.sidak_alpha(0.05, 9)
    assert alpha9 == pytest.approx(0.005683, rel=1e-3) and 1.0 - (1.0 - alpha9) ** 9 == pytest.approx(0.05)
    assert ev.min_events_for_sign_flip(0.05) == 6 and ev.min_events_for_sign_flip(alpha9) == 9
    assert 2 / 2 ** 5 > 0.05 >= 2 / 2 ** 6 and 2 / 2 ** 8 > alpha9 >= 2 / 2 ** 9
    for bad in ((0.05, 0), (1.0, 3), (0.0, 3)):
        with pytest.raises(ev.EvaluatorInputError):
            ev.sidak_alpha(*bad)


def test_t_test_matches_scipy_and_bmp_is_the_t_test_of_standardised_cars() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(-0.01, 0.03, 12)
    reference = st.ttest_1samp(x, 0.0)
    assert ev.one_sample_t_test(x) == pytest.approx((float(reference.statistic), float(reference.pvalue)))
    var = rng.uniform(0.0004, 0.004, 12)
    assert ev.bmp_test(x, var) == pytest.approx(ev.one_sample_t_test(x / np.sqrt(var)))
    assert all(math.isnan(v) for v in ev.bmp_test(x[:3], [0.0, 0.0, 1e-4]))       # < 2 usable standardised CARs
    assert ev.one_sample_t_test([0.02, 0.02, 0.02]) == (math.inf, 0.0)
    assert ev.one_sample_t_test([0.0, 0.0]) == (0.0, 1.0)
    with pytest.raises(ev.EvaluatorInputError):
        ev.one_sample_t_test([0.1])
    with pytest.raises(ev.EvaluatorInputError):
        ev.bmp_test([0.1, 0.2], [0.1])


def test_patell_z_by_hand() -> None:
    cars, var, sizes = [-0.06, -0.02, 0.01], [0.0036, 0.0016, 0.0], [100, 60, 100]      # third: σ = 0 → left out
    z = (-0.06 / 0.06 - 0.02 / 0.04) / math.sqrt(98 / 96 + 58 / 56)
    assert ev.patell_test(cars, var, sizes) == pytest.approx((z, 2 * st.norm.sf(abs(z))))
    assert all(math.isnan(v) for v in ev.patell_test([0.1], [0.0], [100]))
    with pytest.raises(ev.EvaluatorInputError):
        ev.patell_test([0.1, 0.2], [0.1, 0.1], [100])


def test_sign_flip_test_by_hand_and_by_monte_carlo() -> None:
    rng = np.random.default_rng(1)
    assert ev.sign_flip_test([1.0, 2.0, 3.0], rng=rng) == pytest.approx((2 / 8, 2 / 8))   # only ±(1 + 2 + 3) reach 6
    assert ev.sign_flip_test([3.0, -1.0, 2.0], rng=rng)[0] == pytest.approx(4 / 8)         # |Σ| ≥ 4: 6, 4, 4, 6 of 8
    x = np.random.default_rng(2).normal(0.4, 1.0, 12)
    exact, floor = ev.sign_flip_test(x, rng=rng)
    approx, mc_floor = ev.sign_flip_test(x, rng=rng, exact_max_n=4, resamples=200_000)
    assert floor == 2 / 4_096 and mc_floor == pytest.approx(max(2 / 4_096, 1 / 200_001))
    assert approx == pytest.approx(exact, abs=0.005)
    assert ev.sign_flip_test([0.0, 0.0, 0.0], rng=rng)[0] == 1.0
    with pytest.raises(ev.EvaluatorInputError):
        ev.sign_flip_test([0.1, 0.2], rng=rng, exact_max_n=25)


def test_bootstrap_interval_and_null_centred_p_value() -> None:
    rng = np.random.default_rng(3)
    strong = np.array([-0.08, -0.06, -0.07, -0.09, -0.05, -0.065, -0.075, -0.085])
    (ci99, ci95), p_strong = ev.bootstrap_mean(strong, rng=rng, resamples=20_000, levels=(0.99, 0.95))
    assert ci99[0] <= ci95[0] < ci95[1] <= ci99[1] < 0.0 and p_strong == pytest.approx(1 / 20_001)
    noise = np.random.default_rng(4).normal(0.0, 0.05, 40)
    (ci,), p_noise = ev.bootstrap_mean(noise, rng=rng, resamples=5_000)
    assert ci[0] < float(np.mean(noise)) < ci[1]
    assert p_noise == pytest.approx(ev.one_sample_t_test(noise)[1], abs=0.05)              # ≈ the t-test for N = 40
    with pytest.raises(ev.EvaluatorInputError):
        ev.bootstrap_mean(strong, rng=rng, resamples=10)
    with pytest.raises(ev.EvaluatorInputError):
        ev.bootstrap_mean(strong, rng=rng, levels=(1.0,))


@pytest.mark.parametrize("model", [ev.NORMAL_ZERO_MEAN, ev.NORMAL_CONSTANT_MEAN])
def test_event_study_car_estimation_and_variance_by_hand(model: str) -> None:
    bars = ev.trading_bars(ES_START, ES_START + pd.Timedelta(days=40))
    k = np.arange(len(bars), dtype=np.float64)
    t0 = pd.Timestamp("2026-01-28T11:20:00Z")                          # Wednesday, between two bars
    step = np.asarray(bars > t0 + pd.Timedelta(hours=2), dtype=np.float64)
    log_p = np.log(30.0) + 0.004 * (-1.0) ** k + 0.0001 * k - 0.03 * step   # zig-zag + trend + −3 % two hours after T0
    prices = pd.DataFrame({ee.INSTRUMENT_TTF: np.exp(log_p), ee.INSTRUMENT_JKM: 32.0}, index=bars)
    spec = ev.EventStudySpec(estimation_bars=60, min_estimation_bars=30, normal_model=model)
    report = ev.EventStudyEvaluator(prices, n_trials=1, spec=spec).evaluate(_es_spread(t0, "pivot:x"))
    window = report.by_trigger["MACRO_PIVOT"].events[0]

    def asof(ts: pd.Timestamp) -> int:                                 # independent: boolean mask, not searchsorted
        return int(np.flatnonzero(np.asarray(bars <= ts))[-1])

    i_a, i_0, i_b = asof(t0 - pd.Timedelta(hours=24)), asof(t0), asof(t0 + pd.Timedelta(hours=72))
    estimation = np.diff(log_p)[i_a - 60:i_a]                          # the 60 returns ending at bars ≤ T0 − 24 h
    if model == ev.NORMAL_ZERO_MEAN:
        mu, sigma, inflation = 0.0, math.sqrt(float(np.mean(estimation ** 2))), 0.0
    else:
        mu, sigma, inflation = float(estimation.mean()), float(estimation.std(ddof=1)), 1 / 60
    n_post = i_b - i_0
    assert (window.n_estimation, window.n_pre, window.n_post) == (60, i_0 - i_a, n_post)
    assert window.mu_bar == pytest.approx(mu) and window.sigma_bar == pytest.approx(sigma)
    assert window.car_pre == pytest.approx(log_p[i_0] - log_p[i_a] - mu * (i_0 - i_a))
    assert window.car_post == pytest.approx(log_p[i_b] - log_p[i_0] - mu * n_post)
    assert window.car_post == pytest.approx(-0.03, abs=0.01)
    assert window.var_post == pytest.approx(sigma ** 2 * n_post * (1 + n_post * inflation))
    assert len(window.car_path) == 97 and window.car_path[0] == 0.0
    assert window.car_path[24] == pytest.approx(window.car_pre)
    assert window.car_path[-1] - window.car_path[24] == pytest.approx(window.car_post)
    assert window.expected_sign == -1 and window.scar_post == pytest.approx(window.car_post / math.sqrt(window.var_post))


def test_event_study_skips_fail_closed_and_clusters_overlapping_windows() -> None:
    market, _ = _es_market(0, 0.0)
    first, last = market.prices.index[0], market.prices.index[-1]
    spreads = [*_es_spread(first + pd.Timedelta(hours=3), "a"),         # T0 − 24 h before the first bar
               *_es_spread(first + pd.Timedelta(days=3), "b"),          # < 50 clean estimation returns
               *_es_spread(last - pd.Timedelta(hours=10), "c"),         # T0 + 72 h after the last bar
               *_es_spread(first + pd.Timedelta(days=20), "d"),
               *_es_spread(first + pd.Timedelta(days=21), "e"),         # window overlaps d → one observation
               *_es_spread(first + pd.Timedelta(days=30), "f", gated=True)]
    report = ev.EventStudyEvaluator(market.prices, n_trials=1).evaluate(spreads)
    assert dict(report.skipped) == {"risk_gated": 0, "no_price_before_window": 1, "window_incomplete": 1,
                                    "insufficient_estimation": 1}
    study = report.by_trigger["MACRO_PIVOT"]
    assert [w.ref for w in study.events] == ["d", "e", "f"] and study.clusters == 2 and study.gated_events == 1
    assert study.post is not None and (study.post.n_events, study.post.n_observations) == (3, 2)
    assert study.verdict == ev.VERDICT_INSUFFICIENT                               # 2 observations < 3
    strict = ev.EventStudyEvaluator(market.prices, n_trials=1, spec=ev.EventStudySpec(
        include_gated=False, cluster_overlapping=False)).evaluate(spreads)
    assert strict.skipped["risk_gated"] == 1 and strict.by_trigger["MACRO_PIVOT"].clusters == 2
    with pytest.raises(ev.EvaluatorInputError):
        ev.EventStudyEvaluator(market.prices.drop(columns=[ee.INSTRUMENT_TTF]), n_trials=1)
    with pytest.raises(ev.EvaluatorInputError):
        ev.EventStudyEvaluator(market.prices, n_trials=0)


def _car_test(**changes: Any) -> ev.CarTest:
    base = ev.CarTest(window="post", n_events=8, n_observations=8, mean_car=-0.05, median_car=-0.05, sd_car=0.02,
                      positive_share=0.0, t_stat=-7.0, p_value=0.0002, p_value_directional=0.0001, bmp_t=-6.0,
                      bmp_p=0.0005, patell_z=-5.0, patell_p=1e-6, bootstrap_ci=(-0.07, -0.03), bootstrap_ci_95=(-0.065, -0.035), bootstrap_p=0.0001,
                      sign_flip_p=0.0078, sign_flip_floor=0.0078)
    return dataclasses.replace(base, **changes)


@pytest.mark.parametrize(("changes", "sign", "verdict"), [
    ({}, -1, ev.VERDICT_SIGNIFICANT),
    ({}, 0, ev.VERDICT_SIGNIFICANT),
    ({"sign_flip_p": 0.0625, "sign_flip_floor": 0.0625}, -1, ev.VERDICT_FRAGILE),
    ({"bootstrap_ci": (-0.07, 0.001)}, -1, ev.VERDICT_FRAGILE),
    ({"bmp_p": 0.02}, -1, ev.VERDICT_FRAGILE),
    ({"p_value": 0.02}, -1, ev.VERDICT_NOT_SIGNIFICANT),
    ({}, 1, ev.VERDICT_WRONG_SIGN),
    ({"n_observations": 2}, -1, ev.VERDICT_INSUFFICIENT),
])
def test_event_study_verdict(changes: dict[str, Any], sign: int, verdict: str) -> None:
    assert ev.event_study_verdict(_car_test(**changes), expected_sign=sign, alpha_adjusted=0.01,
                                  min_events=3)[0] == verdict
    assert ev.event_study_verdict(None, expected_sign=-1, alpha_adjusted=0.01, min_events=3) == (
        ev.VERDICT_INSUFFICIENT, {})


def test_event_study_finds_an_injected_drift_and_nothing_where_none_was_injected() -> None:
    market, signals = _es_market(10, -0.12)
    report = ev.EventStudyEvaluator(market.prices, n_trials=1).evaluate(signals)
    study = report.by_trigger["MACRO_PIVOT"]
    assert study.verdict == ev.VERDICT_SIGNIFICANT and all(study.checks.values())
    assert study.clusters == 10 and study.expected_sign == -1
    assert study.post is not None and study.pre is not None
    assert study.post.mean_car < -0.05 and abs(study.pre.mean_car) < abs(study.post.mean_car)
    placebo, _ = _es_market(10, 0.0)                                   # same shocks, no injected reaction
    assert ev.EventStudyEvaluator(placebo.prices, n_trials=1).evaluate(signals).by_trigger[
        "MACRO_PIVOT"].verdict == ev.VERDICT_NOT_SIGNIFICANT
    _, buy = _es_market(10, -0.12, ttf_side="BUY")                     # hypothesis "TTF up" on a falling market
    assert ev.EventStudyEvaluator(market.prices, n_trials=1).evaluate(buy).by_trigger[
        "MACRO_PIVOT"].verdict == ev.VERDICT_WRONG_SIGN
    # the same ten events judged at N = 9 trials (α* = 0.57 %): the exact sign-flip p = 6 / 1024 misses α*
    deflated = ev.EventStudyEvaluator(market.prices, n_trials=9).evaluate(signals)
    assert deflated.alpha_adjusted == pytest.approx(ev.sidak_alpha(0.05, 9))
    assert deflated.by_trigger["MACRO_PIVOT"].verdict == ev.VERDICT_FRAGILE
    json.dumps(deflated.summary(), default=str)


def test_event_study_primary_test_is_calibrated_under_the_null() -> None:
    start, end, pivots = _es_window(8)
    signals = [leg for k, p in enumerate(pivots) for leg in _es_spread(p + pd.Timedelta(hours=9.3), f"pivot:{k}")]
    spec = ev.EventStudySpec(bootstrap_resamples=200, sign_flip_resamples=200)
    paths = 400
    rejections = patell_rejections = 0
    for k in range(paths):
        market = ev.simulate_gas_market(start, end, pivots, spec=dataclasses.replace(
            ev.MarketSimSpec(), seed=10_000 + k, pivot_drift_total=0.0))
        post = ev.EventStudyEvaluator(market.prices, n_trials=1, spec=spec).evaluate(signals).by_trigger[
            "MACRO_PIVOT"].post
        assert post is not None and post.n_observations == 8
        rejections += post.p_value <= 0.05
        patell_rejections += post.patell_p <= 0.05
    assert 0.025 <= rejections / paths <= 0.08 and 0.025 <= patell_rejections / paths <= 0.08


def test_event_study_power_curve_grows_with_the_drift_on_the_dsr_paths() -> None:
    start, end, pivots = _es_window(10)
    _, signals = _es_market(10, 0.0)
    points = ev.event_study_power_curve(signals, start, end, pivots, drifts=(0.0, -0.12), paths=12, n_trials=1,
                                        trigger="MACRO_PIVOT", spec=ev.EventStudySpec(bootstrap_resamples=500))
    assert [p.pivot_drift_total for p in points] == [0.0, -0.12]
    assert all(p.paths == 12 and p.trigger == "MACRO_PIVOT" for p in points)
    assert points[0].significant_rate <= 0.25 and points[1].significant_rate >= 0.75
    assert points[0].patell_rate <= 0.25 and points[1].patell_rate >= points[1].primary_rate
    assert points[1].median_mean_car < points[0].median_mean_car and points[1].median_p < points[0].median_p
    with pytest.raises(ev.EvaluatorInputError):
        ev.event_study_power_curve(signals, start, end, pivots, drifts=(0.0,), paths=0, n_trials=1,
                                   trigger="MACRO_PIVOT")


@pytest.mark.parametrize("changes", [{"pre_window_h": 0.0}, {"post_window_h": 72.5}, {"min_estimation_bars": 1},
                                     {"normal_model": "market_model"},
                                     {"estimation_bars": 40}, {"alpha": 0.5}, {"min_events": 1},
                                     {"bootstrap_resamples": 50}, {"sign_flip_exact_max_n": 25}])
def test_event_study_spec_rejects_invalid_settings(changes: dict[str, Any]) -> None:
    with pytest.raises(ev.EvaluatorInputError):
        dataclasses.replace(ev.EventStudySpec(), **changes)


# =====================================================================================================================
# Finding of the synthetic run (§4w): floating-storage re-arming vs. the 10-min memory bucket - fixed in v2.2 (§4x)
# =====================================================================================================================
_DEFECT_START = (20.0, -45.0)            # mid-Atlantic, ≈ 1 100 nm from the nearest port reference


def _slow_run(step_min: int, *, flip_at_h: float, hours: float = 52.0) -> list[Any]:
    """Laden modern carrier: 2 h at 17 kn, then 9 kn towards the Cape; one report of 11.2 kn at ``flip_at_h``."""
    cape = tm.HUBS_BY_ID[tm.HUB_CAPE].position
    eta = T0 + pd.Timedelta(days=30)
    records: list[Any] = [AisStatic(538_009_999, 5, T0 + pd.Timedelta(hours=h) - pd.Timedelta(seconds=1), None,
                                    9_900_001, "CALL", "TEST LNG", 84, 250, 45, 20, 26, 11.4, "JP FTT", None, eta,
                                    "test") for h in range(0, int(hours) + 6, 6)]
    lat, lon = _DEFECT_START
    for k in range(int((hours + 2.0) * 60 / step_min)):
        t = T0 + pd.Timedelta(minutes=k * step_min)
        h = k * step_min / 60.0
        sog = 17.0 if h < 2.0 else (11.2 if abs(h - flip_at_h) < 1e-9 else 9.0)
        cog = tm.initial_bearing_deg(lat, lon, cape[0], cape[1])
        records.append(AisPosition(538_009_999, 1, t, None, lat, lon, sog, round(cog, 1), None, 0, "TEST LNG", "test"))
        lat, lon = tm.destination_point(lat, lon, cog, sog * step_min / 60.0)
    return records


def _run_defect(records: list[Any]) -> me.SimulationResult:
    from src.macro import pivot_detector as pdx

    curve = [pdx.CalendarSpreadQuote(T0 + pd.Timedelta(days=d, hours=18), 31.0, 32.4, "test") for d in range(-1, 4)]
    return me.simulate(records, lng_fleet={538_009_999}, curve_quotes=curve, current_sti=0.02)


def test_control_one_floating_event_per_run_at_ten_minute_cadence() -> None:
    result = _run_defect(_slow_run(10, flip_at_h=50.0 + 10 / 60))       # the 11.2 kn report is a stored fix
    assert len(result.events) == 1 and len(result.signals) == 1


def test_fixed_minute_reports_no_longer_rearm_floating_storage_through_a_thinned_bucket() -> None:
    # was a strict xfail on macro-pivot-v1 (2 events / 2 spreads): v2.2 commits only the bucket-opening report, the
    # 11.2 kn report at hh:54 never reaches memory or state (Härtetests in tests/test_macro_pivot.py)
    records = _slow_run(1, flip_at_h=50.0 + 54 / 60)                    # 11.2 kn at hh:54, 9 kn at hh:55 (same bucket)
    result = _run_defect(records)
    assert len(result.events) == 1 and len(result.signals) == 1
    statics = [r for r in records if isinstance(r, AisStatic)]
    positions = [r for r in records if isinstance(r, AisPosition)]                     # 60-s grid aligned at T0
    assert result.stats.thinned > 0 and result.events == _run_defect([*statics, *positions[::10]]).events


# =====================================================================================================================
# End-to-end pipeline (tiny data set)
# =====================================================================================================================
def test_tiny_pipeline_detects_every_anomaly_and_reuses_its_cache(tmp_path: Path,
                                                                  caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="macro_backtest")
    data = tmp_path / "pipe.jsonl.gz"
    kwargs: dict[str, Any] = {"data_path": data, "spec": TINY, "market_spec": ev.MarketSimSpec(),
                              "evaluator_spec": ev.EvaluatorSpec(), "n_trials": 9, "sti": 0.02, "workers": 1,
                              "power_paths": 2}
    first = rb.run_pipeline(**kwargs)
    assert not first.replay.cached
    assert first.detection.recall(sg.KIND_PIVOT) == 1.0 and first.detection.recall(sg.KIND_SLOW_STEAMING) == 1.0
    assert first.detection.false_positives == ()
    pivot_lat = first.detection.latencies_h(sg.KIND_PIVOT)[0]
    slow_lat = first.detection.latencies_h(sg.KIND_SLOW_STEAMING)[0]
    assert 9.0 <= pivot_lat <= 12.0 and 24.0 < slow_lat <= 27.0
    assert first.main.n_trades == 2 and set(first.main.by_trigger) == {"MACRO_PIVOT", "MACRO_FLOATING_STORAGE"}
    pivot_trade = next(t for t in first.main.trades if t.trigger == "MACRO_PIVOT")
    placebo_trade = next(t for t in first.placebo.trades if t.trigger == "MACRO_PIVOT")
    assert pivot_trade.gross_return > placebo_trade.gross_return                  # the injected reaction is captured
    assert first.cost_stress[4.0].total_net_return < first.main.total_net_return
    assert len(first.power) == len(rb.POWER_DRIFTS) and all(p.paths == 2 for p in first.power)
    study = first.event_study
    assert study.n_trials == 9 and study.alpha_adjusted == pytest.approx(ev.sidak_alpha(0.05, 9))
    assert set(study.by_trigger) == {"MACRO_PIVOT", "MACRO_FLOATING_STORAGE"}
    assert all(len(s.events) == 1 and s.verdict == ev.VERDICT_INSUFFICIENT for s in study.by_trigger.values())
    assert set(first.event_study_placebo.by_trigger) == set(study.by_trigger)
    assert len(first.event_study_power) == len(rb.POWER_DRIFTS)
    assert "Event-Study Significance Report" in caplog.text
    payload = rb.report_payload(first, market_spec=ev.MarketSimSpec(), n_trials=9, sti=0.02)
    json.dumps(payload, default=str)
    assert set(payload["event_study"]) == {"main", "placebo", "power"}
    assert payload["detection"]["recall"] == {sg.KIND_PIVOT: 1.0, sg.KIND_SLOW_STEAMING: 1.0}

    second = rb.run_pipeline(**{**kwargs, "power_paths": 0})
    assert second.replay.cached and second.replay.legs == first.replay.legs
    assert second.main.summary() == first.main.summary()
    gated = rb.run_pipeline(**{**kwargs, "power_paths": 0, "sti": None})          # unknown STI → every spread gated
    assert not gated.replay.cached and gated.main.n_trades == 0
    assert gated.main.skipped["risk_gated"] == 2


def test_cli_runs_end_to_end_and_writes_a_synthetic_report(tmp_path: Path) -> None:
    data, report = tmp_path / "cli.jsonl.gz", tmp_path / "report.json"
    args = ["--data", str(data), "--vessels", "8", "--days", "50", "--step-s", "600", "--pivots", "1",
            "--slow-steaming", "1", "--workers", "1", "--power-paths", "0", "--report", str(report)]
    assert rb.main(args) == rb.EXIT_OK
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["note"].startswith("SYNTHETIC") and payload["n_trials"] == 9
    assert payload["detection"]["false_positives"] == [] and payload["backtest"]["trades"] == 2
    assert payload["event_study"]["main"]["n_trials"] == 9 and payload["event_study"]["power"] == []
    assert rb.cache_path_for(data).exists()
    # 5 + 5 default anomalies cannot fit 6 carriers → fail-closed input error, no report
    assert rb.main(["--data", str(tmp_path / "bad.jsonl.gz"), "--vessels", "6", "--report",
                    str(tmp_path / "bad.json")]) == rb.EXIT_INPUT
    assert not (tmp_path / "bad.json").exists()


# =====================================================================================================================
# Guards
# =====================================================================================================================
def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def _code_strings(tree: ast.Module) -> set[str]:
    """String constants that are not docstrings (documentation may name the files it never touches)."""
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    return {n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings}


NEW_MODULES = [ROOT / "src" / "data" / "synthetic_ais_generator.py", ROOT / "src" / "analytics" / "dsr_evaluator.py",
               ROOT / "src" / "analytics" / "macro_replay.py", ROOT / "scripts" / "run_macro_backtest.py"]


@pytest.mark.parametrize("path", NEW_MODULES, ids=lambda p: p.name)
def test_module_touches_no_real_prices_no_trial_log_no_env_and_has_no_broad_except(path: Path) -> None:
    forbidden = {"yfinance", "requests", "src.data.intraday_fetcher", "src.data.daily_fetcher",
                 "src.data.benchmark_fetcher", "src.data.commodity_fetcher", "src.data.futures_fetcher",
                 "src.data_fetchers.market_data", "src.data_fetchers.gas_fetcher"}
    assert not _imports(path) & forbidden
    tree = ast.parse(path.read_text(encoding="utf-8"))
    identifiers = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not identifiers & {"DSR_TRIAL_LOG_PATH", "TRIAL_LOG_PATH", "register_trial", "load_trial_log",
                              "trial_sr_variance_from_log", "getenv", "environ", "MACRO_SIGNALS_LOG_PATH",
                              "SIGNALS_LOG_PATH", "publish_spreads", "SignalLog"}
    assert not any("dsr_trial_log" in s or "signals_log.json" in s for s in _code_strings(tree))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"{path.name}:{node.lineno}: nacktes except"
            names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
            assert not names & {"Exception", "BaseException"}, f"{path.name}:{node.lineno}: breites except"


def test_evaluator_delegates_the_dsr_arithmetic_to_the_single_source_of_truth() -> None:
    assert {"src.research.dsr_calculator", "src.research.performance"} <= _imports(NEW_MODULES[1])
    assert "src.research.dsr_calculator" not in _imports(NEW_MODULES[0]) | _imports(NEW_MODULES[2])


def test_generator_does_not_depend_on_the_detector_it_tests() -> None:
    assert "src.macro.pivot_detector" not in _imports(NEW_MODULES[0])
    assert "src.signals.macro_engine" not in _imports(NEW_MODULES[0])


def test_module6_freezes_are_untouched() -> None:
    assert me.verify_spec() == []


def test_trial_log_is_not_created_by_a_pipeline_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.research import dsr_calculator

    sentinel = tmp_path / "dsr_trial_log.json"
    monkeypatch.setattr(dsr_calculator, "TRIAL_LOG_PATH", sentinel)

    def forbidden(*_: object, **__: object) -> NoReturn:
        raise AssertionError("trial registry touched")

    monkeypatch.setattr(dsr_calculator, "register_trial", forbidden)
    monkeypatch.setattr(dsr_calculator, "load_trial_log", forbidden)
    rb.run_pipeline(data_path=tmp_path / "x.jsonl.gz", spec=TINY, market_spec=ev.MarketSimSpec(),
                    evaluator_spec=ev.EvaluatorSpec(), n_trials=9, sti=0.02, workers=1, power_paths=1)
    assert not sentinel.exists()
