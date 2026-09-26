"""Portfolio engine (Phase D4): |Z| priority, capacity and ticker limits, pair uniqueness, PnL tracking."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.features.ou_spread import OUParams
from src.portfolio.portfolio_engine import (
    BLOCK_CAPACITY, BLOCK_TICKER, DEFAULT_CAPITAL_BASE_EUR, PairSchedule, PortfolioConfig, PortfolioEngine,
    annualized_sharpe, drawdown_stats,
)
from src.signals.zscore_engine import EngineConfig, PairModel, simulate_pair

SIGMA = 0.01
DATES = pd.bdate_range("2018-01-01", periods=40)
OU_ENGINE = EngineConfig(zscore_mode="ou")
UNLIMITED = PortfolioConfig(max_concurrent_pairs=50, max_pairs_per_ticker=50, engine=OU_ENGINE)


def _model(dep: str, hedge: str, beta: float = 0.8, half_life: float = 5.0) -> PairModel:
    phi = 2.0 ** (-1.0 / half_life)
    ou = OUParams(phi=phi, intercept=0.0, mu=0.0, sigma_eps=SIGMA * math.sqrt(1 - phi ** 2), sigma_eq=SIGMA,
                  half_life=half_life, n_obs=500)
    return PairModel(dep, hedge, beta=beta, alpha=0.1, half_life_days=half_life, ou=ou)


def _frame(z_path: list[float], model: PairModel, seed: int, dates: pd.DatetimeIndex = DATES) -> pd.DataFrame:
    """Prices whose OU z-score equals ``z_path`` exactly."""
    rng = np.random.default_rng(seed)
    z = np.asarray(z_path + [0.0] * (len(dates) - len(z_path)), dtype=float)
    log_hedge = math.log(20.0) + np.cumsum(rng.normal(0.0, 0.01, len(dates)))
    close_hedge = np.exp(log_hedge)
    close_dep = np.exp(model.alpha + model.beta * log_hedge + SIGMA * z)
    return pd.DataFrame({"close_dep": close_dep, "close_hedge": close_hedge, "high_dep": close_dep * 1.002,
                         "low_dep": close_dep * 0.998, "high_hedge": close_hedge * 1.002,
                         "low_hedge": close_hedge * 0.998}, index=dates)


def _schedule(dep: str, hedge: str, z_path: list[float], seed: int, **kwargs) -> PairSchedule:  # type: ignore[no-untyped-def]
    model = _model(dep, hedge)
    return PairSchedule(model=model, frame=_frame(z_path, model, seed), **kwargs)


def _entry_path(z_at_entry: float) -> list[float]:
    return [0.0] * 5 + [z_at_entry] * 3 + [0.0] * 5


def test_single_schedule_reproduces_the_pair_engine() -> None:
    rng = np.random.default_rng(3)
    n, phi = 900, 2 ** (-1 / 8)
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + rng.normal(0, 0.03 * math.sqrt(1 - phi ** 2))
    dates = pd.bdate_range("2014-01-01", periods=n)
    log_hedge = math.log(20) + np.cumsum(rng.normal(0, 0.01, n))
    close_dep, close_hedge = np.exp(0.1 + 0.8 * log_hedge + s), np.exp(log_hedge)
    ranges = rng.uniform(0.003, 0.01, (n, 2))
    frame = pd.DataFrame({"close_dep": close_dep, "close_hedge": close_hedge,
                          "high_dep": close_dep * (1 + ranges[:, 0]), "low_dep": close_dep * (1 - ranges[:, 0]),
                          "high_hedge": close_hedge * (1 + ranges[:, 1]), "low_hedge": close_hedge * (1 - ranges[:, 1])},
                         index=dates)
    model = PairModel("D", "H", beta=0.8, alpha=0.1, half_life_days=8.0)
    single = simulate_pair(frame, model, EngineConfig()).trades
    portfolio = PortfolioEngine([PairSchedule(model, frame)],
                                PortfolioConfig(max_concurrent_pairs=10, max_pairs_per_ticker=10)).run(dates[0], dates[-1])
    assert len(single) >= 5
    pd.testing.assert_frame_equal(single.reset_index(drop=True),
                                  portfolio.trades[list(single.columns)].reset_index(drop=True), check_dtype=False)


def test_capacity_is_allocated_by_absolute_z() -> None:
    schedules = [_schedule("A1", "B1", _entry_path(-2.5), 1), _schedule("A2", "B2", _entry_path(3.0), 2),
                 _schedule("A3", "B3", _entry_path(-2.7), 3), _schedule("A4", "B4", _entry_path(2.9), 4)]
    result = PortfolioEngine(schedules, PortfolioConfig(engine=OU_ENGINE)).run(DATES[0], DATES[-1])
    assert sorted(result.trades["pair"]) == ["A2~B2", "A3~B3", "A4~B4"]                # |z| 3.0, 2.9, 2.7 win
    first_block = result.blocked.iloc[0]
    assert first_block["pair"] == "A1~B1" and first_block["reason"] == BLOCK_CAPACITY
    assert first_block["date"] == DATES[5] and first_block["z"] == pytest.approx(-2.5)
    assert result.daily["open_pairs"].max() == 3


def test_ticker_limit_of_two_pairs() -> None:
    schedules = [_schedule("X", "B1", _entry_path(-2.6), 1), _schedule("X", "B2", _entry_path(2.8), 2),
                 _schedule("X", "B3", _entry_path(-3.0), 3)]
    result = PortfolioEngine(schedules, PortfolioConfig(engine=OU_ENGINE)).run(DATES[0], DATES[-1])
    assert sorted(result.trades["pair"]) == ["X~B2", "X~B3"]                            # highest |z| first
    assert (result.blocked["reason"] == BLOCK_TICKER).all() and set(result.blocked["pair"]) == {"X~B1"}


def test_one_position_per_pair_and_entry_windows() -> None:
    old = _schedule("P", "Q", [0.0] * 5 + [-2.5] + [-2.0] * 3 + [-0.3] + [0.0] * 3 + [2.6, 1.0, 0.2], 1,
                    entry_start=DATES[0], entry_end=DATES[5], label="2017")
    # same pair re-selected by the next fold (other β), identical prices; its window starts later
    model = _model("P", "Q", beta=0.8)
    new = PairSchedule(model=model, frame=old.frame, entry_start=DATES[6], entry_end=DATES[-1], label="2018")
    result = PortfolioEngine([old, new], UNLIMITED).run(DATES[0], DATES[-1])
    trades = result.trades.sort_values("entry_date")
    assert trades["schedule"].tolist() == ["2017", "2018"]
    first, second = trades.iloc[0], trades.iloc[1]
    assert first["entry_signal_date"] == DATES[5]
    assert second["entry_signal_date"] == DATES[13] and second["entry_date"] > first["exit_date"]
    # the 2017 schedule's signal at bar 13 lies outside its window → only the 2018 schedule trades it
    assert (trades["entry_signal_date"] >= pd.Series([DATES[0], DATES[6]]).values).all()


def test_position_is_managed_after_its_entry_window() -> None:
    schedule = _schedule("M", "N", [0.0] * 3 + [-2.5] + [-2.0] * 6 + [-0.2], 1, entry_start=DATES[0],
                         entry_end=DATES[4])
    result = PortfolioEngine([schedule], UNLIMITED).run(DATES[0], DATES[-1])
    trade = result.trades.iloc[0]
    assert trade["reason"] == "REVERSAL" and trade["exit_date"] > DATES[4]
    late = _schedule("M", "N", [0.0] * 6 + [-2.5, -2.0, -0.2], 2, entry_start=DATES[0], entry_end=DATES[4])
    assert PortfolioEngine([late], UNLIMITED).run(DATES[0], DATES[-1]).trades.empty


def test_slot_freed_by_an_exit_is_reused_on_the_same_close() -> None:
    a = _schedule("A", "B", [0.0] * 3 + [-2.5, -2.0, -0.3] + [0.0] * 5, 1)
    b = _schedule("C", "D", [0.0] * 5 + [2.7, 2.6, 2.5, 0.1] + [0.0] * 3, 2)
    result = PortfolioEngine([a, b], PortfolioConfig(max_concurrent_pairs=1, engine=OU_ENGINE)).run(DATES[0], DATES[-1])
    trades = result.trades.set_index("pair")
    assert trades.at["C~D", "entry_signal_date"] == DATES[5]                          # A's exit signalled the same day
    assert trades.at["C~D", "entry_date"] == trades.at["A~B", "exit_date"]
    assert result.blocked.empty


def test_pnl_tracking_identities() -> None:
    schedules = [_schedule("A1", "B1", [0.0] * 4 + [-2.5, -2.0, -1.2, -0.3] + [0.0] * 4 + [2.8, 3.0, 3.9, 3.0], 1),
                 _schedule("A2", "B2", [0.0] * 6 + [2.6] + [2.0] * 14 + [0.2], 2)]
    capital = 30_000.0
    result = PortfolioEngine(schedules, PortfolioConfig(initial_capital_eur=capital, engine=OU_ENGINE)).run(
        DATES[0], DATES[-1])
    daily, trades = result.daily, result.trades
    assert set(trades["reason"]) >= {"REVERSAL", "HARD_STOP", "TIME_STOP"}
    np.testing.assert_allclose(daily["equity"], capital + daily["realized_pnl"] + daily["unrealized_pnl"])
    np.testing.assert_allclose(daily["cash"], daily["equity"] - daily["net_exposure"])
    assert daily["equity"].iloc[-1] - capital == pytest.approx(trades["net_pnl"].sum())
    assert daily["daily_return"].sum() * capital == pytest.approx(trades["net_pnl"].sum())
    assert (daily.loc[daily["open_pairs"] == 0, "gross_exposure"] == 0).all()
    assert (daily.loc[daily["open_pairs"] > 0, "gross_exposure"] > 0).all()
    assert (daily["drawdown"] <= 0).all()
    assert daily["realized_pnl"].iloc[-1] == pytest.approx(result.total_net_pnl)
    entry_day = trades.iloc[0]["entry_date"]
    assert daily.at[entry_day, "unrealized_pnl"] < 0                                   # entry costs booked at once


def test_capital_base_scales_returns_but_not_sharpe() -> None:
    """Default base 20 000 EUR (run 3). Returns are Δequity / base: the base rescales them, never the Sharpe."""
    assert PortfolioConfig().initial_capital_eur == DEFAULT_CAPITAL_BASE_EUR == 20_000.0
    schedules = [_schedule("A1", "B1", [0.0] * 4 + [-2.5, -2.0, -1.2, -0.3] + [0.0] * 4 + [2.8, 3.0, 3.9, 3.0], 1),
                 _schedule("A2", "B2", [0.0] * 6 + [2.6] + [2.0] * 14 + [0.2], 2)]
    runs = {capital: PortfolioEngine(schedules, PortfolioConfig(initial_capital_eur=capital, engine=OU_ENGINE))
            .run(DATES[0], DATES[-1]) for capital in (20_000.0, 30_000.0)}
    small, large = runs[20_000.0], runs[30_000.0]
    pd.testing.assert_frame_equal(small.trades, large.trades)                          # same trades, same PnL
    np.testing.assert_allclose(small.daily["daily_return"], 1.5 * large.daily["daily_return"])
    assert annualized_sharpe(small.daily["daily_return"]) == pytest.approx(annualized_sharpe(large.daily["daily_return"]))
    assert drawdown_stats(small.daily["equity"]).max_drawdown < drawdown_stats(large.daily["equity"]).max_drawdown


def test_drawdown_and_recovery_statistics() -> None:
    dates = pd.bdate_range("2019-01-01", periods=6)
    stats = drawdown_stats(pd.Series([100.0, 110.0, 99.0, 105.0, 111.0, 108.0], index=dates))
    assert stats.max_drawdown == pytest.approx(99 / 110 - 1)
    assert stats.peak_date == dates[1] and stats.trough_date == dates[2] and stats.recovery_date == dates[4]
    assert stats.recovery_bars == 2 and stats.underwater_bars == 3 and stats.longest_underwater_bars == 2
    open_dd = drawdown_stats(pd.Series([100.0, 90.0, 95.0], index=dates[:3]))
    assert not open_dd.recovered and open_dd.recovery_bars == 1 and open_dd.max_drawdown == pytest.approx(-0.1)
    assert drawdown_stats(pd.Series([1.0, 2.0, 3.0], index=dates[:3])).max_drawdown == 0.0


def test_sharpe_and_config_validation() -> None:
    assert math.isnan(annualized_sharpe(pd.Series([0.001] * 10)))
    returns = pd.Series([0.01, -0.005, 0.002, 0.004])
    assert annualized_sharpe(returns) == pytest.approx(returns.mean() / returns.std() * math.sqrt(252))
    for bad in (dict(max_concurrent_pairs=0), dict(max_pairs_per_ticker=0), dict(initial_capital_eur=0.0)):
        with pytest.raises(ValueError):
            PortfolioConfig(**bad)
