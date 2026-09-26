"""Daily z-score engine (Phase D3): signal states, causal fills, β-neutral sizing and costs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Z_ENTRY as LIVE_Z_ENTRY
from src.features.ou_spread import OUParams
from src.signals.zscore_engine import (
    DAILY_Z_ENTRY, EngineConfig, PairModel, borrow_cost_eur, max_hold_bars, pair_frame_from_snapshot, rolling_window_bars,
    simulate_pair, size_position, zscore_frame,
)
from src.strategies.pair_rules import Direction

BETA, ALPHA, SIGMA = 0.8, 0.1, 0.01
OU_CONFIG = EngineConfig(zscore_mode="ou")


def _ou_model(half_life: float = 5.0) -> PairModel:
    phi = 2.0 ** (-1.0 / half_life)
    ou = OUParams(phi=phi, intercept=0.0, mu=0.0, sigma_eps=SIGMA * math.sqrt(1 - phi ** 2), sigma_eq=SIGMA,
                  half_life=half_life, n_obs=500)
    return PairModel("DEP", "HEDGE", beta=BETA, alpha=ALPHA, half_life_days=half_life, ou=ou)


def _frame(spread_path: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """Leg prices whose log spread ln DEP - β ln HEDGE - α equals ``spread_path`` exactly."""
    rng = np.random.default_rng(seed)
    n = len(spread_path)
    log_hedge = math.log(20.0) + np.cumsum(rng.normal(0.0, 0.01, n))
    close_hedge = np.exp(log_hedge)
    close_dep = np.exp(ALPHA + BETA * log_hedge + np.asarray(spread_path, dtype=float))
    return pd.DataFrame({
        "close_dep": close_dep, "close_hedge": close_hedge,
        "high_dep": close_dep * 1.002, "low_dep": close_dep * 0.998,
        "high_hedge": close_hedge * 1.002, "low_hedge": close_hedge * 0.998,
    }, index=pd.bdate_range("2018-01-01", periods=n))


def _z_frame(z_path: list[float], seed: int = 0) -> pd.DataFrame:
    return _frame(SIGMA * np.asarray(z_path, dtype=float), seed)


def _run(z_path: list[float], config: EngineConfig = OU_CONFIG, **kwargs):  # type: ignore[no-untyped-def]
    frame = _z_frame(z_path)
    return frame, simulate_pair(frame, _ou_model(), config, **kwargs)


# --- signal states -------------------------------------------------------------------
def test_entry_fills_at_next_close_and_reversal_exit() -> None:
    z = [0, 0, 0, 0, 0, -1.0, -2.5, -2.0, -1.5, -1.0, -0.4, 0, 0, 0]
    frame, sim = _run(z)
    assert len(sim.trades) == 1
    trade = sim.trades.iloc[0]
    dates = frame.index
    assert trade["direction"] == Direction.BUY_PAIR.value and trade["reason"] == "REVERSAL"
    assert trade["entry_signal_date"] == dates[6] and trade["entry_date"] == dates[7]      # signal t → fill t+1
    assert trade["exit_signal_date"] == dates[10] and trade["exit_date"] == dates[11]
    assert trade["price_dep_entry"] == pytest.approx(frame["close_dep"].iloc[7])
    assert trade["bars_held"] == 4 and trade["z_entry"] == pytest.approx(-2.5)
    events = sim.signals["event"]
    assert events.iloc[6] == "ENTRY_SIGNAL:BUY_PAIR" and events.iloc[7] == "ENTRY_FILL:BUY_PAIR"
    assert events.iloc[10] == "EXIT_SIGNAL:REVERSAL" and events.iloc[11] == "EXIT_FILL:REVERSAL"
    assert sim.signals["position"].tolist() == [0] * 7 + [1] * 4 + [0] * 3


def test_short_side_and_no_entry_beyond_the_stop() -> None:
    z = [0, 4.0, 0, 2.6, 1.0, 0.4, 0, 0, 0]                                          # |z| ≥ 3.8 never entered
    _, sim = _run(z)
    assert len(sim.trades) == 1
    trade = sim.trades.iloc[0]
    assert trade["direction"] == Direction.SELL_PAIR.value and trade["reason"] == "REVERSAL"
    assert trade["notional_dep"] < 0 < trade["notional_hedge"]                        # short dependent / long hedge
    assert sim.signals["event"].iloc[1] == ""


def test_daily_entry_threshold() -> None:
    """Daily path enters at |z| ≥ 2.1 (inner WF run 5, #9; runs 1/3/4: 2.4, run 2: 2.0); live stays at 2.4."""
    config = EngineConfig()
    assert DAILY_Z_ENTRY == 2.1 and (config.z_entry, config.z_exit, config.z_stop) == (2.1, 0.5, 3.8)
    assert LIVE_Z_ENTRY == 2.4                                                        # live engine untouched
    _, sim = _run([0, 0, 0, -2.5, -1.5, -0.4, 0, 0])                                 # |z| ≥ 2.4 → entered
    assert len(sim.trades) == 1 and sim.trades.iloc[0]["z_entry"] == pytest.approx(-2.5)
    _, sim = _run([0, 0, 0, -2.2, -1.5, -0.4, 0, 0])                                 # band 2.1-2.4 → entered since #9
    assert len(sim.trades) == 1 and sim.trades.iloc[0]["z_entry"] == pytest.approx(-2.2)
    _, sim = _run([0, 0, 0, -2.05, -1.5, -0.4, 0, 0])                                # band 2.0-2.1 → no entry
    assert sim.trades.empty
    _, sim = _run([0, 0, 0, -2.2, -1.5, -0.4, 0, 0], EngineConfig(zscore_mode="ou", z_entry=2.4))
    assert sim.trades.empty                                                           # runs 1/3/4 stay reproducible
    _, sim = _run([0, 0, 0, -2.05, -1.5, -0.4, 0, 0], EngineConfig(zscore_mode="ou", z_entry=2.0))
    assert len(sim.trades) == 1                                                       # run 2 stays reproducible


def test_stop_loss_and_re_arm_after_exit() -> None:
    z = [0, 0, 0, -2.6, -3.0, -3.9, -3.0, -1.5, -2.6, -1.0, -0.2, 0, 0]              # bar 7 inside ±2.1
    frame, sim = _run(z)
    first, second = sim.trades.iloc[0], sim.trades.iloc[1]
    assert first["reason"] == "HARD_STOP"
    assert first["exit_signal_date"] == frame.index[5] and first["exit_date"] == frame.index[6]
    # no re-entry at bar 6 (|z| = 3.0 still extended); re-armed at bar 7, new entry at bar 8
    assert second["entry_signal_date"] == frame.index[8] and second["reason"] == "REVERSAL"
    assert len(sim.trades) == 2


def test_time_stop_after_two_half_lives() -> None:
    config = OU_CONFIG
    assert max_hold_bars(5.0, config) == 10
    z = [0, 0, 0, -2.5] + [-2.0] * 20
    frame, sim = _run(z, config)
    trade = sim.trades.iloc[0]
    assert trade["reason"] == "TIME_STOP"
    assert trade["exit_signal_date"] == frame.index[14]                               # 10 bars after the fill at 4
    assert trade["bars_held"] == 11                                                   # filled one bar later


def test_end_of_data_liquidation_and_no_late_entries() -> None:
    _, sim = _run([0, 0, -2.5, -2.0, -1.8])
    assert sim.trades["reason"].tolist() == ["END_OF_DATA"]
    _, sim = _run([0, 0, 0, -2.5, -2.0])                                             # signal on the 2nd-last bar
    assert sim.trades.empty
    _, sim = _run([0, 0, -2.5, -2.0, -1.8], EngineConfig(zscore_mode="ou", close_open_at_end=False))
    assert sim.trades.empty


def test_frozen_exit_frame_closes_the_mean_drift_trap() -> None:
    """Spread keeps rising after a SELL entry: the rolling mean chases it, the entry frame does not."""
    noise = np.tile([0.01, -0.01], 75)                                               # 150 bars, mean 0, std ≈ 0.01
    path = np.concatenate([noise, 0.03 + 0.002 * np.arange(6), np.full(40, 0.04)])
    frame = _frame(path)
    model = PairModel("DEP", "HEDGE", beta=BETA, alpha=ALPHA, half_life_days=10.0)
    assert rolling_window_bars(10.0, EngineConfig()) == 100
    frozen = simulate_pair(frame, model, EngineConfig(exit_frame="frozen"))
    rolling = simulate_pair(frame, model, EngineConfig(exit_frame="rolling"))
    assert frozen.trades.iloc[0]["direction"] == Direction.SELL_PAIR.value
    assert frozen.trades.iloc[0]["reason"] == "HARD_STOP" and frozen.trades.iloc[0]["gross_pnl"] < 0
    assert rolling.trades.iloc[0]["reason"] != "HARD_STOP"                            # drift hides the adverse move


# --- sizing and costs -----------------------------------------------------------------
def test_beta_neutral_sizing() -> None:
    long_pair = size_position(Direction.BUY_PAIR, 0.8, 30.0, 12.0, 10_000.0)
    assert long_pair.notional_dep == pytest.approx(10_000 / 1.8)
    assert long_pair.notional_hedge == pytest.approx(-0.8 * 10_000 / 1.8)
    assert long_pair.notional_dep * 0.8 + long_pair.notional_hedge == pytest.approx(0.0, abs=1e-9)   # β-neutral
    assert long_pair.gross_exposure == pytest.approx(10_000.0)
    assert long_pair.short_notional == pytest.approx(0.8 * 10_000 / 1.8)
    short_pair = size_position(Direction.SELL_PAIR, 0.8, 30.0, 12.0, 10_000.0)
    assert short_pair.notional_dep < 0 < short_pair.notional_hedge
    assert short_pair.short_notional == pytest.approx(10_000 / 1.8)
    whole = size_position(Direction.BUY_PAIR, 0.8, 33.3, 7.7, 10_000.0, whole_shares=True)
    assert float(whole.shares_dep).is_integer() and float(whole.shares_hedge).is_integer()
    assert whole.gross_exposure <= 10_000.0
    with pytest.raises(ValueError):
        size_position(Direction.BUY_PAIR, -0.5, 30.0, 12.0, 10_000.0)
    with pytest.raises(ValueError):
        size_position(Direction.BUY_PAIR, 0.8, 0.0, 12.0, 10_000.0)


def test_trade_costs_are_booked_exactly() -> None:
    z = [0, 0, 0, 0, 0, -1.0, -2.5, -2.0, -1.5, -1.0, -0.4, 0, 0, 0]
    frame = _z_frame(z)
    spreads = pd.DataFrame({"spread_dep": 0.002, "spread_hedge": 0.003}, index=frame.index)   # 20 / 30 bps
    sim = simulate_pair(frame, _ou_model(), OU_CONFIG, spreads=spreads)
    t = sim.trades.iloc[0]
    growth_dep = t["price_dep_exit"] / t["price_dep_entry"]
    growth_hedge = t["price_hedge_exit"] / t["price_hedge_entry"]
    gross = t["notional_dep"] * (growth_dep - 1) + t["notional_hedge"] * (growth_hedge - 1)
    spread_cost = (abs(t["notional_dep"]) * 0.001 + abs(t["notional_hedge"]) * 0.0015
                   + abs(t["notional_dep"] * growth_dep) * 0.001 + abs(t["notional_hedge"] * growth_hedge) * 0.0015)
    borrow = abs(t["notional_hedge"]) * 0.005 * t["calendar_days"] / 365
    assert t["gross_pnl"] == pytest.approx(gross)
    assert t["spread_cost"] == pytest.approx(spread_cost)
    assert t["commission"] == pytest.approx(4 * 2.50)                                 # 2 legs × entry/exit
    assert t["borrow_cost"] == pytest.approx(borrow) and t["calendar_days"] == 6
    assert t["net_pnl"] == pytest.approx(gross - spread_cost - 10.0 - borrow)
    assert t["net_return"] == pytest.approx(t["net_pnl"] / 10_000.0)
    # the spread moved from -2.5σ to -0.4σ: roughly N_dep·Δs of profit before costs
    assert t["gross_pnl"] == pytest.approx(10_000 / 1.8 * SIGMA * 2.1, rel=0.1)
    assert borrow_cost_eur(10_000.0, 365, 50.0) == pytest.approx(50.0)


def test_default_costs_use_causal_corwin_schultz_estimates() -> None:
    _, sim = _run([0, 0, 0, 0, 0, -1.0, -2.5, -2.0, -1.5, -1.0, -0.4, 0, 0, 0])
    t = sim.trades.iloc[0]
    assert t["spread_cost"] > 0 and t["net_pnl"] < t["gross_pnl"]


# --- configuration and plumbing -----------------------------------------------------------
def test_dynamic_window_and_config_validation() -> None:
    config = EngineConfig()
    assert config.window_half_lives > 5 and config.exit_frame == "frozen"
    assert rolling_window_bars(10.0, config) == 100 and rolling_window_bars(1.5, config) == config.min_window
    for bad in (dict(window_half_lives=5.0), dict(z_exit=3.0), dict(z_stop=2.0), dict(gross_exposure_eur=0.0)):
        with pytest.raises(ValueError):
            EngineConfig(**bad)
    model = PairModel("DEP", "HEDGE", beta=BETA, alpha=ALPHA, half_life_days=3.0)
    spread = pd.Series(np.random.default_rng(1).normal(0, 0.01, 60), index=pd.bdate_range("2018-01-01", periods=60))
    zf = zscore_frame(spread, model, config)
    window = rolling_window_bars(3.0, config)
    assert zf["z"].iloc[: window - 1].isna().all() and np.isfinite(zf["z"].iloc[window - 1])
    with pytest.raises(ValueError):
        zscore_frame(spread, model, EngineConfig(zscore_mode="ou"))                  # no OU parameters


def test_pair_model_from_scanner_row() -> None:
    row = {"pair": "RED.MC/ENG.MC", "dependent": "ENG.MC", "hedge_leg": "RED.MC", "beta": 0.93, "alpha": 0.4,
           "half_life_days": 17.5}
    model = PairModel.from_scan_row(row)
    assert model.pair_id == "ENG.MC~RED.MC" and model.beta == pytest.approx(0.93)
    with pytest.raises(ValueError):
        PairModel("A", "B", beta=-1.0, alpha=0.0, half_life_days=10.0)
    with pytest.raises(ValueError):
        PairModel("A", "B", beta=1.0, alpha=0.0, half_life_days=float("nan"))


def test_pair_frame_uses_synchronous_live_days(tmp_path: Path) -> None:
    from src.data.daily_fetcher import build_snapshot, load_snapshot, save_snapshot

    idx = pd.bdate_range("2019-01-01", periods=30)
    def history(price: float, volume: float = 1e6) -> pd.DataFrame:
        return pd.DataFrame({"open": price, "high": price * 1.01, "low": price * 0.99, "close": price,
                             "adj_close": np.nan, "volume": volume, "dividends": 0.0, "splits": 0.0},
                            index=pd.DatetimeIndex(idx, name="date"))
    hedge = history(12.0)
    hedge.iloc[5, hedge.columns.get_loc("volume")] = 0.0                              # no print → not synchronous
    save_snapshot(build_snapshot({"DEP": history(30.0), "HEDGE": hedge}), tmp_path / "snap", {})
    snapshot = load_snapshot(tmp_path / "snap")
    frame = pair_frame_from_snapshot(snapshot, _ou_model(), start=idx[2])
    assert idx[5] not in frame.index and frame.index[0] == idx[2] and len(frame) == 27
    assert set(frame.columns) >= {"close_dep", "close_hedge", "high_dep", "low_hedge"}
