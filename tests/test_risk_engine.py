"""Unit tests for the shared rule set, DSR, microstructure and the research simulator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.half_life import estimate_ou_half_life
from src.features.pair_signals import frozen_zscore, ratio_zscore_components
from src.features.microstructure import corwin_schultz_spread_series, smooth_spread_series
from src.research.dsr_calculator import (
    TrialLogError, calculate_dsr, expected_max_sharpe, legacy_dsr_zscore, load_trial_log, register_trial,
)
from src.research.performance import daily_mtm_returns
from src.strategies.pair_rules import (
    Direction, ExitReason, ExitRuleParams, entry_direction, evaluate_exit, rank_entry_candidates,
)

PARAMS = ExitRuleParams(z_exit=0.5, hard_stop_z=3.8, max_holding_hours=433, decay_hours=96, decay_gamma=0.9)


# --- pair rules -----------------------------------------------------------
def test_exit_rules_are_direction_aware() -> None:
    assert evaluate_exit(Direction.BUY_PAIR, -0.4, -2.5, 1, PARAMS) is ExitReason.REVERSAL
    # overshoot through zero is a reversal, never a "hard stop"
    assert evaluate_exit(Direction.BUY_PAIR, 3.9, -2.5, 1, PARAMS) is ExitReason.REVERSAL
    assert evaluate_exit(Direction.BUY_PAIR, -3.9, -2.5, 1, PARAMS) is ExitReason.HARD_STOP
    assert evaluate_exit(Direction.SELL_PAIR, 3.9, 2.5, 1, PARAMS) is ExitReason.HARD_STOP
    assert evaluate_exit(Direction.SELL_PAIR, -3.9, 2.5, 1, PARAMS) is ExitReason.REVERSAL


def test_decay_stop_boundary() -> None:
    # threshold = 0.9 * 2.5 = 2.25
    assert evaluate_exit("BUY_PAIR", -2.30, -2.5, 95.9, PARAMS) is None
    assert evaluate_exit("BUY_PAIR", -2.30, -2.5, 96.0, PARAMS) is ExitReason.DECAY_STOP
    assert evaluate_exit("BUY_PAIR", -2.20, -2.5, 120.0, PARAMS) is None
    assert evaluate_exit("SELL_PAIR", 2.25, 2.5, 200.0, PARAMS) is ExitReason.DECAY_STOP
    assert evaluate_exit("SELL_PAIR", 2.0, 2.5, 433.0, PARAMS) is ExitReason.TIME_STOP


def test_exit_params_require_both_decay_fields() -> None:
    with pytest.raises(ValueError):
        ExitRuleParams(z_exit=0.5, hard_stop_z=3.8, max_holding_hours=48, decay_hours=72)
    assert not ExitRuleParams(0.5, 3.8, 48).decay_enabled


def test_entry_direction_and_ranking() -> None:
    assert entry_direction(-2.5, 2.4) is Direction.BUY_PAIR
    assert entry_direction(2.4, 2.4) is Direction.SELL_PAIR
    assert entry_direction(1.0, 2.4) is None
    assert entry_direction(4.0, 2.4, max_entry_abs_z=3.8) is None
    ranked = rank_entry_candidates([("a", 2.5), ("b", -3.1), ("c", 2.5), ("d", 2.9)])
    assert [p for p, _ in ranked] == ["b", "d", "a", "c"]  # |Z| desc, stable on ties


# --- half-life & microstructure ---------------------------------------------
def test_ou_half_life_recovers_ar1() -> None:
    rng = np.random.default_rng(0)
    phi, n = 0.98, 20_000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    expected = -math.log(2) / (phi - 1)  # ≈ 34.3 bars
    assert estimate_ou_half_life(pd.Series(x)) == pytest.approx(expected, rel=0.15)
    assert math.isnan(estimate_ou_half_life(pd.Series(np.arange(100.0))))
    assert math.isnan(estimate_ou_half_life(pd.Series(np.ones(100))))


def test_corwin_schultz_stale_bar_artifact_and_live_mask() -> None:
    idx = pd.date_range("2026-01-05 08:00", periods=4, freq="h", tz="UTC")
    high = pd.Series([100.2, 100.3, 100.3, 100.3], index=idx)   # bars 3-4 are forward-filled
    low = pd.Series([99.9, 99.8, 99.8, 99.8], index=idx)
    live = pd.Series([True, True, False, False], index=idx)
    naive = corwin_schultz_spread_series(high, low)
    bar_range = math.log(100.3 / 99.8)
    # on a stale bar CS collapses to (approximately) the full high-low range
    assert naive.iloc[2] == pytest.approx(2 * (math.exp(bar_range) - 1) / (1 + math.exp(bar_range)), rel=1e-9)
    masked = corwin_schultz_spread_series(high, low, live_mask=live)
    assert masked.iloc[2] == masked.iloc[1] == masked.iloc[3]
    assert masked.iloc[2] < naive.iloc[2]


def test_smoothing_filters_transient_spike_but_not_persistent_widening() -> None:
    idx = pd.date_range("2026-01-05", periods=24, freq="h", tz="UTC")
    spike = pd.Series(0.0005, index=idx)
    spike.iloc[-1] = 0.0030
    assert spike.iloc[-1] > 0.0008
    assert smooth_spread_series(spike, 12).iloc[-1] < 0.0008
    persistent = pd.Series(0.0030, index=idx)
    assert smooth_spread_series(persistent, 12).iloc[-1] > 0.0008


# --- DSR & registry ---------------------------------------------------------
def test_dsr_reconciles_legacy_value_and_is_dimensionally_consistent() -> None:
    legacy = legacy_dsr_zscore(-0.70, 2, 355, -9.57, 132.82)
    assert legacy == pytest.approx(-13.7, abs=0.15)
    expected_sr, z_value, prob = calculate_dsr(-0.70, 2, 355, skewness=-9.57, kurtosis=132.82)
    assert -2.0 < z_value < -1.4
    assert 0.0 < prob < 0.1
    assert expected_sr > 0
    # N = 1: no deflation, z = SR / σ(SR)
    _, z_single, _ = calculate_dsr(1.0, 1, 253)
    sr = 1.0 / math.sqrt(252)
    assert z_single == pytest.approx(sr / math.sqrt((1 + 0.5 * sr ** 2) / 252), rel=1e-6)


def test_expected_max_sharpe_increases_with_trials() -> None:
    values = [expected_max_sharpe(n, 1 / 250) for n in (1, 2, 5, 20, 100)]
    assert values[0] == 0.0
    assert all(b > a for a, b in zip(values, values[1:]))


def test_register_trial_is_append_only_and_fail_closed(tmp_path: Path) -> None:
    log_path = tmp_path / "dsr_trial_log.json"
    history = [{"timestamp": "2026-09-22T23:12:23+00:00", "description": "legacy"}]
    log_path.write_text(json.dumps(history))
    assert register_trial("new trial", metrics={"sharpe_per_period": np.float64(0.01)}, log_path=log_path) == 2
    log = load_trial_log(log_path)
    assert log[0] == history[0]
    assert log[1]["metrics"]["sharpe_per_period"] == pytest.approx(0.01)

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json")
    with pytest.raises(TrialLogError):
        register_trial("must not overwrite", log_path=corrupt)
    assert corrupt.read_text() == "{not json"


# --- simulator --------------------------------------------------------------
def _single_pair_inputs(z_values: list[float], ratio_values: list[float] | None = None):
    idx = pd.date_range("2026-01-05", periods=len(z_values), freq="h", tz="UTC")
    pair = "A/B"
    z = pd.DataFrame({pair: z_values}, index=idx)
    ratio = pd.DataFrame({pair: ratio_values or [1.0] * len(z_values)}, index=idx)
    spread = pd.DataFrame({pair: [0.0005] * len(z_values)}, index=idx)
    meta = {pair: {"stock_a": "A", "stock_b": "B"}}
    return idx, z, ratio, spread, meta, [pair]


def _simulate(idx, z, ratio, spread, meta, pairs, **overrides):
    from src.research.compare_subsystems import simulate_trades

    kwargs = dict(z_entry=2.4, z_exit=0.5, hard_stop_loss_z=3.8, max_holding_period_hours=100,
                  max_concurrent_pairs=3, max_allowed_spread_bps=0.0008, fundamental_veto_z=1.5,
                  capital_per_leg=2500.0, commission_per_trade=2.5)
    kwargs.update(overrides)
    return simulate_trades(idx, z, ratio, spread, meta, pairs, pd.DataFrame(), pd.DataFrame(), False, **kwargs)


def test_simulator_decay_stop_fires_before_time_stop() -> None:
    inputs = _single_pair_inputs([2.5] + [2.4] * 150)
    trades, _ = _simulate(*inputs)
    assert trades["reason"].tolist()[0] == "TIME_STOP"
    trades, _ = _simulate(*inputs, t_decay=72, z_decay_factor=0.9)
    assert trades["reason"].iloc[0] == "DECAY_STOP"
    assert trades["holding_hours"].iloc[0] == pytest.approx(72.0)


def test_simulator_end_of_data_and_tradability() -> None:
    inputs = _single_pair_inputs([2.5] + [2.0] * 20)
    trades, stats = _simulate(*inputs, max_holding_period_hours=1000)
    assert trades.empty and stats["open_at_end"] == 1
    trades, stats = _simulate(*inputs, max_holding_period_hours=1000, close_open_at_end=True)
    assert trades["reason"].tolist() == ["END_OF_DATA"]

    idx, z, ratio, spread, meta, pairs = _single_pair_inputs([2.5, 2.5, 0.0, 0.0])
    tradable = pd.DataFrame({"A/B": [False, True, False, True]}, index=idx)
    trades, _ = _simulate(idx, z, ratio, spread, meta, pairs, tradable_matrix=tradable)
    assert trades["entry_time"].iloc[0] == idx[1]
    assert trades["exit_time"].iloc[0] == idx[3]


def test_simulator_smoothed_guard_and_hard_stop_block() -> None:
    idx, z, ratio, spread, meta, pairs = _single_pair_inputs([0.0] * 30 + [2.5, 0.0])
    spread.iloc[30, 0] = 0.0030  # one-bar spike at the entry signal
    trades, stats = _simulate(idx, z, ratio, spread, meta, pairs)
    assert trades.empty and stats["spread_vetoed"] == 1
    trades, stats = _simulate(idx, z, ratio, spread, meta, pairs, spread_smooth_hours=12)
    assert len(trades) == 1 and stats["spread_vetoed"] == 0

    idx, z, ratio, spread, meta, pairs = _single_pair_inputs([4.0, 0.0])
    trades, stats = _simulate(idx, z, ratio, spread, meta, pairs, block_entries_beyond_hard_stop=True)
    assert trades.empty and stats["hard_stop_risk_by_pair"]["A/B"] == 1


def test_mtm_returns_sum_to_net_pnl() -> None:
    n = 120
    idx = pd.date_range("2026-01-05 08:00", periods=n, freq="h", tz="UTC")
    z_values = [2.5] + list(np.linspace(2.3, 0.0, n - 1))
    ratio_values = list(1.0 - 0.0002 * np.arange(n))
    _, z, ratio, spread, meta, pairs = _single_pair_inputs(z_values, ratio_values)
    z.index = ratio.index = spread.index = idx
    trades, _ = _simulate(idx, z, ratio, spread, meta, pairs, max_holding_period_hours=1000)
    assert len(trades) == 1
    returns = daily_mtm_returns(trades, ratio, idx[0], idx[-1], capital_per_leg=2500.0,
                                commission_per_trade=2.5, capital_base=10_000.0)
    assert returns.sum() * 10_000.0 == pytest.approx(trades["pnl"].sum(), abs=0.01)
    assert (returns != 0).sum() > 1  # PnL is spread over several days, not booked at exit only


# --- frozen exit frame (trial #4) --------------------------------------------------
def test_frozen_zscore_equals_rolling_zscore_at_entry() -> None:
    rng = np.random.default_rng(3)
    idx = pd.date_range("2026-01-05", periods=400, freq="h", tz="UTC")
    a = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.002, 400))) * 20, index=idx)
    b = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.002, 400))) * 10, index=idx)
    ratio, z, mean, std = ratio_zscore_components(a, b)
    for t in (100, 250, 399):
        assert frozen_zscore(ratio.iloc[t], mean.iloc[t], std.iloc[t]) == pytest.approx(z.iloc[t], rel=1e-12)


def test_mean_drift_trap_is_closed_by_the_frozen_frame() -> None:
    """Ratio keeps drifting against a SELL position while the rolling mean catches up.

    Rolling frame: z decays 3.0 · 0.9^t → fake REVERSAL at a loss.
    Frozen frame : Z_frozen = (R_t - μ_entry)/σ_entry grows → HARD_STOP at 3.8.
    """
    from src.research.compare_subsystems import simulate_trades

    n, pair = 120, "A/B"
    idx = pd.date_range("2026-01-05", periods=n, freq="h", tz="UTC")
    t = np.arange(n)
    ratio = 1.03 + 0.0001 * t                     # keeps rising: a SELL_PAIR loses
    mean = ratio - 0.03 * 0.9 ** t                # rolling mean chases the price
    std = np.full(n, 0.01)
    z = (ratio - mean) / (std + 1e-8)             # = 3.0 · 0.9^t

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({pair: values}, index=idx)

    common = dict(z_entry=2.4, z_exit=0.5, hard_stop_loss_z=3.8, max_holding_period_hours=1000,
                  max_concurrent_pairs=3, max_allowed_spread_bps=0.0008, fundamental_veto_z=1.5,
                  capital_per_leg=2500.0, commission_per_trade=2.5,
                  ratio_mean_matrix=frame(mean), ratio_std_matrix=frame(std))
    inputs = (idx, frame(z), frame(ratio), frame(np.full(n, 0.0005)), {pair: {"stock_a": "A", "stock_b": "B"}},
              [pair], pd.DataFrame(), pd.DataFrame(), False)

    rolling, _ = simulate_trades(*inputs, exit_z_reference="rolling", **common)
    first = rolling.iloc[0]
    assert first["reason"] == "REVERSAL" and first["gross_pnl"] < 0      # fake convergence
    assert abs(first["exit_z"]) <= 0.5 and first["exit_z_frozen"] > 3.0

    frozen, _ = simulate_trades(*inputs, exit_z_reference="frozen", **common)
    first = frozen.iloc[0]
    assert first["reason"] == "HARD_STOP"
    assert first["exit_z_frozen"] >= 3.8
    expected_bar = next(i for i in range(n) if frozen_zscore(ratio[i], mean[0], std[0]) >= 3.8)
    assert first["holding_hours"] == pytest.approx(float(expected_bar))

    with pytest.raises(ValueError):
        simulate_trades(*inputs, exit_z_reference="frozen",
                        **{k: v for k, v in common.items() if k not in ("ratio_mean_matrix", "ratio_std_matrix")})


def test_decay_grid_is_expressed_in_half_life_multiples() -> None:
    from src.research.walk_forward_decay_stop import build_grid, purged_split

    grid = build_grid(half_life_wall_hours=270.6, holding_cap_hours=677.0)
    decay_hours = sorted({c.decay_hours for c in grid if c.decay_hours is not None})
    assert decay_hours == [135.0, 271.0, 406.0, 541.0]
    assert all(h < 677.0 for h in decay_hours)
    short_cap = build_grid(half_life_wall_hours=270.6, holding_cap_hours=195.0)
    assert {c.decay_multiple for c in short_cap} == {None, 0.5}   # T_decay ≥ cap can never fire

    index = pd.date_range("2026-01-05", periods=1000, freq="h", tz="UTC")
    split = purged_split(index, 0.6, embargo_hours=100)
    assert len(split.train_index) == 600
    assert split.test_index[0] - index[600] >= pd.Timedelta(hours=100)
    assert split.embargo_index[-1] < split.test_index[0]
