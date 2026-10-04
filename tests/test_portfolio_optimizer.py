"""CVXPY portfolio optimizer (src/execution/optimizer.py, DOCUMENTATION.md §4w).

Proves on random and analytic cases that the optimal book is exactly dollar-neutral (Σw = 0 up to floating-point
rounding, ≤ 1e-12), beta-neutral when the market betas are passed, inside the leverage cap and the single-name bounds,
equal to the closed-form mean-variance solution where the inequality constraints are slack, and fail-closed on solver
problems. End to end, the router's pair-cost hurdle (v3: 10 bps slippage per leg + purchase taxes, 15 bps margin)
turns a signal whose best net spread misses the margin into a flat book - with or without the cost term - while a
signal above it (or one upscaled by FLEET_PIVOT_EU) reaches the optimizer. Offline: alphas are synthetic or come from
the frozen router priors; no price is touched.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
import pytest

from src.execution import equity_router as er
from src.execution import optimizer as opt
from src.signals import trajectory_engine as te

FROZEN_OPTIMIZER_SHA256 = "621f8d0ff5a66e2f0d007c2fca434aaa6c4cb3a7dbe0008ca71fba907e9cd685"
EXACT = 1e-12                                       # "exactly" neutral: floating-point rounding only
FEAS = opt.OPTIMIZER_SPEC.feasibility_tol
SPEC = opt.OPTIMIZER_SPEC


# =====================================================================================================================
# Helpers
# =====================================================================================================================
def names(n: int) -> list[str]:
    return [f"T{i:02d}" for i in range(n)]


def random_psd(rng: np.random.Generator, n: int, scale: float = 1.2e-3) -> np.ndarray:
    """Random dense covariance (factor + idiosyncratic), horizon-variance scale."""
    loadings = rng.normal(size=(n, 3))
    cov = loadings @ loadings.T / 3.0 + np.diag(rng.uniform(0.2, 1.0, n))
    return np.asarray(cov * scale / float(np.mean(np.diag(cov))), dtype=np.float64)


def assert_exactly_neutral_and_feasible(result: opt.OptimizationResult, *,
                                        betas: Mapping[str, float] | None = None,
                                        sides: Mapping[str, tuple[bool, bool]] | None = None) -> None:
    w = result.weights
    assert abs(math.fsum(w.values())) <= EXACT, f"Σw = {math.fsum(w.values())!r}"
    assert abs(result.net_exposure) <= EXACT
    assert math.fsum(abs(x) for x in w.values()) <= SPEC.max_leverage + FEAS
    assert all(abs(x) <= SPEC.max_abs_weight + FEAS for x in w.values())
    if betas is not None:
        assert abs(math.fsum(w[t] * betas[t] for t in w)) <= EXACT
    if sides is not None:
        for ticker, (can_long, can_short) in sides.items():
            if not can_long:
                assert w[ticker] <= 0.0
            if not can_short:
                assert w[ticker] >= 0.0


@pytest.fixture(scope="module")
def optimizer() -> opt.PortfolioOptimizer:
    return opt.PortfolioOptimizer()


# =====================================================================================================================
# Freeze
# =====================================================================================================================
def test_specification_is_frozen_and_pinned() -> None:
    assert SPEC.sha256() == opt.FROZEN_OPTIMIZER_SPEC_SHA256 == FROZEN_OPTIMIZER_SHA256
    assert opt.verify_spec() == []
    assert (SPEC.version, SPEC.max_leverage, SPEC.max_abs_weight) == ("statarb-optimizer-v1-2026-10-04", 1.0, 0.20)
    assert SPEC.include_costs and SPEC.reference_round_trip_bps == 35.0
    assert opt.verify_spec(opt.OptimizerSpec(risk_aversion=4.0))                 # any change breaks the freeze


def test_spec_rejects_inconsistent_constants() -> None:
    with pytest.raises(opt.OptimizerInputError):
        opt.OptimizerSpec(max_abs_weight=1.5)
    with pytest.raises(opt.OptimizerInputError):
        opt.OptimizerSpec(neutrality_tol=1e-5)
    with pytest.raises(opt.OptimizerInputError):
        opt.OptimizerSpec(solver_order=())


def test_placeholder_covariance_is_a_scaled_identity() -> None:
    assert np.array_equal(opt.identity_covariance(4), np.eye(4))
    expected = 0.02 ** 2 * 3.0
    assert SPEC.horizon_variance == pytest.approx(expected)
    assert np.allclose(opt.placeholder_covariance(5), expected * np.eye(5), atol=0.0, rtol=1e-15)
    with pytest.raises(opt.OptimizerInputError):
        opt.identity_covariance(0)


# =====================================================================================================================
# Neutrality - the mathematical guarantee
# =====================================================================================================================
def test_book_is_exactly_dollar_neutral_on_random_inputs(optimizer: opt.PortfolioOptimizer) -> None:
    """60 random problems (alpha scale 1e-4 … 5e-2, dense PSD covariance, random side restrictions, costs on / off):
    every solution sums to zero up to rounding and respects leverage and bounds."""
    rng = np.random.default_rng(20261004)
    traded = 0
    for case in range(60):
        n = int(rng.integers(4, 16))
        tickers = names(n)
        alpha = dict(zip(tickers, rng.normal(size=n) * 10 ** rng.uniform(-4, -1.3), strict=True))
        sides = {t: (bool(rng.random() > 0.1), bool(rng.random() > 0.2)) for t in tickers}
        result = optimizer.optimize(alpha, random_psd(rng, n), allowed_sides=sides,
                                    include_costs=bool(case % 2))
        assert result.status in (opt.STATUS_OPTIMAL, opt.STATUS_NO_TRADE), result.message
        assert_exactly_neutral_and_feasible(result, sides=sides)
        traded += result.status == opt.STATUS_OPTIMAL
    assert traded >= 30                                       # the property is exercised on real books, not on zeros


def test_book_is_exactly_beta_neutral_with_market_betas(optimizer: opt.PortfolioOptimizer) -> None:
    router = er.FundamentalEquityRouter()
    betas = router.market_betas()
    rng = np.random.default_rng(7)
    for _ in range(20):
        alpha = {t: float(rng.normal(scale=0.01)) for t in router.tickers}
        result = optimizer.optimize(alpha, opt.placeholder_covariance(len(alpha)), factor_loadings={"mkt": betas},
                                    allowed_sides=router.allowed_sides(), include_costs=False)
        assert result.status == opt.STATUS_OPTIMAL
        assert_exactly_neutral_and_feasible(result, betas=betas, sides=router.allowed_sides())
        assert abs(result.factor_exposures["mkt"]) <= EXACT


def test_dollar_neutral_alone_is_not_beta_neutral(optimizer: opt.PortfolioOptimizer) -> None:
    """Σw = 0 removes the money exposure only - with heterogeneous betas the book keeps a market exposure."""
    router = er.FundamentalEquityRouter()
    betas = router.market_betas()
    alpha = {t: (0.01 if betas[t] < 0.8 else -0.01) for t in router.tickers}        # long low-beta, short high-beta
    result = optimizer.optimize(alpha, opt.placeholder_covariance(len(alpha)), include_costs=False)
    assert abs(result.net_exposure) <= EXACT
    assert math.fsum(result.weights[t] * betas[t] for t in betas) < -0.05


# =====================================================================================================================
# Analytic solutions
# =====================================================================================================================
@pytest.mark.parametrize("variance", [1.0, SPEC.horizon_variance])
def test_matches_closed_form_with_diagonal_covariance(optimizer: opt.PortfolioOptimizer, variance: float) -> None:
    """max αᵀw − λ s‖w‖² s.t. 1ᵀw = 0  ⇒  w* = (α − ᾱ) / (2λs)  (inequalities slack). With the literal identity
    (s = 1) the same alpha gives weights ~800× smaller - why the placeholder scales the identity."""
    alpha_values = np.array([0.4, -0.1, 0.25, -0.3, 0.05, -0.3]) * 1e-3 * (1.0 if variance < 1 else 100.0)
    tickers = names(len(alpha_values))
    expected = (alpha_values - alpha_values.mean()) / (2 * SPEC.risk_aversion * variance)
    assert np.max(np.abs(expected)) < SPEC.max_abs_weight and np.sum(np.abs(expected)) < SPEC.max_leverage
    result = optimizer.optimize(dict(zip(tickers, alpha_values, strict=True)), variance * np.eye(len(tickers)),
                                include_costs=False)
    got = np.array([result.weights[t] for t in tickers])
    assert np.allclose(got, expected, atol=1e-7, rtol=1e-5)
    assert_exactly_neutral_and_feasible(result)


def test_matches_closed_form_with_dense_covariance(optimizer: opt.PortfolioOptimizer) -> None:
    """KKT of the equality-constrained QP: w* = Σ⁻¹(α − ν1)/(2λ), ν = 1ᵀΣ⁻¹α / 1ᵀΣ⁻¹1."""
    rng = np.random.default_rng(3)
    n = 8
    sigma = random_psd(rng, n)
    alpha_values = rng.normal(size=n) * 2e-4
    inv = np.linalg.inv(sigma)
    ones = np.ones(n)
    nu = ones @ inv @ alpha_values / (ones @ inv @ ones)
    expected = inv @ (alpha_values - nu * ones) / (2 * SPEC.risk_aversion)
    assert np.max(np.abs(expected)) < SPEC.max_abs_weight and np.sum(np.abs(expected)) < SPEC.max_leverage
    tickers = names(n)
    result = optimizer.optimize(dict(zip(tickers, alpha_values, strict=True)), sigma, include_costs=False)
    assert np.allclose([result.weights[t] for t in tickers], expected, atol=1e-7, rtol=1e-5)


def test_leverage_cap_and_single_name_bounds_bind_for_large_alphas(optimizer: opt.PortfolioOptimizer) -> None:
    tickers = names(10)
    alpha = {t: (1.0 if i < 5 else -1.0) * (1 + i / 10) for i, t in enumerate(tickers)}
    result = optimizer.optimize(alpha, opt.placeholder_covariance(10), include_costs=False)
    assert result.gross_exposure == pytest.approx(SPEC.max_leverage, abs=FEAS)
    assert max(abs(w) for w in result.weights.values()) == pytest.approx(SPEC.max_abs_weight, abs=FEAS)
    assert_exactly_neutral_and_feasible(result)
    assert all((result.weights[t] > 0) == (alpha[t] > 0) for t in tickers if abs(result.weights[t]) > 1e-6)


def test_a_common_alpha_is_not_traded(optimizer: opt.PortfolioOptimizer) -> None:
    """A dollar-neutral book cannot earn an alpha shared by every name - the optimum is flat."""
    result = optimizer.optimize(dict.fromkeys(names(6), 0.02), opt.placeholder_covariance(6), include_costs=False)
    assert result.status == opt.STATUS_NO_TRADE
    assert all(w == 0.0 for w in result.weights.values())
    assert result.expected_alpha == 0.0 and math.isnan(result.alpha_per_gross)


# =====================================================================================================================
# Costs (execution reality)
# =====================================================================================================================
def test_cost_term_suppresses_spreads_below_two_round_trips(optimizer: opt.PortfolioOptimizer) -> None:
    """Long A / short B earns α_A − α_B per unit and pays κ_A + κ_B: 50 bps < 2 × 35 bps → no trade."""
    alpha = {"A": 0.0025, "B": -0.0025, "C": 0.0, "D": 0.0}
    cov = opt.placeholder_covariance(4)
    flat = optimizer.optimize(alpha, cov)
    assert flat.status == opt.STATUS_NO_TRADE and flat.expected_cost == 0.0
    gross = optimizer.optimize(alpha, cov, include_costs=False)
    assert gross.status == opt.STATUS_OPTIMAL and not gross.costs_included
    assert gross.expected_cost == pytest.approx(35e-4 * gross.gross_exposure)    # reported although not optimised
    assert gross.net_alpha < gross.expected_alpha


def test_cost_term_trades_when_the_spread_clears_costs(optimizer: opt.PortfolioOptimizer) -> None:
    alpha = {"A": 0.02, "B": -0.02, "C": 0.0, "D": 0.0}
    result = optimizer.optimize(alpha, opt.placeholder_covariance(4),
                                round_trip_cost_bps={"A": 35.0, "B": 35.0, "C": 35.0, "D": 35.0})
    assert result.status == opt.STATUS_OPTIMAL and result.costs_included
    assert result.weights["A"] > 0 > result.weights["B"] and result.net_alpha > 0
    assert_exactly_neutral_and_feasible(result)


def test_costs_are_charged_on_the_traded_increment_only(optimizer: opt.PortfolioOptimizer) -> None:
    """Holding a feasible book, a small alpha change does not pay a new round trip - the book stays put."""
    current = {"A": 0.1, "B": -0.1, "C": 0.0, "D": 0.0}
    alpha = {"A": 0.0004, "B": -0.0004, "C": 0.0, "D": 0.0}
    result = optimizer.optimize(alpha, opt.placeholder_covariance(4), current_weights=current)
    assert result.weights["A"] == pytest.approx(0.1, abs=1e-6) and result.weights["B"] == pytest.approx(-0.1, abs=1e-6)
    assert result.expected_cost == pytest.approx(0.0, abs=1e-8)


# =====================================================================================================================
# Restrictions, redundancy
# =====================================================================================================================
def test_forbidden_sides_are_pinned_exactly(optimizer: opt.PortfolioOptimizer) -> None:
    alpha = {"A": 0.03, "B": -0.03, "C": 0.01, "D": -0.02}
    sides = {"A": (False, False), "B": (True, False), "C": (True, True), "D": (True, True)}
    result = optimizer.optimize(alpha, opt.placeholder_covariance(4), allowed_sides=sides, include_costs=False)
    assert result.weights["A"] == 0.0                                    # not investable: exactly zero
    assert result.weights["B"] >= 0.0                                    # long only
    assert_exactly_neutral_and_feasible(result, sides=sides)


def test_redundant_factor_is_dropped_not_fatal(optimizer: opt.PortfolioOptimizer,
                                               caplog: pytest.LogCaptureFixture) -> None:
    alpha = {"A": 0.01, "B": -0.01, "C": 0.004}
    with caplog.at_level(logging.WARNING, logger=opt.__name__):
        result = optimizer.optimize(alpha, opt.placeholder_covariance(3),
                                    factor_loadings={"flat": dict.fromkeys(alpha, 2.0)}, include_costs=False)
    assert result.status == opt.STATUS_OPTIMAL and "flat" in result.message
    assert any("linear abhängig" in r.message for r in caplog.records)
    assert_exactly_neutral_and_feasible(result)


# =====================================================================================================================
# Fail-closed
# =====================================================================================================================
@pytest.mark.parametrize(("alpha", "cov", "kwargs"), [
    ({"A": 0.01}, np.eye(1), {}),                                                     # one name: no long-short book
    ({"A": math.nan, "B": 0.0}, np.eye(2), {}),                                       # NaN alpha
    ({"A": 0.01, "B": 0.0}, np.eye(3), {}),                                           # shape
    ({"A": 0.01, "B": 0.0}, np.array([[1.0, 0.5], [0.4, 1.0]]), {}),                  # asymmetric
    ({"A": 0.01, "B": 0.0}, np.array([[1.0, 2.0], [2.0, 1.0]]), {}),                  # not PSD
    ({"A": 0.01, "B": 0.0}, np.array([[1.0, math.inf], [math.inf, 1.0]]), {}),        # inf
    ({"A": 0.01, "B": 0.0}, np.eye(2), {"factor_loadings": {"m": {"A": 1.0}}}),       # loading missing
    ({"A": 0.01, "B": 0.0}, np.eye(2), {"factor_loadings": {"net": {"A": 1.0, "B": 1.0}}}),   # reserved name
    ({"A": 0.01, "B": 0.0}, np.eye(2), {"round_trip_cost_bps": {"A": -1.0, "B": 0.0}}),       # negative cost
    ({"A": 0.01, "B": 0.0}, np.eye(2), {"allowed_sides": {"A": (True, True)}}),               # side missing
    ({"A": 0.01, "B": 0.0}, np.eye(2), {"current_weights": {"Z": 0.1}}),                      # unknown position
])
def test_malformed_input_raises(optimizer: opt.PortfolioOptimizer, alpha: dict[str, float], cov: np.ndarray,
                                kwargs: dict[str, object]) -> None:
    with pytest.raises(opt.OptimizerInputError):
        optimizer.optimize(alpha, cov, **kwargs)  # type: ignore[arg-type]


def test_solver_error_fails_closed_to_zero_weights(monkeypatch: pytest.MonkeyPatch,
                                                    caplog: pytest.LogCaptureFixture) -> None:
    def broken_solve(self: object, *args: object, **kwargs: object) -> None:
        raise opt.cp.error.SolverError("synthetic failure")

    monkeypatch.setattr(opt.cp.Problem, "solve", broken_solve)
    with caplog.at_level(logging.ERROR, logger=opt.__name__):
        result = opt.PortfolioOptimizer().optimize({"A": 0.05, "B": -0.05}, np.eye(2) * 1e-3, include_costs=False)
    assert result.status == opt.STATUS_SOLVER_FAILED and result.weights == {"A": 0.0, "B": 0.0}
    assert "synthetic failure" in result.message and any("fail-closed" in r.message for r in caplog.records)


def test_non_optimal_status_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(opt.cp.Problem, "solve", lambda self, *a, **k: None)          # status stays None
    result = opt.PortfolioOptimizer().optimize({"A": 0.05, "B": -0.05}, np.eye(2) * 1e-3)
    assert result.status == opt.STATUS_SOLVER_FAILED and all(w == 0.0 for w in result.weights.values())


def test_missing_solver_fails_closed() -> None:
    spec = opt.OptimizerSpec(solver_order=("NO_SUCH_SOLVER",))
    engine = opt.PortfolioOptimizer(spec)
    assert engine.solvers == ()
    result = engine.optimize({"A": 0.05, "B": -0.05}, np.eye(2) * 1e-3)
    assert result.status == opt.STATUS_SOLVER_FAILED and result.solver is None


# =====================================================================================================================
# Router → optimizer
# =====================================================================================================================
NOW = pd.Timestamp("2026-10-05T10:00:00Z")


def _book(signal_action: str, confidence: float, *, include_costs: bool,
          router: er.FundamentalEquityRouter | None = None,
          macro: te.MacroSignal | None = None) -> tuple[dict[str, float], opt.OptimizationResult]:
    """Router (default: frozen v3 costs) → optimizer with the router's per-name round-trip costs."""
    router = er.FundamentalEquityRouter() if router is None else router
    alpha = router.generate_alpha_vector(er.hypothetical_signal(signal_action, confidence, timestamp=NOW), now=NOW,
                                         macro=macro)
    result = opt.PortfolioOptimizer().optimize(
        alpha, opt.placeholder_covariance(len(alpha)), factor_loadings={"market_beta": router.market_betas()},
        allowed_sides=router.allowed_sides(), round_trip_cost_bps=router.round_trip_cost_bps(NOW),
        include_costs=include_costs)
    return alpha, result


def test_router_sell_signal_shorts_gas_producers_and_stays_neutral() -> None:
    alpha, result = _book("SELL", 0.8, include_costs=False)
    w = result.weights
    assert result.status == opt.STATUS_OPTIMAL
    assert w["EQNR.OL"] == pytest.approx(-SPEC.max_abs_weight, abs=FEAS)            # most negative alpha → max short
    assert w["ORSTED.CO"] > 0 and w["UN01.DE"] == 0.0                                 # least negative → long; not investable
    assert result.expected_alpha > 0
    assert_exactly_neutral_and_feasible(result, betas=er.FundamentalEquityRouter().market_betas())
    assert np.corrcoef([alpha[t] for t in w if t != "UN01.DE"], [w[t] for t in w if t != "UN01.DE"])[0, 1] > 0.8


def test_v3_costs_let_the_cost_aware_book_trade() -> None:
    """With 10 bps per leg the cost-aware book trades SELL 0.8 / BUY 0.8 for a few bps of NAV net; the gross-of-cost
    book (no cost term) still loses after its own round trips."""
    for action in ("SELL", "BUY"):
        _, cost_aware = _book(action, 0.8, include_costs=True)
        assert cost_aware.status == opt.STATUS_OPTIMAL and 0 < cost_aware.net_alpha * 1e4 < 10, action
        assert cost_aware.gross_exposure < SPEC.max_leverage
        assert_exactly_neutral_and_feasible(cost_aware, betas=er.FundamentalEquityRouter().market_betas())
        _, gross = _book(action, 0.8, include_costs=False)
        assert gross.status == opt.STATUS_OPTIMAL and gross.net_alpha < 0 < gross.expected_alpha


def test_measured_spreads_keep_every_plain_book_flat() -> None:
    """At the project's measured 35 bps per leg no plain signal up to confidence 1.0 clears the hurdle - only a
    FLEET_PIVOT_EU-upscaled SELL 0.8 does."""
    measured = er.FundamentalEquityRouter(slippage_bps_per_leg=35.0)
    for action in ("SELL", "BUY"):
        for confidence in (0.5, 0.8, 1.0):
            alpha, result = _book(action, confidence, include_costs=False, router=measured)
            assert set(alpha.values()) == {0.0} and result.status == opt.STATUS_NO_TRADE, (action, confidence)
    _, upscaled = _book("SELL", 0.8, include_costs=True, router=measured, macro=te.hypothetical_fleet_pivot(NOW))
    assert upscaled.status == opt.STATUS_OPTIMAL and upscaled.net_alpha > 0


# =====================================================================================================================
# Pair-cost hurdle → flat book
# =====================================================================================================================
@pytest.mark.parametrize("include_costs", [False, True])
def test_signal_below_the_margin_gives_a_flat_book(include_costs: bool) -> None:
    """SELL 0.5: Ørsted / Equinor 33.1 bps − 20 bps = 13.1 bps < 15 bps → zero vector → optimizer no_trade."""
    router = er.FundamentalEquityRouter()
    decision = router.explain(er.hypothetical_signal("SELL", 0.5, timestamp=NOW), now=NOW)
    assert decision.hurdle_blocked and decision.net_edge_bps == pytest.approx(13.125)
    alpha, result = _book("SELL", 0.5, include_costs=include_costs)
    assert set(alpha.values()) == {0.0}
    assert result.status == opt.STATUS_NO_TRADE and set(result.weights.values()) == {0.0}
    assert result.gross_exposure == 0.0 and result.expected_alpha == 0.0 and result.expected_cost == 0.0


def test_fleet_pivot_lifts_the_same_signal_into_the_optimizer() -> None:
    macro = te.hypothetical_fleet_pivot(NOW - pd.Timedelta(hours=2))
    alpha, result = _book("SELL", 0.5, include_costs=True, macro=macro)
    assert any(v != 0.0 for v in alpha.values())
    assert result.status == opt.STATUS_OPTIMAL and result.net_alpha > 0
    assert result.weights["EQNR.OL"] < 0 < result.weights["ORSTED.CO"]
    assert_exactly_neutral_and_feasible(result, betas=er.FundamentalEquityRouter().market_betas())
