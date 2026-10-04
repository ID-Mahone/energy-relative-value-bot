"""Module 5.5 - CVXPY portfolio optimizer: alpha vector → dollar-neutral (and market-beta-neutral) target weights.

Risk layer of the quantamental stat-arb book (DOCUMENTATION.md §4w). **Research / paper only.** The optimizer turns the
alpha vector of :class:`~src.execution.equity_router.FundamentalEquityRouter` into target weights (fractions of NAV) by
solving the convex quadratic program

    maximise    αᵀw − λ·wᵀΣw − κᵀ|w − w₀|
    subject to  Σᵢ wᵢ = 0                       dollar neutrality (market neutral in money terms)
                Fᵀw = 0                         optional factor neutrality, e.g. market betas → beta neutrality
                Σᵢ |wᵢ| ≤ L                     gross leverage cap (L = 1.0)
                −0.20 ≤ wᵢ ≤ 0.20               single-name bound (no concentration); 0 on a side a name may not take

* ``α`` - decimal expected returns over the signal horizon; ``λ`` - risk aversion; ``Σ`` - covariance of horizon
  returns. Until historical returns are wired in, ``Σ`` is a **placeholder diagonal matrix**: the identity scaled by the
  horizon variance of a 2 % daily-vol stock over 3 trading days (σ²·h·I). The pure identity would assume 100 % vol per
  horizon and over-weight the risk term ≈ 800-fold against alphas measured in decimal returns. It also ignores the
  strong sector correlation - the dollar-neutral constraint removes only an *equal* common exposure.
* ``κ`` - round-trip cost per unit of traded weight (reference 35 bps + purchase tax, from the router). The traded
  increment has to be entered *and* exited within the signal horizon, so a full round trip is charged. With
  ``include_costs = False`` the objective is the plain "expected return − risk penalty" of the mission text.
* Dollar neutrality ≠ beta neutrality: Σwᵢ = 0 removes the money exposure only. Pass the market betas as
  ``factor_loadings`` to make the book beta-neutral as well (the dashboard does).

Exactness and fail-closed behaviour
-----------------------------------
Interior-point solvers satisfy equality constraints only up to their tolerance (≈ 1e-9). After the solve, weights
below ``dust_weight`` are set to zero and the remaining (active) weights are projected orthogonally onto the null space
of the equality constraints, w ← w − A⁺(Aw), so that Σwᵢ and Fᵀw vanish up to floating-point rounding (≤ 1e-12, typically
1e-17). Any solver error, a status other than ``optimal`` from every solver of ``solver_order``, or a solution that
fails the post-solve verification gives **zero weights** (status ``solver_failed``) and an error log - never a partial
book. Malformed input (NaN alpha, non-symmetric or non-PSD covariance, shape mismatch, unknown ticker) raises
:class:`OptimizerInputError`. ``w = 0`` is always feasible, so the problem itself is never infeasible.

The specification (``OptimizerSpec``) is frozen with a SHA-256 pinned in ``FROZEN_OPTIMIZER_SPEC_SHA256`` and in
``tests/test_portfolio_optimizer.py``.

Usage::

    python3 -m src.execution.optimizer --scenario SELL 0.8              # router + optimizer on a what-if TTF signal
    python3 -m src.execution.optimizer --scenario SELL 0.8 --gross      # same without the cost term
    python3 -m src.execution.optimizer --verify-spec                    # exit 5 if the freeze is broken
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final, Literal

import cvxpy as _cvxpy
import numpy as np
import pandas as pd
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# cvxpy ships ``py.typed`` but re-exports its atoms (quad_form, norm1, psd_wrap, …) through star imports and leaves
# ``Problem.solve`` / ``installed_solvers`` unannotated, so ``mypy --strict`` cannot see them; the modelling layer is
# therefore used through an explicitly ``Any``-typed alias. Every value that leaves it is converted to a typed array.
cp: Any = _cvxpy

FloatArray = NDArray[np.float64]
OptimizationStatus = Literal["optimal", "no_trade", "solver_failed"]
STATUS_OPTIMAL: Final[OptimizationStatus] = "optimal"
STATUS_NO_TRADE: Final[OptimizationStatus] = "no_trade"
STATUS_SOLVER_FAILED: Final[OptimizationStatus] = "solver_failed"
NET_FACTOR: Final[str] = "net"
EXIT_OK: Final[int] = 0
EXIT_SPEC: Final[int] = 5


class OptimizerInputError(ValueError):
    """Malformed optimizer input (NaN alpha, covariance shape / symmetry / PSD, unknown ticker, negative cost)."""


class OptimizerSpecError(RuntimeError):
    """The optimizer specification changed without a new version."""


# ---------------------------------------------------------------------------------------------------------------------
# Frozen specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class OptimizerSpec:
    """Every constant of the risk layer - objective weights, constraints, placeholder covariance, numerics."""

    version: str = "statarb-optimizer-v1-2026-10-04"
    mode: str = "research_paper_only"
    risk_aversion: float = 5.0
    max_leverage: float = 1.0
    max_abs_weight: float = 0.20
    placeholder_daily_vol: float = 0.02
    horizon_trading_days: float = 3.0
    include_costs: bool = True
    reference_round_trip_bps: float = 35.0
    solver_order: tuple[str, ...] = ("CLARABEL", "OSQP")
    solver_check_tol: float = 1e-6
    feasibility_tol: float = 1e-7
    neutrality_tol: float = 1e-12
    dust_weight: float = 1e-7
    psd_tol: float = 1e-10

    def __post_init__(self) -> None:
        if not (self.risk_aversion > 0 and self.max_leverage > 0 and 0 < self.max_abs_weight <= self.max_leverage):
            raise OptimizerInputError("λ > 0, L > 0 und 0 < max_abs_weight ≤ L verlangt.")
        if not (self.placeholder_daily_vol > 0 and self.horizon_trading_days > 0):
            raise OptimizerInputError("Platzhalter-Kovarianz: Vol und Horizont > 0 verlangt.")
        if self.reference_round_trip_bps < 0:
            raise OptimizerInputError("Referenzkosten ≥ 0 verlangt.")
        if not self.solver_order:
            raise OptimizerInputError("solver_order leer.")
        if not 0 < self.neutrality_tol <= self.feasibility_tol <= self.solver_check_tol:
            raise OptimizerInputError("Toleranzen: 0 < neutrality ≤ feasibility ≤ solver_check verlangt.")
        if not 0 <= self.dust_weight < self.max_abs_weight:
            raise OptimizerInputError("dust_weight ∈ [0, max_abs_weight) verlangt.")

    @property
    def horizon_variance(self) -> float:
        """Variance of one stock's horizon return under the placeholder (σ_daily² · horizon days)."""
        return self.placeholder_daily_vol ** 2 * self.horizon_trading_days

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


OPTIMIZER_SPEC: Final[OptimizerSpec] = OptimizerSpec()
FROZEN_OPTIMIZER_SPEC_SHA256: Final[str] = "621f8d0ff5a66e2f0d007c2fca434aaa6c4cb3a7dbe0008ca71fba907e9cd685"


def verify_spec(spec: OptimizerSpec = OPTIMIZER_SPEC) -> list[str]:
    """Problems with the freeze (empty list = intact)."""
    if spec.sha256() != FROZEN_OPTIMIZER_SPEC_SHA256:
        return [f"Optimizer-Spezifikation {spec.sha256()[:12]}… ≠ eingefroren {FROZEN_OPTIMIZER_SPEC_SHA256[:12]}… - "
                "neue Version nötig."]
    return []


def identity_covariance(n: int) -> FloatArray:
    """The n × n identity (unit variance, zero correlation)."""
    if n < 1:
        raise OptimizerInputError("n ≥ 1 verlangt.")
    return np.eye(n, dtype=np.float64)


def placeholder_covariance(n: int, spec: OptimizerSpec = OPTIMIZER_SPEC) -> FloatArray:
    """Dummy diagonal covariance of horizon returns: ``σ²·h · I`` (scaled identity) until real data are wired in."""
    return spec.horizon_variance * identity_covariance(n)


# ---------------------------------------------------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Target weights (fractions of NAV, alpha-vector order) and the book's diagnostics.

    ``expected_alpha`` = Σ wᵢαᵢ (decimal return on NAV over the horizon, before costs); ``expected_cost`` = Σ κᵢ|wᵢ − w₀ᵢ|
    (round trips of the traded increment - reported even when ``costs_included`` is False, i.e. when the cost term was
    left out of the objective); ``risk_variance`` = wᵀΣw; ``factor_exposures`` = Fᵀw per factor plus ``net`` = Σ wᵢ.
    """

    weights: dict[str, float]
    status: OptimizationStatus
    solver: str | None
    expected_alpha: float
    expected_cost: float
    risk_variance: float
    gross_exposure: float
    factor_exposures: dict[str, float]
    costs_included: bool
    message: str

    @property
    def net_exposure(self) -> float:
        return self.factor_exposures[NET_FACTOR]

    @property
    def net_alpha(self) -> float:
        """Expected alpha after the round-trip costs of the traded increment."""
        return self.expected_alpha - self.expected_cost

    @property
    def alpha_per_gross(self) -> float:
        """Σ wᵢαᵢ / Σ|wᵢ| - the gross-weighted average alpha of the book (NaN for an empty book)."""
        return self.expected_alpha / self.gross_exposure if self.gross_exposure > 0 else math.nan


# ---------------------------------------------------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------------------------------------------------
def _vector(values: Mapping[str, float], tickers: Sequence[str], what: str, *, default: float | None = None,
            minimum: float | None = None) -> FloatArray:
    """Mapping → array in ``tickers`` order (finite, optionally ≥ ``minimum``; ``default`` for missing tickers)."""
    unknown = set(values) - set(tickers)
    if unknown:
        raise OptimizerInputError(f"{what}: Ticker außerhalb des Alpha-Vektors: {sorted(unknown)}.")
    out = np.empty(len(tickers), dtype=np.float64)
    for i, ticker in enumerate(tickers):
        raw = values.get(ticker, default)
        if raw is None:
            raise OptimizerInputError(f"{what}: Wert für {ticker} fehlt.")
        if isinstance(raw, bool) or not isinstance(raw, (int, float, np.floating, np.integer)):
            raise OptimizerInputError(f"{what}[{ticker}] = {raw!r} ist keine Zahl.")
        value = float(raw)
        if not math.isfinite(value) or (minimum is not None and value < minimum):
            raise OptimizerInputError(f"{what}[{ticker}] = {value!r} ungültig (endlich"
                                      f"{f', ≥ {minimum}' if minimum is not None else ''}).")
        out[i] = value
    return out


def _covariance(cov_matrix: object, n: int, psd_tol: float) -> FloatArray:
    """Validated, symmetrised covariance.

    Raises:
        OptimizerInputError: not n × n, not finite, not symmetric or not positive semi-definite.
    """
    try:
        cov = np.asarray(cov_matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise OptimizerInputError(f"Kovarianz nicht numerisch ({exc}).") from None
    if cov.shape != (n, n):
        raise OptimizerInputError(f"Kovarianz {cov.shape} ≠ ({n}, {n}).")
    if not np.all(np.isfinite(cov)):
        raise OptimizerInputError("Kovarianz enthält NaN / inf.")
    scale = max(1.0, float(np.max(np.abs(cov))))
    if float(np.max(np.abs(cov - cov.T))) > 1e-10 * scale:
        raise OptimizerInputError("Kovarianz nicht symmetrisch.")
    sym: FloatArray = 0.5 * (cov + cov.T)
    min_eig = float(np.min(np.linalg.eigvalsh(sym)))
    if min_eig < -psd_tol * scale:
        raise OptimizerInputError(f"Kovarianz nicht positiv semidefinit (λ_min = {min_eig:.3e}).")
    return sym


def _independent_rows(matrix: FloatArray, names: Sequence[str]) -> tuple[FloatArray, list[str]]:
    """Drop equality rows that are linear combinations of earlier rows (a redundant constraint can stall a solver)."""
    kept: list[int] = []
    for i in range(matrix.shape[0]):
        candidate = matrix[[*kept, i]]
        if np.linalg.matrix_rank(candidate) == len(kept) + 1:
            kept.append(i)
        else:
            logger.warning("Faktor %r ist linear abhängig von Netto / früheren Faktoren - Nebenbedingung entfällt "
                           "(bereits impliziert).", names[i])
    return matrix[kept], [names[i] for i in kept]


# ---------------------------------------------------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------------------------------------------------
class PortfolioOptimizer:
    """CVXPY mean-variance optimizer with neutrality, leverage and single-name constraints (see module docstring).

    Args:
        spec: frozen optimizer specification (default ``OPTIMIZER_SPEC``).
    """

    def __init__(self, spec: OptimizerSpec = OPTIMIZER_SPEC) -> None:
        self.spec = spec
        installed = set(cp.installed_solvers())
        self._solvers: tuple[str, ...] = tuple(s for s in spec.solver_order if s in installed)
        if not self._solvers:
            logger.error("❌ Kein Solver aus %s installiert (vorhanden: %s) - jede Optimierung endet fail-closed.",
                         spec.solver_order, sorted(installed))

    @property
    def solvers(self) -> tuple[str, ...]:
        """Installed solvers in preference order."""
        return self._solvers

    def calculate_optimal_weights(self, alpha_vector: Mapping[str, float], cov_matrix: FloatArray, *,
                                  factor_loadings: Mapping[str, Mapping[str, float]] | None = None,
                                  allowed_sides: Mapping[str, tuple[bool, bool]] | None = None,
                                  round_trip_cost_bps: Mapping[str, float] | None = None,
                                  current_weights: Mapping[str, float] | None = None,
                                  include_costs: bool | None = None) -> dict[str, float]:
        """Ticker → optimal target weight (fraction of NAV); all zero if no trade clears the costs or the solve fails.

        See :meth:`optimize` for the arguments; this is its ``weights``.
        """
        return self.optimize(alpha_vector, cov_matrix, factor_loadings=factor_loadings, allowed_sides=allowed_sides,
                             round_trip_cost_bps=round_trip_cost_bps, current_weights=current_weights,
                             include_costs=include_costs).weights

    def optimize(self, alpha_vector: Mapping[str, float], cov_matrix: FloatArray, *,
                 factor_loadings: Mapping[str, Mapping[str, float]] | None = None,
                 allowed_sides: Mapping[str, tuple[bool, bool]] | None = None,
                 round_trip_cost_bps: Mapping[str, float] | None = None,
                 current_weights: Mapping[str, float] | None = None,
                 include_costs: bool | None = None) -> OptimizationResult:
        """Solve the program of the module docstring.

        Args:
            alpha_vector: ticker → expected horizon return (decimal); its order is the order of ``cov_matrix``.
            cov_matrix: n × n covariance of horizon returns (symmetric PSD), e.g. :func:`placeholder_covariance`.
            factor_loadings: factor name → ticker → loading; every factor exposure Fᵀw is constrained to zero.
            allowed_sides: ticker → (may be long, may be short); a forbidden side pins that bound to 0. Default: both.
            round_trip_cost_bps: ticker → round-trip cost in bps; default ``spec.reference_round_trip_bps`` for all.
            current_weights: current book w₀ (default flat); costs are charged on |w − w₀|.
            include_costs: override ``spec.include_costs`` (False = plain expected return − risk penalty).

        Raises:
            OptimizerInputError: malformed input (see module docstring).
        """
        tickers = list(alpha_vector)
        n = len(tickers)
        if n < 2:
            raise OptimizerInputError("Mindestens zwei Titel verlangt (ein Long-Short-Buch braucht zwei Seiten).")
        alpha = _vector(alpha_vector, tickers, "alpha_vector")
        sigma = _covariance(cov_matrix, n, self.spec.psd_tol)
        costs_on = self.spec.include_costs if include_costs is None else include_costs
        kappa = (_vector(round_trip_cost_bps, tickers, "round_trip_cost_bps", minimum=0.0) / 1e4
                 if round_trip_cost_bps is not None
                 else np.full(n, self.spec.reference_round_trip_bps / 1e4, dtype=np.float64))
        kappa_objective = kappa if costs_on else np.zeros(n, dtype=np.float64)   # the book's cost is reported anyway
        w0 = (_vector(current_weights, tickers, "current_weights", default=0.0) if current_weights is not None
              else np.zeros(n, dtype=np.float64))
        lower, upper = self._bounds(tickers, allowed_sides)

        names = [NET_FACTOR]
        rows: list[FloatArray] = [np.ones(n, dtype=np.float64)]
        for factor, loadings in (factor_loadings or {}).items():
            if factor == NET_FACTOR:
                raise OptimizerInputError(f"Faktorname {NET_FACTOR!r} ist reserviert.")
            names.append(factor)
            rows.append(_vector(loadings, tickers, f"factor_loadings[{factor}]"))
        all_rows = np.vstack(rows)
        equality, kept_names = _independent_rows(all_rows, names)

        def failed(message: str) -> OptimizationResult:
            logger.error("❌ Optimierung fail-closed (Gewichte = 0): %s", message)
            return self._result(tickers, np.zeros(n, dtype=np.float64), alpha, sigma, kappa, w0, all_rows, names,
                                STATUS_SOLVER_FAILED, None, costs_on, message)

        if not self._solvers:
            return failed(f"kein Solver aus {self.spec.solver_order} installiert")

        w = cp.Variable(n)
        objective = cp.Maximize(alpha @ w - self.spec.risk_aversion * cp.quad_form(w, cp.psd_wrap(sigma))
                                - kappa_objective @ cp.abs(w - w0))
        constraints = [equality @ w == 0, cp.norm1(w) <= self.spec.max_leverage, w >= lower, w <= upper]
        problem = cp.Problem(objective, constraints)

        problems: list[str] = []
        for solver in self._solvers:
            try:
                problem.solve(solver=solver)
            except cp.error.SolverError as exc:
                problems.append(f"{solver}: SolverError {exc}")
                continue
            if problem.status != cp.OPTIMAL or w.value is None:
                problems.append(f"{solver}: Status {problem.status}")
                continue
            raw = np.asarray(w.value, dtype=np.float64)
            check = self._violations(raw, equality, lower, upper, self.spec.solver_check_tol)
            if check:
                problems.append(f"{solver}: {check}")
                continue
            weights = self._polish(raw, equality)
            final = self._violations(weights, equality, lower, upper, self.spec.feasibility_tol,
                                     neutrality_tol=self.spec.neutrality_tol)
            if final:
                return failed(f"{solver}: Nachprüfung nach Projektion - {final}")
            status = STATUS_OPTIMAL if np.any(weights != 0.0) else STATUS_NO_TRADE
            message = ("Optimum gefunden" if status == STATUS_OPTIMAL
                       else "Kein Trade: kein Alpha-Spread übersteigt Risiko"
                            + (" und Round-Trip-Kosten" if costs_on else ""))
            if kept_names != names:
                message += f" (redundante Faktoren entfallen: {sorted(set(names) - set(kept_names))})"
            return self._result(tickers, weights, alpha, sigma, kappa, w0, all_rows, names, status, solver,
                                costs_on, message)
        return failed("; ".join(problems))

    # -- helpers -------------------------------------------------------------------------------------------------------
    def _bounds(self, tickers: Sequence[str],
                allowed_sides: Mapping[str, tuple[bool, bool]] | None) -> tuple[FloatArray, FloatArray]:
        cap = self.spec.max_abs_weight
        lower = np.full(len(tickers), -cap, dtype=np.float64)
        upper = np.full(len(tickers), cap, dtype=np.float64)
        if allowed_sides is None:
            return lower, upper
        unknown = set(allowed_sides) - set(tickers)
        missing = set(tickers) - set(allowed_sides)
        if unknown or missing:
            raise OptimizerInputError(f"allowed_sides: unbekannt {sorted(unknown)}, fehlend {sorted(missing)}.")
        for i, ticker in enumerate(tickers):
            can_long, can_short = allowed_sides[ticker]
            if not can_long:
                upper[i] = 0.0
            if not can_short:
                lower[i] = 0.0
        return lower, upper

    def _violations(self, weights: FloatArray, equality: FloatArray, lower: FloatArray, upper: FloatArray, tol: float,
                    *, neutrality_tol: float | None = None) -> str:
        """Empty string if ``weights`` satisfies every constraint within the tolerances, else the first violation."""
        if not np.all(np.isfinite(weights)):
            return "nicht endliche Gewichte"
        residual = float(np.max(np.abs(equality @ weights)))
        if residual > (tol if neutrality_tol is None else neutrality_tol):
            return f"Neutralität verletzt (|Aw| = {residual:.3e})"
        gross = math.fsum(abs(float(x)) for x in weights)
        if gross > self.spec.max_leverage + tol:
            return f"Leverage {gross:.9f} > {self.spec.max_leverage}"
        if np.any(weights < lower - tol) or np.any(weights > upper + tol):
            return "Einzeltitel-Grenze verletzt"
        return ""

    def _polish(self, raw: FloatArray, equality: FloatArray) -> FloatArray:
        """Zero the dust, project the active weights onto {Aw = 0} (exact neutrality), keep gross ≤ L."""
        weights = np.where(np.abs(raw) < self.spec.dust_weight, 0.0, raw).astype(np.float64)
        active = np.flatnonzero(weights)
        if active.size:
            sub = equality[:, active]
            weights[active] = weights[active] - np.linalg.pinv(sub) @ (sub @ weights[active])
        gross = math.fsum(abs(float(x)) for x in weights)
        if gross > self.spec.max_leverage:
            weights = weights * (self.spec.max_leverage / gross)       # a scale keeps every equality at zero
        return weights

    def _result(self, tickers: Sequence[str], weights: FloatArray, alpha: FloatArray, sigma: FloatArray,
                kappa: FloatArray, w0: FloatArray, rows: FloatArray, names: Sequence[str],
                status: OptimizationStatus, solver: str | None, costs_on: bool, message: str) -> OptimizationResult:
        exposures = {name: math.fsum(float(r) * float(x) for r, x in zip(row, weights, strict=True))
                     for name, row in zip(names, rows, strict=True)}
        return OptimizationResult(
            weights={t: float(x) for t, x in zip(tickers, weights, strict=True)}, status=status, solver=solver,
            expected_alpha=math.fsum(float(a) * float(x) for a, x in zip(alpha, weights, strict=True)),
            expected_cost=math.fsum(float(k) * abs(float(x) - float(x0))
                                    for k, x, x0 in zip(kappa, weights, w0, strict=True)),
            risk_variance=float(weights @ sigma @ weights),
            gross_exposure=math.fsum(abs(float(x)) for x in weights), factor_exposures=exposures,
            costs_included=costs_on, message=message)


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    from src.execution.equity_router import FundamentalEquityRouter, hypothetical_signal
    from src.execution.equity_router import verify_spec as verify_router_spec

    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scenario", nargs=2, metavar=("ACTION", "CONFIDENCE"), help="What-if-TTF-Signal optimieren")
    group.add_argument("--verify-spec", action="store_true", help="Exit 5, wenn ein Freeze gebrochen ist")
    parser.add_argument("--gross", action="store_true", help="ohne Kostenterm (nur Alpha − Risiko)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.verify_spec:
        problems = verify_spec() + verify_router_spec()
        for problem in problems:
            print(f"❌ {problem}")
        if not problems:
            print(f"✅ {OPTIMIZER_SPEC.version} intakt ({OPTIMIZER_SPEC.sha256()[:12]}…)")
        return EXIT_SPEC if problems else EXIT_OK
    router = FundamentalEquityRouter()
    signal = hypothetical_signal(str(args.scenario[0]).upper(), float(args.scenario[1]))
    decision = router.explain(signal)
    print(("⛔ " if not decision.actionable else "") + decision.reason)
    alpha = decision.alpha_vector()                         # zero vector when the spread hurdle blocks the signal
    result = PortfolioOptimizer().optimize(
        alpha, placeholder_covariance(len(alpha)), factor_loadings={"market_beta": router.market_betas()},
        allowed_sides=router.allowed_sides(), round_trip_cost_bps=router.round_trip_cost_bps(pd.Timestamp.now(tz="UTC").normalize()),
        include_costs=not args.gross)
    print(f"{result.status} ({result.solver}): {result.message}")
    for ticker, weight in sorted(result.weights.items(), key=lambda kv: kv[1]):
        print(f"  {ticker:<10} α {alpha[ticker] * 1e4:+8.2f} bps   w {weight * 100:+7.2f} %")
    print(f"net {result.net_exposure:+.2e} · β {result.factor_exposures.get('market_beta', math.nan):+.2e} · "
          f"gross {result.gross_exposure:.4f} · α {result.expected_alpha * 1e4:+.2f} bps · "
          f"Kosten {result.expected_cost * 1e4:.2f} bps · netto {result.net_alpha * 1e4:+.2f} bps")
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
