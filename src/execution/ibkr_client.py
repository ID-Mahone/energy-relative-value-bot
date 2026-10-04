"""Module 5.5 - IBKR execution skeleton: optimizer target weights → order stubs, **logged, never transmitted**.

Execution layer of the quantamental stat-arb book (DOCUMENTATION.md §4w). The Interactive Brokers account is pending;
this module fixes the translation *weights → shares → orders* so it can be reviewed and tested before any connection
exists. Nothing here opens a socket: there is no ``connect`` and no ``placeOrder`` call (a test parses the module and
forbids both), ``LIVE_ORDER_ROUTING_ENABLED`` is a hard-wired ``False``, and :meth:`IBKRExecutionEngine.submit` refuses
``dry_run=False``. Every stub carries ``transmit=False``; :meth:`IBKRExecutionEngine.to_ib_objects` builds the
``ib_insync`` ``Stock`` / ``MarketOrder`` / ``LimitOrder`` objects for review only (``ib_async``, the maintained fork
of the archived ``ib_insync``, is used when ``ib_insync`` is not installed - same API).

Translation (``ExecutionSpec``)
-------------------------------
* target shares = trunc(wᵢ · NAV / (priceᵢ · FXᵢ→EUR)) toward zero (a leg never exceeds its weight, so the gross cap
  holds after rounding); order = target − current position. Integer shares break exact dollar neutrality - the
  residual net notional is reported (``ExecutionPlan.residual_net_eur``), bounded by one share per name.
* prices in the *major* currency unit per share (Yahoo quotes London in pence: :func:`to_major_unit`), FX as EUR per
  unit of the listing currency. To confirm before going live: IBKR contract ids, ``priceMagnifier`` / tick sizes per
  listing (``reqContractDetails``), short availability and borrow fees (``reqMktData`` tick 236).
* order type: marketable limit by default (BUY at reference × (1 + 10 bps), SELL at reference × (1 − 10 bps), time in
  force DAY); market orders on request. Orders below 500 EUR notional are skipped, except a full close.

Fail-closed gates (whole plan refused, no partial book): kill switch tripped; a ticker without a registered contract;
a non-finite weight; target book not dollar-neutral (|Σw| > 1e-6) or gross > 1.0; a leg (target or current position)
without a positive price or FX rate - one missing leg would leave the other side naked.

Usage::

    python3 -m src.execution.ibkr_client --show-config      # connection settings from the environment, LIVE flag
    python3 -m src.execution.ibkr_client --verify-spec      # exit 5 if the freeze is broken
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Literal

import pandas as pd

from src.execution.equity_router import ROUTER_SPEC, EquityProfile
from src.risk.kill_switch import EmergencyKillSwitch
from src.signals.event_engine import iso_utc, utc_now

logger = logging.getLogger(__name__)

LIVE_ORDER_ROUTING_ENABLED: Final[bool] = False     # hard-wired: enabling live routing is a new, reviewed module version
OrderType = Literal["MKT", "LMT"]
OrderAction = Literal["BUY", "SELL"]
ORDER_MARKET: Final[OrderType] = "MKT"
ORDER_LIMIT: Final[OrderType] = "LMT"
SMART_ROUTING: Final[str] = "SMART"
BASE_CURRENCY: Final[str] = "EUR"
PENCE_QUOTED_SUFFIXES: Final[tuple[str, ...]] = (".L",)
IB_MODULES: Final[tuple[str, ...]] = ("ib_insync", "ib_async")
EXIT_OK: Final[int] = 0
EXIT_SPEC: Final[int] = 5


class ExecutionInputError(ValueError):
    """Malformed execution input (non-positive NAV, unknown order type, bad environment value)."""


class LiveTradingDisabledError(RuntimeError):
    """A live submission was requested - this skeleton never transmits orders."""


class IbkrUnavailableError(ImportError):
    """Neither ``ib_insync`` nor ``ib_async`` is installed (needed only for :meth:`to_ib_objects`)."""


# ---------------------------------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ExecutionSpec:
    """Constants of the weight → order translation, hashed and pinned (``FROZEN_EXECUTION_SPEC_SHA256``)."""

    version: str = "ibkr-skeleton-v1-2026-10-04"
    mode: str = "dry_run_only"
    default_order_type: str = ORDER_LIMIT
    limit_offset_bps: float = 10.0
    limit_price_decimals: int = 4
    min_order_notional_eur: float = 500.0
    time_in_force: str = "DAY"
    max_abs_net_weight: float = 1e-6
    max_gross_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.default_order_type not in (ORDER_MARKET, ORDER_LIMIT):
            raise ExecutionInputError(f"Ordertyp {self.default_order_type!r} unbekannt.")
        if not (0 <= self.limit_offset_bps < 500 and self.min_order_notional_eur >= 0
                and self.max_abs_net_weight >= 0 and self.max_gross_weight > 0 and self.limit_price_decimals >= 0):
            raise ExecutionInputError("ExecutionSpec: Grenzen verletzt.")

    def sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


EXECUTION_SPEC: Final[ExecutionSpec] = ExecutionSpec()
FROZEN_EXECUTION_SPEC_SHA256: Final[str] = "fcb7b20fd8411948e6918fb2b2d3d033d6cb9b417feaafb9092215ce7e84f35a"


def verify_spec(spec: ExecutionSpec = EXECUTION_SPEC) -> list[str]:
    """Problems with the freeze (empty list = intact)."""
    if spec.sha256() != FROZEN_EXECUTION_SPEC_SHA256:
        return [f"Execution-Spezifikation {spec.sha256()[:12]}… ≠ eingefroren {FROZEN_EXECUTION_SPEC_SHA256[:12]}…."]
    return []


@dataclass(frozen=True, slots=True)
class IbkrConnectionConfig:
    """TWS / IB Gateway settings, from the environment only (nothing connects in this version).

    ``IBKR_HOST`` (default 127.0.0.1), ``IBKR_PORT`` (7497 = TWS paper), ``IBKR_CLIENT_ID`` (55), ``IBKR_ACCOUNT``
    (optional; never logged in full).
    """

    host: str = "127.0.0.1"
    port: int = 7497
    client_id: int = 55
    account: str | None = None

    @classmethod
    def from_env(cls) -> IbkrConnectionConfig:
        """Read the settings from ``os.environ``.

        Raises:
            ExecutionInputError: ``IBKR_PORT`` / ``IBKR_CLIENT_ID`` not an integer.
        """
        def integer(name: str, default: int) -> int:
            raw = os.getenv(name)
            if raw is None or not raw.strip():
                return default
            try:
                return int(raw)
            except ValueError:
                raise ExecutionInputError(f"{name}={raw!r} ist keine Ganzzahl.") from None

        account = os.getenv("IBKR_ACCOUNT")
        return cls(host=os.getenv("IBKR_HOST", "127.0.0.1"), port=integer("IBKR_PORT", 7497),
                   client_id=integer("IBKR_CLIENT_ID", 55), account=account.strip() if account else None)

    def describe(self) -> str:
        masked = f"{self.account[:2]}…{self.account[-2:]}" if self.account and len(self.account) > 4 else "–"
        return f"{self.host}:{self.port} · clientId {self.client_id} · Konto {masked}"


def to_major_unit(ticker: str, price: float) -> float:
    """Yahoo price → major currency unit per share (London quotes in pence: ÷ 100)."""
    return price / 100.0 if ticker.endswith(PENCE_QUOTED_SUFFIXES) else price


# ---------------------------------------------------------------------------------------------------------------------
# Order stubs and plan
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class OrderStub:
    """One reviewed, never-transmitted order (``transmit`` is always False)."""

    order_ref: str
    ticker: str
    ibkr_symbol: str
    exchange: str
    primary_exchange: str
    currency: str
    action: OrderAction
    quantity: int
    order_type: OrderType
    limit_price: float | None
    reference_price: float
    fx_to_eur: float
    notional_eur: float
    current_shares: int
    target_shares: int
    target_weight: float
    opens_short: bool
    time_in_force: str
    transmit: bool = False

    def __post_init__(self) -> None:
        if self.transmit:
            raise LiveTradingDisabledError("OrderStub.transmit=True ist in diesem Skelett nicht zulässig.")
        if self.quantity <= 0:
            raise ExecutionInputError(f"{self.ticker}: Stückzahl {self.quantity} ≤ 0.")

    def describe(self) -> str:
        price = f"LMT {self.limit_price:.4f}" if self.limit_price is not None else "MKT"
        short = " (Short-Eröffnung)" if self.opens_short else ""
        return (f"{self.action} {self.quantity} {self.ibkr_symbol}@{self.primary_exchange} {price} {self.currency} "
                f"≈ {self.notional_eur:+,.0f} EUR → Ziel {self.target_shares} Stk. ({self.target_weight:+.2%}){short}")


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Orders of one rebalance (dry run) or the reason the whole plan was refused."""

    created_at: str
    nav_eur: float
    orders: tuple[OrderStub, ...]
    skipped: tuple[tuple[str, str], ...]
    refused: str | None
    target_net_eur: float
    target_gross_eur: float
    dry_run: bool = True

    @property
    def residual_net_eur(self) -> float:
        """Net notional of the rounded target book (integer shares) - the rounding cost of dollar neutrality."""
        return self.target_net_eur

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


def _refused(now: pd.Timestamp, nav_eur: float, reason: str) -> ExecutionPlan:
    logger.error("⛔ Rebalance verweigert (keine Order): %s", reason)
    return ExecutionPlan(created_at=iso_utc(now), nav_eur=nav_eur, orders=(), skipped=(), refused=reason,
                         target_net_eur=0.0, target_gross_eur=0.0)


def _positive(value: object) -> float | None:
    """Finite real number > 0 as float, else None (strings, bools and None are rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0 else None


# ---------------------------------------------------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------------------------------------------------
class IBKRExecutionEngine:
    """Target weights → :class:`ExecutionPlan` of order stubs; logs them, never transmits.

    Args:
        config: connection settings (default: from the environment; unused until live routing exists).
        spec: frozen translation constants.
        profiles: ticker → equity profile with the IBKR contract fields (default: the router universe).
        kill_switch: True while the emergency kill switch is tripped (default: the flag file).
        clock: plan time stamp (tz-aware UTC).
        audit_path: optional JSONL file - one line per plan (orders, skips, refusal).
    """

    def __init__(self, *, config: IbkrConnectionConfig | None = None, spec: ExecutionSpec = EXECUTION_SPEC,
                 profiles: Mapping[str, EquityProfile] | None = None,
                 kill_switch: Callable[[], bool] = EmergencyKillSwitch.is_tripped,
                 clock: Callable[[], pd.Timestamp] = utc_now, audit_path: Path | None = None) -> None:
        self.config = config if config is not None else IbkrConnectionConfig.from_env()
        self.spec = spec
        self._profiles: dict[str, EquityProfile] = (dict(profiles) if profiles is not None
                                                    else {p.ticker: p for p in ROUTER_SPEC.universe})
        self._kill_switch = kill_switch
        self._clock = clock
        self._audit_path = audit_path

    # -- planning ------------------------------------------------------------------------------------------------------
    def build_plan(self, target_weights: Mapping[str, float], *, nav_eur: float, prices: Mapping[str, float],
                   fx_to_eur: Mapping[str, float] | None = None, current_positions: Mapping[str, int] | None = None,
                   order_type: str | None = None) -> ExecutionPlan:
        """Translate target weights into order stubs (see module docstring).

        Args:
            target_weights: ticker → weight (fraction of NAV), e.g. ``PortfolioOptimizer.calculate_optimal_weights``.
            nav_eur: net asset value of the book in EUR (> 0).
            prices: ticker → reference price in the *major* currency unit per share.
            fx_to_eur: currency → EUR per unit (EUR = 1 implicit).
            current_positions: ticker → shares held (negative = short); default flat.
            order_type: ``"LMT"`` (default) or ``"MKT"``.

        Raises:
            ExecutionInputError: non-positive NAV or unknown order type (programming errors - every market-state
                problem refuses the plan instead).
        """
        now = self._clock()
        nav = _positive(nav_eur)
        if nav is None:
            raise ExecutionInputError(f"NAV {nav_eur!r} muss endlich und > 0 sein.")
        kind = order_type or self.spec.default_order_type
        if kind not in (ORDER_MARKET, ORDER_LIMIT):
            raise ExecutionInputError(f"Ordertyp {kind!r} unbekannt (MKT / LMT).")
        if self._kill_switch():
            return self._audit(_refused(now, nav, "Kill-Switch aktiv - keine neue Exposure."))
        held: dict[str, int] = {}
        for ticker, quantity in (current_positions or {}).items():
            if isinstance(quantity, bool) or not isinstance(quantity, (int, float)) or not float(quantity).is_integer():
                return self._audit(_refused(now, nav, f"Position {ticker} = {quantity!r} ist keine ganze Stückzahl."))
            if int(quantity) != 0:
                held[ticker] = int(quantity)
        tickers = list(dict.fromkeys([*target_weights, *held]))
        unknown = [t for t in tickers if t not in self._profiles]
        if unknown:
            return self._audit(_refused(now, nav, f"kein IBKR-Kontrakt registriert für {unknown}."))
        weights: dict[str, float] = {}
        for ticker in tickers:
            raw = target_weights.get(ticker, 0.0)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                return self._audit(_refused(now, nav, f"Zielgewicht {ticker} = {raw!r} ungültig."))
            weights[ticker] = float(raw)
        net = math.fsum(weights.values())
        gross = math.fsum(abs(w) for w in weights.values())
        if abs(net) > self.spec.max_abs_net_weight:
            return self._audit(_refused(now, nav, f"Zielbuch nicht dollar-neutral (Σw = {net:+.3e})."))
        if gross > self.spec.max_gross_weight + 1e-9:
            return self._audit(_refused(now, nav, f"Brutto-Exposure {gross:.6f} > {self.spec.max_gross_weight}."))

        fx = {BASE_CURRENCY: 1.0, **(fx_to_eur or {})}
        quotes: dict[str, tuple[float, float]] = {}
        for ticker in tickers:
            if weights[ticker] == 0.0 and held.get(ticker, 0) == 0:
                continue
            profile = self._profiles[ticker]
            price, rate = _positive(prices.get(ticker)), _positive(fx.get(profile.currency))
            if price is None or rate is None:
                what = "Preis" if price is None else f"FX {profile.currency}→EUR"
                return self._audit(_refused(now, nav, f"{what} für {ticker} fehlt / ungültig - ein Bein ohne Preis "
                                                      "ließe die Gegenseite ungesichert."))
            quotes[ticker] = (price, rate)

        orders: list[OrderStub] = []
        skipped: list[tuple[str, str]] = []
        target_net = 0.0
        target_gross = 0.0
        for ticker, (price, rate) in quotes.items():
            profile = self._profiles[ticker]
            current = held.get(ticker, 0)
            target = int(math.trunc(weights[ticker] * nav / (price * rate)))
            target_net += target * price * rate
            target_gross += abs(target) * price * rate
            delta = target - current
            if delta == 0:
                continue
            notional = delta * price * rate
            if abs(notional) < self.spec.min_order_notional_eur and target != 0:
                skipped.append((ticker, f"Δ {delta:+d} Stk. ≈ {notional:+,.0f} EUR < Mindestorder "
                                        f"{self.spec.min_order_notional_eur:,.0f} EUR"))
                continue
            action: OrderAction = "BUY" if delta > 0 else "SELL"
            offset = self.spec.limit_offset_bps / 1e4
            limit = (round(price * (1.0 + offset if action == "BUY" else 1.0 - offset), self.spec.limit_price_decimals)
                     if kind == ORDER_LIMIT else None)
            ref = hashlib.sha256(f"{iso_utc(now)}|{ticker}|{delta}".encode()).hexdigest()[:10]
            orders.append(OrderStub(
                order_ref=f"m55-{ref}", ticker=ticker, ibkr_symbol=profile.ibkr_symbol, exchange=SMART_ROUTING,
                primary_exchange=profile.ibkr_primary_exchange, currency=profile.currency, action=action,
                quantity=abs(delta), order_type=ORDER_LIMIT if kind == ORDER_LIMIT else ORDER_MARKET,
                limit_price=limit, reference_price=price, fx_to_eur=rate, notional_eur=notional,
                current_shares=current, target_shares=target, target_weight=weights[ticker],
                opens_short=target < 0 and target < current, time_in_force=self.spec.time_in_force))
        plan = ExecutionPlan(created_at=iso_utc(now), nav_eur=nav, orders=tuple(orders), skipped=tuple(skipped),
                             refused=None, target_net_eur=target_net, target_gross_eur=target_gross)
        return self._audit(plan)

    # -- submission (dry run only) ---------------------------------------------------------------------------------------
    def submit(self, plan: ExecutionPlan, *, dry_run: bool = True) -> ExecutionPlan:
        """Log every stub of ``plan`` (dry run). Returns the plan unchanged.

        Raises:
            LiveTradingDisabledError: ``dry_run=False`` - live routing does not exist in this version.
        """
        if not dry_run:
            raise LiveTradingDisabledError("Live-Orderrouting ist deaktiviert (ibkr-skeleton-v1): nur Dry-Run-Logs.")
        if plan.refused is not None:
            logger.warning("Dry-Run: Plan verweigert - %s", plan.refused)
            return plan
        logger.info("🧪 DRY RUN %s · NAV %s EUR · %d Orders · Rest-Netto %+.2f EUR (%s)", plan.created_at,
                    f"{plan.nav_eur:,.0f}", len(plan.orders), plan.residual_net_eur, self.config.describe())
        for order in plan.orders:
            logger.info("🧪 DRY RUN [%s] %s", order.order_ref, order.describe())
        for ticker, reason in plan.skipped:
            logger.info("🧪 DRY RUN übersprungen %s: %s", ticker, reason)
        return plan

    def to_ib_objects(self, order: OrderStub) -> tuple[Any, Any]:
        """``(Stock, Order)`` objects of ``ib_insync`` (or ``ib_async``) for review - ``transmit`` stays False.

        Raises:
            IbkrUnavailableError: neither library installed.
        """
        ib = _ib_module()
        contract = ib.Stock(order.ibkr_symbol, order.exchange, order.currency, primaryExchange=order.primary_exchange)
        common: dict[str, Any] = {"tif": order.time_in_force, "orderRef": order.order_ref, "transmit": False}
        if self.config.account:
            common["account"] = self.config.account
        if order.order_type == ORDER_LIMIT:
            ib_order = ib.LimitOrder(order.action, order.quantity, order.limit_price, **common)
        else:
            ib_order = ib.MarketOrder(order.action, order.quantity, **common)
        return contract, ib_order

    # -- audit ---------------------------------------------------------------------------------------------------------
    def _audit(self, plan: ExecutionPlan) -> ExecutionPlan:
        if self._audit_path is None:
            return plan
        try:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self._audit_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({**plan.to_record(), "spec": self.spec.version}, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.error("❌ Audit-Log %s nicht schreibbar (%s) - Plan bleibt Dry-Run.", self._audit_path, exc)
        return plan


def _ib_module() -> Any:
    """The first importable IB API wrapper of ``IB_MODULES`` (imported lazily; optional dependency)."""
    for name in IB_MODULES:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise IbkrUnavailableError(f"Weder {' noch '.join(IB_MODULES)} installiert (pip install ib_insync).")


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--show-config", action="store_true", help="Verbindungs-Settings und LIVE-Flag anzeigen")
    group.add_argument("--verify-spec", action="store_true", help="Exit 5, wenn der Freeze gebrochen ist")
    args = parser.parse_args(argv)
    if args.verify_spec:
        problems = verify_spec()
        for problem in problems:
            print(f"❌ {problem}")
        if not problems:
            print(f"✅ {EXECUTION_SPEC.version} intakt ({EXECUTION_SPEC.sha256()[:12]}…)")
        return EXIT_SPEC if problems else EXIT_OK
    config = IbkrConnectionConfig.from_env()
    try:
        module = _ib_module().__name__
    except IbkrUnavailableError:
        module = "nicht installiert"
    print(f"IBKR {config.describe()} · LIVE_ORDER_ROUTING_ENABLED={LIVE_ORDER_ROUTING_ENABLED} · API {module}")
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
