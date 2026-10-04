"""Module 5.5 - fundamental equity router: TTF / NBP ``TradeSignal`` → three-statement alpha over EU energy equities.

Alpha layer of the quantamental stat-arb book (DOCUMENTATION.md §4w). **Research / paper only - no order leaves this
module, and no number in it has been estimated from prices or returns.** Every sensitivity below is an *uncalibrated
analyst prior*, frozen (``EquityRouterSpec``, SHA-256 pinned in ``FROZEN_ROUTER_SPEC_SHA256`` and in
``tests/test_equity_router.py``) before any return contact, so a forward test of the book can be registered as a new
trial without a prior fitted to its outcome. ``data/dsr_trial_log.json`` is not touched.

Translation of a gas signal into equity alpha (unchanged since v1 - ``FROZEN_PRIORS_SHA256``)
------------------------------------------------------------------------------------------------
A module-5 signal on a gas hub (``TTF_PROMPT``, ``NBP_PROMPT``) is read as an expected prompt-gas log move

    g_p = s · c · prompt_shock_full_confidence          (s = +1 BUY, −1 SELL; c = confidence score ∈ [0, 1])
    g_s = g_p · strip_pass_through                      (share of a prompt shock that reaches the 12-month strip)

and routed through three statements of every company's financial model (one static profile per equity):

* **Income statement** - ``is_revenue_beta`` / ``is_cogs_beta``: contribution of the revenue line and of the cost line
  to the *equity-value* elasticity per unit of strip move; the unhedged share ``1 − hedge_ratio`` scales the term
  (utilities sell one to two years forward, paper §5).
* **Balance sheet** - ``bs_inventory_exposure``: unhedged inventory / market cap at the prompt; IAS 2 lower of cost and
  NRV → write-down on a fall, no write-up (``inventory_upside_recognition`` = 0).
* **Cash-flow statement** - ``cf_collateral_exposure``: collateral calls of short-forward hedge books on a *rise*.

    α_i = (1 − h_i)·(rev_i − cogs_i)·g_s  +  inv_i·(min(g_p, 0) + u·max(g_p, 0))  −  cf_i·max(g_p, 0)

``α_i`` is a decimal expected return over the signal horizon (72 h); a *score* on uncalibrated priors.

Macro upscaling (v3)
--------------------
A fleet signal of the trajectory engine (``src.signals.trajectory_engine.MacroSignal``, type ``FLEET_PIVOT_EU``) that is
stamped within [t − 72 h, t] of the decision time t multiplies every alpha component by ``macro_multiplier`` = 2.5 -
**only if its implied gas direction agrees with the signal** (FLEET_PIVOT_EU implies SELL TTF; a BUY is not upscaled,
the contradiction is stated in the reason). A stale, future-stamped or unregistered macro signal is ignored.

Dynamic pair-cost hurdle (v3, replaces the static 100 bps hurdle of v2)
-----------------------------------------------------------------------
:meth:`FundamentalEquityRouter.calculate_pair_costs` prices one long/short round trip: ``base_slippage_bps_per_leg``
(10 bps) per leg plus the purchase tax of each listing - both legs are bought exactly once per round trip (the long at
entry, the short at the cover). Rates are date-exact from ``src.analysis.cost_model.DEFAULT_TAX_MODEL`` (FR FTT 0.40 %
since 2025-04-01, IT FTT 0.20 % on-exchange since 2026-01-01, UK SDRT 0.50 %) plus registered overrides for listings
that model does not cover (Repsol: ES FTT 0.20 %; Shell's Amsterdam line: SDRT 0.50 %, conservative). After routing
(and macro upscaling) the best tradeable pair - long-able i, short-able j ≠ i, maximising α_i − α_j − cost(i, j) - must
keep a net edge of at least ``min_margin_bps`` (15 bps); otherwise the signal is blocked (``risk_gated``, zero vector,
flat book) with the reason "Signal blocked: best net spread …". Non-investable names (Uniper) never form a leg. The
per-name round trip handed to the optimizer is the same model (slippage + tax), so pair cost = κ_long + κ_short.

Execution reality: 10 bps per leg is the mission's slippage assumption and lies well below the 30-40 bps round-trip
spreads the project measured with Corwin-Schultz / EDGE (README); the constructor overrides (``slippage_bps_per_leg``,
``min_margin_bps``) exist for what-if simulation (dashboard slider) - a different value in the live path is a new router
version and a new pre-registered trial.

Fail-closed: a NEUTRAL, risk-gated, non-gas (power base-load), stale or future-stamped signal, or one whose best net
spread misses the margin (or no tradeable pair exists), gives a zero vector with the reason - never a default market.

Usage::

    python3 -m src.execution.equity_router --show                            # universe and profiles
    python3 -m src.execution.equity_router --alpha SELL 0.8                  # alpha of a what-if TTF signal
    python3 -m src.execution.equity_router --alpha SELL 0.5 --macro          # same with a what-if FLEET_PIVOT_EU
    python3 -m src.execution.equity_router --pair-costs TTE.PA BP.L          # cost of one long/short round trip
    python3 -m src.execution.equity_router --verify-spec                     # exit 5 if the freeze is broken
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Final

import pandas as pd

from src.analysis.cost_model import DEFAULT_TAX_MODEL, PURCHASE_TAX_COUNTRIES, TransactionTaxModel
from src.signals.event_engine import (
    BUY,
    INSTRUMENT_NBP,
    INSTRUMENT_TTF,
    NEUTRAL,
    SELL,
    TRIGGER_AIS,
    TRIGGER_REMIT,
    TradeSignal,
    iso_utc,
)
from src.signals.trajectory_engine import FLEET_PIVOT_EU, MACRO_SIGNAL_TYPES, MacroSignal, hypothetical_fleet_pivot

logger = logging.getLogger(__name__)

EXIT_OK: Final[int] = 0
EXIT_SPEC: Final[int] = 5
EXIT_USAGE: Final[int] = 2

BPS: Final[float] = 1e4
BASE_SLIPPAGE_BPS_PER_LEG: Final[float] = 10.0     # per leg and round trip (mission v3)
MIN_MARGIN_BPS: Final[float] = 15.0                # net edge the best pair must keep after its costs
MACRO_MULTIPLIER: Final[float] = 2.5               # FLEET_PIVOT_EU spread upscaling

SECTOR_UTILITY: Final[str] = "utility"
SECTOR_MIDSTREAM: Final[str] = "gas_midstream"
SECTOR_RENEWABLES: Final[str] = "renewables"
SECTOR_INTEGRATED: Final[str] = "integrated_oil_gas"
SECTOR_UPSTREAM: Final[str] = "upstream_gas"
SECTORS: Final[frozenset[str]] = frozenset(
    {SECTOR_UTILITY, SECTOR_MIDSTREAM, SECTOR_RENEWABLES, SECTOR_INTEGRATED, SECTOR_UPSTREAM})

PROFILE_COLUMNS: Final[tuple[str, ...]] = (
    "ticker", "name", "sector", "country", "currency", "is_revenue_beta", "is_cogs_beta", "bs_inventory_exposure",
    "cf_collateral_exposure", "hedge_ratio", "market_beta", "shortable", "investable")


class RouterInputError(ValueError):
    """Invalid router input (unknown ticker, naive time, malformed profile)."""


class RouterSpecError(RuntimeError):
    """The router specification changed without a new version."""


# ---------------------------------------------------------------------------------------------------------------------
# Static profiles
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class EquityProfile:
    """Static three-statement gas sensitivities of one listing (uncalibrated priors, see module docstring).

    ``country`` is the country of incorporation (purchase-tax regime), ``currency`` the trading currency of the listing;
    ``ibkr_symbol`` / ``ibkr_primary_exchange`` identify the IBKR contract (SMART routing; to be confirmed with
    ``qualifyContracts`` once the account is live). ``market_beta`` is a prior beta to the STOXX Europe 600 used by the
    optional market-beta neutrality constraint until estimated betas are wired in.
    """

    ticker: str
    name: str
    sector: str
    country: str
    currency: str
    ibkr_symbol: str
    ibkr_primary_exchange: str
    is_revenue_beta: float
    is_cogs_beta: float
    bs_inventory_exposure: float
    cf_collateral_exposure: float
    hedge_ratio: float
    market_beta: float
    shortable: bool = True
    investable: bool = True
    note: str = ""

    def __post_init__(self) -> None:
        if not self.ticker.strip() or not self.name.strip() or not self.ibkr_symbol.strip():
            raise RouterInputError(f"Profil {self.ticker!r}: Ticker, Name und IBKR-Symbol verlangt.")
        if self.sector not in SECTORS:
            raise RouterInputError(f"Profil {self.ticker}: Sektor {self.sector!r} unbekannt.")
        if len(self.country) != 2 or len(self.currency) != 3:
            raise RouterInputError(f"Profil {self.ticker}: ISO-Land (2) / ISO-Währung (3) erwartet.")
        bounded = {
            "is_revenue_beta": (self.is_revenue_beta, 0.0, 2.0), "is_cogs_beta": (self.is_cogs_beta, 0.0, 2.0),
            "bs_inventory_exposure": (self.bs_inventory_exposure, 0.0, 1.0),
            "cf_collateral_exposure": (self.cf_collateral_exposure, 0.0, 1.0),
            "hedge_ratio": (self.hedge_ratio, 0.0, 1.0), "market_beta": (self.market_beta, 0.0, 3.0)}
        for what, (value, low, high) in bounded.items():
            if not (isinstance(value, (int, float)) and math.isfinite(value) and low <= value <= high):
                raise RouterInputError(f"Profil {self.ticker}: {what} = {value!r} ∉ [{low}, {high}].")
        if self.market_beta == 0.0:
            raise RouterInputError(f"Profil {self.ticker}: market_beta muss > 0 sein.")
        if self.shortable and not self.investable:
            raise RouterInputError(f"Profil {self.ticker}: nicht investierbar, aber shortbar - widersprüchlich.")

    @property
    def net_is_beta(self) -> float:
        """Net income-statement elasticity before hedging (revenue line − cost line)."""
        return self.is_revenue_beta - self.is_cogs_beta


# Priors v1 (2026-10-04, before any return contact). Ordering: utilities / midstream / renewables, then oil & gas.
UNIVERSE: Final[tuple[EquityProfile, ...]] = (
    EquityProfile("RWE.DE", "RWE", SECTOR_UTILITY, "DE", "EUR", "RWE", "IBIS",
                  is_revenue_beta=0.30, is_cogs_beta=0.22, bs_inventory_exposure=0.02, cf_collateral_exposure=0.04,
                  hedge_ratio=0.85, market_beta=0.85,
                  note="Gas am Rand → Strompreis-Rente; Gasflotte trägt die Kosten; Erzeugung ~3 Jahre vorverkauft."),
    EquityProfile("EOAN.DE", "E.ON", SECTOR_UTILITY, "DE", "EUR", "EOAN", "IBIS",
                  is_revenue_beta=0.10, is_cogs_beta=0.14, bs_inventory_exposure=0.01, cf_collateral_exposure=0.02,
                  hedge_ratio=0.80, market_beta=0.65,
                  note="Netze + Vertrieb: Beschaffungskosten laufen dem Tarif voraus (netto kurz Gas)."),
    EquityProfile("UN01.DE", "Uniper", SECTOR_MIDSTREAM, "DE", "EUR", "UN01", "IBIS",
                  is_revenue_beta=0.40, is_cogs_beta=0.45, bs_inventory_exposure=0.12, cf_collateral_exposure=0.08,
                  hedge_ratio=0.70, market_beta=0.60, shortable=False, investable=False,
                  note="Bund hält ~99 % (Free Float ~1 %), Privatisierung mit Bieterverfahren läuft (Sept 2026): "
                       "Kurs von Übernahmeprämie dominiert, Leihe faktisch nicht verfügbar → nicht investierbar."),
    EquityProfile("ENGI.PA", "Engie", SECTOR_UTILITY, "FR", "EUR", "ENGI", "SBF",
                  is_revenue_beta=0.22, is_cogs_beta=0.18, bs_inventory_exposure=0.04, cf_collateral_exposure=0.03,
                  hedge_ratio=0.75, market_beta=0.75,
                  note="Gasinfrastruktur, LNG-Portfolio, Erzeugung und Vertrieb."),
    EquityProfile("ENEL.MI", "Enel", SECTOR_UTILITY, "IT", "EUR", "ENEL", "BVME",
                  is_revenue_beta=0.15, is_cogs_beta=0.12, bs_inventory_exposure=0.01, cf_collateral_exposure=0.02,
                  hedge_ratio=0.80, market_beta=0.80,
                  note="Italienischer Strompreis gasgesetzt; überwiegend Netze / Erneuerbare."),
    EquityProfile("FORTUM.HE", "Fortum", SECTOR_UTILITY, "FI", "EUR", "FORTUM", "HEX",
                  is_revenue_beta=0.12, is_cogs_beta=0.01, bs_inventory_exposure=0.00, cf_collateral_exposure=0.03,
                  hedge_ratio=0.70, market_beta=0.75,
                  note="Nordische Wasser-/Kernkraft: Gas wirkt nur über die Kopplung des Nordpool-Preises."),
    EquityProfile("ORSTED.CO", "Ørsted", SECTOR_RENEWABLES, "DK", "DKK", "ORSTED", "CPH",
                  is_revenue_beta=0.06, is_cogs_beta=0.01, bs_inventory_exposure=0.00, cf_collateral_exposure=0.01,
                  hedge_ratio=0.80, market_beta=1.10,
                  note="Offshore-Wind, überwiegend CfD / PPA: kleiner Merchant-Anteil am gasgesetzten Strompreis."),
    EquityProfile("EQNR.OL", "Equinor", SECTOR_UPSTREAM, "NO", "NOK", "EQNR", "OSE",
                  is_revenue_beta=0.45, is_cogs_beta=0.05, bs_inventory_exposure=0.01, cf_collateral_exposure=0.005,
                  hedge_ratio=0.10, market_beta=0.90,
                  note="Größter Pipeline-Gaslieferant Europas, verkauft zu Hub-Preisen, kaum abgesichert."),
    EquityProfile("SHELL.AS", "Shell", SECTOR_INTEGRATED, "GB", "EUR", "SHELL", "AEB",
                  is_revenue_beta=0.25, is_cogs_beta=0.08, bs_inventory_exposure=0.03, cf_collateral_exposure=0.01,
                  hedge_ratio=0.20, market_beta=0.85,
                  note="Größtes LNG-Portfolio; Notierung Euronext Amsterdam (EUR), Sitz UK."),
    EquityProfile("TTE.PA", "TotalEnergies", SECTOR_INTEGRATED, "FR", "EUR", "TTE", "SBF",
                  is_revenue_beta=0.22, is_cogs_beta=0.07, bs_inventory_exposure=0.03, cf_collateral_exposure=0.01,
                  hedge_ratio=0.20, market_beta=0.90,
                  note="Integrated Gas, Renewables & Power; großes LNG-Portfolio."),
    EquityProfile("ENI.MI", "Eni", SECTOR_INTEGRATED, "IT", "EUR", "ENI", "BVME",
                  is_revenue_beta=0.20, is_cogs_beta=0.12, bs_inventory_exposure=0.04, cf_collateral_exposure=0.02,
                  hedge_ratio=0.30, market_beta=0.95,
                  note="Upstream-Gas plus Gashandel (GGP) und Plenitude-Vertrieb."),
    EquityProfile("REP.MC", "Repsol", SECTOR_INTEGRATED, "ES", "EUR", "REP", "BM",
                  is_revenue_beta=0.12, is_cogs_beta=0.08, bs_inventory_exposure=0.03, cf_collateral_exposure=0.01,
                  hedge_ratio=0.25, market_beta=1.00,
                  note="Raffinerie-lastig (Gas als Prozessenergie), Upstream-Gas außerhalb Europas."),
    EquityProfile("BP.L", "BP", SECTOR_INTEGRATED, "GB", "GBP", "BP.", "LSE",
                  is_revenue_beta=0.18, is_cogs_beta=0.07, bs_inventory_exposure=0.03, cf_collateral_exposure=0.01,
                  hedge_ratio=0.20, market_beta=0.95,
                  note="Yahoo notiert in GBp (Pence) - Kurse vor der Ordergröße durch 100 teilen."),
    EquityProfile("OMV.VI", "OMV", SECTOR_INTEGRATED, "AT", "EUR", "OMV", "VSE",
                  is_revenue_beta=0.25, is_cogs_beta=0.12, bs_inventory_exposure=0.05, cf_collateral_exposure=0.02,
                  hedge_ratio=0.30, market_beta=0.95,
                  note="Gasförderung (Norwegen, Rumänien) und Gas-Marketing mit Speicher."),
)


# ---------------------------------------------------------------------------------------------------------------------
# Frozen specification
# ---------------------------------------------------------------------------------------------------------------------
def validate_cost_override(value: float, what: str) -> float:
    """``value`` as float if it is a usable cost / margin in bps (finite, 0 ≤ value < 1 000).

    Raises:
        RouterInputError: non-numeric, non-finite or out-of-range value.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RouterInputError(f"{what} {value!r}: Zahl erwartet.")
    number = float(value)
    if not (math.isfinite(number) and 0.0 <= number < 1_000.0):
        raise RouterInputError(f"{what} = {value!r} ∉ [0, 1000) bps.")
    return number


@dataclass(frozen=True, slots=True)
class EquityRouterSpec:
    """Every constant of the alpha layer - shock translation, horizon, pair-cost hurdle, macro upscaling and the
    universe with its priors.

    v3 (2026-10-04) = v1 priors unchanged + dynamic pair-cost hurdle (10 bps slippage per leg + purchase taxes,
    15 bps margin; replaces the static 100 bps hurdle of v2) + FLEET_PIVOT_EU upscaling ×2.5.
    """

    version: str = "equity-router-v3-2026-10-04"
    mode: str = "research_paper_only"
    gas_instruments: tuple[str, ...] = (INSTRUMENT_TTF, INSTRUMENT_NBP)
    prompt_shock_full_confidence: float = 0.05
    strip_pass_through: float = 0.35
    inventory_upside_recognition: float = 0.0
    signal_horizon_h: float = 72.0
    base_slippage_bps_per_leg: float = BASE_SLIPPAGE_BPS_PER_LEG
    min_margin_bps: float = MIN_MARGIN_BPS
    purchase_tax_overrides: tuple[tuple[str, float], ...] = (("REP.MC", 0.002), ("SHELL.AS", 0.005))
    macro_signal_types: tuple[str, ...] = (FLEET_PIVOT_EU,)
    macro_multiplier: float = MACRO_MULTIPLIER
    macro_validity_h: float = 72.0
    universe: tuple[EquityProfile, ...] = UNIVERSE

    def __post_init__(self) -> None:
        if not 10 <= len(self.universe) <= 15:
            raise RouterInputError(f"Universum: 10-15 Titel verlangt, {len(self.universe)} erhalten.")
        tickers = [p.ticker for p in self.universe]
        if len(tickers) != len(set(tickers)):
            raise RouterInputError("Universum: Ticker doppelt.")
        if not (0.0 < self.prompt_shock_full_confidence < 1.0 and 0.0 < self.strip_pass_through <= 1.0
                and 0.0 <= self.inventory_upside_recognition <= 1.0):
            raise RouterInputError("Schockübersetzung: shock ∈ (0, 1), pass-through ∈ (0, 1], upside ∈ [0, 1].")
        if not (self.signal_horizon_h > 0 and self.macro_validity_h > 0):
            raise RouterInputError("Horizont und Macro-Gültigkeit > 0 verlangt.")
        validate_cost_override(self.base_slippage_bps_per_leg, "base_slippage_bps_per_leg")
        validate_cost_override(self.min_margin_bps, "min_margin_bps")
        if not (math.isfinite(self.macro_multiplier) and 1.0 <= self.macro_multiplier <= 10.0):
            raise RouterInputError("macro_multiplier ∈ [1, 10] verlangt.")
        if not set(self.macro_signal_types) <= set(MACRO_SIGNAL_TYPES):
            unknown_types = sorted(set(self.macro_signal_types) - set(MACRO_SIGNAL_TYPES))
            raise RouterInputError(f"Unbekannte Macro-Typen: {unknown_types}.")
        unknown = {t for t, _ in self.purchase_tax_overrides} - set(tickers)
        if unknown or any(not 0.0 <= rate < 0.05 for _, rate in self.purchase_tax_overrides):
            raise RouterInputError(f"Steuer-Overrides ungültig (unbekannt: {sorted(unknown)}).")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification (universe and priors included)."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


PRIOR_FIELDS: Final[tuple[str, ...]] = (
    "gas_instruments", "prompt_shock_full_confidence", "strip_pass_through", "inventory_upside_recognition",
    "signal_horizon_h", "universe")


def priors_sha256(spec: EquityRouterSpec) -> str:
    """Hash of the alpha translation alone (shock, pass-through, horizon, universe with every prior)."""
    payload = {k: v for k, v in asdict(spec).items() if k in PRIOR_FIELDS}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


ROUTER_SPEC: Final[EquityRouterSpec] = EquityRouterSpec()
FROZEN_ROUTER_SPEC_SHA256: Final[str] = "7809c8d0debde12b6aaca5086b1dd7ac4cea6a9e624a961190089f8c5cf6fd92"
FROZEN_PRIORS_SHA256: Final[str] = "f49a037d69c3a6f7bd3bde73953e087b7c897cc00becdec1718bfc00e6b998c9"  # v1 = v2 = v3
V1_SPEC_SHA256: Final[str] = "978a9820d54dd7462a087e1556189fdcd331702a6cea4b32a1500e1a3a2062fa"
V2_SPEC_SHA256: Final[str] = "726719783d3bf00e2e792e42f09b0ce0ee62fd18d6191ddc85e1850cf380e562"


def verify_spec(spec: EquityRouterSpec = ROUTER_SPEC) -> list[str]:
    """Problems with the freeze (empty list = intact)."""
    problems: list[str] = []
    if spec.sha256() != FROZEN_ROUTER_SPEC_SHA256:
        problems.append(f"Router-Spezifikation {spec.sha256()[:12]}… ≠ eingefroren {FROZEN_ROUTER_SPEC_SHA256[:12]}… - "
                        "neue Version (und neuer Trial) nötig.")
    if priors_sha256(spec) != FROZEN_PRIORS_SHA256:
        problems.append("Priors (Schock, Pass-through, Universum) weichen von v1 ab.")
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Alpha decision
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AlphaComponents:
    """Per-statement contributions to one equity's alpha (decimal return over the signal horizon)."""

    ticker: str
    is_revenue: float
    is_cogs: float
    bs_inventory: float
    cf_collateral: float

    @property
    def total(self) -> float:
        return self.is_revenue + self.is_cogs + self.bs_inventory + self.cf_collateral

    def scaled(self, factor: float) -> AlphaComponents:
        return replace(self, is_revenue=self.is_revenue * factor + 0.0, is_cogs=self.is_cogs * factor + 0.0,
                       bs_inventory=self.bs_inventory * factor + 0.0, cf_collateral=self.cf_collateral * factor + 0.0)


@dataclass(frozen=True, slots=True)
class PairCost:
    """Cost of one long/short round trip in bps of the traded notional per leg."""

    long_ticker: str
    short_ticker: str
    slippage_bps: float
    long_tax_bps: float
    short_tax_bps: float
    min_margin_bps: float

    @property
    def total_bps(self) -> float:
        """Slippage of both legs + the purchase tax of both listings."""
        return self.slippage_bps + self.long_tax_bps + self.short_tax_bps

    @property
    def required_spread_bps(self) -> float:
        """Gross spread the pair needs to pass: costs + minimum margin."""
        return self.total_bps + self.min_margin_bps

    def describe(self) -> str:
        return (f"{self.long_ticker} long / {self.short_ticker} short: Slippage {self.slippage_bps:g} + Steuer "
                f"{self.long_tax_bps:g} + {self.short_tax_bps:g} = {self.total_bps:g} bps · Hürde inkl. Marge "
                f"{self.required_spread_bps:g} bps")


@dataclass(frozen=True, slots=True)
class PairEdge:
    """Best tradeable pair of an alpha vector after costs (``cost`` None = no pair exists)."""

    gross_spread_bps: float
    cost: PairCost | None

    @property
    def long_ticker(self) -> str | None:
        return None if self.cost is None else self.cost.long_ticker

    @property
    def short_ticker(self) -> str | None:
        return None if self.cost is None else self.cost.short_ticker

    @property
    def net_edge_bps(self) -> float:
        return math.nan if self.cost is None else self.gross_spread_bps - self.cost.total_bps

    @property
    def clears(self) -> bool:
        return self.cost is not None and math.isfinite(self.net_edge_bps) and \
            self.net_edge_bps >= self.cost.min_margin_bps - 1e-9


NO_PAIR: Final[PairEdge] = PairEdge(gross_spread_bps=math.nan, cost=None)


@dataclass(frozen=True, slots=True)
class AlphaDecision:
    """Result of routing one signal: the alpha components of every equity and why the vector is (non-)zero.

    ``components`` are what the book trades on (zero when the decision is not actionable). A signal that carried a gas
    shock keeps its routed (and macro-scaled) components in ``pre_hurdle_components`` with the best pair after costs;
    ``hurdle_blocked`` marks a signal whose best net spread missed the margin. ``risk_gated`` is true for any gate.
    """

    signal_id: str | None
    actionable: bool
    reason: str
    gas_shock_prompt: float
    gas_shock_strip: float
    components: tuple[AlphaComponents, ...]
    risk_gated: bool = False
    hurdle_blocked: bool = False
    pair: PairEdge = NO_PAIR
    min_margin_bps: float = MIN_MARGIN_BPS
    macro_multiplier: float = 1.0
    macro_signal_id: str | None = None
    macro_note: str = ""
    pre_hurdle_components: tuple[AlphaComponents, ...] = ()

    @property
    def spread_evaluated(self) -> bool:
        """The signal carried a gas shock and reached the cost hurdle."""
        return bool(self.pre_hurdle_components)

    @property
    def expected_gross_spread_bps(self) -> float:
        return self.pair.gross_spread_bps

    @property
    def pair_cost_bps(self) -> float:
        return math.nan if self.pair.cost is None else self.pair.cost.total_bps

    @property
    def net_edge_bps(self) -> float:
        return self.pair.net_edge_bps

    @property
    def spread_long(self) -> str | None:
        return self.pair.long_ticker

    @property
    def spread_short(self) -> str | None:
        return self.pair.short_ticker

    @property
    def macro_applied(self) -> bool:
        return self.macro_multiplier != 1.0

    def alpha_vector(self) -> dict[str, float]:
        """Ticker → alpha (decimal expected return over the horizon), universe order - zero unless actionable."""
        return {c.ticker: c.total for c in self.components}

    def pre_hurdle_alpha_vector(self) -> dict[str, float]:
        """Ticker → routed (macro-scaled) alpha before the cost hurdle (zero without a gas shock)."""
        return {c.ticker: c.total for c in (self.pre_hurdle_components or self.components)}


class FundamentalEquityRouter:
    """Maps a module-5 gas signal (and an optional fleet macro signal) onto the static three-statement profiles.

    Args:
        spec: frozen router specification (default ``ROUTER_SPEC``).
        tax_model: purchase-tax registry of the cost model (default ``DEFAULT_TAX_MODEL``).
        slippage_bps_per_leg: what-if override of the base slippage (``None`` = frozen value).
        min_margin_bps: what-if override of the minimum net margin (``None`` = frozen value).

    Raises:
        RouterInputError: invalid override.
    """

    def __init__(self, spec: EquityRouterSpec = ROUTER_SPEC, *,
                 tax_model: TransactionTaxModel = DEFAULT_TAX_MODEL, slippage_bps_per_leg: float | None = None,
                 min_margin_bps: float | None = None) -> None:
        self.spec = spec
        self._tax_model = tax_model
        self._profiles: dict[str, EquityProfile] = {p.ticker: p for p in spec.universe}
        self._slippage = validate_cost_override(
            spec.base_slippage_bps_per_leg if slippage_bps_per_leg is None else slippage_bps_per_leg,
            "slippage_bps_per_leg")
        self._margin = validate_cost_override(spec.min_margin_bps if min_margin_bps is None else min_margin_bps,
                                              "min_margin_bps")

    # -- universe ----------------------------------------------------------------------------------------------------
    @property
    def universe(self) -> tuple[EquityProfile, ...]:
        return self.spec.universe

    @property
    def tickers(self) -> list[str]:
        return [p.ticker for p in self.spec.universe]

    def profile(self, ticker: str) -> EquityProfile:
        """Profile of ``ticker``.

        Raises:
            RouterInputError: ticker not in the universe.
        """
        try:
            return self._profiles[ticker]
        except KeyError:
            raise RouterInputError(f"Ticker {ticker!r} nicht im Universum.") from None

    def market_betas(self) -> dict[str, float]:
        """Ticker → prior market beta (STOXX Europe 600) for the beta-neutrality constraint."""
        return {p.ticker: p.market_beta for p in self.spec.universe}

    def allowed_sides(self) -> dict[str, tuple[bool, bool]]:
        """Ticker → (may be long, may be short); non-investable names are pinned to zero."""
        return {p.ticker: (p.investable, p.investable and p.shortable) for p in self.spec.universe}

    def profile_frame(self) -> pd.DataFrame:
        """Universe as a frame (``PROFILE_COLUMNS`` + ``note``), universe order."""
        return pd.DataFrame([{**{c: getattr(p, c) for c in PROFILE_COLUMNS}, "note": p.note}
                             for p in self.spec.universe])

    # -- costs ---------------------------------------------------------------------------------------------------------
    @property
    def slippage_bps_per_leg(self) -> float:
        return self._slippage

    @property
    def min_margin_bps(self) -> float:
        return self._margin

    @property
    def costs_are_frozen(self) -> bool:
        """Slippage and margin equal the frozen specification (no what-if override)."""
        return self._slippage == self.spec.base_slippage_bps_per_leg and self._margin == self.spec.min_margin_bps

    @staticmethod
    def _day(trade_date: pd.Timestamp | None) -> pd.Timestamp:
        day = pd.Timestamp.now(tz="UTC") if trade_date is None else pd.Timestamp(trade_date)
        if day.tzinfo is not None:
            day = day.tz_convert("UTC").tz_localize(None)
        return day.normalize()

    def purchase_tax_rate(self, ticker: str, trade_date: pd.Timestamp | None = None) -> float:
        """Purchase-tax rate (decimal) of ``ticker`` on ``trade_date``: cost model first, registered override else."""
        self.profile(ticker)
        if self._tax_model.covers(ticker):
            return self._tax_model.purchase_rate(ticker, self._day(trade_date))
        return dict(self.spec.purchase_tax_overrides).get(ticker, 0.0)

    def asset_round_trip_cost_bps(self, ticker: str, trade_date: pd.Timestamp | None = None) -> float:
        """One leg's round trip: base slippage + the purchase tax of the listing (bought once per round trip)."""
        return self._slippage + BPS * self.purchase_tax_rate(ticker, trade_date)

    def round_trip_cost_bps(self, trade_date: pd.Timestamp | None = None) -> dict[str, float]:
        """Ticker → round-trip cost in bps (the optimizer's κ; pair cost = κ_long + κ_short)."""
        return {p.ticker: self.asset_round_trip_cost_bps(p.ticker, trade_date) for p in self.spec.universe}

    def calculate_pair_costs(self, long_ticker: str, short_ticker: str, *,
                             trade_date: pd.Timestamp | None = None) -> PairCost:
        """Cost of one long/short round trip: ``slippage_bps_per_leg`` per leg + both listings' purchase taxes.

        Raises:
            RouterInputError: unknown ticker or long = short.
        """
        if long_ticker == short_ticker:
            raise RouterInputError(f"Paar {long_ticker}/{short_ticker}: Long- und Short-Bein müssen verschieden sein.")
        return PairCost(long_ticker=long_ticker, short_ticker=short_ticker, slippage_bps=2.0 * self._slippage,
                        long_tax_bps=round(BPS * self.purchase_tax_rate(long_ticker, trade_date), 6),
                        short_tax_bps=round(BPS * self.purchase_tax_rate(short_ticker, trade_date), 6),
                        min_margin_bps=self._margin)

    def undercosted(self, trade_date: pd.Timestamp | None = None) -> list[str]:
        """Members of a purchase-tax country whose tax resolves to zero (the cost model would under-cost them)."""
        return [p.ticker for p in self.spec.universe
                if p.country in PURCHASE_TAX_COUNTRIES and self.purchase_tax_rate(p.ticker, trade_date) == 0.0]

    def best_pair(self, alpha: Mapping[str, float], *, trade_date: pd.Timestamp | None = None) -> PairEdge:
        """Tradeable pair with the largest net edge α_long − α_short − cost (legs restricted to the allowed sides; ties
        keep the first pair in universe order). ``NO_PAIR`` if no pair exists or an alpha is not finite."""
        if any(not (isinstance(v, (int, float)) and math.isfinite(v)) for v in alpha.values()):
            return NO_PAIR
        sides = self.allowed_sides()
        longs = [t for t in alpha if sides.get(t, (False, False))[0]]
        shorts = [t for t in alpha if sides.get(t, (False, False))[1]]
        unit = {t: self.asset_round_trip_cost_bps(t, trade_date) for t in set(longs) | set(shorts)}
        best: tuple[float, str, str] | None = None
        for long_ticker in longs:
            for short_ticker in shorts:
                if long_ticker == short_ticker:
                    continue
                net = BPS * (alpha[long_ticker] - alpha[short_ticker]) - unit[long_ticker] - unit[short_ticker]
                if best is None or net > best[0] + 1e-12:
                    best = (net, long_ticker, short_ticker)
        if best is None:
            return NO_PAIR
        _, long_ticker, short_ticker = best
        return PairEdge(gross_spread_bps=BPS * (alpha[long_ticker] - alpha[short_ticker]),
                        cost=self.calculate_pair_costs(long_ticker, short_ticker, trade_date=trade_date))

    # -- alpha -------------------------------------------------------------------------------------------------------
    def gas_shocks(self, action: str, confidence: float) -> tuple[float, float]:
        """(prompt, strip) expected gas log moves of a BUY / SELL with ``confidence``.

        Raises:
            RouterInputError: NEUTRAL / unknown action or a confidence outside [0, 1].
        """
        if action not in (BUY, SELL):
            raise RouterInputError(f"Aktion {action!r}: nur BUY / SELL tragen einen Gasschock.")
        if not (math.isfinite(confidence) and 0.0 <= confidence <= 1.0):
            raise RouterInputError(f"Konfidenz {confidence!r} ∉ [0, 1].")
        prompt = (1.0 if action == BUY else -1.0) * confidence * self.spec.prompt_shock_full_confidence
        return prompt, prompt * self.spec.strip_pass_through

    def components_for_shock(self, prompt: float, strip: float) -> tuple[AlphaComponents, ...]:
        """Per-statement alpha of every equity for given prompt / strip gas moves (pure arithmetic of the priors)."""
        if not (math.isfinite(prompt) and math.isfinite(strip)):
            raise RouterInputError(f"Gasschock nicht endlich (prompt {prompt!r}, strip {strip!r}).")
        up = max(prompt, 0.0)
        down = min(prompt, 0.0)
        out: list[AlphaComponents] = []
        for p in self.spec.universe:
            unhedged = 1.0 - p.hedge_ratio
            # "+ 0.0" normalises a signed zero (−0.0) so a flat component prints and serialises as 0.0
            out.append(AlphaComponents(
                ticker=p.ticker,
                is_revenue=unhedged * p.is_revenue_beta * strip + 0.0,
                is_cogs=-(unhedged * p.is_cogs_beta * strip) + 0.0,
                bs_inventory=p.bs_inventory_exposure * (down + self.spec.inventory_upside_recognition * up) + 0.0,
                cf_collateral=-(p.cf_collateral_exposure * up) + 0.0))
        return tuple(out)

    def macro_multiplier(self, action: str, macro: MacroSignal | None, reference: pd.Timestamp) -> tuple[float, str]:
        """(multiplier, note) a macro signal grants a gas signal of ``action`` at ``reference`` (1.0 = none)."""
        if macro is None:
            return 1.0, ""
        if macro.signal_type not in self.spec.macro_signal_types:
            return 1.0, f"Macro {macro.signal_type} nicht registriert - ignoriert"
        age = reference - macro.time
        if age < pd.Timedelta(0):
            return 1.0, f"Macro {macro.signal_type} liegt {-age} in der Zukunft - ignoriert"
        if age > pd.Timedelta(hours=self.spec.macro_validity_h):
            return 1.0, f"Macro {macro.signal_type} {age} alt > {self.spec.macro_validity_h:.0f} h - verfallen"
        if action != macro.implied_action:
            return 1.0, (f"Macro {macro.signal_type} impliziert {macro.implied_action} - widerspricht {action}, "
                         "kein Upscaling")
        return self.spec.macro_multiplier, (f"Macro {macro.signal_type} ({macro.pivot_count} Schiffe) → Alpha × "
                                            f"{self.spec.macro_multiplier:g}")

    def _zero(self, signal: TradeSignal, reason: str) -> AlphaDecision:
        logger.info("Alpha-Vektor = 0 für Signal %s: %s", signal.signal_id, reason)
        return AlphaDecision(signal_id=signal.signal_id, actionable=False, reason=reason, gas_shock_prompt=0.0,
                             gas_shock_strip=0.0, components=self.components_for_shock(0.0, 0.0),
                             risk_gated=signal.risk_gated, min_margin_bps=self._margin)

    def explain(self, signal: TradeSignal, *, now: pd.Timestamp | None = None,
                macro: MacroSignal | None = None) -> AlphaDecision:
        """Route ``signal`` (decision time ``now``, else the signal's stamp); with ``now`` the signal must be stamped in
        ``[now − horizon, now]``. ``macro`` upscales a direction-consistent signal (see module docstring).

        Raises:
            RouterInputError: naive ``now``.
        """
        if signal.action == NEUTRAL:
            return self._zero(signal, "NEUTRAL-Signal (Hinweis / Rücknahme) trägt keinen Gasschock.")
        if signal.risk_gated:
            return self._zero(signal, "Signal ist risk-gated (STI-Defizit / STI unbekannt / Kill-Switch) - "
                                      "kein Equity-Exposure.")
        if signal.target_instrument not in self.spec.gas_instruments:
            return self._zero(signal, f"{signal.target_instrument} ist kein Gas-Hub - kein Equity-Mapping "
                                      "registriert (fail-closed).")
        signal_time = pd.Timestamp(signal.timestamp)
        if now is not None:
            if now.tzinfo is None:
                raise RouterInputError("now muss zeitzonenbehaftet sein (UTC).")
            age = now.tz_convert("UTC") - signal_time
            if age < pd.Timedelta(0):
                return self._zero(signal, f"Signal liegt {-age} in der Zukunft (Uhr / Parser) - verworfen.")
            if age > pd.Timedelta(hours=self.spec.signal_horizon_h):
                return self._zero(signal, f"Signal {age} alt > Horizont {self.spec.signal_horizon_h:.0f} h - "
                                          "Alpha verfallen.")
        reference = signal_time if now is None else now.tz_convert("UTC")
        prompt, strip = self.gas_shocks(signal.action, signal.confidence_score)
        multiplier, macro_note = self.macro_multiplier(signal.action, macro, reference)
        components = self.components_for_shock(prompt, strip)
        if multiplier != 1.0:
            components = tuple(c.scaled(multiplier) for c in components)
        translation = (f"{signal.action} {signal.target_instrument} · Konfidenz {signal.confidence_score:.2f} → "
                       f"Prompt {prompt * 100:+.2f} %, 12M-Strip {strip * 100:+.2f} % (Prior-Übersetzung)"
                       + (f" · {macro_note}" if macro_note else ""))
        pair = self.best_pair({c.ticker: c.total for c in components}, trade_date=reference)
        common: dict[str, Any] = {
            "signal_id": signal.signal_id, "gas_shock_prompt": prompt, "gas_shock_strip": strip, "pair": pair,
            "min_margin_bps": self._margin, "macro_multiplier": multiplier,
            "macro_signal_id": macro.signal_id if macro is not None and multiplier != 1.0 else None,
            "macro_note": macro_note, "pre_hurdle_components": components}
        if not pair.clears:
            if pair.cost is None:
                reason = "Signal blocked: no tradeable long/short pair (or a non-finite alpha)."
            else:
                reason = (f"Signal blocked: best net spread ({pair.net_edge_bps:.1f} bps = gross "
                          f"{pair.gross_spread_bps:.1f} − pair cost {pair.cost.total_bps:g} bps, {pair.long_ticker} "
                          f"long / {pair.short_ticker} short) is below the minimum margin of {self._margin:g} bps.")
            logger.info("Alpha-Vektor = 0 für Signal %s: %s", signal.signal_id, reason)
            return AlphaDecision(actionable=False, reason=reason + (f" ({macro_note})" if macro_note else ""),
                                 components=self.components_for_shock(0.0, 0.0), risk_gated=True, hurdle_blocked=True,
                                 **common)
        assert pair.cost is not None                                   # clears ⇒ a priced pair exists
        reason = (f"{translation} · bestes Paar {pair.long_ticker} long / {pair.short_ticker} short: Spread "
                  f"{pair.gross_spread_bps:.1f} − Kosten {pair.cost.total_bps:g} = {pair.net_edge_bps:+.1f} bps ≥ "
                  f"Marge {self._margin:g} bps")
        return AlphaDecision(actionable=True, reason=reason, components=components, **common)

    def generate_alpha_vector(self, signal: TradeSignal, *, now: pd.Timestamp | None = None,
                              macro: MacroSignal | None = None) -> dict[str, float]:
        """Ticker → alpha score (decimal expected return over the signal horizon) for ``signal``.

        A direction-consistent ``FLEET_PIVOT_EU`` multiplies the scores by 2.5; the best tradeable pair must then keep a
        net edge ≥ ``min_margin_bps`` after :meth:`calculate_pair_costs`, else the vector is zero (flat book). Zero as
        well if the signal is not actionable for another reason (see :meth:`explain`).
        """
        return self.explain(signal, now=now, macro=macro).alpha_vector()

    def full_confidence_pair(self, action: str, *, trade_date: pd.Timestamp | None = None,
                             with_macro: bool = False) -> PairEdge:
        """Best net pair of a BUY / SELL at confidence 1 (optionally macro-scaled).

        Raises:
            RouterInputError: NEUTRAL / unknown action.
        """
        prompt, strip = self.gas_shocks(action, 1.0)
        factor = self.spec.macro_multiplier if with_macro else 1.0
        alpha = {c.ticker: c.total * factor for c in self.components_for_shock(prompt, strip)}
        return self.best_pair(alpha, trade_date=trade_date)

    def break_even_confidence(self, action: str, *, trade_date: pd.Timestamp | None = None,
                              with_macro: bool = False) -> float | None:
        """Smallest confidence at which a BUY / SELL clears the pair-cost hurdle (``None`` = unreachable at 1.0).

        Every alpha is linear in the confidence for a given sign, so pair (i, j) clears at c iff
        c·S₁(i, j) ≥ cost(i, j) + margin: c* = min over tradeable pairs of (cost + margin) / S₁.

        Raises:
            RouterInputError: NEUTRAL / unknown action.
        """
        prompt, strip = self.gas_shocks(action, 1.0)
        factor = self.spec.macro_multiplier if with_macro else 1.0
        alpha = {c.ticker: c.total * factor for c in self.components_for_shock(prompt, strip)}
        sides = self.allowed_sides()
        best: float | None = None
        for long_ticker in alpha:
            for short_ticker in alpha:
                if long_ticker == short_ticker or not sides[long_ticker][0] or not sides[short_ticker][1]:
                    continue
                spread = BPS * (alpha[long_ticker] - alpha[short_ticker])
                if spread <= 0:
                    continue
                needed = self.calculate_pair_costs(long_ticker, short_ticker,
                                                   trade_date=trade_date).required_spread_bps / spread
                best = needed if best is None else min(best, needed)
        return best if best is not None and best <= 1.0 else None


def hypothetical_signal(action: str, confidence: float, *, instrument: str = INSTRUMENT_TTF,
                        timestamp: pd.Timestamp | None = None) -> TradeSignal:
    """A labelled *what-if* signal (dashboard scenario, CLI) - never written to the signal log.

    The trigger is the one that can emit such a gas signal (SELL: AIS discrepancy, BUY: REMIT gas-supply outage);
    ``event_ref`` is ``"scenario"`` and the reasoning says so.

    Raises:
        RouterInputError: action other than BUY / SELL.
        SignalInputError: invalid confidence / instrument (``TradeSignal`` validation).
    """
    if action not in (BUY, SELL):
        raise RouterInputError(f"Szenario-Aktion {action!r}: nur BUY / SELL.")
    stamp = pd.Timestamp.now(tz="UTC") if timestamp is None else timestamp
    return TradeSignal(timestamp=iso_utc(stamp), target_instrument=instrument, action=BUY if action == BUY else SELL,
                       volume_mwh=0.0, confidence_score=confidence,
                       trigger_source=TRIGGER_REMIT if action == BUY else TRIGGER_AIS,
                       reasoning="Hypothetisches Szenario (what-if) - kein Engine-Signal.", risk_gated=False,
                       event_ref="scenario")


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def _print_frame(frame: pd.DataFrame) -> None:
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(frame.to_string(index=False))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--show", action="store_true", help="Universum und Profile ausgeben")
    group.add_argument("--alpha", nargs=2, metavar=("ACTION", "CONFIDENCE"), help="Alpha eines What-if-TTF-Signals")
    group.add_argument("--pair-costs", nargs=2, metavar=("LONG", "SHORT"), help="Kosten eines Long/Short-Round-Trips")
    group.add_argument("--verify-spec", action="store_true", help="Exit 5, wenn der Freeze gebrochen ist")
    parser.add_argument("--macro", action="store_true", help="What-if FLEET_PIVOT_EU (3 Schiffe) anwenden")
    parser.add_argument("--slippage-bps", type=float, default=None,
                        help=f"What-if-Slippage je Bein (eingefroren {ROUTER_SPEC.base_slippage_bps_per_leg:g} bps)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        router = FundamentalEquityRouter(slippage_bps_per_leg=args.slippage_bps)
    except RouterInputError as exc:
        logger.error("❌ %s", exc)
        return EXIT_USAGE
    if args.verify_spec:
        problems = verify_spec()
        for problem in problems:
            print(f"❌ {problem}")
        if not problems:
            print(f"✅ {ROUTER_SPEC.version} intakt ({ROUTER_SPEC.sha256()[:12]}…, "
                  f"Priors {priors_sha256(ROUTER_SPEC)[:12]}…)")
        return EXIT_SPEC if problems else EXIT_OK
    if args.show:
        _print_frame(router.profile_frame().drop(columns=["note"]))
        return EXIT_OK
    if args.pair_costs:
        try:
            print(router.calculate_pair_costs(str(args.pair_costs[0]), str(args.pair_costs[1])).describe())
        except RouterInputError as exc:
            logger.error("❌ %s", exc)
            return EXIT_USAGE
        return EXIT_OK
    action, confidence = str(args.alpha[0]).upper(), float(args.alpha[1])
    now = pd.Timestamp.now(tz="UTC")
    macro = hypothetical_fleet_pivot(now) if args.macro else None
    decision = router.explain(hypothetical_signal(action, confidence, timestamp=now), now=now, macro=macro)
    print(("⛔ " if decision.hurdle_blocked else "") + decision.reason)
    rows: list[Mapping[str, object]] = [
        {"ticker": c.ticker, "IS_rev_bps": BPS * c.is_revenue, "IS_cogs_bps": BPS * c.is_cogs,
         "BS_inv_bps": BPS * c.bs_inventory, "CF_coll_bps": BPS * c.cf_collateral, "alpha_bps": BPS * c.total}
        for c in (decision.pre_hurdle_components or decision.components)]
    _print_frame(pd.DataFrame(rows).round(2))
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
