"""Transaction taxes on share purchases for the daily research path (rule change #11).

Single source of truth for financial transaction taxes (FTT) and stamp duties of the
daily path. Used by

* the net-return hurdle of scanner stage 6 (:mod:`src.analysis.daily_scanner`) and
* the booked trade costs of the daily engines (:mod:`src.signals.zscore_engine`,
  :mod:`src.portfolio.portfolio_engine`),

so that the stage-6 hurdle and the simulated PnL price the same taxes.

Scope (ticker- and date-exact)
------------------------------
ES_FTT   Impuesto sobre las Transacciones Financieras (Ley 5/2020, BOE 2020-10-16):
         0.2 % on acquisitions of shares of Spanish companies with a market cap
         > 1 bn EUR on 1 December of the previous year (annual AEAT list). In force
         2021-01-16. The tax accrues at settlement (registration in favour of the
         buyer), so with T+2 settlement trades from Thursday 2021-01-14 are taxed.
         Tickers: NTGY.MC, ENG.MC, RED.MC, ELE.MC, IBE.MC, SLR.MC (all on the AEAT
         lists 2021, 2025 and 2026; 2022-2024 not checked name by name, market caps
         > 1 bn EUR throughout) and FER.MC until 2023-06-16 (Ferrovial moved its
         seat to the Netherlands; off the list since 2024). In the dev window
         2014-2019 the rate is 0, in the holdout and live it is active.
UK_SDRT  Stamp Duty Reserve Tax: 0.5 % on purchases of shares of UK companies,
         every ``.L`` ticker of the universe (all UK-incorporated), in force since
         1986-10-27, i.e. over the whole dev window.

Purchases per round trip: the long leg is bought at entry, the short leg is bought
back (covered) at exit, so every leg is purchased exactly once per round trip. Sales
(long exit, short entry) are untaxed; securities lending is exempt.

Timing: the engines apply the rate in force on the fill date (settlement-date accrual).
The scanner prices a pair at the highest rate in force over its trading horizon
after the scan window, counting only taxes already enacted (``announced``) by the
window end - no look-ahead on tax law.

Known gaps (not modelled, DOCUMENTATION.md §4d #11): French FTT (0.3 % 2017-2025,
0.4 % since 2025-04-01) and Italian FTT (0.1 % on-exchange since 2013-03-01, doubled
from 2026). Both were in force in the dev window and touch IT/FR pairs; activating them
changes reproductions of runs 1-4 and is a separate rule change. Portugal levies no
FTT on exchange trades (EDP.LS, EDPR.LS, RENE.LS untaxed).

US sleeve (#12): no transfer tax on US exchange trades, so the model charges nothing on
NEE, SO, DUK, AEP, SRE, D, EXC, XEL, PEG, ED, WEC. Not modelled: the SEC Section 31 fee
and the FINRA TAF on sales (≈ 0.2 bps of the sold notional, < 0.5 EUR per 10 000 EUR round
trip - two orders of magnitude below the commission of 4 × 2.50 EUR).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Final

import pandas as pd
from pandas.tseries.offsets import BDay

# Candidate trade dates around every rule boundary are evaluated when a horizon is
# priced (a settlement lag moves the effective trade date by a few business days).
_BOUNDARY_PROBE_DAYS: Final[int] = 7


@dataclass(frozen=True, slots=True)
class TransactionTaxRule:
    """One purchase tax: rate, legal window, enactment date and the tickers it applies to.

    Attributes:
        name: Identifier (e.g. ``"ES_FTT"``).
        rate: Tax rate on the purchased notional (decimal, 0.002 = 0.2 %).
        in_force: First settlement date on which the tax accrues.
        announced: Date the tax was enacted/published (known from then on).
        until: First settlement date on which it no longer accrues (exclusive), or ``None``.
        settlement_lag_bdays: Business days from trade to settlement (accrual at settlement).
        tickers: Explicit tickers.
        ticker_suffix: Every ticker ending in this suffix (e.g. ``".L"``).
    """

    name: str
    rate: float
    in_force: pd.Timestamp
    announced: pd.Timestamp
    until: pd.Timestamp | None = None
    settlement_lag_bdays: int = 0
    tickers: frozenset[str] = field(default_factory=frozenset)
    ticker_suffix: str | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.rate) and 0.0 <= self.rate < 0.05):
            raise ValueError(f"{self.name}: Steuersatz {self.rate} außerhalb [0, 5 %).")
        if self.announced > self.in_force:
            raise ValueError(f"{self.name}: announced {self.announced.date()} nach in_force {self.in_force.date()}.")
        if self.until is not None and self.until <= self.in_force:
            raise ValueError(f"{self.name}: until muss nach in_force liegen.")
        if self.settlement_lag_bdays < 0:
            raise ValueError(f"{self.name}: negative Settlement-Frist.")
        if not self.tickers and not self.ticker_suffix:
            raise ValueError(f"{self.name}: weder Ticker noch Suffix angegeben.")

    def covers(self, ticker: str) -> bool:
        """True if the rule applies to ``ticker`` (explicit list or suffix)."""
        return ticker in self.tickers or (self.ticker_suffix is not None and ticker.endswith(self.ticker_suffix))

    def settlement_date(self, trade_date: pd.Timestamp) -> pd.Timestamp:
        """Settlement date of a trade (business-day lag, no exchange holidays)."""
        trade_date = pd.Timestamp(trade_date).normalize()
        return trade_date + BDay(self.settlement_lag_bdays) if self.settlement_lag_bdays else trade_date

    def in_force_on(self, trade_date: pd.Timestamp) -> bool:
        """True if a trade on ``trade_date`` settles inside the legal window."""
        settle = self.settlement_date(trade_date)
        return settle >= self.in_force and (self.until is None or settle < self.until)

    def applies(self, ticker: str, trade_date: pd.Timestamp) -> bool:
        """True if a purchase of ``ticker`` on ``trade_date`` is taxed by this rule."""
        return self.covers(ticker) and self.in_force_on(trade_date)


@dataclass(frozen=True, slots=True)
class TransactionTaxModel:
    """Registry of purchase taxes; rates of simultaneously applicable rules add up."""

    rules: tuple[TransactionTaxRule, ...] = ()

    def purchase_rate(self, ticker: str, trade_date: pd.Timestamp, *, known_at: pd.Timestamp | None = None) -> float:
        """Tax rate on a purchase of ``ticker`` filled on ``trade_date``.

        Args:
            known_at: If given, only rules enacted (``announced``) on or before this date count.
        """
        trade_date = pd.Timestamp(trade_date)
        return float(sum(rule.rate for rule in self.rules
                         if (known_at is None or rule.announced <= pd.Timestamp(known_at))
                         and rule.applies(ticker, trade_date)))

    def max_purchase_rate(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp, *,
                          known_at: pd.Timestamp | None = None) -> float:
        """Highest purchase rate of ``ticker`` for trade dates in [start, end].

        Rates are piecewise constant in the trade date and change only near rule
        boundaries, so ``start`` plus a few days around every boundary inside the
        horizon are evaluated exactly.

        Raises:
            ValueError: if ``end`` < ``start``.
        """
        start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        if end < start:
            raise ValueError(f"Leerer Horizont {start.date()} → {end.date()}.")
        probes: set[pd.Timestamp] = {start, end}
        for rule in self.rules:
            if not rule.covers(ticker):
                continue
            for boundary in (rule.in_force, rule.until):
                if boundary is None:
                    continue
                for offset in range(-_BOUNDARY_PROBE_DAYS, _BOUNDARY_PROBE_DAYS + 1):
                    day = boundary.normalize() + pd.Timedelta(days=offset)
                    if start <= day <= end:
                        probes.add(day)
        return max(self.purchase_rate(ticker, day, known_at=known_at) for day in probes)

    def order_tax_eur(self, ticker: str, order_notional_eur: float, trade_date: pd.Timestamp) -> float:
        """Tax on one order: ``order_notional_eur`` > 0 is a purchase (taxed), < 0 a sale (untaxed)."""
        if not order_notional_eur > 0:
            return 0.0
        return order_notional_eur * self.purchase_rate(ticker, trade_date)

    def describe(self) -> list[dict[str, Any]]:
        """JSON-serialisable description of the registry (for reports)."""
        return [{"name": r.name, "rate": r.rate, "in_force": str(r.in_force.date()), "announced": str(r.announced.date()),
                 "until": None if r.until is None else str(r.until.date()),
                 "settlement_lag_bdays": r.settlement_lag_bdays, "tickers": sorted(r.tickers),
                 "ticker_suffix": r.ticker_suffix} for r in self.rules]

    def taxed_tickers(self, tickers: Iterable[str]) -> dict[str, list[str]]:
        """Ticker → names of the rules that cover it (for reports and consistency checks)."""
        return {t: [r.name for r in self.rules if r.covers(t)] for t in tickers}


def round_trip_tax_bps(model: TransactionTaxModel, dependent: str, hedge_leg: str, beta: float,
                       start: pd.Timestamp, end: pd.Timestamp, *, known_at: pd.Timestamp | None = None) -> float:
    """Purchase taxes of one β-neutral round trip in bps of gross exposure G.

    Legs N_dep = G/(1+|β|), N_hedge = |β|·G/(1+|β|); each leg is bought once per
    round trip (long leg at entry, short leg at the cover), whatever the direction,
    so the tax is 1e4·(r_dep + |β|·r_hedge)/(1+|β|) with the highest rates of the
    horizon [start, end] (price drift over the holding period ignored).
    """
    b = abs(beta)
    r_dep = model.max_purchase_rate(dependent, start, end, known_at=known_at)
    r_hedge = model.max_purchase_rate(hedge_leg, start, end, known_at=known_at)
    return 1e4 * (r_dep + b * r_hedge) / (1.0 + b)


# ---------------------------------------------------------------------------
# Registry (rule change #11, 2026-09-27)
# ---------------------------------------------------------------------------
ES_FTT_RATE: Final[float] = 0.002
UK_SDRT_RATE: Final[float] = 0.005
T_PLUS_2: Final[int] = 2

ES_FTT_TICKERS: Final[frozenset[str]] = frozenset({"NTGY.MC", "ENG.MC", "RED.MC", "ELE.MC", "IBE.MC", "SLR.MC"})

ES_FTT: Final[TransactionTaxRule] = TransactionTaxRule(
    name="ES_FTT", rate=ES_FTT_RATE, in_force=pd.Timestamp("2021-01-16"), announced=pd.Timestamp("2020-10-16"),
    settlement_lag_bdays=T_PLUS_2, tickers=ES_FTT_TICKERS,
)
ES_FTT_FERROVIAL: Final[TransactionTaxRule] = TransactionTaxRule(
    name="ES_FTT", rate=ES_FTT_RATE, in_force=pd.Timestamp("2021-01-16"), announced=pd.Timestamp("2020-10-16"),
    until=pd.Timestamp("2023-06-16"), settlement_lag_bdays=T_PLUS_2, tickers=frozenset({"FER.MC"}),
)
UK_SDRT: Final[TransactionTaxRule] = TransactionTaxRule(
    name="UK_SDRT", rate=UK_SDRT_RATE, in_force=pd.Timestamp("1986-10-27"), announced=pd.Timestamp("1986-03-18"),
    ticker_suffix=".L",
)

DEFAULT_TAX_MODEL: Final[TransactionTaxModel] = TransactionTaxModel((ES_FTT, ES_FTT_FERROVIAL, UK_SDRT))
NO_TAX_MODEL: Final[TransactionTaxModel] = TransactionTaxModel(())
