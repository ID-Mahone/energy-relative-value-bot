"""Transaction taxes on share purchases for the daily research path (rule changes #11 and #14).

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
IT_FTT   Imposta sulle transazioni finanziarie (#14; L. 228/2012 art. 1 c. 491-500,
         GU 2012-12-29) on transfers of shares of Italian companies. On-exchange rate
         (regulated markets/MTFs - every fill here is an exchange close): 0.12 % from
         2013-03-01, 0.1 % from 2014-01-01 and 0.2 % from 2026-01-01 (Legge di
         bilancio 2026, L. 199/2025 art. 1 c. 28-30, GU 2025-12-30; OTC 0.2 → 0.4 %).
         The transfer is dated at settlement (data di regolamento), so with T+2 the
         purchases traded from 2025-12-30 pay 0.2 %. Every ``.MI`` ticker - all are
         Italian issuers (tested); the exemption for an average market cap < 500 m EUR
         (annual MEF list) is not modelled - it could only lower the tax of a small
         cap (ASC.MI, a candidate outside the universe).
FR_FTT   Taxe sur les transactions financières (#14; art. 235 ter ZD CGI) on
         acquisitions of shares of French companies with a market cap > 1 bn EUR on
         1 December of the previous year: 0.2 % from 2012-08-01, 0.3 % from 2017-01-01
         (LF 2017, loi n° 2016-1917, JO 2016-12-30), 0.4 % from 2025-04-01 (LF 2025,
         loi n° 2025-127 art. 98, JO 2025-02-15). Taxable event = transfer of ownership
         = settlement date (règlement-livraison, BOFiP BOI-TCA-FIN-10-30 §50), so with
         T+2 the purchases traded from Friday 2025-03-28 pay 0.4 % (last 0.3 % trade
         date 2025-03-27). Every ``.PA`` ticker - ENGI.PA and the candidates VIE.PA,
         RUI.PA, all French issuers above 1 bn EUR (tested: French country code).
         The 2012/2013 boundaries of IT/FR predate every data window (EU settlement
         was T+3 until 2014-10-06; the model uses T+2 throughout).

Purchases per round trip: the long leg is bought at entry, the short leg is bought
back (covered) at exit, so every leg is purchased exactly once per round trip. Sales
(long exit, short entry) are untaxed; securities lending is exempt.

Timing: the engines apply the rate in force on the fill date (settlement-date accrual).
The scanner prices a pair at the highest rate in force over its trading horizon
after the scan window, counting only taxes already enacted (``announced``) by the
window end - no look-ahead on tax law. A rate change is a pair of rules with the same
name: the old rate ends (``until``) on the first settlement date of the new one, which
carries its own ``announced`` date; the old rule's ``until_announced`` = that date, so
before the successor is enacted the old rate is believed to continue (an ``until`` is
not known before it is enacted either). A step up therefore counts only once enacted,
and the old rate never drops out of a horizon early: a refit on
2024-12-31 prices FR at 0.3 % (0.4 % published 2025-02-15) and IT at 0.1 %, a refit on
2025-12-31 prices FR at 0.4 % and IT at 0.2 % (L. 199/2025 published 2025-12-30).

Dev window 2014-2019 (#14): the IT FTT (0.1 %) and the FR FTT (0.2 %, 0.3 % from 2017)
were in force. They touch only pairs with a ``.MI``/``.PA`` leg; the Iberian core pairs
of runs 5b-7 (EDP.LS/NTGY.MC, ENG.MC/RED.MC) have none, so their trades and PnL are
unchanged. Reproductions of runs 1-5 (run 4 traded EDP.LS/ENEL.MI) use ``TAX_MODEL_11``,
the registry of rule changes #11-#13 (ES FTT, UK SDRT).

Not modelled: intraday netting (IT/FR tax the net daily purchase balance per
instrument; the engines place one order per leg and day, so nothing nets), OTC rates,
the market-cap exemptions above, and the Belgian TOB (levied by the investor's
residence / the intermediary's location, not by the issuer - ELI.BR untaxed for this
book). Portugal levies no FTT on exchange trades (EDP.LS, EDPR.LS, RENE.LS untaxed).
The hourly live engine (``hourly_job``, IBE.MC in ``TOP_EU_TICKERS``) prices no FTT
(outside the daily research path).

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
        until_announced: Date the end (``until``) became known, e.g. the enactment of a successor
            rate; before it the rule is believed to run on (``known_at`` pricing). ``None`` = known
            with the rule itself.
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
    until_announced: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.rate) and 0.0 <= self.rate < 0.05):
            raise ValueError(f"{self.name}: Steuersatz {self.rate} außerhalb [0, 5 %).")
        if self.announced > self.in_force:
            raise ValueError(f"{self.name}: announced {self.announced.date()} nach in_force {self.in_force.date()}.")
        if self.until is not None and self.until <= self.in_force:
            raise ValueError(f"{self.name}: until muss nach in_force liegen.")
        if self.until_announced is not None and (self.until is None or self.until_announced > self.until):
            raise ValueError(f"{self.name}: until_announced braucht ein until und darf nicht danach liegen.")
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

    def end_known(self, known_at: pd.Timestamp | None = None) -> bool:
        """True if the end ``until`` counts: always for exact pricing, at ``known_at`` only once enacted."""
        if self.until is None:
            return False
        return known_at is None or self.until_announced is None or self.until_announced <= pd.Timestamp(known_at)

    def in_force_on(self, trade_date: pd.Timestamp, known_at: pd.Timestamp | None = None) -> bool:
        """True if a trade on ``trade_date`` settles inside the legal window (as known at ``known_at``)."""
        settle = self.settlement_date(trade_date)
        return settle >= self.in_force and (not self.end_known(known_at) or settle < self.until)

    def applies(self, ticker: str, trade_date: pd.Timestamp, known_at: pd.Timestamp | None = None) -> bool:
        """True if a purchase of ``ticker`` on ``trade_date`` is taxed by this rule (as known at ``known_at``)."""
        return self.covers(ticker) and self.in_force_on(trade_date, known_at)


@dataclass(frozen=True, slots=True)
class TransactionTaxModel:
    """Registry of purchase taxes; rates of simultaneously applicable rules add up."""

    rules: tuple[TransactionTaxRule, ...] = ()

    def purchase_rate(self, ticker: str, trade_date: pd.Timestamp, *, known_at: pd.Timestamp | None = None) -> float:
        """Tax rate on a purchase of ``ticker`` filled on ``trade_date``.

        Args:
            known_at: If given, only rules enacted (``announced``) on or before this date count, and a
                rule's end counts only once enacted (``until_announced``).
        """
        trade_date = pd.Timestamp(trade_date)
        return float(sum(rule.rate for rule in self.rules
                         if (known_at is None or rule.announced <= pd.Timestamp(known_at))
                         and rule.applies(ticker, trade_date, known_at)))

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

    def covers(self, ticker: str) -> bool:
        """True if at least one rule of the registry applies to ``ticker`` at some date."""
        return any(rule.covers(ticker) for rule in self.rules)

    def describe(self) -> list[dict[str, Any]]:
        """JSON-serialisable description of the registry (for reports)."""
        return [{"name": r.name, "rate": r.rate, "in_force": str(r.in_force.date()), "announced": str(r.announced.date()),
                 "until": None if r.until is None else str(r.until.date()),
                 "until_announced": None if r.until_announced is None else str(r.until_announced.date()),
                 "settlement_lag_bdays": r.settlement_lag_bdays, "tickers": sorted(r.tickers),
                 "ticker_suffix": r.ticker_suffix} for r in self.rules]

    def taxed_tickers(self, tickers: Iterable[str]) -> dict[str, list[str]]:
        """Ticker → names of the taxes that cover it, each name once (rate steps share a name)."""
        return {t: list(dict.fromkeys(r.name for r in self.rules if r.covers(t))) for t in tickers}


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
# Registry (rule change #11, 2026-09-27; IT/FR FTT added in rule change #14)
# ---------------------------------------------------------------------------
ES_FTT_RATE: Final[float] = 0.002
UK_SDRT_RATE: Final[float] = 0.005
IT_FTT_RATE_2013: Final[float] = 0.0012        # on-exchange, 2013 only (L. 228/2012 c. 500)
IT_FTT_RATE: Final[float] = 0.001              # on-exchange 2014-2025 (c. 491: 0.2 %, halved on-exchange)
IT_FTT_RATE_2026: Final[float] = 0.002         # on-exchange from 2026-01-01 (L. 199/2025)
FR_FTT_RATE_2012: Final[float] = 0.002         # 2012-08-01 → 2016-12-31
FR_FTT_RATE: Final[float] = 0.003              # 2017-01-01 → 2025-03-31 (settlement dates)
FR_FTT_RATE_2025: Final[float] = 0.004         # from 2025-04-01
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


# Italy (#14): suffix rule on ``.MI``; the transfer is dated at settlement (T+2).
IT_FTT_2013: Final[TransactionTaxRule] = TransactionTaxRule(
    name="IT_FTT", rate=IT_FTT_RATE_2013, in_force=pd.Timestamp("2013-03-01"), announced=pd.Timestamp("2012-12-29"),
    until=pd.Timestamp("2014-01-01"), settlement_lag_bdays=T_PLUS_2, ticker_suffix=".MI",
    until_announced=pd.Timestamp("2012-12-29"),                 # the 2013 rate was temporary by the same law
)
IT_FTT: Final[TransactionTaxRule] = TransactionTaxRule(
    name="IT_FTT", rate=IT_FTT_RATE, in_force=pd.Timestamp("2014-01-01"), announced=pd.Timestamp("2012-12-29"),
    until=pd.Timestamp("2026-01-01"), settlement_lag_bdays=T_PLUS_2, ticker_suffix=".MI",
    until_announced=pd.Timestamp("2025-12-30"),                 # successor enacted by L. 199/2025
)
IT_FTT_2026: Final[TransactionTaxRule] = TransactionTaxRule(
    name="IT_FTT", rate=IT_FTT_RATE_2026, in_force=pd.Timestamp("2026-01-01"), announced=pd.Timestamp("2025-12-30"),
    settlement_lag_bdays=T_PLUS_2, ticker_suffix=".MI",
)
# France (#14): suffix rule on ``.PA``; taxable event = settlement (inscription en compte, T+2).
FR_FTT_2012: Final[TransactionTaxRule] = TransactionTaxRule(
    name="FR_FTT", rate=FR_FTT_RATE_2012, in_force=pd.Timestamp("2012-08-01"), announced=pd.Timestamp("2012-03-15"),
    until=pd.Timestamp("2017-01-01"), settlement_lag_bdays=T_PLUS_2, ticker_suffix=".PA",
    until_announced=pd.Timestamp("2016-12-30"),                 # successor enacted by LF 2017
)
FR_FTT: Final[TransactionTaxRule] = TransactionTaxRule(
    name="FR_FTT", rate=FR_FTT_RATE, in_force=pd.Timestamp("2017-01-01"), announced=pd.Timestamp("2016-12-30"),
    until=pd.Timestamp("2025-04-01"), settlement_lag_bdays=T_PLUS_2, ticker_suffix=".PA",
    until_announced=pd.Timestamp("2025-02-15"),                 # successor enacted by LF 2025
)
FR_FTT_2025: Final[TransactionTaxRule] = TransactionTaxRule(
    name="FR_FTT", rate=FR_FTT_RATE_2025, in_force=pd.Timestamp("2025-04-01"), announced=pd.Timestamp("2025-02-15"),
    settlement_lag_bdays=T_PLUS_2, ticker_suffix=".PA",
)
IT_FTT_RULES: Final[tuple[TransactionTaxRule, ...]] = (IT_FTT_2013, IT_FTT, IT_FTT_2026)
FR_FTT_RULES: Final[tuple[TransactionTaxRule, ...]] = (FR_FTT_2012, FR_FTT, FR_FTT_2025)

# Registry of rule changes #11-#13 (ES FTT, UK SDRT): reproductions of runs 1-7 and of the #11-#13 reports.
TAX_MODEL_11: Final[TransactionTaxModel] = TransactionTaxModel((ES_FTT, ES_FTT_FERROVIAL, UK_SDRT))
# Default since rule change #14 (final cost lock before the holdout trial): + IT FTT, FR FTT.
DEFAULT_TAX_MODEL: Final[TransactionTaxModel] = TransactionTaxModel(TAX_MODEL_11.rules + IT_FTT_RULES + FR_FTT_RULES)
NO_TAX_MODEL: Final[TransactionTaxModel] = TransactionTaxModel(())

# Countries (``UniverseMember.country``) whose exchange purchases of domestic shares carry a purchase tax. A member of
# such a country that no rule of the engine's model covers is under-costed (holdout report and pre-flight count it).
PURCHASE_TAX_COUNTRIES: Final[frozenset[str]] = frozenset({"ES", "FR", "GB", "IT"})
