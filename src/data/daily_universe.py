"""Daily research path: utility universe and pre-registered protocol windows.

Research-only definitions (not part of the live configuration). Every value in
this module is fixed *before* the data are inspected and must not be tuned on
the holdout window (see ``claude/daily_research_plan.md`` in the project docs).

Windows
-------
DEV      2014-01-01 → 2019-12-31  universe, selection rules, features, inner walk-forward
HOLDOUT  2020-01-01 → today       touched exactly once per registered DSR trial

Sleeves (rule change #11, path B)
---------------------------------
``EU_UTILITY_UNIVERSE``    25 EUR names in 3 economic groups (runs 1-5b, unchanged).
``UK_UTILITY_UNIVERSE``    CNA.L, NG.L, SSE.L - one currency-homogeneous group
                           ``uk_utilities`` (GBP, Yahoo quotes in GBp = pence).
``DAILY_RESEARCH_UNIVERSE`` = EUR + UK sleeve; default of fetcher, scanner, diagnostics
                           and inner walk-forward since #11.
Pairs never cross currencies (the spread ln P_A - β·ln P_B is only FX-free inside
one currency); the scanner runs Benjamini-Hochberg per currency sleeve, so adding a
sleeve cannot change the selection of another one.

``EXTENSION_CANDIDATES`` are *not* part of the research universe: further
EUR/GBP/USD utilities whose data availability 2014-2019 is checked with
``src.data.universe_availability`` against ``INCLUSION_RULE`` (stage-0 criteria
only; no price, return or pair statistic is computed or shown). Adding any of them
is its own rule change, committed before the first scan of the new names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import pandas as pd

DEV_START: Final[pd.Timestamp] = pd.Timestamp("2014-01-01")
DEV_END: Final[pd.Timestamp] = pd.Timestamp("2019-12-31")
HOLDOUT_START: Final[pd.Timestamp] = pd.Timestamp("2020-01-01")
INNER_VALIDATION_YEARS: Final[tuple[int, ...]] = (2017, 2018, 2019)
DOWNLOAD_START: Final[str] = "2014-01-01"


# Yahoo quote unit → (ISO currency, factor from quote unit to currency units).
# LSE equities are quoted in GBp (pence): 1 GBp = 0.01 GBP.
QUOTE_UNITS: Final[dict[str, tuple[str, float]]] = {
    "EUR": ("EUR", 1.0), "GBp": ("GBP", 0.01), "GBP": ("GBP", 1.0), "USD": ("USD", 1.0),
}

# Stage-0 liquidity screen only (median traded value ≥ 2 m EUR): static, deliberately conservative
# conversion = the lowest EUR value of one currency unit over the dev window 2014-2019, rounded down
# (EUR/GBP peaked at ≈ 0.93 in 2017/2019 → 1 GBP ≥ 1.07 EUR; EUR/USD peaked at ≈ 1.40 in 2014 →
# 1 USD ≥ 0.71 EUR). It can only understate the traded value of non-EUR names. PnL is not translated:
# the engines book local returns on EUR notionals (FX-hedged book, DOCUMENTATION.md §4d path B).
STAGE0_FX_TO_EUR: Final[dict[str, float]] = {"EUR": 1.0, "GBP": 1.07, "USD": 0.71}


@dataclass(frozen=True, slots=True)
class UniverseMember:
    """One candidate instrument of the daily research universe.

    Attributes:
        currency: ISO currency of the listing (pairs never cross currencies).
        quote_currency: Unit of Yahoo's prices (``"GBp"`` for LSE shares); checked
            against the metadata Yahoo reports at download time.
    """

    ticker: str
    name: str
    country: str
    group: str
    currency: str = "EUR"
    note: str = ""
    quote_currency: str = "EUR"

    def __post_init__(self) -> None:
        if self.quote_currency not in QUOTE_UNITS:
            raise ValueError(f"{self.ticker}: unbekannte Quote-Einheit {self.quote_currency!r}.")
        if QUOTE_UNITS[self.quote_currency][0] != self.currency:
            raise ValueError(f"{self.ticker}: Quote-Einheit {self.quote_currency} passt nicht zu {self.currency}.")
        if self.currency not in STAGE0_FX_TO_EUR:
            raise ValueError(f"{self.ticker}: kein Stage-0-Umrechnungskurs für {self.currency}.")

    @property
    def traded_value_to_eur(self) -> float:
        """Factor from Yahoo's close × volume (quote units) to EUR for the stage-0 liquidity screen."""
        return QUOTE_UNITS[self.quote_currency][1] * STAGE0_FX_TO_EUR[self.currency]


GROUP_INTEGRATED: Final[str] = "integrated"
GROUP_NETWORKS: Final[str] = "networks"
GROUP_RENEWABLES: Final[str] = "renewables"
GROUP_UK: Final[str] = "uk_utilities"

# Phase 1 / EUR sleeve: EUR-denominated names only (no FX translation needed). Yahoo symbols
# and history lengths are validated by the fetcher/scanner, never assumed.
EU_UTILITY_UNIVERSE: Final[tuple[UniverseMember, ...]] = (
    # Integrated utilities / generation
    UniverseMember("RWE.DE", "RWE", "DE", GROUP_INTEGRATED, note="Asset-Tausch mit E.ON 2019/20"),
    UniverseMember("EOAN.DE", "E.ON", "DE", GROUP_INTEGRATED, note="seit 2019/20 Netze/Vertrieb (Strukturbruch)"),
    UniverseMember("ENGI.PA", "Engie", "FR", GROUP_INTEGRATED),
    UniverseMember("IBE.MC", "Iberdrola", "ES", GROUP_INTEGRATED),
    UniverseMember("ENEL.MI", "Enel", "IT", GROUP_INTEGRATED),
    UniverseMember("EDP.LS", "EDP", "PT", GROUP_INTEGRATED),
    UniverseMember("VER.VI", "Verbund", "AT", GROUP_INTEGRATED),
    UniverseMember("FORTUM.HE", "Fortum", "FI", GROUP_INTEGRATED, note="Uniper-Abschreibung 2022"),
    UniverseMember("ELE.MC", "Endesa", "ES", GROUP_INTEGRATED),
    UniverseMember("NTGY.MC", "Naturgy", "ES", GROUP_INTEGRATED, note="vormals Gas Natural - Historie prüfen"),
    UniverseMember("A2A.MI", "A2A", "IT", GROUP_INTEGRATED),
    UniverseMember("IRE.MI", "Iren", "IT", GROUP_INTEGRATED),
    UniverseMember("ACE.MI", "Acea", "IT", GROUP_INTEGRATED),
    UniverseMember("HER.MI", "Hera", "IT", GROUP_INTEGRATED),
    UniverseMember("EVN.VI", "EVN", "AT", GROUP_INTEGRATED, note="geringe Liquidität"),
    # Regulated networks (power / gas grids)
    UniverseMember("TRN.MI", "Terna", "IT", GROUP_NETWORKS),
    UniverseMember("SRG.MI", "Snam", "IT", GROUP_NETWORKS),
    UniverseMember("RED.MC", "Redeia", "ES", GROUP_NETWORKS, note="vormals REE.MC - Historie prüfen"),
    UniverseMember("ENG.MC", "Enagás", "ES", GROUP_NETWORKS),
    UniverseMember("ELI.BR", "Elia", "BE", GROUP_NETWORKS),
    UniverseMember("RENE.LS", "REN", "PT", GROUP_NETWORKS, note="geringe Liquidität"),
    UniverseMember("IG.MI", "Italgas", "IT", GROUP_NETWORKS, note="Listing Nov. 2016"),
    # Renewables
    UniverseMember("EDPR.LS", "EDP Renováveis", "PT", GROUP_RENEWABLES),
    UniverseMember("ERG.MI", "ERG", "IT", GROUP_RENEWABLES),
    UniverseMember("SLR.MC", "Solaria", "ES", GROUP_RENEWABLES, note="Small Cap 2014"),
)

# Documented survivorship exclusions (not downloadable / structurally broken).
SURVIVORSHIP_EXCLUSIONS: Final[dict[str, str]] = {
    "EDF.PA": "Delisting 2023 (Verstaatlichung) - keine Yahoo-Historie mehr",
    "IGY.DE": "Innogy: Squeeze-out 2020",
    "UN01.DE": "Uniper: Verstaatlichung 2022 (99 % Staatsbesitz, Strukturbruch)",
}


# Rule change #11 (2026-09-27, path B): UK sleeve, fixed before any data contact with these names.
# One group per currency sleeve (3 names cannot be split by business model). Structural notes for the
# holdout: National Grid sold Cadent (2017/2022), bought WPD (2021) and ran a rights issue (06/2024 -
# check the split/rights adjustment); Centrica suspended its dividend 2020.
UK_UTILITY_UNIVERSE: Final[tuple[UniverseMember, ...]] = (
    UniverseMember("CNA.L", "Centrica", "GB", GROUP_UK, currency="GBP", quote_currency="GBp"),
    UniverseMember("NG.L", "National Grid", "GB", GROUP_UK, currency="GBP", quote_currency="GBp",
                   note="Cadent-Verkauf 2017/22, WPD-Kauf 2021, Bezugsrecht 06/2024"),
    UniverseMember("SSE.L", "SSE", "GB", GROUP_UK, currency="GBP", quote_currency="GBp",
                   note="Verkauf SSE Energy Services 2020"),
)

# Default universe of the daily research path since #11 (EUR sleeve first: the order fixes pair orientation).
DAILY_RESEARCH_UNIVERSE: Final[tuple[UniverseMember, ...]] = EU_UTILITY_UNIVERSE + UK_UTILITY_UNIVERSE

# Inclusion rule for extension candidates (stage-0 criteria of the frozen scanner, applied to 2014-2019 only).
INCLUSION_RULE: Final[str] = (
    "Yahoo history in the listing currency with the declared quote unit; first live bar ≤ 2014-01-11 "
    "(scanner max_start_lag_days = 10); coverage ≥ 95 % of the sleeve calendar (days on which ≥ 50 % of the "
    "sleeve's candidates printed) 2014-2019; median daily traded value ≥ 2 m EUR 2014-2019 at the conservative "
    "STAGE0_FX_TO_EUR rates. No price level, return or pair statistic is computed."
)

GROUP_CANDIDATE_EUR: Final[str] = "candidate_eur"
GROUP_CANDIDATE_UK: Final[str] = "candidate_uk"
GROUP_CANDIDATE_US: Final[str] = "candidate_us"

# Availability check only - not in DAILY_RESEARCH_UNIVERSE. Fixed 2026-09-27 before the check was run.
# EUR: listed continental utilities not yet in the EUR sleeve; UK: remaining listed UK utilities (water, Drax);
# US: today's S&P 500 utilities without the post-2014 listings CEG (2022) and VST (2016) - survivorship as in §5.
EXTENSION_CANDIDATES: Final[tuple[UniverseMember, ...]] = (
    UniverseMember("VIE.PA", "Veolia", "FR", GROUP_CANDIDATE_EUR, note="Multi-Utility"),
    UniverseMember("RUI.PA", "Rubis", "FR", GROUP_CANDIDATE_EUR),
    UniverseMember("ANA.MC", "Acciona", "ES", GROUP_CANDIDATE_EUR, note="Konglomerat, ANE.MC erst 2021"),
    UniverseMember("PPC.AT", "Public Power Corp", "GR", GROUP_CANDIDATE_EUR),
    UniverseMember("ASC.MI", "Ascopiave", "IT", GROUP_CANDIDATE_EUR),
    UniverseMember("EBK.DE", "EnBW", "DE", GROUP_CANDIDATE_EUR, note="Streubesitz < 1 %"),
    UniverseMember("MVV1.DE", "MVV Energie", "DE", GROUP_CANDIDATE_EUR),
    UniverseMember("ECV.DE", "Encavis", "DE", GROUP_CANDIDATE_EUR, note="KKR-Übernahme 2024"),
    UniverseMember("UU.L", "United Utilities", "GB", GROUP_CANDIDATE_UK, currency="GBP", quote_currency="GBp"),
    UniverseMember("SVT.L", "Severn Trent", "GB", GROUP_CANDIDATE_UK, currency="GBP", quote_currency="GBp"),
    UniverseMember("PNN.L", "Pennon", "GB", GROUP_CANDIDATE_UK, currency="GBP", quote_currency="GBp"),
    UniverseMember("DRX.L", "Drax", "GB", GROUP_CANDIDATE_UK, currency="GBP", quote_currency="GBp"),
    *(UniverseMember(t, t, "US", GROUP_CANDIDATE_US, currency="USD", quote_currency="USD") for t in (
        "NEE", "SO", "DUK", "AEP", "SRE", "D", "EXC", "XEL", "PCG", "PEG", "ED", "WEC", "EIX", "ETR", "DTE",
        "AEE", "PPL", "FE", "ES", "CNP", "ATO", "CMS", "NI", "LNT", "EVRG", "NRG", "AES", "PNW", "AWK")),
)


def universe_tickers(universe: tuple[UniverseMember, ...] = DAILY_RESEARCH_UNIVERSE) -> list[str]:
    """Ticker symbols in universe order (the order also fixes the pair orientation A/B)."""
    return [member.ticker for member in universe]


def universe_by_ticker(universe: tuple[UniverseMember, ...] = DAILY_RESEARCH_UNIVERSE) -> dict[str, UniverseMember]:
    """Lookup table ticker → member."""
    return {member.ticker: member for member in universe}
