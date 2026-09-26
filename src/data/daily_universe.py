"""Daily research path: EU utility universe and pre-registered protocol windows.

Research-only definitions (not part of the live configuration). Every value in
this module is fixed *before* the data are inspected and must not be tuned on
the holdout window (see ``claude/daily_research_plan.md`` in the project docs).

Windows
-------
DEV      2014-01-01 → 2019-12-31  universe, selection rules, features, inner walk-forward
HOLDOUT  2020-01-01 → today       touched exactly once per registered DSR trial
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


@dataclass(frozen=True, slots=True)
class UniverseMember:
    """One candidate instrument of the daily research universe."""

    ticker: str
    name: str
    country: str
    group: str
    currency: str = "EUR"
    note: str = ""


GROUP_INTEGRATED: Final[str] = "integrated"
GROUP_NETWORKS: Final[str] = "networks"
GROUP_RENEWABLES: Final[str] = "renewables"

# Phase 1: EUR-denominated names only (no FX translation needed). Yahoo symbols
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


def universe_tickers(universe: tuple[UniverseMember, ...] = EU_UTILITY_UNIVERSE) -> list[str]:
    """Ticker symbols in universe order (the order also fixes the pair orientation A/B)."""
    return [member.ticker for member in universe]


def universe_by_ticker(universe: tuple[UniverseMember, ...] = EU_UTILITY_UNIVERSE) -> dict[str, UniverseMember]:
    """Lookup table ticker → member."""
    return {member.ticker: member for member in universe}
