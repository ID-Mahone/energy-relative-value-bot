"""Bidding zones (ENTSO-E EIC) and the ticker → primary day-ahead price zone of the EUR utility sleeve.

Registered 2026-09-27 on branch ``feature/fundamental-power-signals`` **before** any power price was laid
against an equity series (docs/FUNDAMENTAL_AUDIT.md §8, item 4). The basis is qualitative (home market and
generation footprint from public company profiles); nothing here is calibrated on prices or returns.
Changing an assignment after power prices have been compared with equities is a research decision of its own.

Zones
-----
A zone is a sequence of time segments, each with the EIC that published the day-ahead price at that time:

* ``DE_LU`` = DE-AT-LU (``10Y1001A1001A63L``) for delivery days up to 2018-09-30, DE-LU (``10Y1001A1001A82H``)
  from delivery day 2018-10-01 (split at 2018-09-30 22:00 UTC; verified live 2026-09-27: no gap, no overlap).
* ``AT`` = DE-AT-LU up to 2018-09-30, AT (``10YAT-APG------L``) afterwards.
* ``IT_NORD`` (``10Y1001A1001A73I``) is the Italian reference zone. Italy has no national A44 zone: the PUN is a
  GME consumer index, not a bidding zone. ``IT`` and ``IT_NORTH`` are explicit aliases of ``IT_NORD``.

EICs that do **not** return A44 prices (live check 2026-09-27, "No matching data") are listed in
``INVALID_DAY_AHEAD_EICS`` and must never appear in a segment - among them the country code of Germany
``10Y1001A1001A83F`` and the Italian control area ``10YIT-GRTN-----B``.

Ticker mapping
--------------
One primary zone per ticker of ``EU_UTILITY_UNIVERSE`` (25 names), an exposure category and a ``fit``:

* ``high``      - merchant power exposure concentrated in the zone.
* ``partial``   - the zone is the largest single market, substantial exposure elsewhere (other zones/countries).
* ``reference`` - regulated grid (power or gas): no direct day-ahead exposure, the zone is only the home-market
  reference.

Multi-zone weights (e.g. Fortum FI/SE, ERG IT/abroad, EDPR ES/PT/US) are an open item.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import pandas as pd

from src.data.daily_universe import EU_UTILITY_UNIVERSE

DE_AT_LU_SPLIT_UTC: Final[pd.Timestamp] = pd.Timestamp("2018-09-30 22:00", tz="UTC")  # delivery day 2018-10-01 CEST


class UnknownZoneError(ValueError):
    """Raised for a zone key or ticker without a registered bidding zone."""


@dataclass(frozen=True, slots=True)
class ZoneSegment:
    """Time slice in which one EIC published the zone's day-ahead prices.

    Attributes:
        start_utc: Inclusive start (``None`` = open), a UTC timestamp.
        end_utc: Exclusive end (``None`` = open), a UTC timestamp.
    """

    eic: str
    label: str
    start_utc: pd.Timestamp | None = None
    end_utc: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        for bound in (self.start_utc, self.end_utc):
            if bound is not None and (bound.tzinfo is None or str(bound.tz) != "UTC"):
                raise ValueError(f"{self.label}: Segmentgrenzen müssen UTC-Timestamps sein ({bound!r}).")
        if self.start_utc is not None and self.end_utc is not None and self.start_utc >= self.end_utc:
            raise ValueError(f"{self.label}: leeres Segment {self.start_utc} → {self.end_utc}.")

    def clip(self, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """Intersection of ``[start_utc, end_utc)`` with the segment, ``None`` if empty."""
        lo = start_utc if self.start_utc is None else max(start_utc, self.start_utc)
        hi = end_utc if self.end_utc is None else min(end_utc, self.end_utc)
        return (lo, hi) if lo < hi else None

    def contains(self, ts: pd.Timestamp) -> bool:
        """True if ``ts`` (UTC) lies in ``[start_utc, end_utc)``."""
        return (self.start_utc is None or ts >= self.start_utc) and (self.end_utc is None or ts < self.end_utc)


@dataclass(frozen=True, slots=True)
class BiddingZone:
    """A day-ahead price zone as a gap-free sequence of EIC segments."""

    key: str
    name: str
    country: str
    segments: tuple[ZoneSegment, ...]
    note: str = ""

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError(f"{self.key}: keine Segmente.")
        if self.segments[0].start_utc is not None or self.segments[-1].end_utc is not None:
            raise ValueError(f"{self.key}: erstes/letztes Segment muss offen sein.")
        for left, right in zip(self.segments, self.segments[1:]):
            if left.end_utc is None or left.end_utc != right.start_utc:
                raise ValueError(f"{self.key}: Segmente {left.label} → {right.label} nicht lückenlos.")
        for segment in self.segments:
            if segment.eic in INVALID_DAY_AHEAD_EICS:
                raise ValueError(f"{self.key}: EIC {segment.eic} liefert keine A44-Preise "
                                 f"({INVALID_DAY_AHEAD_EICS[segment.eic]}).")

    def eic_at(self, ts: pd.Timestamp) -> str:
        """EIC in force at ``ts`` (tz-aware)."""
        ts_utc = ts.tz_convert("UTC")
        for segment in self.segments:
            if segment.contains(ts_utc):
                return segment.eic
        raise AssertionError("unreachable: segments are gap-free and open-ended")  # pragma: no cover

    def segments_between(self, start_utc: pd.Timestamp,
                         end_utc: pd.Timestamp) -> list[tuple[ZoneSegment, pd.Timestamp, pd.Timestamp]]:
        """Segments intersecting ``[start_utc, end_utc)`` with their clipped bounds, in time order."""
        out: list[tuple[ZoneSegment, pd.Timestamp, pd.Timestamp]] = []
        for segment in self.segments:
            clipped = segment.clip(start_utc, end_utc)
            if clipped is not None:
                out.append((segment, *clipped))
        return out

    @property
    def eics(self) -> tuple[str, ...]:
        """All EICs of the zone in time order."""
        return tuple(segment.eic for segment in self.segments)


# Verified live 2026-09-27 (A44, contract type A01): the API answers "No matching data" for these codes.
INVALID_DAY_AHEAD_EICS: Final[dict[str, str]] = {
    "10Y1001A1001A83F": "Deutschland (Land/Regelzonen-Aggregat), keine Gebotszone - DE_LU nutzt 10Y1001A1001A82H",
    "10YIT-GRTN-----B": "Italien (Regelzone), keine Gebotszone - Referenzzone IT_NORD 10Y1001A1001A73I",
    "10YIT-1001A00090": "Legacy-EIC aus veto_oracle.EIC_MAP (Invalid country code)",
    "10Y1001A1001A796": "Legacy-EIC aus veto_oracle.EIC_MAP (DK, NoMatchingData)",
}

_DE_AT_LU_EIC: Final[str] = "10Y1001A1001A63L"


def _single(eic: str, label: str) -> tuple[ZoneSegment, ...]:
    return (ZoneSegment(eic, label),)


BIDDING_ZONES: Final[dict[str, BiddingZone]] = {
    "DE_LU": BiddingZone(
        "DE_LU", "Deutschland-Luxemburg", "DE",
        (ZoneSegment(_DE_AT_LU_EIC, "DE-AT-LU", None, DE_AT_LU_SPLIT_UTC),
         ZoneSegment("10Y1001A1001A82H", "DE-LU", DE_AT_LU_SPLIT_UTC, None)),
        note="bis Liefertag 2018-09-30 gemeinsame Zone DE-AT-LU"),
    "AT": BiddingZone(
        "AT", "Österreich", "AT",
        (ZoneSegment(_DE_AT_LU_EIC, "DE-AT-LU", None, DE_AT_LU_SPLIT_UTC),
         ZoneSegment("10YAT-APG------L", "AT", DE_AT_LU_SPLIT_UTC, None)),
        note="bis Liefertag 2018-09-30 gemeinsame Zone DE-AT-LU"),
    "FR": BiddingZone("FR", "Frankreich", "FR", _single("10YFR-RTE------C", "FR")),
    "ES": BiddingZone("ES", "Spanien", "ES", _single("10YES-REE------0", "ES"), note="MIBEL, mit PT gekoppelt"),
    "PT": BiddingZone("PT", "Portugal", "PT", _single("10YPT-REN------W", "PT"), note="MIBEL, mit ES gekoppelt"),
    "IT_NORD": BiddingZone(
        "IT_NORD", "Italien Nord", "IT", _single("10Y1001A1001A73I", "IT-North"),
        note="italienische Referenzzone (keine nationale A44-Zone; PUN ist ein GME-Index)"),
    "IT_CSUD": BiddingZone(
        "IT_CSUD", "Italien Centro-Sud", "IT", _single("10Y1001A1001A71M", "IT-Centre-South"),
        note="Zonenzuschnitt seit 2021-01-01 geändert"),
    "IT_SUD": BiddingZone(
        "IT_SUD", "Italien Sud", "IT", _single("10Y1001A1001A788", "IT-South"),
        note="Zonenzuschnitt seit 2021-01-01 geändert (Kalabrien eigene Zone IT_CALA)"),
    "BE": BiddingZone("BE", "Belgien", "BE", _single("10YBE----------2", "BE")),
    "FI": BiddingZone("FI", "Finnland", "FI", _single("10YFI-1--------U", "FI")),
}

# Explicit aliases (documented, never inferred): the task spec calls the Italian zone "IT" / "IT_NORTH".
ZONE_ALIASES: Final[dict[str, str]] = {"IT": "IT_NORD", "IT_NORTH": "IT_NORD"}

# Zones of the 2014-2026 download. Step 1 (task spec 2026-09-27): the five task zones DE_LU ES FR IT_NORD PT;
# step 2 (same day): AT BE FI IT_CSUD IT_SUD, so every ticker of the EUR sleeve has an active zone. The import-time
# check below keeps it that way: a new assignment to an undownloaded zone fails at import.
DOWNLOAD_ZONES: Final[tuple[str, ...]] = ("DE_LU", "ES", "FR", "IT_NORD", "PT", "AT", "BE", "FI", "IT_CSUD", "IT_SUD")

EXPOSURE_INTEGRATED: Final[str] = "integrated"       # own generation + supply
EXPOSURE_RENEWABLES: Final[str] = "renewables"       # merchant/contracted renewable generation
EXPOSURE_GRID_RETAIL: Final[str] = "grid_retail"     # distribution grids + retail, no material generation
EXPOSURE_POWER_GRID: Final[str] = "power_grid"       # regulated power TSO
EXPOSURE_GAS_GRID: Final[str] = "gas_grid"           # regulated gas transmission/distribution
EXPOSURES: Final[frozenset[str]] = frozenset({
    EXPOSURE_INTEGRATED, EXPOSURE_RENEWABLES, EXPOSURE_GRID_RETAIL, EXPOSURE_POWER_GRID, EXPOSURE_GAS_GRID})
FITS: Final[frozenset[str]] = frozenset({"high", "partial", "reference"})


@dataclass(frozen=True, slots=True)
class PowerZoneAssignment:
    """Primary day-ahead price zone of one listed utility."""

    ticker: str
    zone: str
    exposure: str
    fit: str
    basis: str

    def __post_init__(self) -> None:
        if self.zone not in BIDDING_ZONES:
            raise ValueError(f"{self.ticker}: unbekannte Zone {self.zone!r}.")
        if self.exposure not in EXPOSURES:
            raise ValueError(f"{self.ticker}: unbekannte Exposure-Kategorie {self.exposure!r}.")
        if self.fit not in FITS:
            raise ValueError(f"{self.ticker}: unbekannter Fit {self.fit!r}.")
        if (self.exposure in (EXPOSURE_POWER_GRID, EXPOSURE_GAS_GRID)) != (self.fit == "reference"):
            raise ValueError(f"{self.ticker}: Netzbetreiber ⇔ fit='reference'.")

    @property
    def direct_price_exposure(self) -> bool:
        """True unless the business is a regulated grid (no direct day-ahead exposure)."""
        return self.fit != "reference"


def _a(ticker: str, zone: str, exposure: str, fit: str, basis: str) -> PowerZoneAssignment:
    return PowerZoneAssignment(ticker, zone, exposure, fit, basis)


# Order = EU_UTILITY_UNIVERSE. "Vorgabe" marks assignments fixed by the task spec of 2026-09-27.
POWER_ZONE_ASSIGNMENTS: Final[tuple[PowerZoneAssignment, ...]] = (
    _a("RWE.DE", "DE_LU", EXPOSURE_INTEGRATED, "partial",
       "Vorgabe; Erzeugung DE (Braunkohle, Gas, Wind), dazu NL/UK/US-Erneuerbare"),
    _a("EOAN.DE", "DE_LU", EXPOSURE_GRID_RETAIL, "partial",
       "Vorgabe; seit Asset-Tausch 2019/20 Netze + Vertrieb ohne Erzeugung (Strukturbruch), vorher integriert"),
    _a("ENGI.PA", "FR", EXPOSURE_INTEGRATED, "partial", "Vorgabe; größter Einzelmarkt FR, stark international"),
    _a("IBE.MC", "ES", EXPOSURE_INTEGRATED, "partial", "Vorgabe; Heimatmarkt ES, große Anteile UK/US/BR/MX"),
    _a("ENEL.MI", "IT_NORD", EXPOSURE_INTEGRATED, "partial",
       "Vorgabe 'IT' → Referenzzone IT_NORD; Erzeugung in allen IT-Zonen, dazu Endesa (ES) und Lateinamerika"),
    _a("EDP.LS", "PT", EXPOSURE_INTEGRATED, "partial", "Vorgabe; PT + ES (MIBEL meist preisgleich), dazu EDPR/Brasilien"),
    _a("VER.VI", "AT", EXPOSURE_INTEGRATED, "high", "Wasserkraft AT + Bayern; bis 2018-09-30 DE-AT-LU"),
    _a("FORTUM.HE", "FI", EXPOSURE_INTEGRATED, "partial",
       "Heimatmarkt FI; bedeutende Wasser-/Kernkraft in Schweden (SE-Zonen)"),
    _a("ELE.MC", "ES", EXPOSURE_INTEGRATED, "high", "Vorgabe; Erzeugung und Vertrieb ES (+ PT)"),
    _a("NTGY.MC", "ES", EXPOSURE_INTEGRATED, "partial", "Vorgabe; GuD-Flotte ES, Gas-Exposure dominiert"),
    _a("A2A.MI", "IT_NORD", EXPOSURE_INTEGRATED, "high", "Lombardei (Mailand/Brescia)"),
    _a("IRE.MI", "IT_NORD", EXPOSURE_INTEGRATED, "high", "Piemont/Ligurien/Emilia (Turin/Genua/Reggio Emilia)"),
    _a("ACE.MI", "IT_CSUD", EXPOSURE_INTEGRATED, "partial",
       "Latium (Rom) liegt in IT_CSUD; Wasser und Stromnetz Rom sind die größten Ergebnisbeiträge"),
    _a("HER.MI", "IT_NORD", EXPOSURE_INTEGRATED, "high", "Emilia-Romagna/Venetien/Friaul; Multi-Utility"),
    _a("EVN.VI", "AT", EXPOSURE_INTEGRATED, "partial", "Niederösterreich; bis 2018-09-30 DE-AT-LU; Netze BG/MK"),
    _a("TRN.MI", "IT_NORD", EXPOSURE_POWER_GRID, "reference", "italienischer Strom-ÜNB, reguliert (RAB)"),
    _a("SRG.MI", "IT_NORD", EXPOSURE_GAS_GRID, "reference", "italienischer Gas-ÜNB, reguliert (PSV-Hub)"),
    _a("RED.MC", "ES", EXPOSURE_POWER_GRID, "reference", "spanischer Strom-ÜNB (REE), reguliert"),
    _a("ENG.MC", "ES", EXPOSURE_GAS_GRID, "reference", "spanischer Gas-ÜNB, reguliert"),
    _a("ELI.BR", "BE", EXPOSURE_POWER_GRID, "reference", "belgischer Strom-ÜNB + 50Hertz (DE_LU), reguliert"),
    _a("RENE.LS", "PT", EXPOSURE_POWER_GRID, "reference", "portugiesischer Strom- und Gas-ÜNB, reguliert"),
    _a("IG.MI", "IT_NORD", EXPOSURE_GAS_GRID, "reference", "italienisches Gasverteilnetz, reguliert"),
    _a("EDPR.LS", "ES", EXPOSURE_RENEWABLES, "partial",
       "Sitz Madrid, Iberien-Schwerpunkt ES (ES/PT meist preisgleich); größter Einzelmarkt USA"),
    _a("ERG.MI", "IT_SUD", EXPOSURE_RENEWABLES, "partial",
       "Windparks v. a. Süditalien (+ Sizilien/Sardinien); wesentlicher Auslandsanteil"),
    _a("SLR.MC", "ES", EXPOSURE_RENEWABLES, "high", "Solarparks überwiegend in Spanien"),
)

_BY_TICKER: Final[dict[str, PowerZoneAssignment]] = {a.ticker: a for a in POWER_ZONE_ASSIGNMENTS}


def _validate_registry() -> None:
    """Fail at import if the mapping and the EUR sleeve drift apart."""
    tickers = [a.ticker for a in POWER_ZONE_ASSIGNMENTS]
    if len(tickers) != len(set(tickers)):
        raise ValueError("power_zone_mapping: Ticker doppelt zugeordnet.")
    sleeve = {member.ticker for member in EU_UTILITY_UNIVERSE}
    if set(tickers) != sleeve:
        raise ValueError(f"power_zone_mapping ≠ EU_UTILITY_UNIVERSE: fehlend {sorted(sleeve - set(tickers))}, "
                         f"zusätzlich {sorted(set(tickers) - sleeve)}")
    for key, zone in BIDDING_ZONES.items():
        if key != zone.key:
            raise ValueError(f"BIDDING_ZONES: Schlüssel {key} ≠ {zone.key}.")
    for alias, target in ZONE_ALIASES.items():
        if alias in BIDDING_ZONES or target not in BIDDING_ZONES:
            raise ValueError(f"ZONE_ALIASES: {alias} → {target} ungültig.")
    if not set(DOWNLOAD_ZONES) <= set(BIDDING_ZONES):
        raise ValueError("DOWNLOAD_ZONES enthält unbekannte Zonen.")
    undownloaded = sorted({a.zone for a in POWER_ZONE_ASSIGNMENTS} - set(DOWNLOAD_ZONES))
    if undownloaded:
        raise ValueError(f"Ticker-Zonen ohne Download: {undownloaded} - DOWNLOAD_ZONES ergänzen.")


_validate_registry()


def resolve_zone(key: str) -> BiddingZone:
    """Zone by key or explicit alias (``IT``/``IT_NORTH`` → ``IT_NORD``).

    Raises:
        UnknownZoneError: for any other key.
    """
    normalized = key.strip().upper()
    normalized = ZONE_ALIASES.get(normalized, normalized)
    try:
        return BIDDING_ZONES[normalized]
    except KeyError:
        raise UnknownZoneError(f"Unbekannte Gebotszone {key!r}; registriert: {sorted(BIDDING_ZONES)}") from None


def assignment_for(ticker: str) -> PowerZoneAssignment:
    """Registered assignment of a ticker of the EUR sleeve.

    Raises:
        UnknownZoneError: for tickers outside ``EU_UTILITY_UNIVERSE``.
    """
    try:
        return _BY_TICKER[ticker]
    except KeyError:
        raise UnknownZoneError(f"Keine Gebotszone für {ticker!r} registriert.") from None


def zone_for_ticker(ticker: str) -> str:
    """Primary bidding-zone key of a ticker (e.g. ``"RWE.DE"`` → ``"DE_LU"``)."""
    return assignment_for(ticker).zone


def tickers_in_zone(zone: str, *, direct_exposure_only: bool = False) -> tuple[str, ...]:
    """Tickers whose primary zone is ``zone`` (alias allowed), in universe order."""
    key = resolve_zone(zone).key
    return tuple(a.ticker for a in POWER_ZONE_ASSIGNMENTS
                 if a.zone == key and (a.direct_price_exposure or not direct_exposure_only))


def required_zones(*, direct_exposure_only: bool = False) -> tuple[str, ...]:
    """Sorted zone keys needed to cover every mapped ticker."""
    return tuple(sorted({a.zone for a in POWER_ZONE_ASSIGNMENTS
                         if a.direct_price_exposure or not direct_exposure_only}))


def mapping_table() -> pd.DataFrame:
    """The mapping as a table (one row per ticker, with the zone's current EIC)."""
    return pd.DataFrame([{
        "ticker": a.ticker, "zone": a.zone, "eic_current": BIDDING_ZONES[a.zone].segments[-1].eic,
        "exposure": a.exposure, "fit": a.fit, "direct_price_exposure": a.direct_price_exposure, "basis": a.basis,
    } for a in POWER_ZONE_ASSIGNMENTS])
