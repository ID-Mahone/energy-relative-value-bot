"""Plant-to-equity registry: large European power plants (ENTSO-E EIC) → owners → listed tickers, point in time.

Chapter 2 (event-driven alternative data), module 2, branch ``feature/remit-umm-engine``. **Static reference data,
frozen before any contact with equity returns** (docs/INSTITUTIONAL_QUANT_RESEARCH_PAPER.md §6.4, step 1): it maps the
EIC codes that appear in REMIT unavailability messages (``UmmEvent.unit_eic`` / ``production_unit_eic``) to the plant,
its technology, installed capacity, bidding zone and - dated - its owners and their listed parents in the 25-name EUR
universe. No signal, no veto, nothing calibrated on prices or returns. The hash of the canonical payload is pinned in
``tests/test_plant_ownership_registry.py``; any change after the first event study run is a new registry version.

Scope (registry ``plants-v1-2026-09-30``)
-----------------------------------------
* Zones: DE_LU (incl. Luxembourg and the Austrian pumped-storage plants in the German control areas), AT, FR, BE, ES,
  PT, FI and every Italian bidding zone (NORD, CNOR, CSUD, SUD, CALA, SICI, SARD; the production poles BRNN, ROSN,
  FOGN, PRGP until they were dissolved).
* Technologies: dispatchable only - nuclear, lignite, hard coal, gas, oil, coal-derived gas, mixed thermal, pumped
  storage, reservoir and run-of-river hydro. Wind, solar and batteries are out of scope.
* Threshold: a *site* (one physical power station = the ENTSO-E production units sharing a station name) whose installed
  capacity exceeded **500 MW (strictly)** in at least one year 2015-2026. Capacity per year = sum of the A71 capacities of
  the site's production units in that year (Italian re-registrations of 2022 counted once); pumping-mode entries
  ("B" units of Spanish pumped storage) do not count. Source: ``src.data.plant_unit_master`` extract, vintage
  2026-09-29.
* A *plant record* is an ownership-homogeneous set of production units of one site (e.g. Doel 1-2 vs Doel 3-4).

Ownership model
---------------
* ``Stake(owner, share, valid_from, valid_to, kind, precision)`` on a plant, half-open ``[valid_from, valid_to)`` at
  00:00 UTC of the stated dates (``None`` = before 2015-01-01 / still valid). ``kind`` ``equity`` or ``drawing_right``
  (capacity entitlement, e.g. Engie's 12.5 % of Tricastin, RWE's usage right on Vianden, the per-shareholder halves
  that ENTSO-E registers for GKM and the Schluchseewerk). Generation-unit overrides exist where one production unit
  aggregates units with different owners (Walsum 9/10, Irsching 3/4/5, Lippendorf R/S).
* ``OwnerEntity`` → ``TickerLink(ticker, effective share, dates, relation)``. Look-through is modelled only through
  intermediates in which the universe ticker holds ≥ 25 % (Uniper → E.ON/Fortum, Endesa → Enel, Tirreno Power /
  Trustenergy / BE-NUC → Engie, Edipower → A2A, TVO → Fortum); smaller financial minorities (RheinEnergie, Energia
  Italiana, EVN's 12.6 % in Verbund) are documented, not modelled.
* Economic exposure of a ticker to a plant at ``t`` = Σ drawing-right shares if it holds any drawing right on the plant
  at ``t``, else Σ (equity share × effective entity link).
* ``precision`` of a stake boundary (day / month / quarter / year): an event inside the uncertainty window of a
  boundary that changes a universe ticker's exposure is flagged ambiguous (never guessed).
* ``UnquantifiedExposure``: a documented universe stake whose size is unknown (Engie's majority in Rosen until 2017);
  events in that window are flagged, not mapped.

Every universe ticker is either an owner of at least one registered plant or listed in ``NO_PLANT_TICKERS`` with the
reason (regulated grids, renewables-only, no station above the threshold).

Known limitations (documented, not modelled): unit-level ownership inside aggregated ENTSO-E production units beyond the
listed overrides, reserve/market status beyond the listed ``reserve`` windows, hedge ratios, tolling contracts other
than those noted, market coupling between zones, and ownership changes after the registry date.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Final

import pandas as pd

from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.plant_unit_master import ITALIAN_POLES, is_valid_eic
from src.data.power_zone_mapping import DE_AT_LU_SPLIT_UTC

REGISTRY_VERSION: Final[str] = "plants-v1-2026-09-30"
REGISTRY_DATE: Final[str] = "2026-09-30"
UNIT_MASTER_VINTAGE: Final[str] = "2026-09-29"
CAPACITY_THRESHOLD_MW: Final[float] = 500.0  # site capacity must be strictly above
REGISTRY_START_UTC: Final[pd.Timestamp] = pd.Timestamp("2015-01-01", tz="UTC")

UNIVERSE_TICKERS: Final[tuple[str, ...]] = tuple(member.ticker for member in EU_UTILITY_UNIVERSE)

# Technologies (per production unit, from the ENTSO-E psrType unless listed in ``UNIT_TECHNOLOGY_OVERRIDES``;
# plant technology = the common unit technology)
NUCLEAR: Final[str] = "nuclear"
LIGNITE: Final[str] = "lignite"
HARD_COAL: Final[str] = "hard_coal"
GAS: Final[str] = "gas"
OIL: Final[str] = "oil"
COAL_GAS: Final[str] = "coal_derived_gas"
MIXED_THERMAL: Final[str] = "mixed_thermal"
HYDRO_PUMPED: Final[str] = "hydro_pumped_storage"
HYDRO_RESERVOIR: Final[str] = "hydro_reservoir"
HYDRO_ROR: Final[str] = "hydro_run_of_river"
OTHER_THERMAL: Final[str] = "other_thermal"
TECHNOLOGIES: Final[frozenset[str]] = frozenset({
    NUCLEAR, LIGNITE, HARD_COAL, GAS, OIL, COAL_GAS, MIXED_THERMAL, HYDRO_PUMPED, HYDRO_RESERVOIR, HYDRO_ROR,
    OTHER_THERMAL})
# Flexible "peaker" technologies of the indirect-beneficiary hypothesis (gas turbines / CCGT, storage hydro).
FLEXIBLE_TECHNOLOGIES: Final[frozenset[str]] = frozenset({GAS, HYDRO_PUMPED, HYDRO_RESERVOIR})

PSR_TECHNOLOGY: Final[Mapping[str, str]] = MappingProxyType({
    "B01": OTHER_THERMAL, "B02": LIGNITE, "B03": COAL_GAS, "B04": GAS, "B05": HARD_COAL, "B06": OIL, "B07": OIL,
    "B08": OTHER_THERMAL,
    "B10": HYDRO_PUMPED, "B11": HYDRO_ROR, "B12": HYDRO_RESERVOIR, "B14": NUCLEAR, "B17": OTHER_THERMAL,
    "B20": OTHER_THERMAL,
})
# psrTypes out of scope (wind, solar, storage, marine, geothermal as a unit's only type)
EXCLUDED_PSR_TYPES: Final[frozenset[str]] = frozenset({"B16", "B18", "B19", "B25", "B13", "B09", "B15"})
# Noise codes: the 2022 Italian re-registrations tag many thermal units "B09"/"B20" next to their real type.
_NOISE_PSR: Final[frozenset[str]] = frozenset({"B09", "B20"})

EQUITY: Final[str] = "equity"
DRAWING_RIGHT: Final[str] = "drawing_right"
STAKE_KINDS: Final[frozenset[str]] = frozenset({EQUITY, DRAWING_RIGHT})
PRECISIONS: Final[Mapping[str, pd.Timedelta]] = MappingProxyType({
    "day": pd.Timedelta(0), "month": pd.Timedelta(days=31), "quarter": pd.Timedelta(days=92),
    "year": pd.Timedelta(days=366),
})
CONFIDENCES: Final[frozenset[str]] = frozenset({"high", "medium", "low"})
RELATIONS: Final[frozenset[str]] = frozenset({"self", "subsidiary", "associate", "joint_venture", "parent"})

REGISTRY_ZONES: Final[frozenset[str]] = frozenset({
    "DE_LU", "AT", "FR", "BE", "ES", "PT", "FI", "IT_NORD", "IT_CNOR", "IT_CSUD", "IT_SUD", "IT_CALA", "IT_SICI",
    "IT_SARD", *ITALIAN_POLES})
DE_AT_LU: Final[str] = "DE_AT_LU"
LOOK_THROUGH_MIN_SHARE: Final[float] = 0.25
_SHARE_TOLERANCE: Final[float] = 1e-6


class RegistryError(ValueError):
    """Raised at import for an inconsistent registry, or for an unknown plant/EIC on lookup."""


def _group_sum(units: Iterable[Any], value: Any) -> float:
    """Σ value over units without a registration group + the largest group sum (re-registrations counted once)."""
    plain, groups = 0.0, {}
    for unit in units:
        if unit.registration:
            groups[unit.registration] = groups.get(unit.registration, 0.0) + value(unit)
        else:
            plain += value(unit)
    return float(plain + max(groups.values(), default=0.0))


def _ts(value: str | None) -> pd.Timestamp | None:
    return None if value is None else pd.Timestamp(value, tz="UTC")


def _as_utc(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)  # type: ignore[arg-type]
    if ts.tzinfo is None:
        raise RegistryError(f"Zeitpunkt {value!r} ohne Zeitzone - UTC-Timestamps verlangt.")
    return ts.tz_convert("UTC")


def _within(start: str | None, end: str | None, at: pd.Timestamp) -> bool:
    lo, hi = _ts(start), _ts(end)
    return (lo is None or at >= lo) and (hi is None or at < hi)


# ---------------------------------------------------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TickerLink:
    """Effective economic share of a universe ticker in an owner entity on ``[valid_from, valid_to)``."""

    ticker: str
    share: float
    valid_from: str | None = None
    valid_to: str | None = None
    relation: str = "self"
    precision_from: str = "day"
    precision_to: str = "day"

    def active(self, at: pd.Timestamp) -> bool:
        return _within(self.valid_from, self.valid_to, at)


@dataclass(frozen=True, slots=True)
class OwnerEntity:
    """A company holding stakes in plants; ``links`` lead to universe tickers (empty for non-universe owners)."""

    key: str
    name: str
    links: tuple[TickerLink, ...] = ()
    note: str = ""


@dataclass(frozen=True, slots=True)
class Stake:
    """Share of ``owner`` in a plant (or a generation unit) on ``[valid_from, valid_to)``."""

    owner: str
    share: float
    valid_from: str | None = None
    valid_to: str | None = None
    kind: str = EQUITY
    precision_from: str = "day"
    precision_to: str = "day"
    source: str = ""

    def active(self, at: pd.Timestamp) -> bool:
        return _within(self.valid_from, self.valid_to, at)


@dataclass(frozen=True, slots=True)
class ProductionUnit:
    """One ENTSO-E production unit (A95/A71) with its generation units.

    Attributes:
        capacity_mw: maximum installed capacity 2015-2026 (A71 or nominal, kW-suspect values normalised).
        first_year / last_year: calendar years with an A71 capacity (``None`` if only A95 lists the unit).
        counted: ``False`` for pumping-mode entries that must not add to the site capacity.
        closed_on: date from which the unit no longer produces (``None`` = open or unknown).
        registration: ``""``, or ``"IT-legacy"`` / ``"IT-2022"`` for the two Italian registrations of the same
            station (Terna re-registered the units in 2022): capacities of the two groups are never added up.
    """

    eic: str
    name: str
    psr_types: tuple[str, ...]
    technology: str
    capacity_mw: float
    first_year: int | None
    last_year: int | None
    generation_units: tuple[str, ...] = ()
    counted: bool = True
    closed_on: str | None = None
    registration: str = ""

    def producing(self, at: pd.Timestamp) -> bool:
        """Registered in the year of ``at`` (years after the vintage count as the last year) and not closed."""
        if self.closed_on is not None and at >= _ts(self.closed_on):  # type: ignore[operator]
            return False
        if self.first_year is None or self.last_year is None:
            return False
        year = at.year
        last = self.last_year if self.last_year < 2026 else 10_000
        return self.first_year <= year <= last


@dataclass(frozen=True, slots=True)
class ZonePeriod:
    """Bidding zone of a plant on ``[valid_from, valid_to)`` (years of the A71 zone history)."""

    zone: str
    valid_from: str | None = None
    valid_to: str | None = None


@dataclass(frozen=True, slots=True)
class ReservePeriod:
    """Window in which the plant was outside the market (grid/capacity reserve)."""

    valid_from: str | None
    valid_to: str | None
    note: str = ""


@dataclass(frozen=True, slots=True)
class UnquantifiedExposure:
    """A documented universe stake of unknown size: events in the window are flagged, never mapped."""

    ticker: str
    valid_from: str | None
    valid_to: str | None
    note: str = ""


@dataclass(frozen=True, slots=True)
class Plant:
    """One ownership-homogeneous set of production units of one site."""

    plant_id: str
    name: str
    site: str
    country: str
    technology: str
    units: tuple[ProductionUnit, ...]
    zones: tuple[ZonePeriod, ...]
    stakes: tuple[Stake, ...]
    unit_stakes: tuple[tuple[str, tuple[Stake, ...]], ...] = ()
    unquantified: tuple[UnquantifiedExposure, ...] = ()
    reserve: tuple[ReservePeriod, ...] = ()
    operator: str = ""
    closed_on: str | None = None
    closure_note: str = ""
    confidence: str = "high"
    sources: tuple[str, ...] = ()
    note: str = ""

    @property
    def capacity_mw(self) -> float:
        """Installed capacity of the record: counted units' maximum capacities, re-registration groups counted once."""
        return _group_sum([u for u in self.units if u.counted], lambda u: u.capacity_mw)

    @property
    def zone(self) -> str:
        """Current (latest) bidding zone."""
        return self.zones[-1].zone

    @property
    def eics(self) -> tuple[str, ...]:
        """Every production- and generation-unit EIC of the record."""
        out: list[str] = []
        for unit in self.units:
            out.append(unit.eic)
            out.extend(unit.generation_units)
        return tuple(dict.fromkeys(out))

    @property
    def flexible(self) -> bool:
        return self.technology in FLEXIBLE_TECHNOLOGIES

    def stakes_for(self, generation_unit: str | None = None) -> tuple[Stake, ...]:
        """Plant stakes, or the generation unit's override if one exists."""
        if generation_unit is not None:
            for eic, stakes in self.unit_stakes:
                if eic == generation_unit:
                    return stakes
        return self.stakes

    def in_reserve(self, at: pd.Timestamp) -> bool:
        return any(_within(r.valid_from, r.valid_to, at) for r in self.reserve)


# ---------------------------------------------------------------------------------------------------------------------
# Data (generated from the curated specification and the ENTSO-E extract; do not edit by hand)
# ---------------------------------------------------------------------------------------------------------------------
def _link(ticker: str, share: float, valid_from: str | None = None, valid_to: str | None = None,
          relation: str = "self", precision_from: str = "day", precision_to: str = "day") -> TickerLink:
    return TickerLink(ticker, share, valid_from, valid_to, relation, precision_from, precision_to)


def _s(owner: str, share: float, valid_from: str | None = None, valid_to: str | None = None, kind: str = EQUITY,
       precision_from: str = "day", precision_to: str = "day", source: str = "") -> Stake:
    return Stake(owner, share, valid_from, valid_to, kind, precision_from, precision_to, source)


def _pu(eic: str, name: str, psr: str, technology: str, capacity_mw: float, first_year: int | None,
        last_year: int | None, generation_units: tuple[str, ...] = (), counted: bool = True,
        closed_on: str | None = None, registration: str = "") -> ProductionUnit:
    return ProductionUnit(eic, name, tuple(psr.split("|")) if psr else (), technology, capacity_mw, first_year,
                          last_year, generation_units, counted, closed_on, registration)


ENTITIES: Final[Mapping[str, OwnerEntity]] = MappingProxyType({
    "RWE": OwnerEntity("RWE", "RWE AG group (RWE Power, RWE Generation)", (_link("RWE.DE", 1.0, None, None, "self"),), ""),
    "EON": OwnerEntity("EON", "E.ON SE group (PreussenElektra; E.ON España until 2015-03; E.ON Produzione until 2015-06-30)", (_link("EOAN.DE", 1.0, None, None, "self"),), ""),
    "UNIPER": OwnerEntity("UNIPER", "Uniper SE (the E.ON generation business; E.ON Kraftwerke / E.ON Generation until 2015-12-31)", (_link("EOAN.DE", 1.0, None, "2016-09-12", "subsidiary"), _link("EOAN.DE", 0.4665, "2016-09-12", "2018-06-26", "associate"), _link("FORTUM.HE", 0.4712, "2018-06-26", "2018-12-31", "associate", precision_to="quarter"), _link("FORTUM.HE", 0.4999, "2018-12-31", "2020-03-26", "associate", precision_from="quarter"), _link("FORTUM.HE", 0.696, "2020-03-26", "2020-05-08", "subsidiary"), _link("FORTUM.HE", 0.734, "2020-05-08", "2020-08-18", "subsidiary"), _link("FORTUM.HE", 0.7501, "2020-08-18", "2022-12-21", "subsidiary")), "E.ON 100 % until the listing on 2016-09-12, 46.65 % until the sale to Fortum closed 2018-06-26. Fortum 47.12 % from 2018-06-26, 49.99 % by 2018-12-31 (purchase dates in H2-2018 not confirmed), 69.6 % from 2020-03-26, 73.4 % from 2020-05-08, 75.01 % from 2020-08-18; later purchases (reported ~78 % in 2022) are not dated, so the stake is understated by <= 3 pp; sold to the German state 2022-12-21."),
    "ENGIE": OwnerEntity("ENGIE", "ENGIE SA group (Electrabel, Engie Italia, Engie España, Engie Deutschland)", (_link("ENGI.PA", 1.0, None, None, "self"),), ""),
    "TIRRENO_POWER": OwnerEntity("TIRRENO_POWER", "Tirreno Power S.p.A. (Engie 50 %, Energia Italiana 50 %)", (_link("ENGI.PA", 0.5, None, None, "joint_venture"),), "Hera and Iren held 11 % each of Energia Italiana until Dec-2015 (look-through 5.5 % < 25 %: not modelled)."),
    "TRUSTENERGY": OwnerEntity("TRUSTENERGY", "Trustenergy B.V. (Engie 50 %, Marubeni 50 %)", (_link("ENGI.PA", 0.5, None, "2024-11-18", "joint_venture"),), "Split between Engie and Marubeni completed 2024-11-18."),
    "BE_NUC": OwnerEntity("BE_NUC", "BE-NUC (Belgian State 50 %, Engie 50 %)", (_link("ENGI.PA", 0.5, "2025-03-14", None, "joint_venture"),), "Holds Electrabel's share of Doel 4 / Tihange 3 since the closing on 2025-03-14."),
    "IBERDROLA": OwnerEntity("IBERDROLA", "Iberdrola S.A. group", (_link("IBE.MC", 1.0, None, None, "self"),), ""),
    "ENDESA": OwnerEntity("ENDESA", "Endesa S.A. group (70.101 % Enel since 2014-11)", (_link("ELE.MC", 1.0, None, None, "self"), _link("ENEL.MI", 0.70101, None, None, "parent")), ""),
    "NUCLENOR": OwnerEntity("NUCLENOR", "Nuclenor S.A. (Iberdrola 50 %, Endesa 50 %)", (_link("IBE.MC", 0.5, None, None, "joint_venture"), _link("ELE.MC", 0.5, None, None, "joint_venture"), _link("ENEL.MI", 0.350505, None, None, "parent")), ""),
    "NATURGY": OwnerEntity("NATURGY", "Naturgy Energy Group S.A. (Gas Natural Fenosa until 2018)", (_link("NTGY.MC", 1.0, None, None, "self"),), ""),
    "EDP": OwnerEntity("EDP", "EDP S.A. group (EDP Produção, EDP España / Hidrocantábrico)", (_link("EDP.LS", 1.0, None, None, "self"),), ""),
    "ENEL": OwnerEntity("ENEL", "Enel S.p.A. (Enel Produzione)", (_link("ENEL.MI", 1.0, None, None, "self"),), ""),
    "A2A": OwnerEntity("A2A", "A2A S.p.A. group (A2A Gencogas, A2A Energiefuture)", (_link("A2A.MI", 1.0, None, None, "self"),), ""),
    "EDIPOWER": OwnerEntity("EDIPOWER", "Edipower S.p.A. (A2A 79.5 %, 100 % from 2016-01-01; merged into the A2A group)", (_link("A2A.MI", 0.795, None, "2016-01-01", "subsidiary"), _link("A2A.MI", 1.0, "2016-01-01", None, "subsidiary")), ""),
    "IREN": OwnerEntity("IREN", "Iren S.p.A. (Iren Energia)", (_link("IRE.MI", 1.0, None, None, "self"),), ""),
    "HERA": OwnerEntity("HERA", "Hera S.p.A.", (_link("HER.MI", 1.0, None, None, "self"),), ""),
    "VERBUND": OwnerEntity("VERBUND", "VERBUND AG (Verbund Hydro Power, Verbund Thermal Power)", (_link("VER.VI", 1.0, None, None, "self"),), ""),
    "EVN": OwnerEntity("EVN", "EVN AG", (_link("EVN.VI", 1.0, None, None, "self"),), ""),
    "FORTUM": OwnerEntity("FORTUM", "Fortum Oyj", (_link("FORTUM.HE", 1.0, None, None, "self"),), ""),
    "TVO_A": OwnerEntity("TVO_A", "Teollisuuden Voima Oyj - A-series shares (OL1/OL2)", (_link("FORTUM.HE", 0.266, None, None, "associate"),), "Fortum's share of the A series; Fortum holds 25.8 % of TVO overall."),
    "TVO_B": OwnerEntity("TVO_B", "Teollisuuden Voima Oyj - B-series shares (OL3)", (_link("FORTUM.HE", 0.25, None, None, "associate"),), ""),
    "TVO_C": OwnerEntity("TVO_C", "Teollisuuden Voima Oyj - C-series shares (Meri-Pori)", (), "Fortum's share of the C series is not confirmed - not modelled (Fortum's direct 54.5 % is)."),
    "EDF": OwnerEntity("EDF", "Électricité de France (EDF SA)", (), "delisted 2023; never in the universe"),
    "BEW": OwnerEntity("BEW", "BEW Berliner Energie und Wärme (Land Berlin)", (), ""),
    "LUMINUS": OwnerEntity("LUMINUS", "Luminus (EDF group)", (), ""),
    "LUMINUS_SERAING": OwnerEntity("LUMINUS_SERAING", "Luminus Seraing 2.0 SA (Luminus 49 % with exclusive control; other 51 % not identified)", (), ""),
    "ENBW": OwnerEntity("ENBW", "EnBW Energie Baden-Württemberg AG group", (), "EBK.DE is not in the universe"),
    "VATTENFALL": OwnerEntity("VATTENFALL", "Vattenfall AB", (), ""),
    "LEAG": OwnerEntity("LEAG", "Lausitz Energie (LEAG; EPH/PPF)", (), ""),
    "STEAG": OwnerEntity("STEAG", "STEAG / Iqony", (), ""),
    "STEAG_KBV": OwnerEntity("STEAG_KBV", "STEAG (EnBW-led KBV consortium before)", (), ""),
    "EPH": OwnerEntity("EPH", "EPH group (EP Produzione/TTEP, GazelEnergie, Saale Energie, Mehrum)", (), ""),
    "SWM": OwnerEntity("SWM", "Stadtwerke München", (), ""),
    "SW_BIELEFELD": OwnerEntity("SW_BIELEFELD", "Stadtwerke Bielefeld", (), ""),
    "RHEINENERGIE": OwnerEntity("RHEINENERGIE", "RheinEnergie AG", (), "RWE/innogy (20 %) and E.ON/Westenergie (20-24.2 %) minorities < 25 %: not modelled"),
    "STATKRAFT": OwnerEntity("STATKRAFT", "Statkraft", (), ""),
    "SWD": OwnerEntity("SWD", "Stadtwerke Düsseldorf (EnBW majority)", (), ""),
    "KMW": OwnerEntity("KMW", "Kraftwerke Mainz-Wiesbaden AG (municipal)", (), ""),
    "TRIANEL_HAMM": OwnerEntity("TRIANEL_HAMM", "Trianel Gaskraftwerk Hamm (municipal utilities)", (), ""),
    "TRIANEL_LUENEN": OwnerEntity("TRIANEL_LUENEN", "Trianel Kohlekraftwerk Lünen (municipal utilities)", (), ""),
    "MEHRUM_OWNERS": OwnerEntity("MEHRUM_OWNERS", "enercity 83.3 % / BS Energy 16.7 %", (), ""),
    "HKM": OwnerEntity("HKM", "Hüttenwerke Krupp Mannesmann", (), ""),
    "WIEN_ENERGIE": OwnerEntity("WIEN_ENERGIE", "Wien Energie (City of Vienna)", (), ""),
    "ILLWERKE_VKW": OwnerEntity("ILLWERKE_VKW", "illwerke vkw (Land Vorarlberg)", (), ""),
    "TIWAG": OwnerEntity("TIWAG", "TIWAG (Land Tirol)", (), ""),
    "BKW": OwnerEntity("BKW", "BKW Energie AG", (), ""),
    "WSW": OwnerEntity("WSW", "Wuppertaler Stadtwerke", (), ""),
    "ONYX": OwnerEntity("ONYX", "Onyx Power (Riverstone)", (), ""),
    "RESINVEST": OwnerEntity("RESINVEST", "ResInvest Group", (), ""),
    "MVV": OwnerEntity("MVV", "MVV Energie (MVV RHE)", (), ""),
    "DB_ENERGIE": OwnerEntity("DB_ENERGIE", "DB Energie (traction power share)", (), ""),
    "GKI_PARTNERS": OwnerEntity("GKI_PARTNERS", "N-ERGIE 25.2 %, Mainova 15.6 %, ENTEGA 9 % (GKI minorities)", (), ""),
    "SEO_OTHERS": OwnerEntity("SEO_OTHERS", "Société Électrique de l'Our - equity partners other than RWE", (), ""),
    "MARUBENI": OwnerEntity("MARUBENI", "Marubeni Corporation", (), ""),
    "VIESGO": OwnerEntity("VIESGO", "Viesgo (Macquarie / Wren House)", (), ""),
    "REPSOL": OwnerEntity("REPSOL", "Repsol", (), ""),
    "CONTOURGLOBAL": OwnerEntity("CONTOURGLOBAL", "ContourGlobal", (), ""),
    "AMOREBIETA_OWNERS": OwnerEntity("AMOREBIETA_OWNERS", "ArcLight, then Castleton Commodities / White Summit (from 2019-11)", (), ""),
    "BBE_OWNERS": OwnerEntity("BBE_OWNERS", "Bahía de Bizkaia Electricidad (BP 75 % → Gunvor, EVE 25 %)", (), ""),
    "CEPSA": OwnerEntity("CEPSA", "Cepsa (Moeve)", (), ""),
    "TOTALENERGIES": OwnerEntity("TOTALENERGIES", "TotalEnergies", (), ""),
    "ALPIQ": OwnerEntity("ALPIQ", "Alpiq", (), ""),
    "MASAVEU": OwnerEntity("MASAVEU", "Corporación Masaveu", (), ""),
    "ACCIONA": OwnerEntity("ACCIONA", "Acciona Energía (inferred from the unit name; low confidence)", (), ""),
    "EDISON": OwnerEntity("EDISON", "Edison S.p.A. (EDF group)", (), ""),
    "ENIPOWER": OwnerEntity("ENIPOWER", "EniPower (Eni)", (), ""),
    "AXPO": OwnerEntity("AXPO", "Axpo", (), ""),
    "SORGENIA": OwnerEntity("SORGENIA", "Sorgenia (banks 2015-2020, F2i/Asterion from 2020)", (), "Verbund's ~46 % was written down to zero at 2013-12-31 and transferred 2015-03-27 - not modelled"),
    "ISAB": OwnerEntity("ISAB", "ISAB S.r.l. (Lukoil → GOI Energy 2023 → Ludoil)", (), "ERG exited ISAB Energy in 2014"),
    "SARAS": OwnerEntity("SARAS", "Saras / Sarlux (Vitol since 2024)", (), ""),
    "ROSEN_JV": OwnerEntity("ROSEN_JV", "Rosen Rosignano Energia (Engie majority until 2017-05-15, Solvay-led since)", (), ""),
})

PLANTS: Final[tuple[Plant, ...]] = (
    Plant(
        "be_doel_1_2", "Doel 1-2", site="Doel", country="BE", technology=NUCLEAR,
        units=(
            _pu("22WDOELX1000076X", "DOEL 1", "B14", NUCLEAR, 445.0, 2015, 2025, ("22WDOELX1150076X", ), closed_on="2025-02-15"),
            _pu("22WDOELX2000077N", "DOEL 2", "B14", NUCLEAR, 445.0, 2015, 2025, ("22WDOELX2150077N", ), closed_on="2025-12-01"),
        ),
        zones=(ZonePeriod("BE", None, None),),
        stakes=(_s("ENGIE", 1.0),),
        operator="Electrabel", closed_on="2025-12-01", closure_note="Doel 1 shut 2025-02-14, Doel 2 2025-11-30", confidence="high",
        sources=("https://en.newsroom.engie.com/assets/universal-registration-document-2025-pdf-70304-314df.html?dl=1",),
    ),
    Plant(
        "be_doel_3_4", "Doel 3-4", site="Doel", country="BE", technology=NUCLEAR,
        units=(
            _pu("22WDOELX3000078D", "DOEL 3", "B14", NUCLEAR, 1006.0, 2015, 2022, ("22WDOELX3150078D", ), closed_on="2022-09-24"),
            _pu("22WDOELX40000793", "DOEL 4", "B14", NUCLEAR, 1039.0, 2015, 2026, ("22WDOELX41500793", )),
        ),
        zones=(ZonePeriod("BE", None, None),),
        stakes=(_s("ENGIE", 0.89807, None, "2025-03-14", source="https://en.newsroom.engie.com/assets/universal-registration-document-2025-pdf-70304-314df.html?dl=1"), _s("BE_NUC", 0.89807, "2025-03-14", None, source="https://en.newsroom.engie.com/assets/universal-registration-document-2025-pdf-70304-314df.html?dl=1"), _s("LUMINUS", 0.10193, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="Electrabel", closure_note="Doel 3 shut 2022-09-23; Doel 4 extended to 2035 (BE-NUC)", confidence="high",
        sources=("https://en.newsroom.engie.com/assets/universal-registration-document-2025-pdf-70304-314df.html?dl=1", "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:52024AS106107", "https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
        note="On 2026-04-30 the Belgian State and Engie signed a letter of intent on a takeover of Engie's Belgian nuclear business - not closed at the registry date.",
    ),
    Plant(
        "be_tihange_1", "Tihange 1", site="Tihange", country="BE", technology=NUCLEAR,
        units=(
            _pu("22WTIHANG000239G", "TIHANGE 1N", "B14", NUCLEAR, 481.0, 2015, 2025, ("22WTIHANG150239G", )),
            _pu("22WTIHANG000240V", "TIHANGE 1S", "B14", NUCLEAR, 481.0, 2015, 2025, ("22WTIHANG150240V", )),
        ),
        zones=(ZonePeriod("BE", None, None),),
        stakes=(_s("ENGIE", 0.5, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"), _s("EDF", 0.5, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="Electrabel", closed_on="2025-10-01", closure_note="shut 2025-09-30", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
        note="The 50 % co-owner is EDF SA (not Luminus).",
    ),
    Plant(
        "be_tihange_2_3", "Tihange 2-3", site="Tihange", country="BE", technology=NUCLEAR,
        units=(
            _pu("22WTIHANG000241T", "TIHANGE 2", "B14", NUCLEAR, 1008.0, 2015, 2023, ("22WTIHANG150241T", ), closed_on="2023-02-01"),
            _pu("22WTIHANG000242R", "TIHANGE 3", "B14", NUCLEAR, 1045.8, 2015, 2026, ("22WTIHANG150242R", )),
        ),
        zones=(ZonePeriod("BE", None, None),),
        stakes=(_s("ENGIE", 0.89807, None, "2025-03-14", source="https://en.newsroom.engie.com/assets/universal-registration-document-2025-pdf-70304-314df.html?dl=1"), _s("BE_NUC", 0.89807, "2025-03-14", None, source="https://en.newsroom.engie.com/assets/universal-registration-document-2025-pdf-70304-314df.html?dl=1"), _s("LUMINUS", 0.10193, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="Electrabel", closure_note="Tihange 2 shut 2023-01-31; Tihange 3 extended to 2035 (BE-NUC)", confidence="high",
        sources=("https://en.newsroom.engie.com/assets/universal-registration-document-2025-pdf-70304-314df.html?dl=1", "https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "be_coo", "Coo-Trois-Ponts", site="Coo-Trois-Ponts", country="BE", technology=HYDRO_PUMPED,
        units=(
            _pu("22WCOOXIX000067T", "COO I T", "B10", HYDRO_PUMPED, 474.0, 2015, 2026, ("22WCOOX1X0000481", "22WCOOX2X0000521", "22WCOOX3X000055N", )),
            _pu("22WCOOXII000070C", "COO II T", "B10", HYDRO_PUMPED, 690.0, 2015, 2026, ("22WCOOX4X0000588", "22WCOOX5X000061A", "22WCOOX6X000064W", )),
        ),
        zones=(ZonePeriod("BE", None, None),),
        stakes=(_s("ENGIE", 1.0),),
        operator="Electrabel", confidence="high",
        sources=("https://en.newsroom.engie.com/assets/universal-registration-document-2025-pdf-70304-314df.html?dl=1",),
    ),
    Plant(
        "be_flemalle", "Flémalle CCGT", site="Flémalle", country="BE", technology=GAS,
        units=(
            _pu("22W20220520----B", "Flémalle CCGT", "B04", GAS, 890.0, 2025, 2026, ("22W20220519----1", )),
        ),
        zones=(ZonePeriod("BE", None, None),),
        stakes=(_s("ENGIE", 1.0),),
        operator="Engie", confidence="medium",
        sources=("https://corporate.engie.be/en/press/release/mission-accomplished-engies-flemalle-power-plant-now-ready-support-grid",),
        note="commercial operation 2025-10-31",
    ),
    Plant(
        "be_seraing_tgv", "Seraing TGV (Luminus)", site="Seraing", country="BE", technology=GAS,
        units=(
            _pu("22W201806271---D", "EDF Luminus Seraing TGV", "B04", GAS, 470.0, 2018, 2026, ("22W201806282---2", "22W201806283---Y", "22W201806284---T", )),
        ),
        zones=(ZonePeriod("BE", None, None),),
        stakes=(_s("LUMINUS", 1.0),),
        operator="Luminus", confidence="medium",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
        note="converted to a 310 MW open-cycle unit in spring 2025",
    ),
    Plant(
        "be_seraing_2", "Seraing 2.0 CCGT", site="Seraing", country="BE", technology=GAS,
        units=(
            _pu("22W20231024----8", "Luminus Seraing 2.0 CCGT", "B04", GAS, 875.42, 2025, 2026, ("22W20231025----2", "22W20231026----X", )),
        ),
        zones=(ZonePeriod("BE", None, None),),
        stakes=(_s("LUMINUS_SERAING", 1.0),),
        operator="Luminus", confidence="medium",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf", "https://www.gem.wiki/Seraing_power_station",),
        note="Luminus Seraing 2.0 SA: Luminus 49 % with exclusive control, the other 51 % not identified; no universe owner",
    ),
    Plant(
        "lu_vianden", "Vianden pumped storage", site="Vianden", country="LU", technology=HYDRO_PUMPED,
        units=(
            _pu("11WD72VIA2H-KW-0", "Vianden", "B10", HYDRO_PUMPED, 1294.0, 2015, 2026, ("11WD72VIA2H--10R", "11WD72VIA2H--11P", "11WD7VIAN2H-1-1O", "11WD7VIAN2H-1-2M", "11WD7VIAN2H-1-3K", "11WD7VIAN2H-1-4I", "11WD7VIAN2H-2-5C", "11WD7VIAN2H-2-6A", "11WD7VIAN2H-2-78", "11WD7VIAN2H-2-86", "11WD7VIAN2H-2-94", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0, kind="drawing_right", source="https://benelux.rwe.com/en/locations-and-projects/vianden-pumped-storage-power-plant/"),),
        operator="Société Électrique de l'Our", confidence="medium",
        sources=("https://tresorerie.public.lu/fr/participations/personne_morale_droit_prive/cotees_en_bourse/19512200047.html", "https://benelux.rwe.com/en/locations-and-projects/vianden-pumped-storage-power-plant/",),
        note="Equity: SEO S.A. (RWE 40.3 %, Grand Duchy 40.4 %, others). RWE holds the contractual right to use the turbine capacity, so its outage exposure is the usage right (1.0), not the equity.",
    ),
    Plant(
        "fi_olkiluoto_1_2", "Olkiluoto 1-2", site="Olkiluoto", country="FI", technology=NUCLEAR,
        units=(
            _pu("44W-T-YV-0000026", "Olkiluoto 1", "B14", NUCLEAR, 890.0, 2015, 2026, ("44W-T-YV-100005U", )),
            _pu("44W-T-YV-0000034", "Olkiluoto 2", "B14", NUCLEAR, 890.0, 2015, 2026, ("44W-T-YV-100006S", )),
        ),
        zones=(ZonePeriod("FI", None, None),),
        stakes=(_s("TVO_A", 1.0, source="https://mb.cision.com/Public/15253/3927434/97e460c4e5167762.pdf"),),
        operator="TVO", confidence="high",
        sources=("https://mb.cision.com/Public/15253/3927434/97e460c4e5167762.pdf", "https://www.tvo.fi/TVOgroup",),
    ),
    Plant(
        "fi_olkiluoto_3", "Olkiluoto 3", site="Olkiluoto", country="FI", technology=NUCLEAR,
        units=(
            _pu("44W-T-YV-0000042", "Olkiluoto 3", "B14", NUCLEAR, 1600.0, 2015, 2026, ("44W-T-YV-100007Q", )),
        ),
        zones=(ZonePeriod("FI", None, None),),
        stakes=(_s("TVO_B", 1.0, source="https://mb.cision.com/Public/15253/3927434/97e460c4e5167762.pdf"),),
        operator="TVO", confidence="high",
        sources=("https://mb.cision.com/Public/15253/3927434/97e460c4e5167762.pdf",),
        note="first grid connection 2022-03-12, regular production from 2023-04-16",
    ),
    Plant(
        "fi_loviisa", "Loviisa 1-2", site="Loviisa", country="FI", technology=NUCLEAR,
        units=(
            _pu("44W-T-YV-000000A", "Loviisa 1", "B14", NUCLEAR, 496.0, 2015, 2026, ("44W-T-YV-1000003", "44W-T-YV-1000011", )),
            _pu("44W-T-YV-0000018", "Loviisa 2", "B14", NUCLEAR, 496.0, 2015, 2026, ("44W-T-YV-100003Y", "44W-T-YV-100004W", )),
        ),
        zones=(ZonePeriod("FI", None, None),),
        stakes=(_s("FORTUM", 1.0),),
        operator="Fortum", confidence="high",
        sources=("https://mb.cision.com/Public/15253/3927434/97e460c4e5167762.pdf",),
    ),
    Plant(
        "fi_meri_pori", "Meri-Pori", site="Meri-Pori", country="FI", technology=HARD_COAL,
        units=(
            _pu("44W-T-LV-000003N", "Meri-Pori", "B05", HARD_COAL, 565.0, 2015, 2026, ("44W-T-LV-100005C", )),
        ),
        zones=(ZonePeriod("FI", None, None),),
        stakes=(_s("FORTUM", 0.545, None, "2019-01-01"), _s("TVO_C", 0.455, None, "2019-01-01"), _s("FORTUM", 1.0, "2019-01-01", None),),
        operator="Fortum", closure_note="peak-load reserve 2017-07..2022-06 and 2020-07..; emergency reserve 2024-04..2026-12; final closure announced for 2027-03-01", confidence="medium",
        sources=("https://www.pohjolanvoima.fi/wp-content/uploads/2020/09/26650-Pohjolan_Voima_Financial_Statements_2018-1.pdf", "https://www.fortum.com/media/2019/12/fortums-meri-pori-power-plant-selected-peak-load-reserve-capacity-system-period-1-july-2020-30-june-2022",),
        note="TVO's 45.5 % (C series) passed to Fortum on 2018-12-31 (economic from 2019-01-01, legal July 2020).",
    ),
    Plant(
        "fi_inkoo", "Inkoo", site="Inkoo", country="FI", technology=HARD_COAL,
        units=(
            _pu("44W-T-LV-000001R", "Inkoo", "B05", HARD_COAL, 695.0, 2015, 2017, ("44W-T-LV-100000M", "44W-T-LV-100001K", "44W-T-LV-100002I", )),
        ),
        zones=(ZonePeriod("FI", None, None),),
        stakes=(_s("FORTUM", 1.0),),
        operator="Fortum", closure_note="power production ended Feb-2014 (mothballed); listed by ENTSO-E until 2017", confidence="medium",
        sources=("https://www.fortum.com/media/2013/08/fortum-discontinue-electricity-production-inkoo-coal-fired-power-plant-finland",),
    ),
    Plant(
        "at_mellach_gdk", "GDK Mellach", site="Mellach", country="AT", technology=GAS,
        units=(
            _pu("14W-WGM-KW-----J", "GDK-Mellach", "B04", GAS, 838.0, 2015, 2026, ("14W-WGM1-M1----5", "14W-WGM2-M1----X", )),
        ),
        zones=(ZonePeriod("AT", None, None),),
        stakes=(_s("VERBUND", 1.0),),
        operator="Verbund", confidence="high",
        sources=("https://www.sn.at/wirtschaft/oesterreich/verbund-blaest-mellach-verkauf-ab-und-betreibt-anlage-weiter-art-210515",),
    ),
    Plant(
        "at_theiss", "Kraftwerk Theiß", site="Theiß", country="AT", technology=GAS,
        units=(
            _pu("14W-KW-THE-EVN-7", "Kraftwerk Theiß", "B04", GAS, 765.0, 2015, 2026, ("14W-KW-THE--M3-U", "14W-KW-THE--M5-O", "14W-KW-THE-KO--3", "14W-KW-THE-M2--7", )),
        ),
        zones=(ZonePeriod("AT", None, None),),
        stakes=(_s("EVN", 1.0),),
        operator="EVN", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Thei%C3%9F",),
    ),
    Plant(
        "at_simmering", "KW Simmering", site="Simmering", country="AT", technology=GAS,
        units=(
            _pu("14W-PROD-SIM---P", "KW Simmering", "B04", GAS, 1349.2, 2015, 2026, ("14W-GEN-SIM1---Z", "14W-GEN-SIM3---P", "14WGEN-SIM1DT--C", "14WGEN-SIM1GT41F", "14WGEN-SIM1GT42D", "14WGEN-SIM3DT--0", )),
        ),
        zones=(ZonePeriod("AT", None, None),),
        stakes=(_s("WIEN_ENERGIE", 1.0),),
        operator="Wien Energie", confidence="medium",
    ),
    Plant(
        "at_limberg", "Limberg II + III (Kaprun)", site="Limberg", country="AT", technology=HYDRO_PUMPED,
        units=(
            _pu("14W-TKP-KW-----I", "Limberg II", "B10", HYDRO_PUMPED, 481.0, 2015, 2026, ("14W-TKP-TU-----Y", "14W-TKPKWTU1---2", "14W-TKPKWTU2---Y", )),
            _pu("14WTK3KW-------1", "Limberg III", "B10", HYDRO_PUMPED, 480.0, 2025, 2026, ("14WTK3KWTU1----D", "14WTK3KWTU2----7", )),
        ),
        zones=(ZonePeriod("AT", None, None),),
        stakes=(_s("VERBUND", 1.0),),
        operator="Verbund", confidence="high",
        sources=("https://www.verbund.com/de/konzern/news-presse/presseaussendungen/2025/9/12/eroeffnung-limberg-iii",),
        note="Limberg III in operation since 2025 (opened 2025-09-12)",
    ),
    Plant(
        "at_malta_hauptstufe", "Malta-Hauptstufe", site="Malta", country="AT", technology=HYDRO_PUMPED,
        units=(
            _pu("14W-DMH-KW-----9", "Malta-Hauptstufe", "B10", HYDRO_PUMPED, 730.0, 2015, 2026, ("14W-DMH-TU-----P", "14W-DMHKWTU1---U", "14W-DMHKWTU2---P", "14W-DMHKWTU3---K", "14W-DMHKWTU4---F", )),
        ),
        zones=(ZonePeriod("AT", None, None),),
        stakes=(_s("VERBUND", 1.0),),
        operator="Verbund", confidence="medium",
    ),
    Plant(
        "at_duernrohr_verbund", "Dürnrohr (Verbund unit)", site="Dürnrohr", country="AT", technology=HARD_COAL,
        units=(
            _pu("14W-WDR-KW-----2", "DKW Dürnrohr", "B05", HARD_COAL, 380.0, 2015, 2015, ("14W-WDR-M1-----I", )),
        ),
        zones=(ZonePeriod("AT", None, None),),
        stakes=(_s("VERBUND", 1.0),),
        operator="Verbund", closed_on="2015-05-01", closure_note="shut 2015-04-30", confidence="medium",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_D%C3%BCrnrohr",),
    ),
    Plant(
        "at_duernrohr_evn", "Dürnrohr (EVN unit)", site="Dürnrohr", country="AT", technology=HARD_COAL,
        units=(
            _pu("14W-KW-DU2-EVN-K", "Kraftwerk Dürnrohr", "B05", HARD_COAL, 381.4, 2015, 2020, ("14W-KW-DUE-EVN-A", )),
        ),
        zones=(ZonePeriod("AT", None, None),),
        stakes=(_s("EVN", 1.0),),
        operator="EVN", closed_on="2019-08-03", closure_note="coal generation ended 2019-08-02", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_D%C3%BCrnrohr",),
    ),
    Plant(
        "pt_alqueva", "Alqueva I+II", site="Alqueva", country="PT", technology=HYDRO_PUMPED,
        units=(
            _pu("16WALQUE-------F", "Alqueva", "B10", HYDRO_PUMPED, 508.0, 2015, 2026, ("16W-ALQUE1-----X", "16W-ALQUE2-----Q", "16W-ALQUE3-----J", "16W-ALQUE4-----C", )),
            _pu("16WALQUEII-----Q", "Alqueva II", "B10", HYDRO_PUMPED, 254.0, 2015, 2016, ("16W-ALQUE3-----J", "16W-ALQUE4-----C", )),
        ),
        zones=(ZonePeriod("PT", None, None),),
        stakes=(_s("EDP", 1.0),),
        operator="EDP Produção", confidence="medium",
    ),
    Plant(
        "pt_alto_lindoso", "Alto Lindoso", site="Alto Lindoso", country="PT", technology=HYDRO_RESERVOIR,
        units=(
            _pu("16WALINDO------J", "Alto Lindoso", "B12", HYDRO_RESERVOIR, 630.0, 2015, 2026, ("16WALINDO1-----5", "16WALINDO2-----Z", )),
        ),
        zones=(ZonePeriod("PT", None, None),),
        stakes=(_s("EDP", 1.0),),
        operator="EDP Produção", confidence="medium",
    ),
    Plant(
        "pt_frades_2", "Frades II (Venda Nova III)", site="Frades II", country="PT", technology=HYDRO_PUMPED,
        units=(
            _pu("16WFRADE2------F", "Frades II", "B10", HYDRO_PUMPED, 780.0, 2017, 2026, ("16WFRADEG3-----N", "16WFRADEG4-----G", )),
        ),
        zones=(ZonePeriod("PT", None, None),),
        stakes=(_s("EDP", 1.0),),
        operator="EDP Produção", confidence="medium",
        sources=("https://www.gem.wiki/Venda_Nova_III_hydroelectric_plant",),
    ),
    Plant(
        "pt_gouvaes", "Gouvães pumped storage (Tâmega)", site="Gouvães", country="PT", technology=HYDRO_PUMPED,
        units=(
            _pu("16WGVAES-------R", "Gouvães", "B10", HYDRO_PUMPED, 880.0, 2022, 2026, ("18W000000000MKI9", "18W000000000MKJ7", "18W000000000MKK5", "18W000000000MKL3", )),
        ),
        zones=(ZonePeriod("PT", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="high",
        sources=("https://www.iberdrola.com/press-room/news/detail/Iberdrola-connects-tamega-giga-battery",),
        note="first 220 MW unit 2022-01, inaugurated 2022-07-18",
    ),
    Plant(
        "pt_lares", "Lares CCGT", site="Lares", country="PT", technology=GAS,
        units=(
            _pu("16WLARES-------R", "Lares", "B04", GAS, 826.0, 2015, 2026, ("16WLARES1------B", "16WLARES2------3", )),
        ),
        zones=(ZonePeriod("PT", None, None),),
        stakes=(_s("EDP", 1.0),),
        operator="EDP Produção", confidence="medium",
    ),
    Plant(
        "pt_ribatejo", "Ribatejo CCGT", site="Ribatejo", country="PT", technology=GAS,
        units=(
            _pu("16WRIBATE------E", "Ribatejo", "B04", GAS, 1176.0, 2015, 2026, ("16WRIBATE1-----0", "16WRIBATE2-----U", "16WRIBATE3-----N", )),
        ),
        zones=(ZonePeriod("PT", None, None),),
        stakes=(_s("EDP", 1.0),),
        operator="EDP Produção", confidence="medium",
    ),
    Plant(
        "pt_sines", "Sines", site="Sines", country="PT", technology=HARD_COAL,
        units=(
            _pu("16WSINES-------W", "Sines", "B05", HARD_COAL, 1180.0, 2015, 2021, ()),
        ),
        zones=(ZonePeriod("PT", None, None),),
        stakes=(_s("EDP", 1.0),),
        operator="EDP Produção", closed_on="2021-01-15", closure_note="last generation 2021-01-14", confidence="high",
        sources=("https://econews.pt/2021/01/15/sines-plant-closes-ahead-of-schedule-due-to-market-developments/",),
    ),
    Plant(
        "pt_pego_coal", "Pego (coal, Tejo Energia)", site="Pego", country="PT", technology=HARD_COAL,
        units=(
            _pu("16WRPG---------5", "Pego", "B05", HARD_COAL, 576.0, 2015, 2021, ("16WRPG01-------E", "16WRPG02-------5", )),
        ),
        zones=(ZonePeriod("PT", None, None),),
        stakes=(_s("TRUSTENERGY", 0.5625, None, "2024-11-18"), _s("ENGIE", 0.5625, "2024-11-18", None), _s("ENDESA", 0.4375, source="https://www.banktrack.org/project/pego_power_station"),),
        operator="Tejo Energia", closed_on="2021-12-01", closure_note="PPA end 2021-11-30", confidence="medium",
        sources=("https://jornaleconomico.sapo.pt/noticias/trustenergy-franceses-e-japoneses-concluem-divorcio/", "https://www.banktrack.org/project/pego_power_station",),
        note="Endesa's share is also reported as 44 %; split confirmed for 2021-22 only.",
    ),
    Plant(
        "pt_pego_ccgt", "Pego CCGT (Elecgas)", site="Pego", country="PT", technology=GAS,
        units=(
            _pu("16WPEGO--------O", "Pego C.C.", "B04", GAS, 837.0, 2015, 2026, ("16WPEGO3-------P", "16WPEGO4-------G", )),
        ),
        zones=(ZonePeriod("PT", None, None),),
        stakes=(_s("ENDESA", 0.5), _s("TRUSTENERGY", 0.5, None, "2024-11-18"), _s("ENGIE", 0.5, "2024-11-18", None),),
        operator="Elecgas", confidence="medium",
        sources=("https://jornaleconomico.sapo.pt/noticias/trustenergy-franceses-e-japoneses-concluem-divorcio/", "https://www.power-technology.com/marketdata/power-plant-profile-elecgas-pego-combined-cycle-power-plant-portugal/",),
    ),
    Plant(
        "pt_tapada_outeiro", "Tapada do Outeiro CCGT (Turbogás)", site="Tapada do Outeiro", country="PT", technology=GAS,
        units=(
            _pu("16WRTG---------V", "T.Outeiro C.C.", "B04", GAS, 990.0, 2015, 2026, ("16WRTG01-------3", "16WRTG02-------V", "16WRTG03-------M", )),
        ),
        zones=(ZonePeriod("PT", None, None),),
        stakes=(_s("TRUSTENERGY", 1.0, None, "2024-11-18"), _s("MARUBENI", 1.0, "2024-11-18", None),),
        operator="Turbogás", confidence="high",
        sources=("https://jornaleconomico.sapo.pt/noticias/trustenergy-franceses-e-japoneses-concluem-divorcio/",),
    ),
    Plant(
        "de_bergkamen", "Bergkamen", site="Bergkamen", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD7BERG1S--KWB", "Bergkamen", "B05", HARD_COAL, 717.0, 2015, 2026, ("11WD7BERG1S--A-X", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 0.51, None, "2019-01-01", precision_from="month", precision_to="month"), _s("STEAG", 0.49, None, "2019-01-01", precision_from="month", precision_to="month"), _s("STEAG", 1.0, "2019-01-01", None, precision_from="month", precision_to="month"),),
        operator="STEAG", closure_note="grid reserve since 2024-04 (after the 2022-24 market return)", confidence="medium",
        sources=("https://www.finanznachrichten.de/nachrichten-2018-11/45327701-rwe-gibt-mehrheitsanteil-am-kraftwerk-bergkamen-an-steag-ab-015.htm",),
        note="STEAG call option announced 2018-11-20 'zum Jahresende'; exact closing day not confirmed.",
    ),
    Plant(
        "de_bexbach", "Bexbach", site="Bexbach", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD7MITB1C----N", "Bexbach", "B05", HARD_COAL, 726.0, 2015, 2026, ("11WD7MITB1C---A1", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("STEAG_KBV", 1.0),),
        operator="STEAG", closure_note="system-relevant reserve; market 2022-10-28..2024-03", confidence="medium",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Bexbach",),
    ),
    Plant(
        "de_brokdorf", "Brokdorf", site="Brokdorf", country="DE", technology=NUCLEAR,
        units=(
            _pu("11WD2BRKW000294C", "Brokdorf", "B14", NUCLEAR, 1410.0, 2015, 2021, ("11WD2BROK000123P", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("EON", 0.8), _s("VATTENFALL", 0.2),),
        operator="PreussenElektra", closed_on="2022-01-01", closure_note="shut 2021-12-31", confidence="high",
        sources=("https://en.wikipedia.org/wiki/Brokdorf_Nuclear_Power_Plant",),
    ),
    Plant(
        "de_datteln_4", "Datteln 4", site="Datteln", country="DE", technology=HARD_COAL,
        units=(
            _pu("11W0-0000-0043-Z", "Datteln", "B05", HARD_COAL, 1052.0, 2017, 2026, ("11W0-0000-0044-W", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("UNIPER", 1.0, None, "2025-12-01"), _s("RESINVEST", 1.0, "2025-12-01", None),),
        operator="Uniper", confidence="high",
        sources=("https://www.uniper.energy/news/uniper-successfully-closes-sale-of-datteln-4-coal-fired-power-plant",),
        note="commercial operation 2020-05-30",
    ),
    Plant(
        "de_emsland_ccgt", "Emsland CCGT (Lingen)", site="Emsland", country="DE", technology=GAS,
        units=(
            _pu("11WD7EMSL-G-KW-T", "Emsland", "B04", GAS, 1820.0, 2015, 2026, ("11WD7EMSL-G-BLB0", "11WD7EMSL-G-BLCZ", "11WD7EMSL1G-GUD9", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0),),
        operator="RWE", confidence="medium",
    ),
    Plant(
        "de_emsland_kke", "Emsland nuclear (KKE)", site="Emsland", country="DE", technology=NUCLEAR,
        units=(
            _pu("11WD7KKE-1K--KW5", "Emsland", "B14", NUCLEAR, 1336.0, 2015, 2023, ("11WD7KKE-1K-BLAZ", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 0.875, None, "2019-09-30", source="https://www.rwe.com/-/media/RWE/documents/05-investor-relations/finanzkalendar-und-veroeffentlichungen/2019-Q3/RWE-interim-statement-Q1-Q3-2019.pdf"), _s("EON", 0.125, None, "2019-09-30", source="https://www.rwe.com/-/media/RWE/documents/05-investor-relations/finanzkalendar-und-veroeffentlichungen/2019-Q3/RWE-interim-statement-Q1-Q3-2019.pdf"), _s("RWE", 1.0, "2019-09-30", None, source="https://www.rwe.com/-/media/RWE/documents/05-investor-relations/finanzkalendar-und-veroeffentlichungen/2019-Q3/RWE-interim-statement-Q1-Q3-2019.pdf"),),
        operator="RWE", closed_on="2023-04-16", closure_note="shut 2023-04-15", confidence="high",
        sources=("https://www.rwe.com/-/media/RWE/documents/05-investor-relations/finanzkalendar-und-veroeffentlichungen/2019-Q3/RWE-interim-statement-Q1-Q3-2019.pdf",),
        note="E.ON/RWE asset swap: RWE books E.ON's 12.5 % with effect from 2019-09-30.",
    ),
    Plant(
        "de_franken_1", "Franken I", site="Franken I", country="DE", technology=GAS,
        units=(
            _pu("11WD2GEBE000177K", "Franken I", "B04", GAS, 823.0, 2015, 2026, ("11WD2GE2D000056A", "11WD2GEB1000055R", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("UNIPER", 1.0),),
        reserve=(ReservePeriod(None, None, "grid reserve since 2013"),),
        operator="Uniper", closure_note="system-relevant (grid) reserve since 2013", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Franken_I",),
    ),
    Plant(
        "de_frimmersdorf", "Frimmersdorf", site="Frimmersdorf", country="DE", technology=LIGNITE,
        units=(
            _pu("11WD7FRIM2B-KW-M", "Frimmersdorf", "B02", LIGNITE, 580.0, 2015, 2017, ("11WD7FRIM2B--P-G", "11WD7FRIM2B--Q-D", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0),),
        operator="RWE", closed_on="2017-10-01", closure_note="lignite standby reserve 2017-10-01..2021-09-30", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Frimmersdorf",),
    ),
    Plant(
        "de_gersteinwerk", "Gersteinwerk", site="Gersteinwerk", country="DE", technology=GAS,
        units=(
            _pu("11WD7GERS-X-KW-C", "Gersteinwerk", "B04", GAS, 2003.0, 2015, 2026, ("11WD7GERS-G-BLF3", "11WD7GERS-G-BLG1", "11WD7GERS-G-BLIY", "11WD7GERS1S-K2-7", "11WD7GERS5S-K1-J", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0),),
        operator="RWE", closure_note="coal part of block K closed 2019-03-29; F2/G2 in capacity reserve since 2020-10", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Gersteinwerk",),
    ),
    Plant(
        "de_gkm_rwe", "GKM Mannheim - RWE share (Amprion entry)", site="GKM Mannheim", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD4GKM-2CD7--7", "GKM AG Amprion", "B05", HARD_COAL, 691.7, 2015, 2026, ("11W0-0000-0006-5", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0, kind="drawing_right", source="https://www.gkm.de/unternehmen/"),),
        operator="GKM AG", confidence="medium",
        sources=("https://www.gkm.de/unternehmen/",),
        note="GKM AG: RWE 40 %, EnBW 32 %, MVV 28 %. ENTSO-E splits the plant by marketing party: this entry is 40 % of the non-DB capacity (0.40 × 1 729.3 = 691.7 MW) = RWE's share.",
    ),
    Plant(
        "de_gkm_enbw_mvv", "GKM Mannheim - EnBW/MVV share (TransnetBW entry)", site="GKM Mannheim", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD4GKM-2CD4--J", "GKM AG TNG", "B05", HARD_COAL, 1037.3, 2015, 2026, ("11W0-0000-0005-8", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("ENBW", 0.5333, kind="drawing_right"), _s("MVV", 0.4667, kind="drawing_right"),),
        operator="GKM AG", confidence="medium",
        note="60 % of the non-DB capacity (0.60 × 1 729.3 = 1 037.6 MW) = EnBW 32 % + MVV 28 %.",
    ),
    Plant(
        "de_gkm_db", "GKM Mannheim - DB Energie traction share", site="GKM Mannheim", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD4GKM-XCD0--3", "GKM AG DBEnergie", "B05", HARD_COAL, 254.0, 2015, 2026, ("11W0-0000-0004-B", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("DB_ENERGIE", 1.0, kind="drawing_right"),),
        operator="GKM AG", confidence="medium",
    ),
    Plant(
        "de_grafenrheinfeld", "Grafenrheinfeld", site="Grafenrheinfeld", country="DE", technology=NUCLEAR,
        units=(
            _pu("11WD2GRKW000295T", "Grafenrheinfeld", "B14", NUCLEAR, 1275.0, 2015, 2015, ("11WD2GRAF000047F", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("EON", 1.0),),
        operator="PreussenElektra", closed_on="2015-06-28", closure_note="shut 2015-06-27", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kernkraftwerk_Grafenrheinfeld",),
    ),
    Plant(
        "de_grohnde", "Grohnde", site="Grohnde", country="DE", technology=NUCLEAR,
        units=(
            _pu("11WD2GHKW000296G", "Grohnde", "B14", NUCLEAR, 1360.0, 2015, 2021, ("11WD2GROH000049H", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("EON", 0.833), _s("SW_BIELEFELD", 0.167),),
        operator="PreussenElektra", closed_on="2022-01-01", closure_note="shut 2021-12-31", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kernkraftwerk_Grohnde",),
    ),
    Plant(
        "de_dormagen", "GuD Dormagen", site="Dormagen", country="DE", technology=GAS,
        units=(
            _pu("11WD7BRAU5G-KW-N", "GuD Dormagen", "B04", GAS, 586.0, 2015, 2026, ("11WD7BRAU5G-GUDH", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0),),
        operator="RWE", confidence="medium",
        sources=("https://www.rwe.com/en/the-group/countries-and-locations/dormagen-ccgt-plant/",),
    ),
    Plant(
        "de_gundremmingen", "Gundremmingen B/C", site="Gundremmingen", country="DE", technology=NUCLEAR,
        units=(
            _pu("11WD7KRBG1K-KW-V", "Gundremmingen", "B14", NUCLEAR, 2572.0, 2015, 2021, ("11WD7KRBG1KD7-BE", "11WD7KRBG1KD7-CC", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 0.75, None, "2019-09-30", source="https://www.rwe.com/-/media/RWE/documents/05-investor-relations/finanzkalendar-und-veroeffentlichungen/2019-Q3/RWE-interim-statement-Q1-Q3-2019.pdf"), _s("EON", 0.25, None, "2019-09-30", source="https://www.rwe.com/-/media/RWE/documents/05-investor-relations/finanzkalendar-und-veroeffentlichungen/2019-Q3/RWE-interim-statement-Q1-Q3-2019.pdf"), _s("RWE", 1.0, "2019-09-30", None, source="https://www.rwe.com/-/media/RWE/documents/05-investor-relations/finanzkalendar-und-veroeffentlichungen/2019-Q3/RWE-interim-statement-Q1-Q3-2019.pdf"),),
        operator="RWE", closed_on="2022-01-01", closure_note="unit B shut 2017-12-31, unit C 2021-12-31", confidence="high",
        sources=("https://www.rwe.com/-/media/RWE/documents/05-investor-relations/finanzkalendar-und-veroeffentlichungen/2019-Q3/RWE-interim-statement-Q1-Q3-2019.pdf",),
    ),
    Plant(
        "de_herne", "Herne (units 3/4 coal, GuD Herne 6)", site="Herne", country="DE", technology=MIXED_THERMAL,
        units=(
            _pu("11WD7HERN2S--KWU", "Herne", "B05", HARD_COAL, 1068.0, 2015, 2026, ("11W0-0000-0245-J", "11WD7HERN2S--4-X", "11WD7HERN2S-3--W", )),
            _pu("11W0-0000-0708-1", "Herne", "B04", GAS, 608.1, 2023, 2026, ("11W0-0000-0245-J", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("STEAG", 1.0),),
        operator="STEAG", confidence="medium",
        note="the 1 068 MW entry aggregates Herne 3 (280), Herne 4 (460) and the Herne 6 generation unit",
    ),
    Plant(
        "de_heyden", "Heyden", site="Heyden", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD2HEKW000297X", "Heyden", "B05", HARD_COAL, 875.0, 2015, 2024, ("11WD2HEY40000638", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("UNIPER", 1.0),),
        operator="Uniper", closed_on="2024-10-01", closure_note="grid reserve 2021-01-01..2022-08-28; final shutdown 2024-09-30", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Heyden",),
    ),
    Plant(
        "de_altbach", "HKW Altbach/Deizisau", site="Altbach/Deizisau", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD4AL1KU1-S--E", "HKW Altbach/Deizisau", "B05", HARD_COAL, 769.0, 2015, 2026, ("11WD4AL1U1C1---T", "11WD4AL1U1C2---O", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("ENBW", 1.0),),
        operator="EnBW", confidence="medium",
    ),
    Plant(
        "de_heilbronn", "HKW Heilbronn", site="Heilbronn", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD4HLBR1CS---A", "HKW Heilbronn", "B05", HARD_COAL, 778.0, 2015, 2026, ("11WD4HLBR1C7---4", )),
            _pu("11WD4HLBR5CS---J", "HKW Heilbronn", "B05", HARD_COAL, 250.0, 2015, 2015, ("11WD4HLBR2C5---7", "11WD4HLBR5C6---I", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("ENBW", 1.0),),
        operator="EnBW", confidence="medium",
    ),
    Plant(
        "de_moorburg", "HKW Moorburg", site="Moorburg", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD8MOOR1C----G", "HKW Moorburg", "B05", HARD_COAL, 1600.0, 2015, 2021, ("11WD8MOOR1C---AV", "11WD8MOOR1C---BT", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("VATTENFALL", 1.0),),
        operator="Vattenfall", closed_on="2021-01-01", closure_note="coal-exit auction 2020; marketing ban 2021-01-01", confidence="high",
        sources=("https://www.zfk.de/energie/strom/elf-steinkohlekraftwerke-gehen-vom-netz",),
    ),
    Plant(
        "de_niehl", "HKW Niehl (Köln)", site="Niehl", country="DE", technology=GAS,
        units=(
            _pu("11WD7BOLA--KWNIK", "HKW Niehl", "B04", GAS, 866.0, 2015, 2026, ("11WD7BOLA5GDTN2T", "11WD7BOLA5GGTN2E", "11WD7OPLA1G--318", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RHEINENERGIE", 1.0),),
        operator="RheinEnergie", confidence="medium",
        sources=("https://de.wikipedia.org/wiki/Rheinenergie",),
    ),
    Plant(
        "de_reuter_west", "HKW Reuter West", site="Reuter West", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD8REUW1C----4", "HKW Reuter West", "B05", HARD_COAL, 564.0, 2015, 2026, ("11WD8REUW1C---DD", "11WD8REUW1C---EB", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("VATTENFALL", 1.0, None, "2024-05-01", precision_from="year", precision_to="year"), _s("BEW", 1.0, "2024-05-01", None, precision_from="year", precision_to="year"),),
        operator="Vattenfall / BEW", confidence="medium",
        note="sold with Vattenfall Wärme Berlin to the Land Berlin (BEW) in 2024; closing day not confirmed. No universe owner.",
    ),
    Plant(
        "de_huckingen", "Huckingen (HKM)", site="Huckingen", country="DE", technology=COAL_GAS,
        units=(
            _pu("11WD7HUCK2G--KWR", "Huckingen (HKM)", "B03", COAL_GAS, 600.0, 2015, 2026, ("11WD7HUCK2G--A-C", "11WD7HUCK2G--B-9", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("HKM", 1.0),),
        operator="RWE (service contract)", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Duisburg-Huckingen",),
        note="RWE sold its stake before 2015 and only operates the plant.",
    ),
    Plant(
        "de_ibbenbueren", "Ibbenbüren", site="Ibbenbüren", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD7IBBE2S--KW6", "Ibbenbüren", "B05", HARD_COAL, 791.0, 2015, 2021, ("11WD7IBBE2S--B-P", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0),),
        operator="RWE", closed_on="2021-01-01", closure_note="coal-exit auction 2020-12-01; marketing ban 2021-01-01", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Ibbenb%C3%BCren",),
    ),
    Plant(
        "de_ingolstadt", "Ingolstadt (oil)", site="Ingolstadt", country="DE", technology=OIL,
        units=(
            _pu("11WD2INGO0001783", "Ingolstadt", "B06", OIL, 772.0, 2015, 2021, ("11WD2ING3000058X", "11WD2ING4000059N", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("UNIPER", 1.0),),
        reserve=(ReservePeriod("2015-04-01", None, "grid reserve"),),
        operator="Uniper", closure_note="grid reserve since 2015-04-01", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Ingolstadt",),
    ),
    Plant(
        "de_irsching", "Irsching 3/4/5", site="Irsching", country="DE", technology=GAS,
        units=(
            _pu("11WD2IRSC000179N", "Irsching", "B04", GAS, 1822.0, 2015, 2026, ("11WD2IRG30000606", "11WD2IRG4000061X", "11WD2IRG5000062N", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("UNIPER", 0.7688, None, "2024-01-01"), _s("GKI_PARTNERS", 0.2312, None, "2024-01-01"), _s("UNIPER", 0.7006, "2024-01-01", None), _s("GKI_PARTNERS", 0.2994, "2024-01-01", None),),
        unit_stakes=(
            ("11WD2IRG30000606", (_s("UNIPER", 1.0),)),
            ("11WD2IRG4000061X", (_s("UNIPER", 1.0),)),
            ("11WD2IRG5000062N", (_s("UNIPER", 0.502), _s("GKI_PARTNERS", 0.498),)),
        ),
        reserve=(ReservePeriod(None, "2020-10-01", "units 4/5 in grid reserve 2013..2020-09-30"),),
        operator="Uniper", closure_note="Irsching 3 shut 2023-12-31", confidence="high",
        sources=("https://www.uniper.energy/germany/power-plants-germany/irsching", "https://www.uniper.energy/news/uniper-and-co-shareholder-decide-to-return-irsching-4-and-5-gas-power-plants-to-the-market",),
        note="Production-unit share is capacity-weighted (3: 415 MW Uniper, 4: 561 MW Uniper, 5: 846 MW GKI with Uniper 50.2 %); a generation-unit match uses the unit's own shares.",
    ),
    Plant(
        "de_isar_2", "Isar 2", site="Isar", country="DE", technology=NUCLEAR,
        units=(
            _pu("11WD2ISKW000299Q", "Isar 2", "B14", NUCLEAR, 1410.0, 2015, 2023, ("11WD2ISAR000122A", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("EON", 0.75), _s("SWM", 0.25),),
        operator="PreussenElektra", closed_on="2023-04-16", closure_note="shut 2023-04-15", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kernkraftwerk_Isar",),
    ),
    Plant(
        "de_neckarwestheim_2", "Neckarwestheim 2", site="Neckarwestheim", country="DE", technology=NUCLEAR,
        units=(
            _pu("11WD4GKNK1S----S", "Kernkraftwerk Neckarwestheim", "B14", NUCLEAR, 1320.0, 2015, 2023, ("11WD4GKNK1N-GESZ", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("ENBW", 1.0),),
        operator="EnBW", closed_on="2023-04-16", closure_note="shut 2023-04-15", confidence="medium",
    ),
    Plant(
        "de_philippsburg_2", "Philippsburg 2", site="Philippsburg", country="DE", technology=NUCLEAR,
        units=(
            _pu("11WD4KKP21N-S--O", "KKW Philippsburg", "B14", NUCLEAR, 1402.0, 2015, 2019, ("11WD4KKP21N2---E", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("ENBW", 1.0),),
        operator="EnBW", closed_on="2020-01-01", closure_note="shut 2019-12-31", confidence="medium",
    ),
    Plant(
        "de_kmw", "KMW Mainz-Wiesbaden", site="Mainz-Wiesbaden", country="DE", technology=GAS,
        units=(
            _pu("11WD7BISC5GKW23O", "KW Mainz-Wiesbaden", "B04", GAS, 785.0, 2015, 2021, ()),
            _pu("11W0-0000-0696-D", "KMW_GENERATION", "B04", GAS, 870.0, 2021, 2026, ("11W0-0000-0196-1", "11W0-0000-0197-Z", "11W0-0000-0200-D", "11WD7BISC5GKW3-T", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("KMW", 1.0),),
        operator="KMW", confidence="medium",
    ),
    Plant(
        "de_knapsack", "Knapsack Gas I + II", site="Knapsack", country="DE", technology=GAS,
        units=(
            _pu("11WD7KWKN----KW1", "Knapsack 1", "B04", GAS, 784.0, 2015, 2026, ("11WD7KWKN-KW-EEN", )),
            _pu("11WD7KWKN1GBL203", "Knapsack 2", "B04", GAS, 426.0, 2015, 2026, ("11WD7KWKN-20-EEW", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("STATKRAFT", 1.0),),
        operator="Statkraft", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Knapsack",),
    ),
    Plant(
        "de_lausward", "Kraftwerk Lausward (Düsseldorf)", site="Lausward", country="DE", technology=GAS,
        units=(
            _pu("11WD7NORF5G--KWG", "Kraftwerk Lausward", "B04", GAS, 1145.0, 2015, 2026, ("11WD7NORF5G-HTER", "11WD7NORF5GAGUDC", "11WD7NORF5GGUDFA", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("SWD", 1.0),),
        operator="Stadtwerke Düsseldorf", confidence="medium",
    ),
    Plant(
        "de_rostock", "Kraftwerk Rostock", site="Rostock", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD8ROST1C---P5", "Kraftwerk Rostock", "B05", HARD_COAL, 514.0, 2015, 2026, ("11WD8ROST1C----K", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("ENBW", 0.5038), _s("RHEINENERGIE", 0.4962),),
        operator="KNG", confidence="high",
        sources=("https://kraftwerk-rostock.de/unternehmen/gesellschafter",),
    ),
    Plant(
        "de_voerde", "Voerde A/B", site="Voerde", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD7VOER1S--KWG", "Kraftwerk Voerde", "B05", HARD_COAL, 1390.0, 2015, 2017, ("11WD7VOER1S--A-1", "11WD7VOER1S--B-Z", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("STEAG", 0.75), _s("RWE", 0.25),),
        operator="STEAG", closed_on="2017-04-01", closure_note="all blocks shut 2017-03-31", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Voerde",),
    ),
    Plant(
        "de_wilhelmshaven_engie", "Wilhelmshaven (Engie/Onyx)", site="Wilhelmshaven (Rüstersiel)", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD2WILK000286V", "Kraftwerk Wilhelmshaven", "B05", HARD_COAL, 726.0, 2015, 2026, ("11WD2WILH0001255", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("ENGIE", 0.52, None, "2019-11-30"), _s("ONYX", 0.52, "2019-11-30", None), _s("BKW", 0.33), _s("WSW", 0.15),),
        operator="Engie, then Onyx", confidence="medium",
        sources=("https://www.onyx-power.com/en/news-and-press/riverstone-holdings-llc-has-completed-the-acquisition-of-engie-s-a-s-five-coal-and-biomass-fired-power-plants-in-germany-and-the-netherlands/", "https://de.wikipedia.org/wiki/Kraftwerk_Wilhelmshaven_(2015)",),
        note="Riverstone/Onyx completed the purchase on 2019-11-30; Engie's 52 % rests on de.wikipedia + BKW's 33 %.",
    ),
    Plant(
        "de_wilhelmshaven_uniper", "Wilhelmshaven (Uniper)", site="Wilhelmshaven (Uniper)", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD2WI1K000303F", "Wilhelmshaven", "B05", HARD_COAL, 757.0, 2015, 2021, ("11WD2WIL10000688", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("UNIPER", 1.0),),
        operator="Uniper", closed_on="2021-12-08", closure_note="coal-exit auction; shut 2021-12-07", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Wilhelmshaven_(Uniper)",),
    ),
    Plant(
        "de_boxberg", "Boxberg", site="Boxberg", country="DE", technology=LIGNITE,
        units=(
            _pu("11WD8BOXB1L----J", "KW Boxberg", "B02", LIGNITE, 2470.0, 2015, 2026, ("11WD8BOXB1L---N8", "11WD8BOXB1L---P4", "11WD8BOXB1L---Q2", "11WD8BOXB1L---R0", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("VATTENFALL", 1.0, None, "2016-10-01"), _s("LEAG", 1.0, "2016-10-01", None),),
        operator="LEAG", confidence="high",
        sources=("https://group.vattenfall.com/press-and-media/pressreleases/2016/vattenfall-completes-german-lignite-business-sale",),
    ),
    Plant(
        "de_jaenschwalde", "Jänschwalde", site="Jänschwalde", country="DE", technology=LIGNITE,
        units=(
            _pu("11WD8JAEN1L----Z", "KW Jänschwalde", "B02", LIGNITE, 2998.0, 2015, 2026, ("11WD8JAEN1L---AD", "11WD8JAEN1L---BB", "11WD8JAEN1L---C9", "11WD8JAEN1L---D7", "11WD8JAEN1L---E5", "11WD8JAEN1L---F3", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("VATTENFALL", 1.0, None, "2016-10-01"), _s("LEAG", 1.0, "2016-10-01", None),),
        operator="LEAG", confidence="high",
        sources=("https://group.vattenfall.com/press-and-media/pressreleases/2016/vattenfall-completes-german-lignite-business-sale",),
    ),
    Plant(
        "de_schwarze_pumpe", "Schwarze Pumpe", site="Schwarze Pumpe", country="DE", technology=LIGNITE,
        units=(
            _pu("11WD8SWPU1L----5", "KW Schwarze Pumpe", "B02", LIGNITE, 1510.0, 2015, 2026, ("11WD8SWPU1L---AK", "11WD8SWPU1L---BI", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("VATTENFALL", 1.0, None, "2016-10-01"), _s("LEAG", 1.0, "2016-10-01", None),),
        operator="LEAG", confidence="high",
        sources=("https://group.vattenfall.com/press-and-media/pressreleases/2016/vattenfall-completes-german-lignite-business-sale",),
    ),
    Plant(
        "de_lippendorf", "Lippendorf R/S", site="Lippendorf", country="DE", technology=LIGNITE,
        units=(
            _pu("11WD8LIPD1L----P", "KW Lippendorf", "B02", LIGNITE, 1782.0, 2015, 2026, ("11WD8LIPD1L---R6", "11WD8LIPD1L---S4", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("VATTENFALL", 0.5, None, "2016-10-01"), _s("LEAG", 0.5, "2016-10-01", None), _s("ENBW", 0.5),),
        unit_stakes=(
            ("11WD8LIPD1L---R6", (_s("VATTENFALL", 1.0, None, "2016-10-01"), _s("LEAG", 1.0, "2016-10-01", None),)),
            ("11WD8LIPD1L---S4", (_s("ENBW", 1.0),)),
        ),
        operator="LEAG", confidence="high",
        sources=("https://group.vattenfall.com/press-and-media/pressreleases/2016/vattenfall-completes-german-lignite-business-sale",),
        note="block R Vattenfall→LEAG, block S EnBW (891 MW each)",
    ),
    Plant(
        "de_hamm_uentrop", "Hamm-Uentrop CCGT (Trianel)", site="Hamm-Uentrop", country="DE", technology=GAS,
        units=(
            _pu("11WD7STUM----KW9", "KW Hamm-Uentrop", "B04", GAS, 850.0, 2015, 2026, ("11WD7KWHU1GBL10E", "11WD7KWHU1GBL20B", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("TRIANEL_HAMM", 1.0),),
        operator="Trianel", confidence="medium",
        note="the EIC mnemonic 'STUM' suggests Lünen-Stummhafen, but ENTSO-E names the unit and its blocks Hamm-Uentrop",
    ),
    Plant(
        "de_luenen", "Lünen (Trianel coal)", site="Lünen", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD7KWHU----KW9", "KW Lünen", "B05", HARD_COAL, 746.0, 2015, 2026, ("11WD7STUM1SBL10G", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("TRIANEL_LUENEN", 1.0),),
        operator="Trianel", confidence="medium",
    ),
    Plant(
        "de_mehrum", "Mehrum", site="Mehrum", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD2MEHR2CSWH-O", "KW Mehrum (KWM)", "B05", HARD_COAL, 690.0, 2015, 2021, ("11WD2MEHR2CSWHCZ", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("MEHRUM_OWNERS", 1.0, None, "2017-01-01", precision_from="year", precision_to="year"), _s("EPH", 1.0, "2017-01-01", None, precision_from="year", precision_to="year"),),
        operator="EPH", closure_note="shut 2021-12-08; back 2022-08-01; final 2024-03", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Mehrum",),
    ),
    Plant(
        "de_neurath", "Neurath", site="Neurath", country="DE", technology=LIGNITE,
        units=(
            _pu("11WD7NEUR-B-KW-B", "Neurath", "B02", LIGNITE, 4212.0, 2015, 2026, ("11WD7NEUR1B--B-X", "11WD7NEUR1B--C-U", "11WD7NEUR1B--D-R", "11WD7NEUR1B--E-O", "11WD7NEUR1B--F-L", "11WD7NEUR1B--G-I", "11WD7NEUR2B--A-T", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0),),
        operator="RWE", closure_note="units closing on the lignite-exit schedule", confidence="high",
    ),
    Plant(
        "de_niederaussem", "Niederaußem", site="Niederaußem", country="DE", technology=LIGNITE,
        units=(
            _pu("11WD7NIED-B-KW-5", "Niederaußem", "B02", LIGNITE, 3398.0, 2015, 2026, ("11WD7NIED1B--G-C", "11WD7NIED1B--H-9", "11WD7NIED1B--K-0", "11WD7NIED2B--C-H", "11WD7NIED2B--D-E", "11WD7NIED2B--E-B", "11WD7NIED2B--F-8", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0),),
        operator="RWE", closure_note="units closing on the lignite-exit schedule", confidence="high",
    ),
    Plant(
        "de_weisweiler", "Weisweiler", site="Weisweiler", country="DE", technology=LIGNITE,
        units=(
            _pu("11WD7WEIS-B-KW-C", "Weisweiler", "B02", LIGNITE, 2390.0, 2015, 2026, ("11WD7WEIS1B--F-M", "11WD7WEIS1B--G-J", "11WD7WEIS1B--H-G", "11WD7WEIS5B--E-Y", "11WD7WEIS5GVGTGU", "11WD7WEIS5GVGTHS", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0),),
        operator="RWE", closure_note="units closing on the lignite-exit schedule", confidence="high",
    ),
    Plant(
        "de_goldisthal", "PSW Goldisthal", site="Goldisthal", country="DE", technology=HYDRO_PUMPED,
        units=(
            _pu("11WD8GOLD1H----6", "PSW Goldisthal", "B10", HYDRO_PUMPED, 1060.0, 2015, 2026, ("11WD8GOLD1H---AL", "11WD8GOLD1H---BJ", "11WD8GOLD1H---CH", "11WD8GOLD1H---DF", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("VATTENFALL", 1.0),),
        operator="Vattenfall", confidence="high",
        sources=("https://group.vattenfall.com/press-and-media/pressreleases/2016/vattenfall-completes-german-lignite-business-sale",),
        note="not part of the 2016 LEAG sale",
    ),
    Plant(
        "de_markersbach", "PSW Markersbach", site="Markersbach", country="DE", technology=HYDRO_PUMPED,
        units=(
            _pu("11WD8MARK1H----7", "PSW Markersbach", "B10", HYDRO_PUMPED, 960.0, 2015, 2026, ("11WD8MARK1H---AM", "11WD8MARK1H---BK", "11WD8MARK1H---CI", "11WD8MARK1H---DG", "11WD8MARK1H---EE", "11WD8MARK1H---FC", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("VATTENFALL", 1.0),),
        operator="Vattenfall", confidence="high",
        sources=("https://group.vattenfall.com/press-and-media/pressreleases/2016/vattenfall-completes-german-lignite-business-sale",),
        note="not part of the 2016 LEAG sale",
    ),
    Plant(
        "de_rdk_karlsruhe", "Rheinhafen-Dampfkraftwerk Karlsruhe", site="Karlsruhe RDK", country="DE", technology=MIXED_THERMAL,
        units=(
            _pu("11WD4DAXLA-S---T", "Rheinhafen-Dampfkraftwerk Karlsruhe", "B05", HARD_COAL, 1347.0, 2015, 2026, ("11WD4RDK71C7---G", "11WD4RDK81C8---3", )),
            _pu("11WD4DAXLA-2S--6", "Rheinhafen-Dampfkraftwerk Karlsruhe", "B04", GAS, 353.0, 2015, 2017, ("11WD4RDK42G4---O", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("ENBW", 1.0),),
        operator="EnBW", confidence="medium",
    ),
    Plant(
        "de_schkopau", "Schkopau", site="Schkopau", country="DE", technology=LIGNITE,
        units=(
            _pu("11WD8SCHK1L----O", "Schkopau", "B02", LIGNITE, 900.0, 2015, 2026, ("11WD8SCHK1L---A2", "11WD8SCHK1L---B0", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("UNIPER", 0.581, None, "2021-10-01"), _s("EPH", 0.419, None, "2021-10-01"), _s("EPH", 1.0, "2021-10-01", None),),
        operator="Uniper, then Saale Energie", confidence="high",
        sources=("https://www.eppowereurope.cz/en/tiskove-zpravy/saale-energie-gmbh-is-new-owner-of-schkopau-power-plant/",),
    ),
    Plant(
        "de_schluchsee_rwe", "Schluchseewerk - RWE half (Amprion entries)", site="Schluchseewerk", country="DE", technology=HYDRO_PUMPED,
        units=(
            _pu("11WD4SWSW5HD7--F", "Schluchsee", "B10", HYDRO_PUMPED, 870.0, 2015, 2026, ("11WD4SAEK2HD7--Y", "11WD4WEHR1HD7--M", "11WD4WITZ5H-SD76", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0, kind="drawing_right"),),
        operator="Schluchseewerk AG", confidence="medium",
        sources=("https://en.wikipedia.org/wiki/Schluchseewerk",),
        note="Schluchseewerk AG: RWE 50 %, EnBW group 50 %. ENTSO-E registers every station twice (Wehr 2 × 455, Säckingen 2 × 180, Witznau 2 × 110 MW): the D7 (Amprion) entries are RWE's half, the D4 (TransnetBW) entries EnBW's half.",
    ),
    Plant(
        "de_schluchsee_enbw", "Schluchseewerk - EnBW half (TransnetBW entries)", site="Schluchseewerk", country="DE", technology=HYDRO_PUMPED,
        units=(
            _pu("11WD4WEHR1HS---G", "Schluchseewerk AG", "B10", HYDRO_PUMPED, 455.0, 2015, 2026, ("11WD4WEHR1HD4--Y", )),
            _pu("11WD4SWSW5HD4--R", "Schluchseewerk AG", "B10", HYDRO_PUMPED, 258.0, 2015, 2026, ("11WD4WITZ5H-SD4C", )),
            _pu("11WD4SAEK2HS---S", "Schluchseewerk AG", "B10", HYDRO_PUMPED, 180.0, 2015, 2026, ("11WD4SAEK2HD4--9", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("ENBW", 1.0, kind="drawing_right"),),
        operator="Schluchseewerk AG", confidence="medium",
    ),
    Plant(
        "de_scholven", "Scholven", site="Scholven", country="DE", technology=MIXED_THERMAL,
        units=(
            _pu("11WD7SCHO-S--KWW", "Scholven", "B04|B05", MIXED_THERMAL, 828.0, 2015, 2026, ("11W0-0000-0467-W", "11WD7SCHO1S--B-0", "11WD7SCHO2S--C-R", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("UNIPER", 1.0),),
        operator="Uniper", closure_note="blocks B/C system-relevant until 2031-03-31", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Scholven",),
    ),
    Plant(
        "de_staudinger", "Staudinger", site="Staudinger", country="DE", technology=GAS,
        units=(
            _pu("11WD2STAU0001800", "Staudinger", "B04", GAS, 1132.0, 2015, 2024, ("11WD2STA4000065N", "11WD2STA5000066D", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("UNIPER", 1.0),),
        operator="Uniper", closure_note="unit 5 (coal) on the market until 2024-03-31, then reserve; unit 4 (gas) grid reserve", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Staudinger",),
        note="ENTSO-E classifies the production unit as gas (B04) although generation unit 5 (522 MW) is coal-fired (B04|B05); the registry keeps the ENTSO-E classification.",
    ),
    Plant(
        "de_muenchen_sued", "HKW München Süd (GuD 1+2)", site="München Süd", country="DE", technology=GAS,
        units=(
            _pu("11WD2SUE1000099L", "Sued GuD1", "B04", GAS, 529.2, 2015, 2026, ("11W0-0000-0241-V", "11WD2S1G2000097U", "11WD2S1G3000098K", )),
            _pu("11WD2SUE2000103B", "Sued GuD2", "B04", GAS, 400.0, 2015, 2026, ("11WD2S260000100F", "11WD2S2610001015", "11WD2S262000102W", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("SWM", 1.0),),
        operator="SWM", confidence="medium",
    ),
    Plant(
        "de_veltheim", "Veltheim", site="Veltheim", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD2VELT000176H", "Veltheim", "B05", HARD_COAL, 703.0, 2015, 2015, ("11WD2VEL3000053J", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("UNIPER", 0.667), _s("SW_BIELEFELD", 0.333),),
        operator="E.ON", closed_on="2015-03-28", closure_note="last generation 2015-03-27", confidence="medium",
        sources=("https://de.wikipedia.org/wiki/Gemeinschaftskraftwerk_Veltheim",),
    ),
    Plant(
        "de_illwerke", "Vorarlberger Illwerke (pumped storage feeding DE)", site="Illwerke", country="AT", technology=HYDRO_PUMPED,
        units=(
            _pu("11WD43VIWXHOILLM", "Vorarlberger Illwerke AG", "B10", HYDRO_PUMPED, 2142.0, 2015, 2026, ("11W0-0000-0109-S", "11W0-0000-0110-E", "11WD43KOP2HM1--L", "11WD43KOP2HM2--H", "11WD43KOP2HM3--D", "11WD43ROW2H----I", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("ILLWERKE_VKW", 1.0),),
        operator="illwerke vkw", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Illwerke_vkw",),
        note="EnBW holds usage rights, not equity; no universe owner.",
    ),
    Plant(
        "de_walsum", "Walsum 9/10", site="Walsum", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD7WALS1S--KW0", "Walsum", "B05", HARD_COAL, 1095.0, 2015, 2026, ("11WD7WALS1S--10A", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("STEAG", 0.6756, None, "2021-09-30"), _s("EVN", 0.3244, None, "2021-09-30"), _s("STEAG", 1.0, "2021-09-30", None),),
        unit_stakes=(
            ("11WD7WALS1S--10A", (_s("STEAG", 0.51, None, "2021-09-30"), _s("EVN", 0.49, None, "2021-09-30"), _s("STEAG", 1.0, "2021-09-30", None),)),
        ),
        operator="STEAG", closure_note="W9 marketing ban 2021-01-01; W10 operating", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Duisburg-Walsum", "https://www.energie-und-management.de/nachrichten/strom/kohle/detail/evn-aus-walsum-10-ausgestiegen-145458",),
        note="EVN held 49 % of Walsum 10 (725 MW) until the sale to STEAG closed 2021-09-30; the production unit also contains Walsum 9 (370 MW, STEAG), so its share is capacity-weighted (0.49 × 725/1 095 = 0.3244).",
    ),
    Plant(
        "de_weiher", "Weiher", site="Weiher", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD7WEIH2S--KWV", "Weiher", "B05", HARD_COAL, 656.0, 2015, 2026, ("11WD7WEIH2S--C-A", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("STEAG", 1.0),),
        operator="STEAG", confidence="medium",
    ),
    Plant(
        "de_westfalen", "Westfalen (Hamm)", site="Westfalen", country="DE", technology=HARD_COAL,
        units=(
            _pu("11WD7WEST1S-KW-K", "Westfalen", "B05", HARD_COAL, 1013.7, 2015, 2021, ("11WD7WEST5S--C-P", "11WD7WSFN1S--E-Z", )),
        ),
        zones=(ZonePeriod("DE_LU", None, None),),
        stakes=(_s("RWE", 1.0),),
        operator="RWE", closed_on="2021-01-01", closure_note="block C shut 2016-03-31; block E marketing ban 2021-01-01", confidence="high",
        sources=("https://de.wikipedia.org/wiki/Kraftwerk_Westfalen",),
    ),
    Plant(
        "fr_belleville", "Belleville", site="Belleville", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P01857", "BELLEVILLE 1", "B14", NUCLEAR, 1310.0, 2015, 2026, ("17W100P100P0090I", )),
            _pu("17W100P100P01865", "BELLEVILLE 2", "B14", NUCLEAR, 1310.0, 2015, 2026, ("17W100P100P0091G", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_blayais", "Blayais", site="Blayais", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P01776", "BLAYAIS 1", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P0092E", )),
            _pu("17W100P100P01784", "BLAYAIS 2", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P0093C", )),
            _pu("17W100P100P01792", "BLAYAIS 3", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P0094A", )),
            _pu("17W100P100P0180H", "BLAYAIS 4", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P00958", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_bugey", "Bugey", site="Bugey", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0181F", "BUGEY 2", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P00966", )),
            _pu("17W100P100P0182D", "BUGEY 3", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P00974", )),
            _pu("17W100P100P0183B", "BUGEY 4", "B14", NUCLEAR, 880.0, 2015, 2026, ("17W100P100P00982", )),
            _pu("17W100P100P01849", "BUGEY 5", "B14", NUCLEAR, 880.0, 2015, 2026, ("17W100P100P01004", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
        note="Axpo (EGL) holds a 17.5 % drawing right on Bugey 2-3 (not a universe ticker).",
    ),
    Plant(
        "fr_cattenom", "Cattenom", site="Cattenom", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P01873", "CATTENOM 1", "B14", NUCLEAR, 1300.0, 2015, 2026, ("17W100P100P01012", )),
            _pu("17W100P100P01881", "CATTENOM 2", "B14", NUCLEAR, 1300.0, 2015, 2026, ("17W100P100P0103Z", )),
            _pu("17W100B100P0189S", "CATTENOM 3", "B14", NUCLEAR, 1300.0, 2015, 2026, ("17W100P100P0104X", )),
            _pu("17W100P100P0190E", "CATTENOM 4", "B14", NUCLEAR, 1300.0, 2015, 2026, ("17W100P100P0105V", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
        note="drawing rights: EnBW 5 % (units 1-2), Axpo 7.8 % and CNP 21.8 % (units 3-4) - no universe ticker.",
    ),
    Plant(
        "fr_chinon", "Chinon", site="Chinon", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0191C", "CHINON 1", "B14", NUCLEAR, 905.0, 2015, 2026, ("17W100P100P0106T", )),
            _pu("17W100P100P0192A", "CHINON 2", "B14", NUCLEAR, 905.0, 2015, 2026, ("17W100P100P0107R", )),
            _pu("17W100P100P01938", "CHINON 3", "B14", NUCLEAR, 905.0, 2015, 2026, ("17W100P100P0108P", )),
            _pu("17W100P100P01946", "CHINON 4", "B14", NUCLEAR, 905.0, 2015, 2026, ("17W100P100P0109N", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_chooz", "Chooz B", site="Chooz", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P01954", "CHOOZ 1", "B14", NUCLEAR, 1500.0, 2015, 2026, ("17W100P100P01101", )),
            _pu("17W100P100P01962", "CHOOZ 2", "B14", NUCLEAR, 1500.0, 2015, 2026, ("17W100P100P0112Y", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"), _s("ENGIE", 0.217, kind="drawing_right", source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"), _s("LUMINUS", 0.033, kind="drawing_right", source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
        note="Electrabel (Engie) drawing right 21.7 % on Chooz B1-B2 (contract to 2037).",
    ),
    Plant(
        "fr_civaux", "Civaux", site="Civaux", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P01970", "CIVAUX 1", "B14", NUCLEAR, 1495.0, 2015, 2026, ("17W100P100P0113W", )),
            _pu("17W100P100P0198Z", "CIVAUX 2", "B14", NUCLEAR, 1495.0, 2015, 2026, ("17W100P100P0114U", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_cruas", "Cruas", site="Cruas", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0199X", "CRUAS 1", "B14", NUCLEAR, 915.0, 2015, 2026, ("17W100P100P0115S", )),
            _pu("17W100P100P02000", "CRUAS 2", "B14", NUCLEAR, 915.0, 2015, 2026, ("17W100P100P0116Q", )),
            _pu("17W100P100P0201Z", "CRUAS 3", "B14", NUCLEAR, 915.0, 2015, 2026, ("17W100P100P0118M", )),
            _pu("17W100P100P0202X", "CRUAS 4", "B14", NUCLEAR, 915.0, 2015, 2026, ("17W100P100P0119K", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_dampierre", "Dampierre", site="Dampierre", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0203V", "DAMPIERRE 1", "B14", NUCLEAR, 890.0, 2015, 2026, ("17W100P100P0120Z", )),
            _pu("17W100P100P0204T", "DAMPIERRE 2", "B14", NUCLEAR, 890.0, 2015, 2026, ("17W100P100P0121X", )),
            _pu("17W100P100P0205R", "DAMPIERRE 3", "B14", NUCLEAR, 890.0, 2015, 2026, ("17W100P100P0122V", )),
            _pu("17W100P100P0206P", "DAMPIERRE 4", "B14", NUCLEAR, 890.0, 2015, 2026, ("17W100P100P0123T", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_fessenheim", "Fessenheim", site="Fessenheim", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0207N", "FESSENHEIM 1", "B14", NUCLEAR, 880.0, 2015, 2020, ("17W100P100P0124R", ), closed_on="2020-02-23"),
            _pu("17W100P100P0208L", "FESSENHEIM 2", "B14", NUCLEAR, 880.0, 2015, 2020, ("17W100P100P0125P", ), closed_on="2020-06-30"),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 0.675, None, "2018-01-01"), _s("EDF", 0.825, "2018-01-01", None), _s("ENBW", 0.175),),
        operator="EDF", closed_on="2020-06-30", closure_note="unit 1 shut 2020-02-22, unit 2 2020-06-29", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
        note="Swiss CNP consortium 15 % until 2017-12-31 (no universe ticker).",
    ),
    Plant(
        "fr_flamanville", "Flamanville", site="Flamanville", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0209J", "FLAMANVILLE 1", "B14", NUCLEAR, 1330.0, 2015, 2026, ("17W100P100P0126N", )),
            _pu("17W100P100P0210Y", "FLAMANVILLE 2", "B14", NUCLEAR, 1330.0, 2015, 2026, ("17W100P100P0127L", )),
            _pu("17W100P100P0362B", "FLAMANVILLE 3", "B14", NUCLEAR, 1620.0, 2024, 2026, ("17W100P100P03639", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
        note="Flamanville 3 connected 2024; Enel's 12.5 % in Flamanville 3 ended in 2012.",
    ),
    Plant(
        "fr_golfech", "Golfech", site="Golfech", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0211W", "GOLFECH 1", "B14", NUCLEAR, 1310.0, 2015, 2026, ("17W100P100P0128J", )),
            _pu("17W100P100P0212U", "GOLFECH 2", "B14", NUCLEAR, 1310.0, 2015, 2026, ("17W100P100P0129H", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_gravelines", "Gravelines", site="Gravelines", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0213S", "GRAVELINES 1", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P0130W", )),
            _pu("17W100P100P0214Q", "GRAVELINES 2", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P0131U", )),
            _pu("17W100P100P0215O", "GRAVELINES 3", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P0132S", )),
            _pu("17W100P100P0216M", "GRAVELINES 4", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P0133Q", )),
            _pu("17W100P100P0217K", "GRAVELINES 5", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P0135M", )),
            _pu("17W100P100P0218I", "GRAVELINES 6", "B14", NUCLEAR, 910.0, 2015, 2026, ("17W100P100P0136K", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_nogent", "Nogent", site="Nogent", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0219G", "NOGENT 1", "B14", NUCLEAR, 1310.0, 2015, 2026, ("17W100P100P0137I", )),
            _pu("17W100P100P0220V", "NOGENT 2", "B14", NUCLEAR, 1310.0, 2015, 2026, ("17W100P100P0138G", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_paluel", "Paluel", site="Paluel", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0221T", "PALUEL 1", "B14", NUCLEAR, 1330.0, 2015, 2026, ("17W100P100P0139E", )),
            _pu("17W100P100P0222R", "PALUEL 2", "B14", NUCLEAR, 1330.0, 2015, 2026, ("17W100P100P0140T", )),
            _pu("17W100P100P0223P", "PALUEL 3", "B14", NUCLEAR, 1330.0, 2015, 2026, ("17W100P100P0141R", )),
            _pu("17W100P100P0224N", "PALUEL 4", "B14", NUCLEAR, 1330.0, 2015, 2026, ("17W100P100P0142P", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_penly", "Penly", site="Penly", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0225L", "PENLY 1", "B14", NUCLEAR, 1330.0, 2015, 2026, ("17W100P100P0143N", )),
            _pu("17W100P100P0226J", "PENLY 2", "B14", NUCLEAR, 1330.0, 2015, 2026, ("17W100P100P0144L", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_st_alban", "Saint-Alban", site="Saint-Alban", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0227H", "ST ALBAN 1", "B14", NUCLEAR, 1335.0, 2015, 2026, ("17W100P100P0145J", )),
            _pu("17W100P100P0228F", "ST ALBAN 2", "B14", NUCLEAR, 1335.0, 2015, 2026, ("17W100P100P0146H", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_st_laurent", "Saint-Laurent", site="Saint-Laurent", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0229D", "ST LAURENT 1", "B14", NUCLEAR, 915.0, 2015, 2026, ("17W100P100P0147F", )),
            _pu("17W100P100P0230S", "ST LAURENT 2", "B14", NUCLEAR, 915.0, 2015, 2026, ("17W100P100P0148D", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_tricastin", "Tricastin", site="Tricastin", country="FR", technology=NUCLEAR,
        units=(
            _pu("17W100P100P0231Q", "TRICASTIN 1", "B14", NUCLEAR, 915.0, 2015, 2026, ("17W100P100P0149B", )),
            _pu("17W100P100P0232O", "TRICASTIN 2", "B14", NUCLEAR, 915.0, 2015, 2026, ("17W100P100P0150Q", )),
            _pu("17W100P100P0233M", "TRICASTIN 3", "B14", NUCLEAR, 915.0, 2015, 2026, ("17W100P100P0152M", )),
            _pu("17W100P100P0234K", "TRICASTIN 4", "B14", NUCLEAR, 915.0, 2015, 2026, ("17W100P100P0153K", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0, source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"), _s("ENGIE", 0.125, kind="drawing_right", source="https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf"),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
        note="Electrabel (Engie) drawing right 12.5 %; the original contract ran to 2021 and continued with the 10-year life extension (still listed at 2025-12-31).",
    ),
    Plant(
        "fr_dk6", "DK6 Dunkerque", site="DK6", country="FR", technology=GAS,
        units=(
            _pu("17W100P100P0350I", "DK6", "B04", GAS, 796.0, 2015, 2026, ("17W100P100P0330O", "17W100P100P0331M", "17W100P100P0332K", "17W100P100P0333I", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("ENGIE", 1.0),),
        operator="Engie", confidence="medium",
        sources=("https://en.newsroom.engie.com/assets/universal-registration-document-2025-pdf-70304-314df.html?dl=1", "https://fr.wikipedia.org/wiki/DK6",),
        note="gas + ArcelorMittal steelworks gases; no partner stake found",
    ),
    Plant(
        "fr_emile_huchet", "Émile Huchet (Saint-Avold) 4-8", site="Émile Huchet", country="FR", technology=MIXED_THERMAL,
        units=(
            _pu("17W100P100P0342H", "EMILE HUCHET 4", "B05", HARD_COAL, 115.0, 2015, 2015, ("17W100P100P00024", )),
            _pu("17W100P100P03558", "EMILE HUCHET 5", "B05", HARD_COAL, 285.0, 2015, 2015, ("17W100P100P00032", )),
            _pu("17W100P100P0343F", "EMILE HUCHET 6", "B05", HARD_COAL, 595.0, 2020, 2026, ("17W100P100P0005Z", )),
            _pu("17W100P100P0344D", "SAINT AVOLD 7", "B04", GAS, 446.0, 2015, 2026, ("17W100P100P00105", )),
            _pu("17W100P100P0345B", "SAINT AVOLD 8", "B04", GAS, 446.0, 2015, 2026, ("17W100P100P00113", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("UNIPER", 1.0, None, "2019-07-09", source="https://www.annualreports.com/HostedData/AnnualReportArchive/u/uniper-se_2019.pdf"), _s("EPH", 1.0, "2019-07-09", None, source="https://www.annualreports.com/HostedData/AnnualReportArchive/u/uniper-se_2019.pdf"),),
        operator="GazelEnergie", closure_note="unit 6 (coal) shut 2022-03-31, restarted for winter 2022/23", confidence="high",
        sources=("https://www.annualreports.com/HostedData/AnnualReportArchive/u/uniper-se_2019.pdf",),
        note="Uniper France sold to EPH (GazelEnergie): signed 2019-07-04, closed 2019-07-09.",
    ),
    Plant(
        "fr_provence", "Provence 4/5 (Gardanne)", site="Gardanne", country="FR", technology=MIXED_THERMAL,
        units=(
            _pu("17W100P100P03469", "PROVENCE 5", "B05", HARD_COAL, 595.0, 2015, 2026, ("17W100P100P0009R", )),
            _pu("17W100P100P03647", "PROVENCE 4", "B01", OTHER_THERMAL, 150.0, 2018, 2026, ("17W100P100P03655", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("UNIPER", 1.0, None, "2019-07-09", source="https://www.annualreports.com/HostedData/AnnualReportArchive/u/uniper-se_2019.pdf"), _s("EPH", 1.0, "2019-07-09", None, source="https://www.annualreports.com/HostedData/AnnualReportArchive/u/uniper-se_2019.pdf"),),
        operator="GazelEnergie", closure_note="unit 5 (coal) formally shut in 2021", confidence="high",
        sources=("https://www.annualreports.com/HostedData/AnnualReportArchive/u/uniper-se_2019.pdf",),
    ),
    Plant(
        "fr_cordemais", "Cordemais 2-5", site="Cordemais", country="FR", technology=MIXED_THERMAL,
        units=(
            _pu("17W100P100P02497", "CORDEMAIS 2", "B06", OIL, 685.0, 2015, 2017, ("17W100P100P0034S", )),
            _pu("17W100P100P0250M", "CORDEMAIS 3", "B06", OIL, 685.0, 2015, 2018, ("17W100P100P0035Q", )),
            _pu("17W100P100P0236G", "CORDEMAIS 4", "B05", HARD_COAL, 580.0, 2015, 2026, ("17W100P100P0017S", )),
            _pu("17W100P100P0237E", "CORDEMAIS 5", "B05", HARD_COAL, 580.0, 2015, 2026, ("17W100P100P0018Q", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", closure_note="unit 2 (oil) shut spring 2017, unit 3 spring 2018; coal units 4/5 planned to 2027-03-31", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_le_havre", "Le Havre 4", site="Le Havre", country="FR", technology=HARD_COAL,
        units=(
            _pu("17W100P100P0238C", "HAVRE 4", "B05", HARD_COAL, 580.0, 2015, 2021, ("17W100P100P0023X", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", closed_on="2021-04-01", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_porcheville", "Porcheville 1-4", site="Porcheville", country="FR", technology=OIL,
        units=(
            _pu("17W100P100P0251K", "PORCHEVILLE 1", "B06", OIL, 585.0, 2015, 2017, ("17W100P100P0042T", )),
            _pu("17W100P100P0252I", "PORCHEVILLE 2", "B06", OIL, 585.0, 2015, 2017, ("17W100P100P0043R", )),
            _pu("17W100P100P0253G", "PORCHEVILLE 3", "B06", OIL, 535.0, 2015, 2017, ("17W100P100P0044P", )),
            _pu("17W100P100P0254E", "PORCHEVILLE 4", "B06", OIL, 585.0, 2015, 2017, ("17W100P100P0045N", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", closed_on="2017-07-01", closure_note="shut spring 2017", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_aramon", "Aramon 1-2", site="Aramon", country="FR", technology=OIL,
        units=(
            _pu("17W100P100P0247B", "ARAMON 1", "B06", OIL, 685.0, 2015, 2016, ("17W100P100P0028N", )),
            _pu("17W100P100P02489", "ARAMON 2", "B06", OIL, 685.0, 2015, 2016, ("17W100P100P0029L", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", closed_on="2016-04-01", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_martigues", "Martigues Ponteau 5-6", site="Martigues", country="FR", technology=GAS,
        units=(
            _pu("17W100P100P0245F", "MARTIGUES PONTEAU 5", "B04", GAS, 465.0, 2015, 2026, ("17W100P100P0174C", )),
            _pu("17W100P100P0246D", "MARTIGUES PONTEAU 6", "B04", GAS, 465.0, 2015, 2026, ("17W100P100P0175A", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_bouchain", "Bouchain 1/7", site="Bouchain", country="FR", technology=MIXED_THERMAL,
        units=(
            _pu("17W100P100P0235I", "BOUCHAIN 1", "B05", HARD_COAL, 250.0, 2015, 2015, ("17W100P100P0016U", )),
            _pu("17W100P100P0244H", "BOUCHAIN 7", "B04", GAS, 585.0, 2016, 2026, ("17W100P100P01768", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", closure_note="coal unit 1 listed 2015 only; CCGT unit 7 since 2016", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_vaires", "Vaires-sur-Marne 1-3 (oil turbines)", site="Vaires-sur-Marne", country="FR", technology=OIL,
        units=(
            _pu("17W100P100P02675", "VAIRES 1", "B06", OIL, 181.0, 2015, 2026, ("17W100P100P0046L", )),
            _pu("17W100P100P02683", "VAIRES 2", "B06", OIL, 179.0, 2015, 2026, ("17W100P100P0047J", )),
            _pu("17W100P100P02691", "VAIRES 3", "B06", OIL, 182.0, 2015, 2026, ("17W100P100P0048H", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", confidence="medium",
    ),
    Plant(
        "fr_grand_maison", "Grand'Maison", site="Grand'Maison", country="FR", technology=HYDRO_PUMPED,
        units=(
            _pu("17W100P100P02756", "GRAND MAISON", "B10", HYDRO_PUMPED, 1714.0, 2015, 2026, ("17W100P100P0058E", "17W100P100P0059C", "17W100P100P0060R", "17W100P100P0061P", "17W100P100P0062N", "17W100P100P0063L", "17W100P100P0064J", "17W100P100P0065H", "17W100P100P0066F", "17W100P100P0067D", "17W100P100P0068B", "17W100P100P00699", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_montezic", "Montézic", site="Montézic", country="FR", technology=HYDRO_PUMPED,
        units=(
            _pu("17W100P100P02772", "MONTEZIC", "B10", HYDRO_PUMPED, 910.0, 2015, 2026, ("17W100P100P0071M", "17W100P100P0072K", "17W100P100P0073I", "17W100P100P0074G", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_revin", "Revin", site="Revin", country="FR", technology=HYDRO_PUMPED,
        units=(
            _pu("17W100P100P02780", "REVIN", "B10", HYDRO_PUMPED, 808.0, 2015, 2026, ("17W100P100P0076C", "17W100P100P0077A", "17W100P100P00788", "17W100P100P00796", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_super_bissorte", "Super-Bissorte", site="Super-Bissorte", country="FR", technology=HYDRO_PUMPED,
        units=(
            _pu("17W100P100P02764", "SUPER BISSORTE", "B10", HYDRO_PUMPED, 742.3, 2015, 2026, ("17W100P100P0082H", "17W100P100P0083F", "17W100P100P0084D", "17W100P100P0085B", "17W100P100P00869", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "fr_la_bathie", "La Bâthie (Roselend)", site="La Bâthie", country="FR", technology=HYDRO_RESERVOIR,
        units=(
            _pu("17W100P100P0280D", "BATHIE", "B12", HYDRO_RESERVOIR, 602.0, 2015, 2026, ("17W100P100P03566", "17W100P100P03574", "17W100P100P03582", "17W100P100P03590", "17W100P100P0360F", "17W100P100P0361D", )),
        ),
        zones=(ZonePeriod("FR", None, None),),
        stakes=(_s("EDF", 1.0),),
        operator="EDF", confidence="high",
        sources=("https://www.edf.fr/sites/groupe/files/2026-04/2026-04-02-edf-urd-2025.pdf",),
    ),
    Plant(
        "es_almaraz", "Almaraz I-II", site="Almaraz", country="ES", technology=NUCLEAR,
        units=(
            _pu("18WALZ1-12345-0E", "ALMARAZ 1", "B14", NUCLEAR, 1011.3, 2015, 2026, ("18WALZ1-12345-BT", )),
            _pu("18WALZ2-12345-04", "ALMARAZ 2", "B14", NUCLEAR, 1005.8, 2015, 2026, ("18WALZ2-12345-BJ", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 0.52687), _s("ENDESA", 0.36021), _s("NATURGY", 0.11292),),
        operator="CNAT", closure_note="extended to 2030-06-08 (order in BOE 2026-08-14)", confidence="high",
        sources=("https://www.cnat.es/publi/I_A_2017/index-eng.html", "https://www.merca2.es/2026/08/14/prorroga-central-nuclear-almaraz-2030-2436286/",),
    ),
    Plant(
        "es_asco_1", "Ascó I", site="Ascó", country="ES", technology=NUCLEAR,
        units=(
            _pu("18WASC1-12345-0Z", "ASCO 1", "B14", NUCLEAR, 995.8, 2015, 2026, ("18WASC1-12345-BD", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="ANAV", confidence="high",
        sources=("https://www.anav.es/en/anav-en/diagram/",),
    ),
    Plant(
        "es_asco_2", "Ascó II", site="Ascó", country="ES", technology=NUCLEAR,
        units=(
            _pu("18WASC2-12345-0P", "ASCO 2", "B14", NUCLEAR, 991.7, 2015, 2026, ("18WASC2-12345-B3", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 0.85), _s("IBERDROLA", 0.15),),
        operator="ANAV", confidence="high",
        sources=("https://www.anav.es/en/anav-en/diagram/",),
    ),
    Plant(
        "es_cofrentes", "Cofrentes", site="Cofrentes", country="ES", technology=NUCLEAR,
        units=(
            _pu("18WCOF1-12345-0O", "COFRENTES", "B14", NUCLEAR, 1063.9, 2015, 2026, ("18WCOF1-12345-B2", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="high",
    ),
    Plant(
        "es_trillo", "Trillo", site="Trillo", country="ES", technology=NUCLEAR,
        units=(
            _pu("18WTRL1-12345-0Y", "TRILLO", "B14", NUCLEAR, 1003.4, 2015, 2026, ("18WTRL1-12345-BC", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 0.48, None, "2020-07-31"), _s("IBERDROLA", 0.49, "2020-07-31", None), _s("NATURGY", 0.345), _s("EDP", 0.155), _s("NUCLENOR", 0.02, None, "2020-07-31"), _s("ENDESA", 0.01, "2020-07-31", None),),
        operator="CNAT", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/3195628.pdf",),
        note="Nuclenor's 2 % split between Iberdrola and Endesa on 2020-07-31 (economic exposure unchanged).",
    ),
    Plant(
        "es_vandellos_2", "Vandellós II", site="Vandellós", country="ES", technology=NUCLEAR,
        units=(
            _pu("18WVAN2-12345-0W", "VANDELLOS", "B14", NUCLEAR, 1045.3, 2015, 2026, ("18WVAN2-12345-BA", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 0.72), _s("IBERDROLA", 0.28),),
        operator="ANAV", confidence="high",
        sources=("https://www.anav.es/en/anav-en/diagram/",),
    ),
    Plant(
        "es_abono", "Aboño 1/2 (coal; Aboño 2 on gas from 2025)", site="Aboño", country="ES", technology=MIXED_THERMAL,
        units=(
            _pu("18WABO1-12345-0X", "ABOÑO 1", "B05", HARD_COAL, 341.7, 2015, 2026, ("18WABO1-12345-D7", )),
            _pu("18WABO2-12345-0N", "ABO¿O 2", "B05", HARD_COAL, 561.8, 2015, 2025, ("18WABO2-12345-DY", )),
            _pu("18W000000000T2JX", "ABO2G", "B04", GAS, 561.8, 2025, 2026, ("18WABO2-12345-DY", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("EDP", 1.0, None, "2024-01-01", precision_from="quarter", precision_to="quarter"), _s("EDP", 0.5, "2024-01-01", None, precision_from="quarter", precision_to="quarter"), _s("MASAVEU", 0.5, "2024-01-01", None, precision_from="quarter", precision_to="quarter"),),
        operator="EDP", confidence="medium",
        sources=("https://ec.europa.eu/competition/mergers/cases1/202347/M_11361_9713381_47_3.pdf", "https://edp.com/en/media/news/edp-and-corporacion-masaveu-complete-conversion-abono-power-plant-natural-gas",),
        note="50/50 JV with Corporación Masaveu (announced 2023-10-27, EC clearance 2023-12-15); closing day not confirmed. Aboño 2 back on grid 2025-06-25 burning gas/steel gases (entry ABO2G).",
    ),
    Plant(
        "es_los_barrios", "Los Barrios", site="Los Barrios", country="ES", technology=HARD_COAL,
        units=(
            _pu("18WBRR1-12345-0H", "BARRIOS", "B05", HARD_COAL, 570.0, 2015, 2026, ("18WBRR1-12345-DS", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("EON", 1.0, None, "2015-04-01", precision_from="month", precision_to="month", source="https://elperiodicodelaenergia.com/e-on-espana-recupera-la-marca-viesgo/"), _s("VIESGO", 1.0, "2015-04-01", "2020-12-16", precision_from="month", precision_to="month"), _s("EDP", 1.0, "2020-12-16", None, source="https://edp.com/en/media/news/edp-concludes-acquisition-viesgo"),),
        operator="Viesgo, then EDP", closure_note="closure authorised 2021-03-16 (BOE-A-2021-5107); output stopped ~2020", confidence="high",
        sources=("https://www.boe.es/diario_boe/txt.php?id=BOE-A-2021-5107", "https://elperiodicodelaenergia.com/e-on-espana-recupera-la-marca-viesgo/", "https://edp.com/en/media/news/edp-concludes-acquisition-viesgo",),
        note="E.ON closed the sale of E.ON España to Macquarie/Wren House in March 2015 (day not confirmed).",
    ),
    Plant(
        "es_compostilla", "Compostilla II", site="Compostilla", country="ES", technology=HARD_COAL,
        units=(
            _pu("18WCOM4-12345-0S", "COMPOSTI 4", "B05", HARD_COAL, 341.1, 2015, 2020, ("18WCOM4-12345-D2", )),
            _pu("18WCOM5-12345-0I", "COMPOSTI 5", "B05", HARD_COAL, 340.6, 2015, 2020, ("18WCOM5-12345-DT", )),
            _pu("18WCCO2-12345-0M", "CTCOMPOS 2", "B05", HARD_COAL, 138.3, 2015, 2016, ("18WCCO2-12345-DX", )),
            _pu("18WCCO3-12345-0C", "CTCOMPOS 3", "B05", HARD_COAL, 323.3, 2015, 2020, ("18WCCO3-12345-DN", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="Endesa", closed_on="2020-07-01", closure_note="stopped 2020-06-30 (BOE-A-2020-7549)", confidence="high",
        sources=("https://www.boe.es/diario_boe/txt.php?id=BOE-A-2020-7549",),
    ),
    Plant(
        "es_litoral", "Litoral de Almería 1-2", site="Litoral", country="ES", technology=HARD_COAL,
        units=(
            _pu("18WLIT1-12345-0A", "LITORAL 1", "B05", HARD_COAL, 557.5, 2015, 2021, ("18WLIT1-123456-S", )),
            _pu("18WLIT2-12345-00", "LITORAL 2", "B05", HARD_COAL, 562.0, 2015, 2021, ("18WLIT2-123456-I", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="Endesa", closed_on="2021-12-17", closure_note="disconnected 2021-12-16", confidence="high",
        sources=("https://www.endesa.com/es/prensa/sala-de-prensa/noticias/transicion-energetica/endesa-desconecta-central-termica-litoral-carboneras-almeria",),
    ),
    Plant(
        "es_meirama", "Meirama", site="Meirama", country="ES", technology=HARD_COAL,
        units=(
            _pu("18WMEI1-12345-0I", "MEIRAMA", "B05", HARD_COAL, 557.2, 2015, 2020, ("18WMEI1-12345-DT", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", closed_on="2020-07-01", closure_note="stopped 2020-06-30", confidence="high",
        sources=("https://www.boe.es/diario_boe/txt.php?id=BOE-A-2020-9640",),
    ),
    Plant(
        "es_narcea", "Narcea 2-3", site="Narcea", country="ES", technology=HARD_COAL,
        units=(
            _pu("18WNRC2-12345-0G", "NARCEA 2", "B05", HARD_COAL, 154.3, 2015, 2021, ("18WNRC2-12345-DR", )),
            _pu("18WNRC3-12345-06", "NARCEA 3", "B05", HARD_COAL, 347.4, 2015, 2021, ("18WNRC3-12345-DH", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", closed_on="2020-07-01", closure_note="stopped 2020-06-30", confidence="high",
        sources=("https://www.boe.es/diario_boe/txt.php?id=BOE-A-2020-17142",),
    ),
    Plant(
        "es_as_pontes_coal", "As Pontes 1-4 (coal)", site="As Pontes", country="ES", technology=HARD_COAL,
        units=(
            _pu("18WPGR1-12345-04", "P.G.RODR 1", "B05", HARD_COAL, 350.9, 2015, 2023, ("18WPGR1-12345-DF", )),
            _pu("18WPGR2-12345-0V", "P.G.RODR 2", "B05", HARD_COAL, 351.0, 2015, 2023, ("18WPGR2-12345-D5", )),
            _pu("18WPGR3-12345-0L", "P.G.RODR 3", "B05", HARD_COAL, 350.2, 2015, 2023, ("18WPGR3-12345-DW", )),
            _pu("18WPGR4-12345-0B", "P.G.RODR 4", "B05", HARD_COAL, 350.8, 2015, 2023, ("18WPGR4-12345-DM", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="Endesa", closed_on="2023-10-05", closure_note="last output 2023-10-04", confidence="high",
        sources=("https://www.boe.es/diario_boe/txt.php?id=BOE-A-2023-18538",),
    ),
    Plant(
        "es_as_pontes_ccgt", "As Pontes 5 (CCGT)", site="As Pontes", country="ES", technology=GAS,
        units=(
            _pu("18WPGR5-123456-J", "P.G.RODR 5", "B04", GAS, 855.6, 2015, 2026, ("18WPGR5TG1-123-T", "18WPGR5TG2-123-M", "18WPGR5TV-1234-A", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="Endesa", confidence="medium",
    ),
    Plant(
        "es_la_robla", "La Robla 1-2", site="La Robla", country="ES", technology=HARD_COAL,
        units=(
            _pu("18WROB1-12345-0L", "ROBLA 1", "B05", HARD_COAL, 263.9, 2015, 2020, ("18WROB1-12345-DW", )),
            _pu("18WROB2-12345-0B", "ROBLA 2", "B05", HARD_COAL, 355.1, 2015, 2020, ("18WROB2-12345-DM", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", closed_on="2020-07-01", closure_note="stopped 2020-06-30", confidence="medium",
    ),
    Plant(
        "es_soto_coal", "Soto de Ribera 2-3 (coal)", site="Soto de Ribera", country="ES", technology=HARD_COAL,
        units=(
            _pu("18WSRI2-12345-0X", "SOTORIBE 2", "B05", HARD_COAL, 239.3, 2015, 2016, ("18WSRI2-12345-D7", ), closed_on="2016-01-01"),
            _pu("18WSRI3-12345-0N", "SOTORIBE 3", "B05", HARD_COAL, 346.2, 2015, 2026, ("18WSRI3-12345-DY", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("EDP", 1.0),),
        operator="EDP", closure_note="Soto 2 shut 2015-12-31; Soto 3 grid-security reserve (ran until Dec-2025)", confidence="high",
        sources=("https://www.boe.es/diario_boe/txt.php?id=BOE-A-2015-6565", "https://www.cnmc.es/sites/default/files/5256679.pdf",),
    ),
    Plant(
        "es_soto_ccgt", "Soto de Ribera 4-5 (CCGT)", site="Soto de Ribera", country="ES", technology=GAS,
        units=(
            _pu("18W18WSRI4--123V", "SOTORIBE 4", "B04", GAS, 426.0, 2015, 2026, ("18WSRI4-123456-V", )),
            _pu("18WSRI5-123456-L", "SOTO5", "B04", GAS, 428.1, 2015, 2026, ("18WSRI5-12345--5", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("EDP", 1.0),),
        operator="EDP", confidence="medium",
    ),
    Plant(
        "es_teruel", "Teruel (Andorra) 1-3", site="Teruel", country="ES", technology=MIXED_THERMAL,
        units=(
            _pu("18WTER1-12345-0D", "TERUEL 1", "B02|B05", MIXED_THERMAL, 352.2, 2015, 2020, ("18WTER1-12345-DO", )),
            _pu("18WTER2-12345-03", "TERUEL 2", "B02|B05", MIXED_THERMAL, 352.1, 2015, 2020, ("18WTER2-12345-DE", )),
            _pu("18WTER3-12345-0U", "TERUEL 3", "B02|B05", MIXED_THERMAL, 351.4, 2015, 2020, ("18WTER3-12345-D4", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="Endesa", closed_on="2020-07-01", closure_note="stopped 2020-06-30", confidence="high",
        sources=("https://www.boe.es/buscar/doc.php?id=BOE-A-2020-7548",),
    ),
    Plant(
        "es_foix", "Foix (Cubelles)", site="Foix", country="ES", technology=GAS,
        units=(
            _pu("18WFOI1-12345-0Q", "FOIX", "B04", GAS, 505.5, 2015, 2015, ("18WFOI1-12345-D0", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="Endesa", closed_on="2015-07-01", closure_note="definitive closure June 2015", confidence="medium",
    ),
    Plant(
        "es_arcos", "Arcos de la Frontera 1-3", site="Arcos", country="ES", technology=GAS,
        units=(
            _pu("18WARCOS1-123-0E", "ARCOS1", "B04", GAS, 389.2, 2015, 2026, ("18WARCOS1-123-CR", )),
            _pu("18WARCOS2-123-06", "ARCOS2", "B04", GAS, 373.2, 2015, 2026, ("18WARCOS2-123-CJ", )),
            _pu("18WARCOS3-123-0Z", "ARCOS3", "B04", GAS, 822.8, 2015, 2026, ("18WARC3TG1-12-C4", "18WARC3TG2-12-CY", "18WARC3TV-123-CP", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/2035578_3.pdf",),
    ),
    Plant(
        "es_arrubal", "Arrúbal 1-2", site="Arrúbal", country="ES", technology=GAS,
        units=(
            _pu("18WARRU1-1234-0J", "ARRUBAL1", "B04", GAS, 394.6, 2015, 2026, ("18WARRU1-1234-CW", )),
            _pu("18WARRU2-1234-0A", "ARRUBAL2", "B04", GAS, 390.0, 2015, 2026, ("18WARRU2-1234-CN", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("CONTOURGLOBAL", 1.0),),
        operator="ContourGlobal", confidence="high",
        sources=("https://www.bankinter.com/blog/lo-ultimo/gas-natural-y-contourglobal-materializan-la-compraventa-de-la-central-de-arrubal",),
        note="not Naturgy since 2011-07-28",
    ),
    Plant(
        "es_algeciras_3", "Algeciras 3 (Bahía de Algeciras)", site="Algeciras", country="ES", technology=GAS,
        units=(
            _pu("18WALG3-12345--K", "ALG3", "B04", GAS, 820.5, 2015, 2026, ("18WALG3TG1-123-9", "18WALG3TG2-123-2", "18WALG3TV1-123-0", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("EON", 1.0, None, "2015-04-01", precision_from="month", precision_to="month", source="https://elperiodicodelaenergia.com/e-on-espana-recupera-la-marca-viesgo/"), _s("VIESGO", 1.0, "2015-04-01", "2018-11-02", precision_from="month", precision_to="month"), _s("REPSOL", 1.0, "2018-11-02", None),),
        operator="Repsol", confidence="high",
        sources=("https://www.repsol.com/en/press-room/press-releases/2018/repsol-completes-purchase-of-viesgos-assets-and-customers/index.cshtml", "https://elperiodicodelaenergia.com/e-on-espana-recupera-la-marca-viesgo/",),
    ),
    Plant(
        "es_escatron_3", "Escatrón 3", site="Escatrón", country="ES", technology=GAS,
        units=(
            _pu("18WECT3-123456-N", "ESCAT3", "B04", GAS, 804.3, 2015, 2026, ("18WECT3TG1-123-X", "18WECT3TG2-123-Q", "18WECT3TV1-123-O", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("EON", 1.0, None, "2015-04-01", precision_from="month", precision_to="month", source="https://elperiodicodelaenergia.com/e-on-espana-recupera-la-marca-viesgo/"), _s("VIESGO", 1.0, "2015-04-01", "2018-11-02", precision_from="month", precision_to="month"), _s("REPSOL", 1.0, "2018-11-02", None),),
        operator="Repsol", confidence="high",
        sources=("https://www.repsol.com/en/press-room/press-releases/2018/repsol-completes-purchase-of-viesgos-assets-and-customers/index.cshtml", "https://elperiodicodelaenergia.com/e-on-espana-recupera-la-marca-viesgo/",),
    ),
    Plant(
        "es_amorebieta", "Amorebieta (Bizkaia Energía)", site="Amorebieta", country="ES", technology=GAS,
        units=(
            _pu("18WAMBIETA-12-0S", "AMBIETA", "B04", GAS, 786.4, 2015, 2026, ("18WAMBITG1-12--P", "18WAMBITG2-12-CT", "18WAMBITV-123-CK", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("AMOREBIETA_OWNERS", 1.0),),
        operator="Bizkaia Energía", confidence="medium",
        sources=("https://elperiodicodelaenergia.com/la-central-de-ciclo-combinado-de-amorebieta-bizkaia-cambia-de-duenos/",),
    ),
    Plant(
        "es_bahia_bizkaia", "Bahía de Bizkaia", site="Bahía de Bizkaia", country="ES", technology=GAS,
        units=(
            _pu("18WBAHIAB-123-0X", "BAHIAB", "B04", GAS, 785.3, 2015, 2026, ("18WBAHITG1-12-CR", "18WBAHITG2-12-CK", "18WBAHITV-123-CB", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("BBE_OWNERS", 1.0),),
        operator="BBE", confidence="high",
        sources=("https://www.eleconomista.es/empresas-finanzas/noticias/6128762/10/14/Iberdrola-obtiene-plusvalias-de-646-millones-por-la-venta-del-25-de-Bahia-Bizkaia-Electricidad-a-BP.html",),
        note="Iberdrola sold its 25 % in 2014, before the registry window",
    ),
    Plant(
        "es_besos_endesa", "Besòs 3 + 5", site="Besòs", country="ES", technology=GAS,
        units=(
            _pu("18WBES3-12345-0V", "BESOS 3", "B04", GAS, 411.9, 2015, 2026, ("18WBES3-12345-C7", )),
            _pu("18WBES5-123456-T", "BESOS 5", "B04", GAS, 859.0, 2015, 2026, ("18WBES5TG1-123-2", "18WBES5TG2-123-W", "18WBES5TV-1234-K", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="Endesa", confidence="high",
        sources=("http://www.gencat.cat/mediamb/declaracions_ambientals/ES-CAT-000410.pdf",),
        note="Besòs 3 is 100 % Endesa (not 50/50)",
    ),
    Plant(
        "es_besos_naturgy", "Besòs 4", site="Besòs", country="ES", technology=GAS,
        units=(
            _pu("18WBES4-12345-0L", "BESOS 4", "B04", GAS, 399.7, 2015, 2026, ("18WBES4-12345-CY", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/3625537_0.pdf",),
    ),
    Plant(
        "es_campo_gibraltar_10", "Campo de Gibraltar group 10", site="Campo de Gibraltar", country="ES", technology=GAS,
        units=(
            _pu("18WCAMGI10-12-07", "CAMPGIB1", "B04", GAS, 392.6, 2015, 2026, ("18WCAMGI10-12-CK", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 0.5, None, "2015-12-01", precision_from="month", precision_to="month"), _s("CEPSA", 0.5, None, "2015-12-01", precision_from="month", precision_to="month"), _s("NATURGY", 1.0, "2015-12-01", None, precision_from="month", precision_to="month"),),
        operator="Naturgy", confidence="medium",
        sources=("https://www.cnmc.es/sites/default/files/4216499.pdf",),
        note="Nueva Generadora del Sur (Naturgy/Cepsa 50/50) split in 2015: group 10 to Naturgy, group 20 to Cepsa (completed before 2015-12-30; mapping of CAMPGIB1 to group 10 inferred).",
    ),
    Plant(
        "es_campo_gibraltar_20", "Campo de Gibraltar group 20", site="Campo de Gibraltar", country="ES", technology=GAS,
        units=(
            _pu("18WCAMGI20--1-0D", "CAMPGIB2", "B04", GAS, 387.9, 2015, 2026, ("18WCAMGI20-12-CC", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 0.5, None, "2015-12-01", precision_from="month", precision_to="month"), _s("CEPSA", 0.5, None, "2015-12-01", precision_from="month", precision_to="month"), _s("CEPSA", 1.0, "2015-12-01", None, precision_from="month", precision_to="month"),),
        operator="Cepsa", confidence="medium",
        sources=("https://www.cnmc.es/sites/default/files/4216499.pdf",),
    ),
    Plant(
        "es_castejon_edp", "Castejón 1 + 3", site="Castejón", country="ES", technology=GAS,
        units=(
            _pu("18WCTJON1-123-06", "CASTEJO1 H", "B04", GAS, 424.9, 2015, 2026, ("18WCTJON1-123-CJ", )),
            _pu("18WCTJON3--1234S", "CASTEJO3 H", "B04", GAS, 418.4, 2015, 2026, ("18WCTJON3-1234-E", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("EDP", 1.0, None, "2020-12-01"), _s("TOTALENERGIES", 1.0, "2020-12-01", None),),
        operator="TotalEnergies", confidence="high",
        sources=("https://www.edp.com/en/news/2020/12/01/edp-concludes-sale-total-2-ccgt-plants-and-b2c-supply-business-spain",),
    ),
    Plant(
        "es_castejon_iberdrola", "Castejón 2", site="Castejón", country="ES", technology=GAS,
        units=(
            _pu("18WCTJON2-123-0Z", "CASTEJO2 I", "B04", GAS, 378.9, 2015, 2026, ("18WCTJON2-123-CB", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/2035578_3.pdf",),
    ),
    Plant(
        "es_castellon", "Castellón 3-4", site="Castellón", country="ES", technology=GAS,
        units=(
            _pu("18WCTN3-12345-04", "CASTELLO 3", "B04", GAS, 782.0, 2015, 2026, ("18WCTN3TG1-12-CI", "18WCTN3TG2-12-CB", "18WCTN3TV-123-C2", )),
            _pu("18WCTN4-123456-C", "CASTELLO 4", "B04", GAS, 839.3, 2015, 2026, ("18WCTN4TG1-123-M", "18WCTN4TG2-123-F", "18WCTN4TV-1234-3", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/2035578_3.pdf",),
    ),
    Plant(
        "es_castelnou", "Castelnou", site="Castelnou", country="ES", technology=GAS,
        units=(
            _pu("18WCTNU-12345-0U", "CASTELNOU", "B04", GAS, 790.6, 2015, 2026, ("18WCTNUTG1-12-C7", "18WCTNUTG2-12-C0", "18WCTNUTV-123-CS", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENGIE", 1.0),),
        operator="Engie", confidence="high",
        sources=("https://engie.es/actividades/energia-termica/gas-natural/",),
    ),
    Plant(
        "es_cartagena_engie", "Cartagena (ex-AES, Engie)", site="Cartagena (Engie)", country="ES", technology=GAS,
        units=(
            _pu("18WESCCC1-123-0T", "ESCCC1", "B04", GAS, 402.6, 2015, 2026, ("18WESCCC1-123-C5", )),
            _pu("18WESCCC2-123-0L", "ESC GDF 2", "B04", GAS, 401.3, 2015, 2026, ("18WESCCC2-123-CY", )),
            _pu("18WESCCC3-123-0D", "ESC GDF 3", "B04", GAS, 395.2, 2015, 2026, ("18WESCCC3-123-CQ", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENGIE", 1.0),),
        operator="Engie", confidence="medium",
        sources=("https://es.wikipedia.org/wiki/Engie_Energ%C3%ADa_Cartagena",),
    ),
    Plant(
        "es_cartagena_naturgy", "Cartagena (Naturgy)", site="Cartagena (Naturgy)", country="ES", technology=GAS,
        units=(
            _pu("18WCTGN1-1234-0C", "ESC CART 1", "B04", GAS, 418.2, 2015, 2026, ("18WCTGN1-1234-CP", )),
            _pu("18WCTGN2-1234-03", "ESC CART 2", "B04", GAS, 417.8, 2015, 2026, ("18WCTGN2-1234-CG", )),
            _pu("18WCTGN3-1234-0V", "ESC CART 3", "B04", GAS, 412.7, 2015, 2026, ("18WCTGN3-1234-C7", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/3625537_0.pdf",),
    ),
    Plant(
        "es_escombreras_6", "Escombreras 6", site="Escombreras", country="ES", technology=GAS,
        units=(
            _pu("18WESC6-12345-07", "ESC IBER 6", "B04", GAS, 815.6, 2015, 2026, ("18WESC6TG1-12-CL", "18WESC6TG2-12-CE", "18WESC6TV-123-C5", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/2035578_3.pdf",),
    ),
    Plant(
        "es_palos", "Palos de la Frontera 1-3", site="Palos", country="ES", technology=GAS,
        units=(
            _pu("18WPALOS1-123-0Z", "PALOS1", "B04", GAS, 386.7, 2015, 2026, ("18WPALOS1-123-CB", )),
            _pu("18WPALOS2-123-0R", "PALOS2", "B04", GAS, 389.1, 2015, 2026, ("18WPALOS2-123-C3", )),
            _pu("18WPALOS3-123-0J", "PALOS3", "B04", GAS, 391.0, 2015, 2026, ("18WPALOS3-123-CW", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/3625537_0.pdf",),
    ),
    Plant(
        "es_port_barcelona", "Port de Barcelona 1-2", site="Port de Barcelona", country="ES", technology=GAS,
        units=(
            _pu("18WPBCN1-12345-D", "PBCN1", "B04", GAS, 434.8, 2015, 2026, ("18WPBCN1-1234-PG", )),
            _pu("18WPBCN2-12345-4", "PBCN2", "B04", GAS, 431.4, 2015, 2026, ("18WPBCN2-1234-P7", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/3625537_0.pdf",),
    ),
    Plant(
        "es_plana_del_vent_1", "Plana del Vent 1", site="Plana del Vent", country="ES", technology=GAS,
        units=(
            _pu("18WPVENT1--1234A", "PVENT1", "B04", GAS, 420.1, 2015, 2026, ("18WPVENT1-1234-X", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ALPIQ", 1.0, None, "2019-06-01", kind="drawing_right", precision_from="month", precision_to="month"), _s("NATURGY", 1.0, "2019-06-01", None, precision_from="month", precision_to="month"),),
        operator="Naturgy", confidence="medium",
        sources=("https://www.diaridetarragona.com/economia/naturgy-recupera-su-planta-de-gas-de-plana-del-vent-en-lhospitalet-de-linfant-20190529-0029-DRDT201905290029",),
        note="operation and economics ceded to Alpiq España from 2011 until Naturgy recovered the plant (~2019-05).",
    ),
    Plant(
        "es_plana_del_vent_2", "Plana del Vent 2", site="Plana del Vent", country="ES", technology=GAS,
        units=(
            _pu("18WPVENT2--12342", "Plana del Vent", "B04", GAS, 414.0, 2015, 2026, ("18WPVENT2-1234-P", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ALPIQ", 1.0),),
        operator="Alpiq", confidence="high",
        sources=("https://www.alpiq.com/energy/assets/thermal-power-plants/plana-del-vent-gas-fired-combined-cycle-power-plant",),
    ),
    Plant(
        "es_sagunto", "Sagunto 1-3", site="Sagunto", country="ES", technology=GAS,
        units=(
            _pu("18WSAGU1-123--0J", "SAGU1", "B04", GAS, 409.7, 2015, 2026, ("18WSAGU1-1234-CC", )),
            _pu("18WSAGU2-123--0A", "SAGU2", "B04", GAS, 411.8, 2015, 2026, ("18WSAGU2-1234-C3", )),
            _pu("18WSAGU3-123--01", "SAGU3", "B04", GAS, 410.6, 2015, 2026, ("18WSAGU3-1234-CV", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/3625537_0.pdf",),
    ),
    Plant(
        "es_san_roque_naturgy", "San Roque 1", site="San Roque", country="ES", technology=GAS,
        units=(
            _pu("18WSROQ1-1234-06", "SANROQUE1", "B04", GAS, 389.8, 2015, 2026, ("18WSROQ1-1234-CJ", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/3625537_0.pdf",),
    ),
    Plant(
        "es_san_roque_endesa", "San Roque 2", site="San Roque", country="ES", technology=GAS,
        units=(
            _pu("18WSROQ2-1234-0Y", "SANROQUE2", "B04", GAS, 401.8, 2015, 2026, ("18WSROQ2-1234-CA", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="Endesa", confidence="medium",
    ),
    Plant(
        "es_aceca_iberdrola", "Aceca 3", site="Aceca", country="ES", technology=GAS,
        units=(
            _pu("18WACE3-12345-00", "ACECA 3 IB", "B04", GAS, 386.0, 2015, 2026, ("18WACE3-12345-CD", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/2035578_3.pdf",),
        note="Aceca 3 is Iberdrola's, Aceca 4 Naturgy's",
    ),
    Plant(
        "es_aceca_naturgy", "Aceca 4", site="Aceca", country="ES", technology=GAS,
        units=(
            _pu("18WACE4-12345-0R", "ACECA 4 UF", "B04", GAS, 372.6, 2015, 2026, ("18WACE4-12345-C3", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", confidence="high",
        sources=("https://www.cnmc.es/sites/default/files/3625537_0.pdf",),
    ),
    Plant(
        "es_duero", "Duero hydro (UGH Duero)", site="Duero", country="ES", technology=HYDRO_RESERVOIR,
        units=(
            _pu("18WDUER-12345-0N", "DUERO G", "B12", HYDRO_RESERVOIR, 3543.3, 2015, 2026, ("18WAL11-12345-AZ", "18WAL12-12345-AP", "18WAL13-12345-AF", "18WAL14-12345-A5", "18WAL15-12345-AW", "18WAL16-12345-AM", "18WAL21-12345-AO", "18WAL22-12345-AE", "18WCA21-12345-AJ", "18WRIC21-1234-AZ", "18WSA21-12345-AX", "18WSA22-12345-AN", "18WVC21-12345-A7", "18WVRN1-12345-A3", "18WVRN2-12345-AU", "18WVRN3-12345-AK", "18WVRN4-12345-AA", "18WVRN5-12345-A0", "18WVRN6-12345-AR", )),
            _pu("18WDUEB-12345-0Z", "DUERO B", "B10", HYDRO_PUMPED, 1308.0, 2015, 2026, ("18WAL21B-12345-W", "18WAL22B-12345-M", "18WVRN1B-12345-B", "18WVRN2B-12345-1", "18WVRN3B-12345-S", "18WVRN4B-12345-I", "18WVRN5B-12345-8", "18WVRN6B-12345-Z", ), counted=False),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="medium",
        note="hydro management unit aggregating the Duero stations (Aldeadávila, Villarino, Saucelle, …); the 'B' entry is the pumping side and does not count towards capacity",
    ),
    Plant(
        "es_tajo", "Tajo hydro (UGH Tajo)", site="Tajo", country="ES", technology=HYDRO_RESERVOIR,
        units=(
            _pu("18WTAJO-12345-0U", "TAJO G", "B12", HYDRO_RESERVOIR, 2232.3, 2015, 2026, ("18WCED1-12345-AZ", "18WCED2-12345-AP", "18WCED3-12345-AF", "18WCED4-12345-A5", "18WGYG1-12345-A6", "18WJMO1-12345-AN", "18WJMO2-12345-AD", "18WJMO3-12345-A3", "18WJMO4-12345-AU", )),
            _pu("18WTAJB-12345-0C", "TAJO B", "B10", HYDRO_PUMPED, 380.0, 2015, 2026, (), counted=False),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="medium",
    ),
    Plant(
        "es_sil", "Sil hydro (UGH Sil)", site="Sil", country="ES", technology=HYDRO_RESERVOIR,
        units=(
            _pu("18WSIL-123456-0G", "SIL G", "B12", HYDRO_RESERVOIR, 1556.6, 2015, 2026, ("18WEST21-12345-C", "18WSOU1-12345-A1", )),
            _pu("18WSILB-12345-0I", "SIL B", "B10", HYDRO_PUMPED, 412.0, 2015, 2026, (), counted=False),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="high",
        sources=("https://www.iberdrolaespana.com/about-us/business-lines/hydoelectric-energy/sil-basin",),
    ),
    Plant(
        "es_muela", "Cortes-La Muela", site="Cortes-La Muela", country="ES", technology=HYDRO_PUMPED,
        units=(
            _pu("18WMUEL-12345-03", "MUELA G", "B10|B12", HYDRO_PUMPED, 1511.7, 2015, 2026, ("18WMUE1-12345-FP", "18WMUE2-12345-FF", "18WMUE3-12345-F5", "18WMUE4-123456-6", "18WMUE5-123456-X", "18WMUE6-123456-N", "18WMUE7-123456-D", )),
            _pu("18WMUELP-12345-D", "MUELA GPRU", "B12", HYDRO_RESERVOIR, 849.6, 2015, 2016, ("18WMUE4-123456-6", "18WMUE5-123456-X", "18WMUE6-123456-N", "18WMUE7-123456-D", )),
            _pu("18WMUEB-12345-0T", "MUELA B", "B10", HYDRO_PUMPED, 1390.0, 2015, 2026, ("18WMUE1B-12345-6", "18WMUE2B-12345-X", "18WMUE3B-12345-N", "18WMUE4B-12345-D", "18WMUE5B-12345-3", "18WMUE6B-12345-U", "18WMUE7B-12345-K", ), counted=False),
            _pu("18WMUEBP-12345-2", "MUELA BP", "B10", HYDRO_PUMPED, 768.0, 2015, 2016, ("18WMUE4B-12345-D", "18WMUE5B-12345-3", "18WMUE6B-12345-U", "18WMUE7B-12345-K", ), counted=False),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="medium",
    ),
    Plant(
        "es_jucar", "Júcar hydro (UGH Júcar)", site="Júcar", country="ES", technology=HYDRO_RESERVOIR,
        units=(
            _pu("18WJUCA-12345-0Q", "JUCAR", "B12", HYDRO_RESERVOIR, 739.0, 2015, 2026, ("18WCO21-12345--L", "18WCO22-12345-AQ", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("IBERDROLA", 1.0),),
        operator="Iberdrola", confidence="medium",
    ),
    Plant(
        "es_sil_bibei", "Sil-Bibei hydro (Endesa)", site="Sil-Bibei", country="ES", technology=HYDRO_RESERVOIR,
        units=(
            _pu("18WSBEU-12345-0Q", "SIL-BIB-EU", "B12", HYDRO_RESERVOIR, 625.9, 2015, 2026, ()),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="Endesa", confidence="medium",
        sources=("https://www.inega.gal/sites/default/files/2024-01/centrales_gran_hidraulica.pdf",),
        note="owner inferred from the Galician registry and the unit name",
    ),
    Plant(
        "es_ebro_pyrenees", "Ebro-Pyrenees hydro (ENHER/FECSA, Endesa)", site="Ebro-Pyrenees (Endesa)", country="ES", technology=HYDRO_RESERVOIR,
        units=(
            _pu("18WEBRFEN-123-0T", "ENH-FEC-GR", "B12", HYDRO_RESERVOIR, 1870.7, 2015, 2026, ()),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ENDESA", 1.0),),
        operator="Endesa", confidence="medium",
    ),
    Plant(
        "es_mino", "Miño hydro (Naturgy)", site="Miño", country="ES", technology=HYDRO_RESERVOIR,
        units=(
            _pu("18WUFMI-12345-0L", "GNF MIÑO", "B12", HYDRO_RESERVOIR, 941.1, 2015, 2026, ("18WBEL1-12345-AY", "18WBEL2-12345-AO", "18WBEL3-12345-AE", )),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("NATURGY", 1.0),),
        operator="Naturgy", confidence="high",
        sources=("https://www.inega.gal/sites/default/files/2024-01/centrales_gran_hidraulica.pdf",),
    ),
    Plant(
        "es_ebro_acciona", "Ebro hydro (EBRACC 1-2)", site="Ebro (EBRACC)", country="ES", technology=HYDRO_RESERVOIR,
        units=(
            _pu("18WEBRACC1-123-Y", "EBRACC1", "B12", HYDRO_RESERVOIR, 429.1, 2015, 2026, ()),
            _pu("18WEBRACC2-123-R", "EBRACC2", "B12", HYDRO_RESERVOIR, 162.0, 2015, 2026, ()),
        ),
        zones=(ZonePeriod("ES", None, None),),
        stakes=(_s("ACCIONA", 1.0),),
        operator="Acciona", confidence="low",
        note="owner inferred from the unit name (Acciona received Endesa hydro assets in 2009); no universe owner assumed",
    ),
    Plant(
        "it_chivasso", "Chivasso", site="Chivasso", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S01CHVSE", "CHIVASSO", "B04|B20", GAS, 1123.0, 2015, 2022, ("26WUUUCHIVASSO1V", "26WUUUCHIVASSO2T", ), registration="IT-legacy"),
            _pu("26W-SZ1CHVSCHIVM", "IM_S01CHVSUP_CHIVASSO_1", "B04|B09", GAS, 838.0, 2022, 2026, ("26WUUUCHIVASSO1V", ), registration="IT-2022"),
            _pu("26W-S01CHVSCHIV0", "IM_S01CHVSUP_CHIVASSO_2", "B04|B09", GAS, 370.0, 2022, 2026, ("26WUUUCHIVASSO2T", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("EDIPOWER", 1.0),),
        operator="A2A", confidence="high",
        sources=("https://www.gruppoa2a.it/it/investitori/strategia/acquisizioni-disinvestimenti",),
    ),
    Plant(
        "it_moncalieri", "Moncalieri", site="Moncalieri", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S01MNCLB", "MONCALIERI", "B04", GAS, 780.0, 2015, 2022, ("26WUMONCALIERI36", "26WUUMONCALRPW2S", "26WUUUS01MNCL01T", ), registration="IT-legacy"),
            _pu("26W-S01MNCLMONCJ", "IM_S01MNCLUP_MONCALIERI_3", "B04|B09", GAS, 373.0, 2022, 2026, ("26WUMONCALIERI36", ), registration="IT-2022"),
            _pu("26W-SZ1MNCLMONC4", "IM_S01MNCLUP_MONCALRPW_2", "B04|B09", GAS, 381.0, 2022, 2026, ("26WUUMONCALRPW2S", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("IREN", 1.0),),
        operator="Iren Energia", confidence="high",
        sources=("https://www.mase.gov.it/portale/documents/d/guest/rapporto_situazione_autorizzazioni_aprile2023-aprile2024-pdf",),
    ),
    Plant(
        "it_turbigo", "Turbigo", site="Turbigo", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S03TRBGZ", "TURBIGO", "B04|B20", GAS, 1569.0, 2015, 2022, ("26WUUUUTURBIGO1Q", "26WUUUUTURBIGO2O", "26WUUUUTURBIGO3M", "26WUUUUTURBIGO4K", ), registration="IT-legacy"),
            _pu("26W-S03TRBGTURBK", "IM_S03TRBGUP_TURBIGO_3", "B04|B09", GAS, 425.0, 2022, 2026, ("26WUUUUTURBIGO3M", ), registration="IT-2022"),
            _pu("26W-SZ3TRBGTURB5", "IM_S03TRBGUP_TURBIGO_4", "B04|B09", GAS, 800.0, 2022, 2026, ("26WUUUUTURBIGO4K", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("IREN", 1.0),),
        operator="Iren Energia", confidence="high",
        sources=("https://www.milanofinanza.it/news/iren-lascia-edipower-si-porta-via-due-centrali-e-45-milioni-di-debito-201306282009453365",),
        note="Iren received Turbigo in the 2013 Edipower demerger",
    ),
    Plant(
        "it_livorno_ferraris", "Livorno Ferraris", site="Livorno Ferraris", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S01ECLF6", "E.ON C.TE LIVORNO FERRARIS", "B04|B20", GAS, 804.0, 2015, 2022, ("26WUNCTLVRNFRR1D", ), registration="IT-legacy"),
            _pu("26W-S01ECLFNCTLB", "IM_S01ECLFUP_NCTLVRNFRR_1", "B04|B09", GAS, 776.0, 2022, 2026, ("26WUNCTLVRNFRR1D", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("EON", 0.75, None, "2015-07-01", source="https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/"), _s("EPH", 0.75, "2015-07-01", None, source="https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/"), _s("BKW", 0.25),),
        operator="EP Produzione / TTEP", confidence="high",
        sources=("https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/",),
        note="E.ON → EPH closed 2015-07-01; BKW's 25 % confirmed at 2008 only",
    ),
    Plant(
        "it_entracque", "Entracque (Chiotas + Rovina)", site="Entracque", country="IT", technology=HYDRO_PUMPED,
        units=(
            _pu("26WIMPI-S01ENTRP", "ENTRACQUE_CHRO", "B10", HYDRO_PUMPED, 1064.0, 2015, 2022, ("26WUETQCHIOTAS1O", ), registration="IT-legacy"),
            _pu("26WIMPI-R01ENTRX", "ENTRACQUE ROVINA", "B10", HYDRO_PUMPED, 125.0, 2015, 2022, ("26WUETQ-ROVINA1Y", ), registration="IT-legacy"),
            _pu("26W-S01ENTRETQCL", "IM_S01ENTRUP_ETQCHIOTAS_1", "B10", HYDRO_PUMPED, 1064.0, 2022, 2026, ("26WUETQCHIOTAS1O", ), registration="IT-2022"),
            _pu("26W-R01ENTRETQ-M", "IM_R01ENTRUP_ETQ_ROVINA_1", "B10", HYDRO_PUMPED, 125.0, 2022, 2026, ("26WUETQ-ROVINA1Y", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", confidence="high",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_roncovalgrande", "Roncovalgrande", site="Roncovalgrande", country="IT", technology=HYDRO_PUMPED,
        units=(
            _pu("26WIMPI-S03RNCVS", "RONCOVALGRANDE", "B10", HYDRO_PUMPED, 1000.0, 2015, 2022, ("26WUURONCOVALG13", ), registration="IT-legacy"),
            _pu("26W-S03RNCVRONCH", "IM_S03RNCVUP_RONCOVALG_1", "B10", HYDRO_PUMPED, 1000.0, 2022, 2026, ("26WUURONCOVALG13", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", confidence="high",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_edolo", "Edolo", site="Edolo", country="IT", technology=HYDRO_PUMPED,
        units=(
            _pu("26WIMPI-S03EDLO9", "EDOLO", "B10", HYDRO_PUMPED, 950.0, 2015, 2022, ("26WUUUUUUEDOLO19", ), registration="IT-legacy"),
            _pu("26W-S03EDLOEDOLM", "IM_S03EDLOUP_EDOLO_1", "B10", HYDRO_PUMPED, 950.0, 2022, 2026, ("26WUUUUUUEDOLO19", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", confidence="high",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_grosio", "Grosio (Premadio-Grosio)", site="Grosio", country="IT", technology=HYDRO_ROR,
        units=(
            _pu("26WIMPIGROSIO-11", "GROSIO", "B11", HYDRO_ROR, 737.0, 2015, 2022, ("26WPREM-GROSIO10", ), registration="IT-legacy"),
            _pu("26WAI-PREM-GROSO", "IMAI_PREM-GROSIO_1", "B11", HYDRO_ROR, 737.0, 2022, 2026, ("26WPREM-GROSIO10", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("A2A", 1.0),),
        operator="A2A", confidence="high",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_san_fiorano", "San Fiorano", site="San Fiorano", country="IT", technology=HYDRO_PUMPED,
        units=(
            _pu("26WIMPI-S03SFRNQ", "S.FIORANO", "B10", HYDRO_PUMPED, 544.0, 2015, 2022, ("26WUUZ-FIORANO1X", ), registration="IT-legacy"),
            _pu("26WIMPI-M03SFRN0", "S.FIORANO_GENERAZIONE", "B12", HYDRO_RESERVOIR, 272.0, 2016, 2022, ("26WUSZRNGNRZNE21", ), registration="IT-legacy"),
            _pu("26W-S03SFRNS-FIB", "IM_S03SFRNUP_S.FIORANO_1", "B10", HYDRO_PUMPED, 272.0, 2022, 2026, ("26WUUZ-FIORANO1X", ), registration="IT-2022"),
            _pu("26W-M03SFRNSFRNA", "IM_M03SFRNUP_SFRNGNRZNE_2", "B12", HYDRO_RESERVOIR, 268.0, 2022, 2026, ("26WUSZRNGNRZNE21", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", confidence="medium",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_cassano", "Cassano d'Adda", site="Cassano d'Adda", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S03ACMNW", "CASSANO", "B04", GAS, 969.0, 2015, 2022, ("26WUUUUCASSANO1K", "26WUUUUCASSANO2I", ), registration="IT-legacy"),
            _pu("26W-S03ACMNCASSO", "IM_S03ACMNUP_CASSANO_2", "B04|B09", GAS, 843.0, 2022, 2026, ("26WUUUUCASSANO2I", ), registration="IT-2022"),
            _pu("26WCCGT-CASSANO3", "CCGT_CASSANO_UP_OEAEMAE_31922", "B04", GAS, 855.0, 2023, 2026, ("26WOEAEMAE31922V", ), registration="IT-2022"),
            _pu("26WCASSANO-OEAE5", "IM_S03ACMNUP_CASSANO_3", "B04|B09", GAS, 110.0, 2024, 2026, ("26WOEAEMAE316250", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("A2A", 1.0),),
        operator="A2A", confidence="high",
        sources=("https://www.gruppoa2a.it/it/chi-siamo/nostri-impianti/termoelettrici/centrale-cassano",),
        note="new ~920 MW CCGT authorised 2024-12-17 (capacity-market 2022); start-up not confirmed",
    ),
    Plant(
        "it_ferrera", "Ferrera Erbognone (EniPower)", site="Ferrera Erbognone", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S03FERRD", "ENIPOWER FERRERA ERBOGNONE", "B04|B20", GAS, 1006.0, 2015, 2022, ("26WNPWRFRRRRB10Q", "26WUNPWRFRRRRB8C", "26WUNPWRFRRRRB9A", ), registration="IT-legacy"),
            _pu("26W-S03FERRNPWR1", "IM_S03FERRUP_NPWRFRRRRB_10", "B04|B09", GAS, 230.0, 2022, 2026, ("26WNPWRFRRRRB10Q", ), registration="IT-2022"),
            _pu("26W-SY3FERRNPWRY", "IM_S03FERRUP_NPWRFRRRRB_9", "B04|B09", GAS, 381.0, 2022, 2026, ("26WUNPWRFRRRRB9A", ), registration="IT-2022"),
            _pu("26W-SZ3FERRNPWRN", "IM_S03FERRUP_NPWRFRRRRB_8", "B04|B09", GAS, 395.0, 2022, 2026, ("26WUNPWRFRRRRB8C", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENIPOWER", 1.0),),
        operator="EniPower", confidence="high",
    ),
    Plant(
        "it_mantova", "Mantova (EniPower)", site="Mantova", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S03EMC43", "ENIPOWER MANTOVA", "B04|B20", GAS, 813.0, 2015, 2022, ("26WUNPWRMNTOVA1P", "26WUNPWRMNTOVA2N", "26WUNPWRMNTOVA3L", ), registration="IT-legacy"),
            _pu("26W-SY3EMC4NPWR0", "IM_S03EMC4UP_NPWRMNTOVA_3", "B04|B09", GAS, 395.0, 2022, 2026, ("26WUNPWRMNTOVA3L", ), registration="IT-2022"),
            _pu("26W-SZ3EMC4NPWRQ", "IM_S03EMC4UP_NPWRMNTOVA_2", "B04|B09", GAS, 381.0, 2022, 2026, ("26WUNPWRMNTOVA2N", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENIPOWER", 1.0),),
        operator="EniPower", confidence="medium",
        note="minority partner not confirmed; no universe owner",
    ),
    Plant(
        "it_ostiglia", "Ostiglia", site="Ostiglia", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S03OSTG2", "OSTIGLIA", "B04|B20", GAS, 1457.0, 2015, 2022, ("26WUUOSTIGLIA12K", "26WUUUOSTIGLIA17", "26WUUUOSTIGLIA25", "26WUUUOSTIGLIA33", "26WUUUOSTIGLIA41", ), registration="IT-legacy"),
            _pu("26W-SV3OSTGOSTIA", "IM_S03OSTGUP_OSTIGLIA_12", "B04|B09", GAS, 755.0, 2022, 2026, ("26WUUOSTIGLIA12K", ), registration="IT-2022"),
            _pu("26W-SY3OSTGOSTIE", "IM_S03OSTGUP_OSTIGLIA_3", "B04", GAS, 373.0, 2022, 2026, ("26WUUUOSTIGLIA33", ), registration="IT-2022"),
            _pu("26W-SU3OSTGOSTIL", "IM_S03OSTGUP_OSTIGLIA_13", "B09", GAS, 590.0, None, None, ("26WOSTIGLIA1300P", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("EON", 1.0, None, "2015-07-01", source="https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/"), _s("EPH", 1.0, "2015-07-01", None, source="https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/"),),
        operator="EP Produzione", confidence="high",
        sources=("https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/",),
    ),
    Plant(
        "it_sermide", "Sermide", site="Sermide", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S03SRMDD", "SERMIDE", "B04", GAS, 1151.0, 2015, 2022, ("26WUUUUSERMIDE3O", "26WUUUUSERMIDE4M", ), registration="IT-legacy"),
            _pu("26W-S03SRMDSERMH", "IM_S03SRMDUP_SERMIDE_3", "B04|B09", GAS, 385.0, 2022, 2026, ("26WUUUUSERMIDE3O", ), registration="IT-2022"),
            _pu("26W-SZ3SRMDSERM2", "IM_S03SRMDUP_SERMIDE_4", "B04|B09", GAS, 845.0, 2022, 2026, ("26WUUUUSERMIDE4M", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("EDIPOWER", 1.0),),
        operator="A2A", confidence="high",
        sources=("https://www.gruppoa2a.it/it/investitori/strategia/acquisizioni-disinvestimenti",),
    ),
    Plant(
        "it_tavazzano", "Tavazzano e Montanaso", site="Tavazzano", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S03TVZZK", "TAVAZZANO", "B04|B20", GAS, 1450.0, 2015, 2022, ("26WTAVAZZANO-C64", "26WUUTAVAZZANO5Z", "26WUUTAVAZZANO8T", ), registration="IT-legacy"),
            _pu("26W-S03TVZZ1159W", "IM_S03TVZZUP_TAVAZZANO_1", "B04|B09|B20", GAS, 790.0, 2024, 2026, ("26W115980315710U", ), registration="IT-2022"),
            _pu("26W-S03TVZZTAVAZ", "IM_S03TVZZUP_TAVAZZANO_C_6", "B04|B09", GAS, 371.0, 2022, 2026, ("26WTAVAZZANO-C64", ), registration="IT-2022"),
            _pu("26W-SZ3TVZZTAVAK", "IM_S03TVZZUP_TAVAZZANO_5", "B04|B09", GAS, 765.0, 2022, 2026, ("26WUUTAVAZZANO5Z", ), registration="IT-2022"),
            _pu("26W-SX3TVZZTAVA5", "UP_TAVAZZANO_8", "B20", GAS, 300.0, 2022, 2024, (), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("EON", 1.0, None, "2015-07-01", source="https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/"), _s("EPH", 1.0, "2015-07-01", None, source="https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/"),),
        operator="EP Produzione", confidence="high",
        sources=("https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/",),
    ),
    Plant(
        "it_turano_bertonico", "Turano Lodigiano-Bertonico", site="Turano Lodigiano", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S03CDTL1", "CENTRALE DI TURANO LODIGIANO - BERTONICO (LO)", "B04", GAS, 800.0, 2015, 2022, ("26WUCNTRLDTRNL1C", ), registration="IT-legacy"),
            _pu("26W-S03CDTLCNTRJ", "IM_S03CDTLUP_CNTRLDTRNL_1", "B04|B09", GAS, 800.0, 2022, 2026, ("26WUCNTRLDTRNL1C", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("SORGENIA", 1.0),),
        operator="Sorgenia", confidence="medium",
        note="A2A ran it under a tolling swap 2015-11..2020-10 (no ownership)",
    ),
    Plant(
        "it_fusina_coal", "Fusina (coal)", site="Fusina", country="IT", technology=HARD_COAL,
        units=(
            _pu("26WIMPI-S05FTSNK", "FUSINA T.", "B05|B20", HARD_COAL, 871.0, 2015, 2022, ("26WUUUFUSINA-T18", "26WUUUFUSINA-T26", "26WUUUFUSINA-T34", "26WUUUFUSINA-T42", "26WUUUUFUSINAT63", ), registration="IT-legacy"),
            _pu("26W-SZ5FTSNFUSIO", "IM_S05FTSNUP_FUSINA_T_3", "B05", HARD_COAL, 280.0, 2022, 2023, ("26WUUUFUSINA-T34", ), registration="IT-2022"),
            _pu("26W-SX5FTSNFUSI9", "IM_S05FTSNUP_FUSINA_T_4", "B05", HARD_COAL, 280.0, 2022, 2023, ("26WUUUFUSINA-T42", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", closed_on="2024-01-01", closure_note="coal units 1-2 retired end-2021, units 3-4 on 2023-12-31", confidence="high",
        sources=("https://it.wikipedia.org/wiki/Centrale_termoelettrica_%22Andrea_Palladio%22",),
    ),
    Plant(
        "it_fusina_ccgt", "Fusina (new CCGT)", site="Fusina", country="IT", technology=GAS,
        units=(
            _pu("26W-SV5FTSNFUSIV", "IM_S05FTSNUP_FUSINAT_7", "B04|B05|B09", GAS, 796.0, 2025, 2026, ("26WFUSINAT700001", )),
            _pu("26WFS7-CCGT-OEEV", "FS7_CCGT_UP_OEEPSNL_31611", "B20", GAS, 840.0, 2025, 2026, ("26WOEEPSNL31611K", )),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", confidence="medium",
        note="new ~840 MW CCGT (about 2025); start-up day not confirmed",
    ),
    Plant(
        "it_levante", "Levante (Porto Marghera)", site="Porto Marghera Levante", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S05PMAR7", "LEVANTE", "B04", GAS, 753.0, 2015, 2022, ("26WUUUULEVANTE35", "26WUUUULEVANTE43", "26WUUUULEVANTE51", ), registration="IT-legacy"),
            _pu("26W-S05PMARLEVA0", "IM_S05PMARUP_LEVANTE_3", "B04|B09", GAS, 388.0, 2022, 2026, ("26WUUUULEVANTE35", ), registration="IT-2022"),
            _pu("26W-SY5PMARLEVAX", "IM_S05PMARUP_LEVANTE_5", "B04|B09", GAS, 817.0, 2022, 2026, ("26WUUUULEVANTE51", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("EDISON", 1.0),),
        operator="Edison", confidence="medium",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_torviscosa", "Torviscosa", site="Torviscosa", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S06TRVC2", "TORVISCOSA", "B04|B20", GAS, 867.0, 2015, 2022, ("26WUTORVISCOSA1F", ), registration="IT-legacy"),
            _pu("26W-S06TRVCTORV6", "IM_S06TRVCUP_TORVISCOSA_1", "B04|B09", GAS, 867.0, 2022, 2026, ("26WUTORVISCOSA1F", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("EDISON", 1.0),),
        operator="Edison", confidence="medium",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_vado_ligure", "Vado Ligure", site="Vado Ligure", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S07VTDR2", "VADO TERM.", "B04|B20", GAS, 1353.0, 2015, 2022, ("26WUUUVADOTERM5P", "26WUUVADO-TERM3T", "26WUUVADO-TERM4R", ), registration="IT-legacy"),
            _pu("26W-SY7VTDRVADOM", "IM_S07VTDRUP_VADOTERM_5", "B04|B09", GAS, 784.0, 2022, 2026, ("26WUUUVADOTERM5P", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("TIRRENO_POWER", 1.0, source="https://www.tirrenopower.com/wp-content/uploads/2026/05/Tirreno-Power-Fascicolo-2025-Traduzione-Inglese.pdf"),),
        operator="Tirreno Power", closure_note="coal units VL3/VL4 seized 2014-03-11, shut definitively 2016; VL5 CCGT remains", confidence="high",
        sources=("https://www.tirrenopower.com/wp-content/uploads/2026/05/Tirreno-Power-Fascicolo-2025-Traduzione-Inglese.pdf", "https://www.tirrenopower.com/wp-content/uploads/2020/02/TP_Bilancio_31_12_2015_ENG.pdf",),
        note="Engie still held 50 % of Tirreno Power at 2025-12-31",
    ),
    Plant(
        "it_la_spezia", "La Spezia (Eugenio Montale)", site="La Spezia", country="IT", technology=HARD_COAL,
        units=(
            _pu("26WIMPI-S07SCPZX", "SPEZIA CENTR", "B05|B20", HARD_COAL, 1169.0, 2015, 2021, ("26WUUSPEZIA-CE1X", "26WUUSPEZIA-CE2V", "26WUUSPEZIA-CE3T", )),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", closed_on="2021-12-23", closure_note="coal unit SP3 shut 2021-12-22", confidence="high",
        sources=("https://it.wikipedia.org/wiki/Centrale_termoelettrica_%22Eugenio_Montale%22",),
    ),
    Plant(
        "it_la_casella", "La Casella", site="La Casella", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S08LCCS4", "LA CASELLA C.LE", "B04|B20", GAS, 1476.0, 2015, 2022, ("26WULCSELLACLE5A", "26WUULA-CASELL1P", "26WUULA-CASELL2N", "26WUULA-CASELL3L", "26WUULA-CASELL4J", ), registration="IT-legacy"),
            _pu("26W-SX8LCCSLA-CX", "IM_S08LCCSUP_LA_CASELL_1", "B04|B09", GAS, 375.0, 2022, 2026, ("26WUULA-CASELL1P", ), registration="IT-2022"),
            _pu("26W-SY8LCCSLA-CM", "IM_S08LCCSUP_LA_CASELL_2", "B04|B09", GAS, 406.0, 2022, 2026, ("26WUULA-CASELL2N", ), registration="IT-2022"),
            _pu("26W-SZ8LCCSLA-CB", "IM_S08LCCSUP_LA_CASELL_3", "B04|B09", GAS, 406.0, 2022, 2026, ("26WUULA-CASELL3L", ), registration="IT-2022"),
            _pu("26W-S08LCCSLA-CQ", "IM_S08LCCSUP_LA_CASELL_4", "B04|B09", GAS, 369.0, 2022, 2026, ("26WUULA-CASELL4J", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", confidence="high",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_piacenza", "Piacenza (Levante)", site="Piacenza", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S08PLCNW", "PIACENZA", "B04|B20", GAS, 806.0, 2015, 2022, ("26WUUUPIACENZA4O", ), registration="IT-legacy"),
            _pu("26W-S08PLCNPIACB", "IM_S08PLCNUP_PIACENZA_4", "B04|B09", GAS, 938.0, 2022, 2026, ("26WUUUPIACENZA4O", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("EDIPOWER", 1.0),),
        operator="A2A", confidence="high",
        sources=("https://www.gruppoa2a.it/it/chi-siamo/nostri-impianti/termoelettrici/centrale-piacenza",),
    ),
    Plant(
        "it_san_quirico", "San Quirico (Parma)", site="San Quirico", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S08ESDS9", "SAN  QUIRICO", "B04|B20", GAS, 137.0, 2015, 2020, ("26WUSANQUIRICO1H", ), registration="IT-legacy"),
            _pu("26WIMZI-S08ESDSA", "SAN  QUIRICO", "B04", GAS, 137.0, 2020, 2022, (), registration="IT-legacy"),
            _pu("26W-S08ESDSSANQ4", "UP_SANQUIRICO_1", "B04", GAS, 137.0, 2022, 2024, (), registration="IT-2022"),
            _pu("26WSAN-QUIRICO-R", "SAN_QUIRICO_UP_OEESDSN_31880", "B04", GAS, 837.0, 2024, 2026, ("26WOEESDSN318807", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("EDISON", 1.0),),
        operator="Edison", confidence="medium",
        note="existing Edison CHP (137 MW) plus a registered new 837 MW CCGT whose construction is not confirmed",
    ),
    Plant(
        "it_sef_ferrara", "S.E.F. Ferrara", site="Ferrara", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S08EFNP0", "S.E.F. SRL", "B04|B20", GAS, 762.0, 2015, 2022, ("26WUSCTNPWPFRR28", "26WUSCTNPWPFRR36", ), registration="IT-legacy"),
            _pu("26W-SY8EFNPSCTNW", "IM_S08EFNPUP_SCTNPWPFRR_2", "B04|B09", GAS, 381.0, 2022, 2026, ("26WUSCTNPWPFRR28", ), registration="IT-2022"),
            _pu("26W-SZ8EFNPSCTNL", "IM_S08EFNPUP_SCTNPWPFRR_3", "B04|B09", GAS, 381.0, 2022, 2026, ("26WUSCTNPWPFRR36", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENIPOWER", 0.51), _s("AXPO", 0.49),),
        operator="EniPower", confidence="high",
        sources=("https://www.axpo.com/it/it/chi-siamo/business-units/ASPI.html",),
    ),
    Plant(
        "it_porto_corsini", "Porto Corsini (Teodora)", site="Porto Corsini", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S08PCRTB", "PORTO CORSINI", "B04|B20", GAS, 742.0, 2015, 2022, ("26WUUPORTO-COR3N", "26WUUPORTO-COR4L", ), registration="IT-legacy"),
            _pu("26W-SZ8PCRTPORT3", "IM_S08PCRTUP_PORTO_COR_3", "B04|B09", GAS, 398.0, 2022, 2026, ("26WUUPORTO-COR3N", ), registration="IT-2022"),
            _pu("26W-S08PCRTPORTI", "IM_S08PCRTUP_PORTO_COR_4", "B04|B09", GAS, 398.0, 2022, 2026, ("26WUUPORTO-COR4L", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", confidence="high",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_ravenna_enipower", "Ravenna (EniPower)", site="Ravenna EniPower", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S08ERNPQ", "ENIPOWER RAVENNA", "B04|B20", GAS, 1009.0, 2015, 2022, ("26WNPWRRVENNA10P", "26WNPWRRVENNA11N", "26WUNPWRRVENNA3F", "26WUNPWRRVENNA93", ), registration="IT-legacy"),
            _pu("26W-SX8ERNPNPWRE", "IM_S08ERNPUP_NPWRRVENNA_9", "B04", GAS, 123.0, 2022, 2023, ("26WUNPWRRVENNA93", ), registration="IT-2022"),
            _pu("26W-SY8ERNPNPWR3", "IM_S08ERNPUP_NPWRRVENNA_10", "B04|B09", GAS, 381.0, 2022, 2026, ("26WNPWRRVENNA10P", ), registration="IT-2022"),
            _pu("26W-SZ8ERNPNPWRT", "IM_S08ERNPUP_NPWRRVENNA_11", "B04|B09", GAS, 395.0, 2022, 2026, ("26WNPWRRVENNA11N", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_NORD", None, None),),
        stakes=(_s("ENIPOWER", 1.0),),
        operator="EniPower", confidence="high",
    ),
    Plant(
        "it_montalto", "Montalto di Castro (Alessandro Volta)", site="Montalto di Castro", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S12MCNTU", "MONTALTO C.LE", "B04|B20", GAS, 3446.0, 2015, 2022, ("26WUUUMONTALTO1L", "26WUUUMONTALTO2J", "26WUUUMONTALTO3H", "26WUUUMONTALTO4F", ), registration="IT-legacy"),
            _pu("26W-S12MCNTMONT1", "IM_S12MCNTUP_MONTALTO_1", "B04", GAS, 238.0, 2022, 2024, ("26WUUUMONTALTO1L", ), registration="IT-2022"),
            _pu("26W-SX2MCNTMONTJ", "IM_S12MCNTUP_MONTALTO_2", "B04", GAS, 246.0, 2022, 2024, ("26WUUUMONTALTO2J", ), registration="IT-2022"),
            _pu("26W-SZ2MCNTMONTY", "IM_S12MCNTUP_MONTALTO_3", "B04", GAS, 220.0, 2022, 2024, ("26WUUUMONTALTO3H", ), registration="IT-2022"),
            _pu("26W-S12MCNTMNTAP", "IM_S12MCNTUP_MNTALTOCLE_1", "B04", GAS, 296.0, 2023, 2026, ("26WMNTALTOCLE10T", ), registration="IT-2022"),
            _pu("26W-SZ2MCNTMNTAL", "IM_S12MCNTUP_MNTALTOCLE_2", "B04|B09", GAS, 295.0, 2024, 2026, ("26WMNTALTOCLE20Q", ), registration="IT-2022"),
            _pu("26W-SY2MCNTMONT8", "UP_MONTALTO_4", "B20", GAS, 300.0, 2022, 2026, (), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_CSUD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", closure_note="steam units 3-4 out of service 2015; dismantling 2017-2025; remaining turbogas units registered 2022+", confidence="high",
        sources=("https://it.wikipedia.org/wiki/Centrale_termoelettrica_%22Alessandro_Volta%22",),
    ),
    Plant(
        "it_torrevaldaliga_nord", "Torrevaldaliga Nord", site="Torrevaldaliga Nord", country="IT", technology=HARD_COAL,
        units=(
            _pu("26WIMPI-S12TRRLD", "TORREVAL.NORD", "B05|B20", HARD_COAL, 1845.0, 2015, 2022, ("26WUUTORREVALN2K", "26WUUTORREVALN3I", "26WUUTORREVALN4G", ), registration="IT-legacy"),
            _pu("26W-S12TRRLTORRH", "IM_S12TRRLUP_TORREVALN_2", "B05|B09", HARD_COAL, 625.0, 2022, 2026, ("26WUUTORREVALN2K", ), registration="IT-2022"),
            _pu("26W-SY2TRRLTORRO", "IM_S12TRRLUP_TORREVALN_3", "B05|B09", HARD_COAL, 625.0, 2022, 2026, ("26WUUTORREVALN3I", ), registration="IT-2022"),
            _pu("26W-SZ2TRRLTORRD", "IM_S12TRRLUP_TORREVALN_4", "B05|B09", HARD_COAL, 622.0, 2022, 2026, ("26WUUTORREVALN4G", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_CSUD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", closure_note="all coal units off at end-2025, kept as reserve", confidence="high",
        sources=("https://it.wikipedia.org/wiki/Centrale_termoelettrica_di_Torrevaldaliga_Nord",),
    ),
    Plant(
        "it_torrevaldaliga_sud", "Torrevaldaliga Sud", site="Torrevaldaliga Sud", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S12TRRVU", "TORREVALDALIGA", "B04|B20", GAS, 1488.0, 2015, 2022, ("26WUTRRVLDLIGA55", "26WUTRRVLDLIGA63", "26WUUTORREVALD49", ), registration="IT-legacy"),
            _pu("26W-SZ2TRRVTRRV7", "IM_S12TRRVUP_TRRVLDLIGA_5", "B04|B09", GAS, 790.0, 2022, 2026, ("26WUTRRVLDLIGA55", ), registration="IT-2022"),
            _pu("26W-S12TRRVTRRVB", "IM_S12TRRVUP_TRRVLDLIGA_6", "B04|B09", GAS, 390.0, 2022, 2026, ("26WUTRRVLDLIGA63", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_CSUD", None, None),),
        stakes=(_s("TIRRENO_POWER", 1.0, source="https://www.tirrenopower.com/wp-content/uploads/2026/05/Tirreno-Power-Fascicolo-2025-Traduzione-Inglese.pdf"),),
        operator="Tirreno Power", confidence="high",
        sources=("https://www.tirrenopower.com/wp-content/uploads/2026/05/Tirreno-Power-Fascicolo-2025-Traduzione-Inglese.pdf",),
    ),
    Plant(
        "it_aprilia", "Aprilia", site="Aprilia", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-0300653B", "CCGT APRILIA", "B04", GAS, 787.0, 2015, 2022, ("26WUCCGTPRILIA15", ), registration="IT-legacy"),
            _pu("26W-0300653CCGTK", "IM_0300653UP_CCGTPRILIA_1", "B04|B09", GAS, 787.0, 2022, 2026, ("26WUCCGTPRILIA15", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_CSUD", None, None),),
        stakes=(_s("SORGENIA", 1.0),),
        operator="Sorgenia", confidence="medium",
    ),
    Plant(
        "it_gissi", "Gissi", site="Gissi", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S13CDGNT", "GISSI", "B04", GAS, 840.0, 2015, 2022, ("26WUUUUUUGISSI19", "26WUUUUUUGISSI27", ), registration="IT-legacy"),
            _pu("26W-S13CDGNGISSE", "IM_S13CDGNUP_GISSI_1", "B04|B09", GAS, 420.0, 2022, 2026, ("26WUUUUUUGISSI19", ), registration="IT-2022"),
            _pu("26W-SZ3CDGNGISSA", "IM_S13CDGNUP_GISSI_2", "B04|B09", GAS, 420.0, 2022, 2026, ("26WUUUUUUGISSI27", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_FOGN", None, "2019-01-01"), ZonePeriod("IT_CSUD", "2019-01-01", None),),
        stakes=(_s("A2A", 0.898),),
        operator="A2A", confidence="medium",
        sources=("https://www.gruppoa2a.it/it/chi-siamo/nostri-impianti/termoelettrici/centrale-gissi", "https://www.sec.gov/Archives/edgar/vprr/0904/09046624.pdf",),
        note="A2A held 89.8 % of AbruzzoEnergia (+ calls on 5.15 %) in 2009; when it reached 100 % is not confirmed - the documented 89.8 % is used (Sorgenia tolling 2015-11..2020-10 without ownership).",
    ),
    Plant(
        "it_presenzano_pumped", "Presenzano pumped storage (Domenico Cimarosa)", site="Presenzano", country="IT", technology=HYDRO_PUMPED,
        units=(
            _pu("26WIMPI-S15PRSN8", "PRESENZANO", "B10", HYDRO_PUMPED, 1005.0, 2015, 2022, ("26WUUPRESENZAN11", ), registration="IT-legacy"),
            _pu("26W-S15PRSNPRESC", "IM_S15PRSNUP_PRESENZAN_1", "B10", HYDRO_PUMPED, 985.0, 2022, 2026, ("26WUUPRESENZAN11", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_CSUD", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", confidence="high",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_presenzano_ccgt", "Presenzano CCGT (Flavio Crescentini)", site="Presenzano CCGT", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-1129698C", "Centrale \"Flavio Crescentini\" di Presenzano", "B04", GAS, 525.0, None, None, ("26WUCNTRLFLVCR73", ), registration="IT-legacy"),
            _pu("26W-1129698CNTRE", "IM_1129698UP_CNTRLFLVCR_7", "B04|B09", GAS, 755.0, 2022, 2026, ("26WUCNTRLFLVCR73", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_CSUD", None, None),),
        stakes=(_s("EDISON", 1.0),),
        operator="Edison", confidence="medium",
        sources=("https://www.lachirico.it/2024/10/23/edison-in-campania-nuova-centrale-a-gas-da-770-mw/",),
        note="inaugurated 2024-10",
    ),
    Plant(
        "it_sparanise", "Sparanise (Calenia Energia)", site="Sparanise", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S15SCPRH", "SPARANISE", "B04|B20", GAS, 784.0, 2015, 2022, ("26WUUSPARANISE1Q", "26WUUSPARANISE2O", ), registration="IT-legacy"),
            _pu("26W-SZ5SCPRSPARV", "IM_S15SCPRUP_SPARANISE_1", "B04|B09", GAS, 380.0, 2022, 2026, ("26WUUSPARANISE1Q", ), registration="IT-2022"),
            _pu("26W-S15SCPRSPARZ", "IM_S15SCPRUP_SPARANISE_2", "B04|B09", GAS, 380.0, 2022, 2026, ("26WUUSPARANISE2O", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_CSUD", None, None),),
        stakes=(_s("AXPO", 0.85), _s("HERA", 0.15),),
        operator="Axpo", confidence="medium",
        sources=("https://www.caleniaenergia.it/en/group/",),
        note="Hera's 15 % is a direct stake in the single-plant company; held before 2015 (assumed, not dated)",
    ),
    Plant(
        "it_brindisi_sud", "Brindisi Sud (Federico II)", site="Brindisi Sud", country="IT", technology=HARD_COAL,
        units=(
            _pu("26WIMPI-S16BSCRY", "BRINDISI SUD CE", "B05|B20", HARD_COAL, 2420.0, 2015, 2022, ("26WUBRNDSSUDCE1N", "26WUBRNDSSUDCE2L", "26WUBRNDSSUDCE3J", "26WUBRNDSSUDCE4H", ), registration="IT-legacy"),
            _pu("26W-SY6BSCRBRNDT", "IM_S16BSCRUP_BRNDSSUDCE_1", "B05|B09", HARD_COAL, 605.0, 2022, 2026, ("26WUBRNDSSUDCE1N", ), registration="IT-2022"),
            _pu("26W-S16BSCRBRNDM", "IM_S16BSCRUP_BRNDSSUDCE_3", "B05|B09", HARD_COAL, 605.0, 2022, 2026, ("26WUBRNDSSUDCE3J", ), registration="IT-2022"),
            _pu("26W-SZ6BSCRBRNDI", "IM_S16BSCRUP_BRNDSSUDCE_4", "B05|B09", HARD_COAL, 605.0, 2022, 2026, ("26WUBRNDSSUDCE4H", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_BRNN", None, "2019-01-01"), ZonePeriod("IT_SUD", "2019-01-01", None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", closure_note="coal exit planned by 2025; status after 2025 not checked", confidence="high",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_brindisi_enipower", "Brindisi (EniPower)", site="Brindisi EniPower", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S16EBNPL", "ENIPOWER BRINDISI", "B04|B20", GAS, 1275.0, 2015, 2022, ("26WNPWRBRNDSI10U", "26WUNPWRBRNDSI4A", "26WUNPWRBRNDSI82", "26WUNPWRBRNDSI90", ), registration="IT-legacy"),
            _pu("26W-S16EBNPNPWRX", "IM_S16EBNPUP_NPWRBRNDSI_10", "B04|B09", GAS, 381.0, 2022, 2026, ("26WNPWRBRNDSI10U", ), registration="IT-2022"),
            _pu("26W-SX6EBNPNPWRE", "IM_S16EBNPUP_NPWRBRNDSI_9", "B04|B09", GAS, 381.0, 2022, 2026, ("26WUNPWRBRNDSI90", ), registration="IT-2022"),
            _pu("26W-SY6EBNPNPWR3", "IM_S16EBNPUP_NPWRBRNDSI_8", "B04|B09", GAS, 381.0, 2022, 2026, ("26WUNPWRBRNDSI82", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_BRNN", None, "2019-01-01"), ZonePeriod("IT_SUD", "2019-01-01", None),),
        stakes=(_s("ENIPOWER", 1.0),),
        operator="EniPower", confidence="high",
    ),
    Plant(
        "it_modugno", "Modugno (Sorgenia Puglia)", site="Modugno", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S16CDMNU", "SORGENIA PUGLIA CENTRALE DI MODUGNO", "B04|B20", GAS, 810.0, 2015, 2022, ("26WUSRGNPGLCNT1P", ), registration="IT-legacy"),
            _pu("26W-S16CDMNSRGN3", "IM_S16CDMNUP_SRGNPGLCNT_1", "B04|B09", GAS, 810.0, 2022, 2026, ("26WUSRGNPGLCNT1P", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_BRNN", None, "2019-01-01"), ZonePeriod("IT_SUD", "2019-01-01", None),),
        stakes=(_s("SORGENIA", 1.0),),
        operator="Sorgenia", confidence="medium",
    ),
    Plant(
        "it_termoli", "Termoli (Energia Molise)", site="Termoli", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S14TERME", "ENERGIA MOLISE", "B04|B20", GAS, 769.0, 2015, 2022, ("26WUNRGAMOLISE1H", ), registration="IT-legacy"),
            _pu("26W-S14TERMNRGAW", "IM_S14TERMUP_NRGAMOLISE_1", "B04|B09", GAS, 769.0, 2022, 2026, ("26WUNRGAMOLISE1H", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_FOGN", None, "2019-01-01"), ZonePeriod("IT_SUD", "2019-01-01", None),),
        stakes=(_s("SORGENIA", 1.0),),
        operator="Sorgenia", confidence="medium",
    ),
    Plant(
        "it_altomonte", "Altomonte", site="Altomonte", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S18EADS0", "ALTOMONTE", "B04", GAS, 808.0, 2015, 2022, ("26WUUALTOMONTE1Z", ), registration="IT-legacy"),
            _pu("26W-S18EADSALTOL", "IM_S18EADSUP_ALTOMONTE_1", "B04|B09", GAS, 808.0, 2022, 2026, ("26WUUALTOMONTE1Z", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_ROSN", None, "2021-01-01"), ZonePeriod("IT_CALA", "2021-01-01", None),),
        stakes=(_s("EDISON", 1.0),),
        operator="Edison", confidence="medium",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_rossano", "Rossano", site="Rossano", country="IT", technology=MIXED_THERMAL,
        units=(
            _pu("26WIMPI-S18RTSN9", "ROSSANO TE", "B04|B06|B20", MIXED_THERMAL, 1200.0, 2015, 2022, ("26WUUROSSANO-T1T", "26WUUROSSANO-T2R", "26WUUROSSANO-T3P", )),
        ),
        zones=(ZonePeriod("IT_ROSN", None, "2021-01-01"), ZonePeriod("IT_CALA", "2021-01-01", None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", closure_note="on Enel's April-2015 decommissioning list; final closure date not confirmed (~2015-16)", confidence="medium",
        sources=("https://st.ilsole24ore.com/pdf2010/Editrice/ILSOLE24ORE/ILSOLE24ORE/Online/_Oggetti_Correlati/Documenti/Notizie/2015/04/centrali-Enel-dismissione.pdf",),
    ),
    Plant(
        "it_simeri_crichi", "Simeri Crichi", site="Simeri Crichi", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S18SCMR8", "SIMERI CRICHI", "B04", GAS, 885.0, 2015, 2022, ("26WUSMRICRICHI16", ), registration="IT-legacy"),
            _pu("26W-S18SCMRSMRI5", "IM_S18SCMRUP_SMRICRICHI_1", "B04|B09", GAS, 885.0, 2022, 2026, ("26WUSMRICRICHI16", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_ROSN", None, "2021-01-01"), ZonePeriod("IT_CALA", "2021-01-01", None),),
        stakes=(_s("EDISON", 1.0),),
        operator="Edison", confidence="medium",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_rizziconi", "Rizziconi", site="Rizziconi", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S18RCZZW", "RIZZICONI", "B04", GAS, 768.0, 2015, 2022, ("26WUURIZZICONI1S", "26WUURIZZICONI2Q", ), registration="IT-legacy"),
            _pu("26W-SZ8RCZZRIZZJ", "IM_S18RCZZUP_RIZZICONI_1", "B04|B09", GAS, 380.0, 2022, 2026, ("26WUURIZZICONI1S", ), registration="IT-2022"),
            _pu("26W-S18RCZZRIZZN", "IM_S18RCZZUP_RIZZICONI_2", "B04|B09", GAS, 380.0, 2022, 2026, ("26WUURIZZICONI2Q", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_ROSN", None, "2021-01-01"), ZonePeriod("IT_CALA", "2021-01-01", None),),
        stakes=(_s("AXPO", 1.0),),
        operator="Axpo", confidence="high",
        sources=("https://www.axpo.com/it/it/chi-siamo/business-units/ASPI.html",),
    ),
    Plant(
        "it_scandale", "Scandale (Ergosud)", site="Scandale", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S18SCNDX", "CENTRALE DI SCANDALE", "B04|B20", GAS, 826.0, 2015, 2022, ("26WUCNTRLDSCND16", "26WUCNTRLDSCND24", ), registration="IT-legacy"),
            _pu("26W-S18SCNDCNTRN", "IM_S18SCNDUP_CNTRLDSCND_1", "B04|B09", GAS, 410.0, 2022, 2026, ("26WUCNTRLDSCND16", ), registration="IT-2022"),
            _pu("26W-SZ8SCNDCNTRJ", "IM_S18SCNDUP_CNTRLDSCND_2", "B04|B09", GAS, 411.0, 2022, 2026, ("26WUCNTRLDSCND24", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_ROSN", None, "2021-01-01"), ZonePeriod("IT_CALA", "2021-01-01", None),),
        stakes=(_s("A2A", 0.5, source="https://ttep.it/it/attivita/produzione/scandale/"), _s("EON", 0.5, None, "2015-07-01", source="https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/"), _s("EPH", 0.5, "2015-07-01", None, source="https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/"),),
        operator="Ergosud", confidence="high",
        sources=("https://ttep.it/it/attivita/produzione/scandale/", "https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/",),
    ),
    Plant(
        "it_termini_imerese", "Termini Imerese (Ettore Majorana)", site="Termini Imerese", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S19TCRMT", "TERMINI IMERESE C.LE", "B04|B20", GAS, 1242.0, 2015, 2022, ("26WUTERMINI-I42G", "26WUUTERMINI-I4H", "26WUUTERMINI-I5F", "26WUUTERMINI-I6D", ), registration="IT-legacy"),
            _pu("26W-S19TCRMTERM0", "IM_S19TCRMUP_TERMINI_I_4", "B04", GAS, 250.0, 2022, 2024, ("26WUUTERMINI-I4H", ), registration="IT-2022"),
            _pu("26W-SX9TCRMTERMI", "IM_S19TCRMUP_TERMINI_I_5", "B04", GAS, 118.0, 2022, 2023, ("26WUUTERMINI-I5F", ), registration="IT-2022"),
            _pu("26W-SY9TCRMTERM7", "IM_S19TCRMUP_TERMINI_I_42", "B04", GAS, 118.0, 2022, 2023, ("26WUTERMINI-I42G", ), registration="IT-2022"),
            _pu("26W-SZ9TCRMTERMX", "IM_S19TCRMUP_TERMINI_I_6", "B04|B09", GAS, 756.0, 2022, 2026, ("26WUUTERMINI-I6D", ), registration="IT-2022"),
            _pu("26W-S19TCRMTRMNZ", "IM_S19TCRMUP_TRMNMRSCLE_43", "B04|B09", GAS, 148.0, 2023, 2026, ("26WTRMNMRSCLE43N", ), registration="IT-2022"),
            _pu("26W-SZ9TCRMTRMNV", "IM_S19TCRMUP_TRMNMRSCLE_53", "B04|B09", GAS, 148.0, 2023, 2026, ("26WTRMNMRSCLE53K", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_SICI", None, None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", confidence="high",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_san_filippo_oil", "San Filippo del Mela (oil)", site="San Filippo del Mela", country="IT", technology=OIL,
        units=(
            _pu("26WIMPI-S19SDMCS", "SAN FILIPPO DEL MELA", "B06", OIL, 866.0, 2015, 2022, ("26WUUUS-F--DEL16", "26WUUUS-F--DEL24", "26WUUUS-F--DEL5Z", "26WUUUS-F--DEL6X", ), registration="IT-legacy"),
            _pu("26W-S19SDMCS-F-L", "IM_S19SDMCUP_S.F._DEL_6", "B06|B09", OIL, 288.0, 2022, 2026, ("26WUUUS-F--DEL6X", ), registration="IT-2022"),
            _pu("26W-SX9SDMCS-F-2", "IM_S19SDMCUP_S.F._DEL_5", "B06|B09", OIL, 288.0, 2022, 2026, ("26WUUUS-F--DEL5Z", ), registration="IT-2022"),
            _pu("26W-SY9SDMCS-F-S", "IM_S19SDMCUP_S.F._DEL_1", "B06|B09", OIL, 145.0, 2022, 2026, ("26WUUUS-F--DEL16", ), registration="IT-2022"),
            _pu("26W-SZ9SDMCS-F-H", "IM_S19SDMCUP_S.F._DEL_2", "B06|B09", OIL, 145.0, 2022, 2026, ("26WUUUS-F--DEL24", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_SICI", None, None),),
        stakes=(_s("EDIPOWER", 1.0),),
        operator="A2A", confidence="high",
        sources=("https://www.gruppoa2a.it/it/chi-siamo/nostri-impianti/termoelettrici/centrale-san-filippo",),
    ),
    Plant(
        "it_san_filippo_ccgt", "San Filippo del Mela (registered CCGT)", site="San Filippo del Mela", country="IT", technology=GAS,
        units=(
            _pu("26WCCGT-SANFILIU", "CCGT_SAN_FILIPPO", "B04", GAS, 794.0, 2025, 2026, ("26WOEAEMAE31919K", )),
        ),
        zones=(ZonePeriod("IT_SICI", None, None),),
        stakes=(_s("A2A", 1.0),),
        operator="A2A", confidence="medium",
        note="registered by ENTSO-E since 2022; A2A's new CCGT is at the permit stage (not in operation)",
    ),
    Plant(
        "it_priolo", "Priolo Gargallo (Archimede)", site="Priolo Gargallo", country="IT", technology=GAS,
        units=(
            _pu("26WIMPI-S19PCRLE", "PRIOLO C.LE", "B04|B20", GAS, 744.0, 2015, 2022, ("26WUUUPRIOLO-C13", "26WUUUPRIOLO-C21", ), registration="IT-legacy"),
            _pu("26W-S19PCRLPRIOX", "IM_S19PCRLUP_PRIOLO_C_1", "B04|B09", GAS, 383.0, 2022, 2026, ("26WUUUPRIOLO-C13", ), registration="IT-2022"),
            _pu("26W-SZ9PCRLPRIOT", "IM_S19PCRLUP_PRIOLO_C_2", "B04|B09", GAS, 383.0, 2022, 2026, ("26WUUUPRIOLO-C21", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_PRGP", None, "2019-01-01"), ZonePeriod("IT_SICI", "2019-01-01", None),),
        stakes=(_s("ENEL", 1.0),),
        operator="Enel", confidence="high",
        sources=("https://en.wikipedia.org/wiki/List_of_power_stations_in_Italy",),
    ),
    Plant(
        "it_isab_energy", "ISAB Energy IGCC", site="ISAB Energy", country="IT", technology=COAL_GAS,
        units=(
            _pu("26WIMPI-S19IESBL", "ISAB ENERGY", "B03|B20", COAL_GAS, 576.0, 2015, 2022, ("26WUISABENERGY2N", "26WUISABENERGY3L", "26WUUISAB-ENER1O", ), registration="IT-legacy"),
            _pu("26W-SX9IESBISABA", "IM_S19IESBUP_ISABENERGY_3", "B03|B09", COAL_GAS, 288.0, 2022, 2026, ("26WUISABENERGY3L", ), registration="IT-2022"),
            _pu("26W-SZ9IESBISABP", "IM_S19IESBUP_ISABENERGY_2", "B03|B09", COAL_GAS, 288.0, 2022, 2026, ("26WUISABENERGY2N", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_SICI", None, None),),
        stakes=(_s("ISAB", 1.0),),
        operator="ISAB", confidence="medium",
        sources=("https://it.wikipedia.org/wiki/Raffineria_ISAB",),
        note="ERG exited ISAB Energy around 2014-06-30 - no universe owner in the registry window",
    ),
    Plant(
        "it_fiume_santo", "Fiume Santo", site="Fiume Santo", country="IT", technology=HARD_COAL,
        units=(
            _pu("26WIMPI-S20FOMSR", "FIUMESANTO", "B05|B20", HARD_COAL, 914.0, 2015, 2022, ("26WUFIUMESANTO6Y", "26WUFZUMESANTO5Y", "26WUUFIUMESANT1J", "26WUUFIUMESANT2H", "26WUUFIUMESANT3F", "26WUUFIUMESANT4D", ), registration="IT-legacy"),
            _pu("26W-SZ0FOMSFIUMC", "IM_S20FOMSUP_FIUMESANT_3", "B05|B09", HARD_COAL, 267.0, 2022, 2026, ("26WUUFIUMESANT3F", ), registration="IT-2022"),
            _pu("26W-SW0FOMSFIUM8", "IM_S20FOMSUP_FIUMESANT_4", "B05|B09", HARD_COAL, 267.0, 2022, 2026, ("26WUUFIUMESANT4D", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_SARD", None, None),),
        stakes=(_s("EON", 1.0, None, "2015-07-01", source="https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/"), _s("EPH", 1.0, "2015-07-01", None, source="https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/"),),
        operator="EP Produzione", confidence="high",
        sources=("https://www.eppowereurope.cz/en/tiskove-zpravy/eph-completed-transaction-purchase-e-italia-coal-gas-generation-assets-italy/",),
    ),
    Plant(
        "it_sarlux", "Sarlux IGCC", site="Sarlux", country="IT", technology=COAL_GAS,
        units=(
            _pu("26WIMPI-S20SRLXH", "SARLUX", "B03|B20", COAL_GAS, 630.0, 2015, 2022, ("26WUUUUUSARLUX1W", ), registration="IT-legacy"),
            _pu("26W-S20SRLXSARL4", "IM_S20SRLXUP_SARLUX_1", "B03|B09", COAL_GAS, 590.0, 2022, 2026, ("26WUUUUUSARLUX1W", ), registration="IT-2022"),
        ),
        zones=(ZonePeriod("IT_SARD", None, None),),
        stakes=(_s("SARAS", 1.0),),
        operator="Sarlux", confidence="high",
    ),
)

# Universe tickers without any registered plant (all 25 names are covered: plants or a reason here).
NO_PLANT_TICKERS: Final[Mapping[str, str]] = MappingProxyType({
    "ACE.MI": "Acea: water, networks and waste-to-energy; no dispatchable station above 500 MW in the registry zones",
    "TRN.MI": "Terna: regulated Italian power TSO - no generation",
    "SRG.MI": "Snam: regulated gas transmission and storage - no power generation",
    "RED.MC": "Redeia: regulated Spanish TSO - no generation in the peninsular zone",
    "ENG.MC": "Enagás: regulated gas TSO - no power generation",
    "ELI.BR": "Elia Group: power TSO (Elia, 50Hertz) - no generation",
    "RENE.LS": "REN: Portuguese power and gas TSO - no generation",
    "IG.MI": "Italgas: gas distribution - no power generation",
    "EDPR.LS": "EDP Renováveis: wind and solar only - non-dispatchable technologies are out of scope",
    "ERG.MI": "ERG: left ISAB Energy (IGCC) in 2014; ERG Power Priolo (480 MW) and the Terni hydro stations are below 500 MW",
    "SLR.MC": "Solaria: solar only - out of scope",
})

# Unit technology overrides (ENTSO-E psrType only a noise code or a retired fuel), with the evidence.
UNIT_TECHNOLOGY_OVERRIDES: Final[Mapping[str, tuple[str, str]]] = MappingProxyType({
    "26W-SV5FTSNFUSIV": (GAS, "Fusina 7 (B04|B05|B09): the gas unit next to the coal units retired by 2023-12-31; coal code treated as legacy"),
    "26WFS7-CCGT-OEEV": (GAS, "Fusina new CCGT registered only as B20; legacy/sister unit is B04"),
    "26W-SU3OSTGOSTIL": (GAS, "Ostiglia 13 registered only as B09; the site is gas-only (legacy registration B04)"),
    "26W-SX3TVZZTAVA5": (GAS, "Tavazzano 8 registered only as B20; the site is gas-only (legacy registration B04)"),
    "26W-SY2MCNTMONT8": (GAS, "Montalto 4 registered only as B20; the site is gas-only (legacy registration B04)"),
})

# Production units above or at the threshold (or at a site near it) deliberately not registered, with the reason.
EXCLUDED_UNITS: Final[Mapping[str, str]] = MappingProxyType({
    "11WD2SILT000157E": "KW Silz (TIWAG, 500 MW): exactly at, not above, the threshold",
    "26WIMPI-S16BNRNH": "Brindisi Nord (Edipower/A2A, 500 MW): exactly at the threshold; out of service since 2012",
    "26WIMZI-S16BNRNI": "Brindisi Nord (Edipower/A2A, 500 MW): exactly at the threshold; out of service since 2012",
    "26WIMYI-S19ANPAB": "Anapo pumped storage (Enel, 500 MW): exactly at the threshold",
    "26W-S19ANPAANAPE": "Anapo pumped storage (Enel, 500 MW, 2022 re-registration): exactly at the threshold",
    "17W100P100P0241N": "Vitry 3 (EDF): Vitry 3+4 = 500 MW, not above the threshold; closed 2015",
    "17W100P100P0242L": "Vitry 4 (EDF): Vitry 3+4 = 500 MW, not above the threshold; closed 2015",
    "26WIMPI-S09RSNOR": "Rosen Rosignano: A71 installed capacity 400/325 MW (A95 nominal 650 MW) - below the threshold",
    "26W-S09RSNOROSEB": "Rosen Rosignano (2022 re-registration): A71 325 MW, A95 nominal 650 MW - below the threshold",
    "26WIMPI-S06MTNFA": "Monfalcone coal (A2A, 315 MW): site below the threshold",
    "26W-S06MTNFMONFM": "Monfalcone coal (A2A, 2022 re-registration): site below the threshold",
    "26W-SZ6MTNFMONF7": "Monfalcone coal (A2A, 2022 re-registration): site below the threshold",
    "26WCCGTMONFALCOP": "Monfalcone new CCGT (A2A): registered with 0 MW installed (A71) - under construction, COD targeted 2027",
    "26WIMPI-S01LNEIG": "Leinì (Engie, 385 MW): below the threshold",
    "26W-S01LNEILEINX": "Leinì (Engie, 409 MW, 2022 re-registration): below the threshold",
    "26WIMPI-S04CMGI4": "Cimego (230 MW): the 2021 overlap with the Chiese re-registration (335 MW) is a replacement, not a 565 MW site",
    "26WIMPICHIESE-1B": "Chiese/Cimego (335 MW): below the threshold",
    "26WIMPIALENCO-1B": "Lanzada/Valmalenco (350 MW; 2016 re-registration of the 188 MW entry): below the threshold",
    "18WSLTG-12345-0T": "Estany-Gento-Sallente (Endesa): generation side 439 MW - below the threshold (pumping side not counted)",
    "18WSLTB-12345-05": "Estany-Gento-Sallente (Endesa): pumping side - not counted",
    "18WTJEG-12345-0K": "Tajo de la Encantada (Endesa): generation side 377 MW - below the threshold",
    "18WTJEB-12345-0X": "Tajo de la Encantada (Endesa): pumping side - not counted",
    "11WD2FFW-000203E": "HKW West Frankfurt (Mainova, 273 MW): a different station from HKW West Wolfsburg - below the threshold",
    "11WD2WBWK000317H": "HKW West Wolfsburg (277 MW): a different station from HKW West Frankfurt - below the threshold",
    "26WIMPI-0693236B": "Taranto CET 2 (ILVA, 450 MW): below the threshold (2022 re-registration counted once)",
    "26W-0693236CET2G": "Taranto CET 2 (ILVA, 450 MW, 2022 re-registration): below the threshold",
    "18WGAR1-12345-08": "Santa María de Garoña (Nuclenor: Iberdrola/Endesa 50/50, 455 MW): below the threshold; closed 2017",
})

# Site capacity (MW, max over 2015-2026 of the concurrently registered A71 capacity) - the threshold evidence.
SITE_CAPACITY_MW: Final[Mapping[str, float]] = MappingProxyType({
    "Aboño": 1465.3,
    "Aceca": 758.6,
    "Algeciras": 820.5,
    "Almaraz": 2017.1,
    "Alqueva": 762.0,
    "Altbach/Deizisau": 769.0,
    "Alto Lindoso": 630.0,
    "Altomonte": 808.0,
    "Amorebieta": 786.4,
    "Aprilia": 787.0,
    "Aramon": 1370.0,
    "Arcos": 1585.2,
    "Arrúbal": 784.6,
    "As Pontes": 2258.5,
    "Ascó": 1987.5,
    "Bahía de Bizkaia": 785.3,
    "Belleville": 2620.0,
    "Bergkamen": 717.0,
    "Besòs": 1670.6,
    "Bexbach": 726.0,
    "Blayais": 3640.0,
    "Bouchain": 585.0,
    "Boxberg": 2470.0,
    "Brindisi EniPower": 1275.0,
    "Brindisi Sud": 2420.0,
    "Brokdorf": 1410.0,
    "Bugey": 3580.0,
    "Campo de Gibraltar": 780.5,
    "Cartagena (Engie)": 1199.1,
    "Cartagena (Naturgy)": 1248.7,
    "Cassano d'Adda": 1808.0,
    "Castejón": 1222.2,
    "Castellón": 1621.3,
    "Castelnou": 790.6,
    "Cattenom": 5200.0,
    "Chinon": 3620.0,
    "Chivasso": 1208.0,
    "Chooz": 3000.0,
    "Civaux": 2990.0,
    "Cofrentes": 1063.9,
    "Compostilla": 1143.3,
    "Coo-Trois-Ponts": 1164.0,
    "Cordemais": 2530.0,
    "Cortes-La Muela": 2361.3,
    "Cruas": 3660.0,
    "DK6": 796.0,
    "Dampierre": 3560.0,
    "Datteln": 1052.0,
    "Doel": 2935.0,
    "Dormagen": 586.0,
    "Duero": 3543.3,
    "Dürnrohr": 761.4,
    "Ebro (EBRACC)": 591.1,
    "Ebro-Pyrenees (Endesa)": 1870.7,
    "Edolo": 950.0,
    "Emsland": 3156.0,
    "Entracque": 1189.0,
    "Escatrón": 804.3,
    "Escombreras": 815.6,
    "Ferrara": 762.0,
    "Ferrera Erbognone": 1006.0,
    "Fessenheim": 1760.0,
    "Fiume Santo": 914.0,
    "Flamanville": 4280.0,
    "Flémalle": 890.0,
    "Foix": 505.5,
    "Frades II": 780.0,
    "Franken I": 823.0,
    "Frimmersdorf": 580.0,
    "Fusina": 1636.0,
    "GKM Mannheim": 1983.0,
    "Gardanne": 745.0,
    "Gersteinwerk": 2003.0,
    "Gissi": 840.0,
    "Goldisthal": 1060.0,
    "Golfech": 2620.0,
    "Gouvães": 880.0,
    "Grafenrheinfeld": 1275.0,
    "Grand'Maison": 1714.0,
    "Gravelines": 5460.0,
    "Grohnde": 1360.0,
    "Grosio": 737.0,
    "Gundremmingen": 2572.0,
    "Hamm-Uentrop": 850.0,
    "Heilbronn": 1028.0,
    "Herne": 1676.1,
    "Heyden": 875.0,
    "Huckingen": 600.0,
    "ISAB Energy": 576.0,
    "Ibbenbüren": 791.0,
    "Illwerke": 2142.0,
    "Ingolstadt": 772.0,
    "Inkoo": 695.0,
    "Irsching": 1822.0,
    "Isar": 1410.0,
    "Jänschwalde": 2998.0,
    "Júcar": 739.0,
    "Karlsruhe RDK": 1700.0,
    "Knapsack": 1210.0,
    "La Bâthie": 602.0,
    "La Casella": 1556.0,
    "La Robla": 619.0,
    "La Spezia": 1169.0,
    "Lares": 826.0,
    "Lausward": 1145.0,
    "Le Havre": 580.0,
    "Limberg": 961.0,
    "Lippendorf": 1782.0,
    "Litoral": 1119.5,
    "Livorno Ferraris": 804.0,
    "Los Barrios": 570.0,
    "Loviisa": 992.0,
    "Lünen": 746.0,
    "Mainz-Wiesbaden": 1655.0,
    "Malta": 730.0,
    "Mantova": 813.0,
    "Markersbach": 960.0,
    "Martigues": 930.0,
    "Mehrum": 690.0,
    "Meirama": 557.2,
    "Mellach": 838.0,
    "Meri-Pori": 565.0,
    "Miño": 941.1,
    "Modugno": 810.0,
    "Moncalieri": 780.0,
    "Montalto di Castro": 3446.0,
    "Montézic": 910.0,
    "Moorburg": 1600.0,
    "München Süd": 929.2,
    "Narcea": 501.7,
    "Neckarwestheim": 1320.0,
    "Neurath": 4212.0,
    "Niederaußem": 3398.0,
    "Niehl": 866.0,
    "Nogent": 2620.0,
    "Olkiluoto": 3380.0,
    "Ostiglia": 1457.0,
    "Palos": 1166.8,
    "Paluel": 5320.0,
    "Pego": 1413.0,
    "Penly": 2660.0,
    "Philippsburg": 1402.0,
    "Piacenza": 938.0,
    "Plana del Vent": 834.1,
    "Porcheville": 2290.0,
    "Port de Barcelona": 866.2,
    "Porto Corsini": 796.0,
    "Porto Marghera Levante": 1205.0,
    "Presenzano": 1005.0,
    "Presenzano CCGT": 755.0,
    "Priolo Gargallo": 766.0,
    "Ravenna EniPower": 1009.0,
    "Reuter West": 564.0,
    "Revin": 808.0,
    "Ribatejo": 1176.0,
    "Rizziconi": 768.0,
    "Roncovalgrande": 1000.0,
    "Rossano": 1200.0,
    "Rostock": 514.0,
    "Sagunto": 1232.1,
    "Saint-Alban": 2670.0,
    "Saint-Laurent": 1830.0,
    "San Filippo del Mela": 1660.0,
    "San Fiorano": 816.0,
    "San Quirico": 974.0,
    "San Roque": 791.6,
    "Sarlux": 630.0,
    "Scandale": 826.0,
    "Schkopau": 900.0,
    "Schluchseewerk": 1763.0,
    "Scholven": 828.0,
    "Schwarze Pumpe": 1510.0,
    "Seraing": 1345.42,
    "Sermide": 1230.0,
    "Sil": 1556.6,
    "Sil-Bibei": 625.9,
    "Simeri Crichi": 885.0,
    "Simmering": 1349.2,
    "Sines": 1180.0,
    "Soto de Ribera": 1439.6,
    "Sparanise": 784.0,
    "Staudinger": 1132.0,
    "Super-Bissorte": 742.3,
    "Tajo": 2232.3,
    "Tapada do Outeiro": 990.0,
    "Tavazzano": 2226.0,
    "Termini Imerese": 1538.0,
    "Termoli": 769.0,
    "Teruel": 1055.7,
    "Theiß": 765.0,
    "Tihange": 3015.8,
    "Torrevaldaliga Nord": 1872.0,
    "Torrevaldaliga Sud": 1488.0,
    "Torviscosa": 867.0,
    "Tricastin": 3660.0,
    "Trillo": 1003.4,
    "Turano Lodigiano": 800.0,
    "Turbigo": 1569.0,
    "Vado Ligure": 1353.0,
    "Vaires-sur-Marne": 542.0,
    "Vandellós": 1045.3,
    "Veltheim": 703.0,
    "Vianden": 1294.0,
    "Voerde": 1390.0,
    "Walsum": 1095.0,
    "Weiher": 656.0,
    "Weisweiler": 2390.0,
    "Westfalen": 1013.7,
    "Wilhelmshaven (Rüstersiel)": 726.0,
    "Wilhelmshaven (Uniper)": 757.0,
    "Émile Huchet": 1487.0,
})

# ---------------------------------------------------------------------------------------------------------------------
# Indexes and validation (at import)
# ---------------------------------------------------------------------------------------------------------------------
PLANTS_BY_ID: Final[Mapping[str, Plant]] = MappingProxyType({p.plant_id: p for p in PLANTS})


def _build_eic_index() -> dict[str, tuple[str, str, str | None]]:
    """EIC → (plant_id, production-unit EIC, generation-unit EIC or None)."""
    index: dict[str, tuple[str, str, str | None]] = {}
    for plant in PLANTS:
        for unit in plant.units:
            for eic, gu in ((unit.eic, None), *((g, g) for g in unit.generation_units)):
                entry = (plant.plant_id, unit.eic, gu)
                if eic in index and index[eic][0] != plant.plant_id:
                    raise RegistryError(f"EIC {eic} in {index[eic][0]} und {plant.plant_id}.")
                index.setdefault(eic, entry)
    return index


EIC_INDEX: Final[Mapping[str, tuple[str, str, str | None]]] = MappingProxyType(_build_eic_index())


def _boundaries(items: Iterable[Stake | TickerLink]) -> list[pd.Timestamp]:
    points = {REGISTRY_START_UTC}
    for item in items:
        for value in (item.valid_from, item.valid_to):
            if value is not None:
                points.add(_ts(value))  # type: ignore[arg-type]
    return sorted(points)


def _check_stakes(label: str, stakes: tuple[Stake, ...]) -> None:
    for stake in stakes:
        if stake.owner not in ENTITIES:
            raise RegistryError(f"{label}: unbekannter Eigentümer {stake.owner!r}.")
        if not (0.0 < stake.share <= 1.0 + _SHARE_TOLERANCE):
            raise RegistryError(f"{label}: Anteil {stake.share} von {stake.owner} außerhalb (0, 1].")
        if stake.kind not in STAKE_KINDS or {stake.precision_from, stake.precision_to} - set(PRECISIONS):
            raise RegistryError(f"{label}: ungültige Art/Präzision {stake}.")
        if stake.valid_from is not None and stake.valid_to is not None and _ts(stake.valid_from) >= _ts(stake.valid_to):  # type: ignore[operator]
            raise RegistryError(f"{label}: leeres Intervall {stake.valid_from} → {stake.valid_to}.")
    for at in _boundaries(stakes):
        for kind in STAKE_KINDS:
            total = sum(s.share for s in stakes if s.kind == kind and s.active(at))
            if total > 1.0 + _SHARE_TOLERANCE:
                raise RegistryError(f"{label}: {kind}-Anteile {total:.4f} > 1 am {at.date()}.")
        if not any(s.active(at) for s in stakes):
            raise RegistryError(f"{label}: kein Eigentümer am {at.date()}.")


def _validate_registry() -> None:
    """Fail at import if the registry is inconsistent (the tests pin the content hash on top)."""
    universe = set(UNIVERSE_TICKERS)
    for key, entity in ENTITIES.items():
        if key != entity.key:
            raise RegistryError(f"ENTITIES: Schlüssel {key} ≠ {entity.key}.")
        for link in entity.links:
            if link.ticker not in universe:
                raise RegistryError(f"{key}: {link.ticker} ist nicht im EUR-Universum.")
            if (not (0.0 < link.share <= 1.0) or link.relation not in RELATIONS
                    or {link.precision_from, link.precision_to} - set(PRECISIONS)):
                raise RegistryError(f"{key}: ungültiger Link {link}.")
            if link.relation in ("associate", "joint_venture") and link.share < LOOK_THROUGH_MIN_SHARE - _SHARE_TOLERANCE:
                raise RegistryError(f"{key}: Durchsicht {link.share} < {LOOK_THROUGH_MIN_SHARE} nicht modelliert.")
    if len(PLANTS_BY_ID) != len(PLANTS):
        raise RegistryError("PLANTS: doppelte plant_id.")
    sites: dict[str, list[Plant]] = {}
    for plant in PLANTS:
        label = plant.plant_id
        if plant.technology not in TECHNOLOGIES or plant.confidence not in CONFIDENCES:
            raise RegistryError(f"{label}: Technologie/Konfidenz ungültig.")
        if not plant.units or not plant.zones:
            raise RegistryError(f"{label}: ohne Einheiten oder Zone.")
        for zone in plant.zones:
            if zone.zone not in REGISTRY_ZONES:
                raise RegistryError(f"{label}: Zone {zone.zone} nicht registriert.")
        for eic in plant.eics:
            if not is_valid_eic(eic):
                raise RegistryError(f"{label}: EIC {eic} verletzt die Prüfziffer.")
        for unit in plant.units:
            if unit.technology not in TECHNOLOGIES or not (unit.capacity_mw > 0 and math.isfinite(unit.capacity_mw)):
                raise RegistryError(f"{label}: Einheit {unit.eic} ungültig.")
            forced = UNIT_TECHNOLOGY_OVERRIDES.get(unit.eic)
            if forced is not None and unit.technology != forced[0]:
                raise RegistryError(f"{label}: Einheit {unit.eic} weicht vom Technologie-Override ab.")
        _check_stakes(label, plant.stakes)
        gus = {g for u in plant.units for g in u.generation_units}
        for gu, stakes in plant.unit_stakes:
            if gu not in gus:
                raise RegistryError(f"{label}: Override für fremde Erzeugungseinheit {gu}.")
            _check_stakes(f"{label}/{gu}", stakes)
        for item in plant.unquantified:
            if item.ticker not in universe:
                raise RegistryError(f"{label}: {item.ticker} nicht im Universum.")
        sites.setdefault(plant.site, []).append(plant)
    for site, plants in sites.items():
        if len({p.country for p in plants}) != 1:
            raise RegistryError(f"Standort {site}: mehrere Länder.")
    stray = set(UNIT_TECHNOLOGY_OVERRIDES) - set(EIC_INDEX)
    if stray:
        raise RegistryError(f"Technologie-Override für nicht registrierte Einheiten: {sorted(stray)}.")
    owners = tickers_with_plants()
    missing = universe - owners - set(NO_PLANT_TICKERS)
    both = owners & set(NO_PLANT_TICKERS)
    if missing or both:
        raise RegistryError(f"Universum nicht vollständig abgedeckt: fehlend {sorted(missing)}, doppelt {sorted(both)}.")


def tickers_with_plants() -> set[str]:
    """Universe tickers with a (look-through) stake in at least one registered plant at some time."""
    out: set[str] = set()
    for plant in PLANTS:
        stakes = list(plant.stakes) + [s for _, group in plant.unit_stakes for s in group]
        for stake in stakes:
            out.update(link.ticker for link in ENTITIES[stake.owner].links)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Lookup and point-in-time exposure
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class UnitMatch:
    """Result of resolving the EICs of a message."""

    plant: Plant
    production_unit: str
    generation_unit: str | None
    matched_by: str  # "generation_unit" | "production_unit"


def get_plant(plant_id: str) -> Plant:
    """Plant by id.

    Raises:
        RegistryError: unknown id.
    """
    try:
        return PLANTS_BY_ID[plant_id]
    except KeyError:
        raise RegistryError(f"Unbekannte plant_id {plant_id!r}.") from None


def resolve_unit(unit_eic: str | None, production_unit_eic: str | None = None) -> UnitMatch | None:
    """Plant of a message: the generation-unit EIC first (it carries unit-level overrides), then the production unit.

    Returns ``None`` if neither EIC is registered (plant below the threshold, out of scope or out of the zones).
    """
    for eic, how in ((unit_eic, "generation_unit"), (production_unit_eic, "production_unit")):
        if eic is None or eic not in EIC_INDEX:
            continue
        plant_id, pu, gu = EIC_INDEX[eic]
        if how == "generation_unit" and gu is None:
            how = "production_unit"  # the message quoted a production-unit EIC in the unit field
        return UnitMatch(PLANTS_BY_ID[plant_id], pu, gu, how)
    return None


def plant_for_eic(eic: str) -> Plant:
    """Plant of a production- or generation-unit EIC.

    Raises:
        RegistryError: EIC not registered.
    """
    match = resolve_unit(eic, None)
    if match is None:
        raise RegistryError(f"EIC {eic!r} ist nicht registriert.")
    return match.plant


@dataclass(frozen=True, slots=True)
class TickerExposure:
    """Economic exposure of one universe ticker to one plant at one time."""

    ticker: str
    share: float
    kind: str  # "equity" | "drawing_right"
    via: tuple[str, ...]  # owner entities
    relations: tuple[str, ...]


def ticker_exposures(plant: Plant, at: pd.Timestamp, generation_unit: str | None = None) -> dict[str, TickerExposure]:
    """Universe exposure of ``plant`` at ``at`` (drawing rights take precedence over equity; see module docstring)."""
    t = _as_utc(at)
    stakes = [s for s in plant.stakes_for(generation_unit) if s.active(t)]
    parts: dict[str, dict[str, list[tuple[float, str, str]]]] = {}
    for stake in stakes:
        for link in ENTITIES[stake.owner].links:
            if link.active(t):
                parts.setdefault(link.ticker, {}).setdefault(stake.kind, []).append(
                    (stake.share * link.share, stake.owner, link.relation))
    out: dict[str, TickerExposure] = {}
    for ticker, by_kind in parts.items():
        kind = DRAWING_RIGHT if DRAWING_RIGHT in by_kind else EQUITY
        items = by_kind[kind]
        share = min(1.0, sum(i[0] for i in items))
        if share > 0:
            out[ticker] = TickerExposure(ticker, share, kind, tuple(dict.fromkeys(i[1] for i in items)),
                                         tuple(dict.fromkeys(i[2] for i in items)))
    return out


@dataclass(frozen=True, slots=True)
class ControllingTicker:
    """Universe ticker with the largest direct (non-parent) exposure; ``majority`` if ≥ 50 %."""

    ticker: str
    share: float
    majority: bool


def controlling_ticker(plant: Plant, at: pd.Timestamp, generation_unit: str | None = None) -> ControllingTicker | None:
    """Controlling equity ticker of ``plant`` at ``at`` (``None`` if no universe ticker holds a stake).

    Parent look-through (Enel via Endesa) never controls; ties are broken by ticker order of the universe.
    """
    exposures = ticker_exposures(plant, at, generation_unit)
    direct = {t: e for t, e in exposures.items() if set(e.relations) != {"parent"}}
    if not direct:
        return None
    order = {t: i for i, t in enumerate(UNIVERSE_TICKERS)}
    ticker, exposure = max(direct.items(), key=lambda kv: (kv[1].share, -order[kv[0]]))
    return ControllingTicker(ticker, exposure.share, exposure.share >= 0.5 - _SHARE_TOLERANCE)


def ambiguous_tickers(plant: Plant, at: pd.Timestamp, generation_unit: str | None = None) -> tuple[str, ...]:
    """Universe tickers whose exposure changes at a stake/link boundary whose date is uncertain around ``at``."""
    t = _as_utc(at)
    out: set[str] = set()
    stakes = plant.stakes_for(generation_unit)

    def near(bound: str | None, precision: str) -> bool:
        window = PRECISIONS[precision]
        return bound is not None and window > pd.Timedelta(0) and abs(t - _ts(bound)) < window  # type: ignore[operator]

    for stake in stakes:
        tickers = {link.ticker for link in ENTITIES[stake.owner].links}
        if tickers and (near(stake.valid_from, stake.precision_from) or near(stake.valid_to, stake.precision_to)):
            out.update(tickers)
        if not (stake.active(t) or near(stake.valid_from, stake.precision_from) or near(stake.valid_to, stake.precision_to)):
            continue
        for link in ENTITIES[stake.owner].links:
            if near(link.valid_from, link.precision_from) or near(link.valid_to, link.precision_to):
                out.add(link.ticker)
    for item in plant.unquantified:
        if _within(item.valid_from, item.valid_to, t):
            out.add(item.ticker)
    return tuple(sorted(out, key=lambda x: UNIVERSE_TICKERS.index(x)))


def zone_at(plant: Plant, at: pd.Timestamp) -> str:
    """Bidding zone of ``plant`` at ``at``; German and Austrian plants belong to DE_AT_LU before 2018-09-30 22:00 UTC."""
    t = _as_utc(at)
    zone = plant.zones[-1].zone
    for period in plant.zones:
        if _within(period.valid_from, period.valid_to, t):
            zone = period.zone
            break
    else:
        if t < (_ts(plant.zones[0].valid_from) or REGISTRY_START_UTC):
            zone = plant.zones[0].zone
    if zone in ("DE_LU", "AT") and t < DE_AT_LU_SPLIT_UTC:
        return DE_AT_LU
    return zone


def producing_capacity_mw(plant: Plant, at: pd.Timestamp, *, flexible_only: bool = False) -> float:
    """Capacity of the plant's units producing at ``at`` (0 if closed or in reserve)."""
    t = _as_utc(at)
    if (plant.closed_on is not None and t >= _ts(plant.closed_on)) or plant.in_reserve(t):  # type: ignore[operator]
        return 0.0
    units = [u for u in plant.units
             if u.counted and u.producing(t) and (not flexible_only or u.technology in FLEXIBLE_TECHNOLOGIES)]
    return _group_sum(units, lambda u: u.capacity_mw)


# ---------------------------------------------------------------------------------------------------------------------
# Tables and the frozen payload
# ---------------------------------------------------------------------------------------------------------------------
def mapping_table() -> pd.DataFrame:
    """One row per production unit: EIC, plant, site, zone, technology, capacity and the universe tickers ever exposed."""
    rows = []
    for plant in PLANTS:
        tickers = sorted({link.ticker for s in (*plant.stakes, *(x for _, g in plant.unit_stakes for x in g))
                          for link in ENTITIES[s.owner].links}, key=UNIVERSE_TICKERS.index)
        for unit in plant.units:
            rows.append({
                "eic": unit.eic, "unit_name": unit.name, "plant_id": plant.plant_id, "plant": plant.name,
                "site": plant.site, "country": plant.country, "zone": plant.zone, "technology": unit.technology,
                "plant_technology": plant.technology, "capacity_mw": unit.capacity_mw, "counted": unit.counted,
                "first_year": unit.first_year, "last_year": unit.last_year, "generation_units": len(unit.generation_units),
                "universe_tickers": "|".join(tickers), "operator": plant.operator, "confidence": plant.confidence,
            })
    return pd.DataFrame(rows)


def ticker_coverage(at: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per universe ticker: registered plants (ever or at ``at``), exposed MW, or the no-plant reason."""
    rows = []
    for ticker in UNIVERSE_TICKERS:
        plants, mw = [], 0.0
        for plant in PLANTS:
            if at is None:
                stakes = (*plant.stakes, *(x for _, g in plant.unit_stakes for x in g))
                if any(link.ticker == ticker for s in stakes for link in ENTITIES[s.owner].links):
                    plants.append(plant.plant_id)
            else:
                exposure = ticker_exposures(plant, at).get(ticker)
                if exposure is not None:
                    plants.append(plant.plant_id)
                    mw += exposure.share * producing_capacity_mw(plant, at)
        rows.append({"ticker": ticker, "n_plants": len(plants), "plants": "|".join(plants),
                     "exposed_mw": mw if at is not None else math.nan,
                     "no_plant_reason": NO_PLANT_TICKERS.get(ticker, "")})
    return pd.DataFrame(rows)


def registry_payload() -> dict[str, Any]:
    """Canonical content of the registry (everything that defines the mapping)."""
    return {
        "version": REGISTRY_VERSION, "unit_master_vintage": UNIT_MASTER_VINTAGE,
        "capacity_threshold_mw": CAPACITY_THRESHOLD_MW, "look_through_min_share": LOOK_THROUGH_MIN_SHARE,
        "flexible_technologies": sorted(FLEXIBLE_TECHNOLOGIES), "psr_technology": dict(PSR_TECHNOLOGY),
        "precisions": {k: v.days for k, v in PRECISIONS.items()}, "universe": list(UNIVERSE_TICKERS),
        "entities": {k: asdict(v) for k, v in sorted(ENTITIES.items())},
        "plants": [asdict(p) for p in PLANTS],
        "no_plant_tickers": dict(sorted(NO_PLANT_TICKERS.items())),
        "excluded_units": dict(sorted(EXCLUDED_UNITS.items())),
        "unit_technology_overrides": {k: list(v) for k, v in sorted(UNIT_TECHNOLOGY_OVERRIDES.items())},
    }


def registry_sha256() -> str:
    """SHA-256 of the canonical JSON of ``registry_payload()`` (pinned in the tests)."""
    payload = json.dumps(registry_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_validate_registry()
