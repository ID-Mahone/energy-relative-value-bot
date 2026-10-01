"""LNG terminal & vessel master data for north-west Europe: berths, geofences, FSRU exclusions, AIS ship types.

Alt-data module 3 (branch ``feature/ais-lng-tracker``, DOCUMENTATION.md §4q). **Static reference data, frozen before any
contact with prices or returns.** It tells the AIS layer (``src.data.ais_ship_tracker``) where the LNG unloading berths
are and the feature layer (``src.features.lng_supply_metrics``) how to turn a draught change at such a berth into an
unloaded volume. No signal, no veto, nothing calibrated on prices or returns. The hash of the canonical payload
(:func:`registry_sha256`) is pinned in ``tests/test_ais_lng_tracker.py`` and enters the feature specification hash;
any change is a new registry version, never an edit.

Scope (registry ``lng-terminals-v1-2026-10-01``)
------------------------------------------------
Every LNG import terminal in NL, DE, FR, BE and GB that faces the North Sea / Channel / Atlantic approaches and
receives seaborne LNG today: Gate (Rotterdam), EemsEnergyTerminal (Eemshaven), Wilhelmshaven 1 + 2, Brunsbüttel,
Stade (FSRU on berth since 2026-09, commissioning), Dunkerque LNG, Montoir-de-Bretagne, Zeebrugge, Grain LNG (Isle of
Grain), Dragon LNG and South Hook LNG (both Milford Haven - South Hook is registered because its jetty lies 5.7 km from
Dragon's and would otherwise be mis-assigned). Out of scope (``EXCLUDED_TERMINALS``): Le Havre FSRU (left 2026-01),
Deutsche Ostsee / Mukran (Baltic), Fos / Cavaou (Mediterranean).

Geofences
---------
A *berth* is the point where an LNG carrier lies while discharging: the jetty head (onshore terminals) or the FSRU's
live AIS position (floating terminals - carriers moor alongside the FSRU, ≈ 50-100 m off its antenna). The geofence is
the disc of ``radius_m`` (default 500 m, 600 m at South Hook where the mooring dolphins span 1.2 km) around each berth
point - great-circle distance, WGS84. Discs of different terminals are ≥ 500 m apart (checked at import; closest:
Wilhelmshaven 1 / 2, 715 m between the disc edges).
Coordinates were researched on 2026-09-30 from OpenStreetMap berth outlines, operator marine manuals / port-authority
berth headings, Global Energy Monitor and live AIS positions of the moored FSRUs (per-berth ``source`` and
``confidence``; the FSRU berths agree across two sources within 80 m). *Low / medium* confidence berths (Gate jetty 3,
Dunkerque) must be confirmed by the first live track of a moored carrier (DOCUMENTATION.md §4q, open items).

The *approach box* of a terminal (± ``APPROACH_HALF_LAT_DEG`` × ± ``APPROACH_HALF_LON_DEG`` around the berth centroid,
≈ 33 × 30 km) is what the live AIS subscription listens to: large enough to hear a carrier's static/voyage report
(draught, broadcast every 6 min) for 1-2 hours before it berths and after it leaves.

Vessel identification
---------------------
AIS ship type (ITU-R M.1371-5, Table 53) is entered by the crew. ``84`` = "Tanker, carrying DG, HS or MP, IMO hazard or
pollutant category OS" (formerly *hazardous category D*; tracking sites label it "Tanker - Hazard D" and file most gas
carriers under it), but LNG ships broadcast the whole 80-89 range (e.g. the regas barge *Eemshaven LNG* sends 81, the
FSRU *Höegh Gannet* 84). A filter on 84 alone would therefore silently drop real LNG calls. The registered filter is
the tanker family 80-89 **and** a berth at a dedicated LNG jetty (the discriminating condition); ``84`` is kept as a
flag on every event so that a strict-84 sensitivity can be reported. Stationary regasification units (FSRU / regas
barge) are excluded by IMO, MMSI (incl. known former MMSIs) and name - they sit inside the geofence permanently and
their draught moves with regasification, not with a delivery.

Vessel classes (registered priors, not fitted)
----------------------------------------------
AIS carries no cargo capacity. The class is derived from the length overall (Dimension A + B) and carries a nominal
cargo capacity and the typical laden-minus-ballast difference of the *reported* static draught (public design data
of the class; conventional 11.2-11.7 m laden / 9.0-10.1 m ballast, Q-Flex / Q-Max 12.0-12.5 m / 9.6 m, modern
170-180k m³ design 11.5 m, ballast ≈ 9.3 m - not verified). The discharged fraction of a visit is
``min(1, |ΔD| / draught_range_m)``; the resulting volume is an order-of-magnitude estimate (± 30 %), the *detection*
of a discharge does not depend on it.

Conversion (IGU World LNG Report 2020, Table 8.8): 1 m³ LNG ≈ 0.45 t ≈ 585 m³ natural gas ≈ 24.02 MMBtu;
1 MMBtu = 0.29307107 MWh (GCV). A full modern 174 000 m³ cargo ≈ 101.8 million m³ gas ≈ 1.22 TWh.

Transshipment note: Zeebrugge and Montoir transshipped Yamal LNG (Arc7 → conventional carrier) until the EU ban on
reloading services for Russian LNG (Council Regulation (EU) 2024/1745, Art. 3r of Reg. 833/2014; legacy contracts
until 2025-03-26). An unloading followed by a reload is terminal throughput, not net supply - reloads are therefore
detected as events of the opposite sign.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Final

REGISTRY_VERSION: Final[str] = "lng-terminals-v1-2026-10-01"
REGISTRY_DATE: Final[str] = "2026-10-01"
RESEARCH_DATE: Final[str] = "2026-09-30"

EARTH_RADIUS_M: Final[float] = 6_371_008.8          # mean Earth radius (IUGG)
DEFAULT_BERTH_RADIUS_M: Final[float] = 500.0
MIN_TERMINAL_SEPARATION_M: Final[float] = 500.0     # gap between the geofence edges of two terminals
APPROACH_HALF_LAT_DEG: Final[float] = 0.30
APPROACH_HALF_LON_DEG: Final[float] = 0.45

COUNTRIES: Final[tuple[str, ...]] = ("NL", "DE", "FR", "BE", "GB")   # ISO 3166-1 (GB = United Kingdom)
ONSHORE: Final[str] = "onshore"
FSRU: Final[str] = "fsru"
TERMINAL_KINDS: Final[frozenset[str]] = frozenset({ONSHORE, FSRU})
BERTH_KINDS: Final[frozenset[str]] = frozenset({"jetty", "small_scale_jetty", "fsru_side"})
CONFIDENCES: Final[frozenset[str]] = frozenset({"high", "medium_high", "medium", "low"})

# AIS ship types (ITU-R M.1371-5, Table 53)
TANKER_SHIP_TYPES: Final[frozenset[int]] = frozenset(range(80, 90))
SHIP_TYPE_TANKER_HAZARD_OS: Final[int] = 84        # "Tanker, DG/HS/MP, IMO hazard or pollutant category OS" (ex "D")
SHIP_TYPE_FILTER_TANKER: Final[str] = "tanker_80_89"
SHIP_TYPE_FILTER_STRICT_84: Final[str] = "strict_84"
SHIP_TYPE_FILTERS: Final[frozenset[str]] = frozenset({SHIP_TYPE_FILTER_TANKER, SHIP_TYPE_FILTER_STRICT_84})

# Conversion constants (IGU World LNG Report 2020, Table 8.8)
LNG_TONNES_PER_M3: Final[float] = 0.45
GAS_M3_PER_LNG_M3: Final[float] = 585.0
MMBTU_PER_LNG_M3: Final[float] = 24.02
MWH_PER_MMBTU: Final[float] = 0.29307107
CONVERSION_SOURCE: Final[str] = "IGU World LNG Report 2020, Table 8.8 (1 m3 LNG = 0.45 t = 585 m3 gas = 24.02 MMBtu)"


class RegistryError(ValueError):
    """The registry violates one of its own invariants (raised at import)."""


# ---------------------------------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------------------------------
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres (spherical Earth, mean radius)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def valid_coordinate(lat: float | None, lon: float | None) -> bool:
    """True for a finite WGS84 position (AIS 'not available' is lat 91 / lon 181)."""
    if lat is None or lon is None:
        return False
    return math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned box in degrees (no antimeridian crossing needed in NW Europe)."""

    south: float
    west: float
    north: float
    east: float

    def __post_init__(self) -> None:
        if not (-90.0 <= self.south < self.north <= 90.0 and -180.0 <= self.west < self.east <= 180.0):
            raise RegistryError(f"Ungültige Box {self}.")

    def contains(self, lat: float, lon: float) -> bool:
        return self.south <= lat <= self.north and self.west <= lon <= self.east

    def as_aisstream(self) -> list[list[float]]:
        """aisstream.io corner format ``[[lat, lon], [lat, lon]]``."""
        return [[self.south, self.west], [self.north, self.east]]


# ---------------------------------------------------------------------------------------------------------------------
# Registry records
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Berth:
    """One discharge position; the geofence is the disc of ``radius_m`` around (lat, lon)."""

    berth_id: str
    name: str
    lat: float
    lon: float
    kind: str
    confidence: str
    source: str
    radius_m: float = DEFAULT_BERTH_RADIUS_M

    def distance_m(self, lat: float, lon: float) -> float:
        return haversine_m(self.lat, self.lon, lat, lon)

    def contains(self, lat: float, lon: float) -> bool:
        return self.distance_m(lat, lon) <= self.radius_m


@dataclass(frozen=True, slots=True)
class LngTerminal:
    """An LNG import terminal with its berths (``active_from`` None = operating before 2020)."""

    terminal_id: str
    name: str
    operator: str
    country: str
    kind: str
    berths: tuple[Berth, ...]
    capacity_bcm_y: float | None
    reload_capable: bool | None
    qmax_capable: bool | None
    active_from: str | None
    status: str
    notes: str
    sources: tuple[str, ...]

    @property
    def centroid(self) -> tuple[float, float]:
        lat = sum(b.lat for b in self.berths) / len(self.berths)
        lon = sum(b.lon for b in self.berths) / len(self.berths)
        return lat, lon

    def approach_box(self) -> BoundingBox:
        lat, lon = self.centroid
        return BoundingBox(round(lat - APPROACH_HALF_LAT_DEG, 4), round(lon - APPROACH_HALF_LON_DEG, 4),
                           round(lat + APPROACH_HALF_LAT_DEG, 4), round(lon + APPROACH_HALF_LON_DEG, 4))

    def locate(self, lat: float, lon: float) -> Berth | None:
        """Nearest berth whose geofence contains the position, else None."""
        hits = [(b.distance_m(lat, lon), b) for b in self.berths]
        inside = [(d, b) for d, b in hits if d <= b.radius_m]
        return min(inside, key=lambda item: item[0])[1] if inside else None


@dataclass(frozen=True, slots=True)
class StationaryUnit:
    """A floating storage & regasification unit (FSRU) or regas barge - never an LNG delivery."""

    name: str
    imo: int
    mmsis: tuple[int, ...]
    terminal_id: str
    former_names: tuple[str, ...]
    source: str


@dataclass(frozen=True, slots=True)
class VesselClass:
    """Registered prior of an LNG carrier class, keyed by length overall [loa_min_m, loa_max_m)."""

    name: str
    loa_min_m: float
    loa_max_m: float
    nominal_capacity_m3: float
    draught_range_m: float
    note: str


@dataclass(frozen=True, slots=True)
class BerthHit:
    """Result of :func:`locate`: the terminal and berth whose geofence contains a position."""

    terminal: LngTerminal
    berth: Berth
    distance_m: float


# ---------------------------------------------------------------------------------------------------------------------
# Data (researched 2026-09-30; see module docstring)
# ---------------------------------------------------------------------------------------------------------------------
_OSM = "OpenStreetMap"
_AIS = "live AIS position of the moored FSRU (MyShipTracking, 2026-09-29/30)"

TERMINALS: Final[tuple[LngTerminal, ...]] = (
    LngTerminal(
        "NL_GATE", "Gate terminal", "Gate terminal (Gasunie / Vopak)", "NL", ONSHORE,
        (Berth("NL_GATE_J1", "Jetty 1 (Nijlhaven)", 51.9722, 4.0757, "jetty", "high",
               f"{_OSM} way 820394747; Gate marine service manual 2019 (heading 337°)"),
         Berth("NL_GATE_J2", "Jetty 2 (Nijlhaven)", 51.9685, 4.0783, "jetty", "high",
               f"{_OSM} way 820394748; Gate marine service manual 2019 (51°58.1'N 004°04.7'E)"),
         Berth("NL_GATE_J3", "Jetty 3 small-scale (Yukonhaven)", 51.9717, 4.0515, "small_scale_jetty", "low",
               f"estimate from the {_OSM} Yukonhaven basin outline + manual heading 172° - confirm by live track")),
        12.0, True, True, None, "operating",
        "3 jetties: J1/J2 65k-267k m3 (LOA ≤ 350 m), J3 small-scale ≤ 20k (40k) m3; reload + transshipment; "
        "4th jetty under construction 2026-28",
        ("https://www.gateterminal.com/en/commercial/facilities-main-characteristics/",
         "https://www.portofrotterdam.com/en/logistics/cargo/lng/lng-terminal")),
    LngTerminal(
        "NL_EET", "EemsEnergyTerminal", "Gasunie 50 % / Vopak 50 %", "NL", FSRU,
        (Berth("NL_EET_EEMSHAVEN_LNG", "FSRU Eemshaven LNG (ex Exmar S188), Wilhelminahaven north quay",
               53.44461, 6.84885, "fsru_side", "high", f"{_AIS}; {_OSM} way 1092448306"),
         Berth("NL_EET_ENERGOS_IGLOO", "FSRU Energos Igloo (ex Golar Igloo), Wilhelminahaven north quay",
               53.44389, 6.85433, "fsru_side", "high", f"{_AIS}; {_OSM} way 1092448306")),
        8.0, None, None, "2022-09-16", "operating",
        "two floating units on one quay (372 m apart), first gas 2022-09-16",
        ("https://www.gasunie.nl/en/projects/eemsenergyterminal",)),
    LngTerminal(
        "DE_WHV1", "Wilhelmshaven 1", "Deutsche Energy Terminal (DET)", "DE", FSRU,
        (Berth("DE_WHV1_ESPERANZA", "FSRU Höegh Esperanza, Voslapper Groden", 53.64167, 8.11146, "fsru_side",
               "high", f"{_AIS}; Global Energy Monitor (7 m apart)"),),
        4.8, None, None, "2022-12-21", "operating", "trial operation 2022-12-21, commercial 2023-01-15",
        ("https://energy-terminal.de/en/terminals/wilhelmshaven-1", "https://www.gem.wiki/Wilhelmshaven_FSRU")),
    LngTerminal(
        "DE_WHV2", "Wilhelmshaven 2", "Deutsche Energy Terminal (DET)", "DE", FSRU,
        (Berth("DE_WHV2_EXCELSIOR", "FSRU Excelsior, island jetty", 53.62995, 8.12838, "fsru_side", "high",
               f"{_AIS}; {_OSM} way 1421456277 (jetty, 76 m)"),),
        4.3, None, None, "2025-05-26", "operating", "in operation 2025-05-26, commercial 2025-08-29; 1.7 km S of WHV1",
        ("https://energy-terminal.de/en/terminals/wilhelmshaven-2",)),
    LngTerminal(
        "DE_BRB", "Brunsbüttel", "Deutsche Energy Terminal (DET)", "DE", FSRU,
        (Berth("DE_BRB_GANNET", "FSRU Höegh Gannet, Elbehafen west end", 53.88726, 9.16984, "fsru_side", "high",
               f"{_AIS}; Global Energy Monitor (77 m); {_OSM} way 70025530"),),
        3.6, None, None, "2023-02-14", "operating",
        "first cargo 2023-02-14; FSRU at yard until 2025-11-24 (no berth unit ~2 months); new Jetty West under "
        "construction next to the berth",
        ("https://energy-terminal.de/en/news/fsru-hoegh-gannet-mit-technischen-verbesserungen-zuruck-aus-werft",)),
    LngTerminal(
        "DE_STADE", "Stade", "Deutsche Energy Terminal (DET)", "DE", FSRU,
        (Berth("DE_STADE_FORCE", "FSRU Energos Force, AVG jetty", 53.63725, 9.51749, "fsru_side", "high",
               f"{_AIS}; {_OSM} way 1340162992 (61 m)"),),
        3.2, None, None, "2026-09-15", "commissioning",
        "FSRU on berth since 2026-09-15/17, commissioning planned 2026-11 (up to 3.2 bcm/y by 2027)",
        ("https://www.lngindustry.com/floating-lng/17092026/energos-force-arrives-in-stade/",)),
    LngTerminal(
        "FR_DKK", "Dunkerque LNG", "Dunkerque LNG (Fluxys ~30 %, financial investors)", "FR", ONSHORE,
        (Berth("FR_DKK_JETTY", "Unloading platform, terminal dock off the Avant-Port Ouest", 51.0388, 2.1868,
               "jetty", "medium", f"{_OSM} relation 7843442 only - confirm by live track"),),
        13.0, True, True, None, "operating", "1 berth 5k-267k m3, LOA ≤ 345 m",
        ("https://www.fluxys.com/en/about-us/dunkerque-lng/infrastructure",)),
    LngTerminal(
        "FR_MTX", "Montoir-de-Bretagne", "Elengy (Engie)", "FR", ONSHORE,
        (Berth("FR_MTX_NE", "North-east jetty (Loire)", 47.3009, -2.1375, "jetty", "medium_high",
               f"{_OSM} way 337973491"),
         Berth("FR_MTX_SW", "South-west jetty (Loire)", 47.2992, -2.1436, "jetty", "medium_high",
               f"{_OSM} way 337973493")),
        10.0, True, True, None, "operating", "2 jetties 65k-267k m3; reload + transshipment (Yamal until 2025-03)",
        ("https://www.elengy.com/en/our-locations/terminal-montoir-bretagne",)),
    LngTerminal(
        "BE_ZEE", "Zeebrugge LNG", "Fluxys LNG", "BE", ONSHORE,
        (Berth("BE_ZEE_EAST", "East jetty (Q-Max)", 51.3527, 3.2162, "jetty", "medium_high",
               f"{_OSM} way 87189332; Fluxys LNG terminalling programme 2022"),
         Berth("BE_ZEE_WEST", "West jetty (second jetty, 2016)", 51.3520, 3.2116, "jetty", "medium_high",
               f"{_OSM} way 449130649; Fluxys LNG terminalling programme 2022")),
        9.0, True, True, None, "operating",
        "Yamal transshipment (up to 8 mtpa) stopped 2025-03 by EU Reg. 2024/1745 Art. 3r; regas expansion 2024-26",
        ("https://www.fluxys.com/en/press-releases/fluxys-belgium/2021/"
         "210215_press_investment_decision_regasification_capacity",)),
    LngTerminal(
        "GB_GRAIN", "Grain LNG", "Grain LNG (Centrica 50 % / ECP 50 %)", "GB", ONSHORE,
        (Berth("GB_GRAIN_J8", "Jetty 8 (Medway)", 51.4324, 0.7033, "jetty", "medium_high",
               f"{_OSM} relation 18454716; jetty numbering per Wikipedia"),
         Berth("GB_GRAIN_J10", "Jetty 10 (Medway)", 51.4326, 0.7097, "jetty", "medium_high",
               f"{_OSM} way 150780511")),
        20.0, True, True, None, "operating", "J8 125k-266k m3, J10 70k-217k m3; reloading since 2015",
        ("https://en.wikipedia.org/wiki/Grain_LNG_Terminal",)),
    LngTerminal(
        "GB_DRAGON", "Dragon LNG", "Dragon LNG (Shell 50 % / VTTI 50 %)", "GB", ONSHORE,
        (Berth("GB_DRAGON_JETTY", "Berth 1 (Milford Haven, Waterston)", 51.6999, -4.9948, "jetty", "medium_high",
               f"{_OSM} jetty head (279°); Milford Haven port entry guidelines 2021/22 (098°/278°)"),),
        7.6, None, False, None, "operating", "1 berth, LOA ≤ 300 m (320 m on approval) - no Q-Max; 5.6 mtpa",
        ("https://www.gem.wiki/Dragon_LNG_Terminal",)),
    LngTerminal(
        "GB_SOUTHHOOK", "South Hook LNG", "QatarEnergy 67.5 % / ExxonMobil 24.15 % / TotalEnergies 8.35 %", "GB",
        ONSHORE,
        (Berth("GB_SOUTHHOOK_B1", "Berth 1, east end of the jetty head", 51.6981, -5.0772, "jetty", "medium_high",
               f"{_OSM} relation 6782113; Milford Haven port entry guidelines (096°/276°)", 600.0),
         Berth("GB_SOUTHHOOK_B2", "Berth 2, west end of the jetty head", 51.6985, -5.0845, "jetty", "medium_high",
               f"{_OSM} relation 6782113; Milford Haven port entry guidelines (096°/276°)", 600.0)),
        21.0, None, True, None, "operating",
        "berths 1-2 in use (berth 3 out of service); 15.6 mtpa; 5.7 km W of Dragon",
        ("https://www.gem.wiki/South_Hook_LNG_Terminal",)),
)

EXCLUDED_TERMINALS: Final[Mapping[str, str]] = MappingProxyType({
    "FR_LE_HAVRE": "FSRU Cape Ann left the Quai de Bougainville 2026-01-21/22 (last cargo 2024-06) - inactive",
    "DE_MUKRAN": "Deutsche Ostsee (Mukran) - Baltic Sea, outside the NW-Europe approach scope",
    "FR_FOS": "Fos Tonkin / Fos Cavaou - Mediterranean",
})

STATIONARY_UNITS: Final[tuple[StationaryUnit, ...]] = (
    StationaryUnit("HOEGH ESPERANZA", 9780354, (257344000, 538007664), "DE_WHV1", (), _AIS),
    StationaryUnit("EXCELSIOR", 9239616, (205423000,), "DE_WHV2", (), _AIS),
    StationaryUnit("HOEGH GANNET", 9822451, (563071100, 538007663), "DE_BRB", (), _AIS),
    StationaryUnit("ENERGOS FORCE", 9861811, (229248000,), "DE_STADE", (), _AIS),
    StationaryUnit("ENERGOS IGLOO", 9633991, (538004977,), "NL_EET", ("GOLAR IGLOO",), _AIS),
    StationaryUnit("EEMSHAVEN LNG", 9757694, (205157000,), "NL_EET", ("EXMAR S188", "S188"), _AIS),
)

VESSEL_CLASSES: Final[tuple[VesselClass, ...]] = (
    VesselClass("small_scale", 100.0, 160.0, 10_000.0, 2.0, "bunker / small-scale carriers 5k-20k m3"),
    VesselClass("mid_scale", 160.0, 250.0, 30_000.0, 2.0, "mid-scale 20k-90k m3 (laden 6.5-7.5 m for < 40k m3)"),
    VesselClass("conventional", 250.0, 288.0, 145_000.0, 1.9,
                "125k-155k m3, LOA 277-290 m, laden 11.2-11.7 / ballast 9.0-10.1 m"),
    VesselClass("modern", 288.0, 305.0, 174_000.0, 2.2,
                "170k-180k m3, LOA 290-299 m (incl. Yamalmax Arc7), design 11.5 m"),
    VesselClass("q_flex", 305.0, 330.0, 216_000.0, 2.6, "210k-217k m3, LOA 315 m, laden 12.0-12.5 / ballast 9.6 m"),
    VesselClass("q_max", 330.0, 350.0, 266_000.0, 2.5, "263k-266k m3, LOA 345 m, laden 12.0-12.2 / ballast 9.6 m"),
)
MIN_CLASSIFIED_LOA_M: Final[float] = VESSEL_CLASSES[0].loa_min_m
MAX_CLASSIFIED_LOA_M: Final[float] = VESSEL_CLASSES[-1].loa_max_m

TERMINALS_BY_ID: Final[Mapping[str, LngTerminal]] = MappingProxyType({t.terminal_id: t for t in TERMINALS})
_UNIT_BY_IMO: Final[Mapping[int, StationaryUnit]] = MappingProxyType({u.imo: u for u in STATIONARY_UNITS})
_UNIT_BY_MMSI: Final[Mapping[int, StationaryUnit]] = MappingProxyType(
    {m: u for u in STATIONARY_UNITS for m in u.mmsis})


def normalise_ship_name(name: str | None) -> str:
    """AIS 6-bit names: upper case ASCII (diacritics stripped: "Höegh" → "HOEGH"), '@' padding, hyphens and repeated
    blanks removed."""
    if not name:
        return ""
    text = name.replace("ß", "ss").replace("@", " ").replace("-", " ")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").upper()
    return " ".join(text.split())


_UNIT_BY_NAME: Final[Mapping[str, StationaryUnit]] = MappingProxyType(
    {normalise_ship_name(n): u for u in STATIONARY_UNITS for n in (u.name, *u.former_names)})


# ---------------------------------------------------------------------------------------------------------------------
# Validation (import time)
# ---------------------------------------------------------------------------------------------------------------------
def _validate_registry() -> None:
    ids = [t.terminal_id for t in TERMINALS]
    if len(set(ids)) != len(ids):
        raise RegistryError("Doppelte terminal_id.")
    berth_ids = [b.berth_id for t in TERMINALS for b in t.berths]
    if len(set(berth_ids)) != len(berth_ids):
        raise RegistryError("Doppelte berth_id.")
    for terminal in TERMINALS:
        if terminal.country not in COUNTRIES or terminal.kind not in TERMINAL_KINDS or not terminal.berths:
            raise RegistryError(f"{terminal.terminal_id}: Land/Art/Liegeplätze ungültig.")
        if not terminal.terminal_id.startswith(terminal.country + "_"):
            raise RegistryError(f"{terminal.terminal_id}: ID muss mit dem Land beginnen.")
        for berth in terminal.berths:
            if berth.kind not in BERTH_KINDS or berth.confidence not in CONFIDENCES:
                raise RegistryError(f"{berth.berth_id}: Art/Konfidenz ungültig.")
            if not valid_coordinate(berth.lat, berth.lon) or not 100.0 <= berth.radius_m <= 1_000.0:
                raise RegistryError(f"{berth.berth_id}: Koordinate/Radius ungültig.")
            if not terminal.approach_box().contains(berth.lat, berth.lon):
                raise RegistryError(f"{berth.berth_id}: liegt nicht in der Anfahrtsbox.")
            if not berth.berth_id.startswith(terminal.terminal_id + "_"):
                raise RegistryError(f"{berth.berth_id}: ID muss mit der Terminal-ID beginnen.")
    for i, first in enumerate(TERMINALS):
        for second in TERMINALS[i + 1:]:
            for a in first.berths:
                for b in second.berths:
                    gap = haversine_m(a.lat, a.lon, b.lat, b.lon) - a.radius_m - b.radius_m
                    if gap < MIN_TERMINAL_SEPARATION_M:
                        raise RegistryError(
                            f"Geofences {a.berth_id} / {b.berth_id} liegen nur {gap:.0f} m auseinander.")
    for unit in STATIONARY_UNITS:
        if unit.terminal_id not in TERMINALS_BY_ID or not 1_000_000 <= unit.imo <= 9_999_999:
            raise RegistryError(f"{unit.name}: Terminal/IMO ungültig.")
        if any(not 100_000_000 <= m <= 999_999_999 for m in unit.mmsis):
            raise RegistryError(f"{unit.name}: MMSI ungültig.")
    previous_max = VESSEL_CLASSES[0].loa_min_m
    for cls in VESSEL_CLASSES:
        if cls.loa_min_m != previous_max or cls.loa_max_m <= cls.loa_min_m:
            raise RegistryError(f"Klasse {cls.name}: Längenbereiche müssen lückenlos steigen.")
        if cls.nominal_capacity_m3 <= 0 or cls.draught_range_m <= 0:
            raise RegistryError(f"Klasse {cls.name}: Kapazität und Tiefgangsspanne > 0 verlangt.")
        previous_max = cls.loa_max_m


# ---------------------------------------------------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------------------------------------------------
def get_terminal(terminal_id: str) -> LngTerminal:
    """Terminal by id.

    Raises:
        KeyError: unknown terminal id.
    """
    try:
        return TERMINALS_BY_ID[terminal_id]
    except KeyError:
        raise KeyError(f"Unbekanntes LNG-Terminal {terminal_id!r}.") from None


def locate(lat: float | None, lon: float | None, terminals: Iterable[LngTerminal] = TERMINALS) -> BerthHit | None:
    """Terminal and berth whose geofence contains the position (nearest berth), else None."""
    if not valid_coordinate(lat, lon):
        return None
    assert lat is not None and lon is not None
    best: BerthHit | None = None
    for terminal in terminals:
        if not terminal.approach_box().contains(lat, lon):
            continue
        for berth in terminal.berths:
            distance = berth.distance_m(lat, lon)
            if distance <= berth.radius_m and (best is None or distance < best.distance_m):
                best = BerthHit(terminal, berth, distance)
    return best


def distance_to_nearest_berth_m(lat: float | None, lon: float | None) -> float:
    """Distance to the nearest registered berth point (inf for an invalid position)."""
    if not valid_coordinate(lat, lon):
        return math.inf
    assert lat is not None and lon is not None
    return min(b.distance_m(lat, lon) for t in TERMINALS for b in t.berths)


def approach_boxes() -> tuple[BoundingBox, ...]:
    """One box per terminal (the live subscription of ``src.data.ais_ship_tracker``)."""
    return tuple(t.approach_box() for t in TERMINALS)


def in_any_approach_box(lat: float | None, lon: float | None) -> bool:
    if not valid_coordinate(lat, lon):
        return False
    assert lat is not None and lon is not None
    return any(box.contains(lat, lon) for box in approach_boxes())


def stationary_unit(*, imo: int | None = None, mmsi: int | None = None,
                    name: str | None = None) -> StationaryUnit | None:
    """The registered FSRU / regas barge matching IMO, MMSI or (normalised) name, else None."""
    if imo is not None and imo in _UNIT_BY_IMO:
        return _UNIT_BY_IMO[imo]
    if mmsi is not None and mmsi in _UNIT_BY_MMSI:
        return _UNIT_BY_MMSI[mmsi]
    key = normalise_ship_name(name)
    return _UNIT_BY_NAME.get(key) if key else None


def is_lng_candidate_ship_type(ship_type: int | None, mode: str = SHIP_TYPE_FILTER_TANKER) -> bool:
    """AIS ship-type filter: tanker family 80-89 (registered) or the strict type-84 sensitivity."""
    if mode not in SHIP_TYPE_FILTERS:
        raise ValueError(f"Unbekannter Schiffstyp-Filter {mode!r}.")
    if ship_type is None:
        return False
    if mode == SHIP_TYPE_FILTER_STRICT_84:
        return ship_type == SHIP_TYPE_TANKER_HAZARD_OS
    return ship_type in TANKER_SHIP_TYPES


def vessel_class_for(loa_m: float | None) -> VesselClass | None:
    """Carrier class by length overall; None if unknown or outside [100 m, 350 m)."""
    if loa_m is None or not math.isfinite(loa_m):
        return None
    for cls in VESSEL_CLASSES:
        if cls.loa_min_m <= loa_m < cls.loa_max_m:
            return cls
    return None


def lng_m3_to_gas_mcm(volume_lng_m3: float) -> float:
    """m³ LNG → million m³ natural gas."""
    return volume_lng_m3 * GAS_M3_PER_LNG_M3 / 1e6


def lng_m3_to_gwh(volume_lng_m3: float) -> float:
    """m³ LNG → GWh (GCV)."""
    return volume_lng_m3 * MMBTU_PER_LNG_M3 * MWH_PER_MMBTU / 1e3


# ---------------------------------------------------------------------------------------------------------------------
# Freeze
# ---------------------------------------------------------------------------------------------------------------------
def registry_payload() -> dict[str, Any]:
    """Canonical content of the registry (everything that defines geofences, exclusions, classes and units)."""
    return {
        "version": REGISTRY_VERSION, "research_date": RESEARCH_DATE, "earth_radius_m": EARTH_RADIUS_M,
        "min_terminal_separation_m": MIN_TERMINAL_SEPARATION_M,
        "approach_half_deg": [APPROACH_HALF_LAT_DEG, APPROACH_HALF_LON_DEG],
        "terminals": [asdict(t) for t in TERMINALS],
        "excluded_terminals": dict(sorted(EXCLUDED_TERMINALS.items())),
        "stationary_units": [asdict(u) for u in STATIONARY_UNITS],
        "vessel_classes": [asdict(c) for c in VESSEL_CLASSES],
        "tanker_ship_types": sorted(TANKER_SHIP_TYPES), "ship_type_hazard_os": SHIP_TYPE_TANKER_HAZARD_OS,
        "conversion": {"lng_tonnes_per_m3": LNG_TONNES_PER_M3, "gas_m3_per_lng_m3": GAS_M3_PER_LNG_M3,
                       "mmbtu_per_lng_m3": MMBTU_PER_LNG_M3, "mwh_per_mmbtu": MWH_PER_MMBTU,
                       "source": CONVERSION_SOURCE},
    }


def registry_sha256() -> str:
    """SHA-256 of the canonical JSON of :func:`registry_payload` (pinned in the tests)."""
    payload = json.dumps(registry_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def terminal_table() -> list[dict[str, Any]]:
    """One row per berth (for reports and the dashboard)."""
    rows: list[dict[str, Any]] = []
    for terminal in TERMINALS:
        for berth in terminal.berths:
            rows.append({"terminal_id": terminal.terminal_id, "terminal": terminal.name,
                         "country": terminal.country, "kind": terminal.kind, "status": terminal.status,
                         "berth_id": berth.berth_id, "lat": berth.lat, "lon": berth.lon,
                         "radius_m": berth.radius_m, "confidence": berth.confidence,
                         "capacity_bcm_y": terminal.capacity_bcm_y, "active_from": terminal.active_from})
    return rows


_validate_registry()
