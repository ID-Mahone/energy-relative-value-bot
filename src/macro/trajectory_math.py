"""Module 6 - great-circle geometry, hub / route / port registry and ETA arithmetic (global LNG macro layer).

Branch ``feature/macro-pivot-engine`` (DOCUMENTATION.md §4v). Pure functions and static reference data - no I/O, no
price, no return. Everything a detector decision depends on (hub and waypoint coordinates, routes, the port reference
points of the offshore test, the Earth radius) is part of :func:`hub_registry_payload`, whose SHA-256 is pinned in the
detector specification (:mod:`src.macro.pivot_detector`) and in ``tests/test_macro_pivot.py``; a change is a new
registry version, never an edit.

Geometry
--------
Spherical Earth with the mean radius of the LNG terminal registry (IUGG 6 371 008.8 m = 3 440.07 nm). The error against
WGS84 (≤ 0.5 %) is far below the tolerances used downstream (35° course tolerance, 200 nm offshore radius, 6 h ETA
growth). Each function exists twice: a scalar version on :mod:`math` (validated, raises :class:`TrajectoryMathError`)
and a vectorised NumPy version (``*_array``, broadcasting, at least 1-d) for whole tracks.

* :func:`haversine_nm` - great-circle distance; :func:`initial_bearing_deg` - forward azimuth in [0, 360);
  :func:`destination_point` - direct problem (dead reckoning along a great circle, used by the simulator / tests);
* :func:`angular_difference_deg` - smallest angle between two courses in [0, 180]; :func:`circular_mean_deg` - mean
  course and resultant length (a COG average must be circular: the mean of 350° and 10° is 0°, not 180°);
* :func:`calculate_eta_mismatch` - projected arrival at the given speed (great-circle legs via the route waypoints)
  minus the declared AIS ETA, in hours (positive = later than declared).

Hubs, routes and the offshore reference
---------------------------------------
``HUBS``: three market hubs - ``US_GULF`` (Sabine Pass, Henry Hub export side), ``NW_EUROPE`` (Gate terminal Rotterdam =
centroid of the frozen terminal registry, TTF), ``EAST_ASIA`` (Tokyo Bay, JKM) - and two route waypoints,
``CAPE_OF_GOOD_HOPE`` (rounding point ≈ 70 km S of the cape) and ``PANAMA_CANAL`` (Atlantic entrance). A carrier bound
for Asia from the Atlantic basin steers for one of the two waypoints - a direct great circle to Tokyo would cross land -
so an Asia-bound course is compared with the bearing to the *next point of its route* (``ROUTES``). Suez is deliberately
not an Asia route: LNG carriers have largely avoided the Red Sea since 2024, and from the mid-Atlantic the bearings to
Gibraltar and to the English Channel differ by only ≈ 20° (not separable by course).

``PORT_REFERENCES``: the 12 NW-European terminals of the registry, the hubs and waypoints, and Atlantic-basin LNG export
/ import ports (approximate positions, ± 0.2° - irrelevant against a 200 nm radius). **This is a port-proximity proxy,
not a coastline**: a vessel 150 nm off an uncatalogued coast counts as offshore (DOCUMENTATION.md §5).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from src.data.lng_terminal_registry import EARTH_RADIUS_M, TERMINALS, TERMINALS_BY_ID, registry_sha256, valid_coordinate

FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.intp]

HUB_REGISTRY_VERSION: Final[str] = "macro-hubs-v1-2026-10-03"
METRES_PER_NM: Final[float] = 1_852.0
EARTH_RADIUS_NM: Final[float] = EARTH_RADIUS_M / METRES_PER_NM
MIN_ETA_SOG_KN: Final[float] = 0.5          # below this speed a projected arrival is infinite (vessel not under way)
SECONDS_PER_HOUR: Final[float] = 3_600.0

KIND_MARKET: Final[str] = "market_hub"
KIND_WAYPOINT: Final[str] = "waypoint"
HUB_KINDS: Final[frozenset[str]] = frozenset({KIND_MARKET, KIND_WAYPOINT})

HUB_US_GULF: Final[str] = "US_GULF"
HUB_NW_EUROPE: Final[str] = "NW_EUROPE"
HUB_EAST_ASIA: Final[str] = "EAST_ASIA"
HUB_CAPE: Final[str] = "CAPE_OF_GOOD_HOPE"
HUB_PANAMA: Final[str] = "PANAMA_CANAL"

ROUTE_ASIA_VIA_CAPE: Final[str] = "EAST_ASIA_VIA_CAPE"
ROUTE_ASIA_VIA_PANAMA: Final[str] = "EAST_ASIA_VIA_PANAMA"
ROUTE_NWE_DIRECT: Final[str] = "NW_EUROPE_DIRECT"


class TrajectoryMathError(ValueError):
    """Invalid geometric input: non-finite number, position outside WGS84, negative speed or distance, naive time."""


# ---------------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------------
def _number(value: float, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrajectoryMathError(f"{what}: {value!r} ist keine Zahl.")
    number = float(value)
    if not math.isfinite(number):
        raise TrajectoryMathError(f"{what}: {number} nicht endlich.")
    return number


def _position(lat: float, lon: float, what: str) -> tuple[float, float]:
    la, lo = _number(lat, f"{what} lat"), _number(lon, f"{what} lon")
    if not valid_coordinate(la, lo):
        raise TrajectoryMathError(f"{what}: ({la}, {lo}) außerhalb WGS84.")
    return la, lo


def _aware(value: datetime, what: str) -> datetime:
    if not isinstance(value, datetime):
        raise TrajectoryMathError(f"{what}: {value!r} ist kein datetime.")
    if value.tzinfo is None or value.utcoffset() is None:
        raise TrajectoryMathError(f"{what}: {value!r} ohne Zeitzone - UTC-Zeitstempel erwartet.")
    return value


def _wrap_360(degrees: float) -> float:
    """Angle in [0, 360) (``x % 360`` alone can round a tiny negative value up to exactly 360.0)."""
    wrapped = degrees % 360.0
    return 0.0 if wrapped >= 360.0 else wrapped


def _array(value: npt.ArrayLike, what: str) -> FloatArray:
    array: FloatArray = np.atleast_1d(np.asarray(value, dtype=np.float64))
    if not bool(np.all(np.isfinite(array))):
        raise TrajectoryMathError(f"{what}: nicht endliche Werte.")
    return array


def _positions(lat: npt.ArrayLike, lon: npt.ArrayLike, what: str) -> tuple[FloatArray, FloatArray]:
    la, lo = _array(lat, f"{what} lat"), _array(lon, f"{what} lon")
    if bool(np.any(np.abs(la) > 90.0)) or bool(np.any(np.abs(lo) > 180.0)):
        raise TrajectoryMathError(f"{what}: Position außerhalb WGS84.")
    return la, lo


# ---------------------------------------------------------------------------------------------------------------------
# Scalar geometry (math)
# ---------------------------------------------------------------------------------------------------------------------
def haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in nautical miles (spherical Earth, mean radius).

    Raises:
        TrajectoryMathError: a coordinate is not finite or outside WGS84.
    """
    la1, lo1 = _position(lat1, lon1, "Punkt 1")
    la2, lo2 = _position(lat2, lon2, "Punkt 2")
    p1, p2 = math.radians(la1), math.radians(la2)
    a = (math.sin((p2 - p1) / 2.0) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2.0) ** 2)
    return 2.0 * EARTH_RADIUS_NM * math.asin(min(1.0, math.sqrt(a)))


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing (forward azimuth) from point 1 to point 2: degrees clockwise from true north in
    [0, 360). Coincident points have no bearing; 0.0 is returned.

    Raises:
        TrajectoryMathError: a coordinate is not finite or outside WGS84.
    """
    la1, lo1 = _position(lat1, lon1, "Punkt 1")
    la2, lo2 = _position(lat2, lon2, "Punkt 2")
    p1, p2 = math.radians(la1), math.radians(la2)
    dl = math.radians(lo2 - lo1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return _wrap_360(math.degrees(math.atan2(y, x)))


def destination_point(lat: float, lon: float, bearing_deg: float, distance_nm: float) -> tuple[float, float]:
    """Position reached from (lat, lon) after ``distance_nm`` along the great circle with initial ``bearing_deg``.

    Raises:
        TrajectoryMathError: invalid position, bearing or a negative distance.
    """
    la, lo = _position(lat, lon, "Start")
    theta = math.radians(_number(bearing_deg, "bearing_deg"))
    distance = _number(distance_nm, "distance_nm")
    if distance < 0.0:
        raise TrajectoryMathError(f"distance_nm {distance} < 0.")
    delta = distance / EARTH_RADIUS_NM
    p1, l1 = math.radians(la), math.radians(lo)
    sin_p2 = math.sin(p1) * math.cos(delta) + math.cos(p1) * math.sin(delta) * math.cos(theta)
    p2 = math.asin(max(-1.0, min(1.0, sin_p2)))
    l2 = l1 + math.atan2(math.sin(theta) * math.sin(delta) * math.cos(p1),
                         math.cos(delta) - math.sin(p1) * math.sin(p2))
    lon2 = (math.degrees(l2) + 540.0) % 360.0 - 180.0
    return math.degrees(p2), lon2


def angular_difference_deg(a: float, b: float) -> float:
    """Smallest absolute angle between two courses, in [0, 180].

    Raises:
        TrajectoryMathError: a course is not finite.
    """
    diff = (_number(a, "Kurs a") - _number(b, "Kurs b") + 180.0) % 360.0 - 180.0
    return abs(diff)


def circular_mean_deg(angles: npt.ArrayLike) -> tuple[float, float]:
    """Circular mean of courses (degrees in [0, 360)) and the mean resultant length R in [0, 1] (1 = all identical,
    ≈ 0 = no common direction - the mean is then meaningless).

    Raises:
        TrajectoryMathError: empty input or non-finite values.
    """
    values = _array(angles, "angles")
    if values.size == 0:
        raise TrajectoryMathError("circular_mean_deg: keine Kurse.")
    radians = np.radians(values)
    s, c = float(np.mean(np.sin(radians))), float(np.mean(np.cos(radians)))
    return _wrap_360(math.degrees(math.atan2(s, c))), min(1.0, math.hypot(s, c))


def route_distance_nm(lat: float, lon: float, points: Sequence[tuple[float, float]]) -> float:
    """Sum of the great-circle legs from (lat, lon) through ``points`` in order (the last point is the destination).

    Raises:
        TrajectoryMathError: no point or an invalid coordinate.
    """
    if not points:
        raise TrajectoryMathError("route_distance_nm: Route ohne Punkte.")
    total, here = 0.0, (lat, lon)
    for point in points:
        total += haversine_nm(here[0], here[1], point[0], point[1])
        here = point
    return total


def calculate_eta_mismatch(current_lat: float, current_lon: float, current_sog: float, destination_lat: float,
                           destination_lon: float, declared_eta: datetime, *, now: datetime,
                           via: Sequence[tuple[float, float]] = ()) -> float:
    """Deviation of the projected arrival from the declared ETA, in hours (positive = later than declared).

    projected arrival = ``now`` + route distance / ``current_sog``, route = great-circle legs from the current position
    through ``via`` (waypoints in order) to the destination. ``now`` is the decision time and must be passed explicitly
    (never the wall clock - replays stay deterministic and causal).

    Returns:
        Hours; ``math.inf`` if the vessel is not under way (``current_sog`` < 0.5 kn) and not at the destination.

    Raises:
        TrajectoryMathError: invalid position / speed (negative, non-finite) or a naive / non-datetime timestamp.
    """
    sog = _number(current_sog, "current_sog")
    if sog < 0.0:
        raise TrajectoryMathError(f"current_sog {sog} < 0.")
    declared = _aware(declared_eta, "declared_eta")
    at = _aware(now, "now")
    distance = route_distance_nm(current_lat, current_lon, [*via, (destination_lat, destination_lon)])
    if distance <= 1e-9:
        remaining_h = 0.0
    elif sog < MIN_ETA_SOG_KN:
        return math.inf
    else:
        remaining_h = distance / sog
    return (at - declared).total_seconds() / SECONDS_PER_HOUR + remaining_h


# ---------------------------------------------------------------------------------------------------------------------
# Vectorised geometry (NumPy, broadcasting)
# ---------------------------------------------------------------------------------------------------------------------
def haversine_nm_array(lat1: npt.ArrayLike, lon1: npt.ArrayLike, lat2: npt.ArrayLike,
                       lon2: npt.ArrayLike) -> FloatArray:
    """Vectorised :func:`haversine_nm` (inputs broadcast; result at least 1-d).

    Raises:
        TrajectoryMathError: non-finite values or a position outside WGS84.
    """
    la1, lo1 = _positions(lat1, lon1, "Punkt 1")
    la2, lo2 = _positions(lat2, lon2, "Punkt 2")
    p1, p2 = np.radians(la1), np.radians(la2)
    a = np.sin((p2 - p1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo2 - lo1) / 2.0) ** 2
    out: FloatArray = 2.0 * EARTH_RADIUS_NM * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return out


def initial_bearing_deg_array(lat1: npt.ArrayLike, lon1: npt.ArrayLike, lat2: npt.ArrayLike,
                              lon2: npt.ArrayLike) -> FloatArray:
    """Vectorised :func:`initial_bearing_deg` in [0, 360).

    Raises:
        TrajectoryMathError: non-finite values or a position outside WGS84.
    """
    la1, lo1 = _positions(lat1, lon1, "Punkt 1")
    la2, lo2 = _positions(lat2, lon2, "Punkt 2")
    p1, p2 = np.radians(la1), np.radians(la2)
    dl = np.radians(lo2 - lo1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    wrapped = np.degrees(np.arctan2(y, x)) % 360.0
    out: FloatArray = np.where(wrapped >= 360.0, 0.0, wrapped)
    return out


def angular_difference_deg_array(a: npt.ArrayLike, b: npt.ArrayLike) -> FloatArray:
    """Vectorised :func:`angular_difference_deg` in [0, 180].

    Raises:
        TrajectoryMathError: non-finite values.
    """
    out: FloatArray = np.abs((_array(a, "Kurs a") - _array(b, "Kurs b") + 180.0) % 360.0 - 180.0)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Hub / route / port registry
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Hub:
    """A market hub (delivery region of a gas price) or a route waypoint."""

    hub_id: str
    name: str
    lat: float
    lon: float
    kind: str
    market: str | None
    source: str

    @property
    def position(self) -> tuple[float, float]:
        return self.lat, self.lon


@dataclass(frozen=True, slots=True)
class Route:
    """A voyage from the Atlantic basin to a market hub through ordered waypoints."""

    route_id: str
    destination: str
    via: tuple[str, ...]

    def points(self) -> tuple[tuple[float, float], ...]:
        """Waypoint positions in order, then the destination."""
        return tuple(HUBS_BY_ID[h].position for h in (*self.via, self.destination))

    @property
    def next_point(self) -> tuple[float, float]:
        """The point a vessel on this route steers for from the Atlantic basin (first waypoint, else destination)."""
        return self.points()[0]

    def waypoints(self) -> tuple[tuple[float, float], ...]:
        """Waypoint positions only (``via`` of :func:`calculate_eta_mismatch`)."""
        return self.points()[:-1]


@dataclass(frozen=True, slots=True)
class PortReference:
    """A port / coast reference point of the offshore test (approximate, see module docstring)."""

    port_id: str
    name: str
    lat: float
    lon: float


_GATE_LAT, _GATE_LON = TERMINALS_BY_ID["NL_GATE"].centroid

HUBS: Final[tuple[Hub, ...]] = (
    Hub(HUB_US_GULF, "Sabine Pass LNG (Cameron Parish, Louisiana)", 29.743, -93.870, KIND_MARKET, "HENRY_HUB",
        "Sabine Pass liquefaction terminal on the Sabine Pass channel (approx. ± 0.05°)"),
    Hub(HUB_NW_EUROPE, "Gate terminal, Rotterdam Maasvlakte", round(_GATE_LAT, 4), round(_GATE_LON, 4), KIND_MARKET,
        "TTF", "centroid of the NL_GATE berths, registry lng-terminals-v1-2026-10-01"),
    Hub(HUB_EAST_ASIA, "Tokyo Bay (Uraga Channel)", 35.25, 139.75, KIND_MARKET, "JKM",
        "Uraga Channel at the entrance of Tokyo Bay (approx.)"),
    Hub(HUB_CAPE, "Cape of Good Hope rounding point", -35.0, 18.5, KIND_WAYPOINT, None,
        "≈ 70 km south of Cape Point (34.36°S 18.47°E), open water"),
    Hub(HUB_PANAMA, "Panama Canal Atlantic entrance (Limón Bay)", 9.38, -79.92, KIND_WAYPOINT, None,
        "Cristóbal breakwater, Limón Bay (approx.)"),
)
HUBS_BY_ID: Final[Mapping[str, Hub]] = MappingProxyType({h.hub_id: h for h in HUBS})

ROUTES: Final[tuple[Route, ...]] = (
    Route(ROUTE_ASIA_VIA_CAPE, HUB_EAST_ASIA, (HUB_CAPE,)),
    Route(ROUTE_ASIA_VIA_PANAMA, HUB_EAST_ASIA, (HUB_PANAMA,)),
    Route(ROUTE_NWE_DIRECT, HUB_NW_EUROPE, ()),
)
ROUTES_BY_ID: Final[Mapping[str, Route]] = MappingProxyType({r.route_id: r for r in ROUTES})

_ATLANTIC_LNG_PORTS: Final[tuple[PortReference, ...]] = (
    PortReference("US_CAMERON", "Cameron LNG (Hackberry, LA)", 29.80, -93.33),
    PortReference("US_CALCASIEU_PASS", "Calcasieu Pass LNG (Cameron, LA)", 29.77, -93.34),
    PortReference("US_FREEPORT", "Freeport LNG (Quintana, TX)", 28.94, -95.31),
    PortReference("US_CORPUS_CHRISTI", "Corpus Christi LNG (Portland, TX)", 27.89, -97.25),
    PortReference("US_PLAQUEMINES", "Plaquemines LNG (LA)", 29.60, -89.88),
    PortReference("US_ELBA", "Elba Island LNG (Savannah, GA)", 32.08, -80.99),
    PortReference("US_COVE_POINT", "Cove Point LNG (Lusby, MD)", 38.40, -76.38),
    PortReference("US_EVERETT", "Everett LNG (Boston, MA)", 42.39, -71.06),
    PortReference("CA_CANAPORT", "Canaport LNG (Saint John, NB)", 45.21, -65.98),
    PortReference("MX_ALTAMIRA", "Altamira LNG (Tamaulipas)", 22.48, -97.86),
    PortReference("CO_CARTAGENA", "SPEC LNG (Cartagena)", 10.32, -75.53),
    PortReference("JM_OLD_HARBOUR", "Old Harbour FSRU (Jamaica)", 17.90, -77.10),
    PortReference("DO_AES_ANDRES", "AES Andrés (Boca Chica)", 18.43, -69.62),
    PortReference("PR_PENUELAS", "EcoEléctrica (Peñuelas)", 17.98, -66.75),
    PortReference("TT_ATLANTIC_LNG", "Atlantic LNG (Point Fortin)", 10.18, -61.68),
    PortReference("BR_PECEM", "Pecém LNG", -3.53, -38.80),
    PortReference("BR_GUANABARA", "Baía de Guanabara LNG", -22.80, -43.15),
    PortReference("AR_BAHIA_BLANCA", "Bahía Blanca", -38.80, -62.30),
    PortReference("AR_ESCOBAR", "Escobar LNG", -34.30, -58.80),
    PortReference("MR_SN_GTA", "Greater Tortue Ahmeyim FLNG (approx.)", 16.05, -16.95),
    PortReference("NG_BONNY", "Nigeria LNG (Bonny Island)", 4.42, 7.15),
    PortReference("GQ_PUNTA_EUROPA", "EG LNG (Punta Europa, Bioko)", 3.78, 8.71),
    PortReference("CM_KRIBI", "Hilli Episeyo FLNG (Kribi, approx.)", 2.73, 9.75),
    PortReference("AO_SOYO", "Angola LNG (Soyo)", -6.07, 12.37),
    PortReference("PT_SINES", "Sines LNG", 37.95, -8.87),
    PortReference("ES_HUELVA", "Huelva LNG", 37.13, -6.95),
    PortReference("ES_MUGARDOS", "Reganosa (Mugardos)", 43.46, -8.25),
    PortReference("ES_BILBAO", "BBG (Bilbao)", 43.35, -3.08),
    PortReference("GI_GIBRALTAR", "Strait of Gibraltar", 35.95, -5.60),
    PortReference("NO_HAMMERFEST", "Hammerfest LNG (Melkøya)", 70.69, 23.60),
)

PORT_REFERENCES: Final[tuple[PortReference, ...]] = (
    *(PortReference(h.hub_id, h.name, h.lat, h.lon) for h in HUBS),
    *(PortReference(t.terminal_id, t.name, round(t.centroid[0], 4), round(t.centroid[1], 4)) for t in TERMINALS),
    *_ATLANTIC_LNG_PORTS,
)
_PORT_LAT: Final[FloatArray] = np.array([p.lat for p in PORT_REFERENCES], dtype=np.float64)
_PORT_LON: Final[FloatArray] = np.array([p.lon for p in PORT_REFERENCES], dtype=np.float64)


def _validate_registry() -> None:
    ids = [h.hub_id for h in HUBS]
    if len(set(ids)) != len(ids):
        raise TrajectoryMathError("Doppelte hub_id.")
    for hub in HUBS:
        if hub.kind not in HUB_KINDS or not valid_coordinate(hub.lat, hub.lon):
            raise TrajectoryMathError(f"Hub {hub.hub_id}: Art oder Koordinate ungültig.")
        if (hub.kind == KIND_MARKET) != (hub.market is not None):
            raise TrajectoryMathError(f"Hub {hub.hub_id}: nur Markt-Hubs tragen einen Markt.")
    for route in ROUTES:
        if HUBS_BY_ID.get(route.destination, None) is None or HUBS_BY_ID[route.destination].kind != KIND_MARKET:
            raise TrajectoryMathError(f"Route {route.route_id}: Ziel muss ein Markt-Hub sein.")
        if any(HUBS_BY_ID.get(w) is None or HUBS_BY_ID[w].kind != KIND_WAYPOINT for w in route.via):
            raise TrajectoryMathError(f"Route {route.route_id}: Wegpunkte müssen registrierte Wegpunkte sein.")
    if len(ROUTES_BY_ID) != len(ROUTES):
        raise TrajectoryMathError("Doppelte route_id.")
    port_ids = [p.port_id for p in PORT_REFERENCES]
    if len(set(port_ids)) != len(port_ids):
        raise TrajectoryMathError("Doppelte port_id.")
    if any(not valid_coordinate(p.lat, p.lon) for p in PORT_REFERENCES):
        raise TrajectoryMathError("Hafen-Referenz außerhalb WGS84.")


def nearest_port_nm_array(lats: npt.ArrayLike, lons: npt.ArrayLike) -> tuple[FloatArray, IndexArray]:
    """Distance (nm) from every position to its nearest port reference, and that reference's index in
    ``PORT_REFERENCES`` (one broadcast haversine over positions × references).

    Raises:
        TrajectoryMathError: non-finite values or a position outside WGS84.
    """
    la, lo = _positions(lats, lons, "Position")
    distances = haversine_nm_array(la[:, None], lo[:, None], _PORT_LAT[None, :], _PORT_LON[None, :])
    index: IndexArray = np.argmin(distances, axis=1)
    nearest: FloatArray = distances[np.arange(la.size), index]
    return nearest, index


def nearest_port_nm(lat: float, lon: float) -> tuple[float, PortReference]:
    """Distance (nm) to the nearest port reference and the reference itself.

    Raises:
        TrajectoryMathError: invalid position.
    """
    la, lo = _position(lat, lon, "Position")
    nearest, index = nearest_port_nm_array([la], [lo])
    return float(nearest[0]), PORT_REFERENCES[int(index[0])]


def hub_registry_payload() -> dict[str, Any]:
    """Canonical content of the hub / route / port registry (everything that defines the macro geometry)."""
    return {
        "version": HUB_REGISTRY_VERSION, "earth_radius_m": EARTH_RADIUS_M, "metres_per_nm": METRES_PER_NM,
        "min_eta_sog_kn": MIN_ETA_SOG_KN, "lng_terminal_registry_sha256": registry_sha256(),
        "hubs": [asdict(h) for h in HUBS], "routes": [asdict(r) for r in ROUTES],
        "port_references": [asdict(p) for p in PORT_REFERENCES],
    }


def hub_registry_sha256() -> str:
    """SHA-256 of the canonical JSON of :func:`hub_registry_payload` (pinned in the detector spec and the tests)."""
    payload = json.dumps(hub_registry_payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_validate_registry()
