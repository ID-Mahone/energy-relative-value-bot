"""Synthetic satellite-AIS (S-AIS) history for module 6 - LNG carriers US Gulf ⇄ East Asia via the Cape, with injected
mid-voyage pivots and slow-steaming episodes whose ground truth is written next to the data.

Branch ``feature/macro-pivot-engine`` (DOCUMENTATION.md §4w). **Synthetic data - no market contact, no trial.** The
data set exists to test the plumbing of the macro pivot engine (:mod:`src.macro.pivot_detector`,
:mod:`src.signals.macro_engine`) end to end: detection recall and latency against a known ground truth, determinism,
memory bounds and throughput. It cannot show that the rules work on real carriers - the tracks are generated under the
same great-circle geometry the detector assumes (see "What this data set cannot test").

Fleet and voyages
-----------------
``n_vessels`` carriers (default 50) of the deep-sea classes of the frozen LNG terminal registry (conventional / modern /
Q-Flex / Q-Max; LOA inside the class band; laden / ballast draughts from the registry notes, independent of the
detector's laden thresholds). Each carrier cycles: load at Sabine Pass (``US_GULF``) → laden voyage to Tokyo Bay
(``EAST_ASIA``) via the Cape of Good Hope → discharge → ballast voyage back the same way → load ..., entering the
observation window at a random point of its first cycle. Speed 18 kn, 2 h accelerate / decelerate ramps, 36 h port
calls (SOG 0, nav status "moored", COG / heading "not available").

Normal operation follows the great-circle legs of the registry route (``ROUTE_ASIA_VIA_CAPE``) with stochastic weather
detours: Poisson arrivals (0.5 / day), each a steering deviation of 3-10° away from the track for 1-3 h and back for
the same time (cross-track excursion ≤ ≈ 9 nm), plus report noise (SOG σ 0.2 kn, COG σ 0.8°, heading σ 1.5°).
``routing="ocean"`` replaces the Atlantic legs by sea-lane waypoints (Yucatán Channel, south of Jamaica, St Lucia
Channel, east of Cabo São Roque; Ushant / Dover for Europe) - a stress variant whose courses deviate from the
great-circle bearing the detector compares with.

Injected anomalies (deterministic, ``seed``)
--------------------------------------------
Ten laden departures spread evenly over the window (quantile targets, one anomaly per carrier) alternate:

* **mid-voyage pivot** (5): after ``pivot_after_h`` = 72 h at sea the carrier turns hard (30 min) onto the great circle
  to NW Europe (Gate, Rotterdam), discharges there and returns in ballast to the Gulf; the AIS destination / ETA are
  updated by the crew 24 h after the turn (stale voyage data, as observed in §4q);
* **slow steaming** (5): SOG falls from 18 to 9 kn (1 h ramp), holds for 48 h and recovers; the onset is the first full
  hour ≥ 96 h after departure at which the whole slow run stays ≥ 250 nm from every port reference of the hub registry
  (open ocean, Atlantic). The voyage arrives correspondingly later; the declared ETA is not updated.

The ground truth (:class:`InjectedAnomaly`, event time of the turn / slowdown) goes to the manifest
``data/synthetic_s_ais_6m.manifest.json``; the price simulator of :mod:`src.analytics.dsr_evaluator` keys the forced TTF
reaction on it - never on detections.

Records and causality
---------------------
One position report (type 1) per carrier per ``step_s`` = 60 s event time, a static report (type 5: dimensions,
draught, destination, ETA) every 6 h. ``station_time_utc`` is the event time, ``received_at_utc`` = event time +
``receipt_latency_s`` (constant S-AIS availability lag, so receipt order = event order). The file
``data/synthetic_s_ais_6m.jsonl.gz`` holds ``AisRecord.to_record()`` lines (keys sorted, as the §4q recorder writes them)
sorted by (receipt, static before position, MMSI) - the order :func:`src.signals.macro_engine.simulate` would sort
them into - so a replay can stream it without materialising 13 M records. Written atomically (temp file +
``os.replace``), gzip header without name / mtime → byte-identical for the same spec.

Generation is closed-form per carrier and minute (piecewise-linear speed → exact piecewise-quadratic distance, spherical
interpolation along the legs, cross-track offset by the direct problem) and streamed in day chunks: memory is bounded
by one day of the fleet (≈ 72 k rows), independent of the window length.

What this data set cannot test (DOCUMENTATION.md §4w)
-----------------------------------------------------
1. The great-circle legs ignore land (the Sabine Pass → Cape leg crosses Cuba, Hispaniola and the Brazilian bulge) -
   the detector has no land mask, but real routing deviates from the Cape bearing near the Gulf (``routing="ocean"``).
2. Every normal voyage is "on plan" by construction, so false positives can only come from weather noise; real tracks
   carry STS transfers, waiting at anchor, bunkering stops, Suez / Panama alternatives, AIS gaps and spoofing.
3. Draught / ETA / destination are always present; real crew entries are stale or missing (§4q).
4. S-AIS revisit is not one report per minute; the detector thins to one stored position per 10 min anyway.

Usage::

    python3 -m src.data.synthetic_ais_generator                          # 50 carriers × 182 days × 1 min → data/
    python3 -m src.data.synthetic_ais_generator --vessels 5 --days 30 --out /tmp/s_ais.jsonl.gz
"""

from __future__ import annotations

import argparse
import functools
import gzip
import hashlib
import io
import json
import logging
import math
import os
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final, TextIO

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.config import DATA_DIR
from src.data.ais_ship_tracker import AisLogError, AisRecord, AisStatic, record_from_dict
from src.data.lng_terminal_registry import VESSEL_CLASSES, VesselClass
from src.macro.trajectory_math import (
    EARTH_RADIUS_NM,
    HUB_CAPE,
    HUB_EAST_ASIA,
    HUB_NW_EUROPE,
    HUB_US_GULF,
    HUBS_BY_ID,
    haversine_nm_array,
    initial_bearing_deg_array,
    nearest_port_nm_array,
)

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
LatLon = tuple[float, float]

GENERATOR_VERSION: Final[str] = "synthetic-s-ais-v1-2026-10-03"
SOURCE_TAG: Final[str] = "synthetic-s-ais-v1"
DEFAULT_OUTPUT_PATH: Final[Path] = DATA_DIR / "synthetic_s_ais_6m.jsonl.gz"
MANIFEST_SUFFIX: Final[str] = ".manifest.json"
KIND_PIVOT: Final[str] = "mid_voyage_pivot"
KIND_SLOW_STEAMING: Final[str] = "slow_steaming"
ANOMALY_KINDS: Final[tuple[str, ...]] = (KIND_PIVOT, KIND_SLOW_STEAMING)
ROUTING_GREAT_CIRCLE: Final[str] = "great_circle"
ROUTING_OCEAN: Final[str] = "ocean"
ROUTINGS: Final[tuple[str, ...]] = (ROUTING_GREAT_CIRCLE, ROUTING_OCEAN)
SECONDS_PER_DAY: Final[int] = 86_400
NAV_UNDER_WAY: Final[int] = 0
NAV_MOORED: Final[int] = 5
AIS_SHIP_TYPE_LNG: Final[int] = 84
DEST_ASIA: Final[str] = "JP TYO"
DEST_GULF: Final[str] = "US SAB"
DEST_EUROPE: Final[str] = "NL RTM"
EXIT_OK: Final[int] = 0
EXIT_INPUT: Final[int] = 2

# laden / ballast AIS draught per class (m) - from the class notes of the frozen terminal registry (§4q), deliberately
# not from the detector's laden thresholds
CLASS_DRAUGHT_M: Final[Mapping[str, tuple[float, float]]] = {
    "conventional": (11.4, 9.5), "modern": (11.5, 9.3), "q_flex": (12.2, 9.6), "q_max": (12.1, 9.6)}
CLASS_MIX: Final[tuple[tuple[str, float], ...]] = (
    ("conventional", 0.30), ("modern", 0.50), ("q_flex", 0.12), ("q_max", 0.08))

# sea-lane waypoints of the "ocean" stress variant (approximate, open water)
_OCEAN_GULF_TO_CAPE: Final[tuple[LatLon, ...]] = (
    (21.9, -85.9),      # Yucatán Channel
    (16.8, -76.6),      # south of Jamaica
    (14.25, -61.0),     # St Lucia Channel
    (-6.0, -32.0),      # east of Cabo São Roque / south of Fernando de Noronha
)
_OCEAN_EUROPE_APPROACH: Final[tuple[LatLon, ...]] = ((48.6, -5.6), (51.0, 1.6))          # Ushant, Dover Strait
_OCEAN_EUROPE_TO_GULF: Final[tuple[LatLon, ...]] = (
    (51.0, 1.6), (48.6, -5.6), (25.6, -79.4), (24.3, -81.5), (24.6, -84.0))               # … Florida Straits
# coarse coastline proxy along the routes (≤ ≈ 200 nm spacing; Caribbean, the Guianas, NE Brazil, islands, SW Africa):
# the slow-steaming placement must keep the whole run ≥ slow_min_port_distance_nm from these AND from every port
# reference - the great-circle leg crosses the Brazilian bulge, and the port list alone would call that "offshore"
COAST_PROXY: Final[tuple[LatLon, ...]] = (
    (23.1, -82.4), (20.0, -75.0), (18.5, -72.3), (18.5, -69.9), (18.4, -66.1), (16.2, -61.5), (13.1, -59.6),
    (10.6, -61.5), (10.5, -66.9), (6.8, -58.2), (5.85, -55.2), (4.94, -52.33), (1.5, -50.0), (-0.5, -48.5),
    (-2.53, -44.3), (-2.9, -41.8), (-3.72, -38.52), (-3.85, -32.42), (-5.79, -35.21), (-8.05, -34.88),
    (-9.67, -35.73), (-12.97, -38.5), (-20.3, -40.3), (-22.9, -43.2), (-7.9, -14.4), (-15.95, -5.72),
    (-22.95, 14.5), (-28.6, 16.4), (-33.9, 18.4), (-37.1, -12.3),
)
_COAST_LAT: Final[FloatArray] = np.array([c[0] for c in COAST_PROXY], dtype=np.float64)
_COAST_LON: Final[FloatArray] = np.array([c[1] for c in COAST_PROXY], dtype=np.float64)


class SyntheticAisError(ValueError):
    """Invalid generator specification, unreadable / inconsistent data set or manifest."""


# ---------------------------------------------------------------------------------------------------------------------
# Specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SyntheticAisSpec:
    """Every parameter of the generator; ``sha256()`` identifies a data set (stored in the manifest)."""

    version: str = GENERATOR_VERSION
    seed: int = 20_261_003
    n_vessels: int = 50
    start_utc: str = "2026-03-02T00:00:00+00:00"
    duration_days: int = 182
    step_s: int = 60
    receipt_latency_s: int = 60
    static_every_h: float = 6.0
    routing: str = ROUTING_GREAT_CIRCLE
    service_speed_kn: float = 18.0
    ramp_h: float = 2.0
    port_stay_h: float = 36.0
    sog_noise_kn: float = 0.2
    cog_noise_deg: float = 0.8
    heading_noise_deg: float = 1.5
    weather_rate_per_day: float = 0.5
    weather_deviation_deg: tuple[float, float] = (3.0, 10.0)
    weather_leg_h: tuple[float, float] = (1.0, 3.0)
    n_pivots: int = 5
    n_slow_steaming: int = 5
    anomaly_window_days: tuple[float, float] = (4.0, 21.0)     # laden departures ≥ start + 4 d and ≤ end − 21 d
    pivot_after_h: float = 72.0
    pivot_turn_h: float = 0.5
    destination_update_lag_h: float = 24.0
    slow_sog_kn: float = 9.0
    slow_hold_h: float = 48.0
    slow_ramp_h: float = 1.0
    slow_min_after_departure_h: float = 96.0
    slow_onset_spacing_h: float = 24.0
    slow_min_port_distance_nm: float = 250.0
    mmsi_base: int = 999_100_000
    imo_base: int = 9_990_000
    gzip_level: int = 6

    def __post_init__(self) -> None:
        start = pd.Timestamp(self.start_utc)
        if start.tzinfo is None:
            raise SyntheticAisError(f"start_utc {self.start_utc!r} ohne Zeitzone.")
        if not 1 <= self.n_vessels <= 999:
            raise SyntheticAisError("n_vessels muss in [1, 999] liegen.")
        if self.duration_days < 1 or self.step_s < 1 or SECONDS_PER_DAY % self.step_s:
            raise SyntheticAisError("duration_days ≥ 1 und step_s ≥ 1 als Teiler von 86 400 s verlangt.")
        if self.receipt_latency_s < 0 or self.static_every_h <= 0:
            raise SyntheticAisError("receipt_latency_s ≥ 0 und static_every_h > 0 verlangt.")
        if self.routing not in ROUTINGS:
            raise SyntheticAisError(f"routing {self.routing!r} ∉ {ROUTINGS}.")
        positive = (self.service_speed_kn, self.ramp_h, self.port_stay_h, self.pivot_after_h, self.pivot_turn_h,
                    self.slow_sog_kn, self.slow_hold_h, self.slow_ramp_h, self.slow_min_port_distance_nm,
                    self.slow_onset_spacing_h)
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise SyntheticAisError("Geschwindigkeiten, Dauern und Distanzen müssen endlich und > 0 sein.")
        if not self.slow_sog_kn < self.service_speed_kn:
            raise SyntheticAisError("slow_sog_kn muss unter der Dienstgeschwindigkeit liegen.")
        if min(self.sog_noise_kn, self.cog_noise_deg, self.heading_noise_deg, self.weather_rate_per_day) < 0:
            raise SyntheticAisError("Rauschparameter müssen ≥ 0 sein.")
        lo, hi = self.weather_deviation_deg
        if not 0 < lo <= hi <= 10.0:
            raise SyntheticAisError("Wetter-Abweichung in (0°, 10°] verlangt (Mission: max. 10 Grad).")
        if not 0 < self.weather_leg_h[0] <= self.weather_leg_h[1] <= 3.0:
            raise SyntheticAisError("Wetter-Teilstrecken in (0, 3] h verlangt (wenige Stunden).")
        if self.n_pivots < 0 or self.n_slow_steaming < 0 or self.n_pivots + self.n_slow_steaming > self.n_vessels:
            raise SyntheticAisError("Anomalien ≥ 0 und höchstens eine je Schiff.")
        if not 0 <= self.anomaly_window_days[0] < self.duration_days - self.anomaly_window_days[1]:
            raise SyntheticAisError("anomaly_window_days lässt kein Abfahrtsfenster.")
        if not self.pivot_turn_h < self.pivot_after_h:
            raise SyntheticAisError("pivot_turn_h muss kürzer als pivot_after_h sein.")
        if not (100_000_000 <= self.mmsi_base and self.mmsi_base + self.n_vessels <= 999_999_999):
            raise SyntheticAisError("mmsi_base + n_vessels muss 9-stellig bleiben.")
        if not (1_000_000 <= self.imo_base and self.imo_base + self.n_vessels <= 9_999_999):
            raise SyntheticAisError("imo_base + n_vessels muss 7-stellig bleiben.")
        if not 0 <= self.gzip_level <= 9:
            raise SyntheticAisError("gzip_level in [0, 9].")

    @property
    def start(self) -> pd.Timestamp:
        return pd.Timestamp(self.start_utc).tz_convert("UTC")

    @property
    def end(self) -> pd.Timestamp:
        return self.start + pd.Timedelta(days=self.duration_days)

    def sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


DEFAULT_SPEC: Final[SyntheticAisSpec] = SyntheticAisSpec()


def manifest_path_for(data_path: Path) -> Path:
    """``x.jsonl.gz`` → ``x.manifest.json`` (same directory)."""
    name = data_path.name
    for suffix in (".jsonl.gz", ".jsonl", ".gz"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return data_path.with_name(name + MANIFEST_SUFFIX)


# ---------------------------------------------------------------------------------------------------------------------
# Spherical geometry (vectorised; the scalar reference functions live in src.macro.trajectory_math)
# ---------------------------------------------------------------------------------------------------------------------
def _unit(lat: npt.ArrayLike, lon: npt.ArrayLike) -> FloatArray:
    la, lo = np.radians(np.asarray(lat, dtype=np.float64)), np.radians(np.asarray(lon, dtype=np.float64))
    out: FloatArray = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
    return out


def _latlon(vectors: FloatArray) -> tuple[FloatArray, FloatArray]:
    lat: FloatArray = np.degrees(np.arctan2(vectors[..., 2], np.hypot(vectors[..., 0], vectors[..., 1])))
    lon: FloatArray = np.degrees(np.arctan2(vectors[..., 1], vectors[..., 0]))
    return lat, lon


def destination_points(lat: npt.ArrayLike, lon: npt.ArrayLike, bearing_deg: npt.ArrayLike,
                       distance_nm: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Vectorised direct problem (= :func:`src.macro.trajectory_math.destination_point` per element; a negative
    distance moves along the reciprocal bearing)."""
    p1 = np.radians(np.asarray(lat, dtype=np.float64))
    l1 = np.radians(np.asarray(lon, dtype=np.float64))
    theta = np.radians(np.asarray(bearing_deg, dtype=np.float64))
    delta = np.asarray(distance_nm, dtype=np.float64) / EARTH_RADIUS_NM
    sin_p2 = np.sin(p1) * np.cos(delta) + np.cos(p1) * np.sin(delta) * np.cos(theta)
    p2 = np.arcsin(np.clip(sin_p2, -1.0, 1.0))
    l2 = l1 + np.arctan2(np.sin(theta) * np.sin(delta) * np.cos(p1), np.cos(delta) - np.sin(p1) * np.sin(p2))
    lat2: FloatArray = np.degrees(p2)
    lon2: FloatArray = (np.degrees(l2) + 540.0) % 360.0 - 180.0
    return lat2, lon2


@dataclass(frozen=True, slots=True)
class Polyline:
    """Great-circle legs through ordered points; positions by along-track distance (spherical interpolation)."""

    points: tuple[LatLon, ...]
    vectors: FloatArray = field(repr=False)
    leg_nm: FloatArray = field(repr=False)
    cum_nm: FloatArray = field(repr=False)

    @classmethod
    def of(cls, points: Sequence[LatLon]) -> Polyline:
        if len(points) < 2:
            raise SyntheticAisError("Polyline braucht ≥ 2 Punkte.")
        lat = np.array([p[0] for p in points], dtype=np.float64)
        lon = np.array([p[1] for p in points], dtype=np.float64)
        legs = haversine_nm_array(lat[:-1], lon[:-1], lat[1:], lon[1:])
        if bool(np.any(legs <= 1e-6)):
            raise SyntheticAisError(f"Polyline mit Nullstrecke: {points}.")
        return cls(tuple(points), _unit(lat, lon), legs, np.concatenate([[0.0], np.cumsum(legs)]))

    @property
    def total_nm(self) -> float:
        return float(self.cum_nm[-1])

    def at(self, s_nm: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Latitude, longitude and track bearing at along-track distances (clipped to [0, total])."""
        s = np.clip(s_nm, 0.0, self.total_nm)
        leg = np.clip(np.searchsorted(self.cum_nm, s, side="right") - 1, 0, self.leg_nm.size - 1)
        frac = (s - self.cum_nm[leg]) / self.leg_nm[leg]
        omega = self.leg_nm[leg] / EARTH_RADIUS_NM
        a, b = self.vectors[leg], self.vectors[leg + 1]
        sin_omega = np.sin(omega)
        wa, wb = np.sin((1.0 - frac) * omega) / sin_omega, np.sin(frac * omega) / sin_omega
        lat, lon = _latlon(wa[:, None] * a + wb[:, None] * b)
        end_lat, end_lon = _latlon(b)
        start_lat, start_lon = _latlon(a)
        remaining = (1.0 - frac) * self.leg_nm[leg]
        safe_lat, safe_lon = np.where(remaining > 0.5, lat, start_lat), np.where(remaining > 0.5, lon, start_lon)
        forward = initial_bearing_deg_array(safe_lat, safe_lon, end_lat, end_lon)
        final = (initial_bearing_deg_array(end_lat, end_lon, start_lat, start_lon) + 180.0) % 360.0
        bearing: FloatArray = np.where(remaining > 0.5, forward, final)
        return lat, lon, bearing


@functools.lru_cache(maxsize=64)
def _polyline(points: tuple[LatLon, ...]) -> Polyline:
    return Polyline.of(points)


def _hub(hub_id: str) -> LatLon:
    return HUBS_BY_ID[hub_id].position


def laden_route(routing: str) -> tuple[LatLon, ...]:
    """US Gulf → (Atlantic waypoints) → Cape → Tokyo Bay."""
    via = _OCEAN_GULF_TO_CAPE if routing == ROUTING_OCEAN else ()
    return (_hub(HUB_US_GULF), *via, _hub(HUB_CAPE), _hub(HUB_EAST_ASIA))


def europe_route(routing: str, origin: LatLon) -> tuple[LatLon, ...]:
    """Pivot point → (Channel approach) → Gate."""
    via = _OCEAN_EUROPE_APPROACH if routing == ROUTING_OCEAN else ()
    return (origin, *via, _hub(HUB_NW_EUROPE))


def europe_to_gulf_route(routing: str) -> tuple[LatLon, ...]:
    via = _OCEAN_EUROPE_TO_GULF if routing == ROUTING_OCEAN else ()
    return (_hub(HUB_NW_EUROPE), *via, _hub(HUB_US_GULF))


# ---------------------------------------------------------------------------------------------------------------------
# Speed profile (piecewise linear in time → exact piecewise-quadratic distance)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SpeedProfile:
    """Speed breakpoints (hours from phase start, knots), linear in between."""

    hours: tuple[float, ...]
    knots: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.hours) != len(self.knots) or len(self.hours) < 2:
            raise SyntheticAisError("SpeedProfile: gleich viele (≥ 2) Stützstellen verlangt.")
        if any(b <= a for a, b in zip(self.hours, self.hours[1:])) or min(self.knots) < 0:
            raise SyntheticAisError("SpeedProfile: Zeiten streng steigend, Geschwindigkeiten ≥ 0.")

    @property
    def duration_h(self) -> float:
        return self.hours[-1]

    def speed(self, tau_h: FloatArray) -> FloatArray:
        out: FloatArray = np.interp(tau_h, self.hours, self.knots)
        return out

    def distance(self, tau_h: FloatArray) -> FloatArray:
        """Exact integral of the speed from 0 to τ (nm)."""
        h, v = np.asarray(self.hours), np.asarray(self.knots)
        seg = np.diff(h)
        cum = np.concatenate([[0.0], np.cumsum(seg * (v[:-1] + v[1:]) / 2.0)])
        tau = np.clip(tau_h, 0.0, h[-1])
        i = np.clip(np.searchsorted(h, tau, side="right") - 1, 0, seg.size - 1)
        dt = tau - h[i]
        slope = (v[i + 1] - v[i]) / seg[i]
        out: FloatArray = cum[i] + v[i] * dt + 0.5 * slope * dt * dt
        return out


def plan_speed(length_nm: float, speed_kn: float, *, ramp_h: float, accelerate: bool, decelerate: bool,
               slow: tuple[float, float, float, float] | None = None,
               stop_after_h: float | None = None) -> SpeedProfile:
    """Trapezoid profile covering ``length_nm`` (or truncated at ``stop_after_h`` at cruise speed).

    ``slow`` = (onset_h, ramp_h, hold_h, slow_kn): a dip to ``slow_kn`` inside the cruise part. Duration =
    (length + lost distance) / speed + ramp/2 per ramp.

    Raises:
        SyntheticAisError: the slow dip or the stop does not fit into the cruise part.
    """
    acc = ramp_h if accelerate else 0.0
    dec = ramp_h if decelerate else 0.0
    lost = 0.0
    if slow is not None:
        _, s_ramp, s_hold, s_kn = slow
        lost = (speed_kn - s_kn) * (s_hold + s_ramp)
    total = (length_nm + lost) / speed_kn + acc / 2.0 + dec / 2.0
    hours: list[float] = [0.0]
    knots: list[float] = [0.0 if accelerate else speed_kn]
    if accelerate:
        hours.append(acc)
        knots.append(speed_kn)
    if slow is not None:
        onset, s_ramp, s_hold, s_kn = slow
        if not (hours[-1] < onset and onset + 2 * s_ramp + s_hold < total - dec):
            raise SyntheticAisError("Langsamfahrt passt nicht in die Reisephase.")
        for t, v in ((onset, speed_kn), (onset + s_ramp, s_kn), (onset + s_ramp + s_hold, s_kn),
                     (onset + 2 * s_ramp + s_hold, speed_kn)):
            hours.append(t)
            knots.append(v)
    if stop_after_h is not None:
        if not hours[-1] < stop_after_h < total - dec:
            raise SyntheticAisError("stop_after_h liegt nicht in der Reisephase.")
        hours.append(stop_after_h)
        knots.append(speed_kn)
        return SpeedProfile(tuple(hours), tuple(knots))
    if decelerate:
        hours.extend([total - dec, total])
        knots.extend([speed_kn, 0.0])
    else:
        hours.append(total)
        knots.append(speed_kn)
    return SpeedProfile(tuple(hours), tuple(knots))


# ---------------------------------------------------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Excursion:
    """Weather detour: steer ``deviation_deg`` off the track for ``leg_h``, then back for ``leg_h``."""

    start_h: float
    leg_h: float
    deviation_deg: float


@dataclass(frozen=True, slots=True)
class SailPhase:
    t0_s: float
    points: tuple[LatLon, ...]
    profile: SpeedProfile
    laden: bool
    voyage: int
    destination: str
    eta_s: float
    excursions: tuple[Excursion, ...] = ()
    turn_from_deg: float | None = None
    turn_h: float = 0.0
    update: tuple[float, str, float] | None = None     # (time_s, new destination, new ETA_s) - crew update

    @property
    def t1_s(self) -> float:
        return self.t0_s + self.profile.duration_h * 3600.0


@dataclass(frozen=True, slots=True)
class PortPhase:
    t0_s: float
    duration_h: float
    position: LatLon
    laden: bool
    voyage: int
    destination: str
    eta_s: float

    @property
    def t1_s(self) -> float:
        return self.t0_s + self.duration_h * 3600.0


Phase = SailPhase | PortPhase


@dataclass(frozen=True, slots=True)
class VesselProfile:
    """Static identity of a synthetic carrier."""

    index: int
    mmsi: int
    imo: int
    name: str
    call_sign: str
    vessel_class: str
    loa_m: int
    laden_draught_m: float
    ballast_draught_m: float
    offset_s: int                 # sub-minute report offset (desynchronises the fleet)
    cycle_offset_h: float         # how far into its first cycle the carrier is at the window start


@dataclass(frozen=True, slots=True)
class AnomalyPlan:
    kind: str
    voyage: int
    ordinal: int = 0          # k-th anomaly of its kind (spreads the slow-steaming onsets along the route)


@dataclass(frozen=True, slots=True)
class InjectedAnomaly:
    """Ground truth of one injected event (event time, not receipt)."""

    anomaly_id: str
    kind: str
    mmsi: int
    voyage: int
    departure_utc: pd.Timestamp
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp
    latitude: float
    longitude: float
    details: dict[str, float]

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        for key in ("departure_utc", "start_utc", "end_utc"):
            record[key] = getattr(self, key).isoformat()
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> InjectedAnomaly:
        try:
            return cls(anomaly_id=str(record["anomaly_id"]), kind=str(record["kind"]), mmsi=int(record["mmsi"]),
                       voyage=int(record["voyage"]), departure_utc=_utc(record["departure_utc"]),
                       start_utc=_utc(record["start_utc"]), end_utc=_utc(record["end_utc"]),
                       latitude=float(record["latitude"]), longitude=float(record["longitude"]),
                       details={str(k): float(v) for k, v in dict(record["details"]).items()})
        except (KeyError, TypeError, ValueError) as exc:
            raise SyntheticAisError(f"Ungültige Ground-Truth: {exc}") from None


def _utc(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)  # type: ignore[arg-type]
    if ts.tzinfo is None:
        raise SyntheticAisError(f"Zeitstempel {value!r} ohne Zeitzone.")
    return ts.tz_convert("UTC")


def _ts(seconds: float) -> pd.Timestamp:
    return pd.Timestamp(round(seconds), unit="s", tz="UTC")


def build_fleet(spec: SyntheticAisSpec) -> tuple[VesselProfile, ...]:
    """Deterministic fleet: classes by ``CLASS_MIX``, LOA inside the class band, cycle offsets uniform."""
    rng = np.random.default_rng([spec.seed, 1])
    classes = {c.name: c for c in VESSEL_CLASSES}
    names = [name for name, _ in CLASS_MIX]
    weights = np.array([w for _, w in CLASS_MIX])
    cycle_h = nominal_cycle_h(spec)
    fleet: list[VesselProfile] = []
    for i in range(spec.n_vessels):
        cls: VesselClass = classes[names[int(rng.choice(len(names), p=weights / weights.sum()))]]
        loa = int(rng.integers(int(cls.loa_min_m) + 2, int(cls.loa_max_m) - 2))
        laden, ballast = CLASS_DRAUGHT_M[cls.name]
        fleet.append(VesselProfile(index=i, mmsi=spec.mmsi_base + i + 1, imo=spec.imo_base + i + 1,
                                   name=f"SYNTH LNG {i + 1:02d}", call_sign=f"SYN{i + 1:03d}",
                                   vessel_class=cls.name, loa_m=loa, laden_draught_m=laden,
                                   ballast_draught_m=ballast, offset_s=int(i % 60),
                                   cycle_offset_h=float(rng.uniform(0.0, cycle_h))))
    return tuple(fleet)


def nominal_cycle_h(spec: SyntheticAisSpec) -> float:
    """Load + laden + discharge + ballast at service speed (no anomaly)."""
    route = _polyline(laden_route(spec.routing))
    sail = route.total_nm / spec.service_speed_kn + spec.ramp_h
    return 2.0 * (spec.port_stay_h + sail)


def _excursions(spec: SyntheticAisSpec, rng: np.random.Generator,
                windows: Sequence[tuple[float, float]]) -> tuple[Excursion, ...]:
    """Poisson weather detours inside the cruise windows (never overlapping, never across a window edge)."""
    if spec.weather_rate_per_day <= 0:
        return ()
    mean_gap_h = 24.0 / spec.weather_rate_per_day
    out: list[Excursion] = []
    for lo, hi in windows:
        t = lo + float(rng.exponential(mean_gap_h))
        while True:
            leg = float(rng.uniform(*spec.weather_leg_h))
            if t + 2.0 * leg > hi:
                break
            deviation = float(rng.uniform(*spec.weather_deviation_deg)) * (1.0 if rng.random() < 0.5 else -1.0)
            out.append(Excursion(round(t, 6), round(leg, 6), round(deviation, 6)))
            t += 2.0 * leg + float(rng.exponential(mean_gap_h))
    return tuple(out)


def _cruise_windows(profile: SpeedProfile, speed_kn: float, margin_h: float) -> list[tuple[float, float]]:
    """Time windows in which the profile is at cruise speed (shrunk by ``margin_h`` at both ends)."""
    windows: list[tuple[float, float]] = []
    h, v = profile.hours, profile.knots
    for a, b, va, vb in zip(h, h[1:], v, v[1:]):
        if va == speed_kn and vb == speed_kn and b - a > 2 * margin_h:
            windows.append((a + margin_h, b - margin_h))
    return windows


def offshore_distance_nm(lat: FloatArray, lon: FloatArray) -> FloatArray:
    """Distance to the nearest port reference of the hub registry or coastline proxy point (nm)."""
    ports, _ = nearest_port_nm_array(lat, lon)
    coast = haversine_nm_array(lat[:, None], lon[:, None], _COAST_LAT[None, :], _COAST_LON[None, :]).min(axis=1)
    out: FloatArray = np.minimum(ports, coast)
    return out


def _slow_run_admissible(spec: SyntheticAisSpec, route: Polyline, onset: float) -> bool:
    span = 2 * spec.slow_ramp_h + spec.slow_hold_h
    slow = (onset, spec.slow_ramp_h, spec.slow_hold_h, spec.slow_sog_kn)
    profile = plan_speed(route.total_nm, spec.service_speed_kn, ramp_h=spec.ramp_h, accelerate=True,
                         decelerate=True, slow=slow)
    tau = np.arange(onset, onset + span + 1e-9, 0.25)
    lat, lon, _ = route.at(profile.distance(tau))
    atlantic = bool(np.all((lat > -50.0) & (lat < 50.0) & (lon > -80.0) & (lon < 5.0)))
    return atlantic and float(offshore_distance_nm(lat, lon).min()) >= spec.slow_min_port_distance_nm


def _slow_onset(spec: SyntheticAisSpec, route: Polyline, ordinal: int) -> float:
    """Onset of the ``ordinal``-th slow-steaming run: the first admissible full hour (whole run ≥
    ``slow_min_port_distance_nm`` from every port reference and coastline proxy point, inside an Atlantic box) at or
    after ``slow_min_after_departure_h``, then ``slow_onset_spacing_h`` later per ordinal (spreads the runs).

    Raises:
        SyntheticAisError: no admissible onset on the route.
    """
    span = 2 * spec.slow_ramp_h + spec.slow_hold_h
    last = route.total_nm / spec.service_speed_kn - span
    onset = float(math.ceil(spec.slow_min_after_departure_h))
    for k in range(ordinal + 1):
        if k:
            onset = float(math.ceil(onset + spec.slow_onset_spacing_h))
        while onset < last and not _slow_run_admissible(spec, route, onset):
            onset += 1.0
        if onset >= last:
            raise SyntheticAisError(f"Keine offshore-Langsamfahrt Nr. {ordinal + 1} auf der Route möglich.")
    return onset


def build_schedule(spec: SyntheticAisSpec, vessel: VesselProfile,
                   anomaly: AnomalyPlan | None = None) -> tuple[Phase, ...]:
    """Phases of one carrier from before the window start to after its end (deterministic per vessel)."""
    rng = np.random.default_rng([spec.seed, 2, vessel.index])
    start_s, end_s = spec.start.timestamp(), spec.end.timestamp()
    v, ramp = spec.service_speed_kn, spec.ramp_h
    laden_points = laden_route(spec.routing)
    route = _polyline(laden_points)
    ballast_points = tuple(reversed(laden_points))
    ballast = _polyline(ballast_points)
    port_h = spec.port_stay_h
    phases: list[Phase] = []
    t = start_s - vessel.cycle_offset_h * 3600.0
    voyage = 0

    def sail(t0: float, points: tuple[LatLon, ...], profile: SpeedProfile, laden: bool, destination: str,
             eta: float, **extra: Any) -> SailPhase:
        windows = _cruise_windows(profile, v, margin_h=0.25)
        if extra.get("turn_from_deg") is not None:
            windows = [(max(a, spec.pivot_turn_h + 0.25), b) for a, b in windows if b > spec.pivot_turn_h + 0.25]
        return SailPhase(t0, points, profile, laden, voyage, destination, eta, _excursions(spec, rng, windows), **extra)

    while t < end_s:
        nominal = plan_speed(route.total_nm, v, ramp_h=ramp, accelerate=True, decelerate=True)
        departure = t + port_h * 3600.0
        eta_asia = departure + nominal.duration_h * 3600.0
        phases.append(PortPhase(t, port_h, laden_points[0], False, voyage, DEST_ASIA, eta_asia))
        plan = anomaly if anomaly is not None and anomaly.voyage == voyage else None
        if plan is not None and plan.kind == KIND_PIVOT:
            leg_a = plan_speed(route.total_nm, v, ramp_h=ramp, accelerate=True, decelerate=False,
                               stop_after_h=spec.pivot_after_h)
            first = sail(departure, laden_points, leg_a, True, DEST_ASIA, eta_asia)
            phases.append(first)
            lat, lon, bearing = route.at(leg_a.distance(np.array([spec.pivot_after_h])))
            pivot_point = (float(lat[0]), float(lon[0]))
            to_europe = europe_route(spec.routing, pivot_point)
            europe = _polyline(to_europe)
            leg_b = plan_speed(europe.total_nm, v, ramp_h=ramp, accelerate=False, decelerate=True)
            t_turn = first.t1_s
            eta_europe = t_turn + leg_b.duration_h * 3600.0
            update = (t_turn + spec.destination_update_lag_h * 3600.0, DEST_EUROPE, eta_europe)
            second = sail(t_turn, to_europe, leg_b, True, DEST_ASIA, eta_asia, turn_from_deg=float(bearing[0]),
                          turn_h=spec.pivot_turn_h, update=update)
            phases.append(second)
            t = second.t1_s
            back_points = europe_to_gulf_route(spec.routing)
            back = _polyline(back_points)
            back_profile = plan_speed(back.total_nm, v, ramp_h=ramp, accelerate=True, decelerate=True)
            t_back = t + port_h * 3600.0
            phases.append(PortPhase(t, port_h, to_europe[-1], True, voyage, DEST_GULF,
                                    t_back + back_profile.duration_h * 3600.0))
            phases.append(sail(t_back, back_points, back_profile, False, DEST_GULF,
                               t_back + back_profile.duration_h * 3600.0))
            t = phases[-1].t1_s
        else:
            profile = nominal
            if plan is not None and plan.kind == KIND_SLOW_STEAMING:
                onset = _slow_onset(spec, route, plan.ordinal)
                profile = plan_speed(route.total_nm, v, ramp_h=ramp, accelerate=True, decelerate=True,
                                     slow=(onset, spec.slow_ramp_h, spec.slow_hold_h, spec.slow_sog_kn))
            laden_leg = sail(departure, laden_points, profile, True, DEST_ASIA, eta_asia)
            phases.append(laden_leg)
            t = laden_leg.t1_s
            back_profile = plan_speed(ballast.total_nm, v, ramp_h=ramp, accelerate=True, decelerate=True)
            t_back = t + port_h * 3600.0
            eta_gulf = t_back + back_profile.duration_h * 3600.0
            phases.append(PortPhase(t, port_h, laden_points[-1], True, voyage, DEST_GULF, eta_gulf))
            phases.append(sail(t_back, ballast_points, back_profile, False, DEST_GULF, eta_gulf))
            t = phases[-1].t1_s
        voyage += 1
    return tuple(phases)


def laden_departures(phases: Sequence[Phase]) -> list[tuple[int, float]]:
    """(voyage, departure time) of every laden voyage leaving the Gulf."""
    out: list[tuple[int, float]] = []
    for phase in phases:
        if isinstance(phase, SailPhase) and phase.laden and phase.turn_from_deg is None:
            out.append((phase.voyage, phase.t0_s))
    return out


def plan_anomalies(spec: SyntheticAisSpec, fleet: Sequence[VesselProfile]) -> dict[int, AnomalyPlan]:
    """Deterministic placement: quantile targets over the departure window, nearest laden departure of an unused
    carrier; kinds alternate pivot / slow steaming while both remain.

    Raises:
        SyntheticAisError: not enough eligible departures.
    """
    start_s, end_s = spec.start.timestamp(), spec.end.timestamp()
    lo = start_s + spec.anomaly_window_days[0] * SECONDS_PER_DAY
    hi = end_s - spec.anomaly_window_days[1] * SECONDS_PER_DAY
    candidates = [(t, vessel.index, voyage) for vessel in fleet
                  for voyage, t in laden_departures(build_schedule(spec, vessel)) if lo <= t <= hi]
    kinds: list[str] = []
    pivots, slows = spec.n_pivots, spec.n_slow_steaming
    while pivots or slows:
        if pivots and (len(kinds) % 2 == 0 or not slows):
            kinds.append(KIND_PIVOT)
            pivots -= 1
        else:
            kinds.append(KIND_SLOW_STEAMING)
            slows -= 1
    used: dict[int, AnomalyPlan] = {}
    ordinals = {KIND_PIVOT: 0, KIND_SLOW_STEAMING: 0}
    for k, kind in enumerate(kinds):
        target = lo + (k + 0.5) / len(kinds) * (hi - lo)
        ranked = sorted((abs(t - target), t, index, voyage) for t, index, voyage in candidates if index not in used)
        if not ranked:
            raise SyntheticAisError(f"Zu wenige Abfahrten für {len(kinds)} Anomalien.")
        _, _, index, voyage = ranked[0]
        used[index] = AnomalyPlan(kind, voyage, ordinals[kind])
        ordinals[kind] += 1
    return used


def ground_truth(spec: SyntheticAisSpec, vessel: VesselProfile, phases: Sequence[Phase],
                 plan: AnomalyPlan) -> InjectedAnomaly:
    """The injected event of a carrier's schedule (event time; ``anomaly_id`` assigned by :func:`_number_anomalies`)."""
    if plan.kind == KIND_PIVOT:
        first = next(p for p in phases if isinstance(p, SailPhase) and p.voyage == plan.voyage and p.laden)
        second = next(p for p in phases if isinstance(p, SailPhase) and p.voyage == plan.voyage
                      and p.turn_from_deg is not None)
        lat, lon, bearing = _polyline(second.points).at(np.array([0.0]))
        return InjectedAnomaly(
            anomaly_id="", kind=plan.kind, mmsi=vessel.mmsi, voyage=plan.voyage,
            departure_utc=_ts(first.t0_s), start_utc=_ts(second.t0_s),
            end_utc=_ts(second.t0_s + spec.pivot_turn_h * 3600.0), latitude=round(float(lat[0]), 6),
            longitude=round(float(lon[0]), 6),
            details={"course_before_deg": round(float(second.turn_from_deg or 0.0), 3),
                     "course_after_deg": round(float(bearing[0]), 3), "hours_at_sea": spec.pivot_after_h,
                     "destination_update_h": spec.destination_update_lag_h})
    leg = next(p for p in phases if isinstance(p, SailPhase) and p.voyage == plan.voyage and p.laden)
    onset_h = leg.profile.hours[2]
    end_h = leg.profile.hours[5]
    tau = np.arange(onset_h, end_h + 1e-9, 0.25)
    lat, lon, _ = _polyline(leg.points).at(leg.profile.distance(tau))
    ports, _ = nearest_port_nm_array(lat, lon)
    return InjectedAnomaly(
        anomaly_id="", kind=plan.kind, mmsi=vessel.mmsi, voyage=plan.voyage,
        departure_utc=_ts(leg.t0_s), start_utc=_ts(leg.t0_s + onset_h * 3600.0),
        end_utc=_ts(leg.t0_s + end_h * 3600.0), latitude=round(float(lat[0]), 6), longitude=round(float(lon[0]), 6),
        details={"sog_before_kn": spec.service_speed_kn, "sog_during_kn": spec.slow_sog_kn,
                 "hold_h": spec.slow_hold_h, "hours_at_sea": onset_h,
                 "min_port_distance_nm": round(float(ports.min()), 3),
                 "min_offshore_distance_nm": round(float(offshore_distance_nm(lat, lon).min()), 3)})


def _number_anomalies(anomalies: Sequence[InjectedAnomaly]) -> tuple[InjectedAnomaly, ...]:
    """Sort by event time and number per kind (``pivot-01`` …, ``slow-01`` …)."""
    ordered = sorted(anomalies, key=lambda a: (a.start_utc, a.mmsi))
    counters = {KIND_PIVOT: 0, KIND_SLOW_STEAMING: 0}
    out: list[InjectedAnomaly] = []
    for anomaly in ordered:
        counters[anomaly.kind] += 1
        prefix = "pivot" if anomaly.kind == KIND_PIVOT else "slow"
        out.append(InjectedAnomaly(f"{prefix}-{counters[anomaly.kind]:02d}", anomaly.kind, anomaly.mmsi,
                                   anomaly.voyage, anomaly.departure_utc, anomaly.start_utc, anomaly.end_utc,
                                   anomaly.latitude, anomaly.longitude, anomaly.details))
    return tuple(out)


# ---------------------------------------------------------------------------------------------------------------------
# State at arbitrary times (closed form)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class FleetChunk:
    """Position reports of one carrier over a time slice (NaN = not available)."""

    t_s: IntArray
    lat: FloatArray
    lon: FloatArray
    sog: FloatArray
    cog: FloatArray
    heading: FloatArray
    nav: IntArray


def _sail_state(phase: SailPhase, tau_h: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """True position, SOG and COG (no report noise) of a sail phase at hours ``tau_h`` after its start."""
    line = _polyline(phase.points)
    lat, lon, bearing = line.at(phase.profile.distance(tau_h))
    sog = phase.profile.speed(tau_h)
    deviation = np.zeros_like(tau_h)
    if phase.excursions:
        xs_h: list[float] = [0.0]
        xs_nm: list[float] = [0.0]
        for ex in phase.excursions:
            peak = float(np.interp(ex.start_h, phase.profile.hours, phase.profile.knots)) * ex.leg_h * math.sin(
                math.radians(ex.deviation_deg))
            xs_h.extend([ex.start_h, ex.start_h + ex.leg_h, ex.start_h + 2 * ex.leg_h])
            xs_nm.extend([0.0, peak, 0.0])
            out_leg = (tau_h >= ex.start_h) & (tau_h < ex.start_h + ex.leg_h)
            back_leg = (tau_h >= ex.start_h + ex.leg_h) & (tau_h < ex.start_h + 2 * ex.leg_h)
            deviation = np.where(out_leg, ex.deviation_deg, np.where(back_leg, -ex.deviation_deg, deviation))
        xs_h.append(phase.profile.duration_h)
        xs_nm.append(0.0)
        cross = np.interp(tau_h, xs_h, xs_nm)
        moved = cross != 0.0
        if bool(np.any(moved)):
            dlat, dlon = destination_points(lat[moved], lon[moved], (bearing[moved] + 90.0) % 360.0, cross[moved])
            lat, lon = lat.copy(), lon.copy()
            lat[moved], lon[moved] = dlat, dlon
    cog = (bearing + deviation) % 360.0
    if phase.turn_from_deg is not None and phase.turn_h > 0:
        turning = tau_h < phase.turn_h
        if bool(np.any(turning)):
            delta = (bearing[turning] - phase.turn_from_deg + 180.0) % 360.0 - 180.0
            cog[turning] = (phase.turn_from_deg + delta * tau_h[turning] / phase.turn_h) % 360.0
    return lat, lon, sog, cog


def vessel_chunk(spec: SyntheticAisSpec, vessel: VesselProfile, phases: Sequence[Phase], t0_s: int,
                 t1_s: int, rng: np.random.Generator) -> FleetChunk:
    """Noisy position reports of one carrier with event times in [t0_s, t1_s) on its report grid."""
    first = t0_s + (vessel.offset_s - t0_s) % spec.step_s
    t: IntArray = np.arange(first, t1_s, spec.step_s, dtype=np.int64)
    n = t.size
    lat, lon = np.full(n, np.nan), np.full(n, np.nan)
    sog, cog = np.full(n, np.nan), np.full(n, np.nan)
    nav: IntArray = np.full(n, NAV_UNDER_WAY, dtype=np.int64)
    starts = np.array([p.t0_s for p in phases], dtype=np.float64)
    which = np.searchsorted(starts, t.astype(np.float64), side="right") - 1
    for k in np.unique(which):
        phase = phases[int(k)]
        mask = which == k
        if isinstance(phase, PortPhase):
            lat[mask], lon[mask] = phase.position
            sog[mask] = 0.0
            nav[mask] = NAV_MOORED
            continue
        tau = (t[mask] - phase.t0_s) / 3600.0
        la, lo, s, c = _sail_state(phase, tau)
        lat[mask], lon[mask], sog[mask], cog[mask] = la, lo, s, c
    under_way = sog > 0.5
    noise = rng.standard_normal((3, n))
    sog_out = np.where(under_way, np.maximum(sog + spec.sog_noise_kn * noise[0], 0.0), 0.0)
    true_course = cog.copy()
    cog_out = np.where(under_way, (true_course + spec.cog_noise_deg * noise[1]) % 360.0, np.nan)
    heading = np.where(under_way, np.round((true_course + spec.heading_noise_deg * noise[2]) % 360.0) % 360.0, np.nan)
    return FleetChunk(t, lat, lon, sog_out, cog_out, heading, nav)


def static_reports(spec: SyntheticAisSpec, vessel: VesselProfile, phases: Sequence[Phase], t0_s: int,
                   t1_s: int) -> list[AisStatic]:
    """Type-5 reports of one carrier with event times in [t0_s, t1_s) (every ``static_every_h``, +30 s)."""
    period = int(round(spec.static_every_h * 3600.0))
    anchor = int(spec.start.timestamp()) + vessel.offset_s + 30
    first = t0_s + (anchor - t0_s) % period
    starts = [p.t0_s for p in phases]
    a, b = vessel.loa_m * 4 // 5, vessel.loa_m - vessel.loa_m * 4 // 5
    out: list[AisStatic] = []
    for t in range(first, t1_s, period):
        phase = phases[int(np.searchsorted(starts, float(t), side="right")) - 1]
        destination, eta_s = phase.destination, phase.eta_s
        if isinstance(phase, SailPhase) and phase.update is not None and t >= phase.update[0]:
            destination, eta_s = phase.update[1], phase.update[2]
        draught = vessel.laden_draught_m if phase.laden else vessel.ballast_draught_m
        eta = _ts(round(eta_s / 60.0) * 60.0)
        station = _ts(t)
        out.append(AisStatic(vessel.mmsi, 5, station + pd.Timedelta(seconds=spec.receipt_latency_s), station,
                             vessel.imo, vessel.call_sign, vessel.name, AIS_SHIP_TYPE_LNG, int(a), int(b), 23, 23,
                             draught, destination, (eta.month, eta.day, eta.hour, eta.minute), eta, SOURCE_TAG))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------------------------------
def _iso_seconds(seconds: IntArray) -> list[str]:
    """POSIX seconds → ``pd.Timestamp.isoformat()`` strings (whole seconds, ``+00:00``)."""
    text = np.datetime_as_string(seconds.astype("datetime64[s]"), unit="s")
    return [f"{s}+00:00" for s in text.tolist()]


def _json_float(values: FloatArray, decimals: int) -> list[str]:
    rounded = np.round(values, decimals)
    return ["null" if math.isnan(x) else repr(x) for x in rounded.tolist()]


def position_lines(spec: SyntheticAisSpec, vessel: VesselProfile, chunk: FleetChunk) -> list[str]:
    """JSON lines identical to ``json.dumps(AisPosition.to_record(), sort_keys=True, ensure_ascii=False)``."""
    cog = np.round(chunk.cog, 1)
    cog = np.where(cog >= 360.0, 0.0, cog)
    cogs = _json_float(cog, 1)
    lats, lons = _json_float(chunk.lat, 6), _json_float(chunk.lon, 6)
    sogs = _json_float(chunk.sog, 1)
    headings = ["null" if math.isnan(h) else str(int(h)) for h in chunk.heading.tolist()]
    received = _iso_seconds(chunk.t_s + spec.receipt_latency_s)
    station = _iso_seconds(chunk.t_s)
    navs = chunk.nav.tolist()
    head = f'"mmsi": {vessel.mmsi}, "msg_type": 1, "nav_status": '
    tail = f'"ship_name": "{vessel.name}", "source": "{SOURCE_TAG}", "speed_over_ground": '
    return [f'{{"course_over_ground": {c}, "kind": "position", "latitude": {la}, "longitude": {lo}, {head}{nv}, '
            f'"received_at_utc": "{rc}", {tail}{sg}, "station_time_utc": "{st}", "true_heading": {hd}}}'
            for c, la, lo, nv, rc, sg, st, hd in zip(cogs, lats, lons, navs, received, sogs, station, headings,
                                                     strict=True)]


@dataclass(frozen=True, slots=True)
class GenerationResult:
    path: Path
    manifest_path: Path
    positions: int
    statics: int
    anomalies: tuple[InjectedAnomaly, ...]
    seconds: float


def generate(spec: SyntheticAisSpec = DEFAULT_SPEC, path: Path = DEFAULT_OUTPUT_PATH) -> GenerationResult:
    """Generate the data set and its manifest (atomic writes).

    Raises:
        SyntheticAisError: invalid spec / no admissible anomaly placement.
        OSError: the files cannot be written.
    """
    began = time.perf_counter()
    fleet = build_fleet(spec)
    plans = plan_anomalies(spec, fleet)
    schedules = {v.index: build_schedule(spec, v, plans.get(v.index)) for v in fleet}
    anomalies = _number_anomalies(
        [ground_truth(spec, vessel, schedules[vessel.index], plans[vessel.index]) for vessel in fleet
         if vessel.index in plans])

    path.parent.mkdir(parents=True, exist_ok=True)
    start_s, end_s = int(spec.start.timestamp()), int(spec.end.timestamp())
    positions = statics = 0
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    done = False
    try:
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=spec.gzip_level, mtime=0) as gz:
                with io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as handle:
                    for day, day_start in enumerate(range(start_s, end_s, SECONDS_PER_DAY)):
                        day_end = min(day_start + SECONDS_PER_DAY, end_s)
                        lines, received, rank, mmsis = _day_lines(spec, fleet, schedules, day, day_start, day_end)
                        order = np.lexsort((mmsis, rank, received))
                        handle.write("".join(lines[i] + "\n" for i in order.tolist()))
                        statics += int(np.count_nonzero(rank == 0))
                        positions += int(np.count_nonzero(rank == 1))
                        if day % 30 == 29:
                            logger.info("… Tag %d/%d geschrieben (%d Meldungen)", day + 1, spec.duration_days,
                                        positions + statics)
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(tmp_name, path)
        done = True
    finally:
        if not done:
            Path(tmp_name).unlink(missing_ok=True)
    manifest = {
        "generator": GENERATOR_VERSION, "spec": asdict(spec), "spec_sha256": spec.sha256(),
        "data_file": path.name, "data_sha256": _file_sha256(path), "positions": positions, "statics": statics,
        "window_utc": [spec.start.isoformat(), spec.end.isoformat()],
        "vessels": [asdict(v) for v in fleet], "anomalies": [a.to_record() for a in anomalies],
        "note": "SYNTHETIC - plumbing / detection test only; no market data, not a registered trial.",
    }
    manifest_path = manifest_path_for(path)
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    seconds = time.perf_counter() - began
    logger.info("✅ %s: %d Positionen + %d Stammdaten, %d Anomalien, %.1f s", path, positions, statics,
                len(anomalies), seconds)
    return GenerationResult(path, manifest_path, positions, statics, tuple(anomalies), seconds)


def _day_lines(spec: SyntheticAisSpec, fleet: Sequence[VesselProfile], schedules: Mapping[int, Sequence[Phase]],
               day: int, day_start: int, day_end: int) -> tuple[list[str], IntArray, IntArray, IntArray]:
    lines: list[str] = []
    received: list[IntArray] = []
    rank: list[IntArray] = []
    mmsis: list[IntArray] = []
    for vessel in fleet:
        phases = schedules[vessel.index]
        rng = np.random.default_rng([spec.seed, 3, vessel.index, day])
        chunk = vessel_chunk(spec, vessel, phases, day_start, day_end, rng)
        lines.extend(position_lines(spec, vessel, chunk))
        received.append(chunk.t_s + spec.receipt_latency_s)
        rank.append(np.ones(chunk.t_s.size, dtype=np.int64))
        mmsis.append(np.full(chunk.t_s.size, vessel.mmsi, dtype=np.int64))
        for report in static_reports(spec, vessel, phases, day_start, day_end):
            lines.append(json.dumps(report.to_record(), ensure_ascii=False, sort_keys=True))
            received.append(np.array([int(report.received_at_utc.timestamp())], dtype=np.int64))
            rank.append(np.zeros(1, dtype=np.int64))
            mmsis.append(np.array([vessel.mmsi], dtype=np.int64))
    return lines, np.concatenate(received), np.concatenate(rank), np.concatenate(mmsis)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    done = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        done = True
    finally:
        if not done:
            Path(tmp_name).unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SyntheticManifest:
    spec: SyntheticAisSpec
    spec_sha256: str
    data_sha256: str
    positions: int
    statics: int
    fleet_mmsis: frozenset[int]
    anomalies: tuple[InjectedAnomaly, ...]

    def anomalies_of(self, kind: str) -> tuple[InjectedAnomaly, ...]:
        return tuple(a for a in self.anomalies if a.kind == kind)


def load_manifest(path: Path) -> SyntheticManifest:
    """Read and validate a manifest (spec hash must match its spec).

    Raises:
        SyntheticAisError: unreadable, incomplete or inconsistent manifest.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        raw_spec = dict(payload["spec"])
        for key in ("weather_deviation_deg", "weather_leg_h", "anomaly_window_days"):
            raw_spec[key] = tuple(raw_spec[key])
        spec = SyntheticAisSpec(**raw_spec)
        manifest = SyntheticManifest(
            spec=spec, spec_sha256=str(payload["spec_sha256"]), data_sha256=str(payload["data_sha256"]),
            positions=int(payload["positions"]), statics=int(payload["statics"]),
            fleet_mmsis=frozenset(int(v["mmsi"]) for v in payload["vessels"]),
            anomalies=tuple(InjectedAnomaly.from_record(a) for a in payload["anomalies"]))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise SyntheticAisError(f"Manifest {path} nicht lesbar: {exc}") from None
    if manifest.spec.sha256() != manifest.spec_sha256:
        raise SyntheticAisError(f"Manifest {path}: Spezifikations-Hash passt nicht zur Spezifikation.")
    return manifest


def verify_data_file(path: Path, manifest: SyntheticManifest) -> None:
    """Fail closed if the data file is not the one the manifest describes.

    Raises:
        SyntheticAisError: hash mismatch or missing file.
    """
    try:
        digest = _file_sha256(path)
    except OSError as exc:
        raise SyntheticAisError(f"{path} nicht lesbar: {exc}") from None
    if digest != manifest.data_sha256:
        raise SyntheticAisError(f"{path}: SHA-256 {digest[:12]}… ≠ Manifest {manifest.data_sha256[:12]}… - "
                                "Datensatz neu erzeugen.")


def iter_records(path: Path) -> Iterator[AisRecord]:
    """Stream the records of a ``.jsonl.gz`` / ``.jsonl`` file in file order (memory O(1)).

    Raises:
        SyntheticAisError: a line that is not JSON or not a valid record (with its line number).
        OSError: unreadable file.
    """
    handle: TextIO = (gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz")
                      else Path(path).open("r", encoding="utf-8"))
    with handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield record_from_dict(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SyntheticAisError(f"{path.name}: Zeile {number} ist kein JSON ({exc}).") from None
            except AisLogError as exc:
                raise SyntheticAisError(f"{path.name}: Zeile {number}: {exc}") from None


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic S-AIS history for module 6 (plumbing test, no market).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_PATH, help="output .jsonl.gz")
    parser.add_argument("--seed", type=int, default=DEFAULT_SPEC.seed)
    parser.add_argument("--vessels", type=int, default=DEFAULT_SPEC.n_vessels)
    parser.add_argument("--days", type=int, default=DEFAULT_SPEC.duration_days)
    parser.add_argument("--step-s", type=int, default=DEFAULT_SPEC.step_s, help="report interval (event time)")
    parser.add_argument("--routing", choices=ROUTINGS, default=DEFAULT_SPEC.routing)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        spec = SyntheticAisSpec(seed=args.seed, n_vessels=args.vessels, duration_days=args.days, step_s=args.step_s,
                                routing=args.routing)
        result = generate(spec, args.out)
    except (SyntheticAisError, OSError) as exc:
        logger.error("❌ Generierung abgebrochen: %s", exc)
        return EXIT_INPUT
    for anomaly in result.anomalies:
        print(f"{anomaly.anomaly_id:9s} {anomaly.kind:17s} MMSI {anomaly.mmsi} {anomaly.start_utc.isoformat()} "
              f"{anomaly.latitude:7.2f}°/{anomaly.longitude:8.2f}°")
    print(f"# {result.positions} Positionen + {result.statics} Stammdaten → {result.path} ({result.seconds:.1f} s)")
    return EXIT_OK


__all__ = [
    "ANOMALY_KINDS", "DEFAULT_OUTPUT_PATH", "DEFAULT_SPEC", "GENERATOR_VERSION", "KIND_PIVOT", "KIND_SLOW_STEAMING",
    "ROUTINGS", "GenerationResult", "InjectedAnomaly", "Polyline", "SyntheticAisError", "SyntheticAisSpec",
    "SyntheticManifest", "build_fleet", "build_schedule", "destination_points", "generate", "iter_records",
    "load_manifest", "manifest_path_for", "plan_anomalies", "plan_speed", "verify_data_file",
]


if __name__ == "__main__":
    sys.exit(main())
