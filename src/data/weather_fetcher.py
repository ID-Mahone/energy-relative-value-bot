"""Daily 2 m air temperature per bidding zone (Open-Meteo ERA5 archive): fetch → raw cache → validate → store → load.

Built on ``feature/fundamental-power-signals`` for the multi-factor feature store (Modul A, DOCUMENTATION.md §4l).
Before this module the repository held no weather history (docs/FUNDAMENTAL_AUDIT.md §4: 90 days of one point in
``data/raw/real_weather_data.csv``, not point-in-time). Research data only - no signal, no veto.

Source
------
Open-Meteo Historical Weather API (``archive-api.open-meteo.com/v1/archive``), ``models=era5`` (ECMWF ERA5 reanalysis,
0.25°, no model mix), ``daily=temperature_2m_mean`` aggregated by Open-Meteo over the **local** calendar day of the
point's time zone (``timezone`` parameter, checked in every answer). One request per point over the whole range.

Registered points (``WEATHER_POINTS``, fixed 2026-09-29 before any temperature was laid against a price or return)
--------------------------------------------------------------------------------------------------------------------
Every bidding zone of ``power_zone_mapping.DOWNLOAD_ZONES`` gets one to three metropolitan points; the zone value is
the weight-averaged mean of its points (weights = metropolitan population in millions, rounded, public statistics,
never fitted). A zone day is valid only if **every** point of the zone has a value - no re-weighting over missing
points (that would change the composition silently).

Causal timing
-------------
The mean temperature of local day d is complete at d + 1 00:00 local; ``available_from_utc`` = that instant +
``AVAILABILITY_LAG`` (1 h, station observations are published within the hour). :func:`temperature_asof` is a strict
as-of join: a decision on day T (e.g. 17:15 CET) sees at most day T − 1.

Limitation (documented, not hidden): ERA5 is a *reanalysis* published ≈ 5 days after d and revised into the final
product; it is not the vintage a trader saw on d + 1. The value stands in for the station observations that are
public by then. For a daily, metro-weighted zone mean the reanalysis error is small against the anomalies the feature
store uses (several °C), but it is not zero - a live port must use observations (DWD, Météo-France, AEMET …).

Storage
-------
``data/fundamental/weather/points_daily.parquet`` (date × point, °C) and ``zones_daily.parquet`` (long: date, zone,
temp_c, n_points, available_from_utc) - gitignored, reproducible from the raw cache; ``manifest.json`` versioned
(SHA-256 + content hash per file, raw SHA-256 per point, request parameters, coverage, library versions). Raw answers
are cached gzip-compressed in ``raw/`` (gitignored): reruns and ``--verify`` need no network.

Rate limits
-----------
The free API weighs a request by its time range (a 15-year daily request counts as several hundred calls). The
fetcher therefore paces full-range requests (``--pace``, default 65 s), honours HTTP 429 ("Minutely"/"Hourly" limit:
wait and retry; "Daily" limit: stop with :class:`WeatherFetchError`) and resumes from the raw cache.

Usage::

    python3 -m src.data.weather_fetcher                    # download missing points, build parquet + manifest
    python3 -m src.data.weather_fetcher --download-only    # raw cache only (e.g. on a host with API quota)
    python3 -m src.data.weather_fetcher --verify           # checksums + schema of the stored files, offline

    from src.data.weather_fetcher import load_zone_temperature, temperature_asof
    de = load_zone_temperature("DE_LU")
    t = temperature_asof(de, decision_utc)                  # latest complete day strictly before each decision
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import requests

from src.config import DATA_DIR
from src.data.daily_fetcher import content_sha256 as _snapshot_content_sha256
from src.data.power_zone_mapping import DOWNLOAD_ZONES

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Constants and registry
# ---------------------------------------------------------------------------------------------------------------------
WEATHER_DIR: Final[Path] = DATA_DIR / "fundamental" / "weather"
RAW_DIR_NAME: Final[str] = "raw"
MANIFEST_NAME: Final[str] = "manifest.json"
POINTS_FILE: Final[str] = "points_daily.parquet"
ZONES_FILE: Final[str] = "zones_daily.parquet"
MANIFEST_SCHEMA_VERSION: Final[int] = 1

ARCHIVE_URL: Final[str] = "https://archive-api.open-meteo.com/v1/archive"
MODEL: Final[str] = "era5"
VARIABLE: Final[str] = "temperature_2m_mean"
UNIT: Final[str] = "°C"
DEFAULT_FIRST_DAY: Final[str] = "2012-01-01"
DEFAULT_LAST_DAY: Final[str] = "2026-09-25"
AVAILABILITY_LAG: Final[pd.Timedelta] = pd.Timedelta(hours=1)
HARD_BOUNDS_C: Final[tuple[float, float]] = (-60.0, 60.0)       # outside → contract violation
SOFT_BOUNDS_C: Final[tuple[float, float]] = (-35.0, 42.0)       # outside → warning in the report
MAX_DAY_JUMP_C: Final[float] = 20.0                              # |T(d) − T(d−1)| above → warning
HTTP_TIMEOUT_S: Final[float] = 120.0
DEFAULT_PACE_S: Final[float] = 65.0
USER_AGENT: Final[str] = "energy-relative-value-bot/research (weather_fetcher)"

ZONE_TZ: Final[dict[str, str]] = {
    "DE_LU": "Europe/Berlin", "AT": "Europe/Vienna", "FR": "Europe/Paris", "BE": "Europe/Brussels",
    "ES": "Europe/Madrid", "PT": "Europe/Lisbon", "IT_NORD": "Europe/Rome", "IT_CSUD": "Europe/Rome",
    "IT_SUD": "Europe/Rome", "FI": "Europe/Helsinki",
}


class WeatherDataError(ValueError):
    """A raw answer or a stored frame violates the data contract."""


class WeatherFetchError(RuntimeError):
    """Transport failure after all retries, or the daily API quota is exhausted."""


@dataclass(frozen=True, slots=True)
class WeatherPoint:
    """One registered grid point.

    Attributes:
        key: File-safe identifier (``<zone>_<city>``).
        zone: Bidding-zone key of ``power_zone_mapping``.
        name: City / metropolitan area.
        latitude / longitude: WGS84 degrees.
        weight: Metropolitan population in millions (rounded) - the averaging weight within the zone.
    """

    key: str
    zone: str
    name: str
    latitude: float
    longitude: float
    weight: float

    def __post_init__(self) -> None:
        if self.zone not in ZONE_TZ:
            raise ValueError(f"{self.key}: Zone {self.zone!r} ohne Zeitzone.")
        if not (-90 <= self.latitude <= 90 and -180 <= self.longitude <= 180) or self.weight <= 0:
            raise ValueError(f"{self.key}: ungültige Koordinaten/Gewichte.")

    @property
    def tz(self) -> str:
        return ZONE_TZ[self.zone]


def _p(zone: str, city: str, lat: float, lon: float, weight: float) -> WeatherPoint:
    return WeatherPoint(f"{zone}_{city}", zone, city, lat, lon, weight)


# Registered 2026-09-29 before any contact of temperature with prices or returns. Weights: metropolitan population
# (millions, rounded). Italian zones use the metro areas inside each zone; FI/BE/AT one point (small, compact demand).
WEATHER_POINTS: Final[tuple[WeatherPoint, ...]] = (
    _p("DE_LU", "rhine_ruhr", 51.46, 7.01, 10.0),
    _p("DE_LU", "berlin", 52.52, 13.40, 4.5),
    _p("DE_LU", "munich", 48.14, 11.58, 3.0),
    _p("AT", "vienna", 48.21, 16.37, 2.9),
    _p("FR", "paris", 48.86, 2.35, 12.5),
    _p("FR", "lyon", 45.76, 4.84, 2.3),
    _p("BE", "brussels", 50.85, 4.35, 2.1),
    _p("ES", "madrid", 40.42, -3.70, 6.8),
    _p("ES", "barcelona", 41.39, 2.17, 5.6),
    _p("PT", "lisbon", 38.72, -9.14, 2.9),
    _p("IT_NORD", "milan", 45.46, 9.19, 4.3),
    _p("IT_CSUD", "rome", 41.90, 12.50, 4.3),
    _p("IT_SUD", "bari", 41.12, 16.87, 1.2),
    _p("FI", "helsinki", 60.17, 24.94, 1.5),
)


def _validate_registry() -> None:
    keys = [p.key for p in WEATHER_POINTS]
    if len(keys) != len(set(keys)):
        raise ValueError("WEATHER_POINTS: Schlüssel doppelt.")
    covered = {p.zone for p in WEATHER_POINTS}
    if covered != set(DOWNLOAD_ZONES):
        raise ValueError(f"WEATHER_POINTS deckt {sorted(covered)} statt DOWNLOAD_ZONES {sorted(DOWNLOAD_ZONES)}.")


_validate_registry()


def points_of(zone: str) -> tuple[WeatherPoint, ...]:
    """Registered points of a zone (registry order)."""
    points = tuple(p for p in WEATHER_POINTS if p.zone == zone)
    if not points:
        raise WeatherDataError(f"Keine Wetterpunkte für Zone {zone!r}.")
    return points


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
Getter = Callable[[str, Mapping[str, Any]], tuple[int, bytes]]
Sleeper = Callable[[float], None]


def _requests_get(url: str, params: Mapping[str, Any]) -> tuple[int, bytes]:
    response = requests.get(url, params=dict(params), timeout=HTTP_TIMEOUT_S, headers={"User-Agent": USER_AGENT})
    return response.status_code, response.content


def request_params(point: WeatherPoint, first_day: str, last_day: str) -> dict[str, Any]:
    """Query parameters of the archive request of one point."""
    return {"latitude": point.latitude, "longitude": point.longitude, "start_date": first_day,
            "end_date": last_day, "daily": VARIABLE, "timezone": point.tz, "models": MODEL}


def _limit_reason(body: bytes) -> str:
    try:
        return str(json.loads(body.decode("utf-8")).get("reason", ""))
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
        return ""


def fetch_point(point: WeatherPoint, first_day: str, last_day: str, *, getter: Getter = _requests_get,
                sleeper: Sleeper = time.sleep, attempts: int = 6, backoff_s: float = 5.0,
                minute_wait_s: float = 65.0, hour_wait_s: float = 3660.0) -> bytes:
    """Raw JSON answer of one point; retries on timeouts, 5xx and rate limits.

    HTTP 429 with a "Minutely"/"Hourly" reason waits ``minute_wait_s`` / ``hour_wait_s`` and retries; a "Daily"
    reason stops immediately (the quota resets tomorrow).

    Raises:
        WeatherFetchError: daily quota, non-retryable status, or retries exhausted.
    """
    params = request_params(point, first_day, last_day)
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            status, body = getter(ARCHIVE_URL, params)
        except (requests.Timeout, requests.ConnectionError) as exc:
            status, body = -1, b""
            last_error = f"{type(exc).__name__}: {exc}"
        if status == 200:
            return body
        wait = backoff_s * 2 ** (attempt - 1)
        if status == 429:
            reason = _limit_reason(body)
            last_error = f"HTTP 429 {reason}".strip()
            if "daily" in reason.lower():
                raise WeatherFetchError(f"{point.key}: Tageskontingent erschöpft ({reason}).")
            wait = hour_wait_s if "hourly" in reason.lower() else minute_wait_s
        elif status >= 0:
            last_error = f"HTTP {status} {_limit_reason(body)}".strip()
            if status < 500:
                raise WeatherFetchError(f"{point.key}: {last_error} (nicht wiederholbar)")
        if attempt < attempts:
            logger.warning("%s: %s - Versuch %d/%d, warte %.0f s", point.key, last_error, attempt, attempts, wait)
            sleeper(wait)
    raise WeatherFetchError(f"{point.key}: {last_error} nach {attempts} Versuchen")


# ---------------------------------------------------------------------------------------------------------------------
# Raw cache
# ---------------------------------------------------------------------------------------------------------------------
def raw_path(point: WeatherPoint, first_day: str, last_day: str, directory: Path = WEATHER_DIR) -> Path:
    """Cache file of one point and range."""
    return directory / RAW_DIR_NAME / f"{point.key}_{first_day}_{last_day}.json.gz"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def download_points(points: Sequence[WeatherPoint] = WEATHER_POINTS, first_day: str = DEFAULT_FIRST_DAY,
                    last_day: str = DEFAULT_LAST_DAY, *, directory: Path = WEATHER_DIR, refresh: bool = False,
                    pace_s: float = DEFAULT_PACE_S, getter: Getter = _requests_get,
                    sleeper: Sleeper = time.sleep) -> dict[str, str]:
    """Fill the raw cache; returns ``{point key: "cached" | "downloaded"}``. Each answer is parsed before it is
    cached (a malformed answer never enters the cache)."""
    status: dict[str, str] = {}
    need_pause = False
    for point in points:
        path = raw_path(point, first_day, last_day, directory)
        if path.exists() and not refresh:
            status[point.key] = "cached"
            continue
        if need_pause and pace_s > 0:
            sleeper(pace_s)
        body = fetch_point(point, first_day, last_day, getter=getter, sleeper=sleeper)
        parse_answer(body, point, first_day, last_day)
        _atomic_write_bytes(path, gzip.compress(body, mtime=0))
        status[point.key] = "downloaded"
        need_pause = True
        logger.info("🌡️  %s: %s → %s gespeichert", point.key, first_day, last_day)
    return status


def read_raw(point: WeatherPoint, first_day: str, last_day: str, directory: Path = WEATHER_DIR) -> bytes:
    """Cached raw answer (``WeatherDataError`` if absent)."""
    path = raw_path(point, first_day, last_day, directory)
    if not path.exists():
        raise WeatherDataError(f"{path} fehlt - `python3 -m src.data.weather_fetcher --download-only`.")
    return gzip.decompress(path.read_bytes())


# ---------------------------------------------------------------------------------------------------------------------
# Parsing and validation (pure)
# ---------------------------------------------------------------------------------------------------------------------
def parse_answer(body: bytes, point: WeatherPoint, first_day: str, last_day: str) -> pd.Series:
    """Daily mean temperature of one point as a Series on the complete calendar [first_day, last_day] (NaN = null).

    Raises:
        WeatherDataError: error answer, wrong time zone/unit/variable, non-contiguous or incomplete dates,
            values outside ``HARD_BOUNDS_C``.
    """
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WeatherDataError(f"{point.key}: keine JSON-Antwort ({exc}).") from exc
    if not isinstance(payload, dict) or payload.get("error"):
        raise WeatherDataError(f"{point.key}: Fehlerantwort {payload!r:.200}.")
    if payload.get("timezone") != point.tz:
        raise WeatherDataError(f"{point.key}: Zeitzone {payload.get('timezone')!r} statt {point.tz!r}.")
    units = payload.get("daily_units", {})
    if units.get(VARIABLE) != UNIT or units.get("time") != "iso8601":
        raise WeatherDataError(f"{point.key}: Einheiten {units!r}.")
    daily = payload.get("daily", {})
    times, values = daily.get("time"), daily.get(VARIABLE)
    if not isinstance(times, list) or not isinstance(values, list) or len(times) != len(values):
        raise WeatherDataError(f"{point.key}: daily.time / {VARIABLE} fehlen oder ungleich lang.")
    if abs(float(payload.get("latitude", np.nan)) - point.latitude) > 0.5 or \
            abs(float(payload.get("longitude", np.nan)) - point.longitude) > 0.5:
        raise WeatherDataError(f"{point.key}: Gitterpunkt {payload.get('latitude')}/{payload.get('longitude')} "
                               f"weicht > 0.5° vom registrierten Punkt ab.")
    index = pd.DatetimeIndex(pd.to_datetime(times, format="%Y-%m-%d"), name="date")
    expected = pd.date_range(first_day, last_day, freq="D", name="date")
    if not index.equals(expected):
        raise WeatherDataError(f"{point.key}: Datumsachse nicht lückenlos {first_day} → {last_day}.")
    series = pd.Series([np.nan if v is None else float(v) for v in values], index=index, name=point.key)
    finite = series.dropna()
    lo, hi = HARD_BOUNDS_C
    if ((finite < lo) | (finite > hi)).any():
        raise WeatherDataError(f"{point.key}: Temperatur außerhalb [{lo}, {hi}] °C.")
    return series


def zone_frame(points_wide: pd.DataFrame) -> pd.DataFrame:
    """Weight-averaged zone temperature (long: ``date``, ``zone``, ``temp_c``, ``n_points``, ``available_from_utc``).

    A zone day is NaN unless every registered point of the zone has a value on that day.
    """
    rows = []
    for zone in DOWNLOAD_ZONES:
        points = points_of(zone)
        cols = [p.key for p in points]
        if missing := [c for c in cols if c not in points_wide.columns]:
            raise WeatherDataError(f"{zone}: Punkte {missing} fehlen.")
        values = points_wide[cols].to_numpy(dtype=float)
        weights = np.array([p.weight for p in points], dtype=float)
        complete = np.isfinite(values).all(axis=1)
        temp = np.where(complete, np.nansum(values * weights, axis=1) / weights.sum(), np.nan)
        days = pd.DatetimeIndex(points_wide.index)
        rows.append(pd.DataFrame({
            "date": days, "zone": zone, "temp_c": temp, "n_points": np.isfinite(values).sum(axis=1),
            "available_from_utc": availability_utc(days, ZONE_TZ[zone]),
        }))
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["zone", "date"], kind="stable").reset_index(drop=True)


def availability_utc(days: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """End of each local day (next local midnight, DST-aware) + ``AVAILABILITY_LAG``, in UTC."""
    next_midnight = (pd.DatetimeIndex(days).normalize() + pd.Timedelta(days=1)).tz_localize(tz)
    return (next_midnight + AVAILABILITY_LAG).tz_convert("UTC")


def validate_zone_frame(frame: pd.DataFrame) -> None:
    """Schema, grid and timing contract of the zone table.

    Raises:
        WeatherDataError: on the first violation.
    """
    required = {"date", "zone", "temp_c", "n_points", "available_from_utc"}
    if missing := required - set(frame.columns):
        raise WeatherDataError(f"Zonen-Tabelle ohne {sorted(missing)}.")
    if set(frame["zone"].unique()) != set(DOWNLOAD_ZONES):
        raise WeatherDataError("Zonen-Tabelle: Zonenmenge ≠ DOWNLOAD_ZONES.")
    for zone, g in frame.groupby("zone", sort=False):
        days = pd.DatetimeIndex(g["date"])
        if not days.is_monotonic_increasing or days.has_duplicates or \
                len(days) != (days[-1] - days[0]).days + 1:
            raise WeatherDataError(f"{zone}: Datumsachse nicht lückenlos.")
        expected = availability_utc(days, ZONE_TZ[str(zone)])
        if not pd.DatetimeIndex(g["available_from_utc"]).equals(expected):
            raise WeatherDataError(f"{zone}: available_from_utc ≠ Tagesende + {AVAILABILITY_LAG}.")
        n_needed = len(points_of(str(zone)))
        has = g["temp_c"].notna().to_numpy()
        if (g["n_points"].to_numpy()[has] != n_needed).any():
            raise WeatherDataError(f"{zone}: Zonenwert aus unvollständigen Punkten.")


def soft_report(points_wide: pd.DataFrame, zones: pd.DataFrame) -> dict[str, Any]:
    """Coverage and plausibility per point / zone (warnings only)."""
    lo, hi = SOFT_BOUNDS_C
    report: dict[str, Any] = {"points": {}, "zones": {}}
    for column in points_wide.columns:
        s = points_wide[column]
        valid = s.dropna()
        jumps = valid.diff().abs()
        report["points"][column] = {
            "first_valid": str(valid.index.min().date()) if not valid.empty else None,
            "last_valid": str(valid.index.max().date()) if not valid.empty else None,
            "missing_days": int(s.isna().sum()),
            "outside_soft_bounds": int(((valid < lo) | (valid > hi)).sum()),
            "day_jumps_over_limit": int((jumps > MAX_DAY_JUMP_C).sum()),
            "min_c": float(valid.min()) if not valid.empty else None,
            "max_c": float(valid.max()) if not valid.empty else None,
        }
    for zone, g in zones.groupby("zone", sort=True):
        valid = g.dropna(subset=["temp_c"])
        report["zones"][str(zone)] = {
            "first_valid": str(pd.Timestamp(valid["date"].min()).date()) if not valid.empty else None,
            "last_valid": str(pd.Timestamp(valid["date"].max()).date()) if not valid.empty else None,
            "valid_days": int(len(valid)), "mean_c": float(valid["temp_c"].mean()) if not valid.empty else None,
        }
    return report


# ---------------------------------------------------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_sha256(frame: pd.DataFrame) -> str:
    """Content hash of the snapshot pipeline (dtype-normalised); tz-aware columns are hashed as naive UTC."""
    out = frame.copy()
    for column in out.columns:
        if isinstance(out[column].dtype, pd.DatetimeTZDtype):
            out[column] = out[column].dt.tz_convert("UTC").dt.tz_localize(None)
    return _snapshot_content_sha256(out)


def _save_parquet(frame: pd.DataFrame, path: Path) -> str:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=True)
    data = buffer.getvalue()
    _atomic_write_bytes(path, data)
    return _sha256_bytes(data)


def _library_versions() -> dict[str, str]:
    import pyarrow
    return {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__,
            "requests": requests.__version__}


def build_store(first_day: str = DEFAULT_FIRST_DAY, last_day: str = DEFAULT_LAST_DAY, *,
                directory: Path = WEATHER_DIR, generated_at: datetime | None = None) -> dict[str, Any]:
    """Build both parquet files and the manifest from the raw cache (no network)."""
    series, raw_sha = [], {}
    for point in WEATHER_POINTS:
        body = read_raw(point, first_day, last_day, directory)
        raw_sha[point.key] = _sha256_bytes(body)
        series.append(parse_answer(body, point, first_day, last_day))
    points_wide = pd.concat(series, axis=1)
    zones = zone_frame(points_wide)
    validate_zone_frame(zones)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generated_at_utc": (generated_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "source": {"url": ARCHIVE_URL, "model": MODEL, "variable": VARIABLE, "unit": UNIT,
                   "first_day": first_day, "last_day": last_day},
        "timing": {"available_from": f"local day end + {AVAILABILITY_LAG}", "zone_tz": ZONE_TZ,
                   "limitation": "ERA5 reanalysis (not the d+1 vintage) - stands in for station observations"},
        "points": [asdict(p) | {"tz": p.tz} for p in WEATHER_POINTS],
        "raw_sha256": raw_sha,
        "files": {
            POINTS_FILE: {"sha256": _save_parquet(points_wide, directory / POINTS_FILE),
                          "content_sha256": content_sha256(points_wide.reset_index())},
            ZONES_FILE: {"sha256": _save_parquet(zones, directory / ZONES_FILE),
                         "content_sha256": content_sha256(zones)},
        },
        "report": soft_report(points_wide, zones),
        "library_versions": _library_versions(),
    }
    _atomic_write_bytes(directory / MANIFEST_NAME,
                        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def read_manifest(directory: Path = WEATHER_DIR) -> dict[str, Any]:
    """Manifest of the stored tables (``WeatherDataError`` if absent)."""
    path = directory / MANIFEST_NAME
    if not path.exists():
        raise WeatherDataError(f"{path} fehlt - `python3 -m src.data.weather_fetcher` ausführen.")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_verified(name: str, directory: Path, verify_checksum: bool) -> pd.DataFrame:
    manifest = read_manifest(directory)
    path = directory / name
    entry = manifest.get("files", {}).get(name)
    if entry is None or not path.exists():
        raise WeatherDataError(f"{path}: nicht gespeichert.")
    if verify_checksum and _sha256_bytes(path.read_bytes()) != entry["sha256"]:
        raise WeatherDataError(f"{path}: SHA-256 stimmt nicht mit dem Manifest überein.")
    return pd.read_parquet(path)


def load_zone_temperature(zone: str, *, directory: Path = WEATHER_DIR, as_of: object | None = None,
                          verify_checksum: bool = True) -> pd.DataFrame:
    """Validated daily zone temperature (index ``date``); ``as_of`` keeps rows with ``available_from_utc`` ≤ as_of.

    Raises:
        WeatherDataError: unknown zone, checksum mismatch or contract violation.
    """
    if zone not in ZONE_TZ:
        raise WeatherDataError(f"Unbekannte Zone {zone!r}.")
    zones = _load_verified(ZONES_FILE, directory, verify_checksum)
    validate_zone_frame(zones)
    out = zones[zones["zone"] == zone].set_index("date").sort_index()
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        out = out[pd.DatetimeIndex(out["available_from_utc"]) <= cutoff]
    return out


def temperature_asof(frame: pd.DataFrame, decision_utc: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    """Latest zone day whose ``available_from_utc`` lies **strictly before** each decision time.

    Returns:
        Frame aligned 1:1 with ``decision_utc`` (RangeIndex) with ``temp_c``, ``temp_date``, ``temp_available_utc``.
    """
    times = pd.DatetimeIndex(pd.to_datetime(decision_utc, utc=True)).as_unit("ns")
    left = pd.DataFrame({"t": times, "order": np.arange(len(times))}).sort_values("t", kind="stable")
    right = pd.DataFrame({
        "avail": pd.DatetimeIndex(frame["available_from_utc"]).as_unit("ns"),
        "temp_c": frame["temp_c"].to_numpy(dtype=float),
        "temp_date": pd.DatetimeIndex(frame.index).as_unit("ns"),
        "temp_available_utc": pd.DatetimeIndex(frame["available_from_utc"]).as_unit("ns"),
    }).sort_values("avail", kind="stable")
    merged = pd.merge_asof(left, right, left_on="t", right_on="avail", allow_exact_matches=False,
                           direction="backward")
    return merged.sort_values("order").drop(columns=["t", "order", "avail"]).reset_index(drop=True)


def verify_store(directory: Path = WEATHER_DIR) -> dict[str, Any]:
    """Checksums + schema of the stored tables (offline)."""
    points = _load_verified(POINTS_FILE, directory, True)
    zones = _load_verified(ZONES_FILE, directory, True)
    validate_zone_frame(zones)
    manifest = read_manifest(directory)
    for name, frame in ((POINTS_FILE, points), (ZONES_FILE, zones)):
        hashed = content_sha256(frame.reset_index() if name == POINTS_FILE else frame)
        if hashed != manifest["files"][name]["content_sha256"]:
            raise WeatherDataError(f"{name}: Inhalts-Hash weicht ab.")
    return {"points": list(points.columns), "zones": sorted(zones["zone"].unique()),
            "days": int(len(points)), "first": str(points.index.min().date()), "last": str(points.index.max().date())}


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Open-Meteo ERA5 daily temperature per bidding zone.")
    parser.add_argument("--first-day", default=DEFAULT_FIRST_DAY)
    parser.add_argument("--last-day", default=DEFAULT_LAST_DAY)
    parser.add_argument("--download-only", action="store_true", help="raw cache only, no parquet")
    parser.add_argument("--verify", action="store_true", help="checksums + schema, offline")
    parser.add_argument("--refresh", action="store_true", help="ignore the raw cache")
    parser.add_argument("--pace", type=float, default=DEFAULT_PACE_S, help="seconds between full-range requests")
    parser.add_argument("--dir", type=Path, default=WEATHER_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.verify:
            print(json.dumps(verify_store(args.dir), indent=2))
            return 0
        status = download_points(first_day=args.first_day, last_day=args.last_day, directory=args.dir,
                                 refresh=args.refresh, pace_s=args.pace)
        print(json.dumps(status, indent=2))
        if args.download_only:
            return 0
        manifest = build_store(args.first_day, args.last_day, directory=args.dir)
        print(json.dumps(manifest["report"]["zones"], indent=2))
    except (WeatherFetchError, WeatherDataError) as exc:
        logger.error("❌ %s", exc)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
