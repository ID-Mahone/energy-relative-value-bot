"""Weather forecast delta engine: archived ECMWF / GFS model runs → NW-Europe temperature & wind → run-to-run shift.

Alt-data module 2 (branch ``feature/agsi-weather-delta-engine``, DOCUMENTATION.md §4p). Data + feature layer only: no
price or return is read here. The combined signal with gas storage lives in ``src.analysis.weather_storage_alpha``.

Question the layer answers
--------------------------
How much colder or warmer did the newest model run make *next week* than the run of the day before? For run date *t*
(00 UTC initialisation) and the local (Europe/Berlin) calendar day ``V = t + LOOKAHEAD_DAYS`` (7):

    Δ_t = F_t(V) − F_{t−1}(V)        F_r(V) = NW-Europe weighted daily mean 2 m temperature of run r for day V

``F_t(V)`` has a lead of 7 days, ``F_{t−1}(V)`` of 8 days - the *same* valid day seen by two consecutive runs (a model
shift, not a seasonal change). Δ < 0: the models turned colder for next week. The same is computed for the 100 m wind
speed (report only).

Why single runs (data finding 2026-09-30, before any price contact)
-------------------------------------------------------------------
Open-Meteo's *Previous Runs API* serves forecasts only up to ``_previous_day7`` (lead ≤ 7 days) - the lead-8 value of
``F_{t−1}(t+7)`` does not exist there. The *Single Runs API* archives complete model runs (``run=YYYY-MM-DDT00:00``,
full horizon): ECMWF IFS HRES 9 km from 2024-03-14, every other model (incl. GFS) only from 2026-04-02. ECMWF is
therefore the only model with an exact historical Δ over ≈ 2.5 years; GFS is stored from 2026-04-02 on (diagnostics and
the forward test). ``daily`` aggregates are refused for 00 UTC runs in a non-UTC time zone, so the layer requests hourly
UTC values and aggregates complete Europe/Berlin days itself.

Registered points and weights (``FORECAST_POINTS`` / ``COUNTRY_WEIGHTS``, fixed 2026-09-30 before any contact of a
forecast with prices or returns)
-----------------------------------------------------------------------------------------------------------------------
NW-Europe gas-demand block around the TTF hub: DE, GB, NL, FR, BE. Country weight = annual natural-gas consumption in
bcm (2024, rounded; "List of countries by natural gas consumption", Wikipedia, citing the Energy Institute Statistical
Review / CIA World Factbook; accessed 2026-09-30) - DE 78, GB 63, NL 32, FR 31, BE 14. Within a country the points are
weighted by metropolitan population (millions, as in ``weather_fetcher``). Six points keep the free API budget at six
calls per run (Open-Meteo counts every location as one call). A day value exists only if **every** point is present
(no silent re-weighting). Weights are never fitted.

Causal timing
-------------
``run_init_utc`` = run date 00:00 UTC; ``run_available_utc`` = init + ``AVAILABILITY_LAG`` (10 h - the ECMWF 00 UTC
HRES run is disseminated by ≈ 06:40 UTC and in the open data by ≈ 08:00 UTC; GFS 00 UTC by ≈ 05:00 UTC). A consumer
may use Δ_t only strictly after ``run_available_utc`` of run t (``delta_available_utc``). The 12 UTC runs are ignored.

Vintage
-------
The archive is Open-Meteo's copy of the operational runs; raw answers are cached gzip-compressed in ``raw/<model>/``
(gitignored) and pin the vintage. A forward (live) test uses the same code: ``--snapshot`` fetches the newest available
00 UTC runs into the same cache.

Storage
-------
``data/fundamental/weather_forecast/runs_daily.parquet`` (long: model, run_date, valid_date, lead_days, per-point,
per-country and NW-Europe temperature / wind) and ``delta_daily.parquet`` (model, run_date, Δ temperature / wind for
the look-ahead day, availability) - gitignored, reproducible from the raw cache; ``manifest.json`` versioned.

Usage::

    python3 -m src.data.weather_forecast_delta --download-only --models ecmwf --time-budget 160   # resumable
    python3 -m src.data.weather_forecast_delta --build                                           # raw → parquet
    python3 -m src.data.weather_forecast_delta --verify                                          # offline
    python3 -m src.data.weather_forecast_delta --snapshot                                        # live: newest runs

    from src.data.weather_forecast_delta import load_delta
    delta = load_delta("ecmwf")          # index run_date; delta_temp_c, delta_available_utc, …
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

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Constants and registry
# ---------------------------------------------------------------------------------------------------------------------
FORECAST_DIR: Final[Path] = DATA_DIR / "fundamental" / "weather_forecast"
RAW_DIR_NAME: Final[str] = "raw"
MANIFEST_NAME: Final[str] = "manifest.json"
RUNS_FILE: Final[str] = "runs_daily.parquet"
DELTA_FILE: Final[str] = "delta_daily.parquet"
MANIFEST_SCHEMA_VERSION: Final[int] = 1

SINGLE_RUNS_URL: Final[str] = "https://single-runs-api.open-meteo.com/v1/forecast"
VARIABLES: Final[tuple[str, ...]] = ("temperature_2m", "wind_speed_100m")
UNITS: Final[dict[str, str]] = {"temperature_2m": "°C", "wind_speed_100m": "km/h"}
SHORT: Final[dict[str, str]] = {"temperature_2m": "temp_c", "wind_speed_100m": "wind_kmh"}
LOCAL_TZ: Final[str] = "Europe/Berlin"
RUN_HOUR_UTC: Final[int] = 0
LOOKAHEAD_DAYS: Final[int] = 7
REQUEST_FORECAST_DAYS: Final[int] = 10                           # 240 hourly values from the 00 UTC initialisation
AVAILABILITY_LAG: Final[pd.Timedelta] = pd.Timedelta(hours=10)
HARD_BOUNDS: Final[dict[str, tuple[float, float]]] = {"temperature_2m": (-60.0, 60.0), "wind_speed_100m": (0.0, 400.0)}
MAX_POINT_OFFSET_DEG: Final[float] = 0.5
HTTP_TIMEOUT_S: Final[float] = 120.0
DEFAULT_PACE_S: Final[float] = 5.0                               # 6 calls per request → ≤ 4 320 calls/h (< 5 000)
DEFAULT_LAST_RUN: Final[str] = "2026-09-30"
USER_AGENT: Final[str] = "energy-relative-value-bot/research (weather_forecast_delta)"


class ForecastDataError(ValueError):
    """A raw answer or a stored frame violates the data contract."""


class ForecastFetchError(RuntimeError):
    """Transport failure after all retries, or the daily API quota is exhausted."""


class ForecastRunRefused(ForecastFetchError):
    """The archive refused one run with a non-retryable status (e.g. the run is not archived) - recorded, skipped."""


@dataclass(frozen=True, slots=True)
class ForecastModel:
    """One archived NWP model.

    Attributes:
        key: Short key used in files and frames.
        api_model: Open-Meteo ``models`` identifier.
        label: Human-readable name.
        first_run: First 00 UTC run in the Single Runs archive (checked 2026-09-30).
        horizon_hours: Hourly values requested (lead 0 … horizon_hours − 1).
    """

    key: str
    api_model: str
    label: str
    first_run: str
    horizon_hours: int = 24 * REQUEST_FORECAST_DAYS


MODELS: Final[dict[str, ForecastModel]] = {
    "ecmwf": ForecastModel("ecmwf", "ecmwf_ifs", "ECMWF IFS HRES 9 km (00 UTC)", "2024-03-14"),
    "gfs": ForecastModel("gfs", "gfs_global", "NCEP GFS global (00 UTC)", "2026-04-02"),
}
PRIMARY_MODEL: Final[str] = "ecmwf"


@dataclass(frozen=True, slots=True)
class ForecastPoint:
    """One registered location (``weight`` = metropolitan population in millions, within its country)."""

    key: str
    country: str
    name: str
    latitude: float
    longitude: float
    weight: float

    def __post_init__(self) -> None:
        if not (-90 <= self.latitude <= 90 and -180 <= self.longitude <= 180) or self.weight <= 0:
            raise ValueError(f"{self.key}: ungültige Koordinaten/Gewichte.")


# Registered 2026-09-30 before any contact of a forecast with prices or returns (module docstring).
COUNTRY_WEIGHTS: Final[dict[str, float]] = {"DE": 78.0, "GB": 63.0, "NL": 32.0, "FR": 31.0, "BE": 14.0}
COUNTRY_WEIGHT_SOURCE: Final[str] = ("annual natural-gas consumption, bcm, 2024, rounded - Wikipedia 'List of countries "
                                     "by natural gas consumption' (Energy Institute / CIA World Factbook), accessed "
                                     "2026-09-30")
FORECAST_POINTS: Final[tuple[ForecastPoint, ...]] = (
    ForecastPoint("DE_rhine_ruhr", "DE", "Rhine-Ruhr", 51.46, 7.01, 10.0),
    ForecastPoint("DE_berlin", "DE", "Berlin", 52.52, 13.40, 4.5),
    ForecastPoint("GB_london", "GB", "London", 51.51, -0.13, 9.0),
    ForecastPoint("NL_amsterdam", "NL", "Amsterdam", 52.37, 4.90, 2.5),
    ForecastPoint("FR_paris", "FR", "Paris", 48.86, 2.35, 12.5),
    ForecastPoint("BE_brussels", "BE", "Brussels", 50.85, 4.35, 2.1),
)


def _validate_registry() -> None:
    keys = [p.key for p in FORECAST_POINTS]
    if len(keys) != len(set(keys)):
        raise ValueError("FORECAST_POINTS: Schlüssel doppelt.")
    if {p.country for p in FORECAST_POINTS} != set(COUNTRY_WEIGHTS):
        raise ValueError("FORECAST_POINTS deckt nicht genau die Länder von COUNTRY_WEIGHTS.")
    if any(w <= 0 for w in COUNTRY_WEIGHTS.values()):
        raise ValueError("COUNTRY_WEIGHTS: Gewichte > 0 verlangt.")
    if PRIMARY_MODEL not in MODELS:
        raise ValueError("PRIMARY_MODEL fehlt in MODELS.")


_validate_registry()


def country_point_weights() -> dict[str, dict[str, float]]:
    """``{country: {point key: normalised weight}}`` (weights sum to 1 per country)."""
    out: dict[str, dict[str, float]] = {}
    for country in COUNTRY_WEIGHTS:
        points = [p for p in FORECAST_POINTS if p.country == country]
        total = sum(p.weight for p in points)
        out[country] = {p.key: p.weight / total for p in points}
    return out


def nwe_point_weights() -> dict[str, float]:
    """Effective weight of every point in the NW-Europe mean (country share × within-country share; sums to 1)."""
    total = sum(COUNTRY_WEIGHTS.values())
    within = country_point_weights()
    return {key: COUNTRY_WEIGHTS[c] / total * w for c, points in within.items() for key, w in points.items()}


# ---------------------------------------------------------------------------------------------------------------------
# Run calendar and timing
# ---------------------------------------------------------------------------------------------------------------------
def _day(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.normalize()


def run_dates(model: str, first_run: object | None = None, last_run: object = DEFAULT_LAST_RUN) -> pd.DatetimeIndex:
    """00 UTC run dates of ``model`` in [max(first_run, archive start), last_run]."""
    spec = MODELS[model]
    first = max(_day(first_run) if first_run is not None else _day(spec.first_run), _day(spec.first_run))
    return pd.date_range(first, _day(last_run), freq="D", name="run_date")


def run_init_utc(run_date: object) -> pd.Timestamp:
    """Initialisation instant (UTC) of the 00 UTC run of ``run_date``."""
    return _day(run_date).tz_localize("UTC") + pd.Timedelta(hours=RUN_HOUR_UTC)


def run_available_utc(run_date: object) -> pd.Timestamp:
    """Earliest instant at which the run may be used (init + ``AVAILABILITY_LAG``)."""
    return run_init_utc(run_date) + AVAILABILITY_LAG


def latest_available_run(now_utc: object | None = None) -> pd.Timestamp:
    """Newest run date whose ``run_available_utc`` lies at or before ``now_utc``."""
    now = pd.Timestamp(now_utc) if now_utc is not None else pd.Timestamp.now(tz="UTC")
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    candidate = now.tz_localize(None).normalize()
    return candidate if run_available_utc(candidate) <= now else candidate - pd.Timedelta(days=1)


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
Getter = Callable[[str, Mapping[str, Any]], tuple[int, bytes]]
Sleeper = Callable[[float], None]
Clock = Callable[[], float]


def _requests_get(url: str, params: Mapping[str, Any]) -> tuple[int, bytes]:
    response = requests.get(url, params=dict(params), timeout=HTTP_TIMEOUT_S, headers={"User-Agent": USER_AGENT})
    return response.status_code, response.content


def request_params(model: str, run_date: object) -> dict[str, Any]:
    """Query of one run for all registered points (registry order, hourly UTC values)."""
    spec = MODELS[model]
    return {
        "latitude": ",".join(f"{p.latitude:.2f}" for p in FORECAST_POINTS),
        "longitude": ",".join(f"{p.longitude:.2f}" for p in FORECAST_POINTS),
        "hourly": ",".join(VARIABLES), "models": spec.api_model, "timezone": "GMT",
        "run": f"{_day(run_date):%Y-%m-%d}T{RUN_HOUR_UTC:02d}:00",
        "forecast_days": spec.horizon_hours // 24,
    }


def _reason(body: bytes) -> str:
    try:
        return str(json.loads(body.decode("utf-8")).get("reason", ""))
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
        return ""


def fetch_run(model: str, run_date: object, *, getter: Getter = _requests_get, sleeper: Sleeper = time.sleep,
              attempts: int = 6, backoff_s: float = 5.0, minute_wait_s: float = 65.0,
              hour_wait_s: float = 3660.0) -> bytes:
    """Raw JSON answer of one run; retries on timeouts, 5xx and minutely/hourly rate limits.

    Raises:
        ForecastRunRefused: a non-retryable status (4xx other than 429).
        ForecastFetchError: daily quota or retries exhausted.
    """
    params = request_params(model, run_date)
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            status, body = getter(SINGLE_RUNS_URL, params)
        except (requests.Timeout, requests.ConnectionError) as exc:
            status, body = -1, b""
            last_error = f"{type(exc).__name__}: {exc}"
        if status == 200:
            try:
                json.loads(body.decode("utf-8"))
                return body
            except (UnicodeDecodeError, json.JSONDecodeError):
                status, last_error = -1, f"HTTP 200 ohne gültiges JSON ({len(body)} Bytes, abgeschnitten?)"
        wait = backoff_s * 2 ** (attempt - 1)
        if status == 429:
            reason = _reason(body)
            last_error = f"HTTP 429 {reason}".strip()
            if "daily" in reason.lower():
                raise ForecastFetchError(f"{model} {params['run']}: Tageskontingent erschöpft ({reason}).")
            wait = hour_wait_s if "hourly" in reason.lower() else minute_wait_s
        elif status >= 0:
            last_error = f"HTTP {status} {_reason(body)}".strip()
            if status < 500:
                raise ForecastRunRefused(f"{model} {params['run']}: {last_error} (nicht wiederholbar)")
        if attempt < attempts:
            logger.warning("%s %s: %s - Versuch %d/%d, warte %.0f s", model, params["run"], last_error, attempt,
                           attempts, wait)
            sleeper(wait)
    raise ForecastFetchError(f"{model} {params['run']}: {last_error} nach {attempts} Versuchen")


# ---------------------------------------------------------------------------------------------------------------------
# Raw cache
# ---------------------------------------------------------------------------------------------------------------------
def raw_path(model: str, run_date: object, directory: Path = FORECAST_DIR) -> Path:
    """Cache file of one run."""
    return directory / RAW_DIR_NAME / model / f"{_day(run_date):%Y-%m-%d}T{RUN_HOUR_UTC:02d}.json.gz"


def failures_path(directory: Path = FORECAST_DIR) -> Path:
    """JSON ledger of runs the archive refused (non-retryable 4xx) - they stay missing, never invented."""
    return directory / RAW_DIR_NAME / "failed_runs.json"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def read_failures(directory: Path = FORECAST_DIR) -> dict[str, dict[str, str]]:
    """``{model: {run date: reason}}`` of refused runs."""
    path = failures_path(directory)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _record_failure(model: str, run_date: pd.Timestamp, reason: str, directory: Path) -> None:
    ledger = read_failures(directory)
    ledger.setdefault(model, {})[f"{run_date:%Y-%m-%d}"] = reason
    _atomic_write_bytes(failures_path(directory), (json.dumps(ledger, indent=1, sort_keys=True) + "\n").encode())


def download_runs(model: str, first_run: object | None = None, last_run: object = DEFAULT_LAST_RUN, *,
                  directory: Path = FORECAST_DIR, refresh: bool = False, pace_s: float = DEFAULT_PACE_S,
                  time_budget_s: float | None = None, getter: Getter = _requests_get, sleeper: Sleeper = time.sleep,
                  clock: Clock = time.monotonic, retry_failed: bool = False) -> dict[str, int]:
    """Fill the raw cache (resumable); every answer is parsed before it is cached.

    A non-retryable refusal of one run (e.g. a run missing in the archive) is recorded in the failure ledger and the
    download continues; the daily quota stops it (``ForecastFetchError``). ``time_budget_s`` stops cleanly before the
    next request once exceeded.

    Returns:
        Counts ``cached`` / ``downloaded`` / ``failed`` / ``skipped_failed`` / ``pending`` (not reached in the budget).
    """
    counts = {"cached": 0, "downloaded": 0, "failed": 0, "skipped_failed": 0, "pending": 0}
    known_failures = read_failures(directory).get(model, {})
    start = clock()
    need_pause = False
    dates = run_dates(model, first_run, last_run)
    for i, run_date in enumerate(dates):
        path = raw_path(model, run_date, directory)
        if path.exists() and not refresh:
            counts["cached"] += 1
            continue
        if f"{run_date:%Y-%m-%d}" in known_failures and not retry_failed:
            counts["skipped_failed"] += 1
            continue
        if time_budget_s is not None and clock() - start > time_budget_s:
            counts["pending"] = len(dates) - i
            break
        if need_pause and pace_s > 0:
            sleeper(pace_s)
        need_pause = True
        try:
            body = fetch_run(model, run_date, getter=getter, sleeper=sleeper)
        except ForecastRunRefused as exc:
            _record_failure(model, run_date, str(exc), directory)
            counts["failed"] += 1
            logger.warning("⚠️  %s", exc)
            continue
        parse_run(body, model, run_date)
        _atomic_write_bytes(path, gzip.compress(body, mtime=0))
        counts["downloaded"] += 1
    return counts


def read_raw(model: str, run_date: object, directory: Path = FORECAST_DIR) -> bytes | None:
    """Cached raw answer of one run, ``None`` if not cached."""
    path = raw_path(model, run_date, directory)
    return gzip.decompress(path.read_bytes()) if path.exists() else None


# ---------------------------------------------------------------------------------------------------------------------
# Parsing (pure)
# ---------------------------------------------------------------------------------------------------------------------
def parse_run(body: bytes, model: str, run_date: object) -> pd.DataFrame:
    """Hourly values of one run: index ``valid_utc`` (tz-aware, lead 0 … horizon − 1), columns (point, variable).

    Raises:
        ForecastDataError: error answer, wrong number/order of locations, time zone, units, time axis or bounds.
    """
    spec = MODELS[model]
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ForecastDataError(f"{model} {_day(run_date):%Y-%m-%d}: keine JSON-Antwort ({exc}).") from exc
    if isinstance(payload, dict):
        if payload.get("error"):
            raise ForecastDataError(f"{model} {_day(run_date):%Y-%m-%d}: Fehlerantwort {payload!r:.200}.")
        payload = [payload]
    if not isinstance(payload, list) or len(payload) != len(FORECAST_POINTS):
        raise ForecastDataError(f"{model}: {len(payload) if isinstance(payload, list) else '?'} Orte statt "
                                f"{len(FORECAST_POINTS)}.")
    init = run_init_utc(run_date)
    expected = pd.date_range(init, periods=spec.horizon_hours, freq="h")
    columns: dict[tuple[str, str], np.ndarray] = {}
    for point, answer in zip(FORECAST_POINTS, payload, strict=True):
        if not isinstance(answer, dict) or answer.get("error"):
            raise ForecastDataError(f"{model} {point.key}: Fehlerantwort.")
        if answer.get("timezone") != "GMT" or int(answer.get("utc_offset_seconds", -1)) != 0:
            raise ForecastDataError(f"{model} {point.key}: Zeitzone {answer.get('timezone')!r} statt GMT.")
        if abs(float(answer.get("latitude", np.nan)) - point.latitude) > MAX_POINT_OFFSET_DEG or \
                abs(float(answer.get("longitude", np.nan)) - point.longitude) > MAX_POINT_OFFSET_DEG:
            raise ForecastDataError(f"{model} {point.key}: Gitterpunkt {answer.get('latitude')}/"
                                    f"{answer.get('longitude')} weicht > {MAX_POINT_OFFSET_DEG}° ab (Reihenfolge?).")
        units = answer.get("hourly_units", {})
        hourly = answer.get("hourly", {})
        times = hourly.get("time")
        if not isinstance(times, list):
            raise ForecastDataError(f"{model} {point.key}: hourly.time fehlt.")
        index = pd.DatetimeIndex(pd.to_datetime(times, format="%Y-%m-%dT%H:%M")).tz_localize("UTC")
        if not index.equals(expected):
            raise ForecastDataError(f"{model} {point.key}: Zeitachse ≠ Lauf {init:%Y-%m-%d %H} UTC + 0 … "
                                    f"{spec.horizon_hours - 1} h.")
        for variable in VARIABLES:
            if units.get(variable) != UNITS[variable]:
                raise ForecastDataError(f"{model} {point.key}: Einheit {variable} = {units.get(variable)!r}.")
            values = hourly.get(variable)
            if not isinstance(values, list) or len(values) != len(times):
                raise ForecastDataError(f"{model} {point.key}: {variable} fehlt oder falsche Länge.")
            array = np.array([np.nan if v is None else float(v) for v in values], dtype=float)
            lo, hi = HARD_BOUNDS[variable]
            finite = array[np.isfinite(array)]
            if ((finite < lo) | (finite > hi)).any():
                raise ForecastDataError(f"{model} {point.key}: {variable} außerhalb [{lo}, {hi}].")
            columns[(point.key, variable)] = array
    frame = pd.DataFrame(columns, index=expected.rename("valid_utc"))
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["point", "variable"])
    return frame


def local_hours_per_day(days: pd.DatetimeIndex, tz: str = LOCAL_TZ) -> np.ndarray:
    """Number of hours of each local calendar day (23 / 24 / 25 across DST switches)."""
    start = pd.DatetimeIndex(days).tz_localize(tz)
    end = (pd.DatetimeIndex(days) + pd.Timedelta(days=1)).tz_localize(tz)
    return ((end.tz_convert("UTC") - start.tz_convert("UTC")) / pd.Timedelta(hours=1)).to_numpy().astype(int)


def local_daily_means(hourly: pd.DataFrame, tz: str = LOCAL_TZ) -> pd.DataFrame:
    """Mean of every **complete** local calendar day (23/24/25 hourly values, all finite), per column.

    Incomplete days (the run's first and last local day, or any NaN hour) are NaN - never a partial mean.
    """
    local = pd.DatetimeIndex(hourly.index).tz_convert(tz)
    days = local.tz_localize(None).normalize()
    grouped = hourly.groupby(days)
    means = grouped.mean()
    counts = grouped.count()
    unique_days = pd.DatetimeIndex(means.index)
    expected = local_hours_per_day(unique_days, tz)
    complete = counts.to_numpy() == expected[:, None]
    out = means.where(complete)
    out.index = unique_days.rename("valid_date")
    return out


def run_daily_frame(hourly: pd.DataFrame, model: str, run_date: object) -> pd.DataFrame:
    """One row per complete local valid day of a run: per-point, per-country and NW-Europe temperature / wind."""
    daily = local_daily_means(hourly)
    run_day = _day(run_date)
    rows = pd.DataFrame(index=daily.index)
    rows["model"] = model
    rows["run_date"] = run_day
    rows["lead_days"] = (pd.DatetimeIndex(daily.index) - run_day).days
    rows["run_available_utc"] = run_available_utc(run_day)
    within = country_point_weights()
    total = sum(COUNTRY_WEIGHTS.values())
    for variable in VARIABLES:
        short = SHORT[variable]
        nwe = np.zeros(len(daily))
        for country, points in within.items():
            country_value = np.zeros(len(daily))
            for key, w in points.items():
                values = daily[(key, variable)].to_numpy(dtype=float)
                rows[f"{key}_{short}"] = values
                country_value = country_value + w * values
            rows[f"{country}_{short}"] = country_value
            nwe = nwe + COUNTRY_WEIGHTS[country] / total * country_value
        rows[f"nwe_{short}"] = nwe                                       # NaN if any point is NaN (NaN propagates)
    return rows.reset_index()


# ---------------------------------------------------------------------------------------------------------------------
# Forecast delta (pure)
# ---------------------------------------------------------------------------------------------------------------------
def delta_frame(runs: pd.DataFrame, model: str, lookahead_days: int = LOOKAHEAD_DAYS) -> pd.DataFrame:
    """Run-to-run shift of the look-ahead day: Δ_t = F_t(t + L) − F_{t−1}(t + L) for every run date t of ``model``.

    Returns:
        Index ``run_date``; ``valid_date`` (= t + L), ``f_new_*`` (lead L), ``f_prev_*`` (lead L + 1), ``delta_*`` for
        NW-Europe temperature and wind and per country temperature, ``delta_available_utc`` (= availability of run t),
        ``prev_run_present``. A missing run or incomplete day gives NaN - never a substitute.
    """
    sub = runs[runs["model"] == model]
    if sub.empty:
        raise ForecastDataError(f"Keine Läufe für Modell {model!r}.")
    value_cols = [f"nwe_{s}" for s in SHORT.values()] + [f"{c}_temp_c" for c in COUNTRY_WEIGHTS]
    keyed = sub.set_index(["run_date", "valid_date"])[value_cols]
    if keyed.index.has_duplicates:
        raise ForecastDataError(f"{model}: doppelte (run_date, valid_date).")
    run_list = pd.DatetimeIndex(sorted(sub["run_date"].unique()))
    grid = pd.date_range(run_list.min(), run_list.max(), freq="D", name="run_date")
    lead = pd.Timedelta(days=lookahead_days)
    one = pd.Timedelta(days=1)
    new_idx = pd.MultiIndex.from_arrays([grid, grid + lead])
    prev_idx = pd.MultiIndex.from_arrays([grid - one, grid + lead])
    new = keyed.reindex(new_idx).to_numpy(dtype=float)
    prev = keyed.reindex(prev_idx).to_numpy(dtype=float)
    out = pd.DataFrame(index=grid)
    out["model"] = model
    out["valid_date"] = grid + lead
    for j, col in enumerate(value_cols):
        name = col.replace("nwe_", "")
        prefix = "" if col.startswith("nwe_") else col.split("_")[0] + "_"
        label = name if col.startswith("nwe_") else "temp_c"
        out[f"f_new_{prefix}{label}"] = new[:, j]
        out[f"f_prev_{prefix}{label}"] = prev[:, j]
        out[f"delta_{prefix}{label}"] = new[:, j] - prev[:, j]
    out["run_present"] = grid.isin(run_list)
    out["prev_run_present"] = (grid - one).isin(run_list)
    out["delta_available_utc"] = pd.DatetimeIndex([run_available_utc(d) for d in grid])
    return out


def validate_delta_frame(frame: pd.DataFrame, lookahead_days: int = LOOKAHEAD_DAYS) -> None:
    """Timing and arithmetic contract of a delta frame.

    Raises:
        ForecastDataError: on the first violation.
    """
    required = {"model", "valid_date", "f_new_temp_c", "f_prev_temp_c", "delta_temp_c", "delta_wind_kmh",
                "delta_available_utc", "run_present", "prev_run_present"}
    if missing := required - set(frame.columns):
        raise ForecastDataError(f"Delta-Tabelle ohne {sorted(missing)}.")
    idx = pd.DatetimeIndex(frame.index)
    if not idx.is_monotonic_increasing or idx.has_duplicates:
        raise ForecastDataError("Delta-Tabelle: run_date nicht streng aufsteigend.")
    if not (pd.DatetimeIndex(frame["valid_date"]) - idx == pd.Timedelta(days=lookahead_days)).all():
        raise ForecastDataError(f"Delta-Tabelle: valid_date ≠ run_date + {lookahead_days} d.")
    expected = pd.DatetimeIndex([run_available_utc(d) for d in idx])
    if not pd.DatetimeIndex(frame["delta_available_utc"]).equals(expected):
        raise ForecastDataError("Delta-Tabelle: delta_available_utc ≠ Lauf-Init + AVAILABILITY_LAG.")
    lhs = frame["delta_temp_c"].to_numpy(dtype=float)
    rhs = frame["f_new_temp_c"].to_numpy(dtype=float) - frame["f_prev_temp_c"].to_numpy(dtype=float)
    both = np.isfinite(lhs) | np.isfinite(rhs)
    if not np.allclose(lhs[both], rhs[both], atol=1e-9, equal_nan=True):
        raise ForecastDataError("Delta-Tabelle: delta ≠ f_new − f_prev.")
    present = frame["run_present"].to_numpy(dtype=bool) & frame["prev_run_present"].to_numpy(dtype=bool)
    if np.isfinite(lhs[~present]).any():
        raise ForecastDataError("Delta-Tabelle: Delta ohne beide Läufe.")


def delta_asof(frame: pd.DataFrame, decision_utc: pd.DatetimeIndex | pd.Series, *, local_tz: str = LOCAL_TZ
               ) -> pd.DataFrame:
    """Δ of the run of each decision's **local calendar day**, only if that run was available strictly before it.

    A decision before the run's availability (or on a day without a run) gets NaN - never the previous day's Δ.
    """
    times = pd.DatetimeIndex(pd.to_datetime(decision_utc, utc=True))
    days = times.tz_convert(local_tz).tz_localize(None).normalize()
    rows = frame.reindex(days)
    avail = pd.DatetimeIndex(rows["delta_available_utc"])
    usable = np.asarray(avail < times) & np.asarray(pd.notna(avail))
    out = rows.reset_index(drop=True).copy()
    out.insert(0, "run_date", days)
    value_cols = [c for c in out.columns if c.startswith(("delta_", "f_new_", "f_prev_")) and c != "delta_available_utc"]
    out.loc[~usable, value_cols] = np.nan
    out["usable"] = usable
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_sha256(frame: pd.DataFrame) -> str:
    """Encoding-independent content hash of a long table (index ignored; sorted columns, fixed float format,
    tz → naive UTC)."""
    out = frame.reset_index(drop=True)
    for column in out.columns:
        if isinstance(out[column].dtype, pd.DatetimeTZDtype):
            out[column] = out[column].dt.tz_convert("UTC").dt.tz_localize(None)
    out = out.reindex(sorted(out.columns), axis=1)
    payload = out.to_csv(index=False, float_format="%.6f", date_format="%Y-%m-%dT%H:%M:%S")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _save_parquet(frame: pd.DataFrame, path: Path) -> str:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    data = buffer.getvalue()
    _atomic_write_bytes(path, data)
    return _sha256_bytes(data)


def _library_versions() -> dict[str, str]:
    import pyarrow
    return {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__,
            "requests": requests.__version__}


def build_runs_frame(models: Sequence[str] = tuple(MODELS), last_run: object = DEFAULT_LAST_RUN, *,
                     directory: Path = FORECAST_DIR) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    """Long table of every cached run (no network) and the raw SHA-256 per run."""
    frames, raw_sha = [], {}
    for model in models:
        raw_sha[model] = {}
        for run_date in run_dates(model, None, last_run):
            body = read_raw(model, run_date, directory)
            if body is None:
                continue
            raw_sha[model][f"{run_date:%Y-%m-%d}"] = _sha256_bytes(body)
            frames.append(run_daily_frame(parse_run(body, model, run_date), model, run_date))
    if not frames:
        raise ForecastDataError(f"Kein Lauf im Raw-Cache {directory / RAW_DIR_NAME}.")
    runs = pd.concat(frames, ignore_index=True).sort_values(["model", "run_date", "valid_date"], kind="stable")
    return runs.reset_index(drop=True), raw_sha


def coverage_report(runs: pd.DataFrame, deltas: Mapping[str, pd.DataFrame], last_run: object,
                    failures: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
    """Runs expected / cached / refused and Δ availability per model (no price contact)."""
    report: dict[str, Any] = {}
    for model, delta in deltas.items():
        expected = run_dates(model, None, last_run)
        cached = pd.DatetimeIndex(runs.loc[runs["model"] == model, "run_date"].unique())
        valid = delta["delta_temp_c"].dropna()
        report[model] = {
            "runs_expected": int(len(expected)), "runs_cached": int(len(cached)),
            "runs_missing": [f"{d:%Y-%m-%d}" for d in expected.difference(cached)][:50],
            "runs_refused": dict(failures.get(model, {})),
            "delta_days": int(len(valid)),
            "first_delta": f"{valid.index.min():%Y-%m-%d}" if not valid.empty else None,
            "last_delta": f"{valid.index.max():%Y-%m-%d}" if not valid.empty else None,
            "delta_temp_sd_c": float(valid.std(ddof=1)) if len(valid) > 1 else None,
            "share_abs_delta_gt_2c": float((valid.abs() > 2.0).mean()) if not valid.empty else None,
        }
    return report


def build_store(models: Sequence[str] = tuple(MODELS), last_run: object = DEFAULT_LAST_RUN, *,
                directory: Path = FORECAST_DIR, generated_at: datetime | None = None) -> dict[str, Any]:
    """Parquet tables + manifest from the raw cache (no network)."""
    runs, raw_sha = build_runs_frame(models, last_run, directory=directory)
    deltas = {m: delta_frame(runs, m) for m in models if (runs["model"] == m).any()}
    for frame in deltas.values():
        validate_delta_frame(frame)
    delta_all = pd.concat(deltas.values()).rename_axis("run_date").reset_index()
    delta_all = delta_all.sort_values(["model", "run_date"], kind="stable").reset_index(drop=True)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generated_at_utc": (generated_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "source": {"url": SINGLE_RUNS_URL, "variables": list(VARIABLES), "units": UNITS,
                   "models": {k: asdict(v) for k, v in MODELS.items() if k in deltas}, "run_hour_utc": RUN_HOUR_UTC,
                   "last_run": f"{_day(last_run):%Y-%m-%d}"},
        "definition": {"lookahead_days": LOOKAHEAD_DAYS, "local_tz": LOCAL_TZ,
                       "delta": "F_t(t+L) - F_(t-1)(t+L), NW-Europe weighted daily mean of complete local days"},
        "timing": {"run_available": f"init + {AVAILABILITY_LAG}"},
        "weights": {"countries": COUNTRY_WEIGHTS, "source": COUNTRY_WEIGHT_SOURCE,
                    "points": [asdict(p) for p in FORECAST_POINTS], "effective": nwe_point_weights()},
        "raw_sha256": raw_sha,
        "files": {
            RUNS_FILE: {"sha256": _save_parquet(runs, directory / RUNS_FILE), "content_sha256": content_sha256(runs)},
            DELTA_FILE: {"sha256": _save_parquet(delta_all, directory / DELTA_FILE),
                         "content_sha256": content_sha256(delta_all)},
        },
        "coverage": coverage_report(runs, deltas, last_run, read_failures(directory)),
        "library_versions": _library_versions(),
    }
    _atomic_write_bytes(directory / MANIFEST_NAME,
                        (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def read_manifest(directory: Path = FORECAST_DIR) -> dict[str, Any]:
    """Manifest of the stored tables (``ForecastDataError`` if absent)."""
    path = directory / MANIFEST_NAME
    if not path.exists():
        raise ForecastDataError(f"{path} fehlt - `python3 -m src.data.weather_forecast_delta --build`.")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_verified(name: str, directory: Path, verify_checksum: bool) -> pd.DataFrame:
    manifest = read_manifest(directory)
    path = directory / name
    entry = manifest.get("files", {}).get(name)
    if entry is None or not path.exists():
        raise ForecastDataError(f"{path}: nicht gespeichert.")
    if verify_checksum and _sha256_bytes(path.read_bytes()) != entry["sha256"]:
        raise ForecastDataError(f"{path}: SHA-256 stimmt nicht mit dem Manifest überein.")
    return pd.read_parquet(path)


def load_runs(*, directory: Path = FORECAST_DIR, verify_checksum: bool = True) -> pd.DataFrame:
    """Validated long table of all stored runs."""
    return _load_verified(RUNS_FILE, directory, verify_checksum)


def load_delta(model: str = PRIMARY_MODEL, *, directory: Path = FORECAST_DIR, verify_checksum: bool = True
               ) -> pd.DataFrame:
    """Validated Δ table of one model (index ``run_date``).

    Raises:
        ForecastDataError: unknown model, checksum mismatch or contract violation.
    """
    if model not in MODELS:
        raise ForecastDataError(f"Unbekanntes Modell {model!r}.")
    frame = _load_verified(DELTA_FILE, directory, verify_checksum)
    out = frame[frame["model"] == model].set_index("run_date").sort_index()
    if out.empty:
        raise ForecastDataError(f"Keine Delta-Zeilen für {model!r}.")
    out.index = pd.DatetimeIndex(out.index).rename("run_date")
    validate_delta_frame(out)
    return out


def verify_store(directory: Path = FORECAST_DIR) -> dict[str, Any]:
    """Checksums, content hashes and the delta contract of the stored tables (offline)."""
    manifest = read_manifest(directory)
    runs = _load_verified(RUNS_FILE, directory, True)
    delta = _load_verified(DELTA_FILE, directory, True)
    for name, frame in ((RUNS_FILE, runs), (DELTA_FILE, delta)):
        if content_sha256(frame) != manifest["files"][name]["content_sha256"]:
            raise ForecastDataError(f"{name}: Inhalts-Hash weicht ab.")
    for model in delta["model"].unique():
        load_delta(str(model), directory=directory)
    return {"models": sorted(delta["model"].unique()), "runs": int(runs.groupby("model")["run_date"].nunique().sum()),
            "coverage": manifest.get("coverage", {})}


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ECMWF/GFS single runs → NW-Europe forecast delta (T+7).")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--first-run", default=None)
    parser.add_argument("--last-run", default=DEFAULT_LAST_RUN)
    parser.add_argument("--download-only", action="store_true", help="raw cache only")
    parser.add_argument("--build", action="store_true", help="raw cache → parquet + manifest (no network)")
    parser.add_argument("--verify", action="store_true", help="checksums + schema, offline")
    parser.add_argument("--snapshot", action="store_true", help="live: fetch up to the newest available run, rebuild")
    parser.add_argument("--refresh", action="store_true", help="ignore the raw cache")
    parser.add_argument("--retry-failed", action="store_true", help="retry runs in the failure ledger")
    parser.add_argument("--pace", type=float, default=DEFAULT_PACE_S)
    parser.add_argument("--time-budget", type=float, default=None, help="seconds; stop cleanly, resume later")
    parser.add_argument("--dir", type=Path, default=FORECAST_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.verify:
            print(json.dumps(verify_store(args.dir), indent=1, ensure_ascii=False))
            return 0
        last_run = latest_available_run() if args.snapshot else _day(args.last_run)
        if not args.build:
            for model in args.models:
                counts = download_runs(model, args.first_run, last_run, directory=args.dir, refresh=args.refresh,
                                       pace_s=args.pace, time_budget_s=args.time_budget,
                                       retry_failed=args.retry_failed)
                print(json.dumps({model: counts}))
                if counts["pending"]:
                    return 0
        if args.download_only:
            return 0
        manifest = build_store(args.models, last_run, directory=args.dir)
        print(json.dumps(manifest["coverage"], indent=1))
    except (ForecastFetchError, ForecastDataError) as exc:
        logger.error("❌ %s", exc)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
