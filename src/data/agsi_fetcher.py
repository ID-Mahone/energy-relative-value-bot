"""AGSI+ gas storage (Gas Infrastructure Europe): DE / NL / FR / IT daily storage → Storage Tightness Index.

Alt-data module 2 (branch ``feature/agsi-weather-delta-engine``, DOCUMENTATION.md §4p). Data + feature layer only: no
price or return is read here. The combined signal with the forecast delta lives in
``src.analysis.weather_storage_alpha``.

Source
------
AGSI+ transparency platform, REST API ``https://agsi.gie.eu/api`` (GIE API documentation v007): one request per country,
calendar-year chunk and page (``size`` ≤ 300, ``last_page`` in every answer); authentication by the header ``x-key``.
The key is read **only** from the environment (``AGSI_API_KEY``), never written to the cache, the manifest or a log
message (redacted). Rate limit: 60 calls per minute per IP (the fetcher paces at ``DEFAULT_PACE_S``). An answer with
``"error"`` is refused even with HTTP 200 (the API answers a missing key that way).

Fields (per country and gas day ``gasDayStart``): ``gasInStorage`` (TWh, end of gas day), ``workingGasVolume`` (TWh),
``injection`` / ``withdrawal`` (GWh/d), ``full`` (%), ``trend``, ``status`` (C confirmed, E estimated, N no data),
``updatedAt``. The fill level used here is recomputed as 100 · gasInStorage / workingGasVolume (the reported ``full`` is
kept and cross-checked).

Causal timing
-------------
Gas day D runs 06:00 D → 06:00 D+1 (CET/CEST). AGSI+ publishes the end-of-day state of D on D+1 at 19:30 CET with an
update at 23:00 CET for delayed SSO submissions. ``available_from_utc`` = D+1 23:00 Europe/Brussels (the later, complete
publication; DST-aware). :func:`storage_asof` is a strict as-of join with a staleness limit - a decision on day T (e.g.
16:30) sees gas day T−2 at the latest.

Vintage (documented limitation): the API serves the **latest revision** of every day; SSOs may revise after the first
publication. ``updatedAt`` is stored and every record updated more than ``REVISION_AUDIT_DAYS`` after its first
publication is counted in the manifest (``revision_audit``) - the original values cannot be recovered.

Aggregate and Storage Tightness Index (fixed 2026-09-30 before any contact with prices or returns)
------------------------------------------------------------------------------------------------
* ``EU4`` = DE + NL + FR + IT: Σ gasInStorage / Σ workingGasVolume (capacity-weighted fill level); a day is valid only
  if all four countries report it (no re-weighting).
* ``seasonal_mean_5y_pct`` of day D = mean fill level of the same calendar day in the five previous years (D − 1 … D − 5
  years; 29 Feb → 28 Feb); all five values required. Only earlier years - never the current one.
* ``sti_pp`` = fill level(D) − seasonal_mean_5y_pct(D) in percentage points. STI < 0: storage tighter than the 5-year
  seasonal norm. Computed for every country and for EU4.

Storage
-------
``data/fundamental/agsi/storage_daily.parquet`` (long: zone, gas_day, levels, flows, STI, availability) - gitignored,
reproducible from the raw cache (``raw/<CC>/``, gzip, no key inside); ``manifest.json`` versioned.

Usage::

    AGSI_API_KEY=… python3 -m src.data.agsi_fetcher                   # download missing chunks, build parquet
    AGSI_API_KEY=… python3 -m src.data.agsi_fetcher --update          # live: re-fetch the current-year chunk
    python3 -m src.data.agsi_fetcher --build                          # raw cache → parquet (no network, no key)
    python3 -m src.data.agsi_fetcher --verify                         # checksums + schema, offline

    from src.data.agsi_fetcher import load_storage, storage_asof
    eu4 = load_storage("EU4")
    sti = storage_asof(eu4, decision_utc)       # latest gas day published strictly before each decision
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import requests

from src.config import DATA_DIR

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------
AGSI_DIR: Final[Path] = DATA_DIR / "fundamental" / "agsi"
RAW_DIR_NAME: Final[str] = "raw"
MANIFEST_NAME: Final[str] = "manifest.json"
STORAGE_FILE: Final[str] = "storage_daily.parquet"
MANIFEST_SCHEMA_VERSION: Final[int] = 1

API_URL: Final[str] = "https://agsi.gie.eu/api"
API_KEY_ENV: Final[str] = "AGSI_API_KEY"
COUNTRIES: Final[tuple[str, ...]] = ("DE", "NL", "FR", "IT")
AGGREGATE: Final[str] = "EU4"
ZONES: Final[tuple[str, ...]] = (*COUNTRIES, AGGREGATE)
PAGE_SIZE: Final[int] = 300
DEFAULT_FIRST_DAY: Final[str] = "2014-01-01"
DEFAULT_LAST_DAY: Final[str] = "2026-09-28"
MARKET_TZ: Final[str] = "Europe/Brussels"
PUBLICATION_LOCAL: Final[str] = "23:00"            # D+1 23:00 CET/CEST (update run incl. delayed SSO data)
SEASONAL_YEARS: Final[int] = 5
DEFAULT_MAX_AGE_DAYS: Final[int] = 4               # as-of: gas day older than decision date − 4 d → NaN
REVISION_AUDIT_DAYS: Final[int] = 2
FULL_CROSSCHECK_PP: Final[float] = 0.5
MAX_OVERFILL: Final[float] = 1.10                  # gasInStorage ≤ 1.10 · WGV (hard); above 100 % → soft report
HTTP_TIMEOUT_S: Final[float] = 60.0
DEFAULT_PACE_S: Final[float] = 1.3
USER_AGENT: Final[str] = "energy-relative-value-bot/research (agsi_fetcher)"
QUALITY_OK: Final[str] = "ok"
QUALITY_MISSING: Final[str] = "missing"
NUMERIC_FIELDS: Final[dict[str, str]] = {
    "gasInStorage": "gas_in_storage_twh", "workingGasVolume": "wgv_twh", "injection": "injection_gwh_d",
    "withdrawal": "withdrawal_gwh_d", "full": "full_pct_reported", "trend": "trend_reported",
}
FRAME_COLUMNS: Final[tuple[str, ...]] = (
    "zone", "gas_day", "gas_in_storage_twh", "wgv_twh", "full_pct", "full_pct_reported", "injection_gwh_d",
    "withdrawal_gwh_d", "net_injection_gwh_d", "status", "updated_at", "quality", "n_countries",
    "available_from_utc", "seasonal_mean_5y_pct", "sti_pp",
)


class AgsiDataError(ValueError):
    """A raw answer or a stored frame violates the data contract."""


class AgsiFetchError(RuntimeError):
    """Transport failure after all retries."""


class AgsiAuthError(AgsiFetchError):
    """Missing or rejected API key (never retried)."""


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
Getter = Callable[[str, Mapping[str, Any], Mapping[str, str]], tuple[int, bytes]]
Sleeper = Callable[[float], None]
Clock = Callable[[], float]


def _requests_get(url: str, params: Mapping[str, Any], headers: Mapping[str, str]) -> tuple[int, bytes]:
    response = requests.get(url, params=dict(params), headers=dict(headers), timeout=HTTP_TIMEOUT_S)
    return response.status_code, response.content


def api_key(explicit: str | None = None) -> str:
    """The AGSI+ key (explicit argument for tests, else ``AGSI_API_KEY``)."""
    key = explicit if explicit is not None else os.getenv(API_KEY_ENV, "")
    if not key.strip():
        raise AgsiAuthError(f"{API_KEY_ENV} fehlt (nur über die Umgebung; kostenlos auf agsi.gie.eu registrieren).")
    return key.strip()


def _redact(text: str, key: str) -> str:
    return text.replace(key, "***") if key else text


@dataclass(frozen=True, slots=True)
class Chunk:
    """One request window of one country (a calendar year, clipped to the requested range)."""

    country: str
    first_day: str
    last_day: str

    @property
    def label(self) -> str:
        return f"{self.country} {self.first_day}→{self.last_day}"


def chunks(first_day: object = DEFAULT_FIRST_DAY, last_day: object = DEFAULT_LAST_DAY,
           countries: Sequence[str] = COUNTRIES) -> list[Chunk]:
    """Calendar-year request windows per country, clipped to [first_day, last_day]."""
    first, last = pd.Timestamp(first_day).normalize(), pd.Timestamp(last_day).normalize()
    if first > last:
        raise AgsiDataError("first_day > last_day.")
    out = []
    for country in countries:
        if country not in COUNTRIES:
            raise AgsiDataError(f"Land {country!r} nicht registriert.")
        for year in range(first.year, last.year + 1):
            lo = max(first, pd.Timestamp(year=year, month=1, day=1))
            hi = min(last, pd.Timestamp(year=year, month=12, day=31))
            out.append(Chunk(country, f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}"))
    return out


def request_params(chunk: Chunk, page: int) -> dict[str, Any]:
    """Query parameters of one page (no key - the key travels in the ``x-key`` header only)."""
    return {"country": chunk.country, "from": chunk.first_day, "to": chunk.last_day, "size": PAGE_SIZE, "page": page}


def _payload(body: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AgsiDataError(f"keine JSON-Antwort ({exc}).") from exc
    if not isinstance(payload, dict):
        raise AgsiDataError("Antwort ist kein JSON-Objekt.")
    return payload


def fetch_page(chunk: Chunk, page: int, key: str, *, getter: Getter = _requests_get, sleeper: Sleeper = time.sleep,
               attempts: int = 5, backoff_s: float = 5.0, rate_wait_s: float = 65.0) -> bytes:
    """Raw answer of one page; retries timeouts, 5xx, 429 and transient ``error`` payloads (the API answered a valid key
    once with ``"Try/Catch error: API key"``, 2026-09-30). A rejected key (HTTP 401/403, "access denied", "Invalid or
    missing API key") raises :class:`AgsiAuthError` at once.

    Raises:
        AgsiAuthError: key missing or rejected.
        AgsiFetchError: other non-retryable status or retries exhausted.
    """
    params = request_params(chunk, page)
    headers = {"x-key": key, "User-Agent": USER_AGENT}
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            status, body = getter(API_URL, params, headers)
        except (requests.Timeout, requests.ConnectionError) as exc:
            status, body = -1, b""
            last_error = _redact(f"{type(exc).__name__}: {exc}", key)
        if status == 200:
            try:
                payload = _payload(body)
            except AgsiDataError as exc:
                raise AgsiFetchError(f"{chunk.label} p{page}: {exc}") from None
            error = payload.get("error")
            if not error:
                return body
            message = _redact(f"{error}: {payload.get('message', '')}", key)
            lowered = message.lower()
            if "access denied" in lowered or "invalid or missing" in lowered:
                raise AgsiAuthError(f"{chunk.label}: {message}")
            status, last_error = -1, f"Fehlerantwort {message}"          # e.g. "Try/Catch error" - transient, retried
        wait = backoff_s * 2 ** (attempt - 1)
        if status in (401, 403):
            raise AgsiAuthError(f"{chunk.label}: HTTP {status} - Schlüssel abgelehnt.")
        if status == 429:
            last_error, wait = "HTTP 429", rate_wait_s
        elif status >= 0:
            last_error = f"HTTP {status}"
            if status < 500:
                raise AgsiFetchError(f"{chunk.label} p{page}: {last_error} (nicht wiederholbar)")
        if attempt < attempts:
            logger.warning("%s p%d: %s - Versuch %d/%d, warte %.0f s", chunk.label, page, last_error, attempt,
                           attempts, wait)
            sleeper(wait)
    raise AgsiFetchError(f"{chunk.label} p{page}: {last_error} nach {attempts} Versuchen")


# ---------------------------------------------------------------------------------------------------------------------
# Raw cache
# ---------------------------------------------------------------------------------------------------------------------
def raw_path(chunk: Chunk, page: int, directory: Path = AGSI_DIR) -> Path:
    """Cache file of one page."""
    return directory / RAW_DIR_NAME / chunk.country / f"{chunk.first_day}_{chunk.last_day}_p{page}.json.gz"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _last_page(body: bytes) -> int:
    value = _payload(body).get("last_page")
    try:
        last = int(value)
    except (TypeError, ValueError) as exc:
        raise AgsiDataError(f"last_page {value!r} ungültig.") from exc
    return max(last, 1)


def download(first_day: object = DEFAULT_FIRST_DAY, last_day: object = DEFAULT_LAST_DAY, *,
             countries: Sequence[str] = COUNTRIES, directory: Path = AGSI_DIR, refresh_from: object | None = None,
             key: str | None = None, pace_s: float = DEFAULT_PACE_S, time_budget_s: float | None = None,
             getter: Getter = _requests_get, sleeper: Sleeper = time.sleep,
             clock: Clock = time.monotonic) -> dict[str, int]:
    """Fill the raw cache (resumable). Every page is parsed before it is cached; the key is never stored.

    ``refresh_from`` re-downloads every chunk that ends on or after that day (live update of the current year).

    Returns:
        Counts ``cached`` / ``downloaded`` pages and ``pending`` chunks (time budget reached).
    """
    secret = api_key(key)
    counts = {"cached": 0, "downloaded": 0, "pending": 0}
    refresh_day = pd.Timestamp(refresh_from).normalize() if refresh_from is not None else None
    start = clock()
    need_pause = False
    todo = chunks(first_day, last_day, countries)
    for i, chunk in enumerate(todo):
        refresh = refresh_day is not None and pd.Timestamp(chunk.last_day) >= refresh_day
        page, last = 1, 1
        while page <= last:
            path = raw_path(chunk, page, directory)
            if path.exists() and not refresh:
                last = _last_page(gzip.decompress(path.read_bytes()))
                counts["cached"] += 1
                page += 1
                continue
            if time_budget_s is not None and clock() - start > time_budget_s:
                counts["pending"] = len(todo) - i
                return counts
            if need_pause and pace_s > 0:
                sleeper(pace_s)
            need_pause = True
            body = fetch_page(chunk, page, secret, getter=getter, sleeper=sleeper)
            parse_page(body, chunk)
            _atomic_write_bytes(path, gzip.compress(body, mtime=0))
            counts["downloaded"] += 1
            last = _last_page(body)
            page += 1
    return counts


# ---------------------------------------------------------------------------------------------------------------------
# Parsing and validation (pure)
# ---------------------------------------------------------------------------------------------------------------------
def _num(value: Any) -> float:
    if value is None:
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text in ("", "-", "n/a", "N/A", "null"):
        return np.nan
    try:
        return float(text)
    except ValueError as exc:
        raise AgsiDataError(f"Zahl {value!r} nicht lesbar.") from exc


def parse_page(body: bytes, chunk: Chunk) -> pd.DataFrame:
    """Records of one page (one row per gas day inside the chunk window).

    Raises:
        AgsiDataError: error answer, foreign country code, date outside the window, duplicate days, negative flows,
            storage above ``MAX_OVERFILL`` · WGV.
    """
    payload = _payload(body)
    if payload.get("error"):
        raise AgsiDataError(f"{chunk.label}: Fehlerantwort {payload.get('error')!r}.")
    data = payload.get("data")
    if not isinstance(data, list):
        raise AgsiDataError(f"{chunk.label}: 'data' fehlt.")
    rows = []
    lo, hi = pd.Timestamp(chunk.first_day), pd.Timestamp(chunk.last_day)
    for record in data:
        if not isinstance(record, dict):
            raise AgsiDataError(f"{chunk.label}: Datensatz ist kein Objekt.")
        code = str(record.get("code", record.get("url", ""))).upper()
        if code != chunk.country:
            raise AgsiDataError(f"{chunk.label}: Ländercode {code!r} statt {chunk.country!r}.")
        try:
            day = pd.Timestamp(str(record.get("gasDayStart")))
        except ValueError as exc:
            raise AgsiDataError(f"{chunk.label}: gasDayStart {record.get('gasDayStart')!r}.") from exc
        if not lo <= day <= hi:
            raise AgsiDataError(f"{chunk.label}: Gastag {day.date()} außerhalb des Fensters.")
        row: dict[str, Any] = {"gas_day": day.normalize()}
        for field, column in NUMERIC_FIELDS.items():
            row[column] = _num(record.get(field))
        row["status"] = str(record.get("status", "")).strip().upper() or "?"
        row["updated_at"] = str(record.get("updatedAt", "") or "")
        rows.append(row)
    frame = pd.DataFrame(rows, columns=["gas_day", *NUMERIC_FIELDS.values(), "status", "updated_at"])
    if frame["gas_day"].duplicated().any():
        raise AgsiDataError(f"{chunk.label}: doppelte Gastage.")
    for column in ("injection_gwh_d", "withdrawal_gwh_d", "gas_in_storage_twh", "wgv_twh"):
        values = frame[column].to_numpy(dtype=float)
        if (values[np.isfinite(values)] < 0).any():
            raise AgsiDataError(f"{chunk.label}: {column} negativ.")
    gas, wgv = frame["gas_in_storage_twh"].to_numpy(dtype=float), frame["wgv_twh"].to_numpy(dtype=float)
    both = np.isfinite(gas) & np.isfinite(wgv) & (wgv > 0)
    if (gas[both] > MAX_OVERFILL * wgv[both]).any():
        raise AgsiDataError(f"{chunk.label}: Füllstand > {MAX_OVERFILL:.0%} des Arbeitsgasvolumens.")
    return frame.sort_values("gas_day").reset_index(drop=True)


def availability_utc(gas_days: pd.DatetimeIndex | pd.Series) -> pd.DatetimeIndex:
    """Publication of the end-of-day state: gas day D → D+1 ``PUBLICATION_LOCAL`` Europe/Brussels, in UTC."""
    hours, minutes = (int(x) for x in PUBLICATION_LOCAL.split(":"))
    local = pd.DatetimeIndex(gas_days).normalize() + pd.Timedelta(days=1, hours=hours, minutes=minutes)
    return local.tz_localize(MARKET_TZ).tz_convert("UTC")


def country_frame(pages: Sequence[pd.DataFrame], country: str, first_day: object, last_day: object) -> pd.DataFrame:
    """Gap-free daily frame of one country over [first_day, last_day]; days without a usable report are ``missing``."""
    raw = pd.concat(pages, ignore_index=True) if pages else pd.DataFrame(columns=["gas_day"])
    if raw["gas_day"].duplicated().any():
        raise AgsiDataError(f"{country}: Gastag in mehreren Seiten.")
    grid = pd.date_range(pd.Timestamp(first_day).normalize(), pd.Timestamp(last_day).normalize(), freq="D",
                         name="gas_day")
    frame = raw.set_index("gas_day").reindex(grid)
    out = pd.DataFrame(index=grid)
    out["zone"] = country
    for column in NUMERIC_FIELDS.values():
        out[column] = frame[column].to_numpy(dtype=float) if column in frame else np.nan
    out["status"] = frame["status"].fillna("").astype(str).to_numpy() if "status" in frame else ""
    out["updated_at"] = frame["updated_at"].fillna("").astype(str).to_numpy() if "updated_at" in frame else ""
    ok = (np.isfinite(out["gas_in_storage_twh"]) & np.isfinite(out["wgv_twh"]) & (out["wgv_twh"] > 0)
          & (out["status"] != "N"))
    out["quality"] = np.where(ok, QUALITY_OK, QUALITY_MISSING)
    out.loc[~ok, list(NUMERIC_FIELDS.values())] = np.nan
    out["full_pct"] = 100.0 * out["gas_in_storage_twh"] / out["wgv_twh"]
    out["net_injection_gwh_d"] = out["injection_gwh_d"] - out["withdrawal_gwh_d"]
    out["n_countries"] = ok.astype(int)
    return out.reset_index()


def aggregate_frame(countries: Mapping[str, pd.DataFrame], zone: str = AGGREGATE) -> pd.DataFrame:
    """Capacity-weighted aggregate: Σ storage / Σ WGV; valid only on days every country is ``ok``."""
    frames = [countries[c].set_index("gas_day") for c in COUNTRIES]
    grid = frames[0].index
    if any(not f.index.equals(grid) for f in frames):
        raise AgsiDataError("Länderrahmen mit unterschiedlicher Datumsachse.")
    ok = np.logical_and.reduce([f["quality"].to_numpy() == QUALITY_OK for f in frames])
    out = pd.DataFrame(index=grid)
    out["zone"] = zone
    for column in ("gas_in_storage_twh", "wgv_twh", "injection_gwh_d", "withdrawal_gwh_d"):
        total = np.sum([f[column].to_numpy(dtype=float) for f in frames], axis=0)
        out[column] = np.where(ok, total, np.nan)
    out["full_pct_reported"] = np.nan
    out["trend_reported"] = np.nan
    out["status"] = np.where(ok, "AGG", "")
    out["updated_at"] = ""
    out["quality"] = np.where(ok, QUALITY_OK, QUALITY_MISSING)
    out["full_pct"] = 100.0 * out["gas_in_storage_twh"] / out["wgv_twh"]
    out["net_injection_gwh_d"] = out["injection_gwh_d"] - out["withdrawal_gwh_d"]
    out["n_countries"] = np.sum([f["quality"].to_numpy() == QUALITY_OK for f in frames], axis=0)
    return out.reset_index()


def seasonal_mean(full_pct: pd.Series, years: int = SEASONAL_YEARS) -> pd.Series:
    """Mean of the same calendar day in each of the ``years`` previous years (29 Feb → 28 Feb); NaN unless all present.

    Args:
        full_pct: Fill level on a gap-free daily ``DatetimeIndex``.
    """
    index = pd.DatetimeIndex(full_pct.index)
    values = []
    for k in range(1, years + 1):
        lagged_days = index - pd.DateOffset(years=k)                       # 29 Feb − 1 y → 28 Feb
        values.append(full_pct.reindex(lagged_days).to_numpy(dtype=float))
    stacked = np.vstack(values)
    complete = np.isfinite(stacked).all(axis=0)
    return pd.Series(np.where(complete, stacked.mean(axis=0), np.nan), index=index, name="seasonal_mean_5y_pct")


def with_sti(frame: pd.DataFrame) -> pd.DataFrame:
    """Adds ``seasonal_mean_5y_pct``, ``sti_pp`` and ``available_from_utc`` to a zone frame."""
    out = frame.copy()
    series = pd.Series(out["full_pct"].to_numpy(dtype=float), index=pd.DatetimeIndex(out["gas_day"]))
    base = seasonal_mean(series)
    out["seasonal_mean_5y_pct"] = base.to_numpy()
    out["sti_pp"] = out["full_pct"].to_numpy(dtype=float) - base.to_numpy()
    out["available_from_utc"] = availability_utc(pd.DatetimeIndex(out["gas_day"]))
    return out.loc[:, list(FRAME_COLUMNS)]


def validate_storage_frame(frame: pd.DataFrame) -> None:
    """Schema, grid, timing and arithmetic contract of the stored long table.

    Raises:
        AgsiDataError: on the first violation.
    """
    if missing := set(FRAME_COLUMNS) - set(frame.columns):
        raise AgsiDataError(f"Speichertabelle ohne {sorted(missing)}.")
    if set(frame["zone"].unique()) != set(ZONES):
        raise AgsiDataError(f"Zonenmenge {sorted(frame['zone'].unique())} ≠ {ZONES}.")
    for zone, g in frame.groupby("zone", sort=False):
        days = pd.DatetimeIndex(g["gas_day"])
        if not days.is_monotonic_increasing or days.has_duplicates or len(days) != (days[-1] - days[0]).days + 1:
            raise AgsiDataError(f"{zone}: Gastag-Achse nicht lückenlos.")
        if not pd.DatetimeIndex(g["available_from_utc"]).equals(availability_utc(days)):
            raise AgsiDataError(f"{zone}: available_from_utc ≠ Gastag + 1 d {PUBLICATION_LOCAL} {MARKET_TZ}.")
        ok = g["quality"].to_numpy() == QUALITY_OK
        full = g["full_pct"].to_numpy(dtype=float)
        if np.isfinite(full[~ok]).any() or not np.isfinite(full[ok]).all():
            raise AgsiDataError(f"{zone}: full_pct passt nicht zur Qualität.")
        expected = 100.0 * g["gas_in_storage_twh"].to_numpy(dtype=float) / g["wgv_twh"].to_numpy(dtype=float)
        if not np.allclose(full[ok], expected[ok], atol=1e-9):
            raise AgsiDataError(f"{zone}: full_pct ≠ 100 · Speicher / WGV.")
        sti = g["sti_pp"].to_numpy(dtype=float)
        rhs = full - g["seasonal_mean_5y_pct"].to_numpy(dtype=float)
        both = np.isfinite(sti) | np.isfinite(rhs)
        if not np.allclose(sti[both], rhs[both], atol=1e-9, equal_nan=True):
            raise AgsiDataError(f"{zone}: sti_pp ≠ full_pct − seasonal_mean_5y_pct.")
        if zone == AGGREGATE and (g["n_countries"].to_numpy()[ok] != len(COUNTRIES)).any():
            raise AgsiDataError(f"{zone}: Aggregat aus unvollständigen Ländern.")


def storage_asof(frame: pd.DataFrame, decision_utc: pd.DatetimeIndex | pd.Series, *,
                 max_age_days: int = DEFAULT_MAX_AGE_DAYS, local_tz: str = MARKET_TZ) -> pd.DataFrame:
    """Latest gas day of one zone published **strictly before** each decision, if not older than ``max_age_days``.

    Args:
        frame: One zone of the storage table (columns ``gas_day``, ``available_from_utc``, values).
        decision_utc: Decision instants.

    Returns:
        Frame aligned 1:1 with ``decision_utc``: ``gas_day``, ``available_from_utc``, ``full_pct``,
        ``seasonal_mean_5y_pct``, ``sti_pp``, ``injection_gwh_d``, ``withdrawal_gwh_d``, ``stale`` (NaN values if stale).
    """
    if frame["zone"].nunique() != 1:
        raise AgsiDataError("storage_asof erwartet genau eine Zone.")
    times = pd.DatetimeIndex(pd.to_datetime(decision_utc, utc=True)).as_unit("ns")
    left = pd.DataFrame({"t": times, "order": np.arange(len(times))}).sort_values("t", kind="stable")
    cols = ["full_pct", "seasonal_mean_5y_pct", "sti_pp", "injection_gwh_d", "withdrawal_gwh_d"]
    usable = frame[frame["quality"] == QUALITY_OK]
    right = pd.DataFrame({"avail": pd.DatetimeIndex(usable["available_from_utc"]).as_unit("ns"),
                          "gas_day": pd.DatetimeIndex(usable["gas_day"]).as_unit("ns"),
                          **{c: usable[c].to_numpy(dtype=float) for c in cols}}).sort_values("avail", kind="stable")
    merged = pd.merge_asof(left, right, left_on="t", right_on="avail", allow_exact_matches=False,
                           direction="backward").sort_values("order")
    decision_day = pd.DatetimeIndex(merged["t"]).tz_convert(local_tz).tz_localize(None).normalize()
    age = (decision_day - pd.DatetimeIndex(merged["gas_day"])).days
    stale = ~(np.asarray(age <= max_age_days) & np.asarray(pd.notna(merged["gas_day"])))
    merged.loc[stale, cols] = np.nan
    out = merged.rename(columns={"avail": "available_from_utc"}).drop(columns=["t", "order"]).reset_index(drop=True)
    out["stale"] = stale
    return out


def revision_audit(frame: pd.DataFrame) -> dict[str, Any]:
    """Records whose ``updatedAt`` lies more than ``REVISION_AUDIT_DAYS`` after their first publication, per zone/year."""
    report: dict[str, Any] = {}
    for zone, g in frame[frame["zone"].isin(COUNTRIES)].groupby("zone"):
        updated = pd.to_datetime(g["updated_at"].replace("", np.nan), errors="coerce")
        publish = pd.DatetimeIndex(g["gas_day"]) + pd.Timedelta(days=1)
        late = np.asarray(updated.notna()) & np.asarray(
            (pd.DatetimeIndex(updated) - publish) > pd.Timedelta(days=REVISION_AUDIT_DAYS))
        years = pd.DatetimeIndex(g["gas_day"]).year
        report[str(zone)] = {
            "with_updated_at": int(updated.notna().sum()),
            "updated_later_than_publication": {str(y): int(late[years == y].sum()) for y in sorted(set(years))
                                               if late[years == y].any()},
        }
    return report


def soft_report(frame: pd.DataFrame) -> dict[str, Any]:
    """Coverage and plausibility per zone (warnings only)."""
    report: dict[str, Any] = {}
    for zone, g in frame.groupby("zone", sort=True):
        ok = g[g["quality"] == QUALITY_OK]
        diff = (ok["full_pct"] - ok["full_pct_reported"]).abs()
        report[str(zone)] = {
            "first_ok": f"{pd.Timestamp(ok['gas_day'].min()):%Y-%m-%d}" if not ok.empty else None,
            "last_ok": f"{pd.Timestamp(ok['gas_day'].max()):%Y-%m-%d}" if not ok.empty else None,
            "ok_days": int(len(ok)), "missing_days": int((g["quality"] != QUALITY_OK).sum()),
            "status_counts": {str(k): int(v) for k, v in ok["status"].value_counts().items()},
            "full_above_100": int((ok["full_pct"] > 100.0).sum()),
            "full_reported_mismatch_gt_0_5pp": int((diff > FULL_CROSSCHECK_PP).sum()),
            "sti_days": int(g["sti_pp"].notna().sum()),
            "first_sti": f"{pd.Timestamp(g.loc[g['sti_pp'].notna(), 'gas_day'].min()):%Y-%m-%d}"
            if g["sti_pp"].notna().any() else None,
        }
    return report


# ---------------------------------------------------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_sha256(frame: pd.DataFrame) -> str:
    """Encoding-independent content hash (fixed column order, CSV with fixed float format, tz → naive UTC)."""
    out = frame.loc[:, list(FRAME_COLUMNS)].copy()
    for column in out.columns:
        if isinstance(out[column].dtype, pd.DatetimeTZDtype):
            out[column] = out[column].dt.tz_convert("UTC").dt.tz_localize(None)
    out = out.sort_values(["zone", "gas_day"], kind="mergesort")
    payload = out.to_csv(index=False, float_format="%.6f", date_format="%Y-%m-%dT%H:%M:%S")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_frame(first_day: object = DEFAULT_FIRST_DAY, last_day: object = DEFAULT_LAST_DAY, *,
                directory: Path = AGSI_DIR) -> tuple[pd.DataFrame, dict[str, str]]:
    """Long table (4 countries + EU4, STI) from the raw cache (no network, no key) and the raw SHA-256 per page."""
    pages: dict[str, list[pd.DataFrame]] = {c: [] for c in COUNTRIES}
    raw_sha: dict[str, str] = {}
    for chunk in chunks(first_day, last_day):
        page, last = 1, 1
        while page <= last:
            path = raw_path(chunk, page, directory)
            if not path.exists():
                raise AgsiDataError(f"{path} fehlt - `python3 -m src.data.agsi_fetcher` (mit {API_KEY_ENV}).")
            body = gzip.decompress(path.read_bytes())
            raw_sha[str(path.relative_to(directory / RAW_DIR_NAME))] = _sha256_bytes(body)
            pages[chunk.country].append(parse_page(body, chunk))
            last = _last_page(body)
            page += 1
    countries = {c: country_frame(pages[c], c, first_day, last_day) for c in COUNTRIES}
    zones = [with_sti(countries[c]) for c in COUNTRIES] + [with_sti(aggregate_frame(countries))]
    frame = pd.concat(zones, ignore_index=True)
    validate_storage_frame(frame)
    return frame, raw_sha


def build_store(first_day: object = DEFAULT_FIRST_DAY, last_day: object = DEFAULT_LAST_DAY, *,
                directory: Path = AGSI_DIR, generated_at: datetime | None = None) -> dict[str, Any]:
    """Parquet + manifest from the raw cache (no network)."""
    frame, raw_sha = build_frame(first_day, last_day, directory=directory)
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    data = buffer.getvalue()
    _atomic_write_bytes(directory / STORAGE_FILE, data)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generated_at_utc": (generated_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "source": {"url": API_URL, "auth": f"header x-key from ${API_KEY_ENV} (never stored)",
                   "countries": list(COUNTRIES), "first_day": f"{pd.Timestamp(first_day):%Y-%m-%d}",
                   "last_day": f"{pd.Timestamp(last_day):%Y-%m-%d}", "page_size": PAGE_SIZE},
        "timing": {"available_from": f"gas day + 1 d {PUBLICATION_LOCAL} {MARKET_TZ}",
                   "vintage": "latest revision served by the API (see revision_audit)"},
        "definition": {"aggregate": f"{AGGREGATE} = sum(gasInStorage) / sum(workingGasVolume) over {list(COUNTRIES)}",
                       "sti_pp": f"full_pct - mean(full_pct same calendar day, {SEASONAL_YEARS} previous years)"},
        "raw_sha256": raw_sha,
        "files": {STORAGE_FILE: {"sha256": _sha256_bytes(data), "content_sha256": content_sha256(frame)}},
        "report": soft_report(frame),
        "revision_audit": revision_audit(frame),
        "library_versions": {"pandas": pd.__version__, "numpy": np.__version__, "requests": requests.__version__},
    }
    _atomic_write_bytes(directory / MANIFEST_NAME,
                        (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def read_manifest(directory: Path = AGSI_DIR) -> dict[str, Any]:
    """Manifest of the stored table (``AgsiDataError`` if absent)."""
    path = directory / MANIFEST_NAME
    if not path.exists():
        raise AgsiDataError(f"{path} fehlt - `python3 -m src.data.agsi_fetcher --build`.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_storage_table(*, directory: Path = AGSI_DIR, verify_checksum: bool = True) -> pd.DataFrame:
    """Validated long table of all zones."""
    manifest = read_manifest(directory)
    path = directory / STORAGE_FILE
    entry = manifest.get("files", {}).get(STORAGE_FILE)
    if entry is None or not path.exists():
        raise AgsiDataError(f"{path}: nicht gespeichert.")
    if verify_checksum and _sha256_bytes(path.read_bytes()) != entry["sha256"]:
        raise AgsiDataError(f"{path}: SHA-256 stimmt nicht mit dem Manifest überein.")
    frame = pd.read_parquet(path)
    validate_storage_frame(frame)
    return frame


def load_storage(zone: str = AGGREGATE, *, directory: Path = AGSI_DIR, verify_checksum: bool = True) -> pd.DataFrame:
    """One zone of the validated table (RangeIndex, sorted by gas day)."""
    if zone not in ZONES:
        raise AgsiDataError(f"Unbekannte Zone {zone!r}.")
    frame = load_storage_table(directory=directory, verify_checksum=verify_checksum)
    return frame[frame["zone"] == zone].sort_values("gas_day").reset_index(drop=True)


def verify_store(directory: Path = AGSI_DIR) -> dict[str, Any]:
    """Checksum, content hash and contract of the stored table (offline)."""
    frame = load_storage_table(directory=directory)
    if content_sha256(frame) != read_manifest(directory)["files"][STORAGE_FILE]["content_sha256"]:
        raise AgsiDataError(f"{STORAGE_FILE}: Inhalts-Hash weicht ab.")
    return {"zones": sorted(frame["zone"].unique()), "rows": int(len(frame)),
            "first": f"{pd.Timestamp(frame['gas_day'].min()):%Y-%m-%d}",
            "last": f"{pd.Timestamp(frame['gas_day'].max()):%Y-%m-%d}"}


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGSI+ gas storage DE/NL/FR/IT → Storage Tightness Index.")
    parser.add_argument("--first-day", default=DEFAULT_FIRST_DAY)
    parser.add_argument("--last-day", default=DEFAULT_LAST_DAY)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--build", action="store_true", help="raw cache → parquet (no network, no key)")
    parser.add_argument("--verify", action="store_true", help="checksums + schema, offline")
    parser.add_argument("--update", action="store_true", help="live: last day = yesterday, re-fetch the current year")
    parser.add_argument("--pace", type=float, default=DEFAULT_PACE_S)
    parser.add_argument("--time-budget", type=float, default=None)
    parser.add_argument("--dir", type=Path, default=AGSI_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.verify:
            print(json.dumps(verify_store(args.dir), indent=1))
            return 0
        last_day = (pd.Timestamp.now(tz=MARKET_TZ).tz_localize(None).normalize() - pd.Timedelta(days=1)
                    if args.update else pd.Timestamp(args.last_day))
        if not args.build:
            counts = download(args.first_day, last_day, directory=args.dir, pace_s=args.pace,
                              time_budget_s=args.time_budget,
                              refresh_from=(last_day - pd.Timedelta(days=366)) if args.update else None)
            print(json.dumps(counts))
            if counts["pending"] or args.download_only:
                return 0
        manifest = build_store(args.first_day, last_day, directory=args.dir)
        print(json.dumps(manifest["report"], indent=1))
    except AgsiAuthError as exc:
        logger.error("🔑 %s", exc)
        return 4
    except (AgsiFetchError, AgsiDataError) as exc:
        logger.error("❌ %s", exc)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
