"""ENTSO-E day-ahead prices (document type A44) per bidding zone, 2014-2026: fetch → validate → cache → load.

Built from scratch on ``feature/fundamental-power-signals``; the quarantined ``src/legacy_fundamentals`` and the live
``src/data_fetchers/cached_entsoe.py`` are neither imported nor changed. Research data only - no signal, no veto.

Pipeline
--------
1. Batches: one request per calendar year (delivery days in CET/CEST) and per EIC segment of the zone
   (``power_zone_mapping``: DE_LU = DE-AT-LU until delivery day 2018-09-30, DE-LU afterwards). ENTSO-E accepts at
   most one year per A44 request; one full year returns every daily TimeSeries in one document (checked live).
2. Transport: ``requests`` against the Transparency REST API with a minimum interval between calls (ENTSO-E allows
   400 requests/min per token) and retries with exponential backoff on timeouts, connection errors and HTTP
   429/5xx (``Retry-After`` honoured). HTTP 401/403 and malformed requests fail immediately. The token comes from
   ``ENTSOE_API_KEY`` only and is redacted from every message. Each raw answer is cached gzip-compressed under
   ``data/fundamental/power_prices/raw/<ZONE>/`` (resumable, re-parseable offline, SHA-256 in the manifest).
3. Parsing (own XML parser, namespace-agnostic): only SDAC prices are kept - ``contract_MarketAgreement.type`` A01
   and ``classificationSequence`` position 1 (or untagged). DE-LU/DE-AT-LU documents also carry sequence 2, a local
   15-min auction with different prices (2024-01-02 00:00 CET: 30.59 vs. 74.93 EUR/MWh), which is dropped and
   counted. Curve type A03 (variable-sized blocks: an omitted position repeats the previous one) is expanded; with
   A01 an omitted position is a missing value. Currency must be EUR/MWH and ``in_Domain`` the requested EIC.
4. Hourly grid: MTUs (60 min until 2025-09-30, 15 min from delivery day 2025-10-01; FR/IT publish hourly prices as
   repeated 15-min values already before) → hourly mean over **complete** hours only; an hour with a missing MTU is
   missing, never a partial mean. Conflicting duplicates of one MTU become missing. Index = hour start in UTC over
   the full requested window; hours ENTSO-E does not serve (e.g. every hour before 2015-01-05 for DE_LU/FR/IT_NORD)
   stay NaN - there are no substitute values.
5. Gaps: interior gaps of at most ``MAX_FFILL_HOURS`` = 2 consecutive hours inside one EIC segment are
   forward-filled and flagged ``quality = "ffill"``; longer gaps and leading/trailing gaps stay NaN
   (``quality = "missing"``). The fill value is always the last published price (causal).
6. Causal timing: SDAC gate closure 12:00 CET/CEST on D-1, results published ≈ 12:45; ``published_by_utc`` is the
   regular deadline D-1 13:00 local (converted DST-aware to UTC) and ``gate_closure_utc`` D-1 12:00. The API carries
   no historical publication time (``createdDateTime`` is the request time), so both are schedule-derived bounds,
   not measurements; late publications on decoupling days are not covered. Validation: every hour lies 11-35 h
   after ``published_by_utc``, ``delivery_day`` equals the CET/CEST date of the hour, every period of the document
   spans one CET/CEST delivery day (counted), and no price was retrieved before its auction was published.
7. Storage: ``data/fundamental/power_prices/<ZONE>_day_ahead_2014_2026.parquet`` + ``manifest.json`` (SHA-256,
   coverage, quality report, request parameters without token, library versions).

Schema (index ``timestamp_utc``: hour start, tz UTC, gap-free hourly)
    price_eur_mwh     float64  NaN if missing
    quality           str      "ok" | "ffill" | "missing"
    n_mtu             int16    MTUs averaged (4 at 15 min, 1 at 60 min; 0 if ffill/missing)
    resolution_min    int16    source MTU in minutes (0 if ffill/missing)
    zone, eic         str      zone key and the EIC in force for that hour
    delivery_day      datetime64 (naive)  CET/CEST delivery date
    gate_closure_utc  datetime64[UTC]     D-1 12:00 CET/CEST
    published_by_utc  datetime64[UTC]     D-1 13:00 CET/CEST - point-in-time availability

Usage::

    python3 -m src.data.entsoe_fetcher                          # DE_LU ES FR IT_NORD PT, 2014-01-01 → 2026-09-25
    python3 -m src.data.entsoe_fetcher --zones AT BE FI         # further zones of power_zone_mapping
    python3 -m src.data.entsoe_fetcher --verify                 # checksums + schema of the stored files

    from src.data.entsoe_fetcher import load_power_prices
    df = load_power_prices("DE_LU", "2019-01-01", "2019-12-31 23:00", as_of="2019-06-30 12:00")
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
import pandas as pd
import requests

from src.config import DATA_DIR
from src.data.power_zone_mapping import DOWNLOAD_ZONES, BiddingZone, resolve_zone

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------
API_URL: Final[str] = "https://web-api.tp.entsoe.eu/api"
DOCUMENT_TYPE_PRICES: Final[str] = "A44"
CONTRACT_TYPE_DAY_AHEAD: Final[str] = "A01"
SDAC_SEQUENCE: Final[int] = 1
MARKET_TZ: Final[str] = "Europe/Brussels"  # CET/CEST: SDAC delivery day and auction schedule

DEFAULT_FIRST_DAY: Final[str] = "2014-01-01"  # first delivery day (inclusive)
DEFAULT_LAST_DAY: Final[str] = "2026-09-25"   # last delivery day (inclusive)
QUARTER_HOUR_MTU_GOLIVE_UTC: Final[pd.Timestamp] = pd.Timestamp("2025-09-30 22:00", tz="UTC")  # delivery 2025-10-01

GATE_CLOSURE_HOUR_LOCAL: Final[int] = 12
PUBLICATION_DEADLINE_HOUR_LOCAL: Final[int] = 13
MIN_LEAD_HOURS: Final[int] = 11   # D-1 13:00 → D 00:00
MAX_LEAD_HOURS: Final[int] = 35   # D-1 13:00 → D 23:00 on the 25-hour day
MAX_FFILL_HOURS: Final[int] = 2
PRICE_PLAUSIBILITY_BOUNDS: Final[tuple[float, float]] = (-500.0, 4000.0)  # SDAC harmonised min / max since 2022
STALE_RUN_HOURS: Final[int] = 24
VALUE_TOLERANCE: Final[float] = 1e-6

POWER_PRICE_DIR: Final[Path] = DATA_DIR / "fundamental" / "power_prices"
RAW_DIR_NAME: Final[str] = "raw"
MANIFEST_NAME: Final[str] = "manifest.json"
MANIFEST_SCHEMA_VERSION: Final[int] = 1

QUALITY_OK: Final[str] = "ok"
QUALITY_FFILL: Final[str] = "ffill"
QUALITY_MISSING: Final[str] = "missing"
QUALITY_LEVELS: Final[frozenset[str]] = frozenset({QUALITY_OK, QUALITY_FFILL, QUALITY_MISSING})
PRICE_COLUMNS: Final[tuple[str, ...]] = (
    "price_eur_mwh", "quality", "n_mtu", "resolution_min", "zone", "eic",
    "delivery_day", "gate_closure_utc", "published_by_utc",
)
INDEX_NAME: Final[str] = "timestamp_utc"

RETRYABLE_STATUS: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
_RETRYABLE_EXCEPTIONS: Final[tuple[type[BaseException], ...]] = (
    requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError,
)
_RESOLUTION_RE: Final[re.Pattern[str]] = re.compile(r"^PT(\d+)([MH])$")
_NS_PER_MINUTE: Final[int] = 60_000_000_000


# ---------------------------------------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------------------------------------
class EntsoeFetchError(RuntimeError):
    """Raised when ENTSO-E data cannot be obtained (after retries)."""


class EntsoeAuthError(EntsoeFetchError):
    """Missing or rejected API token (not retried)."""


class EntsoeRequestError(EntsoeFetchError):
    """Non-retryable request error or an answer that is not a usable ENTSO-E document."""


class PowerPriceDataError(ValueError):
    """Raised when parsed or stored power prices violate the schema or a causal/consistency rule."""


# ---------------------------------------------------------------------------------------------------------------------
# Time helpers (delivery days live in CET/CEST, timestamps in UTC)
# ---------------------------------------------------------------------------------------------------------------------
def _as_day(value: str | date | pd.Timestamp) -> pd.Timestamp:
    """Naive calendar date (delivery day)."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        raise ValueError(f"Liefertag {value!r} muss ein naives Datum sein (CET/CEST-Kalendertag).")
    if ts != ts.normalize():
        raise ValueError(f"Liefertag {value!r} hat eine Uhrzeit.")
    return ts


def _as_utc(value: object) -> pd.Timestamp:
    """UTC timestamp; naive input is interpreted as UTC."""
    ts = pd.Timestamp(value)  # type: ignore[arg-type]
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def delivery_day_start_utc(day: str | date | pd.Timestamp) -> pd.Timestamp:
    """UTC instant of 00:00 CET/CEST on ``day`` (23:00 UTC in winter, 22:00 UTC in summer)."""
    return _as_day(day).tz_localize(MARKET_TZ).tz_convert("UTC").as_unit("ns")


def delivery_window_utc(first_day: str | date | pd.Timestamp,
                        last_day: str | date | pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """``[start, end)`` in UTC covering the delivery days ``first_day`` … ``last_day`` (inclusive)."""
    first, last = _as_day(first_day), _as_day(last_day)
    if last < first:
        raise ValueError(f"Letzter Liefertag {last.date()} liegt vor dem ersten {first.date()}.")
    return delivery_day_start_utc(first), delivery_day_start_utc(last + pd.Timedelta(days=1))


def _epoch_ns(values: pd.DatetimeIndex) -> np.ndarray:
    """Nanoseconds since the epoch (UTC) of a tz-aware or naive datetime index."""
    naive = values.tz_convert("UTC").tz_localize(None) if values.tz is not None else values
    return naive.as_unit("ns").to_numpy(dtype="datetime64[ns]").view(np.int64)


def _api_time(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").strftime("%Y%m%d%H%M")


def publication_schedule(index_utc: pd.DatetimeIndex) -> pd.DataFrame:
    """Delivery day and the regular SDAC schedule (gate closure, publication deadline) for every hour.

    Wall-clock arithmetic on the naive local date keeps 12:00/13:00 correct across DST changes.
    """
    if index_utc.tz is None or str(index_utc.tz) != "UTC":
        raise ValueError("publication_schedule erwartet einen UTC-Index.")
    day = index_utc.tz_convert(MARKET_TZ).tz_localize(None).normalize()
    previous = day - pd.Timedelta(days=1)
    gate = (previous + pd.Timedelta(hours=GATE_CLOSURE_HOUR_LOCAL)).tz_localize(MARKET_TZ).tz_convert("UTC")
    published = (previous + pd.Timedelta(hours=PUBLICATION_DEADLINE_HOUR_LOCAL)).tz_localize(MARKET_TZ).tz_convert("UTC")
    return pd.DataFrame({
        "delivery_day": day.as_unit("ns"),
        "gate_closure_utc": gate.as_unit("ns"),
        "published_by_utc": published.as_unit("ns"),
    }, index=index_utc)


# ---------------------------------------------------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class BatchSpec:
    """One A44 request: a calendar-year slice of one EIC segment of a zone."""

    zone: str
    eic: str
    segment: str
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp

    @property
    def cache_name(self) -> str:
        """File name of the gzip-compressed raw answer."""
        return f"{self.zone}_{self.eic}_{_api_time(self.start_utc)}_{_api_time(self.end_utc)}.xml.gz"


def plan_batches(zone: BiddingZone | str, first_day: str | date | pd.Timestamp = DEFAULT_FIRST_DAY,
                 last_day: str | date | pd.Timestamp = DEFAULT_LAST_DAY) -> list[BatchSpec]:
    """Year slices (CET/CEST calendar years) intersected with the zone's EIC segments, in time order.

    The slices are disjoint and cover ``delivery_window_utc(first_day, last_day)`` without gaps; none exceeds
    one year (the ENTSO-E limit for A44).
    """
    bz = zone if isinstance(zone, BiddingZone) else resolve_zone(zone)
    start, end = delivery_window_utc(first_day, last_day)
    batches: list[BatchSpec] = []
    for year in range(_as_day(first_day).year, _as_day(last_day).year + 1):
        year_start = max(start, delivery_day_start_utc(f"{year}-01-01"))
        year_end = min(end, delivery_day_start_utc(f"{year + 1}-01-01"))
        for segment, lo, hi in bz.segments_between(year_start, year_end):
            batches.append(BatchSpec(bz.key, segment.eic, segment.label, lo, hi))
    return batches


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential backoff: ``min(max_delay_s, base_delay_s · 2^(attempt-1))`` between attempts."""

    max_attempts: int = 5
    base_delay_s: float = 2.0
    max_delay_s: float = 120.0
    min_interval_s: float = 0.25

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.base_delay_s < 0 or self.max_delay_s < 0 or self.min_interval_s < 0:
            raise ValueError(f"Ungültige RetryPolicy: {self}")

    def delay(self, attempt: int) -> float:
        """Pause after the failed attempt number ``attempt`` (1-based)."""
        return float(min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1)))


class HttpSession(Protocol):
    """The part of ``requests.Session`` the client uses (injectable for tests)."""

    def get(self, url: str, *, params: Mapping[str, str], timeout: float) -> requests.Response: ...


class DayAheadSource(Protocol):
    """Anything that returns the raw A44 XML for one EIC and UTC window."""

    def get_day_ahead_xml(self, eic: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> str: ...


def _acknowledgement_reason(xml_text: str) -> str | None:
    """Reason text of an ``Acknowledgement_MarketDocument``, ``None`` for any other document."""
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError:
        return None
    if _local(root.tag) != "Acknowledgement_MarketDocument":
        return None
    reasons = [f"{_text(r, 'code') or '?'}: {_text(r, 'text') or ''}".strip() for r in _children(root, "Reason")]
    return " | ".join(reasons) or "ohne Begründung"


def _is_no_data(reason: str | None) -> bool:
    return reason is not None and "no matching data" in reason.lower()


class EntsoeApiClient:
    """Minimal A44 client for the ENTSO-E Transparency REST API with pacing and exponential backoff."""

    def __init__(self, api_key: str | None = None, *, session: HttpSession | None = None,
                 retry: RetryPolicy | None = None, timeout_s: float = 120.0, base_url: str = API_URL,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        token = api_key if api_key is not None else os.getenv("ENTSOE_API_KEY")
        if not token:
            raise EntsoeAuthError("ENTSOE_API_KEY fehlt (nur über die Umgebung).")
        self._token = token
        self._session: HttpSession = session if session is not None else requests.Session()
        self._retry = retry if retry is not None else RetryPolicy()
        self._timeout_s = timeout_s
        self._base_url = base_url
        self._sleep = sleep
        self._clock = clock
        self._last_request: float | None = None
        self.n_requests = 0

    def _redact(self, text: str) -> str:
        return text.replace(self._token, "***")

    def _pace(self) -> None:
        if self._last_request is None:
            return
        wait = self._retry.min_interval_s - (self._clock() - self._last_request)
        if wait > 0:
            self._sleep(wait)

    @staticmethod
    def _retry_after(response: requests.Response) -> float | None:
        value = response.headers.get("Retry-After") if response.headers is not None else None
        if value is None:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            return None  # HTTP-date form: fall back to the backoff schedule

    def get_day_ahead_xml(self, eic: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> str:
        """Raw XML of one A44 request (Publication or 'no matching data' Acknowledgement).

        Raises:
            EntsoeAuthError: HTTP 401/403.
            EntsoeRequestError: other non-retryable HTTP errors or request exceptions.
            EntsoeFetchError: retryable failures persisted over ``RetryPolicy.max_attempts``.
        """
        params = {
            "securityToken": self._token,
            "documentType": DOCUMENT_TYPE_PRICES,
            "in_Domain": eic,
            "out_Domain": eic,
            "periodStart": _api_time(start_utc),
            "periodEnd": _api_time(end_utc),
            "contract_MarketAgreement.type": CONTRACT_TYPE_DAY_AHEAD,
        }
        label = f"A44 {eic} {params['periodStart']}→{params['periodEnd']}"
        last_error = ""
        for attempt in range(1, self._retry.max_attempts + 1):
            self._pace()
            self._last_request = self._clock()
            self.n_requests += 1
            delay = self._retry.delay(attempt)
            try:
                response = self._session.get(self._base_url, params=params, timeout=self._timeout_s)
            except _RETRYABLE_EXCEPTIONS as exc:
                last_error = self._redact(f"{type(exc).__name__}: {exc}")
            except requests.RequestException as exc:
                raise EntsoeRequestError(self._redact(f"{label}: {type(exc).__name__}: {exc}")) from None
            else:
                status = response.status_code
                if status == 200:
                    return response.text
                reason = _acknowledgement_reason(response.text or "")
                if status == 400 and _is_no_data(reason):
                    return response.text
                if status in (401, 403):
                    raise EntsoeAuthError(f"{label}: HTTP {status} - Token abgelehnt ({self._redact(reason or '')}).")
                if status not in RETRYABLE_STATUS:
                    raise EntsoeRequestError(self._redact(f"{label}: HTTP {status} - {reason or 'keine Begründung'}"))
                last_error = f"HTTP {status}"
                retry_after = self._retry_after(response)
                if retry_after is not None:
                    delay = min(retry_after, self._retry.max_delay_s)
            if attempt < self._retry.max_attempts:
                logger.warning("⚠️  %s: %s (Versuch %d/%d) - neuer Versuch in %.1f s",
                               label, last_error, attempt, self._retry.max_attempts, delay)
                self._sleep(delay)
        raise EntsoeFetchError(f"{label}: nach {self._retry.max_attempts} Versuchen fehlgeschlagen - {last_error}")


# ---------------------------------------------------------------------------------------------------------------------
# XML parsing (namespace-agnostic)
# ---------------------------------------------------------------------------------------------------------------------
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in elem if _local(child.tag) == name]


def _child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _local(child.tag) == name:
            return child
    return None


def _text(elem: ET.Element, name: str) -> str | None:
    child = _child(elem, name)
    return None if child is None or child.text is None else child.text.strip()


def _descendant_text(elem: ET.Element, name: str) -> str | None:
    for node in elem.iter():
        if _local(node.tag) == name and node.text is not None:
            return node.text.strip()
    return None


def _resolution_minutes(text: str | None) -> int:
    match = _RESOLUTION_RE.match(text or "")
    if match is None:
        raise PowerPriceDataError(f"Unbekannte Auflösung {text!r}.")
    minutes = int(match.group(1)) * (60 if match.group(2) == "H" else 1)
    if minutes <= 0 or 60 % minutes != 0:
        raise PowerPriceDataError(f"Auflösung {text!r} teilt keine Stunde - nicht unterstützt.")
    return minutes


def _utc_stamp(text: str | None, what: str) -> pd.Timestamp:
    if not text:
        raise PowerPriceDataError(f"{what} fehlt.")
    ts = pd.Timestamp(text)
    if ts.tzinfo is None:
        raise PowerPriceDataError(f"{what} {text!r} ohne Zeitzone.")
    return ts.tz_convert("UTC").as_unit("ns")


def _is_delivery_day(start: pd.Timestamp, end: pd.Timestamp) -> bool:
    local_start, local_end = start.tz_convert(MARKET_TZ), end.tz_convert(MARKET_TZ)
    midnight = all(t == t.normalize() for t in (local_start, local_end))
    return midnight and (local_end.tz_localize(None) - local_start.tz_localize(None)) == pd.Timedelta(days=1)


@dataclass(frozen=True, slots=True)
class ParsedPrices:
    """MTU-level SDAC prices of one document.

    Attributes:
        points: columns ``timestamp_utc`` (MTU start), ``price`` (NaN = missing position) and ``resolution_min``.
        no_data: the document is ENTSO-E's "No matching data" acknowledgement.
        report: counters (time series seen/accepted/dropped, curve types, resolutions, alignment).
    """

    points: pd.DataFrame
    no_data: bool
    report: dict[str, Any]


def _empty_points() -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp_utc": pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
        "price": np.array([], dtype=float),
        "resolution_min": np.array([], dtype=np.int16),
    })


def parse_day_ahead_document(xml_text: str, *, expected_eic: str | None = None) -> ParsedPrices:
    """Parse an A44 answer into SDAC MTU prices (see module docstring, step 3).

    Raises:
        EntsoeRequestError: not XML, an acknowledgement other than "no matching data", or an unexpected document.
        PowerPriceDataError: structural violations (unit, domain, resolution, positions, curve type).
    """
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError as exc:
        raise EntsoeRequestError(f"Antwort ist kein gültiges XML: {exc}") from None
    kind = _local(root.tag)
    if kind == "Acknowledgement_MarketDocument":
        reason = _acknowledgement_reason(xml_text)
        if _is_no_data(reason):
            return ParsedPrices(_empty_points(), True, {"no_data": True, "reason": reason})
        raise EntsoeRequestError(f"ENTSO-E-Acknowledgement: {reason}")
    if kind != "Publication_MarketDocument":
        raise EntsoeRequestError(f"Unerwarteter Dokumenttyp {kind!r}.")
    doc_type = _text(root, "type")
    if doc_type is not None and doc_type != DOCUMENT_TYPE_PRICES:
        raise EntsoeRequestError(f"Dokumenttyp {doc_type} statt {DOCUMENT_TYPE_PRICES}.")

    stamps: list[np.ndarray] = []
    prices: list[np.ndarray] = []
    resolutions: list[np.ndarray] = []
    dropped_sequence: Counter[str] = Counter()
    dropped_contract: Counter[str] = Counter()
    periods_by_resolution: Counter[int] = Counter()
    curve_types: Counter[str] = Counter()
    n_series = n_accepted = misaligned = omitted_a03 = missing_positions = 0

    for series in _children(root, "TimeSeries"):
        n_series += 1
        contract = _text(series, "contract_MarketAgreement.type")
        if contract is not None and contract != CONTRACT_TYPE_DAY_AHEAD:
            dropped_contract[contract] += 1
            continue
        sequence = _descendant_text(series, "classificationSequence_AttributeInstanceComponent.position")
        if sequence is not None and int(sequence) != SDAC_SEQUENCE:
            dropped_sequence[sequence] += 1
            continue
        n_accepted += 1
        currency, unit = _text(series, "currency_Unit.name"), _text(series, "price_Measure_Unit.name")
        if currency != "EUR" or unit != "MWH":
            raise PowerPriceDataError(f"Einheit {currency}/{unit} statt EUR/MWH.")
        for field_name in ("in_Domain.mRID", "out_Domain.mRID"):
            domain = _text(series, field_name)
            if expected_eic is not None and domain is not None and domain != expected_eic:
                raise PowerPriceDataError(f"{field_name} {domain} ≠ angefragte EIC {expected_eic}.")
        curve = _text(series, "curveType") or "A01"
        if curve not in ("A01", "A03"):
            raise PowerPriceDataError(f"Kurventyp {curve} nicht unterstützt.")
        curve_types[curve] += 1
        for period in _children(series, "Period"):
            interval = _child(period, "timeInterval")
            if interval is None:
                raise PowerPriceDataError("Period ohne timeInterval.")
            start = _utc_stamp(_text(interval, "start"), "Period-Start")
            end = _utc_stamp(_text(interval, "end"), "Period-Ende")
            res = _resolution_minutes(_text(period, "resolution"))
            span = (end - start) / pd.Timedelta(minutes=1)
            if span <= 0 or span % res:
                raise PowerPriceDataError(f"Period {start} → {end} ist kein Vielfaches von {res} min.")
            n_slots = int(span // res)
            values: dict[int, float] = {}
            for point in _children(period, "Point"):
                position, amount = _text(point, "position"), _text(point, "price.amount")
                if position is None or amount is None:
                    raise PowerPriceDataError(f"Point ohne position/price.amount in {start}.")
                pos = int(position)
                if not 1 <= pos <= n_slots:
                    raise PowerPriceDataError(f"Position {pos} außerhalb 1…{n_slots} in Period {start}.")
                if pos in values:
                    raise PowerPriceDataError(f"Position {pos} doppelt in Period {start}.")
                values[pos] = float(amount)
            slot_values = np.full(n_slots, np.nan)
            if curve == "A03":  # omitted position = previous value; nothing before position 1 is invented
                last = np.nan
                for pos in range(1, n_slots + 1):
                    if pos in values:
                        last = values[pos]
                    elif not np.isnan(last):
                        omitted_a03 += 1
                    slot_values[pos - 1] = last
            else:
                for pos, value in values.items():
                    slot_values[pos - 1] = value
            missing_positions += int(np.isnan(slot_values).sum())
            periods_by_resolution[res] += 1
            misaligned += 0 if _is_delivery_day(start, end) else 1
            stamps.append(start.value + np.arange(n_slots, dtype=np.int64) * (res * _NS_PER_MINUTE))
            prices.append(slot_values)
            resolutions.append(np.full(n_slots, res, dtype=np.int16))

    points = _empty_points() if not stamps else pd.DataFrame({
        "timestamp_utc": pd.to_datetime(np.concatenate(stamps), unit="ns", utc=True).as_unit("ns"),
        "price": np.concatenate(prices),
        "resolution_min": np.concatenate(resolutions),
    })
    report: dict[str, Any] = {
        "no_data": False, "n_timeseries": n_series, "n_accepted": n_accepted,
        "dropped_sequences": dict(dropped_sequence), "dropped_contract_types": dict(dropped_contract),
        "curve_types": dict(curve_types), "periods_by_resolution_min": {str(k): v for k, v in periods_by_resolution.items()},
        "periods_not_one_delivery_day": misaligned, "a03_repeated_positions": omitted_a03,
        "missing_positions": missing_positions, "n_mtu": len(points),
    }
    return ParsedPrices(points, False, report)


# ---------------------------------------------------------------------------------------------------------------------
# MTU → hourly SDAC price
# ---------------------------------------------------------------------------------------------------------------------
def aggregate_hourly(points: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Hourly SDAC price from MTU prices (complete hours only).

    Per MTU, duplicates with equal values collapse and conflicting ones become NaN. Per hour, the SDAC
    resolution is preferred (60 min before ``QUARTER_HOUR_MTU_GOLIVE_UTC``, 15 min from then on); if it is not
    complete, the finest complete resolution is used (FR/IT publish the hourly SDAC price as repeated 15-min
    values). Hours without any complete resolution are omitted (= missing).

    Returns:
        (frame indexed by hour start UTC with ``price``, ``n_mtu``, ``resolution_min``; report).
    """
    report: dict[str, Any] = {"conflicting_mtus": 0, "incomplete_hours": 0, "resolution_mismatch_hours": 0,
                              "pre_golive_intrahour_variation_hours": 0, "hours_by_resolution_min": {}}
    empty = pd.DataFrame({"price": pd.Series(dtype=float), "n_mtu": pd.Series(dtype=np.int16),
                          "resolution_min": pd.Series(dtype=np.int16)},
                         index=pd.DatetimeIndex([], tz="UTC", name=INDEX_NAME).as_unit("ns"))
    if points.empty:
        return empty, report

    per_mtu = points.groupby(["timestamp_utc", "resolution_min"], sort=True)["price"].agg(["min", "max"])
    conflict = (per_mtu["max"] - per_mtu["min"]).abs() > VALUE_TOLERANCE
    report["conflicting_mtus"] = int(conflict.sum())
    mtu = per_mtu["min"].where(~conflict).rename("price").reset_index()
    mtu["hour"] = mtu["timestamp_utc"].dt.floor("h")

    per_hour = mtu.groupby(["hour", "resolution_min"], sort=True)["price"].agg(
        mean="mean", n_valid="count", pmin="min", pmax="max").reset_index()
    per_hour["expected"] = 60 // per_hour["resolution_min"].astype(int)
    complete = per_hour[per_hour["n_valid"] == per_hour["expected"]].copy()

    all_hours = pd.Index(per_hour["hour"].unique())
    report["incomplete_hours"] = int((~all_hours.isin(complete["hour"].unique())).sum())
    if complete.empty:
        return empty, report

    extremes = complete.groupby("hour")["mean"].agg(["max", "min"])
    report["resolution_mismatch_hours"] = int(((extremes["max"] - extremes["min"]) > VALUE_TOLERANCE).sum())
    preferred = np.where(complete["hour"] < QUARTER_HOUR_MTU_GOLIVE_UTC, 60, 15)
    complete["rank"] = np.where(complete["resolution_min"].to_numpy() == preferred, 0, 1)
    chosen = complete.sort_values(["hour", "rank", "resolution_min"], kind="mergesort").drop_duplicates("hour")

    pre = (chosen["hour"] < QUARTER_HOUR_MTU_GOLIVE_UTC) & (chosen["resolution_min"] < 60)
    report["pre_golive_intrahour_variation_hours"] = int(
        (pre & ((chosen["pmax"] - chosen["pmin"]).abs() > VALUE_TOLERANCE)).sum())
    report["hours_by_resolution_min"] = {str(k): int(v) for k, v in chosen["resolution_min"].value_counts().items()}

    hourly = pd.DataFrame({
        "price": chosen["mean"].to_numpy(dtype=float),
        "n_mtu": chosen["expected"].to_numpy(dtype=np.int16),
        "resolution_min": chosen["resolution_min"].to_numpy(dtype=np.int16),
    }, index=pd.DatetimeIndex(chosen["hour"], name=INDEX_NAME).as_unit("ns"))
    return hourly, report


# ---------------------------------------------------------------------------------------------------------------------
# Hourly frame: full grid, EIC segments, short-gap fill, publication schedule
# ---------------------------------------------------------------------------------------------------------------------
def _segment_ids(zone: BiddingZone, index_utc: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Segment number and EIC for every hour of ``index_utc``."""
    ids = np.zeros(len(index_utc), dtype=np.int16)
    for number, segment in enumerate(zone.segments[1:], start=1):
        if segment.start_utc is not None:
            ids[index_utc >= segment.start_utc] = number
    eics = np.array(zone.eics, dtype=object)[ids]
    return ids, eics


def fill_short_gaps(price: pd.Series, segment_ids: np.ndarray,
                    max_hours: int = MAX_FFILL_HOURS) -> tuple[pd.Series, np.ndarray]:
    """Forward-fill interior NaN runs of at most ``max_hours`` inside one segment.

    Longer runs stay NaN as a whole (no partial fill), as do leading and trailing runs (no extrapolation).
    The fill value is the last observed price; the look ahead only tests *whether* a later price exists.

    Returns:
        (filled series, boolean mask of the filled hours).
    """
    values = price.to_numpy(dtype=float, copy=True)
    filled_mask = np.zeros(len(values), dtype=bool)
    for segment in np.unique(segment_ids):
        positions = np.flatnonzero(segment_ids == segment)
        part = pd.Series(values[positions])
        missing = part.isna()
        if not missing.any():
            continue
        run_id = (missing != missing.shift()).cumsum()
        run_length = missing.groupby(run_id).transform("size")
        has_previous = part.ffill().notna()
        has_next = part.bfill().notna()
        fillable = (missing & (run_length <= max_hours) & has_previous & has_next).to_numpy()
        values[positions[fillable]] = part.ffill().to_numpy()[fillable]
        filled_mask[positions[fillable]] = True
    return pd.Series(values, index=price.index, name=price.name), filled_mask


def build_price_frame(zone: BiddingZone | str, hourly: pd.DataFrame, start_utc: pd.Timestamp,
                      end_utc: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Hourly SDAC prices on the full UTC grid ``[start_utc, end_utc)`` in the stored schema."""
    bz = zone if isinstance(zone, BiddingZone) else resolve_zone(zone)
    grid = pd.date_range(start_utc, end_utc, freq="h", inclusive="left", name=INDEX_NAME).as_unit("ns")
    outside = int((~hourly.index.isin(grid)).sum())
    aligned = hourly.reindex(grid)
    segment_ids, eics = _segment_ids(bz, grid)
    price, filled = fill_short_gaps(aligned["price"], segment_ids)
    observed = aligned["price"].notna().to_numpy()
    quality = np.where(observed, QUALITY_OK, np.where(filled, QUALITY_FFILL, QUALITY_MISSING))
    schedule = publication_schedule(grid)
    frame = pd.DataFrame({
        "price_eur_mwh": price.to_numpy(dtype=float),
        "quality": pd.array(quality, dtype="str"),
        "n_mtu": np.where(observed, aligned["n_mtu"].fillna(0).to_numpy(), 0).astype(np.int16),
        "resolution_min": np.where(observed, aligned["resolution_min"].fillna(0).to_numpy(), 0).astype(np.int16),
        "zone": pd.array([bz.key] * len(grid), dtype="str"),
        "eic": pd.array(eics.astype(str), dtype="str"),
        "delivery_day": schedule["delivery_day"].to_numpy(),
        "gate_closure_utc": schedule["gate_closure_utc"],
        "published_by_utc": schedule["published_by_utc"],
    }, index=grid)
    return frame, {"hours_outside_window": outside, "hours_filled": int(filled.sum())}


# ---------------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of every True run."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(s), int(e - s)) for s, e in zip(edges[::2], edges[1::2])]


def validate_power_prices(frame: pd.DataFrame, zone: BiddingZone | str, *,
                          fetched_at_utc: pd.Timestamp | None = None) -> dict[str, Any]:
    """Check schema, consistency and causal timing; return the (soft) quality report.

    Raises:
        PowerPriceDataError: on any hard violation - index not a gap-free hourly UTC grid, missing columns,
            inconsistent quality flags, fills longer than ``MAX_FFILL_HOURS`` or across segments, wrong zone/EIC,
            delivery day or publication schedule, lead time outside 11-35 h, or data retrieved before publication.
    """
    bz = zone if isinstance(zone, BiddingZone) else resolve_zone(zone)
    problems: list[str] = []
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or str(index.tz) != "UTC":
        raise PowerPriceDataError(f"{bz.key}: Index ist kein UTC-DatetimeIndex.")
    missing_columns = [c for c in PRICE_COLUMNS if c not in frame.columns]
    if missing_columns:
        raise PowerPriceDataError(f"{bz.key}: Spalten fehlen: {missing_columns}")
    if len(index) == 0:
        raise PowerPriceDataError(f"{bz.key}: leerer Datensatz.")
    if not index.is_monotonic_increasing or index.has_duplicates:
        problems.append("Index nicht streng steigend")
    if (index != index.floor("h")).any():
        problems.append("Zeitstempel nicht auf vollen Stunden")
    if len(index) > 1 and not (np.diff(_epoch_ns(index)) == 3_600_000_000_000).all():
        problems.append("Stundenraster hat Lücken")
    if not pd.api.types.is_float_dtype(frame["price_eur_mwh"]):
        problems.append("price_eur_mwh nicht float")
    for column in ("gate_closure_utc", "published_by_utc"):
        dtype = frame[column].dtype
        if not isinstance(dtype, pd.DatetimeTZDtype) or str(dtype.tz) != "UTC":
            problems.append(f"{column} nicht UTC")
    if problems:
        raise PowerPriceDataError(f"{bz.key}: " + "; ".join(problems))

    price = frame["price_eur_mwh"].to_numpy(dtype=float)
    quality = frame["quality"].astype(str).to_numpy()
    n_mtu = frame["n_mtu"].to_numpy(dtype=int)
    resolution = frame["resolution_min"].to_numpy(dtype=int)
    unknown_quality = set(np.unique(quality)) - QUALITY_LEVELS
    if unknown_quality:
        problems.append(f"unbekannte quality-Werte {sorted(unknown_quality)}")
    ok, ffill, missing = quality == QUALITY_OK, quality == QUALITY_FFILL, quality == QUALITY_MISSING
    if (np.isnan(price) != missing).any():
        problems.append("NaN-Preise ≠ quality 'missing'")
    if (ok & ~np.isin(resolution, (15, 30, 60))).any() or (ok & (n_mtu * resolution != 60)).any():
        problems.append("quality 'ok' ohne vollständige MTU-Angabe")
    if ((~ok) & ((n_mtu != 0) | (resolution != 0))).any():
        problems.append("n_mtu/resolution_min ≠ 0 bei ffill/missing")
    if (frame["zone"].astype(str) != bz.key).any():
        problems.append("zone-Spalte ≠ Zone")
    segment_ids, eics = _segment_ids(bz, index)
    if (frame["eic"].astype(str).to_numpy() != eics.astype(str)).any():
        problems.append("eic ≠ Segment-Register")
    for start, length in _runs(ffill):
        previous, following = start - 1, start + length
        if length > MAX_FFILL_HOURS:
            problems.append(f"ffill-Lauf {length} h ab {index[start]}")
        elif previous < 0 or following >= len(index) or not ok[previous] or not ok[following]:
            problems.append(f"ffill ab {index[start]} ohne beobachtete Nachbarstunden")
        elif segment_ids[previous] != segment_ids[following] or not np.allclose(price[start:following], price[previous]):
            problems.append(f"ffill ab {index[start]} nicht der letzte Preis desselben Segments")
    schedule = publication_schedule(index)
    if (pd.DatetimeIndex(frame["delivery_day"]) != pd.DatetimeIndex(schedule["delivery_day"])).any():
        problems.append("delivery_day ≠ CET/CEST-Datum")
    for column in ("gate_closure_utc", "published_by_utc"):
        if (pd.DatetimeIndex(frame[column]) != pd.DatetimeIndex(schedule[column])).any():
            problems.append(f"{column} ≠ Auktionsplan")
    lead_h = (index - pd.DatetimeIndex(frame["published_by_utc"])) / pd.Timedelta(hours=1)
    if (lead_h < MIN_LEAD_HOURS).any() or (lead_h > MAX_LEAD_HOURS).any():
        problems.append(f"Vorlauf Veröffentlichung → Lieferung außerhalb {MIN_LEAD_HOURS}-{MAX_LEAD_HOURS} h")
    if fetched_at_utc is not None and (ok | ffill).any():
        latest = pd.DatetimeIndex(frame["published_by_utc"])[ok | ffill].max()
        if latest > _as_utc(fetched_at_utc):
            problems.append(f"Preise veröffentlicht erst {latest}, abgerufen {fetched_at_utc} (Zeitzonenfehler?)")
    if problems:
        raise PowerPriceDataError(f"{bz.key}: " + "; ".join(problems[:10]))

    valid_index = index[ok]
    low, high = PRICE_PLAUSIBILITY_BOUNDS
    out_of_bounds = ok & ((price < low) | (price > high))
    stale = [(s, n) for s, n in _runs(ok & np.concatenate([[False], np.isclose(price[1:], price[:-1])]))
             if n + 1 >= STALE_RUN_HOURS]
    years = index.tz_convert(MARKET_TZ).year
    by_year = {str(y): {"ok": int((ok & (years == y)).sum()), "ffill": int((ffill & (years == y)).sum()),
                        "missing": int((missing & (years == y)).sum())} for y in np.unique(years)}
    after_start = missing & (index >= valid_index.min()) if len(valid_index) else missing
    interior_missing_days = sorted({str(d.date()) for d in pd.DatetimeIndex(frame["delivery_day"])[after_start]})
    day_lengths = pd.Series(1, index=pd.DatetimeIndex(frame["delivery_day"])).groupby(level=0).size()
    finite = price[ok]
    return {
        "rows": len(frame), "first_hour_utc": str(index[0]), "last_hour_utc": str(index[-1]),
        "first_valid_utc": str(valid_index.min()) if len(valid_index) else None,
        "last_valid_utc": str(valid_index.max()) if len(valid_index) else None,
        "hours": {"ok": int(ok.sum()), "ffill": int(ffill.sum()), "missing": int(missing.sum())},
        "missing_after_first_valid": int(after_start.sum()),
        "delivery_days_with_missing_hours_after_first_valid": interior_missing_days[:100],
        "n_delivery_days_with_missing_hours_after_first_valid": len(interior_missing_days),
        "by_year_cet": by_year,
        "hours_by_resolution_min": {str(k): int(v) for k, v in zip(*np.unique(resolution[ok], return_counts=True))},
        "price_min": float(finite.min()) if finite.size else None,
        "price_max": float(finite.max()) if finite.size else None,
        "negative_hours": int((ok & (price < 0)).sum()),
        "out_of_bounds_hours": int(out_of_bounds.sum()),
        "out_of_bounds_first": [str(t) for t in index[out_of_bounds][:10]],
        "stale_runs_ge_24h": len(stale),
        "longest_stale_run_h": max((n + 1 for _, n in stale), default=0),
        "delivery_days_23h": int((day_lengths == 23).sum()), "delivery_days_25h": int((day_lengths == 25).sum()),
        "delivery_days_irregular": int((~day_lengths.isin([23, 24, 25])).sum()),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------------------------------------------------
def price_file(zone: str, first_day: str | date | pd.Timestamp = DEFAULT_FIRST_DAY,
               last_day: str | date | pd.Timestamp = DEFAULT_LAST_DAY, directory: Path = POWER_PRICE_DIR) -> Path:
    """``<directory>/<ZONE>_day_ahead_<first year>_<last year>.parquet``."""
    key = resolve_zone(zone).key
    return directory / f"{key}_day_ahead_{_as_day(first_day).year}_{_as_day(last_day).year}.parquet"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(frame: pd.DataFrame) -> str:
    """Hash of values and index, independent of the Parquet encoding and datetime resolution."""
    canonical = pd.DataFrame(index=pd.RangeIndex(len(frame)))
    canonical[INDEX_NAME] = _epoch_ns(pd.DatetimeIndex(frame.index))
    for column in PRICE_COLUMNS:
        values = frame[column]
        if pd.api.types.is_datetime64_any_dtype(values):
            canonical[column] = _epoch_ns(pd.DatetimeIndex(values))
        elif pd.api.types.is_numeric_dtype(values):
            canonical[column] = values.astype("float64").to_numpy()
        else:
            canonical[column] = values.astype(str).to_numpy(dtype=object)
    hashed = pd.util.hash_pandas_object(canonical, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_power_prices(frame: pd.DataFrame, path: Path) -> str:
    """Write the frame atomically as Parquet; returns the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, engine="pyarrow")
    os.replace(tmp, path)
    return _sha256_file(path)


def read_manifest(directory: Path = POWER_PRICE_DIR) -> dict[str, Any]:
    """Manifest of a price directory (empty skeleton if none exists).

    Raises:
        PowerPriceDataError: if the manifest exists but is unreadable (never silently replaced).
    """
    path = directory / MANIFEST_NAME
    if not path.exists():
        return {"schema_version": MANIFEST_SCHEMA_VERSION, "zones": {}}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PowerPriceDataError(f"Manifest {path} unlesbar: {exc}") from None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("zones"), dict):
        raise PowerPriceDataError(f"Manifest {path} ohne 'zones'.")
    return manifest


def _write_manifest(directory: Path, manifest: Mapping[str, Any]) -> None:
    _atomic_write_bytes(directory / MANIFEST_NAME,
                        (json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=False) + "\n").encode("utf-8"))


# ---------------------------------------------------------------------------------------------------------------------
# Fetch orchestration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ZoneDataset:
    """Validated hourly prices of one zone plus the report that goes into the manifest."""

    zone: str
    frame: pd.DataFrame
    report: dict[str, Any]


def _load_or_fetch(batch: BatchSpec, raw_dir: Path | None, refresh: bool,
                   get_source: Callable[[], DayAheadSource]) -> tuple[str, str, pd.Timestamp]:
    """Raw XML of a batch from the cache or the API → (xml, origin, retrieval time UTC)."""
    cache = None if raw_dir is None else raw_dir / batch.zone / batch.cache_name
    if cache is not None and cache.exists() and not refresh:
        try:
            xml_text = gzip.decompress(cache.read_bytes()).decode("utf-8")
            retrieved = pd.Timestamp(cache.stat().st_mtime, unit="s", tz="UTC")
            return xml_text, "cache", retrieved
        except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError) as exc:
            logger.warning("⚠️  Rohcache %s unlesbar (%s) - lade neu.", cache.name, exc)
    xml_text = get_source().get_day_ahead_xml(batch.eic, batch.start_utc, batch.end_utc)
    retrieved = pd.Timestamp.now(tz="UTC")
    if cache is not None:
        try:
            _atomic_write_bytes(cache, gzip.compress(xml_text.encode("utf-8"), mtime=0))
        except OSError as exc:
            logger.warning("⚠️  Rohcache %s nicht geschrieben: %s", cache, exc)
    return xml_text, "api", retrieved


def fetch_zone(zone: str, first_day: str | date | pd.Timestamp = DEFAULT_FIRST_DAY,
               last_day: str | date | pd.Timestamp = DEFAULT_LAST_DAY, *, source: DayAheadSource | None = None,
               raw_dir: Path | None = POWER_PRICE_DIR / RAW_DIR_NAME, refresh: bool = False) -> ZoneDataset:
    """Fetch (or re-parse from the raw cache), aggregate and validate one zone.

    The API client is created lazily - a fully cached zone needs no token.

    Raises:
        EntsoeFetchError: transport or API errors (after retries).
        PowerPriceDataError: structural or causal violations.
    """
    bz = resolve_zone(zone)
    start_utc, end_utc = delivery_window_utc(first_day, last_day)
    holder: list[DayAheadSource] = [source] if source is not None else []

    def get_source() -> DayAheadSource:
        if not holder:
            holder.append(EntsoeApiClient())
        return holder[0]

    parts: list[pd.DataFrame] = []
    batches: list[dict[str, Any]] = []
    latest_retrieval: pd.Timestamp | None = None
    for batch in plan_batches(bz, first_day, last_day):
        xml_text, origin, retrieved = _load_or_fetch(batch, raw_dir, refresh, get_source)
        parsed = parse_day_ahead_document(xml_text, expected_eic=batch.eic)
        stamps = pd.DatetimeIndex(parsed.points["timestamp_utc"])
        inside = (stamps >= batch.start_utc) & (stamps < batch.end_utc)
        points = parsed.points.loc[inside]
        if len(points):
            published = publication_schedule(pd.DatetimeIndex(points["timestamp_utc"]).floor("h"))["published_by_utc"]
            if published.max() > retrieved:
                raise PowerPriceDataError(f"{batch.cache_name}: Preise für {published.idxmax()} vor ihrer "
                                          f"Veröffentlichung ({published.max()}) abgerufen ({retrieved}).")
        latest_retrieval = retrieved if latest_retrieval is None else max(latest_retrieval, retrieved)
        parts.append(points)
        batches.append({
            "segment": batch.segment, "eic": batch.eic, "start_utc": str(batch.start_utc),
            "end_utc": str(batch.end_utc), "cache_file": batch.cache_name, "origin": origin,
            "retrieved_at_utc": str(retrieved), "raw_sha256": _sha256_bytes(xml_text.encode("utf-8")),
            "mtus_outside_batch": int((~inside).sum()), **parsed.report,
        })
        logger.info("📥 %s %s %s → %s: %s, %d MTU%s", bz.key, batch.segment, batch.start_utc.date(),
                    batch.end_utc.date(), origin, len(points), " (keine Daten)" if parsed.no_data else "")
    points = pd.concat(parts, ignore_index=True) if parts else _empty_points()
    hourly, aggregation = aggregate_hourly(points)
    frame, build = build_price_frame(bz, hourly, start_utc, end_utc)
    validation = validate_power_prices(frame, bz, fetched_at_utc=latest_retrieval)
    for key in ("resolution_mismatch_hours", "conflicting_mtus", "pre_golive_intrahour_variation_hours"):
        if aggregation[key]:
            logger.warning("⚠️  %s: %s = %d", bz.key, key, aggregation[key])
    report = {
        "zone": bz.key, "name": bz.name, "segments": [
            {"eic": s.eic, "label": s.label, "start_utc": None if s.start_utc is None else str(s.start_utc),
             "end_utc": None if s.end_utc is None else str(s.end_utc)} for s in bz.segments],
        "first_delivery_day": str(_as_day(first_day).date()), "last_delivery_day": str(_as_day(last_day).date()),
        "batches": batches, "aggregation": aggregation, "build": build, "validation": validation,
        "dropped_sequences_total": dict(sum((Counter(b.get("dropped_sequences", {})) for b in batches), Counter())),
        "periods_not_one_delivery_day_total": sum(b.get("periods_not_one_delivery_day", 0) for b in batches),
    }
    return ZoneDataset(bz.key, frame, report)


def _library_versions() -> dict[str, str]:
    import pyarrow  # local import: only needed for provenance

    return {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
            "pyarrow": pyarrow.__version__, "requests": requests.__version__}


def store_zone(dataset: ZoneDataset, directory: Path = POWER_PRICE_DIR) -> dict[str, Any]:
    """Persist a zone and merge its entry into the manifest; returns the manifest entry."""
    first, last = dataset.report["first_delivery_day"], dataset.report["last_delivery_day"]
    path = price_file(dataset.zone, first, last, directory)
    manifest = read_manifest(directory)
    sha = save_power_prices(dataset.frame, path)
    entry = {
        "file": path.name, "sha256": sha, "content_sha256": content_sha256(dataset.frame),
        "stored_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "libraries": _library_versions(), **dataset.report,
    }
    manifest["schema_version"] = MANIFEST_SCHEMA_VERSION
    manifest["source"] = {
        "api": API_URL, "documentType": DOCUMENT_TYPE_PRICES, "contract_MarketAgreement.type": CONTRACT_TYPE_DAY_AHEAD,
        "sdac_sequence": SDAC_SEQUENCE, "market_tz": MARKET_TZ, "batching": "calendar year per EIC segment",
    }
    manifest["rules"] = {
        "hourly": "mean over complete hours; SDAC resolution 60 min before 2025-10-01, 15 min from then",
        "ffill": f"interior gaps ≤ {MAX_FFILL_HOURS} h within one EIC segment, flagged quality='ffill'",
        "publication": f"published_by = D-1 {PUBLICATION_DEADLINE_HOUR_LOCAL}:00 {MARKET_TZ}, gate closure "
                       f"D-1 {GATE_CLOSURE_HOUR_LOCAL}:00 (regular schedule, not measured)",
        "plausibility_bounds_eur_mwh": list(PRICE_PLAUSIBILITY_BOUNDS),
    }
    manifest["zones"][dataset.zone] = entry
    _write_manifest(directory, manifest)
    return entry


# ---------------------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------------------
def load_power_prices(zone: str, start_date: object | None = None, end_date: object | None = None, *,
                      as_of: object | None = None, directory: Path = POWER_PRICE_DIR, path: Path | None = None,
                      verify_checksum: bool = True, validate: bool = True) -> pd.DataFrame:
    """Hourly day-ahead prices of a zone from the verified Parquet cache.

    Args:
        zone: Zone key or alias (``"DE_LU"``, ``"IT"`` → ``IT_NORD``); use ``power_zone_mapping.zone_for_ticker``
            to go from a ticker to its zone.
        start_date, end_date: Inclusive bounds on ``timestamp_utc`` (hour start); naive values are read as UTC.
            For whole CET/CEST delivery days filter on the ``delivery_day`` column instead.
        as_of: Point-in-time cut: only hours whose auction was published by then (``published_by_utc ≤ as_of``).
        directory / path: Storage location (default ``data/fundamental/power_prices``).
        verify_checksum: Compare the file's SHA-256 with ``manifest.json`` (warns if no entry exists).
        validate: Run ``validate_power_prices`` (schema, flags, causal schedule).

    Raises:
        FileNotFoundError: no stored file for the zone.
        PowerPriceDataError: checksum mismatch or schema/consistency violation.
    """
    bz = resolve_zone(zone)
    file = path if path is not None else price_file(bz.key, directory=directory)
    if not file.exists():
        raise FileNotFoundError(f"{file} fehlt - erst `python3 -m src.data.entsoe_fetcher --zones {bz.key}` ausführen.")
    if verify_checksum:
        entry = read_manifest(file.parent)["zones"].get(bz.key)
        if entry is None or entry.get("file") != file.name:
            logger.warning("⚠️  %s: kein Manifest-Eintrag - Prüfsumme nicht verifiziert.", file.name)
        elif _sha256_file(file) != entry.get("sha256"):
            raise PowerPriceDataError(f"{file.name}: SHA-256 weicht vom Manifest ab.")
    try:
        frame = pd.read_parquet(file, engine="pyarrow")
    except (OSError, ValueError) as exc:
        raise PowerPriceDataError(f"{file.name} unlesbar: {exc}") from None
    if validate:
        validate_power_prices(frame, bz)
    if start_date is not None or end_date is not None:
        frame = frame.loc[None if start_date is None else _as_utc(start_date):
                          None if end_date is None else _as_utc(end_date)]
    if as_of is not None:
        frame = frame[frame["published_by_utc"] <= _as_utc(as_of)]
    return frame


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def _summary_row(zone: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    validation = entry["validation"]
    hours = validation["hours"]
    return {
        "zone": zone, "rows": validation["rows"], "first_valid": (validation["first_valid_utc"] or "-")[:16],
        "ok": hours["ok"], "ffill": hours["ffill"], "missing": hours["missing"],
        "miss_after_start": validation["missing_after_first_valid"],
        "min": validation["price_min"], "max": validation["price_max"], "neg_h": validation["negative_hours"],
        "oob_h": validation["out_of_bounds_hours"], "stale24": validation["stale_runs_ge_24h"],
        "seq_dropped": sum(entry.get("dropped_sequences_total", {}).values()), "sha256": entry["sha256"][:12],
    }


def run_fetch(zones: Sequence[str], first_day: str, last_day: str, directory: Path, *, refresh: bool = False,
              source: DayAheadSource | None = None) -> int:
    """Fetch → validate → store every zone; one zone's failure does not stop the others. Returns an exit code."""
    rows: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    for zone in zones:
        try:
            dataset = fetch_zone(zone, first_day, last_day, source=source, raw_dir=directory / RAW_DIR_NAME,
                                 refresh=refresh)
            entry = store_zone(dataset, directory)
        except EntsoeAuthError as exc:
            logger.error("❌ %s", exc)
            return 4
        except (EntsoeFetchError, PowerPriceDataError, OSError, ValueError) as exc:
            failures[zone] = str(exc)
            logger.error("❌ %s: %s", zone, exc)
            continue
        rows.append(_summary_row(dataset.zone, entry))
    if rows:
        print("\n" + pd.DataFrame(rows).to_string(index=False))
    print(f"\nGespeichert in {directory} | fehlgeschlagen: {failures or 'keine'}")
    return 1 if failures else 0


def run_verify(zones: Sequence[str] | None, directory: Path) -> int:
    """Checksums + schema of stored zones (all manifest zones by default)."""
    try:
        manifest = read_manifest(directory)
    except PowerPriceDataError as exc:
        logger.error("❌ %s", exc)
        return 3
    targets = list(zones) if zones else list(manifest["zones"])
    rows, status = [], 0
    for zone in targets:
        key = resolve_zone(zone).key
        entry = manifest["zones"].get(key)
        try:
            if entry is None:
                raise PowerPriceDataError(f"{key}: kein Manifest-Eintrag.")
            frame = load_power_prices(key, path=directory / entry["file"])
            if content_sha256(frame) != entry["content_sha256"]:
                raise PowerPriceDataError(f"{key}: Inhalts-Hash weicht ab.")
        except (PowerPriceDataError, FileNotFoundError, OSError) as exc:
            logger.error("❌ %s", exc)
            status = 3
            continue
        rows.append(_summary_row(key, entry))
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
    return status


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="ENTSO-E Day-Ahead-Preise (A44) je Gebotszone → Parquet-Cache.")
    parser.add_argument("--zones", nargs="+", default=None,
                        help=f"Zonen (Default Abruf: {' '.join(DOWNLOAD_ZONES)}; --verify: alle im Manifest)")
    parser.add_argument("--start", default=DEFAULT_FIRST_DAY, help="erster Liefertag CET (inklusive)")
    parser.add_argument("--end", default=DEFAULT_LAST_DAY, help="letzter Liefertag CET (inklusive)")
    parser.add_argument("--out", type=Path, default=POWER_PRICE_DIR, help="Zielverzeichnis")
    parser.add_argument("--refresh", action="store_true", help="Rohcache ignorieren und neu abrufen")
    parser.add_argument("--verify", action="store_true", help="nur gespeicherte Dateien prüfen")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    if args.verify:
        return run_verify(args.zones, args.out)
    return run_fetch(args.zones or list(DOWNLOAD_ZONES), args.start, args.end, args.out, refresh=args.refresh)


if __name__ == "__main__":
    sys.exit(main())
