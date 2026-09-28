"""ENTSO-E wind & solar: forecast (A69) vs. actual generation (A75) per zone, 2018-2026 - data layer of Frontier 3.

Research data only - no signal, no veto. Built next to ``entsoe_fetcher`` (day-ahead prices, §4f) and shares its
transport (pacing, retries, token redaction) and XML primitives; that module is not changed.

Pipeline
--------
1. Batches: one request per zone, series and CET/CEST calendar year (ENTSO-E serves at most one year per request).
   Series: ``actual`` = A75 "Actual generation per production type" (processType A16), one request per production
   type (psrType B16 solar, B18 wind offshore, B19 wind onshore); ``forecast_da`` = A69 "Wind and solar forecast"
   day-ahead (processType A01) and ``forecast_id`` = A69 intraday (processType A40), each one request for all types.
2. Zones (checked live 2026-09-28): ``DE_LU`` is served as **Germany** (EIC ``10Y1001A1001A83F``) for the whole
   period - the DE-LU bidding zone (``…A82H``) has A75/A69-A01 only from delivery day 2018-10-01 (DE-AT-LU before),
   Germany without Luxembourg is one consistent series (LU: 0.6 % of the DE-LU solar and 0.4 % of its wind output on
   2025-06-01; DE-LU = DE + LU to the MW). ``ES`` = ``10YES-REE------0``, ``FR`` = ``10YFR-RTE------C``. Offshore wind
   exists in DE and FR (FR only from late 2022); ES has none.
3. Transport: ``entsoe_fetcher.EntsoeApiClient`` primitives (≥ 0.25 s between calls, exponential backoff on
   timeouts/429/5xx, ``Retry-After`` honoured, 401/403 fatal, token from ``ENTSOE_API_KEY`` only, redacted). ENTSO-E
   answers "no matching data" with HTTP 200 *or* 400 and an acknowledgement → empty batch. Raw answers are cached
   gzip-compressed under ``data/fundamental/imbalance/raw/<ZONE>/`` (resumable, re-parseable without token; the
   cache pins the vintage - ENTSO-E revises generation data silently).
4. Parsing (own, namespace-agnostic): ``GL_MarketDocument`` of the requested type/process; per TimeSeries only
   *generation* (``inBiddingZone_Domain`` = requested EIC; ``outBiddingZone_Domain`` series = consumption, e.g. of
   storage, are dropped and counted), production type B16/B18/B19, unit ``MAW`` (MW, average over the MTU). Curve
   type A03 (variable-sized blocks: a point holds until the next position, the last one until the period end) is
   expanded; with A01 an omitted position is missing. Resolutions PT15M/PT30M/PT60M.
5. Hourly grid: mean over **complete** hours only (all MTUs of one resolution present; the finest complete
   resolution wins; conflicting duplicate MTUs → missing). Index = hour start UTC over the full requested window;
   nothing is filled - an hour ENTSO-E does not serve stays NaN.
6. Derived: ``delta_da_mw`` = actual − day-ahead forecast (MW = MWh per hour), ``delta_da_pct`` = delta / forecast
   (NaN if the forecast is below ``PCT_FLOOR_MW``); the same for the intraday forecast (``*_id_*``).
7. Causal timing (Transparency Regulation 543/2013; the API carries no historical publication time, so all three are
   schedule-derived bounds, not measurements):
   * day-ahead forecast (Art. 14(1)(d)): ``forecast_da_published_by_utc`` = D−1 18:00 CET/CEST;
   * intraday forecast (Art. 14(1)(d), "regularly updated"; ENTSO-E keeps only the last update, vintage unknown):
     ``forecast_id_published_by_utc`` = hour start (a forecast is issued before its delivery hour);
   * actual generation (Art. 16(1)(b), "no later than one hour after the operational period"):
     ``actual_published_by_utc`` = hour end + ``ACTUAL_PUBLICATION_LAG`` (1 h). Real TSO delays are not modelled.
   ``load_imbalance(..., as_of=t)`` masks every value not yet published at ``t``.
8. Storage: ``data/fundamental/imbalance/<ZONE>_wind_solar_2018_2026.parquet`` (gitignored) + ``manifest.json``
   (versioned: SHA-256 and content hash per file, per-batch raw SHA-256 and parse report, coverage and soft
   plausibility report, request parameters without token, library versions).

Schema (index ``timestamp_utc``: hour start, tz UTC, gap-free hourly)
    zone, eic                            str
    delivery_day                         datetime64 (naive)  CET/CEST date of the hour
    actual_published_by_utc              datetime64[UTC]     hour end + 1 h
    forecast_da_published_by_utc         datetime64[UTC]     D−1 18:00 CET/CEST
    forecast_id_published_by_utc         datetime64[UTC]     hour start
    per generation type g of the zone (``solar``, ``wind_onshore``, ``wind_offshore``):
    g_actual_mw, g_forecast_da_mw, g_forecast_id_mw     float64  hourly mean MW (NaN = missing)
    g_n_mtu_actual, g_n_mtu_da, g_n_mtu_id              int16    MTUs averaged (0 if missing)
    g_delta_da_mw, g_delta_da_pct, g_delta_id_mw, g_delta_id_pct   float64

Usage::

    python3 -m src.data.imbalance_fetcher                                  # DE_LU ES FR, 2018-01-01 → 2026-09-25
    python3 -m src.data.imbalance_fetcher --download-only --time-budget 150  # raw cache only (resumable, no pyarrow)
    python3 -m src.data.imbalance_fetcher --verify                         # checksums + schema of the stored files

    from src.data.imbalance_fetcher import load_imbalance
    df = load_imbalance("ES", "2024-01-01", "2024-12-31 23:00", as_of="2024-06-03 11:00")
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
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
from src.data.entsoe_fetcher import (
    _RETRYABLE_EXCEPTIONS,
    MARKET_TZ,
    RETRYABLE_STATUS,
    EntsoeApiClient,
    EntsoeAuthError,
    EntsoeFetchError,
    EntsoeRequestError,
    _acknowledgement_reason,
    _api_time,
    _as_day,
    _as_utc,
    _child,
    _children,
    _descendant_text,
    _epoch_ns,
    _is_no_data,
    _local,
    _resolution_minutes,
    _sha256_bytes,
    _sha256_file,
    _text,
    _utc_stamp,
    delivery_day_start_utc,
    delivery_window_utc,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Registry and constants
# ---------------------------------------------------------------------------------------------------------------------
DEFAULT_FIRST_DAY: Final[str] = "2018-01-01"   # first delivery day (inclusive)
DEFAULT_LAST_DAY: Final[str] = "2026-09-25"    # last delivery day (inclusive) - same end as the price layer (§4f)

SOLAR: Final[str] = "solar"
WIND_ONSHORE: Final[str] = "wind_onshore"
WIND_OFFSHORE: Final[str] = "wind_offshore"
PSR_OF_TYPE: Final[dict[str, str]] = {SOLAR: "B16", WIND_OFFSHORE: "B18", WIND_ONSHORE: "B19"}
TYPE_OF_PSR: Final[dict[str, str]] = {psr: gen for gen, psr in PSR_OF_TYPE.items()}

SERIES_ACTUAL: Final[str] = "actual"
SERIES_DA: Final[str] = "forecast_da"
SERIES_ID: Final[str] = "forecast_id"
SERIES: Final[tuple[str, ...]] = (SERIES_ACTUAL, SERIES_DA, SERIES_ID)
# series → (documentType, processType); A75 is requested per production type, A69 for all types at once
SERIES_REQUEST: Final[dict[str, tuple[str, str]]] = {
    SERIES_ACTUAL: ("A75", "A16"), SERIES_DA: ("A69", "A01"), SERIES_ID: ("A69", "A40")}
SERIES_PER_PSR: Final[frozenset[str]] = frozenset({SERIES_ACTUAL})
SERIES_SUFFIX: Final[dict[str, str]] = {SERIES_ACTUAL: "actual", SERIES_DA: "da", SERIES_ID: "id"}

FORECAST_DA_DEADLINE_HOUR_LOCAL: Final[int] = 18        # Art. 14(1)(d): D−1 18:00 Brussels time
ACTUAL_PUBLICATION_LAG: Final[pd.Timedelta] = pd.Timedelta(hours=1)   # Art. 16(1)(b): ≤ 1 h after the MTU
PCT_FLOOR_MW: Final[float] = 100.0                     # percentage deviation only above this forecast level
UNIT_MW: Final[str] = "MAW"
VALUE_TOLERANCE_MW: Final[float] = 1e-6
FROZEN_RUN_HOURS: Final[int] = 6                       # soft report: identical non-zero values for ≥ 6 h

IMBALANCE_DIR: Final[Path] = DATA_DIR / "fundamental" / "imbalance"
RAW_DIR_NAME: Final[str] = "raw"
MANIFEST_NAME: Final[str] = "manifest.json"
MANIFEST_SCHEMA_VERSION: Final[int] = 1
INDEX_NAME: Final[str] = "timestamp_utc"
COMMON_COLUMNS: Final[tuple[str, ...]] = (
    "zone", "eic", "delivery_day", "actual_published_by_utc", "forecast_da_published_by_utc",
    "forecast_id_published_by_utc")
TYPE_FIELDS: Final[tuple[str, ...]] = (
    "actual_mw", "forecast_da_mw", "forecast_id_mw", "n_mtu_actual", "n_mtu_da", "n_mtu_id",
    "delta_da_mw", "delta_da_pct", "delta_id_mw", "delta_id_pct")
_VALUE_COLUMN: Final[dict[str, str]] = {SERIES_ACTUAL: "actual_mw", SERIES_DA: "forecast_da_mw",
                                        SERIES_ID: "forecast_id_mw"}
_MTU_COLUMN: Final[dict[str, str]] = {SERIES_ACTUAL: "n_mtu_actual", SERIES_DA: "n_mtu_da", SERIES_ID: "n_mtu_id"}
_PUBLISHED_COLUMN: Final[dict[str, str]] = {SERIES_ACTUAL: "actual_published_by_utc",
                                            SERIES_DA: "forecast_da_published_by_utc",
                                            SERIES_ID: "forecast_id_published_by_utc"}
_NS_PER_MINUTE: Final[int] = 60_000_000_000


class ImbalanceDataError(ValueError):
    """Parsed or stored generation data violate the schema or a causal/consistency rule."""


@dataclass(frozen=True, slots=True)
class ImbalanceZone:
    """One zone of the data layer: the EIC actually requested and the generation types stored."""

    key: str
    eic: str
    name: str
    gen_types: tuple[str, ...]


ZONES: Final[dict[str, ImbalanceZone]] = {
    "DE_LU": ImbalanceZone("DE_LU", "10Y1001A1001A83F",
                           "Deutschland (Land, 2018-2026 durchgehend; DE-LU ohne LU < 1 %)",
                           (SOLAR, WIND_ONSHORE, WIND_OFFSHORE)),
    "ES": ImbalanceZone("ES", "10YES-REE------0", "Spanien", (SOLAR, WIND_ONSHORE)),
    "FR": ImbalanceZone("FR", "10YFR-RTE------C", "Frankreich (Offshore ab 2022)", (SOLAR, WIND_ONSHORE, WIND_OFFSHORE)),
}
DEFAULT_ZONES: Final[tuple[str, ...]] = tuple(ZONES)


def resolve_imbalance_zone(zone: str | ImbalanceZone) -> ImbalanceZone:
    """Registered zone by key (``DE_LU``, ``ES``, ``FR``).

    Raises:
        KeyError: unknown zone.
    """
    if isinstance(zone, ImbalanceZone):
        return zone
    key = str(zone).upper()
    if key not in ZONES:
        raise KeyError(f"Zone {zone!r} nicht registriert (bekannt: {', '.join(ZONES)}).")
    return ZONES[key]


def type_columns(gen_type: str) -> list[str]:
    """Column names of one generation type."""
    return [f"{gen_type}_{field}" for field in TYPE_FIELDS]


def frame_columns(zone: str | ImbalanceZone) -> list[str]:
    """All columns of a zone's frame in storage order."""
    z = resolve_imbalance_zone(zone)
    return [*COMMON_COLUMNS, *(c for g in z.gen_types for c in type_columns(g))]


# ---------------------------------------------------------------------------------------------------------------------
# Publication schedule
# ---------------------------------------------------------------------------------------------------------------------
def publication_schedule(index_utc: pd.DatetimeIndex) -> pd.DataFrame:
    """Delivery day and the regulatory publication bounds of every hour (see module docstring, step 7).

    Wall-clock arithmetic on the naive local date keeps 18:00 correct across DST changes.
    """
    if index_utc.tz is None or str(index_utc.tz) != "UTC":
        raise ValueError("publication_schedule erwartet einen UTC-Index.")
    index_utc = pd.DatetimeIndex(index_utc).as_unit("ns")
    day = index_utc.tz_convert(MARKET_TZ).tz_localize(None).normalize()
    da = ((day - pd.Timedelta(days=1)) + pd.Timedelta(hours=FORECAST_DA_DEADLINE_HOUR_LOCAL)
          ).tz_localize(MARKET_TZ).tz_convert("UTC")
    return pd.DataFrame({
        "delivery_day": day.as_unit("ns"),
        "actual_published_by_utc": (index_utc + pd.Timedelta(hours=1) + ACTUAL_PUBLICATION_LAG).as_unit("ns"),
        "forecast_da_published_by_utc": da.as_unit("ns"),
        "forecast_id_published_by_utc": index_utc,
    }, index=index_utc)


# ---------------------------------------------------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class BatchSpec:
    """One request: a calendar-year slice of one series (and production type for A75) of a zone."""

    zone: str
    eic: str
    series: str
    psr_type: str | None
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp

    @property
    def document_type(self) -> str:
        return SERIES_REQUEST[self.series][0]

    @property
    def process_type(self) -> str:
        return SERIES_REQUEST[self.series][1]

    @property
    def cache_name(self) -> str:
        """File name of the gzip-compressed raw answer."""
        psr = self.psr_type or "ALL"
        return (f"{self.zone}_{self.series}_{psr}_{self.eic}_{_api_time(self.start_utc)}_"
                f"{_api_time(self.end_utc)}.xml.gz")

    def params(self) -> dict[str, str]:
        """Request parameters without the token."""
        params = {"documentType": self.document_type, "processType": self.process_type, "in_Domain": self.eic,
                  "periodStart": _api_time(self.start_utc), "periodEnd": _api_time(self.end_utc)}
        if self.psr_type is not None:
            params["psrType"] = self.psr_type
        return params


def plan_batches(zone: str | ImbalanceZone, first_day: str | date | pd.Timestamp = DEFAULT_FIRST_DAY,
                 last_day: str | date | pd.Timestamp = DEFAULT_LAST_DAY,
                 series: Sequence[str] = SERIES) -> list[BatchSpec]:
    """Year slices (CET/CEST calendar years) × series (× production type for A75), in time order per series.

    The slices of one series are disjoint and cover ``delivery_window_utc(first_day, last_day)`` without gaps.
    """
    z = resolve_imbalance_zone(zone)
    if unknown := [s for s in series if s not in SERIES_REQUEST]:
        raise ValueError(f"Unbekannte Reihen: {unknown}")
    start, end = delivery_window_utc(first_day, last_day)
    batches: list[BatchSpec] = []
    for name in series:
        psr_types: list[str | None] = ([PSR_OF_TYPE[g] for g in z.gen_types] if name in SERIES_PER_PSR else [None])
        for psr in psr_types:
            for year in range(_as_day(first_day).year, _as_day(last_day).year + 1):
                lo = max(start, delivery_day_start_utc(f"{year}-01-01"))
                hi = min(end, delivery_day_start_utc(f"{year + 1}-01-01"))
                if lo < hi:
                    batches.append(BatchSpec(z.key, z.eic, name, psr, lo, hi))
    return batches


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
class GenerationSource(Protocol):
    """Anything that returns the raw XML of one batch."""

    def get_generation_xml(self, batch: BatchSpec) -> str: ...


class ImbalanceApiClient(EntsoeApiClient):
    """A69/A75 client on the transport of ``EntsoeApiClient`` (pacing, backoff, redaction, token from env)."""

    def get_generation_xml(self, batch: BatchSpec) -> str:
        """Raw XML of one batch (GL_MarketDocument or a "no matching data" acknowledgement).

        Raises:
            EntsoeAuthError: HTTP 401/403.
            EntsoeRequestError: other non-retryable HTTP errors or request exceptions.
            EntsoeFetchError: retryable failures persisted over ``RetryPolicy.max_attempts``.
        """
        params = {"securityToken": self._token, **batch.params()}
        label = (f"{batch.document_type}/{batch.process_type} {batch.eic} {batch.psr_type or 'ALL'} "
                 f"{params['periodStart']}→{params['periodEnd']}")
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
# XML parsing
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ParsedGeneration:
    """MTU-level values of one document.

    Attributes:
        points: ``timestamp_utc`` (MTU start), ``psr_type``, ``value`` (MW, NaN = missing position),
            ``resolution_min``.
        no_data: the document is ENTSO-E's "no matching data" acknowledgement.
        report: counters (time series seen/accepted/dropped, business/curve types, resolutions, negatives).
    """

    points: pd.DataFrame
    no_data: bool
    report: dict[str, Any]


def _empty_points() -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp_utc": pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
        "psr_type": pd.Series([], dtype=object),
        "value": np.array([], dtype=float),
        "resolution_min": np.array([], dtype=np.int16),
    })


def parse_generation_document(xml_text: str, *, expected_eic: str, series: str,
                              psr_types: Sequence[str] = tuple(TYPE_OF_PSR)) -> ParsedGeneration:
    """Parse an A69/A75 answer into MTU values of the generation types ``psr_types``.

    Raises:
        EntsoeRequestError: not XML, an acknowledgement other than "no matching data", or an unexpected document.
        ImbalanceDataError: structural violations (unit, domain, resolution, positions, curve type).
    """
    doc_type, process_type = SERIES_REQUEST[series]
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError as exc:
        raise EntsoeRequestError(f"Antwort ist kein gültiges XML: {exc}") from None
    kind = _local(root.tag)
    if kind == "Acknowledgement_MarketDocument":
        reason = _acknowledgement_reason(xml_text)
        if _is_no_data(reason):
            return ParsedGeneration(_empty_points(), True, {"no_data": True, "reason": reason})
        raise EntsoeRequestError(f"ENTSO-E-Acknowledgement: {reason}")
    if kind != "GL_MarketDocument":
        raise EntsoeRequestError(f"Unerwarteter Dokumenttyp {kind!r}.")
    got_type, got_process = _text(root, "type"), _text(root, "process.processType")
    if got_type is not None and got_type != doc_type:
        raise EntsoeRequestError(f"Dokumenttyp {got_type} statt {doc_type}.")
    if got_process is not None and got_process != process_type:
        raise EntsoeRequestError(f"Prozesstyp {got_process} statt {process_type}.")

    stamps: list[np.ndarray] = []
    values_out: list[np.ndarray] = []
    resolutions: list[np.ndarray] = []
    psr_out: list[np.ndarray] = []
    dropped_consumption = 0
    dropped_psr: Counter[str] = Counter()
    business_types: Counter[str] = Counter()
    curve_types: Counter[str] = Counter()
    periods_by_resolution: Counter[int] = Counter()
    n_series = n_accepted = omitted_a03 = missing_positions = negative_values = 0

    for ts in _children(root, "TimeSeries"):
        n_series += 1
        in_domain = _text(ts, "inBiddingZone_Domain.mRID")
        out_domain = _text(ts, "outBiddingZone_Domain.mRID")
        if in_domain is None:
            if out_domain is None:
                raise ImbalanceDataError("TimeSeries ohne in-/outBiddingZone_Domain.")
            if out_domain != expected_eic:
                raise ImbalanceDataError(f"outBiddingZone_Domain {out_domain} ≠ angefragte EIC {expected_eic}.")
            dropped_consumption += 1
            continue
        if in_domain != expected_eic:
            raise ImbalanceDataError(f"inBiddingZone_Domain {in_domain} ≠ angefragte EIC {expected_eic}.")
        psr = _descendant_text(ts, "psrType")
        if psr is None or psr not in psr_types:
            dropped_psr[psr or "None"] += 1
            continue
        n_accepted += 1
        unit = _text(ts, "quantity_Measure_Unit.name")
        if unit != UNIT_MW:
            raise ImbalanceDataError(f"Einheit {unit} statt {UNIT_MW}.")
        business_types[_text(ts, "businessType") or "None"] += 1
        curve = _text(ts, "curveType") or "A01"
        if curve not in ("A01", "A03"):
            raise ImbalanceDataError(f"Kurventyp {curve} nicht unterstützt.")
        curve_types[curve] += 1
        for period in _children(ts, "Period"):
            interval = _child(period, "timeInterval")
            if interval is None:
                raise ImbalanceDataError("Period ohne timeInterval.")
            start = _utc_stamp(_text(interval, "start"), "Period-Start")
            end = _utc_stamp(_text(interval, "end"), "Period-Ende")
            try:
                res = _resolution_minutes(_text(period, "resolution"))
            except ValueError as exc:
                raise ImbalanceDataError(str(exc)) from None
            span = (end - start) / pd.Timedelta(minutes=1)
            if span <= 0 or span % res:
                raise ImbalanceDataError(f"Period {start} → {end} ist kein Vielfaches von {res} min.")
            n_slots = int(span // res)
            values: dict[int, float] = {}
            for point in _children(period, "Point"):
                position, quantity = _text(point, "position"), _text(point, "quantity")
                if position is None or quantity is None:
                    raise ImbalanceDataError(f"Point ohne position/quantity in {start}.")
                pos = int(position)
                if not 1 <= pos <= n_slots:
                    raise ImbalanceDataError(f"Position {pos} außerhalb 1…{n_slots} in Period {start}.")
                if pos in values:
                    raise ImbalanceDataError(f"Position {pos} doppelt in Period {start}.")
                values[pos] = float(quantity)
            slot_values = np.full(n_slots, np.nan)
            if curve == "A03":  # a point holds until the next position; nothing before position 1 is invented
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
            negative_values += int((slot_values < 0).sum())
            periods_by_resolution[res] += 1
            stamps.append(start.value + np.arange(n_slots, dtype=np.int64) * (res * _NS_PER_MINUTE))
            values_out.append(slot_values)
            resolutions.append(np.full(n_slots, res, dtype=np.int16))
            psr_out.append(np.full(n_slots, psr, dtype=object))

    points = _empty_points() if not stamps else pd.DataFrame({
        "timestamp_utc": pd.to_datetime(np.concatenate(stamps), unit="ns", utc=True).as_unit("ns"),
        "psr_type": np.concatenate(psr_out),
        "value": np.concatenate(values_out),
        "resolution_min": np.concatenate(resolutions),
    })
    report: dict[str, Any] = {
        "no_data": False, "n_timeseries": n_series, "n_accepted": n_accepted,
        "dropped_consumption_series": dropped_consumption, "dropped_psr_types": dict(dropped_psr),
        "business_types": dict(business_types), "curve_types": dict(curve_types),
        "periods_by_resolution_min": {str(k): v for k, v in periods_by_resolution.items()},
        "a03_repeated_positions": omitted_a03, "missing_positions": missing_positions,
        "negative_values": negative_values, "n_mtu": len(points),
    }
    return ParsedGeneration(points, False, report)


# ---------------------------------------------------------------------------------------------------------------------
# MTU → hourly
# ---------------------------------------------------------------------------------------------------------------------
def aggregate_hourly(points: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Hourly mean MW per production type from MTU values (complete hours only).

    Per MTU, duplicates with equal values collapse and conflicting ones become NaN. Per hour and production type the
    finest complete resolution is used; an hour without any complete resolution is omitted (= missing).

    Returns:
        (frame with columns ``timestamp_utc`` (hour start), ``psr_type``, ``value``, ``n_mtu``; report).
    """
    report: dict[str, Any] = {"conflicting_mtus": 0, "incomplete_hours": 0, "resolution_mismatch_hours": 0,
                              "hours_by_resolution_min": {}}
    empty = pd.DataFrame({"timestamp_utc": pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
                          "psr_type": pd.Series([], dtype=object), "value": np.array([], dtype=float),
                          "n_mtu": np.array([], dtype=np.int16)})
    if points.empty:
        return empty, report
    per_mtu = points.groupby(["psr_type", "timestamp_utc", "resolution_min"], sort=True)["value"].agg(
        vmin="min", vmax="max", n="size", n_valid="count")
    conflict = ((per_mtu["vmax"] - per_mtu["vmin"]).abs() > VALUE_TOLERANCE_MW) | (
        (per_mtu["n_valid"] > 0) & (per_mtu["n_valid"] < per_mtu["n"]))
    report["conflicting_mtus"] = int(conflict.sum())
    mtu = per_mtu["vmin"].where(~conflict).rename("value").reset_index()
    mtu["hour"] = mtu["timestamp_utc"].dt.floor("h")
    per_hour = mtu.groupby(["psr_type", "hour", "resolution_min"], sort=True)["value"].agg(
        mean="mean", n_valid="count").reset_index()
    per_hour["expected"] = 60 // per_hour["resolution_min"].astype(int)
    complete = per_hour[per_hour["n_valid"] == per_hour["expected"]].copy()
    keys_all = per_hour[["psr_type", "hour"]].drop_duplicates()
    keys_ok = complete[["psr_type", "hour"]].drop_duplicates()
    report["incomplete_hours"] = int(len(keys_all) - len(keys_ok))
    if complete.empty:
        return empty, report
    spread = complete.groupby(["psr_type", "hour"])["mean"].agg(["max", "min"])
    report["resolution_mismatch_hours"] = int(((spread["max"] - spread["min"]).abs() > 1.0).sum())
    chosen = complete.sort_values(["psr_type", "hour", "resolution_min"], kind="mergesort").drop_duplicates(
        ["psr_type", "hour"])
    report["hours_by_resolution_min"] = {str(k): int(v) for k, v in chosen["resolution_min"].value_counts().items()}
    hourly = pd.DataFrame({
        "timestamp_utc": pd.DatetimeIndex(chosen["hour"]).as_unit("ns"),
        "psr_type": chosen["psr_type"].to_numpy(dtype=object),
        "value": chosen["mean"].to_numpy(dtype=float),
        "n_mtu": chosen["expected"].to_numpy(dtype=np.int16),
    })
    return hourly.reset_index(drop=True), report


# ---------------------------------------------------------------------------------------------------------------------
# Frame assembly and validation
# ---------------------------------------------------------------------------------------------------------------------
def _pct(delta: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(delta) & (forecast >= PCT_FLOOR_MW), delta / forecast, np.nan)


def build_frame(zone: str | ImbalanceZone, hourly: Mapping[str, pd.DataFrame], start_utc: pd.Timestamp,
                end_utc: pd.Timestamp) -> pd.DataFrame:
    """Gap-free hourly frame of one zone from the hourly values of every series (see module docstring).

    Args:
        hourly: ``{series: frame}`` as returned by :func:`aggregate_hourly` (missing series → all NaN).
    """
    z = resolve_imbalance_zone(zone)
    index = pd.date_range(start_utc, end_utc, freq="h", inclusive="left", tz="UTC", name=INDEX_NAME).as_unit("ns")
    frame = publication_schedule(index)
    frame.insert(0, "eic", z.eic)
    frame.insert(0, "zone", z.key)
    frame.index.name = INDEX_NAME
    for gen in z.gen_types:
        psr = PSR_OF_TYPE[gen]
        for name in SERIES:
            source = hourly.get(name)
            values = pd.Series(np.nan, index=index)
            n_mtu = pd.Series(0, index=index, dtype=np.int16)
            if source is not None and not source.empty:
                sub = source[source["psr_type"] == psr].set_index("timestamp_utc")
                sub.index = pd.DatetimeIndex(sub.index).as_unit("ns")
                sub = sub[(sub.index >= start_utc) & (sub.index < end_utc)]
                values.loc[sub.index] = sub["value"].to_numpy(dtype=float)
                n_mtu.loc[sub.index] = sub["n_mtu"].to_numpy(dtype=np.int16)
            frame[f"{gen}_{_VALUE_COLUMN[name]}"] = values.to_numpy(dtype=float)
            frame[f"{gen}_{_MTU_COLUMN[name]}"] = n_mtu.to_numpy(dtype=np.int16)
        actual = frame[f"{gen}_actual_mw"].to_numpy(dtype=float)
        for suffix in ("da", "id"):
            forecast = frame[f"{gen}_forecast_{suffix}_mw"].to_numpy(dtype=float)
            delta = actual - forecast
            frame[f"{gen}_delta_{suffix}_mw"] = delta
            frame[f"{gen}_delta_{suffix}_pct"] = _pct(delta, forecast)
    return frame[frame_columns(z)]


def _runs_of_equal(values: np.ndarray, min_len: int) -> int:
    """Number of runs of ≥ ``min_len`` identical, finite, non-zero consecutive values."""
    count, run = 0, 1
    for i in range(1, len(values)):
        same = np.isfinite(values[i]) and values[i] != 0 and values[i] == values[i - 1]
        run = run + 1 if same else 1
        if run == min_len:
            count += 1
    return count


def validate_imbalance(frame: pd.DataFrame, zone: str | ImbalanceZone, *,
                       fetched_at_utc: pd.Timestamp | None = None) -> dict[str, Any]:
    """Hard checks (raise) + soft report (returned) for one zone's frame.

    Hard: schema/dtypes, zone/EIC constants, gap-free hourly UTC index, publication columns = schedule, n_mtu ↔ NaN
    consistency, deltas = actual − forecast, percentage floor, and - if ``fetched_at_utc`` is given - no actual value
    retrieved before its publication bound. Soft: coverage, missing hours per year, negatives, exact zeros, frozen
    runs, forecast bias per year.

    Raises:
        ImbalanceDataError: on the first hard violation.
    """
    z = resolve_imbalance_zone(zone)
    expected = frame_columns(z)
    if list(frame.columns) != expected:
        raise ImbalanceDataError(f"{z.key}: Spalten {list(frame.columns)} ≠ {expected}.")
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or str(index.tz) != "UTC":
        raise ImbalanceDataError(f"{z.key}: Index muss ein UTC-DatetimeIndex sein.")
    if index.name != INDEX_NAME:
        raise ImbalanceDataError(f"{z.key}: Indexname {index.name!r} ≠ {INDEX_NAME!r}.")
    if len(index) and (index.has_duplicates or not index.is_monotonic_increasing
                       or (len(index) > 1 and not (np.diff(_epoch_ns(index)) == 3_600_000_000_000).all())):
        raise ImbalanceDataError(f"{z.key}: Index nicht lückenlos stündlich.")
    if len(index) and (index != index.floor("h")).any():
        raise ImbalanceDataError(f"{z.key}: Zeitstempel nicht auf der vollen Stunde.")
    if len(frame) and ((frame["zone"] != z.key).any() or (frame["eic"] != z.eic).any()):
        raise ImbalanceDataError(f"{z.key}: zone/eic nicht konstant {z.key}/{z.eic}.")
    schedule = publication_schedule(pd.DatetimeIndex(index))
    for column in schedule.columns:
        got = pd.DatetimeIndex(frame[column])
        want = pd.DatetimeIndex(schedule[column])
        if column == "delivery_day":
            ok = got.tz is None and (_epoch_ns(got) == _epoch_ns(want)).all()
        else:
            ok = got.tz is not None and (_epoch_ns(got) == _epoch_ns(want)).all()
        if not ok:
            raise ImbalanceDataError(f"{z.key}: {column} weicht vom Veröffentlichungsplan ab.")

    report: dict[str, Any] = {"rows": int(len(frame)),
                              "first_hour_utc": None if frame.empty else str(index[0]),
                              "last_hour_utc": None if frame.empty else str(index[-1]), "types": {}}
    years = index.tz_convert(MARKET_TZ).year
    for gen in z.gen_types:
        entry: dict[str, Any] = {}
        for name in SERIES:
            col, mtu = f"{gen}_{_VALUE_COLUMN[name]}", f"{gen}_{_MTU_COLUMN[name]}"
            values = frame[col]
            if not pd.api.types.is_float_dtype(values) or str(frame[mtu].dtype) != "int16":
                raise ImbalanceDataError(f"{z.key}: Typen von {col}/{mtu} ungültig.")
            finite = values.notna().to_numpy()
            n_mtu = frame[mtu].to_numpy()
            if ((n_mtu > 0) != finite).any() or not np.isin(n_mtu, (0, 1, 2, 4)).all():
                raise ImbalanceDataError(f"{z.key}: {mtu} inkonsistent mit {col}.")
            valid = values.dropna()
            missing_by_year = pd.Series(~finite, index=years).groupby(level=0).sum()
            entry[name] = {
                "valid_hours": int(finite.sum()), "missing_hours": int((~finite).sum()),
                "first_valid_utc": None if valid.empty else str(valid.index[0]),
                "last_valid_utc": None if valid.empty else str(valid.index[-1]),
                "missing_by_year": {str(k): int(v) for k, v in missing_by_year.items()},
                "min_mw": None if valid.empty else float(valid.min()),
                "max_mw": None if valid.empty else float(valid.max()),
                "negative_hours": int((valid < 0).sum()), "zero_hours": int((valid == 0).sum()),
                "frozen_runs_ge_6h": _runs_of_equal(values.to_numpy(dtype=float), FROZEN_RUN_HOURS),
                "mtu_counts": {str(k): int(v) for k, v in pd.Series(n_mtu[finite]).value_counts().items()},
            }
        actual = frame[f"{gen}_actual_mw"].to_numpy(dtype=float)
        for suffix in ("da", "id"):
            forecast = frame[f"{gen}_forecast_{suffix}_mw"].to_numpy(dtype=float)
            delta = frame[f"{gen}_delta_{suffix}_mw"].to_numpy(dtype=float)
            want = actual - forecast
            if not np.array_equal(np.isnan(delta), np.isnan(want)) or (
                    np.abs(np.nan_to_num(delta) - np.nan_to_num(want)) > VALUE_TOLERANCE_MW).any():
                raise ImbalanceDataError(f"{z.key}: {gen}_delta_{suffix}_mw ≠ actual − forecast.")
            pct = frame[f"{gen}_delta_{suffix}_pct"].to_numpy(dtype=float)
            want_pct = _pct(want, forecast)
            if not np.array_equal(np.isnan(pct), np.isnan(want_pct)) or (
                    np.abs(np.nan_to_num(pct) - np.nan_to_num(want_pct)) > 1e-9).any():
                raise ImbalanceDataError(f"{z.key}: {gen}_delta_{suffix}_pct verletzt die Prozentregel.")
            both = np.isfinite(want)
            bias = pd.Series(want[both], index=years[both]).groupby(level=0).mean()
            corr = (float(np.corrcoef(actual[both], forecast[both])[0, 1])
                    if both.sum() > 2 and np.std(forecast[both]) > 0 and np.std(actual[both]) > 0 else None)
            entry[f"delta_{suffix}"] = {"hours": int(both.sum()), "mean_mw": float(want[both].mean()) if both.any()
                                        else None, "sd_mw": float(want[both].std()) if both.sum() > 1 else None,
                                        "corr_actual_forecast": corr,
                                        "bias_by_year_mw": {str(k): round(float(v), 1) for k, v in bias.items()}}
        report["types"][gen] = entry
    if fetched_at_utc is not None and len(frame):
        pub = frame["actual_published_by_utc"]
        has_actual = np.zeros(len(frame), dtype=bool)
        for gen in z.gen_types:
            has_actual |= frame[f"{gen}_actual_mw"].notna().to_numpy()
        if has_actual.any() and pd.Timestamp(pub[has_actual].max()) > _as_utc(fetched_at_utc):
            raise ImbalanceDataError(f"{z.key}: Ist-Werte vor ihrer Veröffentlichung abgerufen "
                                     f"({pub[has_actual].max()} > {fetched_at_utc}).")
    return report


# ---------------------------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------------------------
def data_file(zone: str, first_day: str | date | pd.Timestamp = DEFAULT_FIRST_DAY,
              last_day: str | date | pd.Timestamp = DEFAULT_LAST_DAY, directory: Path = IMBALANCE_DIR) -> Path:
    """``<directory>/<ZONE>_wind_solar_<first year>_<last year>.parquet``."""
    key = resolve_imbalance_zone(zone).key
    return directory / f"{key}_wind_solar_{_as_day(first_day).year}_{_as_day(last_day).year}.parquet"


def content_sha256(frame: pd.DataFrame) -> str:
    """Hash of values and index, independent of the Parquet encoding and datetime resolution."""
    canonical = pd.DataFrame(index=pd.RangeIndex(len(frame)))
    canonical[INDEX_NAME] = _epoch_ns(pd.DatetimeIndex(frame.index))
    for column in frame.columns:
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


def save_frame(frame: pd.DataFrame, path: Path) -> str:
    """Write the frame atomically as Parquet; returns the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, engine="pyarrow")
    os.replace(tmp, path)
    return _sha256_file(path)


def read_manifest(directory: Path = IMBALANCE_DIR) -> dict[str, Any]:
    """Manifest of the directory (empty skeleton if none exists).

    Raises:
        ImbalanceDataError: the manifest exists but is unreadable (never silently replaced).
    """
    path = directory / MANIFEST_NAME
    if not path.exists():
        return {"schema_version": MANIFEST_SCHEMA_VERSION, "zones": {}}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ImbalanceDataError(f"Manifest {path} unlesbar: {exc}") from None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("zones"), dict):
        raise ImbalanceDataError(f"Manifest {path} ohne 'zones'.")
    return manifest


def _write_manifest(directory: Path, manifest: Mapping[str, Any]) -> None:
    _atomic_write_bytes(directory / MANIFEST_NAME,
                        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


# ---------------------------------------------------------------------------------------------------------------------
# Fetch orchestration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ZoneDataset:
    """Validated hourly frame of one zone plus the report that goes into the manifest."""

    zone: str
    frame: pd.DataFrame
    report: dict[str, Any]


def _cache_path(batch: BatchSpec, raw_dir: Path) -> Path:
    return raw_dir / batch.zone / batch.cache_name


def _load_or_fetch(batch: BatchSpec, raw_dir: Path | None, refresh: bool,
                   get_source: Callable[[], GenerationSource]) -> tuple[str, str, pd.Timestamp]:
    """Raw XML of a batch from the cache or the API → (xml, origin, retrieval time UTC)."""
    cache = None if raw_dir is None else _cache_path(batch, raw_dir)
    if cache is not None and cache.exists() and not refresh:
        try:
            xml_text = gzip.decompress(cache.read_bytes()).decode("utf-8")
            retrieved = pd.Timestamp(cache.stat().st_mtime, unit="s", tz="UTC")
            return xml_text, "cache", retrieved
        except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError) as exc:
            logger.warning("⚠️  Rohcache %s unlesbar (%s) - lade neu.", cache.name, exc)
    xml_text = get_source().get_generation_xml(batch)
    retrieved = pd.Timestamp.now(tz="UTC")
    if cache is not None:
        try:
            _atomic_write_bytes(cache, gzip.compress(xml_text.encode("utf-8"), mtime=0))
        except OSError as exc:
            logger.warning("⚠️  Rohcache %s nicht geschrieben: %s", cache, exc)
    return xml_text, "api", retrieved


def download_raw(zones: Sequence[str], first_day: str, last_day: str, raw_dir: Path, *,
                 time_budget_s: float | None = None, source: GenerationSource | None = None,
                 clock: Callable[[], float] = time.monotonic) -> dict[str, int]:
    """Fill the raw cache only (no parsing, no Parquet - runs without pyarrow); resumable.

    Stops before a new request once ``time_budget_s`` is used up. Returns counts ``cached`` (already present),
    ``fetched`` and ``pending`` (not attempted because of the budget).
    """
    start = clock()
    holder: list[GenerationSource] = [source] if source is not None else []
    counts = {"cached": 0, "fetched": 0, "pending": 0}
    for zone in zones:
        for batch in plan_batches(zone, first_day, last_day):
            if _cache_path(batch, raw_dir).exists():
                counts["cached"] += 1
                continue
            if time_budget_s is not None and clock() - start > time_budget_s:
                counts["pending"] += 1
                continue
            if not holder:
                holder.append(ImbalanceApiClient())
            xml_text = holder[0].get_generation_xml(batch)
            _atomic_write_bytes(_cache_path(batch, raw_dir), gzip.compress(xml_text.encode("utf-8"), mtime=0))
            counts["fetched"] += 1
            logger.info("📥 %s", batch.cache_name)
    return counts


def fetch_zone(zone: str, first_day: str | date | pd.Timestamp = DEFAULT_FIRST_DAY,
               last_day: str | date | pd.Timestamp = DEFAULT_LAST_DAY, *, source: GenerationSource | None = None,
               raw_dir: Path | None = IMBALANCE_DIR / RAW_DIR_NAME, refresh: bool = False) -> ZoneDataset:
    """Fetch (or re-parse from the raw cache), aggregate and validate one zone.

    The API client is created lazily - a fully cached zone needs no token.

    Raises:
        EntsoeFetchError: transport or API errors (after retries).
        ImbalanceDataError: structural or causal violations.
    """
    z = resolve_imbalance_zone(zone)
    start_utc, end_utc = delivery_window_utc(first_day, last_day)
    holder: list[GenerationSource] = [source] if source is not None else []

    def get_source() -> GenerationSource:
        if not holder:
            holder.append(ImbalanceApiClient())
        return holder[0]

    wanted_psr = tuple(PSR_OF_TYPE[g] for g in z.gen_types)
    parts: dict[str, list[pd.DataFrame]] = {name: [] for name in SERIES}
    batches: list[dict[str, Any]] = []
    latest_retrieval: pd.Timestamp | None = None
    for batch in plan_batches(z, first_day, last_day):
        xml_text, origin, retrieved = _load_or_fetch(batch, raw_dir, refresh, get_source)
        psr_filter = (batch.psr_type,) if batch.psr_type is not None else wanted_psr
        parsed = parse_generation_document(xml_text, expected_eic=batch.eic, series=batch.series,
                                           psr_types=psr_filter)
        stamps = pd.DatetimeIndex(parsed.points["timestamp_utc"])
        inside = (stamps >= batch.start_utc) & (stamps < batch.end_utc)
        points = parsed.points.loc[inside]
        if batch.series == SERIES_ACTUAL and len(points):
            last_hour = pd.DatetimeIndex(points["timestamp_utc"]).floor("h").max()
            if last_hour + pd.Timedelta(hours=1) + ACTUAL_PUBLICATION_LAG > retrieved:
                raise ImbalanceDataError(f"{batch.cache_name}: Ist-Werte für {last_hour} vor ihrer Veröffentlichung "
                                         f"abgerufen ({retrieved}).")
        if batch.series == SERIES_ACTUAL:
            latest_retrieval = retrieved if latest_retrieval is None else max(latest_retrieval, retrieved)
        parts[batch.series].append(points)
        batches.append({
            "series": batch.series, "psr_type": batch.psr_type, "params": batch.params(),
            "cache_file": batch.cache_name, "origin": origin, "retrieved_at_utc": str(retrieved),
            "raw_sha256": _sha256_bytes(xml_text.encode("utf-8")), "mtus_outside_batch": int((~inside).sum()),
            **parsed.report,
        })
        logger.info("📥 %s %s %s %s → %s: %s, %d MTU%s", z.key, batch.series, batch.psr_type or "ALL",
                    batch.start_utc.date(), batch.end_utc.date(), origin, len(points),
                    " (keine Daten)" if parsed.no_data else "")
    hourly: dict[str, pd.DataFrame] = {}
    aggregation: dict[str, Any] = {}
    for name, frames in parts.items():
        points = pd.concat(frames, ignore_index=True) if frames else _empty_points()
        hourly[name], aggregation[name] = aggregate_hourly(points)
        if aggregation[name]["conflicting_mtus"] or aggregation[name]["resolution_mismatch_hours"]:
            logger.warning("⚠️  %s %s: %s", z.key, name, aggregation[name])
    frame = build_frame(z, hourly, start_utc, end_utc)
    validation = validate_imbalance(frame, z, fetched_at_utc=latest_retrieval)
    report = {
        "zone": z.key, "eic": z.eic, "name": z.name, "gen_types": list(z.gen_types),
        "first_delivery_day": str(_as_day(first_day).date()), "last_delivery_day": str(_as_day(last_day).date()),
        "batches": batches, "aggregation": aggregation, "validation": validation,
    }
    return ZoneDataset(z.key, frame, report)


def _library_versions() -> dict[str, str]:
    import pyarrow  # local import: only needed for provenance

    return {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
            "pyarrow": pyarrow.__version__, "requests": requests.__version__}


def store_zone(dataset: ZoneDataset, directory: Path = IMBALANCE_DIR) -> dict[str, Any]:
    """Persist a zone and merge its entry into the manifest; returns the manifest entry."""
    first, last = dataset.report["first_delivery_day"], dataset.report["last_delivery_day"]
    path = data_file(dataset.zone, first, last, directory)
    manifest = read_manifest(directory)
    sha = save_frame(dataset.frame, path)
    entry = {
        "file": path.name, "sha256": sha, "content_sha256": content_sha256(dataset.frame),
        "stored_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "libraries": _library_versions(), **dataset.report,
    }
    manifest["schema_version"] = MANIFEST_SCHEMA_VERSION
    manifest["source"] = {
        "api": "https://web-api.tp.entsoe.eu/api",
        "series": {name: {"documentType": d, "processType": p} for name, (d, p) in SERIES_REQUEST.items()},
        "psr_types": dict(PSR_OF_TYPE), "market_tz": MARKET_TZ,
        "batching": "calendar year per series (A75: per production type)",
    }
    manifest["rules"] = {
        "hourly": "mean over complete hours; finest complete resolution; conflicting MTUs → missing; no fill",
        "publication": {
            "forecast_da": f"D-1 {FORECAST_DA_DEADLINE_HOUR_LOCAL}:00 {MARKET_TZ} (Art. 14(1)(d) 543/2013)",
            "forecast_id": "hour start (last intraday update, vintage unknown)",
            "actual": f"hour end + {ACTUAL_PUBLICATION_LAG} (Art. 16(1)(b) 543/2013) - regulatory bound, not measured"},
        "delta": "actual − forecast (MW); pct = delta / forecast if forecast ≥ %.0f MW" % PCT_FLOOR_MW,
    }
    manifest["zones"][dataset.zone] = entry
    _write_manifest(directory, manifest)
    return entry


# ---------------------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------------------
def load_imbalance(zone: str, start: object | None = None, end: object | None = None, *, as_of: object | None = None,
                   directory: Path = IMBALANCE_DIR, path: Path | None = None, verify_checksum: bool = True,
                   validate: bool = True) -> pd.DataFrame:
    """Hourly wind/solar forecast vs. actual of a zone from the verified Parquet store.

    Args:
        zone: ``DE_LU``, ``ES`` or ``FR``.
        start, end: Inclusive bounds on ``timestamp_utc`` (hour start); naive values are read as UTC.
        as_of: Point-in-time cut: every value not yet published at ``as_of`` (per series, see module docstring) is
            set to NaN (its ``n_mtu`` to 0) and the deltas are recomputed.
        directory / path: Storage location (default ``data/fundamental/imbalance``).
        verify_checksum: Compare the file's SHA-256 with ``manifest.json`` (warns if no entry exists).
        validate: Run :func:`validate_imbalance`.

    Raises:
        FileNotFoundError: no stored file for the zone.
        ImbalanceDataError: checksum mismatch or schema/consistency violation.
    """
    z = resolve_imbalance_zone(zone)
    file = path if path is not None else data_file(z.key, directory=directory)
    if not file.exists():
        raise FileNotFoundError(f"{file} fehlt - erst `python3 -m src.data.imbalance_fetcher --zones {z.key}` ausführen.")
    if verify_checksum:
        entry = read_manifest(file.parent)["zones"].get(z.key)
        if entry is None or entry.get("file") != file.name:
            logger.warning("⚠️  %s: kein Manifest-Eintrag - Prüfsumme nicht verifiziert.", file.name)
        elif _sha256_file(file) != entry.get("sha256"):
            raise ImbalanceDataError(f"{file.name}: SHA-256 weicht vom Manifest ab.")
    try:
        frame = pd.read_parquet(file, engine="pyarrow")
    except (OSError, ValueError) as exc:
        raise ImbalanceDataError(f"{file.name} unlesbar: {exc}") from None
    if validate:
        validate_imbalance(frame, z)
    if start is not None or end is not None:
        frame = frame.loc[None if start is None else _as_utc(start):None if end is None else _as_utc(end)]
    if as_of is not None:
        frame = point_in_time(frame, z, as_of)
    return frame


def point_in_time(frame: pd.DataFrame, zone: str | ImbalanceZone, as_of: object) -> pd.DataFrame:
    """Copy of ``frame`` with every value published after ``as_of`` masked (NaN, n_mtu 0) and deltas recomputed."""
    z = resolve_imbalance_zone(zone)
    cut = _as_utc(as_of)
    out = frame.copy()
    for name in SERIES:
        late = (out[_PUBLISHED_COLUMN[name]] > cut).to_numpy()
        for gen in z.gen_types:
            out.loc[late, f"{gen}_{_VALUE_COLUMN[name]}"] = np.nan
            out.loc[late, f"{gen}_{_MTU_COLUMN[name]}"] = np.int16(0)
    for gen in z.gen_types:
        actual = out[f"{gen}_actual_mw"].to_numpy(dtype=float)
        for suffix in ("da", "id"):
            forecast = out[f"{gen}_forecast_{suffix}_mw"].to_numpy(dtype=float)
            out[f"{gen}_delta_{suffix}_mw"] = actual - forecast
            out[f"{gen}_delta_{suffix}_pct"] = _pct(actual - forecast, forecast)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def _summary_rows(zone: str, entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for gen, info in entry["validation"]["types"].items():
        rows.append({
            "zone": zone, "type": gen,
            **{f"{SERIES_SUFFIX[s]}_h": info[s]["valid_hours"] for s in SERIES},
            "first_actual": (info[SERIES_ACTUAL]["first_valid_utc"] or "-")[:10],
            "first_da": (info[SERIES_DA]["first_valid_utc"] or "-")[:10],
            "first_id": (info[SERIES_ID]["first_valid_utc"] or "-")[:10],
            "delta_da_mean": round(info["delta_da"]["mean_mw"], 1) if info["delta_da"]["mean_mw"] is not None else None,
            "delta_da_sd": round(info["delta_da"]["sd_mw"], 1) if info["delta_da"]["sd_mw"] is not None else None,
            "corr_da": round(info["delta_da"]["corr_actual_forecast"], 3)
            if info["delta_da"]["corr_actual_forecast"] is not None else None,
            "zero_h": info[SERIES_ACTUAL]["zero_hours"], "frozen": info[SERIES_ACTUAL]["frozen_runs_ge_6h"],
        })
    return rows


def run_fetch(zones: Sequence[str], first_day: str, last_day: str, directory: Path, *, refresh: bool = False,
              source: GenerationSource | None = None) -> int:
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
        except (EntsoeFetchError, ImbalanceDataError, OSError, ValueError, KeyError) as exc:
            failures[zone] = str(exc)
            logger.error("❌ %s: %s", zone, exc)
            continue
        rows.extend(_summary_rows(dataset.zone, entry))
    if rows:
        print("\n" + pd.DataFrame(rows).to_string(index=False))
    print(f"\nGespeichert in {directory} | fehlgeschlagen: {failures or 'keine'}")
    return 1 if failures else 0


def run_verify(zones: Sequence[str] | None, directory: Path) -> int:
    """Checksums + schema of stored zones (all manifest zones by default)."""
    try:
        manifest = read_manifest(directory)
    except ImbalanceDataError as exc:
        logger.error("❌ %s", exc)
        return 3
    targets = list(zones) if zones else list(manifest["zones"])
    rows, status = [], 0
    for zone in targets:
        entry = manifest["zones"].get(str(zone).upper())
        try:
            if entry is None:
                raise ImbalanceDataError(f"{zone}: kein Manifest-Eintrag.")
            frame = load_imbalance(zone, path=directory / entry["file"])
            if content_sha256(frame) != entry["content_sha256"]:
                raise ImbalanceDataError(f"{zone}: Inhalts-Hash weicht ab.")
        except (ImbalanceDataError, FileNotFoundError, OSError, KeyError) as exc:
            logger.error("❌ %s", exc)
            status = 3
            continue
        rows.extend(_summary_rows(str(zone).upper(), entry))
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
    return status


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (0 ok, 1 partial failure, 3 verification failure, 4 token, 5 raw download incomplete)."""
    parser = argparse.ArgumentParser(description="ENTSO-E Wind/Solar Prognose (A69) vs. Ist (A75) → Parquet.")
    parser.add_argument("--zones", nargs="+", default=None, help=f"Zonen (Default: {' '.join(DEFAULT_ZONES)})")
    parser.add_argument("--start", default=DEFAULT_FIRST_DAY, help="erster Liefertag CET (inklusive)")
    parser.add_argument("--end", default=DEFAULT_LAST_DAY, help="letzter Liefertag CET (inklusive)")
    parser.add_argument("--out", type=Path, default=IMBALANCE_DIR, help="Zielverzeichnis")
    parser.add_argument("--refresh", action="store_true", help="Rohcache ignorieren und neu abrufen")
    parser.add_argument("--verify", action="store_true", help="nur gespeicherte Dateien prüfen")
    parser.add_argument("--download-only", action="store_true", help="nur Rohcache füllen (ohne pyarrow)")
    parser.add_argument("--time-budget", type=float, default=None, help="Sekunden für --download-only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    zones = args.zones or list(DEFAULT_ZONES)
    if args.verify:
        return run_verify(args.zones, args.out)
    if args.download_only:
        try:
            counts = download_raw(zones, args.start, args.end, args.out / RAW_DIR_NAME,
                                  time_budget_s=args.time_budget)
        except EntsoeAuthError as exc:
            logger.error("❌ %s", exc)
            return 4
        except (EntsoeFetchError, OSError) as exc:
            logger.error("❌ %s", exc)
            return 1
        print(f"Rohcache: {counts}")
        return 5 if counts["pending"] else 0
    return run_fetch(zones, args.start, args.end, args.out, refresh=args.refresh)


if __name__ == "__main__":
    sys.exit(main())
