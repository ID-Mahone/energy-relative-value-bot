"""REMIT urgent market messages (UMM): ENTSO-E unavailability of generation units (A80) - fetch → parse → events.

Chapter 2 (event-driven alternative data), module 1, branch ``feature/remit-umm-engine``. **Data layer only** - no
signal, no veto, no contact with equity returns. An event study on these messages is a new trial (N ≥ 6) and needs its
own frozen specification before the first contact with returns (docs/INSTITUTIONAL_QUANT_RESEARCH_PAPER.md §6.2, §6.4).

Source
------
ENTSO-E Transparency Platform (TP), data item 15.1.A&B "Unavailability of Generation Units" (document type ``A80``;
``A77`` = production units, 15.1.C&D). Regulation (EU) No 543/2013 Art. 15(1) requires a change in the actual
availability of a generation unit ≥ 100 MW to be published no later than one hour after the change. The TP is a
*secondary* publication of REMIT inside information: the primary disclosure is on an inside information platform (IIP,
e.g. EEX Transparency) and can precede the TP document. All timestamps of this module are TP timestamps; the TP vs. IIP
latency is an open item (paper §6.4, step 2).

Pipeline
--------
1. Query (``UnavailabilityQuery``): ``documentType`` A80, ``biddingZone_domain`` (zone EIC), ``businessType`` A54
   (unplanned / forced) by default, ``docStatus`` A05 / A09 / A13 queried *separately* (no reliance on the API default
   status set), the mandatory event window ``periodStart``/``periodEnd`` (≤ 1 year) and - for real-time polling - the
   update window ``periodStartUpdate``/``periodEndUpdate``. Parameter spelling as in entsoe-py 0.8.1.
2. Transport (``EntsoeUnavailabilityClient``): ``requests`` with pacing and exponential backoff on timeouts, connection
   errors and HTTP 429/5xx (``Retry-After`` honoured); 401/403 fail immediately. The token comes from
   ``ENTSOE_API_KEY`` only and is redacted from every message.
3. Paging (``fetch_unavailability``): at most 200 documents per answer; ``offset`` pages in steps of 200 up to 4 800.
   A window that still overflows is split in halves (update axis first). Every answer can be cached raw (vintage).
4. Payload: a ZIP archive with one ``Unavailability_MarketDocument`` XML per outage version, a bare document, or an
   ``Acknowledgement_MarketDocument`` ("No matching data" → empty). ZIP limits and the refusal of DOCTYPE/ENTITY
   declarations guard against malformed or hostile payloads.
5. Parsing (own namespace-agnostic parser, one ``UmmEvent`` per document × TimeSeries). A malformed document is
   rejected individually (logged and counted) - one bad document never stops the feed.
6. Real-time poller (``UmmPoller``): one watermark per (zone, docStatus) on the update axis, overlapping re-queries,
   de-duplication by (mRID, revision, TimeSeries), measured arrival time ``fetched_at_utc`` on every event, and an
   append-only JSONL event log. A failed query keeps its watermark and is re-queried with the old window next time.

Extracted features (``UmmEvent``)
---------------------------------
* ``timestamp_published`` - ``createdDateTime`` of the document version (UTC).
* ``event_status`` - ``new`` (A05, revision 1), ``update`` (A05, revision > 1), ``cancelled`` (A09), ``withdrawn`` (A13).
* ``plant_type`` - psrType → nuclear, gas, coal (hard coal, lignite, coal-derived gas), oil, hydro (incl. pumped
  storage), wind, solar, biomass, … (``psr_type``/``psr_name`` keep the ENTSO-E detail).
* ``bidding_zone`` - EIC of ``biddingZone_Domain`` → zone key; German control areas and AT map to ``DE_AT_LU`` for
  outages starting before the split 2018-09-30 22:00 UTC. Unknown EICs stay ``None`` (never guessed).
* ``capacity_unavailable_mw`` - installed capacity (``nominalP``) minus available capacity (``Available_Period``
  quantity), the peak over the announced availability profile; ``NaN`` if ``nominalP`` is missing.
* ``expected_duration`` - announced outage end minus start (for unplanned outages the end is an estimate that later
  revisions move).

Causal timing
-------------
* ``fetched_at_utc`` is the only *measured* availability time; live decisions must use it. Historical backfills only
  have ``timestamp_published``.
* For A44 prices the API sets ``createdDateTime`` to the request time (entsoe_fetcher, step 6). Whether outage
  documents carry the true version time is **not yet verified live**. The parser flags an answer in which every
  document shares one ``createdDateTime`` within 120 s of the fetch (``publication_time_suspect``) and rejects any
  document "published" after it was received.
* It is not verified whether the API returns every revision of an outage or only the latest one. A backfill can
  therefore miss the first publication of an outage (the event appears later, never earlier - conservative); only the
  live poller log is a complete event history.

Usage::

    python3 -m src.data.remit_umm_scraper --once                       # one poll over the 10 registered zones
    python3 -m src.data.remit_umm_scraper --loop --interval 300        # 24/7 poller, JSONL log under data/remit/
    python3 -m src.data.remit_umm_scraper --parse answer.zip           # offline: parse a stored answer

    from src.data.remit_umm_scraper import parse_unavailability_payload, events_to_frame
    frame = events_to_frame(parse_unavailability_payload(zip_bytes).events)
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import logging
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
import pandas as pd
import requests

from src.config import DATA_DIR
from src.data.entsoe_fetcher import (
    API_URL,
    EntsoeAuthError,
    EntsoeFetchError,
    EntsoeRequestError,
    HttpSession,
    RetryPolicy,
)
from src.data.power_zone_mapping import BIDDING_ZONES, DE_AT_LU_SPLIT_UTC, DOWNLOAD_ZONES

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Code tables (ENTSO-E code lists; cross-checked against the reference XML on gitlab.entsoe.eu and entsoe-py 0.8.1)
# ---------------------------------------------------------------------------------------------------------------------
DOCUMENT_TYPE_GENERATION: Final[str] = "A80"  # 15.1.A&B generation units
DOCUMENT_TYPE_PRODUCTION: Final[str] = "A77"  # 15.1.C&D production units
DOCUMENT_TYPES: Final[dict[str, str]] = {
    DOCUMENT_TYPE_GENERATION: "generation unit unavailability",
    DOCUMENT_TYPE_PRODUCTION: "production unit unavailability",
}

DOC_STATUS_ACTIVE: Final[str] = "A05"
DOC_STATUS_CANCELLED: Final[str] = "A09"
DOC_STATUS_WITHDRAWN: Final[str] = "A13"
DOC_STATUSES: Final[dict[str, str]] = {
    DOC_STATUS_ACTIVE: "Active", DOC_STATUS_CANCELLED: "Cancelled", DOC_STATUS_WITHDRAWN: "Withdrawn",
}
DEFAULT_POLL_STATUSES: Final[tuple[str, ...]] = (DOC_STATUS_ACTIVE, DOC_STATUS_CANCELLED, DOC_STATUS_WITHDRAWN)

BUSINESS_TYPE_PLANNED: Final[str] = "A53"    # planned maintenance
BUSINESS_TYPE_UNPLANNED: Final[str] = "A54"  # unplanned outage / forced unavailability
BUSINESS_TYPES: Final[dict[str, str]] = {BUSINESS_TYPE_PLANNED: "planned", BUSINESS_TYPE_UNPLANNED: "unplanned"}

REASON_CODES: Final[dict[str, str]] = {
    "A95": "Complementary information", "B18": "Failure", "B19": "Foreseen maintenance", "B20": "Shutdown",
}

PLANT_TYPE_UNKNOWN: Final[str] = "unknown"
# psrType → (ENTSO-E name, coarse plant type). The coarse class is what the grid-shock metric groups by.
PSR_TYPES: Final[dict[str, tuple[str, str]]] = {
    "B01": ("Biomass", "biomass"),
    "B02": ("Fossil Brown coal/Lignite", "coal"),
    "B03": ("Fossil Coal-derived gas", "coal"),
    "B04": ("Fossil Gas", "gas"),
    "B05": ("Fossil Hard coal", "coal"),
    "B06": ("Fossil Oil", "oil"),
    "B07": ("Fossil Oil shale", "oil"),
    "B08": ("Fossil Peat", "other"),
    "B09": ("Geothermal", "geothermal"),
    "B10": ("Hydro Pumped Storage", "hydro"),
    "B11": ("Hydro Run-of-river and pondage", "hydro"),
    "B12": ("Hydro Water Reservoir", "hydro"),
    "B13": ("Marine", "marine"),
    "B14": ("Nuclear", "nuclear"),
    "B15": ("Other renewable", "other"),
    "B16": ("Solar", "solar"),
    "B17": ("Waste", "waste"),
    "B18": ("Wind Offshore", "wind"),
    "B19": ("Wind Onshore", "wind"),
    "B20": ("Other", "other"),
    "B25": ("Energy storage", "storage"),
}
PLANT_TYPES: Final[frozenset[str]] = frozenset({plant for _, plant in PSR_TYPES.values()} | {PLANT_TYPE_UNKNOWN})

QUANTITY_UNIT_MW: Final[str] = "MAW"
DOCUMENT_ROOT: Final[str] = "Unavailability_MarketDocument"
ACKNOWLEDGEMENT_ROOT: Final[str] = "Acknowledgement_MarketDocument"

# ---------------------------------------------------------------------------------------------------------------------
# API limits, guards and paths
# ---------------------------------------------------------------------------------------------------------------------
PAGE_SIZE: Final[int] = 200                 # documents per answer
MAX_OFFSET: Final[int] = 4800               # largest accepted offset (200 · 24)
MAX_EVENT_WINDOW: Final[pd.Timedelta] = pd.Timedelta(days=365)
MIN_SPLIT_SPAN: Final[pd.Timedelta] = pd.Timedelta(minutes=10)

MAX_ZIP_MEMBERS: Final[int] = 2_000
MAX_MEMBER_BYTES: Final[int] = 10 * 1024 * 1024
MAX_TOTAL_BYTES: Final[int] = 256 * 1024 * 1024
PUBLICATION_CLOCK_TOLERANCE: Final[pd.Timedelta] = pd.Timedelta(minutes=5)
SUSPECT_PUBLICATION_WINDOW: Final[pd.Timedelta] = pd.Timedelta(seconds=120)
SUSPECT_MIN_DOCUMENTS: Final[int] = 3
AVAILABILITY_TOLERANCE_MW: Final[float] = 1e-6

REMIT_DIR: Final[Path] = DATA_DIR / "remit"
RAW_DIR: Final[Path] = REMIT_DIR / "raw"
EVENT_LOG_SCHEMA_VERSION: Final[int] = 1

_PAGINATION_MARKERS: Final[tuple[str, ...]] = (
    "amount of requested data exceeds allowed limit",
    "offset parameter exceeds the allowed limit",
)
_FORBIDDEN_XML: Final[re.Pattern[bytes]] = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_DURATION_RE: Final[re.Pattern[str]] = re.compile(
    r"^P(?:(?P<years>\d+)Y)?(?:(?P<months>\d+)M)?(?:(?P<weeks>\d+)W)?(?:(?P<days>\d+)D)?"
    r"(?:T(?:(?P<tdays>\d+)D)?(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$")
_RETRYABLE_STATUS: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
_RETRYABLE_EXCEPTIONS: Final[tuple[type[BaseException], ...]] = (
    requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError,
)

# ---------------------------------------------------------------------------------------------------------------------
# Bidding zones: EIC ↔ zone key (codes as in entsoe-py 0.8.1 ``Area``; keys of power_zone_mapping where they overlap)
# ---------------------------------------------------------------------------------------------------------------------
ZONE_EICS: Final[dict[str, str]] = {
    "DE_LU": "10Y1001A1001A82H", "AT": "10YAT-APG------L", "FR": "10YFR-RTE------C", "BE": "10YBE----------2",
    "NL": "10YNL----------L", "ES": "10YES-REE------0", "PT": "10YPT-REN------W", "CH": "10YCH-SWISSGRIDZ",
    "PL": "10YPL-AREA-----S", "CZ": "10YCZ-CEPS-----N", "FI": "10YFI-1--------U",
    "IT_NORD": "10Y1001A1001A73I", "IT_CNOR": "10Y1001A1001A70O", "IT_CSUD": "10Y1001A1001A71M",
    "IT_SUD": "10Y1001A1001A788", "IT_SICI": "10Y1001A1001A75E", "IT_SARD": "10Y1001A1001A74G",
    "IT_CALA": "10Y1001C--00096J",
    "SE_1": "10Y1001A1001A44P", "SE_2": "10Y1001A1001A45N", "SE_3": "10Y1001A1001A46L", "SE_4": "10Y1001A1001A47J",
    "NO_1": "10YNO-1--------2", "NO_2": "10YNO-2--------T", "NO_3": "10YNO-3--------J", "NO_4": "10YNO-4--------9",
    "NO_5": "10Y1001A1001A48H", "DK_1": "10YDK-1--------W", "DK_2": "10YDK-2--------M",
    "HU": "10YHU-MAVIR----U", "SK": "10YSK-SEPS-----K", "SI": "10YSI-ELES-----O", "HR": "10YHR-HEP------M",
    "RO": "10YRO-TEL------P", "BG": "10YCA-BULGARIA-R", "GR": "10YGR-HTSO-----Y", "GB": "10YGB----------A",
    "IE_SEM": "10Y1001A1001A59C",
}
DE_AT_LU_ZONE: Final[str] = "DE_AT_LU"
DE_AT_LU_EIC: Final[str] = "10Y1001A1001A63L"
# German control areas (50Hertz, Amprion, TenneT DE, TransnetBW): always German, zone depends on the date.
GERMAN_CONTROL_AREA_EICS: Final[frozenset[str]] = frozenset({
    "10YDE-VE-------2", "10YDE-RWENET---I", "10YDE-EON------1", "10YDE-ENBW-----N",
})
_EIC_TO_ZONE: Final[dict[str, str]] = {eic: key for key, eic in ZONE_EICS.items()}
DEFAULT_POLL_ZONES: Final[tuple[str, ...]] = DOWNLOAD_ZONES  # the 10 zones of the EUR utility sleeve


def _validate_zone_registry() -> None:
    """Fail at import if the UMM registry drifts from the registered day-ahead zones or contains duplicates."""
    if len(_EIC_TO_ZONE) != len(ZONE_EICS):
        raise ValueError("remit_umm_scraper: EIC doppelt in ZONE_EICS.")
    for key, zone in BIDDING_ZONES.items():
        current = zone.segments[-1].eic
        if ZONE_EICS.get(key) != current:
            raise ValueError(f"remit_umm_scraper: Zone {key} hat EIC {ZONE_EICS.get(key)} statt {current} "
                             "(power_zone_mapping).")
    if not set(DEFAULT_POLL_ZONES) <= set(ZONE_EICS):
        raise ValueError("remit_umm_scraper: DEFAULT_POLL_ZONES enthält Zonen ohne EIC.")


_validate_zone_registry()


def zone_eic(zone: str) -> str:
    """Query EIC of a zone key (current EIC; ``DE_AT_LU`` only for historical queries)."""
    key = zone.strip().upper()
    if key == DE_AT_LU_ZONE:
        return DE_AT_LU_EIC
    try:
        return ZONE_EICS[key]
    except KeyError:
        raise ValueError(f"Unbekannte Gebotszone {zone!r}; registriert: {sorted(ZONE_EICS)}") from None


def zone_for_eic(eic: str | None, at_utc: pd.Timestamp) -> str | None:
    """Zone key of a ``biddingZone_Domain`` EIC at ``at_utc`` (outage start); ``None`` if not registered.

    German control areas, DE-LU and AT belong to the joint zone ``DE_AT_LU`` before 2018-09-30 22:00 UTC.
    """
    if eic is None:
        return None
    if eic == DE_AT_LU_EIC:
        return DE_AT_LU_ZONE
    if eic in GERMAN_CONTROL_AREA_EICS or eic in (ZONE_EICS["DE_LU"], ZONE_EICS["AT"]):
        if _as_utc(at_utc) < DE_AT_LU_SPLIT_UTC:
            return DE_AT_LU_ZONE
        return "AT" if eic == ZONE_EICS["AT"] else "DE_LU"
    return _EIC_TO_ZONE.get(eic)


# ---------------------------------------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------------------------------------
class UmmPaginationError(EntsoeRequestError):
    """The query matches more documents than one window can deliver (split the window)."""


class UmmPayloadError(EntsoeRequestError):
    """The answer is neither a ZIP of outage documents, an outage document nor a no-data acknowledgement."""


class UmmDocumentError(ValueError):
    """One outage document violates the schema or a timing rule (the document is rejected, the feed continues)."""


class UmmDataError(ValueError):
    """Stored UMM events are corrupt (event log)."""


# ---------------------------------------------------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------------------------------------------------
def utc_now() -> pd.Timestamp:
    """Current time as a tz-aware UTC timestamp."""
    return pd.Timestamp.now(tz="UTC")


def _as_utc(value: object) -> pd.Timestamp:
    """UTC timestamp; naive input is interpreted as UTC."""
    ts = pd.Timestamp(value)  # type: ignore[arg-type]
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _api_time(ts: pd.Timestamp, *, ceil: bool = False) -> str:
    """``yyyyMMddHHmm`` in UTC (the API has minute resolution: window starts floor, window ends ceil)."""
    utc = _as_utc(ts)
    utc = utc.ceil("min") if ceil else utc.floor("min")
    return utc.strftime("%Y%m%d%H%M")


def _file_time(ts: pd.Timestamp) -> str:
    return _as_utc(ts).strftime("%Y%m%dT%H%M%S%fZ")


# ---------------------------------------------------------------------------------------------------------------------
# Event model
# ---------------------------------------------------------------------------------------------------------------------
class EventStatus(str, Enum):
    """Message status derived from ``docStatus`` and ``revisionNumber``."""

    NEW = "new"
    UPDATE = "update"
    CANCELLED = "cancelled"
    WITHDRAWN = "withdrawn"

    @property
    def removes_outage(self) -> bool:
        """True if the message takes the outage back (the capacity is available again)."""
        return self in (EventStatus.CANCELLED, EventStatus.WITHDRAWN)


def event_status_for(doc_status: str, revision_number: int) -> EventStatus:
    """``A05`` → new (revision 1) / update (revision > 1); ``A09`` → cancelled; ``A13`` → withdrawn."""
    if revision_number < 1:
        raise UmmDocumentError(f"revisionNumber {revision_number} < 1.")
    if doc_status == DOC_STATUS_ACTIVE:
        return EventStatus.NEW if revision_number == 1 else EventStatus.UPDATE
    if doc_status == DOC_STATUS_CANCELLED:
        return EventStatus.CANCELLED
    if doc_status == DOC_STATUS_WITHDRAWN:
        return EventStatus.WITHDRAWN
    raise UmmDocumentError(f"Unbekannter docStatus {doc_status!r}.")


@dataclass(frozen=True, slots=True)
class AvailabilityInterval:
    """Announced available capacity on ``[start_utc, end_utc)``."""

    start_utc: pd.Timestamp
    end_utc: pd.Timestamp
    available_mw: float

    @property
    def hours(self) -> float:
        """Length of the interval in hours."""
        return (self.end_utc - self.start_utc) / pd.Timedelta(hours=1)


@dataclass(frozen=True, slots=True)
class UmmEvent:
    """One TimeSeries of one version (mRID, revision) of an unavailability document.

    Attributes:
        timestamp_published: ``createdDateTime`` of the document version (UTC) - see module docstring.
        fetched_at_utc: measured arrival time of the answer (``None`` for offline parses).
        event_status: new / update / cancelled / withdrawn.
        business_type: ``A54`` unplanned, ``A53`` planned.
        bidding_zone: zone key (``None`` if the EIC is not registered), ``bidding_zone_eic`` the raw EIC.
        plant_type: coarse class of ``psr_type`` (``unknown`` if the document carries no psrType).
        nominal_mw: installed capacity (``nominalP``), ``NaN`` if missing.
        availability: announced available capacity per interval, time-ordered.
        capacity_unavailable_mw: peak of ``nominal_mw − available_mw`` over ``availability`` (≥ 0), ``NaN`` if
            ``nominal_mw`` is missing.
        outage_start_utc / outage_end_utc: announced outage window (TimeSeries dates, else the document period).
    """

    document_mrid: str
    revision_number: int
    series_mrid: str
    document_type: str
    timestamp_published: pd.Timestamp
    fetched_at_utc: pd.Timestamp | None
    doc_status: str
    event_status: EventStatus
    business_type: str | None
    bidding_zone: str | None
    bidding_zone_eic: str | None
    psr_type: str | None
    plant_type: str
    unit_eic: str | None
    unit_name: str | None
    production_unit_eic: str | None
    production_unit_name: str | None
    location: str | None
    nominal_mw: float
    outage_start_utc: pd.Timestamp
    outage_end_utc: pd.Timestamp
    availability: tuple[AvailabilityInterval, ...]
    capacity_unavailable_mw: float
    reason_codes: tuple[str, ...] = ()
    reason_text: str | None = None
    sender_eic: str | None = None
    source: str = ""

    # -- identity ------------------------------------------------------------------------------------------------------
    @property
    def event_id(self) -> str:
        """Unique key of this message: ``mRID/series@revision``."""
        return f"{self.document_mrid}/{self.series_mrid}@{self.revision_number}"

    @property
    def outage_key(self) -> str:
        """Key shared by every revision of the same outage (document mRID and TimeSeries mRID)."""
        return f"{self.document_mrid}/{self.series_mrid}"

    @property
    def is_unplanned(self) -> bool:
        return self.business_type == BUSINESS_TYPE_UNPLANNED

    @property
    def psr_name(self) -> str | None:
        return None if self.psr_type is None else PSR_TYPES.get(self.psr_type, (self.psr_type, ""))[0]

    # -- timing --------------------------------------------------------------------------------------------------------
    @property
    def expected_duration(self) -> pd.Timedelta:
        """Announced outage end minus start."""
        return self.outage_end_utc - self.outage_start_utc

    @property
    def expected_duration_hours(self) -> float:
        return self.expected_duration / pd.Timedelta(hours=1)

    @property
    def publication_lag(self) -> pd.Timedelta:
        """``timestamp_published − outage_start`` (positive: the message came after the outage began)."""
        return self.timestamp_published - self.outage_start_utc

    @property
    def feed_latency(self) -> pd.Timedelta | None:
        """``fetched_at − timestamp_published`` (measured TP visibility delay incl. polling interval)."""
        return None if self.fetched_at_utc is None else self.fetched_at_utc - self.timestamp_published

    def available_at(self, basis: str = "published") -> pd.Timestamp:
        """Earliest time the message could be used: ``published`` (TP time) or ``fetched`` (measured arrival).

        Raises:
            ValueError: ``basis="fetched"`` for an event without ``fetched_at_utc`` or an unknown basis.
        """
        if basis == "published":
            return self.timestamp_published
        if basis == "fetched":
            if self.fetched_at_utc is None:
                raise ValueError(f"{self.event_id}: kein fetched_at_utc (Offline-Parse) - basis='published' nutzen.")
            return self.fetched_at_utc
        raise ValueError(f"Unbekannte Zeitbasis {basis!r} (published | fetched).")

    # -- capacity ------------------------------------------------------------------------------------------------------
    def unavailable_mw_at(self, ts: pd.Timestamp) -> float:
        """Announced unavailable capacity at ``ts``: 0 outside the outage window, ``NaN`` if unknown."""
        t = _as_utc(ts)
        if math.isnan(self.nominal_mw):
            return math.nan
        if not (self.outage_start_utc <= t < self.outage_end_utc):
            return 0.0
        for interval in self.availability:
            if interval.start_utc <= t < interval.end_utc:
                return max(0.0, self.nominal_mw - interval.available_mw)
        return math.nan  # inside the outage window but not covered by the profile

    def unavailable_energy_mwh(self, start: pd.Timestamp, end: pd.Timestamp) -> float:
        """Announced unavailable energy on ``[start, end)`` (profile gaps contribute nothing)."""
        lo, hi = _as_utc(start), _as_utc(end)
        if hi <= lo:
            return 0.0
        if math.isnan(self.nominal_mw):
            return math.nan
        total = 0.0
        for interval in self.availability:
            a, b = max(lo, interval.start_utc), min(hi, interval.end_utc)
            if b > a:
                total += max(0.0, self.nominal_mw - interval.available_mw) * ((b - a) / pd.Timedelta(hours=1))
        return total

    # -- serialisation -------------------------------------------------------------------------------------------------
    def to_record(self) -> dict[str, Any]:
        """JSON-serialisable record (derived convenience fields are written but ignored on read)."""
        def iso(ts: pd.Timestamp | None) -> str | None:
            return None if ts is None else _as_utc(ts).isoformat()

        def num(value: float) -> float | None:
            return None if math.isnan(value) else float(value)

        return {
            "schema_version": EVENT_LOG_SCHEMA_VERSION,
            "event_id": self.event_id,
            "document_mrid": self.document_mrid, "revision_number": self.revision_number,
            "series_mrid": self.series_mrid, "document_type": self.document_type,
            "timestamp_published": iso(self.timestamp_published), "fetched_at_utc": iso(self.fetched_at_utc),
            "doc_status": self.doc_status, "event_status": self.event_status.value,
            "business_type": self.business_type,
            "bidding_zone": self.bidding_zone, "bidding_zone_eic": self.bidding_zone_eic,
            "psr_type": self.psr_type, "plant_type": self.plant_type,
            "unit_eic": self.unit_eic, "unit_name": self.unit_name,
            "production_unit_eic": self.production_unit_eic, "production_unit_name": self.production_unit_name,
            "location": self.location, "nominal_mw": num(self.nominal_mw),
            "outage_start_utc": iso(self.outage_start_utc), "outage_end_utc": iso(self.outage_end_utc),
            "availability": [[iso(i.start_utc), iso(i.end_utc), i.available_mw] for i in self.availability],
            "capacity_unavailable_mw": num(self.capacity_unavailable_mw),
            "expected_duration_hours": self.expected_duration_hours,
            "reason_codes": list(self.reason_codes), "reason_text": self.reason_text,
            "sender_eic": self.sender_eic, "source": self.source,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> UmmEvent:
        """Inverse of ``to_record``.

        Raises:
            UmmDataError: unknown schema version or missing/invalid fields.
        """
        if record.get("schema_version") != EVENT_LOG_SCHEMA_VERSION:
            raise UmmDataError(f"Unbekannte schema_version {record.get('schema_version')!r}.")

        def ts(key: str) -> pd.Timestamp:
            return _as_utc(record[key])

        def num(key: str) -> float:
            value = record[key]
            return math.nan if value is None else float(value)

        try:
            fetched = record["fetched_at_utc"]
            event = cls(
                document_mrid=str(record["document_mrid"]), revision_number=int(record["revision_number"]),
                series_mrid=str(record["series_mrid"]), document_type=str(record["document_type"]),
                timestamp_published=ts("timestamp_published"),
                fetched_at_utc=None if fetched is None else _as_utc(fetched),
                doc_status=str(record["doc_status"]), event_status=EventStatus(record["event_status"]),
                business_type=record["business_type"],
                bidding_zone=record["bidding_zone"], bidding_zone_eic=record["bidding_zone_eic"],
                psr_type=record["psr_type"], plant_type=str(record["plant_type"]),
                unit_eic=record["unit_eic"], unit_name=record["unit_name"],
                production_unit_eic=record["production_unit_eic"],
                production_unit_name=record["production_unit_name"],
                location=record["location"], nominal_mw=num("nominal_mw"),
                outage_start_utc=ts("outage_start_utc"), outage_end_utc=ts("outage_end_utc"),
                availability=tuple(AvailabilityInterval(_as_utc(a), _as_utc(b), float(q))
                                   for a, b, q in record["availability"]),
                capacity_unavailable_mw=num("capacity_unavailable_mw"),
                reason_codes=tuple(record["reason_codes"]), reason_text=record["reason_text"],
                sender_eic=record["sender_eic"], source=str(record["source"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise UmmDataError(f"Ungültiger Event-Record: {type(exc).__name__}: {exc}") from None
        if event.event_id != record.get("event_id", event.event_id):
            raise UmmDataError(f"event_id {record.get('event_id')!r} passt nicht zu den Feldern ({event.event_id}).")
        return event


EVENT_FRAME_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp_published", "event_status", "plant_type", "bidding_zone", "capacity_unavailable_mw",
    "expected_duration", "event_id", "outage_key", "revision_number", "business_type", "doc_status", "psr_type",
    "unit_name", "unit_eic", "nominal_mw", "outage_start_utc", "outage_end_utc", "expected_duration_hours",
    "publication_lag_hours", "fetched_at_utc", "feed_latency_s", "reason_codes", "reason_text", "bidding_zone_eic",
    "document_type", "source",
)


def events_to_frame(events: Iterable[UmmEvent]) -> pd.DataFrame:
    """Events as a table: the six core features first, sorted by publication time and event id."""
    rows = [{
        "timestamp_published": e.timestamp_published, "event_status": e.event_status.value,
        "plant_type": e.plant_type, "bidding_zone": e.bidding_zone,
        "capacity_unavailable_mw": e.capacity_unavailable_mw, "expected_duration": e.expected_duration,
        "event_id": e.event_id, "outage_key": e.outage_key, "revision_number": e.revision_number,
        "business_type": e.business_type, "doc_status": e.doc_status, "psr_type": e.psr_type,
        "unit_name": e.unit_name, "unit_eic": e.unit_eic, "nominal_mw": e.nominal_mw,
        "outage_start_utc": e.outage_start_utc, "outage_end_utc": e.outage_end_utc,
        "expected_duration_hours": e.expected_duration_hours,
        "publication_lag_hours": e.publication_lag / pd.Timedelta(hours=1),
        "fetched_at_utc": e.fetched_at_utc if e.fetched_at_utc is not None else pd.NaT,
        "feed_latency_s": np.nan if e.feed_latency is None else e.feed_latency.total_seconds(),
        "reason_codes": ",".join(e.reason_codes), "reason_text": e.reason_text,
        "bidding_zone_eic": e.bidding_zone_eic, "document_type": e.document_type, "source": e.source,
    } for e in events]
    frame = pd.DataFrame(rows, columns=list(EVENT_FRAME_COLUMNS))
    if frame.empty:
        return frame
    return frame.sort_values(["timestamp_published", "event_id"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# XML helpers (namespace-agnostic, entity-free)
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
    if child is None or child.text is None:
        return None
    value = child.text.strip()
    return value or None


def _safe_root(xml_bytes: bytes, what: str) -> ET.Element:
    """Parse XML that declares no DOCTYPE/ENTITY (no entity expansion, no external resources)."""
    if _FORBIDDEN_XML.search(xml_bytes):
        raise UmmDocumentError(f"{what}: DOCTYPE/ENTITY-Deklaration abgelehnt.")
    try:
        return ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise UmmDocumentError(f"{what}: kein gültiges XML ({exc}).") from None


def _acknowledgement_reason(root: ET.Element) -> str:
    reasons = [f"{_text(r, 'code') or '?'}: {_text(r, 'text') or ''}".strip() for r in _children(root, "Reason")]
    return " | ".join(reasons) or "ohne Begründung"


def _acknowledgement_reason_bytes(payload: bytes) -> str | None:
    """Reason text if ``payload`` is an acknowledgement document, else ``None``."""
    try:
        root = _safe_root(payload, "Antwort")
    except UmmDocumentError:
        return None
    return _acknowledgement_reason(root) if _local(root.tag) == ACKNOWLEDGEMENT_ROOT else None


def _is_no_data(reason: str | None) -> bool:
    return reason is not None and "no matching data" in reason.lower()


def _is_pagination(reason: str | None) -> bool:
    return reason is not None and any(marker in reason.lower() for marker in _PAGINATION_MARKERS)


def _parse_stamp(text: str | None, what: str, counters: Counter[str] | None = None) -> pd.Timestamp:
    """UTC timestamp from ISO text; text without offset is UTC by the IEC 62325 convention (counted)."""
    if not text:
        raise UmmDocumentError(f"{what} fehlt.")
    try:
        ts = pd.Timestamp(text)
    except ValueError:
        raise UmmDocumentError(f"{what} {text!r} ist kein Zeitstempel.") from None
    if ts is pd.NaT:
        raise UmmDocumentError(f"{what} {text!r} ist kein Zeitstempel.")
    if ts.tzinfo is None:
        if counters is None:
            raise UmmDocumentError(f"{what} {text!r} ohne Zeitzone.")
        counters["naive_time_assumed_utc"] += 1
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _date_time(series: ET.Element, prefix: str, counters: Counter[str]) -> pd.Timestamp | None:
    """``<prefix>_DateAndOrTime.date`` + ``.time`` → UTC (``None`` if the date is absent)."""
    day = _text(series, f"{prefix}_DateAndOrTime.date")
    if day is None:
        return None
    clock = _text(series, f"{prefix}_DateAndOrTime.time")
    if clock is None:
        counters["date_without_time"] += 1
        clock = "00:00:00Z"
    return _parse_stamp(f"{day}T{clock}", f"{prefix}_DateAndOrTime", counters)


def resolution_offset(text: str | None) -> pd.DateOffset:
    """ISO-8601 duration of an ``Available_Period`` (``PT1M`` … ``PT60M``, ``P1D``, ``P7D``, ``P1M``, ``P1Y``).

    The ENTSO-E reference example also lists ``PT7D``; days after ``T`` are accepted for that reason.
    """
    match = _DURATION_RE.match(text or "")
    if match is None:
        raise UmmDocumentError(f"Unbekannte Auflösung {text!r}.")
    parts: dict[str, Any] = {k: int(v) for k, v in match.groupdict().items() if v is not None}
    days = parts.pop("days", 0) + parts.pop("tdays", 0)
    if days:
        parts["days"] = days
    if not parts or all(v == 0 for v in parts.values()):
        raise UmmDocumentError(f"Auflösung {text!r} hat die Länge null.")
    return pd.DateOffset(**parts)


def _step(start: pd.Timestamp, offset: pd.DateOffset, n: int) -> pd.Timestamp:
    """``start + n · offset`` (calendar-correct for months and years)."""
    return start if n == 0 else start + offset * n


# ---------------------------------------------------------------------------------------------------------------------
# Document parser
# ---------------------------------------------------------------------------------------------------------------------
def _parse_availability(series: ET.Element, curve: str, window: tuple[pd.Timestamp, pd.Timestamp],
                        counters: Counter[str]) -> tuple[AvailabilityInterval, ...]:
    intervals: list[AvailabilityInterval] = []
    for period in _children(series, "Available_Period"):
        interval_elem = _child(period, "timeInterval")
        if interval_elem is None:
            raise UmmDocumentError("Available_Period ohne timeInterval.")
        start = _parse_stamp(_text(interval_elem, "start"), "Available_Period.start", counters)
        end = _parse_stamp(_text(interval_elem, "end"), "Available_Period.end", counters)
        if end <= start:
            raise UmmDocumentError(f"Available_Period endet vor dem Start ({start} → {end}).")
        offset = resolution_offset(_text(period, "resolution"))
        points: list[tuple[int, float]] = []
        for point in _children(period, "Point"):
            try:
                position = int(_text(point, "position") or "")
                quantity = float(_text(point, "quantity") or "")
            except ValueError:
                raise UmmDocumentError("Point ohne gültige position/quantity.") from None
            if position < 1 or not math.isfinite(quantity):
                raise UmmDocumentError(f"Point position {position} / quantity {quantity} ungültig.")
            if quantity < -AVAILABILITY_TOLERANCE_MW:
                raise UmmDocumentError(f"Negative verfügbare Leistung {quantity} MW.")
            points.append((position, max(0.0, quantity)))
        if not points:
            raise UmmDocumentError("Available_Period ohne Point.")
        positions = [p for p, _ in points]
        if positions != sorted(positions) or len(set(positions)) != len(positions):
            raise UmmDocumentError(f"Point-Positionen nicht streng steigend: {positions}.")
        for idx, (position, quantity) in enumerate(points):
            lo = _step(start, offset, position - 1)
            if curve == "A01":
                hi = _step(start, offset, position)
            else:  # A03 variable-sized blocks: a point holds until the next position or the interval end
                hi = _step(start, offset, points[idx + 1][0] - 1) if idx + 1 < len(points) else end
            hi = min(hi, end)
            if lo >= end:
                counters["point_beyond_interval"] += 1
                continue
            intervals.append(AvailabilityInterval(lo, hi, quantity))
    if not intervals:
        raise UmmDocumentError("TimeSeries ohne Available_Period.")
    intervals.sort(key=lambda i: i.start_utc)
    for left, right in zip(intervals, intervals[1:]):
        if right.start_utc < left.end_utc:
            raise UmmDocumentError(f"Available_Periods überlappen ({left.end_utc} > {right.start_utc}).")
    if intervals[0].start_utc < window[0] or intervals[-1].end_utc > window[1]:
        counters["availability_outside_outage_window"] += 1
    return tuple(intervals)


def _reasons(elem: ET.Element) -> tuple[list[str], list[str]]:
    codes, texts = [], []
    for reason in _children(elem, "Reason"):
        code, text = _text(reason, "code"), _text(reason, "text")
        if code:
            codes.append(code)
        if text:
            texts.append(text)
    return codes, texts


def parse_unavailability_document(xml_bytes: bytes, *, source: str = "document",
                                  fetched_at_utc: pd.Timestamp | None = None,
                                  counters: Counter[str] | None = None) -> list[UmmEvent]:
    """Parse one ``Unavailability_MarketDocument`` into one event per TimeSeries.

    Args:
        xml_bytes: the document as delivered.
        source: label stored on the events (file or ZIP member name).
        fetched_at_utc: measured arrival time; a document published later than this (plus
            ``PUBLICATION_CLOCK_TOLERANCE``) is rejected.
        counters: non-fatal quality counters (updated in place).

    Raises:
        UmmDocumentError: any structural or timing violation (the caller rejects the document).
    """
    counters = counters if counters is not None else Counter()
    root = _safe_root(xml_bytes, source)
    if _local(root.tag) != DOCUMENT_ROOT:
        raise UmmDocumentError(f"{source}: Dokumenttyp {_local(root.tag)!r} statt {DOCUMENT_ROOT}.")
    doc_type = _text(root, "type")
    if doc_type not in DOCUMENT_TYPES:
        raise UmmDocumentError(f"{source}: type {doc_type!r} ist kein Unavailability-Dokument (A80/A77).")
    mrid = _text(root, "mRID")
    if mrid is None:
        raise UmmDocumentError(f"{source}: mRID fehlt.")
    try:
        revision = int(_text(root, "revisionNumber") or "")
    except ValueError:
        raise UmmDocumentError(f"{source}: revisionNumber fehlt oder ist keine Zahl.") from None
    published = _parse_stamp(_text(root, "createdDateTime"), f"{source}: createdDateTime")  # offset mandatory
    fetched = None if fetched_at_utc is None else _as_utc(fetched_at_utc)
    if fetched is not None and published > fetched + PUBLICATION_CLOCK_TOLERANCE:
        raise UmmDocumentError(f"{source}: createdDateTime {published} liegt nach dem Empfang {fetched}.")
    status_elem = _child(root, "docStatus")
    doc_status = None if status_elem is None else _text(status_elem, "value")
    if doc_status is None:
        counters["doc_status_missing_assumed_active"] += 1  # optional field in the schema; absent = active
        doc_status = DOC_STATUS_ACTIVE
    status = event_status_for(doc_status, revision)
    sender = _text(root, "sender_MarketParticipant.mRID")
    doc_period: tuple[pd.Timestamp, pd.Timestamp] | None = None
    period_elem = _child(root, "unavailability_Time_Period.timeInterval")
    if period_elem is not None and _text(period_elem, "start") and _text(period_elem, "end"):
        doc_period = (_parse_stamp(_text(period_elem, "start"), "unavailability_Time_Period.start", counters),
                      _parse_stamp(_text(period_elem, "end"), "unavailability_Time_Period.end", counters))
    doc_codes, doc_texts = _reasons(root)

    series_list = _children(root, "TimeSeries")
    if not series_list:
        raise UmmDocumentError(f"{source}: keine TimeSeries.")
    events: list[UmmEvent] = []
    for series in series_list:
        series_mrid = _text(series, "mRID") or str(len(events) + 1)
        unit = _text(series, "quantity_Measure_Unit.name")
        if unit != QUANTITY_UNIT_MW:
            raise UmmDocumentError(f"{source}: Einheit {unit!r} statt {QUANTITY_UNIT_MW}.")
        curve = _text(series, "curveType") or "A03"
        if curve not in ("A01", "A03"):
            raise UmmDocumentError(f"{source}: curveType {curve} nicht unterstützt.")
        business_type = _text(series, "businessType")
        if business_type not in BUSINESS_TYPES:
            counters["business_type_unknown"] += 1
        start = _date_time(series, "start", counters)
        end = _date_time(series, "end", counters)
        if start is None or end is None:
            if doc_period is None:
                raise UmmDocumentError(f"{source}: kein Ausfallzeitraum (TimeSeries oder Dokument).")
            counters["outage_window_from_document"] += 1
            start, end = start or doc_period[0], end or doc_period[1]
        if end <= start:
            raise UmmDocumentError(f"{source}: Ausfall endet vor dem Start ({start} → {end}).")
        availability = _parse_availability(series, curve, (start, end), counters)

        nominal_text = _text(series, "production_RegisteredResource.pSRType.powerSystemResources.nominalP")
        try:
            nominal = math.nan if nominal_text is None else float(nominal_text)
        except ValueError:
            raise UmmDocumentError(f"{source}: nominalP {nominal_text!r} ist keine Zahl.") from None
        if not math.isnan(nominal) and (not math.isfinite(nominal) or nominal <= 0):
            raise UmmDocumentError(f"{source}: nominalP {nominal} ≤ 0.")
        if math.isnan(nominal):
            counters["nominal_missing"] += 1
            capacity = math.nan
        else:
            above = [i.available_mw for i in availability if i.available_mw > nominal + AVAILABILITY_TOLERANCE_MW]
            if above:
                counters["available_above_nominal"] += len(above)
            capacity = max(max(0.0, nominal - i.available_mw) for i in availability)

        psr_type = _text(series, "production_RegisteredResource.pSRType.psrType")
        if psr_type is None:
            counters["psr_type_missing"] += 1
            plant_type = PLANT_TYPE_UNKNOWN
        elif psr_type in PSR_TYPES:
            plant_type = PSR_TYPES[psr_type][1]
        else:
            counters["psr_type_unknown"] += 1
            plant_type = PLANT_TYPE_UNKNOWN
        zone_eic_text = _text(series, "biddingZone_Domain.mRID")
        zone = zone_for_eic(zone_eic_text, start)
        if zone is None:
            counters["zone_unknown"] += 1
        series_codes, series_texts = _reasons(series)
        codes = tuple(dict.fromkeys(doc_codes + series_codes))
        texts = doc_texts + series_texts

        events.append(UmmEvent(
            document_mrid=mrid, revision_number=revision, series_mrid=series_mrid, document_type=doc_type,
            timestamp_published=published, fetched_at_utc=fetched, doc_status=doc_status, event_status=status,
            business_type=business_type, bidding_zone=zone, bidding_zone_eic=zone_eic_text, psr_type=psr_type,
            plant_type=plant_type,
            unit_eic=(_text(series, "production_RegisteredResource.pSRType.powerSystemResources.mRID")
                      or _text(series, "production_RegisteredResource.mRID")),
            unit_name=(_text(series, "production_RegisteredResource.pSRType.powerSystemResources.name")
                       or _text(series, "production_RegisteredResource.name")),
            production_unit_eic=_text(series, "production_RegisteredResource.mRID"),
            production_unit_name=_text(series, "production_RegisteredResource.name"),
            location=_text(series, "production_RegisteredResource.location.name"),
            nominal_mw=nominal, outage_start_utc=start, outage_end_utc=end, availability=availability,
            capacity_unavailable_mw=capacity, reason_codes=codes,
            reason_text=" | ".join(texts) if texts else None, sender_eic=sender, source=source,
        ))
    return events


# ---------------------------------------------------------------------------------------------------------------------
# Payload parser (ZIP / bare document / acknowledgement)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class ParseReport:
    """Counters of one or more parsed answers."""

    n_payloads: int = 0
    n_documents: int = 0
    n_events: int = 0
    n_no_data: int = 0
    rejected: list[tuple[str, str]] = field(default_factory=list)
    counters: Counter[str] = field(default_factory=Counter)
    publication_time_suspect: bool = False

    def merge(self, other: ParseReport) -> None:
        """Add ``other`` in place."""
        self.n_payloads += other.n_payloads
        self.n_documents += other.n_documents
        self.n_events += other.n_events
        self.n_no_data += other.n_no_data
        self.rejected.extend(other.rejected)
        self.counters.update(other.counters)
        self.publication_time_suspect = self.publication_time_suspect or other.publication_time_suspect

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_payloads": self.n_payloads, "n_documents": self.n_documents, "n_events": self.n_events,
            "n_no_data": self.n_no_data, "n_rejected": len(self.rejected),
            "rejected": [list(r) for r in self.rejected[:50]], "counters": dict(sorted(self.counters.items())),
            "publication_time_suspect": self.publication_time_suspect,
        }


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Events of one or more answers plus the parse report."""

    events: tuple[UmmEvent, ...]
    report: ParseReport

    @staticmethod
    def empty() -> ParseResult:
        return ParseResult((), ParseReport())

    def merged(self, other: ParseResult) -> ParseResult:
        """Union of two results; duplicate ``event_id`` (overlapping windows) keep the first occurrence."""
        report = ParseReport()
        report.merge(self.report)
        report.merge(other.report)
        seen: set[str] = set()
        events: list[UmmEvent] = []
        for event in (*self.events, *other.events):
            if event.event_id in seen:
                report.counters["duplicate_across_windows"] += 1
                continue
            seen.add(event.event_id)
            events.append(event)
        report.n_events = len(events)
        return ParseResult(tuple(events), report)


def split_payload(payload: bytes) -> tuple[list[tuple[str, bytes]], str | None]:
    """Documents contained in an API answer and the acknowledgement reason (``None`` unless it is one).

    Raises:
        UmmPayloadError: corrupt ZIP, limits exceeded, an acknowledgement other than "no matching data", or an
            unexpected document.
    """
    if payload[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        try:
            archive = zipfile.ZipFile(io.BytesIO(payload))
        except zipfile.BadZipFile as exc:
            raise UmmPayloadError(f"Defektes ZIP-Archiv: {exc}") from None
        with archive:
            members = [info for info in archive.infolist() if not info.is_dir()]
            if len(members) > MAX_ZIP_MEMBERS:
                raise UmmPayloadError(f"ZIP mit {len(members)} Dateien > Limit {MAX_ZIP_MEMBERS}.")
            total = sum(info.file_size for info in members)
            if total > MAX_TOTAL_BYTES:
                raise UmmPayloadError(f"ZIP entpackt {total} Bytes > Limit {MAX_TOTAL_BYTES}.")
            documents: list[tuple[str, bytes]] = []
            for info in sorted(members, key=lambda i: i.filename):
                if not info.filename.lower().endswith(".xml"):
                    logger.warning("⚠️  ZIP-Mitglied %s ist kein XML - ignoriert.", info.filename)
                    continue
                if info.file_size > MAX_MEMBER_BYTES:
                    raise UmmPayloadError(f"ZIP-Mitglied {info.filename}: {info.file_size} Bytes > Limit.")
                try:
                    data = archive.read(info)
                except (zipfile.BadZipFile, OSError) as exc:  # CRC error, truncated member
                    raise UmmPayloadError(f"ZIP-Mitglied {info.filename} nicht lesbar: {exc}") from None
                documents.append((info.filename, data))
            return documents, None
    stripped = payload.lstrip(b"\xef\xbb\xbf \t\r\n")
    if not stripped.startswith(b"<"):
        raise UmmPayloadError(f"Antwort ist weder ZIP noch XML (erste Bytes {payload[:16]!r}).")
    try:
        root = _safe_root(stripped, "Antwort")
    except UmmDocumentError as exc:
        raise UmmPayloadError(str(exc)) from None
    kind = _local(root.tag)
    if kind == ACKNOWLEDGEMENT_ROOT:
        reason = _acknowledgement_reason(root)
        if _is_no_data(reason):
            return [], reason
        if _is_pagination(reason):
            raise UmmPaginationError(f"ENTSO-E-Acknowledgement: {reason}")
        raise UmmPayloadError(f"ENTSO-E-Acknowledgement: {reason}")
    if kind == DOCUMENT_ROOT:
        return [("document.xml", stripped)], None
    raise UmmPayloadError(f"Unerwarteter Dokumenttyp {kind!r}.")


def parse_unavailability_payload(payload: bytes, *, fetched_at_utc: pd.Timestamp | None = None,
                                 query_zone: str | None = None, source: str = "payload") -> ParseResult:
    """Parse one API answer (ZIP, bare document or acknowledgement) into events.

    Malformed documents are rejected one by one (``report.rejected``) and logged; the rest is kept.

    Raises:
        UmmPayloadError: the answer as a whole is unusable (see ``split_payload``).
    """
    report = ParseReport(n_payloads=1)
    documents, ack = split_payload(payload)
    if ack is not None:
        report.n_no_data = 1
        return ParseResult((), report)
    events: list[UmmEvent] = []
    for name, data in documents:
        report.n_documents += 1
        label = f"{source}:{name}"
        try:
            events.extend(parse_unavailability_document(data, source=label, fetched_at_utc=fetched_at_utc,
                                                        counters=report.counters))
        except UmmDocumentError as exc:
            report.rejected.append((label, str(exc)))
            logger.warning("⚠️  UMM-Dokument verworfen: %s", exc)
    if query_zone is not None:
        mismatched = sum(1 for e in events if e.bidding_zone not in (None, query_zone, DE_AT_LU_ZONE))
        if mismatched:
            report.counters["zone_differs_from_query"] += mismatched
    if fetched_at_utc is not None and len(events) >= SUSPECT_MIN_DOCUMENTS:
        stamps = {e.timestamp_published for e in events}
        if len(stamps) == 1 and abs(_as_utc(fetched_at_utc) - next(iter(stamps))) <= SUSPECT_PUBLICATION_WINDOW:
            report.publication_time_suspect = True
            logger.error("❌ %s: alle %d Dokumente tragen createdDateTime %s ≈ Abrufzeit - vermutlich Request-Zeit, "
                         "keine Veröffentlichungszeit.", source, len(events), next(iter(stamps)))
    report.n_events = len(events)
    return ParseResult(tuple(events), report)


# ---------------------------------------------------------------------------------------------------------------------
# Query and transport
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class UnavailabilityQuery:
    """One unavailability request (without ``offset``).

    ``period_*`` is the event window (outage time, mandatory, ≤ 1 year); ``update_*`` the optional update window.
    """

    zone: str
    period_start_utc: pd.Timestamp
    period_end_utc: pd.Timestamp
    document_type: str = DOCUMENT_TYPE_GENERATION
    business_type: str | None = BUSINESS_TYPE_UNPLANNED
    doc_status: str | None = None
    update_start_utc: pd.Timestamp | None = None
    update_end_utc: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "zone", self.zone.strip().upper())
        zone_eic(self.zone)  # raises for unknown zones
        for name in ("period_start_utc", "period_end_utc", "update_start_utc", "update_end_utc"):
            value = getattr(self, name)
            if value is not None:
                if pd.Timestamp(value).tzinfo is None:
                    raise ValueError(f"{name} muss tz-aware sein ({value!r}).")
                object.__setattr__(self, name, _as_utc(value))
        if self.document_type not in DOCUMENT_TYPES:
            raise ValueError(f"documentType {self.document_type!r} nicht unterstützt ({sorted(DOCUMENT_TYPES)}).")
        if self.business_type is not None and self.business_type not in BUSINESS_TYPES:
            raise ValueError(f"businessType {self.business_type!r} unbekannt ({sorted(BUSINESS_TYPES)}).")
        if self.doc_status is not None and self.doc_status not in DOC_STATUSES:
            raise ValueError(f"docStatus {self.doc_status!r} unbekannt ({sorted(DOC_STATUSES)}).")
        if self.period_end_utc <= self.period_start_utc:
            raise ValueError(f"Leeres Ereignisfenster {self.period_start_utc} → {self.period_end_utc}.")
        if self.period_end_utc - self.period_start_utc > MAX_EVENT_WINDOW:
            raise ValueError(f"Ereignisfenster > {MAX_EVENT_WINDOW} (ENTSO-E-Limit ein Jahr).")
        if (self.update_start_utc is None) != (self.update_end_utc is None):
            raise ValueError("Update-Fenster braucht Start und Ende.")
        if self.update_start_utc is not None and self.update_end_utc is not None \
                and self.update_end_utc <= self.update_start_utc:
            raise ValueError(f"Leeres Update-Fenster {self.update_start_utc} → {self.update_end_utc}.")

    @property
    def eic(self) -> str:
        return zone_eic(self.zone)

    @property
    def label(self) -> str:
        upd = ""
        if self.update_start_utc is not None and self.update_end_utc is not None:
            upd = f" upd {_api_time(self.update_start_utc)}→{_api_time(self.update_end_utc, ceil=True)}"
        return (f"{self.document_type} {self.zone} {self.business_type or 'A53+A54'} {self.doc_status or 'default'} "
                f"{_api_time(self.period_start_utc)}→{_api_time(self.period_end_utc, ceil=True)}{upd}")

    def params(self, offset: int = 0) -> dict[str, str]:
        """Request parameters without token (spelling as in entsoe-py 0.8.1)."""
        if offset < 0 or offset > MAX_OFFSET or offset % PAGE_SIZE:
            raise ValueError(f"offset {offset} ungültig (0 … {MAX_OFFSET} in Schritten von {PAGE_SIZE}).")
        params = {
            "documentType": self.document_type,
            "biddingZone_domain": self.eic,
            "periodStart": _api_time(self.period_start_utc),
            "periodEnd": _api_time(self.period_end_utc, ceil=True),
            "offset": str(offset),
        }
        if self.business_type is not None:
            params["businessType"] = self.business_type
        if self.doc_status is not None:
            params["docStatus"] = self.doc_status
        if self.update_start_utc is not None and self.update_end_utc is not None:
            params["periodStartUpdate"] = _api_time(self.update_start_utc)
            params["periodEndUpdate"] = _api_time(self.update_end_utc, ceil=True)
        return params

    def halves(self) -> tuple[UnavailabilityQuery, UnavailabilityQuery] | None:
        """Split along the update axis (if set) else the event axis; ``None`` below ``MIN_SPLIT_SPAN``."""
        if self.update_start_utc is not None and self.update_end_utc is not None:
            lo, hi = self.update_start_utc, self.update_end_utc
            if hi - lo <= MIN_SPLIT_SPAN:
                return None
            mid = (lo + (hi - lo) / 2).ceil("min")
            return (dataclasses.replace(self, update_end_utc=mid), dataclasses.replace(self, update_start_utc=mid))
        lo, hi = self.period_start_utc, self.period_end_utc
        if hi - lo <= MIN_SPLIT_SPAN:
            return None
        mid = (lo + (hi - lo) / 2).ceil("min")
        return (dataclasses.replace(self, period_end_utc=mid), dataclasses.replace(self, period_start_utc=mid))


class PayloadSource(Protocol):
    """Anything that returns the raw answer (bytes) of one unavailability request page."""

    def get_payload(self, query: UnavailabilityQuery, offset: int = 0) -> bytes: ...


class EntsoeUnavailabilityClient:
    """ENTSO-E unavailability client (A80/A77) with pacing and exponential backoff (as ``EntsoeApiClient``)."""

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

    def get_payload(self, query: UnavailabilityQuery, offset: int = 0) -> bytes:
        """Raw answer of one page: ZIP bytes, a bare document, or a "no matching data" acknowledgement.

        Raises:
            EntsoeAuthError: HTTP 401/403.
            UmmPaginationError: the API reports more documents than the offset paging can deliver.
            EntsoeRequestError: other non-retryable HTTP errors or request exceptions.
            EntsoeFetchError: retryable failures persisted over ``RetryPolicy.max_attempts``.
        """
        params = {"securityToken": self._token, **query.params(offset)}
        label = f"{query.label} offset {offset}"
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
                content = response.content or b""
                if status == 200:
                    return content
                reason = _acknowledgement_reason_bytes(content)
                if status == 400 and _is_no_data(reason):
                    return content
                if status == 400 and _is_pagination(reason):
                    raise UmmPaginationError(self._redact(f"{label}: {reason}"))
                if status in (401, 403):
                    raise EntsoeAuthError(f"{label}: HTTP {status} - Token abgelehnt ({self._redact(reason or '')}).")
                if status not in _RETRYABLE_STATUS:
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
# Paging, window splitting and raw cache
# ---------------------------------------------------------------------------------------------------------------------
def _raw_name(query: UnavailabilityQuery, offset: int, fetched: pd.Timestamp, payload: bytes) -> str:
    suffix = "zip" if payload[:2] == b"PK" else "xml"
    upd = ""
    if query.update_start_utc is not None and query.update_end_utc is not None:
        upd = f"_U{_api_time(query.update_start_utc)}-{_api_time(query.update_end_utc, ceil=True)}"
    return (f"{query.document_type}_{query.zone}_{query.doc_status or 'ALL'}_{query.business_type or 'ALL'}"
            f"_P{_api_time(query.period_start_utc)}-{_api_time(query.period_end_utc, ceil=True)}{upd}"
            f"_o{offset}_{_file_time(fetched)}.{suffix}")


def write_raw_payload(raw_dir: Path, query: UnavailabilityQuery, offset: int, fetched: pd.Timestamp,
                      payload: bytes) -> Path | None:
    """Atomically store one raw answer (vintage). An I/O error is logged and never stops the feed."""
    path = raw_dir / query.zone / _raw_name(query, offset, fetched, payload)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    except OSError as exc:
        logger.error("❌ Rohantwort %s nicht gespeichert: %s", path.name, exc)
        return None
    return path


def _fetch_pages(source: PayloadSource, query: UnavailabilityQuery, now: Callable[[], pd.Timestamp],
                 raw_dir: Path | None) -> ParseResult:
    result = ParseResult.empty()
    for offset in range(0, MAX_OFFSET + PAGE_SIZE, PAGE_SIZE):
        payload = source.get_payload(query, offset)
        fetched = now()
        if raw_dir is not None:
            write_raw_payload(raw_dir, query, offset, fetched, payload)
        page = parse_unavailability_payload(payload, fetched_at_utc=fetched, query_zone=query.zone,
                                            source=f"{query.zone}/{query.doc_status or 'ALL'}/o{offset}")
        result = result.merged(page)
        if page.report.n_no_data or page.report.n_documents < PAGE_SIZE:
            return result
    raise UmmPaginationError(f"{query.label}: mehr als {MAX_OFFSET + PAGE_SIZE} Dokumente - Fenster teilen.")


def fetch_unavailability(source: PayloadSource, query: UnavailabilityQuery, *,
                         now: Callable[[], pd.Timestamp] = utc_now, raw_dir: Path | None = None) -> ParseResult:
    """All pages of ``query``; an overflowing window is split in halves recursively.

    Raises:
        UmmPaginationError: the window cannot be split below ``MIN_SPLIT_SPAN`` and still overflows.
        EntsoeFetchError / EntsoeAuthError / UmmPayloadError: see ``EntsoeUnavailabilityClient.get_payload``.
    """
    try:
        return _fetch_pages(source, query, now, raw_dir)
    except UmmPaginationError:
        halves = query.halves()
        if halves is None:
            raise
        logger.info("ℹ️  %s: zu viele Dokumente - Fenster wird geteilt.", query.label)
        left = fetch_unavailability(source, halves[0], now=now, raw_dir=raw_dir)
        right = fetch_unavailability(source, halves[1], now=now, raw_dir=raw_dir)
        return left.merged(right)


# ---------------------------------------------------------------------------------------------------------------------
# Real-time poller
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PollResult:
    """Outcome of one poll over every (zone, docStatus)."""

    polled_at_utc: pd.Timestamp
    events: tuple[UmmEvent, ...]
    n_duplicates: int
    report: ParseReport
    failures: dict[str, str]

    @property
    def ok(self) -> bool:
        return not self.failures


class UmmPoller:
    """Incremental poller on the update axis with per-(zone, status) watermarks and de-duplication.

    Every poll re-queries ``[watermark − overlap, now]`` so that documents that become visible late are not lost; the
    watermark only advances after a successful query. Events already seen (by ``event_id``) are dropped.
    """

    def __init__(self, source: PayloadSource, zones: Sequence[str] = DEFAULT_POLL_ZONES, *,
                 document_type: str = DOCUMENT_TYPE_GENERATION,
                 business_type: str | None = BUSINESS_TYPE_UNPLANNED,
                 statuses: Sequence[str] = DEFAULT_POLL_STATUSES,
                 overlap: pd.Timedelta = pd.Timedelta(minutes=30),
                 initial_lookback: pd.Timedelta = pd.Timedelta(hours=6),
                 event_lookback: pd.Timedelta = pd.Timedelta(days=7),
                 event_horizon: pd.Timedelta = pd.Timedelta(days=357),
                 dedupe_retention: pd.Timedelta = pd.Timedelta(days=3),
                 now: Callable[[], pd.Timestamp] = utc_now, raw_dir: Path | None = None) -> None:
        if not zones or not statuses:
            raise ValueError("UmmPoller braucht mindestens eine Zone und einen Status.")
        for status in statuses:
            if status not in DOC_STATUSES:
                raise ValueError(f"docStatus {status!r} unbekannt.")
        if event_lookback + event_horizon > MAX_EVENT_WINDOW:
            raise ValueError(f"Ereignisfenster {event_lookback + event_horizon} > {MAX_EVENT_WINDOW}.")
        if dedupe_retention <= overlap:
            raise ValueError("dedupe_retention muss länger als overlap sein.")
        self._source = source
        self._zones = tuple(z.strip().upper() for z in zones)
        for zone in self._zones:
            zone_eic(zone)
        self._document_type = document_type
        self._business_type = business_type
        self._statuses = tuple(statuses)
        self._overlap = overlap
        self._initial_lookback = initial_lookback
        self._event_lookback = event_lookback
        self._event_horizon = event_horizon
        self._retention = dedupe_retention
        self._now = now
        self._raw_dir = raw_dir
        self._watermarks: dict[str, pd.Timestamp] = {}
        self._seen: dict[str, pd.Timestamp] = {}

    @property
    def watermarks(self) -> dict[str, pd.Timestamp]:
        """Copy of the update watermarks per ``ZONE/STATUS``."""
        return dict(self._watermarks)

    def query_for(self, zone: str, status: str, polled_at: pd.Timestamp) -> UnavailabilityQuery:
        """Query of one (zone, status) at ``polled_at``."""
        mark = self._watermarks.get(f"{zone}/{status}")
        update_start = polled_at - self._initial_lookback if mark is None else mark - self._overlap
        return UnavailabilityQuery(
            zone=zone, period_start_utc=polled_at - self._event_lookback,
            period_end_utc=polled_at + self._event_horizon, document_type=self._document_type,
            business_type=self._business_type, doc_status=status,
            update_start_utc=update_start, update_end_utc=polled_at)

    def poll_once(self) -> PollResult:
        """Query every (zone, status) once and return the events not seen before, in publication order.

        Raises:
            EntsoeAuthError: the token is missing or rejected (fatal - every further query would fail too).
        """
        polled_at = _as_utc(self._now())
        report = ParseReport()
        failures: dict[str, str] = {}
        new: list[UmmEvent] = []
        duplicates = 0
        for zone in self._zones:
            for status in self._statuses:
                key = f"{zone}/{status}"
                query = self.query_for(zone, status, polled_at)
                try:
                    result = fetch_unavailability(self._source, query, now=self._now, raw_dir=self._raw_dir)
                except EntsoeAuthError:
                    raise
                except EntsoeFetchError as exc:  # incl. request, payload and pagination errors
                    failures[key] = str(exc)
                    logger.error("❌ UMM-Abfrage %s fehlgeschlagen (Watermark bleibt): %s", key, exc)
                    continue
                self._watermarks[key] = polled_at
                report.merge(result.report)
                for event in result.events:
                    if event.event_id in self._seen:
                        duplicates += 1
                        continue
                    self._seen[event.event_id] = polled_at
                    new.append(event)
        cutoff = polled_at - self._retention
        self._seen = {k: v for k, v in self._seen.items() if v >= cutoff}
        new.sort(key=lambda e: (e.timestamp_published, e.event_id))
        logger.info("ℹ️  UMM-Poll %s: %d neue Events, %d Duplikate, %d verworfen, %d Fehler",
                    polled_at.isoformat(), len(new), duplicates, len(report.rejected), len(failures))
        return PollResult(polled_at, tuple(new), duplicates, report, failures)


# ---------------------------------------------------------------------------------------------------------------------
# Append-only JSONL event log
# ---------------------------------------------------------------------------------------------------------------------
def default_event_log(document_type: str = DOCUMENT_TYPE_GENERATION) -> Path:
    """``data/remit/umm_events_<type>.jsonl``."""
    return REMIT_DIR / f"umm_events_{document_type}.jsonl"


def append_events_jsonl(path: Path, events: Iterable[UmmEvent]) -> int:
    """Append events (one JSON object per line), flush and fsync. Returns the number of lines written.

    Raises:
        OSError: the log cannot be written (the caller keeps the events and retries).
    """
    lines = [json.dumps(e.to_record(), ensure_ascii=False, sort_keys=True) for e in events]
    if not lines:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return len(lines)


def read_events_jsonl(path: Path) -> list[UmmEvent]:
    """Read an event log. A truncated *last* line (crash during a write) is skipped with a warning.

    Raises:
        UmmDataError: a corrupt line anywhere but at the end, or a record that fails validation.
    """
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    events: list[UmmEvent] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            if number == len(lines):
                logger.warning("⚠️  %s: letzte Zeile %d unvollständig - übersprungen (%s).", path.name, number, exc)
                break
            raise UmmDataError(f"{path.name}: Zeile {number} ist kein JSON ({exc}).") from None
        try:
            events.append(UmmEvent.from_record(record))
        except UmmDataError as exc:
            raise UmmDataError(f"{path.name}: Zeile {number}: {exc}") from None
    return events


# ---------------------------------------------------------------------------------------------------------------------
# Loop and CLI
# ---------------------------------------------------------------------------------------------------------------------
EXIT_OK: Final[int] = 0
EXIT_PARTIAL: Final[int] = 3
EXIT_AUTH: Final[int] = 4


def run_poll_loop(poller: UmmPoller, event_log: Path, *, interval_s: float = 300.0,
                  max_iterations: int | None = None, sleep: Callable[[float], None] = time.sleep) -> int:
    """Poll forever (or ``max_iterations`` times) and append new events to ``event_log``.

    Events whose write fails stay buffered and are written with the next successful append.

    Returns:
        ``EXIT_AUTH`` on a rejected token, ``EXIT_PARTIAL`` if the last poll had failures or unwritten events,
        else ``EXIT_OK``.
    """
    pending: list[UmmEvent] = []
    iteration = 0
    exit_code = EXIT_OK
    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        try:
            result = poller.poll_once()
        except EntsoeAuthError as exc:
            logger.error("❌ UMM-Poller gestoppt: %s", exc)
            return EXIT_AUTH
        pending.extend(result.events)
        try:
            append_events_jsonl(event_log, pending)
            pending = []
        except OSError as exc:
            logger.error("❌ Event-Log %s nicht beschreibbar (%d Events gepuffert): %s", event_log, len(pending), exc)
        for event in result.events:
            logger.info("⚡ %s %s %s %s %.0f MW bis %s (%s)", event.event_status.value, event.bidding_zone,
                        event.plant_type, event.unit_name or event.unit_eic, event.capacity_unavailable_mw,
                        event.outage_end_utc.isoformat(), event.event_id)
        exit_code = EXIT_PARTIAL if (result.failures or pending) else EXIT_OK
        if max_iterations is None or iteration < max_iterations:
            sleep(interval_s)
    return exit_code


def _parse_files(paths: Sequence[str]) -> int:
    events: list[UmmEvent] = []
    for name in paths:
        payload = Path(name).read_bytes()
        result = parse_unavailability_payload(payload, source=Path(name).name)
        events.extend(result.events)
        print(json.dumps({"file": name, **result.report.as_dict()}, ensure_ascii=False))
    frame = events_to_frame(events)
    with pd.option_context("display.width", 200, "display.max_columns", 12):
        print(frame.loc[:, list(EVENT_FRAME_COLUMNS[:8])].to_string(index=False))
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="REMIT UMM scraper (ENTSO-E unavailability of generation units).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="one poll over all zones")
    mode.add_argument("--loop", action="store_true", help="poll forever")
    mode.add_argument("--parse", nargs="+", metavar="FILE", help="parse stored answers offline (ZIP or XML)")
    parser.add_argument("--zones", nargs="+", default=list(DEFAULT_POLL_ZONES))
    parser.add_argument("--statuses", nargs="+", default=list(DEFAULT_POLL_STATUSES), choices=sorted(DOC_STATUSES))
    parser.add_argument("--business-type", default=BUSINESS_TYPE_UNPLANNED, choices=[*sorted(BUSINESS_TYPES), "ALL"])
    parser.add_argument("--document-type", default=DOCUMENT_TYPE_GENERATION, choices=sorted(DOCUMENT_TYPES))
    parser.add_argument("--interval", type=float, default=300.0, help="seconds between polls (--loop)")
    parser.add_argument("--lookback-hours", type=float, default=6.0, help="update lookback of the first poll")
    parser.add_argument("--event-log", type=Path, default=None)
    parser.add_argument("--no-raw", action="store_true", help="do not cache raw answers")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.parse:
        return _parse_files(args.parse)
    try:
        client = EntsoeUnavailabilityClient()
    except EntsoeAuthError as exc:
        logger.error("❌ %s", exc)
        return EXIT_AUTH
    poller = UmmPoller(
        client, args.zones, document_type=args.document_type,
        business_type=None if args.business_type == "ALL" else args.business_type, statuses=args.statuses,
        initial_lookback=pd.Timedelta(hours=args.lookback_hours), raw_dir=None if args.no_raw else RAW_DIR)
    event_log = args.event_log or default_event_log(args.document_type)
    return run_poll_loop(poller, event_log, interval_s=args.interval, max_iterations=1 if args.once else None)


if __name__ == "__main__":
    sys.exit(main())
