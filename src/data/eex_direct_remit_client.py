"""Alt-data module 4 - direct primary REMIT sources: Nord Pool UMM (API + RSS) and EEX Transparency (DataSource API).

Branch ``feature/eex-direct-remit``. **Data layer only** - no signal, no veto, no contact with prices or returns. The
ENTSO-E Transparency Platform (TP, ``src.data.remit_umm_scraper``) is a *secondary* publication of REMIT inside
information; the first disclosure ("Erstmeldung") happens on an inside information platform (IIP). This module polls two
IIPs directly and records the IIP's own publication stamp of every message version, so that the TP latency can be
measured (``src.features.remit_latency_detector``) and outage hypotheses can be formed from the first disclosure
(``exposure_mapper`` via ``UmmEvent``). Any study that lays these events against returns is a new, separately registered
trial (N ≥ 8, forward test - paper §6.2).

Sources (endpoints verified 2026-10-01 against live answers)
-----------------------------------------------------------
* **Nord Pool REMIT UMM** - public, no key.
  - REST ``https://ummapi.nordpoolgroup.com/messages``: newest first; ``limit`` / ``skip`` paging; filters
    ``messageTypes``, ``areas`` (area EIC), ``fuelTypes``, ``publicationStartDate`` / ``publicationStopDate``,
    ``eventStartDate`` / ``eventStopDate``; ``includeOutdated=true`` also returns every superseded version with its own
    ``publicationDate`` (history back to 2013 - unlike the TP, which serves only the latest revision of an outage).
    ``/messages/{messageId}/{version}`` returns one version (404 if it does not exist). ``unavailabilityTypes`` and
    ``eventStatuses`` are *ignored* by the API (verified) - filtering happens here.
  - RSS 2.0 ``https://ummrss.nordpoolgroup.com/messages/``: the latest 200 UMMs of every type, ``guid`` =
    ``{messageId}_{version}``, ``pubDate`` = ``publicationDate`` to the second (200/200 identical on 2026-10-01).
  - Cloudflare answers the default ``Python-urllib`` user agent with 403; every request carries an honest research
    user agent (``SPEC.user_agent``) - no browser impersonation.
  - Publishers seen on it: Fortum, TVO/PVO, Helen (FI), Electrabel/Engie (BE, FR, NL, DE-TenneT), Nordic and Baltic
    generators. That covers FORTUM and ENGI of the EUR universe.
* **EEX Transparency** - the public website (``eex-transparency.com``) loads its UMM table from an endpoint that answers
  non-browser requests with HTTP 403; it is **not** used (no header spoofing). The machine-readable channel is the
  **EEX Group DataSource REST API** (``https://api1.datasource.eex-group.com``, ``getEvent``, symbol
  ``NonUsabilityGenerationPower``; Basic authentication with an EEX ID - paid subscription, from 550 EUR/month in the
  webshop 2026-10-01). Credentials only from ``EEX_DATASOURCE_USER`` / ``EEX_DATASOURCE_PASSWORD``; without them the
  EEX poller refuses to start (fail-closed) and only Nord Pool runs. Record schema, ``EventID`` layout (29 characters,
  version suffix ``_NNN``) and the ``PublicationTimeStamp`` / ``ModificationTimeStamp`` definitions follow the
  *EEX Transparency Data - API User Guide* v008 (2025-08-19) §5.5, §5.6.2.1, §7.3/7.4. The guide documents single
  records only, not the response envelope: the parser accepts any JSON/XML/CSV envelope that contains records
  (``envelope_verified = False`` in ``SPEC`` until the first authenticated answer).

Timestamps
----------
* ``publication_timestamp_primary`` - the IIP's publication stamp of *this version* (Nord Pool ``publicationDate``,
  100 ns resolution; EEX ``PublicationTimeStamp`` = "publication of this information on the website"). For version 1
  it is the Erstmeldung.
* ``first_publication_timestamp_primary`` - the stamp of version 1 of the message whenever version 1 is known (always
  for version 1 itself; for later versions after ``attach_first_publications`` or the poller's version lookup).
* ``fetched_at_utc`` - measured arrival in this process. Live decisions must use it (``basis="fetched"``); a stamp more
  than ``SPEC.clock_tolerance_s`` after the receipt is refused (publisher clock / parsing error).
* EEX ``ModificationTimeStamp`` (the dispatcher's edit, before publication) and ``TimeStamp`` (undocumented "timestamp
  of the referring data") are kept but never used as publication time.

Code tables (Nord Pool, verified 2026-10-01 against the RSS labels of the same 200 messages)
------------------------------------------------------------------------------------------
``messageType`` 1 production (production *and* generation units), 2 consumption, 3 transmission, 4 other unavailability,
5 market information; ``unavailabilityType`` 1 unplanned, 2 planned; ``eventStatus`` 1 active, 3 dismissed (2 never
observed in 2 000 messages → refused, never guessed); ``reasonCode`` 1 failure, 2 foreseen maintenance; ``fuelType`` n =
ENTSO-E psrType ``B{n:02d}`` (anchors: 1 biomass, 4 gas, 5 hard coal, 6 oil, 11 run-of-river, 12 reservoir, 14
nuclear, 17 waste, 18/19 wind off/onshore) and 100 = "Other" → ``B20``.

Usage::

    python3 -m src.data.eex_direct_remit_client --once                          # one Nord Pool poll → JSONL log
    python3 -m src.data.eex_direct_remit_client --loop --interval 60            # 24/7 (bot-remit-primary service)
    python3 -m src.data.eex_direct_remit_client --loop --source all             # + EEX (needs EEX_DATASOURCE_*)
    python3 -m src.data.eex_direct_remit_client --backfill 2025-11-11 2026-10-01  # Nord Pool history, all versions
    python3 -m src.data.eex_direct_remit_client --parse answer.json --format nordpool

    from src.data.eex_direct_remit_client import read_messages_jsonl, default_primary_log, to_umm_events
    messages = read_messages_jsonl(default_primary_log("nordpool"))
    events = [e for m in messages for e in to_umm_events(m)]      # → event_metrics / exposure_mapper unchanged
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import io
import json
import logging
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Final, Protocol, cast

import pandas as pd
import requests

from src.data.power_zone_mapping import DE_AT_LU_SPLIT_UTC
from src.data.remit_umm_scraper import (
    BUSINESS_TYPE_PLANNED,
    BUSINESS_TYPE_UNPLANNED,
    DE_AT_LU_ZONE,
    DOC_STATUS_ACTIVE,
    DOC_STATUS_CANCELLED,
    DOCUMENT_TYPE_GENERATION,
    DOCUMENT_TYPE_PRODUCTION,
    PLANT_TYPE_UNKNOWN,
    PSR_TYPES,
    REMIT_DIR,
    ZONE_EICS,
    AvailabilityInterval,
    EventStatus,
    UmmEvent,
    zone_for_eic,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Sources, channels, endpoints
# ---------------------------------------------------------------------------------------------------------------------
SOURCE_NORDPOOL: Final[str] = "nordpool"
SOURCE_EEX: Final[str] = "eex"
SOURCES: Final[tuple[str, ...]] = (SOURCE_NORDPOOL, SOURCE_EEX)

CHANNEL_NORDPOOL_API: Final[str] = "nordpool_api"
CHANNEL_NORDPOOL_VERSION: Final[str] = "nordpool_api_version"    # one version fetched by id (first-version lookup)
CHANNEL_NORDPOOL_RSS: Final[str] = "nordpool_rss"                # detected on the RSS feed, details from the API
CHANNEL_NORDPOOL_BACKFILL: Final[str] = "nordpool_api_backfill"  # history: fetched_at is NOT the arrival of the news
CHANNEL_EEX_DATASOURCE: Final[str] = "eex_datasource"
CHANNEL_OFFLINE: Final[str] = "offline"
CHANNELS: Final[frozenset[str]] = frozenset({
    CHANNEL_NORDPOOL_API, CHANNEL_NORDPOOL_VERSION, CHANNEL_NORDPOOL_RSS, CHANNEL_NORDPOOL_BACKFILL,
    CHANNEL_EEX_DATASOURCE, CHANNEL_OFFLINE,
})

NORDPOOL_API_URL: Final[str] = "https://ummapi.nordpoolgroup.com/messages"
NORDPOOL_RSS_URL: Final[str] = "https://ummrss.nordpoolgroup.com/messages/"
EEX_DATASOURCE_URL: Final[str] = "https://api1.datasource.eex-group.com"
EEX_SYMBOL_GENERATION: Final[str] = "NonUsabilityGenerationPower"
EEX_USER_ENV: Final[str] = "EEX_DATASOURCE_USER"
EEX_PASSWORD_ENV: Final[str] = "EEX_DATASOURCE_PASSWORD"

MESSAGE_TYPE_PRODUCTION: Final[str] = "production"
STATUS_ACTIVE: Final[str] = "active"
STATUS_DISMISSED: Final[str] = "dismissed"
UNPLANNED: Final[str] = "unplanned"
PLANNED: Final[str] = "planned"

LEVEL_GENERATION_UNIT: Final[str] = "generation_unit"
LEVEL_PRODUCTION_UNIT: Final[str] = "production_unit"
LEVEL_UNIT: Final[str] = "unit"  # EEX: the record does not state whether its EIC is a generation or production unit
UNIT_LEVELS: Final[frozenset[str]] = frozenset({LEVEL_GENERATION_UNIT, LEVEL_PRODUCTION_UNIT, LEVEL_UNIT})

PRIMARY_DIR: Final[Path] = REMIT_DIR / "primary"
PRIMARY_RAW_DIR: Final[Path] = PRIMARY_DIR / "raw"
LOG_SCHEMA_VERSION: Final[int] = 1

# EEX fuel labels → psrType. The DataSource guide does not list the "Source" vocabulary; the ENTSO-E names plus the
# labels of the EEX transparency pages are mapped, anything else stays unknown (descriptive only - matching and the
# registry use EICs, never the fuel).
_EEX_FUEL_KEYWORDS: Final[tuple[tuple[str, str], ...]] = (
    ("wind offshore", "B18"), ("wind onshore", "B19"), ("offshore", "B18"), ("onshore", "B19"),
    ("pumped storage", "B10"), ("run-of-the-river", "B11"), ("run of river", "B11"), ("run-of-river", "B11"),
    ("seasonal store", "B12"), ("reservoir", "B12"), ("uranium", "B14"), ("nuclear", "B14"),
    ("lignite", "B02"), ("brown coal", "B02"), ("coal-derived gas", "B03"), ("hard coal", "B05"), ("coal", "B05"),
    ("natural gas", "B04"), ("fossil gas", "B04"), ("gas", "B04"), ("oil shale", "B07"), ("oil", "B06"),
    ("peat", "B08"), ("geothermal", "B09"), ("biomass", "B01"), ("waste", "B17"), ("garbage", "B17"),
    ("solar", "B16"), ("marine", "B13"), ("other renewable", "B15"), ("battery", "B25"), ("storage", "B25"),
    ("others", "B20"), ("other", "B20"),
)

# EEX country code → bidding zone for single-zone countries (DE/AT before the 2018-09-30 22:00 UTC split: DE_AT_LU).
# Multi-zone countries (IT, SE, NO, DK) stay unmapped: the exposure mapper falls back to the registry zone and flags it.
_EEX_COUNTRY_ZONES: Final[tuple[tuple[str, str], ...]] = (
    ("AT", "AT"), ("BE", "BE"), ("CH", "CH"), ("CZ", "CZ"), ("DE", "DE_LU"), ("ES", "ES"), ("FI", "FI"), ("FR", "FR"),
    ("GB", "GB"), ("GR", "GR"), ("HU", "HU"), ("IE", "IE_SEM"), ("NL", "NL"), ("PL", "PL"), ("PT", "PT"), ("RO", "RO"),
    ("BG", "BG"), ("SI", "SI"), ("SK", "SK"), ("HR", "HR"),
)


# ---------------------------------------------------------------------------------------------------------------------
# Frozen specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PrimaryRemitSpec:
    """Sources, code tables, timing and polling rules - hashed and pinned in ``tests/test_eex_direct_remit.py``."""

    version: str = "primary-remit-v1-2026-10-01"
    endpoints_verified_on: str = "2026-10-01"
    nordpool_api_url: str = NORDPOOL_API_URL
    nordpool_rss_url: str = NORDPOOL_RSS_URL
    eex_datasource_url: str = EEX_DATASOURCE_URL
    eex_symbol: str = EEX_SYMBOL_GENERATION
    eex_envelope_verified: bool = False
    eex_fuel_mapping_verified: bool = False
    eex_capacity_rule: str = ("NUMCapacity is authoritative, available = installed - NUM; a non-additive AvailableCapacity "
                              "is kept as reported_available_mw (guide sample: installed 108, available 18, NUM 42)")
    nordpool_message_types: tuple[tuple[int, str], ...] = (
        (1, MESSAGE_TYPE_PRODUCTION), (2, "consumption"), (3, "transmission"), (4, "other_unavailability"),
        (5, "market_information"))
    nordpool_polled_message_types: tuple[int, ...] = (1,)
    nordpool_include_outdated: bool = True
    nordpool_multi_value_encoding: str = "repeated query parameters (comma lists are misread by the API)"
    nordpool_unavailability_types: tuple[tuple[int, str], ...] = ((1, UNPLANNED), (2, PLANNED))
    nordpool_event_statuses: tuple[tuple[int, str], ...] = ((1, STATUS_ACTIVE), (3, STATUS_DISMISSED))
    nordpool_reason_codes: tuple[tuple[int, str], ...] = ((1, "failure"), (2, "foreseen_maintenance"))
    nordpool_fuel_types: tuple[tuple[int, str], ...] = tuple((n, f"B{n:02d}") for n in range(1, 21)) + ((100, "B20"),)
    eex_types: tuple[tuple[str, str], ...] = (("Planned", PLANNED), ("Unplanned", UNPLANNED))
    eex_statuses: tuple[tuple[str, str], ...] = (("Active", STATUS_ACTIVE), ("Dismissed", STATUS_DISMISSED))
    eex_event_id_pattern: str = r"^(?P<base>.+)_(?P<version>\d{3})$"
    eex_fuel_keywords: tuple[tuple[str, str], ...] = _EEX_FUEL_KEYWORDS
    eex_country_zones: tuple[tuple[str, str], ...] = _EEX_COUNTRY_ZONES
    business_types: tuple[tuple[str, str], ...] = ((UNPLANNED, BUSINESS_TYPE_UNPLANNED), (PLANNED, BUSINESS_TYPE_PLANNED))
    status_mapping: str = "active: A05 (version 1 new, later update); dismissed: A09 cancelled"
    publication_basis: str = "IIP publication stamp of the version (Nord Pool publicationDate, EEX PublicationTimeStamp)"
    first_publication: str = "publication stamp of version 1 of the same message"
    live_time_basis: str = "fetched_at_utc"
    clock_tolerance_s: float = 300.0
    capacity_tolerance_mw: float = 0.5
    poll_overlap_s: float = 600.0
    initial_lookback_s: float = 21_600.0
    dedupe_retention_s: float = 259_200.0
    first_publication_retention_s: float = 2_592_000.0
    page_size: int = 500
    max_pages: int = 40
    max_version_fetches: int = 25
    eex_min_interval_per_key_s: float = 10.0
    min_request_interval_s: float = 0.5
    user_agent: str = "energy-relative-value-bot/1.0 (research; REMIT latency study)"

    def __post_init__(self) -> None:
        for code, psr in self.nordpool_fuel_types:
            if psr not in PSR_TYPES:
                raise ValueError(f"fuelType {code} → {psr} ist kein ENTSO-E psrType.")
        for _, psr in self.eex_fuel_keywords:
            if psr not in PSR_TYPES:
                raise ValueError(f"EEX-Brennstoff → {psr} ist kein ENTSO-E psrType.")
        for _, zone in self.eex_country_zones:
            if zone not in ZONE_EICS:
                raise ValueError(f"EEX-Land → Zone {zone} nicht registriert.")
        if self.page_size < 1 or self.max_pages < 1 or self.max_version_fetches < 0:
            raise ValueError("page_size/max_pages/max_version_fetches ungültig.")
        if self.dedupe_retention_s <= self.poll_overlap_s:
            raise ValueError("dedupe_retention_s muss länger als poll_overlap_s sein.")
        if not (self.clock_tolerance_s >= 0 and self.capacity_tolerance_mw >= 0):
            raise ValueError("Toleranzen müssen ≥ 0 sein.")
        re.compile(self.eex_event_id_pattern)

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # -- lookups -------------------------------------------------------------------------------------------------------
    def nordpool_label(self, table: str, code: int) -> str:
        """Label of a Nord Pool code; ``KeyError`` for codes outside the registered table."""
        mapping: dict[int, str] = dict(getattr(self, table))
        return mapping[code]

    def business_type(self, unavailability_type: str | None) -> str | None:
        return None if unavailability_type is None else dict(self.business_types)[unavailability_type]


SPEC: Final[PrimaryRemitSpec] = PrimaryRemitSpec()


# ---------------------------------------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------------------------------------
class PrimaryRemitError(RuntimeError):
    """Base class of transport errors of the primary clients."""


class PrimaryFetchError(PrimaryRemitError):
    """A request failed (retryable failures persisted over the retry budget)."""


class PrimaryRequestError(PrimaryFetchError):
    """A non-retryable request error (HTTP 4xx other than 401/403/404/429, malformed request)."""


class PrimaryNotFoundError(PrimaryRequestError):
    """HTTP 404 - e.g. a message version that does not exist."""


class PrimaryAuthError(PrimaryFetchError):
    """Missing or rejected credentials, or the source blocks the client (HTTP 401/403) - fatal for that source."""


class PrimaryPayloadError(PrimaryFetchError):
    """The answer cannot be parsed as a whole (not JSON/XML, wrong envelope, window overflow)."""


class PrimaryRecordError(ValueError):
    """One record violates the schema or a timing rule (it is rejected, the feed continues)."""


class PrimaryDataError(ValueError):
    """A stored message log is corrupt."""


# ---------------------------------------------------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------------------------------------------------
def utc_now() -> pd.Timestamp:
    """Current time as a tz-aware UTC timestamp."""
    return pd.Timestamp.now(tz="UTC")


def _as_utc(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)  # type: ignore[arg-type]
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def parse_utc(text: object, what: str) -> pd.Timestamp:
    """Strict ISO-8601 stamp with an explicit zone (``Z`` or offset) → UTC; naive or invalid input is refused.

    Raises:
        PrimaryRecordError: missing, naive or unparsable stamp.
    """
    if not isinstance(text, str) or not text.strip():
        raise PrimaryRecordError(f"{what}: Zeitstempel fehlt.")
    raw = text.strip()
    try:
        ts = pd.Timestamp(raw)
    except (ValueError, TypeError) as exc:
        raise PrimaryRecordError(f"{what}: Zeitstempel {raw!r} unlesbar ({exc}).") from None
    if pd.isna(ts):
        raise PrimaryRecordError(f"{what}: Zeitstempel {raw!r} unlesbar.")
    if ts.tzinfo is None:
        raise PrimaryRecordError(f"{what}: Zeitstempel {raw!r} ohne Zeitzone.")
    return ts.tz_convert("UTC")


def _iso(ts: pd.Timestamp | None) -> str | None:
    return None if ts is None else _as_utc(ts).isoformat()


def _api_stamp(ts: pd.Timestamp, *, ceil: bool = False) -> str:
    """``YYYY-MM-DDThh:mm:ssZ`` (Nord Pool filters; window starts floor, window ends ceil to the second)."""
    utc = _as_utc(ts)
    utc = utc.ceil("s") if ceil else utc.floor("s")
    return utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def _eex_stamp(ts: pd.Timestamp, *, ceil: bool = False) -> str:
    """``YYYY-MM-DD hh:mm`` in UTC (DataSource ``Update_Start`` / ``Update_End``, minute resolution)."""
    utc = _as_utc(ts)
    utc = utc.ceil("min") if ceil else utc.floor("min")
    return utc.strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------------------------------------------------------------
# Message model
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CapacityPeriod:
    """Announced capacity on ``[start_utc, end_utc)``: unavailable and available MW.

    ``available_mw`` is always ``installed − unavailable`` (Nord Pool: checked; EEX: derived from ``NUMCapacity``).
    ``reported_available_mw`` keeps an EEX ``AvailableCapacity`` that is not additive (``None`` otherwise).
    """

    start_utc: pd.Timestamp
    end_utc: pd.Timestamp
    unavailable_mw: float
    available_mw: float
    reported_available_mw: float | None = None

    def __post_init__(self) -> None:
        if not self.end_utc > self.start_utc:
            raise PrimaryRecordError(f"Kapazitätsintervall {self.start_utc} → {self.end_utc} leer oder verkehrt.")
        for value in (self.unavailable_mw, self.available_mw):
            if not (math.isfinite(value) and value >= 0):
                raise PrimaryRecordError(f"Kapazität {value!r} MW ungültig.")
        if self.reported_available_mw is not None and not math.isfinite(self.reported_available_mw):
            raise PrimaryRecordError(f"Gemeldete Verfügbarkeit {self.reported_available_mw!r} ungültig.")


@dataclass(frozen=True, slots=True)
class PrimaryUnit:
    """One unit of one message version.

    ``unit_level``: ``generation_unit`` (``eic`` = generation unit, ``production_unit_eic`` its production unit),
    ``production_unit`` (``eic`` = ``production_unit_eic``) or ``unit`` (EEX: level not stated).
    """

    unit_level: str
    eic: str | None
    name: str | None
    production_unit_eic: str | None
    production_unit_name: str | None
    area_eic: str | None
    area_name: str | None
    country: str | None
    bidding_zone: str | None
    fuel_code: str | None
    psr_type: str | None
    installed_mw: float
    periods: tuple[CapacityPeriod, ...]

    def __post_init__(self) -> None:
        if self.unit_level not in UNIT_LEVELS:
            raise PrimaryRecordError(f"Unbekannte Einheitenebene {self.unit_level!r}.")
        if not self.periods:
            raise PrimaryRecordError(f"Einheit {self.eic or self.name}: keine Zeitintervalle.")
        if self.eic is None and self.production_unit_eic is None:
            raise PrimaryRecordError(f"Einheit {self.name!r}: keine EIC.")
        if not (math.isfinite(self.installed_mw) and self.installed_mw >= 0):
            raise PrimaryRecordError(f"Einheit {self.eic}: installierte Leistung {self.installed_mw!r} ungültig.")

    @property
    def generation_unit_eic(self) -> str | None:
        """The generation-unit EIC, if the message states one (EEX ``unit`` level: the EIC as given)."""
        return self.eic if self.unit_level in (LEVEL_GENERATION_UNIT, LEVEL_UNIT) else None

    @property
    def series_key(self) -> str:
        """Key shared by every version of the message for this unit (stable across versions)."""
        key = self.eic or self.production_unit_eic
        assert key is not None  # guaranteed by __post_init__
        return key

    @property
    def outage_start_utc(self) -> pd.Timestamp:
        return min(p.start_utc for p in self.periods)

    @property
    def outage_end_utc(self) -> pd.Timestamp:
        return max(p.end_utc for p in self.periods)

    @property
    def peak_unavailable_mw(self) -> float:
        return max(p.unavailable_mw for p in self.periods)

    @property
    def plant_type(self) -> str:
        return PLANT_TYPE_UNKNOWN if self.psr_type is None else PSR_TYPES[self.psr_type][1]


@dataclass(frozen=True, slots=True)
class PrimaryUmmMessage:
    """One version of one UMM as published by the primary IIP (see module docstring for the timestamps)."""

    source: str
    channel: str
    message_id: str
    version: int
    publication_timestamp_primary: pd.Timestamp
    first_publication_timestamp_primary: pd.Timestamp | None
    fetched_at_utc: pd.Timestamp | None
    message_type: str
    unavailability_type: str | None
    event_status: str
    units: tuple[PrimaryUnit, ...]
    is_outdated: bool | None = None
    publisher_id: str | None = None
    publisher_name: str | None = None
    participant_codes: tuple[str, ...] = ()
    reason_code: str | None = None
    reason_text: str | None = None
    remarks: str | None = None
    cancellation_reason: str | None = None
    modification_timestamp_utc: pd.Timestamp | None = None
    record_timestamp_utc: pd.Timestamp | None = None
    acer_message_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise PrimaryRecordError(f"Unbekannte Quelle {self.source!r}.")
        if self.channel not in CHANNELS:
            raise PrimaryRecordError(f"Unbekannter Kanal {self.channel!r}.")
        if not self.message_id or any(ch in self.message_id for ch in "/@ \t\n"):
            raise PrimaryRecordError(f"Ungültige messageId {self.message_id!r}.")
        if self.version < 1:
            raise PrimaryRecordError(f"{self.message_id}: Version {self.version} < 1.")
        if self.event_status not in (STATUS_ACTIVE, STATUS_DISMISSED):
            raise PrimaryRecordError(f"{self.message_id}: Status {self.event_status!r} unbekannt.")
        if self.unavailability_type not in (None, PLANNED, UNPLANNED):
            raise PrimaryRecordError(f"{self.message_id}: Typ {self.unavailability_type!r} unbekannt.")
        for ts in (self.publication_timestamp_primary, self.first_publication_timestamp_primary, self.fetched_at_utc,
                   self.modification_timestamp_utc, self.record_timestamp_utc):
            if ts is not None and pd.Timestamp(ts).tzinfo is None:
                raise PrimaryRecordError(f"{self.message_id}: Zeitstempel ohne Zeitzone.")
        first = self.first_publication_timestamp_primary
        if self.version == 1 and first is not None and first != self.publication_timestamp_primary:
            raise PrimaryRecordError(f"{self.message_id}: Version 1 mit abweichender Erstmeldung.")
        if first is not None and first > self.publication_timestamp_primary:
            raise PrimaryRecordError(f"{self.message_id}@{self.version}: Erstmeldung nach dieser Version.")
        keys = [u.series_key for u in self.units]
        if len(keys) != len(set(keys)):
            raise PrimaryRecordError(f"{self.message_id}@{self.version}: Einheit doppelt.")

    # -- identity ------------------------------------------------------------------------------------------------------
    @property
    def key(self) -> str:
        """Key shared by every version of the message: ``source:messageId``."""
        return f"{self.source}:{self.message_id}"

    @property
    def event_id(self) -> str:
        """Unique key of this version: ``source:messageId@version``."""
        return f"{self.key}@{self.version}"

    @property
    def business_type(self) -> str | None:
        """ENTSO-E business type: ``A54`` unplanned, ``A53`` planned, ``None`` if the message states no type."""
        return SPEC.business_type(self.unavailability_type)

    @property
    def is_unplanned(self) -> bool:
        return self.unavailability_type == UNPLANNED

    @property
    def removes_outage(self) -> bool:
        return self.event_status == STATUS_DISMISSED

    def available_at(self, basis: str = "published") -> pd.Timestamp:
        """``published`` (IIP stamp of this version) or ``fetched`` (measured arrival).

        Raises:
            ValueError: ``fetched`` without ``fetched_at_utc`` or an unknown basis.
        """
        if basis == "published":
            return self.publication_timestamp_primary
        if basis == "fetched":
            if self.fetched_at_utc is None:
                raise ValueError(f"{self.event_id}: kein fetched_at_utc - basis='published' nutzen.")
            return self.fetched_at_utc
        raise ValueError(f"Unbekannte Zeitbasis {basis!r} (published | fetched).")

    def with_first_publication(self, first: pd.Timestamp | None) -> PrimaryUmmMessage:
        """Copy with ``first_publication_timestamp_primary`` set (no-op for ``None``)."""
        if first is None or first == self.first_publication_timestamp_primary:
            return self
        return dataclasses.replace(self, first_publication_timestamp_primary=_as_utc(first))

    # -- serialisation -------------------------------------------------------------------------------------------------
    def to_record(self) -> dict[str, Any]:
        """JSON-serialisable record (schema ``LOG_SCHEMA_VERSION``)."""
        return {
            "schema_version": LOG_SCHEMA_VERSION, "event_id": self.event_id,
            "source": self.source, "channel": self.channel, "message_id": self.message_id, "version": self.version,
            "publication_timestamp_primary": _iso(self.publication_timestamp_primary),
            "first_publication_timestamp_primary": _iso(self.first_publication_timestamp_primary),
            "fetched_at_utc": _iso(self.fetched_at_utc), "message_type": self.message_type,
            "unavailability_type": self.unavailability_type, "business_type": self.business_type,
            "event_status": self.event_status, "is_outdated": self.is_outdated,
            "publisher_id": self.publisher_id, "publisher_name": self.publisher_name,
            "participant_codes": list(self.participant_codes), "reason_code": self.reason_code,
            "reason_text": self.reason_text, "remarks": self.remarks, "cancellation_reason": self.cancellation_reason,
            "modification_timestamp_utc": _iso(self.modification_timestamp_utc),
            "record_timestamp_utc": _iso(self.record_timestamp_utc),
            "acer_message_ids": list(self.acer_message_ids),
            "units": [{
                "unit_level": u.unit_level, "eic": u.eic, "name": u.name,
                "production_unit_eic": u.production_unit_eic, "production_unit_name": u.production_unit_name,
                "area_eic": u.area_eic, "area_name": u.area_name, "country": u.country,
                "bidding_zone": u.bidding_zone, "fuel_code": u.fuel_code, "psr_type": u.psr_type,
                "installed_mw": u.installed_mw,
                "periods": [[_iso(p.start_utc), _iso(p.end_utc), p.unavailable_mw, p.available_mw,
                             p.reported_available_mw] for p in u.periods],
            } for u in self.units],
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> PrimaryUmmMessage:
        """Inverse of ``to_record``.

        Raises:
            PrimaryDataError: unknown schema version, missing or invalid fields.
        """
        if record.get("schema_version") != LOG_SCHEMA_VERSION:
            raise PrimaryDataError(f"Unbekannte schema_version {record.get('schema_version')!r}.")

        def opt_ts(key: str) -> pd.Timestamp | None:
            value = record.get(key)
            return None if value is None else _as_utc(value)

        try:
            units = tuple(PrimaryUnit(
                unit_level=str(u["unit_level"]), eic=u["eic"], name=u["name"],
                production_unit_eic=u["production_unit_eic"], production_unit_name=u["production_unit_name"],
                area_eic=u["area_eic"], area_name=u["area_name"], country=u["country"],
                bidding_zone=u["bidding_zone"], fuel_code=u["fuel_code"], psr_type=u["psr_type"],
                installed_mw=float(u["installed_mw"]),
                periods=tuple(CapacityPeriod(_as_utc(a), _as_utc(b), float(un), float(av),
                                             None if rep is None else float(rep))
                              for a, b, un, av, rep in u["periods"]),
            ) for u in record["units"])
            message = cls(
                source=str(record["source"]), channel=str(record["channel"]), message_id=str(record["message_id"]),
                version=int(record["version"]),
                publication_timestamp_primary=_as_utc(record["publication_timestamp_primary"]),
                first_publication_timestamp_primary=opt_ts("first_publication_timestamp_primary"),
                fetched_at_utc=opt_ts("fetched_at_utc"), message_type=str(record["message_type"]),
                unavailability_type=record["unavailability_type"], event_status=str(record["event_status"]),
                units=units, is_outdated=record["is_outdated"], publisher_id=record["publisher_id"],
                publisher_name=record["publisher_name"], participant_codes=tuple(record["participant_codes"]),
                reason_code=record["reason_code"], reason_text=record["reason_text"], remarks=record["remarks"],
                cancellation_reason=record["cancellation_reason"],
                modification_timestamp_utc=opt_ts("modification_timestamp_utc"),
                record_timestamp_utc=opt_ts("record_timestamp_utc"),
                acer_message_ids=tuple(record["acer_message_ids"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PrimaryDataError(f"Ungültiger Record: {type(exc).__name__}: {exc}") from None
        if message.event_id != record.get("event_id", message.event_id):
            raise PrimaryDataError(f"event_id {record.get('event_id')!r} passt nicht zu den Feldern.")
        return message


@dataclass(frozen=True, slots=True)
class ParseOutcome:
    """Parsed messages of one answer; ``rejected`` = (reference, reason) of invalid records, ``skipped`` = records
    outside the scope (other message types / symbols) - neither stops the feed."""

    messages: tuple[PrimaryUmmMessage, ...]
    rejected: tuple[tuple[str, str], ...] = ()
    skipped: tuple[tuple[str, str], ...] = ()
    n_records: int = 0
    total: int | None = None


# ---------------------------------------------------------------------------------------------------------------------
# Nord Pool parser (REST JSON)
# ---------------------------------------------------------------------------------------------------------------------
def _num(value: object, what: str) -> float:
    if isinstance(value, bool) or value is None:
        raise PrimaryRecordError(f"{what}: Zahl fehlt.")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise PrimaryRecordError(f"{what}: {value!r} ist keine Zahl.") from None
    if not math.isfinite(out):
        raise PrimaryRecordError(f"{what}: {value!r} ist nicht endlich.")
    return out


def _opt_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _int_code(obj: Mapping[str, Any], key: str, what: str) -> int:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise PrimaryRecordError(f"{what}: {key} {value!r} ist kein Code.")
    return value


def _nordpool_periods(unit: Mapping[str, Any], installed: float, what: str,
                      spec: PrimaryRemitSpec) -> tuple[CapacityPeriod, ...]:
    raw = unit.get("timePeriods")
    if not isinstance(raw, list) or not raw:
        raise PrimaryRecordError(f"{what}: timePeriods fehlen.")
    periods: list[CapacityPeriod] = []
    for i, period in enumerate(raw):
        if not isinstance(period, Mapping):
            raise PrimaryRecordError(f"{what}: timePeriods[{i}] ist kein Objekt.")
        unavailable = _num(period.get("unavailableCapacity"), f"{what} unavailableCapacity")
        available = _num(period.get("availableCapacity"), f"{what} availableCapacity")
        if abs(installed - available - unavailable) > spec.capacity_tolerance_mw:
            raise PrimaryRecordError(f"{what}: installiert {installed} − verfügbar {available} ≠ nicht verfügbar "
                                     f"{unavailable} MW.")
        periods.append(CapacityPeriod(parse_utc(period.get("eventStart"), f"{what} eventStart"),
                                      parse_utc(period.get("eventStop"), f"{what} eventStop"), unavailable, available))
    return tuple(sorted(periods, key=lambda p: (p.start_utc, p.end_utc)))


def _nordpool_unit(unit: Mapping[str, Any], level: str, what: str, spec: PrimaryRemitSpec) -> PrimaryUnit:
    eic = _opt_str(unit.get("eic"))
    installed = _num(unit.get("installedCapacity"), f"{what} installedCapacity")
    fuel = unit.get("fuelType")
    psr: str | None = None
    if fuel is not None:
        if isinstance(fuel, bool) or not isinstance(fuel, int):
            raise PrimaryRecordError(f"{what}: fuelType {fuel!r} ist kein Code.")
        psr = dict(spec.nordpool_fuel_types).get(fuel)
        if psr is None:
            raise PrimaryRecordError(f"{what}: fuelType {fuel} nicht registriert.")
    periods = _nordpool_periods(unit, installed, what, spec)
    area_eic = _opt_str(unit.get("areaEic"))
    start = min(p.start_utc for p in periods)
    if level == LEVEL_GENERATION_UNIT:
        pu_eic, pu_name = _opt_str(unit.get("productionUnitEic")), _opt_str(unit.get("productionUnitName"))
    else:
        pu_eic, pu_name = eic, _opt_str(unit.get("name"))
    return PrimaryUnit(
        unit_level=level, eic=eic, name=_opt_str(unit.get("name")), production_unit_eic=pu_eic,
        production_unit_name=pu_name, area_eic=area_eic, area_name=_opt_str(unit.get("areaName")), country=None,
        bidding_zone=zone_for_eic(area_eic, start), fuel_code=None if fuel is None else str(fuel), psr_type=psr,
        installed_mw=installed, periods=periods)


def parse_nordpool_message(obj: Mapping[str, Any], *, fetched_at_utc: pd.Timestamp | None = None,
                           channel: str = CHANNEL_NORDPOOL_API, spec: PrimaryRemitSpec = SPEC) -> PrimaryUmmMessage:
    """One Nord Pool UMM (one version) → ``PrimaryUmmMessage``.

    Only production messages (``messageType`` 1) carry units the registry can resolve; other types raise
    ``PrimaryRecordError`` with the prefix ``out_of_scope:`` (callers count them as skipped).

    Raises:
        PrimaryRecordError: schema violation, unregistered code, or a publication stamp after the receipt.
    """
    if not isinstance(obj, Mapping):
        raise PrimaryRecordError("UMM ist kein Objekt.")
    message_id = _opt_str(obj.get("messageId"))
    if message_id is None:
        raise PrimaryRecordError("messageId fehlt.")
    what = f"nordpool:{message_id}"
    version = _int_code(obj, "version", what)
    mtype_code = _int_code(obj, "messageType", what)
    try:
        message_type = spec.nordpool_label("nordpool_message_types", mtype_code)
    except KeyError:
        raise PrimaryRecordError(f"{what}: messageType {mtype_code} nicht registriert.") from None
    if mtype_code not in spec.nordpool_polled_message_types:
        raise PrimaryRecordError(f"out_of_scope:{message_type}")
    published = parse_utc(obj.get("publicationDate"), f"{what} publicationDate")
    if fetched_at_utc is not None and published > _as_utc(fetched_at_utc) + pd.Timedelta(
            seconds=spec.clock_tolerance_s):
        raise PrimaryRecordError(f"{what}@{version}: veröffentlicht {published} nach Empfang {fetched_at_utc}.")
    try:
        status = spec.nordpool_label("nordpool_event_statuses", _int_code(obj, "eventStatus", what))
    except KeyError:
        raise PrimaryRecordError(f"{what}: eventStatus {obj.get('eventStatus')!r} nicht registriert.") from None
    utype: str | None = None
    if obj.get("unavailabilityType") is not None:
        try:
            utype = spec.nordpool_label("nordpool_unavailability_types",
                                        _int_code(obj, "unavailabilityType", what))
        except KeyError:
            raise PrimaryRecordError(
                f"{what}: unavailabilityType {obj.get('unavailabilityType')!r} nicht registriert.") from None
    reason_code: str | None = None
    if obj.get("reasonCode") is not None:
        code = _int_code(obj, "reasonCode", what)
        reason_code = dict(spec.nordpool_reason_codes).get(code, str(code))
    units: list[PrimaryUnit] = []
    for key, level in (("generationUnits", LEVEL_GENERATION_UNIT), ("productionUnits", LEVEL_PRODUCTION_UNIT)):
        raw = obj.get(key) or []
        if not isinstance(raw, list):
            raise PrimaryRecordError(f"{what}: {key} ist keine Liste.")
        for i, unit in enumerate(raw):
            if not isinstance(unit, Mapping):
                raise PrimaryRecordError(f"{what}: {key}[{i}] ist kein Objekt.")
            units.append(_nordpool_unit(unit, level, f"{what} {key}[{i}]", spec))
    if not units:
        raise PrimaryRecordError(f"{what}@{version}: Produktionsmeldung ohne Einheit.")
    participants = obj.get("marketParticipants") or []
    codes = tuple(dict.fromkeys(
        str(p.get(k)) for p in participants if isinstance(p, Mapping)
        for k in ("acerCode", "eicCode", "leiCode", "code") if p.get(k)))
    outdated = obj.get("isOutdated")
    return PrimaryUmmMessage(
        source=SOURCE_NORDPOOL, channel=channel, message_id=message_id, version=version,
        publication_timestamp_primary=published,
        first_publication_timestamp_primary=published if version == 1 else None,
        fetched_at_utc=None if fetched_at_utc is None else _as_utc(fetched_at_utc), message_type=message_type,
        unavailability_type=utype, event_status=status, units=tuple(units),
        is_outdated=outdated if isinstance(outdated, bool) else None,
        publisher_id=_opt_str(obj.get("publisherId")), publisher_name=_opt_str(obj.get("publisherName")),
        participant_codes=codes, reason_code=reason_code, reason_text=_opt_str(obj.get("unavailabilityReason")),
        remarks=_opt_str(obj.get("remarks")), cancellation_reason=_opt_str(obj.get("cancellationReason")),
        acer_message_ids=tuple(str(x) for x in (obj.get("acerRssMessageIds") or [])),
    )


def _classify(exc: PrimaryRecordError) -> tuple[bool, str]:
    text = str(exc)
    return (True, text.removeprefix("out_of_scope:")) if text.startswith("out_of_scope:") else (False, text)


def _parse_items(items: Sequence[object], *, fetched_at_utc: pd.Timestamp | None, channel: str,
                 spec: PrimaryRemitSpec, total: int | None) -> ParseOutcome:
    messages: list[PrimaryUmmMessage] = []
    rejected: list[tuple[str, str]] = []
    skipped: list[tuple[str, str]] = []
    for i, item in enumerate(items):
        ref = f"item[{i}]"
        if isinstance(item, Mapping):
            ref = f"{item.get('messageId')}@{item.get('version')}"
        try:
            messages.append(parse_nordpool_message(item, fetched_at_utc=fetched_at_utc,  # type: ignore[arg-type]
                                                   channel=channel, spec=spec))
        except PrimaryRecordError as exc:
            out_of_scope, reason = _classify(exc)
            if out_of_scope:
                skipped.append((ref, reason))
            else:
                rejected.append((ref, reason))
                logger.error("❌ Nord-Pool-UMM %s verworfen: %s", ref, reason)
    return ParseOutcome(tuple(messages), tuple(rejected), tuple(skipped), len(items), total)


def _json_payload(payload: bytes, what: str) -> Any:
    try:
        return json.loads(payload.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PrimaryPayloadError(f"{what}: kein JSON ({type(exc).__name__}: {exc}).") from None


def parse_nordpool_listing(payload: bytes, *, fetched_at_utc: pd.Timestamp | None = None,
                           channel: str = CHANNEL_NORDPOOL_API, spec: PrimaryRemitSpec = SPEC) -> ParseOutcome:
    """A ``/messages`` listing (``{"items": [...], "total": n}``).

    Raises:
        PrimaryPayloadError: not JSON or not the listing envelope.
    """
    obj = _json_payload(payload, "Nord-Pool-Liste")
    if not isinstance(obj, Mapping) or not isinstance(obj.get("items"), list):
        raise PrimaryPayloadError("Nord-Pool-Liste: Umschlag ohne 'items'.")
    total = obj.get("total")
    return _parse_items(obj["items"], fetched_at_utc=fetched_at_utc, channel=channel, spec=spec,
                        total=total if isinstance(total, int) and not isinstance(total, bool) else None)


def parse_nordpool_single(payload: bytes, *, fetched_at_utc: pd.Timestamp | None = None,
                          channel: str = CHANNEL_NORDPOOL_VERSION, spec: PrimaryRemitSpec = SPEC) -> ParseOutcome:
    """A ``/messages/{id}/{version}`` answer (one UMM object)."""
    obj = _json_payload(payload, "Nord-Pool-Meldung")
    if not isinstance(obj, Mapping):
        raise PrimaryPayloadError("Nord-Pool-Meldung: kein Objekt.")
    return _parse_items([obj], fetched_at_utc=fetched_at_utc, channel=channel, spec=spec, total=1)


# ---------------------------------------------------------------------------------------------------------------------
# Nord Pool RSS
# ---------------------------------------------------------------------------------------------------------------------
_FORBIDDEN_XML: Final[re.Pattern[bytes]] = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_RSS_GUID: Final[re.Pattern[str]] = re.compile(r"^(?P<id>[0-9A-Za-z-]+)_(?P<version>\d+)$")
_RSS_TITLE_TYPE: Final[re.Pattern[str]] = re.compile(r"Unavailability of [a-z ]+: (?P<type>[A-Za-z ]+?),")
MAX_XML_BYTES: Final[int] = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class RssItem:
    """One RSS item: identity, publication stamp (second resolution) and the classification in the title."""

    message_id: str
    version: int
    publication_utc: pd.Timestamp
    title: str
    unavailability_type: str | None
    message_type: str | None
    link: str | None

    @property
    def is_production(self) -> bool:
        return self.message_type == "Production"


def _safe_xml(payload: bytes, what: str) -> ET.Element:
    if len(payload) > MAX_XML_BYTES:
        raise PrimaryPayloadError(f"{what}: {len(payload)} Bytes > Limit.")
    if _FORBIDDEN_XML.search(payload):
        raise PrimaryPayloadError(f"{what}: DOCTYPE/ENTITY-Deklaration verweigert.")
    try:
        return ET.fromstring(payload.decode("utf-8-sig"))
    except (UnicodeDecodeError, ET.ParseError) as exc:
        raise PrimaryPayloadError(f"{what}: kein XML ({exc}).") from None


def _rss_date(text: str | None) -> pd.Timestamp:
    if not text:
        raise PrimaryRecordError("pubDate fehlt.")
    cleaned = re.sub(r"\s+Z$", " +0000", text.strip())
    try:
        parsed = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, IndexError) as exc:
        raise PrimaryRecordError(f"pubDate {text!r} unlesbar ({exc}).") from None
    if parsed.tzinfo is None:
        raise PrimaryRecordError(f"pubDate {text!r} ohne Zeitzone.")
    return pd.Timestamp(parsed).tz_convert("UTC")


def parse_nordpool_rss(payload: bytes) -> tuple[tuple[RssItem, ...], tuple[tuple[str, str], ...]]:
    """RSS 2.0 feed → items (newest first, as delivered) and rejected items (reference, reason).

    Raises:
        PrimaryPayloadError: not XML, entity declarations, or no ``channel``.
    """
    root = _safe_xml(payload, "Nord-Pool-RSS")
    channel = root.find("channel")
    if root.tag != "rss" or channel is None:
        raise PrimaryPayloadError("Nord-Pool-RSS: kein <rss><channel>.")
    items: list[RssItem] = []
    rejected: list[tuple[str, str]] = []
    for i, node in enumerate(channel.iter("item")):
        guid = (node.findtext("guid") or "").strip()
        try:
            match = _RSS_GUID.match(guid)
            if match is None:
                raise PrimaryRecordError(f"guid {guid!r} nicht im Format id_version.")
            title = (node.findtext("title") or "").strip()
            head = title.split(",", 1)[0].strip()
            type_match = _RSS_TITLE_TYPE.search(title)
            items.append(RssItem(
                message_id=match.group("id"), version=int(match.group("version")),
                publication_utc=_rss_date(node.findtext("pubDate")), title=title,
                unavailability_type={"Planned": PLANNED, "Unplanned": UNPLANNED}.get(head),
                message_type=None if type_match is None else type_match.group("type").strip(),
                link=_opt_str(node.findtext("link"))))
        except PrimaryRecordError as exc:
            rejected.append((guid or f"item[{i}]", str(exc)))
            logger.error("❌ RSS-Eintrag %s verworfen: %s", guid or i, exc)
    return tuple(items), tuple(rejected)


# ---------------------------------------------------------------------------------------------------------------------
# EEX DataSource parser (JSON / XML / CSV records, envelope-agnostic)
# ---------------------------------------------------------------------------------------------------------------------
_CAPACITY_PAIR: Final[re.Pattern[str]] = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
EEX_FORMATS: Final[tuple[str, ...]] = ("json", "xml", "csv")
MAX_ENVELOPE_DEPTH: Final[int] = 8


def split_eex_event_id(event_id: str, spec: PrimaryRemitSpec = SPEC) -> tuple[str, int]:
    """``0000OSPRFL2022-05-05#5485_002`` → (``0000OSPRFL2022-05-05#5485``, 2).

    Raises:
        PrimaryRecordError: no ``_NNN`` version suffix.
    """
    match = re.match(spec.eex_event_id_pattern, event_id.strip())
    if match is None:
        raise PrimaryRecordError(f"EventID {event_id!r} ohne Versionssuffix _NNN.")
    return match.group("base"), int(match.group("version"))


def parse_capacity_series(text: str) -> list[dict[str, str]]:
    """``AvailableCapacity="18.0",NUMCapacity="42.0",IntervalStart="…",IntervalEnd="…"|…`` → one dict per interval."""
    rows: list[dict[str, str]] = []
    for chunk in text.split("|"):
        if not chunk.strip():
            continue
        pairs = dict(_CAPACITY_PAIR.findall(chunk))
        if not pairs:
            raise PrimaryRecordError(f"CapacitySeries-Abschnitt {chunk[:60]!r} unlesbar.")
        rows.append(pairs)
    return rows


def eex_fuel_psr(label: str | None, spec: PrimaryRemitSpec = SPEC) -> str | None:
    """psrType of an EEX ``Source`` label (exact ENTSO-E names first, then keywords); ``None`` if unknown."""
    if label is None:
        return None
    text = label.strip().lower()
    for psr, (name, _) in PSR_TYPES.items():
        if text == name.lower():
            return psr
    for keyword, psr in spec.eex_fuel_keywords:
        if keyword in text:
            return psr
    return None


def zone_for_country(country: str | None, at_utc: pd.Timestamp, spec: PrimaryRemitSpec = SPEC) -> str | None:
    """Bidding zone of an EEX country code at the outage start (single-zone countries only; DE/AT → DE_AT_LU before
    2018-09-30 22:00 UTC)."""
    if country is None:
        return None
    zone = dict(spec.eex_country_zones).get(country.strip().upper())
    if zone in ("DE_LU", "AT") and _as_utc(at_utc) < DE_AT_LU_SPLIT_UTC:
        return DE_AT_LU_ZONE
    return zone


def _find_records(node: object, depth: int = 0) -> Iterator[Mapping[str, Any]]:
    if depth > MAX_ENVELOPE_DEPTH:
        return
    if isinstance(node, Mapping):
        if "EventID" in node and "Symbol" in node:
            yield node
            return
        for value in node.values():
            yield from _find_records(value, depth + 1)
    elif isinstance(node, list):
        for value in node:
            yield from _find_records(value, depth + 1)


def iter_eex_records(payload: bytes, fmt: str) -> list[dict[str, Any]]:
    """Records of a DataSource answer in ``json`` / ``xml`` / ``csv`` - whatever the envelope.

    Raises:
        PrimaryPayloadError: unknown format or an unparsable answer.
    """
    if fmt == "json":
        return [dict(r) for r in _find_records(_json_payload(payload, "EEX-Antwort"))]
    if fmt == "xml":
        root = _safe_xml(payload, "EEX-Antwort")
        records: list[dict[str, Any]] = []
        for row in root.iter():
            if row.tag.rsplit("}", 1)[-1] != "Row":
                continue
            fields = {f.get("Name"): (f.text or "") for f in row if f.tag.rsplit("}", 1)[-1] == "Field"}
            records.append({k: v for k, v in fields.items() if k})
        return records
    if fmt == "csv":
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise PrimaryPayloadError(f"EEX-CSV: {exc}.") from None
        if not text.strip():
            return []
        header = text.splitlines()[0]
        delimiter = max((";", ",", "\t"), key=header.count)  # field names contain none of them
        try:
            return [dict(row) for row in csv.DictReader(io.StringIO(text), delimiter=delimiter)]
        except csv.Error as exc:
            raise PrimaryPayloadError(f"EEX-CSV unlesbar: {exc}.") from None
    raise PrimaryPayloadError(f"Unbekanntes EEX-Format {fmt!r} ({EEX_FORMATS}).")


def parse_eex_record(record: Mapping[str, Any], *, fetched_at_utc: pd.Timestamp | None = None,
                     spec: PrimaryRemitSpec = SPEC) -> PrimaryUmmMessage:
    """One ``NonUsabilityGenerationPower`` record → ``PrimaryUmmMessage`` (one unit).

    Raises:
        PrimaryRecordError: schema violation (``out_of_scope:`` prefix for other symbols), unknown Type/Status, a
            missing CapacitySeries, or a publication stamp after the receipt.
    """
    symbol = _opt_str(record.get("Symbol"))
    if symbol != spec.eex_symbol:
        raise PrimaryRecordError(f"out_of_scope:{symbol}")
    base, version = split_eex_event_id(str(record.get("EventID") or ""), spec)
    what = f"eex:{base}"
    published = parse_utc(record.get("PublicationTimeStamp"), f"{what} PublicationTimeStamp")
    if fetched_at_utc is not None and published > _as_utc(fetched_at_utc) + pd.Timedelta(
            seconds=spec.clock_tolerance_s):
        raise PrimaryRecordError(f"{what}@{version}: veröffentlicht {published} nach Empfang {fetched_at_utc}.")
    status = dict(spec.eex_statuses).get(str(record.get("Status") or "").strip())
    if status is None:
        raise PrimaryRecordError(f"{what}: Status {record.get('Status')!r} nicht registriert.")
    utype = dict(spec.eex_types).get(str(record.get("Type") or "").strip())
    if utype is None:
        raise PrimaryRecordError(f"{what}: Type {record.get('Type')!r} nicht registriert.")
    installed = _num(record.get("InstalledCapacity"), f"{what} InstalledCapacity")
    series = str(record.get("CapacitySeries") or "")
    rows = parse_capacity_series(series)
    if not rows:
        raise PrimaryRecordError(f"{what}: CapacitySeries fehlt (kein Kapazitätsprofil).")
    periods: list[CapacityPeriod] = []
    for row in rows:
        unavailable = _num(row.get("NUMCapacity"), f"{what} NUMCapacity")
        if unavailable > installed + spec.capacity_tolerance_mw:
            raise PrimaryRecordError(f"{what}: NUM {unavailable} MW > installiert {installed} MW.")
        available_raw = row.get("AvailableCapacity")
        reported = None if available_raw in (None, "") else _num(available_raw, f"{what} AvailableCapacity")
        derived = max(0.0, installed - unavailable)
        periods.append(CapacityPeriod(
            parse_utc(row.get("IntervalStart"), f"{what} IntervalStart"),
            parse_utc(row.get("IntervalEnd"), f"{what} IntervalEnd"), unavailable, derived,
            None if reported is None or abs(reported - derived) <= spec.capacity_tolerance_mw else reported))
    periods.sort(key=lambda p: (p.start_utc, p.end_utc))
    country = _opt_str(record.get("Country"))
    fuel = _opt_str(record.get("Source"))
    unit = PrimaryUnit(
        unit_level=LEVEL_UNIT, eic=_opt_str(record.get("EIC")), name=_opt_str(record.get("UnitID")),
        production_unit_eic=None, production_unit_name=_opt_str(record.get("ProdConsID")), area_eic=None,
        area_name=_opt_str(record.get("ControlArea")), country=country,
        bidding_zone=zone_for_country(country, periods[0].start_utc, spec), fuel_code=fuel,
        psr_type=eex_fuel_psr(fuel, spec), installed_mw=installed, periods=tuple(periods))

    def opt_stamp(key: str) -> pd.Timestamp | None:
        return None if not _opt_str(record.get(key)) else parse_utc(record.get(key), f"{what} {key}")

    return PrimaryUmmMessage(
        source=SOURCE_EEX, channel=CHANNEL_EEX_DATASOURCE, message_id=base, version=version,
        publication_timestamp_primary=published, first_publication_timestamp_primary=published if version == 1 else None,
        fetched_at_utc=None if fetched_at_utc is None else _as_utc(fetched_at_utc),
        message_type=MESSAGE_TYPE_PRODUCTION, unavailability_type=utype, event_status=status, units=(unit,),
        publisher_id=_opt_str(record.get("CompanyID")), publisher_name=_opt_str(record.get("CompanyID")),
        participant_codes=tuple(c for c in (_opt_str(record.get("ACERCode")),) if c),
        reason_text=_opt_str(record.get("NonavailabilityReason")), remarks=_opt_str(record.get("Remarks")),
        modification_timestamp_utc=opt_stamp("ModificationTimeStamp"), record_timestamp_utc=opt_stamp("TimeStamp"),
    )


def parse_eex_payload(payload: bytes, fmt: str = "json", *, fetched_at_utc: pd.Timestamp | None = None,
                      spec: PrimaryRemitSpec = SPEC) -> ParseOutcome:
    """A DataSource ``getEvent`` answer → messages; invalid records are rejected one by one."""
    records = iter_eex_records(payload, fmt)
    messages: list[PrimaryUmmMessage] = []
    rejected: list[tuple[str, str]] = []
    skipped: list[tuple[str, str]] = []
    for i, record in enumerate(records):
        ref = str(record.get("EventID") or f"record[{i}]")
        try:
            messages.append(parse_eex_record(record, fetched_at_utc=fetched_at_utc, spec=spec))
        except PrimaryRecordError as exc:
            out_of_scope, reason = _classify(exc)
            if out_of_scope:
                skipped.append((ref, reason))
            else:
                rejected.append((ref, reason))
                logger.error("❌ EEX-Record %s verworfen: %s", ref, reason)
    return ParseOutcome(tuple(messages), tuple(rejected), tuple(skipped), len(records), None)


# ---------------------------------------------------------------------------------------------------------------------
# Bridge to the TP event model (→ event_metrics, exposure_mapper, plant_ownership_registry)
# ---------------------------------------------------------------------------------------------------------------------
def to_umm_events(message: PrimaryUmmMessage) -> tuple[UmmEvent, ...]:
    """One ``UmmEvent`` per unit, so the grid-shock metric and the frozen exposure mapper run unchanged.

    ``document_mrid`` = ``source:messageId``, ``revision_number`` = version, ``series_mrid`` = unit EIC (stable over
    versions → ``outage_key`` links the versions), ``timestamp_published`` = ``publication_timestamp_primary``.
    Dismissed → A09 cancelled; active → A05 (version 1 new, later update). Generation units keep their production
    unit; production-unit messages leave ``unit_eic`` empty (``resolve_unit`` falls back to the production unit).
    """
    events: list[UmmEvent] = []
    if message.removes_outage:
        doc_status, status = DOC_STATUS_CANCELLED, EventStatus.CANCELLED
    else:
        doc_status = DOC_STATUS_ACTIVE
        status = EventStatus.NEW if message.version == 1 else EventStatus.UPDATE
    for unit in message.units:
        events.append(UmmEvent(
            document_mrid=message.key, revision_number=message.version, series_mrid=unit.series_key,
            document_type=DOCUMENT_TYPE_PRODUCTION if unit.unit_level == LEVEL_PRODUCTION_UNIT
            else DOCUMENT_TYPE_GENERATION,
            timestamp_published=message.publication_timestamp_primary, fetched_at_utc=message.fetched_at_utc,
            doc_status=doc_status, event_status=status, business_type=message.business_type,
            bidding_zone=unit.bidding_zone,
            bidding_zone_eic=unit.area_eic if unit.area_eic is not None else (
                None if unit.bidding_zone is None else ZONE_EICS.get(unit.bidding_zone)),
            psr_type=unit.psr_type, plant_type=unit.plant_type, unit_eic=unit.generation_unit_eic,
            unit_name=unit.name, production_unit_eic=unit.production_unit_eic,
            production_unit_name=unit.production_unit_name, location=unit.area_name or unit.country,
            nominal_mw=unit.installed_mw, outage_start_utc=unit.outage_start_utc, outage_end_utc=unit.outage_end_utc,
            availability=tuple(AvailabilityInterval(p.start_utc, p.end_utc, p.available_mw) for p in unit.periods),
            capacity_unavailable_mw=unit.peak_unavailable_mw, reason_codes=(), reason_text=message.reason_text,
            sender_eic=None, source=message.channel,
        ))
    return tuple(events)


def attach_first_publications(messages: Iterable[PrimaryUmmMessage]) -> list[PrimaryUmmMessage]:
    """Set ``first_publication_timestamp_primary`` on every version whose message's version 1 is in ``messages``."""
    items = list(messages)
    first: dict[str, pd.Timestamp] = {}
    for m in items:
        if m.version == 1:
            first[m.key] = min(first.get(m.key, m.publication_timestamp_primary), m.publication_timestamp_primary)
    return [m.with_first_publication(first.get(m.key)) for m in items]


def dedupe_messages(messages: Iterable[PrimaryUmmMessage]) -> list[PrimaryUmmMessage]:
    """One record per ``event_id`` - the earliest receipt wins (``fetched_at_utc``, then order of arrival)."""
    best: dict[str, PrimaryUmmMessage] = {}
    for m in messages:
        held = best.get(m.event_id)
        if held is None:
            best[m.event_id] = m
            continue
        earlier = m.fetched_at_utc is not None and (held.fetched_at_utc is None
                                                    or m.fetched_at_utc < held.fetched_at_utc)
        keep, other = (m, held) if earlier else (held, m)
        best[m.event_id] = keep.with_first_publication(keep.first_publication_timestamp_primary
                                                       or other.first_publication_timestamp_primary)
    return sorted(best.values(), key=lambda m: (m.publication_timestamp_primary, m.event_id))


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
class PrimaryHttpSession(Protocol):
    """The part of ``requests.Session`` the clients use (injectable for tests)."""

    def get(self, url: str, **kwargs: Any) -> requests.Response: ...


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential backoff ``min(max_delay_s, base_delay_s · 2^(attempt-1))``."""

    max_attempts: int = 4
    base_delay_s: float = 2.0
    max_delay_s: float = 60.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.base_delay_s < 0 or self.max_delay_s < 0:
            raise ValueError(f"Ungültige RetryPolicy: {self}")

    def delay(self, attempt: int) -> float:
        return float(min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1)))


_RETRYABLE_STATUS: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
_RETRYABLE_EXCEPTIONS: Final[tuple[type[BaseException], ...]] = (
    requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError,
)


class _Transport:
    """GET with pacing, exponential backoff (``Retry-After`` honoured), fatal 401/403 and secret redaction."""

    def __init__(self, *, session: PrimaryHttpSession | None, retry: RetryPolicy | None, timeout_s: float,
                 spec: PrimaryRemitSpec, sleep: Callable[[float], None], clock: Callable[[], float],
                 wall_clock: Callable[[], pd.Timestamp], secrets: Sequence[str] = ()) -> None:
        self._session: PrimaryHttpSession = session if session is not None else cast(PrimaryHttpSession,
                                                                                      requests.Session())
        self._retry = retry if retry is not None else RetryPolicy()
        self._timeout_s = timeout_s
        self._spec = spec
        self._sleep = sleep
        self._clock = clock
        self._wall_clock = wall_clock
        self._secrets = tuple(s for s in secrets if s)
        self._last_request: float | None = None
        self.n_requests = 0

    def _redact(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    def _pace(self) -> None:
        if self._last_request is None:
            return
        wait = self._spec.min_request_interval_s - (self._clock() - self._last_request)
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
            return None

    def _get(self, url: str, *, params: Mapping[str, str | list[str]] | None, label: str,
             auth: tuple[str, str] | None = None) -> tuple[bytes, pd.Timestamp]:
        headers = {"User-Agent": self._spec.user_agent, "Accept": "application/json, application/xml;q=0.9, */*;q=0.5"}
        last_error = ""
        for attempt in range(1, self._retry.max_attempts + 1):
            self._pace()
            self._last_request = self._clock()
            self.n_requests += 1
            delay = self._retry.delay(attempt)
            kwargs: dict[str, Any] = {"params": dict(params or {}), "headers": headers, "timeout": self._timeout_s}
            if auth is not None:
                kwargs["auth"] = auth
            try:
                response = self._session.get(url, **kwargs)
            except _RETRYABLE_EXCEPTIONS as exc:
                last_error = self._redact(f"{type(exc).__name__}: {exc}")
            except requests.RequestException as exc:
                raise PrimaryRequestError(self._redact(f"{label}: {type(exc).__name__}: {exc}")) from None
            else:
                fetched = _as_utc(self._wall_clock())
                status = response.status_code
                if status == 200:
                    return response.content or b"", fetched
                if status in (401, 403):
                    raise PrimaryAuthError(self._redact(
                        f"{label}: HTTP {status} - Zugang verweigert (Zugangsdaten / User-Agent / Sperre)."))
                if status == 404:
                    raise PrimaryNotFoundError(f"{label}: HTTP 404.")
                if status not in _RETRYABLE_STATUS:
                    body = (response.content or b"")[:200].decode("utf-8", "replace")
                    raise PrimaryRequestError(self._redact(f"{label}: HTTP {status} - {body}"))
                last_error = f"HTTP {status}"
                retry_after = self._retry_after(response)
                if retry_after is not None:
                    delay = min(retry_after, self._retry.max_delay_s)
            if attempt < self._retry.max_attempts:
                logger.warning("⚠️  %s: %s (Versuch %d/%d) - neuer Versuch in %.1f s",
                               label, last_error, attempt, self._retry.max_attempts, delay)
                self._sleep(delay)
        raise PrimaryFetchError(f"{label}: nach {self._retry.max_attempts} Versuchen fehlgeschlagen - {last_error}")


class NordPoolSource(Protocol):
    """What the Nord Pool poller needs (``NordPoolUmmClient`` or a test double)."""

    def list_messages(self, *, publication_start: pd.Timestamp | None, publication_stop: pd.Timestamp | None,
                      skip: int, limit: int, message_types: Sequence[int], areas: Sequence[str] | None,
                      include_outdated: bool) -> tuple[bytes, pd.Timestamp]: ...

    def get_message(self, message_id: str, version: int) -> tuple[bytes, pd.Timestamp]: ...

    def get_rss(self) -> tuple[bytes, pd.Timestamp]: ...


class NordPoolUmmClient(_Transport):
    """Nord Pool REMIT UMM REST API and RSS feed (public, no key)."""

    def __init__(self, *, session: PrimaryHttpSession | None = None, retry: RetryPolicy | None = None,
                 timeout_s: float = 30.0, spec: PrimaryRemitSpec = SPEC, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], pd.Timestamp] = utc_now) -> None:
        super().__init__(session=session, retry=retry, timeout_s=timeout_s, spec=spec, sleep=sleep, clock=clock,
                         wall_clock=wall_clock)

    def list_messages(self, *, publication_start: pd.Timestamp | None = None,
                      publication_stop: pd.Timestamp | None = None, skip: int = 0, limit: int = SPEC.page_size,
                      message_types: Sequence[int] = SPEC.nordpool_polled_message_types,
                      areas: Sequence[str] | None = None,
                      include_outdated: bool = SPEC.nordpool_include_outdated) -> tuple[bytes, pd.Timestamp]:
        """One page of ``/messages`` (newest publication first).

        Multi-valued filters are sent as repeated parameters (``areas=A&areas=B``) - a comma-separated value is
        silently misread by the API (verified 2026-10-01: ``areas=FI,BE`` → 0 hits, ``messageTypes=1,2`` → no filter).
        """
        if skip < 0 or limit < 1:
            raise ValueError("skip ≥ 0 und limit ≥ 1.")
        params: dict[str, str | list[str]] = {"limit": str(limit), "skip": str(skip),
                                              "includeOutdated": "true" if include_outdated else "false"}
        if message_types:
            params["messageTypes"] = [str(t) for t in message_types]
        if areas:
            params["areas"] = list(areas)
        if publication_start is not None:
            params["publicationStartDate"] = _api_stamp(publication_start)
        if publication_stop is not None:
            params["publicationStopDate"] = _api_stamp(publication_stop, ceil=True)
        return self._get(self._spec.nordpool_api_url, params=params, label=f"Nord Pool /messages skip {skip}")

    def get_message(self, message_id: str, version: int) -> tuple[bytes, pd.Timestamp]:
        """One version of one message (``PrimaryNotFoundError`` if it does not exist)."""
        if not re.fullmatch(r"[0-9A-Za-z-]+", message_id) or version < 1:
            raise ValueError(f"Ungültige Meldung {message_id!r}/{version}.")
        return self._get(f"{self._spec.nordpool_api_url}/{message_id}/{version}", params=None,
                         label=f"Nord Pool {message_id}/{version}")

    def get_rss(self) -> tuple[bytes, pd.Timestamp]:
        """The RSS feed (latest 200 UMMs of every type)."""
        return self._get(self._spec.nordpool_rss_url, params=None, label="Nord Pool RSS")


class EexSource(Protocol):
    """What the EEX poller needs (``EexDataSourceClient`` or a test double)."""

    fmt: str

    def get_events(self, *, country: str, update_start: pd.Timestamp,
                   update_end: pd.Timestamp) -> tuple[bytes, pd.Timestamp]: ...


class EexDataSourceClient(_Transport):
    """EEX Group DataSource REST API (``getEvent``), Basic authentication from the environment only.

    Rate limit of the guide (§6.1): fewer than 360 event calls per symbol and country per hour → at least
    ``SPEC.eex_min_interval_per_key_s`` between two calls of the same (symbol, country).
    """

    def __init__(self, user: str | None = None, password: str | None = None, *, fmt: str = "json",
                 session: PrimaryHttpSession | None = None, retry: RetryPolicy | None = None, timeout_s: float = 60.0,
                 spec: PrimaryRemitSpec = SPEC, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], pd.Timestamp] = utc_now) -> None:
        user = user if user is not None else os.getenv(EEX_USER_ENV)
        password = password if password is not None else os.getenv(EEX_PASSWORD_ENV)
        if not user or not password:
            raise PrimaryAuthError(f"{EEX_USER_ENV} / {EEX_PASSWORD_ENV} fehlen (nur über die Umgebung; "
                                   "DataSource-Abo nötig).")
        if fmt not in EEX_FORMATS:
            raise ValueError(f"Format {fmt!r} nicht in {EEX_FORMATS}.")
        super().__init__(session=session, retry=retry, timeout_s=timeout_s, spec=spec, sleep=sleep, clock=clock,
                         wall_clock=wall_clock, secrets=(password,))
        self._auth = (user, password)
        self.fmt = fmt
        self._last_by_key: dict[tuple[str, str], float] = {}

    def __repr__(self) -> str:
        return f"EexDataSourceClient(user={self._auth[0]!r}, password='***', fmt={self.fmt!r})"

    def get_events(self, *, country: str, update_start: pd.Timestamp,
                   update_end: pd.Timestamp) -> tuple[bytes, pd.Timestamp]:
        """``getEvent`` for ``NonUsabilityGenerationPower`` with ``ModificationTimeStamp`` in the update window."""
        key = (self._spec.eex_symbol, country.upper())
        last = self._last_by_key.get(key)
        if last is not None:
            wait = self._spec.eex_min_interval_per_key_s - (self._clock() - last)
            if wait > 0:
                self._sleep(wait)
        self._last_by_key[key] = self._clock()
        params = {"Symbol": self._spec.eex_symbol, "Update_Start": _eex_stamp(update_start),
                  "Update_End": _eex_stamp(update_end, ceil=True), "Country": country.upper()}
        return self._get(f"{self._spec.eex_datasource_url}/getEvent/{self.fmt}", params=params,
                         label=f"EEX getEvent {country.upper()}", auth=self._auth)


# ---------------------------------------------------------------------------------------------------------------------
# Pollers
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PrimaryPollResult:
    """Outcome of one poll."""

    source: str
    polled_at_utc: pd.Timestamp
    messages: tuple[PrimaryUmmMessage, ...]
    n_duplicates: int
    rejected: tuple[tuple[str, str], ...]
    failures: dict[str, str]
    n_skipped: int = 0

    @property
    def ok(self) -> bool:
        return not self.failures


class _SeenBook:
    """De-duplication by ``event_id`` and known first publications per message, both with retention."""

    def __init__(self, spec: PrimaryRemitSpec) -> None:
        self._spec = spec
        self.seen: dict[str, pd.Timestamp] = {}
        self.first: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}  # key → (first publication, noted at)

    def note_first(self, message: PrimaryUmmMessage, at: pd.Timestamp) -> None:
        if message.version == 1:
            held = self.first.get(message.key)
            stamp = message.publication_timestamp_primary if held is None else min(held[0],
                                                                                   message.publication_timestamp_primary)
            self.first[message.key] = (stamp, at)

    def first_of(self, key: str) -> pd.Timestamp | None:
        held = self.first.get(key)
        return None if held is None else held[0]

    def prune(self, now: pd.Timestamp) -> None:
        cutoff = now - pd.Timedelta(seconds=self._spec.dedupe_retention_s)
        self.seen = {k: v for k, v in self.seen.items() if v >= cutoff}
        first_cutoff = now - pd.Timedelta(seconds=self._spec.first_publication_retention_s)
        self.first = {k: v for k, v in self.first.items() if v[1] >= first_cutoff}


class NordPoolPoller:
    """Incremental Nord Pool poller on the publication axis.

    Every poll lists ``[watermark − overlap, now]`` with ``includeOutdated=true`` (a version superseded between two
    polls is still captured with its own stamp), pages until a short page, de-duplicates by ``event_id`` and - for a
    message first seen at version > 1 - fetches version 1 (budget ``max_version_fetches``) so that its Erstmeldung is
    known. The watermark advances only after a complete, successful listing.
    """

    def __init__(self, source: NordPoolSource, *, spec: PrimaryRemitSpec = SPEC, areas: Sequence[str] | None = None,
                 resolve_first_versions: bool = True, now: Callable[[], pd.Timestamp] = utc_now) -> None:
        self._source = source
        self._spec = spec
        self._areas = tuple(areas) if areas else None
        self._resolve = resolve_first_versions
        self._now = now
        self._book = _SeenBook(spec)
        self.watermark: pd.Timestamp | None = None

    def _finish(self, polled_at: pd.Timestamp, batch: Sequence[PrimaryUmmMessage],
                rejected: list[tuple[str, str]], failures: dict[str, str], n_skipped: int) -> PrimaryPollResult:
        new: list[PrimaryUmmMessage] = []
        duplicates = 0
        for message in sorted(batch, key=lambda m: (m.publication_timestamp_primary, m.event_id)):
            if message.event_id in self._book.seen:
                duplicates += 1
                continue
            self._book.seen[message.event_id] = polled_at
            self._book.note_first(message, polled_at)
            new.append(message)
        budget = self._spec.max_version_fetches if self._resolve else 0
        for message in list(new):
            if message.version == 1 or self._book.first_of(message.key) is not None or budget <= 0:
                continue
            budget -= 1
            try:
                payload, fetched = self._source.get_message(message.message_id, 1)
                outcome = parse_nordpool_single(payload, fetched_at_utc=fetched, spec=self._spec)
            except PrimaryAuthError:
                raise
            except PrimaryFetchError as exc:  # incl. 404 and payload errors - the first version stays unknown
                logger.warning("⚠️  Version 1 von %s nicht abrufbar: %s", message.key, exc)
                continue
            rejected.extend(outcome.rejected)
            for first in outcome.messages:
                self._book.note_first(first, polled_at)
                if first.event_id not in self._book.seen:
                    self._book.seen[first.event_id] = polled_at
                    new.append(first)
        out = [m.with_first_publication(self._book.first_of(m.key)) for m in new]
        out.sort(key=lambda m: (m.publication_timestamp_primary, m.event_id))
        self._book.prune(polled_at)
        logger.info("ℹ️  Nord-Pool-Poll %s: %d neu, %d Duplikate, %d verworfen, %d außerhalb, %d Fehler",
                    polled_at.isoformat(), len(out), duplicates, len(rejected), n_skipped, len(failures))
        return PrimaryPollResult(SOURCE_NORDPOOL, polled_at, tuple(out), duplicates, tuple(rejected), failures,
                                 n_skipped)

    def poll_once(self) -> PrimaryPollResult:
        """List everything published since the watermark (minus overlap).

        Raises:
            PrimaryAuthError: the API blocks the client (fatal).
        """
        polled_at = _as_utc(self._now())
        start = (polled_at - pd.Timedelta(seconds=self._spec.initial_lookback_s) if self.watermark is None
                 else self.watermark - pd.Timedelta(seconds=self._spec.poll_overlap_s))
        batch: list[PrimaryUmmMessage] = []
        rejected: list[tuple[str, str]] = []
        failures: dict[str, str] = {}
        n_skipped = 0
        try:
            for page in range(self._spec.max_pages + 1):
                if page == self._spec.max_pages:
                    raise PrimaryPayloadError(f"Fenster ab {start} > {self._spec.max_pages} Seiten - Überlauf.")
                payload, fetched = self._source.list_messages(
                    publication_start=start, publication_stop=None, skip=page * self._spec.page_size,
                    limit=self._spec.page_size, message_types=self._spec.nordpool_polled_message_types,
                    areas=self._areas, include_outdated=self._spec.nordpool_include_outdated)
                outcome = parse_nordpool_listing(payload, fetched_at_utc=fetched, spec=self._spec)
                batch.extend(outcome.messages)
                rejected.extend(outcome.rejected)
                n_skipped += len(outcome.skipped)
                if outcome.n_records < self._spec.page_size:
                    break
        except PrimaryAuthError:
            raise
        except PrimaryFetchError as exc:
            failures["nordpool"] = str(exc)
            logger.error("❌ Nord-Pool-Abfrage fehlgeschlagen (Watermark bleibt %s): %s", self.watermark, exc)
            return PrimaryPollResult(SOURCE_NORDPOOL, polled_at, (), 0, tuple(rejected), failures, n_skipped)
        self.watermark = polled_at
        return self._finish(polled_at, batch, rejected, failures, n_skipped)

    def poll_rss_once(self) -> PrimaryPollResult:
        """Detect new production UMMs on the RSS feed and fetch each unseen version from the API.

        The RSS feed is an independent second channel (it keeps working if the listing endpoint fails); it carries no
        units, so every hit costs one API call (budget ``max_version_fetches`` per poll).
        """
        polled_at = _as_utc(self._now())
        failures: dict[str, str] = {}
        rejected: list[tuple[str, str]] = []
        batch: list[PrimaryUmmMessage] = []
        try:
            payload, _ = self._source.get_rss()
            items, bad = parse_nordpool_rss(payload)
        except PrimaryAuthError:
            raise
        except PrimaryFetchError as exc:
            failures["nordpool_rss"] = str(exc)
            logger.error("❌ Nord-Pool-RSS fehlgeschlagen: %s", exc)
            return PrimaryPollResult(SOURCE_NORDPOOL, polled_at, (), 0, (), failures)
        rejected.extend(bad)
        budget = self._spec.max_version_fetches
        n_skipped = 0
        for item in items:
            event_id = f"{SOURCE_NORDPOOL}:{item.message_id}@{item.version}"
            if not item.is_production:
                n_skipped += 1
                continue
            if event_id in self._book.seen or budget <= 0:
                continue
            budget -= 1
            try:
                payload, fetched = self._source.get_message(item.message_id, item.version)
                outcome = parse_nordpool_single(payload, fetched_at_utc=fetched, channel=CHANNEL_NORDPOOL_RSS,
                                                spec=self._spec)
            except PrimaryAuthError:
                raise
            except PrimaryFetchError as exc:
                failures[event_id] = str(exc)
                continue
            rejected.extend(outcome.rejected)
            batch.extend(outcome.messages)
        return self._finish(polled_at, batch, rejected, failures, n_skipped)


class EexPoller:
    """Incremental EEX DataSource poller: one ``Update`` watermark per country (ModificationTimeStamp axis)."""

    def __init__(self, source: EexSource, countries: Sequence[str] = ("DE", "AT", "FR", "BE", "NL", "ES", "IT", "FI"),
                 *, spec: PrimaryRemitSpec = SPEC, now: Callable[[], pd.Timestamp] = utc_now) -> None:
        if not countries:
            raise ValueError("EexPoller braucht mindestens ein Land.")
        self._source = source
        self._countries = tuple(c.strip().upper() for c in countries)
        self._spec = spec
        self._now = now
        self._book = _SeenBook(spec)
        self.watermarks: dict[str, pd.Timestamp] = {}

    def poll_once(self) -> PrimaryPollResult:
        """Query every country once; a failed country keeps its watermark.

        Raises:
            PrimaryAuthError: credentials rejected (fatal for the EEX source).
        """
        polled_at = _as_utc(self._now())
        failures: dict[str, str] = {}
        rejected: list[tuple[str, str]] = []
        new: list[PrimaryUmmMessage] = []
        duplicates = 0
        n_skipped = 0
        for country in self._countries:
            mark = self.watermarks.get(country)
            start = (polled_at - pd.Timedelta(seconds=self._spec.initial_lookback_s) if mark is None
                     else mark - pd.Timedelta(seconds=self._spec.poll_overlap_s))
            try:
                payload, fetched = self._source.get_events(country=country, update_start=start,
                                                           update_end=polled_at)
                outcome = parse_eex_payload(payload, self._source.fmt, fetched_at_utc=fetched, spec=self._spec)
            except PrimaryAuthError:
                raise
            except PrimaryFetchError as exc:
                failures[country] = str(exc)
                logger.error("❌ EEX-Abfrage %s fehlgeschlagen (Watermark bleibt): %s", country, exc)
                continue
            self.watermarks[country] = polled_at
            rejected.extend(outcome.rejected)
            n_skipped += len(outcome.skipped)
            for message in outcome.messages:
                if message.event_id in self._book.seen:
                    duplicates += 1
                    continue
                self._book.seen[message.event_id] = polled_at
                self._book.note_first(message, polled_at)
                new.append(message)
        out = sorted((m.with_first_publication(self._book.first_of(m.key)) for m in new),
                     key=lambda m: (m.publication_timestamp_primary, m.event_id))
        self._book.prune(polled_at)
        logger.info("ℹ️  EEX-Poll %s: %d neu, %d Duplikate, %d verworfen, %d Fehler", polled_at.isoformat(),
                    len(out), duplicates, len(rejected), len(failures))
        return PrimaryPollResult(SOURCE_EEX, polled_at, tuple(out), duplicates, tuple(rejected), failures, n_skipped)


# ---------------------------------------------------------------------------------------------------------------------
# Backfill (Nord Pool history - every version with its own publication stamp)
# ---------------------------------------------------------------------------------------------------------------------
def backfill_nordpool(source: NordPoolSource, start: pd.Timestamp, end: pd.Timestamp, *, spec: PrimaryRemitSpec = SPEC,
                      areas: Sequence[str] | None = None, window: pd.Timedelta = pd.Timedelta(days=7),
                      min_window: pd.Timedelta = pd.Timedelta(hours=1),
                      raw_dir: Path | None = None) -> ParseOutcome:
    """All production UMM versions published in ``[start, end)``; an overflowing window is halved.

    ``fetched_at_utc`` of a backfill is the download time, not the arrival of the news (channel
    ``nordpool_api_backfill``); first publications are attached from version 1 where it is in the range.

    Raises:
        PrimaryAuthError: the API blocks the client.
        PrimaryFetchError: a window failed after retries (the backfill stops; re-run with ``start`` moved).
    """
    lo, hi = _as_utc(start), _as_utc(end)
    if not hi > lo:
        raise ValueError("backfill_nordpool: end muss nach start liegen.")
    messages: list[PrimaryUmmMessage] = []
    rejected: list[tuple[str, str]] = []
    skipped: list[tuple[str, str]] = []
    n_records = 0
    stack: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cursor = lo
    while cursor < hi:
        stack.append((cursor, min(hi, cursor + window)))
        cursor = min(hi, cursor + window)
    stack.reverse()
    while stack:
        a, b = stack.pop()
        pages: list[ParseOutcome] = []
        overflow = False
        for page in range(spec.max_pages + 1):
            if page == spec.max_pages:
                overflow = True
                break
            payload, fetched = source.list_messages(
                publication_start=a, publication_stop=b, skip=page * spec.page_size, limit=spec.page_size,
                message_types=spec.nordpool_polled_message_types, areas=areas,
                include_outdated=spec.nordpool_include_outdated)
            if raw_dir is not None:
                raw_dir.mkdir(parents=True, exist_ok=True)
                name = f"{a.strftime('%Y%m%dT%H%M%S')}_{b.strftime('%Y%m%dT%H%M%S')}_p{page:02d}.json"
                (raw_dir / name).write_bytes(payload)
            outcome = parse_nordpool_listing(payload, fetched_at_utc=fetched, channel=CHANNEL_NORDPOOL_BACKFILL,
                                             spec=spec)
            pages.append(outcome)
            if outcome.n_records < spec.page_size:
                break
        if overflow:
            if b - a <= min_window:
                raise PrimaryPayloadError(f"Backfill-Fenster {a} → {b} läuft über und ist nicht teilbar.")
            mid = a + (b - a) / 2
            stack.extend([(mid, b), (a, mid)])
            continue
        for outcome in pages:
            messages.extend(outcome.messages)
            rejected.extend(outcome.rejected)
            skipped.extend(outcome.skipped)
            n_records += outcome.n_records
        logger.info("ℹ️  Backfill %s → %s: %d Meldungsversionen", a.isoformat(), b.isoformat(),
                    sum(len(o.messages) for o in pages))
    final = attach_first_publications(dedupe_messages(m for m in messages
                                                      if lo <= m.publication_timestamp_primary < hi))
    return ParseOutcome(tuple(final), tuple(rejected), tuple(skipped), n_records, None)


# ---------------------------------------------------------------------------------------------------------------------
# Append-only JSONL message log
# ---------------------------------------------------------------------------------------------------------------------
def default_primary_log(source: str) -> Path:
    """``data/remit/primary/primary_umm_<source>.jsonl`` (gitignored - not reproducible: back it up)."""
    if source not in SOURCES:
        raise ValueError(f"Unbekannte Quelle {source!r}.")
    return PRIMARY_DIR / f"primary_umm_{source}.jsonl"


def append_messages_jsonl(path: Path, messages: Iterable[PrimaryUmmMessage]) -> int:
    """Append messages (one JSON object per line), flush and fsync.

    Raises:
        OSError: the log cannot be written (the caller keeps the messages buffered).
    """
    lines = [json.dumps(m.to_record(), ensure_ascii=False, sort_keys=True) for m in messages]
    if not lines:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return len(lines)


def write_messages_jsonl(path: Path, messages: Iterable[PrimaryUmmMessage]) -> int:
    """Write a complete message file (backfills; truncates an existing file), flush and fsync."""
    lines = [json.dumps(m.to_record(), ensure_ascii=False, sort_keys=True) for m in messages]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("".join(line + "\n" for line in lines))
        handle.flush()
        os.fsync(handle.fileno())
    return len(lines)


def read_messages_jsonl(path: Path) -> list[PrimaryUmmMessage]:
    """Read a message log; a truncated *last* line is skipped with a warning.

    Raises:
        PrimaryDataError: a corrupt line anywhere but at the end.
    """
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    out: list[PrimaryUmmMessage] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            if number == len(lines):
                logger.warning("⚠️  %s: letzte Zeile %d unvollständig - übersprungen (%s).", path.name, number, exc)
                break
            raise PrimaryDataError(f"{path.name}: Zeile {number} ist kein JSON ({exc}).") from None
        try:
            out.append(PrimaryUmmMessage.from_record(record))
        except PrimaryDataError as exc:
            raise PrimaryDataError(f"{path.name}: Zeile {number}: {exc}") from None
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Loop and CLI
# ---------------------------------------------------------------------------------------------------------------------
EXIT_OK: Final[int] = 0
EXIT_PARTIAL: Final[int] = 3
EXIT_AUTH: Final[int] = 4


@dataclass(slots=True)
class _Feed:
    name: str
    poll: Callable[[], PrimaryPollResult]
    log: Path
    pending: list[PrimaryUmmMessage] = field(default_factory=list)


def run_primary_loop(feeds: Sequence[tuple[str, Callable[[], PrimaryPollResult], Path]], *, interval_s: float = 60.0,
                     max_iterations: int | None = None, sleep: Callable[[float], None] = time.sleep) -> int:
    """Poll every feed forever (or ``max_iterations`` times) and append new messages to its log.

    A feed whose credentials are rejected is stopped; the others continue. Messages whose write fails stay buffered.

    Returns:
        ``EXIT_AUTH`` if every feed stopped on an auth error, ``EXIT_PARTIAL`` if the last round had failures or
        unwritten messages, else ``EXIT_OK``.
    """
    active = [_Feed(name, poll, log) for name, poll, log in feeds]
    if not active:
        raise ValueError("run_primary_loop: keine Quelle.")
    iteration = 0
    exit_code = EXIT_OK
    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        partial = False
        for feed in list(active):
            try:
                result = feed.poll()
            except PrimaryAuthError as exc:
                logger.error("❌ Quelle %s gestoppt: %s", feed.name, exc)
                active.remove(feed)
                continue
            feed.pending.extend(result.messages)
            try:
                append_messages_jsonl(feed.log, feed.pending)
                feed.pending = []
            except OSError as exc:
                logger.error("❌ Log %s nicht beschreibbar (%d gepuffert): %s", feed.log, len(feed.pending), exc)
            for m in result.messages:
                unit = m.units[0]
                logger.info("⚡ %s %s v%d %s %s %s %.0f MW ab %s (veröffentlicht %s)", feed.name, m.message_id,
                            m.version, m.unavailability_type, unit.bidding_zone, unit.name or unit.eic,
                            unit.peak_unavailable_mw, unit.outage_start_utc.isoformat(),
                            m.publication_timestamp_primary.isoformat())
            partial = partial or bool(result.failures or feed.pending)
        if not active:
            return EXIT_AUTH
        exit_code = EXIT_PARTIAL if partial else EXIT_OK
        if max_iterations is None or iteration < max_iterations:
            sleep(interval_s)
    return exit_code


def _parse_file(path: Path, fmt: str) -> int:
    payload = path.read_bytes()
    if fmt == "nordpool":
        obj = _json_payload(payload, path.name)
        outcome = (parse_nordpool_listing(payload, channel=CHANNEL_OFFLINE) if isinstance(obj, Mapping)
                   and "items" in obj else parse_nordpool_single(payload, channel=CHANNEL_OFFLINE))
    elif fmt == "rss":
        items, bad = parse_nordpool_rss(payload)
        for item in items:
            print(f"{item.publication_utc.isoformat()}  {item.message_id}@{item.version}  {item.title}")
        print(json.dumps({"items": len(items), "rejected": len(bad)}))
        return EXIT_OK
    else:
        outcome = parse_eex_payload(payload, fmt.removeprefix("eex-"))
    for m in outcome.messages:
        for u in m.units:
            print(f"{m.publication_timestamp_primary.isoformat()}  {m.event_id}  {m.unavailability_type}  "
                  f"{u.bidding_zone}  {u.eic}  {u.name}  {u.peak_unavailable_mw:.0f} MW  {u.outage_start_utc}")
    print(json.dumps({"messages": len(outcome.messages), "rejected": len(outcome.rejected),
                      "skipped": len(outcome.skipped)}))
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Direct primary REMIT UMM client (Nord Pool UMM, EEX DataSource).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="one poll")
    mode.add_argument("--loop", action="store_true", help="poll forever")
    mode.add_argument("--backfill", nargs=2, metavar=("START", "END"), help="Nord Pool history (UTC dates)")
    mode.add_argument("--parse", type=Path, metavar="FILE", help="parse a stored answer offline")
    mode.add_argument("--spec", action="store_true", help="print the specification hash")
    parser.add_argument("--source", choices=[*SOURCES, "all"], default=SOURCE_NORDPOOL)
    parser.add_argument("--channel", choices=["api", "rss"], default="api", help="Nord Pool detection channel")
    parser.add_argument("--format", default="nordpool", choices=["nordpool", "rss", "eex-json", "eex-xml", "eex-csv"])
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--areas", nargs="+", default=None, help="Nord Pool area EICs (default: all)")
    parser.add_argument("--countries", nargs="+", default=["DE", "AT", "FR", "BE", "NL", "ES", "IT", "FI"])
    parser.add_argument("--out", type=Path, default=None, help="backfill output (JSONL)")
    parser.add_argument("--no-raw", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.spec:
        print(f"{SPEC.version} {SPEC.sha256()}")
        return EXIT_OK
    if args.parse:
        return _parse_file(args.parse, args.format)
    if args.backfill:
        start, end = (pd.Timestamp(x, tz="UTC") for x in args.backfill)
        out = args.out or PRIMARY_DIR / "backfill" / f"nordpool_production_{start:%Y%m%d}_{end:%Y%m%d}.jsonl"
        try:
            outcome = backfill_nordpool(NordPoolUmmClient(), start, end, areas=args.areas,
                                        raw_dir=None if args.no_raw else PRIMARY_RAW_DIR / "backfill")
        except PrimaryAuthError as exc:
            logger.error("❌ %s", exc)
            return EXIT_AUTH
        n = write_messages_jsonl(out, outcome.messages)
        print(json.dumps({"out": str(out), "messages": n, "rejected": len(outcome.rejected),
                          "skipped": len(outcome.skipped), "records": outcome.n_records}))
        return EXIT_OK if not outcome.rejected else EXIT_PARTIAL

    feeds: list[tuple[str, Callable[[], PrimaryPollResult], Path]] = []
    if args.source in (SOURCE_NORDPOOL, "all"):
        poller = NordPoolPoller(NordPoolUmmClient(), areas=args.areas)
        feeds.append((SOURCE_NORDPOOL, poller.poll_rss_once if args.channel == "rss" else poller.poll_once,
                      default_primary_log(SOURCE_NORDPOOL)))
    if args.source in (SOURCE_EEX, "all"):
        try:
            eex = EexPoller(EexDataSourceClient(), args.countries)
        except PrimaryAuthError as exc:
            logger.error("❌ EEX deaktiviert: %s", exc)
            if args.source == SOURCE_EEX:
                return EXIT_AUTH
        else:
            feeds.append((SOURCE_EEX, eex.poll_once, default_primary_log(SOURCE_EEX)))
    return run_primary_loop(feeds, interval_s=args.interval, max_iterations=1 if args.once else None)


if __name__ == "__main__":
    sys.exit(main())
