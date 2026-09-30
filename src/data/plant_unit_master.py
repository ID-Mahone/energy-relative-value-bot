"""ENTSO-E master data of production and generation units (A95 / A71) → versioned reference extract.

Chapter 2 (event-driven alternative data), module 2, branch ``feature/remit-umm-engine``. **Reference data only** - it
lists which EIC codes exist, what they are called, their technology, installed capacity and bidding zone per year. It is
the ground truth against which ``src.data.plant_ownership_registry`` is checked (no ownership information comes from
here) and it never touches an equity series.

Source
------
ENTSO-E Transparency Platform (TP), two documents per bidding zone:

* ``A95`` / businessType ``B11`` - "Production and Generation Units" (configuration document, article 4.5 of the API
  guide): every production unit with its nested generation units (EIC, name, psrType, nominal power, location,
  control area, provider), queried with ``Implementation_DateAndOrTime`` = the stated date.
* ``A71`` / processType ``A33`` - "Installed generation capacity per production unit" (Reg. 543/2013 art. 14.1.b,
  units ≥ 100 MW): one yearly quantity per production unit and calendar year; its ``inBiddingZone_Domain`` is the zone
  the unit belonged to in that year (used for the zone history, e.g. Italian production poles before 2019/2021).

Both are queried per zone EIC of ``UNIT_MASTER_ZONES``: A71 for every calendar year 2015 … 2026 (2026 up to the query
date), A95 for the implementation dates ``A95_DATES``. The country aggregates ``DE`` (``10Y1001A1001A83F``) and ``IT``
(``10YIT-GRTN-----B``) were probed on 2026-09-29: DE answers "No matching data", IT adds no unit beyond its zones, so
neither is queried. Raw answers are cached gzip-compressed under ``data/remit/unit_master_raw/<ZONE>/`` (gitignored,
vintage); an empty answer leaves a ``.nodata`` marker, so a rebuild never needs the token.

Extract (``data/reference/entsoe_unit_master/``, versioned)
-------------------------------------------------------------
* ``production_units.csv`` - one row per production-unit EIC: names, psrTypes, zone keys, zone history per year,
  A71 capacity per year, nominal power, first/last A71 year, location, control area, provider, EIC check.
* ``generation_units.csv`` - one row per generation-unit EIC: parent production unit(s), names, psrTypes, nominal power.
* ``manifest.json`` - SHA-256 of every raw answer and of both CSVs, request parameters (no token), build date.

Capacity quirk (found 2026-09-29): some Italian units registered in 2022 report their capacity in kW under the MW unit
(e.g. 838 000 for an 838 MW combined cycle). Values above ``KW_SUSPECT_THRESHOLD_MW`` are divided by 1 000 and the row
is flagged ``capacity_unit_suspect`` - no other correction of any kind.

EIC check character: every code is validated with the ENTSO-E check-character algorithm (``eic_check_character``);
36 790 of the 36 791 codes of the official allocated-W-code list (ENTSO-E CIO, vintage 2026-09-29) pass it.

Usage::

    python3 -m src.data.plant_unit_master --fetch            # needs ENTSOE_API_KEY, fills the raw cache
    python3 -m src.data.plant_unit_master --build            # offline: raw cache → extract + manifest
    python3 -m src.data.plant_unit_master --verify           # offline: checksums of the extract
"""

from __future__ import annotations

import argparse
import csv
import gzip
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
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import pandas as pd
import requests

from src.config import DATA_DIR
from src.data.entsoe_fetcher import (
    API_URL,
    RETRYABLE_STATUS,
    EntsoeAuthError,
    EntsoeFetchError,
    EntsoeRequestError,
    HttpSession,
    RetryPolicy,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Zones, documents, paths
# ---------------------------------------------------------------------------------------------------------------------
# Zone key → EIC queried for the master data. Keys follow src.data.remit_umm_scraper.ZONE_EICS; the four Italian
# "production poles" (limited-production zones of the Italian market, dissolved 2019 and 2021) and the historical
# DE-AT-LU zone are queried as well, because A71 reports a unit under the zone it belonged to in that year.
UNIT_MASTER_ZONES: Final[dict[str, str]] = {
    "DE_LU": "10Y1001A1001A82H", "DE_AT_LU": "10Y1001A1001A63L", "AT": "10YAT-APG------L", "FR": "10YFR-RTE------C",
    "BE": "10YBE----------2", "ES": "10YES-REE------0", "PT": "10YPT-REN------W", "FI": "10YFI-1--------U",
    "IT_NORD": "10Y1001A1001A73I", "IT_CNOR": "10Y1001A1001A70O", "IT_CSUD": "10Y1001A1001A71M",
    "IT_SUD": "10Y1001A1001A788", "IT_CALA": "10Y1001C--00096J", "IT_SICI": "10Y1001A1001A75E",
    "IT_SARD": "10Y1001A1001A74G", "IT_BRNN": "10Y1001A1001A699", "IT_ROSN": "10Y1001A1001A77A",
    "IT_FOGN": "10Y1001A1001A72K", "IT_PRGP": "10Y1001A1001A76C",
}
ZONE_KEY_BY_EIC: Final[dict[str, str]] = {eic: key for key, eic in UNIT_MASTER_ZONES.items()}
ITALIAN_POLES: Final[frozenset[str]] = frozenset({"IT_BRNN", "IT_ROSN", "IT_FOGN", "IT_PRGP"})

A71_YEARS: Final[tuple[int, ...]] = tuple(range(2015, 2027))
A95_DATES: Final[tuple[str, ...]] = ("2015-01-01", "2018-01-01", "2021-01-01", "2024-01-01", "2026-09-01")
A71_LAST_PERIOD_END: Final[str] = "202609010000"  # the 2026 query ends at the vintage date

KW_SUSPECT_THRESHOLD_MW: Final[float] = 10_000.0  # no production unit in these zones exceeds ~4.3 GW
VINTAGE: Final[str] = "2026-09-29"

RAW_DIR: Final[Path] = DATA_DIR / "remit" / "unit_master_raw"
REFERENCE_DIR: Final[Path] = DATA_DIR / "reference" / "entsoe_unit_master"
PRODUCTION_UNITS_CSV: Final[str] = "production_units.csv"
GENERATION_UNITS_CSV: Final[str] = "generation_units.csv"
MANIFEST_JSON: Final[str] = "manifest.json"

_EIC_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9A-Z\-]{16}$")
_FORBIDDEN_XML: Final[re.Pattern[bytes]] = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_RETRYABLE_EXCEPTIONS: Final[tuple[type[BaseException], ...]] = (
    requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError,
)


class UnitMasterError(ValueError):
    """Raised for malformed master-data documents, a broken extract or a checksum mismatch."""


# ---------------------------------------------------------------------------------------------------------------------
# EIC check character (ENTSO-E EIC reference manual: weights 16 … 2 over the first 15 characters, modulus 37)
# ---------------------------------------------------------------------------------------------------------------------
def _eic_value(char: str) -> int:
    if char.isdigit():
        return int(char)
    if "A" <= char <= "Z":
        return ord(char) - 55
    if char == "-":
        return 36
    raise UnitMasterError(f"Unzulässiges EIC-Zeichen {char!r}.")


def eic_check_character(code: str) -> str:
    """Check character of an EIC computed from its first 15 characters.

    Raises:
        UnitMasterError: for codes that are not 16 characters of ``[0-9A-Z-]``.
    """
    if not _EIC_RE.match(code or ""):
        raise UnitMasterError(f"Kein 16-stelliger EIC: {code!r}.")
    total = sum(_eic_value(char) * (16 - i) for i, char in enumerate(code[:15]))
    value = 36 - ((total - 1) % 37)
    if value < 10:
        return str(value)
    return "-" if value == 36 else chr(value + 55)


def is_valid_eic(code: str | None) -> bool:
    """True if ``code`` is a syntactically valid EIC whose last character matches the check character."""
    if code is None or not _EIC_RE.match(code):
        return False
    return eic_check_character(code) == code[15]


# ---------------------------------------------------------------------------------------------------------------------
# Transport (pacing, backoff and token handling as in the other ENTSO-E modules)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MasterQuery:
    """One master-data request: ``kind`` A95 (configuration) or A71 (installed capacity per unit)."""

    kind: str
    zone: str
    period: str  # A95: implementation date YYYY-MM-DD; A71: calendar year YYYY

    def __post_init__(self) -> None:
        if self.kind not in ("A95", "A71"):
            raise ValueError(f"Unbekannter Dokumenttyp {self.kind!r}.")
        if self.zone not in UNIT_MASTER_ZONES:
            raise ValueError(f"Unbekannte Zone {self.zone!r}.")
        if self.kind == "A95" and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", self.period):
            raise ValueError(f"A95 braucht ein Datum, nicht {self.period!r}.")
        if self.kind == "A71" and not re.fullmatch(r"\d{4}", self.period):
            raise ValueError(f"A71 braucht ein Jahr, nicht {self.period!r}.")

    @property
    def eic(self) -> str:
        return UNIT_MASTER_ZONES[self.zone]

    def params(self) -> dict[str, str]:
        """Request parameters without the token (spelling as in the ENTSO-E API guide)."""
        if self.kind == "A95":
            return {"documentType": "A95", "businessType": "B11", "BiddingZone_Domain": self.eic,
                    "Implementation_DateAndOrTime": self.period}
        year = int(self.period)
        end = A71_LAST_PERIOD_END if year == A71_YEARS[-1] else f"{year + 1}01010000"
        return {"documentType": "A71", "processType": "A33", "in_Domain": self.eic,
                "periodStart": f"{year}01010000", "periodEnd": end}

    @property
    def cache_stem(self) -> str:
        return f"{self.kind}_{self.period}"


def planned_queries(zones: Iterable[str] | None = None) -> list[MasterQuery]:
    """All registered queries (A95 dates and A71 years) for ``zones`` (default: every zone)."""
    out: list[MasterQuery] = []
    for zone in (zones or UNIT_MASTER_ZONES):
        out.extend(MasterQuery("A95", zone, date) for date in A95_DATES)
        out.extend(MasterQuery("A71", zone, str(year)) for year in A71_YEARS)
    return out


def _acknowledgement_text(payload: bytes) -> str | None:
    if b"Acknowledgement_MarketDocument" not in payload[:600]:
        return None
    match = re.search(rb"<text>(.*?)</text>", payload, re.DOTALL)
    return match.group(1).decode("utf-8", "replace").strip() if match else "ohne Begründung"


class UnitMasterClient:
    """ENTSO-E client for A95/A71 master data (token only from ``ENTSOE_API_KEY``, redacted from every message)."""

    def __init__(self, api_key: str | None = None, *, session: HttpSession | None = None,
                 retry: RetryPolicy | None = None, timeout_s: float = 180.0, base_url: str = API_URL,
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

    def get(self, query: MasterQuery) -> bytes | None:
        """Raw XML of one query; ``None`` for "No matching data".

        Raises:
            EntsoeAuthError: HTTP 401/403.
            EntsoeRequestError: other non-retryable HTTP errors or request exceptions.
            EntsoeFetchError: retryable failures persisted over ``RetryPolicy.max_attempts``.
        """
        params = {"securityToken": self._token, **query.params()}
        label = f"{query.kind} {query.zone} {query.period}"
        last_error = ""
        for attempt in range(1, self._retry.max_attempts + 1):
            if self._last_request is not None:
                wait = self._retry.min_interval_s - (self._clock() - self._last_request)
                if wait > 0:
                    self._sleep(wait)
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
                reason = _acknowledgement_text(content)
                if reason is not None and "no matching data" in reason.lower():
                    return None
                if status == 200 and reason is None:
                    return content
                if status in (401, 403):
                    raise EntsoeAuthError(f"{label}: HTTP {status} - Token abgelehnt.")
                if status not in RETRYABLE_STATUS:
                    raise EntsoeRequestError(self._redact(f"{label}: HTTP {status} - {reason or 'keine Begründung'}"))
                last_error = f"HTTP {status}"
            if attempt < self._retry.max_attempts:
                logger.warning("⚠️  %s: %s (Versuch %d/%d) - neuer Versuch in %.1f s",
                               label, last_error, attempt, self._retry.max_attempts, delay)
                self._sleep(delay)
        raise EntsoeFetchError(f"{label}: nach {self._retry.max_attempts} Versuchen fehlgeschlagen - {last_error}")


def raw_path(raw_dir: Path, query: MasterQuery) -> Path:
    return raw_dir / query.zone / f"{query.cache_stem}.xml.gz"


def nodata_path(raw_dir: Path, query: MasterQuery) -> Path:
    return raw_dir / query.zone / f"{query.cache_stem}.nodata"


def fetch_raw(client: UnitMasterClient, queries: Iterable[MasterQuery], raw_dir: Path = RAW_DIR, *,
              refresh: bool = False, time_budget_s: float | None = None,
              clock: Callable[[], float] = time.monotonic) -> dict[str, int]:
    """Fill the raw cache; already cached answers are skipped unless ``refresh``. Returns counters."""
    started = clock()
    counts = {"fetched": 0, "nodata": 0, "cached": 0, "skipped_budget": 0}
    for query in queries:
        target, marker = raw_path(raw_dir, query), nodata_path(raw_dir, query)
        if not refresh and (target.exists() or marker.exists()):
            counts["cached"] += 1
            continue
        if time_budget_s is not None and clock() - started > time_budget_s:
            counts["skipped_budget"] += 1
            continue
        payload = client.get(query)
        target.parent.mkdir(parents=True, exist_ok=True)
        if payload is None:
            marker.write_text(json.dumps({"params": query.params(), "answer": "No matching data"}) + "\n")
            counts["nodata"] += 1
            continue
        tmp = target.with_suffix(".tmp")
        with gzip.open(tmp, "wb") as handle:
            handle.write(payload)
        os.replace(tmp, target)
        counts["fetched"] += 1
    return counts


# ---------------------------------------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------------------------------------
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _local(child.tag) == name:
            return child
    return None


def _children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in elem if _local(child.tag) == name]


def _text(elem: ET.Element | None, name: str) -> str | None:
    if elem is None:
        return None
    child = _child(elem, name)
    if child is None or child.text is None:
        return None
    return child.text.strip() or None


def _float(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _normalise_mw(value: float | None) -> tuple[float | None, bool]:
    """(capacity in MW, kW-suspect flag): values above the threshold are kW reported as MW."""
    if value is None:
        return None, False
    if value > KW_SUSPECT_THRESHOLD_MW:
        return value / 1000.0, True
    return value, False


@dataclass(slots=True)
class _Production:
    eic: str
    names: dict[str, str] = field(default_factory=dict)          # period → name (latest period wins)
    psr: set[str] = field(default_factory=set)
    zones: set[str] = field(default_factory=set)
    zone_years: dict[str, set[int]] = field(default_factory=dict)
    a71_capacity: dict[int, float] = field(default_factory=dict)
    nominal: list[float] = field(default_factory=list)
    a95_dates: set[str] = field(default_factory=set)
    locations: set[str] = field(default_factory=set)
    control_areas: set[str] = field(default_factory=set)
    providers: set[str] = field(default_factory=set)
    generation_units: set[str] = field(default_factory=set)
    unit_suspect: bool = False


@dataclass(slots=True)
class _Generation:
    eic: str
    names: set[str] = field(default_factory=set)
    psr: set[str] = field(default_factory=set)
    nominal: list[float] = field(default_factory=list)
    parents: set[str] = field(default_factory=set)
    unit_suspect: bool = False


@dataclass(slots=True)
class ParsedMaster:
    """Accumulated master data of any number of documents."""

    production: dict[str, _Production] = field(default_factory=dict)
    generation: dict[str, _Generation] = field(default_factory=dict)
    documents: int = 0
    rejected_series: int = 0


def _safe_root(payload: bytes, what: str) -> ET.Element:
    if _FORBIDDEN_XML.search(payload[:4096]):
        raise UnitMasterError(f"{what}: DOCTYPE/ENTITY-Deklaration abgelehnt.")
    try:
        return ET.fromstring(payload)
    except ET.ParseError as exc:
        raise UnitMasterError(f"{what}: kein XML ({exc}).") from None


def parse_master_document(payload: bytes, query: MasterQuery, into: ParsedMaster | None = None) -> ParsedMaster:
    """Parse one A95 or A71 answer into ``into`` (a new accumulator by default).

    Raises:
        UnitMasterError: for a document of the wrong type or broken XML. A single TimeSeries without a production-unit
            EIC is skipped and counted (``rejected_series``), never the whole document.
    """
    acc = into if into is not None else ParsedMaster()
    root = _safe_root(payload, f"{query.kind} {query.zone} {query.period}")
    expected_root = "Configuration_MarketDocument" if query.kind == "A95" else "GL_MarketDocument"
    if _local(root.tag) != expected_root or _text(root, "type") != query.kind:
        raise UnitMasterError(f"{query.kind} {query.zone} {query.period}: unerwartetes Dokument {_local(root.tag)}.")
    acc.documents += 1
    for series in _children(root, "TimeSeries"):
        pu_eic = _text(series, "registeredResource.mRID")
        if pu_eic is None:
            acc.rejected_series += 1
            continue
        record = acc.production.setdefault(pu_eic, _Production(pu_eic))
        name = _text(series, "registeredResource.name")
        if name is not None:
            record.names[f"{query.period}|{query.kind}"] = name
        zone_eic = _text(series, "biddingZone_Domain.mRID") or _text(series, "inBiddingZone_Domain.mRID")
        zone = ZONE_KEY_BY_EIC.get(zone_eic or "", zone_eic or query.zone)
        record.zones.add(zone)
        psr = _child(series, "MktPSRType")
        psr_type = _text(psr, "psrType")
        if psr_type is not None:
            record.psr.add(psr_type)
        if psr is not None:
            for child in psr:
                if _local(child.tag).endswith("nominalP"):
                    value, suspect = _normalise_mw(_float(child.text))
                    if value is not None:
                        record.nominal.append(value)
                        record.unit_suspect |= suspect
        if query.kind == "A71":
            year = int(query.period)
            record.zone_years.setdefault(zone, set()).add(year)
            quantities = [_float(_text(point, "quantity")) for period in _children(series, "Period")
                          for point in _children(period, "Point")]
            values = [q for q in quantities if q is not None]
            if values:
                value, suspect = _normalise_mw(max(values))
                record.unit_suspect |= suspect
                if value is not None:
                    record.a71_capacity[year] = max(record.a71_capacity.get(year, 0.0), value)
        else:
            record.a95_dates.add(query.period)
            for text, target in ((_text(series, "registeredResource.location.name"), record.locations),
                                 (_text(_child(series, "ControlArea_Domain"), "mRID"), record.control_areas),
                                 (_text(_child(series, "Provider_MarketParticipant"), "mRID"), record.providers)):
                if text is not None:
                    target.add(text)
        if psr is None:
            continue
        for unit in psr:
            if _local(unit.tag) not in ("GeneratingUnit_PowerSystemResources", "PowerSystemResources"):
                continue
            gu_eic = _text(unit, "mRID")
            if gu_eic is None:
                continue
            record.generation_units.add(gu_eic)
            generation = acc.generation.setdefault(gu_eic, _Generation(gu_eic))
            generation.parents.add(pu_eic)
            gu_name = _text(unit, "name")
            if gu_name is not None:
                generation.names.add(gu_name)
            gu_psr = _text(unit, "generatingUnit_PSRType.psrType") or psr_type
            if gu_psr is not None:
                generation.psr.add(gu_psr)
            value, suspect = _normalise_mw(_float(_text(unit, "nominalP")))
            generation.unit_suspect |= suspect
            if value is not None:
                generation.nominal.append(value)
    return acc


def parse_raw_cache(raw_dir: Path = RAW_DIR, zones: Iterable[str] | None = None) -> tuple[ParsedMaster, list[dict[str, Any]]]:
    """Parse every cached answer of the registered queries; returns the accumulator and the raw-file register."""
    acc = ParsedMaster()
    register: list[dict[str, Any]] = []
    for query in planned_queries(zones):
        target, marker = raw_path(raw_dir, query), nodata_path(raw_dir, query)
        if target.exists():
            payload = gzip.decompress(target.read_bytes())
            parse_master_document(payload, query, acc)
            register.append({"file": f"{query.zone}/{target.name}", "sha256": hashlib.sha256(payload).hexdigest(),
                             "bytes": len(payload), "params": query.params()})
        elif marker.exists():
            register.append({"file": f"{query.zone}/{marker.name}", "sha256": None, "bytes": 0,
                             "params": query.params(), "answer": "No matching data"})
        else:
            raise UnitMasterError(f"Rohantwort fehlt: {query.zone}/{query.cache_stem} (erst --fetch ausführen).")
    return acc, register


# ---------------------------------------------------------------------------------------------------------------------
# Extract tables
# ---------------------------------------------------------------------------------------------------------------------
PRODUCTION_COLUMNS: Final[tuple[str, ...]] = (
    "pu_eic", "name", "names", "psr_types", "zones", "zone_years", "capacity_by_year_mw", "nominal_mw",
    "capacity_max_mw", "first_year", "last_year", "locations", "control_areas", "providers",
    "generation_units", "capacity_unit_suspect", "eic_check_ok",
)
GENERATION_COLUMNS: Final[tuple[str, ...]] = (
    "gu_eic", "pu_eics", "names", "psr_types", "nominal_mw", "capacity_unit_suspect", "eic_check_ok",
)


def _latest_name(names: Mapping[str, str]) -> str:
    return names[max(names)] if names else ""


def production_table(parsed: ParsedMaster) -> pd.DataFrame:
    """One row per production unit, sorted by EIC (deterministic)."""
    rows = []
    for eic in sorted(parsed.production):
        rec = parsed.production[eic]
        years = sorted(rec.a71_capacity)
        nominal = max(rec.nominal) if rec.nominal else math.nan
        capacity = max([*rec.a71_capacity.values(), *rec.nominal], default=math.nan)
        rows.append({
            "pu_eic": eic, "name": _latest_name(rec.names), "names": "|".join(sorted(set(rec.names.values()))),
            "psr_types": "|".join(sorted(rec.psr)), "zones": "|".join(sorted(rec.zones)),
            "zone_years": json.dumps({z: sorted(y) for z, y in sorted(rec.zone_years.items())}, separators=(",", ":")),
            "capacity_by_year_mw": json.dumps({str(y): round(rec.a71_capacity[y], 3) for y in years},
                                              separators=(",", ":")),
            "nominal_mw": round(nominal, 3) if math.isfinite(nominal) else math.nan,
            "capacity_max_mw": round(capacity, 3) if math.isfinite(capacity) else math.nan,
            "first_year": years[0] if years else pd.NA, "last_year": years[-1] if years else pd.NA,
            "locations": "|".join(sorted(rec.locations)),
            "control_areas": "|".join(sorted(rec.control_areas)), "providers": "|".join(sorted(rec.providers)),
            "generation_units": "|".join(sorted(rec.generation_units)),
            "capacity_unit_suspect": bool(rec.unit_suspect), "eic_check_ok": is_valid_eic(eic),
        })
    frame = pd.DataFrame(rows, columns=list(PRODUCTION_COLUMNS))
    frame["first_year"] = frame["first_year"].astype("Int64")
    frame["last_year"] = frame["last_year"].astype("Int64")
    return frame


def generation_table(parsed: ParsedMaster) -> pd.DataFrame:
    """One row per generation unit, sorted by EIC (deterministic)."""
    rows = []
    for eic in sorted(parsed.generation):
        rec = parsed.generation[eic]
        nominal = max(rec.nominal) if rec.nominal else math.nan
        rows.append({
            "gu_eic": eic, "pu_eics": "|".join(sorted(rec.parents)), "names": "|".join(sorted(rec.names)),
            "psr_types": "|".join(sorted(rec.psr)),
            "nominal_mw": round(nominal, 3) if math.isfinite(nominal) else math.nan,
            "capacity_unit_suspect": bool(rec.unit_suspect), "eic_check_ok": is_valid_eic(eic),
        })
    return pd.DataFrame(rows, columns=list(GENERATION_COLUMNS))


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    return buffer.getvalue().encode("utf-8")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def build_extract(raw_dir: Path = RAW_DIR, out_dir: Path = REFERENCE_DIR, *,
                  built_at: str | None = None) -> dict[str, Any]:
    """Raw cache → ``production_units.csv`` + ``generation_units.csv`` + ``manifest.json``. Returns the manifest."""
    parsed, register = parse_raw_cache(raw_dir)
    prod, gen = production_table(parsed), generation_table(parsed)
    prod_bytes, gen_bytes = _csv_bytes(prod), _csv_bytes(gen)
    _atomic_write(out_dir / PRODUCTION_UNITS_CSV, prod_bytes)
    _atomic_write(out_dir / GENERATION_UNITS_CSV, gen_bytes)
    manifest = {
        "source": "ENTSO-E Transparency Platform", "api": API_URL, "vintage": VINTAGE,
        "built_at_utc": built_at or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "documents": {"A95": "businessType B11 (production and generation units)",
                      "A71": "processType A33 (installed capacity per production unit)"},
        "zones": UNIT_MASTER_ZONES, "a95_dates": list(A95_DATES), "a71_years": list(A71_YEARS),
        "kw_suspect_threshold_mw": KW_SUSPECT_THRESHOLD_MW,
        "counts": {"documents": parsed.documents, "rejected_series": parsed.rejected_series,
                   "production_units": len(prod), "generation_units": len(gen),
                   "raw_answers": sum(1 for r in register if r["sha256"]),
                   "nodata_answers": sum(1 for r in register if not r["sha256"]),
                   "production_eic_check_failures": int((~prod["eic_check_ok"]).sum()),
                   "generation_eic_check_failures": int((~gen["eic_check_ok"]).sum()),
                   "capacity_unit_suspect": int(prod["capacity_unit_suspect"].sum())},
        "files": {PRODUCTION_UNITS_CSV: hashlib.sha256(prod_bytes).hexdigest(),
                  GENERATION_UNITS_CSV: hashlib.sha256(gen_bytes).hexdigest()},
        "raw": register,
    }
    _atomic_write(out_dir / MANIFEST_JSON, (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def verify_extract(out_dir: Path = REFERENCE_DIR) -> dict[str, Any]:
    """Offline checksum and schema check of the versioned extract.

    Raises:
        UnitMasterError: missing file, checksum mismatch or a schema drift.
    """
    manifest_path = out_dir / MANIFEST_JSON
    if not manifest_path.exists():
        raise UnitMasterError(f"{manifest_path} fehlt.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        data = (out_dir / name).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise UnitMasterError(f"{name}: SHA-256 {actual[:12]}… ≠ Manifest {expected[:12]}….")
    prod, gen = load_production_units(out_dir), load_generation_units(out_dir)
    if tuple(prod.columns) != PRODUCTION_COLUMNS or tuple(gen.columns) != GENERATION_COLUMNS:
        raise UnitMasterError("Schema des Extrakts weicht ab.")
    if prod["pu_eic"].duplicated().any() or gen["gu_eic"].duplicated().any():
        raise UnitMasterError("EIC doppelt im Extrakt.")
    return manifest


def load_production_units(out_dir: Path = REFERENCE_DIR) -> pd.DataFrame:
    """The versioned production-unit extract (strings kept as strings; years as nullable integers)."""
    frame = pd.read_csv(out_dir / PRODUCTION_UNITS_CSV, dtype=str, keep_default_na=False)
    for column in ("nominal_mw", "capacity_max_mw"):
        frame[column] = pd.to_numeric(frame[column].replace("", math.nan))
    for column in ("first_year", "last_year"):
        frame[column] = pd.to_numeric(frame[column].replace("", pd.NA)).astype("Int64")
    for column in ("capacity_unit_suspect", "eic_check_ok"):
        frame[column] = frame[column] == "True"
    return frame


def load_generation_units(out_dir: Path = REFERENCE_DIR) -> pd.DataFrame:
    """The versioned generation-unit extract."""
    frame = pd.read_csv(out_dir / GENERATION_UNITS_CSV, dtype=str, keep_default_na=False)
    frame["nominal_mw"] = pd.to_numeric(frame["nominal_mw"].replace("", math.nan))
    for column in ("capacity_unit_suspect", "eic_check_ok"):
        frame[column] = frame[column] == "True"
    return frame


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fetch", action="store_true", help="raw cache füllen (ENTSOE_API_KEY nötig)")
    mode.add_argument("--build", action="store_true", help="Extrakt + Manifest offline aus dem Rohcache")
    mode.add_argument("--verify", action="store_true", help="Prüfsummen und Schema des Extrakts")
    parser.add_argument("--zones", nargs="*", default=None, help="nur diese Zonen (--fetch)")
    parser.add_argument("--refresh", action="store_true", help="gecachte Antworten neu laden (--fetch)")
    parser.add_argument("--time-budget", type=float, default=None, help="Sekunden, danach Abbruch (--fetch)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.fetch:
            counts = fetch_raw(UnitMasterClient(), planned_queries(args.zones), refresh=args.refresh,
                               time_budget_s=args.time_budget)
            print(json.dumps(counts))
            return 0 if counts["skipped_budget"] == 0 else 2
        if args.build:
            manifest = build_extract()
            print(json.dumps(manifest["counts"]))
            return 0
        manifest = verify_extract()
        print(f"✅ Extrakt {manifest['vintage']}: {manifest['counts']['production_units']} Produktions-, "
              f"{manifest['counts']['generation_units']} Erzeugungseinheiten, Prüfsummen ok")
        return 0
    except EntsoeAuthError as exc:
        logger.error("❌ %s", exc)
        return 4
    except (EntsoeFetchError, UnitMasterError) as exc:
        logger.error("❌ %s", exc)
        return 3


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
