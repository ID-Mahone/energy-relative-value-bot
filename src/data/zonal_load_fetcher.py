"""ENTSO-E actual total load (A65 / A16) per bidding zone - causal load reference for the REMIT grid shock.

Chapter 2, data side of module 3, branch ``feature/remit-umm-engine``. **Data layer only** - no signal, no return. It
feeds ``event_metrics.TrailingLoadReference`` (mean hourly actual load over ``[τ − 365 d, τ)``, rows published before
τ), which the REMIT event study needs because the registered Ember prior (``REFERENCE_MEAN_LOAD_MW``) is served only
from 2026-09-29 on and never for historical events (look-ahead guard, DOCUMENTATION.md §4m).

Source: ENTSO-E TP 6.1.A "Actual Total Load" - ``documentType`` A65, ``processType`` A16 (realised),
``outBiddingZone_Domain`` = zone EIC, ≤ 1 year per request. Answer: ``GL_MarketDocument`` (unit ``MAW``, MTU PT15M /
PT30M / PT60M, curve A01 or A03) or a "no matching data" acknowledgement. Transport = ``EntsoeApiClient`` (pacing,
backoff, token from ``ENTSOE_API_KEY`` only, redacted).

Causal timing: Reg. 543/2013 Art. 6(1)(a) - actual load is published no later than one hour after the operational
period, so ``published_utc`` = hour end + 1 h (a regulatory bound, not a measurement; irrelevant for a 365-day trailing
mean that ends at τ, but it keeps the reference strictly causal).

Hourly grid: the mean over **complete** hours only (``imbalance_fetcher.aggregate_hourly``: finest complete
resolution, conflicting duplicate MTUs → missing); nothing is filled.

Storage (gitignored): ``data/fundamental/load/<ZONE>_actual_load.parquet`` + ``manifest.json`` (SHA-256 per file and
per raw answer); raw answers gzip under ``data/fundamental/load/raw/<ZONE>/`` (re-parseable without token).

Usage::

    python3 -m src.data.zonal_load_fetcher --fetch [--time-budget 170]   # resumable raw download
    python3 -m src.data.zonal_load_fetcher --build                       # raw → parquet + manifest (offline)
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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import requests

from src.config import DATA_DIR
from src.data.entsoe_fetcher import (
    _RETRYABLE_EXCEPTIONS,
    RETRYABLE_STATUS,
    EntsoeApiClient,
    EntsoeAuthError,
    EntsoeFetchError,
    EntsoeRequestError,
    _acknowledgement_reason,
    _child,
    _children,
    _is_no_data,
    _local,
    _resolution_minutes,
    _text,
    _utc_stamp,
)
from src.data.imbalance_fetcher import aggregate_hourly
from src.data.remit_umm_scraper import zone_eic

logger = logging.getLogger(__name__)

LOAD_ZONES: Final[tuple[str, ...]] = (
    "DE_LU", "AT", "FR", "BE", "ES", "PT", "FI",
    "IT_NORD", "IT_CNOR", "IT_CSUD", "IT_SUD", "IT_CALA", "IT_SICI", "IT_SARD",
)
LOAD_WINDOWS: Final[tuple[tuple[str, str], ...]] = (
    ("2023-09-01", "2024-09-01"), ("2024-09-01", "2025-09-01"), ("2025-09-01", "2026-09-01"),
    ("2026-09-01", "2026-09-28"),
)
DOCUMENT_TYPE: Final[str] = "A65"
PROCESS_TYPE: Final[str] = "A16"
UNIT_MW: Final[str] = "MAW"
PUBLICATION_LAG: Final[pd.Timedelta] = pd.Timedelta(hours=1)   # Art. 6(1)(a): ≤ 1 h after the operational period
LOAD_DIR: Final[Path] = DATA_DIR / "fundamental" / "load"
RAW_DIR_NAME: Final[str] = "raw"
MANIFEST_NAME: Final[str] = "manifest.json"
FRAME_COLUMNS: Final[tuple[str, ...]] = ("zone", "timestamp_utc", "load_mw", "published_utc", "n_mtu")


class LoadDataError(ValueError):
    """Structural violation in an A65 answer or the stored load files."""


@dataclass(frozen=True, slots=True)
class LoadBatch:
    """One A65 request: zone × UTC window (≤ 1 year)."""

    zone: str
    start: str
    end: str

    @property
    def eic(self) -> str:
        return zone_eic(self.zone)

    def params(self) -> dict[str, str]:
        start = pd.Timestamp(self.start, tz="UTC").strftime("%Y%m%d%H%M")
        end = pd.Timestamp(self.end, tz="UTC").strftime("%Y%m%d%H%M")
        return {"documentType": DOCUMENT_TYPE, "processType": PROCESS_TYPE, "outBiddingZone_Domain": self.eic,
                "periodStart": start, "periodEnd": end}

    @property
    def cache_name(self) -> str:
        return f"A65_{self.zone}_{self.start}_{self.end}.xml.gz"


def plan_batches(zones: Sequence[str] = LOAD_ZONES,
                 windows: Sequence[tuple[str, str]] = LOAD_WINDOWS) -> list[LoadBatch]:
    return [LoadBatch(z, a, b) for z in zones for a, b in windows]


class LoadApiClient(EntsoeApiClient):
    """A65 client on the transport of ``EntsoeApiClient``."""

    def get_load_xml(self, batch: LoadBatch) -> str:
        """Raw XML of one batch (GL_MarketDocument or a "no matching data" acknowledgement).

        Raises:
            EntsoeAuthError: HTTP 401/403.
            EntsoeRequestError: other non-retryable HTTP errors or request exceptions.
            EntsoeFetchError: retryable failures persisted over ``RetryPolicy.max_attempts``.
        """
        params = {"securityToken": self._token, **batch.params()}
        label = f"A65 {batch.zone} {params['periodStart']}→{params['periodEnd']}"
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


def parse_load_document(xml_text: str, *, expected_eic: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """MTU values of an A65 answer: columns ``timestamp_utc`` (MTU start), ``psr_type`` (= "load"), ``value``,
    ``resolution_min``; plus a report.

    Raises:
        EntsoeRequestError: not XML, or an acknowledgement other than "no matching data".
        LoadDataError: wrong document/process type, domain, unit, curve type or positions.
    """
    try:
        root = ET.fromstring(xml_text.encode("utf-8"))
    except ET.ParseError as exc:
        raise EntsoeRequestError(f"Antwort ist kein gültiges XML: {exc}") from None
    kind = _local(root.tag)
    empty = pd.DataFrame({"timestamp_utc": pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
                          "psr_type": pd.Series([], dtype=object), "value": np.array([], dtype=float),
                          "resolution_min": np.array([], dtype=np.int16)})
    if kind == "Acknowledgement_MarketDocument":
        reason = _acknowledgement_reason(xml_text)
        if _is_no_data(reason):
            return empty, {"no_data": True}
        raise EntsoeRequestError(f"ENTSO-E-Acknowledgement: {reason}")
    if kind != "GL_MarketDocument":
        raise LoadDataError(f"Unerwarteter Dokumenttyp {kind!r}.")
    if (_text(root, "type") or DOCUMENT_TYPE) != DOCUMENT_TYPE:
        raise LoadDataError(f"Dokumenttyp {_text(root, 'type')} statt {DOCUMENT_TYPE}.")
    if (_text(root, "process.processType") or PROCESS_TYPE) != PROCESS_TYPE:
        raise LoadDataError(f"Prozesstyp {_text(root, 'process.processType')} statt {PROCESS_TYPE}.")
    stamps: list[np.ndarray] = []
    values_out: list[np.ndarray] = []
    resolutions: list[np.ndarray] = []
    n_series = missing = 0
    for ts in _children(root, "TimeSeries"):
        n_series += 1
        domain = _text(ts, "outBiddingZone_Domain.mRID")
        if domain != expected_eic:
            raise LoadDataError(f"outBiddingZone_Domain {domain} ≠ angefragte EIC {expected_eic}.")
        unit = _text(ts, "quantity_Measure_Unit.name")
        if unit != UNIT_MW:
            raise LoadDataError(f"Einheit {unit} statt {UNIT_MW}.")
        curve = _text(ts, "curveType") or "A01"
        if curve not in ("A01", "A03"):
            raise LoadDataError(f"Kurventyp {curve} nicht unterstützt.")
        for period in _children(ts, "Period"):
            interval = _child(period, "timeInterval")
            if interval is None:
                raise LoadDataError("Period ohne timeInterval.")
            start = _utc_stamp(_text(interval, "start"), "Period-Start")
            end = _utc_stamp(_text(interval, "end"), "Period-Ende")
            res = _resolution_minutes(_text(period, "resolution"))
            span = (end - start) / pd.Timedelta(minutes=1)
            if span <= 0 or span % res:
                raise LoadDataError(f"Period {start} → {end} ist kein Vielfaches von {res} min.")
            n_slots = int(span // res)
            points: dict[int, float] = {}
            for point in _children(period, "Point"):
                pos_text, qty_text = _text(point, "position"), _text(point, "quantity")
                if pos_text is None or qty_text is None:
                    raise LoadDataError(f"Point ohne position/quantity in {start}.")
                pos = int(pos_text)
                if not 1 <= pos <= n_slots or pos in points:
                    raise LoadDataError(f"Position {pos} ungültig/doppelt in Period {start}.")
                points[pos] = float(qty_text)
            slot = np.full(n_slots, np.nan)
            if curve == "A03":
                last = np.nan
                for pos in range(1, n_slots + 1):
                    last = points.get(pos, last)
                    slot[pos - 1] = last
            else:
                for pos, value in points.items():
                    slot[pos - 1] = value
            missing += int(np.isnan(slot).sum())
            stamps.append(start.value + np.arange(n_slots, dtype=np.int64) * res * 60_000_000_000)
            values_out.append(slot)
            resolutions.append(np.full(n_slots, res, dtype=np.int16))
    if not stamps:
        return empty, {"no_data": False, "n_timeseries": n_series}
    frame = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(np.concatenate(stamps), unit="ns", utc=True).as_unit("ns"),
        "psr_type": "load", "value": np.concatenate(values_out), "resolution_min": np.concatenate(resolutions),
    })
    return frame, {"no_data": False, "n_timeseries": n_series, "n_mtu": len(frame), "missing_positions": missing}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def run_fetch(client: LoadApiClient, batches: Sequence[LoadBatch], directory: Path = LOAD_DIR, *,
              time_budget_s: float | None = None, clock: Callable[[], float] = time.monotonic) -> tuple[int, int]:
    """Download every batch not yet cached (resumable). Returns ``(cached, missing)``."""
    started = clock()
    for batch in batches:
        path = directory / RAW_DIR_NAME / batch.zone / batch.cache_name
        if path.exists():
            continue
        if time_budget_s is not None and clock() - started > time_budget_s:
            logger.info("⏱️  Zeitbudget erschöpft - Rest beim nächsten Lauf.")
            break
        try:
            xml_text = client.get_load_xml(batch)
        except EntsoeAuthError:
            raise
        except (EntsoeFetchError, EntsoeRequestError) as exc:
            logger.error("❌ A65 %s %s fehlgeschlagen: %s", batch.zone, batch.start, exc)
            continue
        _atomic_write_bytes(path, gzip.compress(xml_text.encode("utf-8"), mtime=0))
        logger.info("✅ A65 %s %s → %s", batch.zone, batch.start, batch.end)
    cached = sum(1 for b in batches if (directory / RAW_DIR_NAME / b.zone / b.cache_name).exists())
    return cached, len(batches) - cached


def build_zone(zone: str, batches: Sequence[LoadBatch], directory: Path = LOAD_DIR) -> tuple[pd.DataFrame, dict]:
    """Raw cache → hourly frame (``FRAME_COLUMNS``) of one zone.

    Raises:
        LoadDataError: a planned batch is not cached.
    """
    parts: list[pd.DataFrame] = []
    raw_meta: list[dict[str, Any]] = []
    for batch in (b for b in batches if b.zone == zone):
        path = directory / RAW_DIR_NAME / zone / batch.cache_name
        if not path.exists():
            raise LoadDataError(f"Rohantwort fehlt: {path.name} - erst --fetch.")
        data = path.read_bytes()
        points, report = parse_load_document(gzip.decompress(data).decode("utf-8"), expected_eic=batch.eic)
        lo, hi = pd.Timestamp(batch.start, tz="UTC"), pd.Timestamp(batch.end, tz="UTC")
        parts.append(points[(points["timestamp_utc"] >= lo) & (points["timestamp_utc"] < hi)])
        raw_meta.append({"file": path.name, "sha256": _sha256_bytes(data), **report})
    points = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    hourly, agg_report = aggregate_hourly(points)
    frame = pd.DataFrame({
        "zone": zone,
        "timestamp_utc": hourly["timestamp_utc"],
        "load_mw": hourly["value"].astype(float),
        "published_utc": hourly["timestamp_utc"] + pd.Timedelta(hours=1) + PUBLICATION_LAG,
        "n_mtu": hourly["n_mtu"].astype(np.int16),
    }, columns=list(FRAME_COLUMNS)).sort_values("timestamp_utc").reset_index(drop=True)
    return frame, {"raw": raw_meta, "aggregation": agg_report, "n_hours": int(len(frame)),
                   "first_hour": str(frame["timestamp_utc"].min()) if len(frame) else None,
                   "last_hour": str(frame["timestamp_utc"].max()) if len(frame) else None,
                   "mean_load_mw": float(frame["load_mw"].mean()) if len(frame) else None}


def run_build(batches: Sequence[LoadBatch], directory: Path = LOAD_DIR) -> dict[str, Any]:
    """Build every zone's parquet and the manifest."""
    manifest: dict[str, Any] = {"built_utc": datetime.now(timezone.utc).isoformat(), "document_type": DOCUMENT_TYPE,
                                "process_type": PROCESS_TYPE, "publication_lag": str(PUBLICATION_LAG), "zones": {}}
    for zone in dict.fromkeys(b.zone for b in batches):
        frame, report = build_zone(zone, batches, directory)
        path = directory / f"{zone}_actual_load.parquet"
        tmp = path.with_name(path.name + ".tmp")
        frame.to_parquet(tmp, engine="pyarrow", index=False)
        os.replace(tmp, path)
        manifest["zones"][zone] = {"file": path.name, "sha256": _sha256_file(path), **report}
        logger.info("✅ %s: %d Stunden, Ø %.0f MW", zone, report["n_hours"], report["mean_load_mw"] or float("nan"))
    _atomic_write_bytes(directory / MANIFEST_NAME, json.dumps(manifest, indent=1, default=str).encode("utf-8"))
    return manifest


def load_zonal_load(zones: Sequence[str] = LOAD_ZONES, directory: Path = LOAD_DIR, *,
                    verify: bool = True) -> pd.DataFrame:
    """Stored hourly load of ``zones`` (input of ``event_metrics.TrailingLoadReference``).

    Raises:
        LoadDataError: manifest or file missing, or a checksum mismatch.
    """
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.exists():
        raise LoadDataError(f"{manifest_path} fehlt - erst --fetch und --build.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = []
    for zone in zones:
        entry = manifest["zones"].get(zone)
        if entry is None:
            raise LoadDataError(f"Zone {zone} nicht im Manifest.")
        path = directory / entry["file"]
        if verify and _sha256_file(path) != entry["sha256"]:
            raise LoadDataError(f"{path.name}: SHA-256 weicht vom Manifest ab.")
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def load_sha256(directory: Path = LOAD_DIR) -> str:
    """SHA-256 of the load manifest (the event-study report pins it)."""
    return _sha256_file(directory / MANIFEST_NAME)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ENTSO-E A65 actual total load per zone (data layer only).")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--time-budget", type=float, default=None)
    parser.add_argument("--dir", type=Path, default=LOAD_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    batches = plan_batches()
    if args.fetch:
        try:
            cached, missing = run_fetch(LoadApiClient(), batches, args.dir, time_budget_s=args.time_budget)
        except EntsoeAuthError as exc:
            logger.error("❌ %s", exc)
            return 4
        print(f"A65 gecacht: {cached}/{len(batches)} (offen {missing})")
        if missing:
            return 3
    if args.build:
        try:
            run_build(batches, args.dir)
        except LoadDataError as exc:
            logger.error("❌ %s", exc)
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
