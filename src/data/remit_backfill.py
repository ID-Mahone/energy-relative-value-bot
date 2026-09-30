"""REMIT UMM historical backfill (ENTSO-E A80, unplanned) + publication-time audit - data layer of the event study.

Chapter 2, module 3 (data side), branch ``feature/remit-umm-engine``. **Data layer only** - no price, no return. It
fills the gap between module 1 (a real-time poller whose JSONL log starts on its first live run) and the intraday event
study (``src/analysis/remit_event_study.py``), which needs messages of the Yahoo 1h window 2024-09-30 → 2026-09-25.

Why a separate backfill (and why it is *not* an event history)
--------------------------------------------------------------
Module 1 left two causal-timing questions open for the first live run (DOCUMENTATION.md §4m): (1) is ``createdDateTime``
of an outage document its real version time, and (2) does the API serve every revision or only the latest one? The
probe of 2026-09-30 (before any return contact) answered both for the *historical* API:

* only the **latest revision** of every outage is served (one document per ``mRID``/TimeSeries in every window probed);
* ``createdDateTime`` of documents whose latest version predates the TP migration carries **batch re-stamps**: e.g. all
  48 IT_NORD outages of 2025-06-01 … 06-10 were "created" on 2025-10-08, 58 of 59 DE_LU outages of 2024-10 on
  2025-10-07 (≈ 8 800 h after the outage start). From 2026 the stamps look like real-time publications (DE_LU
  2026-06: median lag 1.0 h after the outage start).

The backfill therefore stores every message *as served* and adds an audit (``publication_audit``) that the event-study
specification uses to admit only messages whose publication stamp is credible (lag rule + batch-day exclusion). It is a
vintage of the TP (``fetched_at_utc`` = download time, **not** the publication time; research uses
``basis="published"``). The live poller log stays the only complete event history.

Scope
-----
``STUDY_ZONES``: every bidding zone of a registered plant (``plant_ownership_registry``) since the Italian zone reform
of 2021 - DE_LU, AT, FR, BE, ES, PT, FI and the seven Italian zones. Business type A54 (unplanned) only; docStatus
A05 / A09 / A13 queried separately (module 1 rule). Event windows (outage period overlap, ≤ 1 year each) cover
2024-06-01 → 2027-01-01 so that long outages and pre-announced forced outages of the study window are included.

Storage (gitignored, not reproducible from the API - back it up): ``data/remit/backfill/``
    chunks/<ZONE>_<STATUS>_<start>_<end>.jsonl   one file per completed request (resumable)
    raw/<ZONE>/…                                 every raw answer (module 1 naming)
    umm_events_A80_A54_backfill.jsonl            merged, de-duplicated by event_id, sorted by publication time
    manifest.json                                vintage, chunk list, parse reports, SHA-256 of the merged log

Usage::

    python3 -m src.data.remit_backfill --fetch [--time-budget 170]     # resumable (ENTSOE_API_KEY)
    python3 -m src.data.remit_backfill --merge                          # chunks → merged log + manifest (offline)
    python3 -m src.data.remit_backfill --audit                          # publication-time audit (offline)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import pandas as pd

from src.data.entsoe_fetcher import EntsoeAuthError, EntsoeFetchError, EntsoeRequestError
from src.data.remit_umm_scraper import (
    BUSINESS_TYPE_UNPLANNED,
    DOC_STATUS_ACTIVE,
    DOC_STATUS_CANCELLED,
    DOC_STATUS_WITHDRAWN,
    DOCUMENT_TYPE_GENERATION,
    REMIT_DIR,
    EntsoeUnavailabilityClient,
    PayloadSource,
    UmmEvent,
    UmmPaginationError,
    UmmPayloadError,
    UnavailabilityQuery,
    append_events_jsonl,
    fetch_unavailability,
    read_events_jsonl,
)

logger = logging.getLogger(__name__)

STUDY_ZONES: Final[tuple[str, ...]] = (
    "DE_LU", "AT", "FR", "BE", "ES", "PT", "FI",
    "IT_NORD", "IT_CNOR", "IT_CSUD", "IT_SUD", "IT_CALA", "IT_SICI", "IT_SARD",
)
STUDY_STATUSES: Final[tuple[str, ...]] = (DOC_STATUS_ACTIVE, DOC_STATUS_CANCELLED, DOC_STATUS_WITHDRAWN)
EVENT_WINDOWS: Final[tuple[tuple[str, str], ...]] = (
    ("2024-06-01", "2025-06-01"), ("2025-06-01", "2026-06-01"), ("2026-06-01", "2027-01-01"),
)
BACKFILL_DIR: Final[Path] = REMIT_DIR / "backfill"
CHUNK_DIR_NAME: Final[str] = "chunks"
RAW_DIR_NAME: Final[str] = "raw"
MERGED_NAME: Final[str] = f"umm_events_{DOCUMENT_TYPE_GENERATION}_{BUSINESS_TYPE_UNPLANNED}_backfill.jsonl"
MANIFEST_NAME: Final[str] = "manifest.json"
MANIFEST_SCHEMA_VERSION: Final[int] = 1

EXIT_OK: Final[int] = 0
EXIT_INCOMPLETE: Final[int] = 3
EXIT_AUTH: Final[int] = 4


class BackfillError(RuntimeError):
    """Raised for an inconsistent backfill store (missing chunks, hash mismatch)."""


@dataclass(frozen=True, slots=True)
class Chunk:
    """One backfill request: zone × docStatus × event window."""

    zone: str
    doc_status: str
    start: str
    end: str

    @property
    def name(self) -> str:
        return f"{self.zone}_{self.doc_status}_{self.start}_{self.end}"

    def query(self) -> UnavailabilityQuery:
        return UnavailabilityQuery(zone=self.zone, period_start_utc=pd.Timestamp(self.start, tz="UTC"),
                                   period_end_utc=pd.Timestamp(self.end, tz="UTC"),
                                   document_type=DOCUMENT_TYPE_GENERATION, business_type=BUSINESS_TYPE_UNPLANNED,
                                   doc_status=self.doc_status)


def plan_chunks(zones: Sequence[str] = STUDY_ZONES, statuses: Sequence[str] = STUDY_STATUSES,
                windows: Sequence[tuple[str, str]] = EVENT_WINDOWS) -> list[Chunk]:
    """Every request of the backfill in a fixed order."""
    return [Chunk(z, s, a, b) for z in zones for s in statuses for a, b in windows]


def _chunk_path(directory: Path, chunk: Chunk) -> Path:
    return directory / CHUNK_DIR_NAME / f"{chunk.name}.jsonl"


def _report_path(directory: Path, chunk: Chunk) -> Path:
    return directory / CHUNK_DIR_NAME / f"{chunk.name}.report.json"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def fetch_chunk(source: PayloadSource, chunk: Chunk, directory: Path = BACKFILL_DIR, *,
                now: Callable[[], pd.Timestamp] | None = None) -> int:
    """Fetch one chunk (all pages, window split on overflow), store its events and report. Returns #events.

    The chunk file is written atomically after the whole request succeeded, so an interrupted run leaves no partial
    chunk behind (the chunk is simply re-fetched next time).
    """
    kwargs: dict[str, Any] = {"raw_dir": directory / RAW_DIR_NAME}
    if now is not None:
        kwargs["now"] = now
    result = fetch_unavailability(source, chunk.query(), **kwargs)
    lines = [json.dumps(e.to_record(), ensure_ascii=False, sort_keys=True) for e in result.events]
    _atomic_write_text(_chunk_path(directory, chunk), "\n".join(lines) + ("\n" if lines else ""))
    _atomic_write_text(_report_path(directory, chunk), json.dumps(
        {"chunk": chunk.name, "fetched_utc": datetime.now(timezone.utc).isoformat(), **result.report.as_dict()},
        indent=1, ensure_ascii=False))
    return len(result.events)


def run_fetch(source: PayloadSource, chunks: Sequence[Chunk], directory: Path = BACKFILL_DIR, *,
              time_budget_s: float | None = None, clock: Callable[[], float] = time.monotonic) -> tuple[int, int]:
    """Fetch every chunk not yet on disk (resumable). Returns ``(done, missing)`` after the run.

    Raises:
        EntsoeAuthError: the token is rejected (never retried).
    """
    started = clock()
    for chunk in chunks:
        if _chunk_path(directory, chunk).exists():
            continue
        if time_budget_s is not None and clock() - started > time_budget_s:
            logger.info("⏱️  Zeitbudget erschöpft - Rest beim nächsten Lauf.")
            break
        try:
            n = fetch_chunk(source, chunk, directory)
        except EntsoeAuthError:
            raise
        except (EntsoeFetchError, EntsoeRequestError, UmmPaginationError, UmmPayloadError) as exc:
            logger.error("❌ %s fehlgeschlagen: %s", chunk.name, exc)
            continue
        logger.info("✅ %s: %d Events", chunk.name, n)
    done = sum(1 for c in chunks if _chunk_path(directory, c).exists())
    return done, len(chunks) - done


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_chunks(chunks: Sequence[Chunk], directory: Path = BACKFILL_DIR) -> dict[str, Any]:
    """Merge all chunk files into one de-duplicated log (sorted by publication time) and write the manifest.

    Raises:
        BackfillError: a planned chunk is missing, or one event id carries two different records.
    """
    missing = [c.name for c in chunks if not _chunk_path(directory, c).exists()]
    if missing:
        raise BackfillError(f"{len(missing)} Chunks fehlen (z. B. {missing[:3]}) - erst --fetch vollständig laufen lassen.")
    by_id: dict[str, UmmEvent] = {}
    records: dict[str, str] = {}
    duplicates = 0
    chunk_meta: list[dict[str, Any]] = []
    for chunk in chunks:
        path = _chunk_path(directory, chunk)
        events = read_events_jsonl(path)
        report_path = _report_path(directory, chunk)
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        chunk_meta.append({"chunk": chunk.name, "n_events": len(events), "sha256": _sha256_file(path),
                           "n_rejected": report.get("n_rejected"), "fetched_utc": report.get("fetched_utc"),
                           "publication_time_suspect": report.get("publication_time_suspect")})
        for event in events:
            record = event.to_record()
            record.pop("fetched_at_utc", None)
            record.pop("source", None)
            canonical = json.dumps(record, sort_keys=True, ensure_ascii=False)
            if event.event_id in by_id:
                duplicates += 1
                if records[event.event_id] != canonical:
                    raise BackfillError(f"{event.event_id}: zwei verschiedene Records in den Chunks.")
                continue
            by_id[event.event_id] = event
            records[event.event_id] = canonical
    merged = sorted(by_id.values(), key=lambda e: (e.timestamp_published, e.event_id))
    out = directory / MERGED_NAME
    tmp = out.with_suffix(".jsonl.tmp")
    tmp.write_text("", encoding="utf-8")
    append_events_jsonl(tmp, merged)
    os.replace(tmp, out)
    status_counts = Counter(e.event_status.value for e in merged)
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "document_type": DOCUMENT_TYPE_GENERATION, "business_type": BUSINESS_TYPE_UNPLANNED,
        "zones": sorted({c.zone for c in chunks}), "statuses": sorted({c.doc_status for c in chunks}),
        "event_windows": sorted({(c.start, c.end) for c in chunks}),
        "n_events": len(merged), "n_duplicates_across_chunks": duplicates,
        "event_status_counts": dict(sorted(status_counts.items())),
        "merged_file": MERGED_NAME, "merged_sha256": _sha256_file(out),
        "chunks": chunk_meta,
        "note": "TP vintage; only the latest revision per outage is served; fetched_at_utc = download time, "
                "not publication time (use basis='published').",
    }
    _atomic_write_text(directory / MANIFEST_NAME, json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest


def load_backfill(directory: Path = BACKFILL_DIR, *, verify: bool = True) -> list[UmmEvent]:
    """Read the merged backfill log (checksum-verified against the manifest).

    Raises:
        BackfillError: manifest or merged file missing, or the checksum differs.
    """
    manifest_path, merged = directory / MANIFEST_NAME, directory / MERGED_NAME
    if not manifest_path.exists() or not merged.exists():
        raise BackfillError(f"Backfill fehlt unter {directory} - erst --fetch und --merge.")
    if verify:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if _sha256_file(merged) != manifest.get("merged_sha256"):
            raise BackfillError(f"{merged.name}: SHA-256 weicht vom Manifest ab (manipuliert oder unvollständig).")
    return read_events_jsonl(merged)


def backfill_sha256(directory: Path = BACKFILL_DIR) -> str:
    """SHA-256 of the merged backfill log (the event-study report pins it)."""
    return _sha256_file(directory / MERGED_NAME)


# ---------------------------------------------------------------------------------------------------------------------
# Publication-time audit (no returns)
# ---------------------------------------------------------------------------------------------------------------------
def publication_audit(events: Iterable[UmmEvent]) -> pd.DataFrame:
    """Per message: publication lag vs. the outage start and the size of its publication-day cohort.

    Columns: ``event_id``, ``bidding_zone``, ``revision_number``, ``event_status``, ``published_utc``,
    ``outage_start_utc``, ``lag_hours`` (published − outage start), ``published_day`` (UTC date),
    ``day_count`` (messages published that UTC day, all zones), ``day_share_stale`` (share of that day's messages with
    a lag > 30 days - a batch re-stamp signature).
    """
    rows = [{"event_id": e.event_id, "bidding_zone": e.bidding_zone, "revision_number": e.revision_number,
             "event_status": e.event_status.value, "published_utc": e.timestamp_published,
             "outage_start_utc": e.outage_start_utc} for e in events]
    frame = pd.DataFrame(rows, columns=["event_id", "bidding_zone", "revision_number", "event_status",
                                        "published_utc", "outage_start_utc"])
    if frame.empty:
        return frame.assign(lag_hours=pd.Series(dtype=float), published_day=pd.Series(dtype=object),
                            day_count=pd.Series(dtype=int), day_share_stale=pd.Series(dtype=float))
    frame["lag_hours"] = (frame["published_utc"] - frame["outage_start_utc"]) / pd.Timedelta(hours=1)
    frame["published_day"] = frame["published_utc"].dt.strftime("%Y-%m-%d")
    stale = (frame["lag_hours"] > 30 * 24).astype(float)
    frame["day_count"] = frame.groupby("published_day")["event_id"].transform("size").astype(int)
    frame["day_share_stale"] = stale.groupby(frame["published_day"]).transform("mean")
    return frame


def audit_summary(audit: pd.DataFrame) -> dict[str, Any]:
    """Monthly credibility profile of the publication stamps (printed by ``--audit``)."""
    if audit.empty:
        return {"n": 0}
    month = audit["published_utc"].dt.strftime("%Y-%m")
    lag = audit["lag_hours"]
    by_month = pd.DataFrame({
        "n": audit.groupby(month).size(),
        "lag_median_h": lag.groupby(month).median().round(1),
        "share_lag_0_4h": ((lag >= 0) & (lag <= 4)).groupby(month).mean().round(3),
        "share_lag_gt_30d": (lag > 720).groupby(month).mean().round(3),
    })
    days = audit.drop_duplicates("published_day").set_index("published_day")[["day_count", "day_share_stale"]]
    batch_days = days[(days["day_count"] >= 100) & (days["day_share_stale"] >= 0.5)].sort_index()
    return {"n": int(len(audit)), "by_month": by_month.reset_index(names="month").to_dict("records"),
            "batch_days": batch_days.reset_index().to_dict("records")}


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="REMIT A80/A54 backfill + publication audit (data layer only).")
    parser.add_argument("--fetch", action="store_true", help="resumable download (ENTSOE_API_KEY)")
    parser.add_argument("--merge", action="store_true", help="chunks → merged log + manifest (offline)")
    parser.add_argument("--audit", action="store_true", help="publication-time audit (offline)")
    parser.add_argument("--time-budget", type=float, default=None, help="stop starting new chunks after N seconds")
    parser.add_argument("--dir", type=Path, default=BACKFILL_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    chunks = plan_chunks()
    code = EXIT_OK
    if args.fetch:
        try:
            client = EntsoeUnavailabilityClient()
            done, missing = run_fetch(client, chunks, args.dir, time_budget_s=args.time_budget)
        except EntsoeAuthError as exc:
            logger.error("❌ %s", exc)
            return EXIT_AUTH
        print(f"Chunks fertig: {done}/{len(chunks)} (offen {missing})")
        code = EXIT_OK if missing == 0 else EXIT_INCOMPLETE
    if args.merge:
        try:
            manifest = merge_chunks(chunks, args.dir)
        except BackfillError as exc:
            logger.error("❌ %s", exc)
            return EXIT_INCOMPLETE
        print(json.dumps({k: manifest[k] for k in ("n_events", "n_duplicates_across_chunks", "event_status_counts",
                                                   "merged_sha256")}, indent=1))
    if args.audit:
        try:
            events = load_backfill(args.dir)
        except BackfillError as exc:
            logger.error("❌ %s", exc)
            return EXIT_INCOMPLETE
        summary = audit_summary(publication_audit(events))
        print(json.dumps(summary, indent=1, default=str, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
