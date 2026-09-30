"""REMIT backfill (src/data/remit_backfill.py): chunk plan, resumable fetch, merge/de-duplication, checksum guard and
the publication-time audit. Offline - a fake payload source, no token, no network."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data import remit_backfill as rb
from src.data.remit_umm_scraper import AvailabilityInterval, EventStatus, UmmEvent, UnavailabilityQuery

NO_DATA = (b'<?xml version="1.0" encoding="UTF-8"?><Acknowledgement_MarketDocument '
           b'xmlns="urn:iec62325.351:tc57wg16:451-1:acknowledgementdocument:7:0"><mRID>x</mRID>'
           b'<Reason><code>999</code><text>No matching data found for Data item ...</text></Reason>'
           b'</Acknowledgement_MarketDocument>')


def event(published: str, *, start: str | None = None, mrid: str = "M1", revision: int = 1,
          mw: float = 400.0) -> UmmEvent:
    pub = pd.Timestamp(published, tz="UTC")
    begin = pd.Timestamp(start, tz="UTC") if start else pub - pd.Timedelta(minutes=30)
    end = begin + pd.Timedelta(hours=24)
    return UmmEvent(document_mrid=mrid, revision_number=revision, series_mrid="1", document_type="A80",
                    timestamp_published=pub, fetched_at_utc=pd.Timestamp("2026-09-30", tz="UTC"), doc_status="A05",
                    event_status=EventStatus.NEW if revision == 1 else EventStatus.UPDATE, business_type="A54",
                    bidding_zone="ES", bidding_zone_eic=None, psr_type="B04", plant_type="gas", unit_eic="U",
                    unit_name="U", production_unit_eic=None, production_unit_name=None, location=None,
                    nominal_mw=800.0, outage_start_utc=begin, outage_end_utc=end,
                    availability=(AvailabilityInterval(begin, end, 800.0 - mw),), capacity_unavailable_mw=mw)


class FakeSource:
    def __init__(self) -> None:
        self.calls: list[UnavailabilityQuery] = []

    def get_payload(self, query: UnavailabilityQuery, offset: int = 0) -> bytes:
        self.calls.append(query)
        return NO_DATA


def write_chunk(directory: Path, chunk: rb.Chunk, events: list[UmmEvent]) -> None:
    path = directory / rb.CHUNK_DIR_NAME / f"{chunk.name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e.to_record(), sort_keys=True) + "\n" for e in events), encoding="utf-8")


def test_the_plan_covers_every_zone_status_and_window_within_the_one_year_limit() -> None:
    chunks = rb.plan_chunks()
    assert len(chunks) == 14 * 3 * 3 and len({c.name for c in chunks}) == len(chunks)
    for chunk in chunks:
        q = chunk.query()
        assert q.business_type == "A54" and q.document_type == "A80" and q.doc_status in ("A05", "A09", "A13")
        assert q.period_end_utc - q.period_start_utc <= pd.Timedelta(days=366)
    assert rb.EVENT_WINDOWS[0][0] <= "2024-09-30" and rb.EVENT_WINDOWS[-1][1] >= "2026-10-01"


def test_fetch_is_resumable_and_never_refetches_a_stored_chunk(tmp_path: Path) -> None:
    chunks = rb.plan_chunks(zones=("ES", "PT"), statuses=("A05",))
    source = FakeSource()
    assert rb.run_fetch(source, chunks, tmp_path) == (len(chunks), 0)
    assert len(source.calls) == len(chunks)
    assert rb.run_fetch(source, chunks, tmp_path) == (len(chunks), 0)
    assert len(source.calls) == len(chunks)
    report = json.loads((tmp_path / "chunks" / f"{chunks[0].name}.report.json").read_text())
    assert report["n_no_data"] == 1 and report["n_events"] == 0


def test_time_budget_stops_before_starting_a_new_chunk(tmp_path: Path) -> None:
    chunks = rb.plan_chunks(zones=("ES",), statuses=("A05",))
    ticks = iter([0.0, 0.0, 100.0, 100.0, 100.0])
    done, missing = rb.run_fetch(FakeSource(), chunks, tmp_path, time_budget_s=50.0, clock=lambda: next(ticks))
    assert (done, missing) == (1, 2)


def test_merge_deduplicates_sorts_and_pins_the_checksum(tmp_path: Path) -> None:
    chunks = rb.plan_chunks(zones=("ES",), statuses=("A05",))
    a, b = event("2026-02-03 10:00", mrid="A"), event("2026-01-03 10:00", mrid="B")
    write_chunk(tmp_path, chunks[0], [a, b])
    write_chunk(tmp_path, chunks[1], [a])
    write_chunk(tmp_path, chunks[2], [])
    manifest = rb.merge_chunks(chunks, tmp_path)
    assert manifest["n_events"] == 2 and manifest["n_duplicates_across_chunks"] == 1
    loaded = rb.load_backfill(tmp_path)
    assert [e.document_mrid for e in loaded] == ["B", "A"]
    assert rb.backfill_sha256(tmp_path) == manifest["merged_sha256"]
    merged = tmp_path / rb.MERGED_NAME
    merged.write_text(merged.read_text().replace('"A"', '"Z"'), encoding="utf-8")
    with pytest.raises(rb.BackfillError):
        rb.load_backfill(tmp_path)


def test_merge_refuses_missing_chunks_and_conflicting_records(tmp_path: Path) -> None:
    chunks = rb.plan_chunks(zones=("ES",), statuses=("A05",))
    write_chunk(tmp_path, chunks[0], [event("2026-02-03 10:00", mrid="A")])
    with pytest.raises(rb.BackfillError, match="fehlen"):
        rb.merge_chunks(chunks, tmp_path)
    write_chunk(tmp_path, chunks[1], [event("2026-02-03 10:00", mrid="A", mw=100.0)])
    write_chunk(tmp_path, chunks[2], [])
    with pytest.raises(rb.BackfillError, match="verschiedene"):
        rb.merge_chunks(chunks, tmp_path)


def test_audit_flags_the_batch_restamp_signature() -> None:
    stale = [event("2025-10-07 21:00", start="2025-03-01 00:00", mrid=f"S{i}") for i in range(120)]
    fresh = [event("2026-02-03 10:00", mrid=f"F{i}") for i in range(120)]
    audit = rb.publication_audit([*stale, *fresh])
    assert audit.loc[audit["published_day"] == "2025-10-07", "day_share_stale"].eq(1.0).all()
    assert audit.loc[audit["published_day"] == "2026-02-03", "lag_hours"].eq(0.5).all()
    summary = rb.audit_summary(audit)
    assert [d["published_day"] for d in summary["batch_days"]] == ["2025-10-07"]
    assert rb.audit_summary(rb.publication_audit([])) == {"n": 0}
