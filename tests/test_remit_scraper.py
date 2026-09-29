"""REMIT UMM scraper (src/data/remit_umm_scraper.py): parsing, client, paging, poller, event log.

Offline only. Fixtures:

* ``fixtures/remit/entsoe_a80_reference_example.xml`` - the ENTSO-E reference document for data item 15.1.A&B&C&D,
  byte-for-byte (comments included) from gitlab.entsoe.eu/transparency/xml-examples, ``Outages/Unavailability of
  Production and Generation Units [15.1.A&B&C&D] - XSD3:0.xml`` (commit 3b0ccc0f), pinned by SHA-256.
* ``_a80(...)`` - documents shaped like live A80 answers: namespace ``outagedocument:3:0``, the field set read by
  entsoe-py 0.8.1 (psrType, nominalP, unit/location names), one document per ZIP member. Unit names and EICs are
  illustrative; no real outage is asserted.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pandas as pd
import pytest
import requests

from src.data import remit_umm_scraper as umm
from src.data.entsoe_fetcher import EntsoeAuthError, EntsoeFetchError, EntsoeRequestError, RetryPolicy
from src.data.power_zone_mapping import BIDDING_ZONES

FR = "10YFR-RTE------C"
AT = "10YAT-APG------L"
DE_LU = "10Y1001A1001A82H"
TOKEN = "secret-token-123"
NO_DATA = "No matching data found for Data item Unavailability of Generation Units [15.1.A&B] and interval."
FETCHED = pd.Timestamp("2026-10-05 08:30", tz="UTC")

OFFICIAL_A80_EXAMPLE_PATH = Path(__file__).parent / "fixtures" / "remit" / "entsoe_a80_reference_example.xml"
OFFICIAL_A80_EXAMPLE_SHA256 = "a5f9d4a5606fa7164127ea275def2f871280ed2145b615a0663e2547bddb300a"
OFFICIAL_A80_EXAMPLE = OFFICIAL_A80_EXAMPLE_PATH.read_bytes()


# ---------------------------------------------------------------------------------------------------------------------
# Live-shaped A80 documents
# ---------------------------------------------------------------------------------------------------------------------
def _z(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ")


Period = tuple[pd.Timestamp, pd.Timestamp, str, Sequence[tuple[int, float]]]


def _a80(*, mrid: str = "kX9pQ2RWvB7tYh3LmN0aZw", revision: int = 1, status: str | None = "A05",
         business: str = "A54", zone_eic: str = FR, psr: str | None = "B14", nominal: float | None = 1300.0,
         start: pd.Timestamp = pd.Timestamp("2026-10-05 06:42", tz="UTC"),
         end: pd.Timestamp = pd.Timestamp("2026-10-12 22:00", tz="UTC"),
         periods: Sequence[Period] | None = None, created: str = "2026-10-05T07:14:03Z", curve: str = "A03",
         unit: str = "MAW", name: str = "NUCLEAR UNIT FR-A 2", doc_type: str = "A80",
         reasons: Sequence[tuple[str, str]] = (("B18", "Failure"),),
         series_reason: tuple[str, str] | None = ("A95", "Turbine trip, investigation ongoing"),
         extra_series: str = "") -> str:
    if periods is None:
        periods = [(start, end, "PT1M", [(1, 0.0)])]
    status_xml = "" if status is None else f"<docStatus><value>{status}</value></docStatus>"
    psr_xml = "" if psr is None else f"<production_RegisteredResource.pSRType.psrType>{psr}</production_RegisteredResource.pSRType.psrType>"
    nominal_xml = ("" if nominal is None else
                   f'<production_RegisteredResource.pSRType.powerSystemResources.nominalP unit="MAW">{nominal:g}'
                   "</production_RegisteredResource.pSRType.powerSystemResources.nominalP>")
    period_xml = "".join(
        f"<Available_Period><timeInterval><start>{_z(a)}</start><end>{_z(b)}</end></timeInterval>"
        f"<resolution>{res}</resolution>"
        + "".join(f"<Point><position>{p}</position><quantity>{q:g}</quantity></Point>" for p, q in pts)
        + "</Available_Period>" for a, b, res, pts in periods)
    s_reason = ("" if series_reason is None else
                f"<Reason><code>{series_reason[0]}</code><text>{series_reason[1]}</text></Reason>")
    d_reason = "".join(f"<Reason><code>{c}</code><text>{t}</text></Reason>" for c, t in reasons)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Unavailability_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:outagedocument:3:0">'
        f"<mRID>{mrid}</mRID><revisionNumber>{revision}</revisionNumber><type>{doc_type}</type>"
        "<process.processType>A26</process.processType>"
        f"<createdDateTime>{created}</createdDateTime>"
        '<sender_MarketParticipant.mRID codingScheme="A01">10XFR-RTE------Q</sender_MarketParticipant.mRID>'
        "<sender_MarketParticipant.marketRole.type>A04</sender_MarketParticipant.marketRole.type>"
        '<receiver_MarketParticipant.mRID codingScheme="A01">10X1001A1001A450</receiver_MarketParticipant.mRID>'
        "<receiver_MarketParticipant.marketRole.type>A32</receiver_MarketParticipant.marketRole.type>"
        f"<unavailability_Time_Period.timeInterval><start>{_z(start)}</start><end>{_z(end)}</end>"
        f"</unavailability_Time_Period.timeInterval>{status_xml}"
        f"<TimeSeries><mRID>1</mRID><businessType>{business}</businessType>"
        f'<biddingZone_Domain.mRID codingScheme="A01">{zone_eic}</biddingZone_Domain.mRID>'
        f"<start_DateAndOrTime.date>{start:%Y-%m-%d}</start_DateAndOrTime.date>"
        f"<start_DateAndOrTime.time>{start:%H:%M:%S}Z</start_DateAndOrTime.time>"
        f"<end_DateAndOrTime.date>{end:%Y-%m-%d}</end_DateAndOrTime.date>"
        f"<end_DateAndOrTime.time>{end:%H:%M:%S}Z</end_DateAndOrTime.time>"
        f"<quantity_Measure_Unit.name>{unit}</quantity_Measure_Unit.name><curveType>{curve}</curveType>"
        '<production_RegisteredResource.mRID codingScheme="A01">17W100P100P0A02X</production_RegisteredResource.mRID>'
        f"<production_RegisteredResource.name>{name}</production_RegisteredResource.name>"
        "<production_RegisteredResource.location.name>SITE FR-A</production_RegisteredResource.location.name>"
        f"{psr_xml}"
        '<production_RegisteredResource.pSRType.powerSystemResources.mRID codingScheme="A01">17W100P100P0A02G'
        "</production_RegisteredResource.pSRType.powerSystemResources.mRID>"
        f"<production_RegisteredResource.pSRType.powerSystemResources.name>{name}"
        "</production_RegisteredResource.pSRType.powerSystemResources.name>"
        f"{nominal_xml}{period_xml}{s_reason}</TimeSeries>{extra_series}{d_reason}"
        "</Unavailability_MarketDocument>"
    )


def _zip(docs: Sequence[tuple[str, str | bytes]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, doc in docs:
            archive.writestr(name, doc if isinstance(doc, bytes) else doc.encode("utf-8"))
    return buffer.getvalue()


def _ack(text: str = NO_DATA, code: str = "999") -> bytes:
    return ('<?xml version="1.0" encoding="UTF-8"?><Acknowledgement_MarketDocument '
            'xmlns="urn:iec62325.351:tc57wg16:451-1:acknowledgementdocument:7:0"><mRID>a</mRID>'
            f"<createdDateTime>2026-10-05T08:30:00Z</createdDateTime><Reason><code>{code}</code><text>{escape(text)}</text>"
            "</Reason></Acknowledgement_MarketDocument>").encode("utf-8")


def _one(xml: str, **kwargs: Any) -> umm.UmmEvent:
    events = umm.parse_unavailability_document(xml.encode("utf-8"), **kwargs)
    assert len(events) == 1
    return events[0]


# ---------------------------------------------------------------------------------------------------------------------
# Official ENTSO-E reference document
# ---------------------------------------------------------------------------------------------------------------------
def test_official_entsoe_reference_document_parses() -> None:
    assert hashlib.sha256(OFFICIAL_A80_EXAMPLE).hexdigest() == OFFICIAL_A80_EXAMPLE_SHA256
    result = umm.parse_unavailability_payload(OFFICIAL_A80_EXAMPLE, source="official")
    assert result.report.rejected == [] and result.report.n_documents == 1
    event = result.events[0]
    assert event.timestamp_published == pd.Timestamp("2013-12-18 12:15:21", tz="UTC")
    assert event.event_status is umm.EventStatus.NEW and event.doc_status == "A05"
    assert event.business_type == "A53" and not event.is_unplanned
    # 50Hertz control area in 2013 → joint DE-AT-LU bidding zone (split 2018-09-30 22:00 UTC)
    assert event.bidding_zone_eic == "10YDE-VE-------2" and event.bidding_zone == "DE_AT_LU"
    assert event.outage_start_utc == pd.Timestamp("2013-12-20 10:00", tz="UTC")
    assert event.expected_duration == pd.Timedelta(hours=1)
    assert event.availability == (umm.AvailabilityInterval(pd.Timestamp("2013-12-20 10:00", tz="UTC"),
                                                           pd.Timestamp("2013-12-20 11:00", tz="UTC"), 100.0),)
    # the reference document carries neither psrType nor nominalP: nothing is invented
    assert event.plant_type == umm.PLANT_TYPE_UNKNOWN and event.psr_type is None
    assert math.isnan(event.nominal_mw) and math.isnan(event.capacity_unavailable_mw)
    assert event.reason_codes == ("B20", "A95") and event.reason_text == "Some comment"
    assert event.unit_eic == "21W000000000999G" and event.production_unit_eic == "21W000000000999P"
    assert event.sender_eic == "10XDE-VE-TRANSMK"
    assert result.report.counters["nominal_missing"] == 1 and result.report.counters["psr_type_missing"] == 1


# ---------------------------------------------------------------------------------------------------------------------
# Feature extraction (the six core fields)
# ---------------------------------------------------------------------------------------------------------------------
def test_unplanned_nuclear_outage_core_fields() -> None:
    event = _one(_a80(), fetched_at_utc=FETCHED)
    assert event.timestamp_published == pd.Timestamp("2026-10-05 07:14:03", tz="UTC")
    assert event.event_status is umm.EventStatus.NEW
    assert event.plant_type == "nuclear" and event.psr_type == "B14" and event.psr_name == "Nuclear"
    assert event.bidding_zone == "FR"
    assert event.capacity_unavailable_mw == 1300.0 and event.nominal_mw == 1300.0
    assert event.expected_duration == pd.Timedelta(days=7, hours=15, minutes=18)
    assert event.is_unplanned and event.reason_codes == ("B18", "A95")
    assert event.reason_text == "Failure | Turbine trip, investigation ongoing"
    assert event.unit_name == "NUCLEAR UNIT FR-A 2" and event.location == "SITE FR-A"
    assert event.publication_lag == pd.Timedelta(minutes=32, seconds=3)
    assert event.feed_latency == FETCHED - event.timestamp_published
    assert event.event_id == "kX9pQ2RWvB7tYh3LmN0aZw/1@1"


@pytest.mark.parametrize(("status", "revision", "expected"), [
    ("A05", 1, umm.EventStatus.NEW), ("A05", 2, umm.EventStatus.UPDATE), ("A05", 7, umm.EventStatus.UPDATE),
    ("A09", 3, umm.EventStatus.CANCELLED), ("A13", 2, umm.EventStatus.WITHDRAWN),
    (None, 1, umm.EventStatus.NEW),  # docStatus is optional in the schema: absent = active
])
def test_event_status_from_doc_status_and_revision(status: str | None, revision: int,
                                                   expected: umm.EventStatus) -> None:
    event = _one(_a80(status=status, revision=revision))
    assert event.event_status is expected
    assert event.event_status.removes_outage == (expected in (umm.EventStatus.CANCELLED, umm.EventStatus.WITHDRAWN))


@pytest.mark.parametrize(("psr", "plant"), [
    ("B14", "nuclear"), ("B04", "gas"), ("B02", "coal"), ("B05", "coal"), ("B03", "coal"), ("B06", "oil"),
    ("B10", "hydro"), ("B11", "hydro"), ("B12", "hydro"), ("B18", "wind"), ("B19", "wind"), ("B16", "solar"),
    ("B01", "biomass"), ("B25", "storage"), ("B99", "unknown"), (None, "unknown"),
])
def test_psr_type_to_plant_type(psr: str | None, plant: str) -> None:
    assert _one(_a80(psr=psr)).plant_type == plant


def test_variable_sized_blocks_give_the_peak_shortfall_and_the_energy() -> None:
    start = pd.Timestamp("2026-10-05 00:00", tz="UTC")
    end = start + pd.Timedelta(hours=10)
    event = _one(_a80(psr="B02", nominal=1000.0, start=start, end=end,
                      periods=[(start, end, "PT60M", [(1, 600.0), (3, 0.0), (8, 400.0)])]))
    assert [(i.start_utc.hour, i.end_utc.hour, i.available_mw) for i in event.availability] == [
        (0, 2, 600.0), (2, 7, 0.0), (7, 10, 400.0)]
    assert event.capacity_unavailable_mw == 1000.0
    assert event.unavailable_mw_at(start + pd.Timedelta(hours=1)) == 400.0
    assert event.unavailable_mw_at(start + pd.Timedelta(hours=7, minutes=30)) == 600.0
    assert event.unavailable_mw_at(end) == 0.0 and event.unavailable_mw_at(start - pd.Timedelta(minutes=1)) == 0.0
    assert event.unavailable_energy_mwh(start, end) == pytest.approx(2 * 400 + 5 * 1000 + 3 * 600)
    assert event.unavailable_energy_mwh(start + pd.Timedelta(hours=6), start + pd.Timedelta(hours=8)) == 1600.0


def test_fixed_blocks_leave_gaps_and_calendar_resolutions_are_exact() -> None:
    start = pd.Timestamp("2026-10-05 00:00", tz="UTC")
    end = start + pd.Timedelta(hours=4)
    event = _one(_a80(nominal=500.0, start=start, end=end, curve="A01",
                      periods=[(start, end, "PT60M", [(1, 100.0), (3, 200.0)])]))
    assert [(i.start_utc.hour, i.end_utc.hour) for i in event.availability] == [(0, 1), (2, 3)]
    assert math.isnan(event.unavailable_mw_at(start + pd.Timedelta(hours=1, minutes=5)))  # uncovered hour
    assert event.capacity_unavailable_mw == 400.0
    jan = pd.Timestamp("2027-01-31 00:00", tz="UTC")
    monthly = _one(_a80(start=jan, end=pd.Timestamp("2027-04-30", tz="UTC"),
                        periods=[(jan, pd.Timestamp("2027-04-30", tz="UTC"), "P1M", [(1, 0.0), (2, 650.0)])]))
    assert monthly.availability[1].start_utc == pd.Timestamp("2027-02-28", tz="UTC")  # calendar month, not 30 days


@pytest.mark.parametrize(("text", "expected"), [
    ("PT1M", pd.DateOffset(minutes=1)), ("PT15M", pd.DateOffset(minutes=15)), ("PT60M", pd.DateOffset(minutes=60)),
    ("P1D", pd.DateOffset(days=1)), ("PT7D", pd.DateOffset(days=7)), ("P1M", pd.DateOffset(months=1)),
    ("P1Y", pd.DateOffset(years=1)),
])
def test_resolutions(text: str, expected: pd.DateOffset) -> None:
    assert umm.resolution_offset(text) == expected


@pytest.mark.parametrize("text", ["", "PT", "P0D", "15M", "PT1.5H", None])
def test_invalid_resolutions(text: str | None) -> None:
    with pytest.raises(umm.UmmDocumentError):
        umm.resolution_offset(text)


def test_available_above_nominal_is_clipped_and_counted() -> None:
    counters: Any = umm.Counter()
    start = pd.Timestamp("2026-10-05 00:00", tz="UTC")
    end = start + pd.Timedelta(hours=2)
    event = _one(_a80(nominal=800.0, start=start, end=end,
                      periods=[(start, end, "PT60M", [(1, 850.0), (2, 300.0)])]), counters=counters)
    assert event.capacity_unavailable_mw == 500.0 and event.unavailable_mw_at(start) == 0.0
    assert counters["available_above_nominal"] == 1


def test_outage_window_falls_back_to_the_document_period() -> None:
    xml = _a80().replace("<start_DateAndOrTime.date>2026-10-05</start_DateAndOrTime.date>", "")
    counters: Any = umm.Counter()
    event = _one(xml, counters=counters)
    assert event.outage_start_utc == pd.Timestamp("2026-10-05 06:42", tz="UTC")
    assert counters["outage_window_from_document"] == 1


def test_times_without_offset_are_utc_but_counted() -> None:
    counters: Any = umm.Counter()
    event = _one(_a80().replace("06:42:00Z</start", "06:42:00</start"), counters=counters)
    assert event.outage_start_utc == pd.Timestamp("2026-10-05 06:42", tz="UTC")
    assert counters["naive_time_assumed_utc"] == 1


# ---------------------------------------------------------------------------------------------------------------------
# Bidding zones
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("eic", "at", "zone"), [
    ("10YDE-EON------1", "2018-09-30 21:59", "DE_AT_LU"), ("10YDE-EON------1", "2018-09-30 22:00", "DE_LU"),
    (DE_LU, "2024-01-01", "DE_LU"), (AT, "2017-06-01", "DE_AT_LU"), (AT, "2024-01-01", "AT"),
    ("10Y1001A1001A63L", "2024-01-01", "DE_AT_LU"), (FR, "2014-01-01", "FR"), ("10Y1001A1001A46L", "2024-01-01", "SE_3"),
    ("10YXX-UNKNOWN--0", "2024-01-01", None), (None, "2024-01-01", None),
])
def test_zone_for_eic_is_split_aware(eic: str | None, at: str, zone: str | None) -> None:
    assert umm.zone_for_eic(eic, pd.Timestamp(at, tz="UTC")) == zone


def test_zone_registry_matches_the_day_ahead_registry() -> None:
    for key, zone in BIDDING_ZONES.items():
        assert umm.zone_eic(key) == zone.segments[-1].eic
    assert set(umm.DEFAULT_POLL_ZONES) == set(BIDDING_ZONES)
    with pytest.raises(ValueError, match="Unbekannte Gebotszone"):
        umm.zone_eic("XX")


def test_unknown_zone_is_kept_as_none_and_counted() -> None:
    result = umm.parse_unavailability_payload(_zip([("a.xml", _a80(zone_eic="10YXX-UNKNOWN--0"))]))
    assert result.events[0].bidding_zone is None and result.report.counters["zone_unknown"] == 1


# ---------------------------------------------------------------------------------------------------------------------
# Payload handling and rejections
# ---------------------------------------------------------------------------------------------------------------------
def test_zip_answer_with_several_documents_in_member_order() -> None:
    payload = _zip([
        ("002_b.xml", _a80(mrid="B", zone_eic=AT, psr="B04", nominal=838.0, name="CCGT AT-1")),
        ("001_a.xml", _a80(mrid="A")),
        ("readme.txt", "not a document"),
    ])
    result = umm.parse_unavailability_payload(payload, fetched_at_utc=FETCHED, query_zone="FR")
    assert [e.document_mrid for e in result.events] == ["A", "B"]
    assert result.report.n_documents == 2 and result.report.n_events == 2
    assert result.events[1].plant_type == "gas" and result.events[1].bidding_zone == "AT"
    assert result.report.counters["zone_differs_from_query"] == 1
    assert all(e.fetched_at_utc == FETCHED for e in result.events)
    assert result.events[0].source.endswith(":001_a.xml")


def test_multiple_time_series_give_one_event_each() -> None:
    second = ("<TimeSeries><mRID>2</mRID><businessType>A54</businessType>"
              f'<biddingZone_Domain.mRID codingScheme="A01">{FR}</biddingZone_Domain.mRID>'
              "<start_DateAndOrTime.date>2026-10-05</start_DateAndOrTime.date>"
              "<start_DateAndOrTime.time>06:42:00Z</start_DateAndOrTime.time>"
              "<end_DateAndOrTime.date>2026-10-06</end_DateAndOrTime.date>"
              "<end_DateAndOrTime.time>06:42:00Z</end_DateAndOrTime.time>"
              "<quantity_Measure_Unit.name>MAW</quantity_Measure_Unit.name><curveType>A03</curveType>"
              "<production_RegisteredResource.pSRType.psrType>B14</production_RegisteredResource.pSRType.psrType>"
              "<production_RegisteredResource.pSRType.powerSystemResources.nominalP>900"
              "</production_RegisteredResource.pSRType.powerSystemResources.nominalP>"
              "<Available_Period><timeInterval><start>2026-10-05T06:42Z</start><end>2026-10-06T06:42Z</end>"
              "</timeInterval><resolution>PT1M</resolution><Point><position>1</position><quantity>450</quantity>"
              "</Point></Available_Period></TimeSeries>")
    events = umm.parse_unavailability_document(_a80(extra_series=second).encode())
    assert [e.series_mrid for e in events] == ["1", "2"]
    assert [e.capacity_unavailable_mw for e in events] == [1300.0, 450.0]
    assert len({e.event_id for e in events}) == 2 and len({e.outage_key for e in events}) == 2


def test_no_matching_data_acknowledgement_is_an_empty_answer() -> None:
    result = umm.parse_unavailability_payload(_ack())
    assert result.events == () and result.report.n_no_data == 1
    assert umm.parse_unavailability_payload(_zip([])).events == ()


def test_other_acknowledgements_and_garbage_raise() -> None:
    with pytest.raises(umm.UmmPayloadError, match="Acknowledgement"):
        umm.parse_unavailability_payload(_ack("Unauthorized. Missing or invalid security token", "999"))
    with pytest.raises(umm.UmmPaginationError):
        umm.parse_unavailability_payload(_ack("The amount of requested data exceeds allowed limit. Requested 5200 "
                                              "documents, allowed 5000 documents."))
    with pytest.raises(umm.UmmPayloadError, match="weder ZIP noch XML"):
        umm.parse_unavailability_payload(b"\x00\x01binary")
    with pytest.raises(umm.UmmPayloadError, match="Defektes ZIP"):
        umm.parse_unavailability_payload(b"PK\x03\x04truncated")
    with pytest.raises(umm.UmmPayloadError, match="Unerwarteter Dokumenttyp"):
        umm.parse_unavailability_payload(b"<Publication_MarketDocument/>")


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda x: x.replace("<quantity_Measure_Unit.name>MAW", "<quantity_Measure_Unit.name>KWT"), "Einheit"),
    (lambda x: x.replace("<quantity>0</quantity>", "<quantity>-5</quantity>"), "Negative"),
    (lambda x: x.replace("<type>A80</type>", "<type>A44</type>"), "kein Unavailability"),
    (lambda x: x.replace("<revisionNumber>1</revisionNumber>", "<revisionNumber>x</revisionNumber>"), "revisionNumber"),
    (lambda x: x.replace("<revisionNumber>1</revisionNumber>", "<revisionNumber>0</revisionNumber>"), "< 1"),
    (lambda x: x.replace("<value>A05</value>", "<value>A99</value>"), "docStatus"),
    (lambda x: x.replace("2026-10-05T07:14:03Z", "2026-10-05T07:14:03"), "ohne Zeitzone"),
    (lambda x: x.replace("<resolution>PT1M</resolution>", "<resolution>weekly</resolution>"), "Auflösung"),
    (lambda x: x.replace("<curveType>A03</curveType>", "<curveType>A02</curveType>"), "curveType"),
    (lambda x: x.replace("1300</production", "-1</production"), "nominalP"),
    (lambda x: x.replace("<end_DateAndOrTime.date>2026-10-12", "<end_DateAndOrTime.date>2026-10-01"), "vor dem Start"),
    (lambda x: x.replace("<Point><position>1</position>", "<Point><position>0</position>"), "position"),
])
def test_malformed_documents_are_rejected(mutate: Any, match: str) -> None:
    with pytest.raises(umm.UmmDocumentError, match=match):
        umm.parse_unavailability_document(mutate(_a80()).encode())


def test_one_bad_document_never_stops_the_answer(caplog: pytest.LogCaptureFixture) -> None:
    bad = _a80(mrid="BAD", unit="KWT")
    result = umm.parse_unavailability_payload(_zip([("a.xml", _a80(mrid="OK")), ("b.xml", bad)]))
    assert [e.document_mrid for e in result.events] == ["OK"]
    assert len(result.report.rejected) == 1 and "Einheit" in result.report.rejected[0][1]
    assert "verworfen" in caplog.text


def test_entity_declarations_are_refused() -> None:
    bomb = ('<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;">]>'
            "<Unavailability_MarketDocument><mRID>&lol2;</mRID></Unavailability_MarketDocument>")
    with pytest.raises(umm.UmmDocumentError, match="DOCTYPE"):
        umm.parse_unavailability_document(bomb.encode())
    result = umm.parse_unavailability_payload(_zip([("bomb.xml", bomb)]))
    assert result.events == () and "DOCTYPE" in result.report.rejected[0][1]


def test_zip_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(umm, "MAX_ZIP_MEMBERS", 2)
    with pytest.raises(umm.UmmPayloadError, match="Limit"):
        umm.split_payload(_zip([(f"{i}.xml", _a80(mrid=str(i))) for i in range(3)]))
    monkeypatch.setattr(umm, "MAX_ZIP_MEMBERS", 2_000)
    monkeypatch.setattr(umm, "MAX_TOTAL_BYTES", 100)
    with pytest.raises(umm.UmmPayloadError, match="entpackt"):
        umm.split_payload(_zip([("a.xml", _a80())]))


def test_a_document_published_after_its_receipt_is_rejected() -> None:
    late = _a80(created="2026-10-05T09:00:00Z")
    result = umm.parse_unavailability_payload(_zip([("a.xml", late)]), fetched_at_utc=FETCHED)
    assert result.events == () and "nach dem Empfang" in result.report.rejected[0][1]
    within_tolerance = _a80(created="2026-10-05T08:33:00Z")
    assert len(umm.parse_unavailability_payload(_zip([("a.xml", within_tolerance)]),
                                                fetched_at_utc=FETCHED).events) == 1


def test_create_time_equal_to_request_time_is_flagged(caplog: pytest.LogCaptureFixture) -> None:
    same = [(f"{i}.xml", _a80(mrid=f"M{i}", created="2026-10-05T08:29:30Z")) for i in range(3)]
    result = umm.parse_unavailability_payload(_zip(same), fetched_at_utc=FETCHED)
    assert result.report.publication_time_suspect and "Request-Zeit" in caplog.text
    distinct = [(f"{i}.xml", _a80(mrid=f"M{i}", created=f"2026-10-05T0{i + 5}:00:00Z")) for i in range(3)]
    assert not umm.parse_unavailability_payload(_zip(distinct), fetched_at_utc=FETCHED).report.publication_time_suspect


def test_events_to_frame_puts_the_core_features_first() -> None:
    events = umm.parse_unavailability_payload(_zip([("b.xml", _a80(mrid="B", created="2026-10-05T08:00:00Z")),
                                                    ("a.xml", _a80(mrid="A"))])).events
    frame = umm.events_to_frame(events)
    assert list(frame.columns[:6]) == ["timestamp_published", "event_status", "plant_type", "bidding_zone",
                                       "capacity_unavailable_mw", "expected_duration"]
    assert list(frame["event_id"]) == ["A/1@1", "B/1@1"]
    assert frame.loc[0, "expected_duration"] == pd.Timedelta(days=7, hours=15, minutes=18)
    assert umm.events_to_frame([]).empty


# ---------------------------------------------------------------------------------------------------------------------
# Query and client
# ---------------------------------------------------------------------------------------------------------------------
def _query(**kwargs: Any) -> umm.UnavailabilityQuery:
    base: dict[str, Any] = {"zone": "FR", "period_start_utc": pd.Timestamp("2026-09-28", tz="UTC"),
                            "period_end_utc": pd.Timestamp("2027-09-20", tz="UTC")}
    base.update(kwargs)
    return umm.UnavailabilityQuery(**base)


def test_query_parameters() -> None:
    query = _query(doc_status="A09", update_start_utc=pd.Timestamp("2026-10-05 08:00:30", tz="UTC"),
                   update_end_utc=pd.Timestamp("2026-10-05 08:30:10", tz="UTC"))
    assert query.params(400) == {
        "documentType": "A80", "biddingZone_domain": FR, "periodStart": "202609280000", "periodEnd": "202709200000",
        "offset": "400", "businessType": "A54", "docStatus": "A09",
        "periodStartUpdate": "202610050800", "periodEndUpdate": "202610050831",
    }
    plain = _query(business_type=None).params()
    assert "businessType" not in plain and "docStatus" not in plain and "periodStartUpdate" not in plain


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"zone": "XX"}, "Gebotszone"),
    ({"period_start_utc": pd.Timestamp("2026-09-28")}, "tz-aware"),
    ({"period_end_utc": pd.Timestamp("2027-10-01", tz="UTC")}, "ein Jahr"),
    ({"period_end_utc": pd.Timestamp("2026-09-28", tz="UTC")}, "Leeres"),
    ({"document_type": "A44"}, "documentType"),
    ({"business_type": "A99"}, "businessType"),
    ({"doc_status": "A01"}, "docStatus"),
    ({"update_start_utc": pd.Timestamp("2026-10-05", tz="UTC")}, "Start und Ende"),
])
def test_query_validation(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _query(**kwargs)


def test_offset_must_be_a_page_multiple_within_the_limit() -> None:
    for offset in (-200, 150, 5000):
        with pytest.raises(ValueError, match="offset"):
            _query().params(offset)


class FakeResponse:
    def __init__(self, status: int, content: bytes = b"", headers: dict[str, str] | None = None) -> None:
        self.status_code = status
        self.content = content
        self.text = content.decode("utf-8", errors="replace")
        self.headers = headers or {}


class FakeSession:
    def __init__(self, responses: Sequence[FakeResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, str]] = []

    def get(self, url: str, *, params: Mapping[str, str], timeout: float) -> Any:
        self.calls.append(dict(params))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _client(responses: Sequence[FakeResponse | Exception], sleeps: list[float] | None = None,
            **kwargs: Any) -> tuple[umm.EntsoeUnavailabilityClient, FakeSession]:
    session = FakeSession(responses)
    recorded = sleeps if sleeps is not None else []
    client = umm.EntsoeUnavailabilityClient(TOKEN, session=session, sleep=recorded.append, clock=lambda: 0.0,
                                            retry=kwargs.pop("retry", RetryPolicy(max_attempts=3, base_delay_s=1.0,
                                                                                  min_interval_s=0.0)), **kwargs)
    return client, session


def test_client_reads_the_token_only_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    with pytest.raises(EntsoeAuthError, match="ENTSOE_API_KEY"):
        umm.EntsoeUnavailabilityClient(session=FakeSession([]))
    monkeypatch.setenv("ENTSOE_API_KEY", TOKEN)
    client = umm.EntsoeUnavailabilityClient(session=FakeSession([FakeResponse(200, b"PK\x05\x06" + b"\0" * 18)]))
    assert client.get_payload(_query()).startswith(b"PK")


def test_client_sends_token_and_query_parameters() -> None:
    zipped = _zip([("a.xml", _a80())])
    client, session = _client([FakeResponse(200, zipped)])
    assert client.get_payload(_query(), 200) == zipped
    assert session.calls[0]["securityToken"] == TOKEN and session.calls[0]["offset"] == "200"
    assert session.calls[0]["documentType"] == "A80" and session.calls[0]["biddingZone_domain"] == FR


def test_client_retries_server_errors_and_honours_retry_after() -> None:
    sleeps: list[float] = []
    client, session = _client([FakeResponse(503), FakeResponse(429, headers={"Retry-After": "7"}),
                               FakeResponse(200, _ack())], sleeps)
    assert client.get_payload(_query()) == _ack()
    assert sleeps == [1.0, 7.0] and len(session.calls) == 3


def test_client_gives_up_and_redacts_the_token(caplog: pytest.LogCaptureFixture) -> None:
    err = requests.ConnectionError(f"boom {TOKEN}")
    client, _ = _client([err, err, err])
    with pytest.raises(EntsoeFetchError) as info:
        client.get_payload(_query())
    assert TOKEN not in str(info.value) and TOKEN not in caplog.text and "***" in str(info.value)


@pytest.mark.parametrize("status", [401, 403])
def test_client_does_not_retry_auth_errors(status: int) -> None:
    client, session = _client([FakeResponse(status, _ack("Unauthorized"))])
    with pytest.raises(EntsoeAuthError):
        client.get_payload(_query())
    assert len(session.calls) == 1


def test_client_maps_400_answers() -> None:
    client, _ = _client([FakeResponse(400, _ack())])
    assert client.get_payload(_query()) == _ack()
    client, _ = _client([FakeResponse(400, _ack("The amount of requested data exceeds allowed limit."))])
    with pytest.raises(umm.UmmPaginationError):
        client.get_payload(_query())
    client, _ = _client([FakeResponse(400, _ack("Invalid parameter businessType"))])
    with pytest.raises(EntsoeRequestError, match="HTTP 400"):
        client.get_payload(_query())


# ---------------------------------------------------------------------------------------------------------------------
# Paging and window splitting
# ---------------------------------------------------------------------------------------------------------------------
class PagedSource:
    """Serves ``n_docs`` distinct documents per query window in pages of 200; overflow above ``limit``."""

    def __init__(self, n_docs: int, *, limit: int | None = None) -> None:
        self.n_docs = n_docs
        self.limit = limit
        self.calls: list[tuple[umm.UnavailabilityQuery, int]] = []

    def get_payload(self, query: umm.UnavailabilityQuery, offset: int = 0) -> bytes:
        self.calls.append((query, offset))
        span_h = 24.0
        if query.update_start_utc is not None and query.update_end_utc is not None:
            span_h = (query.update_end_utc - query.update_start_utc) / pd.Timedelta(hours=1)
        total = int(self.n_docs * span_h / 24.0)
        if self.limit is not None and total > self.limit:
            raise umm.UmmPaginationError("exceeds allowed limit")
        page = range(offset, min(offset + umm.PAGE_SIZE, total))
        if not page:
            return _ack()
        tag = query.update_start_utc.strftime("%H%M") if query.update_start_utc is not None else "P"
        return _zip([(f"{i:05d}.xml", _a80(mrid=f"{tag}-{i}", created="2026-10-05T06:00:00Z")) for i in page])


def test_fetch_follows_offsets_until_a_short_page(tmp_path: Path) -> None:
    source = PagedSource(450)
    query = _query(update_start_utc=pd.Timestamp("2026-10-04 08:30", tz="UTC"), update_end_utc=FETCHED)
    result = umm.fetch_unavailability(source, query, now=lambda: FETCHED, raw_dir=tmp_path)
    assert [offset for _, offset in source.calls] == [0, 200, 400]
    assert len(result.events) == 450 and result.report.n_payloads == 3
    raw = sorted((tmp_path / "FR").iterdir())
    assert len(raw) == 3 and raw[0].suffix == ".zip" and "_o0_" in raw[0].name


def test_fetch_stops_on_no_data_after_a_full_page() -> None:
    source = PagedSource(400)
    query = _query(update_start_utc=pd.Timestamp("2026-10-04 08:30", tz="UTC"), update_end_utc=FETCHED)
    result = umm.fetch_unavailability(source, query, now=lambda: FETCHED)
    assert [offset for _, offset in source.calls] == [0, 200, 400] and len(result.events) == 400


def test_fetch_splits_an_overflowing_update_window() -> None:
    source = PagedSource(600, limit=250)
    query = _query(update_start_utc=pd.Timestamp("2026-10-04 08:30", tz="UTC"), update_end_utc=FETCHED)
    result = umm.fetch_unavailability(source, query, now=lambda: FETCHED)
    windows = {(q.update_start_utc, q.update_end_utc) for q, _ in source.calls}
    assert len(windows) > 1 and len(result.events) == 600
    assert all(q.period_start_utc == query.period_start_utc for q, _ in source.calls)


def test_fetch_gives_up_below_the_minimum_split_span() -> None:
    source = PagedSource(10_000_000, limit=1)
    query = _query(update_start_utc=FETCHED - pd.Timedelta(minutes=30), update_end_utc=FETCHED)
    with pytest.raises(umm.UmmPaginationError):
        umm.fetch_unavailability(source, query, now=lambda: FETCHED)


def test_raw_cache_failure_does_not_stop_the_feed(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("a file where a directory is expected")
    result = umm.fetch_unavailability(PagedSource(3), _query(), now=lambda: FETCHED, raw_dir=blocker)
    assert len(result.events) == 3 and "nicht gespeichert" in caplog.text


# ---------------------------------------------------------------------------------------------------------------------
# Poller
# ---------------------------------------------------------------------------------------------------------------------
class ScriptedSource:
    """Answers per (zone, docStatus) from a mutable script; records every query."""

    def __init__(self) -> None:
        self.answers: dict[tuple[str, str | None], bytes | Exception] = {}
        self.calls: list[umm.UnavailabilityQuery] = []

    def get_payload(self, query: umm.UnavailabilityQuery, offset: int = 0) -> bytes:
        self.calls.append(query)
        answer = self.answers.get((query.zone, query.doc_status), _ack())
        if isinstance(answer, Exception):
            raise answer
        return answer


class Clock:
    def __init__(self, start: pd.Timestamp) -> None:
        self.now = start

    def __call__(self) -> pd.Timestamp:
        return self.now


def test_poller_windows_dedupe_and_status_mapping() -> None:
    source, clock = ScriptedSource(), Clock(FETCHED)
    poller = umm.UmmPoller(source, ["FR", "AT"], now=clock, initial_lookback=pd.Timedelta(hours=2),
                           overlap=pd.Timedelta(minutes=30))
    source.answers[("FR", "A05")] = _zip([("a.xml", _a80(mrid="N1"))])
    first = poller.poll_once()
    assert first.ok and [e.event_id for e in first.events] == ["N1/1@1"]
    assert {(q.zone, q.doc_status) for q in source.calls} == {(z, s) for z in ("FR", "AT") for s in ("A05", "A09", "A13")}
    q0 = source.calls[0]
    assert q0.update_start_utc == FETCHED - pd.Timedelta(hours=2) and q0.update_end_utc == FETCHED
    assert q0.period_start_utc == FETCHED - pd.Timedelta(days=7) and q0.business_type == "A54"

    clock.now = FETCHED + pd.Timedelta(minutes=5)
    source.calls.clear()
    source.answers[("FR", "A05")] = _zip([("a.xml", _a80(mrid="N1")),
                                          ("b.xml", _a80(mrid="N1", revision=2, created="2026-10-05T08:33:00Z"))])
    source.answers[("FR", "A09")] = _zip([("c.xml", _a80(mrid="N1", revision=3, status="A09",
                                                        created="2026-10-05T08:34:00Z"))])
    second = poller.poll_once()
    assert second.n_duplicates == 1
    assert [(e.event_id, e.event_status.value) for e in second.events] == [
        ("N1/1@2", "update"), ("N1/1@3", "cancelled")]
    assert source.calls[0].update_start_utc == FETCHED - pd.Timedelta(minutes=30)  # watermark − overlap


def test_poller_keeps_the_watermark_of_a_failed_query(caplog: pytest.LogCaptureFixture) -> None:
    source, clock = ScriptedSource(), Clock(FETCHED)
    poller = umm.UmmPoller(source, ["FR"], statuses=["A05"], now=clock)
    poller.poll_once()
    source.answers[("FR", "A05")] = EntsoeFetchError("HTTP 503 nach 5 Versuchen")
    clock.now = FETCHED + pd.Timedelta(minutes=5)
    failed = poller.poll_once()
    assert not failed.ok and "FR/A05" in failed.failures and "Watermark bleibt" in caplog.text
    assert poller.watermarks["FR/A05"] == FETCHED
    source.answers[("FR", "A05")] = _zip([("a.xml", _a80())])
    clock.now = FETCHED + pd.Timedelta(minutes=10)
    source.calls.clear()
    recovered = poller.poll_once()
    assert recovered.ok and len(recovered.events) == 1
    assert source.calls[0].update_start_utc == FETCHED - pd.Timedelta(minutes=30)


def test_poller_stops_on_auth_errors() -> None:
    source = ScriptedSource()
    source.answers[("FR", "A05")] = EntsoeAuthError("HTTP 401")
    with pytest.raises(EntsoeAuthError):
        umm.UmmPoller(source, ["FR"], now=Clock(FETCHED)).poll_once()


def test_poller_validates_its_configuration() -> None:
    with pytest.raises(ValueError):
        umm.UmmPoller(ScriptedSource(), [], now=Clock(FETCHED))
    with pytest.raises(ValueError, match="docStatus"):
        umm.UmmPoller(ScriptedSource(), ["FR"], statuses=["A01"], now=Clock(FETCHED))
    with pytest.raises(ValueError, match="Ereignisfenster"):
        umm.UmmPoller(ScriptedSource(), ["FR"], event_horizon=pd.Timedelta(days=400), now=Clock(FETCHED))


def test_dedupe_memory_is_pruned() -> None:
    source, clock = ScriptedSource(), Clock(FETCHED)
    poller = umm.UmmPoller(source, ["FR"], statuses=["A05"], now=clock, dedupe_retention=pd.Timedelta(hours=1))
    source.answers[("FR", "A05")] = _zip([("a.xml", _a80())])
    assert len(poller.poll_once().events) == 1
    clock.now = FETCHED + pd.Timedelta(hours=2)
    source.answers[("FR", "A05")] = _ack()
    poller.poll_once()
    assert poller._seen == {}


# ---------------------------------------------------------------------------------------------------------------------
# Event log and loop
# ---------------------------------------------------------------------------------------------------------------------
def test_event_log_round_trip(tmp_path: Path) -> None:
    events = umm.parse_unavailability_payload(
        _zip([("a.xml", _a80()), ("b.xml", OFFICIAL_A80_EXAMPLE)]), fetched_at_utc=FETCHED).events
    log = tmp_path / "remit" / "umm.jsonl"
    assert umm.append_events_jsonl(log, events) == 2 and umm.append_events_jsonl(log, []) == 0
    restored = umm.read_events_jsonl(log)
    assert [e.to_record() for e in restored] == [e.to_record() for e in events]
    assert math.isnan(restored[1].nominal_mw) and restored[1].bidding_zone == "DE_AT_LU"
    record = json.loads(log.read_text().splitlines()[0])
    assert record["schema_version"] == 1 and "expected_duration_hours" in record


def test_event_log_tolerates_only_a_truncated_last_line(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    log = tmp_path / "umm.jsonl"
    event = _one(_a80(), fetched_at_utc=FETCHED)
    umm.append_events_jsonl(log, [event])
    with log.open("a") as handle:
        handle.write('{"schema_version": 1, "event_id": "trunc')
    assert umm.read_events_jsonl(log) == [event] and "unvollständig" in caplog.text
    log.write_text('{"broken"\n' + json.dumps(event.to_record()) + "\n")
    with pytest.raises(umm.UmmDataError, match="Zeile 1"):
        umm.read_events_jsonl(log)
    assert umm.read_events_jsonl(tmp_path / "missing.jsonl") == []


def test_event_record_validation() -> None:
    record = _one(_a80()).to_record()
    with pytest.raises(umm.UmmDataError, match="schema_version"):
        umm.UmmEvent.from_record({**record, "schema_version": 99})
    with pytest.raises(umm.UmmDataError, match="event_id"):
        umm.UmmEvent.from_record({**record, "event_id": "other"})
    with pytest.raises(umm.UmmDataError, match="Ungültiger"):
        umm.UmmEvent.from_record({k: v for k, v in record.items() if k != "outage_end_utc"})


def test_loop_buffers_events_when_the_log_is_not_writable(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    source, clock = ScriptedSource(), Clock(FETCHED)
    source.answers[("FR", "A05")] = _zip([("a.xml", _a80())])
    poller = umm.UmmPoller(source, ["FR"], statuses=["A05"], now=clock)
    blocker = tmp_path / "remit"
    blocker.write_text("a file where the log directory should be")
    log = blocker / "umm.jsonl"
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:  # between the polls the disk problem disappears
        sleeps.append(seconds)
        blocker.unlink()
        clock.now = clock.now + pd.Timedelta(minutes=5)

    assert umm.run_poll_loop(poller, log, max_iterations=2, interval_s=60, sleep=sleep) == umm.EXIT_OK
    assert sleeps == [60] and "gepuffert" in caplog.text
    assert [e.event_id for e in umm.read_events_jsonl(log)] == ["kX9pQ2RWvB7tYh3LmN0aZw/1@1"]
    assert umm.run_poll_loop(poller, blocker / "other.jsonl", max_iterations=1) == umm.EXIT_OK
    source.answers[("FR", "A05")] = EntsoeAuthError("HTTP 401")
    assert umm.run_poll_loop(poller, log, max_iterations=1) == umm.EXIT_AUTH


def test_cli_parses_stored_answers_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "answer.zip"
    path.write_bytes(_zip([("a.xml", _a80()), ("b.xml", _a80(mrid="X", unit="KWT"))]))
    assert umm.main(["--parse", str(path)]) == umm.EXIT_OK
    out = capsys.readouterr().out
    assert '"n_rejected": 1' in out and "nuclear" in out and "FR" in out


def test_cli_without_token_exits_with_the_auth_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    assert umm.main(["--once", "--zones", "FR"]) == umm.EXIT_AUTH
