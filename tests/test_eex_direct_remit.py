"""Alt-data module 4: direct primary REMIT sources (src/data/eex_direct_remit_client.py) and the TP latency detector
(src/features/remit_latency_detector.py).

Offline. Real cached payloads: Nord Pool UMM API/RSS answers of 2026-10-01, TP backfill messages (FI, 2026-08/09) and the
EEX DataSource record of the API User Guide v008 (tests/fixtures/remit_primary/README.md). Both specifications are frozen
by hash before any contact with prices or returns.
"""

from __future__ import annotations

import ast
import csv
import dataclasses
import hashlib
import io
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from src.data import eex_direct_remit_client as c
from src.data import plant_ownership_registry as reg
from src.data.remit_umm_scraper import AvailabilityInterval, EventStatus, UmmEvent, read_events_jsonl
from src.features import event_metrics as em
from src.features import exposure_mapper as xm
from src.features import remit_latency_detector as ld

FIXTURES = Path(__file__).parent / "fixtures" / "remit_primary"
NP = FIXTURES / "nordpool"
EEX = FIXTURES / "eex"
TP_FIXTURE = FIXTURES / "entsoe_tp_fi_a54_2026-08-24_09-23.jsonl"
ROOT = Path(__file__).resolve().parents[1]

# Frozen 2026-10-01 before any contact with prices or returns.
FROZEN_CLIENT_SPEC_SHA256 = "ef0ce36026e94552df1c4275e9fa4cbaad4b6897caf02a459e69caabf8c46ea0"
FROZEN_LATENCY_SPEC_SHA256 = "4a7b85bee1a0c7bb44c928d1a44f01416334e751db10531cba74fd6696263b3c"
FROZEN_EXPOSURE_SPEC_SHA256 = "7c05f3a26e41585faa54134b375ac12aaa95867bd0c3d4dc27c8b38e2b02b441"
FIXTURE_SHA256: dict[str, str] = {
    "eex/eex_userguide_v008_nonusability_record.json": "4b339aae5465df2dbe9ed8f886b9afe75849001b0a2fdffdc21fbc65a3cbdbc2",
    "eex/eex_userguide_v008_nonusability_row.xml": "b55b82c40b5e2ca472b60fc8507b3d963dcb548d27f83fb2276dff2de1ef5319",
    "entsoe_tp_fi_a54_2026-08-24_09-23.jsonl": "0356d0b3eb07e5e4dbb7222c3c772a26a569b79f66758ac2da162f721e902bc5",
    "nordpool/nordpool_listing_2026-09-09T16.json": "fc0dcd84c61d0dbb421c460072eef17f19a8d32492f208302a7fd716ba4dc831",
    "nordpool/nordpool_message_07b66bd4_v1.json": "e21020928d3c2a5b1c9c22e2e7edf531c102b434169c7f9fc6c5c9153421e571",
    "nordpool/nordpool_message_07b66bd4_v2.json": "bc615a6f0f1970f4617767fd3381a63c383574dc3fdc74d8dcfd77126c57ff52",
    "nordpool/nordpool_message_304c2548_v1.json": "3c25c83b2f3a32a7291d68c235f5ba0223b50f5265edcbbb4f0a91e6796fdded",
    "nordpool/nordpool_message_304c2548_v2.json": "04b9912b2ef9741dc04b17709291e595b3bd69432e20add3978e278ef298fd39",
    "nordpool/nordpool_message_35cbfc92_v1.json": "b119c0ce243924c22c503a807b0c45bfc7ff18f5e9824dd88f36ee53a7913057",
    "nordpool/nordpool_message_6277331e_v6.json": "931a5ab9c940ceb46a957c5310ff4307b2911659da2318f4e02d8d2dc5dc2e33",
    "nordpool/nordpool_message_7b2d807e_v2.json": "40895b2d7f6a504cd3d39ba918bea5ce79a532101d5d6eddc5f1f46bd5f2cb5f",
    "nordpool/nordpool_message_8784de6c_v1.json": "2c21b3f13137c45c80343bd594984344cb8135b9f46b3c9f5dbff837231881f2",
    "nordpool/nordpool_message_8784de6c_v2.json": "0daf69076987950da426edb256a5ce94563f9ebace2077505239388e2cc14afe",
    "nordpool/nordpool_message_9084c5c8_v1.json": "99a57f8520605d716b53ab56a7841ad13c2d0152e84bd4ac09467360fc026bdc",
    "nordpool/nordpool_message_c1ade2ee_v1.json": "cdfd357ee6f7e6f96fd45ce00414bbcef0921fb781b6ff1ed8319cd4ffa6d1e0",
    "nordpool/nordpool_message_c1ade2ee_v2.json": "4e53425664435c720b1684615bdb5339f6d27ce2ca3d0376b25b0f7caf05c9d5",
    "nordpool/nordpool_message_d4be7919_v1.json": "533a191e844c8d3ac895099eaf2829c55d02c4ba50933363fcd8308772bf760f",
    "nordpool/nordpool_rss_head6_2026-10-01T0732Z.xml": "7b0680086287914b0e7c0c72193a78620f586e37e02de5a27472f678b3ee8fdf",
}

FETCHED = pd.Timestamp("2026-10-01T07:32:12Z")


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).tz_convert("UTC") if pd.Timestamp(value).tzinfo else pd.Timestamp(value, tz="UTC")


def np_raw(name: str) -> dict[str, Any]:
    return json.loads((NP / f"nordpool_message_{name}.json").read_text(encoding="utf-8"))


def np_message(name: str, *, fetched: pd.Timestamp | None = FETCHED) -> c.PrimaryUmmMessage:
    outcome = c.parse_nordpool_single((NP / f"nordpool_message_{name}.json").read_bytes(), fetched_at_utc=fetched)
    assert len(outcome.messages) == 1, outcome
    return outcome.messages[0]


def all_np_messages() -> list[c.PrimaryUmmMessage]:
    out: list[c.PrimaryUmmMessage] = []
    for path in sorted(NP.glob("nordpool_message_*.json")):
        out.extend(c.parse_nordpool_single(path.read_bytes(), fetched_at_utc=FETCHED).messages)
    return c.attach_first_publications(c.dedupe_messages(out))


def tp_events() -> list[UmmEvent]:
    return read_events_jsonl(TP_FIXTURE)


def eex_record() -> dict[str, Any]:
    return json.loads((EEX / "eex_userguide_v008_nonusability_record.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------------------------
# Freeze
# ---------------------------------------------------------------------------------------------------------------------
def test_client_specification_is_frozen() -> None:
    assert c.SPEC.version == "primary-remit-v1-2026-10-01"
    assert c.SPEC.sha256() == FROZEN_CLIENT_SPEC_SHA256, "Client-Spezifikation geändert: neue Version registrieren"


def test_latency_specification_is_frozen_and_bound_to_its_dependencies() -> None:
    assert ld.SPEC.version == "remit-latency-v1-2026-10-01"
    assert ld.SPEC.sha256() == FROZEN_LATENCY_SPEC_SHA256, "Latenz-Spezifikation geändert: neue Version registrieren"
    assert ld.SPEC.client_spec_sha256 == c.SPEC.sha256() == FROZEN_CLIENT_SPEC_SHA256
    assert ld.SPEC.exposure_spec_sha256 == xm.SPEC.sha256() == FROZEN_EXPOSURE_SPEC_SHA256
    ld.check_dependencies()


@pytest.mark.parametrize("name", sorted(FIXTURE_SHA256) or ["__none__"])
def test_fixtures_are_pinned(name: str) -> None:
    assert FIXTURE_SHA256, "Fixture-Hashes fehlen"
    assert hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() == FIXTURE_SHA256[name]


def test_every_fixture_file_is_pinned() -> None:
    files = {p.relative_to(FIXTURES).as_posix() for p in FIXTURES.rglob("*") if p.is_file() and p.name != "README.md"}
    assert files == set(FIXTURE_SHA256)


def test_dependency_check_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(c, "SPEC", dataclasses.replace(c.SPEC, clock_tolerance_s=301.0))
    with pytest.raises(ld.LatencySpecError, match="Client"):
        ld.check_dependencies()
    monkeypatch.undo()
    monkeypatch.setattr(xm, "SPEC", dataclasses.replace(xm.SPEC, min_shock_mw=1.0))
    with pytest.raises(ld.LatencySpecError, match="Mapper"):
        ld.check_dependencies()
    with pytest.raises(ld.LatencySpecError):
        ld.match_tp_to_primary([], [])


def test_specification_guards() -> None:
    with pytest.raises(ValueError, match="psrType"):
        dataclasses.replace(c.SPEC, nordpool_fuel_types=((1, "B99"),))
    with pytest.raises(ValueError):
        dataclasses.replace(c.SPEC, page_size=0)
    with pytest.raises(ValueError):
        dataclasses.replace(c.SPEC, dedupe_retention_s=10.0)
    with pytest.raises(ValueError, match="Zone"):
        dataclasses.replace(c.SPEC, eex_country_zones=(("XX", "MARS"),))
    with pytest.raises(ValueError):
        dataclasses.replace(ld.SPEC, summary_levels=(ld.LEVEL_OVERLAP,))
    with pytest.raises(ValueError):
        dataclasses.replace(ld.SPEC, lookback_days=0.0)


def test_code_tables_as_verified() -> None:
    assert dict(c.SPEC.nordpool_unavailability_types) == {1: "unplanned", 2: "planned"}
    assert dict(c.SPEC.nordpool_event_statuses) == {1: "active", 3: "dismissed"}
    assert dict(c.SPEC.nordpool_message_types)[1] == "production"
    fuels = dict(c.SPEC.nordpool_fuel_types)
    assert fuels[100] == "B20"
    for code, name in ((1, "Biomass"), (4, "Fossil Gas"), (5, "Fossil Hard coal"), (6, "Fossil Oil"),
                       (11, "Hydro Run-of-river and pondage"), (12, "Hydro Water Reservoir"), (14, "Nuclear"),
                       (17, "Waste"), (18, "Wind Offshore"), (19, "Wind Onshore")):
        assert c.PSR_TYPES[fuels[code]][0] == name  # anchors cross-checked against the RSS labels (2026-10-01)
    assert c.SPEC.eex_envelope_verified is False and c.SPEC.eex_fuel_mapping_verified is False


# ---------------------------------------------------------------------------------------------------------------------
# Nord Pool parser - real answers
# ---------------------------------------------------------------------------------------------------------------------
def test_listing_envelope_with_outdated_versions() -> None:
    outcome = c.parse_nordpool_listing((NP / "nordpool_listing_2026-09-09T16.json").read_bytes(),
                                       fetched_at_utc=FETCHED)
    assert outcome.total == 6 and outcome.n_records == 6 and not outcome.rejected and not outcome.skipped
    ids = [(m.message_id[:8], m.version) for m in outcome.messages]
    assert ids[3:] == [("07b66bd4", 2), ("07b66bd4", 1), ("6277331e", 6)]
    stamps = [m.publication_timestamp_primary for m in outcome.messages]
    assert stamps == sorted(stamps, reverse=True)  # newest first, as delivered
    assert all(m.channel == c.CHANNEL_NORDPOOL_API and m.fetched_at_utc == FETCHED for m in outcome.messages)


def test_ol3_trip_first_publication_fields() -> None:
    m = np_message("07b66bd4_v1")
    assert m.source == "nordpool" and m.message_id == "07b66bd4-95ca-4ea7-89cb-10499f42190f" and m.version == 1
    assert m.publication_timestamp_primary == ts("2026-09-09T16:53:53.306877Z")
    assert m.publication_timestamp_primary.value % 1000 == 0 and m.first_publication_timestamp_primary == \
        m.publication_timestamp_primary
    assert (m.unavailability_type, m.business_type, m.event_status, m.message_type) == (
        "unplanned", "A54", "active", "production")
    assert m.publisher_name == "PD Power Oy" and m.reason_code == "failure"
    (unit,) = m.units
    assert (unit.unit_level, unit.eic, unit.production_unit_eic) == ("generation_unit", "44W-T-YV-100007Q",
                                                                     "44W-T-YV-0000042")
    assert (unit.area_eic, unit.bidding_zone, unit.psr_type, unit.plant_type) == (
        "10YFI-1--------U", "FI", "B14", "nuclear")
    assert unit.installed_mw == 1600 and unit.peak_unavailable_mw == 1600
    assert unit.periods == (c.CapacityPeriod(ts("2026-09-09T16:42Z"), ts("2026-09-09T21:00Z"), 1600.0, 0.0),)
    assert m.available_at("published") == m.publication_timestamp_primary and m.available_at("fetched") == FETCHED


def test_later_version_gets_first_publication_only_when_version_1_is_known() -> None:
    v2 = np_message("07b66bd4_v2")
    assert v2.version == 2 and v2.first_publication_timestamp_primary is None
    assert v2.units[0].outage_end_utc == ts("2026-09-09T22:00Z")
    attached = c.attach_first_publications([v2, np_message("07b66bd4_v1")])
    assert attached[0].first_publication_timestamp_primary == ts("2026-09-09T16:53:53.306877Z")
    assert c.attach_first_publications([v2])[0].first_publication_timestamp_primary is None


def test_production_unit_level_message() -> None:
    m = np_message("9084c5c8_v1")  # Loviisa 2, planned, published 2022 for 2026
    (unit,) = m.units
    assert unit.unit_level == "production_unit" and unit.eic == unit.production_unit_eic == "44W-T-YV-0000018"
    assert unit.generation_unit_eic is None and m.business_type == "A53"
    (event,) = c.to_umm_events(m)
    assert event.unit_eic is None and event.production_unit_eic == "44W-T-YV-0000018"
    assert event.document_type == "A77" and event.business_type == "A53"
    match = reg.resolve_unit(event.unit_eic, event.production_unit_eic)
    assert match is not None and match.plant.plant_id == "fi_loviisa" and match.matched_by == "production_unit"


def test_dismissed_message_maps_to_cancelled() -> None:
    m = np_message("7b2d807e_v2")
    assert m.event_status == "dismissed" and m.removes_outage and m.cancellation_reason == "No need for works anymore"
    (event,) = c.to_umm_events(m)
    assert event.event_status is EventStatus.CANCELLED and event.doc_status == "A09"
    assert event.psr_type == "B19" and event.plant_type == "wind"


def test_umm_events_link_versions_through_the_outage_key() -> None:
    (e1,), (e2,) = c.to_umm_events(np_message("07b66bd4_v1")), c.to_umm_events(np_message("07b66bd4_v2"))
    assert e1.outage_key == e2.outage_key == "nordpool:07b66bd4-95ca-4ea7-89cb-10499f42190f/44W-T-YV-100007Q"
    assert (e1.event_status, e2.event_status) == (EventStatus.NEW, EventStatus.UPDATE)
    assert e1.event_id.endswith("@1") and e2.event_id.endswith("@2")
    assert e1.timestamp_published == ts("2026-09-09T16:53:53.306877Z") and e1.fetched_at_utc == FETCHED
    assert e1.nominal_mw == 1600 and e1.capacity_unavailable_mw == 1600
    assert e1.unavailable_mw_at(ts("2026-09-09T18:00Z")) == 1600 and e1.unavailable_mw_at(ts("2026-09-09T21:00Z")) == 0
    assert e1.bidding_zone == "FI" and e1.bidding_zone_eic == "10YFI-1--------U" and e1.document_type == "A80"


def test_german_control_area_maps_to_the_zone_at_the_outage_start() -> None:
    raw = np_raw("35cbfc92_v1")
    unit = raw["generationUnits"][0]
    unit["areaEic"] = "10YDE-EON------1"
    assert c.parse_nordpool_message(raw).units[0].bidding_zone == "DE_LU"
    for period in unit["timePeriods"]:
        period["eventStart"], period["eventStop"] = "2018-09-01T00:00:00Z", "2018-09-02T00:00:00Z"
    assert c.parse_nordpool_message(raw).units[0].bidding_zone == "DE_AT_LU"
    unit["areaEic"] = "10YLV-1001A00074"
    assert c.parse_nordpool_message(raw).units[0].bidding_zone is None  # unregistered: never guessed


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda r: r.update(eventStatus=2), "eventStatus"),
    (lambda r: r.update(unavailabilityType=9), "unavailabilityType"),
    (lambda r: r["generationUnits"][0].update(fuelType=42), "fuelType"),
    (lambda r: r.update(messageType=9), "messageType"),
    (lambda r: r.update(publicationDate="2026-09-09T16:53:53"), "Zeitzone"),
    (lambda r: r.update(publicationDate=None), "fehlt"),
    (lambda r: r.update(version=0), "Version"),
    (lambda r: r.update(messageId="a/b"), "messageId"),
    (lambda r: r["generationUnits"][0]["timePeriods"][0].update(availableCapacity=100), "≠"),
    (lambda r: r["generationUnits"][0]["timePeriods"][0].update(availableCapacity=-18, unavailableCapacity=1618),
     "ungültig"),
    (lambda r: r["generationUnits"][0]["timePeriods"][0].update(eventStop="2026-09-09T16:42:00Z"), "leer"),
    (lambda r: r.update(generationUnits=[]), "ohne Einheit"),
    (lambda r: r["generationUnits"][0].update(eic=None, productionUnitEic=None), "keine EIC"),
])
def test_invalid_records_are_rejected_not_guessed(mutate: Callable[[dict[str, Any]], Any], match: str) -> None:
    raw = np_raw("07b66bd4_v1")
    mutate(raw)
    with pytest.raises(c.PrimaryRecordError, match=match):
        c.parse_nordpool_message(raw)


def test_out_of_scope_types_are_skipped_and_a_bad_item_never_stops_the_listing() -> None:
    good, consumption, broken = np_raw("07b66bd4_v1"), np_raw("07b66bd4_v2"), np_raw("35cbfc92_v1")
    consumption["messageType"] = 2
    broken["eventStatus"] = 2
    payload = json.dumps({"items": [good, consumption, broken], "total": 3}).encode()
    outcome = c.parse_nordpool_listing(payload)
    assert [m.event_id for m in outcome.messages] == ["nordpool:07b66bd4-95ca-4ea7-89cb-10499f42190f@1"]
    assert outcome.skipped == (("07b66bd4-95ca-4ea7-89cb-10499f42190f@2", "consumption"),)
    assert len(outcome.rejected) == 1 and "eventStatus" in outcome.rejected[0][1]
    with pytest.raises(c.PrimaryPayloadError):
        c.parse_nordpool_listing(b"<html>blocked</html>")
    with pytest.raises(c.PrimaryPayloadError):
        c.parse_nordpool_listing(b'{"messages": []}')


def test_publication_after_receipt_is_refused() -> None:
    raw = np_raw("07b66bd4_v1")
    published = ts("2026-09-09T16:53:53.306877Z")
    tol = pd.Timedelta(seconds=c.SPEC.clock_tolerance_s)
    assert c.parse_nordpool_message(raw, fetched_at_utc=published - tol).version == 1
    with pytest.raises(c.PrimaryRecordError, match="nach Empfang"):
        c.parse_nordpool_message(raw, fetched_at_utc=published - tol - pd.Timedelta(seconds=1))


# ---------------------------------------------------------------------------------------------------------------------
# Nord Pool RSS - real feed
# ---------------------------------------------------------------------------------------------------------------------
def test_real_rss_feed() -> None:
    items, rejected = c.parse_nordpool_rss((NP / "nordpool_rss_head6_2026-10-01T0732Z.xml").read_bytes())
    assert not rejected and len(items) == 6
    first = items[0]
    assert (first.message_id, first.version) == ("0548e3c6-de2e-4083-a131-c7e984ab5875", 2)
    assert first.publication_utc == ts("2026-10-01T07:29:28Z") and first.is_production
    assert (items[1].message_id, items[1].version) == ("c9fed497-9773-49c8-b320-14ea7eb85ed4", 3)
    assert items[1].publication_utc == ts("2026-10-01T07:14:09Z")  # API: 07:14:09.6268900Z (RSS: seconds)
    assert items[1].message_type == "Consumption" and items[1].unavailability_type == "planned"
    assert items[2].unavailability_type == "unplanned"
    assert [i.message_type for i in items[3:]] == ["Transmission"] * 3
    assert sum(i.is_production for i in items) == 1


def test_rss_guards() -> None:
    with pytest.raises(c.PrimaryPayloadError, match="DOCTYPE"):
        c.parse_nordpool_rss(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><rss><channel/></rss>')
    with pytest.raises(c.PrimaryPayloadError):
        c.parse_nordpool_rss(b"<feed/>")
    feed = (b"<rss><channel><item><guid>not-a-guid</guid><title>t</title><pubDate>Thu, 01 Oct 2026 07:14:09 Z</pubDate>"
            b"</item><item><guid>abc-1_2</guid><title>Unplanned, Unavailability of electricity facilities: "
            b"Production, FI, X</title><pubDate>Thu, 01 Oct 2026 07:14:09 Z</pubDate></item></channel></rss>")
    items, rejected = c.parse_nordpool_rss(feed)
    assert [(i.message_id, i.version, i.is_production) for i in items] == [("abc-1", 2, True)]
    assert rejected[0][0] == "not-a-guid"


# ---------------------------------------------------------------------------------------------------------------------
# EEX DataSource parser - documented record
# ---------------------------------------------------------------------------------------------------------------------
def test_documented_eex_record() -> None:
    m = c.parse_eex_record(eex_record(), fetched_at_utc=ts("2022-05-05T06:00Z"))
    assert (m.source, m.channel, m.message_id, m.version) == ("eex", "eex_datasource", "0000OSPRFL2022-05-05#5485", 2)
    assert m.publication_timestamp_primary == ts("2022-05-05T05:56:05Z")
    assert m.modification_timestamp_utc == ts("2022-05-05T05:55:04Z")  # dispatcher edit - never the publication time
    assert m.record_timestamp_utc == ts("2022-04-30T16:35:03Z") and m.first_publication_timestamp_primary is None
    assert (m.unavailability_type, m.business_type, m.event_status) == ("planned", "A53", "active")
    assert m.participant_codes == ("A0012844D.NL",) and m.reason_text == "Outage"
    (unit,) = m.units
    assert (unit.unit_level, unit.eic, unit.name, unit.country, unit.bidding_zone) == (
        "unit", "49W000000000118X", "E110645-001", "NL", "NL")
    assert (unit.psr_type, unit.installed_mw) == ("B18", 108.0)
    assert [(p.start_utc, p.end_utc, p.unavailable_mw, p.available_mw, p.reported_available_mw) for p in unit.periods] \
        == [(ts("2022-05-05T00:00Z"), ts("2022-05-05T14:00Z"), 42.0, 66.0, 18.0),
            (ts("2022-05-05T14:00Z"), ts("2022-05-05T23:59:59Z"), 39.0, 69.0, 21.0)]
    (event,) = c.to_umm_events(m)
    assert event.unit_eic == "49W000000000118X" and event.capacity_unavailable_mw == 42.0
    assert event.event_status is EventStatus.UPDATE and event.bidding_zone_eic == "10YNL----------L"


def test_eex_envelopes_and_formats_give_the_same_message() -> None:
    record = eex_record()
    reference = c.parse_eex_record(record)
    payloads: list[tuple[bytes, str]] = [
        (json.dumps(record).encode(), "json"), (json.dumps([record]).encode(), "json"),
        (json.dumps({"results": {"items": [record]}}).encode(), "json"),
        (json.dumps({"Data": {"Rows": [{"Row": record}]}}).encode(), "json"),
        ((EEX / "eex_userguide_v008_nonusability_row.xml").read_bytes(), "xml"),
        (b"<Result>" + (EEX / "eex_userguide_v008_nonusability_row.xml").read_bytes() + b"</Result>", "xml"),
    ]
    for delimiter in (";", ","):
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(record), delimiter=delimiter)
        writer.writeheader()
        writer.writerow(record)
        payloads.append((buffer.getvalue().encode(), "csv"))
    for payload, fmt in payloads:
        outcome = c.parse_eex_payload(payload, fmt)
        assert outcome.messages == (reference,), fmt
    with pytest.raises(c.PrimaryPayloadError):
        c.parse_eex_payload(b"{}", "yaml")
    with pytest.raises(c.PrimaryPayloadError, match="DOCTYPE"):
        c.parse_eex_payload(b"<!DOCTYPE x><Row/>", "xml")
    assert c.parse_eex_payload(b"", "csv").messages == ()


@pytest.mark.parametrize(("key", "value", "match"), [
    ("EventID", "0000OSPRFL2022-05-05#5485", "Versionssuffix"),
    ("Status", "Cancelled", "Status"),
    ("Type", "Forced", "Type"),
    ("CapacitySeries", "", "CapacitySeries"),
    ("CapacitySeries", 'NUMCapacity="200",IntervalStart="2022-05-05T00:00:00Z",IntervalEnd="2022-05-05T01:00:00Z"',
     "NUM"),
    ("PublicationTimeStamp", "2022-05-05 05:56:05", "Zeitzone"),
])
def test_invalid_eex_records_are_rejected(key: str, value: str, match: str) -> None:
    record = eex_record()
    record[key] = value
    with pytest.raises(c.PrimaryRecordError, match=match):
        c.parse_eex_record(record)
    outcome = c.parse_eex_payload(json.dumps([record, eex_record()]).encode(), "json")
    assert len(outcome.messages) == 1 and len(outcome.rejected) == 1


def test_eex_other_symbols_are_skipped() -> None:
    record = eex_record()
    record["Symbol"] = "NonUsabilityConsumptionPower"
    outcome = c.parse_eex_payload(json.dumps([record]).encode(), "json")
    assert outcome.messages == () and outcome.skipped == (("0000OSPRFL2022-05-05#5485_002",
                                                           "NonUsabilityConsumptionPower"),)


def test_eex_zone_and_fuel_rules() -> None:
    assert c.zone_for_country("DE", ts("2026-01-01")) == "DE_LU"
    assert c.zone_for_country("DE", ts("2018-09-30T21:59Z")) == "DE_AT_LU"
    assert c.zone_for_country("AT", ts("2018-09-30T22:00Z")) == "AT"
    assert c.zone_for_country("IT", ts("2026-01-01")) is None  # multi-zone: registry decides
    assert c.zone_for_country(None, ts("2026-01-01")) is None
    expected = {"Uranium": "B14", "Lignite": "B02", "Hard coal": "B05", "Natural gas": "B04", "Fossil Gas": "B04",
                "Pumped storage": "B10", "Run-of-the-river": "B11", "Seasonal store": "B12", "Wind Offshore": "B18",
                "Wind onshore": "B19", "Garbage": "B17", "Hydro Water Reservoir": "B12", "Plasma": None, None: None}
    assert {k: c.eex_fuel_psr(k) for k in expected} == expected
    assert c.split_eex_event_id("0000OSPRFL2022-05-05#5485_013") == ("0000OSPRFL2022-05-05#5485", 13)


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status: int, content: bytes = b"", headers: Mapping[str, str] | None = None) -> None:
        self.status_code = status
        self.content = content
        self.headers = dict(headers or {})


class FakeSession:
    def __init__(self, answers: Sequence[FakeResponse | BaseException]) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((url, kwargs))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


class Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(round(seconds, 6))
        self.t += seconds

    def monotonic(self) -> float:
        return self.t


def np_client(answers: Sequence[FakeResponse | BaseException], clock: Clock | None = None) -> tuple[
        c.NordPoolUmmClient, FakeSession, Clock]:
    clock = clock or Clock()
    session = FakeSession(answers)
    client = c.NordPoolUmmClient(session=session, sleep=clock.sleep, clock=clock.monotonic,
                                 wall_clock=lambda: FETCHED)
    return client, session, clock


def test_nordpool_request_parameters_and_user_agent() -> None:
    client, session, _ = np_client([FakeResponse(200, b"{}")] * 3)
    payload, fetched = client.list_messages(publication_start=ts("2026-09-09T16:00:00.7Z"),
                                            publication_stop=ts("2026-09-09T18:00:00.2Z"), skip=500, limit=500,
                                            message_types=(1,), areas=("10YFI-1--------U", "10YBE----------2"))
    assert payload == b"{}" and fetched == FETCHED
    url, kwargs = session.calls[0]
    assert url == "https://ummapi.nordpoolgroup.com/messages"
    assert kwargs["params"] == {"limit": "500", "skip": "500", "includeOutdated": "true", "messageTypes": ["1"],
                                "areas": ["10YFI-1--------U", "10YBE----------2"],
                                "publicationStartDate": "2026-09-09T16:00:00Z",
                                "publicationStopDate": "2026-09-09T18:00:01Z"}
    assert kwargs["headers"]["User-Agent"] == c.SPEC.user_agent and "urllib" not in kwargs["headers"]["User-Agent"]
    assert "auth" not in kwargs
    client.get_message("07b66bd4-95ca-4ea7-89cb-10499f42190f", 1)
    assert session.calls[1][0].endswith("/messages/07b66bd4-95ca-4ea7-89cb-10499f42190f/1")
    client.get_rss()
    assert session.calls[2][0] == "https://ummrss.nordpoolgroup.com/messages/"
    with pytest.raises(ValueError):
        client.get_message("../etc", 1)
    with pytest.raises(ValueError):
        client.list_messages(limit=0)


def test_retry_backoff_and_retry_after() -> None:
    client, _, clock = np_client([FakeResponse(503), requests.ConnectionError("reset"),
                                  FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse(200, b"ok")])
    assert client.get_rss()[0] == b"ok"
    assert clock.sleeps == [2.0, 4.0, 7.0] and client.n_requests == 4
    client, _, clock = np_client([FakeResponse(502)] * 4)
    with pytest.raises(c.PrimaryFetchError, match="4 Versuchen"):
        client.get_rss()


@pytest.mark.parametrize(("status", "error"), [(401, c.PrimaryAuthError), (403, c.PrimaryAuthError),
                                               (404, c.PrimaryNotFoundError), (400, c.PrimaryRequestError)])
def test_non_retryable_statuses(status: int, error: type[Exception]) -> None:
    client, session, clock = np_client([FakeResponse(status, b"no")])
    with pytest.raises(error):
        client.get_rss()
    assert len(session.calls) == 1 and clock.sleeps == []


def test_requests_are_paced() -> None:
    client, _, clock = np_client([FakeResponse(200, b"a"), FakeResponse(200, b"b")])
    client.get_rss()
    client.get_rss()
    assert clock.sleeps == [c.SPEC.min_request_interval_s]


def test_eex_credentials_only_from_the_environment_and_never_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(c.EEX_USER_ENV, raising=False)
    monkeypatch.delenv(c.EEX_PASSWORD_ENV, raising=False)
    with pytest.raises(c.PrimaryAuthError, match="EEX_DATASOURCE"):
        c.EexDataSourceClient()
    secret = "s3cr3t-PW"
    monkeypatch.setenv(c.EEX_USER_ENV, "EEX_1234")
    monkeypatch.setenv(c.EEX_PASSWORD_ENV, secret)
    clock = Clock()
    session = FakeSession([FakeResponse(400, f"bad request for {secret}".encode()), FakeResponse(401)])
    client = c.EexDataSourceClient(session=session, sleep=clock.sleep, clock=clock.monotonic,
                                   wall_clock=lambda: FETCHED)
    assert secret not in repr(client)
    with pytest.raises(c.PrimaryRequestError) as info:
        client.get_events(country="de", update_start=ts("2026-10-01T07:10:30Z"), update_end=ts("2026-10-01T07:20:10Z"))
    assert secret not in str(info.value) and "***" in str(info.value)
    url, kwargs = session.calls[0]
    assert url == "https://api1.datasource.eex-group.com/getEvent/json"
    assert kwargs["auth"] == ("EEX_1234", secret)
    assert kwargs["params"] == {"Symbol": "NonUsabilityGenerationPower", "Update_Start": "2026-10-01 07:10",
                                "Update_End": "2026-10-01 07:21", "Country": "DE"}
    with pytest.raises(c.PrimaryAuthError):
        client.get_events(country="DE", update_start=FETCHED, update_end=FETCHED)


def test_eex_rate_limit_per_symbol_and_country() -> None:
    clock = Clock()
    session = FakeSession([FakeResponse(200, b"[]")] * 3)
    client = c.EexDataSourceClient("u", "p", session=session, sleep=clock.sleep, clock=clock.monotonic,
                                   wall_clock=lambda: FETCHED)
    client.get_events(country="DE", update_start=FETCHED, update_end=FETCHED)
    client.get_events(country="FR", update_start=FETCHED, update_end=FETCHED)
    client.get_events(country="DE", update_start=FETCHED, update_end=FETCHED)
    assert clock.sleeps[0] == c.SPEC.min_request_interval_s
    assert sum(clock.sleeps) >= c.SPEC.eex_min_interval_per_key_s  # < 360 calls per symbol, country and hour


# ---------------------------------------------------------------------------------------------------------------------
# Pollers
# ---------------------------------------------------------------------------------------------------------------------
class FakeNordPool:
    """Serves raw UMM objects like the API: newest first, publication filter, skip/limit paging, versions by id."""

    def __init__(self, raws: Sequence[dict[str, Any]], *, rss: bytes = b"", fetched: pd.Timestamp = FETCHED) -> None:
        self.raws = list(raws)
        self.rss = rss
        self.fetched = fetched
        self.list_calls: list[dict[str, Any]] = []
        self.get_calls: list[tuple[str, int]] = []
        self.fail: BaseException | None = None

    def list_messages(self, *, publication_start: pd.Timestamp | None, publication_stop: pd.Timestamp | None,
                      skip: int, limit: int, message_types: Sequence[int], areas: Sequence[str] | None,
                      include_outdated: bool) -> tuple[bytes, pd.Timestamp]:
        self.list_calls.append({"start": publication_start, "stop": publication_stop, "skip": skip, "limit": limit,
                                "include_outdated": include_outdated, "types": tuple(message_types)})
        if self.fail is not None:
            raise self.fail
        rows = [r for r in self.raws
                if (publication_start is None or ts(r["publicationDate"]) >= publication_start)
                and (publication_stop is None or ts(r["publicationDate"]) < publication_stop)]
        rows.sort(key=lambda r: ts(r["publicationDate"]), reverse=True)
        return json.dumps({"items": rows[skip:skip + limit], "total": len(rows)}).encode(), self.fetched

    def get_message(self, message_id: str, version: int) -> tuple[bytes, pd.Timestamp]:
        self.get_calls.append((message_id, version))
        for r in self.raws:
            if r["messageId"] == message_id and r["version"] == version:
                return json.dumps(r).encode(), self.fetched
        raise c.PrimaryNotFoundError(f"{message_id}/{version}: HTTP 404.")

    def get_rss(self) -> tuple[bytes, pd.Timestamp]:
        return self.rss, self.fetched


class Now:
    def __init__(self, start: str) -> None:
        self.t = ts(start)

    def __call__(self) -> pd.Timestamp:
        return self.t


def test_poller_window_watermark_and_dedupe() -> None:
    source = FakeNordPool([np_raw("07b66bd4_v1"), np_raw("07b66bd4_v2"), np_raw("6277331e_v6")],
                          fetched=ts("2026-09-09T17:00Z"))
    now = Now("2026-09-09T17:00Z")
    poller = c.NordPoolPoller(source, now=now)
    first = poller.poll_once()
    assert source.list_calls[0]["start"] == ts("2026-09-09T11:00Z") and source.list_calls[0]["include_outdated"]
    assert source.list_calls[0]["types"] == (1,)
    assert [(m.message_id[:8], m.version) for m in first.messages] == [("6277331e", 6), ("07b66bd4", 1),
                                                                     ("07b66bd4", 2)]
    v2 = first.messages[2]
    assert v2.first_publication_timestamp_primary == ts("2026-09-09T16:53:53.306877Z")  # v1 in the same batch
    assert poller.watermark == now.t and first.ok
    now.t = ts("2026-09-09T17:05Z")
    second = poller.poll_once()
    assert source.list_calls[-1]["start"] == ts("2026-09-09T16:50Z")  # watermark − 10 min overlap
    assert second.messages == () and second.n_duplicates == 3


def test_poller_failure_keeps_the_watermark() -> None:
    source = FakeNordPool([np_raw("07b66bd4_v1")], fetched=ts("2026-09-09T17:00Z"))
    now = Now("2026-09-09T17:00Z")
    poller = c.NordPoolPoller(source, now=now)
    poller.poll_once()
    source.fail = c.PrimaryFetchError("down")
    now.t = ts("2026-09-09T17:30Z")
    result = poller.poll_once()
    assert not result.ok and poller.watermark == ts("2026-09-09T17:00Z")
    source.fail = None
    now.t = ts("2026-09-09T18:00Z")
    poller.poll_once()
    assert source.list_calls[-1]["start"] == ts("2026-09-09T16:50Z")
    source.fail = c.PrimaryAuthError("blocked")
    with pytest.raises(c.PrimaryAuthError):
        poller.poll_once()


def test_poller_pages_until_a_short_page_and_refuses_an_overflow() -> None:
    raws = [np_raw(n) for n in ("07b66bd4_v1", "07b66bd4_v2", "6277331e_v6", "35cbfc92_v1", "d4be7919_v1")]
    for r in raws:
        r["publicationDate"] = "2026-09-24T10:00:00Z"
        r["isOutdated"] = False
    spec = dataclasses.replace(c.SPEC, page_size=2)
    source = FakeNordPool(raws, fetched=ts("2026-09-24T11:00Z"))
    result = c.NordPoolPoller(source, spec=spec, now=Now("2026-09-24T11:00Z")).poll_once()
    assert [call["skip"] for call in source.list_calls] == [0, 2, 4] and len(result.messages) == 5
    spec = dataclasses.replace(c.SPEC, page_size=2, max_pages=2)
    source = FakeNordPool(raws, fetched=ts("2026-09-24T11:00Z"))
    poller = c.NordPoolPoller(source, spec=spec, now=Now("2026-09-24T11:00Z"))
    result = poller.poll_once()
    assert not result.ok and "Überlauf" in result.failures["nordpool"] and poller.watermark is None


def test_poller_fetches_version_1_of_a_message_first_seen_later() -> None:
    v1, v2 = np_raw("8784de6c_v1"), np_raw("8784de6c_v2")  # v1 2026-09-22 19:19, v2 2026-09-23 06:11
    source = FakeNordPool([v1, v2], fetched=ts("2026-09-23T06:12Z"))
    result = c.NordPoolPoller(source, now=Now("2026-09-23T06:12Z")).poll_once()  # window starts 00:12
    assert source.get_calls == [("8784de6c-6f8d-4d94-8269-7286a4b730c8", 1)]
    assert [(m.version, m.channel) for m in result.messages] == [(1, "nordpool_api_version"), (2, "nordpool_api")]
    assert result.messages[1].first_publication_timestamp_primary == ts("2026-09-22T19:19:41.149386Z")
    source = FakeNordPool([v2], fetched=ts("2026-09-23T06:12Z"))  # version 1 does not exist (404)
    result = c.NordPoolPoller(source, now=Now("2026-09-23T06:12Z")).poll_once()
    assert result.ok and [m.version for m in result.messages] == [2]
    assert result.messages[0].first_publication_timestamp_primary is None
    source = FakeNordPool([v1, v2], fetched=ts("2026-09-23T06:12Z"))
    c.NordPoolPoller(source, now=Now("2026-09-23T06:12Z"), resolve_first_versions=False).poll_once()
    assert source.get_calls == []


def test_rss_channel_fetches_only_unseen_production_items() -> None:
    rss = (NP / "nordpool_rss_head6_2026-10-01T0732Z.xml").read_bytes()
    detail = np_raw("07b66bd4_v1")
    detail.update(messageId="0548e3c6-de2e-4083-a131-c7e984ab5875", version=2,
                  publicationDate="2026-10-01T07:29:28.1000000Z")
    source = FakeNordPool([detail], rss=rss, fetched=ts("2026-10-01T07:32:12Z"))
    poller = c.NordPoolPoller(source, now=Now("2026-10-01T07:32:12Z"))
    result = poller.poll_rss_once()
    # the production item, then the (missing) version 1 of it - consumption/transmission items are never fetched
    assert source.get_calls == [("0548e3c6-de2e-4083-a131-c7e984ab5875", 2),
                                ("0548e3c6-de2e-4083-a131-c7e984ab5875", 1)] and result.n_skipped == 5
    assert [(m.event_id, m.channel) for m in result.messages] == [
        ("nordpool:0548e3c6-de2e-4083-a131-c7e984ab5875@2", "nordpool_rss")]
    assert poller.poll_rss_once().messages == () and len(source.get_calls) == 2


class FakeEex:
    fmt = "json"

    def __init__(self, records: Mapping[str, list[dict[str, Any]]]) -> None:
        self.records = records
        self.calls: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
        self.failing: set[str] = set()

    def get_events(self, *, country: str, update_start: pd.Timestamp,
                   update_end: pd.Timestamp) -> tuple[bytes, pd.Timestamp]:
        self.calls.append((country, update_start, update_end))
        if country in self.failing:
            raise c.PrimaryFetchError(f"{country} down")
        return json.dumps({"rows": self.records.get(country, [])}).encode(), ts("2022-05-05T06:00Z")


def test_eex_poller_watermarks_per_country() -> None:
    source = FakeEex({"NL": [eex_record()]})
    now = Now("2022-05-05T06:00Z")
    poller = c.EexPoller(source, ("NL", "DE"), now=now)
    source.failing = {"DE"}
    result = poller.poll_once()
    assert [m.event_id for m in result.messages] == ["eex:0000OSPRFL2022-05-05#5485@2"] and set(result.failures) == {"DE"}
    assert poller.watermarks == {"NL": now.t}
    now.t = ts("2022-05-05T06:01Z")
    source.failing = set()
    again = poller.poll_once()
    assert again.messages == () and again.n_duplicates == 1
    starts = {country: start for country, start, _ in source.calls[-2:]}
    assert starts == {"NL": ts("2022-05-05T05:50Z"), "DE": ts("2022-05-05T00:01Z")}
    with pytest.raises(ValueError):
        c.EexPoller(source, ())


def test_backfill_halves_an_overflowing_window_and_attaches_first_publications() -> None:
    raws = [np_raw(n) for n in ("07b66bd4_v1", "07b66bd4_v2", "6277331e_v6", "35cbfc92_v1", "8784de6c_v1",
                                "8784de6c_v2")]
    spec = dataclasses.replace(c.SPEC, page_size=2, max_pages=2)  # a window may hold at most 3 versions
    source = FakeNordPool(raws)
    outcome = c.backfill_nordpool(source, ts("2026-08-24T00:00Z"), ts("2026-09-23T00:00Z"), spec=spec,
                                  window=pd.Timedelta(days=30), min_window=pd.Timedelta(minutes=1))
    assert [(m.message_id[:8], m.version) for m in outcome.messages] == [
        ("35cbfc92", 1), ("6277331e", 6), ("07b66bd4", 1), ("07b66bd4", 2), ("8784de6c", 1)]  # v2 is after the end
    assert all(m.channel == "nordpool_api_backfill" for m in outcome.messages)
    assert outcome.messages[3].first_publication_timestamp_primary == ts("2026-09-09T16:53:53.306877Z")
    assert len(source.list_calls) > 2  # the 30-day window was split
    with pytest.raises(ValueError):
        c.backfill_nordpool(source, ts("2026-09-23"), ts("2026-09-22"))

    class InclusiveStop(FakeNordPool):
        """The API's stop bound is not documented: a source that ignores it must not leak versions past ``end``."""

        def list_messages(self, **kwargs: Any) -> tuple[bytes, pd.Timestamp]:
            return super().list_messages(**{**kwargs, "publication_stop": None})

    sloppy = c.backfill_nordpool(InclusiveStop(raws), ts("2026-09-01T00:00Z"), ts("2026-09-23T00:00Z"),
                                 window=pd.Timedelta(days=30))
    assert max(m.publication_timestamp_primary for m in sloppy.messages) < ts("2026-09-23T00:00Z")
    assert "nordpool:8784de6c-6f8d-4d94-8269-7286a4b730c8@2" not in {m.event_id for m in sloppy.messages}
    assert "nordpool:35cbfc92-205f-4165-97d4-acf326b79852@1" not in {m.event_id for m in sloppy.messages}


# ---------------------------------------------------------------------------------------------------------------------
# Message log
# ---------------------------------------------------------------------------------------------------------------------
def test_jsonl_round_trip_and_corruption(tmp_path: Path) -> None:
    messages = all_np_messages() + [c.parse_eex_record(eex_record())]
    path = tmp_path / "log.jsonl"
    assert c.append_messages_jsonl(path, messages) == len(messages)
    assert c.read_messages_jsonl(path) == messages
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"schema_version": 1, "event_id": "trunc')
    assert c.read_messages_jsonl(path) == messages  # truncated last line skipped
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0], "{broken", *lines[1:-1]]) + "\n", encoding="utf-8")
    with pytest.raises(c.PrimaryDataError, match="Zeile 2"):
        c.read_messages_jsonl(path)
    record = messages[0].to_record()
    with pytest.raises(c.PrimaryDataError):
        c.PrimaryUmmMessage.from_record({**record, "schema_version": 2})
    with pytest.raises(c.PrimaryDataError):
        c.PrimaryUmmMessage.from_record({**record, "event_id": "nordpool:x@9"})
    assert c.read_messages_jsonl(tmp_path / "missing.jsonl") == []
    assert c.default_primary_log("nordpool").name == "primary_umm_nordpool.jsonl"
    full = tmp_path / "backfill" / "full.jsonl"
    assert c.write_messages_jsonl(full, messages) == len(messages)
    assert c.write_messages_jsonl(full, messages[:2]) == 2  # a backfill file is rewritten, never appended
    assert c.read_messages_jsonl(full) == messages[:2]


def test_dedupe_keeps_the_earliest_receipt() -> None:
    late = np_message("07b66bd4_v1", fetched=ts("2026-09-09T18:00Z"))
    early = np_message("07b66bd4_v1", fetched=ts("2026-09-09T17:00Z"))
    assert c.dedupe_messages([late, early]) == [early]


def test_run_loop_buffers_failed_writes_and_stops_blocked_feeds(tmp_path: Path) -> None:
    message = np_message("07b66bd4_v1")
    result = c.PrimaryPollResult("nordpool", FETCHED, (message,), 0, (), {})
    log = tmp_path / "ro" / "log.jsonl"
    log.parent.mkdir()
    log.mkdir()  # a directory - the append fails, the message stays buffered
    assert c.run_primary_loop([("nordpool", lambda: result, log)], max_iterations=1, sleep=lambda s: None) == \
        c.EXIT_PARTIAL

    def blocked() -> c.PrimaryPollResult:
        raise c.PrimaryAuthError("403")

    assert c.run_primary_loop([("eex", blocked, tmp_path / "x.jsonl")], max_iterations=3, sleep=lambda s: None) == \
        c.EXIT_AUTH
    good = tmp_path / "good.jsonl"
    assert c.run_primary_loop([("eex", blocked, tmp_path / "x.jsonl"), ("nordpool", lambda: result, good)],
                              max_iterations=2, sleep=lambda s: None) == c.EXIT_OK
    assert len(c.read_messages_jsonl(good)) == 2


# ---------------------------------------------------------------------------------------------------------------------
# Latency detector - real TP messages against the real Nord Pool versions
# ---------------------------------------------------------------------------------------------------------------------
EXPECTED_MATCHES = {
    # TP unit, revision → (Nord Pool message, version, TP stamp, primary stamp of the matched version, version 1 stamp)
    ("Alholmens B2", 1): ("35cbfc92", 1, "2026-08-24T06:15:51Z", "2026-08-24T06:15:48.997943Z", "2026-08-24T06:15:48.997943Z"),
    ("Olkiluoto 3 B3", 6): ("6277331e", 6, "2026-09-09T16:58:34Z", "2026-09-09T16:53:42.635758Z", None),
    ("Olkiluoto 3 B3", 2): ("07b66bd4", 2, "2026-09-09T20:30:01Z", "2026-09-09T16:54:53.787929Z", "2026-09-09T16:53:53.306877Z"),
    ("Vuosaari VuB4", 1): ("d4be7919", 1, "2026-09-17T08:24:46Z", "2026-09-17T08:19:45.621435Z", "2026-09-17T08:19:45.621435Z"),
    ("Vuosaari VuB6", 1): ("c1ade2ee", 2, "2026-09-20T08:28:54Z", "2026-09-20T08:18:03.508049Z", "2026-09-17T08:24:26.493152Z"),
    ("Vuosaari VuB5", 2): ("304c2548", 2, "2026-09-20T17:06:24Z", "2026-09-20T17:06:18.741897Z", "2026-09-20T08:20:39.720906Z"),
    ("Vuosaari VuB4", 2): ("8784de6c", 2, "2026-09-23T06:19:44Z", "2026-09-23T06:11:39.648872Z", "2026-09-22T19:19:41.149386Z"),
}


def test_real_tp_messages_against_nord_pool() -> None:
    matches = ld.match_tp_to_primary(tp_events(), all_np_messages())
    assert len(matches) == 7 and set(matches["match_level"]) == {"exact"}
    assert set(matches["unit_match"]) == {"generation_unit"} and matches["tp_stamp_credible"].all()
    for row in matches.itertuples(index=False):
        message, version, tp_stamp, primary_stamp, first = EXPECTED_MATCHES[(row.tp_unit_name, row.tp_revision)]
        assert (row.primary_message_id[:8], row.primary_version) == (message, version), row.tp_unit_name
        assert row.tp_published_utc == ts(tp_stamp) and row.primary_published_utc == ts(primary_stamp)
        assert row.delta_latency_s == pytest.approx((ts(tp_stamp) - ts(primary_stamp)).total_seconds(), abs=1e-6)
        if first is None:
            assert math.isnan(row.delta_first_disclosure_s) and "first_version_unknown" in row.flags
        else:
            assert row.delta_first_disclosure_s == pytest.approx((ts(tp_stamp) - ts(first)).total_seconds(), abs=1e-6)
        assert math.isnan(row.delta_fetched_s)  # backfill on both sides: no measured arrival
    deltas = sorted(matches["delta_latency_s"])
    assert deltas[0] == pytest.approx(2.002057) and deltas[-1] == pytest.approx(12907.212071)


def test_sibling_generation_unit_never_matches() -> None:
    """Vuosaari B4, B5 and B6 share one production unit: without the B4 message, B4 must not match B6's message."""
    primary = [m for m in all_np_messages() if not m.message_id.startswith("d4be7919")]
    row = ld.match_tp_to_primary(tp_events(), primary).set_index(["tp_unit_name", "tp_revision"]).loc[
        ("Vuosaari VuB4", 1)]
    assert row["match_level"] == "none" and row["reason"] == "no_candidate_in_window"
    assert row["primary_message_id"] is None or pd.isna(row["primary_message_id"])


def test_latency_summary_on_the_real_sample() -> None:
    matches = ld.match_tp_to_primary(tp_events(), all_np_messages())
    summary = ld.latency_summary(matches).set_index(["subset", "primary_source"])
    pooled = summary.loc[("all_revisions", "*")]
    assert pooled["n"] == 7 and pooled["p50_s"] == pytest.approx(300.378565)
    assert pooled["share_tp_first"] == 0 and pooled["share_gt_3600s"] == pytest.approx(1 / 7)
    first = summary.loc[("tp_revision_1", "*")]
    assert first["n"] == 3 and first["p50_s"] == pytest.approx(300.378565)
    assert ld.match_funnel(matches) == {"level_exact": 7, "tp_messages": 7, "credible_tp_stamp": 7}


def test_later_primary_versions_never_change_a_match() -> None:
    """No look-ahead: versions published after τ_TP + lead are invisible to a TP message, whatever their content."""
    base = ld.match_tp_to_primary(tp_events(), all_np_messages())
    late: list[c.PrimaryUmmMessage] = []
    for m in all_np_messages():
        for k in range(1, 4):
            shifted = dataclasses.replace(m, version=m.version + 10 * k, first_publication_timestamp_primary=None,
                                          publication_timestamp_primary=pd.Timestamp("2026-12-01", tz="UTC")
                                          + pd.Timedelta(hours=k))
            late.append(shifted)
    again = ld.match_tp_to_primary(tp_events(), all_np_messages() + late)
    pd.testing.assert_frame_equal(base, again)


# ---------------------------------------------------------------------------------------------------------------------
# Latency detector - matching rules on synthetic messages
# ---------------------------------------------------------------------------------------------------------------------
GU, PU = "17W100P100P01679", "17W100P100P0337A"


def tp_event(*, start: str = "2026-01-10T04:05Z", end: str = "2026-01-10T04:30Z", available: float = 40.0,
             nominal: float = 425.0, published: str = "2026-01-10T04:04:18Z", revision: int = 1,
             status: EventStatus = EventStatus.NEW, business_type: str = "A54", unit: str | None = GU,
             fetched: str | None = None) -> UmmEvent:
    return UmmEvent(
        document_mrid="tpdoc", revision_number=revision, series_mrid="1", document_type="A80",
        timestamp_published=ts(published), fetched_at_utc=None if fetched is None else ts(fetched),
        doc_status="A09" if status is EventStatus.CANCELLED else "A05", event_status=status,
        business_type=business_type, bidding_zone="FR", bidding_zone_eic="10YFR-RTE------C", psr_type="B04",
        plant_type="gas", unit_eic=unit, unit_name="COMBIGOLFE CCG", production_unit_eic=PU,
        production_unit_name="COMBIGOLFE", location=None, nominal_mw=nominal, outage_start_utc=ts(start),
        outage_end_utc=ts(end), availability=(AvailabilityInterval(ts(start), ts(end), available),),
        capacity_unavailable_mw=nominal - available)


def primary_msg(*, version: int = 1, published: str = "2026-01-10T04:03:25.619437Z",
                periods: Sequence[tuple[str, str, float]] = (("2026-01-10T04:05Z", "2026-01-10T04:29Z", 40.0),),
                installed: float = 444.0, level: str = "production_unit", eic: str = PU, utype: str = "unplanned",
                status: str = "active", message_id: str = "88df949b-eb43-430b-8f32-c0a9660a2edc",
                channel: str = c.CHANNEL_NORDPOOL_BACKFILL, fetched: str | None = None) -> c.PrimaryUmmMessage:
    unit = c.PrimaryUnit(
        unit_level=level, eic=eic, name="COMBIGOLFE", production_unit_eic=PU if level != "unit" else None,
        production_unit_name="COMBIGOLFE", area_eic="10YFR-RTE------C", area_name="FR", country=None,
        bidding_zone="FR", fuel_code="4", psr_type="B04", installed_mw=installed,
        periods=tuple(c.CapacityPeriod(ts(a), ts(b), installed - av, av) for a, b, av in periods))
    return c.PrimaryUmmMessage(
        source="nordpool", channel=channel, message_id=message_id, version=version,
        publication_timestamp_primary=ts(published),
        first_publication_timestamp_primary=ts(published) if version == 1 else None,
        fetched_at_utc=None if fetched is None else ts(fetched), message_type="production",
        unavailability_type=utype, event_status=status, units=(unit,), publisher_name="Electrabel SA")


def one(tp: UmmEvent, primary: Sequence[c.PrimaryUmmMessage], **kwargs: Any) -> pd.Series:
    frame = ld.match_tp_to_primary([tp], primary, **kwargs)
    assert len(frame) == 1
    return frame.iloc[0]


def test_available_profile_decides_when_installed_capacities_differ() -> None:
    """Combigolfe 2025-11-26: TP nominalP 425 MW (generation unit), Nord Pool 444 MW (production unit), both 40 MW
    available - the unavailable MW differ (385 vs. 404), the content is the same."""
    row = one(tp_event(), [primary_msg()])
    assert (row["match_level"], row["unit_match"]) == ("exact", "production_unit")
    assert row["delta_latency_s"] == pytest.approx(52.380563)
    assert ld.content_level(tp_event(), primary_msg().units[0]) == "exact"


@pytest.mark.parametrize(("kwargs", "level"), [
    ({"end": "2026-01-10T04:30Z"}, "exact"),                       # 04:29 vs 04:30: within the 60 s tolerance
    ({"end": "2026-01-10T04:31Z"}, "start_peak"),                  # 2 min: the end differs
    ({"end": "2026-01-10T05:30Z"}, "start_peak"),
    ({"start": "2026-01-10T04:00Z"}, "overlap"),
    ({"start": "2026-01-10T06:00Z", "end": "2026-01-10T07:00Z"}, "none"),
    ({"available": 60.0, "nominal": 464.0}, "exact"),              # unavailable profile equal (404 MW)
    ({"available": 100.0}, "overlap"),
])
def test_content_levels(kwargs: dict[str, Any], level: str) -> None:
    assert ld.content_level(tp_event(**kwargs), primary_msg().units[0]) == level


def test_one_minute_breakpoint_differences_never_decide() -> None:
    p = primary_msg(periods=(("2026-01-10T04:05Z", "2026-01-10T04:14Z", 0.0),
                             ("2026-01-10T04:14Z", "2026-01-10T04:29Z", 40.0)))
    tp = tp_event()
    tp = dataclasses.replace(tp, availability=(AvailabilityInterval(ts("2026-01-10T04:05Z"), ts("2026-01-10T04:15Z"), 0.0),
                                               AvailabilityInterval(ts("2026-01-10T04:15Z"), ts("2026-01-10T04:30Z"),
                                                                    40.0)))
    assert ld.content_level(tp, p.units[0]) == "exact"
    tp_shifted = dataclasses.replace(tp, availability=(
        AvailabilityInterval(ts("2026-01-10T04:05Z"), ts("2026-01-10T04:20Z"), 0.0),
        AvailabilityInterval(ts("2026-01-10T04:20Z"), ts("2026-01-10T04:30Z"), 40.0)))
    assert ld.content_level(tp_shifted, p.units[0]) == "start_peak"
    # a profile gap on one side is a difference, not "no information"
    gap = primary_msg(periods=(("2026-01-10T04:05Z", "2026-01-10T04:10Z", 40.0),
                               ("2026-01-10T04:20Z", "2026-01-10T04:29Z", 40.0)))
    assert ld.content_level(tp_event(), gap.units[0]) == "start_peak"
    assert not ld.profiles_equal((), ld.tp_available_profile(tp_event()))


def test_version_run_walk() -> None:
    a = (("2026-01-10T04:05Z", "2026-01-10T04:29Z", 40.0),)
    b = (("2026-01-10T04:05Z", "2026-01-10T05:29Z", 40.0),)
    versions = [primary_msg(version=1, published="2026-01-10T03:00Z", periods=a),
                primary_msg(version=2, published="2026-01-10T03:10Z", periods=a),
                primary_msg(version=3, published="2026-01-10T03:20Z", periods=b),
                primary_msg(version=4, published="2026-01-10T03:30Z", periods=a)]
    row = one(tp_event(), versions)
    assert row["primary_version"] == 4 and row["delta_first_disclosure_s"] == pytest.approx(3858.0)
    row = one(tp_event(), versions[:2])
    assert row["primary_version"] == 1 and row["delta_latency_s"] == pytest.approx(3858.0)
    row = one(tp_event(), [versions[0], versions[3]])
    assert row["primary_version"] == 4 and "version_gap" in row["flags"]


def test_type_status_window_and_unit_rules() -> None:
    assert one(tp_event(), [primary_msg(utype="planned")])["reason"] == "type_or_status_mismatch"
    assert one(tp_event(status=EventStatus.CANCELLED), [primary_msg()])["reason"] == "type_or_status_mismatch"
    assert one(tp_event(status=EventStatus.CANCELLED), [primary_msg(status="dismissed")])["match_level"] == "exact"
    early = primary_msg(published="2025-12-01T00:00Z")
    assert one(tp_event(), [early])["reason"] == "no_candidate_in_window"
    late = primary_msg(published="2026-01-11T04:04:19Z")
    assert one(tp_event(), [late])["reason"] == "no_candidate_in_window"
    assert one(tp_event(), [primary_msg(eic="17W100P100P0999X", level="generation_unit")])["reason"] == \
        "no_unit_in_primary"
    # the TP names a generation unit and the primary another generation unit of the same production unit → no match
    sibling = primary_msg(level="generation_unit", eic="17W100P100P0168X")
    assert one(tp_event(), [sibling])["reason"] == "no_unit_in_primary"
    # … but a TP message without a generation unit matches it through the production unit
    assert one(tp_event(unit=None), [sibling])["unit_match"] == "production_unit"
    eex_like = primary_msg(level="unit", eic=PU)
    assert one(tp_event(), [eex_like])["unit_match"] == "production_unit"


def test_tp_first_resolution_credibility_and_fetched_delta() -> None:
    row = one(tp_event(published="2026-01-10T04:03:00Z"), [primary_msg(published="2026-01-10T04:03:25Z")])
    assert row["delta_latency_s"] == -25 and "tp_first" in row["flags"]
    row = one(tp_event(published="2026-01-10T04:03:26Z"), [primary_msg(published="2026-01-10T04:03:25.4Z")])
    assert "within_tp_resolution" in row["flags"]
    old = one(tp_event(published="2025-10-07T04:04:18Z", start="2025-10-07T04:05Z", end="2025-10-07T04:30Z"),
              [primary_msg(published="2025-10-07T04:03:25Z", periods=(("2025-10-07T04:05Z", "2025-10-07T04:29Z",
                                                                        40.0),))])
    assert not old["tp_stamp_credible"] and "tp_stamp_not_credible" in old["flags"]
    frame = ld.match_tp_to_primary([tp_event(published="2025-10-07T04:04:18Z", start="2025-10-07T04:05Z",
                                             end="2025-10-07T04:30Z")],
                                   [primary_msg(published="2025-10-07T04:03:25Z",
                                                periods=(("2025-10-07T04:05Z", "2025-10-07T04:29Z", 40.0),))])
    assert ld.latency_summary(frame).set_index(["subset", "primary_source"]).loc[("all_revisions", "*"), "n"] == 0
    live_tp = tp_event(fetched="2026-01-10T04:05:00Z")
    live = primary_msg(channel=c.CHANNEL_NORDPOOL_API, fetched="2026-01-10T04:03:40Z")
    assert one(live_tp, [live], tp_fetched_is_live=True)["delta_fetched_s"] == 80
    assert math.isnan(one(live_tp, [live])["delta_fetched_s"])
    backfill = primary_msg(fetched="2026-01-10T04:03:40Z")
    assert math.isnan(one(live_tp, [backfill], tp_fetched_is_live=True)["delta_fetched_s"])


def test_multiple_primary_messages_earliest_wins() -> None:
    a = primary_msg(message_id="aaaaaaaa-0000-0000-0000-000000000000", published="2026-01-10T04:03:30Z")
    b = primary_msg(message_id="bbbbbbbb-0000-0000-0000-000000000000", published="2026-01-10T04:02:00Z")
    row = one(tp_event(), [a, b])
    assert row["primary_message_id"].startswith("bbbbbbbb") and "multiple_primary_messages" in row["flags"]
    assert row["n_primary_messages"] == 2


# ---------------------------------------------------------------------------------------------------------------------
# Exposure integration (frozen registry + mapper)
# ---------------------------------------------------------------------------------------------------------------------
def test_ol3_trip_maps_to_a_fortum_victim_at_the_primary_stamp() -> None:
    frame = ld.primary_exposure_hypotheses(all_np_messages(), em.default_load_reference())
    rows = frame.set_index("event_id")
    trip = rows.loc["nordpool:07b66bd4-95ca-4ea7-89cb-10499f42190f/44W-T-YV-100007Q@1"]
    assert (trip["status"], trip["plant_id"], trip["zone"], trip["role"], trip["ticker"]) == (
        "mapped", "fi_olkiluoto_3", "FI", "direct_victim", "FORTUM.HE")
    assert trip["direction"] == -1 and trip["share"] == pytest.approx(0.25) and trip["attributable_mw"] == 400
    assert trip["as_of_utc"] == ts("2026-09-09T16:53:53.306877Z") == trip["publication_timestamp_primary"]
    assert rows.loc["nordpool:07b66bd4-95ca-4ea7-89cb-10499f42190f/44W-T-YV-100007Q@2", "status"] == \
        "shock_not_positive"  # v2 only moves the end: ΔMW = 0
    assert rows.loc["nordpool:9084c5c8-319f-4e33-aa4c-705a5e45862a/44W-T-YV-0000018@1", "status"] == "not_unplanned"
    assert rows.loc["nordpool:35cbfc92-205f-4165-97d4-acf326b79852/44W-T-YT-100021D@1", "status"] == \
        "unit_not_registered"
    assert rows.loc["nordpool:6277331e-d0a8-4689-ac74-ebcea041c121/44W-T-YV-100007Q@6", "status"] == \
        "shock_not_positive"  # predecessor v5 not in the data → ΔMW unknown → nothing mapped
    fetched = ld.primary_exposure_hypotheses(all_np_messages(), em.default_load_reference(), basis="fetched")
    assert set(fetched.loc[fetched["ticker"] == "FORTUM.HE", "as_of_utc"]) == {FETCHED}


def test_hypotheses_are_annotated_with_the_tp_lead() -> None:
    messages = all_np_messages()
    hyp = ld.annotate_hypotheses_with_tp(ld.primary_exposure_hypotheses(messages, em.default_load_reference()),
                                         ld.match_tp_to_primary(tp_events(), messages))
    trip = hyp[hyp["ticker"] == "FORTUM.HE"].iloc[0]
    assert trip["tp_first_seen_utc"] == ts("2026-09-09T20:30:01Z")
    assert trip["lead_over_tp_s"] == pytest.approx(12967.693123)


def test_production_unit_message_maps_through_the_registry() -> None:
    """An Electrabel-style production-unit message (Doel 4) resolves to the plant and its owners at τ."""
    unit = c.PrimaryUnit(
        unit_level="production_unit", eic="22WDOELX40000793", name="DOEL 4", production_unit_eic="22WDOELX40000793",
        production_unit_name="DOEL 4", area_eic="10YBE----------2", area_name="BE", country=None, bidding_zone="BE",
        fuel_code="14", psr_type="B14", installed_mw=1038.0,
        periods=(c.CapacityPeriod(ts("2026-03-01T10:00Z"), ts("2026-03-02T10:00Z"), 1038.0, 0.0),))
    message = c.PrimaryUmmMessage(
        source="nordpool", channel=c.CHANNEL_OFFLINE, message_id="d0e14000-0000-0000-0000-000000000000", version=1,
        publication_timestamp_primary=ts("2026-03-01T10:05Z"), first_publication_timestamp_primary=ts("2026-03-01T10:05Z"),
        fetched_at_utc=None, message_type="production", unavailability_type="unplanned", event_status="active",
        units=(unit,))
    frame = ld.primary_exposure_hypotheses([message], em.default_load_reference())
    victims = frame[frame["role"] == "direct_victim"]
    expected = reg.ticker_exposures(reg.get_plant("be_doel_3_4"), ts("2026-03-01T10:05Z"))
    assert set(victims["ticker"]) == set(expected) == {"ENGI.PA"}
    assert victims.iloc[0]["share"] == pytest.approx(expected["ENGI.PA"].share)
    assert victims.iloc[0]["matched_by"] == "production_unit"


def test_empty_inputs() -> None:
    assert ld.primary_exposure_hypotheses([], em.default_load_reference()).empty
    assert ld.match_tp_to_primary([], []).empty


# ---------------------------------------------------------------------------------------------------------------------
# CLI and source guards
# ---------------------------------------------------------------------------------------------------------------------
def test_cli_spec_parse_and_latency_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert c.main(["--spec"]) == 0 and FROZEN_CLIENT_SPEC_SHA256 in capsys.readouterr().out
    assert c.main(["--parse", str(NP / "nordpool_listing_2026-09-09T16.json")]) == 0
    assert '"messages": 6' in capsys.readouterr().out
    assert c.main(["--parse", str(NP / "nordpool_rss_head6_2026-10-01T0732Z.xml"), "--format", "rss"]) == 0
    assert c.main(["--parse", str(EEX / "eex_userguide_v008_nonusability_row.xml"), "--format", "eex-xml"]) == 0
    capsys.readouterr()
    assert ld.main(["--verify-spec"]) == 0 and FROZEN_LATENCY_SPEC_SHA256 in capsys.readouterr().out
    primary_log = tmp_path / "primary.jsonl"
    c.append_messages_jsonl(primary_log, all_np_messages())
    out, summary = tmp_path / "m.csv", tmp_path / "s.json"
    assert ld.main(["--tp", str(TP_FIXTURE), "--primary", str(primary_log), "--out", str(out),
                    "--summary-json", str(summary)]) == 0
    assert len(pd.read_csv(out)) == 7
    report = json.loads(summary.read_text(encoding="utf-8"))
    assert report["spec"]["sha256"] == FROZEN_LATENCY_SPEC_SHA256 and report["funnel"]["level_exact"] == 7


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("module", ["src/data/eex_direct_remit_client.py", "src/features/remit_latency_detector.py"])
def test_no_price_contact_no_broad_except_no_secrets(module: str) -> None:
    path = ROOT / module
    imports = _imports(path)
    forbidden = {"yfinance", "src.data.intraday_fetcher", "src.data.daily_fetcher", "src.data.benchmark_fetcher",
                 "src.data.commodity_fetcher", "src.data.futures_fetcher", "src.analysis.remit_event_study",
                 "src.data_fetchers.market_data"}
    assert not imports & forbidden
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, f"{module}:{node.lineno}: nacktes except"
            names = {n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)}
            assert not names & {"Exception", "BaseException"}, f"{module}:{node.lineno}: breites except"
    getenv = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "getenv"]
    assert all(isinstance(n.args[0], ast.Name) and n.args[0].id in {"EEX_USER_ENV", "EEX_PASSWORD_ENV"}
               for n in getenv)  # credentials only from the environment, never a literal
