"""ENTSO-E day-ahead fetcher (src/data/entsoe_fetcher.py) and the ticker → zone mapping (src/data/power_zone_mapping.py).

Offline only: every API answer is synthetic XML shaped like the live A44 documents inspected on 2026-09-27
(namespaced Publication/Acknowledgement documents, curve type A03, SDAC sequence 1 next to a local 15-min auction
with sequence 2 in DE-LU, 15-min MTUs from delivery day 2025-10-01).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests

from src.data import entsoe_fetcher as ef
from src.data import power_zone_mapping as pzm
from src.data.daily_universe import EU_UTILITY_UNIVERSE

DE_LU = "10Y1001A1001A82H"
DE_AT_LU = "10Y1001A1001A63L"
ES = "10YES-REE------0"
TOKEN = "secret-token-123"
NO_DATA = "No matching data found for Data item ENERGY_PRICES [12.1.D] and interval."


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic A44 documents
# ---------------------------------------------------------------------------------------------------------------------
def _z(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ")


def _series(start: pd.Timestamp, end: pd.Timestamp, resolution: str, points: Iterable[tuple[int, float]], *,
            eic: str = DE_LU, curve: str = "A03", sequence: int | None = None, contract: str | None = "A01",
            currency: str = "EUR", unit: str = "MWH") -> str:
    seq = ("" if sequence is None else
           f"<classificationSequence_AttributeInstanceComponent.position>{sequence}"
           f"</classificationSequence_AttributeInstanceComponent.position>")
    contract_xml = "" if contract is None else f"<contract_MarketAgreement.type>{contract}</contract_MarketAgreement.type>"
    pts = "".join(f"<Point><position>{p}</position><price.amount>{v}</price.amount></Point>" for p, v in points)
    return (f"<TimeSeries><mRID>1</mRID><auction.type>A01</auction.type><businessType>A62</businessType>"
            f"<in_Domain.mRID codingScheme=\"A01\">{eic}</in_Domain.mRID>"
            f"<out_Domain.mRID codingScheme=\"A01\">{eic}</out_Domain.mRID>{contract_xml}"
            f"<currency_Unit.name>{currency}</currency_Unit.name><price_Measure_Unit.name>{unit}</price_Measure_Unit.name>"
            f"{seq}<curveType>{curve}</curveType><Period><timeInterval><start>{_z(start)}</start><end>{_z(end)}</end>"
            f"</timeInterval><resolution>{resolution}</resolution>{pts}</Period></TimeSeries>")


def _doc(series: Sequence[str], doc_type: str = "A44") -> str:
    return ('<?xml version="1.0" encoding="utf-8"?>'
            '<Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3">'
            f"<mRID>x</mRID><type>{doc_type}</type><createdDateTime>2026-09-27T11:24:06Z</createdDateTime>"
            + "".join(series) + "</Publication_MarketDocument>")


def _ack(text: str = NO_DATA, code: str = "999") -> str:
    return ('<?xml version="1.0" encoding="UTF-8"?><Acknowledgement_MarketDocument '
            'xmlns="urn:iec62325.351:tc57wg16:451-1:acknowledgementdocument:7:0"><mRID>a</mRID>'
            f"<Reason><code>{code}</code><text>{text}</text></Reason></Acknowledgement_MarketDocument>")


def _day(day: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    return ef.delivery_day_start_utc(day), ef.delivery_day_start_utc(pd.Timestamp(day) + pd.Timedelta(days=1))


def _price(ts: pd.Timestamp) -> float:
    """Deterministic, varying price per quarter-hour."""
    return round(10.0 + (ts.value // 900_000_000_000) % 97 * 0.5, 2)


class FakeSource:
    """Serves one A01 TimeSeries per delivery day (60 min before the 15-min go-live, 15 min afterwards)."""

    def __init__(self, *, local_auction: bool = False, drop_hours: Iterable[str] = (),
                 no_data_before: pd.Timestamp | None = None) -> None:
        self.local_auction = local_auction
        self.drop_hours = {pd.Timestamp(h, tz="UTC") for h in drop_hours}
        self.no_data_before = no_data_before
        self.calls: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []

    def get_day_ahead_xml(self, eic: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> str:
        self.calls.append((eic, start_utc, end_utc))
        series: list[str] = []
        day = start_utc.tz_convert(ef.MARKET_TZ).tz_localize(None).normalize()
        while ef.delivery_day_start_utc(day) < end_utc:
            start, end = _day(str(day.date()))
            day += pd.Timedelta(days=1)
            if self.no_data_before is not None and start < self.no_data_before:
                continue
            res = 60 if start < ef.QUARTER_HOUR_MTU_GOLIVE_UTC else 15
            n = int((end - start) / pd.Timedelta(minutes=res))
            stamps = [start + pd.Timedelta(minutes=res * i) for i in range(n)]
            points = [(i + 1, _price(t)) for i, t in enumerate(stamps) if t.floor("h") not in self.drop_hours]
            series.append(_series(start, end, f"PT{res}M", points, eic=eic, curve="A01",
                                  sequence=1 if self.local_auction else None))
            if self.local_auction:
                series.append(_series(start, end, "PT15M", [(i + 1, 999.0) for i in range(n * res // 15)],
                                      eic=eic, curve="A01", sequence=2))
        return _doc(series) if series else _ack()


class FailingSource:
    def get_day_ahead_xml(self, eic: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> str:
        raise AssertionError("API must not be called")


# ---------------------------------------------------------------------------------------------------------------------
# power_zone_mapping
# ---------------------------------------------------------------------------------------------------------------------
def test_every_eur_sleeve_ticker_has_exactly_one_zone() -> None:
    mapped = [a.ticker for a in pzm.POWER_ZONE_ASSIGNMENTS]
    assert len(mapped) == len(set(mapped)) == 25
    assert set(mapped) == {m.ticker for m in EU_UTILITY_UNIVERSE}
    assert pzm.mapping_table()["zone"].isin(list(pzm.BIDDING_ZONES)).all()


@pytest.mark.parametrize("ticker,zone", [
    ("RWE.DE", "DE_LU"), ("EOAN.DE", "DE_LU"), ("IBE.MC", "ES"), ("ELE.MC", "ES"), ("NTGY.MC", "ES"),
    ("ENGI.PA", "FR"), ("ENEL.MI", "IT_NORD"), ("EDP.LS", "PT"),
])
def test_task_spec_assignments(ticker: str, zone: str) -> None:
    assert pzm.zone_for_ticker(ticker) == zone


def test_download_zones_cover_every_ticker_of_the_eur_sleeve() -> None:
    assert pzm.DOWNLOAD_ZONES[:5] == ("DE_LU", "ES", "FR", "IT_NORD", "PT")  # step 1: the five task zones
    assert pzm.DOWNLOAD_ZONES[5:] == ("AT", "BE", "FI", "IT_CSUD", "IT_SUD")  # step 2: the rest of the sleeve
    assert {pzm.resolve_zone(z).segments[-1].eic for z in pzm.DOWNLOAD_ZONES} == {
        DE_LU, ES, "10YFR-RTE------C", "10Y1001A1001A73I", "10YPT-REN------W", "10YAT-APG------L",
        "10YBE----------2", "10YFI-1--------U", "10Y1001A1001A71M", "10Y1001A1001A788"}
    assert set(pzm.required_zones()) == set(pzm.DOWNLOAD_ZONES)
    assert all(pzm.zone_for_ticker(m.ticker) in pzm.DOWNLOAD_ZONES for m in EU_UTILITY_UNIVERSE)


def test_eics_without_day_ahead_prices_are_never_used() -> None:
    used = {eic for zone in pzm.BIDDING_ZONES.values() for eic in zone.eics}
    assert not used & set(pzm.INVALID_DAY_AHEAD_EICS)
    assert {"10Y1001A1001A83F", "10YIT-GRTN-----B"} <= set(pzm.INVALID_DAY_AHEAD_EICS)
    with pytest.raises(ValueError, match="keine A44"):
        pzm.BiddingZone("X", "x", "DE", (pzm.ZoneSegment("10Y1001A1001A83F", "DE"),))


def test_de_lu_is_de_at_lu_until_the_2018_split() -> None:
    zone = pzm.resolve_zone("DE_LU")
    split = pzm.DE_AT_LU_SPLIT_UTC
    assert split == ef.delivery_day_start_utc("2018-10-01")
    assert zone.eic_at(split - pd.Timedelta(hours=1)) == DE_AT_LU
    assert zone.eic_at(split) == DE_LU
    assert pzm.resolve_zone("AT").eic_at(split - pd.Timedelta(hours=1)) == DE_AT_LU
    with pytest.raises(ValueError, match="lückenlos"):
        pzm.BiddingZone("X", "x", "DE", (pzm.ZoneSegment(DE_AT_LU, "a", None, split),
                                         pzm.ZoneSegment(DE_LU, "b", split + pd.Timedelta(hours=1), None)))


def test_aliases_are_explicit_and_unknown_zones_fail() -> None:
    assert pzm.resolve_zone("IT").key == pzm.resolve_zone("it_north").key == "IT_NORD"
    with pytest.raises(pzm.UnknownZoneError):
        pzm.resolve_zone("DE")
    with pytest.raises(pzm.UnknownZoneError):
        pzm.zone_for_ticker("ORSTED.CO")


def test_tickers_in_zone_and_required_zones() -> None:
    assert pzm.tickers_in_zone("DE_LU") == ("RWE.DE", "EOAN.DE")
    assert pzm.tickers_in_zone("ES", direct_exposure_only=True) == ("IBE.MC", "ELE.MC", "NTGY.MC", "EDPR.LS", "SLR.MC")
    assert set(pzm.required_zones()) <= set(pzm.DOWNLOAD_ZONES)
    assert "BE" in pzm.required_zones() and "BE" not in pzm.required_zones(direct_exposure_only=True)


def test_grid_operators_are_reference_only() -> None:
    for a in pzm.POWER_ZONE_ASSIGNMENTS:
        assert (a.exposure in (pzm.EXPOSURE_POWER_GRID, pzm.EXPOSURE_GAS_GRID)) == (not a.direct_price_exposure)
    with pytest.raises(ValueError, match="Netzbetreiber"):
        pzm.PowerZoneAssignment("X", "ES", pzm.EXPOSURE_POWER_GRID, "high", "")


# ---------------------------------------------------------------------------------------------------------------------
# Time helpers and batching
# ---------------------------------------------------------------------------------------------------------------------
def test_delivery_day_starts_at_cet_midnight() -> None:
    assert ef.delivery_day_start_utc("2014-01-01") == pd.Timestamp("2013-12-31 23:00", tz="UTC")
    assert ef.delivery_day_start_utc("2020-07-01") == pd.Timestamp("2020-06-30 22:00", tz="UTC")
    with pytest.raises(ValueError):
        ef.delivery_day_start_utc(pd.Timestamp("2020-07-01", tz="UTC"))
    with pytest.raises(ValueError):
        ef.delivery_window_utc("2020-01-02", "2020-01-01")


@pytest.mark.parametrize("day,hours", [("2024-03-31", 23), ("2024-10-27", 25), ("2024-01-15", 24)])
def test_publication_schedule_is_dst_aware(day: str, hours: int) -> None:
    start, end = _day(day)
    index = pd.date_range(start, end, freq="h", inclusive="left")
    assert len(index) == hours
    schedule = ef.publication_schedule(index)
    assert (schedule["delivery_day"] == pd.Timestamp(day)).all()
    previous = pd.Timestamp(day) - pd.Timedelta(days=1)
    assert (schedule["gate_closure_utc"] == (previous + pd.Timedelta(hours=12)).tz_localize(ef.MARKET_TZ)).all()
    published = (previous + pd.Timedelta(hours=13)).tz_localize(ef.MARKET_TZ)
    assert (schedule["published_by_utc"] == published).all()
    lead = (index - pd.DatetimeIndex(schedule["published_by_utc"])) / pd.Timedelta(hours=1)
    assert lead.min() == 11 and lead.max() == hours + 10


def test_plan_batches_are_yearly_disjoint_and_split_at_2018() -> None:
    batches = ef.plan_batches("DE_LU")
    start, end = ef.delivery_window_utc(ef.DEFAULT_FIRST_DAY, ef.DEFAULT_LAST_DAY)
    assert len(batches) == 13 + 1  # 2014-2026 + the 2018 segment split
    assert batches[0].start_utc == start and batches[-1].end_utc == end
    for left, right in zip(batches, batches[1:]):
        assert left.end_utc == right.start_utc
    assert all(b.end_utc - b.start_utc <= pd.Timedelta(days=366) for b in batches)
    for b in batches:
        for bound in (b.start_utc, b.end_utc):
            local = bound.tz_convert(ef.MARKET_TZ)
            assert local == local.normalize()
    split = [b for b in batches if b.start_utc.tz_convert(ef.MARKET_TZ).year == 2018]
    assert [(b.eic, b.end_utc) for b in split] == [(DE_AT_LU, pzm.DE_AT_LU_SPLIT_UTC),
                                                   (DE_LU, ef.delivery_day_start_utc("2019-01-01"))]
    assert len({b.cache_name for b in batches}) == len(batches)


def test_plan_batches_single_segment_zone() -> None:
    batches = ef.plan_batches("ES", "2014-01-01", "2026-09-25")
    assert len(batches) == 13 and {b.eic for b in batches} == {ES}
    assert batches[-1].end_utc == ef.delivery_day_start_utc("2026-09-26")


# ---------------------------------------------------------------------------------------------------------------------
# XML parser
# ---------------------------------------------------------------------------------------------------------------------
def test_parse_a01_hourly_day() -> None:
    start, end = _day("2024-01-02")
    parsed = ef.parse_day_ahead_document(
        _doc([_series(start, end, "PT60M", [(i, float(i)) for i in range(1, 25)], curve="A01")]), expected_eic=DE_LU)
    assert not parsed.no_data and len(parsed.points) == 24
    assert parsed.points["timestamp_utc"].iloc[0] == start and parsed.points["price"].iloc[-1] == 24.0
    assert parsed.report["periods_by_resolution_min"] == {"60": 1} and parsed.report["missing_positions"] == 0


def test_parse_a03_repeats_omitted_positions() -> None:
    """FR/IT before 2025-10-01: hourly SDAC prices published as 15-min A03 curve with positions 1, 5, 9, …"""
    start, end = _day("2025-09-30")
    points = [(1 + 4 * h, 50.0 + h) for h in range(24)]
    parsed = ef.parse_day_ahead_document(_doc([_series(start, end, "PT15M", points, eic="10YFR-RTE------C")]))
    assert len(parsed.points) == 96 and parsed.report["a03_repeated_positions"] == 72
    hourly, report = ef.aggregate_hourly(parsed.points)
    assert hourly["price"].tolist() == [50.0 + h for h in range(24)]
    assert (hourly["n_mtu"] == 4).all() and report["pre_golive_intrahour_variation_hours"] == 0


def test_parse_a03_never_invents_values_before_position_one() -> None:
    start, end = _day("2024-01-02")
    parsed = ef.parse_day_ahead_document(_doc([_series(start, end, "PT60M", [(3, 7.0), (5, 9.0)])]))
    assert parsed.points["price"].iloc[:2].isna().all()
    assert parsed.points["price"].iloc[2:5].tolist() == [7.0, 7.0, 9.0]
    assert parsed.report["missing_positions"] == 2


def test_parse_keeps_only_the_sdac_sequence() -> None:
    """DE-LU: sequence 1 = SDAC (hourly until 2025-09-30), sequence 2 = local 15-min auction with other prices."""
    start, end = _day("2024-01-02")
    doc = _doc([_series(start, end, "PT15M", [(i, 74.93) for i in range(1, 97)], sequence=2),
                _series(start, end, "PT60M", [(i, 30.59) for i in range(1, 25)], sequence=1)])
    parsed = ef.parse_day_ahead_document(doc, expected_eic=DE_LU)
    assert parsed.report["dropped_sequences"] == {"2": 1} and parsed.report["n_accepted"] == 1
    assert (parsed.points["price"] == 30.59).all() and (parsed.points["resolution_min"] == 60).all()


def test_parse_drops_non_day_ahead_contracts() -> None:
    start, end = _day("2024-06-20")
    doc = _doc([_series(start, end, "PT15M", [(1, 1.0)], contract="A07"),
                _series(start, end, "PT60M", [(1, 2.0)], contract=None)])
    parsed = ef.parse_day_ahead_document(doc)
    assert parsed.report["dropped_contract_types"] == {"A07": 1} and (parsed.points["price"] == 2.0).all()


def test_no_matching_data_acknowledgement_is_empty() -> None:
    parsed = ef.parse_day_ahead_document(_ack())
    assert parsed.no_data and parsed.points.empty


def test_other_acknowledgements_and_invalid_xml_raise() -> None:
    with pytest.raises(ef.EntsoeRequestError, match="exceeds"):
        ef.parse_day_ahead_document(_ack("The amount of requested data exceeds allowed limit."))
    with pytest.raises(ef.EntsoeRequestError, match="kein gültiges XML"):
        ef.parse_day_ahead_document("<html>maintenance")
    with pytest.raises(ef.EntsoeRequestError, match="Dokumenttyp"):
        ef.parse_day_ahead_document(_doc([], doc_type="A65"))


_S, _E = _day("2024-01-02")


@pytest.mark.parametrize("series,match", [
    (_series(_S, _E, "PT60M", [(1, 1.0)], currency="USD"), "Einheit"),
    (_series(_S, _E, "PT60M", [(25, 1.0)]), "außerhalb"),
    (_series(_S, _E, "PT60M", [(1, 1.0), (1, 2.0)]), "doppelt"),
    (_series(_S, _E + pd.Timedelta(minutes=30), "PT60M", [(1, 1.0)]), "Vielfaches"),
    (_series(_S, _E, "PT7M", [(1, 1.0)]), "teilt keine Stunde"),
    (_series(_S, _E, "P1D", [(1, 1.0)]), "Auflösung"),
    (_series(_S, _E, "PT60M", [(1, 1.0)], eic=ES), "angefragte EIC"),
    (_series(_S, _E, "PT60M", [(1, 1.0)], curve="A02"), "Kurventyp"),
])
def test_parser_rejects_structural_violations(series: str, match: str) -> None:
    with pytest.raises(ef.PowerPriceDataError, match=match):
        ef.parse_day_ahead_document(_doc([series]), expected_eic=DE_LU)


def test_parser_counts_periods_that_are_not_one_delivery_day() -> None:
    start = pd.Timestamp("2024-01-02 00:00", tz="UTC")  # UTC midnight, not CET midnight
    parsed = ef.parse_day_ahead_document(_doc([_series(start, start + pd.Timedelta(days=1), "PT60M", [(1, 1.0)])]))
    assert parsed.report["periods_not_one_delivery_day"] == 1


# ---------------------------------------------------------------------------------------------------------------------
# MTU → hourly
# ---------------------------------------------------------------------------------------------------------------------
def _points(rows: Sequence[tuple[str, float, int]]) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp_utc": pd.DatetimeIndex([pd.Timestamp(t, tz="UTC") for t, _, _ in rows]).as_unit("ns"),
        "price": [p for _, p, _ in rows], "resolution_min": np.array([r for _, _, r in rows], dtype=np.int16)})


def test_quarter_hours_are_averaged_after_the_golive() -> None:
    hourly, report = ef.aggregate_hourly(_points([
        ("2025-10-01 00:00", 102.6, 15), ("2025-10-01 00:15", 92.24, 15),
        ("2025-10-01 00:30", 86.03, 15), ("2025-10-01 00:45", 85.39, 15)]))
    assert hourly["price"].iloc[0] == pytest.approx(91.565)
    assert hourly["n_mtu"].iloc[0] == 4 and hourly["resolution_min"].iloc[0] == 15
    assert report["hours_by_resolution_min"] == {"15": 1}


def test_an_incomplete_hour_is_missing_not_a_partial_mean() -> None:
    hourly, report = ef.aggregate_hourly(_points([
        ("2025-10-01 00:00", 1.0, 15), ("2025-10-01 00:15", 2.0, 15), ("2025-10-01 00:30", np.nan, 15),
        ("2025-10-01 00:45", 4.0, 15), ("2025-10-01 01:00", 5.0, 60)]))
    assert list(hourly.index) == [pd.Timestamp("2025-10-01 01:00", tz="UTC")]
    assert report["incomplete_hours"] == 1


def test_conflicting_duplicates_become_missing_and_equal_ones_collapse() -> None:
    hourly, report = ef.aggregate_hourly(_points([
        ("2024-01-02 00:00", 10.0, 60), ("2024-01-02 00:00", 11.0, 60),
        ("2024-01-02 01:00", 12.0, 60), ("2024-01-02 01:00", 12.0, 60)]))
    assert report["conflicting_mtus"] == 1
    assert hourly["price"].to_dict() == {pd.Timestamp("2024-01-02 01:00", tz="UTC"): 12.0}


def test_the_sdac_resolution_wins_and_mismatches_are_counted() -> None:
    quarters = [(f"2024-01-02 00:{m:02d}", 74.93, 15) for m in (0, 15, 30, 45)]
    hourly, report = ef.aggregate_hourly(_points([("2024-01-02 00:00", 30.59, 60), *quarters]))
    assert hourly["price"].iloc[0] == 30.59 and hourly["resolution_min"].iloc[0] == 60
    assert report["resolution_mismatch_hours"] == 1


def test_varying_quarters_before_the_golive_are_flagged() -> None:
    rows = [("2024-01-02 00:00", 1.0, 15), ("2024-01-02 00:15", 1.0, 15), ("2024-01-02 00:30", 2.0, 15),
            ("2024-01-02 00:45", 2.0, 15)]
    _, report = ef.aggregate_hourly(_points(rows))
    assert report["pre_golive_intrahour_variation_hours"] == 1


# ---------------------------------------------------------------------------------------------------------------------
# Short-gap fill
# ---------------------------------------------------------------------------------------------------------------------
def _series_of(values: Sequence[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2024-01-02", periods=len(values), freq="h", tz="UTC"), dtype=float)


def test_interior_gaps_up_to_two_hours_are_filled_longer_ones_not_at_all() -> None:
    nan = np.nan
    price = _series_of([1, nan, 3, nan, nan, 6, nan, nan, nan, 10])
    filled, mask = ef.fill_short_gaps(price, np.zeros(len(price), dtype=np.int16))
    assert filled.tolist()[:6] == [1, 1, 3, 3, 3, 6]
    assert filled.iloc[6:9].isna().all() and filled.iloc[9] == 10
    assert mask.tolist() == [False, True, False, True, True, False, False, False, False, False]


def test_leading_and_trailing_gaps_are_not_filled() -> None:
    nan = np.nan
    filled, mask = ef.fill_short_gaps(_series_of([nan, 2, 3, nan]), np.zeros(4, dtype=np.int16))
    assert np.isnan(filled.iloc[0]) and np.isnan(filled.iloc[3]) and not mask.any()


def test_gaps_are_never_filled_across_an_eic_segment_boundary() -> None:
    nan = np.nan
    filled, mask = ef.fill_short_gaps(_series_of([1, 2, nan, 4, 5]), np.array([0, 0, 1, 1, 1], dtype=np.int16))
    assert np.isnan(filled.iloc[2]) and not mask.any()


# ---------------------------------------------------------------------------------------------------------------------
# Frame + validation
# ---------------------------------------------------------------------------------------------------------------------
def _frame(first_day: str = "2024-10-26", last_day: str = "2024-10-28", zone: str = "DE_LU") -> pd.DataFrame:
    dataset = ef.fetch_zone(zone, first_day, last_day, source=FakeSource(), raw_dir=None)
    return dataset.frame


def test_frame_schema_on_the_25_hour_day() -> None:
    frame = _frame()
    assert list(frame.columns) == list(ef.PRICE_COLUMNS) and frame.index.name == "timestamp_utc"
    assert str(frame.index.tz) == "UTC" and len(frame) == 24 + 25 + 24
    assert (frame["quality"] == "ok").all() and (frame["eic"] == DE_LU).all()
    assert frame.groupby("delivery_day").size().tolist() == [24, 25, 24]
    assert frame["n_mtu"].dtype == np.int16 and frame["resolution_min"].dtype == np.int16


def _corrupt(frame: pd.DataFrame, how: str) -> pd.DataFrame:
    bad = frame.copy()
    if how == "nan_ok":
        bad.iloc[5, bad.columns.get_loc("price_eur_mwh")] = np.nan
    elif how == "long_ffill":
        for i in (5, 6, 7):
            bad.iloc[i, bad.columns.get_loc("quality")] = "ffill"
        bad.iloc[5:8, bad.columns.get_loc("n_mtu")] = 0
        bad.iloc[5:8, bad.columns.get_loc("resolution_min")] = 0
        bad.iloc[5:8, bad.columns.get_loc("price_eur_mwh")] = bad["price_eur_mwh"].iloc[4]
    elif how == "ffill_not_previous":
        bad.iloc[5, bad.columns.get_loc("quality")] = "ffill"
        bad.iloc[5, bad.columns.get_loc("n_mtu")] = 0
        bad.iloc[5, bad.columns.get_loc("resolution_min")] = 0
        bad.iloc[5, bad.columns.get_loc("price_eur_mwh")] = bad["price_eur_mwh"].iloc[4] + 1.0
    elif how == "eic":
        bad["eic"] = DE_AT_LU
    elif how == "delivery_day":
        bad["delivery_day"] = bad["delivery_day"] + pd.Timedelta(days=1)
    elif how == "published_late":
        bad["published_by_utc"] = bad["published_by_utc"] + pd.Timedelta(days=1)
    elif how == "gap":
        bad = bad.drop(bad.index[10])
    elif how == "column":
        bad = bad.drop(columns="published_by_utc")
    elif how == "naive_index":
        bad.index = bad.index.tz_localize(None)
    return bad


@pytest.mark.parametrize("how,match", [
    ("nan_ok", "NaN-Preise"), ("long_ffill", "ffill-Lauf 3 h"), ("ffill_not_previous", "nicht der letzte Preis"),
    ("eic", "Segment-Register"), ("delivery_day", "delivery_day"), ("published_late", "published_by_utc"),
    ("gap", "Lücken"), ("column", "Spalten fehlen"), ("naive_index", "UTC"),
])
def test_validation_rejects_corruptions(how: str, match: str) -> None:
    frame = _frame()
    ef.validate_power_prices(frame, "DE_LU")
    with pytest.raises(ef.PowerPriceDataError, match=match):
        ef.validate_power_prices(_corrupt(frame, how), "DE_LU")


def test_out_of_bounds_prices_are_reported_not_changed() -> None:
    frame = _frame()
    frame.iloc[3, frame.columns.get_loc("price_eur_mwh")] = 4500.0
    report = ef.validate_power_prices(frame, "DE_LU")
    assert report["out_of_bounds_hours"] == 1 and report["price_max"] == 4500.0


def test_validation_rejects_data_retrieved_before_publication() -> None:
    frame = _frame()
    with pytest.raises(ef.PowerPriceDataError, match="abgerufen"):
        ef.validate_power_prices(frame, "DE_LU", fetched_at_utc=pd.Timestamp("2024-10-26 12:00", tz="UTC"))


# ---------------------------------------------------------------------------------------------------------------------
# HTTP client: token, parameters, retries, pacing
# ---------------------------------------------------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status_code: int = 200, text: str = "", headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}


class FakeSession:
    def __init__(self, outcomes: Sequence[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, str]] = []

    def get(self, url: str, *, params: dict[str, str], timeout: float) -> FakeResponse:
        self.calls.append({"url": url, **params})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _client(outcomes: Sequence[Any], **policy: Any) -> tuple[ef.EntsoeApiClient, FakeSession, FakeClock]:
    session, clock = FakeSession(outcomes), FakeClock()
    retry = ef.RetryPolicy(**{"max_attempts": 4, "base_delay_s": 2.0, "max_delay_s": 5.0, "min_interval_s": 0.0,
                              **policy})
    client = ef.EntsoeApiClient(TOKEN, session=session, retry=retry, sleep=clock.sleep, clock=clock)
    return client, session, clock


_WINDOW = (ef.delivery_day_start_utc("2024-01-01"), ef.delivery_day_start_utc("2025-01-01"))


def test_client_reads_the_token_only_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    with pytest.raises(ef.EntsoeAuthError, match="ENTSOE_API_KEY"):
        ef.EntsoeApiClient()
    monkeypatch.setenv("ENTSOE_API_KEY", TOKEN)
    session = FakeSession([FakeResponse(200, _doc([]))])
    ef.EntsoeApiClient(session=session).get_day_ahead_xml(DE_LU, *_WINDOW)
    assert session.calls[0]["securityToken"] == TOKEN


def test_client_request_parameters() -> None:
    client, session, _ = _client([FakeResponse(200, "<ok/>")])
    assert client.get_day_ahead_xml(DE_LU, *_WINDOW) == "<ok/>"
    call = session.calls[0]
    assert call["url"] == ef.API_URL
    assert {k: call[k] for k in ("documentType", "in_Domain", "out_Domain", "periodStart", "periodEnd",
                                 "contract_MarketAgreement.type")} == {
        "documentType": "A44", "in_Domain": DE_LU, "out_Domain": DE_LU, "periodStart": "202312312300",
        "periodEnd": "202412312300", "contract_MarketAgreement.type": "A01"}


def test_client_retries_server_errors_with_exponential_backoff() -> None:
    outcomes = [FakeResponse(503), FakeResponse(502), FakeResponse(504), FakeResponse(500), FakeResponse(200, "x")]
    client, session, clock = _client(outcomes, max_attempts=5, max_delay_s=100.0)
    assert client.get_day_ahead_xml(DE_LU, *_WINDOW) == "x"
    assert clock.sleeps == [2.0, 4.0, 8.0, 16.0]  # 2 · 2^(n-1)
    assert len(session.calls) == 5 == client.n_requests
    assert [ef.RetryPolicy(base_delay_s=2.0, max_delay_s=5.0).delay(n) for n in (1, 2, 3, 4)] == [2.0, 4.0, 5.0, 5.0]


def test_client_honours_retry_after_on_rate_limit() -> None:
    client, _, clock = _client([FakeResponse(429, headers={"Retry-After": "3"}), FakeResponse(200, "x")])
    client.get_day_ahead_xml(DE_LU, *_WINDOW)
    assert clock.sleeps == [3.0]


def test_client_gives_up_after_max_attempts_and_redacts_the_token(caplog: pytest.LogCaptureFixture) -> None:
    error = requests.ConnectionError(f"Max retries exceeded with url: /api?securityToken={TOKEN}&documentType=A44")
    client, session, clock = _client([error] * 4)
    with pytest.raises(ef.EntsoeFetchError) as excinfo:
        client.get_day_ahead_xml(DE_LU, *_WINDOW)
    assert "4 Versuchen" in str(excinfo.value) and TOKEN not in str(excinfo.value)
    assert TOKEN not in caplog.text and "***" in caplog.text
    assert clock.sleeps == [2.0, 4.0, 5.0] and len(session.calls) == 4


@pytest.mark.parametrize("status", [401, 403])
def test_client_does_not_retry_auth_errors(status: int) -> None:
    client, session, clock = _client([FakeResponse(status, "Unauthorized")])
    with pytest.raises(ef.EntsoeAuthError):
        client.get_day_ahead_xml(DE_LU, *_WINDOW)
    assert len(session.calls) == 1 and clock.sleeps == []


def test_client_returns_no_data_acknowledgements_and_rejects_other_400() -> None:
    client, _, _ = _client([FakeResponse(400, _ack())])
    assert ef.parse_day_ahead_document(client.get_day_ahead_xml(DE_LU, *_WINDOW)).no_data
    client, session, _ = _client([FakeResponse(400, _ack("Invalid domain", code="999"))])
    with pytest.raises(ef.EntsoeRequestError, match="Invalid domain"):
        client.get_day_ahead_xml(DE_LU, *_WINDOW)
    assert len(session.calls) == 1


def test_client_paces_consecutive_requests() -> None:
    client, _, clock = _client([FakeResponse(200, "x"), FakeResponse(200, "x")], min_interval_s=1.5)
    client.get_day_ahead_xml(DE_LU, *_WINDOW)
    clock.now += 0.5
    client.get_day_ahead_xml(DE_LU, *_WINDOW)
    assert clock.sleeps == [pytest.approx(1.0)]


# ---------------------------------------------------------------------------------------------------------------------
# End to end: fetch → cache → store → load
# ---------------------------------------------------------------------------------------------------------------------
def test_fetch_zone_across_the_2018_split(tmp_path: Path) -> None:
    source = FakeSource(local_auction=True)
    dataset = ef.fetch_zone("DE_LU", "2018-09-29", "2018-10-02", source=source, raw_dir=tmp_path / "raw")
    frame = dataset.frame
    assert [c[0] for c in source.calls] == [DE_AT_LU, DE_LU]
    assert (frame.loc[frame.index < pzm.DE_AT_LU_SPLIT_UTC, "eic"] == DE_AT_LU).all()
    assert (frame.loc[frame.index >= pzm.DE_AT_LU_SPLIT_UTC, "eic"] == DE_LU).all()
    assert (frame["quality"] == "ok").all() and (frame["price_eur_mwh"] < 999.0).all()  # sequence 2 never leaks
    assert dataset.report["dropped_sequences_total"] == {"2": 4}
    assert len(list((tmp_path / "raw" / "DE_LU").glob("*.xml.gz"))) == 2
    assert frame.loc["2018-09-30 22:00", "price_eur_mwh"] == _price(pd.Timestamp("2018-09-30 22:00", tz="UTC"))


def test_fetch_zone_reuses_the_raw_cache_without_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = ef.fetch_zone("ES", "2020-03-28", "2020-03-30", source=FakeSource(), raw_dir=tmp_path)
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    second = ef.fetch_zone("ES", "2020-03-28", "2020-03-30", raw_dir=tmp_path)  # no source, no token
    pd.testing.assert_frame_equal(first.frame, second.frame)
    assert {b["origin"] for b in second.report["batches"]} == {"cache"}
    with pytest.raises(ef.EntsoeAuthError):
        ef.fetch_zone("ES", "2020-03-28", "2020-03-30", raw_dir=tmp_path, refresh=True)


def test_unserved_history_stays_missing_and_short_gaps_are_filled(tmp_path: Path) -> None:
    source = FakeSource(no_data_before=ef.delivery_day_start_utc("2015-01-05"),
                        drop_hours=["2015-01-05 05:00", "2015-01-05 10:00", "2015-01-05 11:00",
                                    "2015-01-05 15:00", "2015-01-05 16:00", "2015-01-05 17:00"])
    frame = ef.fetch_zone("FR", "2015-01-03", "2015-01-05", source=source, raw_dir=None).frame
    quality = frame["quality"]
    assert (quality.loc[:"2015-01-04 22:00"] == "missing").all()  # 2015-01-03/04 not served: NaN, never filled
    assert frame["price_eur_mwh"].loc[:"2015-01-04 22:00"].isna().all()
    assert quality.loc["2015-01-05 05:00"] == "ffill" and (quality.loc["2015-01-05 10:00":"2015-01-05 11:00"] == "ffill").all()
    assert (quality.loc["2015-01-05 15:00":"2015-01-05 17:00"] == "missing").all()  # 3 h gap: not filled at all
    assert frame.loc["2015-01-05 05:00", "price_eur_mwh"] == frame.loc["2015-01-05 04:00", "price_eur_mwh"]
    assert frame.loc["2015-01-05 05:00", "n_mtu"] == 0


def test_fetch_refuses_prices_retrieved_before_their_auction() -> None:
    first = (pd.Timestamp.now(tz=ef.MARKET_TZ).tz_localize(None).normalize() + pd.Timedelta(days=5)).date()
    with pytest.raises(ef.PowerPriceDataError, match="vor ihrer Veröffentlichung"):
        ef.fetch_zone("ES", str(first), str(first), source=FakeSource(), raw_dir=None)


def _stored(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    dataset = ef.fetch_zone("DE_LU", "2018-09-29", "2018-10-02", source=FakeSource(), raw_dir=tmp_path / "raw")
    entry = ef.store_zone(dataset, tmp_path)
    return tmp_path / entry["file"], entry


def test_store_and_load_round_trip(tmp_path: Path) -> None:
    path, entry = _stored(tmp_path)
    assert path.name == "DE_LU_day_ahead_2018_2018.parquet"
    frame = ef.load_power_prices("DE_LU", path=path)
    assert ef.content_sha256(frame) == entry["content_sha256"]
    ef.validate_power_prices(frame, "DE_LU")
    part = ef.load_power_prices("DE_LU", "2018-09-30 00:00", "2018-09-30 03:00", path=path)
    assert len(part) == 4  # inclusive bounds, naive = UTC
    # auction for delivery day 2018-10-01 counts as published at 2018-09-30 13:00 CEST = 11:00 UTC
    for cut, last_known in [("2018-09-30 10:59", "2018-09-30 21:00"), ("2018-09-30 11:00", "2018-10-01 21:00")]:
        known = ef.load_power_prices("DE_LU", path=path, as_of=cut)
        assert (known["published_by_utc"] <= pd.Timestamp(cut, tz="UTC")).all()
        assert known.index.max() == pd.Timestamp(last_known, tz="UTC")


def test_load_detects_a_changed_file(tmp_path: Path) -> None:
    path, _ = _stored(tmp_path)
    frame = pd.read_parquet(path)
    frame.iloc[0, frame.columns.get_loc("price_eur_mwh")] += 1.0
    frame.to_parquet(path)
    with pytest.raises(ef.PowerPriceDataError, match="SHA-256"):
        ef.load_power_prices("DE_LU", path=path)
    with pytest.raises(FileNotFoundError, match="--zones FR"):
        ef.load_power_prices("FR", directory=tmp_path)


def test_manifest_merges_zones_and_never_stores_the_token(tmp_path: Path) -> None:
    _stored(tmp_path)
    ef.store_zone(ef.fetch_zone("ES", "2020-01-01", "2020-01-01", source=FakeSource(), raw_dir=None), tmp_path)
    text = (tmp_path / ef.MANIFEST_NAME).read_text(encoding="utf-8")
    manifest = json.loads(text)
    assert set(manifest["zones"]) == {"DE_LU", "ES"} and TOKEN not in text
    assert manifest["source"]["documentType"] == "A44" and manifest["source"]["sdac_sequence"] == 1
    assert [s["eic"] for s in manifest["zones"]["DE_LU"]["segments"]] == [DE_AT_LU, DE_LU]
    (tmp_path / ef.MANIFEST_NAME).write_text("{broken", encoding="utf-8")
    with pytest.raises(ef.PowerPriceDataError, match="unlesbar"):
        ef.read_manifest(tmp_path)


def test_default_file_layout() -> None:
    assert ef.price_file("DE_LU").name == "DE_LU_day_ahead_2014_2026.parquet"
    assert ef.price_file("IT").name == "IT_NORD_day_ahead_2014_2026.parquet"
    assert ef.POWER_PRICE_DIR.parts[-3:] == ("data", "fundamental", "power_prices")


def test_cli_fetch_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert ef.run_fetch(["ES", "PT"], "2021-06-01", "2021-06-02", tmp_path, source=FakeSource()) == 0
    assert ef.main(["--verify", "--out", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "ES" in output and "PT" in output
    (tmp_path / "PT_day_ahead_2021_2021.parquet").write_bytes(b"corrupt")
    assert ef.main(["--verify", "--out", str(tmp_path)]) == 3
