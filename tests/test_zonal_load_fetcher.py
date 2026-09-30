"""ENTSO-E A65 actual total load (src/data/zonal_load_fetcher.py): parser, hourly grid, publication bound, cache →
parquet round trip and checksum guard. Offline - synthetic GL_MarketDocuments, no token."""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd
import pytest

from src.data import zonal_load_fetcher as zl
from src.data.entsoe_fetcher import EntsoeRequestError
from src.features.event_metrics import TrailingLoadReference

ES = "10YES-REE------0"


def document(start: str, values: list[float], *, resolution: str = "PT15M", eic: str = ES, curve: str = "A01",
             positions: list[int] | None = None, unit: str = "MAW") -> str:
    begin = pd.Timestamp(start, tz="UTC")
    minutes = {"PT15M": 15, "PT30M": 30, "PT60M": 60}[resolution]
    end = begin + pd.Timedelta(minutes=minutes * len(values))
    pos = positions or list(range(1, len(values) + 1))
    points = "".join(f"<Point><position>{p}</position><quantity>{v}</quantity></Point>" for p, v in zip(pos, values))
    return (f'<?xml version="1.0"?><GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">'
            f"<type>A65</type><process.processType>A16</process.processType><TimeSeries>"
            f"<outBiddingZone_Domain.mRID>{eic}</outBiddingZone_Domain.mRID>"
            f"<quantity_Measure_Unit.name>{unit}</quantity_Measure_Unit.name><curveType>{curve}</curveType>"
            f"<Period><timeInterval><start>{begin.strftime('%Y-%m-%dT%H:%MZ')}</start>"
            f"<end>{end.strftime('%Y-%m-%dT%H:%MZ')}</end></timeInterval><resolution>{resolution}</resolution>"
            f"{points}</Period></TimeSeries></GL_MarketDocument>")


def test_quarter_hours_become_complete_hourly_means() -> None:
    points, report = zl.parse_load_document(document("2026-01-01T00:00", [100, 200, 300, 400, 10, 20, 30]),
                                            expected_eic=ES)
    assert len(points) == 7 and report["n_timeseries"] == 1
    hourly, _ = zl.aggregate_hourly(points)
    assert list(hourly["value"]) == [250.0]            # the second hour has only 3 of 4 quarters → omitted


def test_a03_blocks_hold_until_the_next_position() -> None:
    points, _ = zl.parse_load_document(document("2026-01-01T00:00", [100, 300], curve="A03", positions=[1, 3])
                                       .replace("<end>2026-01-01T00:30Z</end>", "<end>2026-01-01T01:00Z</end>"),
                                       expected_eic=ES)
    assert list(points["value"]) == [100.0, 100.0, 300.0, 300.0]


@pytest.mark.parametrize("kwargs", [{"eic": "10YFR-RTE------C"}, {"unit": "KWT"}, {"curve": "A02"}])
def test_structural_violations_raise(kwargs: dict) -> None:
    with pytest.raises(zl.LoadDataError):
        zl.parse_load_document(document("2026-01-01T00:00", [1, 2, 3, 4], **kwargs), expected_eic=ES)


def test_no_matching_data_is_empty_and_other_acknowledgements_raise() -> None:
    ack = ('<Acknowledgement_MarketDocument xmlns="urn:x"><Reason><code>999</code><text>{}</text></Reason>'
           "</Acknowledgement_MarketDocument>")
    points, report = zl.parse_load_document(ack.format("No matching data found"), expected_eic=ES)
    assert points.empty and report["no_data"] is True
    with pytest.raises(EntsoeRequestError):
        zl.parse_load_document(ack.format("Invalid query"), expected_eic=ES)


def test_batches_respect_the_one_year_limit() -> None:
    for batch in zl.plan_batches():
        span = pd.Timestamp(batch.end) - pd.Timestamp(batch.start)
        assert span <= pd.Timedelta(days=366)
        assert batch.params()["documentType"] == "A65" and batch.params()["processType"] == "A16"


def test_build_round_trip_publication_bound_and_checksum(tmp_path: Path) -> None:
    batch = zl.LoadBatch("ES", "2026-01-01", "2026-01-02")
    raw = tmp_path / zl.RAW_DIR_NAME / "ES" / batch.cache_name
    raw.parent.mkdir(parents=True)
    raw.write_bytes(gzip.compress(document("2026-01-01T00:00", [1000.0] * 88 + [5000.0] * 8).encode()))
    manifest = zl.run_build([batch], tmp_path)
    assert manifest["zones"]["ES"]["n_hours"] == 24
    frame = zl.load_zonal_load(("ES",), tmp_path)
    assert (frame["published_utc"] - frame["timestamp_utc"] == pd.Timedelta(hours=2)).all()   # hour end + 1 h
    ref = TrailingLoadReference(frame, window=pd.Timedelta(hours=24), min_coverage=0.9)
    # at 00:00 the hours 22-23 (5 000 MW) are not yet published; at 02:00 they are
    assert ref.lookup("ES", pd.Timestamp("2026-01-02 00:00", tz="UTC")).mean_load_mw == pytest.approx(1000.0)
    assert ref.lookup("ES", pd.Timestamp("2026-01-02 02:00", tz="UTC")).mean_load_mw == pytest.approx(30000 / 22)
    path = tmp_path / "ES_actual_load.parquet"
    frame.assign(load_mw=frame["load_mw"] * 2).to_parquet(path, index=False)
    with pytest.raises(zl.LoadDataError):
        zl.load_zonal_load(("ES",), tmp_path)


def test_build_refuses_missing_raw_answers(tmp_path: Path) -> None:
    with pytest.raises(zl.LoadDataError):
        zl.build_zone("ES", [zl.LoadBatch("ES", "2026-01-01", "2026-01-02")], tmp_path)
