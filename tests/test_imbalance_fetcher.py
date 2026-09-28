"""ENTSO-E wind/solar forecast vs. actual data layer (src/data/imbalance_fetcher.py) - Frontier 3.

Offline only: every API answer is synthetic XML shaped like the live A69/A75 documents inspected on 2026-09-28
(namespaced GL_MarketDocument, curve type A03, generation series with inBiddingZone_Domain next to a consumption series
with outBiddingZone_Domain, 15-min MTUs in DE and mixed 60/15-min MTUs in ES/FR).
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from src.data import imbalance_fetcher as imf
from src.data.entsoe_fetcher import RetryPolicy, delivery_day_start_utc

DE = "10Y1001A1001A83F"
ES = "10YES-REE------0"
TOKEN = "secret-token-456"
NO_DATA = "No matching data found for Data item AGGREGATED_GENERATION_PER_TYPE_R3 [16.1.B&amp;C] and interval."


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic A69 / A75 documents
# ---------------------------------------------------------------------------------------------------------------------
def _z(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ")


def _series(start: pd.Timestamp, end: pd.Timestamp, resolution: str, points: Iterable[tuple[int, float]], *,
            psr: str = "B16", eic: str = DE, curve: str = "A03", unit: str = "MAW", consumption: bool = False,
            business: str = "A01") -> str:
    domain = (f"<outBiddingZone_Domain.mRID codingScheme=\"A01\">{eic}</outBiddingZone_Domain.mRID>" if consumption
              else f"<inBiddingZone_Domain.mRID codingScheme=\"A01\">{eic}</inBiddingZone_Domain.mRID>")
    pts = "".join(f"<Point><position>{p}</position><quantity>{v}</quantity></Point>" for p, v in points)
    return (f"<TimeSeries><mRID>1</mRID><businessType>{business}</businessType><objectAggregation>A08"
            f"</objectAggregation>{domain}<quantity_Measure_Unit.name>{unit}</quantity_Measure_Unit.name>"
            f"<curveType>{curve}</curveType><MktPSRType><psrType>{psr}</psrType></MktPSRType><Period><timeInterval>"
            f"<start>{_z(start)}</start><end>{_z(end)}</end></timeInterval><resolution>{resolution}</resolution>{pts}"
            f"</Period></TimeSeries>")


def _doc(series: Sequence[str], doc_type: str = "A75", process: str = "A16") -> str:
    return ('<?xml version="1.0" encoding="utf-8"?>'
            '<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">'
            f"<mRID>x</mRID><type>{doc_type}</type><process.processType>{process}</process.processType>"
            "<createdDateTime>2026-09-28T20:54:06Z</createdDateTime>" + "".join(series) + "</GL_MarketDocument>")


def _ack(text: str = NO_DATA, code: str = "999") -> str:
    return ('<?xml version="1.0" encoding="UTF-8"?><Acknowledgement_MarketDocument '
            'xmlns="urn:iec62325.351:tc57wg16:451-1:acknowledgementdocument:7:0"><mRID>a</mRID>'
            f"<Reason><code>{code}</code><text>{text}</text></Reason></Acknowledgement_MarketDocument>")


def _day(day: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    return delivery_day_start_utc(day), delivery_day_start_utc(pd.Timestamp(day) + pd.Timedelta(days=1))


def _value(ts: pd.Timestamp, series: str, psr: str) -> float:
    """Deterministic MW per quarter-hour; forecast = actual − offset, so Δ is known by construction."""
    base = 1000.0 + (ts.value // 900_000_000_000) % 37 * 10.0 + {"B16": 0.0, "B18": 500.0, "B19": 3000.0}[psr]
    return base - {"actual": 0.0, "forecast_da": 100.0, "forecast_id": 40.0}[series]


class FakeSource:
    """Serves one 15-min TimeSeries per day and production type (plus a consumption series in A75)."""

    def __init__(self, *, drop_hours: Iterable[str] = (), no_data: Iterable[str] = ()) -> None:
        self.calls: list[imf.BatchSpec] = []
        self.drop = {pd.Timestamp(h, tz="UTC") for h in drop_hours}
        self.no_data = set(no_data)

    def get_generation_xml(self, batch: imf.BatchSpec) -> str:
        self.calls.append(batch)
        if batch.series in self.no_data:
            return _ack()
        psrs = [batch.psr_type] if batch.psr_type else [imf.PSR_OF_TYPE[g] for g in imf.ZONES[batch.zone].gen_types]
        series = []
        day = batch.start_utc
        while day < batch.end_utc:
            local = day.tz_convert("Europe/Brussels").tz_localize(None).normalize()
            start, end = _day(str(local.date()))
            n = int((end - start) / pd.Timedelta(minutes=15))
            for psr in psrs:
                pts = []
                for i in range(n):
                    ts = start + i * pd.Timedelta(minutes=15)
                    if ts.floor("h") in self.drop:
                        continue
                    pts.append((i + 1, _value(ts, batch.series, psr)))
                series.append(_series(start, end, "PT15M", pts, psr=psr, eic=batch.eic, curve="A01",
                                      business="A01" if batch.series == "actual" else "A93"))
                if batch.series == "actual":
                    series.append(_series(start, end, "PT15M", [(1, 0.0)], psr=psr, eic=batch.eic, consumption=True))
            day = end
        return _doc(series, batch.document_type, batch.process_type)


class FakeResponse:
    def __init__(self, status: int, text: str = "", headers: dict[str, str] | None = None) -> None:
        self.status_code, self.text, self.headers = status, text, headers or {}


class FakeSession:
    def __init__(self, responses: Sequence[FakeResponse | Exception]) -> None:
        self.responses = list(responses)
        self.params: list[dict[str, str]] = []

    def get(self, url: str, *, params: dict[str, str], timeout: float) -> FakeResponse:
        self.params.append(dict(params))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _client(responses: Sequence[FakeResponse | Exception], sleeps: list[float] | None = None) -> imf.ImbalanceApiClient:
    record = sleeps if sleeps is not None else []
    return imf.ImbalanceApiClient(TOKEN, session=FakeSession(responses), retry=RetryPolicy(max_attempts=3, min_interval_s=0.0),
                                  sleep=record.append, clock=lambda: 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# Registry, schedule, batching
# ---------------------------------------------------------------------------------------------------------------------
def test_zones_and_production_types() -> None:
    assert imf.ZONES["DE_LU"].eic == DE                   # Germany for the whole period (DE-LU zone only from 2018-10)
    assert imf.ZONES["ES"].gen_types == ("solar", "wind_onshore")
    assert imf.PSR_OF_TYPE == {"solar": "B16", "wind_offshore": "B18", "wind_onshore": "B19"}
    assert imf.SERIES_REQUEST == {"actual": ("A75", "A16"), "forecast_da": ("A69", "A01"),
                                  "forecast_id": ("A69", "A40")}
    with pytest.raises(KeyError):
        imf.resolve_imbalance_zone("IT_NORD")


@pytest.mark.parametrize(("hour_utc", "da_pub_utc"), [
    ("2025-01-15 10:00", "2025-01-14 17:00"),      # CET: D−1 18:00 = 17:00 UTC
    ("2025-07-15 10:00", "2025-07-14 16:00"),      # CEST: D−1 18:00 = 16:00 UTC
    ("2025-03-30 22:00", "2025-03-30 16:00"),      # 31.03. 00:00 CEST - the evening before is already CEST
])
def test_publication_schedule_is_dst_aware(hour_utc: str, da_pub_utc: str) -> None:
    index = pd.DatetimeIndex([pd.Timestamp(hour_utc, tz="UTC")])
    schedule = imf.publication_schedule(index)
    assert schedule["forecast_da_published_by_utc"].iloc[0] == pd.Timestamp(da_pub_utc, tz="UTC")
    assert schedule["actual_published_by_utc"].iloc[0] == index[0] + pd.Timedelta(hours=2)   # hour end + 1 h
    assert schedule["forecast_id_published_by_utc"].iloc[0] == index[0]


def test_plan_batches_are_yearly_per_series_and_production_type() -> None:
    batches = imf.plan_batches("DE_LU", "2018-01-01", "2019-06-30")
    actual = [b for b in batches if b.series == "actual"]
    assert {b.psr_type for b in actual} == {"B16", "B18", "B19"}
    assert all(b.psr_type is None for b in batches if b.series != "actual")
    start, end = imf.delivery_window_utc("2018-01-01", "2019-06-30")
    for series in imf.SERIES:
        for psr in {b.psr_type for b in batches if b.series == series}:
            chunks = sorted((b for b in batches if b.series == series and b.psr_type == psr), key=lambda b: b.start_utc)
            assert chunks[0].start_utc == start and chunks[-1].end_utc == end
            assert all(a.end_utc == b.start_utc for a, b in zip(chunks, chunks[1:], strict=False))
            assert all(b.end_utc - b.start_utc <= pd.Timedelta(days=366) for b in chunks)
    params = actual[0].params()
    assert params["documentType"] == "A75" and params["processType"] == "A16" and params["psrType"] == "B16"
    assert "securityToken" not in params and params["in_Domain"] == DE
    assert len(imf.plan_batches("ES", "2018-01-01", "2018-12-31")) == 2 + 2     # 2 A75 types + A69 DA + A69 ID


# ---------------------------------------------------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------------------------------------------------
def test_parse_a03_holds_each_point_until_the_next_and_the_last_until_the_period_end() -> None:
    start, end = _day("2025-06-02")
    doc = _doc([_series(start, end, "PT15M", [(1, 0.0), (30, 50.0), (80, 0.0)])])
    parsed = imf.parse_generation_document(doc, expected_eic=DE, series="actual")
    values = parsed.points["value"].to_numpy()
    assert len(values) == 96 and values[28] == 0.0 and values[29] == 50.0 and values[78] == 50.0
    assert values[79] == 0.0 and values[95] == 0.0 and not np.isnan(values).any()


def test_parse_a01_omitted_position_is_missing() -> None:
    start, end = _day("2025-06-02")
    doc = _doc([_series(start, end, "PT60M", [(1, 5.0), (3, 7.0)], curve="A01")])
    values = imf.parse_generation_document(doc, expected_eic=DE, series="actual").points["value"].to_numpy()
    assert values[0] == 5.0 and np.isnan(values[1]) and values[2] == 7.0 and np.isnan(values[3:]).all()


def test_parse_drops_consumption_and_foreign_production_types() -> None:
    start, end = _day("2025-06-02")
    doc = _doc([_series(start, end, "PT60M", [(i, 10.0) for i in range(1, 25)], psr="B16"),
                _series(start, end, "PT60M", [(1, 3.0)], psr="B16", consumption=True),
                _series(start, end, "PT60M", [(i, 99.0) for i in range(1, 25)], psr="B10")])
    parsed = imf.parse_generation_document(doc, expected_eic=DE, series="actual")
    assert parsed.report["dropped_consumption_series"] == 1 and parsed.report["dropped_psr_types"] == {"B10": 1}
    assert set(parsed.points["psr_type"]) == {"B16"} and (parsed.points["value"] == 10.0).all()


def test_parse_no_data_is_empty_and_other_answers_raise() -> None:
    assert imf.parse_generation_document(_ack(), expected_eic=DE, series="actual").no_data
    with pytest.raises(imf.EntsoeRequestError):
        imf.parse_generation_document(_ack("Invalid query", "999"), expected_eic=DE, series="actual")
    with pytest.raises(imf.EntsoeRequestError):
        imf.parse_generation_document("<html>", expected_eic=DE, series="actual")
    start, end = _day("2025-06-02")
    with pytest.raises(imf.EntsoeRequestError, match="Prozesstyp"):
        imf.parse_generation_document(_doc([], "A69", "A40"), expected_eic=DE, series="forecast_da")
    with pytest.raises(imf.EntsoeRequestError, match="Dokumenttyp"):
        imf.parse_generation_document(_doc([], "A75", "A01"), expected_eic=DE, series="forecast_da")


@pytest.mark.parametrize(("series_xml", "match"), [
    (lambda s, e: _series(s, e, "PT60M", [(1, 1.0)], eic=ES), "inBiddingZone_Domain"),
    (lambda s, e: _series(s, e, "PT60M", [(1, 1.0)], unit="MWH"), "Einheit"),
    (lambda s, e: _series(s, e, "PT60M", [(25, 1.0)]), "Position"),
    (lambda s, e: _series(s, e, "PT60M", [(1, 1.0)], curve="A02"), "Kurventyp"),
    (lambda s, e: _series(s, e, "PT7M", [(1, 1.0)]), "Auflösung|Vielfaches"),
])
def test_parser_rejects_structural_violations(series_xml: object, match: str) -> None:
    start, end = _day("2025-06-02")
    with pytest.raises(ValueError, match=match):
        imf.parse_generation_document(_doc([series_xml(start, end)]), expected_eic=DE,  # type: ignore[operator]
                                      series="actual")


# ---------------------------------------------------------------------------------------------------------------------
# Hourly aggregation and frame
# ---------------------------------------------------------------------------------------------------------------------
def _points(rows: Sequence[tuple[str, str, float, int]]) -> pd.DataFrame:
    return pd.DataFrame({"timestamp_utc": pd.DatetimeIndex([pd.Timestamp(t, tz="UTC") for t, *_ in rows]),
                         "psr_type": [p for _, p, _, _ in rows], "value": [v for *_, v, _ in rows],
                         "resolution_min": np.array([r for *_, r in rows], dtype=np.int16)})


def test_quarter_hours_are_averaged_and_incomplete_hours_are_missing() -> None:
    rows = [(f"2025-06-02 10:{m:02d}", "B16", v, 15) for m, v in zip((0, 15, 30, 45), (10.0, 20.0, 30.0, 40.0),
                                                                      strict=True)]
    rows += [(f"2025-06-02 11:{m:02d}", "B16", 5.0, 15) for m in (0, 15, 30)]          # 11:45 missing
    hourly, report = imf.aggregate_hourly(_points(rows))
    assert len(hourly) == 1 and hourly["value"].iloc[0] == 25.0 and hourly["n_mtu"].iloc[0] == 4
    assert report["incomplete_hours"] == 1


def test_conflicting_duplicates_become_missing_and_the_finest_resolution_wins() -> None:
    rows = [("2025-06-02 10:00", "B16", 10.0, 60), ("2025-06-02 10:00", "B16", 11.0, 60)]
    hourly, report = imf.aggregate_hourly(_points(rows))
    assert hourly.empty and report["conflicting_mtus"] == 1
    rows = [("2025-06-02 12:00", "B19", 100.0, 60)] + [(f"2025-06-02 12:{m:02d}", "B19", 104.0, 15)
                                                        for m in (0, 15, 30, 45)]
    hourly, report = imf.aggregate_hourly(_points(rows))
    assert hourly["value"].iloc[0] == 104.0 and hourly["n_mtu"].iloc[0] == 4
    assert report["resolution_mismatch_hours"] == 1


def _frame(first: str = "2025-06-02", last: str = "2025-06-03") -> pd.DataFrame:
    start, end = imf.delivery_window_utc(first, last)
    hours = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
    hourly = {}
    for series, offset in (("actual", 0.0), ("forecast_da", 100.0), ("forecast_id", 40.0)):
        rows = [{"timestamp_utc": h, "psr_type": psr, "value": 1000.0 + i - offset, "n_mtu": np.int16(4)}
                for i, h in enumerate(hours) for psr in ("B16", "B18", "B19")]
        hourly[series] = pd.DataFrame(rows)
    return imf.build_frame("DE_LU", hourly, start, end)


def test_frame_schema_deltas_and_percentage_floor() -> None:
    frame = _frame()
    assert list(frame.columns) == imf.frame_columns("DE_LU") and len(frame) == 48
    assert (frame["solar_delta_da_mw"] == 100.0).all() and (frame["solar_delta_id_mw"] == 40.0).all()
    assert frame["solar_delta_da_pct"].iloc[0] == pytest.approx(100.0 / 900.0)
    report = imf.validate_imbalance(frame, "DE_LU")
    assert report["types"]["solar"]["actual"]["valid_hours"] == 48
    low = frame.copy()
    low["solar_forecast_da_mw"] = 50.0                      # below the 100 MW floor
    low["solar_delta_da_mw"] = low["solar_actual_mw"] - 50.0
    low["solar_delta_da_pct"] = np.nan
    imf.validate_imbalance(low, "DE_LU")


def test_unserved_hours_stay_missing_without_fill() -> None:
    start, end = imf.delivery_window_utc("2025-06-02", "2025-06-02")
    hourly = {"actual": pd.DataFrame({"timestamp_utc": [start], "psr_type": ["B16"], "value": [5.0],
                                      "n_mtu": np.array([4], dtype=np.int16)})}
    frame = imf.build_frame("ES", hourly, start, end)
    assert frame["solar_actual_mw"].notna().sum() == 1 and frame["solar_forecast_da_mw"].isna().all()
    assert frame["solar_delta_da_mw"].isna().all() and (frame["wind_onshore_n_mtu_actual"] == 0).all()
    imf.validate_imbalance(frame, "ES")


@pytest.mark.parametrize(("how", "match"), [
    ("delta", "actual − forecast"), ("schedule", "Veröffentlichungsplan"), ("mtu", "inkonsistent"),
    ("gap", "lückenlos"), ("zone", "konstant"), ("pct", "Prozentregel")])
def test_validation_rejects_corruptions(how: str, match: str) -> None:
    frame = _frame()
    if how == "delta":
        frame.loc[frame.index[3], "wind_onshore_delta_da_mw"] += 1.0
    elif how == "schedule":
        frame["forecast_da_published_by_utc"] = frame["forecast_da_published_by_utc"] + pd.Timedelta(hours=1)
    elif how == "mtu":
        frame.loc[frame.index[0], "solar_n_mtu_actual"] = np.int16(0)
    elif how == "gap":
        frame = frame.drop(frame.index[5])
    elif how == "zone":
        frame.loc[frame.index[0], "eic"] = ES
    elif how == "pct":
        frame.loc[frame.index[0], "solar_delta_da_pct"] = 0.5
    with pytest.raises(imf.ImbalanceDataError, match=match):
        imf.validate_imbalance(frame, "DE_LU")


def test_validation_rejects_actuals_retrieved_before_publication() -> None:
    frame = _frame()
    with pytest.raises(imf.ImbalanceDataError, match="vor ihrer Veröffentlichung"):
        imf.validate_imbalance(frame, "DE_LU", fetched_at_utc=frame.index[-1] + pd.Timedelta(minutes=90))
    imf.validate_imbalance(frame, "DE_LU", fetched_at_utc=frame.index[-1] + pd.Timedelta(hours=2))


def test_point_in_time_masks_unpublished_values() -> None:
    frame = _frame()
    cut = pd.Timestamp("2025-06-02 10:00", tz="UTC")
    pit = imf.point_in_time(frame, "DE_LU", cut)
    visible = pit["solar_actual_mw"].notna()
    assert (pit.loc[visible, "actual_published_by_utc"] <= cut).all()
    assert visible.sum() == int((frame["actual_published_by_utc"] <= cut).sum()) == 11    # 22:00 … 08:00 UTC
    assert pit["solar_forecast_da_mw"].notna().sum() == 24                                  # day 2 published at 16:00
    assert pit["solar_delta_da_mw"].notna().sum() == 11 and (pit.loc[~visible, "solar_n_mtu_actual"] == 0).all()


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
def test_client_reads_the_token_only_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    with pytest.raises(imf.EntsoeAuthError):
        imf.ImbalanceApiClient()
    monkeypatch.setenv("ENTSOE_API_KEY", TOKEN)
    assert imf.ImbalanceApiClient()._token == TOKEN


def test_client_request_parameters_and_no_data_answers() -> None:
    batch = imf.plan_batches("DE_LU", "2025-01-01", "2025-01-31")[0]
    client = _client([FakeResponse(200, _ack()), FakeResponse(400, _ack())])
    assert "No matching data" in client.get_generation_xml(batch)
    assert "No matching data" in client.get_generation_xml(batch)
    params = client._session.params[0]  # type: ignore[attr-defined]
    assert params["securityToken"] == TOKEN and params["documentType"] == "A75" and params["psrType"] == "B16"


def test_client_retries_with_backoff_and_redacts_the_token() -> None:
    batch = imf.plan_batches("ES", "2025-01-01", "2025-01-31")[-1]
    sleeps: list[float] = []
    client = _client([FakeResponse(503), requests.ConnectionError(f"boom {TOKEN}"), FakeResponse(503)], sleeps)
    with pytest.raises(imf.EntsoeFetchError) as info:
        client.get_generation_xml(batch)
    assert sleeps == [2.0, 4.0] and TOKEN not in str(info.value)
    with pytest.raises(imf.EntsoeAuthError):
        _client([FakeResponse(401, _ack("unauthorised"))]).get_generation_xml(batch)
    with pytest.raises(imf.EntsoeRequestError):
        _client([FakeResponse(400, _ack("Invalid query"))]).get_generation_xml(batch)


# ---------------------------------------------------------------------------------------------------------------------
# Orchestration, cache, storage
# ---------------------------------------------------------------------------------------------------------------------
def test_fetch_zone_parses_all_series_and_drops_consumption(tmp_path: Path) -> None:
    source = FakeSource(drop_hours=["2025-06-02 10:00"], no_data=["forecast_id"])
    dataset = imf.fetch_zone("DE_LU", "2025-06-01", "2025-06-03", source=source, raw_dir=tmp_path / "raw")
    frame = dataset.frame
    assert len(frame) == 72 and frame["solar_forecast_id_mw"].isna().all()
    assert np.isnan(frame.loc[pd.Timestamp("2025-06-02 10:00", tz="UTC"), "solar_actual_mw"])
    ok = frame["solar_actual_mw"].notna()
    assert (frame.loc[ok, "solar_delta_da_mw"].round(9) == 100.0).all()
    assert (frame.loc[ok, "wind_offshore_actual_mw"] > frame.loc[ok, "solar_actual_mw"]).all()
    assert sum(b["dropped_consumption_series"] for b in dataset.report["batches"] if b["series"] == "actual") == 9


def test_raw_cache_is_reused_without_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = FakeSource()
    first = imf.fetch_zone("ES", "2025-06-01", "2025-06-02", source=source, raw_dir=tmp_path / "raw")
    n_calls = len(source.calls)
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    again = imf.fetch_zone("ES", "2025-06-01", "2025-06-02", raw_dir=tmp_path / "raw")
    pd.testing.assert_frame_equal(first.frame, again.frame)
    assert n_calls == 4 and {b["origin"] for b in again.report["batches"]} == {"cache"}
    raw = next((tmp_path / "raw" / "ES").glob("*.xml.gz"))
    assert TOKEN not in gzip.decompress(raw.read_bytes()).decode("utf-8")


def test_download_only_respects_the_time_budget_and_resumes(tmp_path: Path) -> None:
    ticks = iter([0.0, 0.0, 10.0, 10.0, 10.0, 10.0])
    source = FakeSource()
    counts = imf.download_raw(["ES"], "2025-06-01", "2025-06-02", tmp_path / "raw", time_budget_s=5.0,
                              source=source, clock=lambda: next(ticks))
    assert counts == {"cached": 0, "fetched": 1, "pending": 3}
    counts = imf.download_raw(["ES"], "2025-06-01", "2025-06-02", tmp_path / "raw", source=source)
    assert counts == {"cached": 1, "fetched": 3, "pending": 0}


def test_store_load_round_trip_and_checksum(tmp_path: Path) -> None:
    dataset = imf.fetch_zone("DE_LU", "2025-06-01", "2025-06-02", source=FakeSource(), raw_dir=tmp_path / "raw")
    entry = imf.store_zone(dataset, tmp_path)
    loaded = imf.load_imbalance("DE_LU", directory=tmp_path, path=tmp_path / entry["file"])
    pd.testing.assert_frame_equal(loaded, dataset.frame, check_freq=False)
    assert imf.content_sha256(loaded) == entry["content_sha256"]
    manifest = json.loads((tmp_path / imf.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert TOKEN not in json.dumps(manifest) and manifest["zones"]["DE_LU"]["eic"] == DE
    assert imf.run_verify(None, tmp_path) == 0
    path = tmp_path / entry["file"]
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(imf.ImbalanceDataError, match="SHA-256"):
        imf.load_imbalance("DE_LU", path=path)
    assert imf.run_verify(None, tmp_path) == 3


def test_default_file_layout() -> None:
    assert imf.data_file("ES").name == "ES_wind_solar_2018_2026.parquet"
    assert imf.IMBALANCE_DIR.parts[-2:] == ("fundamental", "imbalance")
