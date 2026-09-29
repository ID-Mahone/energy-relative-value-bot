"""Weather (Open-Meteo ERA5) and benchmark (STOXX 600 / Utilities ETF) data layers of the feature store.

Offline: HTTP and Yahoo are replaced by fakes; nothing is downloaded and no stored file is read.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.data import benchmark_fetcher as bf
from src.data import weather_fetcher as wf
from src.data.power_zone_mapping import DOWNLOAD_ZONES

FIRST, LAST = "2021-01-01", "2021-12-31"


def answer(point: wf.WeatherPoint, first: str = FIRST, last: str = LAST, *, tz: str | None = None,
           values: list[float | None] | None = None, drop_day: bool = False, unit: str = "°C",
           lat_offset: float = 0.0) -> bytes:
    days = pd.date_range(first, last, freq="D")
    if drop_day:
        days = days.delete(10)
    temps = values if values is not None else list(10.0 + 5.0 * np.sin(np.arange(len(days)) / 30.0))
    payload = {"latitude": point.latitude + lat_offset, "longitude": point.longitude, "timezone": tz or point.tz,
               "daily_units": {"time": "iso8601", "temperature_2m_mean": unit},
               "daily": {"time": [d.strftime("%Y-%m-%d") for d in days], "temperature_2m_mean": temps}}
    return json.dumps(payload).encode("utf-8")


class FakeGetter:
    def __init__(self, responses: list[tuple[int, bytes]] | None = None) -> None:
        self.responses = responses or []
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, params: dict[str, Any]) -> tuple[int, bytes]:
        self.calls.append(dict(params))
        if self.responses:
            return self.responses.pop(0)
        point = next(p for p in wf.WEATHER_POINTS if p.latitude == params["latitude"]
                     and p.longitude == params["longitude"])
        return 200, answer(point, params["start_date"], params["end_date"])


# ---------------------------------------------------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------------------------------------------------
def test_registry_covers_every_zone_and_requests_era5_local_days() -> None:
    assert {p.zone for p in wf.WEATHER_POINTS} == set(DOWNLOAD_ZONES)
    params = wf.request_params(wf.points_of("PT")[0], FIRST, LAST)
    assert params["models"] == "era5" and params["timezone"] == "Europe/Lisbon"
    assert params["daily"] == "temperature_2m_mean"


def test_parse_answer_validates_the_contract() -> None:
    point = wf.points_of("DE_LU")[0]
    series = wf.parse_answer(answer(point), point, FIRST, LAST)
    assert len(series) == 365 and series.index[0] == pd.Timestamp(FIRST)
    with_null = answer(point, values=[None] + [5.0] * 364)
    assert np.isnan(wf.parse_answer(with_null, point, FIRST, LAST).iloc[0])
    for bad in (answer(point, tz="GMT"), answer(point, drop_day=True), answer(point, unit="°F"),
                answer(point, values=[70.0] * 365), answer(point, lat_offset=2.0),
                json.dumps({"error": True, "reason": "x"}).encode(), b"<html>"):
        with pytest.raises(wf.WeatherDataError):
            wf.parse_answer(bad, point, FIRST, LAST)


def test_fetch_point_retries_and_quota_handling() -> None:
    point = wf.WEATHER_POINTS[0]
    sleeps: list[float] = []
    minutely = json.dumps({"error": True, "reason": "Minutely API request limit exceeded"}).encode()
    getter = FakeGetter([(429, minutely), (503, b""), (200, answer(point))])
    body = wf.fetch_point(point, FIRST, LAST, getter=getter, sleeper=sleeps.append)
    assert wf.parse_answer(body, point, FIRST, LAST).notna().all()
    assert sleeps == [65.0, 10.0] and len(getter.calls) == 3
    daily = json.dumps({"error": True, "reason": "Daily API request limit exceeded"}).encode()
    with pytest.raises(wf.WeatherFetchError, match="Tageskontingent"):
        wf.fetch_point(point, FIRST, LAST, getter=FakeGetter([(429, daily)]), sleeper=sleeps.append)
    with pytest.raises(wf.WeatherFetchError, match="nicht wiederholbar"):
        wf.fetch_point(point, FIRST, LAST, getter=FakeGetter([(400, b"{}")]), sleeper=sleeps.append)


def test_download_caches_and_never_stores_a_bad_answer(tmp_path: Path) -> None:
    getter = FakeGetter()
    status = wf.download_points(first_day=FIRST, last_day=LAST, directory=tmp_path, getter=getter,
                                sleeper=lambda _s: None)
    assert set(status.values()) == {"downloaded"} and len(getter.calls) == len(wf.WEATHER_POINTS)
    again = wf.download_points(first_day=FIRST, last_day=LAST, directory=tmp_path, getter=getter,
                               sleeper=lambda _s: None)
    assert set(again.values()) == {"cached"} and len(getter.calls) == len(wf.WEATHER_POINTS)
    point = wf.WEATHER_POINTS[0]
    other = tmp_path / "other"
    with pytest.raises(wf.WeatherDataError):
        wf.download_points([point], FIRST, LAST, directory=other, getter=FakeGetter([(200, answer(point, tz="UTC"))]),
                           sleeper=lambda _s: None)
    assert not wf.raw_path(point, FIRST, LAST, other).exists()


def test_zone_mean_needs_every_point_and_uses_the_weights() -> None:
    days = pd.date_range(FIRST, "2021-01-05", freq="D", name="date")
    wide = pd.DataFrame({p.key: 10.0 for p in wf.WEATHER_POINTS}, index=days)
    de = wf.points_of("DE_LU")
    wide[de[0].key] = 20.0
    wide.loc["2021-01-03", de[1].key] = np.nan
    zones = wf.zone_frame(wide)
    g = zones[zones["zone"] == "DE_LU"].set_index("date")
    w = np.array([p.weight for p in de])
    assert g.loc["2021-01-01", "temp_c"] == pytest.approx((20.0 * w[0] + 10.0 * w[1:].sum()) / w.sum())
    assert np.isnan(g.loc["2021-01-03", "temp_c"]) and g.loc["2021-01-03", "n_points"] == len(de) - 1
    wf.validate_zone_frame(zones)
    broken = zones.copy()
    broken.loc[(broken["zone"] == "DE_LU") & (broken["date"] == "2021-01-03"), "temp_c"] = 1.0
    with pytest.raises(wf.WeatherDataError):
        wf.validate_zone_frame(broken)


def test_availability_is_local_day_end_plus_lag_dst_aware() -> None:
    winter = wf.availability_utc(pd.DatetimeIndex(["2021-01-10"]), "Europe/Berlin")[0]
    summer = wf.availability_utc(pd.DatetimeIndex(["2021-07-10"]), "Europe/Berlin")[0]
    lisbon = wf.availability_utc(pd.DatetimeIndex(["2021-07-10"]), "Europe/Lisbon")[0]
    helsinki = wf.availability_utc(pd.DatetimeIndex(["2021-01-10"]), "Europe/Helsinki")[0]
    assert winter == pd.Timestamp("2021-01-11 00:00", tz="UTC")
    assert summer == pd.Timestamp("2021-07-10 23:00", tz="UTC")
    assert lisbon == pd.Timestamp("2021-07-11 00:00", tz="UTC")
    assert helsinki == pd.Timestamp("2021-01-10 23:00", tz="UTC")


def test_store_verify_load_and_strict_asof(tmp_path: Path) -> None:
    wf.download_points(first_day=FIRST, last_day=LAST, directory=tmp_path, getter=FakeGetter(),
                       sleeper=lambda _s: None)
    manifest = wf.build_store(FIRST, LAST, directory=tmp_path)
    assert set(manifest["report"]["zones"]) == set(DOWNLOAD_ZONES)
    assert wf.verify_store(tmp_path)["days"] == 365
    fr = wf.load_zone_temperature("FR", directory=tmp_path)
    # day 10.03. (CET) ends 10.03. 23:00 UTC, + 1 h lag → available from 11.03. 00:00 UTC (strictly after)
    decision = pd.DatetimeIndex(["2021-03-10 16:15", "2021-03-11 00:00", "2021-03-11 00:01"], tz="UTC")
    seen = wf.temperature_asof(fr, decision)
    assert seen["temp_date"].tolist() == [pd.Timestamp("2021-03-09"), pd.Timestamp("2021-03-09"),
                                          pd.Timestamp("2021-03-10")]
    cut = wf.load_zone_temperature("FR", directory=tmp_path, as_of="2021-03-11 00:00")
    assert cut.index.max() == pd.Timestamp("2021-03-10")
    path = tmp_path / wf.ZONES_FILE
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(wf.WeatherDataError):
        wf.load_zone_temperature("FR", directory=tmp_path)
    raw = wf.raw_path(wf.WEATHER_POINTS[0], FIRST, LAST, tmp_path)
    assert json.loads(gzip.decompress(raw.read_bytes()))["daily_units"]["temperature_2m_mean"] == "°C"


# ---------------------------------------------------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------------------------------------------------
def yahoo_like(ticker: str, start: str, end: str | None, currency: str = "EUR", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed + len(ticker))
    days = pd.bdate_range(start, pd.Timestamp(end) - pd.Timedelta(days=1), tz="Europe/Berlin")
    base = rng.normal(0, 0.01, len(days))
    if ticker == "^STOXX":
        rng2 = np.random.default_rng(seed)
        base = rng2.normal(0, 0.01, len(days))
    if ticker == "EXSA.DE":
        rng2 = np.random.default_rng(seed)
        base = rng2.normal(0, 0.01, len(days)) + rng.normal(0, 0.0005, len(days))
    close = 50.0 * np.exp(np.cumsum(base))
    frame = pd.DataFrame({"Open": close, "High": close * 1.005, "Low": close * 0.995, "Close": close,
                          "Adj Close": close, "Volume": 0.0 if ticker.startswith("^") else 1000.0,
                          "Dividends": 0.0, "Stock Splits": 0.0}, index=days)
    if ticker == "EXH9.DE":
        frame.iloc[100, frame.columns.get_loc("Dividends")] = 0.5
    frame.attrs["currency"] = currency
    return frame


def test_benchmarks_fetch_store_load(tmp_path: Path) -> None:
    manifest = bf.fetch_and_store("2021-01-01", "2021-12-31", directory=tmp_path, fetcher=yahoo_like)
    assert manifest["tracking_check"]["ok"] and manifest["tracking_check"]["corr_daily_returns"] > 0.95
    frame = bf.load_benchmarks(tmp_path)
    assert set(frame["ticker"]) == {"EXH9.DE", "EXSA.DE", "^STOXX"}
    index_rows = frame[frame["ticker"] == "^STOXX"]
    assert index_rows["live"].all()                                   # an index has no volume: live = close > 0
    exh9 = frame[frame["ticker"] == "EXH9.DE"].set_index("date")
    ex_day = exh9.index[100]
    total = exh9["close"].pct_change().loc[ex_day]
    raw = exh9["close_raw"]
    assert total == pytest.approx((raw.loc[ex_day] + 0.5) / raw.iloc[99] - 1.0)   # total return across the ex-date
    wide = bf.benchmark_wide(frame)
    assert list(wide.columns) == ["EXH9.DE", "EXSA.DE", "^STOXX"]
    path = tmp_path / bf.ADJUSTED_FILE
    path.write_bytes(path.read_bytes()[:-5] + b"xxxxx")
    with pytest.raises(bf.BenchmarkDataError):
        bf.load_benchmarks(tmp_path)


def test_benchmarks_reject_wrong_currency(tmp_path: Path) -> None:
    def usd(ticker: str, start: str, end: str | None) -> pd.DataFrame:
        return yahoo_like(ticker, start, end, currency="USD" if ticker == "EXH9.DE" else "EUR")

    with pytest.raises(bf.BenchmarkDataError, match="Währung"):
        bf.fetch_and_store("2021-01-01", "2021-06-30", directory=tmp_path, fetcher=usd)
