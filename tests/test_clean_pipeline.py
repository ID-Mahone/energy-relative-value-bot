"""Pipeline smoke tests: CSS engine, XETRA calendar, ENTSO-E cache (offline)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher, EntsoeFetchError
from src.data_fetchers.market_data import align_hourly_ohlc
from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.risk.timing_guard import TimingGuard


@pytest.fixture
def dummy_market_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic hourly power and gas prices."""
    dates = pd.date_range(start="2026-01-01", periods=48, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    df_power = pd.DataFrame({"price": rng.uniform(40, 90, 48)}, index=dates)
    df_gas = pd.DataFrame({"gas_price": [35.0] * 48}, index=dates)
    return df_power, df_gas


def test_polars_spark_spread_engine(dummy_market_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    df_power, df_gas = dummy_market_data
    df_res = PolarsSparkSpreadEngine(efficiency=0.55).compute_features(df_power, df_gas).to_pandas()
    assert {"css", "css_zscore"} <= set(df_res.columns)
    assert not df_res["css"].isnull().any()


def test_xetra_easter_holiday_calculation() -> None:
    holidays_2026 = TimingGuard.get_xetra_holidays(2026)
    for day in ("2026-01-01", "2026-04-03", "2026-04-06", "2026-05-01"):
        assert pd.Timestamp(day).date() in holidays_2026


def test_market_hours_guard() -> None:
    berlin = ZoneInfo("Europe/Berlin")
    assert TimingGuard.is_market_open(datetime(2026, 9, 24, 10, 5, tzinfo=berlin))
    assert not TimingGuard.is_market_open(datetime(2026, 9, 24, 17, 35, tzinfo=berlin))
    assert not TimingGuard.is_market_open(datetime(2026, 9, 26, 10, 5, tzinfo=berlin))  # Saturday


def test_cached_entsoe_serves_cache_and_resamples_quarter_hours(tmp_path: Path) -> None:
    idx = pd.date_range("2026-01-01", "2026-01-03", freq="15min", tz="UTC")
    pd.DataFrame({"price": np.arange(len(idx), dtype=float)}, index=idx).to_parquet(tmp_path / "da.parquet")
    fetcher = CachedEntsoeFetcher(cache_file=tmp_path / "da.parquet", api_key="")
    df = fetcher.fetch_day_ahead(pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-02", tz="UTC"))
    assert "price" in df.columns
    assert df.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert df["price"].iloc[0] == pytest.approx(1.5)  # mean of the four quarter hours 0..3


def test_cached_entsoe_without_key_or_cache_fails_loudly(tmp_path: Path) -> None:
    fetcher = CachedEntsoeFetcher(cache_file=tmp_path / "missing.parquet", api_key="")
    with pytest.raises(EntsoeFetchError):
        fetcher.fetch_day_ahead(pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-02", tz="UTC"))


def test_offset_bars_are_restamped_causally_onto_the_hour_grid() -> None:
    """A venue stamping bars at hh:55 must share slots with the rest of the universe.

    The bar starting 07:55 closes 08:55 and may only be used in slot 08:00
    (decision at ~09:00) - mapping it to 07:00 would be 55 minutes of look-ahead.
    """
    on_hour = pd.date_range("2026-01-05 08:00", periods=3, freq="h", tz="UTC")
    offset = on_hour - pd.Timedelta(minutes=5)
    union = on_hour.union(offset)
    columns = pd.MultiIndex.from_product([["Open", "High", "Low", "Close"], ["A.DE", "B.VI"]])
    raw = pd.DataFrame(np.nan, index=union, columns=columns)
    for field in ("Open", "High", "Low", "Close"):
        raw.loc[on_hour, (field, "A.DE")] = [1.0, 2.0, 3.0]
        raw.loc[offset, (field, "B.VI")] = [10.0, 20.0, 30.0]

    ohlc = align_hourly_ohlc(raw)
    assert list(ohlc.close.index) == list(on_hour)
    assert bool(ohlc.live.all().all())
    assert ohlc.close["B.VI"].tolist() == [10.0, 20.0, 30.0]
    assert ohlc.restamped_share == {"A.DE": 0.0, "B.VI": 1.0}
