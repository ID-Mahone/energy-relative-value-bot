"""Incremental Parquet cache for ENTSO-E DE-LU day-ahead prices.

Day-ahead prices for delivery day D are published around 12:45 CET on D-1, so
using the price of hour h at time h is causal (no look-ahead). Since
2025-10-01 the DE-LU day-ahead market clears in 15-minute MTUs; prices are
returned as hourly means to stay on the hourly signal grid.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
import requests
from entsoe import EntsoePandasClient

from src.config import CACHE_DIR

try:
    from entsoe.exceptions import NoMatchingDataError as _NoMatchingDataError
except ImportError:  # pragma: no cover - older entsoe-py
    class _NoMatchingDataError(Exception):  # type: ignore[no-redef]
        """Placeholder when entsoe-py has no exception module."""

logger = logging.getLogger(__name__)

CACHE_FILE: Path = CACHE_DIR / "entsoe_de_lu_day_ahead.parquet"
BIDDING_ZONE: str = "DE_LU"
_COVERAGE_TOLERANCE = pd.Timedelta(hours=2)


class EntsoeFetchError(RuntimeError):
    """Raised when day-ahead prices can neither be fetched nor served from cache."""


def _as_utc(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)  # type: ignore[arg-type]
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


class CachedEntsoeFetcher:
    """Fetch DE-LU day-ahead prices with an incremental on-disk cache."""

    def __init__(self, cache_file: Path = CACHE_FILE, api_key: str | None = None) -> None:
        self.cache_file = cache_file
        self.api_key = api_key if api_key is not None else os.getenv("ENTSOE_API_KEY")
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("⚠️ Cannot create ENTSO-E cache directory %s: %s", self.cache_file.parent, exc)

    # -- cache ---------------------------------------------------------------
    def _read_cache(self) -> pd.DataFrame:
        if not self.cache_file.exists():
            return pd.DataFrame(columns=["price"])
        try:
            df = pd.read_parquet(self.cache_file)
        except (OSError, ValueError) as exc:
            logger.error("❌ ENTSO-E cache unreadable (%s) - ignoring it.", exc)
            return pd.DataFrame(columns=["price"])
        df.index = pd.to_datetime(df.index, utc=True)
        return df.sort_index()

    def _write_cache(self, df: pd.DataFrame) -> None:
        tmp = self.cache_file.with_suffix(".tmp.parquet")
        try:
            df.to_parquet(tmp)
            os.replace(tmp, self.cache_file)
        except (OSError, ValueError) as exc:
            logger.warning("⚠️ Could not persist ENTSO-E cache: %s", exc)

    # -- API -------------------------------------------------------------------
    def _query(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        if not self.api_key:
            raise EntsoeFetchError("ENTSOE_API_KEY missing.")
        client = EntsoePandasClient(api_key=self.api_key)
        try:
            series = client.query_day_ahead_prices(BIDDING_ZONE, start=start, end=end)
        except (requests.RequestException, _NoMatchingDataError, ValueError, KeyError) as exc:
            raise EntsoeFetchError(f"ENTSO-E query {start} → {end} failed: {exc}") from exc
        df = pd.DataFrame({"price": series.to_numpy()}, index=pd.to_datetime(series.index, utc=True))
        return df

    @staticmethod
    def _hourly(df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate 15-minute MTUs to hourly means (no-op for hourly data)."""
        if df.empty:
            return df
        return df[["price"]].resample("1h").mean().dropna()

    def fetch_day_ahead(self, start_dt: object, end_dt: object) -> pd.DataFrame:
        """Hourly day-ahead prices (EUR/MWh) for ``[start_dt, end_dt]``, index UTC.

        Only the missing head/tail ranges are queried from the API. If the API
        fails but a cache exists, the cached slice is served with a warning.

        Raises:
            EntsoeFetchError: if no data can be obtained at all.
        """
        start, end = _as_utc(start_dt), _as_utc(end_dt)
        cache = self._read_cache()
        if not cache.empty and cache.index.min() <= start + _COVERAGE_TOLERANCE \
                and cache.index.max() >= end - _COVERAGE_TOLERANCE:
            logger.info("⚡ ENTSO-E data served from Parquet cache.")
            return self._hourly(cache.loc[start:end])

        missing: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        if cache.empty:
            missing.append((start, end))
        else:
            if cache.index.min() > start:
                missing.append((start, cache.index.min()))
            if cache.index.max() < end:
                missing.append((cache.index.max(), end))

        frames = [cache] if not cache.empty else []
        try:
            for range_start, range_end in missing:
                logger.info("🔄 ENTSO-E query %s → %s", range_start, range_end)
                frames.append(self._query(range_start, range_end))
        except EntsoeFetchError as exc:
            if cache.empty:
                raise
            logger.warning("⚠️ %s - serving (partial) cache.", exc)
            return self._hourly(cache.loc[start:end])

        combined = pd.concat(frames).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        self._write_cache(combined)
        return self._hourly(combined.loc[start:end])
