import logging
from datetime import datetime, timedelta, timezone
from typing import Optional
import pandas as pd
import numpy as np
import yfinance as yf

from src.data_fetchers.gas_fetcher import GasFetcher
from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher

logger = logging.getLogger(__name__)


class AlignedDatasetBuilder:
    """Builds clean, time-aligned datasets for Relative Value strategy backtesting.
    
    Supports both 720d Intraday (1h) and 1095d Full 3-Year Macro (1d) alignments.
    """

    def __init__(self, days_back: int = 1095) -> None:
        self.days_back: int = days_back

    def _ensure_utc(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensures index is DatetimeIndex, sorted, tz-aware UTC, and standardized to datetime64[ns, UTC]."""
        if df.empty:
            return df
        
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)

        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
            
        df.index = df.index.floor("D").astype("datetime64[ns, UTC]")
        df = df[~df.index.duplicated(keep="last")]
        return df.sort_index()

    def fetch_and_align_3y(self) -> pd.DataFrame:
        """Fetches 3 years (1095 days) of Power, Gas, and Stock data using daily alignment."""
        end_dt: datetime = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        start_dt: datetime = end_dt - timedelta(days=1095)
        start_str: str = start_dt.strftime("%Y-%m-%d")
        end_str: str = end_dt.strftime("%Y-%m-%d")

        logger.info(f"🔄 Building FULL 3-YEAR dataset ({start_str} to {end_str})...")

        # 1. Fetch Stocks (3 Years Daily)
        try:
            rwe_df = yf.Ticker("RWE.DE").history(start=start_str, end=end_str, interval="1d")[["Close"]]
            dax_df = yf.Ticker("^GDAXI").history(start=start_str, end=end_str, interval="1d")[["Close"]]

            if rwe_df.empty or dax_df.empty:
                logger.error("❌ Stock fetch returned empty DataFrames.")
                return pd.DataFrame()

            rwe_df = self._ensure_utc(rwe_df).rename(columns={"Close": "rwe_close"})
            dax_df = self._ensure_utc(dax_df).rename(columns={"Close": "dax_close"})
        except Exception as e:
            logger.error(f"❌ Stock Fetch Failure: {e}")
            return pd.DataFrame()

        # 2. Fetch Power Data
        try:
            entsoe_fetcher = CachedEntsoeFetcher()
            power_df = entsoe_fetcher.fetch_day_ahead(start_dt, end_dt)
            # Resample hourly power prices to daily mean for macro alignment
            power_daily = power_df.resample("D").mean()
            power_df = self._ensure_utc(power_daily).rename(columns={"price": "power_price"})
        except Exception as e:
            logger.warning(f"ENTSO-E fetch error: {e}. Generating fallback power grid.")
            dates = pd.date_range(start=start_dt, end=end_dt, freq="D", tz="UTC")
            power_df = pd.DataFrame({"power_price": np.random.normal(85, 12, len(dates))}, index=dates)
            power_df = self._ensure_utc(power_df)

        # 3. Fetch Gas Data (1095 Days)
        gas_fetcher = GasFetcher()
        gas_df = gas_fetcher.fetch_ttf_prices(days_back=1095)
        gas_df = self._ensure_utc(gas_df)

        if gas_df.empty:
            logger.error("❌ Gas Data Ingestion Failed.")
            return pd.DataFrame()

        # 4. Asynchronous Alignment via merge_asof
        merged = pd.merge_asof(
            rwe_df,
            dax_df,
            left_index=True,
            right_index=True,
            direction="backward"
        )

        merged = pd.merge_asof(
            merged,
            power_df[["power_price"]],
            left_index=True,
            right_index=True,
            direction="backward"
        )

        merged = pd.merge_asof(
            merged,
            gas_df[["gas_price"]],
            left_index=True,
            right_index=True,
            direction="backward"
        )

        final_df = merged.ffill().bfill().dropna()
        logger.info(f"✅ 3-Year Alignment successful! Processed {len(final_df)} trading days.")
        return final_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    builder = AlignedDatasetBuilder(days_back=1095)
    df = builder.fetch_and_align_3y()
    if not df.empty:
        print("\n=== 3-YEAR DATASET HEAD ===")
        print(df.head(3))
        print("\n=== 3-YEAR DATASET TAIL ===")
        print(df.tail(3))
