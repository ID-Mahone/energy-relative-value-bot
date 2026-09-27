import logging
import pandas as pd
from datetime import datetime, timedelta, timezone

from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher
from src.legacy_fundamentals.co2_fetcher import CO2Fetcher
import yfinance as yf

logger = logging.getLogger(__name__)


class AlignedDatasetBuilder:
    """Fetches, cleans, and aligns Power, Gas, CO2, Stock, and Index data onto a unified 1h UTC grid."""

    def __init__(self, days_back: int = 30) -> None:
        self.days_back = days_back
        self.entsoe_fetcher = CachedEntsoeFetcher()
        self.co2_fetcher = CO2Fetcher()

    def fetch_and_align_1h(self) -> pd.DataFrame:
        """Fetches all assets and merges them into an aligned hourly DataFrame."""
        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(days=self.days_back)

        # 1. Power Day-Ahead Prices (ENTSO-E)
        df_power = self.entsoe_fetcher.fetch_day_ahead(start_dt, end_dt)
        if df_power.empty:
            logger.error("Failed to fetch Power prices.")
            return pd.DataFrame()
        df_power = df_power.rename(columns={"price": "power_price"})

        # 2. TTF Gas Futures (yfinance)
        df_gas = yf.Ticker("TTF=F").history(period=f"{self.days_back}d", interval="1h")
        if df_gas.empty:
            df_gas = yf.Ticker("TTF=F").history(period=f"{self.days_back}d", interval="1d")
        df_gas = df_gas[["Close"]].rename(columns={"Close": "gas_price"})
        df_gas.index = pd.to_datetime(df_gas.index, utc=True)

        # 3. EUA CO2 Carbon Futures
        df_co2 = self.co2_fetcher.fetch_co2_prices(days_back=self.days_back)

        # 4. Stock & Index Data (RWE.DE & DAX)
        df_rwe = yf.Ticker("RWE.DE").history(period=f"{self.days_back}d", interval="1h")[["Close"]].rename(columns={"Close": "rwe_close"})
        df_dax = yf.Ticker("^GDAXI").history(period=f"{self.days_back}d", interval="1h")[["Close"]].rename(columns={"Close": "dax_close"})

        df_rwe.index = pd.to_datetime(df_rwe.index, utc=True)
        df_dax.index = pd.to_datetime(df_dax.index, utc=True)

        # Merge Pipeline via Forward-Fill to handle different trading hours
        aligned = df_power.join(df_gas, how="left")
        aligned = aligned.join(df_co2, how="left")
        aligned = aligned.join(df_rwe, how="left")
        aligned = aligned.join(df_dax, how="left")

        # Forward fill market prices across non-trading periods, fallback default for CO2 if completely empty
        aligned = aligned.ffill().bfill()
        if "co2_price" not in aligned.columns or aligned["co2_price"].isnull().all():
            aligned["co2_price"] = 70.0  # Baseline static fallback in EUR/t

        return aligned.dropna()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    builder = AlignedDatasetBuilder(days_back=5)
    df = builder.fetch_and_align_1h()
    print(df.tail())
