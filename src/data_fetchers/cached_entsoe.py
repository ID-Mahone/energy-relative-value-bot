import os
import logging
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from entsoe import EntsoePandasClient

logger = logging.getLogger(__name__)

CACHE_DIR = Path("/app/data/cache")
CACHE_FILE = CACHE_DIR / "entsoe_de_lu_day_ahead.parquet"

class CachedEntsoeFetcher:
    """Incremental Parquet Caching Fetcher for ENTSO-E Day-Ahead Prices."""

    def __init__(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.api_key = os.getenv("ENTSOE_API_KEY")

    def fetch_day_ahead(self, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
        # 1. Check if Cache exists
        if CACHE_FILE.exists():
            df_cache = pd.read_parquet(CACHE_FILE)
            cache_max = df_cache.index.max()

            # If cache covers requested range up to last 2 hours, return from disk (<20ms)
            if cache_max >= (end_dt - pd.Timedelta(hours=2)):
                logger.info("⚡ ENTSO-E Data loaded instantly from Parquet Cache.")
                return df_cache.loc[start_dt:end_dt]
            
            # Incremental Fetch: Only query missing delta from API
            logger.info(f"🔄 Updating ENTSO-E Cache delta from {cache_max} to {end_dt}...")
            try:
                client = EntsoePandasClient(api_key=self.api_key)
                ts_delta = client.query_day_ahead_prices("DE_LU", start=pd.Timestamp(cache_max), end=pd.Timestamp(end_dt))
                df_delta = pd.DataFrame({"price": ts_delta.values}, index=ts_delta.index)
                df_delta.index = pd.to_datetime(df_delta.index).tz_convert("UTC")

                # Combine & Deduplicate
                df_updated = pd.concat([df_cache, df_delta])
                df_updated = df_updated[~df_updated.index.duplicated(keep="last")].sort_index()
                df_updated.to_parquet(CACHE_FILE)
                return df_updated.loc[start_dt:end_dt]
            except Exception as e:
                logger.warning(f"⚠️ Incremental API Fetch failed ({e}), serving cache.")
                return df_cache.loc[start_dt:end_dt]

        # 2. Initial Full Load & Cache Creation
        logger.info("📥 Initializing ENTSO-E Full Cache (One-Time API Fetch)...")
        if self.api_key:
            client = EntsoePandasClient(api_key=self.api_key)
            ts = client.query_day_ahead_prices("DE_LU", start=pd.Timestamp(start_dt), end=pd.Timestamp(end_dt))
            df_power = pd.DataFrame({"price": ts.values}, index=ts.index)
            df_power.index = pd.to_datetime(df_power.index).tz_convert("UTC")
            df_power.to_parquet(CACHE_FILE)
            return df_power
        else:
            raise ValueError("ENTSOE_API_KEY missing for initial load.")
