"""Daily TTF natural-gas futures prices (yfinance) for dashboard CSS analytics."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

try:
    from yfinance.exceptions import YFException as _YFException
except ImportError:  # pragma: no cover - older yfinance
    class _YFException(Exception):  # type: ignore[no-redef]
        """Placeholder when yfinance has no exception hierarchy."""

logger = logging.getLogger(__name__)


class GasFetcher:
    """Fetches TTF natural-gas futures settlement prices."""

    def __init__(self, ticker: str = "TTF=F") -> None:
        self.ticker_symbol = ticker

    def fetch_ttf_prices(self, days_back: int = 365) -> pd.DataFrame:
        """Daily closes as a DataFrame with UTC index and column ``gas_price``.

        Returns an empty frame (column ``gas_price``) on failure.
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        logger.info("⛽ Fetching TTF gas prices (%s) from %s to %s...", self.ticker_symbol,
                    start_date.date(), end_date.date())
        try:
            df = yf.Ticker(self.ticker_symbol).history(start=start_date, end=end_date)
        except (_YFException, OSError, ValueError, KeyError) as exc:
            logger.error("❌ Failed to fetch TTF gas data: %s", exc)
            return pd.DataFrame(columns=["gas_price"])
        if df.empty or "Close" not in df.columns:
            logger.warning("⚠️ Received empty DataFrame for TTF gas.")
            return pd.DataFrame(columns=["gas_price"])

        df = df[["Close"]].rename(columns={"Close": "gas_price"})
        index = pd.DatetimeIndex(pd.to_datetime(df.index))
        df.index = index.tz_localize(None).tz_localize("UTC") if index.tz is not None else index.tz_localize("UTC")
        df = df.ffill()  # forward-fill only: back-filling would leak future prices
        logger.info("✅ Successfully fetched %d TTF gas price points.", len(df))
        return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(GasFetcher().fetch_ttf_prices(days_back=30).tail())
