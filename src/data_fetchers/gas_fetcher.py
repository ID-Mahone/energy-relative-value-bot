import logging
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

logger: logging.Logger = logging.getLogger(__name__)


class GasFetcher:
    """Fetches TTF Natural Gas futures data to derive Clean Spark Spread (CSS)."""

    def __init__(self, ticker: str = "TTF=F") -> None:
        self.ticker_symbol: str = ticker

    def fetch_ttf_prices(self, days_back: int = 365) -> pd.DataFrame:
        """Fetches historical TTF gas settlement prices.
        
        Args:
            days_back: Lookback period in calendar days.
            
        Returns:
            pd.DataFrame with DatetimeIndex (UTC) and column 'gas_price'.
        """
        end_date: datetime = datetime.now()
        start_date: datetime = end_date - timedelta(days=days_back)
        
        logger.info(f"⛽ Fetching TTF Gas prices ({self.ticker_symbol}) from {start_date.date()} to {end_date.date()}...")
        
        try:
            ticker: yf.Ticker = yf.Ticker(self.ticker_symbol)
            df: pd.DataFrame = ticker.history(start=start_date, end=end_date)
            
            if df.empty:
                logger.warning("⚠️ Received empty DataFrame for TTF Gas. Applying fallback handling.")
                return pd.DataFrame(columns=["gas_price"])

            # Clean and standardise DataFrame
            df = df[["Close"]].rename(columns={"Close": "gas_price"})
            df.index = pd.to_datetime(df.index).tz_localize(None).tz_localize("UTC")
            df = df.ffill().bfill()
            
            logger.info(f"✅ Successfully fetched {len(df)} TTF Gas price points.")
            return df
        except Exception as e:
            logger.error(f"❌ Failed to fetch TTF Gas data: {e}")
            return pd.DataFrame(columns=["gas_price"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fetcher = GasFetcher()
    data = fetcher.fetch_ttf_prices(days_back=30)
    print(data.tail())
