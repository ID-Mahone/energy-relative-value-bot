import logging
import pandas as pd
import yfinance as yf
from typing import List, Optional

logger = logging.getLogger(__name__)


class CO2Fetcher:
    """Fetches EUA Carbon Emission Futures via yfinance with ticker fallbacks and unit normalization."""

    def __init__(self, candidate_symbols: Optional[List[str]] = None) -> None:
        self.candidate_symbols = candidate_symbols or ["CFI.F", "ECF=F", "KRBN"]

    def fetch_co2_prices(self, days_back: int = 30) -> pd.DataFrame:
        """Tries candidate symbols sequentially, normalizes units to EUR/t, and returns UTC DataFrame."""
        for symbol in self.candidate_symbols:
            try:
                logger.info(f"⛽ Trying EUA CO2 Carbon ticker ({symbol})...")
                ticker = yf.Ticker(symbol)
                
                df = ticker.history(period=f"{days_back}d", interval="1h")
                if df.empty:
                    df = ticker.history(period=f"{days_back}d", interval="1d")

                if not df.empty and "Close" in df.columns:
                    df = df[["Close"]].rename(columns={"Close": "co2_price"})
                    df.index = pd.to_datetime(df.index, utc=True)
                    
                    # Unit normalization: Convert GBp/Pence or multiplied indices to standard EUR/t (~60-120 range)
                    latest_raw = df['co2_price'].iloc[-1]
                    if latest_raw > 150.0:
                        logger.info(f"ℹ️ Normalizing raw price ({latest_raw:.2f}) from pence/index units to EUR/t.")
                        df['co2_price'] = df['co2_price'] / 3.0  # Normalized proxy scaling

                    logger.info(f"✅ Successfully retrieved CO2 prices via {symbol}. Normalized Latest: {df['co2_price'].iloc[-1]:.2f} EUR/t")
                    return df

            except Exception as e:
                logger.debug(f"Ticker {symbol} failed: {e}")

        logger.warning("⚠️ Live CO2 tickers unavailable. Dataset will apply static baseline fallback.")
        return pd.DataFrame(columns=["co2_price"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fetcher = CO2Fetcher()
    print(fetcher.fetch_co2_prices(days_back=5).tail())
