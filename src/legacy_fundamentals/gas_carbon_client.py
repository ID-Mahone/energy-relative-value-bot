import logging
import pandas as pd
import yfinance as yf
from pathlib import Path
from src.legacy_fundamentals._paths import RAW_DATA_DIR

logger = logging.getLogger(__name__)

class MarketDataFetcher:
    def __init__(self, gas_ticker="TTF=F", carbon_ticker="KRBN"):
        self.gas_ticker = gas_ticker
        self.carbon_ticker = carbon_ticker

    def fetch_market_prices(self, period="1mo") -> pd.DataFrame:
        logger.info("Hole TTF Gas- und CO2-Marktdaten von Yahoo Finance...")
        cache_file = RAW_DATA_DIR / "real_gas_carbon_prices.csv"
        
        try:
            gas_data = yf.Ticker(self.gas_ticker).history(period=period)
            gas = gas_data['Close'] if not gas_data.empty and 'Close' in gas_data else pd.Series(dtype=float)
        except Exception as e:
            logger.warning(f"Yahoo Finance Gas API Fehler: {e}")
            gas = pd.Series(dtype=float)

        try:
            carbon_data = yf.Ticker(self.carbon_ticker).history(period=period)
            carbon = carbon_data['Close'] if not carbon_data.empty and 'Close' in carbon_data else pd.Series(dtype=float)
        except Exception as e:
            logger.warning(f"Yahoo Finance Carbon API Fehler: {e}")
            carbon = pd.Series(dtype=float)

        df = pd.DataFrame({'TTF_Gas': gas, 'EUA_Carbon': carbon})
        
        if df.empty or df['TTF_Gas'].isna().all():
            if cache_file.exists():
                logger.info("⚠️ Verwende gecachte Gas/CO2-Daten wegen API-Limitierung.")
                return pd.read_csv(cache_file)
            else:
                logger.warning("Erzeuge temporäre Fallback-Reihe für Gas/CO2.")
                dates = pd.date_range(end=pd.Timestamp.now(), periods=30, freq='D')
                df = pd.DataFrame({'Date': dates, 'TTF_Gas': 35.0, 'EUA_Carbon': 65.0}).set_index('Date')
        
        df.ffill(inplace=True)
        df.bfill(inplace=True)
        df.reset_index(inplace=True)
        if 'index' in df.columns:
            df.rename(columns={'index': 'Date'}, inplace=True)
            
        df.to_csv(cache_file, index=False)
        return df
