import logging
import pandas as pd
from datetime import datetime
from typing import Optional
from entsoe import EntsoePandasClient
from src.utils.config import ENTSOE_API_KEY, RAW_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class ENTSOEDataFetcher:
    """Client zum Abrufen von Strommarktdaten der ENTSO-E Transparency Platform."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or ENTSOE_API_KEY
        if not self.api_key or self.api_key == "your_api_key_here":
            logging.warning("Kein gültiger ENTSO-E API-Key gefunden. Bitte in .env eintragen.")
            self.client = None
        else:
            self.client = EntsoePandasClient(api_key=self.api_key)

    def fetch_day_ahead_prices(self, start: pd.Timestamp, end: pd.Timestamp, country_code: str = "DE_LU") -> pd.DataFrame:
        """Holt die Day-Ahead-Strompreise (€/MWh)."""
        if not self.client:
            raise ValueError("API-Key fehlt.")
        logging.info(f"Hole Day-Ahead Preise für {country_code} von {start} bis {end}...")
        df = self.client.query_day_ahead_prices(country_code, start=start, end=end)
        return pd.DataFrame(df, columns=["price_eur_mwh"])

    def fetch_generation_forecast(self, start: pd.Timestamp, end: pd.Timestamp, country_code: str = "DE_LU") -> pd.DataFrame:
        """Holt die Erzeugungsprognosen (Wind, Solar, etc.) in MW."""
        if not self.client:
            raise ValueError("API-Key fehlt.")
        logging.info(f"Hole Erzeugungsprognose für {country_code} von {start} bis {end}...")
        return self.client.query_generation_forecast(country_code, start=start, end=end)

    def fetch_load_forecast(self, start: pd.Timestamp, end: pd.Timestamp, country_code: str = "DE_LU") -> pd.DataFrame:
        """Holt die prognostizierte Gesamtsystemlast in MW."""
        if not self.client:
            raise ValueError("API-Key fehlt.")
        logging.info(f"Hole Lastprognose für {country_code} von {start} bis {end}...")
        df = self.client.query_load_forecast(country_code, start=start, end=end)
        return pd.DataFrame(df, columns=["load_mw"])

if __name__ == "__main__":
    fetcher = ENTSOEDataFetcher()
    print("ENTSO-E Fetcher Modul erfolgreich initialisiert.")
