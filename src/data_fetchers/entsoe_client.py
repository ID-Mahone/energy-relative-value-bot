import os
import logging
import pandas as pd
from entsoe import EntsoePandasClient
from dotenv import load_dotenv

load_dotenv()

class ENTSOEDataFetcher:
    """Holt reale Netz- und Preisdaten über die ENTSO-E Transparency Platform API."""

    def __init__(self, country_code: str = 'DE_LU'):
        self.api_key = os.getenv("ENTSOE_API_KEY")
        self.country_code = country_code
        self.client = EntsoePandasClient(api_key=self.api_key) if self.api_key else None

    def fetch_day_ahead_prices(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        """Holt historische und aktuelle Day-Ahead Strompreise (€/MWh)."""
        if not self.client:
            logging.warning("Kein ENTSOE_API_KEY in .env. Überspringe Preisabfrage.")
            return pd.Series(dtype=float)

        try:
            logging.info(f"Hole ENTSO-E Preissignale für Marktgebiet {self.country_code}...")
            prices = self.client.query_day_ahead_prices(self.country_code, start=start, end=end)
            return prices
        except Exception as e:
            logging.error(f"Fehler bei ENTSO-E Preisabfrage: {e}")
            return pd.Series(dtype=float)

    def fetch_residual_load_data(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Holt Gesamtlast und Erneuerbare zur Berechnung der Residuallast (MW)."""
        if not self.client:
            logging.warning("Kein ENTSOE_API_KEY in .env. Überspringe Residuallast-Abfrage.")
            return pd.DataFrame()

        try:
            logging.info(f"Hole Netzlast & Erneuerbare-Prognosen für {self.country_code}...")
            load = self.client.query_load_forecast(self.country_code, start=start, end=end)
            gen_forecast = self.client.query_generation_forecast(self.country_code, start=start, end=end)

            df = pd.DataFrame(index=load.index)
            df['total_load_mw'] = load
            
            # Summiere Wind- & Solareinspeisung
            ren_cols = [c for c in gen_forecast.columns if any(w in str(c).lower() for w in ['wind', 'solar'])]
            df['renewable_gen_mw'] = gen_forecast[ren_cols].sum(axis=1) if ren_cols else 0.0
            df['residual_load_mw'] = df['total_load_mw'] - df['renewable_gen_mw']
            
            return df
        except Exception as e:
            logging.error(f"Fehler bei ENTSO-E Residuallast-Abfrage: {e}")
            return pd.DataFrame()

if __name__ == "__main__":
    fetcher = ENTSOEDataFetcher()
    print(f"ENTSO-E Client initialisiert. Key vorhanden: {bool(fetcher.api_key)}")
