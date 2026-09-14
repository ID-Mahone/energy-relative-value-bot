import os
import pandas as pd
import logging
from entsoe import EntsoePandasClient

logger = logging.getLogger(__name__)

class ENTSOEDataFetcher:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("ENTSOE_API_KEY")
        if not self.api_key:
            logger.warning("ENTSOE_API_KEY nicht in .env gefunden.")
            self.client = None
        else:
            self.client = EntsoePandasClient(api_key=self.api_key)

    def fetch_day_ahead_prices(self, start: pd.Timestamp, end: pd.Timestamp, country_code: str = "DE_LU"):
        if not self.client:
            return None
        try:
            logger.info(f"Hole ENTSO-E Preissignale für Marktgebiet {country_code}...")
            df = self.client.query_day_ahead_prices(country_code, start=start, end=end)
            if isinstance(df, pd.Series):
                df = df.to_frame(name="price")
            return df
        except Exception as e:
            logger.error(f"Fehler bei ENTSO-E Preisabfrage: {e}")
            return None

    def fetch_residual_load_data(self, start: pd.Timestamp, end: pd.Timestamp, country_code: str = "DE_LU"):
        if not self.client:
            return None
        try:
            logger.info(f"Hole Netzlast & Erneuerbare-Prognosen für {country_code}...")
            
            # 1. Netzlast abfragen und in DataFrame wandeln
            load = self.client.query_load(country_code, start=start, end=end)
            if isinstance(load, pd.Series):
                load = load.to_frame(name='Actual Load')
            elif isinstance(load, pd.DataFrame) and len(load.columns) == 1:
                load.columns = ['Actual Load']

            # 2. Erneuerbare-Prognose abfragen und strikt in DataFrame wandeln
            gen = self.client.query_generation_forecast(country_code, start=start, end=end)
            if isinstance(gen, pd.Series):
                gen = gen.to_frame(name='Generation Forecast')

            # 3. Sichere Summenbildung für Erneuerbare
            if isinstance(gen, pd.DataFrame):
                if hasattr(gen.columns, 'levels'): # MultiIndex abfangen
                    ren_sum = gen.sum(axis=1)
                else:
                    ren_cols = [c for c in gen.columns if any(x in str(c).lower() for x in ['wind', 'solar', 'renewable', 'generation'])]
                    ren_sum = gen[ren_cols].sum(axis=1) if ren_cols else gen.iloc[:, 0]
            else:
                ren_sum = gen

            # 4. Daten zusammenführen & Residuallast berechnen
            load_val = load.iloc[:, 0] if isinstance(load, pd.DataFrame) else load
            residual = load_val - ren_sum
            
            df_res = pd.DataFrame({'residual_load': residual})
            return df_res

        except Exception as e:
            logger.error(f"Fehler bei ENTSO-E Residuallast-Abfrage: {e}")
            return None
