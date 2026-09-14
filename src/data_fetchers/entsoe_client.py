import os
import logging
import pandas as pd
from entsoe import EntsoePandasClient
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

class ENTSOEDataFetcher:
    def __init__(self):
        self.api_key = os.getenv("ENTSOE_API_KEY")
        if not self.api_key:
            logger.error("❌ ENTSOE_API_KEY nicht in der .env-Datei gefunden!")
            self.client = None
        else:
            self.client = EntsoePandasClient(api_key=self.api_key)

    def fetch_day_ahead_prices(self, start: pd.Timestamp, end: pd.Timestamp, country_code: str = 'DE_LU') -> pd.DataFrame:
        if not self.client: return pd.DataFrame()
        try:
            logger.info(f"Hole ENTSO-E Preissignale für Marktgebiet {country_code} ({start.strftime('%Y-%m-%d')} bis {end.strftime('%Y-%m-%d')})...")
            ts = self.client.query_day_ahead_prices(country_code, start=start, end=end)
            if isinstance(ts, pd.Series):
                df = ts.to_frame(name='power_price_eur_mwh')
            else:
                df = pd.DataFrame(ts)
                df.columns = ['power_price_eur_mwh'] if len(df.columns) == 1 else df.columns
            return df
        except Exception as e:
            logger.error(f"Fehler beim Holen der ENTSO-E Strompreise: {e}")
            return pd.DataFrame()

    def fetch_residual_load_data(self, start: pd.Timestamp, end: pd.Timestamp, country_code: str = 'DE_LU') -> pd.DataFrame:
        if not self.client: return pd.DataFrame()
        try:
            logger.info(f"Hole Netzlast & Erneuerbare-Prognosen für {country_code}...")
            ts_load = self.client.query_load_forecast(country_code, start=start, end=end)
            
            if isinstance(ts_load, pd.Series):
                df_load = ts_load.to_frame(name='residual_load_mw')
            elif isinstance(ts_load, pd.DataFrame):
                # Falls mehrere Spalten geliefert werden, nimm die erste relevante oder bilde die Summe/Mittelwert
                df_load = pd.DataFrame(ts_load.iloc[:, 0])
                df_load.columns = ['residual_load_mw']
            else:
                df_load = pd.DataFrame()
            return df_load
        except Exception as e:
            logger.error(f"Fehler beim Holen der Netzlast: {e}")
            return pd.DataFrame()

    def fetch_renewable_forecast(self, start: pd.Timestamp, end: pd.Timestamp, country_code: str = 'DE_LU') -> pd.DataFrame:
        if not self.client: return pd.DataFrame()
        try:
            logger.info(f"Hole echte Wind- & Solar-Erzeugungsprognosen für {country_code}...")
            df_gen = self.client.query_generation_forecast(country_code, start=start, end=end)
            
            if isinstance(df_gen, pd.Series):
                return df_gen.to_frame(name='wind_mw')

            wind_cols = [c for c in df_gen.columns if 'Wind' in str(c)]
            solar_cols = [c for c in df_gen.columns if 'Solar' in str(c)]
            
            res_df = pd.DataFrame(index=df_gen.index)
            if wind_cols:
                res_df['wind_mw'] = df_gen[wind_cols].sum(axis=1)
            if solar_cols:
                res_df['solar_mw'] = df_gen[solar_cols].sum(axis=1)

            return res_df
        except Exception as e:
            logger.warning(f"Konnte Erneuerbare-Prognosen von ENTSO-E nicht laden ({e}). Verwende Fallback.")
            return pd.DataFrame()
