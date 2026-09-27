import os
import logging
import sqlite3
import pandas as pd
from pathlib import Path
from entsoe import EntsoePandasClient
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "energy_bot.db"

class ENTSOEDataFetcher:
    def __init__(self, db_path: Path = DB_PATH):
        self.api_key = os.getenv("ENTSOE_API_KEY")
        self.db_path = db_path
        if not self.api_key:
            logger.error("❌ ENTSOE_API_KEY nicht in der .env-Datei gefunden!")
            self.client = None
        else:
            self.client = EntsoePandasClient(api_key=self.api_key)
        self._init_cache_db()

    def _init_cache_db(self):
        """Initialisiert die Caching-Tabelle für ENTSO-E Zeitreihen."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS entsoe_cache (
                timestamp TEXT PRIMARY KEY,
                power_price_eur_mwh REAL,
                residual_load_mw REAL,
                wind_mw REAL,
                solar_mw REAL,
                last_updated DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()

    def _get_latest_cached_timestamp(self) -> pd.Timestamp:
        """Ermittelt den aktuellsten Timestamp in der SQLite-Datenbank (immer UTC)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT MAX(timestamp) FROM entsoe_cache WHERE solar_mw IS NOT NULL")
        row = cursor.fetchone()
        conn.close()
        
        if row and row[0]:
            ts = pd.to_datetime(row[0])
            if ts.tzinfo is None:
                ts = ts.tz_localize('UTC')
            else:
                ts = ts.tz_convert('UTC')
            return ts
        return None

    def _save_to_cache(self, df: pd.DataFrame):
        """Speichert/Aktualisiert gefetchte Daten in der SQLite-Tabelle via UPSERT."""
        if df.empty: return
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        df_clean = df.fillna({'power_price_eur_mwh': 50.0, 'residual_load_mw': 30000.0, 'wind_mw': 15000.0, 'solar_mw': 0.0})

        for idx, row in df_clean.iterrows():
            ts_obj = pd.to_datetime(idx)
            if ts_obj.tzinfo is None:
                ts_obj = ts_obj.tz_localize('UTC')
            else:
                ts_obj = ts_obj.tz_convert('UTC')
                
            ts_str = ts_obj.strftime('%Y-%m-%d %H:%M:%S%z')
            price = float(row.get('power_price_eur_mwh', 50.0))
            load = float(row.get('residual_load_mw', 30000.0))
            wind = float(row.get('wind_mw', 15000.0))
            solar = float(row.get('solar_mw', 0.0))

            cursor.execute("""
                INSERT INTO entsoe_cache (timestamp, power_price_eur_mwh, residual_load_mw, wind_mw, solar_mw)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(timestamp) DO UPDATE SET
                    power_price_eur_mwh = COALESCE(excluded.power_price_eur_mwh, entsoe_cache.power_price_eur_mwh),
                    residual_load_mw = COALESCE(excluded.residual_load_mw, entsoe_cache.residual_load_mw),
                    wind_mw = COALESCE(excluded.wind_mw, entsoe_cache.wind_mw),
                    solar_mw = COALESCE(excluded.solar_mw, entsoe_cache.solar_mw),
                    last_updated = CURRENT_TIMESTAMP
            """, (ts_str, price, load, wind, solar))

        conn.commit()
        conn.close()

    def fetch_market_data_incremental(self, start: pd.Timestamp, end: pd.Timestamp, country_code: str = 'DE_LU') -> pd.DataFrame:
        """Holt Daten inkrementell: Lädt nur fehlendes Delta via API und liefert komplette Historie aus SQLite."""
        start_utc = start.tz_convert('UTC') if start.tzinfo else start.tz_localize('UTC')
        end_utc = end.tz_convert('UTC') if end.tzinfo else end.tz_localize('UTC')

        latest_ts = self._get_latest_cached_timestamp()
        
        fetch_start = start_utc
        if latest_ts and latest_ts > start_utc:
            fetch_start = latest_ts - pd.Timedelta(hours=2)
            logger.info(f"⚡ Incremental Cache AKTIV: DB hat Daten bis {latest_ts}. API-Delta Abruf ab {fetch_start.strftime('%Y-%m-%d %H:%M UTC')}.")
        else:
            logger.info(f"🌐 Vollständiger Erst-Abruf von ENTSO-E ({start_utc.strftime('%Y-%m-%d')} bis {end_utc.strftime('%Y-%m-%d')})...")

        if self.client and fetch_start < end_utc:
            try:
                ts_prices = self.client.query_day_ahead_prices(country_code, start=fetch_start, end=end_utc)
                df_p = ts_prices.to_frame(name='power_price_eur_mwh') if isinstance(ts_prices, pd.Series) else pd.DataFrame(ts_prices)
                if not df_p.empty and len(df_p.columns) == 1: df_p.columns = ['power_price_eur_mwh']

                ts_load = self.client.query_load_forecast(country_code, start=fetch_start, end=end_utc)
                if isinstance(ts_load, pd.Series):
                    df_l = ts_load.to_frame(name='residual_load_mw')
                elif isinstance(ts_load, pd.DataFrame):
                    df_l = pd.DataFrame(ts_load.iloc[:, 0])
                    df_l.columns = ['residual_load_mw']
                else:
                    df_l = pd.DataFrame()

                df_gen = self.client.query_generation_forecast(country_code, start=fetch_start, end=end_utc)
                df_r = pd.DataFrame(index=df_p.index if not df_p.empty else df_gen.index)
                
                if isinstance(df_gen, pd.DataFrame):
                    col_names = [str(c) for c in df_gen.columns]
                    wind_indices = [i for i, c in enumerate(col_names) if 'wind' in c.lower()]
                    solar_indices = [i for i, c in enumerate(col_names) if 'solar' in c.lower()]

                    if wind_indices:
                        df_r['wind_mw'] = df_gen.iloc[:, wind_indices].sum(axis=1)
                    if solar_indices:
                        df_r['solar_mw'] = df_gen.iloc[:, solar_indices].sum(axis=1)

                if 'wind_mw' not in df_r.columns: df_r['wind_mw'] = 15000.0
                if 'solar_mw' not in df_r.columns: df_r['solar_mw'] = 0.0

                delta_df = df_p.join(df_l, how='left').join(df_r, how='left')
                self._save_to_cache(delta_df)
                logger.info(f"💾 {len(delta_df)} frische Datensätze in SQLite gecacht.")

            except Exception as e:
                logger.warning(f"⚠️ API Delta Fetch fehlgeschlagen ({e}). Lade bestehenden Cache.")

        conn = sqlite3.connect(self.db_path)
        df_cached = pd.read_sql_query("SELECT timestamp, power_price_eur_mwh, residual_load_mw, wind_mw, solar_mw FROM entsoe_cache", conn)
        conn.close()

        if not df_cached.empty:
            df_cached['timestamp'] = pd.to_datetime(df_cached['timestamp'], utc=True)
            # Deduplizieren nach Timestamp!
            df_cached = df_cached.drop_duplicates(subset=['timestamp'], keep='last')
            df_cached.set_index('timestamp', inplace=True)
            df_cached.sort_index(inplace=True)
            
            df_cached['solar_mw'] = df_cached['solar_mw'].fillna(0.0)
            df_cached['wind_mw'] = df_cached['wind_mw'].fillna(15000.0)
            df_cached['residual_load_mw'] = df_cached['residual_load_mw'].fillna(30000.0)

            filtered = df_cached[ (df_cached.index >= start_utc) & (df_cached.index <= end_utc) ]
            return filtered

        return pd.DataFrame()
