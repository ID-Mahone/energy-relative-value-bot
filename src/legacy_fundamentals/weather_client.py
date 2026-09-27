import logging
import pandas as pd
import requests
from datetime import datetime, timedelta
from src.legacy_fundamentals._paths import RAW_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class WeatherDataFetcher:
    """Holt reale historische Wetterdaten (Wind & Solar Proxy für DE_LU) via Open-Meteo API."""

    def __init__(self, lat: float = 51.1657, lon: float = 10.4515):
        # Geo-Koordinaten für Deutschland (Mitte)
        self.lat = lat
        self.lon = lon
        self.base_url = "https://archive-api.open-meteo.com/v1/archive"

    def fetch_weather_history(self, days: int = 90) -> pd.DataFrame:
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        
        logging.info(f"Hole Wetterdaten von Open-Meteo ({start_date} bis {end_date})...")

        params = {
            "latitude": self.lat,
            "longitude": self.lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ["wind_speed_100m", "shortwave_radiation"],
            "timezone": "UTC"
        }

        response = requests.get(self.base_url, params=params)
        response.raise_for_status()
        data = response.json()

        hourly = data["hourly"]
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(hourly["time"], utc=True),
            "wind_speed_100m_m_s": hourly["wind_speed_100m"],
            "solar_radiation_w_m2": hourly["shortwave_radiation"]
        })

        output_path = RAW_DATA_DIR / "real_weather_data.csv"
        df.to_csv(output_path, index=False)
        logging.info(f"Wetterdaten ({len(df)} Stunden) erfolgreich gespeichert unter {output_path}")
        return df

if __name__ == "__main__":
    fetcher = WeatherDataFetcher()
    df = fetcher.fetch_weather_history()
    print(df.tail(5))
