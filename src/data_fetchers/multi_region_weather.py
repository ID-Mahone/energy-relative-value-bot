import logging
import requests
import pandas as pd

logger = logging.getLogger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

# 4 Geografische Schlüssel-Cluster für Europas Energieerzeugung
REGIONAL_CLUSTERS = {
    "NORTH_SEA": {"lat": 54.0, "lon": 7.0},        # DE, NL, UK Wind Offshore/Onshore
    "IBERIA": {"lat": 40.0, "lon": -4.0},          # ES, PT Solar & Wind
    "FRANCE_CENTRAL": {"lat": 48.8, "lon": 2.33},  # FR, BE Temp & Heiz/Kühl-Last
    "NORDICS_ALPS": {"lat": 60.0, "lon": 10.0}     # NO, SE, AT Hydro & Nordic Wind
}

class MultiRegionWeatherFetcher:
    """Fetches past 14-day baseline and 48-hour forecasts for all 4 EU power clusters."""

    def fetch_all_clusters(self) -> dict[str, pd.DataFrame]:
        cluster_data = {}
        for cluster_name, coords in REGIONAL_CLUSTERS.items():
            params = {
                "latitude": coords["lat"],
                "longitude": coords["lon"],
                "hourly": ["wind_speed_100m", "shortwave_radiation", "temperature_2m"],
                "past_days": 14,
                "forecast_days": 2,
                "timezone": "UTC"
            }
            try:
                res = requests.get(OPEN_METEO_URL, params=params, timeout=10)
                res.raise_for_status()
                hourly = res.json()["hourly"]
                
                df = pd.DataFrame({
                    "timestamp": pd.to_datetime(hourly["time"], utc=True),
                    "wind_100m": hourly["wind_speed_100m"],
                    "solar": hourly["shortwave_radiation"],
                    "temp_2m": hourly["temperature_2m"]
                }).set_index("timestamp")

                # Heating Degree Days Proxy (HDD) für Heizlast: max(0, 18°C - Temp)
                df["hdd"] = (18.0 - df["temp_2m"]).clip(lower=0.0)
                cluster_data[cluster_name] = df
            except Exception as e:
                logger.warning(f"⚠️ Failed to fetch weather for cluster {cluster_name}: {e}")
                cluster_data[cluster_name] = pd.DataFrame()
                
        return cluster_data
