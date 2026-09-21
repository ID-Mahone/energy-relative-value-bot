import logging
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

CLUSTERS = {
    "NORTH_SEA": {"lat": 54.0, "lon": 7.0},
    "IBERIA": {"lat": 40.0, "lon": -4.0},
    "FRANCE_CENTRAL": {"lat": 48.8, "lon": 2.33},
    "NORDICS_ALPS": {"lat": 60.0, "lon": 10.0}
}

def apply_turbine_power_curve(wind_speed: np.ndarray, v_cut_in=3.0, v_rated=12.0, v_cut_out=25.0) -> np.ndarray:
    p_norm = np.zeros_like(wind_speed, dtype=float)
    ramp_mask = (wind_speed >= v_cut_in) & (wind_speed < v_rated)
    p_norm[ramp_mask] = (wind_speed[ramp_mask]**3 - v_cut_in**3) / (v_rated**3 - v_cut_in**3)
    rated_mask = (wind_speed >= v_rated) & (wind_speed < v_cut_out)
    p_norm[rated_mask] = 1.0
    return p_norm

class MultiRegionWeatherFetcher:
    """Institutional Multi-Cluster Fetcher with In-Memory Caching to prevent 429 Rate Limits."""

    _instance_cache = None
    _last_fetched = None

    def fetch_all_clusters(self, force_refresh: bool = False) -> dict[str, pd.DataFrame]:
        # Return cached data if fetched within the last 30 minutes
        if not force_refresh and MultiRegionWeatherFetcher._instance_cache is not None:
            if MultiRegionWeatherFetcher._last_fetched and (datetime.now() - MultiRegionWeatherFetcher._last_fetched) < timedelta(minutes=30):
                return MultiRegionWeatherFetcher._instance_cache

        lats = [c["lat"] for c in CLUSTERS.values()]
        lons = [c["lon"] for c in CLUSTERS.values()]
        cluster_names = list(CLUSTERS.keys())

        params = {
            "latitude": lats,
            "longitude": lons,
            "hourly": ["wind_speed_100m", "wind_speed_180m", "direct_normal_irradiance", "temperature_2m"],
            "models": "icon_seamless",
            "past_days": 14,
            "forecast_days": 2,
            "timezone": "UTC"
        }

        try:
            res = requests.get(OPEN_METEO_URL, params=params, timeout=12)
            res.raise_for_status()
            data_list = res.json()
            if not isinstance(data_list, list):
                data_list = [data_list]

            cluster_results = {}
            for idx, data in enumerate(data_list):
                c_name = cluster_names[idx]
                hourly = data["hourly"]
                
                df = pd.DataFrame({
                    "timestamp": pd.to_datetime(hourly["time"], utc=True),
                    "wind_100m": hourly["wind_speed_100m"],
                    "wind_180m": hourly.get("wind_speed_180m", hourly["wind_speed_100m"]),
                    "dni": hourly["direct_normal_irradiance"],
                    "temp_2m": hourly["temperature_2m"]
                }).set_index("timestamp")

                df["wind_power_factor"] = apply_turbine_power_curve(df["wind_180m"].values)
                df["solar_power_factor"] = (df["dni"] / 1000.0).clip(lower=0.0, upper=1.0)
                df["hdd"] = (18.0 - df["temp_2m"]).clip(lower=0.0)

                cluster_results[c_name] = df

            MultiRegionWeatherFetcher._instance_cache = cluster_results
            MultiRegionWeatherFetcher._last_fetched = datetime.now()
            logger.info("⚡ Open-Meteo multi-cluster weather data fetched & cached in RAM.")
            return cluster_results

        except Exception as e:
            logger.error(f"❌ Batch Open-Meteo fetch failed ({e}). Returning fallback cache if available.")
            return MultiRegionWeatherFetcher._instance_cache or {c: pd.DataFrame() for c in CLUSTERS}
