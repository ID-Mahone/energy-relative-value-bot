import logging
import requests
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

# 4 Erzeuger-Cluster
CLUSTERS = {
    "NORTH_SEA": {"lat": 54.0, "lon": 7.0},
    "IBERIA": {"lat": 40.0, "lon": -4.0},
    "FRANCE_CENTRAL": {"lat": 48.8, "lon": 2.33},
    "NORDICS_ALPS": {"lat": 60.0, "lon": 10.0}
}

def apply_turbine_power_curve(wind_speed: np.ndarray, v_cut_in=3.0, v_rated=12.0, v_cut_out=25.0) -> np.ndarray:
    """Calculates normalized wind power output [0.0, 1.0] using a standard non-linear turbine power curve."""
    p_norm = np.zeros_like(wind_speed, dtype=float)
    
    # Region 2: Cubic ramp-up between cut-in and rated speed
    ramp_mask = (wind_speed >= v_cut_in) & (wind_speed < v_rated)
    p_norm[ramp_mask] = (wind_speed[ramp_mask]**3 - v_cut_in**3) / (v_rated**3 - v_cut_in**3)
    
    # Region 3: Rated power plateau
    rated_mask = (wind_speed >= v_rated) & (wind_speed < v_cut_out)
    p_norm[rated_mask] = 1.0
    
    # Region 4: Storm cut-out (speed >= 25 m/s) -> Output drops to 0
    return p_norm

class MultiRegionWeatherFetcher:
    """Institutional Multi-Cluster Open-Meteo Fetcher with physical power curve transformations."""

    def fetch_all_clusters(self) -> dict[str, pd.DataFrame]:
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

                # Physikalische Konvertierung
                # 1. Non-linear Wind Power Capacity Factor (Offshore weight 180m, Onshore 100m)
                df["wind_power_factor"] = apply_turbine_power_curve(df["wind_180m"].values)
                
                # 2. Normalized Solar Factor (kW/m2)
                df["solar_power_factor"] = (df["dni"] / 1000.0).clip(lower=0.0, upper=1.0)
                
                # 3. HDD Demand Shock Proxy (Heating Degree Days base 18°C)
                df["hdd"] = (18.0 - df["temp_2m"]).clip(lower=0.0)

                cluster_results[c_name] = df

            return cluster_results

        except Exception as e:
            logger.error(f"❌ Batch Open-Meteo multi-cluster fetch failed: {e}")
            return {c: pd.DataFrame() for c in CLUSTERS}
