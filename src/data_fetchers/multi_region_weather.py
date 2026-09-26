"""Open-Meteo multi-cluster weather forecasts (DWD ICON seamless) with RAM cache."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, ClassVar, Final

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

OPEN_METEO_URL: Final[str] = "https://api.open-meteo.com/v1/forecast"
CACHE_TTL: Final[timedelta] = timedelta(minutes=30)

CLUSTERS: Final[dict[str, dict[str, float]]] = {
    "NORTH_SEA": {"lat": 54.0, "lon": 7.0},
    "IBERIA": {"lat": 40.0, "lon": -4.0},
    "FRANCE_CENTRAL": {"lat": 48.8, "lon": 2.33},
    "NORDICS_ALPS": {"lat": 60.0, "lon": 10.0},
}


def apply_turbine_power_curve(
    wind_speed: np.ndarray, v_cut_in: float = 3.0, v_rated: float = 12.0, v_cut_out: float = 25.0,
) -> np.ndarray:
    """Normalised turbine output (0..1): cubic ramp between cut-in and rated speed, 0 beyond cut-out."""
    wind = np.asarray(wind_speed, dtype=float)
    p_norm = np.zeros_like(wind, dtype=float)
    ramp = (wind >= v_cut_in) & (wind < v_rated)
    p_norm[ramp] = (wind[ramp] ** 3 - v_cut_in ** 3) / (v_rated ** 3 - v_cut_in ** 3)
    p_norm[(wind >= v_rated) & (wind < v_cut_out)] = 1.0
    return p_norm


class MultiRegionWeatherFetcher:
    """Batch fetcher for all clusters with a 30-minute in-memory cache (avoids HTTP 429)."""

    _instance_cache: ClassVar[dict[str, pd.DataFrame] | None] = None
    _last_fetched: ClassVar[datetime | None] = None

    def fetch_all_clusters(self, force_refresh: bool = False) -> dict[str, pd.DataFrame]:
        """Return per-cluster hourly frames (14 past days + 2 forecast days).

        On failure the last cached result is returned; if there is none, each
        cluster maps to an empty frame (the weather veto then stays inactive).
        """
        cls = type(self)
        if (not force_refresh and cls._instance_cache is not None and cls._last_fetched is not None
                and datetime.now() - cls._last_fetched < CACHE_TTL):
            return cls._instance_cache

        cluster_names = list(CLUSTERS.keys())
        params: dict[str, Any] = {
            "latitude": [c["lat"] for c in CLUSTERS.values()],
            "longitude": [c["lon"] for c in CLUSTERS.values()],
            "hourly": ["wind_speed_100m", "wind_speed_180m", "direct_normal_irradiance", "temperature_2m"],
            "models": "icon_seamless", "past_days": 14, "forecast_days": 2, "timezone": "UTC",
        }
        try:
            response = requests.get(OPEN_METEO_URL, params=params, timeout=12)
            response.raise_for_status()
            data_list = response.json()
            if not isinstance(data_list, list):
                data_list = [data_list]
            results: dict[str, pd.DataFrame] = {}
            for idx, data in enumerate(data_list):
                hourly = data["hourly"]
                df = pd.DataFrame({
                    "timestamp": pd.to_datetime(hourly["time"], utc=True),
                    "wind_100m": hourly["wind_speed_100m"],
                    "wind_180m": hourly.get("wind_speed_180m", hourly["wind_speed_100m"]),
                    "dni": hourly["direct_normal_irradiance"],
                    "temp_2m": hourly["temperature_2m"],
                }).set_index("timestamp")
                df["wind_power_factor"] = apply_turbine_power_curve(df["wind_180m"].to_numpy(dtype=float))
                df["solar_power_factor"] = (df["dni"] / 1000.0).clip(lower=0.0, upper=1.0)
                df["hdd"] = (18.0 - df["temp_2m"]).clip(lower=0.0)
                results[cluster_names[idx]] = df
        except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
            logger.error("❌ Batch Open-Meteo fetch failed (%s). Returning fallback cache if available.", exc)
            return cls._instance_cache or {c: pd.DataFrame() for c in CLUSTERS}

        cls._instance_cache = results
        cls._last_fetched = datetime.now()
        logger.info("⚡ Open-Meteo multi-cluster weather data fetched & cached in RAM.")
        return results
