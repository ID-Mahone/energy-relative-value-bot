import logging
import requests
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Geographische Mitte Deutschlands / Erzeuger-Schwerpunkt
LATITUDE = 51.1657
LONGITUDE = 10.4515

class WeatherForecastVetoEngine:
    """Subsystem 3: Forward-Looking Weather & Renewable Forecast Veto Engine."""

    def __init__(self, threshold_z: float = 1.8):
        self.threshold_z = threshold_z

    def fetch_weather_series() -> pd.DataFrame:
        """Fetches past 14 days historical baseline + next 48 hours forecast from Open-Meteo."""
        params = {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "hourly": ["wind_speed_100m", "shortwave_radiation"],
            "past_days": 14,
            "forecast_days": 2,
            "timezone": "UTC"
        }
        try:
            res = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=10)
            res.raise_for_status()
            data = res.json()["hourly"]
            
            df = pd.DataFrame({
                "timestamp": pd.to_datetime(data["time"], utc=True),
                "wind_100m": data["wind_speed_100m"],
                "solar_radiation": data["shortwave_radiation"]
            }).set_index("timestamp")
            return df
        except Exception as e:
            logger.warning(f"⚠️ Open-Meteo Forecast API request failed: {e}. Weather veto skipped.")
            return pd.DataFrame()

    def evaluate_veto(self, raw_signal: str) -> tuple[bool, float, str]:
        """Evaluates whether the 48h forward weather forecast invalidates the trade signal.

        Returns:
            (veto_active: bool, z_score: float, reason: str)
        """
        if raw_signal == "HOLD":
            return False, 0.0, "NONE"

        df = self.fetch_weather_series()
        if df.empty or len(df) < 100:
            return False, 0.0, "NO_DATA"

        # Combined Renewable Proxy: Wind (80% Weight) + Solar (20% Weight)
        renewable_proxy = (df["wind_100m"] * 0.8) + (df["solar_radiation"] * 0.05)

        now_utc = pd.Timestamp.now(tz="UTC")
        historical_baseline = renewable_proxy.loc[:now_utc]
        forward_48h = renewable_proxy.loc[now_utc:]

        if historical_baseline.empty or forward_48h.empty:
            return False, 0.0, "INSUFFICIENT_TIME_WINDOW"

        mean_hist = historical_baseline.mean()
        std_hist = historical_baseline.std() + 1e-8

        mean_forecast = forward_48h.mean()
        z_weather = float((mean_forecast - mean_hist) / std_hist)

        veto_active = False
        veto_reason = "NONE"

        if raw_signal == "BUY_PAIR" and z_weather >= self.threshold_z:
            veto_active = True
            veto_reason = f"Forecast Veto: Renewable Oversupply (Z={z_weather:.2f})"
        elif raw_signal == "SELL_PAIR" and z_weather <= -self.threshold_z:
            veto_active = True
            veto_reason = f"Forecast Veto: Dunkelflaute Surge (Z={z_weather:.2f})"

        return veto_active, round(z_weather, 2), veto_reason
