import logging
import pandas as pd
import numpy as np
from src.data_fetchers.multi_region_weather import MultiRegionWeatherFetcher
from src.features.exposure_matrix import UTILITY_EXPOSURE

logger = logging.getLogger(__name__)

class WeatherForecastVetoEngine:
    """Subsystem 3: Pair-Differential Weather & Renewable Forecast Veto Engine."""

    def __init__(self, threshold_delta_z: float = 1.8):
        self.threshold_delta_z = threshold_delta_z
        self.fetcher = MultiRegionWeatherFetcher()

    def _compute_stock_weather_series(self, ticker: str, cluster_df: pd.DataFrame) -> pd.Series:
        exp = UTILITY_EXPOSURE.get(ticker, {"w_wind": 0.5, "w_solar": 0.3, "w_hdd": 0.2})
        
        # Normierter Erzeugungs-/Nachfrage-Index pro Ticker
        # Wind + Solar drückt Preise (Angebots-Surge), HDD erhöht Nachfrage (Grundlast-Bedarf)
        proxy = (
            (cluster_df["wind_100m"] * exp["w_wind"] * 0.8) +
            (cluster_df["solar"] * exp["w_solar"] * 0.05) -
            (cluster_df["hdd"] * exp["w_hdd"] * 1.2)
        )
        return proxy

    def evaluate_pair_veto(self, stock_a: str, stock_b: str, raw_signal: str) -> tuple[bool, float, str]:
        """Evaluates differential weather stress between Stock A and Stock B (Δ Z_weather = Z_A - Z_B)."""
        if raw_signal == "HOLD":
            return False, 0.0, "NONE"

        clusters = self.fetcher.fetch_all_clusters()
        exp_a = UTILITY_EXPOSURE.get(stock_a)
        exp_b = UTILITY_EXPOSURE.get(stock_b)

        if not exp_a or not exp_b:
            return False, 0.0, "EXPOSURE_NOT_FOUND"

        df_a = clusters.get(exp_a["cluster"])
        df_b = clusters.get(exp_b["cluster"])

        if df_a is None or df_b is None or df_a.empty or df_b.empty:
            return False, 0.0, "WEATHER_DATA_MISSING"

        series_a = self._compute_stock_weather_series(stock_a, df_a)
        series_b = self._compute_stock_weather_series(stock_b, df_b)

        now_utc = pd.Timestamp.now(tz="UTC")

        # Z-Score Stock A
        hist_a, fwd_a = series_a.loc[:now_utc], series_a.loc[now_utc:]
        z_a = (fwd_a.mean() - hist_a.mean()) / (hist_a.std() + 1e-8) if not fwd_a.empty else 0.0

        # Z-Score Stock B
        hist_b, fwd_b = series_b.loc[:now_utc], series_b.loc[now_utc:]
        z_b = (fwd_b.mean() - hist_b.mean()) / (hist_b.std() + 1e-8) if not fwd_b.empty else 0.0

        delta_z = float(z_a - z_b)

        veto_active = False
        veto_reason = "NONE"

        # BUY_PAIR = Buy Stock A, Sell Stock B
        # Wenn Stock A extremen Erzeugungsüberschuss erfährt relative zu Stock B (Δ Z >= 1.8), ist der Abschlag berechtigt!
        if raw_signal == "BUY_PAIR" and delta_z >= self.threshold_delta_z:
            veto_active = True
            veto_reason = f"Weather Veto: {stock_a} Heavy Supply Pressure vs {stock_b} (ΔZ={delta_z:.2f})"
        
        # SELL_PAIR = Sell Stock A, Buy Stock B
        # Wenn Stock A unter Dunkelflaute/Heizdruck steht relative zu Stock B (Δ Z <= -1.8), ist Shorting gefährlich!
        elif raw_signal == "SELL_PAIR" and delta_z <= -self.threshold_delta_z:
            veto_active = True
            veto_reason = f"Weather Veto: {stock_a} Demand Spike vs {stock_b} (ΔZ={delta_z:.2f})"

        return veto_active, round(delta_z, 2), veto_reason
