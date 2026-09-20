import logging
import pandas as pd
import numpy as np
from src.data_fetchers.multi_region_weather import MultiRegionWeatherFetcher
from src.features.exposure_matrix import UTILITY_EXPOSURE

logger = logging.getLogger(__name__)

class WeatherForecastVetoEngine:
    """Subsystem 3: Pair-Differential Weather & Renewable Power Forecast Veto Engine."""

    def __init__(self, threshold_delta_z: float = 1.8):
        self.threshold_delta_z = threshold_delta_z
        self.fetcher = MultiRegionWeatherFetcher()

    def _compute_utility_generation_index(self, ticker: str, df: pd.DataFrame) -> pd.Series:
        exp = UTILITY_EXPOSURE.get(ticker, {"w_wind": 0.5, "w_solar": 0.3, "w_hdd": 0.2})
        
        # Physikalisch gewichtetes Angebot vs. Nachfrage:
        # Erzeugung (Wind + Solar Factor) drückt Margen, HDD (Heizlast) erhöht Nachfrage
        gen_index = (
            (df["wind_power_factor"] * exp["w_wind"]) +
            (df["solar_power_factor"] * exp["w_solar"]) -
            ((df["hdd"] / 15.0) * exp["w_hdd"])
        )
        return gen_index

    def evaluate_pair_veto(self, stock_a: str, stock_b: str, raw_signal: str) -> tuple[bool, float, str]:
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

        idx_a = self._compute_utility_generation_index(stock_a, df_a)
        idx_b = self._compute_utility_generation_index(stock_b, df_b)

        now_utc = pd.Timestamp.now(tz="UTC")

        # Historical Baseline (14 Tage) vs 48h Forecast Z-Score
        hist_a, fwd_a = idx_a.loc[:now_utc], idx_a.loc[now_utc:]
        z_a = (fwd_a.mean() - hist_a.mean()) / (hist_a.std() + 1e-8) if not fwd_a.empty else 0.0

        hist_b, fwd_b = idx_b.loc[:now_utc], idx_b.loc[now_utc:]
        z_b = (fwd_b.mean() - hist_b.mean()) / (hist_b.std() + 1e-8) if not fwd_b.empty else 0.0

        delta_z = float(z_a - z_b)

        veto_active = False
        veto_reason = "NONE"

        if raw_signal == "BUY_PAIR" and delta_z >= self.threshold_delta_z:
            veto_active = True
            veto_reason = f"Quant Weather Veto: {stock_a} Physical Power Surge vs {stock_b} (ΔZ={delta_z:.2f})"
        
        elif raw_signal == "SELL_PAIR" and delta_z <= -self.threshold_delta_z:
            veto_active = True
            veto_reason = f"Quant Weather Veto: {stock_a} Physical Deficit/Demand Spike vs {stock_b} (ΔZ={delta_z:.2f})"

        return veto_active, round(delta_z, 2), veto_reason
