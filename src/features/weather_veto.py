"""Subsystem 3: pair-differential weather / renewable-generation forecast veto."""

from __future__ import annotations

import logging

import pandas as pd

from src.config import WEATHER_VETO_DELTA_Z
from src.data_fetchers.multi_region_weather import MultiRegionWeatherFetcher
from src.features.exposure_matrix import UTILITY_EXPOSURE, UtilityExposure

logger = logging.getLogger(__name__)

_DEFAULT_EXPOSURE: UtilityExposure = {"cluster": "", "w_wind": 0.5, "w_solar": 0.3, "w_hdd": 0.2}


class WeatherForecastVetoEngine:
    """Vetoes pair entries when the 48h generation forecasts of both legs diverge strongly."""

    def __init__(self, threshold_delta_z: float = WEATHER_VETO_DELTA_Z) -> None:
        self.threshold_delta_z = threshold_delta_z
        self.fetcher = MultiRegionWeatherFetcher()

    @staticmethod
    def _generation_index(ticker: str, df: pd.DataFrame) -> pd.Series:
        """Exposure-weighted supply (wind + solar) minus heating demand (HDD)."""
        exp = UTILITY_EXPOSURE.get(ticker, _DEFAULT_EXPOSURE)
        return (df["wind_power_factor"] * exp["w_wind"] + df["solar_power_factor"] * exp["w_solar"]
                - (df["hdd"] / 15.0) * exp["w_hdd"])

    @staticmethod
    def _forecast_zscore(index_series: pd.Series, now_utc: pd.Timestamp) -> float:
        """(mean of forecast window - mean of 14d history) / std of history."""
        hist, fwd = index_series.loc[:now_utc], index_series.loc[now_utc:]
        if fwd.empty or hist.empty:
            return 0.0
        return float((fwd.mean() - hist.mean()) / (hist.std() + 1e-8))

    def evaluate_pair_veto(self, stock_a: str, stock_b: str, raw_signal: str) -> tuple[bool, float, str]:
        """Return ``(veto_active, delta_z, reason)`` for a BUY_PAIR / SELL_PAIR signal."""
        if raw_signal not in ("BUY_PAIR", "SELL_PAIR"):
            return False, 0.0, "NONE"
        exp_a, exp_b = UTILITY_EXPOSURE.get(stock_a), UTILITY_EXPOSURE.get(stock_b)
        if not exp_a or not exp_b:
            return False, 0.0, "EXPOSURE_NOT_FOUND"

        clusters = self.fetcher.fetch_all_clusters()
        df_a, df_b = clusters.get(exp_a["cluster"]), clusters.get(exp_b["cluster"])
        if df_a is None or df_b is None or df_a.empty or df_b.empty:
            return False, 0.0, "WEATHER_DATA_MISSING"

        now_utc = pd.Timestamp.now(tz="UTC")
        z_a = self._forecast_zscore(self._generation_index(stock_a, df_a), now_utc)
        z_b = self._forecast_zscore(self._generation_index(stock_b, df_b), now_utc)
        delta_z = z_a - z_b

        if raw_signal == "BUY_PAIR" and delta_z >= self.threshold_delta_z:
            return True, round(delta_z, 2), (
                f"Quant Weather Veto: {stock_a} Physical Power Surge vs {stock_b} (ΔZ={delta_z:.2f})")
        if raw_signal == "SELL_PAIR" and delta_z <= -self.threshold_delta_z:
            return True, round(delta_z, 2), (
                f"Quant Weather Veto: {stock_a} Physical Deficit/Demand Spike vs {stock_b} (ΔZ={delta_z:.2f})")
        return False, round(delta_z, 2), "NONE"
