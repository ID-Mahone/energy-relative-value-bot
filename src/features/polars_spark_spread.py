"""Vectorised Clean Spark Spread (CSS) and rolling z-score in Polars.

CSS = P_power - P_gas / η - P_CO2 · f_CO2 ; z = (CSS - mean_168) / std_168.
"""

from __future__ import annotations

import pandas as pd
import polars as pl

CSS_ZSCORE_WINDOW: int = 168
CSS_ZSCORE_MIN_SAMPLES: int = 24


class PolarsSparkSpreadEngine:
    """Computes the Clean Spark Spread and its rolling z-score."""

    def __init__(self, efficiency: float = 0.55, co2_factor: float = 0.0) -> None:
        self.efficiency = efficiency
        self.co2_factor = co2_factor

    def _clean_frame(self, df: pd.DataFrame | None, val_name: str) -> pd.DataFrame:
        """Normalise an arbitrary price frame to columns ``timestamp`` (UTC) and ``val_name``."""
        if df is None or df.empty:
            return pd.DataFrame()

        d = df.copy()
        if isinstance(d.index, pd.DatetimeIndex) or str(d.index.name).lower() in ["timestamp", "date", "datetime", "index"]:
            d = d.reset_index()

        cols = [str(c) for c in d.columns]
        cols_lower = [c.lower() for c in cols]

        # Identify time column
        time_idx = None
        for candidate in ["timestamp", "date", "datetime", "time", "index"]:
            if candidate in cols_lower:
                time_idx = cols_lower.index(candidate)
                break
        if time_idx is None:
            time_idx = 0

        time_col = cols[time_idx]

        # Identify value column
        val_col = None
        for candidate in ["price", "close", "settle", "value", "val"]:
            for idx, col_l in enumerate(cols_lower):
                if idx != time_idx and candidate in col_l:
                    val_col = cols[idx]
                    break
            if val_col:
                break

        if val_col is None:
            remaining = [cols[i] for i in range(len(cols)) if i != time_idx]
            val_col = remaining[0] if remaining else time_col

        clean_df = pd.DataFrame({
            "timestamp": pd.to_datetime(d[time_col], utc=True, errors="coerce"),
            val_name: pd.to_numeric(d[val_col], errors="coerce")
        }).dropna()

        return clean_df

    def compute_features(
        self, df_power: pd.DataFrame, df_gas: pd.DataFrame, df_co2: pd.DataFrame | None = None,
    ) -> pl.DataFrame:
        """Inner-join power and gas on timestamp and compute ``css`` and ``css_zscore``.

        CO2 (optional) is joined as-of backward (no look-ahead); a missing CO2
        price at the start of the sample is treated as 0 rather than back-filled.
        """
        p_clean = self._clean_frame(df_power, "power_price")
        g_clean = self._clean_frame(df_gas, "gas_price")

        if p_clean.empty or g_clean.empty:
            return pl.DataFrame()

        # Convert to Polars with uniform timestamp precision (us, UTC)
        pl_power = pl.from_pandas(p_clean).with_columns(
            pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
        )
        pl_gas = pl.from_pandas(g_clean).with_columns(
            pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
        )

        # Inner join power & gas
        pl_merged = pl_power.join(pl_gas, on="timestamp", how="inner").sort("timestamp")

        if len(pl_merged) == 0:
            return pl.DataFrame()

        # Handle optional CO2 data (e.g. EUA Futures)
        if df_co2 is not None and not df_co2.empty and self.co2_factor > 0:
            c_clean = self._clean_frame(df_co2, "co2_price")
            if not c_clean.empty:
                pl_co2 = pl.from_pandas(c_clean).with_columns(
                    pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
                ).sort("timestamp")

                pl_merged = pl_merged.join_asof(pl_co2, on="timestamp", strategy="backward")

                pl_merged = pl_merged.with_columns(
                    pl.col("co2_price").forward_fill().fill_null(0.0)
                )

                pl_result = pl_merged.with_columns([
                    (pl.col("power_price") - (pl.col("gas_price") / self.efficiency) - (pl.col("co2_price") * self.co2_factor)).alias("css")
                ])
            else:
                pl_result = pl_merged.with_columns([
                    (pl.col("power_price") - (pl.col("gas_price") / self.efficiency)).alias("css")
                ])
        else:
            pl_result = pl_merged.with_columns([
                (pl.col("power_price") - (pl.col("gas_price") / self.efficiency)).alias("css")
            ])

        if len(pl_result) == 0:
            return pl.DataFrame()

        # Rolling 168h Z-Score Calculation
        pl_result = pl_result.with_columns([
            pl.col("css").rolling_mean(window_size=CSS_ZSCORE_WINDOW, min_samples=CSS_ZSCORE_MIN_SAMPLES).alias("css_mean"),
            pl.col("css").rolling_std(window_size=CSS_ZSCORE_WINDOW, min_samples=CSS_ZSCORE_MIN_SAMPLES).alias("css_std")
        ])

        pl_result = pl_result.with_columns([
            ((pl.col("css") - pl.col("css_mean")) / (pl.col("css_std") + 1e-8)).alias("css_zscore")
        ]).fill_null(0.0)

        return pl_result
