import polars as pl
import pandas as pd
import numpy as np

class PolarsSparkSpreadEngine:
    def __init__(self, efficiency: float = 0.55):
        self.efficiency = efficiency

    def compute_features(self, df_power: pd.DataFrame, df_gas: pd.DataFrame) -> pl.DataFrame:
        """Computes Clean Spark Spread and rolling Z-Scores using vectorized Polars."""
        if df_power.empty or df_gas.empty:
            return pl.DataFrame()

        # 1. Power Data Normalization
        p_df = df_power.copy()
        if isinstance(p_df.index, pd.DatetimeIndex):
            p_df = p_df.reset_index()
        p_cols = list(p_df.columns)
        p_time_col = p_cols[0]
        p_val_col = "price" if "price" in p_cols else p_cols[1]

        # 2. Gas Data Normalization
        g_df = df_gas.copy()
        if isinstance(g_df.index, pd.DatetimeIndex):
            g_df = g_df.reset_index()
        g_cols = list(g_df.columns)
        g_time_col = g_cols[0]
        g_val_col = "close" if "close" in [str(c).lower() for c in g_cols] else ("price" if "price" in [str(c).lower() for c in g_cols] else g_cols[1])

        # Clean Pandas Frames
        p_clean = pd.DataFrame({
            "timestamp": pd.to_datetime(p_df[p_time_col], utc=True),
            "power_price": pd.to_numeric(p_df[p_val_col], errors="coerce")
        }).dropna()

        g_clean = pd.DataFrame({
            "timestamp": pd.to_datetime(g_df[g_time_col], utc=True),
            "gas_price": pd.to_numeric(g_df[g_val_col], errors="coerce")
        }).dropna()

        if p_clean.empty or g_clean.empty:
            return pl.DataFrame()

        # Convert to Polars and unify timestamp precision to microseconds (us, UTC)
        pl_power = pl.from_pandas(p_clean).with_columns(
            pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
        )
        pl_gas = pl.from_pandas(g_clean).with_columns(
            pl.col("timestamp").cast(pl.Datetime("us", "UTC"))
        )

        # Merge & Compute Clean Spark Spread
        pl_merged = pl_power.join(pl_gas, on="timestamp", how="inner").sort("timestamp")
        if len(pl_merged) == 0:
            return pl.DataFrame()

        pl_result = pl_merged.with_columns([
            (pl.col("power_price") - (pl.col("gas_price") / self.efficiency)).alias("css")
        ])

        pl_result = pl_result.with_columns([
            pl.col("css").rolling_mean(window_size=168, min_samples=24).alias("css_mean"),
            pl.col("css").rolling_std(window_size=168, min_samples=24).alias("css_std")
        ])

        pl_result = pl_result.with_columns([
            ((pl.col("css") - pl.col("css_mean")) / (pl.col("css_std") + 1e-8)).alias("css_zscore")
        ]).fill_null(0.0)

        return pl_result
