import polars as pl
import numpy as np
import logging

logger = logging.getLogger(__name__)

class PolarsSparkSpreadEngine:
    """High-performance Polars feature engine for Clean Spark Spread & Z-Score vectorization."""

    def __init__(self, efficiency: float = 0.55) -> None:
        self.efficiency: float = efficiency

    def compute_features(self, df_power_pd, df_gas_pd) -> pl.DataFrame:
        """Converts Pandas inputs to Polars, aligns timestamps, and computes CSS + 720h Rolling Z-Scores."""
        
        # 1. Conversion to Polars DataFrames
        pl_power = pl.from_pandas(df_power_pd.reset_index())
        pl_gas = pl.from_pandas(df_gas_pd.reset_index())

        # Ensure datetime column naming
        time_col_power = pl_power.columns[0]
        time_col_gas = pl_gas.columns[0]

        pl_power = pl_power.rename({time_col_power: "timestamp", "price": "power_price"})
        pl_gas = pl_gas.rename({time_col_gas: "timestamp", "gas_price": "gas_price"})

        # Align timestamp precisions to milliseconds
        pl_power = pl_power.with_columns(pl.col("timestamp").dt.cast_time_unit("ms"))
        pl_gas = pl_gas.with_columns(pl.col("timestamp").dt.cast_time_unit("ms"))

        # 2. Join & Forward Fill Gas Prices across Hourly Power Series
        df_merged = (
            pl_power.join(pl_gas, on="timestamp", how="left")
            .sort("timestamp")
            .with_columns(pl.col("gas_price").forward_fill().backward_fill())
        )

        # 3. Clean Spark Spread Calculation & Rolling 720h (30-day) Z-Scores
        df_features = df_merged.with_columns([
            (pl.col("power_price") - (pl.col("gas_price") / self.efficiency)).alias("css")
        ]).with_columns([
            # Power Rolling Statistics
            pl.col("power_price").rolling_mean(window_size=720, min_periods=48).alias("power_mean"),
            pl.col("power_price").rolling_std(window_size=720, min_periods=48).alias("power_std"),
            # CSS Rolling Statistics
            pl.col("css").rolling_mean(window_size=720, min_periods=48).alias("css_mean"),
            pl.col("css").rolling_std(window_size=720, min_periods=48).alias("css_std")
        ]).with_columns([
            ((pl.col("power_price") - pl.col("power_mean")) / pl.col("power_std")).fill_null(0.0).alias("power_zscore"),
            ((pl.col("css") - pl.col("css_mean")) / pl.col("css_std")).fill_null(0.0).alias("css_zscore")
        ])

        logger.info(f"⚡ Polars Engine processed {len(df_features)} rows in vectorized Rust memory.")
        return df_features
