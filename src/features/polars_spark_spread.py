import polars as pl
import pandas as pd


class PolarsSparkSpreadEngine:
    """Rust-accelerated Polars engine for Clean Spark Spread (CSS) and Z-Score calculations."""

    def __init__(self, efficiency: float = 0.55) -> None:
        self.efficiency = efficiency

    def compute_features(self, df_power: pd.DataFrame, df_gas: pd.DataFrame) -> pl.DataFrame:
        """Computes CSS and rolling Z-scores using high-performance Polars vectors."""
        # Convert pandas inputs to Polars DataFrames
        pl_power = pl.from_pandas(df_power.reset_index(), include_index=False)
        pl_gas = pl.from_pandas(df_gas.reset_index(), include_index=False)

        # Standardize column naming
        time_col = pl_power.columns[0]
        power_val_col = pl_power.columns[1]
        gas_val_col = pl_gas.columns[1]

        pl_power = pl_power.rename({time_col: "timestamp", power_val_col: "power_price"})
        pl_gas = pl_gas.rename({time_col: "timestamp", gas_val_col: "gas_price"})

        # Join and compute Clean Spark Spread (CSS)
        pl_df = pl_power.join(pl_gas, on="timestamp", how="inner")
        
        pl_df = pl_df.with_columns(
            (pl.col("power_price") - (pl.col("gas_price") / self.efficiency)).alias("css")
        )

        # Calculate Rolling Mean/Std and Z-Scores using modern Polars min_samples
        pl_df = pl_df.with_columns([
            pl.col("power_price").rolling_mean(window_size=720, min_samples=48).alias("power_mean"),
            pl.col("power_price").rolling_std(window_size=720, min_samples=48).alias("power_std"),
            pl.col("css").rolling_mean(window_size=720, min_samples=48).alias("css_mean"),
            pl.col("css").rolling_std(window_size=720, min_samples=48).alias("css_std")
        ])

        pl_df = pl_df.with_columns([
            ((pl.col("power_price") - pl.col("power_mean")) / pl.col("power_std")).fill_null(0.0).alias("power_zscore"),
            ((pl.col("css") - pl.col("css_mean")) / pl.col("css_std")).fill_null(0.0).alias("css_zscore")
        ])

        return pl_df
