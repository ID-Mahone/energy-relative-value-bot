import polars as pl
import pandas as pd
from typing import Optional


class PolarsSparkSpreadEngine:
    """Rust-accelerated Polars engine for Clean Spark Spread (CSS) with CO2 emission factors."""

    def __init__(self, efficiency: float = 0.55, co2_factor: float = 0.37) -> None:
        self.efficiency = efficiency
        self.co2_factor = co2_factor

    def compute_features(
        self, 
        df_power: pd.DataFrame, 
        df_gas: pd.DataFrame, 
        df_co2: Optional[pd.DataFrame] = None
    ) -> pl.DataFrame:
        """Computes true CSS including carbon costs and rolling Z-scores."""
        pl_power = pl.from_pandas(df_power.reset_index(), include_index=False)
        pl_gas = pl.from_pandas(df_gas.reset_index(), include_index=False)

        time_col = pl_power.columns[0]
        pl_power = pl_power.rename({time_col: "timestamp", pl_power.columns[1]: "power_price"})
        pl_gas = pl_gas.rename({time_col: "timestamp", pl_gas.columns[1]: "gas_price"})

        pl_df = pl_power.join(pl_gas, on="timestamp", how="inner")

        if df_co2 is not None and not df_co2.empty:
            pl_co2 = pl.from_pandas(df_co2.reset_index(), include_index=False)
            pl_co2 = pl_co2.rename({time_col: "timestamp", pl_co2.columns[1]: "co2_price"})
            pl_df = pl_df.join(pl_co2, on="timestamp", how="left").with_columns(
                pl.col("co2_price").fill_null(strategy="forward").fill_null(0.0)
            )
        else:
            pl_df = pl_df.with_columns(pl.lit(0.0).alias("co2_price"))

        # Clean Spark Spread Formula: Power - (Gas / eff) - ((co2_factor * CO2) / eff)
        pl_df = pl_df.with_columns(
            (
                pl.col("power_price") 
                - (pl.col("gas_price") / self.efficiency) 
                - ((self.co2_factor * pl.col("co2_price")) / self.efficiency)
            ).alias("css")
        )

        # Rolling Statistics & Z-Scores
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
