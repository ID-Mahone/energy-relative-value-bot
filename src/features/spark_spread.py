import logging
import pandas as pd
import numpy as np

logger: logging.Logger = logging.getLogger(__name__)


class SparkSpreadEngine:
    """Calculates Clean Spark Spread (CSS) and rolling Z-Scores for energy relative value models."""

    def __init__(self, efficiency: float = 0.55) -> None:
        """
        Args:
            efficiency: Thermal efficiency factor of CCGT power plant (default 55%).
        """
        self.efficiency: float = efficiency

    def calculate_css(
        self, df_power: pd.DataFrame, df_gas: pd.DataFrame, rolling_window: int = 30
    ) -> pd.DataFrame:
        """Calculates CSS and rolling Z-score by merging Power and Gas price series.
        
        Args:
            df_power: DataFrame containing 'price' (Electricity €/MWh) with DatetimeIndex UTC.
            df_gas: DataFrame containing 'gas_price' (TTF Gas €/MWh) with DatetimeIndex UTC.
            rolling_window: Days for moving average and standard deviation (Z-Score).
            
        Returns:
            pd.DataFrame with columns ['power_price', 'gas_price', 'css', 'css_zscore'].
        """
        logger.info("⚡ Merging Power and Gas data to compute Clean Spark Spread...")
        
        if df_power.empty or df_gas.empty:
            logger.warning("⚠️ One of the input DataFrames is empty. Returning empty CSS matrix.")
            return pd.DataFrame(columns=["power_price", "gas_price", "css", "css_zscore"])

        # Merge on DatetimeIndex using outer join to align hourly power with daily gas prices
        merged: pd.DataFrame = pd.merge(
            df_power[["price"]].rename(columns={"price": "power_price"}),
            df_gas[["gas_price"]],
            left_index=True,
            right_index=True,
            how="outer"
        )

        # Forward fill gas prices (daily settlement prices apply across hours/weekends)
        merged["gas_price"] = merged["gas_price"].ffill().bfill()
        merged = merged.dropna(subset=["power_price"])

        # Clean Spark Spread Formula: CSS = Power - (Gas / Efficiency)
        merged["css"] = merged["power_price"] - (merged["gas_price"] / self.efficiency)

        # Calculate Rolling Z-Score over the specified window (in 24-hour equivalent periods)
        window_size: int = rolling_window * 24 if len(merged) > rolling_window * 2 else rolling_window
        
        rolling_mean: pd.Series = merged["css"].rolling(window=window_size, min_periods=window_size // 4).mean()
        rolling_std: pd.Series = merged["css"].rolling(window=window_size, min_periods=window_size // 4).std()

        merged["css_zscore"] = (merged["css"] - rolling_mean) / rolling_std.replace(0, np.nan)
        merged["css_zscore"] = merged["css_zscore"].fillna(0.0)

        logger.info(f"✅ Calculated CSS for {len(merged)} datapoints. Latest CSS Z-Score: {merged['css_zscore'].iloc[-1]:.2f}σ")
        return merged


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Quick sanity check with mock data
    dates = pd.date_range("2026-09-01", "2026-09-14", freq="h", tz="UTC")
    power_df = pd.DataFrame({"price": np.random.normal(90, 15, len(dates))}, index=dates)
    
    gas_dates = pd.date_range("2026-09-01", "2026-09-14", freq="D", tz="UTC")
    gas_df = pd.DataFrame({"gas_price": np.random.normal(35, 3, len(gas_dates))}, index=gas_dates)

    engine = SparkSpreadEngine()
    result = engine.calculate_css(power_df, gas_df)
    print(result.tail())
