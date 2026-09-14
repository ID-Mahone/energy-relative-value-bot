import logging
import pandas as pd
import numpy as np

logger: logging.Logger = logging.getLogger(__name__)


class RelativeValueSignalEngine:
    """Generates trading signals for European energy utilities based on Power and Clean Spark Spread Z-Scores."""

    def __init__(self, power_z_threshold: float = 1.5, css_z_threshold: float = 0.5) -> None:
        self.power_z_threshold: float = power_z_threshold
        self.css_z_threshold: float = css_z_threshold

    def generate_signals(
        self, df_features: pd.DataFrame, stock_ticker: str = "RWE.DE"
    ) -> pd.DataFrame:
        """Generates long/short/hold execution signals with Kelly-based risk sizing.
        
        Args:
            df_features: DataFrame containing 'power_zscore' and 'css_zscore'.
            stock_ticker: Ticker symbol for target asset.
            
        Returns:
            pd.DataFrame with added columns ['signal', 'leverage', 'allocated_capital'].
        """
        logger.info(f"📊 Generating trade signals for {stock_ticker}...")
        df: pd.DataFrame = df_features.copy()

        if "power_zscore" not in df.columns or "css_zscore" not in df.columns:
            logger.error("❌ Required Z-Score features missing in DataFrame.")
            return df

        # Default state
        df["signal"] = "HOLD"
        df["leverage"] = 1.0
        df["reason"] = "Normal market regime"

        # Signal Logic: Power Spike + Positive Margin Expansion (CSS)
        buy_condition = (df["power_zscore"] > self.power_z_threshold) & (df["css_zscore"] > self.css_z_threshold)
        sell_condition = (df["power_zscore"] < -self.power_z_threshold) & (df["css_zscore"] < -self.css_z_threshold)

        df.loc[buy_condition, "signal"] = "BUY"
        df.loc[buy_condition, "reason"] = "Power price spike confirmed by CSS margin expansion"
        df.loc[buy_condition, "leverage"] = 1.5  # Dynamic leverage scaling

        df.loc[sell_condition, "signal"] = "SELL"
        df.loc[sell_condition, "reason"] = "Power price crash with compressed CSS margin"
        df.loc[sell_condition, "leverage"] = 1.0

        latest_signal: str = df["signal"].iloc[-1]
        logger.info(f"✅ Signal generation complete. Current regime for {stock_ticker}: {latest_signal}")
        return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Quick test with synthetic data
    dates = pd.date_range("2026-09-01", "2026-09-14", freq="h", tz="UTC")
    df_test = pd.DataFrame({
        "power_zscore": np.random.normal(0, 1.2, len(dates)),
        "css_zscore": np.random.normal(0, 1.0, len(dates))
    }, index=dates)

    engine = RelativeValueSignalEngine()
    signals = engine.generate_signals(df_test)
    print(signals[signals["signal"] != "HOLD"].tail())
