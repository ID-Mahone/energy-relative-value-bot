import logging
import pandas as pd
import numpy as np

logger: logging.Logger = logging.getLogger(__name__)


class RelativeValueSignalEngine:
    """Generates trading signals for European energy utilities using dynamic Kelly sizing and CSS confirmation."""

    def __init__(
        self,
        power_z_threshold: float = 1.5,
        css_z_threshold: float = 0.5,
        max_leverage: float = 2.0,
        max_allocation_pct: float = 0.15,
    ) -> None:
        self.power_z_threshold: float = power_z_threshold
        self.css_z_threshold: float = css_z_threshold
        self.max_leverage: float = max_leverage
        self.max_allocation_pct: float = max_allocation_pct

    def generate_signals(
        self, df_features: pd.DataFrame, stock_ticker: str = "RWE.DE", portfolio_value: float = 100000.0
    ) -> pd.DataFrame:
        """Generates BUY/SELL/HOLD signals with dynamic leverage and Kelly sizing.
        
        Args:
            df_features: DataFrame containing 'power_zscore' and 'css_zscore'.
            stock_ticker: Ticker symbol for target asset.
            portfolio_value: Current account balance for sizing calculation.
            
        Returns:
            pd.DataFrame with ['signal', 'leverage', 'allocated_capital', 'conviction_delta', 'reason'].
        """
        logger.info(f"📊 Calculating dynamic Kelly signals for {stock_ticker}...")
        df: pd.DataFrame = df_features.copy()

        if "power_zscore" not in df.columns or "css_zscore" not in df.columns:
            logger.error("❌ Required Z-Score features missing in DataFrame.")
            return df

        # Base defaults
        df["signal"] = "HOLD"
        df["leverage"] = 1.0
        df["allocated_capital"] = 0.0
        df["conviction_delta"] = 0.0
        df["reason"] = "Normal market regime"

        # Signal Conditions
        buy_cond = (df["power_zscore"] > self.power_z_threshold) & (df["css_zscore"] > self.css_z_threshold)
        sell_cond = (df["power_zscore"] < -self.power_z_threshold) & (df["css_zscore"] < -self.css_z_threshold)

        # Dynamic Conviction Calculation for BUY
        buy_delta = (df["power_zscore"] - self.power_z_threshold) + (df["css_zscore"] - self.css_z_threshold)
        df.loc[buy_cond, "conviction_delta"] = buy_delta[buy_cond]
        df.loc[buy_cond, "signal"] = "BUY"

        # Dynamic Conviction Calculation for SELL
        sell_delta = (abs(df["power_zscore"]) - self.power_z_threshold) + (abs(df["css_zscore"]) - self.css_z_threshold)
        df.loc[sell_cond, "conviction_delta"] = sell_delta[sell_cond]
        df.loc[sell_cond, "signal"] = "SELL"

        # Apply Dynamic Kelly Sizing based on Conviction Delta
        for idx in df[df["signal"] != "HOLD"].index:
            delta: float = float(df.loc[idx, "conviction_delta"])
            action: str = str(df.loc[idx, "signal"])

            if delta > 2.0:
                lev = self.max_leverage
                alloc_pct = self.max_allocation_pct
                reason_str = f"Extreme market dislocation (Delta Z: +{delta:.2f}σ)"
            elif delta > 1.0:
                lev = 1.5
                alloc_pct = 0.125
                reason_str = f"High-conviction {action} regime (Delta Z: +{delta:.2f}σ)"
            else:
                lev = 1.0
                alloc_pct = 0.075
                reason_str = f"Standard {action} regime confirmed by CSS (Delta Z: +{delta:.2f}σ)"

            df.loc[idx, "leverage"] = lev
            df.loc[idx, "allocated_capital"] = round(portfolio_value * alloc_pct, 2)
            df.loc[idx, "reason"] = reason_str

        latest_signal: str = str(df["signal"].iloc[-1])
        logger.info(f"✅ Dynamic Kelly execution complete. Latest regime: {latest_signal}")
        return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test execution with dynamic values
    dates = pd.date_range("2026-09-01", "2026-09-15", freq="h", tz="UTC")
    df_test = pd.DataFrame({
        "power_zscore": np.array([0.0] * (len(dates) - 2) + [2.2, -1.8]),
        "css_zscore": np.array([0.0] * (len(dates) - 2) + [1.1, -0.9])
    }, index=dates)

    engine = RelativeValueSignalEngine()
    signals = engine.generate_signals(df_test)
    print(signals[signals["signal"] != "HOLD"][["power_zscore", "css_zscore", "signal", "leverage", "allocated_capital", "reason"]])
