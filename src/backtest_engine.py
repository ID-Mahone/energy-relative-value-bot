import logging
import pandas as pd
import numpy as np
from src.data_fetchers.gas_fetcher import GasFetcher
from src.features.spark_spread import SparkSpreadEngine
from src.models.signal_engine import RelativeValueSignalEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger: logging.Logger = logging.getLogger(__name__)


class EnergyBacktestEngine:
    """Backtesting framework evaluating Relative Value & CSS filtered strategies."""

    def __init__(self, initial_capital: float = 100000.0) -> None:
        self.initial_capital: float = initial_capital

    def run_backtest(self, df_power: pd.DataFrame, df_gas: pd.DataFrame, df_stock: pd.DataFrame) -> dict[str, float]:
        """Runs historical backtest and computes performance metrics."""
        logger.info("🧪 Running 3.7y Backtest with CSS Margin Filtering...")

        # 1. Feature Engineering
        spark_engine = SparkSpreadEngine()
        df_features = spark_engine.calculate_css(df_power, df_gas)

        # Power Z-Score over rolling 30-day window
        df_features["power_zscore"] = (
            (df_features["power_price"] - df_features["power_price"].rolling(720, min_periods=180).mean())
            / df_features["power_price"].rolling(720, min_periods=180).std()
        ).fillna(0.0)

        # 2. Signal Generation
        signal_engine = RelativeValueSignalEngine()
        df_signals = signal_engine.generate_signals(df_features)

        # 3. Align with Stock Returns
        df_merged = pd.merge(df_signals, df_stock[["Close"]].rename(columns={"Close": "stock_price"}), left_index=True, right_index=True, how="inner")
        df_merged["stock_returns"] = df_merged["stock_price"].pct_change().fillna(0.0)

        # 4. Strategy Returns Calculation
        df_merged["position"] = 0
        df_merged.loc[df_merged["signal"] == "BUY", "position"] = 1
        df_merged.loc[df_merged["signal"] == "SELL", "position"] = -1

        df_merged["strategy_returns"] = df_merged["position"].shift(1) * df_merged["stock_returns"] * df_merged["leverage"]

        # Metrics
        cumulative_returns = (1 + df_merged["strategy_returns"]).cumprod()
        total_return = cumulative_returns.iloc[-1] - 1.0 if not cumulative_returns.empty else 0.0
        
        annualized_return = (1 + total_return) ** (365 / max(len(df_merged) / 24, 1)) - 1.0
        daily_returns = df_merged["strategy_returns"].resample("D").sum()
        sharpe_ratio = (daily_returns.mean() / daily_returns.std() * np.sqrt(365)) if daily_returns.std() != 0 else 0.0
        
        peak = cumulative_returns.cummax()
        drawdown = (cumulative_returns - peak) / peak
        max_drawdown = drawdown.min()

        results = {
            "Total Return (%)": round(total_return * 100, 2),
            "Annualized Return (%)": round(annualized_return * 100, 2),
            "Sharpe Ratio": round(sharpe_ratio, 2),
            "Max Drawdown (%)": round(max_drawdown * 100, 2),
            "Total Signals": len(df_signals[df_signals["signal"] != "HOLD"])
        }
        
        logger.info(f"📈 Backtest Results: {results}")
        return results


if __name__ == "__main__":
    logger.info("Starting Backtest execution check...")
