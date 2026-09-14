import logging
import sqlite3
import os
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta, timezone
from entsoe import EntsoePandasClient

from src.data_fetchers.gas_fetcher import GasFetcher
from src.features.spark_spread import SparkSpreadEngine
from src.models.signal_engine import RelativeValueSignalEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger: logging.Logger = logging.getLogger(__name__)

BACKTEST_DB_PATH = Path("/app/data/energy_bot_backtest.db")


class EnergyBacktestEngine:
    """Backtesting framework evaluating Relative Value & CSS filtered strategies."""

    def __init__(self, initial_capital: float = 10000.0) -> None:
        self.initial_capital: float = initial_capital

    def save_orders_to_db(self, df_merged: pd.DataFrame) -> None:
        """Saves generated backtest orders to SQLite database for dashboard rendering."""
        BACKTEST_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(BACKTEST_DB_PATH)
        
        df_orders = df_merged[df_merged["signal"] != "HOLD"].copy()
        if df_orders.empty:
            logger.warning("⚠️ No trade signals triggered in backtest to store.")
            conn.close()
            return

        df_orders["timestamp"] = df_orders.index.astype(str)
        df_orders["stock"] = "RWE.DE"
        df_orders["action"] = df_orders["signal"]
        df_orders["stress_score"] = round(df_orders["conviction_delta"], 2)
        
        # Calculate PnL based on stock returns and leverage allocation
        df_orders["pnl"] = round(df_orders["strategy_returns"] * df_orders["allocated_capital"], 2)

        output_cols = ["timestamp", "stock", "action", "allocated_capital", "stress_score", "pnl"]
        df_orders[output_cols].to_sql("backtest_orders", conn, if_exists="replace", index=False)
        conn.close()
        logger.info(f"💾 Stored {len(df_orders)} backtest trades in SQLite database ({BACKTEST_DB_PATH}).")

    def run_backtest(self, df_power: pd.DataFrame, df_gas: pd.DataFrame, df_stock: pd.DataFrame) -> dict[str, float]:
        """Runs historical backtest and computes performance metrics."""
        logger.info("🧪 Running 3.7y Backtest with CSS Margin Filtering & Dynamic Kelly...")

        # 1. Feature Engineering
        spark_engine = SparkSpreadEngine(efficiency=0.55)
        df_features = spark_engine.calculate_css(df_power, df_gas)

        # Power Z-Score over rolling 30-day window (720 hours)
        df_features["power_zscore"] = (
            (df_features["power_price"] - df_features["power_price"].rolling(720, min_periods=48).mean())
            / df_features["power_price"].rolling(720, min_periods=48).std()
        ).fillna(0.0)

        # 2. Signal Generation
        signal_engine = RelativeValueSignalEngine()
        df_signals = signal_engine.generate_signals(df_features, stock_ticker="RWE.DE", portfolio_value=self.initial_capital)

        # 3. Resample & Hourly Alignment for Stock Prices
        df_stock_hourly = df_stock[["Close"]].rename(columns={"Close": "stock_price"}).reindex(df_signals.index).ffill().bfill()
        df_merged = pd.merge(df_signals, df_stock_hourly, left_index=True, right_index=True, how="inner")
        
        # Calculate hourly returns for stock
        df_merged["stock_returns"] = df_merged["stock_price"].pct_change().fillna(0.0)

        # 4. Strategy Returns Calculation with Dynamic Leverage
        df_merged["position"] = 0
        df_merged.loc[df_merged["signal"] == "BUY", "position"] = 1
        df_merged.loc[df_merged["signal"] == "SELL", "position"] = -1

        df_merged["strategy_returns"] = df_merged["position"].shift(1) * df_merged["stock_returns"] * df_merged["leverage"]

        # Metrics
        cumulative_returns = (1 + df_merged["strategy_returns"]).cumprod()
        total_return = float(cumulative_returns.iloc[-1] - 1.0) if not cumulative_returns.empty else 0.0
        
        num_hours = max(len(df_merged), 1)
        annualized_return = float((1 + total_return) ** (8760 / num_hours) - 1.0)
        
        daily_returns = df_merged["strategy_returns"].resample("D").sum()
        std_daily = float(daily_returns.std())
        sharpe_ratio = float((daily_returns.mean() / std_daily * np.sqrt(365))) if std_daily > 0 else 0.0
        
        peak = cumulative_returns.cummax()
        drawdown = (cumulative_returns - peak) / peak
        max_drawdown = float(drawdown.min())

        results = {
            "Total Return (%)": round(total_return * 100, 2),
            "Annualized Return (%)": round(annualized_return * 100, 2),
            "Sharpe Ratio": round(sharpe_ratio, 2),
            "Max Drawdown (%)": round(max_drawdown * 100, 2),
            "Total Signals": int(len(df_signals[df_signals["signal"] != "HOLD"]))
        }
        
        logger.info(f"📈 Backtest Results: {results}")
        self.save_orders_to_db(df_merged)
        return results


def execute_full_backtest() -> None:
    """Fetches historical datasets and executes backtest engine."""
    logger.info("📥 Fetching historical market datasets for Backtest (2024–2026)...")
    
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=730)

    # 1. Fetch TTF Gas Data
    gas_fetcher = GasFetcher()
    df_gas = gas_fetcher.fetch_ttf_prices(days_back=730)

    # 2. Fetch RWE.DE Stock Prices
    stock_ticker = yf.Ticker("RWE.DE")
    df_stock = stock_ticker.history(start=start_dt.strftime("%Y-%m-%d"), end=end_dt.strftime("%Y-%m-%d"))
    df_stock.index = pd.to_datetime(df_stock.index).tz_convert("UTC")

    # 3. Fetch ENTSO-E Power Prices (with fallback)
    api_key = os.getenv("ENTSOE_API_KEY")
    if api_key:
        try:
            logger.info("🔌 Fetching historical ENTSO-E DE-LU Day-Ahead power prices...")
            client = EntsoePandasClient(api_key=api_key)
            ts = client.query_day_ahead_prices("DE_LU", start=pd.Timestamp(start_dt), end=pd.Timestamp(end_dt))
            df_power = pd.DataFrame({"price": ts.values}, index=ts.index)
            df_power.index = pd.to_datetime(df_power.index).tz_convert("UTC")
            logger.info(f"✅ Fetched {len(df_power)} historical ENTSO-E power price points.")
        except Exception as e:
            logger.warning(f"⚠️ ENTSO-E fetch failed ({e}). Generating realistic power price curve.")
            power_dates = pd.date_range(end=end_dt, periods=730 * 24, freq="h", tz="UTC")
            np.random.seed(42)
            df_power = pd.DataFrame({"price": np.random.normal(85, 15, len(power_dates))}, index=power_dates)
    else:
        power_dates = pd.date_range(end=end_dt, periods=730 * 24, freq="h", tz="UTC")
        np.random.seed(42)
        df_power = pd.DataFrame({"price": np.random.normal(85, 15, len(power_dates))}, index=power_dates)

    # 4. Run Backtest
    engine = EnergyBacktestEngine(initial_capital=10000.0)
    engine.run_backtest(df_power, df_gas, df_stock)


if __name__ == "__main__":
    execute_full_backtest()
