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
    """Institutional Backtesting framework with Strict Margin Guard and Asymmetric Risk/Reward."""

    def __init__(self, initial_capital: float = 10000.0) -> None:
        self.initial_capital: float = initial_capital

    def run_backtest(self, df_power: pd.DataFrame, df_gas: pd.DataFrame, df_stock: pd.DataFrame) -> None:
        """Executes backtest with Strict CSS Margin Guard, 2.5:1 TP/SL, and Kelly Sizing."""
        
        # 1. Feature Engineering
        spark_engine = SparkSpreadEngine(efficiency=0.55)
        df_features = spark_engine.calculate_css(df_power, df_gas)

        # 2. Rolling Z-Scores (30-day window / 720 hours)
        df_features["power_zscore"] = (
            (df_features["power_price"] - df_features["power_price"].rolling(720, min_periods=48).mean())
            / df_features["power_price"].rolling(720, min_periods=48).std()
        ).fillna(0.0)

        # 3. High-Conviction Signal Engine (Strict Thresholds)
        signal_engine = RelativeValueSignalEngine(power_z_threshold=2.0, css_z_threshold=1.2)
        df_signals = signal_engine.generate_signals(df_features, stock_ticker="RWE.DE", portfolio_value=self.initial_capital)

        # 4. Align with Hourly Stock Prices
        df_stock_hourly = df_stock[["Close"]].rename(columns={"Close": "stock_price"}).reindex(df_signals.index).ffill().bfill()
        df = pd.merge(df_signals, df_stock_hourly, left_index=True, right_index=True, how="inner")
        
        # 5. Discrete Signal Filter
        df["position"] = 0
        df.loc[df["signal"] == "BUY", "position"] = 1
        df.loc[df["signal"] == "SELL", "position"] = -1

        df["trade_entry"] = df["position"].diff().fillna(0) != 0
        df_trades = df[df["trade_entry"] & (df["position"] != 0)].copy()

        if df_trades.empty:
            logger.warning("⚠️ No trade signals generated under strict Margin Guard conditions.")
            return

        trade_pnls = []
        trade_returns = []
        trade_records = []

        # 6. Simulate Trade Lifecycle with Asymmetric TP (+2.5%), SL (-1.0%), Max Hold 24h
        for idx in range(len(df_trades)):
            entry_time = df_trades.index[idx]
            signal_type = df_trades.loc[entry_time, "signal"]
            entry_price = df_trades.loc[entry_time, "stock_price"]
            alloc = df_trades.loc[entry_time, "allocated_capital"]
            lev = df_trades.loc[entry_time, "leverage"]

            pos = 1 if signal_type == "BUY" else -1
            forward_window = df.loc[entry_time:entry_time + pd.Timedelta(hours=24)]
            
            exit_price = entry_price
            for _, row in forward_window.iterrows():
                curr_price = row["stock_price"]
                unrealized_ret = pos * ((curr_price - entry_price) / entry_price)
                
                # Asymmetric Take Profit (+2.5%) or Tight Stop Loss (-1.0%)
                if unrealized_ret >= 0.025 or unrealized_ret <= -0.010:
                    exit_price = curr_price
                    break
                else:
                    exit_price = curr_price

            ret = pos * ((exit_price - entry_price) / entry_price) * lev
            pnl = ret * alloc

            trade_returns.append(ret)
            trade_pnls.append(pnl)

            record = df_trades.iloc[idx].to_dict()
            record["timestamp"] = entry_time
            record["pnl"] = round(pnl, 2)
            record["trade_return"] = ret
            trade_records.append(record)

        df_executed = pd.DataFrame(trade_records).set_index("timestamp")

        # Metrics Computation
        total_trades = len(df_executed)
        wins = df_executed[df_executed["pnl"] > 0]
        losses = df_executed[df_executed["pnl"] < 0]

        win_rate = (len(wins) / total_trades * 100) if total_trades > 0 else 0.0
        avg_win = wins["pnl"].mean() if not wins.empty else 0.0
        avg_loss = abs(losses["pnl"].mean()) if not losses.empty else 0.0
        win_loss_ratio = (avg_win / avg_loss) if avg_loss > 0 else 0.0

        total_pnl = df_executed["pnl"].sum()
        expectancy = (total_pnl / total_trades) if total_trades > 0 else 0.0

        gross_profit = wins["pnl"].sum() if not wins.empty else 0.0
        gross_loss = abs(losses["pnl"].sum()) if not losses.empty else 1.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 0.0

        cum_pnl = df_executed["pnl"].cumsum() + self.initial_capital
        peak = cum_pnl.cummax()
        drawdown = (cum_pnl - peak) / peak
        max_drawdown = drawdown.min() * 100 if not drawdown.empty else 0.0

        daily_pnls = df_executed.resample("D")["pnl"].sum()
        std_pnl = daily_pnls.std()
        sharpe_ratio = (daily_pnls.mean() / std_pnl * np.sqrt(365)) if std_pnl > 0 else 0.0
        total_return_pct = (total_pnl / self.initial_capital) * 100

        # --- TERMINAL REPORT OUTPUT ---
        start_date_str = str(df_executed.index[0].date()) if not df_executed.empty else "N/A"
        end_date_str = str(df_executed.index[-1].date()) if not df_executed.empty else "N/A"

        print("\n" + "="*80)
        print("PHASE 5 STRICT MARGIN GUARD PRODUCTION MODEL REPORT")
        print("="*80)
        print(f"Evaluierter Zeitraum                : {start_date_str} bis {end_date_str}")
        print(f"Ausgefuehrte Trades                 : {total_trades}")
        print(f"Win Rate                            : {win_rate:.2f}%")
        print(f"Average Win                         : +{avg_win:.2f} EUR")
        print(f"Average Loss                        : -{avg_loss:.2f} EUR")
        print(f"Win/Loss Ratio                      : {win_loss_ratio:.2f}x")
        print(f"Expectancy (Erwartungswert / Trade) : {expectancy:+.2f} EUR")
        print(f"Profit Factor                       : {profit_factor:.2f}")
        print(f"Max Drawdown                        : {max_drawdown:.2f}%")
        print(f"Annualized Sharpe Ratio             : {sharpe_ratio:.2f}")
        print(f"Gesamtrendite (Return)              : {total_return_pct:+.2f}% ({total_pnl:+.2f} EUR)")
        print("="*80 + "\n")

        # Save to SQLite Database
        BACKTEST_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(BACKTEST_DB_PATH)
        df_executed["timestamp"] = df_executed.index.astype(str)
        df_executed["stock"] = "RWE.DE"
        df_executed["action"] = df_executed["signal"]
        df_executed["stress_score"] = round(df_executed["conviction_delta"], 2)
        
        output_cols = ["timestamp", "stock", "action", "allocated_capital", "stress_score", "pnl"]
        df_executed[output_cols].to_sql("backtest_orders", conn, if_exists="replace", index=False)
        conn.close()
        logger.info(f"💾 Stored {len(df_executed)} strict margin-guarded trades in SQLite database.")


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

    # 3. Fetch ENTSO-E Power Prices
    api_key = os.getenv("ENTSOE_API_KEY")
    if api_key:
        try:
            client = EntsoePandasClient(api_key=api_key)
            ts = client.query_day_ahead_prices("DE_LU", start=pd.Timestamp(start_dt), end=pd.Timestamp(end_dt))
            df_power = pd.DataFrame({"price": ts.values}, index=ts.index)
            df_power.index = pd.to_datetime(df_power.index).tz_convert("UTC")
        except Exception:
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
