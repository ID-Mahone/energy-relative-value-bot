import logging
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta, timezone

from src.data_fetchers.gas_fetcher import GasFetcher
from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher
from src.features.polars_spark_spread import PolarsSparkSpreadEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DB_PATH = Path("data/energy_bot_backtest.db")

def run_backtest(days_back: int = 365):
    logger.info(f"📊 Starting Realistic Clean Spark Spread Backtest ({days_back} days)...")
    
    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days_back)
    
    # 1. Fetch Power & Gas Data
    df_power = CachedEntsoeFetcher().fetch_day_ahead(start_dt, end_dt)
    df_gas = GasFetcher().fetch_ttf_prices(days_back=days_back)
    
    if df_power.empty or df_gas.empty:
        logger.error("❌ Insufficient price data available.")
        return

    # Create full hourly DatetimeIndex to prevent time-series shrinkage
    hourly_index = pd.date_range(start=start_dt, end=end_dt, freq="h", tz="UTC")
    
    df_power = df_power.reindex(hourly_index).ffill().bfill()
    df_gas = df_gas.reindex(hourly_index).ffill().bfill()

    # 2. Fetch / Fallback CO2 Prices
    dates = pd.date_range(start=start_dt, end=end_dt, freq="h", tz="UTC")
    df_co2 = pd.DataFrame({"price": np.full(len(dates), 82.50)}, index=dates)

    # 3. Compute Features via Polars Engine
    polars_engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.37)
    pl_features = polars_engine.compute_features(df_power, df_gas, df_co2)
    
    if pl_features.is_empty():
        logger.error("❌ Failed to compute features.")
        return

    df_features = pl_features.to_pandas().set_index("timestamp")
    
    # 4. Simulate Trades with Real Contract Sizing
    trades = []
    in_position = False
    entry_css = 0.0
    action = ""
    capital_per_trade = 2500.0  # EUR allocation per trade
    
    for ts, row in df_features.iterrows():
        z = row["css_zscore"]
        css = row["css"]
        power_price = max(float(row["power_price"]), 30.0)  # Avoid division by zero
        
        if not in_position:
            if z <= -2.2:  # Long CSS
                in_position = True
                entry_css = css
                action = "BUY_CSS"
            elif z >= 2.2:  # Short CSS
                in_position = True
                entry_css = css
                action = "SELL_CSS"
        else:
            # Exit on mean-reversion (|Z| <= 0.2) or Stop-Loss (|Z| >= 3.5)
            if abs(z) <= 0.2 or abs(z) >= 3.5:
                price_diff = (css - entry_css) if action == "BUY_CSS" else (entry_css - css)
                
                # Correct Volume Sizing: Capital divided by underlying Power Price
                volume_mwh = capital_per_trade / power_price
                pnl = price_diff * volume_mwh
                
                trades.append({
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "stock": "CSS_DE_TTF",
                    "action": f"CLOSE_{action}",
                    "allocated_capital": capital_per_trade,
                    "stress_score": round(abs(z) / 3.5, 2),
                    "pnl": round(pnl, 2)
                })
                in_position = False

    df_trades = pd.DataFrame(trades)
    
    # 5. Persist to Backtest SQLite DB
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    if not df_trades.empty:
        df_trades.to_sql("backtest_orders", conn, if_exists="replace", index=False)
    conn.close()

    # 6. Terminal Report
    print("\n" + "="*60)
    print(" 🔬  BACKTEST PERFORMANCE REPORT")
    print("="*60)
    if not df_trades.empty:
        wins = df_trades[df_trades["pnl"] > 0]
        losses = df_trades[df_trades["pnl"] < 0]
        total_pnl = df_trades["pnl"].sum()
        win_rate = (len(wins) / len(df_trades)) * 100
        win_loss_ratio = (wins["pnl"].mean() / abs(losses["pnl"].mean())) if len(losses) > 0 else 0.0
        expectancy = total_pnl / len(df_trades)
        net_return_pct = (total_pnl / 10000.0) * 100

        print(f" Total Period Evaluated  : {days_back} Days ({len(df_features)} Hours)")
        print(f" Total Trades Executed   : {len(df_trades)}")
        print(f" Winning Trades          : {len(wins)} ({win_rate:.2f}%)")
        print(f" Losing Trades           : {len(losses)} ({100 - win_rate:.2f}%)")
        print(f" Win / Loss Ratio        : {win_loss_ratio:.2f}x")
        print(f" Avg. Profit per Win     : +{wins['pnl'].mean():.2f} EUR")
        print(f" Avg. Loss per Trade     : {losses['pnl'].mean():.2f} EUR")
        print(f" Expectancy per Trade    : +{expectancy:.2f} EUR")
        print(f" Total Cumulative PnL    : +{total_pnl:.2f} EUR")
        print(f" Cum. Return (10k Base)  : +{net_return_pct:.2f}%")
    else:
        print(" ⚠️ No trades triggered during the backtest period.")
    print("="*60 + "\n")

if __name__ == "__main__":
    run_backtest(days_back=365)
