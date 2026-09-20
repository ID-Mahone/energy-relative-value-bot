import logging
import sqlite3
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DB_PATH = Path("data/energy_bot_backtest.db")

def run_quant_grid_search():
    logger.info("🚀 Starting Utility Stock Pairs Backtest (RWE.DE vs ENGI.PA)...")
    
    tickers = ["RWE.DE", "ENGI.PA"]
    logger.info(f"⛽ Fetching hourly stock data for {tickers} via yfinance...")
    
    try:
        df_raw = yf.download(tickers, period="720d", interval="1h")["Close"]
        df_prices = df_raw.ffill().bfill()
    except Exception as e:
        logger.error(f"❌ Failed to fetch stock price data: {e}")
        return

    if df_prices.empty or "RWE.DE" not in df_prices.columns or "ENGI.PA" not in df_prices.columns:
        logger.error("❌ Stock dataset incomplete.")
        return

    stock_a = "RWE.DE"
    stock_b = "ENGI.PA"

    s1 = df_prices[stock_a].dropna()
    s2 = df_prices[stock_b].dropna()

    common_idx = s1.index.intersection(s2.index)
    s1, s2 = s1.loc[common_idx], s2.loc[common_idx]

    # Calculate Rolling Ratio and Z-Score
    ratio = s1 / s2
    rolling_mean = ratio.rolling(window=168, min_periods=24).mean()
    rolling_std = ratio.rolling(window=168, min_periods=24).std()
    z_score = ((ratio - rolling_mean) / (rolling_std + 1e-8)).fillna(0.0)

    # 2. Simulate Pairs Execution (2,500 EUR allocation per leg)
    capital_per_leg = 2500.0
    trades = []
    in_position = False
    entry_p1, entry_p2 = 0.0, 0.0
    action = ""

    for ts, z in z_score.items():
        p1 = float(s1.loc[ts])
        p2 = float(s2.loc[ts])

        if not in_position:
            if z <= -2.2:  # Long Pair: Buy A, Sell B
                in_position = True
                entry_p1, entry_p2 = p1, p2
                action = "LONG_PAIR"
            elif z >= 2.2:  # Short Pair: Sell A, Buy B
                in_position = True
                entry_p1, entry_p2 = p1, p2
                action = "SHORT_PAIR"
        else:
            # Exit on Mean Reversion (|Z| <= 0.2) or Stop Loss (|Z| >= 3.5)
            if abs(z) <= 0.2 or abs(z) >= 3.5:
                shares_a = capital_per_leg / entry_p1
                shares_b = capital_per_leg / entry_p2

                if action == "LONG_PAIR":
                    pnl_a = (p1 - entry_p1) * shares_a
                    pnl_b = (entry_p2 - p2) * shares_b
                else:
                    pnl_a = (entry_p1 - p1) * shares_a
                    pnl_b = (p2 - entry_p2) * shares_b

                total_pnl = pnl_a + pnl_b

                trades.append({
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "stock": f"{stock_a}/{stock_b}",
                    "action": f"CLOSE_{action}",
                    "allocated_capital": capital_per_leg * 2,
                    "stress_score": round(abs(z) / 3.5, 2),
                    "pnl": round(total_pnl, 2)
                })
                in_position = False

    df_trades = pd.DataFrame(trades)

    # 3. Persist to SQLite DB for Streamlit Tab 2
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    if not df_trades.empty:
        df_trades.to_sql("backtest_orders", conn, if_exists="replace", index=False)
    conn.close()

    # 4. Print Terminal Performance Report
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

        print(f" Evaluated Pair         : {stock_a} / {stock_b}")
        print(f" Total Period Evaluated  : {len(df_prices)} Hours")
        print(f" Total Trades Executed   : {len(df_trades)}")
        print(f" Winning Trades          : {len(wins)} ({win_rate:.2f}%)")
        print(f" Losing Trades           : {len(losses)} ({100 - win_rate:.2f}%)")
        print(f" Win / Loss Ratio        : {win_loss_ratio:.2f}x")
        print(f" Avg. Profit per Win     : +{wins['pnl'].mean():.2f} EUR")
        print(f" Avg. Loss per Trade     : {losses['pnl'].mean():.2f} EUR" if not losses.empty else " Avg. Loss per Trade     : 0.00 EUR")
        print(f" Expectancy per Trade    : +{expectancy:.2f} EUR")
        print(f" Total Cumulative PnL    : +{total_pnl:.2f} EUR")
        print(f" Cum. Return (10k Base)  : +{net_return_pct:.2f}%")
    else:
        print(" ⚠️ No trades triggered during the backtest period.")
    print("="*60 + "\n")

if __name__ == "__main__":
    run_quant_grid_search()
