import logging
import sqlite3
import itertools
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DB_PATH = Path("data/energy_bot_backtest.db")

# Top 10 European Utility Universe
TOP_10_TICKERS = [
    "RWE.DE",     # RWE (Germany)
    "ENGI.PA",    # Engie (France)
    "EDP.LS",     # EDP (Portugal)
    "VER.VI",     # Verbund (Austria)
    "IBE.MC",     # Iberdrola (Spain)
    "ENEL.MI",    # Enel (Italy)
    "ORSTED.CO",  # Ørsted (Denmark)
    "SSE.L",      # SSE (UK)
    "DRX.L",      # Drax Group (UK)
    "FORTUM.HE"   # Fortum (Finland)
]

# Execution Cost Parameters (IBKR Tiered + Standard Market Friction)
FEE_PER_ORDER = 1.25       # 1.25 EUR min commission per leg
SLIPPAGE_BPS = 0.0002      # 2 bps (0.02%) slippage per trade entry/exit

def run_multi_pair_backtest():
    logger.info("🚀 Starting Net Portfolio Backtest (incl. IBKR Fees & Slippage)...")
    logger.info(f"⛽ Downloading hourly price data for {len(TOP_10_TICKERS)} universe tickers...")
    
    try:
        df_raw = yf.download(TOP_10_TICKERS, period="720d", interval="1h")["Close"]
        df_prices = df_raw.ffill().bfill()
    except Exception as e:
        logger.error(f"❌ Failed to fetch stock dataset: {e}")
        return

    valid_tickers = [t for t in TOP_10_TICKERS if t in df_prices.columns and df_prices[t].dropna().shape[0] > 200]
    pair_combinations = list(itertools.combinations(valid_tickers, 2))

    capital_per_leg = 2500.0
    all_trades = []

    for stock_a, stock_b in pair_combinations:
        s1 = df_prices[stock_a].dropna()
        s2 = df_prices[stock_b].dropna()
        
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < 168:
            continue
            
        s1, s2 = s1.loc[common_idx], s2.loc[common_idx]

        # Rolling Ratio and Z-Score
        ratio = s1 / s2
        rolling_mean = ratio.rolling(window=168, min_periods=24).mean()
        rolling_std = ratio.rolling(window=168, min_periods=24).std()
        z_score = ((ratio - rolling_mean) / (rolling_std + 1e-8)).fillna(0.0)

        in_position = False
        entry_p1, entry_p2 = 0.0, 0.0
        action = ""

        for ts, z in z_score.items():
            p1 = float(s1.loc[ts])
            p2 = float(s2.loc[ts])

            if not in_position:
                if z <= -2.2:  # Long Pair
                    in_position = True
                    entry_p1, entry_p2 = p1, p2
                    action = "LONG_PAIR"
                elif z >= 2.2:  # Short Pair
                    in_position = True
                    entry_p1, entry_p2 = p1, p2
                    action = "SHORT_PAIR"
            else:
                # Exit on Mean Reversion (|Z| <= 0.2) or Stop Loss (|Z| >= 3.5)
                if abs(z) <= 0.2 or abs(z) >= 3.5:
                    if action == "LONG_PAIR":
                        gross_pnl_a = capital_per_leg * ((p1 - entry_p1) / entry_p1)
                        gross_pnl_b = capital_per_leg * ((entry_p2 - p2) / entry_p2)
                    else:
                        gross_pnl_a = capital_per_leg * ((entry_p1 - p1) / entry_p1)
                        gross_pnl_b = capital_per_leg * ((p2 - entry_p2) / entry_p2)

                    gross_pnl = gross_pnl_a + gross_pnl_b

                    # Deduct Transaction Costs: 4 Orders per Pair Trade (2 Entry + 2 Exit)
                    total_commissions = 4 * FEE_PER_ORDER
                    total_slippage = (capital_per_leg * 4) * SLIPPAGE_BPS
                    total_costs = total_commissions + total_slippage

                    net_pnl = gross_pnl - total_costs

                    all_trades.append({
                        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "stock": f"{stock_a}/{stock_b}",
                        "action": f"CLOSE_{action}",
                        "allocated_capital": capital_per_leg * 2,
                        "stress_score": round(abs(z) / 3.5, 2),
                        "pnl": round(net_pnl, 2)
                    })
                    in_position = False

    df_trades = pd.DataFrame(all_trades)

    if not df_trades.empty:
        df_trades = df_trades.sort_values("timestamp").reset_index(drop=True)

    # Persist Portfolio Trades to DB for Streamlit
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    if not df_trades.empty:
        df_trades.to_sql("backtest_orders", conn, if_exists="replace", index=False)
    conn.close()

    # Terminal Report
    print("\n" + "="*60)
    print(" 🔬  NET PORTFOLIO BACKTEST REPORT (FEES & SLIPPAGE INCLUDED)")
    print("="*60)
    if not df_trades.empty:
        wins = df_trades[df_trades["pnl"] > 0]
        losses = df_trades[df_trades["pnl"] < 0]
        total_pnl = df_trades["pnl"].sum()
        win_rate = (len(wins) / len(df_trades)) * 100
        win_loss_ratio = (wins["pnl"].mean() / abs(losses["pnl"].mean())) if len(losses) > 0 else 0.0
        expectancy = total_pnl / len(df_trades)
        net_return_pct = (total_pnl / 10000.0) * 100

        print(f" Total Universe Tickers  : {len(valid_tickers)}")
        print(f" Active Pairs Traded     : {len(df_trades['stock'].unique())}")
        print(f" Total Portfolio Trades  : {len(df_trades)}")
        print(f" Winning Trades (Net)    : {len(wins)} ({win_rate:.2f}%)")
        print(f" Losing Trades (Net)     : {len(losses)} ({100 - win_rate:.2f}%)")
        print(f" Win / Loss Ratio        : {win_loss_ratio:.2f}x")
        print(f" Avg. Net Profit / Win   : +{wins['pnl'].mean():.2f} EUR")
        print(f" Avg. Net Loss / Trade   : {losses['pnl'].mean():.2f} EUR" if not losses.empty else " Avg. Loss: 0 EUR")
        print(f" Expectancy per Trade    : +{expectancy:.2f} EUR")
        print(f" TOTAL NET PnL (Clean)   : +{total_pnl:.2f} EUR")
        print(f" Portfolio Return (10k)  : +{net_return_pct:.2f}%")
    else:
        print(" ⚠️ No trades triggered.")
    print("="*60 + "\n")

if __name__ == "__main__":
    run_multi_pair_backtest()
