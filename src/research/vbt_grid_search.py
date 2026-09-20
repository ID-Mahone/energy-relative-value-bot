import logging
import sqlite3
import itertools
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from statsmodels.tsa.stattools import coint

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DB_PATH = Path("data/energy_bot_backtest.db")

# Top 10 European Utility Universe
TOP_10_TICKERS = [
    "RWE.DE", "ENGI.PA", "EDP.LS", "VER.VI", "IBE.MC",
    "ENEL.MI", "ORSTED.CO", "SSE.L", "DRX.L", "FORTUM.HE"
]

# Execution Cost Parameters (IBKR Tiered + Slippage)
FEE_PER_ORDER = 1.25       # 1.25 EUR min commission per leg
SLIPPAGE_BPS = 0.0002      # 2 bps slippage per trade entry/exit
COINT_THRESHOLD = 0.05     # Subsystem 1: StatArb Cointegration Threshold

def run_dynamic_cointegrated_backtest():
    logger.info("🚀 Starting Dynamic Cointegration-Filtered Portfolio Backtest...")
    logger.info(f"⛽ Downloading hourly price data for {len(TOP_10_TICKERS)} universe tickers...")
    
    try:
        df_raw = yf.download(TOP_10_TICKERS, period="720d", interval="1h")["Close"]
        df_prices = df_raw.ffill().bfill()
    except Exception as e:
        logger.error(f"❌ Failed to fetch stock dataset: {e}")
        return

    valid_tickers = [t for t in TOP_10_TICKERS if t in df_prices.columns and df_prices[t].dropna().shape[0] > 200]
    pair_combinations = list(itertools.combinations(valid_tickers, 2))

    # =========================================================================
    # SUBSYSTEM 1: Dynamic Cointegration Filter (Engle-Granger Test)
    # =========================================================================
    logger.info(f"1️⃣ Subsystem 1: Testing {len(pair_combinations)} pairs for cointegration (p < {COINT_THRESHOLD})...")
    cointegrated_pairs = []
    
    for stock_a, stock_b in pair_combinations:
        s1 = df_prices[stock_a].dropna()
        s2 = df_prices[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < 168:
            continue
        s1, s2 = s1.loc[common_idx], s2.loc[common_idx]
        
        try:
            _, p_val, _ = coint(s1, s2)
            if p_val < COINT_THRESHOLD:
                cointegrated_pairs.append((stock_a, stock_b, p_val))
        except Exception:
            continue

    logger.info(f"✅ Subsystem 1 Passed: {len(cointegrated_pairs)} out of {len(pair_combinations)} pairs passed filter.")

    capital_per_leg = 2500.0
    all_trades = []

    # Trade ALL pairs that passed the cointegration filter
    for stock_a, stock_b, p_val in cointegrated_pairs:
        s1 = df_prices[stock_a].dropna()
        s2 = df_prices[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        s1, s2 = s1.loc[common_idx], s2.loc[common_idx]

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
                if z <= -2.2:
                    in_position = True
                    entry_p1, entry_p2 = p1, p2
                    action = "LONG_PAIR"
                elif z >= 2.2:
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
                    
                    # Deduct Fees: 4 Orders per trade (2 entry + 2 exit)
                    total_commissions = 4 * FEE_PER_ORDER
                    total_slippage = (capital_per_leg * 4) * SLIPPAGE_BPS
                    net_pnl = gross_pnl - (total_commissions + total_slippage)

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

    # Persist Portfolio Trades to DB for Streamlit Dashboard
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    if not df_trades.empty:
        df_trades.to_sql("backtest_orders", conn, if_exists="replace", index=False)
    conn.close()

    # Terminal Report
    print("\n" + "="*60)
    print(" 🔬  DYNAMIC COINTEGRATED PORTFOLIO REPORT (NET PnL WITH FEES)")
    print("="*60)
    if not df_trades.empty:
        wins = df_trades[df_trades["pnl"] > 0]
        losses = df_trades[df_trades["pnl"] < 0]
        total_pnl = df_trades["pnl"].sum()
        win_rate = (len(wins) / len(df_trades)) * 100
        win_loss_ratio = (wins["pnl"].mean() / abs(losses["pnl"].mean())) if len(losses) > 0 else 0.0
        expectancy = total_pnl / len(df_trades)
        net_return_pct = (total_pnl / 10000.0) * 100

        print(f" Total Universe Tickers  : {len(valid_tickers)} (45 Possible Pairs)")
        print(f" Cointegrated Pairs (<5%): {len(cointegrated_pairs)} Pairs passed Subsystem 1")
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
    run_dynamic_cointegrated_backtest()
