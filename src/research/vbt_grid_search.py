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

# Universe & Fundamental Commodity Proxies
TOP_10_TICKERS = [
    "RWE.DE", "ENGI.PA", "EDP.LS", "VER.VI", "IBE.MC",
    "ENEL.MI", "ORSTED.CO", "SSE.L", "DRX.L", "FORTUM.HE"
]
COMMODITY_TICKERS = ["NG=F"] # Natural Gas Futures as Spark Spread proxy driver

FEE_PER_ORDER = 1.25       # 1.25 EUR min commission per leg
SLIPPAGE_BPS = 0.0002      # 2 bps slippage
COINT_THRESHOLD = 0.05     # Subsystem 1 Threshold
FUNDAMENTAL_VETO_Z = 1.5   # Subsystem 2 Veto Threshold

def run_3_subsystem_full_backtest():
    logger.info("🚀 Starting Full 3-Subsystem Backtest (StatArb + Fundamental Spark Spread Veto)...")
    logger.info("⛽ Fetching universe stocks and energy commodity proxies...")
    
    all_symbols = TOP_10_TICKERS + COMMODITY_TICKERS
    try:
        df_raw = yf.download(all_symbols, period="720d", interval="1h")["Close"]
        df_data = df_raw.ffill().bfill()
    except Exception as e:
        logger.error(f"❌ Failed to fetch dataset: {e}")
        return

    valid_tickers = [t for t in TOP_10_TICKERS if t in df_data.columns and df_data[t].dropna().shape[0] > 200]
    pair_combinations = list(itertools.combinations(valid_tickers, 2))

    # Download Commodity Gas Proxy for Spark Spread Veto
    has_gas_data = "NG=F" in df_data.columns
    if has_gas_data:
        gas_price = df_data["NG=F"]
        gas_ret = gas_price.pct_change().fillna(0.0)
        gas_z = ((gas_ret - gas_ret.rolling(168, min_periods=24).mean()) / 
                 (gas_ret.rolling(168, min_periods=24).std() + 1e-8)).fillna(0.0)
    else:
        logger.warning("⚠️ Commodity data unavailable, proceeding with relaxed veto.")

    # =========================================================================
    # SUBSYSTEM 1: Cointegration Filtering
    # =========================================================================
    logger.info(f"1️⃣ Subsystem 1: Cointegration check (p < {COINT_THRESHOLD})...")
    coint_pairs = []
    
    for stock_a, stock_b in pair_combinations:
        s1 = df_data[stock_a].dropna()
        s2 = df_data[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < 168:
            continue
        s1, s2 = s1.loc[common_idx], s2.loc[common_idx]
        
        try:
            _, p_val, _ = coint(s1, s2)
            if p_val < COINT_THRESHOLD:
                coint_pairs.append((stock_a, stock_b, p_val))
        except Exception:
            continue

    logger.info(f"✅ Subsystem 1 Passed: {len(coint_pairs)} pairs active.")

    capital_per_leg = 2500.0
    all_trades = []
    vetoed_trades_count = 0

    # =========================================================================
    # SUBSYSTEM 2 & EXECUTION ENGINE
    # =========================================================================
    for stock_a, stock_b, p_val in coint_pairs:
        s1 = df_data[stock_a].dropna()
        s2 = df_data[stock_b].dropna()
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
                # Trigger Candidate Signals
                candidate_action = ""
                if z <= -2.2:
                    candidate_action = "LONG_PAIR"
                elif z >= 2.2:
                    candidate_action = "SHORT_PAIR"

                if candidate_action:
                    # --- SUBSYSTEM 2: FUNDAMENTAL SPARK SPREAD VETO CHECK ---
                    veto_triggered = False
                    if has_gas_data and ts in gas_z.index:
                        gz = float(gas_z.loc[ts])
                        # If commodity stress aligns with stock divergence direction, VETO IT!
                        if candidate_action == "LONG_PAIR" and gz >= FUNDAMENTAL_VETO_Z:
                            veto_triggered = True
                        elif candidate_action == "SHORT_PAIR" and gz <= -FUNDAMENTAL_VETO_Z:
                            veto_triggered = True

                    if veto_triggered:
                        vetoed_trades_count += 1
                        continue  # BLOCK TRADE!
                    
                    # Passed Subsystem 2 -> Execute Trade
                    in_position = True
                    entry_p1, entry_p2 = p1, p2
                    action = candidate_action

            else:
                # Exit Logic: Mean Reversion (|Z| <= 0.2) or Stop Loss (|Z| >= 3.5)
                if abs(z) <= 0.2 or abs(z) >= 3.5:
                    if action == "LONG_PAIR":
                        gross_pnl_a = capital_per_leg * ((p1 - entry_p1) / entry_p1)
                        gross_pnl_b = capital_per_leg * ((entry_p2 - p2) / entry_p2)
                    else:
                        gross_pnl_a = capital_per_leg * ((entry_p1 - p1) / entry_p1)
                        gross_pnl_b = capital_per_leg * ((p2 - entry_p2) / entry_p2)

                    gross_pnl = gross_pnl_a + gross_pnl_b
                    
                    # Net PnL calculation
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

    # Persist to SQLite DB for Streamlit Dashboard
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    if not df_trades.empty:
        df_trades.to_sql("backtest_orders", conn, if_exists="replace", index=False)
    conn.close()

    # Terminal Performance Report
    print("\n" + "="*60)
    print(" 🔬  FULL 3-SUBSYSTEM BACKTEST REPORT (WITH FUNDAMENTAL VETO)")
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
        print(f" Cointegrated Pairs (<5%): {len(coint_pairs)} Pairs passed Subsystem 1")
        print(f" Subsystem 2 Vetoed      : {vetoed_trades_count} Fundamental Trap Trades Blocked 🛡️")
        print(f" Total Executed Trades   : {len(df_trades)}")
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
    run_3_subsystem_full_backtest()
