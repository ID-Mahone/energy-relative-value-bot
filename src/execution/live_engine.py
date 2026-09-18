import sqlite3
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta, timezone

from src.data_fetchers.gas_fetcher import GasFetcher
from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher
from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.features.stress_indicator import StressIndicatorEngine
from src.features.half_life import calculate_half_life
from src.risk.timing_guard import ExecutionTimingGuard
from src.risk.kill_switch import EmergencyKillSwitch

DB_PATH = Path("/app/data/energy_bot.db")

def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            stock TEXT,
            action TEXT,
            allocated_capital REAL,
            stress_score REAL,
            pnl REAL
        )
    """)
    conn.commit()
    conn.close()

def run_live_cycle():
    now_utc = datetime.now(timezone.utc)
    print(f"[{now_utc.isoformat()}] 🚀 Running Synchronized Live Signal & Governance Audit...")

    # 1. Kill Switch Check
    if EmergencyKillSwitch.is_tripped():
        print("🛑 ABORT: Emergency Kill Switch is TRIPPED.")
        return

    init_db()

    # 2. Timing Guard Check (XETRA Window Notification)
    is_closing_window = ExecutionTimingGuard.is_closing_bell_window(now_utc)
    print(f"🕒 Timing Guard Status | Closing Bell Window Active: {is_closing_window}")

    # 3. Data Ingestion & Features
    end_dt = now_utc.replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=90)

    try:
        df_gas = GasFetcher().fetch_ttf_prices(days_back=90)
        df_power = CachedEntsoeFetcher().fetch_day_ahead(start_dt, end_dt)
    except Exception as e:
        print(f"❌ Data Fetch Error: {e}")
        return

    if df_gas.empty or df_power.empty:
        print("❌ Incomplete Market Data Feed. Aborting live cycle.")
        return

    # Polars Calculation
    polars_engine = PolarsSparkSpreadEngine(efficiency=0.55)
    pl_features = polars_engine.compute_features(df_power, df_gas)
    df_features = pl_features.to_pandas().set_index("timestamp")

    # Fetch Stock Data
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")
    df_rwe = yf.Ticker("RWE.DE").history(start=start_str, end=end_str)
    df_dax = yf.Ticker("^GDAXI").history(start=start_str, end=end_str)
    df_rwe.index = pd.to_datetime(df_rwe.index).tz_convert("UTC")
    df_dax.index = pd.to_datetime(df_dax.index).tz_convert("UTC")

    df_rwe_aligned = df_rwe[["Close"]].reindex(df_features.index).ffill().bfill()
    df_dax_aligned = df_dax[["Close"]].reindex(df_features.index).ffill().bfill()

    # Z-Scores & Relative Strength
    stock_mean = df_rwe_aligned["Close"].rolling(720, min_periods=48).mean()
    stock_std = df_rwe_aligned["Close"].rolling(720, min_periods=48).std()
    stock_zscore = (df_rwe_aligned["Close"] - stock_mean) / stock_std

    latest_css_z = df_features["css_zscore"].iloc[-1]
    latest_stock_z = stock_zscore.iloc[-1]
    discrepancy = latest_stock_z - latest_css_z
    rel_strength = df_rwe_aligned["Close"].pct_change(24).iloc[-1] > df_dax_aligned["Close"].pct_change(24).iloc[-1]

    # Half-Life Dynamic Exit Adjustment
    hl_hours = calculate_half_life(stock_zscore - df_features["css_zscore"])
    print(f"📊 Market Status | ΔZ: {discrepancy:.2f}σ | Rel. Strength: {rel_strength} | Half-Life Target: {hl_hours:.1f}h")

    # 4. Order Logic
    action = None
    if discrepancy < -1.5 and rel_strength:
        action = "BUY"
    elif discrepancy >= 0.0:
        action = "CLOSE"

    if action:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        now_str = now_utc.strftime("%Y-%m-%d %H:%M:%S")
        capital = 2500.0 if action == "BUY" else 0.0
        stress = round(abs(discrepancy) / 3.0, 2)
        
        cursor.execute(
            "INSERT INTO orders (timestamp, stock, action, allocated_capital, stress_score, pnl) VALUES (?, ?, ?, ?, ?, ?)",
            (now_str, "RWE.DE", action, capital, stress, 0.0)
        )
        conn.commit()
        conn.close()
        print(f"✅ LIVE ORDER LOGGED: {action} RWE.DE @ {df_rwe_aligned['Close'].iloc[-1]:.2f} EUR")
    else:
        print("⚪ NO TRADE SIGNAL: Conditions not met. Maintaining state.")

if __name__ == "__main__":
    run_live_cycle()
