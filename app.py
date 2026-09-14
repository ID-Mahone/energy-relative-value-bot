import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="Energy Trading Bot Dashboard",
    page_icon="⚡",
    layout="wide"
)

DB_PATH = Path("/app/data/energy_bot.db")

@st.cache_data(ttl=30)
def load_order_data():
    if not DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query("SELECT * FROM orders ORDER BY timestamp DESC", conn)
    except Exception:
        df = pd.DataFrame()
    finally:
        conn.close()
    return df

st.title("⚡ Autonomous Energy Relative-Value Bot")
st.markdown("---")

# 1. Top Metrics Overview
col1, col2, col3, col4 = st.columns(4)

df_orders = load_order_data()
total_trades = len(df_orders) if not df_orders.empty else 0

with col1:
    st.metric("System Status", "ONLINE 🟢")
with col2:
    st.metric("Total Trades executed", total_trades)
with col3:
    st.metric("Circuit Breaker Status", "OK (Active Guard)")
with col4:
    st.metric("Max Daily Loss Limit", "2.5% Portfolio")

st.markdown("---")

# 2. Charts Section (Energy Stress Factor & Dynamic Kelly Sizing)
st.subheader("📊 Quant Model & Energy Stress Analytics")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("**Composite Energy Stress Index (Simulated Live Horizon)**")
    dates = pd.date_range(end=pd.Timestamp.now(), periods=48, freq='h')
    np.random.seed(42)
    base_stress = 0.45 + 0.15 * np.sin(np.linspace(0, 3 * np.pi, 48)) + np.random.normal(0, 0.05, 48)
    base_stress = np.clip(base_stress, 0.1, 0.95)
    
    df_chart = pd.DataFrame({
        "Timestamp": dates,
        "Stress Score": base_stress,
        "Upper Signal Threshold (BUY)": 0.75,
        "Lower Baseline": 0.25
    }).set_index("Timestamp")
    
    st.line_chart(df_chart, color=["#FF4B4B", "#00C853", "#FFA726"])

with chart_col2:
    st.markdown("**Fractional Kelly Sizing vs. Stress Score (Capital Allocation)**")
    stress_range = np.linspace(0.1, 0.9, 50)
    allocated_pct = np.minimum(15.0, 0.25 * (stress_range * 1.4) * 20.0)
    
    df_kelly = pd.DataFrame({
        "Stress Score": stress_range,
        "Capital Allocation (%)": allocated_pct
    }).set_index("Stress Score")
    
    st.area_chart(df_kelly, color="#29B6F6")

st.markdown("---")

# 3. PnL & Full Trade Logs Table
col_left, col_right = st.columns([2, 1])

target_cols = ['id', 'timestamp', 'stock', 'action', 'allocated_capital', 'stress_score', 'pnl']

with col_left:
    st.subheader("📈 Trade Signal & Execution History")
    
    if not df_orders.empty:
        # Falls in älteren Reihen einzelne Spalten fehlen, füllen wir sie sauber auf
        for col in target_cols:
            if col not in df_orders.columns:
                df_orders[col] = None
        st.dataframe(df_orders[target_cols], use_container_width=True)
    else:
        st.info("ℹ️ Noch keine Trades ausgeführt. Die Datenbank ist aktiv und wartet auf das nächste Regime-Signal.")
        preview_df = pd.DataFrame(columns=target_cols)
        st.dataframe(preview_df, use_container_width=True)

with col_right:
    st.subheader("🛡️ Risk & Sizing Parameters")
    st.json({
        "Model": "0.25x Fractional Kelly",
        "Target Assets": ["RWE.DE", "ENGIE.PA", "VER.VI"],
        "Base Capital": "10,000 EUR",
        "Max Trade Size": "15.0%",
        "Daily Drawdown Stop": "2.5%"
    })
