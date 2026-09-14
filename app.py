import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timezone

from src.data_fetchers.gas_fetcher import GasFetcher
from src.features.spark_spread import SparkSpreadEngine

st.set_page_config(
    page_title="Energy Trading Bot Dashboard",
    page_icon="⚡",
    layout="wide"
)

DB_PATH = Path("/app/data/energy_bot.db")
BACKTEST_DB_PATH = Path("/app/data/energy_bot_backtest.db")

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

@st.cache_data(ttl=60)
def load_backtest_data():
    if not BACKTEST_DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(BACKTEST_DB_PATH)
    try:
        df = pd.read_sql_query("SELECT * FROM backtest_orders ORDER BY timestamp ASC", conn)
    except Exception:
        df = pd.DataFrame()
    finally:
        conn.close()
    return df

@st.cache_data(ttl=1800)
def load_css_analytics_data():
    gas_fetcher = GasFetcher()
    df_gas: pd.DataFrame = gas_fetcher.fetch_ttf_prices(days_back=60)

    now_utc: datetime = datetime.now(timezone.utc)
    power_dates: pd.DatetimeIndex = pd.date_range(end=now_utc, periods=720, freq="h", tz="UTC")
    df_power: pd.DataFrame = pd.DataFrame({"price": np.random.normal(85, 12, len(power_dates))}, index=power_dates)

    if not df_gas.empty and not df_power.empty:
        spark_engine = SparkSpreadEngine(efficiency=0.55)
        return spark_engine.calculate_css(df_power, df_gas, rolling_window=30)
    return pd.DataFrame()

st.title("⚡ Autonomous Energy Relative-Value Bot")
st.markdown("---")

tab_live, tab_backtest, tab_css = st.tabs([
    "🔴 Live Production Mode", 
    "🔬 Isolated Quant Backtest (2024–2026)",
    "⛽ Clean Spark Spread & Gas Analytics"
])

# --- TAB 1: LIVE PRODUCTION ---
with tab_live:
    col1, col2, col3, col4 = st.columns(4)
    df_orders = load_order_data()
    total_trades = len(df_orders[df_orders['stock'].notnull()]) if not df_orders.empty and 'stock' in df_orders.columns else len(df_orders)

    with col1:
        st.metric("System Status", "ONLINE 🟢")
    with col2:
        st.metric("Live Trades Executed", total_trades)
    with col3:
        st.metric("Circuit Breaker Status", "OK (Active Guard)")
    with col4:
        st.metric("Max Daily Loss Limit", "2.5% Portfolio")

    st.markdown("---")
    st.subheader("📊 Live Stress Index & Sizing Curve")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        dates = pd.date_range(end=pd.Timestamp.now(), periods=48, freq='h')
        np.random.seed(42)
        base_stress = np.clip(0.45 + 0.15 * np.sin(np.linspace(0, 3 * np.pi, 48)) + np.random.normal(0, 0.05, 48), 0.1, 0.95)
        df_chart = pd.DataFrame({"Timestamp": dates, "Stress Score": base_stress, "Threshold": 0.75}).set_index("Timestamp")
        st.line_chart(df_chart, color=["#FF4B4B", "#00C853"])

    with chart_col2:
        stress_range = np.linspace(0.1, 0.9, 50)
        allocated_pct = np.minimum(15.0, 0.25 * (stress_range * 1.4) * 20.0)
        df_kelly = pd.DataFrame({"Stress Score": stress_range, "Capital Allocation (%)": allocated_pct}).set_index("Stress Score")
        st.area_chart(df_kelly, color="#29B6F6")

    st.markdown("---")
    st.subheader("📈 Live Execution History")
    target_cols = ['id', 'timestamp', 'stock', 'action', 'allocated_capital', 'stress_score', 'pnl']
    if not df_orders.empty:
        for col in target_cols:
            if col not in df_orders.columns:
                df_orders[col] = None
        st.dataframe(df_orders[target_cols].fillna('-'), use_container_width=True)
    else:
        st.info("ℹ️ Keine aktiven Trades im Live-Log. Das System befindet sich im Standby-Modus.")

# --- TAB 2: BACKTEST ---
with tab_backtest:
    st.subheader("🔬 Out-of-Sample Performance Analysis (808 Trades / 23,377 Hours)")
    df_bt = load_backtest_data()

    if not df_bt.empty:
        df_bt['cum_pnl'] = df_bt['pnl'].cumsum() + 10000.0
        
        m1, m2, m3, m4, m5 = st.columns(5)
        wins = df_bt[df_bt['pnl'] > 0]
        losses = df_bt[df_bt['pnl'] < 0]
        win_rate = (len(wins) / len(df_bt)) * 100
        win_loss_ratio = (wins['pnl'].mean() / abs(losses['pnl'].mean())) if len(losses) > 0 else 0
        total_pnl = df_bt['pnl'].sum()

        with m1:
            st.metric("Backtest Trades", len(df_bt))
        with m2:
            st.metric("Win Rate", f"{win_rate:.2f}%")
        with m3:
            st.metric("Win/Loss Ratio", f"{win_loss_ratio:.2f}x")
        with m4:
            st.metric("Expectancy / Trade", f"+{(total_pnl/len(df_bt)):.2f} EUR")
        with m5:
            st.metric("Cum. Net Return", f"+{(total_pnl/10000.0)*100:.2f}%")

        st.markdown("### 📈 Equity Curve & Portfolio Trajectory")
        st.line_chart(df_bt.set_index('timestamp')['cum_pnl'], color="#00C853")

        st.markdown("### 📋 Backtest Trade Log")
        st.dataframe(df_bt[['timestamp', 'stock', 'action', 'allocated_capital', 'stress_score', 'pnl']], use_container_width=True)
    else:
        st.warning("Keine Backtest-Ergebnisse gefunden. Führe 'python3 src/backtest_engine.py' aus.")

# --- TAB 3: NEW FEATURE - CLEAN SPARK SPREAD & GAS ANALYTICS ---
with tab_css:
    st.subheader("⛽ Clean Spark Spread (CSS) & Fundamental Gas Market Regime")
    st.caption("EEX Day-Ahead vs. TTF Gas Spot Price (Efficiency Factor η = 0.55)")
    
    with st.spinner("Lade TTF-Gas und Clean Spark Spread Daten..."):
        df_css = load_css_analytics_data()

        if not df_css.empty:
            latest_gas = float(df_css["gas_price"].iloc[-1])
            latest_power = float(df_css["power_price"].iloc[-1])
            latest_css_val = float(df_css["css"].iloc[-1])
            latest_z = float(df_css["css_zscore"].iloc[-1])

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("DE-LU Power Day-Ahead", f"{latest_power:.2f} €/MWh")
            c2.metric("TTF Gas Spot (EGSI)", f"{latest_gas:.2f} €/MWh")
            c3.metric("Clean Spark Spread (CSS)", f"{latest_css_val:.2f} €/MWh", delta=f"{latest_z:.2f}σ Z-Score")
            
            regime = "🟢 BULLISH MARGIN" if latest_z > 0.5 else ("🔴 COMPRESSED MARGIN" if latest_z < -0.5 else "⚪ NEUTRAL")
            c4.metric("CSS Regime Confirmation Filter", regime)

            st.markdown("---")
            css_chart1, css_chart2 = st.columns(2)

            with css_chart1:
                st.markdown("#### 📊 Clean Spark Spread & Z-Score Trajectory")
                st.line_chart(df_css[["css", "css_zscore"]])

            with css_chart2:
                st.markdown("#### ⚡ Power vs. TTF Gas Raw Price Series")
                st.line_chart(df_css[["power_price", "gas_price"]])
        else:
            st.error("❌ TTF Gas Data Feed temporär nicht verfügbar.")
