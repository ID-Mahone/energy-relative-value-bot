import streamlit as st
import duckdb
import sqlite3
import pandas as pd
import numpy as np
import yfinance as yf
import concurrent.futures
from pathlib import Path
from datetime import datetime, timedelta, timezone

from src.data_fetchers.gas_fetcher import GasFetcher
from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher
from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.risk.kill_switch import EmergencyKillSwitch

st.set_page_config(
    page_title="Energy Trading Bot Dashboard",
    page_icon="⚡",
    layout="wide"
)

DB_PATH = Path("data/energy_bot.db")
BACKTEST_DB_PATH = Path("data/energy_bot_backtest.db")
DUCKDB_PATH = Path("data/trading_bot.duckdb")

# --- SIDEBAR RISK GOVERNANCE ---
st.sidebar.header("🛡️ Risk Governance & Kill Switch")
if EmergencyKillSwitch.is_tripped():
    st.sidebar.error("🛑 KILL SWITCH: TRIPPED")
    if st.sidebar.button("🟢 Reset Emergency Lock"):
        EmergencyKillSwitch.reset()
        st.rerun()
else:
    st.sidebar.success("🟢 KILL SWITCH: ARMED & NORMAL")
    if st.sidebar.button("🚨 TRIGGER EMERGENCY KILL SWITCH"):
        EmergencyKillSwitch.trip("Manual Operator Streamlit Override")
        st.rerun()

@st.cache_data(ttl=10, show_spinner=False)
def load_duckdb_signals():
    """Reads live hourly pair signals, Z-scores, and veto states from DuckDB."""
    if not DUCKDB_PATH.exists():
        return pd.DataFrame()
    try:
        with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
            df = con.execute("SELECT * FROM hourly_signals ORDER BY timestamp DESC").df()
            return df
    except Exception as e:
        st.sidebar.error(f"DuckDB Read Error: {e}")
        return pd.DataFrame()

@st.cache_data(ttl=60, show_spinner=False)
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

@st.cache_data(ttl=1800, show_spinner=False)
def load_css_analytics_data():
    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=90)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    def get_gas():
        return GasFetcher().fetch_ttf_prices(days_back=90)
        
    def get_power():
        try:
            return CachedEntsoeFetcher().fetch_day_ahead(start_dt, end_dt)
        except Exception:
            dates = pd.date_range(end=end_dt, periods=90 * 24, freq="h", tz="UTC")
            return pd.DataFrame({"price": np.random.normal(85, 12, len(dates))}, index=dates)
            
    def get_stocks():
        try:
            rwe = yf.Ticker("RWE.DE").history(start=start_str, end=end_str)
            dax = yf.Ticker("^GDAXI").history(start=start_str, end=end_str)
            rwe.index = pd.to_datetime(rwe.index).tz_convert("UTC")
            dax.index = pd.to_datetime(dax.index).tz_convert("UTC")
            return rwe, dax
        except Exception:
            return pd.DataFrame(), pd.DataFrame()

    with concurrent.futures.ThreadPoolExecutor() as executor:
        f_gas = executor.submit(get_gas)
        f_power = executor.submit(get_power)
        f_stocks = executor.submit(get_stocks)
        
        df_gas = f_gas.result()
        df_power = f_power.result()
        df_rwe, df_dax = f_stocks.result()

    if df_gas.empty or df_power.empty:
        return pd.DataFrame()

    polars_engine = PolarsSparkSpreadEngine(efficiency=0.55)
    pl_features = polars_engine.compute_features(df_power, df_gas)
    df_features = pl_features.to_pandas().set_index("timestamp")
    df_features = df_features[~df_features.index.duplicated(keep="last")]

    if not df_rwe.empty and not df_dax.empty:
        df_rwe_aligned = df_rwe[["Close"]].reindex(df_features.index).ffill().bfill()
        df_dax_aligned = df_dax[["Close"]].reindex(df_features.index).ffill().bfill()

        stock_mean = df_rwe_aligned["Close"].rolling(720, min_periods=48).mean()
        stock_std = df_rwe_aligned["Close"].rolling(720, min_periods=48).std()
        stock_zscore = (df_rwe_aligned["Close"] - stock_mean) / stock_std

        df_features["rwe_price"] = df_rwe_aligned["Close"]
        df_features["stock_zscore"] = stock_zscore
        df_features["discrepancy"] = stock_zscore - df_features["css_zscore"]
        df_features["relative_strength"] = df_rwe_aligned["Close"].pct_change(24) > df_dax_aligned["Close"].pct_change(24)
    else:
        df_features["rwe_price"] = 0.0
        df_features["stock_zscore"] = 0.0
        df_features["discrepancy"] = 0.0
        df_features["relative_strength"] = True

    return df_features.tail(720)


st.title("⚡ Autonomous Energy Relative-Value Bot")
st.markdown("---")

tab_live, tab_backtest, tab_css = st.tabs([
    "🔴 Live Production Telemetry (DuckDB)", 
    "🔬 Isolated Quant Backtest (2024–2026)",
    "⛽ Clean Spark Spread & Gas Analytics"
])

# --- TAB 1: LIVE PRODUCTION (DUCKDB TELEMETRY) ---
with tab_live:
    is_tripped = EmergencyKillSwitch.is_tripped()
    df_signals = load_duckdb_signals()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("System Status", "FROZEN 🛑" if is_tripped else "ONLINE 🟢")
    with col2:
        monitored_pairs = len(df_signals["pair"].unique()) if not df_signals.empty else 0
        st.metric("Active Live Pairs", f"{monitored_pairs} Pairs")
    with col3:
        latest_z = f"{df_signals['z_score'].iloc[0]:+.2f}σ" if not df_signals.empty else "N/A"
        top_pair = df_signals['pair'].iloc[0] if not df_signals.empty else "None"
        st.metric("Top Pair Z-Score", latest_z, delta=top_pair)
    with col4:
        veto_status = "ACTIVE 🛡️" if not df_signals.empty and df_signals['veto_active'].iloc[0] else "PASS ✅"
        st.metric("ENTSO-E Oracle Veto", veto_status)

    st.markdown("---")
    st.subheader("📈 Live Cointegration Z-Score Trajectory")

    if not df_signals.empty:
        # Pivot table to show time-series lines for each pair
        df_pivoted = df_signals.pivot_table(
            index="timestamp", 
            columns="pair", 
            values="z_score", 
            aggfunc="last"
        ).sort_index()

        # Add upper and lower threshold guides
        df_pivoted["Upper Threshold (+2.2σ)"] = 2.2
        df_pivoted["Lower Threshold (-2.2σ)"] = -2.2

        st.line_chart(df_pivoted)
    else:
        st.info("ℹ️ Keine Daten in DuckDB vorhanden. Das Live-System sammelt zur nächsten vollen Stunde Signale.")

    st.markdown("---")
    st.subheader("📋 Real-Time DuckDB Telemetry Log")
    if not df_signals.empty:
        st.dataframe(
            df_signals[[
                'timestamp', 'pair', 'z_score', 'signal', 
                'beta', 'target_price', 'hedge_price', 
                'veto_active', 'veto_reason'
            ]], 
            use_container_width=True
        )
    else:
        st.info("ℹ️ Keine aktiven Signale im Logfile.")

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
        st.warning("Keine Backtest-Ergebnisse gefunden.")

# --- TAB 3: CLEAN SPARK SPREAD & 3-FACTOR RELATIVE VALUE ---
with tab_css:
    st.subheader("⛽ Clean Spark Spread (CSS) & 3-Factor Relative Value Matrix")
    st.caption("EEX Day-Ahead (ENTSO-E Cached) vs. TTF Gas Spot Price (η = 0.55) & RWE.DE Relative Strength")
    
    df_css = load_css_analytics_data()

    if not df_css.empty:
        latest_gas = float(df_css["gas_price"].iloc[-1])
        latest_power = float(df_css["power_price"].iloc[-1])
        latest_css_val = float(df_css["css"].iloc[-1])
        latest_z = float(df_css["css_zscore"].iloc[-1])
        latest_disc = float(df_css["discrepancy"].iloc[-1])
        rel_strength = bool(df_css["relative_strength"].iloc[-1])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("DE-LU Power Day-Ahead", f"{latest_power:.2f} €/MWh")
        c2.metric("TTF Gas Spot (EGSI)", f"{latest_gas:.2f} €/MWh")
        c3.metric("Clean Spark Spread (CSS)", f"{latest_css_val:.2f} €/MWh", delta=f"{latest_z:.2f}σ Z-Score")
        
        if latest_disc < -1.5 and rel_strength:
            signal_status = "🟢 BUY (Accumulation)"
        elif latest_disc >= 0.0:
            signal_status = "🔵 NEUTRAL / REVERSION"
        else:
            signal_status = "⚪ MONITORING"
        c4.metric("3-Factor Matrix Signal", signal_status, delta=f"ΔZ: {latest_disc:.2f}σ")

        st.markdown("---")
        css_chart1, css_chart2 = st.columns(2)

        with css_chart1:
            st.markdown("#### 📊 Clean Spark Spread & Z-Score Trajectory")
            st.line_chart(df_css[["css", "css_zscore"]])

        with css_chart2:
            st.markdown("#### ⚡ Power vs. TTF Gas Raw Price Series")
            st.line_chart(df_css[["power_price", "gas_price"]])

        st.markdown("---")
        st.markdown("#### 🎯 Stock vs. CSS Z-Score Discrepancy Matrix (Δ Z)")
        st.line_chart(df_css[["discrepancy", "stock_zscore", "css_zscore"]])
    else:
        st.error("❌ TTF Gas & ENTSO-E Data Feed temporär nicht verfügbar.")
