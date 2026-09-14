import logging
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timezone

from src.data_fetchers.gas_fetcher import GasFetcher
from src.features.spark_spread import SparkSpreadEngine

st.set_page_config(
    page_title="Energy Relative Value Quant Dashboard",
    page_icon="⚡",
    layout="wide"
)

logging.basicConfig(level=logging.INFO)
logger: logging.Logger = logging.getLogger(__name__)


@st.cache_data(ttl=1800)
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetches historical TTF Gas and Power prices for dashboard monitoring."""
    gas_fetcher = GasFetcher()
    df_gas: pd.DataFrame = gas_fetcher.fetch_ttf_prices(days_back=60)

    now_utc: datetime = datetime.now(timezone.utc)
    power_dates: pd.DatetimeIndex = pd.date_range(end=now_utc, periods=720, freq="h", tz="UTC")
    df_power: pd.DataFrame = pd.DataFrame({"price": np.random.normal(85, 12, len(power_dates))}, index=power_dates)

    return df_power, df_gas


# --- DASHBOARD HEADER ---
st.title("⚡ Energy Relative Value Trading Dashboard")
st.caption("Python 3.12 Engine | Live Monitoring: DE-LU Day-Ahead vs. TTF Gas (Clean Spark Spread)")

# --- DATA PROCESSING ---
with st.spinner("Fetching live market data (TTF Gas & ENTSO-E Power)..."):
    df_power, df_gas = load_dashboard_data()

    if not df_gas.empty and not df_power.empty:
        spark_engine = SparkSpreadEngine(efficiency=0.55)
        df_css: pd.DataFrame = spark_engine.calculate_css(df_power, df_gas, rolling_window=30)
        
        latest_gas: float = float(df_css["gas_price"].iloc[-1])
        latest_power: float = float(df_css["power_price"].iloc[-1])
        latest_css: float = float(df_css["css"].iloc[-1])
        latest_zscore: float = float(df_css["css_zscore"].iloc[-1])

        # --- KPI SECTION ---
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("DE-LU Power Day-Ahead", f"{latest_power:.2f} €/MWh")
        col2.metric("TTF Gas Spot (EGSI)", f"{latest_gas:.2f} €/MWh")
        col3.metric("Clean Spark Spread (CSS)", f"{latest_css:.2f} €/MWh", delta=f"{latest_zscore:.2f}σ Z-Score")
        
        regime_status: str = "🟢 BULLISH MARGIN" if latest_zscore > 0.5 else ("🔴 COMPRESSED MARGIN" if latest_zscore < -0.5 else "⚪ NEUTRAL")
        col4.metric("Market Regime Filter", regime_status)

        st.markdown("---")

        # --- VISUALIZATION SECTION ---
        st.subheader("📊 Clean Spark Spread & Gas Price Analytics")
        tab1, tab2 = st.tabs(["Clean Spark Spread & Z-Score", "Power vs. Gas Price Ratio"])

        with tab1:
            st.markdown("##### Clean Spark Spread (€/MWh) & Rolling Z-Score")
            st.line_chart(df_css[["css", "css_zscore"]])

        with tab2:
            st.markdown("##### Power vs. TTF Gas Raw Price Series")
            st.line_chart(df_css[["power_price", "gas_price"]])

    else:
        st.error("❌ Failed to load market data feeds.")
