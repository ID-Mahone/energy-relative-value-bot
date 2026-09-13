import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from src.utils.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

st.set_page_config(page_title="Energy Relative Value Bot Control Center", layout="wide")

st.title("⚡ Energy Relative Value Trading Bot")
st.markdown("### Autonomous Signal Generation, Pair Trading & Risk Management")

# Data loading
signals_file = PROCESSED_DATA_DIR / "market_signals.csv"
orders_file = PROCESSED_DATA_DIR / "paper_orders.csv"
stocks_file = RAW_DATA_DIR / "real_stock_prices.csv"

if signals_file.exists():
    df_sig = pd.read_csv(signals_file)
    last_row = df_sig.iloc[-1]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Composite Stress Score", f"{last_row['energy_stress_score']:+.3f}")
    col2.metric("CSS Z-Score", f"{last_row['css_zscore']:+.2f}σ")
    col3.metric("Res Load Z-Score", f"{last_row['res_load_zscore']:+.2f}σ")
    col4.metric("Last Power Price", f"{last_row['power_price_eur_mwh']:.2f} €/MWh")

    st.markdown("---")

    # Tabs for navigation
    tab1, tab2, tab3 = st.tabs(["📊 Market Signals & Spreads", "⚖️ Pair Trading (RWE vs ENGIE)", "📋 Execution & Paper Orders"])

    with tab1:
        st.subheader("Day-Ahead Power Price vs Composite Energy Stress Score")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_sig['timestamp'], y=df_sig['power_price_eur_mwh'], name="Power Price (€/MWh)", yaxis="y1"))
        fig.add_trace(go.Scatter(x=df_sig['timestamp'], y=df_sig['energy_stress_score'], name="Stress Index", yaxis="y2", line=dict(color="orange")))
        fig.update_layout(
            yaxis=dict(title="Power Price (€/MWh)"),
            yaxis2=dict(title="Energy Stress Index", overlaying="y", side="right"),
            height=450
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Mean-Reverting Price Ratio (RWE / ENGIE)")
        if stocks_file.exists():
            df_stocks = pd.read_csv(stocks_file)
            df_stocks['Ratio'] = df_stocks['RWE_Close'] / df_stocks['ENGIE_Close']
            
            fig_pair = go.Figure()
            fig_pair.add_trace(go.Scatter(x=df_stocks['Date'], y=df_stocks['Ratio'], name="RWE/ENGIE Ratio"))
            fig_pair.update_layout(title="Spread Ratio Trend", height=400)
            st.plotly_chart(fig_pair, use_container_width=True)
        else:
            st.info("Aktiendaten noch nicht verfügbar.")

    with tab3:
        st.subheader("Executed Paper Orders (Kelly Allocated)")
        if orders_file.exists():
            df_orders = pd.read_csv(orders_file)
            st.dataframe(df_orders.sort_values(by="timestamp", ascending=False), use_container_width=True)
        else:
            st.info("Noch keine Ausführungen protokolliert.")
else:
    st.warning("Keine Marktsignale gefunden. Bitte Pipeline ausführen.")
