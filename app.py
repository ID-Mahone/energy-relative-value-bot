import streamlit as st
import pandas as pd
from src.utils.config import PROCESSED_DATA_DIR

st.set_page_config(page_title="Energy RV Bot Control Center", layout="wide")

st.title("⚡ Energy Relative Value Trading Bot Control Center")
st.markdown("---")

# 1. Signale & Stress Index laden
signals_file = PROCESSED_DATA_DIR / "market_signals.csv"
orders_file = PROCESSED_DATA_DIR / "paper_orders.csv"

if signals_file.exists():
    df_sig = pd.read_csv(signals_file)
    last_row = df_sig.iloc[-1]
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Composite Stress Index", f"{last_row.get('energy_stress_score', 0):.2f}")
    col2.metric("CSS Z-Score", f"{last_row['css_zscore']:.2f} σ")
    col3.metric("Res Load Z-Score", f"{last_row['res_load_zscore']:.2f} σ")
    col4.metric("Power Price (Avg)", f"{last_row['power_price_eur_mwh']:.2f} €/MWh")

    st.subheader("📊 Composite Energy Stress Index Trend")
    st.line_chart(df_sig.set_index('timestamp')[['css_zscore', 'res_load_zscore', 'energy_stress_score']])
else:
    st.warning("Keine Signal-Daten gefunden. Bitte zuerst main.py ausführen.")

# 2. Paper Orders anzeigen
st.subheader("📜 Ausgeführte Paper-Trading Orders")
if orders_file.exists():
    df_orders = pd.read_csv(orders_file)
    st.dataframe(df_orders, use_container_width=True)
else:
    st.info("Noch keine Paper-Orders in paper_orders.csv verzeichnet.")
