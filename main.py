import argparse
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from src.data_fetchers.gas_carbon_client import MarketDataFetcher
from src.data_fetchers.stock_client import StockDataFetcher
from src.data_fetchers.entsoe_client import ENTSOEDataFetcher
from src.features.signals import SignalEngine
from src.features.stress_index import CompositeEnergyStressIndex
from src.models.day_ahead_directional import DayAheadRegimeTrader
from src.execution.risk import KellyPositionSizer
from src.execution.broker import PaperBroker
from src.utils.notifier import TradeNotifier
from src.models.plot_results import plot_backtest_results
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def validate_live_data(df: pd.DataFrame, max_stale_hours: int = 4) -> bool:
    if df is None or df.empty:
        logging.error("❌ Data Quality Check FAILED: Dataframe ist leer!")
        return False

    latest_ts = pd.to_datetime(df['timestamp'].iloc[-1])
    now = pd.Timestamp.now(tz='UTC')
    if latest_ts.tzinfo is None: latest_ts = latest_ts.tz_localize('UTC')

    age_hours = (now - latest_ts).total_seconds() / 3600.0
    logging.info(f"⏱️ Datenfrische-Prüfung: Neuester Timestamp = {latest_ts} (Alter: {age_hours:.2f} Stunden)")

    if age_hours > max_stale_hours:
        logging.error(f"🚨 DATA STALE GUARD TRIGGERED: Daten sind {age_hours:.2f}h alt! Trading unterbrochen.")
        notifier = TradeNotifier()
        notifier.send_telegram_message(f"⚠️ *DATA STALE GUARD TRIGGERED*\nDaten sind {age_hours:.1f} Std alt! Trading pausiert.")
        return False

    logging.info("✅ Data Quality & Stale Check ERFOLGREICH bestanden.")
    return True

def build_live_energy_dataframe(df_entsoe, df_gas_co2):
    logging.info("Fusioniere reale ENTSO-E, Erneuerbare, Gas- und CO2-Marktdaten...")
    df_merged = df_entsoe.copy()

    if df_gas_co2 is not None and not df_gas_co2.empty:
        if 'Date' in df_gas_co2.columns:
            df_gas_co2['Date'] = pd.to_datetime(df_gas_co2['Date'])
            df_gas_co2.set_index('Date', inplace=True)
        df_merged = df_merged.join(df_gas_co2, how='left')

    df_merged['gas_price_eur_mwh'] = df_merged['TTF_Gas'] if 'TTF_Gas' in df_merged.columns else 35.0
    df_merged['co2_price_eur_t'] = df_merged['EUA_Carbon'] if 'EUA_Carbon' in df_merged.columns else 65.0

    df_merged.reset_index(inplace=True)
    if 'index' in df_merged.columns: df_merged.rename(columns={'index': 'timestamp'}, inplace=True)
    elif 'Datetime' in df_merged.columns: df_merged.rename(columns={'Datetime': 'timestamp'}, inplace=True)

    df_merged.ffill(inplace=True)
    df_merged.bfill(inplace=True)
    df_merged.to_csv(RAW_DATA_DIR / "real_fused_market_data.csv", index=False)
    logging.info(f"Reale Datenfusion erfolgreich: {len(df_merged)} Stundensätze verarbeitet.")
    return df_merged

def run_pipeline(mode: str = "live"):
    logging.info(f"=== Starte Energy Bot End-to-End Pipeline [Modus: {mode.upper()}] ===")
    
    entsoe = ENTSOEDataFetcher()
    if not entsoe.api_key:
        logging.error("❌ Abbruch: ENTSOE_API_KEY fehlt in .env file.")
        return

    end = pd.Timestamp.now(tz='UTC')
    start = end - pd.Timedelta(days=30)
    
    df_entsoe = entsoe.fetch_market_data_incremental(start, end)
    gas_fetcher = MarketDataFetcher()
    df_gas_co2 = gas_fetcher.fetch_market_prices()
    
    df_raw = build_live_energy_dataframe(df_entsoe, df_gas_co2)
    
    if not validate_live_data(df_raw, max_stale_hours=4):
        logging.error("🛑 Pipeline wegen mangelnder Datenqualität / Veraltung gestoppt.")
        return

    engine = SignalEngine(z_threshold=0.2)
    df_signals = engine.process_data(df_raw)

    stress_engine = CompositeEnergyStressIndex()
    df_signals = stress_engine.calculate_stress_index(df_signals)
    df_signals.to_csv(PROCESSED_DATA_DIR / "market_signals.csv", index=False)

    stock_fetcher = StockDataFetcher()
    stock_fetcher.fetch_stock_prices()

    # DAY-AHEAD REGIME STRATEGY LOGIK
    regime_trader = DayAheadRegimeTrader(target_stock="RWE.DE", stress_threshold=0.5, peak_price_threshold=80.0)
    trade_decision = regime_trader.evaluate_t1_signals(df_signals)

    if trade_decision['action'] == "BUY":
        sizer = KellyPositionSizer(half_kelly=True, max_position_pct=0.25)
        allocated_capital = sizer.calculate_position_size(
            win_rate=0.60, avg_win=0.02, avg_loss=0.01, portfolio_value=100000.0
        )
        
        broker = PaperBroker()
        broker.execute_order(
            stock="RWE.DE", 
            action="BUY", 
            current_price=34.50, 
            leverage=1.0, 
            position_value=allocated_capital,
            strategy_signal="T1_DAY_AHEAD_STRESS_BUY"
        )
        
        notifier = TradeNotifier()
        notifier.send_trade_alert(
            stock="RWE.DE",
            action="BUY (T+1 Regime)",
            leverage=1.0,
            css_zscore=df_signals.iloc[-1].get('css_zscore', 0.0),
            res_load_zscore=df_signals.iloc[-1].get('res_load_zscore', 0.0),
            allocated_capital=allocated_capital
        )

    plot_backtest_results()
    logging.info("=== Autonomous Pipeline Execution Completed ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Energy Relative Value Trading Bot CLI")
    parser.add_argument("--mode", type=str, default="live", choices=["mock", "live"])
    args = parser.parse_args()
    run_pipeline(mode=args.mode)
