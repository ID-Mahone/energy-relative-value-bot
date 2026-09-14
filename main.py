import argparse
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from src.data_fetchers.mock_generator import generate_mock_energy_data
from src.data_fetchers.gas_carbon_client import MarketDataFetcher
from src.data_fetchers.stock_client import StockDataFetcher
from src.data_fetchers.entsoe_client import ENTSOEDataFetcher
from src.features.signals import SignalEngine
from src.features.stress_index import CompositeEnergyStressIndex
from src.models.pair_trading import EnergyPairTrader
from src.execution.risk import KellyPositionSizer
from src.execution.broker import PaperBroker
from src.utils.notifier import TradeNotifier
from src.models.plot_results import plot_backtest_results
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def validate_live_data(df: pd.DataFrame, max_stale_hours: int = 4) -> bool:
    """Prüft Datenfrische und Datenqualität vor Signalgenerierung."""
    if df is None or df.empty:
        logging.error("❌ Data Quality Check FAILED: Dataframe ist leer!")
        return False

    latest_ts = pd.to_datetime(df['timestamp'].iloc[-1])
    now = pd.Timestamp.now(tz='UTC')

    if latest_ts.tzinfo is None:
        latest_ts = latest_ts.tz_localize('UTC')

    age_hours = (now - latest_ts).total_seconds() / 3600.0
    logging.info(f"⏱️ Datenfrische-Prüfung: Neuester Timestamp = {latest_ts} (Alter: {age_hours:.2f} Stunden)")

    if age_hours > max_stale_hours:
        logging.error(f"🚨 DATA STALE GUARD TRIGGERED: Daten sind {age_hours:.2f}h alt (Limit: {max_stale_hours}h). Trading unterbrochen!")
        notifier = TradeNotifier()
        notifier.send_telegram_message(f"⚠️ *DATA STALE GUARD TRIGGERED*\nDaten sind {age_hours:.1f} Std alt! Trading pausiert.")
        return False

    critical_cols = ['power_price_eur_mwh', 'residual_load_mw', 'wind_mw', 'solar_mw']
    for col in critical_cols:
        if col in df.columns and df[col].isna().all():
            logging.error(f"❌ Data Quality Check FAILED: Spalte '{col}' enthält nur NaN-Werte!")
            return False

    logging.info("✅ Data Quality & Stale Check ERFOLGREICH bestanden.")
    return True

def build_live_energy_dataframe(entsoe_prices, entsoe_res_load, df_renewables, df_gas_co2):
    logging.info("Fusioniere reale ENTSO-E, Erneuerbare, Gas- und CO2-Marktdaten...")
    
    if entsoe_prices is not None and not entsoe_prices.empty:
        df_merged = entsoe_prices.copy()
        df_merged.columns = ['power_price_eur_mwh'] if len(df_merged.columns) == 1 else df_merged.columns
        if 'price' in df_merged.columns:
            df_merged.rename(columns={'price': 'power_price_eur_mwh'}, inplace=True)
    else:
        raise ValueError("ENTSO-E Strompreise konnten nicht geladen werden.")

    if entsoe_res_load is not None and not entsoe_res_load.empty:
        res_df = entsoe_res_load.copy()
        res_df.columns = ['residual_load_mw'] if len(res_df.columns) == 1 else res_df.columns
        if 'residual_load' in res_df.columns:
            res_df.rename(columns={'residual_load': 'residual_load_mw'}, inplace=True)
        df_merged = df_merged.join(res_df, how='left')
    else:
        logging.warning("Residuallast-Daten fehlen, verwende Not-Fallback.")
        df_merged['residual_load_mw'] = 30000.0

    if df_renewables is not None and not df_renewables.empty:
        df_merged = df_merged.join(df_renewables, how='left')

    if df_gas_co2 is not None and not df_gas_co2.empty:
        if 'Date' in df_gas_co2.columns:
            df_gas_co2['Date'] = pd.to_datetime(df_gas_co2['Date'])
            df_gas_co2.set_index('Date', inplace=True)
        
        df_merged = df_merged.join(df_gas_co2, how='left')

    # Standard-Spalten-Mapping & Absicherung für SignalEngine
    if 'TTF_Gas' in df_merged.columns:
        df_merged['gas_price_eur_mwh'] = df_merged['TTF_Gas']
    else:
        df_merged['gas_price_eur_mwh'] = 35.0
        df_merged['TTF_Gas'] = 35.0

    if 'EUA_Carbon' in df_merged.columns:
        df_merged['co2_price_eur_t'] = df_merged['EUA_Carbon']
    else:
        df_merged['co2_price_eur_t'] = 65.0
        df_merged['EUA_Carbon'] = 65.0

    if 'wind_mw' not in df_merged.columns: df_merged['wind_mw'] = 15000.0
    if 'solar_mw' not in df_merged.columns: df_merged['solar_mw'] = 8000.0

    df_merged.reset_index(inplace=True)
    if 'index' in df_merged.columns:
        df_merged.rename(columns={'index': 'timestamp'}, inplace=True)
    elif 'Datetime' in df_merged.columns:
        df_merged.rename(columns={'Datetime': 'timestamp'}, inplace=True)

    df_merged.ffill(inplace=True)
    df_merged.bfill(inplace=True)

    df_merged.to_csv(RAW_DATA_DIR / "real_fused_market_data.csv", index=False)
    logging.info(f"Reale Datenfusion erfolgreich: {len(df_merged)} Stundensätze verarbeitet.")
    return df_merged

def run_pipeline(mode: str = "mock"):
    logging.info(f"=== Starte Energy Bot End-to-End Pipeline [Modus: {mode.upper()}] ===")
    
    if mode == "mock":
        df_raw = generate_mock_energy_data()
    elif mode == "live":
        logging.info("Starte Live-Daten-Fusion über ENTSO-E & Yahoo Finance...")
        entsoe = ENTSOEDataFetcher()
        if not entsoe.api_key:
            logging.error("❌ Abbruch: ENTSOE_API_KEY fehlt in .env file.")
            return

        end = pd.Timestamp.now(tz='UTC')
        start = end - pd.Timedelta(days=30)
        
        prices = entsoe.fetch_day_ahead_prices(start, end)
        res_load = entsoe.fetch_residual_load_data(start, end)
        renewables = entsoe.fetch_renewable_forecast(start, end)
        
        gas_fetcher = MarketDataFetcher()
        df_gas_co2 = gas_fetcher.fetch_market_prices()
        
        df_raw = build_live_energy_dataframe(prices, res_load, renewables, df_gas_co2)
        
        if not validate_live_data(df_raw, max_stale_hours=4):
            logging.error("🛑 Pipeline wegen mangelnder Datenqualität / Veraltung gestoppt.")
            return
    else:
        raise ValueError("Ungültiger Modus. Bitte 'mock' oder 'live' wählen.")

    engine = SignalEngine(z_threshold=0.2)
    df_signals = engine.process_data(df_raw)

    stress_engine = CompositeEnergyStressIndex()
    df_signals = stress_engine.calculate_stress_index(df_signals)
    df_signals.to_csv(PROCESSED_DATA_DIR / "market_signals.csv", index=False)

    stock_fetcher = StockDataFetcher()
    stock_fetcher.fetch_stock_prices()

    pair_trader = EnergyPairTrader(long_stock='RWE', short_stock='ENGIE')
    df_pair_results = pair_trader.run_pair_backtest()

    active_trades = df_pair_results[df_pair_results['signal_d1'] != 0]
    if len(active_trades) > 0 and not active_trades['pair_pnl'].isna().all():
        win_rate = (active_trades['pair_pnl'] > 0).mean()
        avg_win = active_trades[active_trades['pair_pnl'] > 0]['pair_pnl'].mean() if (active_trades['pair_pnl'] > 0).any() else 0.01
        avg_loss = abs(active_trades[active_trades['pair_pnl'] < 0]['pair_pnl'].mean()) if (active_trades['pair_pnl'] < 0).any() else 0.01
    else:
        win_rate, avg_win, avg_loss = 0.50, 0.01, 0.01

    if np.isnan(avg_win) or avg_win <= 0: avg_win = 0.01
    if np.isnan(avg_loss) or avg_loss <= 0: avg_loss = 0.01
    if np.isnan(win_rate): win_rate = 0.50

    sizer = KellyPositionSizer(half_kelly=True, max_position_pct=0.25)
    allocated_capital = sizer.calculate_position_size(
        win_rate=win_rate, 
        avg_win=avg_win, 
        avg_loss=avg_loss, 
        portfolio_value=100000.0
    )
    logging.info(f"🎯 Dynamic Kelly Capital Allocation: {allocated_capital:.2f} EUR (Win Rate: {win_rate*100:.1f}%)")

    last_row = df_signals.iloc[-1]
    if last_row['energy_stress_score'] > 0 and allocated_capital > 0:
        broker = PaperBroker()
        broker.execute_order(
            stock="RWE.DE", 
            action="BUY", 
            current_price=34.50, 
            leverage=1.0, 
            position_value=allocated_capital
        )
        
        notifier = TradeNotifier()
        notifier.send_trade_alert(
            stock="RWE.DE",
            action="BUY (LONG)",
            leverage=1.0,
            css_zscore=last_row['css_zscore'],
            res_load_zscore=last_row['res_load_zscore'],
            allocated_capital=allocated_capital
        )

    plot_backtest_results()
    logging.info("=== Autonomous Pipeline Execution Completed ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Energy Relative Value Trading Bot CLI")
    parser.add_argument("--mode", type=str, default="mock", choices=["mock", "live"], help="Modus: 'mock' oder 'live'")
    args = parser.parse_args()
    
    run_pipeline(mode=args.mode)
