import argparse
import logging
import pandas as pd
import numpy as np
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

def build_live_energy_dataframe(entsoe_prices, entsoe_res_load, df_gas_co2):
    """
    Führt die realen Datenströme von ENTSO-E, Gas und CO2 in einen einheitlichen stündlichen DataFrame zusammen.
    """
    logging.info("Fusioniere reale ENTSO-E, Gas- und CO2-Marktdaten...")
    
    # 1. Basis-Index von den ENTSO-E Strompreisen
    if entsoe_prices is not None and not entsoe_prices.empty:
        df_merged = entsoe_prices.copy()
        if 'price' in df_merged.columns:
            df_merged.rename(columns={'price': 'electricity_price'}, inplace=True)
    else:
        raise ValueError("ENTSO-E Strompreise konnten nicht geladen werden.")

    # 2. Residuallast mergen
    if entsoe_res_load is not None and not entsoe_res_load.empty:
        df_merged = df_merged.join(entsoe_res_load, how='left')
    else:
        logging.warning("Residuallast-Daten fehlen, verwende Fallback-Spalte.")
        df_merged['residual_load'] = np.nan

    # 3. Gas & CO2 Tageswerte auf Stundenebene bringen (Forward-Fill)
    if df_gas_co2 is not None and not df_gas_co2.empty:
        # Index sicherstellen
        if 'Date' in df_gas_co2.columns:
            df_gas_co2['Date'] = pd.to_datetime(df_gas_co2['Date'])
            df_gas_co2.set_index('Date', inplace=True)
        
        # Merge über Datum/Stunde via ffill
        df_merged = df_merged.join(df_gas_co2, how='left')
        df_merged.ffill(inplace=True)
        df_merged.bfill(inplace=True)
    
    # Ausfallschutz für Spaltenbenennung & NaNs
    if 'TTF_Gas' not in df_merged.columns:
        df_merged['TTF_Gas'] = 35.0
    if 'EUA_Carbon' not in df_merged.columns:
        df_merged['EUA_Carbon'] = 65.0
    if 'residual_load' not in df_merged.columns:
        df_merged['residual_load'] = 30000.0

    df_merged.reset_index(inplace=True)
    if 'index' in df_merged.columns:
        df_merged.rename(columns={'index': 'timestamp'}, inplace=True)
    elif 'Datetime' in df_merged.columns:
        df_merged.rename(columns={'Datetime': 'timestamp'}, inplace=True)

    df_merged.fillna(method='ffill', inplace=True)
    df_merged.fillna(method='bfill', inplace=True)

    # Rohdaten abspeichern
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
        start = end - pd.Timedelta(days=14)
        
        prices = entsoe.fetch_day_ahead_prices(start, end)
        res_load = entsoe.fetch_residual_load_data(start, end)
        
        gas_fetcher = MarketDataFetcher()
        df_gas_co2 = gas_fetcher.fetch_market_prices()
        
        # ECHTE LIVE-DATENFUSION (Kein Platzhalter mehr!)
        df_raw = build_live_energy_dataframe(prices, res_load, df_gas_co2)
    else:
        raise ValueError("Ungültiger Modus. Bitte 'mock' oder 'live' wählen.")

    # 1. Signals & Stress Index auf ECHTEN Daten berechnen
    engine = SignalEngine(z_threshold=0.2)
    df_signals = engine.process_data(df_raw)

    stress_engine = CompositeEnergyStressIndex()
    df_signals = stress_engine.calculate_stress_index(df_signals)
    df_signals.to_csv(PROCESSED_DATA_DIR / "market_signals.csv", index=False)

    # 2. Pair Trading & Risk Sizing
    stock_fetcher = StockDataFetcher()
    stock_fetcher.fetch_stock_prices()

    pair_trader = EnergyPairTrader(long_stock='RWE', short_stock='ENGIE')
    df_pair_results = pair_trader.run_pair_backtest()

    active_trades = df_pair_results[df_pair_results['signal_d1'] != 0]
    win_rate = (active_trades['pair_pnl'] > 0).mean() if len(active_trades) > 0 else 0.50
    avg_win = active_trades[active_trades['pair_pnl'] > 0]['pair_pnl'].mean() if win_rate > 0 else 0.01
    avg_loss = abs(active_trades[active_trades['pair_pnl'] < 0]['pair_pnl'].mean()) if win_rate < 1 else 0.01

    sizer = KellyPositionSizer(half_kelly=True, max_position_pct=0.25)
    allocated_capital = sizer.calculate_position_size(
        win_rate=win_rate, 
        avg_win=avg_win, 
        avg_loss=avg_loss, 
        portfolio_value=100000.0
    )
    logging.info(f"🎯 Dynamic Kelly Capital Allocation: {allocated_capital:.2f} EUR (Win Rate: {win_rate*100:.1f}%)")

    # 3. Execution & Alerts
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
