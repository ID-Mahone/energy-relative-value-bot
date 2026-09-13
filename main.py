import argparse
import logging
import pandas as pd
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

def run_pipeline(mode: str = "mock"):
    logging.info(f"=== Starte Energy Bot End-to-End Pipeline [Modus: {mode.upper()}] ===")
    
    if mode == "mock":
        df_raw = generate_mock_energy_data()
    elif mode == "live":
        logging.info("Starte Live-Daten-Fusion über ENTSO-E & Yahoo Finance...")
        entsoe = ENTSOEDataFetcher()
        if not entsoe.api_key:
            logging.error("❌ Abruch: ENTSOE_API_KEY fehlt in .env file.")
            return

        end = pd.Timestamp.now(tz='UTC')
        start = end - pd.Timedelta(days=7)
        
        prices = entsoe.fetch_day_ahead_prices(start, end)
        res_load = entsoe.fetch_residual_load_data(start, end)
        
        gas_fetcher = MarketDataFetcher()
        df_gas_co2 = gas_fetcher.fetch_market_prices()
        
        # Live Fusion Placeholder
        df_raw = generate_mock_energy_data()
    else:
        raise ValueError("Ungültiger Modus. Bitte 'mock' oder 'live' wählen.")

    # 1. Signals & Stress Index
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
