import argparse
import logging
import pandas as pd
from src.data_fetchers.mock_generator import generate_mock_energy_data
from src.data_fetchers.gas_carbon_client import MarketDataFetcher
from src.data_fetchers.stock_client import StockDataFetcher
from src.features.signals import SignalEngine
from src.features.stress_index import CompositeEnergyStressIndex
from src.models.backtest import EnergyBacktester
from src.models.equity_backtest import CrossAssetBacktester
from src.models.ml_classifier import MLSignalEngine
from src.models.pair_trading import EnergyPairTrader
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
        logging.info("Hole aktuelle TTF Gas- und CO2-Daten...")
        gas_fetcher = MarketDataFetcher()
        gas_fetcher.fetch_market_prices()
        logging.info("Warte auf ENTSO-E API Key für vollständige Live-Daten-Fusion.")
        return
    else:
        raise ValueError("Ungültiger Modus. Bitte 'mock' oder 'live' wählen.")

    # 1. Base Signal Engine & Composite Energy Stress Index
    logging.info("Berechne Signals & Clean Spark Spread...")
    engine = SignalEngine(z_threshold=0.2)
    df_signals = engine.process_data(df_raw)

    logging.info("Berechne Composite Energy Stress Index...")
    stress_engine = CompositeEnergyStressIndex()
    df_signals = stress_engine.calculate_stress_index(df_signals)
    df_signals.to_csv(PROCESSED_DATA_DIR / "market_signals.csv", index=False)

    # 2. Physischer Strom-Backtest
    logging.info("Starte physischen Strom-Backtest...")
    backtester = EnergyBacktester()
    df_results = backtester.run_backtest(df_signals)
    df_results.to_csv(PROCESSED_DATA_DIR / "backtest_results.csv", index=False)

    # 3. Cross-Asset Single-Stock & Pair Trading Backtests
    logging.info("Hole Aktiendaten & starte Cross-Asset Backtests...")
    stock_fetcher = StockDataFetcher()
    stock_fetcher.fetch_stock_prices()
    
    equity_tester = CrossAssetBacktester(min_signal_hours=1)
    equity_tester.run_full_backtest()

    logging.info("Starte Relative Value Pair Trading Backtest (RWE vs ENGIE)...")
    pair_trader = EnergyPairTrader(long_stock='RWE', short_stock='ENGIE')
    pair_trader.run_pair_backtest()

    # 4. Machine Learning Evaluation
    logging.info("Starte Machine Learning Feature Importance Evaluation...")
    ml_engine = MLSignalEngine(target_stock='RWE')
    ml_engine.train_and_evaluate()

    # 5. Execution & Notification System Trigger
    logging.info("Prüfe aktuelle Trading-Alerts & erstelle Paper Order...")
    last_row = df_signals.iloc[-1]
    
    if last_row['energy_stress_score'] > 0:
        broker = PaperBroker()
        broker.execute_order(stock="RWE.DE", action="BUY", current_price=34.50, leverage=1.0)
        
        notifier = TradeNotifier()
        notifier.send_trade_alert(
            stock="RWE.DE",
            action="BUY (LONG)",
            leverage=1.0,
            css_zscore=last_row['css_zscore'],
            res_load_zscore=last_row['res_load_zscore']
        )

    # 6. Dashboard Visualisierung
    logging.info("Erstelle Performance-Dashboard...")
    plot_backtest_results()

    logging.info("=== Entire Autonomous Pipeline Completed Successfully ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Energy Relative Value Trading Bot CLI")
    parser.add_argument("--mode", type=str, default="mock", choices=["mock", "live"], help="Modus: 'mock' oder 'live'")
    args = parser.parse_args()
    
    run_pipeline(mode=args.mode)
