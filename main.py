import argparse
import logging
import pandas as pd
from src.data_fetchers.mock_generator import generate_mock_energy_data
from src.data_fetchers.gas_carbon_client import MarketDataFetcher
from src.data_fetchers.stock_client import StockDataFetcher
from src.features.signals import SignalEngine
from src.models.backtest import EnergyBacktester
from src.models.equity_backtest import CrossAssetBacktester
from src.models.plot_results import plot_backtest_results
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def run_pipeline(mode: str = "mock"):
    logging.info(f"=== Starte Energy Bot Pipeline [Modus: {mode.upper()}] ===")
    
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

    # 1. Signal Generierung (Z-Score Threshold gesenkt von 1.0 auf 0.2 für mehr Signale)
    logging.info("Berechne Signals & Clean Spark Spread...")
    engine = SignalEngine(z_threshold=0.2)
    df_signals = engine.process_data(df_raw)
    df_signals.to_csv(PROCESSED_DATA_DIR / "market_signals.csv", index=False)

    # 2. Physischer Strom-Backtest
    logging.info("Starte physischen Strom-Backtest...")
    backtester = EnergyBacktester()
    df_results = backtester.run_backtest(df_signals)
    df_results.to_csv(PROCESSED_DATA_DIR / "backtest_results.csv", index=False)

    # 3. Cross-Asset Aktien-Backtest
    logging.info("Hole Aktiendaten & starte Cross-Asset Backtest...")
    stock_fetcher = StockDataFetcher()
    stock_fetcher.fetch_stock_prices()
    equity_tester = CrossAssetBacktester(min_signal_hours=1)
    equity_tester.run_full_backtest()

    # 4. Visualisierung
    logging.info("Erstelle Performance-Dashboard...")
    plot_backtest_results()

    logging.info("=== Pipeline erfolgreich abgeschlossen ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Energy Relative Value Trading Bot CLI")
    parser.add_argument("--mode", type=str, default="mock", choices=["mock", "live"], help="Modus: 'mock' oder 'live'")
    args = parser.parse_args()
    
    run_pipeline(mode=args.mode)
