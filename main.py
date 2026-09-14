import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import argparse
import logging
import pandas as pd
from datetime import datetime, timezone, timedelta
from src.data_fetchers.entsoe_client import ENTSOEDataFetcher
from src.data_fetchers.gas_carbon_client import MarketDataFetcher
from src.data_fetchers.stock_client import StockDataFetcher
from src.features.stress_index import CompositeEnergyStressIndex
from src.models.signal_generator import SignalGenerator
from src.models.risk_manager import QuantRiskManager
from src.utils.database import DatabaseHandler
from src.utils.notifier import TradeNotifier

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_pipeline(mode: str = "live"):
    logger.info(f"=== Starte Energy Bot End-to-End Pipeline [Modus: {mode.upper()}] ===")
    
    # 1. Data Retrieval via Incremental ENTSO-E Fetcher
    entsoe = ENTSOEDataFetcher()
    now_utc = pd.Timestamp.now(tz=timezone.utc)
    start_utc = now_utc - pd.Timedelta(days=90)
    
    df_entsoe = entsoe.fetch_market_data_incremental(start=start_utc, end=now_utc)
    
    if df_entsoe.empty:
        logger.error("❌ Abgerufene ENTSO-E Daten sind leer! Abbruch.")
        return

    # 2. Feature Engineering & Stress Index
    stress_calc = CompositeEnergyStressIndex()
    df_features = stress_calc.compute_stress_index(df_entsoe) if hasattr(stress_calc, 'compute_stress_index') else df_entsoe
    
    # 3. Signal Generation
    sig_gen = SignalGenerator()
    signal = sig_gen.generate_live_signal(df_features)
    
    # 4. Quant Risk Management & Kelly Sizing
    TOTAL_CAPITAL = 10000.0
    risk_mgr = QuantRiskManager(total_capital=TOTAL_CAPITAL, max_trade_pct=0.15, kelly_fraction=0.25)
    sizing = risk_mgr.calculate_position_size(
        win_rate=0.58, 
        win_loss_ratio=1.4, 
        stress_score=signal.get("stress_score", 0.5)
    )
    
    logger.info(f"📊 Risk Management Output: Capital={sizing['allocated_capital']} EUR ({sizing['position_pct']}% of Portfolio)")

    # 5. Database Circuit Breaker & Order Execution
    db = DatabaseHandler(max_daily_loss_pct=0.025)
    notifier = TradeNotifier()

    # Vorab-Prüfung: Circuit Breaker Status
    if db.is_circuit_breaker_active(total_capital=TOTAL_CAPITAL):
        logger.error("🛑 TRADE CANCELED: Max Daily Drawdown erreicht. Circuit Breaker ist AKTIV.")
        notifier.send_telegram_message(
            "🚨 *CIRCUIT BREAKER GETRIGGERT!*\n\n"
            "⚠️ Der maximale Tagesverlust-Schwellenwert (2.5%) wurde erreicht.\n"
            "🛑 *Alle automatischen Trade-Ausführungen für heute pausiert.*"
        )
        return

    # Signal-Verarbeitung
    if signal.get("action") in ["BUY", "STRONG BUY"]:
        order_id = db.save_order(
            stock=signal["target_stock"],
            action=signal["action"],
            allocated_capital=sizing["allocated_capital"],
            stress_score=signal["stress_score"]
        )
        
        if order_id and order_id != "BLOCKED_BY_CIRCUIT_BREAKER":
            notifier.send_trade_alert(
                stock=signal["target_stock"],
                action=signal["action"],
                leverage=signal.get("recommended_leverage", 1.0),
                css_zscore=signal.get("css_zscore", 0.0),
                res_load_zscore=signal.get("res_load_zscore", 0.0),
                allocated_capital=sizing["allocated_capital"],
                reason=signal.get("reason", "")
            )
        else:
            logger.warning("⚠️ Order wurde durch die Datenbank-Schicht blockiert.")
    else:
        logger.info("ℹ️ Keines der Kriterien für ein Trading-Signal erfüllt. Warten auf nächstes Update.")

    logger.info("=== Autonomous Pipeline Execution Completed ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="live", choices=["live", "backtest"])
    args = parser.parse_args()
    
    run_pipeline(mode=args.mode)
