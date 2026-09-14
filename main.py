import sys
import argparse
import logging
from src.data.fetcher import DataFetcher
from src.features.build_features import FeatureBuilder
from src.models.signal_generator import SignalGenerator
from src.models.risk_manager import QuantRiskManager
from src.utils.database import DatabaseHandler
from src.utils.notifier import TradeNotifier

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_pipeline(mode: str = "live"):
    logger.info(f"=== Starte Energy Bot End-to-End Pipeline [Modus: {mode.upper()}] ===")
    
    # 1. Data Retrieval
    fetcher = DataFetcher()
    df_raw = fetcher.fetch_all_live_data()
    
    # Data Freshness Check
    if not fetcher.check_data_quality(df_raw):
        logger.error("❌ Data Quality Check fehlgeschlagen! Abbruch.")
        return

    # 2. Feature Engineering & Stress Index
    builder = FeatureBuilder()
    df_features = builder.compute_stress_index(df_raw)
    
    # 3. Signal Generation
    sig_gen = SignalGenerator()
    signal = sig_gen.generate_live_signal(df_features)
    
    # 4. Quant Risk Management & Kelly Sizing
    risk_mgr = QuantRiskManager(total_capital=10000.0, max_trade_pct=0.15, kelly_fraction=0.25)
    
    # Historische Win-Rate & Win/Loss Estimation für Dunkelflauten-Regime
    sizing = risk_mgr.calculate_position_size(
        win_rate=0.58, 
        win_loss_ratio=1.4, 
        stress_score=signal.get("stress_score", 0.5)
    )
    
    logger.info(f"📊 Risk Management Output: Capital={sizing['allocated_capital']} EUR ({sizing['position_pct']}% of Portfolio)")

    # 5. Database Persistence & Telegram Alerting
    if signal.get("action") in ["BUY", "STRONG BUY"]:
        db = DatabaseHandler()
        order_id = db.save_order(
            stock=signal["target_stock"],
            action=signal["action"],
            allocated_capital=sizing["allocated_capital"],
            stress_score=signal["stress_score"]
        )
        
        notifier = TradeNotifier()
        notifier.send_trade_alert(
            stock=signal["target_stock"],
            action=signal["action"],
            leverage=signal.get("recommended_leverage", 1.0),
            css_zscore=signal.get("css_zscore", 0.0),
            res_load_zscore=signal.get("res_load_zscore", 0.0),
            allocated_capital=sizing["allocated_capital"]
        )
    else:
        logger.info("ℹ️ Keines der Kriterien für ein Trading-Signal erfüllt. Warten auf nächstes Update.")

    logger.info("=== Autonomous Pipeline Execution Completed ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="live", choices=["live", "backtest"])
    args = parser.parse_args()
    
    run_pipeline(mode=args.mode)
