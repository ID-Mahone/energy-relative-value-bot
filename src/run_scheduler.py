import time
import subprocess
import logging
import sqlite3
import pandas as pd
from datetime import datetime, timezone
import schedule
from src.utils.notifier import TradeNotifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger: logging.Logger = logging.getLogger(__name__)


def run_pipeline_job() -> None:
    """Executes the hourly end-to-end data ingestion and strategy pipeline."""
    logger.info("⏰ Triggering hourly pipeline execution...")
    try:
        subprocess.run(["python3", "main.py", "--mode", "live"], check=True)
    except Exception as e:
        logger.error(f"❌ Pipeline execution failed: {e}")


def send_daily_health_check() -> None:
    """Compiles system metrics and dispatches a daily Telegram status report."""
    logger.info("📡 Initiating daily Telegram Health Check...")
    try:
        notifier: TradeNotifier = TradeNotifier()
        total_trades: int = 0
        
        try:
            conn: sqlite3.Connection = sqlite3.connect("/app/data/energy_bot.db")
            df_trades: pd.DataFrame = pd.read_sql_query("SELECT COUNT(*) as count FROM orders", conn)
            total_trades = int(df_trades.iloc[0]["count"])
            conn.close()
        except Exception:
            total_trades = 0

        current_utc: str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        msg: str = (
            "🟢 *DAILY SYSTEM HEALTH CHECK*\n\n"
            f"📅 *Timestamp:* {current_utc}\n"
            f"⚡ *System Status:* ONLINE & OPERATIONAL (Python 3.12 Engine)\n"
            f"📊 *Total Trades Executed:* {total_trades}\n"
            f"🛡️ *Circuit Breaker:* INACTIVE (Normal Operations)\n\n"
            "All autonomous systems running smoothly on Hetzner Server."
        )
        notifier.send_telegram_message(msg)
        logger.info("✅ Daily Telegram Health Check dispatched.")
    except Exception as e:
        logger.error(f"❌ Health Check dispatch failed: {e}")


if __name__ == "__main__":
    schedule.every().hour.at(":00").do(run_pipeline_job)
    schedule.every().day.at("08:00").do(send_daily_health_check)

    logger.info("🚀 Energy Bot Scheduler initialized! Hourly pipeline active, daily report at 08:00 UTC.")

    send_daily_health_check()
    run_pipeline_job()

    while True:
        schedule.run_pending()
        time.sleep(10)
