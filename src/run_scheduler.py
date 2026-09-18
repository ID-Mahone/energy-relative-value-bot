import logging
import time
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from src.execution.live_engine import LiveExecutionEngine
from src.risk.timing_guard import TimingGuard

# Setup unified logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("/app/data/scheduler_execution.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def execute_cycle() -> None:
    """Entry point for the hourly cron trigger."""
    logger.info("⏰ Triggering scheduled hourly execution cycle...")
    
    # Fast-fail if outside of market hours
    if not TimingGuard.is_market_open():
        return

    try:
        engine = LiveExecutionEngine()
        engine.run_cycle()
    except Exception as e:
        logger.error(f"❌ Unhandled exception during execution cycle: {e}", exc_info=True)


if __name__ == "__main__":
    logger.info("🚀 Starting Energy Trading Bot Scheduler Service (V2 Core)")
    
    scheduler = BackgroundScheduler()
    
    # Run at minute 1 of every hour (e.g., 09:01, 10:01) to ensure API data from previous hour is available
    trigger = CronTrigger(minute=1, timezone="Europe/Berlin")
    scheduler.add_job(execute_cycle, trigger)
    
    scheduler.start()
    
    try:
        # Keep main thread alive
        while True:
            time.sleep(3600)
    except (KeyboardInterrupt, SystemExit):
        logger.info("🛑 Shutting down scheduler gracefully...")
        scheduler.shutdown()
