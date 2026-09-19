import time
import logging
import schedule
from src.execution.live_engine import LiveExecutionEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def job():
    logger.info("Executing scheduled hourly quant pair check...")
    try:
        engine = LiveExecutionEngine()
        engine.run_check()
    except Exception as e:
        logger.error(f"Error during hourly job execution: {e}")


def main():
    logger.info("🤖 Energy Trading Bot Scheduler Service started.")
    
    # Run once on daemon startup
    job()
    
    # Schedule hourly sweep
    schedule.every().hour.at(":00").do(job)

    while True:
        schedule.run_pending()
        time.sleep(10)


if __name__ == "__main__":
    main()
