import time
import logging
import schedule
from src.execution.hourly_job import run_hourly_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def job():
    logger.info("⏱️ Executing scheduled hourly 3-subsystem quant pipeline...")
    try:
        run_hourly_pipeline()
    except Exception as e:
        logger.error(f"❌ Error during hourly job execution: {e}")

def main():
    logger.info("🤖 Energy Trading Bot Scheduler Service started.")
    
    # Executed once on daemon startup
    job()
    
    # Schedule hourly sweep at top of the hour
    schedule.every().hour.at(":00").do(job)

    while True:
        schedule.run_pending()
        time.sleep(10)

if __name__ == "__main__":
    main()
