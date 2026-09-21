import time
import logging
import schedule

from src.execution.hourly_job import run_hourly_pipeline
from src.monitoring.health import SystemHealthService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

health_service = SystemHealthService()

def job_hourly():
    logger.info("⏱️ Executing scheduled hourly 3-subsystem quant pipeline...")
    try:
        run_hourly_pipeline()
    except Exception as e:
        logger.error(f"❌ Error during hourly job execution: {e}")

def job_daily_healthcheck():
    health_service.run_and_notify()

def main():
    logger.info("🤖 Energy Trading Bot Scheduler Service started.")
    
    # Startup Executions
    job_hourly()
    
    # Declarative Schedule Definitions
    schedule.every().hour.at(":00").do(job_hourly)
    schedule.every().day.at("06:30").do(job_daily_healthcheck)

    while True:
        schedule.run_pending()
        time.sleep(10)

if __name__ == "__main__":
    main()
