import logging
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from src.execution.hourly_job import run_hourly_pipeline
from src.monitoring.health import SystemHealthService
from src.risk.timing_guard import TimingGuard
from src.risk.kill_switch import EmergencyKillSwitch

# Logging Konfiguration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

health_service = SystemHealthService()

def execute_hourly_cycle() -> None:
    """Triggered at :05 past every hour to ensure API data is settled."""
    logger.info("⏰ Triggering scheduled hourly execution cycle...")

    # 1. Hard Kill-Switch Check
    if EmergencyKillSwitch.is_tripped():
        logger.error("🛑 KILL SWITCH TRIPPED. Aborting execution cycle.")
        return

    # 2. Market Hours Check (XETRA)
    if not TimingGuard.is_market_open():
        # TimingGuard loggt selbst den Grund (Wochenende, Nacht, Feiertag)
        return

    # 3. Pipeline Execution
    try:
        run_hourly_pipeline()
    except Exception as e:
        logger.error(f"❌ Unhandled exception during execution cycle: {e}", exc_info=True)

def execute_daily_healthcheck() -> None:
    """Runs once a day after market close to report system status."""
    try:
        health_service.run_and_notify()
    except Exception as e:
        logger.error(f"❌ Error during healthcheck: {e}")

def main():
    logger.info("🚀 Starting Autonomous Energy Trading Bot (Single Entry Point)")

    # Nutze BlockingScheduler in der Zeitzone Frankfurt/Berlin
    scheduler = BlockingScheduler(timezone="Europe/Berlin")

    # Core Trading Pipeline: Minute 5 (Löst Latenz/Look-Ahead Bugs)
    scheduler.add_job(
        execute_hourly_cycle,
        CronTrigger(minute=5)
    )

    # Healthcheck: Täglich um 18:00 CET/CEST (Nach XETRA Close)
    scheduler.add_job(
        execute_daily_healthcheck,
        CronTrigger(hour=18, minute=0)
    )

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("🛑 Shutting down scheduler gracefully...")

if __name__ == "__main__":
    main()
