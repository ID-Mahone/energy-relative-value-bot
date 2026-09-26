"""Single production entry point: APScheduler daemon for the live engine.

* hh:05 (Europe/Berlin) - hourly execution cycle, only during XETRA hours and
  only if the kill switch is armed.
* 18:00 - daily health report via Telegram.
"""

from __future__ import annotations

import logging

import duckdb
import requests
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from src.data_fetchers.market_data import MarketDataError
from src.execution.hourly_job import StateReconciliationError, run_hourly_pipeline
from src.monitoring.code_version import code_version_status
from src.monitoring.health import SystemHealthService
from src.risk.kill_switch import EmergencyKillSwitch
from src.risk.timing_guard import TimingGuard

logger = logging.getLogger(__name__)

# Failure classes a cycle may raise without the daemon having to die. Anything
# else propagates to APScheduler, which logs it and keeps the scheduler alive.
RECOVERABLE_CYCLE_ERRORS: tuple[type[BaseException], ...] = (
    MarketDataError, StateReconciliationError, duckdb.Error, requests.RequestException,
    OSError, ValueError, KeyError, RuntimeError,
)

health_service = SystemHealthService()


def execute_hourly_cycle() -> None:
    """Triggered at :05 past every hour so that the previous bar has settled."""
    logger.info("⏰ Triggering scheduled hourly execution cycle...")
    code = code_version_status()
    if code.drifted:  # informational only: the cycle still runs the (consistent) start-up code
        logger.warning("🔄 %s (docker compose restart bot-scheduler).", code.describe())
    if EmergencyKillSwitch.is_tripped():
        logger.error("🛑 KILL SWITCH TRIPPED. Aborting execution cycle.")
        return
    if not TimingGuard.is_market_open():
        return
    try:
        run_hourly_pipeline()
    except RECOVERABLE_CYCLE_ERRORS as exc:
        logger.error("❌ Execution cycle failed: %s", exc, exc_info=True)


def execute_daily_healthcheck() -> None:
    """Runs once a day after market close to report system status."""
    try:
        health_service.run_and_notify()
    except (duckdb.Error, requests.RequestException, OSError) as exc:
        logger.error("❌ Error during healthcheck: %s", exc, exc_info=True)


def main() -> None:
    """Start the blocking scheduler (Europe/Berlin)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger.info("🚀 Starting Autonomous Energy Trading Bot (Single Entry Point) | %s", code_version_status().describe())
    scheduler = BlockingScheduler(timezone="Europe/Berlin")
    scheduler.add_job(execute_hourly_cycle, CronTrigger(minute=5))
    scheduler.add_job(execute_daily_healthcheck, CronTrigger(hour=18, minute=0))
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("🛑 Shutting down scheduler gracefully...")


if __name__ == "__main__":
    main()
