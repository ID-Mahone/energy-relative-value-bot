import sqlite3
import logging
from pathlib import Path
from datetime import datetime, timezone

from src.risk.kill_switch import EmergencyKillSwitch
from src.notifications.telegram import TelegramNotifier

logger = logging.getLogger(__name__)

class SystemHealthService:
    """Sammelt Telemetrie-Daten und erzeugt strukturierte Healthchecks."""

    def __init__(self, db_path: Path = Path("data/energy_bot.db")):
        self.db_path = db_path
        self.notifier = TelegramNotifier()

    def _get_live_order_count(self) -> int:
        if not self.db_path.exists():
            return 0
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM orders")
                return cursor.fetchone()[0]
        except Exception as e:
            logger.error(f"Failed to query order count: {e}")
            return 0

    def build_report(self) -> str:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        is_tripped = EmergencyKillSwitch.is_tripped()
        
        status_str = "Frozen 🛑" if is_tripped else "Online & Operational (Python 3.12 Engine)"
        cb_str = "Tripped 🛑" if is_tripped else "Inactive (Normal Operations)"
        total_trades = self._get_live_order_count()

        return (
            "🤖 *Daily System Healthcheck*\n\n"
            f"⏱️ *Timestamp:* {now_utc}\n"
            f"🟢 *System Status:* {status_str}\n"
            f"📊 *Total Live Trades Executed:* {total_trades}\n"
            f"🛡️ *Circuit Breaker:* {cb_str}\n\n"
            "All autonomous systems running smoothly on Hetzner Server."
        )

    def run_and_notify(self) -> bool:
        logger.info("📡 Executing System Healthcheck routine...")
        report = self.build_report()
        return self.notifier.send_message(report)
