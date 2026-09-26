"""Daily health report built from the live DuckDB state."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from src.config import DUCKDB_PATH
from src.monitoring.code_version import code_version_status
from src.notifications.telegram import TelegramNotifier
from src.risk.kill_switch import EmergencyKillSwitch

logger = logging.getLogger(__name__)


class SystemHealthService:
    """Collects telemetry and produces a structured health check."""

    def __init__(self, db_path: Path = DUCKDB_PATH) -> None:
        self.db_path = db_path
        self.notifier = TelegramNotifier()

    def _position_counts(self) -> tuple[int, int]:
        """Return ``(open, closed)`` position counts; ``(-1, -1)`` if unreadable."""
        if not self.db_path.exists():
            return 0, 0
        try:
            with duckdb.connect(str(self.db_path), read_only=True) as conn:
                rows = conn.execute(
                    "SELECT status, COUNT(*) FROM open_positions GROUP BY status"
                ).fetchall()
        except duckdb.Error as exc:
            logger.error("Failed to query position counts: %s", exc)
            return -1, -1
        counts = {str(status): int(count) for status, count in rows}
        return counts.get("OPEN", 0), counts.get("CLOSED", 0)

    def build_report(self) -> str:
        """Markdown report for Telegram."""
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        is_tripped = EmergencyKillSwitch.is_tripped()
        open_count, closed_count = self._position_counts()
        state = "unreadable ⚠️" if open_count < 0 else f"{open_count} open / {closed_count} closed"
        code = code_version_status()
        return (
            "🤖 *Daily System Healthcheck*\n\n"
            f"⏱️ *Timestamp:* {now_utc}\n"
            f"🟢 *System Status:* {'Frozen 🛑' if is_tripped else 'Online & Operational'}\n"
            f"📊 *Positions (DuckDB):* {state}\n"
            f"🛡️ *Circuit Breaker:* {'Tripped 🛑' if is_tripped else 'Inactive (Normal Operations)'}\n"
            f"🧾 *Code:* {code.describe()}{' ⚠️' if code.drifted else ''}"
        )

    def run_and_notify(self) -> bool:
        """Build and dispatch the report; returns True if Telegram accepted it."""
        logger.info("📡 Executing system healthcheck routine...")
        return self.notifier.send_message(self.build_report())
