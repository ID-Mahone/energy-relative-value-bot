import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

LOCK_FILE = Path("/app/data/KILL_SWITCH.LOCK")

class EmergencyKillSwitch:
    """Out-of-band safety daemon for hard-stopping execution & capital protection."""

    @staticmethod
    def is_tripped() -> bool:
        """Checks if the emergency kill switch lockfile exists."""
        return LOCK_FILE.exists()

    @classmethod
    def trip(cls, reason: str = "Manual Trigger / Hard Risk Limit Crossed") -> None:
        """Trips the kill switch, creating a persistent lock file."""
        LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        LOCK_FILE.write_text(f"TRIPPED: {reason}")
        logger.critical(f"🛑 EMERGENCY KILL SWITCH ACTIVATED! Reason: {reason}")

    @classmethod
    def reset(cls) -> None:
        """Resets the kill switch lock file (Manual recovery only)."""
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()
            logger.info("🟢 Kill Switch successfully reset.")

    @classmethod
    def validate_drawdown(cls, current_daily_drawdown_pct: float, max_allowed_pct: float = -3.0) -> bool:
        """Automated risk daemon check for daily portfolio drawdown."""
        if current_daily_drawdown_pct <= max_allowed_pct:
            cls.trip(f"Daily Drawdown Limit Exceeded ({current_daily_drawdown_pct:.2f}% <= {max_allowed_pct:.2f}%)")
            return False
        return True
