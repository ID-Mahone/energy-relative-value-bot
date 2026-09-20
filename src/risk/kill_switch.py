import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

FLAG_FILE = Path("data/kill_switch.flag")


class EmergencyKillSwitch:
    """Provides a thread-safe, persistence-backed circuit breaker for trading operations."""

    @classmethod
    def is_tripped(cls) -> bool:
        """Checks if the emergency kill switch has been triggered."""
        return FLAG_FILE.exists()

    @classmethod
    def trip(cls, reason: str = "Manual Trigger") -> None:
        """Triggers the kill switch and persists the alert reason."""
        try:
            FLAG_FILE.parent.mkdir(parents=True, exist_ok=True)
            FLAG_FILE.write_text(f"TRIPPED: {reason}")
            logger.error(f"🚨 EMERGENCY KILL SWITCH TRIPPED: {reason}")
        except Exception as e:
            logger.error(f"Failed to trip kill switch: {e}")

    @classmethod
    def reset(cls) -> None:
        """Resets the kill switch, restoring normal trading operations."""
        try:
            if FLAG_FILE.exists():
                FLAG_FILE.unlink()
                logger.info("🟢 Emergency Kill Switch successfully reset.")
        except Exception as e:
            logger.error(f"Failed to reset kill switch: {e}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Kill Switch Status:", EmergencyKillSwitch.is_tripped())
