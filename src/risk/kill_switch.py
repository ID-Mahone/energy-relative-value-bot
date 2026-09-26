"""File-backed emergency kill switch (survives container restarts)."""

from __future__ import annotations

import logging
from pathlib import Path

from src.config import DATA_DIR

logger = logging.getLogger(__name__)

FLAG_FILE: Path = DATA_DIR / "kill_switch.flag"


class EmergencyKillSwitch:
    """Persistence-backed circuit breaker for trading operations."""

    @classmethod
    def is_tripped(cls) -> bool:
        """True if the kill switch flag file exists."""
        return FLAG_FILE.exists()

    @classmethod
    def trip(cls, reason: str = "Manual Trigger") -> None:
        """Trip the kill switch and persist the reason.

        Raises:
            OSError: if the flag cannot be written - the caller must know that
                trading was NOT frozen.
        """
        FLAG_FILE.parent.mkdir(parents=True, exist_ok=True)
        FLAG_FILE.write_text(f"TRIPPED: {reason}", encoding="utf-8")
        logger.error("🚨 EMERGENCY KILL SWITCH TRIPPED: %s", reason)

    @classmethod
    def reset(cls) -> None:
        """Reset the kill switch, restoring normal trading operations."""
        try:
            FLAG_FILE.unlink()
        except FileNotFoundError:
            return
        except OSError as exc:
            logger.error("Failed to reset kill switch: %s", exc)
            raise
        logger.info("🟢 Emergency kill switch successfully reset.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Kill Switch Status:", EmergencyKillSwitch.is_tripped())
