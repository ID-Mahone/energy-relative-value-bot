import logging
from pathlib import Path

logger = logging.getLogger(__name__)
KILL_SWITCH_FILE = Path("/app/data/KILL_SWITCH")


class KillSwitch:
    """Emergency stop mechanism to halt automated trading execution."""

    def __init__(self, flag_file: Path = KILL_SWITCH_FILE) -> None:
        self.flag_file = flag_file

    def is_safe(self) -> bool:
        """Returns True if safe to trade, False if emergency kill switch is active."""
        if self.flag_file.exists():
            logger.error(f"🚨 KILL SWITCH ACTIVE! Found trigger file at {self.flag_file}")
            return False
        return True

    def activate(self) -> None:
        """Triggers emergency stop by creating the flag file."""
        self.flag_file.parent.mkdir(parents=True, exist_ok=True)
        self.flag_file.touch()
        logger.warning(f"🚨 Emergency KillSwitch ACTIVATED: Created {self.flag_file}")

    def deactivate(self) -> None:
        """Clears emergency stop status."""
        if self.flag_file.exists():
            self.flag_file.unlink()
            logger.info("✅ KillSwitch DEACTIVATED: Resuming normal operational status.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ks = KillSwitch()
    print("KillSwitch Safe Status:", ks.is_safe())
