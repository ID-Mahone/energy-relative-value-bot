"""Low-level Telegram Bot API wrapper (credentials via env vars)."""

from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """Minimal HTTP wrapper for Telegram notifications."""

    def __init__(self) -> None:
        self.token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.base_url = f"https://api.telegram.org/bot{self.token}/sendMessage" if self.token else None

    @property
    def is_configured(self) -> bool:
        """True if token and chat id are present."""
        return bool(self.token and self.chat_id)

    def send_message(self, message: str, parse_mode: str = "Markdown") -> bool:
        """Send ``message``; returns False (and logs) on any delivery failure."""
        if not self.is_configured or self.base_url is None:
            logger.warning("⚠️ Telegram credentials not configured. Notification skipped.")
            return False
        try:
            response = requests.post(
                self.base_url, json={"chat_id": self.chat_id, "text": message, "parse_mode": parse_mode}, timeout=10,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.error("❌ Failed to dispatch Telegram message: %s", exc)
            return False
        logger.info("✅ Telegram message dispatched successfully.")
        return True
