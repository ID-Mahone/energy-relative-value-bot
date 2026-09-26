"""Unified Telegram / Discord notification manager (credentials via env vars)."""

from __future__ import annotations

import logging
import os

import requests

logger = logging.getLogger(__name__)

EMOJI_MAP: dict[str, str] = {
    "INFO": "ℹ️", "SUCCESS": "🎯", "WARNING": "⚠️", "ERROR": "🚨", "TRADE_OPEN": "🚀", "TRADE_CLOSE": "💰",
}
POSITIVE_LEVELS: frozenset[str] = frozenset({"INFO", "SUCCESS", "TRADE_OPEN", "TRADE_CLOSE"})
HTTP_TIMEOUT_S: float = 5.0


class AlertService:
    """Sends formatted alerts to Telegram and/or Discord if configured."""

    def __init__(self) -> None:
        self.telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.discord_webhook_url = os.getenv("DISCORD_WEBHOOK_URL")

    def send_message(self, title: str, body: str, level: str = "INFO") -> None:
        """Dispatch a message; delivery failures are logged, never raised."""
        prefix = EMOJI_MAP.get(level, "📌")
        if self.telegram_token and self.telegram_chat_id:
            try:
                response = requests.post(
                    f"https://api.telegram.org/bot{self.telegram_token}/sendMessage",
                    json={"chat_id": self.telegram_chat_id, "text": f"{prefix} *{title}*\n\n{body}",
                          "parse_mode": "Markdown"},
                    timeout=HTTP_TIMEOUT_S,
                )
                response.raise_for_status()
            except requests.RequestException as exc:
                logger.error("Failed to send Telegram alert: %s", exc)

        if self.discord_webhook_url:
            try:
                response = requests.post(
                    self.discord_webhook_url,
                    json={"embeds": [{
                        "title": f"{prefix} {title}", "description": body,
                        "color": 3066993 if level in POSITIVE_LEVELS else 15158332,
                    }]},
                    timeout=HTTP_TIMEOUT_S,
                )
                response.raise_for_status()
            except requests.RequestException as exc:
                logger.error("Failed to send Discord alert: %s", exc)

        flat_body = body.replace("\n", " ")
        logger.info("NOTIFICATION [%s]: %s | %s", level, title, flat_body)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    AlertService().send_message("Test Alert", "AlertService integration operational.", level="SUCCESS")
