import os
import logging
import requests

logger = logging.getLogger(__name__)

class TelegramNotifier:
    """Low-level HTTP Wrapper für Telegram Bot API Notifications."""
    
    def __init__(self):
        self.token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.base_url = f"https://api.telegram.org/bot{self.token}/sendMessage" if self.token else None

    @property
    def is_configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def send_message(self, message: str, parse_mode: str = "Markdown") -> bool:
        if not self.is_configured:
            logger.warning("⚠️ Telegram credentials not configured. Notification skipped.")
            return False

        payload = {
            "chat_id": self.chat_id,
            "text": message,
            "parse_mode": parse_mode
        }

        try:
            response = requests.post(self.base_url, json=payload, timeout=10)
            response.raise_for_status()
            logger.info("✅ Telegram message dispatched successfully.")
            return True
        except Exception as e:
            logger.error(f"❌ Failed to dispatch Telegram message: {e}")
            return False
