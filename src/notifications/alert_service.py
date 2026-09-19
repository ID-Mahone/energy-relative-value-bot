import os
import logging
import requests
from typing import Optional

logger = logging.getLogger(__name__)


class AlertService:
    """Unified notification manager for Telegram and Discord alerts."""

    def __init__(self) -> None:
        self.telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.discord_webhook_url = os.getenv("DISCORD_WEBHOOK_URL")

    def send_message(self, title: str, body: str, level: str = "INFO") -> None:
        """Sends formatted message to configured channels (Telegram / Discord)."""
        emoji_map = {
            "INFO": "ℹ️",
            "SUCCESS": "🎯",
            "WARNING": "⚠️",
            "ERROR": "🚨",
            "TRADE_OPEN": "🚀",
            "TRADE_CLOSE": "💰"
        }
        prefix = emoji_map.get(level, "📌")
        formatted_text = f"{prefix} *{title}*\n\n{body}"

        if self.telegram_token and self.telegram_chat_id:
            try:
                url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
                payload = {
                    "chat_id": self.telegram_chat_id,
                    "text": formatted_text,
                    "parse_mode": "Markdown"
                }
                requests.post(url, json=payload, timeout=5)
            except Exception as e:
                logger.error(f"Failed to send Telegram alert: {e}")

        if self.discord_webhook_url:
            try:
                payload = {
                    "embeds": [{
                        "title": f"{prefix} {title}",
                        "description": body,
                        "color": 3066993 if level in ["INFO", "SUCCESS", "TRADE_OPEN", "TRADE_CLOSE"] else 15158332
                    }]
                }
                requests.post(self.discord_webhook_url, json=payload, timeout=5)
            except Exception as e:
                logger.error(f"Failed to send Discord alert: {e}")

        logger.info(f"NOTIFICATION [{level}]: {title} | {body.replace('\n', ' ')}")

    def notify_cycle_complete(self, time_str: str, rwe_price: float, css_z: float, disc: float, signal: str) -> None:
        """Compact summary sent after each hourly execution cycle."""
        body = (
            f"• *Timestamp*: {time_str}\n"
            f"• *RWE Stock*: {rwe_price:.2f} EUR\n"
            f"• *CSS Z-Score*: {css_z:+.2f}σ\n"
            f"• *Discrepancy*: {disc:+.2f}σ\n"
            f"• *Signal*: `{signal}`"
        )
        self.send_message("Hourly Pipeline Execution", body, level="INFO")

    def notify_trade_event(self, action: str, symbol: str, price: float, reason: str = "", pnl: Optional[float] = None) -> None:
        """Alert for trade entry or exit events."""
        if action == "BUY":
            body = f"Opened LONG position in *{symbol}* at `{price:.2f} EUR`."
            self.send_message("TRADE ENTERED", body, level="TRADE_OPEN")
        elif action == "SELL":
            pnl_str = f" | PnL: *{pnl:+.2f} EUR*" if pnl is not None else ""
            body = f"Closed position in *{symbol}* at `{price:.2f} EUR`.\n• Reason: `{reason}`{pnl_str}"
            self.send_message("TRADE CLOSED", body, level="TRADE_CLOSE")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    alerter = AlertService()
    alerter.send_message("Test Alert", "AlertService integration operational.", level="SUCCESS")
