import os
import logging
import requests
from dotenv import load_dotenv

load_dotenv(override=True)
logger: logging.Logger = logging.getLogger(__name__)


class TradeNotifier:
    """Dispatches trade alerts and system health notifications to Telegram."""

    def __init__(self) -> None:
        self.bot_token: str | None = os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN")
        self.chat_id: str | None = os.getenv("TELEGRAM_CHAT_ID")

    def send_telegram_message(self, message: str) -> bool:
        """Sends a raw Markdown-formatted text message to Telegram."""
        if not self.bot_token or not self.chat_id:
            logger.warning("⚠️ Telegram Bot-Token or Chat-ID missing in environment.")
            return False

        url: str = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload: dict[str, str] = {
            "chat_id": self.chat_id,
            "text": message,
            "parse_mode": "Markdown",
        }
        try:
            res: requests.Response = requests.post(url, json=payload, timeout=5)
            if res.status_code == 200:
                logger.info("📱 Telegram alert successfully dispatched.")
                return True
            logger.error(f"❌ Telegram API Error ({res.status_code}): {res.text}")
            return False
        except Exception as e:
            logger.error(f"❌ Failed to dispatch Telegram message: {e}")
            return False

    def send_trade_alert(
        self,
        stock: str,
        action: str,
        leverage: float,
        css_zscore: float,
        res_load_zscore: float,
        allocated_capital: float,
        reason: str = "",
    ) -> bool:
        """Formats and sends a structured trading alert."""
        action_icon: str = "🟢" if "BUY" in action else ("🔴" if "SELL" in action else "⚪")
        if not reason:
            reason = f"Extreme market regime detected for {stock}."

        msg: str = (
            f"⚡ *ENERGY BOT TRADING ALERT* ⚡\n\n"
            f"{action_icon} *Signal:* `{action}` for `{stock}`\n"
            f"💡 *Reason:* _{reason}_\n\n"
            f"💰 *Kelly Allocation:* `{allocated_capital:.2f} EUR`\n"
            f"⚖️ *Target Leverage:* `{leverage:.2f}x`\n"
            f"📊 *CSS Z-Score:* `{css_zscore:.2f}σ`\n"
            f"💨 *Res Load Z-Score:* `{res_load_zscore:.2f}σ`\n\n"
            f"🚀 *Execution Window: Intraday (Open D -> Close D)*"
        )
        return self.send_telegram_message(msg)
