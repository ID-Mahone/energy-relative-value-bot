import os
import logging
import requests
from dotenv import load_dotenv

load_dotenv(override=True)
logger = logging.getLogger(__name__)

class TradeNotifier:
    def __init__(self):
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")

    def send_telegram_message(self, message: str):
        if not self.bot_token or not self.chat_id:
            logger.info("Kein Telegram Bot-Token/Chat-ID in .env gefunden. Signal-Preview:\n")
            print("--- TELEGRAM ALERT PREVIEW ---")
            print(message)
            print("------------------------------\n")
            return

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": message,
            "parse_mode": "Markdown"
        }
        try:
            res = requests.post(url, json=payload, timeout=5)
            if res.status_code == 200:
                logger.info("📱 Telegram Trade Alert erfolgreich gesendet!")
            else:
                logger.error(f"❌ Telegram API Fehler ({res.status_code}): {res.text}")
        except Exception as e:
            logger.error(f"❌ Fehler beim Senden der Telegram-Nachricht: {e}")

    def send_trade_alert(self, stock: str, action: str, leverage: float, css_zscore: float, res_load_zscore: float, allocated_capital: float, reason: str = ""):
        # Dynamisches Icon basierend auf Signal
        action_icon = "🟢" if "BUY" in action else ("🔴" if "SELL" in action else "⚪")
        
        msg = (
            f"⚡ *ENERGY BOT TRADING ALERT* ⚡\n\n"
            f"{action_icon} *Signal:* `{action}` für `{stock}`\n"
        )
        
        if reason:
            msg += f"💡 *Reason:* _{reason}_\n\n"
        else:
            msg += "\n"

        msg += (
            f"💰 *Kelly Allocation:* `{allocated_capital:.2f} EUR`\n"
            f"⚖️ *Target Leverage:* `{leverage:.2f}x`\n"
            f"📊 *CSS Z-Score:* `{css_zscore:.2f}σ`\n"
            f"💨 *Res Load Z-Score:* `{res_load_zscore:.2f}σ`\n\n"
            f"🚀 *Execution Window: Intraday (Open D -> Close D)*"
        )
        self.send_telegram_message(msg)
