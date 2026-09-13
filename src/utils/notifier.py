import os
import logging
import requests
from dotenv import load_dotenv

load_dotenv()

class TradeNotifier:
    """Sendet Echtzeit-Trading-Alerts via Telegram API."""

    def __init__(self):
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")

    def send_trade_alert(self, stock: str, action: str, leverage: float, css_zscore: float, res_load_zscore: float, allocated_capital: float = None):
        cap_str = f"\n💰 **Kelly Allocation:** {allocated_capital:.2f} EUR" if allocated_capital else ""
        
        message = (
            f"⚡ **ENERGY BOT TRADING ALERT** ⚡\n\n"
            f"📌 **Asset:** {stock}\n"
            f"🎯 **Action:** {action}\n"
            f"⚖️ **Target Leverage:** {leverage:.2f}x{cap_str}\n"
            f"📊 **CSS Z-Score:** {css_zscore:+.2f}σ\n"
            f"💨 **Res Load Z-Score:** {res_load_zscore:+.2f}σ\n\n"
            f"🚀 *Execution Window: Intraday (Open D -> Close D)*"
        )

        if self.bot_token and self.chat_id:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = {"chat_id": self.chat_id, "text": message, "parse_mode": "Markdown"}
            try:
                response = requests.post(url, json=payload, timeout=5)
                if response.status_code == 200:
                    logging.info("Telegram-Alert erfolgreich gesendet.")
                else:
                    logging.error(f"Telegram-Fehler: {response.status_code} - {response.text}")
            except Exception as e:
                logging.error(f"Telegram-Verbindungsfehler: {e}")
        else:
            logging.info("Kein Telegram Bot-Token/Chat-ID in .env gefunden. Signal-Preview:")
            print("\n--- TELEGRAM ALERT PREVIEW ---")
            print(message)
            print("------------------------------\n")

if __name__ == "__main__":
    notifier = TradeNotifier()
    notifier.send_trade_alert("RWE.DE", "BUY (LONG)", 1.0, 0.42, 0.38, 12712.87)
