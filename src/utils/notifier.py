import logging
import requests
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class TradeNotifier:
    """Sendet Trading-Signale und System-Alerts via Telegram oder Konsole."""

    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None):
        self.bot_token = bot_token
        self.chat_id = chat_id

    def send_trade_alert(self, stock: str, action: str, leverage: float, css_zscore: float, res_load_zscore: float):
        message = (
            f"⚡ **ENERGY BOT TRADING ALERT** ⚡\n\n"
            f"📌 **Asset:** {stock}\n"
            f"🎯 **Action:** {action}\n"
            f"⚖️ **Target Leverage:** {leverage:.2f}x\n"
            f"📊 **CSS Z-Score:** {css_zscore:+.2f}σ\n"
            f"💨 **Res Load Z-Score:** {res_load_zscore:+.2f}σ\n\n"
            f"🚀 *Execution Window: Intraday (Open D -> Close D)*"
        )
        
        print("\n--- NOTIFICATION PREVIEW ---")
        print(message)
        print("----------------------------\n")

        if self.bot_token and self.chat_id:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = {"chat_id": self.chat_id, "text": message, "parse_mode": "Markdown"}
            try:
                res = requests.post(url, json=payload, timeout=5)
                res.raise_for_status()
                logging.info("Telegram-Nachricht erfolgreich gesendet!")
            except Exception as e:
                logging.error(f"Fehler beim Senden der Telegram-Nachricht: {e}")
        else:
            logging.info("Kein Telegram Bot-Token konfiguriert. Alert wurde in der Konsole ausgegeben.")

if __name__ == "__main__":
    notifier = TradeNotifier()
    notifier.send_trade_alert(
        stock="RWE.DE", 
        action="BUY (LONG)", 
        leverage=1.02, 
        css_zscore=1.45, 
        res_load_zscore=0.88
    )
