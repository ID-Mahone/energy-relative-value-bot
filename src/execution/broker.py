import logging
import pandas as pd
from datetime import datetime
from typing import Dict, Any
from src.utils.config import PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class PaperBroker:
    """Simuliert die Order-Ausfuehrung und das Risikomanagement (Stop-Loss / Take-Profit)."""

    def __init__(self, initial_capital: float = 100000.0, stop_loss_pct: float = 0.02, take_profit_pct: float = 0.04):
        self.capital = initial_capital
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.orders_file = PROCESSED_DATA_DIR / "paper_orders.csv"

    def execute_order(self, stock: str, action: str, current_price: float, leverage: float = 1.0) -> Dict[str, Any]:
        if action not in ["BUY", "SELL"]:
            raise ValueError("Ungueltige Action. Nur 'BUY' oder 'SELL' erlaubt.")

        # 10% Risikokapital pro Position, skaliert mit Leverage
        position_value = (self.capital * 0.10) * leverage
        shares = position_value / current_price

        if action == "BUY":
            stop_loss_price = current_price * (1 - self.stop_loss_pct)
            take_profit_price = current_price * (1 + self.take_profit_pct)
        else:
            stop_loss_price = current_price * (1 + self.stop_loss_pct)
            take_profit_price = current_price * (1 - self.take_profit_pct)

        order = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "stock": stock,
            "action": action,
            "shares": round(shares, 2),
            "entry_price": round(current_price, 2),
            "position_value": round(position_value, 2),
            "leverage": round(leverage, 2),
            "stop_loss_price": round(stop_loss_price, 2),
            "take_profit_price": round(take_profit_price, 2),
            "status": "EXECUTED_PAPER"
        }

        self._save_order(order)
        logging.info(
            f"Paper Order ausgefuehrt: {action} {round(shares,2)}x {stock} @ {current_price:.2f} EUR "
            f"(Value: {position_value:.2f} EUR | SL: {stop_loss_price:.2f} EUR | TP: {take_profit_price:.2f} EUR)"
        )
        return order

    def _save_order(self, order: Dict[str, Any]):
        df_new = pd.DataFrame([order])
        if self.orders_file.exists():
            df_existing = pd.read_csv(self.orders_file)
            df = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df = df_new
        df.to_csv(self.orders_file, index=False)

if __name__ == "__main__":
    broker = PaperBroker()
    broker.execute_order(stock="RWE.DE", action="BUY", current_price=34.50, leverage=1.02)
