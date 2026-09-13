import pandas as pd
from pathlib import Path
from src.utils.config import PROCESSED_DATA_DIR

class PaperBroker:
    """Simuliert Orderausführungen mit Stopp-Loss und Take-Profit Limits."""

    def __init__(self, initial_capital: float = 100000.0, stop_loss_pct: float = 0.02, take_profit_pct: float = 0.04):
        self.capital = initial_capital
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.orders_file = PROCESSED_DATA_DIR / "paper_orders.csv"

    def execute_order(self, stock: str, action: str, current_price: float, leverage: float = 1.0, position_value: float = None) -> dict:
        if position_value is None or position_value <= 0:
            position_value = self.capital * 0.10

        shares = round(position_value / current_price, 2)
        actual_value = round(shares * current_price, 2)

        stop_loss_price = round(current_price * (1 - self.stop_loss_pct), 2)
        take_profit_price = round(current_price * (1 + self.take_profit_pct), 2)

        order = {
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "stock": stock,
            "action": action,
            "shares": shares,
            "entry_price": current_price,
            "position_value_eur": actual_value,
            "stop_loss_price": stop_loss_price,
            "take_profit_price": take_profit_price,
            "leverage": leverage
        }

        df_new = pd.DataFrame([order])
        if self.orders_file.exists():
            df_existing = pd.read_csv(self.orders_file)
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df_combined = df_new

        df_combined.to_csv(self.orders_file, index=False)
        print(f"Paper Order ausgefuehrt: {action} {shares}x {stock} @ {current_price:.2f} EUR (Value: {actual_value:.2f} EUR | SL: {stop_loss_price:.2f} EUR | TP: {take_profit_price:.2f} EUR)")
        return order
