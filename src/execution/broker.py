import sqlite3
import logging
import pandas as pd
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "energy_bot.db"

class PaperBroker:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._ensure_db_exists()

    def _ensure_db_exists(self):
        """Stellt sicher, dass das DB-Schema vorhanden ist."""
        from src.execution.database import init_db
        init_db()

    def execute_order(self, stock: str, action: str, current_price: float, leverage: float = 1.0, position_value: float = 10000.0, strategy_signal: str = "CSS_LONG"):
        """Führt eine Paper-Order aus und speichert Order sowie Position in SQLite."""
        if position_value <= 0:
            logger.warning("Order ignoriert: Positionsgröße ist 0 EUR.")
            return

        quantity = round(position_value / current_price, 4)
        order_id = f"ORD_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{stock.replace('.', '_')}"

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            # 1. Order eintragen (8 Spalten, 8 Werte)
            cursor.execute("""
                INSERT INTO orders (order_id, timestamp, symbol, action, quantity, price, status, strategy_signal)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (order_id, datetime.utcnow(), stock, action, quantity, current_price, "FILLED", strategy_signal))

            # 2. Open Position verwalten
            cursor.execute("SELECT quantity, entry_price FROM positions WHERE symbol = ?", (stock,))
            existing = cursor.fetchone()

            if existing:
                old_qty, old_entry = existing
                new_qty = old_qty + quantity if action == "BUY" else old_qty - quantity
                
                if new_qty <= 0:
                    realized_pnl = (current_price - old_entry) * old_qty
                    return_pct = ((current_price / old_entry) - 1.0) * 100 if old_entry > 0 else 0.0
                    
                    cursor.execute("""
                        INSERT INTO trade_history (symbol, entry_timestamp, exit_timestamp, entry_price, exit_price, quantity, realized_pnl, return_pct)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (stock, datetime.utcnow(), datetime.utcnow(), old_entry, current_price, old_qty, realized_pnl, return_pct))
                    
                    cursor.execute("DELETE FROM positions WHERE symbol = ?", (stock,))
                    logger.info(f"🔴 Position für {stock} geschlossen. Realisierter PnL: {realized_pnl:.2f} EUR ({return_pct:.2f}%)")
                else:
                    avg_entry = ((old_qty * old_entry) + (quantity * current_price)) / new_qty
                    unrealized_pnl = (current_price - avg_entry) * new_qty
                    cursor.execute("""
                        UPDATE positions 
                        SET quantity = ?, entry_price = ?, current_price = ?, unrealized_pnl = ?, last_updated = ?
                        WHERE symbol = ?
                    """, (new_qty, avg_entry, current_price, unrealized_pnl, datetime.utcnow(), stock))
            else:
                if action == "BUY":
                    # Exact 6 parameters: symbol, quantity, entry_price, current_price, unrealized_pnl, last_updated
                    cursor.execute("""
                        INSERT INTO positions (symbol, quantity, entry_price, current_price, unrealized_pnl, last_updated)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (stock, quantity, current_price, 0.0, 0.0, datetime.utcnow()))
                    logger.info(f"🟢 Neue Position eröffnet: {quantity}x {stock} @ {current_price:.2f} EUR (Wert: {position_value:.2f} EUR)")

            conn.commit()
            logger.info(f"💾 Order {order_id} erfolgreich in SQLite gespeichert.")

        except Exception as e:
            conn.rollback()
            logger.error(f"Fehler bei SQLite Order Execution: {e}")
        finally:
            conn.close()

    def get_open_positions(self):
        """Holt alle aktuell offenen Positionen aus der SQLite DB."""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM positions", conn)
        conn.close()
        return df
