import sqlite3
import os
import uuid
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class DatabaseHandler:
    def __init__(self, db_path: str = "/app/data/energy_bot.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    timestamp TEXT,
                    stock TEXT,
                    action TEXT,
                    allocated_capital REAL,
                    stress_score REAL
                )
            """)
            conn.commit()
            logger.info(f"💾 SQLite-Datenbank erfolgreich initialisiert unter: {self.db_path}")

    def save_order(self, stock: str, action: str, allocated_capital: float, stress_score: float) -> str:
        # Generiere eine eindeutige Order ID mit Mikrosekunden + Short UUID
        now_str = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")[:19]
        short_uid = uuid.uuid4().hex[:4]
        order_id = f"ORD_{now_str}_{short_uid}_{stock.replace('.', '_')}"
        
        timestamp = datetime.utcnow().isoformat()
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO orders (order_id, timestamp, stock, action, allocated_capital, stress_score)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (order_id, timestamp, stock, action, allocated_capital, stress_score))
                conn.commit()
                logger.info(f"💾 Order {order_id} erfolgreich in SQLite gespeichert.")
                return order_id
        except Exception as e:
            logger.error(f"Fehler bei SQLite Order Execution: {e}")
            return ""
