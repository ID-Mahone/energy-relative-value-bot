import sqlite3
import os
import uuid
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class DatabaseHandler:
    def __init__(self, db_path: str = "/app/data/energy_bot.db", max_daily_loss_pct: float = 0.025):
        self.db_path = db_path
        self.max_daily_loss_pct = max_daily_loss_pct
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
                    stress_score REAL,
                    pnl REAL DEFAULT 0.0
                )
            """)
            conn.commit()
            logger.info(f"💾 SQLite-Datenbank erfolgreich initialisiert unter: {self.db_path}")

    def is_circuit_breaker_active(self, total_capital: float = 10000.0) -> bool:
        """
        Prüft, ob der kumulierte Tagesverlust die Max-Drawdown-Schwelle überschritten hat.
        """
        today_start = datetime.utcnow().strftime("%Y-%m-%d 00:00:00")
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT SUM(pnl) FROM orders WHERE timestamp >= ?
                """, (today_start,))
                row = cursor.fetchone()
                daily_pnl = row[0] if row and row[0] is not None else 0.0
                
                max_loss_allowed = -1.0 * (total_capital * self.max_daily_loss_pct)
                
                if daily_pnl <= max_loss_allowed:
                    logger.warning(f"🚨 CIRCUIT BREAKER GETRIGGERT! Tages-PnL ({daily_pnl:.2f} EUR) unter Limit ({max_loss_allowed:.2f} EUR).")
                    return True
                return False
        except Exception as e:
            logger.error(f"Fehler bei Circuit Breaker Prüfung: {e}")
            return False

    def save_order(self, stock: str, action: str, allocated_capital: float, stress_score: float) -> str:
        if self.is_circuit_breaker_active():
            logger.error("🛑 Order abgelehnt: Circuit Breaker ist aktiv!")
            return "BLOCKED_BY_CIRCUIT_BREAKER"

        now_str = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")[:19]
        short_uid = uuid.uuid4().hex[:4]
        order_id = f"ORD_{now_str}_{short_uid}_{stock.replace('.', '_')}"
        timestamp = datetime.utcnow().isoformat()
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO orders (order_id, timestamp, stock, action, allocated_capital, stress_score, pnl)
                    VALUES (?, ?, ?, ?, ?, ?, 0.0)
                """, (order_id, timestamp, stock, action, allocated_capital, stress_score))
                conn.commit()
                logger.info(f"💾 Order {order_id} erfolgreich in SQLite gespeichert.")
                return order_id
        except Exception as e:
            logger.error(f"Fehler bei SQLite Order Execution: {e}")
            return ""
