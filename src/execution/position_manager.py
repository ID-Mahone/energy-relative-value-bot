import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)
DEFAULT_DB_PATH = Path("/app/data/energy_bot.db")


class PositionManager:
    """Manages persistent live trading position state in SQLite.
    
    Guarantees state survival across container restarts, crash recoveries,
    and hourly scheduler cycles.
    """

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        """Initializes database schema for positions and trade history."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS active_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    entry_time TEXT NOT NULL,
                    allocated_capital REAL NOT NULL,
                    half_life_limit_hours REAL NOT NULL,
                    stop_loss_pct REAL NOT NULL,
                    status TEXT NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS trade_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    entry_time TEXT NOT NULL,
                    exit_time TEXT NOT NULL,
                    allocated_capital REAL NOT NULL,
                    pnl REAL NOT NULL,
                    exit_reason TEXT NOT NULL
                )
            """)
            conn.commit()

    def get_active_position(self) -> Optional[Dict[str, Any]]:
        """Retrieves the currently open position if it exists."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM active_positions WHERE status = 'OPEN' ORDER BY id DESC LIMIT 1")
            row = cursor.fetchone()
            return dict(row) if row else None

    def is_in_position(self) -> bool:
        """Returns True if an active open position currently exists."""
        return self.get_active_position() is not None

    def open_position(
        self, 
        symbol: str, 
        entry_price: float, 
        allocated_capital: float = 2500.0, 
        half_life_limit_hours: float = 48.0, 
        stop_loss_pct: float = 0.045
    ) -> bool:
        """Persists a new active position into the SQLite database."""
        if self.is_in_position():
            logger.warning("Attempted to open position while an active position is already OPEN.")
            return False

        entry_time_iso = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO active_positions 
                (symbol, entry_price, entry_time, allocated_capital, half_life_limit_hours, stop_loss_pct, status)
                VALUES (?, ?, ?, ?, ?, ?, 'OPEN')
            """, (symbol, entry_price, entry_time_iso, allocated_capital, half_life_limit_hours, stop_loss_pct))
            conn.commit()

        logger.info(f"🟢 OPENED position for {symbol} at {entry_price:.2f} EUR (Capital: {allocated_capital} EUR)")
        return True

    def close_position(self, exit_price: float, reason: str) -> Optional[Dict[str, Any]]:
        """Closes the active position, logs PnL to trade_history, and updates status."""
        pos = self.get_active_position()
        if not pos:
            logger.warning("Attempted to close position, but no active position was found.")
            return None

        entry_price = float(pos["entry_price"])
        allocated = float(pos["allocated_capital"])
        pnl = round((exit_price - entry_price) * (allocated / entry_price), 2)
        exit_time_iso = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE active_positions SET status = 'CLOSED' WHERE id = ?", (pos["id"],))
            cursor.execute("""
                INSERT INTO trade_history 
                (symbol, entry_price, exit_price, entry_time, exit_time, allocated_capital, pnl, exit_reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (pos["symbol"], entry_price, exit_price, pos["entry_time"], exit_time_iso, allocated, pnl, reason))
            conn.commit()

        logger.info(f"🔴 CLOSED position for {pos['symbol']} at {exit_price:.2f} EUR | PnL: {pnl:+.2f} EUR | Reason: {reason}")
        return {"pnl": pnl, "exit_reason": reason}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    pm = PositionManager()
    print("Active Position Status:", pm.get_active_position())
