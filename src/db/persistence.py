import duckdb
import logging
import os
import pandas as pd

logger = logging.getLogger(__name__)


class DuckDBLogger:
    """Handles time-series persistence of quantitative signals and execution state."""

    def __init__(self, db_path: str = "data/trading_bot.duckdb"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Creates the DuckDB file and required tables if they don't exist."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        try:
            with duckdb.connect(self.db_path) as con:
                con.execute("""
                    CREATE TABLE IF NOT EXISTS hourly_signals (
                        timestamp VARCHAR,
                        pair VARCHAR,
                        target_price DOUBLE,
                        hedge_price DOUBLE,
                        beta DOUBLE,
                        z_score DOUBLE,
                        signal VARCHAR,
                        veto_active BOOLEAN,
                        veto_reason VARCHAR
                    )
                """)
        except Exception as e:
            logger.error(f"Failed to initialize DuckDB: {e}")

    def log_signal(
        self, 
        timestamp: str, 
        pair: str, 
        target_price: float, 
        hedge_price: float, 
        beta: float, 
        z_score: float, 
        signal: str, 
        veto_active: bool, 
        veto_reason: str
    ):
        """Inserts a single hourly execution record."""
        try:
            with duckdb.connect(self.db_path) as con:
                con.execute("""
                    INSERT INTO hourly_signals 
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (timestamp, pair, target_price, hedge_price, beta, z_score, signal, veto_active, veto_reason))
        except Exception as e:
            logger.error(f"Failed to write signal to DuckDB: {e}")

    def get_recent_signals(self, pair: str = None, limit: int = 24) -> pd.DataFrame:
        """Retrieves recent signals for analysis."""
        try:
            with duckdb.connect(self.db_path) as con:
                query = "SELECT * FROM hourly_signals"
                if pair:
                    query += f" WHERE pair = '{pair}'"
                query += f" ORDER BY timestamp DESC LIMIT {limit}"
                return con.execute(query).df()
        except Exception as e:
            logger.error(f"Failed to query DuckDB: {e}")
            return pd.DataFrame()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    db = DuckDBLogger()
    print("DuckDB Initialization Successful.")
