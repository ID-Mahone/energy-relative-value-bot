import logging
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np

from src.data_fetchers.aligned_dataset import AlignedDatasetBuilder
from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.features.half_life import calculate_half_life

logger = logging.getLogger(__name__)
BACKTEST_DB_PATH = Path("/app/data/energy_bot_backtest.db")


def run_quant_grid_search() -> None:
    """Executes a 3-Year macro relative value backtest (2023-2026 / 1,095 days)."""
    print("🚀 Starting FULL 3-YEAR Backtest (2023-2026 / 1,095 Days)...")

    # 1. Fetch 3-Year Aligned Dataset
    builder = AlignedDatasetBuilder(days_back=1095)
    df_aligned = builder.fetch_and_align_3y()

    if df_aligned.empty:
        print("❌ Dataset alignment failed. Aborting backtest.")
        return

    # 2. Extract Data for Feature Calculation
    df_power = df_aligned[["power_price"]].rename(columns={"power_price": "price"})
    df_gas = df_aligned[["gas_price"]]

    polars_engine = PolarsSparkSpreadEngine(efficiency=0.55)
    pl_features = polars_engine.compute_features(df_power, df_gas)
    df_features = pl_features.to_pandas().set_index("timestamp")

    # Standardize feature index for joining
    df_features.index = pd.to_datetime(df_features.index, utc=True).floor("D").astype("datetime64[ns, UTC]")
    df_features = df_features[~df_features.index.duplicated(keep="last")]
    
    df_aligned = df_aligned.join(df_features[["css_zscore"]], how="inner")

    # 3. Rolling Indicators (Lookback: 30 trading days)
    stock_mean = df_aligned["rwe_close"].rolling(30, min_periods=10).mean()
    stock_std = df_aligned["rwe_close"].rolling(30, min_periods=10).std()
    stock_zscore = (df_aligned["rwe_close"] - stock_mean) / stock_std

    df_aligned["stock_zscore"] = stock_zscore
    df_aligned["discrepancy"] = stock_zscore - df_aligned["css_zscore"]
    
    # Relative Strength vs DAX over 10 trading days
    df_aligned["relative_strength"] = (
        df_aligned["rwe_close"].pct_change(10) > df_aligned["dax_close"].pct_change(10)
    )

    df_aligned = df_aligned.dropna(subset=["discrepancy", "rwe_close", "relative_strength"])

    print(f"📊 Running Simulation over {len(df_aligned)} Validated Trading Days (2023-2026)...")

    # 4. Simulation Loop
    orders = []
    in_position = False
    entry_price = 0.0
    entry_time = None
    half_life_limit = 10.0  # 10 trading days target
    trade_id = 1

    for i in range(30, len(df_aligned)):
        row = df_aligned.iloc[i]
        ts = df_aligned.index[i]
        disc = row["discrepancy"]
        rel_str = row["relative_strength"]
        current_price = row["rwe_close"]

        if i % 10 == 0:
            half_life_limit = calculate_half_life(df_aligned["discrepancy"].iloc[max(0, i-60):i])

        # Entry Rule
        if not in_position and disc < -1.5 and rel_str:
            in_position = True
            entry_price = current_price
            entry_time = ts

        # Exit Rule
        elif in_position:
            days_held = (ts - entry_time).days
            price_change = (current_price - entry_price) / entry_price

            if disc >= 0.0 or days_held >= half_life_limit or price_change <= -0.045:
                in_position = False
                pnl = round((current_price - entry_price) * (2500.0 / entry_price), 2)

                orders.append({
                    "id": trade_id,
                    "timestamp": str(ts),
                    "stock": "RWE.DE",
                    "action": "ROUND_TRIP",
                    "allocated_capital": 2500.0,
                    "stress_score": round(abs(disc) / 3.0, 2),
                    "pnl": pnl
                })
                trade_id += 1

    df_orders = pd.DataFrame(orders)

    # 5. Database Sync
    BACKTEST_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(BACKTEST_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS backtest_orders")
    cursor.execute("""
        CREATE TABLE backtest_orders (
            id INTEGER PRIMARY KEY,
            timestamp TEXT,
            stock TEXT,
            action TEXT,
            allocated_capital REAL,
            stress_score REAL,
            pnl REAL
        )
    """)
    if not df_orders.empty:
        df_orders.to_sql("backtest_orders", conn, if_exists="append", index=False)
    conn.commit()
    conn.close()

    print(f"✅ 3-Year Backtest Complete: {len(df_orders)} Executed Round-Turn Trades.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_quant_grid_search()
