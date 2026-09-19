import logging
import pandas as pd
import numpy as np

from src.data_fetchers.aligned_dataset import AlignedDatasetBuilder
from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.features.half_life import calculate_half_life

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_backtest(days_back: int = 60, allocated_capital: float = 2500.0, stop_loss_pct: float = 0.045) -> None:
    logger.info(f"📊 Starting Filtered 5-Asset Clean Spark Spread Backtest ({days_back} days)...")

    builder = AlignedDatasetBuilder(days_back=days_back)
    df_aligned = builder.fetch_and_align_1h()

    if df_aligned.empty or len(df_aligned) < 200:
        logger.error("Insufficient historical data points for backtest.")
        return

    # Compute Polars Features
    df_power = df_aligned[["power_price"]].rename(columns={"power_price": "price"})
    df_gas = df_aligned[["gas_price"]]
    df_co2 = df_aligned[["co2_price"]]

    polars_engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.37)
    pl_features = polars_engine.compute_features(df_power, df_gas, df_co2)
    df_features = pl_features.to_pandas().set_index("timestamp")
    df_features.index = pd.to_datetime(df_features.index, utc=True).floor("h")

    df = df_aligned.join(df_features[["css_zscore", "css"]], how="inner")

    stock_mean = df["rwe_close"].rolling(168, min_periods=48).mean()
    stock_std = df["rwe_close"].rolling(168, min_periods=48).std() + 1e-8

    df["stock_zscore"] = (df["rwe_close"] - stock_mean) / stock_std
    df["discrepancy"] = df["stock_zscore"] - df["css_zscore"]
    df["relative_strength"] = df["rwe_close"].pct_change(40) > df["dax_close"].pct_change(40)

    # Ensure DatetimeIndex for dayofweek filtering (Mon-Fri only)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[df.index.dayofweek < 5].replace([np.inf, -np.inf], np.nan).dropna()

    trades = []
    active_position = None

    for i in range(100, len(df)):
        current_row = df.iloc[i]
        current_time = df.index[i]
        price = float(current_row["rwe_close"])
        disc = float(current_row["discrepancy"])
        rel_str = bool(current_row["relative_strength"])

        if active_position is None:
            if disc < -1.5 and rel_str:
                window_disc = df["discrepancy"].iloc[max(0, i - 300):i]
                half_life = calculate_half_life(window_disc)

                active_position = {
                    "entry_time": current_time,
                    "entry_price": price,
                    "half_life_hours": half_life,
                    "shares": allocated_capital / price
                }

        else:
            entry_price = active_position["entry_price"]
            hours_held = (current_time - active_position["entry_time"]).total_seconds() / 3600.0
            price_change = (price - entry_price) / entry_price
            max_hours = active_position["half_life_hours"]

            exit_reason = None
            if disc >= 0.0:
                exit_reason = "MEAN_REVERSION"
            elif hours_held >= max_hours:
                exit_reason = "HALF_LIFE_TIMEOUT"
            elif price_change <= -stop_loss_pct:
                exit_reason = "STOP_LOSS"

            if exit_reason:
                pnl = (price - entry_price) * active_position["shares"]
                trades.append({
                    "entry_time": active_position["entry_time"],
                    "exit_time": current_time,
                    "duration_hours": hours_held,
                    "entry_price": entry_price,
                    "exit_price": price,
                    "return_pct": price_change,
                    "pnl": pnl,
                    "reason": exit_reason
                })
                active_position = None

    if not trades:
        logger.warning("No trades executed during backtest period.")
        return

    df_trades = pd.DataFrame(trades)
    total_trades = len(df_trades)
    winning_trades = len(df_trades[df_trades["pnl"] > 0])
    win_rate = winning_trades / total_trades if total_trades > 0 else 0.0
    total_pnl = df_trades["pnl"].sum()
    avg_duration = df_trades["duration_hours"].mean()

    returns = df_trades["return_pct"]
    sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252 * 8) if returns.std() != 0 else 0.0

    print("\n==================================================")
    print(" 📈 FILTERED 5-ASSET BACKTEST RESULTS (WEEKDAYS) ")
    print("==================================================")
    print(f" Period Evaluated    : {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}")
    print(f" Total Executed Trades: {total_trades}")
    print(f" Win Rate             : {win_rate:.1%}")
    print(f" Total Net PnL        : {total_pnl:+.2f} EUR (Capital: {allocated_capital:.2f} EUR)")
    print(f" Average Hold Time    : {avg_duration:.1f} trading hours")
    print(f" Annualized Sharpe    : {sharpe_ratio:.2f}")
    print("--------------------------------------------------")
    print(" Exit Reasons Breakdown:")
    print(df_trades["reason"].value_counts().to_string())
    print("==================================================\n")


if __name__ == "__main__":
    run_backtest(days_back=60)
