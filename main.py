import argparse
import logging
import pandas as pd
from datetime import datetime, timezone

from src.data_fetchers.gas_fetcher import GasFetcher
from src.features.spark_spread import SparkSpreadEngine
from src.models.signal_engine import RelativeValueSignalEngine
from src.utils.notifier import TradeNotifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger: logging.Logger = logging.getLogger(__name__)


def run_live_pipeline() -> None:
    """Executes live data fetch, computes CSS regime, and dispatches alerts if signals trigger."""
    logger.info("⚡ Starting Live Execution Pipeline (Python 3.12 Engine)...")
    
    # 1. Fetch TTF Gas Data
    gas_fetcher = GasFetcher()
    df_gas: pd.DataFrame = gas_fetcher.fetch_ttf_prices(days_back=60)

    # 2. Setup Power Price Data Frame (ENTSO-E Integration Window)
    now_utc: datetime = datetime.now(timezone.utc)
    power_dates: pd.DatetimeIndex = pd.date_range(end=now_utc, periods=720, freq="h", tz="UTC")
    df_power: pd.DataFrame = pd.DataFrame({"price": 85.0}, index=power_dates) 

    if df_gas.empty:
        logger.warning("⚠️ Gas data feed unavailable. Aborting signal calculation for this run.")
        return

    # 3. Compute Clean Spark Spread & Z-Scores
    spark_engine = SparkSpreadEngine(efficiency=0.55)
    df_features: pd.DataFrame = spark_engine.calculate_css(df_power, df_gas, rolling_window=30)

    # Compute Power Z-Score
    df_features["power_zscore"] = (
        (df_features["power_price"] - df_features["power_price"].rolling(720, min_periods=48).mean())
        / df_features["power_price"].rolling(720, min_periods=48).std()
    ).fillna(0.0)

    # 4. Generate Signal
    signal_engine = RelativeValueSignalEngine(power_z_threshold=1.5, css_z_threshold=0.5)
    df_signals: pd.DataFrame = signal_engine.generate_signals(df_features, stock_ticker="RWE.DE")

    latest_row: pd.Series = df_signals.iloc[-1]
    signal: str = str(latest_row["signal"])
    logger.info(f"📌 Latest Execution Signal: {signal} (Reason: {latest_row['reason']})")

    # 5. Dispatch Alert if non-HOLD signal is active
    if signal in ["BUY", "SELL"]:
        notifier = TradeNotifier()
        notifier.send_trade_alert(
            stock="RWE.DE",
            action=signal,
            leverage=float(latest_row["leverage"]),
            css_zscore=float(latest_row["css_zscore"]),
            res_load_zscore=float(latest_row["power_zscore"]),
            allocated_capital=15000.0,
            reason=str(latest_row["reason"])
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Energy Relative Value Trading Bot")
    parser.add_argument("--mode", type=str, default="live", choices=["live", "backtest"])
    args = parser.parse_args()

    if args.mode == "live":
        run_live_pipeline()
