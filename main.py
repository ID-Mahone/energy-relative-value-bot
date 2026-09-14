import argparse
import logging
import os
import pandas as pd
from datetime import datetime, timedelta, timezone
from entsoe import EntsoePandasClient

from src.data_fetchers.gas_fetcher import GasFetcher
from src.features.spark_spread import SparkSpreadEngine
from src.models.signal_engine import RelativeValueSignalEngine
from src.utils.notifier import TradeNotifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger: logging.Logger = logging.getLogger(__name__)


def fetch_entsoe_power_prices(days_back: int = 30) -> pd.DataFrame:
    """Fetches real DE-LU Day-Ahead electricity prices from ENTSO-E API with dynamic fallbacks."""
    api_key: str | None = os.getenv("ENTSOE_API_KEY")
    end_dt: datetime = datetime.now(timezone.utc)
    start_dt: datetime = end_dt - timedelta(days=days_back)
    
    if api_key:
        try:
            logger.info("🔌 Connecting to ENTSO-E API for DE-LU Day-Ahead Prices...")
            client = EntsoePandasClient(api_key=api_key)
            country_code: str = "DE_LU"
            
            ts: pd.Series = client.query_day_ahead_prices(
                country_code, 
                start=pd.Timestamp(start_dt), 
                end=pd.Timestamp(end_dt)
            )
            df_power = pd.DataFrame({"price": ts.values}, index=ts.index)
            df_power.index = pd.to_datetime(df_power.index).tz_convert("UTC")
            logger.info(f"✅ Retrieved {len(df_power)} live ENTSO-E electricity price points.")
            return df_power
        except Exception as e:
            logger.error(f"⚠️ ENTSO-E API fetch failed ({e}). Falling back to baseline data.")

    # Fallback structure if ENTSO-E key is not configured or fails
    logger.warning("ℹ️ Using baseline power price structure for execution window.")
    power_dates: pd.DatetimeIndex = pd.date_range(end=end_dt, periods=days_back * 24, freq="h", tz="UTC")
    return pd.DataFrame({"price": 85.0}, index=power_dates)


def run_live_pipeline() -> None:
    """Executes live end-to-end data ingestion, CSS calculation, and signal generation."""
    logger.info("⚡ Executing Production Pipeline (Python 3.12 Engine)...")
    
    # 1. Fetch Real Market Data
    df_power: pd.DataFrame = fetch_entsoe_power_prices(days_back=30)
    gas_fetcher = GasFetcher()
    df_gas: pd.DataFrame = gas_fetcher.fetch_ttf_prices(days_back=60)

    if df_gas.empty or df_power.empty:
        logger.warning("⚠️ Market data feeds incomplete. Aborting pipeline execution.")
        return

    # 2. Compute Clean Spark Spread & Z-Scores
    spark_engine = SparkSpreadEngine(efficiency=0.55)
    df_features: pd.DataFrame = spark_engine.calculate_css(df_power, df_gas, rolling_window=30)

    # Compute Power Z-Score over rolling 30-day window
    df_features["power_zscore"] = (
        (df_features["power_price"] - df_features["power_price"].rolling(720, min_periods=48).mean())
        / df_features["power_price"].rolling(720, min_periods=48).std()
    ).fillna(0.0)

    # 3. Generate Signals
    signal_engine = RelativeValueSignalEngine(power_z_threshold=1.5, css_z_threshold=0.5)
    df_signals: pd.DataFrame = signal_engine.generate_signals(df_features, stock_ticker="RWE.DE")

    latest_row: pd.Series = df_signals.iloc[-1]
    signal: str = str(latest_row["signal"])
    logger.info(f"📌 Final Execution Signal: {signal} | Power Z: {latest_row['power_zscore']:.2f}σ | CSS Z: {latest_row['css_zscore']:.2f}σ")

    # 4. Dispatch Alert if Trade Signal Triggers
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
