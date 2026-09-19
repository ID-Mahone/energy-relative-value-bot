import logging
import pandas as pd

from src.data_fetchers.aligned_dataset import AlignedDatasetBuilder
from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.features.half_life import calculate_half_life
from src.risk.kill_switch import KillSwitch
from src.risk.timing_guard import TimingGuard
from src.execution.position_manager import PositionManager
from src.notifications.alert_service import AlertService

logger = logging.getLogger(__name__)


class LiveExecutionEngine:
    """Core live execution engine for Relative Value Energy Strategy."""

    def __init__(self) -> None:
        self.kill_switch = KillSwitch()
        self.position_manager = PositionManager()
        self.dataset_builder = AlignedDatasetBuilder(days_back=30)
        self.alerter = AlertService()

    def run_cycle(self) -> None:
        """Runs a single live execution cycle."""
        logger.info("⚡ Executing Live Signal Evaluation Cycle...")

        if not self.kill_switch.is_safe():
            logger.error("🚨 KillSwitch ACTIVE. Halting execution cycle.")
            self.alerter.send_message("KillSwitch Active", "Execution halted due to active KillSwitch.", level="ERROR")
            return

        if not TimingGuard.is_market_open():
            return

        df_aligned = self.dataset_builder.fetch_and_align_1h()
        if df_aligned.empty or len(df_aligned) < 48:
            logger.warning("Insufficient aligned data points for live signal evaluation.")
            return

        # Compute Features
        df_power = df_aligned[["power_price"]].rename(columns={"power_price": "price"})
        df_gas = df_aligned[["gas_price"]]
        df_co2 = df_aligned[["co2_price"]]

        polars_engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.37)
        pl_features = polars_engine.compute_features(df_power, df_gas, df_co2)
        df_features = pl_features.to_pandas().set_index("timestamp")
        df_features.index = pd.to_datetime(df_features.index, utc=True).floor("h")

        df_aligned = df_aligned.join(df_features[["css_zscore", "css", "co2_price"]], how="inner", rsuffix="_pl")

        stock_mean = df_aligned["rwe_close"].rolling(168, min_periods=48).mean()
        stock_std = df_aligned["rwe_close"].rolling(168, min_periods=48).std()
        
        df_aligned["stock_zscore"] = (df_aligned["rwe_close"] - stock_mean) / stock_std
        df_aligned["discrepancy"] = df_aligned["stock_zscore"] - df_aligned["css_zscore"]
        df_aligned["relative_strength"] = (
            df_aligned["rwe_close"].pct_change(40) > df_aligned["dax_close"].pct_change(40)
        )

        latest = df_aligned.iloc[-1]
        current_time = df_aligned.index[-1]
        current_price = float(latest["rwe_close"])
        disc = float(latest["discrepancy"])
        css_z = float(latest["css_zscore"])
        rel_str = bool(latest["relative_strength"])

        logger.info(
            f"📊 Market Snapshot [{current_time.strftime('%Y-%m-%d %H:%M UTC')}] "
            f"RWE: {current_price:.2f} EUR | Discrepancy: {disc:+.2f}σ | DAX Outperform: {rel_str}"
        )

        active_pos = self.position_manager.get_active_position()

        if active_pos is None:
            if disc < -1.5 and rel_str:
                half_life = calculate_half_life(df_aligned["discrepancy"].tail(300))
                opened = self.position_manager.open_position(
                    symbol="RWE.DE",
                    entry_price=current_price,
                    allocated_capital=2500.0,
                    half_life_limit_hours=half_life,
                    stop_loss_pct=0.045
                )
                if opened:
                    self.alerter.notify_trade_event("BUY", "RWE.DE", current_price)
            else:
                self.alerter.notify_cycle_complete(
                    time_str=current_time.strftime('%Y-%m-%d %H:%M UTC'),
                    rwe_price=current_price,
                    css_z=css_z,
                    disc=disc,
                    signal="HOLD"
                )

        else:
            entry_price = float(active_pos["entry_price"])
            entry_time = pd.to_datetime(active_pos["entry_time"], utc=True)
            hours_held = (current_time - entry_time).total_seconds() / 3600.0
            price_change = (current_price - entry_price) / entry_price
            max_hours = float(active_pos["half_life_limit_hours"])

            exit_reason = None
            if disc >= 0.0:
                exit_reason = "MEAN_REVERSION_ACHIEVED"
            elif hours_held >= max_hours:
                exit_reason = "HALF_LIFE_EXCEEDED"
            elif price_change <= -0.045:
                exit_reason = "STOP_LOSS_TRIGGERED"

            if exit_reason:
                closed_pos = self.position_manager.close_position(exit_price=current_price, reason=exit_reason)
                pnl = closed_pos["pnl"] if closed_pos else 0.0
                self.alerter.notify_trade_event("SELL", "RWE.DE", current_price, reason=exit_reason, pnl=pnl)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = LiveExecutionEngine()
    engine.run_cycle()
