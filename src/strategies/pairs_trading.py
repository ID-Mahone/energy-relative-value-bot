import logging
import pandas as pd
import numpy as np
import yfinance as yf
from typing import Dict, Any

logger = logging.getLogger(__name__)


class EquityPairsStrategy:
    """Path A: Statistical Arbitrage Pairs Trading (ENEL.MI vs. ENGI.PA)."""

    def __init__(self, target_symbol: str = "ENEL.MI", hedge_symbol: str = "ENGI.PA", window_hours: int = 360) -> None:
        self.target_symbol = target_symbol
        self.hedge_symbol = hedge_symbol
        self.window_hours = window_hours

    def evaluate(self, days_back: int = 30) -> Dict[str, Any]:
        """Fetches pair data, fits rolling OLS, and evaluates residual Z-Score."""
        try:
            end_dt = pd.Timestamp.now(tz="UTC")
            start_dt = end_dt - pd.Timedelta(days=days_back)

            df_raw = yf.download([self.target_symbol, self.hedge_symbol], start=start_dt, end=end_dt, interval="1h", progress=False)

            if df_raw.empty:
                return {"status": "INSUFFICIENT_DATA", "signal": "NEUTRAL"}

            df_close = df_raw["Close"] if "Close" in df_raw.columns else df_raw

            if self.target_symbol not in df_close.columns or self.hedge_symbol not in df_close.columns:
                return {"status": "MISSING_TICKER_DATA", "signal": "NEUTRAL"}

            df = pd.DataFrame({
                "target": df_close[self.target_symbol],
                "hedge": df_close[self.hedge_symbol]
            }).dropna()

            df.index = pd.to_datetime(df.index, utc=True)
            df = df[df.index.dayofweek < 5]

            if len(df) < self.window_hours:
                return {"status": "WARMUP_PERIOD", "signal": "NEUTRAL"}

            df["log_target"] = np.log(df["target"])
            df["log_hedge"] = np.log(df["hedge"])

            x = df["log_hedge"].values[-self.window_hours:]
            y = df["log_target"].values[-self.window_hours:]
            beta, alpha = np.polyfit(x, y, 1)

            df["fair_log_target"] = alpha + beta * df["log_hedge"]
            df["residual"] = df["log_target"] - df["fair_log_target"]

            res_mean = df["residual"].rolling(168, min_periods=48).mean()
            res_std = df["residual"].rolling(168, min_periods=48).std() + 1e-8
            df["z_score"] = (df["residual"] - res_mean) / res_std

            latest = df.iloc[-1]
            z_val = float(latest["z_score"])
            current_target_price = float(latest["target"])
            current_hedge_price = float(latest["hedge"])

            signal = "NEUTRAL"
            if z_val < -2.0:
                signal = "LONG_TARGET_SHORT_HEDGE"
            elif z_val > 2.0:
                signal = "SHORT_TARGET_LONG_HEDGE"
            elif abs(z_val) < 0.2:
                signal = "CLOSE_ALL"

            return {
                "status": "OK",
                "strategy_id": "PATH_A_PAIRS",
                "pair": f"{self.target_symbol}/{self.hedge_symbol}",
                "target_price": current_target_price,
                "hedge_price": current_hedge_price,
                "beta": float(beta),
                "z_score": z_val,
                "signal": signal,
                "timestamp": df.index[-1].strftime('%Y-%m-%d %H:%M UTC')
            }

        except Exception as e:
            logger.error(f"Error in EquityPairsStrategy: {e}")
            return {"status": "ERROR", "signal": "NEUTRAL", "error": str(e)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    strat = EquityPairsStrategy()
    res = strat.evaluate()
    print("Pairs Trading Signal Result:", res)
