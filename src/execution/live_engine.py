import logging
import os
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from typing import Dict, Any, List
from src.strategies.veto_oracle import EntsoeRiskOracle
from src.db.persistence import DuckDBLogger

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class LiveExecutionEngine:
    """Evaluates top hourly pairs, checks fundamental Veto Oracle, and persists data."""

    def __init__(
        self,
        pairs: List[tuple] = [
            ("EDP.LS", "ENGI.PA"),
            ("EDP.LS", "ORSTED.CO"),
            ("RWE.DE", "VER.VI")
        ],
        capital: float = 2500.0,
        entry_threshold: float = 2.2,
        stop_loss_z: float = 3.5
    ):
        self.pairs = pairs
        self.capital = capital
        self.entry_threshold = entry_threshold
        self.stop_loss_z = stop_loss_z
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        
        self.oracle = EntsoeRiskOracle()
        self.db = DuckDBLogger()

    def send_telegram_alert(self, message: str) -> None:
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram credentials not configured. Skipping alert dispatch.")
            print("\n[SIMULATED TELEGRAM ALERT]\n" + message + "\n")
            return

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {"chat_id": self.chat_id, "text": message, "parse_mode": "Markdown"}
        
        try:
            res = requests.post(url, json=payload, timeout=10)
            if res.status_code == 200:
                logger.info("Telegram alert successfully sent.")
            else:
                logger.error(f"Failed to send Telegram alert: {res.text}")
        except Exception as e:
            logger.error(f"Telegram API Exception: {e}")

    def evaluate_pair(self, target_symbol: str, hedge_symbol: str) -> Dict[str, Any]:
        end_dt = pd.Timestamp.now(tz="UTC")
        start_dt = end_dt - pd.Timedelta(days=30)

        df_raw = yf.download([target_symbol, hedge_symbol], start=start_dt, end=end_dt, interval="1h", progress=False)
        df_close = df_raw["Close"] if "Close" in df_raw.columns else df_raw

        if target_symbol not in df_close.columns or hedge_symbol not in df_close.columns:
            return {"status": "ERROR", "reason": f"Missing ticker data for {target_symbol} or {hedge_symbol}"}

        df = pd.DataFrame({
            "target": df_close[target_symbol],
            "hedge": df_close[hedge_symbol]
        }).dropna()

        if len(df) < 100:
            return {"status": "WARMUP", "reason": f"Insufficient hourly observations ({len(df)} bars)"}

        df["log_target"] = np.log(df["target"])
        df["log_hedge"] = np.log(df["hedge"])

        window = 360 if len(df) >= 360 else len(df) - 10
        x = df["log_hedge"].values[-window:]
        y = df["log_target"].values[-window:]
        beta, alpha = np.polyfit(x, y, 1)

        df["fair_log_target"] = alpha + beta * df["log_hedge"]
        df["residual"] = df["log_target"] - df["fair_log_target"]

        res_mean = df["residual"].rolling(168, min_periods=24).mean()
        res_std = df["residual"].rolling(168, min_periods=24).std() + 1e-8
        df["z_score"] = (df["residual"] - res_mean) / res_std

        latest = df.iloc[-1]
        z_val = float(latest["z_score"])
        target_p = float(latest["target"])
        hedge_p = float(latest["hedge"])

        signal = "NEUTRAL"
        if z_val <= -self.entry_threshold and z_val > -self.stop_loss_z:
            signal = "BUY_TARGET_SELL_HEDGE"
        elif z_val >= self.entry_threshold and z_val < self.stop_loss_z:
            signal = "SELL_TARGET_BUY_HEDGE"
        elif abs(z_val) >= self.stop_loss_z:
            signal = "STOP_LOSS_EXIT"

        return {
            "status": "OK",
            "pair": f"{target_symbol}/{hedge_symbol}",
            "target_symbol": target_symbol,
            "hedge_symbol": hedge_symbol,
            "target_price": target_p,
            "hedge_price": hedge_p,
            "beta": float(beta),
            "z_score": z_val,
            "signal": signal,
            "timestamp": df.index[-1].strftime('%Y-%m-%d %H:%M UTC')
        }

    def run_check(self) -> None:
        logger.info(f"Starting hourly live execution check with DuckDB for {len(self.pairs)} pairs...")

        for target, hedge in self.pairs:
            res = self.evaluate_pair(target, hedge)
            pair_label = f"{target}/{hedge}"

            if res.get("status") != "OK":
                logger.warning(f"Pair: {pair_label:18s} | Skipped ({res.get('reason')})")
                continue

            z = res["z_score"]
            signal = res["signal"]
            pair = res["pair"]

            # 1. ENTSO-E Veto Check (always check if signal is actionable, else default to False)
            veto_active = False
            veto_reason = "FUNDAMENTALS_CLEAR"

            if signal in ["BUY_TARGET_SELL_HEDGE", "SELL_TARGET_BUY_HEDGE"]:
                veto_eval = self.oracle.evaluate_veto(target, hedge, signal)
                veto_active = veto_eval.get("veto", False)
                veto_reason = veto_eval.get("reason", "UNKNOWN_ERROR")

            # 2. Persist to DuckDB (Log ALL hourly evaluations, even NEUTRAL ones)
            self.db.log_signal(
                timestamp=res["timestamp"],
                pair=pair,
                target_price=res["target_price"],
                hedge_price=res["hedge_price"],
                beta=res["beta"],
                z_score=z,
                signal=signal,
                veto_active=veto_active,
                veto_reason=veto_reason
            )

            logger.info(f"Pair: {pair:18s} | Z-Score: {z:+6.2f} | Signal: {signal} | Saved to DuckDB.")

            # 3. Execution Alerting
            if signal in ["BUY_TARGET_SELL_HEDGE", "SELL_TARGET_BUY_HEDGE"]:
                if veto_active:
                    logger.warning(f"⛔ TRADE VETOED by ENTSO-E Oracle for {pair}: {veto_reason}")
                    continue

                leg_capital = self.capital / 2.0
                target_qty = int(leg_capital / res["target_price"])
                hedge_qty = int(leg_capital / res["hedge_price"])

                msg = (
                    f"🚨 *QUANT TRADE ALERT: {pair}*\n"
                    f"─────────────────────────────\n"
                    f"📊 *Signal:* `{signal}`\n"
                    f"📈 *Z-Score:* `{z:+.2f}σ` (Threshold: ±{self.entry_threshold:.1f}σ)\n"
                    f"⚖️ *Hedge Ratio (Beta):* `{res['beta']:.3f}`\n"
                    f"🛡️ *Fundamental Veto:* `PASSED ({veto_reason})`\n\n"
                    f"💼 *EXECUTION INSTRUCTIONS (IBKR):*\n"
                    f" • *Leg 1 ({res['target_symbol']}):* {'BUY' if 'BUY_TARGET' in signal else 'SELL SHORT'} `{target_qty}` shares @ ~`{res['target_price']:.2f} EUR`\n"
                    f" • *Leg 2 ({res['hedge_symbol']}):* {'BUY' if 'BUY_HEDGE' in signal else 'SELL SHORT'} `{hedge_qty}` shares @ ~`{res['hedge_price']:.2f} EUR`\n\n"
                    f"⏱️ *Timestamp:* `{res['timestamp']}`\n"
                    f"🛑 *Stop-Loss Target:* `±{self.stop_loss_z:.1f}σ`"
                )
                self.send_telegram_alert(msg)


if __name__ == "__main__":
    engine = LiveExecutionEngine()
    engine.run_check()
