import logging
import pandas as pd
import numpy as np
import yfinance as yf
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_multi_pair_backtest(
    pairs_list: list = [
        ("RWE.DE", "VER.VI"),
        ("EDP.LS", "ORSTED.CO"),
        ("EDP.LS", "ENGI.PA")
    ],
    days_back: int = 180,
    total_capital: float = 2500.0,
    entry_threshold: float = 2.2,
    stop_loss_z: float = 3.5,
    ibkr_fee_per_leg: float = 1.50,
    max_hold_hours: int = 144
) -> None:
    logger.info(f"🧪 Running 1h-Aligned Multi-Pair Backtest on top scanner pairs...")

    end_dt = pd.Timestamp.now(tz="UTC")
    start_dt = end_dt - pd.Timedelta(days=days_back)

    all_tickers = list(set([t for pair in pairs_list for t in pair]))
    df_raw = yf.download(all_tickers, start=start_dt, end=end_dt, interval="1h", progress=False)
    df_close = df_raw["Close"] if "Close" in df_raw.columns else df_raw

    total_trade_fees = 4 * ibkr_fee_per_leg
    all_trades = []

    for target_symbol, hedge_symbol in pairs_list:
        if target_symbol not in df_close.columns or hedge_symbol not in df_close.columns:
            continue

        df = pd.DataFrame({
            "target": df_close[target_symbol],
            "hedge": df_close[hedge_symbol]
        }).dropna()

        df.index = pd.to_datetime(df.index, utc=True)
        df = df[df.index.dayofweek < 5]

        if len(df) < 300:
            continue

        df["log_target"] = np.log(df["target"])
        df["log_hedge"] = np.log(df["hedge"])

        window = 360
        residuals, betas = [], []

        for i in range(window, len(df)):
            x = df["log_hedge"].iloc[i - window:i].values
            y = df["log_target"].iloc[i - window:i].values
            beta, alpha = np.polyfit(x, y, 1)
            
            fair_val = alpha + beta * df["log_hedge"].iloc[i]
            residuals.append(df["log_target"].iloc[i] - fair_val)
            betas.append(beta)

        df = df.iloc[window:].copy()
        df["residual"] = residuals
        df["beta"] = betas

        res_mean = df["residual"].rolling(168, min_periods=48).mean()
        res_std = df["residual"].rolling(168, min_periods=48).std() + 1e-8
        df["z_score"] = (df["residual"] - res_mean) / res_std
        df = df.dropna()

        active_pos = None

        for i in range(len(df)):
            current_time = df.index[i]
            target_p = float(df["target"].iloc[i])
            hedge_p = float(df["hedge"].iloc[i])
            z = float(df["z_score"].iloc[i])

            if active_pos is None:
                if abs(z) >= entry_threshold and abs(z) < stop_loss_z:
                    direction = "LONG_TARGET" if z < -entry_threshold else "SHORT_TARGET"
                    leg_capital = total_capital / 2.0

                    active_pos = {
                        "pair": f"{target_symbol}/{hedge_symbol}",
                        "entry_time": current_time,
                        "direction": direction,
                        "target_entry": target_p,
                        "hedge_entry": hedge_p,
                        "target_shares": leg_capital / target_p,
                        "hedge_shares": leg_capital / hedge_p
                    }
            else:
                hours_held = (current_time - active_pos["entry_time"]).total_seconds() / 3600.0
                
                is_mean_reverted = abs(z) <= 0.2
                is_stop_loss = abs(z) >= stop_loss_z
                is_timed_out = hours_held >= max_hold_hours

                if is_mean_reverted or is_stop_loss or is_timed_out:
                    target_exit = target_p
                    hedge_exit = hedge_p

                    if active_pos["direction"] == "LONG_TARGET":
                        pnl_target = (target_exit - active_pos["target_entry"]) * active_pos["target_shares"]
                        pnl_hedge = (active_pos["hedge_entry"] - hedge_exit) * active_pos["hedge_shares"]
                    else:
                        pnl_target = (active_pos["target_entry"] - target_exit) * active_pos["target_shares"]
                        pnl_hedge = (hedge_exit - active_pos["hedge_entry"]) * active_pos["hedge_shares"]

                    gross_pnl = pnl_target + pnl_hedge
                    net_pnl = gross_pnl - total_trade_fees

                    all_trades.append({
                        "pair": active_pos["pair"],
                        "entry_time": active_pos["entry_time"],
                        "exit_time": current_time,
                        "duration_hours": hours_held,
                        "reason": "STOP_LOSS" if is_stop_loss else ("MEAN_REVERSION" if is_mean_reverted else "TIMEOUT"),
                        "gross_pnl": gross_pnl,
                        "net_pnl": net_pnl,
                        "return_pct": net_pnl / total_capital
                    })
                    active_pos = None

    if not all_trades:
        logger.warning("No trades executed across active portfolio.")
        return

    df_trades = pd.DataFrame(all_trades).sort_values("exit_time").reset_index(drop=True)
    df_trades["equity"] = total_capital + df_trades["net_pnl"].cumsum()

    df_trades["peak"] = df_trades["equity"].cummax()
    df_trades["drawdown"] = df_trades["equity"] - df_trades["peak"]
    df_trades["drawdown_pct"] = df_trades["drawdown"] / df_trades["peak"]

    total_trades = len(df_trades)
    winning_trades = len(df_trades[df_trades["net_pnl"] > 0])
    win_rate = winning_trades / total_trades if total_trades > 0 else 0.0
    total_net_pnl = df_trades["net_pnl"].sum()
    total_gross_pnl = df_trades["gross_pnl"].sum()

    print("\n=========================================================================")
    print(f" 🎯 1H-ALIGNED MULTI-PAIR BACKTEST (RWE/VER, EDP/ORSTED, EDP/ENGI)")
    print("=========================================================================")
    print(f" Period Evaluated       : {days_back} Days")
    print(f" Total Executed Trades  : {total_trades}")
    print(f" Portfolio Win Rate     : {win_rate:.1%}")
    print(f" Total Gross PnL        : {total_gross_pnl:+.2f} EUR")
    print(f" Total Broker Fees      : {total_trades * total_trade_fees:.2f} EUR")
    print(f" Net PnL (After Fees)   : {total_net_pnl:+.2f} EUR (Starting Capital: {total_capital:.2f} EUR)")
    print(f" Max Portfolio Drawdown : {df_trades['drawdown'].min():.2f} EUR ({df_trades['drawdown_pct'].min():.2%})")
    print("-------------------------------------------------------------------------")
    print(" Breakdown per Exit Reason:")
    for reason, group in df_trades.groupby("reason"):
        print(f"   • {reason:15s} | Trades: {len(group):2d} | Net PnL: {group['net_pnl'].sum():+6.2f} EUR")
    print("-------------------------------------------------------------------------")
    print(" Breakdown per Pair:")
    for pair_name, group in df_trades.groupby("pair"):
        print(f"   • {pair_name:20s} | Trades: {len(group):2d} | Net PnL: {group['net_pnl'].sum():+6.2f} EUR")
    print("=========================================================================\n")


if __name__ == "__main__":
    run_multi_pair_backtest()
