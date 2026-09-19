import logging
import pandas as pd
import numpy as np
import yfinance as yf
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_pairs_backtest(
    target_symbol: str = "ENEL.MI",
    hedge_symbol: str = "ENGI.PA",
    days_back: int = 180,
    allocated_capital: float = 2500.0,
    entry_threshold: float = 2.0,
    ibkr_fee_per_leg: float = 1.50,  # 4 legs total per roundtrip = 6.00€
    slippage_pct: float = 0.0003
) -> None:
    logger.info(f"🧪 Pairs Backtest ({target_symbol} vs {hedge_symbol}) over {days_back} days...")

    end_dt = pd.Timestamp.now(tz="UTC")
    start_dt = end_dt - pd.Timedelta(days=days_back)

    # Bulk download both tickers together to guarantee timezone alignment
    df_raw = yf.download([target_symbol, hedge_symbol], start=start_dt, end=end_dt, interval="1h", progress=False)

    if df_raw.empty:
        logger.error("Failed to download historical data for pair.")
        return

    # Handle yfinance MultiIndex vs SingleIndex output
    if "Close" in df_raw.columns:
        df_close = df_raw["Close"]
    else:
        df_close = df_raw

    if target_symbol not in df_close.columns or hedge_symbol not in df_close.columns:
        logger.error(f"Missing price series for {target_symbol} or {hedge_symbol}.")
        return

    df = pd.DataFrame({
        "target": df_close[target_symbol],
        "hedge": df_close[hedge_symbol]
    }).dropna()

    df.index = pd.to_datetime(df.index, utc=True)
    df = df[df.index.dayofweek < 5]

    if len(df) < 400:
        logger.error("Insufficient hourly observations for statistical validity.")
        return

    df["log_target"] = np.log(df["target"])
    df["log_hedge"] = np.log(df["hedge"])

    window = 360
    residuals = []
    betas = []

    for i in range(window, len(df)):
        x = df["log_hedge"].iloc[i - window:i].values
        y = df["log_target"].iloc[i - window:i].values
        beta, alpha = np.polyfit(x, y, 1)
        
        fair_val = alpha + beta * df["log_hedge"].iloc[i]
        res = df["log_target"].iloc[i] - fair_val
        residuals.append(res)
        betas.append(beta)

    df = df.iloc[window:].copy()
    df["residual"] = residuals
    df["beta"] = betas

    res_mean = df["residual"].rolling(168, min_periods=48).mean()
    res_std = df["residual"].rolling(168, min_periods=48).std() + 1e-8
    df["z_score"] = (df["residual"] - res_mean) / res_std
    df = df.dropna()

    trades = []
    active_pos = None
    total_trade_fees = 4 * ibkr_fee_per_leg  # 2 open + 2 close legs

    for i in range(len(df)):
        current_time = df.index[i]
        target_p = float(df["target"].iloc[i])
        hedge_p = float(df["hedge"].iloc[i])
        z = float(df["z_score"].iloc[i])
        beta = float(df["beta"].iloc[i])

        if active_pos is None:
            if abs(z) >= entry_threshold:
                direction = "LONG_TARGET" if z < -entry_threshold else "SHORT_TARGET"
                
                leg_capital = allocated_capital / 2.0
                target_shares = leg_capital / target_p
                hedge_shares = leg_capital / hedge_p

                active_pos = {
                    "entry_time": current_time,
                    "direction": direction,
                    "target_entry": target_p,
                    "hedge_entry": hedge_p,
                    "target_shares": target_shares,
                    "hedge_shares": hedge_shares,
                    "beta": beta
                }
        else:
            hours_held = (current_time - active_pos["entry_time"]).total_seconds() / 3600.0
            
            if abs(z) <= 0.2 or hours_held >= 120:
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

                trades.append({
                    "entry_time": active_pos["entry_time"],
                    "exit_time": current_time,
                    "duration_hours": hours_held,
                    "gross_pnl": gross_pnl,
                    "net_pnl": net_pnl,
                    "return_pct": net_pnl / allocated_capital
                })
                active_pos = None

    if not trades:
        logger.warning("No trades executed during backtest period.")
        return

    df_trades = pd.DataFrame(trades)
    df_trades["equity"] = allocated_capital + df_trades["net_pnl"].cumsum()

    df_trades["peak"] = df_trades["equity"].cummax()
    df_trades["drawdown"] = df_trades["equity"] - df_trades["peak"]
    df_trades["drawdown_pct"] = df_trades["drawdown"] / df_trades["peak"]

    total_trades = len(df_trades)
    winning_trades = len(df_trades[df_trades["net_pnl"] > 0])
    win_rate = winning_trades / total_trades if total_trades > 0 else 0.0
    total_net_pnl = df_trades["net_pnl"].sum()
    avg_duration = df_trades["duration_hours"].mean()

    returns = df_trades["return_pct"]
    sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252 * 8) if returns.std() != 0 else 0.0

    print("\n==================================================")
    print(f" 🇮🇹🇫🇷 PAIRS TRADING BACKTEST: {target_symbol} vs {hedge_symbol}")
    print("==================================================")
    print(f" Period Evaluated      : {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}")
    print(f" Total Roundtrip Fees  : {total_trade_fees:.2f} EUR per trade")
    print(f" Total Executed Trades : {total_trades}")
    print(f" Net Win Rate          : {win_rate:.1%}")
    print(f" Net PnL (After Fees)  : {total_net_pnl:+.2f} EUR (Capital: {allocated_capital:.2f} EUR)")
    print(f" Max Drawdown (EUR/%)  : {df_trades['drawdown'].min():.2f} EUR ({df_trades['drawdown_pct'].min():.2%})")
    print(f" Avg Hold Time         : {avg_duration:.1f} trading hours")
    print(f" Net Annualized Sharpe : {sharpe_ratio:.2f}")
    print("==================================================\n")


if __name__ == "__main__":
    run_pairs_backtest()
