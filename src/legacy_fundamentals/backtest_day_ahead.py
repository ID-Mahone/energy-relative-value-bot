import sqlite3
import logging
import pandas as pd
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

DB_PATH = Path("data/energy_bot.db")
STOCK_CSV = Path("data/raw/real_stock_prices.csv")

def load_rwe_stock_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists(): return pd.DataFrame()
    try:
        df_stocks = pd.read_csv(csv_path)
        if 'Date' not in df_stocks.columns and df_stocks.columns[0] == 'Price':
            df_stocks = pd.read_csv(csv_path, header=[0, 1], index_col=0)
            df_stocks.index = pd.to_datetime(df_stocks.index)
            rwe_series = df_stocks[('Close', 'RWE.DE')] if ('Close', 'RWE.DE') in df_stocks.columns else df_stocks.iloc[:, 0]
        else:
            date_col = 'Date' if 'Date' in df_stocks.columns else df_stocks.columns[0]
            df_stocks[date_col] = pd.to_datetime(df_stocks[date_col])
            df_stocks.set_index(date_col, inplace=True)
            rwe_cols = [c for c in df_stocks.columns if 'RWE' in str(c)]
            rwe_series = df_stocks[rwe_cols[0]] if rwe_cols else df_stocks.iloc[:, 0]

        df_rwe = pd.DataFrame({'rwe_close': rwe_series})
        df_rwe.dropna(inplace=True)
        return df_rwe
    except Exception as e:
        return pd.DataFrame()

def run_day_ahead_backtest(z_entry: float = 0.8, heat_rate: float = 2.0, co2_factor: float = 0.38):
    logging.info(f"=== STARTE T+1 DAY-AHEAD ASYMMETRIC LONG-ONLY BACKTEST (Z > {z_entry}) ===")
    
    conn = sqlite3.connect(DB_PATH)
    df_entsoe = pd.read_sql_query("SELECT timestamp, power_price_eur_mwh, residual_load_mw, wind_mw, solar_mw FROM entsoe_cache", conn)
    conn.close()

    df_entsoe['timestamp'] = pd.to_datetime(df_entsoe['timestamp'], utc=True)
    df_entsoe.set_index('timestamp', inplace=True)
    df_entsoe.sort_index(inplace=True)

    gas_price, co2_price = 35.0, 65.0
    df_entsoe['spark_spread'] = df_entsoe['power_price_eur_mwh'] - (gas_price * heat_rate) - (co2_price * co2_factor)

    df_daily_energy = df_entsoe.resample('D').agg({'spark_spread': 'mean'})
    df_daily_energy.columns = ['css_mean']

    mean_30d = df_daily_energy['css_mean'].rolling(window=30, min_periods=3).mean()
    std_30d = df_daily_energy['css_mean'].rolling(window=30, min_periods=3).std()
    df_daily_energy['css_zscore'] = (df_daily_energy['css_mean'] - mean_30d) / std_30d.replace(0, 1.0)

    df_rwe = load_rwe_stock_data(STOCK_CSV)
    df_rwe['rwe_return_next_day'] = df_rwe['rwe_close'].pct_change().shift(-1)

    df_daily_energy.index = df_daily_energy.index.tz_localize(None)
    df_rwe.index = df_rwe.index.tz_localize(None)
    
    df_daily_energy['t1_zscore_available_at_t'] = df_daily_energy['css_zscore'].shift(-1)
    df_merged = df_rwe.join(df_daily_energy, how='inner').dropna(subset=['rwe_close', 't1_zscore_available_at_t'])

    # ASYMMETRISCHES LONG-ONLY SIGNAL
    df_merged['signal'] = 0
    df_merged.loc[df_merged['t1_zscore_available_at_t'] > z_entry, 'signal'] = 1  # NUR LONG

    df_merged['strategy_return'] = df_merged['signal'] * df_merged['rwe_return_next_day']

    trades = df_merged[df_merged['signal'] == 1]
    total_trades = len(trades)
    
    if total_trades > 0:
        win_rate = (trades['strategy_return'] > 0).mean() * 100
        cum_return = (1 + df_merged['strategy_return'].fillna(0)).prod() - 1
        buy_hold_return = (1 + df_merged['rwe_return_next_day'].fillna(0)).prod() - 1
        std_ret = trades['strategy_return'].std()
        sharpe = (trades['strategy_return'].mean() / std_ret) * np.sqrt(252) if std_ret > 0 else 0.0
        
        print("\n" + "="*60)
        print(f"📊 OPTIMIERTE ERGEBNISSE: LONG-ONLY T+1 STRATEGY (RWE)")
        print("="*60)
        print(f" Getestete Handelstage : {len(df_merged)}")
        print(f" Ausgeführte Long-Trades: {total_trades}")
        print(f" Win Rate              : {win_rate:.2f} %")
        print(f" Cum. Strategy Return  : {cum_return*100:.2f} %")
        print(f" Buy & Hold RWE Return : {buy_hold_return*100:.2f} %")
        print(f" Annum. Sharpe Ratio   : {sharpe:.2f}")
        print("="*60 + "\n")
        print(df_merged[df_merged['signal'] == 1][['rwe_close', 't1_zscore_available_at_t', 'strategy_return']])

if __name__ == "__main__":
    run_day_ahead_backtest(z_entry=0.8)
