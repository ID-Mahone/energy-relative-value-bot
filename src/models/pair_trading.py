import pandas as pd
import numpy as np
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

class EnergyPairTrader:
    """Mean-Reverting Spread Pair Trader mit Price-Ratio Z-Score."""

    def __init__(self, long_stock: str = 'RWE', short_stock: str = 'ENGIE', window: int = 20):
        self.long_stock = long_stock
        self.short_stock = short_stock
        self.window = window

    def run_pair_backtest(self) -> pd.DataFrame:
        signals_file = PROCESSED_DATA_DIR / "market_signals.csv"
        stocks_file = RAW_DATA_DIR / "real_stock_prices.csv"

        if not signals_file.exists() or not stocks_file.exists():
            raise FileNotFoundError("Signal- oder Aktiendaten fehlen.")

        df_sig = pd.read_csv(signals_file)
        df_stocks = pd.read_csv(stocks_file)

        df_sig['date'] = pd.to_datetime(df_sig['timestamp']).dt.strftime('%Y-%m-%d')
        daily_stress = df_sig.groupby('date')['energy_stress_score'].mean().reset_index()

        df_stocks['date'] = pd.to_datetime(df_stocks['Date']).dt.strftime('%Y-%m-%d')
        df = pd.merge(daily_stress, df_stocks, on='date', how='inner').sort_values('date').reset_index(drop=True)

        l_close, s_close = f"{self.long_stock}_Close", f"{self.short_stock}_Close"
        l_open, s_open = f"{self.long_stock}_Open", f"{self.short_stock}_Open"

        # Price Ratio & Rolling Spread Z-Score (Mean Reversion)
        df['ratio'] = df[l_close] / df[s_close]
        df['ratio_mean'] = df['ratio'].rolling(self.window).mean()
        df['ratio_std'] = df['ratio'].rolling(self.window).std().replace(0, 1e-6)
        df['spread_zscore'] = (df['ratio'] - df['ratio_mean']) / df['ratio_std']

        # Signal: Trade nur bei überdehntem Spread UND bestätigtem Energy Stress Signal
        df['signal_d1'] = 0
        df.loc[(df['spread_zscore'].shift(1) < -1.0) & (df['energy_stress_score'].shift(1) > 0), 'signal_d1'] = 1
        df.loc[(df['spread_zscore'].shift(1) > 1.0) & (df['energy_stress_score'].shift(1) < 0), 'signal_d1'] = -1

        ret_long_intraday = (df[l_close] - df[l_open]) / df[l_open]
        ret_short_intraday = (df[s_close] - df[s_open]) / df[s_open]

        df['pair_pnl'] = df['signal_d1'] * (ret_long_intraday - ret_short_intraday)

        active_trades = df[df['signal_d1'] != 0]
        trades = len(active_trades)
        total_return = df['pair_pnl'].sum() * 100
        win_rate = (active_trades['pair_pnl'] > 0).mean() * 100 if trades > 0 else 0

        print(f"\n=== MEAN-REVERTING PAIR TRADING [{self.long_stock} vs {self.short_stock}] ===")
        print(f"Handelstage mit Signal: {trades}")
        print(f"Kumulierte Spread-Rendite: {total_return:.2f} %")
        print(f"Win Rate: {win_rate:.1f} %")

        return df

if __name__ == "__main__":
    trader = EnergyPairTrader(long_stock='RWE', short_stock='ENGIE')
    trader.run_pair_backtest()
