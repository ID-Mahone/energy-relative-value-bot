import pandas as pd
import numpy as np
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

class EnergyPairTrader:
    """Simuliert eine Long-Short Pair Trading Strategie (z.B. Long RWE / Short VERBUND)."""

    def __init__(self, long_stock: str = 'RWE', short_stock: str = 'VERBUND'):
        self.long_stock = long_stock
        self.short_stock = short_stock

    def run_pair_backtest(self) -> pd.DataFrame:
        signals_file = PROCESSED_DATA_DIR / "market_signals.csv"
        stocks_file = RAW_DATA_DIR / "real_stock_prices.csv"

        if not signals_file.exists() or not stocks_file.exists():
            raise FileNotFoundError("Signal- oder Aktiendaten fehlen.")

        df_sig = pd.read_csv(signals_file)
        df_stocks = pd.read_csv(stocks_file)

        # 1. Stress Index Signal auf Tagesebene
        df_sig['date'] = pd.to_datetime(df_sig['timestamp']).dt.strftime('%Y-%m-%d')
        daily_stress = df_sig.groupby('date')['energy_stress_score'].mean().reset_index()

        df_stocks['date'] = pd.to_datetime(df_stocks['Date']).dt.strftime('%Y-%m-%d')
        df = pd.merge(daily_stress, df_stocks, on='date', how='inner').sort_values('date').reset_index(drop=True)

        # Signal an Tag D-1 bestimmt Position an Tag D
        df['signal_d1'] = np.where(df['energy_stress_score'].shift(1) > 0.05, 1, 
                           np.where(df['energy_stress_score'].shift(1) < -0.05, -1, 0))

        # Intraday Renditen
        l_open, l_close = f"{self.long_stock}_Open", f"{self.long_stock}_Close"
        s_open, s_close = f"{self.short_stock}_Open", f"{self.short_stock}_Close"

        ret_long = (df[l_close] - df[l_open]) / df[l_open]
        ret_short = (df[s_close] - df[s_open]) / df[s_open]

        # Long/Short Spread Rendite
        df['pair_pnl'] = df['signal_d1'] * (ret_long - ret_short)
        
        trades = (df['signal_d1'] != 0).sum()
        total_return = df['pair_pnl'].sum() * 100
        win_rate = (df[df['signal_d1'] != 0]['pair_pnl'] > 0).mean() * 100 if trades > 0 else 0

        print(f"\n=== RELATIVE VALUE PAIR TRADING [{self.long_stock} vs {self.short_stock}] ===")
        print(f"Handelstage mit Signal: {trades}")
        print(f"Kumulierte Spread-Rendite: {total_return:.2f} %")
        print(f"Win Rate: {win_rate:.1f} %")

        return df

if __name__ == "__main__":
    trader = EnergyPairTrader(long_stock='RWE', short_stock='VERBUND')
    trader.run_pair_backtest()
