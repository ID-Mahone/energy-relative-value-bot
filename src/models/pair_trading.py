import pandas as pd
import numpy as np
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

class EnergyPairTrader:
    """Beta-neutrales Relative Value Pair Trading (Long RWE vs Beta-gehedgtes Short VERBUND)."""

    def __init__(self, long_stock: str = 'RWE', short_stock: str = 'VERBUND', window: int = 30):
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

        l_close = f"{self.long_stock}_Close"
        s_close = f"{self.short_stock}_Close"
        l_open = f"{self.long_stock}_Open"
        s_open = f"{self.short_stock}_Open"

        # Tägliche Renditen für Beta-Berechnung
        df['ret_long_daily'] = df[l_close].pct_change()
        df['ret_short_daily'] = df[s_close].pct_change()

        # Rollierendes Beta (Hedge Ratio)
        cov = df['ret_long_daily'].rolling(self.window).cov(df['ret_short_daily'])
        var = df['ret_short_daily'].rolling(self.window).var()
        df['beta'] = (cov / var).shift(1).fillna(1.0).clip(0.3, 2.5)

        # Signal an Tag D-1 bestimmt Position an Tag D
        df['signal_d1'] = np.where(df['energy_stress_score'].shift(1) > 0.05, 1, 
                           np.where(df['energy_stress_score'].shift(1) < -0.05, -1, 0))

        # Intraday Renditen
        ret_long_intraday = (df[l_close] - df[l_open]) / df[l_open]
        ret_short_intraday = (df[s_close] - df[s_open]) / df[s_open]

        # Beta-Neutrales Spread PnL
        df['pair_pnl'] = df['signal_d1'] * (ret_long_intraday - df['beta'] * ret_short_intraday)

        active_trades = df[df['signal_d1'] != 0]
        trades = len(active_trades)
        total_return = df['pair_pnl'].sum() * 100
        win_rate = (active_trades['pair_pnl'] > 0).mean() * 100 if trades > 0 else 0
        avg_beta = active_trades['beta'].mean() if trades > 0 else 1.0

        print(f"\n=== BETA-NEUTRAL PAIR TRADING [{self.long_stock} vs {self.short_stock}] ===")
        print(f"Handelstage mit Signal: {trades}")
        print(f"Durchschnittliches Hedge Ratio (Beta): {avg_beta:.2f}x")
        print(f"Kumulierte Spread-Rendite: {total_return:.2f} %")
        print(f"Win Rate: {win_rate:.1f} %")

        return df

if __name__ == "__main__":
    trader = EnergyPairTrader(long_stock='RWE', short_stock='VERBUND')
    trader.run_pair_backtest()
