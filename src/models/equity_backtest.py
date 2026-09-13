import pandas as pd
import numpy as np
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

class CrossAssetBacktester:
    """Testet D-1 Energie-Signale gegen verschiedene Ausführungs-Fenster an Tag D."""

    def __init__(self, min_signal_hours: int = 2):
        self.min_signal_hours = min_signal_hours
        self.stocks = ['RWE', 'ENGIE', 'VERBUND', 'FORTUM', 'EON_CONTROL']

    def run_full_backtest(self) -> pd.DataFrame:
        signals_file = PROCESSED_DATA_DIR / "market_signals.csv"
        stocks_file = RAW_DATA_DIR / "real_stock_prices.csv"

        if not signals_file.exists() or not stocks_file.exists():
            raise FileNotFoundError("Signal- oder Aktiendaten fehlen.")

        df_sig = pd.read_csv(signals_file)
        df_stocks = pd.read_csv(stocks_file)

        # 1. Tages-Signal auf D-1 aggregieren
        df_sig['date'] = pd.to_datetime(df_sig['timestamp']).dt.strftime('%Y-%m-%d')
        daily_longs = df_sig[df_sig['signal'] == 1].groupby('date')['signal'].count().rename('long_hours')
        daily_shorts = df_sig[df_sig['signal'] == -1].groupby('date')['signal'].count().rename('short_hours')
        
        daily_signals = pd.DataFrame(index=df_sig['date'].unique()).join(daily_longs).join(daily_shorts).fillna(0)
        daily_signals['trade_signal'] = 0
        daily_signals.loc[daily_signals['long_hours'] >= self.min_signal_hours, 'trade_signal'] = 1
        daily_signals.loc[daily_signals['short_hours'] >= self.min_signal_hours, 'trade_signal'] = -1
        daily_signals = daily_signals.reset_index().rename(columns={'index': 'date'})

        # 2. Merge mit Aktiendaten
        df_stocks['date'] = pd.to_datetime(df_stocks['Date']).dt.strftime('%Y-%m-%d')
        df = pd.merge(daily_signals, df_stocks, on='date', how='inner').sort_values('date').reset_index(drop=True)

        df['signal_d1'] = df['trade_signal'].shift(1)

        summary_results = []

        # 3. Renditen für verschiedene Holding Periods testen
        for stock in self.stocks:
            open_col = f"{stock}_Open"
            close_col = f"{stock}_Close"
            prev_close_col = df[close_col].shift(1)
            
            if open_col not in df.columns or close_col not in df.columns:
                continue

            # Timing 1: Overnight Gap (Close D-1 bis Open D)
            ret_overnight = (df[open_col] - prev_close_col) / prev_close_col
            pnl_overnight = df['signal_d1'] * ret_overnight
            
            # Timing 2: Intraday Drift (Open D bis Close D)
            ret_intraday = (df[close_col] - df[open_col]) / df[open_col]
            pnl_intraday = df['signal_d1'] * ret_intraday
            
            # Timing 3: Full Day (Close D-1 bis Close D)
            ret_fullday = (df[close_col] - prev_close_col) / prev_close_col
            pnl_fullday = df['signal_d1'] * ret_fullday

            trades = (df['signal_d1'].fillna(0) != 0).sum()

            summary_results.append({
                'Stock': stock,
                'Trades': trades,
                'Overnight_Return_%': round(pnl_overnight.sum() * 100, 2),
                'Intraday_Return_%': round(pnl_intraday.sum() * 100, 2),
                'FullDay_Return_%': round(pnl_fullday.sum() * 100, 2)
            })

        df_summary = pd.DataFrame(summary_results)
        print("\n=== EXECUTION TIMING VERGLEICH (D-1 Signal -> D Trade) ===")
        print(df_summary.to_string(index=False))
        return df_summary

if __name__ == "__main__":
    tester = CrossAssetBacktester(min_signal_hours=2)
    tester.run_full_backtest()
