import pandas as pd
import numpy as np
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

class CrossAssetBacktester:
    """Testet D-1 Energie-Signale gegen D Aktien-Renditen für ein Universum an Versorgern."""

    def __init__(self, min_signal_hours: int = 2):
        self.min_signal_hours = min_signal_hours
        self.stocks = ['RWE', 'ENGIE', 'VERBUND', 'FORTUM', 'EON_CONTROL']

    def run_full_backtest(self) -> pd.DataFrame:
        signals_file = PROCESSED_DATA_DIR / "market_signals.csv"
        stocks_file = RAW_DATA_DIR / "real_stock_prices.csv"

        if not signals_file.exists() or not stocks_file.exists():
            raise FileNotFoundError("Signal- oder Aktiendaten fehlen. Bitte Datenabrufe ausführen.")

        df_sig = pd.read_csv(signals_file)
        df_stocks = pd.read_csv(stocks_file)

        # 1. Tages-Aggregation: Zähle aktive Long/Short Stunden pro Tag
        df_sig['date'] = pd.to_datetime(df_sig['timestamp']).dt.strftime('%Y-%m-%d')
        
        daily_longs = df_sig[df_sig['signal'] == 1].groupby('date')['signal'].count().rename('long_hours')
        daily_shorts = df_sig[df_sig['signal'] == -1].groupby('date')['signal'].count().rename('short_hours')
        
        daily_signals = pd.DataFrame(index=df_sig['date'].unique()).join(daily_longs).join(daily_shorts).fillna(0)
        
        # Tages-Signal (+1 wenn mindestens N Stunden Long, -1 wenn Short)
        daily_signals['trade_signal'] = 0
        daily_signals.loc[daily_signals['long_hours'] >= self.min_signal_hours, 'trade_signal'] = 1
        daily_signals.loc[daily_signals['short_hours'] >= self.min_signal_hours, 'trade_signal'] = -1
        daily_signals = daily_signals.reset_index().rename(columns={'index': 'date'})

        # 2. Match mit Aktiendaten
        df_stocks['date'] = pd.to_datetime(df_stocks['Date']).dt.strftime('%Y-%m-%d')
        df = pd.merge(daily_signals, df_stocks, on='date', how='inner').sort_values('date').reset_index(drop=True)

        if len(df) == 0:
            print("WARNUNG: Keine Überschneidungen gefunden.")
            return pd.DataFrame()

        # D-1 Signal auf Tag D anwenden
        df['signal_d1'] = df['trade_signal'].shift(1)

        summary_results = []

        # 3. Backtest für jede Aktie im Basket ausführen
        for stock in self.stocks:
            open_col = f"{stock}_Open"
            close_col = f"{stock}_Close"
            
            if open_col not in df.columns or close_col not in df.columns:
                continue

            # Intraday Rendite (Open bis Close an Tag D)
            stock_ret = (df[close_col] - df[open_col]) / df[open_col]
            pnl = df['signal_d1'] * stock_ret
            cum_pnl = pnl.cumsum()
            
            trades = (df['signal_d1'].fillna(0) != 0).sum()
            total_return = cum_pnl.iloc[-1] if len(cum_pnl) > 0 else 0
            
            # Sharpe Ratio
            std_ret = pnl.std()
            sharpe = (pnl.mean() / std_ret) * np.sqrt(252) if std_ret > 0 else 0

            summary_results.append({
                'Stock': stock,
                'Category': 'Control' if stock == 'EON_CONTROL' else 'Merchant Gen',
                'Trades': trades,
                'Total_Return_%': round(total_return * 100, 2),
                'Sharpe_Ratio': round(sharpe, 2)
            })

        df_summary = pd.DataFrame(summary_results)
        print("\n=== CROSS-ASSET BACKTEST ERGEBNISSE (D-1 Energy -> D Equity) ===")
        print(df_summary.to_string(index=False))
        return df_summary

if __name__ == "__main__":
    tester = CrossAssetBacktester(min_signal_hours=2)
    tester.run_full_backtest()
