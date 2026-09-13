import pandas as pd
import numpy as np
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

class CrossAssetBacktester:
    """Testet D-1 Energie-Signale gegen D Aktien-Renditen mit Volatilitaets-Skalierung."""

    def __init__(self, min_signal_hours: int = 2, target_vol: float = 0.015, max_leverage: float = 2.0):
        self.min_signal_hours = min_signal_hours
        self.target_vol = target_vol
        self.max_leverage = max_leverage
        self.stocks = ['RWE', 'ENGIE', 'VERBUND', 'FORTUM', 'EON_CONTROL']

    def run_full_backtest(self) -> pd.DataFrame:
        signals_file = PROCESSED_DATA_DIR / "market_signals.csv"
        stocks_file = RAW_DATA_DIR / "real_stock_prices.csv"

        if not signals_file.exists() or not stocks_file.exists():
            raise FileNotFoundError("Signal- oder Aktiendaten fehlen.")

        df_sig = pd.read_csv(signals_file)
        df_stocks = pd.read_csv(stocks_file)

        df_sig['date'] = pd.to_datetime(df_sig['timestamp']).dt.strftime('%Y-%m-%d')
        daily_longs = df_sig[df_sig['signal'] == 1].groupby('date')['signal'].count().rename('long_hours')
        daily_shorts = df_sig[df_sig['signal'] == -1].groupby('date')['signal'].count().rename('short_hours')
        
        daily_signals = pd.DataFrame(index=df_sig['date'].unique()).join(daily_longs).join(daily_shorts).fillna(0)
        daily_signals['trade_signal'] = 0
        daily_signals.loc[daily_signals['long_hours'] >= self.min_signal_hours, 'trade_signal'] = 1
        daily_signals.loc[daily_signals['short_hours'] >= self.min_signal_hours, 'trade_signal'] = -1
        daily_signals = daily_signals.reset_index().rename(columns={'index': 'date'})

        df_stocks['date'] = pd.to_datetime(df_stocks['Date']).dt.strftime('%Y-%m-%d')
        df = pd.merge(daily_signals, df_stocks, on='date', how='inner').sort_values('date').reset_index(drop=True)
        df['signal_d1'] = df['trade_signal'].shift(1)

        summary_results = []

        for stock in self.stocks:
            open_col = f"{stock}_Open"
            close_col = f"{stock}_Close"
            
            if open_col not in df.columns or close_col not in df.columns:
                continue

            daily_ret = df[close_col].pct_change()
            rolling_vol = daily_ret.rolling(window=20).std().shift(1).fillna(self.target_vol)
            
            raw_weights = self.target_vol / rolling_vol
            pos_weights = np.clip(raw_weights, 0.2, self.max_leverage)

            ret_intraday = (df[close_col] - df[open_col]) / df[open_col]
            
            pnl_fixed = df['signal_d1'] * ret_intraday
            pnl_vol_scaled = df['signal_d1'] * pos_weights * ret_intraday

            trades = (df['signal_d1'].fillna(0) != 0).sum()
            avg_lev = pos_weights[df['signal_d1'] != 0].mean() if trades > 0 else 1.0

            summary_results.append({
                'Stock': stock,
                'Trades': trades,
                'Unscaled_Return_%': round(pnl_fixed.sum() * 100, 2),
                'VolScaled_Return_%': round(pnl_vol_scaled.sum() * 100, 2),
                'Avg_Leverage': round(avg_lev, 2)
            })

        df_summary = pd.DataFrame(summary_results)
        print("\n=== RISK-ADJUSTED CROSS-ASSET BACKTEST (Volatility Scaled) ===")
        print(df_summary.to_string(index=False))
        return df_summary

if __name__ == "__main__":
    tester = CrossAssetBacktester(min_signal_hours=2)
    tester.run_full_backtest()
