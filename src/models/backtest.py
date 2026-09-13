import pandas as pd
import numpy as np
from src.utils.config import PROCESSED_DATA_DIR

class EnergyBacktester:
    """Simuliert Handelsergebnisse basierend auf generierten Signalen."""

    def __init__(self, initial_capital: float = 100000.0, transaction_cost_per_mwh: float = 0.50):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost_per_mwh

    def run_backtest(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # Preisänderung für die nächste Stunde (Position halten für 1 Stunde)
        df['price_diff'] = df['power_price_eur_mwh'].shift(-1) - df['power_price_eur_mwh']
        
        # Position-Switches für Transaktionskosten erkennen
        df['position_change'] = df['signal'].diff().abs().fillna(0)
        df['trading_costs'] = df['position_change'] * self.transaction_cost
        
        # Brutto- & Netto-PnL pro Stunde in €/MWh
        df['gross_pnl'] = df['signal'] * df['price_diff']
        df['net_pnl'] = df['gross_pnl'] - df['trading_costs']
        df['cumulative_pnl'] = df['net_pnl'].cumsum()
        
        # Performance-Kennzahlen
        total_trades = (df['position_change'] > 0).sum()
        total_net_pnl = df['net_pnl'].sum()
        
        # Anualisiertes Sharpe Ratio (8760 Stunden pro Jahr)
        mean_return = df['net_pnl'].mean()
        std_return = df['net_pnl'].std()
        sharpe_ratio = (mean_return / std_return) * np.sqrt(8760) if std_return != 0 else 0
        
        # Maximum Drawdown
        cum_pnl = df['cumulative_pnl']
        running_max = cum_pnl.cummax()
        drawdown = cum_pnl - running_max
        max_drawdown = drawdown.min()
        
        print(f"=== BACKTEST ERGEBNISSE ===")
        print(f"Gesamt-Netto-Gewinn:  {total_net_pnl:.2f} €")
        print(f"Anzahl Trades:        {total_trades}")
        print(f"Sharpe Ratio:         {sharpe_ratio:.2f}")
        print(f"Max Drawdown:         {max_drawdown:.2f} €")
        
        return df

if __name__ == "__main__":
    signal_file = PROCESSED_DATA_DIR / "market_signals.csv"
    if not signal_file.exists():
        raise FileNotFoundError("Keine Signaldatei gefunden. Bitte erst signals.py ausführen.")
        
    df_signals = pd.read_csv(signal_file)
    backtester = EnergyBacktester()
    df_results = backtester.run_backtest(df_signals)
    
    output_file = PROCESSED_DATA_DIR / "backtest_results.csv"
    df_results.to_csv(output_file, index=False)
