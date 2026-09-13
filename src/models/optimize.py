import pandas as pd
import numpy as np
from itertools import product
from src.data_fetchers.mock_generator import generate_mock_energy_data
from src.features.signals import SignalEngine
from src.models.backtest import EnergyBacktester
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

def run_grid_search():
    raw_file = RAW_DATA_DIR / "mock_market_data.csv"
    if not raw_file.exists():
        df_raw = generate_mock_energy_data()
    else:
        df_raw = pd.read_csv(raw_file)

    # Parameter-Raster definieren
    windows = [24, 72, 120, 168, 240, 336]          # 1 Tag bis 14 Tage
    z_thresholds = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]  # Stärke des Residuallast-Shocks

    results = []
    print("Starte Grid-Search Parameter-Optimierung...")

    for w, z in product(windows, z_thresholds):
        engine = SignalEngine(rolling_window_hours=w, z_threshold=z)
        df_signals = engine.process_data(df_raw)
        
        # Stille Backtest-Ausführung ohne Log-Prints
        backtester = EnergyBacktester()
        df_res = df_signals.copy()
        df_res['price_diff'] = df_res['power_price_eur_mwh'].shift(-1) - df_res['power_price_eur_mwh']
        df_res['position_change'] = df_res['signal'].diff().abs().fillna(0)
        df_res['trading_costs'] = df_res['position_change'] * backtester.transaction_cost
        df_res['net_pnl'] = (df_res['signal'] * df_res['price_diff']) - df_res['trading_costs']
        
        total_trades = int((df_res['position_change'] > 0).sum())
        total_net_pnl = df_res['net_pnl'].sum()
        
        mean_ret = df_res['net_pnl'].mean()
        std_ret = df_res['net_pnl'].std()
        sharpe = (mean_ret / std_ret) * np.sqrt(8760) if std_ret > 0 else 0
        
        cum_pnl = df_res['net_pnl'].cumsum()
        max_dd = (cum_pnl - cum_pnl.cummax()).min()

        results.append({
            'window_hours': w,
            'z_threshold': z,
            'trades': total_trades,
            'net_pnl_eur': round(total_net_pnl, 2),
            'sharpe_ratio': round(sharpe, 2),
            'max_drawdown_eur': round(max_dd, 2)
        })

    df_results = pd.DataFrame(results)
    df_sorted = df_results.sort_values(by='sharpe_ratio', ascending=False).reset_index(drop=True)
    
    output_path = PROCESSED_DATA_DIR / "optimization_results.csv"
    df_sorted.to_csv(output_path, index=False)
    
    print("\n=== TOP 5 OPTIMALE PARAMETER-KOMBINATIONEN ===")
    print(df_sorted.head(5).to_string(index=False))
    return df_sorted

if __name__ == "__main__":
    run_grid_search()
