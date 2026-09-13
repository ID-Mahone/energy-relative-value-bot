import pandas as pd
import matplotlib.pyplot as plt
from src.utils.config import PROCESSED_DATA_DIR

def plot_backtest_results():
    results_file = PROCESSED_DATA_DIR / "backtest_results.csv"
    if not results_file.exists():
        raise FileNotFoundError("Keine Backtest-Ergebnisse gefunden. Bitte erst backtest.py ausführen.")
        
    df = pd.read_csv(results_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle('Energy Relative Value Strategy - Backtest Dashboard', fontsize=14, fontweight='bold')
    
    # Chart 1: Kumulierter Netto-Gewinn (PnL)
    ax1.plot(df['timestamp'], df['cumulative_pnl'], color='green', linewidth=1.5, label='Kumulierter Netto PnL (€)')
    ax1.set_ylabel('Netto PnL (€)')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')
    
    # Chart 2: Strompreis & Handelssignale
    ax2.plot(df['timestamp'], df['power_price_eur_mwh'], color='black', alpha=0.6, linewidth=1, label='Strompreis (€/MWh)')
    
    long_signals = df[df['signal'] == 1]
    short_signals = df[df['signal'] == -1]
    
    ax2.scatter(long_signals['timestamp'], long_signals['power_price_eur_mwh'], color='green', marker='^', s=40, label='Buy / Long Power', zorder=5)
    ax2.scatter(short_signals['timestamp'], short_signals['power_price_eur_mwh'], color='red', marker='v', s=40, label='Sell / Short Power', zorder=5)
    
    ax2.set_ylabel('Strompreis (€/MWh)')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left')
    
    # Chart 3: Residuallast Z-Score (Signal-Treiber)
    ax3.plot(df['timestamp'], df['res_load_zscore'], color='purple', alpha=0.7, linewidth=1, label='Residuallast Z-Score')
    ax3.axhline(1.0, color='red', linestyle='--', alpha=0.5, label='Upper Threshold (+1.0)')
    ax3.axhline(-1.0, color='green', linestyle='--', alpha=0.5, label='Lower Threshold (-1.0)')
    ax3.set_ylabel('Z-Score')
    ax3.set_xlabel('Datum')
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='upper left')
    
    plt.tight_layout()
    output_image = PROCESSED_DATA_DIR / "backtest_dashboard.png"
    plt.savefig(output_image, dpi=300)
    print(f"Dashboard erfolgreich gespeichert unter: {output_image}")
    plt.show()

if __name__ == "__main__":
    plot_backtest_results()
