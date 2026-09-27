import pandas as pd
import numpy as np
from src.legacy_fundamentals._paths import RAW_DATA_DIR, PROCESSED_DATA_DIR

class CompositeEnergyStressIndex:
    """Berechnet einen gewichteten Multi-Faktor Energy Stress Score."""

    def __init__(self, weights: dict = None):
        self.weights = weights or {
            'css_z': 0.35,
            'res_load_z': 0.35,
            'gas_mom_z': 0.15,
            'wind_surprise_z': 0.15
        }

    def calculate_stress_index(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # 1. Gas Momentum (24h Z-Score der prozentualen Aenderung)
        gas_change = df['gas_price_eur_mwh'].pct_change().fillna(0)
        gas_mean = gas_change.rolling(24).mean().fillna(0)
        gas_std = gas_change.rolling(24).std().replace(0, 1e-6).fillna(1)
        gas_mom_z = (gas_change - gas_mean) / gas_std

        # 2. Wind Surprise (Abweichung vom 7-Tage-Mittel, invertiert da mehr Wind = weniger Stress)
        wind_roll_mean = df['wind_mw'].rolling(24 * 7, min_periods=24).mean().bfill()
        wind_surprise = (df['wind_mw'] - wind_roll_mean) / (wind_roll_mean.replace(0, 1e-6))
        wind_std = wind_surprise.rolling(24).std().replace(0, 1e-6).fillna(1)
        wind_surprise_z = -1 * (wind_surprise / wind_std)

        # 3. Gewichteter Composite Stress Score
        df['energy_stress_score'] = (
            self.weights['css_z'] * df['css_zscore'] +
            self.weights['res_load_z'] * df['res_load_zscore'] +
            self.weights['gas_mom_z'] * gas_mom_z +
            self.weights['wind_surprise_z'] * wind_surprise_z
        )

        print(f"Composite Energy Stress Index berechnet fuer {len(df)} Stunden.")
        print(df[['timestamp', 'css_zscore', 'res_load_zscore', 'energy_stress_score']].tail(5).to_string(index=False))
        return df

if __name__ == "__main__":
    signals_file = PROCESSED_DATA_DIR / "market_signals.csv"
    if signals_file.exists():
        df_sig = pd.read_csv(signals_file)
        indexer = CompositeEnergyStressIndex()
        df_out = indexer.calculate_stress_index(df_sig)
        output_path = PROCESSED_DATA_DIR / "market_signals_with_stress.csv"
        df_out.to_csv(output_path, index=False)
        print(f"Signale inkl. Stress Index gespeichert unter {output_path}")
    else:
        print("market_signals.csv nicht gefunden.")
