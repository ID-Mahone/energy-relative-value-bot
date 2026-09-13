import pandas as pd
import numpy as np
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

class SignalEngine:
"""Berechnet Relative-Value-Signale basierend auf Residuallast-Shocks und Clean Spark Spreads (CSS)."""

def __init__(self, heat_rate: float = 1.8, emission_factor: float = 0.37, rolling_window_hours: int = 168):
    self.heat_rate = heat_rate              # MWh Gas pro MWh Strom (~55% Wirkungsgrad)
    self.emission_factor = emission_factor  # tCO2 pro MWh Strom
    self.window = rolling_window_hours

def process_data(self, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # CO2-Standardpreis (35 €/t) annehmen, falls in den Eingabedaten noch nicht enthalten
    if 'carbon_price_eur_ton' not in df.columns:
        df['carbon_price_eur_ton'] = 35.0

    # 1. Clean Spark Spread (CSS in €/MWh)
    df['clean_spark_spread'] = (
        df['power_price_eur_mwh'] 
        - (df['gas_price_eur_mwh'] * self.heat_rate) 
        - (df['carbon_price_eur_ton'] * self.emission_factor)
    )

    # 2. Residuallast Z-Score
    res_mean = df['residual_load_mw'].rolling(window=self.window).mean()
    res_std = df['residual_load_mw'].rolling(window=self.window).std()
    df['res_load_zscore'] = (df['residual_load_mw'] - res_mean) / res_std

    # 3. Clean Spark Spread Z-Score
    css_mean = df['clean_spark_spread'].rolling(window=self.window).mean()
    css_std = df['clean_spark_spread'].rolling(window=self.window).std()
    df['css_zscore'] = (df['clean_spark_spread'] - css_mean) / css_std

    # 4. Relative Value Signal (+1: Long Power, -1: Short Power, 0: Neutral)
    df['signal'] = 0
    
    # Long Power: Nachfrageschock (Z > 1.0), aber Strom ist laut CSS unterbewertet (CSS Z < 0.0)
    df.loc[(df['res_load_zscore'] > 1.0) & (df['css_zscore'] < 0.0), 'signal'] = 1
    
    # Short Power: Nachfrageeinbruch (Z < -1.0), aber Strom ist laut CSS überbewertet (CSS Z > 0.0)
    df.loc[(df['res_load_zscore'] < -1.0) & (df['css_zscore'] > 0.0), 'signal'] = -1

    return df

if __name__ == "__main__":
raw_file = RAW_DATA_DIR / "mock_market_data.csv"
if not raw_file.exists():
    raise FileNotFoundError("Keine Marktdaten gefunden.")
    
df_raw = pd.read_csv(raw_file)
engine = SignalEngine()
df_signals = engine.process_data(df_raw)

output_file = PROCESSED_DATA_DIR / "market_signals.csv"
df_signals.to_csv(output_file, index=False)
print(f"CSS-Signale erfolgreich generiert. Anzahl Signale: {(df_signals['signal'] != 0).sum()}")
