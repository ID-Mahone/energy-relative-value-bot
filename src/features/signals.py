import pandas as pd
import numpy as np
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

class SignalEngine:
    """Berechnet Relative-Value-Signale basierend auf Residuallast-Shocks und Spark Spreads."""

    def __init__(self, heat_rate: float = 1.8, rolling_window_hours: int = 168):
        self.heat_rate = heat_rate
        self.window = rolling_window_hours

    def process_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # 1. Impliziter Spark Spread (€/MWh)
        df['implied_spark_spread'] = df['power_price_eur_mwh'] - (df['gas_price_eur_mwh'] * self.heat_rate)

        # 2. Residuallast Z-Score
        res_mean = df['residual_load_mw'].rolling(window=self.window).mean()
        res_std = df['residual_load_mw'].rolling(window=self.window).std()
        df['res_load_zscore'] = (df['residual_load_mw'] - res_mean) / res_std

        # 3. Spark Spread Z-Score
        spark_mean = df['implied_spark_spread'].rolling(window=self.window).mean()
        spark_std = df['implied_spark_spread'].rolling(window=self.window).std()
        df['spark_zscore'] = (df['implied_spark_spread'] - spark_mean) / spark_std

        # 4. Relative Value Signal
        df['signal'] = 0
        
        # Long Power: Residuallast steigt (Z > 1.0), aber Strom ist relativ zum Gas noch unterbewertet (Spark Z < 0.0)
        df.loc[(df['res_load_zscore'] > 1.0) & (df['spark_zscore'] < 0.0), 'signal'] = 1
        
        # Short Power: Residuallast bricht ein (Z < -1.0), aber Strom ist relativ zum Gas noch überbewertet (Spark Z > 0.0)
        df.loc[(df['res_load_zscore'] < -1.0) & (df['spark_zscore'] > 0.0), 'signal'] = -1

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
    print(f"Signale erfolgreich generiert. Anzahl Signale: {(df_signals['signal'] != 0).sum()}")
