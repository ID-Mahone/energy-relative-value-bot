import pandas as pd
import numpy as np
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

class SignalEngine:
    """Berechnet Relative-Value-Signale basierend auf Residuallast-Shocks und Spark Spreads."""

    def __init__(self, heat_rate: float = 2.0, rolling_window_hours: int = 168):
        self.heat_rate = heat_rate  # 1 MWh Strom erfordert ~2 MWh Gas (50 % Effizienz)
        self.window = rolling_window_hours

    def process_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # 1. Impliziter Spark Spread (€/MWh)
        df['implied_spark_spread'] = df['power_price_eur_mwh'] - (df['gas_price_eur_mwh'] * self.heat_rate)

        # 2. Residual Load Shock (Z-Score über 7 Tage / 168h)
        df['res_load_rolling_mean'] = df['residual_load_mw'].rolling(window=self.window).mean()
        df['res_load_rolling_std'] = df['residual_load_mw'].rolling(window=self.window).std()
        df['res_load_zscore'] = (df['residual_load_mw'] - df['res_load_rolling_mean']) / df['res_load_rolling_std']

        # 3. Relative-Value-Signal (+1: Long Power, -1: Short Power, 0: Neutral)
        df['signal'] = 0
        spark_mean = df['implied_spark_spread'].rolling(self.window).mean()
        
        # Long Power: Nachfrage schießt hoch (Z > 1.5), aber Strom ist gegenüber Gas unterbewertet
        df.loc[(df['res_load_zscore'] > 1.5) & (df['implied_spark_spread'] < spark_mean), 'signal'] = 1
        
        # Short Power: Nachfrage bricht ein (Z < -1.5), aber Strompreis ist gegenüber Gas überbewertet
        df.loc[(df['res_load_zscore'] < -1.5) & (df['implied_spark_spread'] > spark_mean), 'signal'] = -1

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
    print(f"Signale berechnet und gespeichert unter: {output_file}")
    print(df_signals[['timestamp', 'power_price_eur_mwh', 'res_load_zscore', 'signal']].tail(10))
