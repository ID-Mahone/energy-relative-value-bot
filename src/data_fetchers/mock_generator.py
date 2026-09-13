import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.utils.config import RAW_DATA_DIR

def generate_mock_energy_data(days: int = 365) -> pd.DataFrame:
    end_date = datetime.now().replace(minute=0, second=0, microsecond=0)
    start_date = end_date - timedelta(days=days)
    dates = pd.date_range(start=start_date, periods=days * 24, freq='h', tz='UTC')
    n = len(dates)
    
    np.random.seed(42)
    
    base_load = 50000 + 10000 * np.sin(np.linspace(0, days * 2 * np.pi, n))
    wind_gen = np.abs(20000 * np.sin(np.linspace(0, days * np.pi, n)) + np.random.normal(0, 3000, n))
    solar_gen = np.maximum(0, 15000 * np.sin(np.linspace(0, days * 24 * np.pi, n)))
    residual_load = base_load - (wind_gen + solar_gen)
    
    gas_daily = 35 + np.cumsum(np.random.normal(0, 0.5, days))
    gas_hourly = np.repeat(gas_daily, 24)
    
    # Strompreis mit träger Reaktion (Lag) und Rauschen simuliert Ineffizienz
    fair_power_price = (gas_hourly * 1.8) + (residual_load / 1000) * 1.2
    lagged_power_price = pd.Series(fair_power_price).shift(2).fillna(method='bfill').values
    power_price = 0.7 * lagged_power_price + 0.3 * fair_power_price + np.random.normal(0, 8, n)
    
    df = pd.DataFrame({
        'timestamp': dates,
        'power_price_eur_mwh': power_price,
        'gas_price_eur_mwh': gas_hourly,
        'load_mw': base_load,
        'wind_mw': wind_gen,
        'solar_mw': solar_gen,
        'residual_load_mw': residual_load
    })
    
    output_path = RAW_DATA_DIR / "mock_market_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Synthetische Daten mit Preis-Lags gespeichert unter: {output_path}")
    return df

if __name__ == "__main__":
    generate_mock_energy_data()
