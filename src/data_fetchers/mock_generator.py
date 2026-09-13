import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.utils.config import RAW_DATA_DIR

def generate_mock_energy_data() -> pd.DataFrame:
    weather_file = RAW_DATA_DIR / "real_weather_data.csv"
    
    if not weather_file.exists():
        raise FileNotFoundError("Bitte zuerst src/data_fetchers/weather_client.py ausfuehren.")
        
    df = pd.read_csv(weather_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    n = len(df)
    np.random.seed(42)
    
    hours = df['timestamp'].dt.hour
    base_load = 50000 + 15000 * np.sin((hours - 6) * np.pi / 12).clip(0) + np.random.normal(0, 1500, n)
    
    wind_gen = df['wind_speed_100m_m_s'] * 2500 
    solar_gen = df['solar_radiation_w_m2'] * 120
    
    residual_load = base_load - (wind_gen + solar_gen)
    
    gas_daily = 35 + np.cumsum(np.random.normal(0, 0.2, n // 24 + 1))
    gas_hourly = np.repeat(gas_daily, 24)[:n]
    
    fair_power_price = (gas_hourly * 1.8) + (residual_load / 1000) * 1.5
    lagged_power_price = pd.Series(fair_power_price).shift(2).bfill().values
    power_price = 0.7 * lagged_power_price + 0.3 * fair_power_price + np.random.normal(0, 5, n)
    
    df_out = pd.DataFrame({
        'timestamp': df['timestamp'],
        'power_price_eur_mwh': power_price,
        'gas_price_eur_mwh': gas_hourly,
        'load_mw': base_load.values,
        'wind_mw': wind_gen.values,
        'solar_mw': solar_gen.values,
        'residual_load_mw': residual_load.values
    })
    
    output_path = RAW_DATA_DIR / "mock_market_data.csv"
    df_out.to_csv(output_path, index=False)
    print(f"Hybrid-Daten (Reales Wetter + Mock-Strompreis) gespeichert unter: {output_path}")
    return df_out

if __name__ == "__main__":
    generate_mock_energy_data()
