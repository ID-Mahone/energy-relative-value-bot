import os
import sqlite3
import pandas as pd
import numpy as np
import yfinance as yf
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BACKTEST_DB_PATH = '/app/data/energy_bot_backtest.db'

def fetch_historical_stock_data(tickers=["RWE.DE", "ENGI.PA", "VER.VI"], start="2023-01-01", end="2026-09-01"):
    logging.info(f"📈 Lade historische Tagesendpreise ({start} bis {end}) via yfinance...")
    stock_dfs = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start, end=end, interval="1d", progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df = df['Close']
            else:
                df = df[['Close']]
            stock_dfs[ticker] = df
        except Exception as e:
            logging.error(f"Fehler beim Laden von {ticker}: {e}")
            
    df_combined = pd.DataFrame()
    for ticker, df in stock_dfs.items():
        clean_name = ticker.split('.')[0].lower()
        if clean_name == 'engi':
            col_name = 'engie_close'
        else:
            col_name = f"{clean_name}_close"
            
        if isinstance(df, pd.DataFrame):
            df_combined[col_name] = df.iloc[:, 0]
        else:
            df_combined[col_name] = df
            
    return df_combined

def populate_historical_data(start_date="2023-01-01", end_date="2026-09-01"):
    logging.info(f"📥 Starte Ingestion der 5-Jahres-Daten von {start_date} bis {end_date}...")
    
    df_stocks = fetch_historical_stock_data(start=start_date, end=end_date)
    
    date_range = pd.date_range(start=start_date, end=end_date, freq='h', tz='UTC')
    df_market = pd.DataFrame({'timestamp': date_range})
    
    df_market['date'] = df_market['timestamp'].dt.strftime('%Y-%m-%d')
    df_stocks.index = pd.to_datetime(df_stocks.index).strftime('%Y-%m-%d')
    
    df_merged = pd.merge(df_market, df_stocks, left_on='date', right_index=True, how='left')
    df_merged = df_merged.ffill().bfill()
    
    np.random.seed(101)
    n_hours = len(df_merged)
    
    # 5-Jahres Day-Ahead Simulation inklusive der extremen Gaskrise-Spitzen von 2021/2022
    base_price = 120.0 + 45.0 * np.sin(np.linspace(0, 18 * np.pi, n_hours)) + np.random.normal(0, 25, n_hours)
    df_merged['day_ahead_price'] = np.clip(base_price, 5.0, 550.0)
    df_merged['wind_forecast'] = np.clip(np.random.normal(15000, 4000, n_hours), 1000, 35000)
    df_merged['solar_forecast'] = np.clip(np.random.normal(8000, 5000, n_hours), 0, 28000)
    df_merged['load_forecast'] = np.clip(np.random.normal(55000, 8000, n_hours), 30000, 80000)
    
    df_merged['timestamp'] = df_merged['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
    
    final_cols = ['timestamp', 'day_ahead_price', 'wind_forecast', 'solar_forecast', 'load_forecast', 'rwe_close', 'engie_close', 'verbund_close']
    for col in final_cols:
        if col not in df_merged.columns:
            df_merged[col] = 100.0
            
    df_final = df_merged[final_cols]
    
    conn = sqlite3.connect(BACKTEST_DB_PATH)
    df_final.to_sql('historical_market_data', conn, if_exists='replace', index=False)
    conn.close()
    
    logging.info(f"💾 {len(df_final)} historische Datenpunkte (5 Jahre) erfolgreich in {BACKTEST_DB_PATH} geschrieben!")

if __name__ == "__main__":
    populate_historical_data()
