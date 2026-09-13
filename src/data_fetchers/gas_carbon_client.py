import logging
import pandas as pd
import yfinance as yf
from src.utils.config import RAW_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class MarketDataFetcher:
    """Holt TTF Erdgas- und CO2-Emissionspreis-Daten via yfinance."""

    def __init__(self):
        # Ticker: Dutch TTF Gas Futures (TTF=F), EU Carbon ETF/Futures (KRBN als Proxy)
        self.gas_ticker = "TTF=F"
        self.carbon_ticker = "KRBN"

    def fetch_market_prices(self, period: str = "1y") -> pd.DataFrame:
        logging.info("Hole TTF Gas- und CO2-Marktdaten...")
        
        gas = yf.Ticker(self.gas_ticker).history(period=period)['Close']
        carbon = yf.Ticker(self.carbon_ticker).history(period=period)['Close']
        
        df = pd.DataFrame({
            'gas_price_eur_mwh': gas,
            'carbon_price_eur_ton': carbon
        }).dropna()
        
        output_path = RAW_DATA_DIR / "real_gas_carbon_prices.csv"
        df.to_csv(output_path)
        logging.info(f"Marktdaten erfolgreich gespeichert unter {output_path}")
        return df

if __name__ == "__main__":
    fetcher = MarketDataFetcher()
    try:
        df = fetcher.fetch_market_prices()
        print(df.tail(5))
    except Exception as e:
        logging.error(f"Fehler beim Datenabruf: {e}")
