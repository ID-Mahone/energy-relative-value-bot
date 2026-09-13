import logging
import pandas as pd
import yfinance as yf
from src.utils.config import RAW_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class StockDataFetcher:
    """Holt historische Aktienkurse für Energieversorger via yfinance."""

    def __init__(self):
        self.tickers = {
            'RWE': 'RWE.DE',
            'ENGIE': 'ENGI.PA',
            'VERBUND': 'VER.VI',
            'FORTUM': 'FORTUM.HE',
            'EON_CONTROL': 'EOAN.DE'
        }

    def fetch_stock_prices(self, period: str = "1y") -> pd.DataFrame:
        logging.info("Hole Aktienkurs-Daten...")
        data = {}
        
        for name, ticker in self.tickers.items():
            try:
                stock = yf.Ticker(ticker).history(period=period)
                if not stock.empty and 'Close' in stock.columns:
                    # Zeitzonen-Offsets entfernen und als reine Kalendertage formatieren
                    date_idx = pd.to_datetime(stock.index.strftime('%Y-%m-%d'))
                    data[f"{name}_Open"] = pd.Series(stock['Open'].values, index=date_idx)
                    data[f"{name}_Close"] = pd.Series(stock['Close'].values, index=date_idx)
                    logging.info(f"Erfolgreich geladen: {name} ({ticker})")
            except Exception as e:
                logging.warning(f"Fehler beim Laden von {name} ({ticker}): {e}")
            
        if not data:
            raise ValueError("Keine Aktiendaten konnten abgerufen werden.")

        # Zu einem sauberen DataFrame zusammenführen
        df = pd.DataFrame(data).dropna()
        df.index.name = "Date"
        
        output_path = RAW_DATA_DIR / "real_stock_prices.csv"
        df.to_csv(output_path)
        logging.info(f"Aktienkurse ({len(df)} Handelstage) erfolgreich gespeichert unter {output_path}")
        return df

if __name__ == "__main__":
    fetcher = StockDataFetcher()
    fetcher.fetch_stock_prices()
