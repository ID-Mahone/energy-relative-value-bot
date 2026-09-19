import logging
import itertools
import warnings
import pandas as pd
import numpy as np
import yfinance as yf
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings('ignore')
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class UniverseScanner:
    """Scans a basket of equities for cointegrated pairs using hourly OLS and ADF tests."""

    def __init__(self, tickers: list, days_back: int = 180):
        self.tickers = tickers
        self.days_back = days_back

    def calculate_half_life(self, spread: pd.Series) -> float:
        """Calculates Ornstein-Uhlenbeck half-life in trading hours."""
        spread_lag = spread.shift(1).dropna()
        spread_ret = spread.diff().dropna()
        spread_lag = spread_lag.loc[spread_ret.index]
        
        if len(spread_lag) < 50:
            return np.nan
            
        poly = np.polyfit(spread_lag, spread_ret, 1)
        lam = poly[0]
        
        if lam >= 0:
            return np.nan
            
        return -np.log(2) / lam

    def run_scan(self) -> pd.DataFrame:
        logger.info(f"Fetching 1h data for {len(self.tickers)} tickers over {self.days_back} days...")
        end_dt = pd.Timestamp.now(tz="UTC")
        start_dt = end_dt - pd.Timedelta(days=self.days_back)
        
        df_raw = yf.download(self.tickers, start=start_dt, end=end_dt, interval="1h", progress=False)
        df_all = df_raw["Close"] if "Close" in df_raw.columns else df_raw
        df_all = df_all.dropna(axis=1, how='all').ffill().dropna()

        if df_all.empty:
            logger.error("No hourly data fetched from Yahoo Finance.")
            return pd.DataFrame()

        pairs = list(itertools.combinations(df_all.columns, 2))
        logger.info(f"Scanning {len(pairs)} unique combinations on HOURLY series...")

        results = []

        for target, hedge in pairs:
            target_prices = df_all[target]
            hedge_prices = df_all[hedge]

            if len(target_prices) < 300 or len(hedge_prices) < 300:
                continue

            log_target = np.log(target_prices)
            log_hedge = np.log(hedge_prices)

            beta, alpha = np.polyfit(log_hedge, log_target, 1)
            fair_target = alpha + beta * log_hedge
            spread = log_target - fair_target

            try:
                adf_result = adfuller(spread, maxlag=2, autolag='AIC')
                p_value = adf_result[1]
                adf_stat = adf_result[0]
            except Exception:
                p_value = 1.0
                adf_stat = 0.0

            hl_hours = self.calculate_half_life(spread)

            results.append({
                "Target": target,
                "Hedge": hedge,
                "Beta": round(beta, 3),
                "ADF_Stat": round(adf_stat, 2),
                "p_value": round(p_value, 4),
                "Half_Life_Hours": round(hl_hours, 1) if not np.isnan(hl_hours) else None,
                "Spread_Std": round(spread.std(), 4)
            })

        df_res = pd.DataFrame(results)
        if not df_res.empty:
            df_res = df_res.sort_values("p_value").reset_index(drop=True)
        
        return df_res


if __name__ == "__main__":
    eu_basket = [
        "RWE.DE", "EOAN.DE", "ENGI.PA", "ENEL.MI", 
        "IBE.MC", "ORSTED.CO", "VER.VI", "EDP.LS"
    ]
    
    scanner = UniverseScanner(tickers=eu_basket, days_back=180)
    report = scanner.run_scan()
    
    print("\n=========================================================================")
    print(" 🌍 EU UTILITIES 1-HOUR COINTEGRATION LEADERBOARD")
    print("=========================================================================")
    if not report.empty:
        report['Cointegrated'] = report['p_value'].apply(lambda x: "✅" if x <= 0.05 else "❌")
        print(report.head(10).to_string(index=False))
    else:
        print("No data available.")
    print("=========================================================================\n")
