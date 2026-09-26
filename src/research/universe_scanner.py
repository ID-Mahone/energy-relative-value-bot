"""Universe scanner: hourly OLS + ADF cointegration screen of EUR utility pairs.

Diagnostic tool only (no trading decisions). Uses the shared loader, OLS
residual and OU half-life implementations.
"""

from __future__ import annotations

import itertools
import logging
import math

import pandas as pd
from statsmodels.tsa.stattools import adfuller

from src.config import TOP_EU_TICKERS
from src.data_fetchers.market_data import MarketDataError, download_hourly_ohlc
from src.features.half_life import estimate_ou_half_life
from src.features.pair_signals import ols_log_spread

logger = logging.getLogger(__name__)

MIN_SCAN_BARS: int = 300


class UniverseScanner:
    """Scans a basket of equities for cointegrated pairs using hourly OLS and ADF tests."""

    def __init__(self, tickers: list[str], days_back: int = 180) -> None:
        self.tickers = tickers
        self.days_back = days_back

    def run_scan(self) -> pd.DataFrame:
        """Return one row per pair, sorted by ADF p-value (half-life in bars)."""
        logger.info("Fetching 1h data for %d tickers over %d days...", len(self.tickers), self.days_back)
        end_dt = pd.Timestamp.now(tz="UTC")
        try:
            ohlc = download_hourly_ohlc(self.tickers, start=end_dt - pd.Timedelta(days=self.days_back), end=end_dt)
        except MarketDataError as exc:
            logger.error("No hourly data fetched from Yahoo Finance: %s", exc)
            return pd.DataFrame()

        df_all = ohlc.close.dropna(axis=1, how="all")
        results: list[dict[str, object]] = []
        for target, hedge in itertools.combinations(df_all.columns, 2):
            if len(df_all) < MIN_SCAN_BARS:
                continue
            spread, beta, _alpha = ols_log_spread(df_all[target], df_all[hedge])
            try:
                adf_stat, p_value = adfuller(spread, maxlag=2, autolag="AIC")[:2]
            except (ValueError, ArithmeticError) as exc:
                logger.warning("ADF failed for %s/%s: %s", target, hedge, exc)
                adf_stat, p_value = 0.0, 1.0
            half_life = estimate_ou_half_life(spread)
            results.append({
                "Target": target, "Hedge": hedge, "Beta": round(beta, 3),
                "ADF_Stat": round(float(adf_stat), 2), "p_value": round(float(p_value), 4),
                "Half_Life_Bars": round(half_life, 1) if not math.isnan(half_life) else None,
                "Spread_Std": round(float(spread.std()), 4),
            })
        df_res = pd.DataFrame(results)
        return df_res.sort_values("p_value").reset_index(drop=True) if not df_res.empty else df_res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    report = UniverseScanner(tickers=TOP_EU_TICKERS, days_back=180).run_scan()
    print("\n" + "=" * 73)
    print(" 🌍 EU UTILITIES 1-HOUR COINTEGRATION LEADERBOARD (EUR universe)")
    print("=" * 73)
    if not report.empty:
        report["Cointegrated"] = report["p_value"].apply(lambda x: "✅" if x <= 0.05 else "❌")
        print(report.head(10).to_string(index=False))
    else:
        print("No data available.")
    print("=" * 73 + "\n")
