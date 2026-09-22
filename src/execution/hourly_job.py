import logging
import duckdb
import pandas as pd
import numpy as np
import yfinance as yf
import itertools
from pathlib import Path
from statsmodels.tsa.stattools import coint

from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.features.weather_veto import WeatherForecastVetoEngine
from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher
from src.notifications.alert_service import AlertService

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DUCKDB_PATH = Path("data/trading_bot.duckdb")

TOP_EU_TICKERS = [
    "RWE.DE", "ENGI.PA", "EDP.LS", "VER.VI", "IBE.MC",
    "ENEL.MI", "FORTUM.HE"
]
EU_GAS_TICKER = "TTF=F"

COINT_THRESHOLD = 0.05
Z_ENTRY = 2.4
Z_EXIT = 0.5
HARD_STOP_LOSS_Z = 3.8
MAX_HOLDING_PERIOD_HOURS = 48
MAX_CONCURRENT_PAIRS = 3
FUNDAMENTAL_VETO_Z = 1.5
MAX_ALLOWED_SPREAD_BPS = 0.0008

def corwin_schultz_spread(high: pd.Series, low: pd.Series) -> float:
    """
    Schätzt den effektiven Bid-Ask-Spread aus OHLC-Daten (Corwin & Schultz, 2012).
    Nutzt 2 aufeinanderfolgende Bars, um Volatilität von Spread zu trennen.
    """
    if len(high) < 2 or len(low) < 2:
        return 0.0005 # Fallback 5 bps

    # Vermeide Division durch Null oder log(<=0)
    high = high.clip(lower=1e-8)
    low = low.clip(lower=1e-8)

    log_hl = (np.log(high / low)) ** 2
    beta = log_hl + log_hl.shift(1)
    
    high2 = high.rolling(2).max()
    low2 = low.rolling(2).min()
    gamma = (np.log(high2 / low2)) ** 2
    
    # Mathematische Absicherung für Term unter der Wurzel
    term1 = np.clip(2 * beta, 0, None)
    term2 = np.clip(gamma / (3 - 2 * np.sqrt(2)), 0, None)
    
    alpha = (
        (np.sqrt(term1) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2))
        - np.sqrt(term2)
    )
    
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    spread_series = spread.clip(lower=0.0).fillna(0.0005)
    
    return float(spread_series.iloc[-1])

def run_hourly_pipeline():
    logger.info("⏱️ Starting Phase 3 Execution Pipeline (Corwin-Schultz Spread Guard)...")
    alerter = AlertService()
    
    all_tickers = TOP_EU_TICKERS + [EU_GAS_TICKER]
    end_dt = pd.Timestamp.now(tz="UTC")
    start_dt = end_dt - pd.Timedelta(days=30)

    try:
        df_raw = yf.download(all_tickers, start=start_dt, end=end_dt, interval="1h", progress=False)
        df_close = df_raw["Close"].ffill().dropna()
        df_high = df_raw["High"].ffill().dropna() if "High" in df_raw else df_close
        df_low = df_raw["Low"].ffill().dropna() if "Low" in df_raw else df_close
    except Exception as e:
        logger.error(f"❌ Failed to fetch market data: {e}")
        return

    try:
        entsoe_fetcher = CachedEntsoeFetcher()
        df_power = entsoe_fetcher.fetch_day_ahead(start_dt, end_dt)
    except Exception as e:
        logger.error(f"❌ ENTSO-E Fetch Failed: {e}")
        df_power = pd.DataFrame(columns=["price"])

    if EU_GAS_TICKER in df_close.columns:
        df_gas = df_close[[EU_GAS_TICKER]].rename(columns={EU_GAS_TICKER: "price"})
    else:
        df_gas = pd.DataFrame(columns=["price"])

    css_engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.35)
    pl_css = css_engine.compute_features(df_power=df_power, df_gas=df_gas)
    df_css = pl_css.to_pandas().set_index("timestamp") if not pl_css.is_empty() else pd.DataFrame()
    latest_css_z = float(df_css["css_zscore"].iloc[-1]) if not df_css.empty else 0.0

    weather_engine = WeatherForecastVetoEngine(threshold_delta_z=1.8)

    valid_tickers = [t for t in TOP_EU_TICKERS if t in df_close.columns]
    pair_combinations = list(itertools.combinations(valid_tickers, 2))
    
    records = []
    timestamp_str = str(df_close.index[-1].strftime("%Y-%m-%d %H:%M:%S"))
    active_pair_count = 0

    for stock_a, stock_b in pair_combinations:
        s1 = df_close[stock_a]
        s2 = df_close[stock_b]
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < 168:
            continue
            
        s1, s2 = s1.loc[common_idx], s2.loc[common_idx]

        try:
            _, p_val, _ = coint(s1, s2)
        except Exception:
            p_val = 1.0

        ratio = s1 / s2
        rolling_mean = ratio.rolling(168, min_periods=24).mean()
        rolling_std = ratio.rolling(168, min_periods=24).std()
        z_score_series = ((ratio - rolling_mean) / (rolling_std + 1e-8)).fillna(0.0)
        
        latest_z = float(z_score_series.iloc[-1])
        p1_latest = float(s1.iloc[-1])
        p2_latest = float(s2.iloc[-1])

        # PHASE 3: Dynamischer Corwin-Schultz Spread Estimator + Floor (5 bps)
        spread_a = max(corwin_schultz_spread(df_high[stock_a].loc[common_idx], df_low[stock_a].loc[common_idx]), 0.0005)
        spread_b = max(corwin_schultz_spread(df_high[stock_b].loc[common_idx], df_low[stock_b].loc[common_idx]), 0.0005)
        est_pair_spread = (spread_a + spread_b) / 2.0

        raw_signal = "HOLD"
        if p_val < COINT_THRESHOLD:
            if abs(latest_z) >= HARD_STOP_LOSS_Z:
                raw_signal = "HARD_STOP_RISK"
            elif latest_z <= -Z_ENTRY:
                raw_signal = "BUY_PAIR"
            elif latest_z >= Z_ENTRY:
                raw_signal = "SELL_PAIR"

        veto_active = False
        veto_reason = "NONE"

        if raw_signal in ["BUY_PAIR", "SELL_PAIR"]:
            if est_pair_spread > MAX_ALLOWED_SPREAD_BPS:
                veto_active = True
                veto_reason = f"Spread Guard ({est_pair_spread*10000:.1f} bps > 8 bps)"
            elif active_pair_count >= MAX_CONCURRENT_PAIRS:
                veto_active = True
                veto_reason = f"Max Concurrent Pairs Reached ({MAX_CONCURRENT_PAIRS})"
            elif df_css.empty:
                veto_active = True
                veto_reason = "CSS Data Missing (ENTSO-E API Down)"
            elif raw_signal == "BUY_PAIR" and latest_css_z <= -FUNDAMENTAL_VETO_Z:
                veto_active = True
                veto_reason = f"EU CSS Stress (Z={latest_css_z:.2f})"
            elif raw_signal == "SELL_PAIR" and latest_css_z >= FUNDAMENTAL_VETO_Z:
                veto_active = True
                veto_reason = f"EU CSS Peak (Z={latest_css_z:.2f})"

            if not veto_active:
                w_veto, delta_z_w, w_reason = weather_engine.evaluate_pair_veto(stock_a, stock_b, raw_signal)
                if w_veto:
                    veto_active = True
                    veto_reason = w_reason

        final_signal = raw_signal if not veto_active else "VETOED"
        if final_signal in ["BUY_PAIR", "SELL_PAIR"]:
            active_pair_count += 1

        records.append((
            timestamp_str, f"{stock_a}/{stock_b}", p1_latest, p2_latest, 
            round(p_val, 4), round(latest_z, 2), final_signal, veto_active, veto_reason
        ))

    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(DUCKDB_PATH))
    
    if records:
        conn.execute("DELETE FROM hourly_signals WHERE timestamp = ?", [timestamp_str])
        conn.executemany("INSERT INTO hourly_signals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);", records)
        
        active_signals = [r for r in records if r[6] in ["BUY_PAIR", "SELL_PAIR", "HARD_STOP_RISK"]]
        if active_signals:
            body_lines = [f"*Timestamp:* `{timestamp_str}` UTC\n"]
            for r in active_signals:
                pair, _, _, p_val, z, sig, _, _ = r[1:]
                icon = "🟢" if sig == "BUY_PAIR" else "🔴" if sig == "SELL_PAIR" else "⚠️"
                body_lines.append(f"{icon} *{pair}*: `{sig}`")
                body_lines.append(f"└ Z-Score: `{z}` | Co-int p: `{p_val}`\n")
            
            alerter.send_message("LIVE QUANT SIGNALS", "\n".join(body_lines), level="TRADE_OPEN")
            
        logger.info(f"✅ Pipeline run completed. Processed {len(records)} active pair configurations.")
    else:
        logger.info("ℹ️ Executed hourly run: No pairs processed.")

    conn.close()

if __name__ == "__main__":
    run_hourly_pipeline()
