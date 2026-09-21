import logging
import duckdb
import pandas as pd
import yfinance as yf
import itertools
from pathlib import Path
from statsmodels.tsa.stattools import coint

from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.features.weather_veto import WeatherForecastVetoEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DUCKDB_PATH = Path("data/trading_bot.duckdb")

TOP_10_TICKERS = [
    "RWE.DE", "ENGI.PA", "EDP.LS", "VER.VI", "IBE.MC",
    "ENEL.MI", "ORSTED.CO", "SSE.L", "DRX.L", "FORTUM.HE"
]
EU_GAS_TICKER = "TTF=F"

COINT_THRESHOLD = 0.05
FUNDAMENTAL_VETO_Z = 1.5

def run_hourly_pipeline():
    logger.info("⏱️ Starting Hourly 3-Subsystem Execution Pipeline...")
    
    all_tickers = TOP_10_TICKERS + [EU_GAS_TICKER]
    try:
        df_raw = yf.download(all_tickers, period="30d", interval="1h")["Close"]
        df_data = df_raw.ffill().bfill()
    except Exception as e:
        logger.error(f"❌ Failed to fetch live market data: {e}")
        return

    # Subsystem 2: EU Clean Spark Spread
    css_engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.35)
    df_power = df_data[["RWE.DE", "ENGI.PA"]].mean(axis=1).to_frame(name="price")
    
    if EU_GAS_TICKER in df_data.columns:
        df_gas = df_data[[EU_GAS_TICKER]].rename(columns={EU_GAS_TICKER: "price"})
    else:
        df_gas = df_data[["RWE.DE"]].rename(columns={"RWE.DE": "price"})

    pl_css = css_engine.compute_features(df_power=df_power, df_gas=df_gas)
    df_css = pl_css.to_pandas().set_index("timestamp") if not pl_css.is_empty() else pd.DataFrame()

    latest_css_z = float(df_css["css_zscore"].iloc[-1]) if not df_css.empty else 0.0

    # Subsystem 3: Pair Weather Engine
    weather_engine = WeatherForecastVetoEngine(threshold_delta_z=1.8)

    valid_tickers = [t for t in TOP_10_TICKERS if t in df_data.columns]
    pair_combinations = list(itertools.combinations(valid_tickers, 2))
    
    records = []
    timestamp_str = str(df_data.index[-1].strftime("%Y-%m-%d %H:%M:%S"))

    for stock_a, stock_b in pair_combinations:
        s1 = df_data[stock_a].dropna()
        s2 = df_data[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < 168:
            continue
            
        s1, s2 = s1.loc[common_idx], s2.loc[common_idx]

        # Cointegration p-value berechnen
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

        # Signal-Evaluierung
        raw_signal = "HOLD"
        # Nur wenn kointegriert (p < 0.05) UND Z-Score Ausreißervorliegt
        if p_val < COINT_THRESHOLD:
            if latest_z <= -2.2:
                raw_signal = "BUY_PAIR"
            elif latest_z >= 2.2:
                raw_signal = "SELL_PAIR"

        veto_active = False
        veto_reason = "NONE"

        if raw_signal != "HOLD":
            # 1. Subsystem 2: Spark Spread Veto
            if raw_signal == "BUY_PAIR" and latest_css_z <= -FUNDAMENTAL_VETO_Z:
                veto_active = True
                veto_reason = f"EU CSS Stress (Z={latest_css_z:.2f})"
            elif raw_signal == "SELL_PAIR" and latest_css_z >= FUNDAMENTAL_VETO_Z:
                veto_active = True
                veto_reason = f"EU CSS Peak (Z={latest_css_z:.2f})"

            # 2. Subsystem 3: Weather Veto
            if not veto_active:
                w_veto, delta_z_w, w_reason = weather_engine.evaluate_pair_veto(stock_a, stock_b, raw_signal)
                if w_veto:
                    veto_active = True
                    veto_reason = w_reason

        final_signal = raw_signal if not veto_active else "VETOED"

        records.append((
            timestamp_str,
            f"{stock_a}/{stock_b}",
            p1_latest,
            p2_latest,
            round(p_val, 4), # Beta Spalte nutzen wir für den p-Value zur Tranparenz
            round(latest_z, 2),
            final_signal,
            veto_active,
            veto_reason
        ))

    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(DUCKDB_PATH))
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS hourly_signals (
            timestamp VARCHAR,
            pair VARCHAR,
            target_price DOUBLE,
            hedge_price DOUBLE,
            beta DOUBLE,
            z_score DOUBLE,
            signal VARCHAR,
            veto_active BOOLEAN,
            veto_reason VARCHAR
        );
    """)
    
    if records:
        # Idempotenz: Alte Einträge für diesen Timestamp vor dem Schreiben löschen
        conn.execute("DELETE FROM hourly_signals WHERE timestamp = ?", [timestamp_str])
        
        conn.executemany("""
            INSERT INTO hourly_signals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, records)
        
        active_signals = [r for r in records if r[6] not in ["HOLD", "VETOED"]]
        logger.info(f"✅ Executed hourly run: {len(records)} pairs logged to DuckDB. Active trade signals: {len(active_signals)}")
    else:
        logger.info("ℹ️ Executed hourly run: No pair data processed.")

    conn.close()

if __name__ == "__main__":
    run_hourly_pipeline()
