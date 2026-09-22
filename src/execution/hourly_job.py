import logging
import duckdb
import pandas as pd
import yfinance as yf
import itertools
from pathlib import Path
from statsmodels.tsa.stattools import coint

from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.features.weather_veto import WeatherForecastVetoEngine
from src.risk.kill_switch import EmergencyKillSwitch
from src.notifications.alert_service import AlertService

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DUCKDB_PATH = Path("data/trading_bot.duckdb")

TOP_10_TICKERS = [
    "RWE.DE", "ENGI.PA", "EDP.LS", "VER.VI", "IBE.MC",
    "ENEL.MI", "ORSTED.CO", "SSE.L", "DRX.L", "FORTUM.HE"
]
EU_GAS_TICKER = "TTF=F"

# OUT-OF-SAMPLE VALIDATED PARAMETERS
COINT_THRESHOLD = 0.05
Z_ENTRY = 2.4
Z_EXIT = 0.5
HARD_STOP_LOSS_Z = 3.8
MAX_HOLDING_PERIOD_HOURS = 48
MAX_CONCURRENT_PAIRS = 3
FUNDAMENTAL_VETO_Z = 1.5
MAX_ALLOWED_SPREAD_BPS = 0.0008

def run_hourly_pipeline():
    logger.info("⏱️ Starting Execution Pipeline...")
    alerter = AlertService()

    # 1. Kill Switch Check
    if EmergencyKillSwitch.is_tripped():
        logger.warning("🛑 System is FROZEN. Aborting hourly run.")
        alerter.send_message(
            title="SYSTEM FROZEN",
            body="Der Emergency Kill Switch ist aktiv.\nDie stündliche Signalberechnung wurde abgebrochen.",
            level="ERROR"
        )
        return
    
    all_tickers = TOP_10_TICKERS + [EU_GAS_TICKER]
    try:
        df_raw = yf.download(all_tickers, period="30d", interval="1h", progress=False)
        df_close = df_raw["Close"].ffill().bfill()
        df_high = df_raw["High"].ffill().bfill() if "High" in df_raw else df_close
        df_low = df_raw["Low"].ffill().bfill() if "Low" in df_raw else df_close
    except Exception as e:
        logger.error(f"❌ Failed to fetch market data: {e}")
        return

    # Subsystem 2: EU Clean Spark Spread
    css_engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.35)
    df_power = df_close[["RWE.DE", "ENGI.PA"]].mean(axis=1).to_frame(name="price")
    
    if EU_GAS_TICKER in df_close.columns:
        df_gas = df_close[[EU_GAS_TICKER]].rename(columns={EU_GAS_TICKER: "price"})
    else:
        df_gas = df_close[["RWE.DE"]].rename(columns={"RWE.DE": "price"})

    pl_css = css_engine.compute_features(df_power=df_power, df_gas=df_gas)
    df_css = pl_css.to_pandas().set_index("timestamp") if not pl_css.is_empty() else pd.DataFrame()
    latest_css_z = float(df_css["css_zscore"].iloc[-1]) if not df_css.empty else 0.0

    # Subsystem 3: Weather Engine
    weather_engine = WeatherForecastVetoEngine(threshold_delta_z=1.8)

    valid_tickers = [t for t in TOP_10_TICKERS if t in df_close.columns]
    pair_combinations = list(itertools.combinations(valid_tickers, 2))
    
    records = []
    timestamp_str = str(df_close.index[-1].strftime("%Y-%m-%d %H:%M:%S"))
    active_pair_count = 0

    for stock_a, stock_b in pair_combinations:
        s1 = df_close[stock_a].dropna()
        s2 = df_close[stock_b].dropna()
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

        # Live Spread Estimation
        spread_a = (float(df_high[stock_a].iloc[-1]) - float(df_low[stock_a].iloc[-1])) / p1_latest if stock_a in df_high else 0.0002
        spread_b = (float(df_high[stock_b].iloc[-1]) - float(df_low[stock_b].iloc[-1])) / p2_latest if stock_b in df_high else 0.0002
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

    # DuckDB Logging
    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(DUCKDB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS hourly_signals (
            timestamp VARCHAR, pair VARCHAR, target_price DOUBLE, hedge_price DOUBLE,
            beta DOUBLE, z_score DOUBLE, signal VARCHAR, veto_active BOOLEAN, veto_reason VARCHAR
        );
    """)
    
    if records:
        conn.execute("DELETE FROM hourly_signals WHERE timestamp = ?", [timestamp_str])
        conn.executemany("INSERT INTO hourly_signals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);", records)
        
        # --- TELEGRAM NOTIFICATIONS (Über AlertService) ---
        active_signals = [r for r in records if r[6] in ["BUY_PAIR", "SELL_PAIR", "HARD_STOP_RISK"]]
        
        if active_signals:
            body_lines = [f"*Timestamp:* `{timestamp_str}` UTC\n"]
            for r in active_signals:
                pair, _, _, p_val, z, sig, _, _ = r[1:]
                icon = "🟢" if sig == "BUY_PAIR" else "🔴" if sig == "SELL_PAIR" else "⚠️"
                body_lines.append(f"{icon} *{pair}*: `{sig}`")
                body_lines.append(f"└ Z-Score: `{z}` | Co-int p: `{p_val}`\n")
            
            alerter.send_message(
                title="LIVE QUANT SIGNALS", 
                body="\n".join(body_lines), 
                level="TRADE_OPEN"
            )
            
        logger.info(f"✅ Pipeline run completed. Signals generated: {len(active_signals)}")
    else:
        logger.info("ℹ️ Executed hourly run: No pairs processed.")

    conn.close()

if __name__ == "__main__":
    run_hourly_pipeline()
