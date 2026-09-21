import logging
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import itertools
from datetime import datetime, timezone
from pathlib import Path
from statsmodels.tsa.stattools import coint
import warnings

warnings.filterwarnings("ignore")

from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.features.exposure_matrix import UTILITY_EXPOSURE
from src.data_fetchers.multi_region_weather import apply_turbine_power_curve

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

CLUSTERS = {
    "NORTH_SEA": {"lat": 54.0, "lon": 7.0},
    "IBERIA": {"lat": 40.0, "lon": -4.0},
    "FRANCE_CENTRAL": {"lat": 48.8, "lon": 2.33},
    "NORDICS_ALPS": {"lat": 60.0, "lon": 10.0}
}

TOP_10_TICKERS = [
    "RWE.DE", "ENGI.PA", "EDP.LS", "VER.VI", "IBE.MC",
    "ENEL.MI", "ORSTED.CO", "SSE.L", "DRX.L", "FORTUM.HE"
]
GAS_TICKER = "TTF=F"

CAPITAL_PER_LEG = 2500.0
COMMISSION_PER_TRADE = 2.50
SLIPPAGE_BPS = 0.0002

def fetch_historical_weather_archive(start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    """Downloads full 3-year historical hourly weather for all 4 clusters in ONE batch call."""
    logger.info("📥 Downloading historical weather archive (2023–2026) from Open-Meteo...")
    
    lats = [c["lat"] for c in CLUSTERS.values()]
    lons = [c["lon"] for c in CLUSTERS.values()]
    cluster_names = list(CLUSTERS.keys())

    params = {
        "latitude": lats,
        "longitude": lons,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ["wind_speed_100m", "shortwave_radiation", "temperature_2m"],
        "timezone": "UTC"
    }

    res = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
    res.raise_for_status()
    data_list = res.json()
    if not isinstance(data_list, list):
        data_list = [data_list]

    cluster_results = {}
    for idx, data in enumerate(data_list):
        c_name = cluster_names[idx]
        hourly = data["hourly"]
        
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(hourly["time"], utc=True),
            "wind_100m": hourly["wind_speed_100m"],
            "solar": hourly["shortwave_radiation"],
            "temp_2m": hourly["temperature_2m"]
        }).set_index("timestamp")

        df["wind_power"] = apply_turbine_power_curve(df["wind_100m"].values)
        df["solar_power"] = (df["solar"] / 1000.0).clip(lower=0.0, upper=1.0)
        df["hdd"] = (18.0 - df["temp_2m"]).clip(lower=0.0)

        cluster_results[c_name] = df

    logger.info("✅ Historical weather archive downloaded successfully.")
    return cluster_results

def compute_utility_vectorized_weather_zscores(weather_clusters: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Computes vectorized historical Weather Z-Scores for all 10 utility stocks."""
    logger.info("⚡ Computing vectorized historical Weather Z-Scores...")
    stock_zscores = {}

    for ticker, exp in UTILITY_EXPOSURE.items():
        c_df = weather_clusters.get(exp["cluster"])
        if c_df is None or c_df.empty:
            continue

        # Physical Generation/Demand Index
        gen_idx = (
            (c_df["wind_power"] * exp["w_wind"]) +
            (c_df["solar_power"] * exp["w_solar"]) -
            ((c_df["hdd"] / 15.0) * exp["w_hdd"])
        )

        # 14-Day Historical Baseline (336 hours)
        hist_mean = gen_idx.rolling(336, min_periods=168).mean()
        hist_std = gen_idx.rolling(336, min_periods=168).std() + 1e-8

        # Forward 48-Hour Mean
        fwd_mean = gen_idx.iloc[::-1].rolling(48, min_periods=24).mean().iloc[::-1]

        z_series = (fwd_mean - hist_mean) / hist_std
        stock_zscores[ticker] = z_series.fillna(0.0)

    return pd.DataFrame(stock_zscores)

def run_comparative_backtest():
    # 1. Load Market Prices
    all_tickers = TOP_10_TICKERS + [GAS_TICKER]
    df_raw = yf.download(all_tickers, period="729d", interval="1h")["Close"].dropna(how="all").ffill().bfill()
    df_raw.index = pd.to_datetime(df_raw.index, utc=True)

    start_date_str = str(df_raw.index[0].strftime("%Y-%m-%d"))
    end_date_str = str(df_raw.index[-1].strftime("%Y-%m-%d"))

    # 2. Load Historical Weather & Vectorized Z-Scores
    weather_clusters = fetch_historical_weather_archive(start_date_str, end_date_str)
    df_weather_z = compute_utility_vectorized_weather_zscores(weather_clusters)

    # 3. Compute Subsystem 2 Spark Spread
    css_engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.35)
    df_power = df_raw[["RWE.DE", "ENGI.PA"]].mean(axis=1).to_frame(name="price")
    df_gas = df_raw[[GAS_TICKER]].rename(columns={GAS_TICKER: "price"}) if GAS_TICKER in df_raw.columns else df_power

    pl_css = css_engine.compute_features(df_power=df_power, df_gas=df_gas)
    df_css = pl_css.to_pandas().set_index("timestamp") if not pl_css.is_empty() else pd.DataFrame()
    df_css.index = pd.to_datetime(df_css.index, utc=True)

    # 4. Run Comparative Simulation
    valid_tickers = [t for t in TOP_10_TICKERS if t in df_raw.columns]
    pair_combinations = list(itertools.combinations(valid_tickers, 2))

    for use_weather_veto in [False, True]:
        model_name = "Subsystem 1+2+3 (Full Model with Weather Veto)" if use_weather_veto else "Subsystem 1+2 (Base Model: StatArb + CSS)"
        trade_records = []
        vetoed_count = 0

        for stock_a, stock_b in pair_combinations:
            s1 = df_raw[stock_a].dropna()
            s2 = df_raw[stock_b].dropna()
            
            common_idx = s1.index.intersection(s2.index)
            if len(common_idx) < 1000:
                continue
                
            s1, s2 = s1.loc[common_idx], s2.loc[common_idx]

            try:
                _, p_val, _ = coint(s1, s2)
            except Exception:
                continue

            if p_val >= 0.05:
                continue

            ratio = s1 / s2
            rolling_mean = ratio.rolling(168, min_periods=48).mean()
            rolling_std = ratio.rolling(168, min_periods=48).std()
            z_series = ((ratio - rolling_mean) / (rolling_std + 1e-8)).fillna(0.0)

            in_position = False
            pos_type = None
            entry_idx = 0
            entry_ratio = 0.0
            entry_time = None

            for i in range(168, len(z_series)):
                t = z_series.index[i]
                z = z_series.iloc[i]
                r = ratio.iloc[i]

                if in_position:
                    holding_hours = i - entry_idx
                    exit_signal = False

                    if pos_type == "BUY_PAIR" and (z >= -0.2 or z <= -3.5 or holding_hours >= 168):
                        exit_signal = True
                    elif pos_type == "SELL_PAIR" and (z <= 0.2 or z >= 3.5 or holding_hours >= 168):
                        exit_signal = True

                    if exit_signal:
                        rel_return = (r - entry_ratio) / entry_ratio if pos_type == "BUY_PAIR" else (entry_ratio - r) / entry_ratio
                        gross_pnl = rel_return * (CAPITAL_PER_LEG * 2)
                        net_pnl = gross_pnl - COMMISSION_PER_TRADE - ((CAPITAL_PER_LEG * 2) * SLIPPAGE_BPS)

                        trade_records.append({
                            "timestamp": str(entry_time),
                            "pair": f"{stock_a}/{stock_b}",
                            "action": pos_type,
                            "pnl": round(net_pnl, 2),
                            "holding_hours": holding_hours
                        })
                        in_position = False
                        pos_type = None

                elif not in_position and abs(z) >= 2.2:
                    raw_signal = "BUY_PAIR" if z <= -2.2 else "SELL_PAIR"
                    css_z = df_css.loc[t, "css_zscore"] if t in df_css.index else 0.0
                    veto_active = False

                    # Subsystem 2: CSS Check
                    if raw_signal == "BUY_PAIR" and css_z <= -1.5:
                        veto_active = True
                    elif raw_signal == "SELL_PAIR" and css_z >= 1.5:
                        veto_active = True

                    # Subsystem 3: Real Historical Weather Check
                    if not veto_active and use_weather_veto:
                        z_w_a = df_weather_z.loc[t, stock_a] if (t in df_weather_z.index and stock_a in df_weather_z.columns) else 0.0
                        z_w_b = df_weather_z.loc[t, stock_b] if (t in df_weather_z.index and stock_b in df_weather_z.columns) else 0.0
                        delta_z_w = float(z_w_a - z_w_b)

                        if raw_signal == "BUY_PAIR" and delta_z_w >= 1.8:
                            veto_active = True
                            vetoed_count += 1
                        elif raw_signal == "SELL_PAIR" and delta_z_w <= -1.8:
                            veto_active = True
                            vetoed_count += 1

                    if not veto_active:
                        in_position = True
                        pos_type = raw_signal
                        entry_idx = i
                        entry_ratio = r
                        entry_time = t

        df_executed = pd.DataFrame(trade_records)

        # Performance Output
        total_trades = len(df_executed)
        wins = df_executed[df_executed["pnl"] > 0]
        losses = df_executed[df_executed["pnl"] < 0]

        win_rate = (len(wins) / total_trades * 100) if total_trades > 0 else 0.0
        total_pnl = df_executed["pnl"].sum() if not df_executed.empty else 0.0
        expectancy = (total_pnl / total_trades) if total_trades > 0 else 0.0

        gross_profit = wins["pnl"].sum() if not wins.empty else 0.0
        gross_loss = abs(losses["pnl"].sum()) if not losses.empty else 1.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 0.0

        cum_pnl = df_executed["pnl"].cumsum() + 10000.0
        peak = cum_pnl.cummax()
        drawdown = (cum_pnl - peak) / peak
        max_drawdown = drawdown.min() * 100 if not drawdown.empty else 0.0

        daily_pnls = df_executed.copy()
        daily_pnls["dt"] = pd.to_datetime(daily_pnls["timestamp"], utc=True)
        daily_resampled = daily_pnls.set_index("dt").resample("D")["pnl"].sum()
        std_pnl = daily_resampled.std()
        sharpe_ratio = (daily_resampled.mean() / std_pnl * np.sqrt(365)) if std_pnl > 0 else 0.0

        print("\n" + "="*80)
        print(f"📊 REPORT: {model_name}")
        print("="*80)
        print(f"Vetoed Trades by Weather             : {vetoed_count}")
        print(f"Ausgefuehrte Trades                 : {total_trades}")
        print(f"Win Rate                             : {win_rate:.2f}%")
        print(f"Expectancy (Erwartungswert / Trade) : {expectancy:+.2f} EUR")
        print(f"Profit Factor                        : {profit_factor:.2f}")
        print(f"Max Drawdown                         : {max_drawdown:.2f}%")
        print(f"Annualized Sharpe Ratio              : {sharpe_ratio:.2f}")
        print(f"Gesamtrendite (Return)               : +{(total_pnl/10000.0)*100:.2f}% (+{total_pnl:,.2f} EUR)")
        print("="*80 + "\n")

if __name__ == "__main__":
    run_comparative_backtest()
