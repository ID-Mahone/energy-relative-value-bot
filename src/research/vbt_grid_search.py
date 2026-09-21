import logging
import sqlite3
import itertools
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.features.exposure_matrix import UTILITY_EXPOSURE
from src.data_fetchers.multi_region_weather import apply_turbine_power_curve

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DB_PATH = Path("data/energy_bot_backtest.db") if Path("data").exists() else Path("/app/data/energy_bot_backtest.db")
CACHE_DIR = Path("data/cache") if Path("data").exists() else Path("/app/data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MARKET_CACHE_FILE = CACHE_DIR / "market_data_720d.parquet"
WEATHER_CACHE_FILE = CACHE_DIR / "weather_zscores_720d.parquet"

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

EU_GAS_TICKER = "TTF=F"

FEE_PER_ORDER = 1.25       # 1.25 EUR min commission per leg
SLIPPAGE_BPS = 0.0002      # 2 bps slippage per trade entry/exit
FUNDAMENTAL_VETO_Z = 1.5   # Subsystem 2 EU CSS Veto Threshold
WEATHER_VETO_Z = 1.5       # Subsystem 3 Weather Veto Threshold


def load_market_data_cached() -> pd.DataFrame:
    if MARKET_CACHE_FILE.exists():
        try:
            df = pd.read_parquet(MARKET_CACHE_FILE)
            df.index = pd.to_datetime(df.index, utc=True)
            return df
        except Exception as e:
            logger.warning(f"⚠️ Cache read error ({e}), re-downloading...")

    all_tickers = TOP_10_TICKERS + [EU_GAS_TICKER]
    try:
        df_raw = yf.download(all_tickers, period="720d", interval="1h")["Close"]
        df_data = df_raw.ffill().bfill()
        df_data.index = pd.to_datetime(df_data.index, utc=True)
        df_data.to_parquet(MARKET_CACHE_FILE)
        return df_data
    except Exception as e:
        logger.error(f"❌ Failed to fetch market dataset: {e}")
        return pd.DataFrame()


def fetch_historical_weather_archive(start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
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

    try:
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

        return cluster_results
    except Exception as e:
        logger.error(f"❌ Failed to fetch weather archive: {e}")
        return {}


def load_weather_zscores_cached(df_data: pd.DataFrame) -> pd.DataFrame:
    if WEATHER_CACHE_FILE.exists():
        try:
            df_w = pd.read_parquet(WEATHER_CACHE_FILE)
            df_w.index = pd.to_datetime(df_w.index, utc=True)
            return df_w
        except Exception as e:
            logger.warning(f"⚠️ Weather cache read error ({e}), re-calculating...")

    start_str = str(df_data.index[0].strftime("%Y-%m-%d"))
    end_str = str(df_data.index[-1].strftime("%Y-%m-%d"))
    weather_clusters = fetch_historical_weather_archive(start_str, end_str)

    stock_zscores = {}
    for ticker, exp in UTILITY_EXPOSURE.items():
        c_df = weather_clusters.get(exp["cluster"])
        if c_df is None or c_df.empty:
            continue

        gen_idx = (
            (c_df["wind_power"] * exp["w_wind"]) +
            (c_df["solar_power"] * exp["w_solar"]) -
            ((c_df["hdd"] / 15.0) * exp["w_hdd"])
        )

        hist_mean = gen_idx.rolling(336, min_periods=168).mean()
        hist_std = gen_idx.rolling(336, min_periods=168).std() + 1e-8
        fwd_mean = gen_idx.iloc[::-1].rolling(48, min_periods=24).mean().iloc[::-1]

        z_series = (fwd_mean - hist_mean) / hist_std
        stock_zscores[ticker] = z_series.fillna(0.0)

    df_weather_z = pd.DataFrame(stock_zscores)
    if not df_weather_z.empty:
        df_weather_z.index = pd.to_datetime(df_weather_z.index, utc=True)
        df_weather_z.to_parquet(WEATHER_CACHE_FILE)

    return df_weather_z


def run_eucss_subsystem_backtest():
    logger.info("🚀 Running Backtest across ALL 45 Pairs...")
    
    df_data = load_market_data_cached()
    if df_data.empty:
        return

    valid_tickers = [t for t in TOP_10_TICKERS if t in df_data.columns and df_data[t].dropna().shape[0] > 200]
    
    # ALL 45 PAIRS IN UNIVERSE (NO COINTEGRATION PRE-FILTERING)
    pair_combinations = list(itertools.combinations(valid_tickers, 2))

    # --- SUBSYSTEM 2 SETUP ---
    css_engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.35)
    df_power = df_data[["RWE.DE", "ENGI.PA"]].mean(axis=1).to_frame(name="price")
    df_gas = df_data[[EU_GAS_TICKER]].rename(columns={EU_GAS_TICKER: "price"}) if EU_GAS_TICKER in df_data.columns else df_data[["RWE.DE"]].rename(columns={"RWE.DE": "price"})

    pl_css = css_engine.compute_features(df_power=df_power, df_gas=df_gas)
    has_eu_css = not pl_css.is_empty()
    if has_eu_css:
        df_css = pl_css.to_pandas().set_index("timestamp")

    # --- SUBSYSTEM 3 SETUP ---
    df_weather_z = load_weather_zscores_cached(df_data)

    capital_per_leg = 2500.0

    for enable_subsystem_3 in [False, True]:
        label = "Subsystem 1+2+3 (With Weather Veto)" if enable_subsystem_3 else "Yesterday Baseline (Subsystem 1+2)"
        all_trades = []
        css_vetoed_count = 0
        weather_vetoed_count = 0

        for stock_a, stock_b in pair_combinations:
            s1 = df_data[stock_a].dropna()
            s2 = df_data[stock_b].dropna()
            common_idx = s1.index.intersection(s2.index)
            s1, s2 = s1.loc[common_idx], s2.loc[common_idx]

            ratio = s1 / s2
            rolling_mean = ratio.rolling(window=168, min_periods=24).mean()
            rolling_std = ratio.rolling(window=168, min_periods=24).std()
            z_score = ((ratio - rolling_mean) / (rolling_std + 1e-8)).fillna(0.0)

            in_position = False
            entry_p1, entry_p2 = 0.0, 0.0
            action = ""

            for ts, z in z_score.items():
                p1 = float(s1.loc[ts])
                p2 = float(s2.loc[ts])

                if not in_position:
                    candidate_action = ""
                    if z <= -2.2:
                        candidate_action = "LONG_PAIR"
                    elif z >= 2.2:
                        candidate_action = "SHORT_PAIR"

                    if candidate_action:
                        veto_triggered = False

                        # Subsystem 2 Check
                        if has_eu_css and ts in df_css.index:
                            css_z = float(df_css.loc[ts, "css_zscore"])
                            if candidate_action == "LONG_PAIR" and css_z <= -FUNDAMENTAL_VETO_Z:
                                veto_triggered = True
                                css_vetoed_count += 1
                            elif candidate_action == "SHORT_PAIR" and css_z >= FUNDAMENTAL_VETO_Z:
                                veto_triggered = True
                                css_vetoed_count += 1

                        # Subsystem 3 Check
                        if not veto_triggered and enable_subsystem_3 and not df_weather_z.empty and ts in df_weather_z.index:
                            z_w_a = float(df_weather_z.loc[ts, stock_a]) if stock_a in df_weather_z.columns else 0.0
                            z_w_b = float(df_weather_z.loc[ts, stock_b]) if stock_b in df_weather_z.columns else 0.0
                            delta_z_w = z_w_a - z_w_b

                            if candidate_action == "LONG_PAIR" and delta_z_w >= WEATHER_VETO_Z:
                                veto_triggered = True
                                weather_vetoed_count += 1
                            elif candidate_action == "SHORT_PAIR" and delta_z_w <= -WEATHER_VETO_Z:
                                veto_triggered = True
                                weather_vetoed_count += 1

                        if veto_triggered:
                            continue

                        in_position = True
                        entry_p1, entry_p2 = p1, p2
                        action = candidate_action

                else:
                    if abs(z) <= 0.2 or abs(z) >= 3.5:
                        if action == "LONG_PAIR":
                            gross_pnl_a = capital_per_leg * ((p1 - entry_p1) / entry_p1)
                            gross_pnl_b = capital_per_leg * ((entry_p2 - p2) / entry_p2)
                        else:
                            gross_pnl_a = capital_per_leg * ((entry_p1 - p1) / entry_p1)
                            gross_pnl_b = capital_per_leg * ((p2 - entry_p2) / entry_p2)

                        gross_pnl = gross_pnl_a + gross_pnl_b
                        total_commissions = 4 * FEE_PER_ORDER
                        total_slippage = (capital_per_leg * 4) * SLIPPAGE_BPS
                        net_pnl = gross_pnl - (total_commissions + total_slippage)

                        all_trades.append({
                            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                            "stock": f"{stock_a}/{stock_b}",
                            "action": f"CLOSE_{action}",
                            "allocated_capital": capital_per_leg * 2,
                            "stress_score": round(abs(z) / 3.5, 2),
                            "pnl": round(net_pnl, 2)
                        })
                        in_position = False

        df_trades = pd.DataFrame(all_trades)
        if not df_trades.empty:
            df_trades = df_trades.sort_values("timestamp").reset_index(drop=True)

        if not enable_subsystem_3 and not df_trades.empty:
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(DB_PATH)
            df_trades.to_sql("backtest_orders", conn, if_exists="replace", index=False)
            conn.close()

        print("\n" + "="*70)
        print(f" 🔬 REPORT: {label}")
        print("="*70)
        if not df_trades.empty:
            wins = df_trades[df_trades["pnl"] > 0]
            losses = df_trades[df_trades["pnl"] < 0]
            total_pnl = df_trades["pnl"].sum()
            win_rate = (len(wins) / len(df_trades)) * 100
            win_loss_ratio = (wins["pnl"].mean() / abs(losses["pnl"].mean())) if len(losses) > 0 else 0.0
            expectancy = total_pnl / len(df_trades)
            net_return_pct = (total_pnl / 10000.0) * 100

            print(f" Total Universe Tickers   : {len(valid_tickers)}")
            print(f" Active Pairs Traded      : {len(pair_combinations)}")
            print(f" Subsystem 2 CSS Vetoed   : {css_vetoed_count} Trades Blocked 🛡️")
            print(f" Subsystem 3 Weather Vetoed : {weather_vetoed_count} Trades Blocked 🌦️")
            print(f" Total Executed Trades    : {len(df_trades)}")
            print(f" Winning Trades (Net)     : {len(wins)} ({win_rate:.2f}%)")
            print(f" Losing Trades (Net)      : {len(losses)} ({100 - win_rate:.2f}%)")
            print(f" Win / Loss Ratio         : {win_loss_ratio:.2f}x")
            print(f" Avg. Net Profit / Win    : +{wins['pnl'].mean():.2f} EUR")
            print(f" Avg. Net Loss / Trade    : {losses['pnl'].mean():.2f} EUR")
            print(f" Expectancy per Trade     : +{expectancy:.2f} EUR")
            print(f" TOTAL NET PnL (Clean)    : +{total_pnl:.2f} EUR")
            print(f" Portfolio Return (10k)   : +{net_return_pct:.2f}%")
        else:
            print(" ⚠️ No trades triggered.")
        print("="*70 + "\n")

if __name__ == "__main__":
    run_eucss_subsystem_backtest()
