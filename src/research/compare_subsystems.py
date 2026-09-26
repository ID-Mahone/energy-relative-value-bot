"""Comparative Backtest Engine (Synchronized with Phase 4 Live Reality).
Uses central src/config.py, enforces 48h Time-Stop, 3-Pair Portfolio Cap and the
8-bps Spread Guard, and handles clean co-integration testing on aligned,
non-null series.
"""

import logging
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import itertools
import warnings
from statsmodels.tsa.stattools import coint

warnings.filterwarnings("ignore")

from src.config import (
    TOP_EU_TICKERS, EU_GAS_TICKER, COINT_THRESHOLD, Z_ENTRY, Z_EXIT,
    HARD_STOP_LOSS_Z, MAX_HOLDING_PERIOD_HOURS, MAX_CONCURRENT_PAIRS,
    FUNDAMENTAL_VETO_Z, MAX_ALLOWED_SPREAD_BPS, CAPITAL_PER_LEG, COMMISSION_PER_TRADE
)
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


def corwin_schultz_spread_series(high: pd.Series, low: pd.Series) -> pd.Series:
    high = high.clip(lower=1e-8)
    low = low.clip(lower=1e-8)

    log_hl = (np.log(high / low)) ** 2
    beta = log_hl + log_hl.shift(1)

    high2 = high.rolling(2).max()
    low2 = low.rolling(2).min()
    gamma = (np.log(high2 / low2)) ** 2

    term1 = np.clip(2 * beta, 0, None)
    term2 = np.clip(gamma / (3 - 2 * np.sqrt(2)), 0, None)

    alpha = (
        (np.sqrt(term1) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2))
        - np.sqrt(term2)
    )

    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return spread.clip(lower=0.0005).fillna(0.0005)


def _calculate_half_life(spread: pd.Series) -> float:
    spread_lag = spread.shift(1).dropna()
    spread_delta = spread.diff().dropna()
    common = spread_lag.index.intersection(spread_delta.index)
    spread_lag = spread_lag.loc[common]
    spread_delta = spread_delta.loc[common]

    if len(spread_lag) < 50 or spread_lag.std() < 1e-8:
        return float("nan")

    lam, _ = np.polyfit(spread_lag.values, spread_delta.values, 1)
    if lam >= 0:
        return float("nan")

    return float(-np.log(2) / lam)


def _extract_ohlc_field(df: pd.DataFrame, field: str) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        if field in df.columns.get_level_values(0):
            return df.xs(field, axis=1, level=0)
        if field in df.columns.get_level_values(-1):
            return df.xs(field, axis=1, level=-1)
        raise KeyError(f"Feld '{field}' nicht in MultiIndex-Spalten gefunden.")
    if field in df.columns:
        return df[[field]]
    raise KeyError(f"Feld '{field}' nicht in Spalten gefunden.")


def fetch_historical_weather_archive(start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    logger.info("📥 Downloading historical weather archive from Open-Meteo...")
    lats = [c["lat"] for c in CLUSTERS.values()]
    lons = [c["lon"] for c in CLUSTERS.values()]
    cluster_names = list(CLUSTERS.keys())

    params = {
        "latitude": lats, "longitude": lons,
        "start_date": start_date, "end_date": end_date,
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

        logger.info("✅ Historical weather archive downloaded successfully.")
        return cluster_results
    except Exception as e:
        logger.error(f"❌ Weather fetch failed: {e}")
        return {}


def compute_utility_vectorized_weather_zscores(weather_clusters: dict[str, pd.DataFrame]) -> pd.DataFrame:
    stock_zscores = {}
    for ticker, exp in UTILITY_EXPOSURE.items():
        c_df = weather_clusters.get(exp["cluster"])
        if c_df is None or c_df.empty:
            continue

        gen_idx = (c_df["wind_power"] * exp["w_wind"]) + (c_df["solar_power"] * exp["w_solar"]) - ((c_df["hdd"] / 15.0) * exp["w_hdd"])
        hist_mean = gen_idx.rolling(336, min_periods=168).mean()
        hist_std = gen_idx.rolling(336, min_periods=168).std() + 1e-8
        fwd_mean = gen_idx.iloc[::-1].rolling(48, min_periods=24).mean().iloc[::-1]

        z_series = (fwd_mean - hist_mean) / hist_std
        stock_zscores[ticker] = z_series.fillna(0.0)
    return pd.DataFrame(stock_zscores)


def load_market_and_feature_data() -> dict:
    all_tickers = TOP_EU_TICKERS + [EU_GAS_TICKER]

    logger.info(f"📥 Downloading {len(all_tickers)} Ticker über 729 Tage (1h)...")
    df_raw = yf.download(all_tickers, period="729d", interval="1h", auto_adjust=False, progress=False)

    if df_raw.empty:
        raise RuntimeError("yfinance hat keine Daten zurückgegeben.")

    df_raw_close = _extract_ohlc_field(df_raw, "Close").dropna(how="all").ffill().dropna()
    df_raw_high = _extract_ohlc_field(df_raw, "High").reindex(df_raw_close.index).ffill()
    df_raw_low = _extract_ohlc_field(df_raw, "Low").reindex(df_raw_close.index).ffill()

    if df_raw_close.empty or len(df_raw_close) < 168:
        raise RuntimeError(f"df_raw_close hat nach Bereinigung nur {len(df_raw_close)} Bars.")

    df_raw_close.index = pd.to_datetime(df_raw_close.index, utc=True)
    df_raw_high.index = pd.to_datetime(df_raw_high.index, utc=True)
    df_raw_low.index = pd.to_datetime(df_raw_low.index, utc=True)

    logger.info(
        f"✅ {len(df_raw_close)} saubere Stunden-Bars, "
        f"{df_raw_close.index[0].date()} bis {df_raw_close.index[-1].date()}."
    )

    start_date_str = str(df_raw_close.index[0].strftime("%Y-%m-%d"))
    end_date_str = str(df_raw_close.index[-1].strftime("%Y-%m-%d"))

    weather_clusters = fetch_historical_weather_archive(start_date_str, end_date_str)
    df_weather_z = compute_utility_vectorized_weather_zscores(weather_clusters) if weather_clusters else pd.DataFrame()

    css_engine = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.35)
    df_power = df_raw_close[["RWE.DE", "ENGI.PA"]].mean(axis=1).to_frame(name="price")
    df_gas = df_raw_close[[EU_GAS_TICKER]].rename(columns={EU_GAS_TICKER: "price"}) if EU_GAS_TICKER in df_raw_close.columns else df_power

    pl_css = css_engine.compute_features(df_power=df_power, df_gas=df_gas)
    df_css = pl_css.to_pandas().set_index("timestamp") if not pl_css.is_empty() else pd.DataFrame()
    if not df_css.empty:
        df_css.index = pd.to_datetime(df_css.index, utc=True)

    return {
        "df_close": df_raw_close, "df_high": df_raw_high, "df_low": df_raw_low,
        "df_css": df_css, "df_weather_z": df_weather_z,
    }


def build_pair_matrices(
    df_close: pd.DataFrame, df_high: pd.DataFrame, df_low: pd.DataFrame,
    valid_tickers: list[str], coint_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    pair_combinations = list(itertools.combinations(valid_tickers, 2))
    z_matrix = pd.DataFrame(index=df_close.index)
    ratio_matrix = pd.DataFrame(index=df_close.index)
    spread_matrix = pd.DataFrame(index=df_close.index)
    pair_meta = {}

    for stock_a, stock_b in pair_combinations:
        s1 = df_close[stock_a].dropna()
        s2 = df_close[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < 168:
            continue

        s1_c, s2_c = s1.loc[common_idx], s2.loc[common_idx]

        try:
            _, p_val, _ = coint(s1_c.values, s2_c.values)
        except Exception as e:
            continue

        if p_val >= coint_threshold:
            continue

        pair_id = f"{stock_a}/{stock_b}"
        ratio = s1_c / s2_c
        rolling_mean = ratio.rolling(168, min_periods=24).mean()
        rolling_std = ratio.rolling(168, min_periods=24).std()
        z_series = ((ratio - rolling_mean) / (rolling_std + 1e-8)).fillna(0.0)

        cs_a = corwin_schultz_spread_series(df_high[stock_a].reindex(common_idx), df_low[stock_a].reindex(common_idx))
        cs_b = corwin_schultz_spread_series(df_high[stock_b].reindex(common_idx), df_low[stock_b].reindex(common_idx))
        pair_spread = (cs_a + cs_b) / 2.0

        log_s1, log_s2 = np.log(s1_c), np.log(s2_c)
        hedge_beta, hedge_alpha = np.polyfit(log_s2.values, log_s1.values, 1)
        ols_spread = log_s1 - (hedge_alpha + hedge_beta * log_s2)
        hl_hours = _calculate_half_life(ols_spread)

        z_matrix[pair_id] = z_series
        ratio_matrix[pair_id] = ratio
        spread_matrix[pair_id] = pair_spread
        pair_meta[pair_id] = {
            "stock_a": stock_a, "stock_b": stock_b,
            "coint_p_value": p_val, "half_life_hours": hl_hours,
            "avg_spread_bps": float(pair_spread.mean() * 10000),
        }

    return z_matrix, ratio_matrix, spread_matrix, pair_meta


def simulate_trades(
    timestamps: pd.DatetimeIndex,
    z_matrix: pd.DataFrame,
    ratio_matrix: pd.DataFrame,
    spread_matrix: pd.DataFrame,
    pair_meta: dict,
    valid_pairs: list[str],
    df_css: pd.DataFrame,
    df_weather_z: pd.DataFrame,
    use_weather_veto: bool,
    *,
    z_entry: float,
    z_exit: float,
    hard_stop_loss_z: float,
    max_holding_period_hours: float,
    max_concurrent_pairs: int,
    max_allowed_spread_bps: float,
    fundamental_veto_z: float,
    capital_per_leg: float,
    commission_per_trade: float,
) -> tuple[pd.DataFrame, dict]:
    open_positions: dict[str, dict] = {}
    trade_records = []
    css_vetoed, weather_vetoed, spread_vetoed = 0, 0, 0
    candidate_counts: dict[str, int] = {p: 0 for p in valid_pairs}
    entered_counts: dict[str, int] = {p: 0 for p in valid_pairs}
    lost_priority_counts: dict[str, int] = {p: 0 for p in valid_pairs}
    spread_veto_by_pair: dict[str, int] = {p: 0 for p in valid_pairs}
    css_veto_by_pair: dict[str, int] = {p: 0 for p in valid_pairs}
    weather_veto_by_pair: dict[str, int] = {p: 0 for p in valid_pairs}

    for t in timestamps:
        active_pairs = list(open_positions.keys())
        for pair_id in active_pairs:
            pos = open_positions[pair_id]
            if pair_id not in z_matrix.columns:
                continue

            current_z = z_matrix.loc[t, pair_id]
            current_ratio = ratio_matrix.loc[t, pair_id]

            if pd.isna(current_z) or pd.isna(current_ratio):
                continue

            holding_hours = (t - pos["entry_time"]).total_seconds() / 3600.0

            exit_signal = False
            close_reason = ""

            if pos["action"] == "BUY_PAIR":
                if current_z >= -z_exit:
                    exit_signal, close_reason = True, "REVERSAL"
                elif current_z <= -hard_stop_loss_z:
                    exit_signal, close_reason = True, "HARD_STOP"
            elif pos["action"] == "SELL_PAIR":
                if current_z <= z_exit:
                    exit_signal, close_reason = True, "REVERSAL"
                elif current_z >= hard_stop_loss_z:
                    exit_signal, close_reason = True, "HARD_STOP"

            if not exit_signal and holding_hours >= max_holding_period_hours:
                exit_signal, close_reason = True, "TIME_STOP"

            if exit_signal:
                entry_ratio = pos["entry_ratio"]
                rel_return = (current_ratio - entry_ratio) / entry_ratio if pos["action"] == "BUY_PAIR" else (entry_ratio - current_ratio) / entry_ratio
                gross_pnl = rel_return * (capital_per_leg * 2)

                exit_spread = spread_matrix.loc[t, pair_id] if (pair_id in spread_matrix.columns and not pd.isna(spread_matrix.loc[t, pair_id])) else 0.0005
                total_spread_cost = (pos["entry_spread"] + exit_spread) * (capital_per_leg * 2)
                net_pnl = gross_pnl - total_spread_cost - (commission_per_trade * 2)

                trade_records.append({
                    "entry_time": pos["entry_time"], "exit_time": t, "pair": pair_id,
                    "action": pos["action"], "gross_pnl": round(gross_pnl, 2),
                    "spread_cost": round(total_spread_cost, 2), "pnl": round(net_pnl, 2),
                    "holding_hours": holding_hours,
                    "entry_z": pos["entry_z"], "exit_z": current_z, "reason": close_reason
                })
                del open_positions[pair_id]

        if len(open_positions) >= max_concurrent_pairs:
            continue

        candidates = []
        for pair_id in valid_pairs:
            if pair_id in open_positions:
                continue
            z = z_matrix.loc[t, pair_id]
            if pd.isna(z) or abs(z) < z_entry:
                continue
            candidate_counts[pair_id] += 1
            candidates.append((pair_id, z, abs(z)))

        candidates.sort(key=lambda c: c[2], reverse=True)

        for pair_id, z, _ in candidates:
            if len(open_positions) >= max_concurrent_pairs:
                lost_priority_counts[pair_id] += 1
                continue

            raw_signal = "BUY_PAIR" if z <= -z_entry else "SELL_PAIR"
            est_spread = spread_matrix.loc[t, pair_id] if not pd.isna(spread_matrix.loc[t, pair_id]) else 0.0005

            if est_spread > max_allowed_spread_bps:
                spread_vetoed += 1
                spread_veto_by_pair[pair_id] += 1
                continue

            veto = False
            if not df_css.empty and t in df_css.index:
                css_z = df_css.loc[t, "css_zscore"]
                if raw_signal == "BUY_PAIR" and css_z <= -fundamental_veto_z:
                    veto = True
                elif raw_signal == "SELL_PAIR" and css_z >= fundamental_veto_z:
                    veto = True
            if veto:
                css_vetoed += 1
                css_veto_by_pair[pair_id] += 1
                continue

            if use_weather_veto and not df_weather_z.empty:
                meta = pair_meta[pair_id]
                stock_a, stock_b = meta["stock_a"], meta["stock_b"]
                z_w_a = df_weather_z.loc[t, stock_a] if (t in df_weather_z.index and stock_a in df_weather_z.columns) else 0.0
                z_w_b = df_weather_z.loc[t, stock_b] if (t in df_weather_z.index and stock_b in df_weather_z.columns) else 0.0
                delta_z_w = float(z_w_a - z_w_b)
                if raw_signal == "BUY_PAIR" and delta_z_w >= 1.8:
                    weather_vetoed += 1
                    weather_veto_by_pair[pair_id] += 1
                    continue
                elif raw_signal == "SELL_PAIR" and delta_z_w <= -1.8:
                    weather_vetoed += 1
                    weather_veto_by_pair[pair_id] += 1
                    continue

            open_positions[pair_id] = {
                "action": raw_signal, "entry_time": t,
                "entry_ratio": ratio_matrix.loc[t, pair_id], "entry_spread": est_spread,
                "entry_z": z,
            }
            entered_counts[pair_id] += 1

    df_executed = pd.DataFrame(trade_records)
    stats = {
        "spread_vetoed": spread_vetoed, "css_vetoed": css_vetoed, "weather_vetoed": weather_vetoed,
        "candidate_counts": candidate_counts, "entered_counts": entered_counts,
        "lost_priority_counts": lost_priority_counts, "spread_veto_by_pair": spread_veto_by_pair,
        "css_veto_by_pair": css_veto_by_pair, "weather_veto_by_pair": weather_veto_by_pair,
    }
    return df_executed, stats


def print_backtest_report(model_name: str, df_executed: pd.DataFrame, stats: dict, valid_pairs: list[str]) -> None:
    total_trades = len(df_executed)
    wins = df_executed[df_executed["pnl"] > 0] if total_trades > 0 else pd.DataFrame()
    losses = df_executed[df_executed["pnl"] < 0] if total_trades > 0 else pd.DataFrame()

    win_rate = (len(wins) / total_trades * 100) if total_trades > 0 else 0.0
    total_pnl = df_executed["pnl"].sum() if total_trades > 0 else 0.0
    expectancy = (total_pnl / total_trades) if total_trades > 0 else 0.0

    gross_profit = wins["pnl"].sum() if not wins.empty else 0.0
    gross_loss = abs(losses["pnl"].sum()) if not losses.empty else 1.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 0.0

    print("\n" + "=" * 80)
    print(f"📊 REALITY-SYNCHRONIZED BACKTEST: {model_name}")
    print("=" * 80)
    print(f"Vetoed by Spread Guard (>8bps) : {stats['spread_vetoed']}")
    print(f"Vetoed by CSS                  : {stats['css_vetoed']}")
    print(f"Vetoed by Weather              : {stats['weather_vetoed']}")
    print(f"Ausgefuehrte Trades            : {total_trades}")
    print(f"Win Rate                       : {win_rate:.2f}%")
    print(f"Expectancy (Erwartungswert)    : {expectancy:+.2f} EUR")
    print(f"Profit Factor                  : {profit_factor:.2f}")
    print(f"Gesamtrendite (Return 10k base): +{(total_pnl / 10000.0) * 100:.2f}% (+{total_pnl:,.2f} EUR)")

    if total_trades > 0:
        print("\nPnL by Exit Reason (gross = VOR Spread/Commission, pnl = NETTO):")
        print(df_executed.groupby("reason")[["gross_pnl", "pnl"]].agg(["count", "mean", "sum"]).round(2).to_string())

        print("\nPnL by Pair (gross = VOR Spread/Commission, pnl = NETTO):")
        print(df_executed.groupby("pair")[["gross_pnl", "pnl"]].agg(["count", "mean", "sum"]).round(2).to_string())

        print("\nAvg. |Entry Z| vs |Exit Z| by Reason:")
        df_executed["abs_entry_z"] = df_executed["entry_z"].abs()
        df_executed["abs_exit_z"] = df_executed["exit_z"].abs()
        print(df_executed.groupby("reason")[["abs_entry_z", "abs_exit_z"]].mean().round(2).to_string())

        print("\nCandidacy Breakdown by Pair:")
        cand_rows = []
        for pid in valid_pairs:
            accounted = (
                stats["entered_counts"][pid] + stats["spread_veto_by_pair"][pid] + stats["css_veto_by_pair"][pid]
                + stats["weather_veto_by_pair"][pid] + stats["lost_priority_counts"][pid]
            )
            cand_rows.append({
                "pair": pid,
                "candidates": stats["candidate_counts"][pid],
                "entered": stats["entered_counts"][pid],
                "spread_veto": stats["spread_veto_by_pair"][pid],
                "css_veto": stats["css_veto_by_pair"][pid],
                "weather_veto": stats["weather_veto_by_pair"][pid],
                "lost_priority": stats["lost_priority_counts"][pid],
                "check_sum_ok": accounted == stats["candidate_counts"][pid],
            })
        print(pd.DataFrame(cand_rows).to_string(index=False))
    print("=" * 80 + "\n")


def run_comparative_backtest() -> None:
    logger.info("🏷️  SCRIPT VERSION: refactored-for-walkforward-v4")

    try:
        data = load_market_and_feature_data()
    except RuntimeError as e:
        logger.error(f"❌ {e}")
        return

    df_close, df_high, df_low = data["df_close"], data["df_high"], data["df_low"]
    df_css, df_weather_z = data["df_css"], data["df_weather_z"]

    valid_tickers = [t for t in TOP_EU_TICKERS if t in df_close.columns]
    z_matrix, ratio_matrix, spread_matrix, pair_meta = build_pair_matrices(
        df_close, df_high, df_low, valid_tickers, COINT_THRESHOLD
    )
    valid_pairs = list(z_matrix.columns)
    logger.info(f"📈 Master-Matrix aufgebaut: {len(valid_pairs)} kointegrierte Paare zur Simulation bereit.")

    if not valid_pairs:
        logger.error("❌ Keine kointegrierten Paare gefunden - Simulation übersprungen.")
        return

    print("\n" + "=" * 80)
    print("📐 PAIR DIAGNOSTICS (empirische OU-Halbwertszeit, unabhängig vom gehandelten Signal)")
    print("=" * 80)
    diag_rows = []
    for pid in valid_pairs:
        m = pair_meta[pid]
        hl = m["half_life_hours"]
        diag_rows.append({
            "pair": pid,
            "coint_p": round(m["coint_p_value"], 4),
            "half_life_h": round(hl, 1) if not np.isnan(hl) else "n/a",
            "avg_spread_bps": round(m["avg_spread_bps"], 2),
        })
    print(pd.DataFrame(diag_rows).to_string(index=False))
    print("=" * 80 + "\n")

    for use_weather_veto in [False, True]:
        model_name = "Full Model (Config-Sync + 48h Stop + 3-Pair Cap + Spread Guard + Weather)" if use_weather_veto else "Base Model (Config-Sync + 48h Stop + 3-Pair Cap + Spread Guard)"

        df_executed, stats = simulate_trades(
            z_matrix.index[168:], z_matrix, ratio_matrix, spread_matrix, pair_meta, valid_pairs,
            df_css, df_weather_z, use_weather_veto,
            z_entry=Z_ENTRY, z_exit=Z_EXIT, hard_stop_loss_z=HARD_STOP_LOSS_Z,
            max_holding_period_hours=MAX_HOLDING_PERIOD_HOURS, max_concurrent_pairs=MAX_CONCURRENT_PAIRS,
            max_allowed_spread_bps=MAX_ALLOWED_SPREAD_BPS, fundamental_veto_z=FUNDAMENTAL_VETO_Z,
            capital_per_leg=CAPITAL_PER_LEG, commission_per_trade=COMMISSION_PER_TRADE,
        )
        print_backtest_report(model_name, df_executed, stats, valid_pairs)


if __name__ == "__main__":
    run_comparative_backtest()
