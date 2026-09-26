"""Walk-Forward-Validierung: EINE vorregistrierte Hypothese, chronologischer
Train/Test-Split, DSR-Bewertung.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

from src.config import (
    TOP_EU_TICKERS, COINT_THRESHOLD, Z_ENTRY, Z_EXIT, HARD_STOP_LOSS_Z,
    MAX_HOLDING_PERIOD_HOURS, MAX_CONCURRENT_PAIRS, FUNDAMENTAL_VETO_Z,
    MAX_ALLOWED_SPREAD_BPS, CAPITAL_PER_LEG, COMMISSION_PER_TRADE,
)
from src.research.compare_subsystems import (
    load_market_and_feature_data, build_pair_matrices, simulate_trades,
    print_backtest_report, corwin_schultz_spread_series,
)
from src.research.dsr_calculator import calculate_dsr

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TRAIN_FRACTION = 0.6
HALF_LIFE_MULTIPLIER = 2.5
CAPITAL_BASE = 10000.0
TRIAL_LOG_PATH = Path("data/dsr_trial_log.json")


def register_trial(description: str) -> int:
    TRIAL_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = []
    if TRIAL_LOG_PATH.exists():
        try:
            log = json.loads(TRIAL_LOG_PATH.read_text())
        except Exception:
            log = []
    log.append({"timestamp": datetime.now(timezone.utc).isoformat(), "description": description})
    TRIAL_LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=False))
    return len(log)


def build_matrices_for_fixed_pairs(
    df_close: pd.DataFrame, df_high: pd.DataFrame, df_low: pd.DataFrame,
    pairs: list[tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    z_matrix = pd.DataFrame(index=df_close.index)
    ratio_matrix = pd.DataFrame(index=df_close.index)
    spread_matrix = pd.DataFrame(index=df_close.index)

    for stock_a, stock_b in pairs:
        if stock_a not in df_close.columns or stock_b not in df_close.columns:
            continue
        s1 = df_close[stock_a].dropna()
        s2 = df_close[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < 24:
            continue
        s1_c, s2_c = s1.loc[common_idx], s2.loc[common_idx]

        pair_id = f"{stock_a}/{stock_b}"
        ratio = s1_c / s2_c
        rolling_mean = ratio.rolling(168, min_periods=24).mean()
        rolling_std = ratio.rolling(168, min_periods=24).std()
        z_series = ((ratio - rolling_mean) / (rolling_std + 1e-8)).fillna(0.0)

        cs_a = corwin_schultz_spread_series(df_high[stock_a].reindex(common_idx), df_low[stock_a].reindex(common_idx))
        cs_b = corwin_schultz_spread_series(df_high[stock_b].reindex(common_idx), df_low[stock_b].reindex(common_idx))
        pair_spread = (cs_a + cs_b) / 2.0

        z_matrix[pair_id] = z_series
        ratio_matrix[pair_id] = ratio
        spread_matrix[pair_id] = pair_spread

    return z_matrix, ratio_matrix, spread_matrix


def daily_returns_from_trades(trades: pd.DataFrame, window_start: pd.Timestamp, window_end: pd.Timestamp) -> pd.Series:
    idx = pd.date_range(window_start.normalize(), window_end.normalize(), freq="D", tz=window_start.tz)
    if trades.empty:
        return pd.Series(0.0, index=idx)
    daily_pnl = trades.set_index(pd.to_datetime(trades["exit_time"]))["pnl"].resample("D").sum()
    daily_pnl = daily_pnl.reindex(idx, fill_value=0.0)
    return daily_pnl / CAPITAL_BASE


def annualized_sharpe(daily_returns: pd.Series) -> float:
    std = daily_returns.std(ddof=1)
    if std == 0 or len(daily_returns) < 2:
        return 0.0
    return float(daily_returns.mean() / std * np.sqrt(252))


def run_walk_forward() -> None:
    logger.info("🏷️  SCRIPT VERSION: walk-forward-holding-cap-v1")
    logger.info(f"Methodik: TRAIN_FRACTION={TRAIN_FRACTION}, HALF_LIFE_MULTIPLIER={HALF_LIFE_MULTIPLIER}x")

    try:
        data = load_market_and_feature_data()
    except RuntimeError as e:
        logger.error(f"❌ {e}")
        return

    df_close, df_high, df_low = data["df_close"], data["df_high"], data["df_low"]
    df_css, df_weather_z = data["df_css"], data["df_weather_z"]

    split_idx = int(len(df_close) * TRAIN_FRACTION)
    split_ts = df_close.index[split_idx]

    df_close_train, df_close_test = df_close.iloc[:split_idx], df_close.iloc[split_idx:]
    df_high_train, df_high_test = df_high.iloc[:split_idx], df_high.iloc[split_idx:]
    df_low_train, df_low_test = df_low.iloc[:split_idx], df_low.iloc[split_idx:]
    df_css_test = df_css[df_css.index > split_ts] if not df_css.empty else df_css
    df_weather_z_test = df_weather_z[df_weather_z.index > split_ts] if not df_weather_z.empty else df_weather_z

    logger.info(
        f"📅 Split: Train {df_close_train.index[0].date()} - {df_close_train.index[-1].date()} "
        f"({len(df_close_train)} Bars) | Test {df_close_test.index[0].date()} - {df_close_test.index[-1].date()} "
        f"({len(df_close_test)} Bars)."
    )

    valid_tickers = [t for t in TOP_EU_TICKERS if t in df_close.columns]
    z_train, ratio_train, spread_train, pair_meta_train = build_pair_matrices(
        df_close_train, df_high_train, df_low_train, valid_tickers, COINT_THRESHOLD
    )
    valid_pairs_train = list(z_train.columns)

    if not valid_pairs_train:
        logger.error("❌ Keine kointegrierten Paare im Train-Fenster - Walk-Forward abgebrochen.")
        return

    train_half_lives = [pair_meta_train[p]["half_life_hours"] for p in valid_pairs_train if not np.isnan(pair_meta_train[p]["half_life_hours"])]
    if not train_half_lives:
        logger.error("❌ Keine der Train-Paare zeigt eine messbare Halbwertszeit - Abgebrochen.")
        return

    median_train_hl = float(np.median(train_half_lives))
    hypothesis_holding_cap = round(HALF_LIFE_MULTIPLIER * median_train_hl)

    print("\n" + "=" * 80)
    print("📐 TRAIN-FENSTER: Pair-Selection & Halbwertszeit (Basis der Hypothese)")
    print("=" * 80)
    diag_rows = [{
        "pair": p, "coint_p": round(pair_meta_train[p]["coint_p_value"], 4),
        "half_life_h": round(pair_meta_train[p]["half_life_hours"], 1) if not np.isnan(pair_meta_train[p]["half_life_hours"]) else "n/a",
    } for p in valid_pairs_train]
    print(pd.DataFrame(diag_rows).to_string(index=False))
    print(f"\nMedian Train-Halbwertszeit: {median_train_hl:.1f}h")
    print(f"Hypothese: MAX_HOLDING_PERIOD_HOURS = {HALF_LIFE_MULTIPLIER}x{median_train_hl:.1f}h = {hypothesis_holding_cap}h")
    print(f"Baseline: {MAX_HOLDING_PERIOD_HOURS}h")
    print("=" * 80 + "\n")

    pairs_as_tuples = [(pair_meta_train[p]["stock_a"], pair_meta_train[p]["stock_b"]) for p in valid_pairs_train]
    z_test, ratio_test, spread_test = build_matrices_for_fixed_pairs(df_close_test, df_high_test, df_low_test, pairs_as_tuples)
    valid_pairs_test = list(z_test.columns)

    if not valid_pairs_test:
        logger.error("❌ Keine der Train-Paare hat genug Testdaten - Walk-Forward abgebrochen.")
        return

    test_start, test_end = df_close_test.index[0], df_close_test.index[-1]
    test_timestamps = z_test.index[24:]

    configs = {
        f"Baseline ({MAX_HOLDING_PERIOD_HOURS}h)": MAX_HOLDING_PERIOD_HOURS,
        f"Hypothese ({hypothesis_holding_cap}h)": hypothesis_holding_cap,
    }

    results = {}
    for label, holding_cap in configs.items():
        df_executed, stats = simulate_trades(
            test_timestamps, z_test, ratio_test, spread_test, pair_meta_train, valid_pairs_test,
            df_css_test, df_weather_z_test, use_weather_veto=True,
            z_entry=Z_ENTRY, z_exit=Z_EXIT, hard_stop_loss_z=HARD_STOP_LOSS_Z,
            max_holding_period_hours=holding_cap, max_concurrent_pairs=MAX_CONCURRENT_PAIRS,
            max_allowed_spread_bps=MAX_ALLOWED_SPREAD_BPS, fundamental_veto_z=FUNDAMENTAL_VETO_Z,
            capital_per_leg=CAPITAL_PER_LEG, commission_per_trade=COMMISSION_PER_TRADE,
        )
        print_backtest_report(f"OOS TEST - {label}", df_executed, stats, valid_pairs_test)

        daily_ret = daily_returns_from_trades(df_executed, test_start, test_end)
        sharpe = annualized_sharpe(daily_ret)
        sk = float(skew(daily_ret, bias=False)) if daily_ret.std(ddof=1) > 0 else 0.0
        ku = float(kurtosis(daily_ret, fisher=False, bias=False)) if daily_ret.std(ddof=1) > 0 else 3.0
        results[label] = {
            "trades": df_executed, "daily_returns": daily_ret, "sharpe": sharpe,
            "skew": sk, "kurtosis": ku, "n_obs": len(daily_ret),
        }

    hypothesis_label = [k for k in configs if k.startswith("Hypothese")][0]
    baseline_label = [k for k in configs if k.startswith("Baseline")][0]

    num_trials = register_trial(
        f"MAX_HOLDING_PERIOD_HOURS: {hypothesis_holding_cap}h vs {MAX_HOLDING_PERIOD_HOURS}h Baseline"
    )

    hyp = results[hypothesis_label]
    expected_sr, dsr_val, prob_alpha = calculate_dsr(
        oos_sharpe=hyp["sharpe"], num_trials=num_trials, num_observations=hyp["n_obs"],
        skewness=hyp["skew"], kurtosis=hyp["kurtosis"],
    )

    print("\n" + "=" * 80)
    print("🔬 DEFLATED SHARPE RATIO - NUR OOS-Testfenster")
    print("=" * 80)
    print(f"NUM_TRIALS (Projekt-Log): {num_trials}")
    print(f"OOS-Tage im Testfenster: {hyp['n_obs']}")
    print(f"Annualisierte OOS Sharpe Ratio ({hypothesis_label}): {hyp['sharpe']:.2f}")
    print(f"Skewness / Kurtosis: {hyp['skew']:.2f} / {hyp['kurtosis']:.2f}")
    print(f"Erwartete Sharpe durch Zufall: {expected_sr:.2f}")
    print(f"Deflated Sharpe Ratio (Z-Wert): {dsr_val:.2f}σ")
    prob_pct = prob_alpha * 100
    if prob_pct > 95:
        print(f"✅ ECHTES ALPHA: {prob_pct:.1f}% Konfidenz (> 95%).")
    elif prob_pct > 80:
        print(f"⚠️  GUTES ALPHA: {prob_pct:.1f}%, aber erhöhtes Overfitting-Risiko.")
    else:
        print(f"❌ NICHT VALIDIERT: {prob_pct:.1f}% Konfidenz.")

    base = results[baseline_label]
    print(f"\nBaseline ({baseline_label}) auf OOS-Fenster:")
    print(f"  Sharpe: {base['sharpe']:.2f} | Skew: {base['skew']:.2f} | Kurtosis: {base['kurtosis']:.2f}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_walk_forward()
