"""Walk-forward validation of the holding-cap hypothesis (trial #2 in the log).

ONE pre-registered hypothesis (MAX_HOLDING_PERIOD_HOURS = 2.5 x median in-sample
OU half-life), chronological 60/40 train/test split, DSR evaluation on the OOS
window. Kept for reproducibility of the registered trial; new studies build on
``walk_forward_decay_stop.py``.

Refactoring notes:
* ``register_trial`` now lives in ``dsr_calculator`` (fail-closed, atomic).
* ``build_matrices_for_fixed_pairs`` now lives in ``compare_subsystems``.
* ``calculate_dsr`` is the corrected Bailey & López de Prado implementation;
  the legacy σ-value is printed alongside for reconciliation.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from src.config import (
    CAPITAL_BASE, CAPITAL_PER_LEG, COINT_THRESHOLD, COMMISSION_PER_TRADE, FUNDAMENTAL_VETO_Z,
    HARD_STOP_LOSS_Z, MAX_ALLOWED_SPREAD_BPS, MAX_CONCURRENT_PAIRS, MAX_HOLDING_PERIOD_HOURS,
    TOP_EU_TICKERS, Z_ENTRY, Z_EXIT,
)
from src.research.compare_subsystems import (
    build_matrices_for_fixed_pairs, build_pair_matrices, corwin_schultz_spread_series,
    load_market_and_feature_data, print_backtest_report, simulate_trades,
)
from src.research.dsr_calculator import (
    TRIAL_LOG_PATH, TrialLogError, calculate_dsr, legacy_dsr_zscore, register_trial,
)
from src.research.performance import annualized_sharpe, daily_realized_returns, return_moments

logger = logging.getLogger(__name__)

__all__ = [
    "CAPITAL_BASE", "HALF_LIFE_MULTIPLIER", "TRAIN_FRACTION", "TRIAL_LOG_PATH", "annualized_sharpe",
    "build_matrices_for_fixed_pairs", "corwin_schultz_spread_series", "daily_returns_from_trades",
    "register_trial", "run_walk_forward",
]

TRAIN_FRACTION: float = 0.6
HALF_LIFE_MULTIPLIER: float = 2.5


def daily_returns_from_trades(trades: pd.DataFrame, window_start: pd.Timestamp,
                              window_end: pd.Timestamp) -> pd.Series:
    """Legacy exit-date returns on a calendar-day grid (see ``performance``)."""
    return daily_realized_returns(trades, window_start, window_end, CAPITAL_BASE, freq="D")


def run_walk_forward() -> None:
    """Reproduce the registered holding-cap walk-forward study."""
    logger.info("🏷️  SCRIPT VERSION: walk-forward-holding-cap-v2")
    logger.info("Methodik: TRAIN_FRACTION=%s, HALF_LIFE_MULTIPLIER=%sx", TRAIN_FRACTION, HALF_LIFE_MULTIPLIER)

    try:
        data = load_market_and_feature_data()
    except RuntimeError as exc:
        logger.error("❌ %s", exc)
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
        "📅 Split: Train %s - %s (%d Bars) | Test %s - %s (%d Bars).",
        df_close_train.index[0].date(), df_close_train.index[-1].date(), len(df_close_train),
        df_close_test.index[0].date(), df_close_test.index[-1].date(), len(df_close_test),
    )

    valid_tickers = [t for t in TOP_EU_TICKERS if t in df_close.columns]
    z_train, _ratio_train, _spread_train, pair_meta_train = build_pair_matrices(
        df_close_train, df_high_train, df_low_train, valid_tickers, COINT_THRESHOLD,
    )
    valid_pairs_train = list(z_train.columns)
    if not valid_pairs_train:
        logger.error("❌ Keine kointegrierten Paare im Train-Fenster - Walk-Forward abgebrochen.")
        return

    train_half_lives = [pair_meta_train[p]["half_life_bars"] for p in valid_pairs_train
                        if not math.isnan(pair_meta_train[p]["half_life_bars"])]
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
        "half_life_bars": round(pair_meta_train[p]["half_life_bars"], 1)
        if not math.isnan(pair_meta_train[p]["half_life_bars"]) else "n/a",
    } for p in valid_pairs_train]
    print(pd.DataFrame(diag_rows).to_string(index=False))
    print(f"\nMedian Train-Halbwertszeit: {median_train_hl:.1f} Bars")
    print(f"Hypothese: MAX_HOLDING_PERIOD_HOURS = {HALF_LIFE_MULTIPLIER}x{median_train_hl:.1f} = {hypothesis_holding_cap}h")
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

    results: dict[str, dict[str, object]] = {}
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
        skewness, kurt = return_moments(daily_ret)
        results[label] = {
            "trades": df_executed, "daily_returns": daily_ret, "sharpe": annualized_sharpe(daily_ret),
            "skew": skewness, "kurtosis": kurt, "n_obs": len(daily_ret),
        }

    hypothesis_label = next(k for k in configs if k.startswith("Hypothese"))
    baseline_label = next(k for k in configs if k.startswith("Baseline"))
    hyp = results[hypothesis_label]
    try:
        num_trials = register_trial(
            f"MAX_HOLDING_PERIOD_HOURS: {hypothesis_holding_cap}h vs {MAX_HOLDING_PERIOD_HOURS}h Baseline",
            metrics={"sharpe_annualized": hyp["sharpe"], "n_obs": hyp["n_obs"],
                     "return_definition": "exit_date_calendar_days", "script": "walk_forward_holding_cap"},
        )
    except TrialLogError as exc:
        logger.critical("❌ Trial konnte nicht registriert werden - DSR wird NICHT berechnet: %s", exc)
        return

    sharpe, n_obs = float(hyp["sharpe"]), int(hyp["n_obs"])  # type: ignore[arg-type]
    skewness, kurt = float(hyp["skew"]), float(hyp["kurtosis"])  # type: ignore[arg-type]
    expected_sr, dsr_val, prob_alpha = calculate_dsr(
        oos_sharpe=sharpe, num_trials=num_trials, num_observations=n_obs, skewness=skewness, kurtosis=kurt,
    )

    print("\n" + "=" * 80)
    print("🔬 DEFLATED SHARPE RATIO - NUR OOS-Testfenster")
    print("=" * 80)
    print(f"NUM_TRIALS (Projekt-Log): {num_trials}")
    print(f"OOS-Tage im Testfenster: {n_obs}")
    print(f"Annualisierte OOS Sharpe Ratio ({hypothesis_label}): {sharpe:.2f}")
    print(f"Skewness / Kurtosis: {skewness:.2f} / {kurt:.2f}")
    print(f"Erwartete max. Sharpe durch Zufall (ann.): {expected_sr:.2f}")
    print(f"Deflated Sharpe Ratio (Z-Wert): {dsr_val:.2f}σ")
    print(f"  (Legacy-Formel, nur Abgleich: {legacy_dsr_zscore(sharpe, num_trials, n_obs, skewness, kurt):.2f}σ)")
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    run_walk_forward()
