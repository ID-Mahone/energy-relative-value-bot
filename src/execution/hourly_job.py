"""Hourly live execution pipeline, synchronised with the research engine.

Per cycle (triggered at hh:05 during XETRA hours by ``src/main.py``):

1. Download 30 days of hourly bars (same loader and live mask as research).
2. Build one :class:`PairSnapshot` per pair: rolling cointegration gate, ratio
   z-score, smoothed Corwin-Schultz spread (live bars only), tradability.
3. Phase A - exits for every open position via
   ``src.strategies.pair_rules.evaluate_exit`` (direction-aware REVERSAL /
   HARD_STOP, DECAY_STOP, TIME_STOP) - identical to ``simulate_trades``.
4. Phase B - entry candidates ranked by |Z| descending; slots are allocated in
   that order and each candidate passes the veto chain in backtest order:
   portfolio cap → spread guard → CSS (missing data = veto) → weather.
   Pairs closed in this cycle are not re-entered in the same cycle.
5. All state transitions of a cycle are committed atomically in DuckDB.
"""

from __future__ import annotations

import itertools
import logging
import math
import warnings
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import requests
from statsmodels.tsa.stattools import coint

from src.config import (
    COINT_THRESHOLD, DECAY_STOP_GAMMA, DECAY_STOP_HOURS, DUCKDB_PATH, EU_GAS_TICKER, EXIT_Z_REFERENCE,
    FUNDAMENTAL_VETO_Z, HARD_STOP_LOSS_Z, LIVE_PAIR_WHITELIST, MAX_ALLOWED_SPREAD_BPS,
    MAX_CONCURRENT_PAIRS, MAX_HOLDING_PERIOD_HOURS, MIN_PAIR_OBSERVATIONS, SPREAD_GUARD_THRESHOLDS,
    SPREAD_SMOOTHING_WINDOW_BARS, TOP_EU_TICKERS, WEATHER_VETO_DELTA_Z, Z_ENTRY, Z_EXIT,
)
from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher, EntsoeFetchError
from src.data_fetchers.market_data import HourlyOHLC, MarketDataError, download_hourly_ohlc
from src.features.microstructure import latest_smoothed_pair_spread
from src.features.pair_signals import frozen_zscore, ratio_zscore_components
from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.features.weather_veto import WeatherForecastVetoEngine
from src.notifications.alert_service import AlertService
from src.strategies.pair_rules import (
    Direction, ExitReason, ExitRuleParams, entry_direction, evaluate_exit, rank_entry_candidates,
)

logger = logging.getLogger(__name__)

LOOKBACK_DAYS: int = 30
NOTIFY_SIGNALS: frozenset[str] = frozenset({
    "BUY_PAIR", "SELL_PAIR", "HARD_STOP_RISK",
    *(f"CLOSED_{reason.value}" for reason in ExitReason),
})
ALERT_ICONS: dict[str, str] = {
    "BUY_PAIR": "🟢", "SELL_PAIR": "🔴", "CLOSED_REVERSAL": "✅", "CLOSED_HARD_STOP": "🛑",
    "CLOSED_DECAY_STOP": "📉", "CLOSED_TIME_STOP": "⏰",
}

SignalRecord = tuple[str, str, float, float, float, float, str, bool, str]


class StateReconciliationError(RuntimeError):
    """Raised when the persisted position state cannot be read or written."""


@dataclass(frozen=True, slots=True)
class PairSnapshot:
    """Latest observable state of one pair."""

    pair_id: str
    stock_a: str
    stock_b: str
    p_value: float
    z: float
    price_a: float
    price_b: float
    spread: float
    tradable: bool
    ratio_mean: float = float("nan")
    ratio_std: float = float("nan")

    @property
    def ratio(self) -> float:
        """Current price ratio A/B."""
        return self.price_a / self.price_b


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def _ensure_schema(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS hourly_signals (
            timestamp VARCHAR, pair VARCHAR, target_price DOUBLE, hedge_price DOUBLE,
            beta DOUBLE, z_score DOUBLE, signal VARCHAR, veto_active BOOLEAN, veto_reason VARCHAR
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS open_positions (
            pair VARCHAR NOT NULL, stock_a VARCHAR NOT NULL, stock_b VARCHAR NOT NULL,
            direction VARCHAR NOT NULL, entry_timestamp VARCHAR NOT NULL, entry_z_score DOUBLE NOT NULL,
            entry_price_a DOUBLE NOT NULL, entry_price_b DOUBLE NOT NULL,
            status VARCHAR NOT NULL DEFAULT 'OPEN', exit_timestamp VARCHAR, exit_z_score DOUBLE,
            exit_price_a DOUBLE, exit_price_b DOUBLE, exit_reason VARCHAR, pnl_proxy DOUBLE
        )
    """)
    _migrate_open_positions(conn)


# Columns added after the initial schema: (name, SQL type).
_POSITION_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("entry_ratio_mean", "DOUBLE"),   # μ_entry for the frozen exit frame
    ("entry_ratio_std", "DOUBLE"),    # σ_entry for the frozen exit frame
)


def _migrate_open_positions(conn: duckdb.DuckDBPyConnection) -> None:
    """Idempotently add columns introduced after the first deployment."""
    cursor = conn.execute("SELECT * FROM open_positions LIMIT 0")
    existing = {str(col[0]) for col in cursor.description}
    for name, sql_type in _POSITION_MIGRATIONS:
        if name not in existing:
            conn.execute(f"ALTER TABLE open_positions ADD COLUMN {name} {sql_type}")
            logger.info("🛠️ DuckDB migration: added open_positions.%s", name)


def _load_open_positions(conn: duckdb.DuckDBPyConnection) -> dict[str, dict[str, Any]]:
    """Load OPEN positions. Fail-closed: an unreadable state aborts the cycle.

    Raises:
        StateReconciliationError: on any DuckDB error.
    """
    columns = ["pair", "stock_a", "stock_b", "direction", "entry_timestamp",
               "entry_z_score", "entry_price_a", "entry_price_b", "entry_ratio_mean", "entry_ratio_std"]
    try:
        rows = conn.execute(f"SELECT {', '.join(columns)} FROM open_positions WHERE status = 'OPEN'").fetchall()
    except duckdb.Error as exc:
        raise StateReconciliationError(f"Failed to load open_positions: {exc}") from exc
    return {row[0]: dict(zip(columns, row)) for row in rows}


def _open_position(conn: duckdb.DuckDBPyConnection, snap: PairSnapshot, direction: Direction, timestamp_str: str) -> None:
    conn.execute(
        """
        INSERT INTO open_positions (pair, stock_a, stock_b, direction, entry_timestamp,
                                    entry_z_score, entry_price_a, entry_price_b, status,
                                    entry_ratio_mean, entry_ratio_std)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
        """,
        [snap.pair_id, snap.stock_a, snap.stock_b, direction.value, timestamp_str,
         snap.z, snap.price_a, snap.price_b,
         snap.ratio_mean if math.isfinite(snap.ratio_mean) else None,
         snap.ratio_std if math.isfinite(snap.ratio_std) else None],
    )


def _close_position(
    conn: duckdb.DuckDBPyConnection, position: dict[str, Any], snap: PairSnapshot,
    reason: ExitReason, timestamp_str: str,
) -> float:
    """Mark a position CLOSED and return the net return proxy (after round-trip spread)."""
    entry_ratio = position["entry_price_a"] / position["entry_price_b"]
    exit_ratio = snap.price_a / snap.price_b
    if position["direction"] == Direction.BUY_PAIR:
        raw_return = exit_ratio / entry_ratio - 1.0
    else:
        raw_return = entry_ratio / exit_ratio - 1.0
    net_return = raw_return - 2.0 * snap.spread
    conn.execute(
        """
        UPDATE open_positions
        SET status = 'CLOSED', exit_timestamp = ?, exit_z_score = ?, exit_price_a = ?,
            exit_price_b = ?, exit_reason = ?, pnl_proxy = ?
        WHERE pair = ? AND status = 'OPEN'
        """,
        [timestamp_str, snap.z, snap.price_a, snap.price_b, f"CLOSED_{reason.value}", net_return, snap.pair_id],
    )
    logger.info(
        "🔻 CLOSED %s (%s) | Reason: %s | Z %.2f -> %.2f | Net PnL Proxy: %+.2f%%",
        snap.pair_id, position["direction"], reason.value, position["entry_z_score"], snap.z, net_return * 100,
    )
    return net_return


# ---------------------------------------------------------------------------
# Market state
# ---------------------------------------------------------------------------
def _latest_css_zscore(ohlc: HourlyOHLC, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
    """Latest CSS z-score from ENTSO-E day-ahead + TTF=F; ``None`` if unavailable."""
    if EU_GAS_TICKER not in ohlc.close.columns:
        logger.error("❌ %s missing from market data - CSS unavailable.", EU_GAS_TICKER)
        return None
    try:
        df_power = CachedEntsoeFetcher().fetch_day_ahead(start, end)
    except EntsoeFetchError as exc:
        logger.error("❌ ENTSO-E fetch failed: %s", exc)
        return None
    df_gas = ohlc.close[[EU_GAS_TICKER]].rename(columns={EU_GAS_TICKER: "price"})
    pl_css = PolarsSparkSpreadEngine(efficiency=0.55, co2_factor=0.35).compute_features(df_power=df_power, df_gas=df_gas)
    if pl_css.is_empty():
        return None
    df_css = pl_css.to_pandas().set_index("timestamp")
    return float(df_css["css_zscore"].iloc[-1])


def _pair_universe(tickers: list[str]) -> list[tuple[str, str]]:
    pairs = list(itertools.combinations(tickers, 2))
    if LIVE_PAIR_WHITELIST:
        pairs = [(a, b) for a, b in pairs if f"{a}/{b}" in LIVE_PAIR_WHITELIST]
    return pairs


def build_pair_snapshots(ohlc: HourlyOHLC) -> dict[str, PairSnapshot]:
    """Compute the latest z-score, spread and tradability for every pair."""
    close = ohlc.close
    valid_tickers = [t for t in TOP_EU_TICKERS if t in close.columns]
    snapshots: dict[str, PairSnapshot] = {}
    for stock_a, stock_b in _pair_universe(valid_tickers):
        s1, s2 = close[stock_a].dropna(), close[stock_b].dropna()
        common_idx = s1.index.intersection(s2.index)
        if len(common_idx) < MIN_PAIR_OBSERVATIONS:
            continue
        s1, s2 = s1.loc[common_idx], s2.loc[common_idx]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, p_val, _ = coint(s1.to_numpy(), s2.to_numpy())
        except (ValueError, np.linalg.LinAlgError) as exc:
            logger.warning("Cointegration test failed for %s/%s: %s", stock_a, stock_b, exc)
            p_val = 1.0
        _, z_series, mean_series, std_series = ratio_zscore_components(s1, s2)
        spread = latest_smoothed_pair_spread(
            ohlc.high[stock_a].loc[common_idx], ohlc.low[stock_a].loc[common_idx],
            ohlc.high[stock_b].loc[common_idx], ohlc.low[stock_b].loc[common_idx],
            window=SPREAD_SMOOTHING_WINDOW_BARS,
            live_a=ohlc.live[stock_a].loc[common_idx], live_b=ohlc.live[stock_b].loc[common_idx],
        )
        pair_id = f"{stock_a}/{stock_b}"
        snapshots[pair_id] = PairSnapshot(
            pair_id=pair_id, stock_a=stock_a, stock_b=stock_b,
            p_value=float(p_val) if math.isfinite(p_val) else 1.0, z=float(z_series.iloc[-1]),
            price_a=float(s1.iloc[-1]), price_b=float(s2.iloc[-1]), spread=spread,
            tradable=bool(ohlc.live[stock_a].iloc[-1] and ohlc.live[stock_b].iloc[-1]),
            ratio_mean=float(mean_series.iloc[-1]), ratio_std=float(std_series.iloc[-1]),
        )
    return snapshots


def exit_zscore(position: dict[str, Any], snap: PairSnapshot) -> float:
    """Z-score used for exit rules, per ``EXIT_Z_REFERENCE``.

    In the frozen frame the persisted entry moments are used; positions opened
    before the migration (no μ/σ stored) fall back to the rolling z-score.
    """
    if EXIT_Z_REFERENCE != "frozen":
        return snap.z
    mean, std = position.get("entry_ratio_mean"), position.get("entry_ratio_std")
    if mean is None or std is None or not (math.isfinite(mean) and math.isfinite(std)):
        logger.warning("⚠️ %s: no entry moments stored - exit evaluated on rolling z.", snap.pair_id)
        return snap.z
    return frozen_zscore(snap.ratio, float(mean), float(std))


def spread_threshold(pair_id: str) -> float:
    """Per-pair IS-calibrated threshold, else the absolute legacy guard."""
    return float(SPREAD_GUARD_THRESHOLDS.get(pair_id, MAX_ALLOWED_SPREAD_BPS))


def _record(timestamp_str: str, snap: PairSnapshot, signal: str, veto_active: bool, reason: str) -> SignalRecord:
    return (timestamp_str, snap.pair_id, snap.price_a, snap.price_b,
            round(snap.p_value, 4), round(snap.z, 2), signal, veto_active, reason)


# ---------------------------------------------------------------------------
# Cycle
# ---------------------------------------------------------------------------
def process_cycle(
    conn: duckdb.DuckDBPyConnection,
    snapshots: dict[str, PairSnapshot],
    current_dt: pd.Timestamp,
    latest_css_z: float | None,
    weather_engine: WeatherForecastVetoEngine,
) -> list[SignalRecord]:
    """Run exits (phase A) and ranked entries (phase B); returns the signal records.

    Database writes happen on ``conn``; the caller owns the transaction.
    """
    timestamp_str = str(current_dt.strftime("%Y-%m-%d %H:%M:%S"))
    exit_params = ExitRuleParams(
        z_exit=Z_EXIT, hard_stop_z=HARD_STOP_LOSS_Z, max_holding_hours=MAX_HOLDING_PERIOD_HOURS,
        decay_hours=DECAY_STOP_HOURS, decay_gamma=DECAY_STOP_GAMMA,
    )
    open_positions = _load_open_positions(conn)
    logger.info("📒 State reconciliation: %d open position(s) loaded from DuckDB.", len(open_positions))
    records: list[SignalRecord] = []
    handled: set[str] = set()

    # --- Phase A: exits ------------------------------------------------------
    for pair_id, position in list(open_positions.items()):
        handled.add(pair_id)
        snap = snapshots.get(pair_id)
        if snap is None:
            logger.warning("⚠️ Open position %s has no market snapshot - cannot evaluate exit.", pair_id)
            continue
        entry_dt = pd.to_datetime(position["entry_timestamp"], utc=True)
        holding_hours = (current_dt - entry_dt).total_seconds() / 3600.0
        if not snap.tradable:
            records.append(_record(timestamp_str, snap, "HOLDING_OPEN", False, "Stale bar - no exit evaluation"))
            continue
        eval_z = exit_zscore(position, snap)
        reason = evaluate_exit(position["direction"], eval_z, position["entry_z_score"], holding_hours, exit_params)
        if reason is None:
            decay = (f" | decay {exit_params.decay_hours:.0f}h/γ={exit_params.decay_gamma:.2f}"
                     if exit_params.decay_enabled else "")
            records.append(_record(
                timestamp_str, snap, "HOLDING_OPEN", False,
                f"Open {position['direction']} ({holding_hours:.1f}h/{MAX_HOLDING_PERIOD_HOURS:.0f}h{decay}) | "
                f"Entry Z={position['entry_z_score']:.2f} | Exit-Z[{EXIT_Z_REFERENCE}]={eval_z:.2f}",
            ))
            continue
        pnl_proxy = _close_position(conn, position, snap, reason, timestamp_str)
        del open_positions[pair_id]
        records.append(_record(timestamp_str, snap, f"CLOSED_{reason.value}", False,
                               f"Holding: {holding_hours:.1f}h | Net PnL Proxy: {pnl_proxy:+.2%}"))

    # --- Phase B: ranked entries ---------------------------------------------
    candidates: list[tuple[str, float]] = []
    for pair_id, snap in snapshots.items():
        if pair_id in handled:
            continue
        if snap.p_value >= COINT_THRESHOLD or not snap.tradable:
            records.append(_record(timestamp_str, snap, "HOLD", False,
                                   "NONE" if snap.tradable else "Stale bar"))
            continue
        if abs(snap.z) >= HARD_STOP_LOSS_Z:
            records.append(_record(timestamp_str, snap, "HARD_STOP_RISK", False, "NONE"))
            continue
        if entry_direction(snap.z, Z_ENTRY) is None:
            records.append(_record(timestamp_str, snap, "HOLD", False, "NONE"))
            continue
        candidates.append((pair_id, snap.z))

    for pair_id, z in rank_entry_candidates(candidates):
        snap = snapshots[pair_id]
        direction = entry_direction(z, Z_ENTRY, max_entry_abs_z=HARD_STOP_LOSS_Z)
        if direction is None:  # defensive; filtered above
            continue
        threshold = spread_threshold(pair_id)
        veto_reason = ""
        if len(open_positions) >= MAX_CONCURRENT_PAIRS:
            veto_reason = f"Max Concurrent Pairs Reached ({len(open_positions)}/{MAX_CONCURRENT_PAIRS}, lost |Z| priority)"
        elif snap.spread > threshold:
            veto_reason = (f"Spread Guard (S̄_{SPREAD_SMOOTHING_WINDOW_BARS}={snap.spread * 1e4:.1f} bps "
                           f"> {threshold * 1e4:.1f} bps)")
        elif latest_css_z is None:
            veto_reason = "CSS Data Missing (ENTSO-E unavailable)"
        elif direction == Direction.BUY_PAIR and latest_css_z <= -FUNDAMENTAL_VETO_Z:
            veto_reason = f"EU CSS Stress (Z={latest_css_z:.2f})"
        elif direction == Direction.SELL_PAIR and latest_css_z >= FUNDAMENTAL_VETO_Z:
            veto_reason = f"EU CSS Peak (Z={latest_css_z:.2f})"
        else:
            w_veto, _delta_z, w_reason = weather_engine.evaluate_pair_veto(snap.stock_a, snap.stock_b, direction.value)
            if w_veto:
                veto_reason = w_reason

        if veto_reason:
            records.append(_record(timestamp_str, snap, "VETOED", True, veto_reason))
            continue
        _open_position(conn, snap, direction, timestamp_str)
        open_positions[pair_id] = {
            "pair": pair_id, "stock_a": snap.stock_a, "stock_b": snap.stock_b,
            "direction": direction.value, "entry_timestamp": timestamp_str, "entry_z_score": z,
            "entry_price_a": snap.price_a, "entry_price_b": snap.price_b,
            "entry_ratio_mean": snap.ratio_mean, "entry_ratio_std": snap.ratio_std,
        }
        records.append(_record(timestamp_str, snap, direction.value, False, "NONE"))
    return records


def _send_alerts(alerter: AlertService, records: list[SignalRecord], timestamp_str: str) -> None:
    active = [r for r in records if r[6] in NOTIFY_SIGNALS]
    if not active:
        return
    body_lines = [f"*Timestamp:* `{timestamp_str}` UTC\n"]
    for _ts, pair, _pa, _pb, p_val, z, sig, _veto, reason in active:
        body_lines.append(f"{ALERT_ICONS.get(sig, '⚠️')} *{pair}*: `{sig}`")
        body_lines.append(f"└ Z-Score: `{z}` | Co-int p: `{p_val}` | {reason}\n")
    alerter.send_message(title="LIVE QUANT SIGNALS", body="\n".join(body_lines), level="TRADE_OPEN")


def run_hourly_pipeline() -> None:
    """Execute one live cycle end-to-end (fetch → snapshots → exits → entries → persist)."""
    logger.info("⏱️ Starting execution cycle (research-synchronised exit/entry rules)...")
    alerter = AlertService()
    end_dt = pd.Timestamp.now(tz="UTC")
    start_dt = end_dt - pd.Timedelta(days=LOOKBACK_DAYS)

    try:
        ohlc = download_hourly_ohlc(TOP_EU_TICKERS + [EU_GAS_TICKER], start=start_dt, end=end_dt,
                                    min_bars=MIN_PAIR_OBSERVATIONS)
    except MarketDataError as exc:
        logger.error("❌ Failed to fetch market data: %s", exc)
        return

    latest_css_z = _latest_css_zscore(ohlc, start_dt, end_dt)
    snapshots = build_pair_snapshots(ohlc)
    current_dt = ohlc.close.index[-1]
    timestamp_str = str(current_dt.strftime("%Y-%m-%d %H:%M:%S"))
    weather_engine = WeatherForecastVetoEngine(threshold_delta_z=WEATHER_VETO_DELTA_Z)

    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(DUCKDB_PATH))
    try:
        _ensure_schema(conn)
        conn.execute("BEGIN TRANSACTION")
        try:
            records = process_cycle(conn, snapshots, current_dt, latest_css_z, weather_engine)
            if records:
                conn.execute("DELETE FROM hourly_signals WHERE timestamp = ?", [timestamp_str])
                conn.executemany("INSERT INTO hourly_signals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", records)
            conn.execute("COMMIT")
        except (duckdb.Error, StateReconciliationError) as exc:
            conn.execute("ROLLBACK")
            logger.error("❌ Cycle rolled back - state unchanged: %s", exc, exc_info=True)
            alerter.send_message("EXECUTION CYCLE ROLLED BACK", str(exc), level="ERROR")
            return
    finally:
        conn.close()

    try:
        _send_alerts(alerter, records, timestamp_str)
    except requests.RequestException as exc:
        logger.error("❌ Alert dispatch failed: %s", exc)
    open_count = sum(1 for r in records if r[6] in {"BUY_PAIR", "SELL_PAIR", "HOLDING_OPEN"})
    logger.info("✅ Cycle completed. %d pair records | %d open position(s).", len(records), open_count)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    run_hourly_pipeline()
