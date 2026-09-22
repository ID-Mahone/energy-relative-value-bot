"""Stündliche Execution-Pipeline: Signal-Generierung, CSS-/Weather-Veto,
Corwin-Schultz Spread-Guard und DuckDB-basierte State-Reconciliation für
offene Paar-Positionen (Finding 4 Fix: Max-Concurrent-Pairs war zustandslos).
"""

import logging
import duckdb
import pandas as pd
import numpy as np
import yfinance as yf
import itertools
from pathlib import Path
from typing import Any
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
MAX_HOLDING_PERIOD_HOURS = 48  # NOTE: noch nicht durchgesetzt - separates Follow-up, siehe Chat
MAX_CONCURRENT_PAIRS = 3
FUNDAMENTAL_VETO_Z = 1.5
MAX_ALLOWED_SPREAD_BPS = 0.0008

NOTIFY_SIGNALS = ["BUY_PAIR", "SELL_PAIR", "HARD_STOP_RISK", "CLOSED_REVERSAL", "CLOSED_HARD_STOP"]


def corwin_schultz_spread(high: pd.Series, low: pd.Series) -> float:
    """
    Schätzt den effektiven Bid-Ask-Spread aus OHLC-Daten (Corwin & Schultz, 2012).
    Nutzt 2 aufeinanderfolgende Bars, um Volatilität von Spread zu trennen.
    """
    if len(high) < 2 or len(low) < 2:
        return 0.0005  # Fallback 5 bps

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


def _ensure_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Erstellt `hourly_signals` (defensiv, sonst nur von persistence.py angelegt)
    und die neue `open_positions`-Tabelle, falls sie noch nicht existieren.
    """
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
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS open_positions (
            pair VARCHAR NOT NULL,
            stock_a VARCHAR NOT NULL,
            stock_b VARCHAR NOT NULL,
            direction VARCHAR NOT NULL,
            entry_timestamp VARCHAR NOT NULL,
            entry_z_score DOUBLE NOT NULL,
            entry_price_a DOUBLE NOT NULL,
            entry_price_b DOUBLE NOT NULL,
            status VARCHAR NOT NULL DEFAULT 'OPEN',
            exit_timestamp VARCHAR,
            exit_z_score DOUBLE,
            exit_price_a DOUBLE,
            exit_price_b DOUBLE,
            exit_reason VARCHAR,
            pnl_proxy DOUBLE
        )
    """)


def _load_open_positions(conn: duckdb.DuckDBPyConnection) -> dict[str, dict[str, Any]]:
    """Lädt alle aktuell offenen Paar-Positionen aus DuckDB, keyed by 'STOCK_A/STOCK_B'.

    Dies ist die einzige Quelle der Wahrheit für den Max-Concurrent-Pairs-Guard -
    kein In-Memory-Zähler mehr, der bei jedem Hourly-Run auf 0 zurückfällt.
    """
    try:
        rows = conn.execute("""
            SELECT pair, stock_a, stock_b, direction, entry_timestamp,
                   entry_z_score, entry_price_a, entry_price_b
            FROM open_positions
            WHERE status = 'OPEN'
        """).fetchall()
    except Exception as e:
        logger.error(f"❌ Failed to load open_positions state from DuckDB: {e}")
        return {}

    columns = [
        "pair", "stock_a", "stock_b", "direction", "entry_timestamp",
        "entry_z_score", "entry_price_a", "entry_price_b",
    ]
    return {row[0]: dict(zip(columns, row)) for row in rows}


def _open_position(
    conn: duckdb.DuckDBPyConnection,
    pair_id: str,
    stock_a: str,
    stock_b: str,
    direction: str,
    entry_z: float,
    entry_price_a: float,
    entry_price_b: float,
    timestamp_str: str,
) -> None:
    """Persistiert eine neu eröffnete Paar-Position in DuckDB (status='OPEN')."""
    try:
        conn.execute(
            """
            INSERT INTO open_positions
                (pair, stock_a, stock_b, direction, entry_timestamp,
                 entry_z_score, entry_price_a, entry_price_b, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
            """,
            [pair_id, stock_a, stock_b, direction, timestamp_str, entry_z, entry_price_a, entry_price_b],
        )
    except Exception as e:
        logger.error(f"❌ Failed to persist new position {pair_id} to DuckDB: {e}")


def _close_position(
    conn: duckdb.DuckDBPyConnection,
    pair_id: str,
    position: dict[str, Any],
    exit_z: float,
    exit_price_a: float,
    exit_price_b: float,
    est_pair_spread: float,
    reason: str,
    timestamp_str: str,
) -> float:
    """Schließt eine offene Position (soft-delete via status='CLOSED', Historie bleibt erhalten).

    Berechnet einen ratio-basierten PnL-Proxy, NETTO der geschätzten Round-Trip-Kosten
    (2x Corwin-Schultz-Spread für Entry+Exit). Das ist eine Approximation für Monitoring/
    Telegram-Alerts - kein Ersatz für echte Fill-basierte PnL aus Broker/Position-Manager,
    da auf dieser Signal-Layer kein reales Kapital alloziert wird.
    """
    entry_ratio = position["entry_price_a"] / position["entry_price_b"]
    exit_ratio = exit_price_a / exit_price_b

    if position["direction"] == "BUY_PAIR":
        raw_return = (exit_ratio / entry_ratio) - 1.0
    else:  # SELL_PAIR
        raw_return = (entry_ratio / exit_ratio) - 1.0

    net_return = raw_return - (2.0 * est_pair_spread)  # Entry + Exit Kosten (Execution Reality)

    try:
        conn.execute(
            """
            UPDATE open_positions
            SET status = 'CLOSED', exit_timestamp = ?, exit_z_score = ?,
                exit_price_a = ?, exit_price_b = ?, exit_reason = ?, pnl_proxy = ?
            WHERE pair = ? AND status = 'OPEN'
            """,
            [timestamp_str, exit_z, exit_price_a, exit_price_b, reason, net_return, pair_id],
        )
    except Exception as e:
        logger.error(f"❌ Failed to close position {pair_id} in DuckDB: {e}")

    logger.info(
        f"🔻 CLOSED {pair_id} ({position['direction']}) | Reason: {reason} | "
        f"Z {position['entry_z_score']:.2f} -> {exit_z:.2f} | Net PnL Proxy: {net_return:+.2%}"
    )
    return net_return


def run_hourly_pipeline() -> None:
    """Führt den stündlichen Signal- und State-Reconciliation-Zyklus aus."""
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
    timestamp_str = str(df_close.index[-1].strftime("%Y-%m-%d %H:%M:%S"))

    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(DUCKDB_PATH))

    try:
        _ensure_schema(conn)

        # --- STATE RECONCILIATION: reale offene Positionen laden, kein In-Memory-Zähler ---
        open_positions_map = _load_open_positions(conn)
        current_open_count = len(open_positions_map)
        logger.info(f"📒 State Reconciliation: {current_open_count} offene Position(en) aus DuckDB geladen.")

        records: list[tuple] = []

        for stock_a, stock_b in pair_combinations:
            pair_id = f"{stock_a}/{stock_b}"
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

            # Dynamischer Corwin-Schultz Spread Estimator + Floor (5 bps)
            spread_a = max(corwin_schultz_spread(df_high[stock_a].loc[common_idx], df_low[stock_a].loc[common_idx]), 0.0005)
            spread_b = max(corwin_schultz_spread(df_high[stock_b].loc[common_idx], df_low[stock_b].loc[common_idx]), 0.0005)
            est_pair_spread = (spread_a + spread_b) / 2.0

            existing_position = open_positions_map.get(pair_id)

            # ============================================================
            # ZWEIG 1: Paar hat bereits eine offene Position -> NUR Exit prüfen.
            # ============================================================
            if existing_position is not None:
                exit_reversal = abs(latest_z) <= Z_EXIT
                hard_stop = abs(latest_z) >= HARD_STOP_LOSS_Z

                if exit_reversal or hard_stop:
                    close_reason = "CLOSED_HARD_STOP" if hard_stop else "CLOSED_REVERSAL"
                    pnl_proxy = _close_position(
                        conn, pair_id, existing_position, latest_z,
                        p1_latest, p2_latest, est_pair_spread, close_reason, timestamp_str,
                    )
                    final_signal = close_reason
                    veto_active = False
                    veto_reason = f"Net PnL Proxy: {pnl_proxy:+.2%}"
                    current_open_count -= 1
                    del open_positions_map[pair_id]
                else:
                    final_signal = "HOLDING_OPEN"
                    veto_active = False
                    veto_reason = (
                        f"Open {existing_position['direction']} since "
                        f"{existing_position['entry_timestamp']} (Entry Z={existing_position['entry_z_score']:.2f})"
                    )

                records.append((
                    timestamp_str, pair_id, p1_latest, p2_latest,
                    round(p_val, 4), round(latest_z, 2), final_signal, veto_active, veto_reason,
                ))
                continue

            # ============================================================
            # ZWEIG 2: Kein offenes Paar -> normale Entry/Veto-Logik.
            # ============================================================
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
                elif current_open_count >= MAX_CONCURRENT_PAIRS:
                    veto_active = True
                    veto_reason = f"Max Concurrent Pairs Reached ({current_open_count}/{MAX_CONCURRENT_PAIRS}, DB-reconciled)"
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
                _open_position(
                    conn, pair_id, stock_a, stock_b, final_signal,
                    latest_z, p1_latest, p2_latest, timestamp_str,
                )
                open_positions_map[pair_id] = {
                    "pair": pair_id, "stock_a": stock_a, "stock_b": stock_b,
                    "direction": final_signal, "entry_timestamp": timestamp_str,
                    "entry_z_score": latest_z, "entry_price_a": p1_latest, "entry_price_b": p2_latest,
                }
                current_open_count += 1

            records.append((
                timestamp_str, pair_id, p1_latest, p2_latest,
                round(p_val, 4), round(latest_z, 2), final_signal, veto_active, veto_reason,
            ))

        if records:
            conn.execute("DELETE FROM hourly_signals WHERE timestamp = ?", [timestamp_str])
            conn.executemany("INSERT INTO hourly_signals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);", records)

            active_signals = [r for r in records if r[6] in NOTIFY_SIGNALS]
            if active_signals:
                icon_map = {
                    "BUY_PAIR": "🟢", "SELL_PAIR": "🔴",
                    "CLOSED_REVERSAL": "✅", "CLOSED_HARD_STOP": "🛑",
                }
                body_lines = [f"*Timestamp:* `{timestamp_str}` UTC\n"]
                for r in active_signals:
                    pair, _, _, p_val, z, sig, _, reason = r[1:]
                    icon = icon_map.get(sig, "⚠️")
                    body_lines.append(f"{icon} *{pair}*: `{sig}`")
                    body_lines.append(f"└ Z-Score: `{z}` | Co-int p: `{p_val}` | {reason}\n")

                alerter.send_message(title="LIVE QUANT SIGNALS", body="\n".join(body_lines), level="TRADE_OPEN")

        logger.info(
            f"✅ Pipeline run completed. {len(records)} Paar-Konfigurationen verarbeitet | "
            f"{current_open_count} offene Position(en) nach Reconciliation."
        )

    finally:
        conn.close()


if __name__ == "__main__":
    run_hourly_pipeline()
