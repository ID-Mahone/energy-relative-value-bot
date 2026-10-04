"""Streamlit command center: live telemetry (DuckDB), alt-data terminal tabs, research trial registry, CSS analytics.

Terminal tabs (``src/dashboard/components``, DOCUMENTATION.md §4s): maritime GIS (AIS × LNG terminal geofences),
LNG draught analytics + injection calculator, zero-latency REMIT incident ticker (Nord Pool / EEX vs. ENTSO-E TP),
AGSI+ storage monitor, (§4t) the live signal feed of the module-5 event engine (alert / paper mode), (§4v) the
paper-trading tab (simulated fills and PnL of those signals, read from the paper ledger) and (§4w) the quantamental
stat-arb tab (module 5.5: three-statement alpha priors × CVXPY weights - a hypothesis book on uncalibrated priors and a
placeholder covariance, labelled as such; its what-if scenario is marked and never logged). All other numbers shown
are read from persisted state or live feeds - no synthetic placeholders. If a feed is unavailable the dashboard says
so explicitly.
"""

from __future__ import annotations

import concurrent.futures
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import duckdb
import pandas as pd
import streamlit as st
import yfinance as yf

from src.monitoring.code_version import code_version_status

st.set_page_config(page_title="Energy RV Command Center", page_icon="⚡", layout="wide")
logger = logging.getLogger(__name__)

RESTART_HINT = "docker compose restart bot-dashboard bot-scheduler"

try:
    from src.config import (
        DECAY_STOP_GAMMA, DECAY_STOP_HOURS, DUCKDB_PATH, EXIT_Z_REFERENCE, HARD_STOP_LOSS_Z, MAX_ALLOWED_SPREAD_BPS,
        MAX_CONCURRENT_PAIRS, MAX_HOLDING_PERIOD_HOURS, SPREAD_GUARD_THRESHOLDS, SPREAD_SMOOTHING_WINDOW_BARS,
        Z_ENTRY, Z_EXIT,
    )
    from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher, EntsoeFetchError
    from src.data_fetchers.gas_fetcher import GasFetcher
    from src.data_fetchers.multi_region_weather import MultiRegionWeatherFetcher
    from src.features.polars_spark_spread import PolarsSparkSpreadEngine
    from src.research.dsr_calculator import TrialLogError, load_trial_log
    from src.risk.kill_switch import EmergencyKillSwitch
except ImportError as exc:
    # Typical cause: the Streamlit process started before a `git pull`. It re-executes app.py on
    # every interaction but keeps the src.* modules imported at start-up (sys.modules), so names
    # that exist on disk are missing in the loaded modules. Only a process restart resolves it.
    logger.error("❌ Dashboard-Import fehlgeschlagen: %s", exc, exc_info=True)
    st.error(
        "**Dashboard-Code und geladene Module passen nicht zusammen.**\n\n"
        f"`{exc}`\n\n"
        "Ursache ist fast immer ein `git pull` bei laufendem Container: Streamlit führt `app.py` neu aus, "
        "behält aber die beim Start importierten `src.*`-Module. Beheben mit:\n\n"
        f"`{RESTART_HINT}`\n\n"
        f"({code_version_status().describe()})"
    )
    st.stop()

# Terminal components need pydeck + plotly (requirements.txt since §4s). A missing package must not take the
# live/research tabs down: the terminal tabs then show the rebuild command instead.
TERMINAL_IMPORT_ERROR: ImportError | None = None
try:
    from src.dashboard.components.draft_analytics import render_draft_analytics
    from src.dashboard.components.maritime_gis import render_maritime_gis
    from src.dashboard.components.paper_pnl import render_paper_pnl
    from src.dashboard.components.remit_ticker import render_remit_ticker
    from src.dashboard.components.signal_feed import render_signal_feed
    from src.dashboard.components.statarb_portfolio import render_statarb_portfolio
    from src.dashboard.components.storage_monitor import render_storage_monitor
except ImportError as exc:
    logger.error("❌ Terminal-Komponenten nicht importierbar: %s", exc, exc_info=True)
    TERMINAL_IMPORT_ERROR = exc

try:
    from yfinance.exceptions import YFException as _YFException
except ImportError:  # pragma: no cover - older yfinance
    class _YFException(Exception):  # type: ignore[no-redef]
        """Placeholder when yfinance has no exception hierarchy."""


# --- data access ------------------------------------------------------------
def _duckdb_query(sql: str) -> pd.DataFrame:
    if not DUCKDB_PATH.exists():
        return pd.DataFrame()
    try:
        with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
            return con.execute(sql).df()
    except duckdb.Error as exc:
        st.warning(f"DuckDB nicht lesbar: {exc}")
        return pd.DataFrame()


@st.cache_data(ttl=10, show_spinner=False)
def load_duckdb_signals() -> pd.DataFrame:
    """All hourly signal records, newest first."""
    return _duckdb_query("SELECT * FROM hourly_signals ORDER BY timestamp DESC")


@st.cache_data(ttl=10, show_spinner=False)
def load_positions() -> pd.DataFrame:
    """Live position ledger (OPEN and CLOSED)."""
    return _duckdb_query("SELECT * FROM open_positions ORDER BY entry_timestamp DESC")


@st.cache_data(ttl=60, show_spinner=False)
def load_trials() -> pd.DataFrame:
    """Flattened DSR trial registry."""
    try:
        entries = load_trial_log()
    except TrialLogError as exc:
        st.error(f"Trial-Log beschädigt: {exc}")
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for number, entry in enumerate(entries, start=1):
        metrics = entry.get("metrics") or {}
        rows.append({
            "trial": number, "timestamp": entry.get("timestamp"), "description": entry.get("description"),
            "sharpe_ann": metrics.get("sharpe_annualized"), "n_obs": metrics.get("n_obs"),
            "n_trades": metrics.get("n_trades"), "net_pnl_eur": metrics.get("net_pnl_eur"),
            "returns": metrics.get("return_definition"),
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=1800, show_spinner=False)
def load_css_analytics_data() -> pd.DataFrame:
    """90 days of ENTSO-E day-ahead vs TTF gas CSS plus RWE relative strength."""
    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=90)

    def get_power() -> pd.DataFrame:
        try:
            return CachedEntsoeFetcher().fetch_day_ahead(start_dt, end_dt)
        except EntsoeFetchError:
            return pd.DataFrame()

    def get_stocks() -> tuple[pd.DataFrame, pd.DataFrame]:
        try:
            rwe = yf.Ticker("RWE.DE").history(start=start_dt.date(), end=end_dt.date())
            dax = yf.Ticker("^GDAXI").history(start=start_dt.date(), end=end_dt.date())
        except (_YFException, OSError, ValueError, KeyError):
            return pd.DataFrame(), pd.DataFrame()
        for frame in (rwe, dax):
            if not frame.empty:
                frame.index = pd.to_datetime(frame.index).tz_convert("UTC")
        return rwe, dax

    def get_yfinance() -> tuple[pd.DataFrame, tuple[pd.DataFrame, pd.DataFrame]]:
        # yfinance's timezone cache (SQLite via peewee) is not safe for concurrent first use - two parallel
        # yfinance calls raised "peewee.OperationalError: database is locked" on a fresh container. Serialise them.
        return GasFetcher().fetch_ttf_prices(90), get_stocks()

    with concurrent.futures.ThreadPoolExecutor() as executor:
        f_yf = executor.submit(get_yfinance)
        f_power = executor.submit(get_power)
        (df_gas, (df_rwe, df_dax)), df_power = f_yf.result(), f_power.result()

    if df_gas.empty or df_power.empty:
        return pd.DataFrame()
    pl_features = PolarsSparkSpreadEngine(efficiency=0.55).compute_features(df_power, df_gas)
    if pl_features.is_empty():
        return pd.DataFrame()
    df = pl_features.to_pandas().set_index("timestamp")
    df = df[~df.index.duplicated(keep="last")]
    if not df_rwe.empty and not df_dax.empty:
        rwe = df_rwe["Close"].reindex(df.index).ffill()
        dax = df_dax["Close"].reindex(df.index).ffill()
        stock_z = (rwe - rwe.rolling(720, min_periods=48).mean()) / rwe.rolling(720, min_periods=48).std()
        df["rwe_price"], df["stock_zscore"] = rwe, stock_z
        df["discrepancy"] = stock_z - df["css_zscore"]
    return df.tail(720)


@st.cache_data(ttl=900, show_spinner=False)
def load_weather_cluster_telemetry() -> dict[str, pd.DataFrame]:
    """Latest multi-cluster weather frames (empty dict on failure)."""
    return MultiRegionWeatherFetcher().fetch_all_clusters()


# --- sidebar ----------------------------------------------------------------
st.sidebar.header("🛡️ Risk Governance & Kill Switch")
if EmergencyKillSwitch.is_tripped():
    st.sidebar.error("🛑 KILL SWITCH: TRIPPED")
    if st.sidebar.button("🟢 Reset Emergency Lock"):
        EmergencyKillSwitch.reset()
        st.rerun()
else:
    st.sidebar.success("🟢 KILL SWITCH: ARMED & NORMAL")
    if st.sidebar.button("🚨 TRIGGER EMERGENCY KILL SWITCH"):
        EmergencyKillSwitch.trip("Manual Operator Streamlit Override")
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Live-Parameter (src/config.py)")
decay_text = (f"{DECAY_STOP_HOURS:.0f}h / γ={DECAY_STOP_GAMMA:.2f}"
              if DECAY_STOP_HOURS is not None and DECAY_STOP_GAMMA is not None else "deaktiviert")
guard_text = ("per Paar (IS-kalibriert)" if SPREAD_GUARD_THRESHOLDS
              else f"≤ {MAX_ALLOWED_SPREAD_BPS * 1e4:.0f} bps")
st.sidebar.info(
    f"**Z-Entry / Exit / Hard Stop:** ±{Z_ENTRY}σ / ±{Z_EXIT}σ / ±{HARD_STOP_LOSS_Z}σ\n\n"
    f"**Time Stop:** {MAX_HOLDING_PERIOD_HOURS:.0f}h\n\n**Decay Stop:** {decay_text}\n\n"
    f"**Exit-Z-Referenz:** {EXIT_Z_REFERENCE}\n\n"
    f"**Spread Guard:** {guard_text}, W={SPREAD_SMOOTHING_WINDOW_BARS}\n\n"
    f"**Max Concurrent:** {MAX_CONCURRENT_PAIRS} Pairs"
)
_code_status = code_version_status()
if _code_status.drifted:
    st.sidebar.error(f"🔄 {_code_status.describe()}: `{RESTART_HINT}`")
else:
    st.sidebar.caption(f"🧾 {_code_status.describe()}")

st.title("⚡ Energy Relative-Value Command Center")
st.caption("Alert/Paper-Modus · keine validierte Alpha (README) · Terminal-Tabs zeigen Messungen und Hypothesen; "
           "der Signal-Feed (Modul 5) zeigt ungetestete Event-Signale - Alerts, keine Orders; Paper Trading "
           "simuliert deren Ausführung (keine Broker-Orders); Quantamental StatArb (Modul 5.5) zeigt ein Hypothesen-Buch "
           "auf unkalibrierten Priors.")
(tab_live, tab_gis, tab_draft, tab_remit, tab_storage, tab_signals, tab_paper, tab_statarb, tab_research,
 tab_css) = st.tabs([
    "🔴 Live Production Mode", "🗺️ Maritime GIS", "📉 LNG Draft Analytics", "⚡ REMIT Incident Ticker",
    "🛢️ Storage & Regime", "⚡ Live Signal Feed", "🧾 Paper Trading & PnL", "🧮 Quantamental StatArb",
    "🔬 Research & DSR Trial Registry", "⛽ Clean Spark Spread & Gas Analytics",
])


def _terminal_unavailable() -> bool:
    """Show the rebuild hint if the terminal components could not be imported."""
    if TERMINAL_IMPORT_ERROR is None:
        return False
    st.error(f"**Terminal-Komponenten nicht geladen:** `{TERMINAL_IMPORT_ERROR}`\n\n"
             "Neue Abhängigkeiten (pydeck, plotly) → Image neu bauen: "
             "`docker compose up -d --build bot-dashboard`")
    return True

# --- TAB 1: live ------------------------------------------------------------
with tab_live:
    positions = load_positions()
    open_pos = positions[positions["status"] == "OPEN"] if not positions.empty else positions
    closed_pos = positions[positions["status"] == "CLOSED"] if not positions.empty else positions
    is_tripped = EmergencyKillSwitch.is_tripped()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("System Status", "FROZEN 🛑" if is_tripped else "ONLINE 🟢")
    col2.metric("Open Pairs", f"{len(open_pos)}/{MAX_CONCURRENT_PAIRS}")
    col3.metric("Closed Trades", len(closed_pos))
    if not closed_pos.empty and "pnl_proxy" in closed_pos.columns:
        col4.metric("Ø Net PnL Proxy / Trade", f"{closed_pos['pnl_proxy'].mean() * 100:+.2f}%")
    else:
        col4.metric("Ø Net PnL Proxy / Trade", "n/a")

    st.subheader("📒 Position Ledger (DuckDB)")
    if positions.empty:
        st.info("ℹ️ Noch keine Positionen im Live-Ledger.")
    else:
        st.dataframe(positions, width="stretch")

    st.markdown("---")
    st.subheader("📡 Live Quant Telemetry & Pair Z-Scores")
    df_signals = load_duckdb_signals()
    if df_signals.empty:
        st.info("ℹ️ Noch keine Signale - der nächste Zyklus läuft zur Minute 5 während der XETRA-Handelszeit.")
    else:
        latest_ts = str(df_signals["timestamp"].iloc[0])
        df_latest = df_signals[df_signals["timestamp"] == latest_ts]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Monitored Universe", f"{len(df_latest)} Pairs", delta=f"Stamp: {latest_ts[-8:]}")
        m2.metric("Cointegrated (p < 0.05)", int((df_latest["beta"] < 0.05).sum()))
        m3.metric("Active Trade Signals", int(df_latest["signal"].isin(["BUY_PAIR", "SELL_PAIR"]).sum()))
        m4.metric("Vetoed / Guarded", int(df_latest["veto_active"].astype(bool).sum()))

        pivot = df_signals.pivot_table(index="timestamp", columns="pair", values="z_score", aggfunc="last").sort_index().tail(168)
        pivot[f"Upper (+{Z_ENTRY}σ)"] = Z_ENTRY
        pivot[f"Lower (-{Z_ENTRY}σ)"] = -Z_ENTRY
        st.line_chart(pivot)

        def highlight_signals(val: str) -> str:
            styles = {
                "BUY_PAIR": "background-color: #1e4620; color: white; font-weight: bold;",
                "SELL_PAIR": "background-color: #1e4620; color: white; font-weight: bold;",
                "VETOED": "background-color: #5a1e1e; color: white;",
                "HARD_STOP_RISK": "background-color: #8b0000; color: white; font-weight: bold;",
            }
            return styles.get(val, "")

        cols = [c for c in ["timestamp", "pair", "z_score", "signal", "beta", "veto_active", "veto_reason"]
                if c in df_latest.columns]
        st.dataframe(df_latest[cols].style.map(highlight_signals, subset=["signal"]), width="stretch")

    st.markdown("---")
    st.subheader("🌦️ Multi-Cluster Weather Telemetry")
    weather_data = load_weather_cluster_telemetry()
    valid_clusters = {name: df for name, df in weather_data.items() if not df.empty}
    if valid_clusters:
        w_cols = st.columns(4)
        for idx, (name, df_w) in enumerate(valid_clusters.items()):
            with w_cols[idx % 4]:
                st.metric(f"Cluster {name}", f"Wind: {df_w['wind_power_factor'].iloc[-1] * 100:.1f}%",
                          delta=f"Solar: {df_w['solar_power_factor'].iloc[-1] * 100:.1f}%")
    else:
        st.caption("Weather-Feed aktuell nicht verfügbar.")

# --- terminal tabs -------------------------------------------------------------
with tab_gis:
    if not _terminal_unavailable():
        render_maritime_gis()

with tab_draft:
    if not _terminal_unavailable():
        render_draft_analytics()

with tab_remit:
    if not _terminal_unavailable():
        render_remit_ticker()

with tab_storage:
    if not _terminal_unavailable():
        render_storage_monitor()

with tab_signals:
    if not _terminal_unavailable():
        render_signal_feed()

with tab_paper:
    if not _terminal_unavailable():
        render_paper_pnl()

with tab_statarb:
    if not _terminal_unavailable():
        render_statarb_portfolio()

# --- TAB: research ------------------------------------------------------------
with tab_research:
    st.subheader("🔬 Multiple-Testing Registry (data/dsr_trial_log.json)")
    st.caption("Jede OOS-Evaluation wird registriert; N fließt in die Deflated Sharpe Ratio ein. "
               "Validierung erst bei DSR > 95 % (siehe walk_forward_decay_stop.py).")
    trials = load_trials()
    if trials.empty:
        st.info("Noch keine registrierten Trials.")
    else:
        st.metric("Registrierte Trials (N)", len(trials))
        st.dataframe(trials, width="stretch")

# --- TAB: CSS -------------------------------------------------------------------
with tab_css:
    st.subheader("⛽ Clean Spark Spread (CSS)")
    st.caption("ENTSO-E DE-LU Day-Ahead (stündlich) vs. TTF Gas (η = 0.55)")
    df_css = load_css_analytics_data()
    if df_css.empty:
        st.error("❌ TTF-Gas- oder ENTSO-E-Feed nicht verfügbar - keine Anzeige (keine synthetischen Ersatzdaten).")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("DE-LU Power Day-Ahead", f"{df_css['power_price'].iloc[-1]:.2f} €/MWh")
        c2.metric("TTF Gas", f"{df_css['gas_price'].iloc[-1]:.2f} €/MWh")
        c3.metric("Clean Spark Spread", f"{df_css['css'].iloc[-1]:.2f} €/MWh",
                  delta=f"{df_css['css_zscore'].iloc[-1]:.2f}σ Z-Score")
        chart1, chart2 = st.columns(2)
        with chart1:
            st.markdown("#### 📊 CSS & Z-Score")
            st.line_chart(df_css[["css", "css_zscore"]])
        with chart2:
            st.markdown("#### ⚡ Power vs. TTF Gas")
            st.line_chart(df_css[["power_price", "gas_price"]])
        if "discrepancy" in df_css.columns:
            st.markdown("#### 🎯 RWE Stock-Z vs. CSS-Z (Δ Z)")
            st.line_chart(df_css[["discrepancy", "stock_zscore", "css_zscore"]])
