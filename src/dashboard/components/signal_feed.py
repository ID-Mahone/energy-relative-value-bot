"""Live signal feed: every TradeSignal of module 5 (``data/signals_log.json``) - table, KPI cards, confidence visualizer.

Display layer of the event-driven signal engine (DOCUMENTATION.md §4t). It reads the signal log only - through
``SignalLog`` (schema and every record validated) - and draws nothing it did not read: no price, no return, no new
rule. A signal is a hypothesis of the alert / paper engine; the confidence is a deterministic, *uncalibrated* score
(not a probability), and no signal rule has been tested against returns (paper §6.2: a forward test is trial N ≥ 8).

* **KPI cards** - signals in the window, active BUY : SELL (active = directional and not risk-gated), risk-gated
  count, mean confidence of the active signals.
* **Confidence visualizer** - a meter (Plotly bullet gauge) of the mean active confidence and one bar per signal
  (identity = action: BUY blue, SELL orange, NEUTRAL grey - categorical slots of the dashboard palette, not the
  reserved status colours; risk-gated bars hatched, so the state never rests on colour alone).
* **Table** - newest first, confidence as a progress column; the latest card exactly as the alert manager sends it.

Causal display: only signals stamped ≤ now are shown.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import pandas as pd
import plotly.graph_objects as go

from src.dashboard.components.common import (
    MUTED_GRAY,
    SERIES_BLUE,
    SERIES_ORANGE,
    TEXT_SECONDARY,
    file_signature,
    fmt_utc,
    is_missing,
    records,
)
from src.notifications.alert_manager import ACTION_EMOJI, GATED_EMOJI, format_signal_card
from src.signals.event_engine import (
    ACTIONS,
    BUY,
    NEUTRAL,
    SELL,
    SIGNALS_LOG_PATH,
    SPEC,
    TRIGGER_SOURCES,
    SignalLog,
    SignalLogError,
    TradeSignal,
    iso_utc,
)

logger = logging.getLogger(__name__)

FEED_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp", "action", "target_instrument", "volume_mwh", "confidence_score", "trigger_source", "risk_gated",
    "reasoning", "event_ref", "signal_id")
TABLE_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp", "badge", "target_instrument", "volume_mwh", "confidence_score", "trigger_source", "reasoning",
    "event_ref", "signal_id")
WINDOWS: Final[dict[str, pd.Timedelta | None]] = {
    "24 h": pd.Timedelta(hours=24), "7 Tage": pd.Timedelta(days=7), "30 Tage": pd.Timedelta(days=30), "Alle": None}
DEFAULT_WINDOW: Final[str] = "7 Tage"
ACTION_COLOURS: Final[dict[str, str]] = {BUY: SERIES_BLUE, SELL: SERIES_ORANGE, NEUTRAL: MUTED_GRAY}
GATED_PATTERN: Final[str] = "/"
MAX_BARS: Final[int] = 40


class SignalFeedError(ValueError):
    """Invalid feed input (naive time, unknown filter value)."""


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------
def signals_frame(signals: Sequence[TradeSignal]) -> pd.DataFrame:
    """Signals → frame (``FEED_COLUMNS``, UTC timestamps), newest first."""
    if not signals:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in FEED_COLUMNS})
    frame = pd.DataFrame([{c: getattr(s, c) for c in FEED_COLUMNS} for s in signals])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["volume_mwh"] = frame["volume_mwh"].astype(float)
    frame["confidence_score"] = frame["confidence_score"].astype(float)
    frame["risk_gated"] = frame["risk_gated"].astype(bool)
    return frame.sort_values(["timestamp", "signal_id"], ascending=False, kind="stable").reset_index(drop=True)


def load_signal_frame(path: Path = SIGNALS_LOG_PATH) -> tuple[pd.DataFrame, str | None]:
    """The validated log as a frame, or an empty frame and the reason it could not be read."""
    try:
        return signals_frame(SignalLog(path).read()), None
    except SignalLogError as exc:
        logger.error("❌ Signal-Log nicht lesbar: %s", exc)
        return signals_frame([]), str(exc)
    except OSError as exc:
        logger.error("❌ Signal-Log nicht lesbar: %s", exc)
        return signals_frame([]), f"{type(exc).__name__}: {exc}"


def filter_signals(frame: pd.DataFrame, *, now: pd.Timestamp, window: pd.Timedelta | None = None,
                   triggers: Sequence[str] | None = None, actions: Sequence[str] | None = None,
                   include_gated: bool = True) -> pd.DataFrame:
    """Signals stamped in ``(now − window, now]`` (all up to ``now`` without a window) matching the filters.

    Raises:
        SignalFeedError: naive ``now`` or an unknown trigger / action.
    """
    if now.tzinfo is None:
        raise SignalFeedError("now muss zeitzonenbehaftet sein (UTC).")
    unknown = set(triggers or ()) - set(TRIGGER_SOURCES) | set(actions or ()) - set(ACTIONS)
    if unknown:
        raise SignalFeedError(f"Unbekannte Filterwerte: {sorted(unknown)}.")
    if frame.empty:
        return frame.copy()
    stamps = pd.DatetimeIndex(frame["timestamp"])
    keep = stamps <= now
    if window is not None:
        keep &= stamps > now - window
    if triggers is not None:
        keep &= frame["trigger_source"].isin(list(triggers)).to_numpy()
    if actions is not None:
        keep &= frame["action"].isin(list(actions)).to_numpy()
    if not include_gated:
        keep &= ~frame["risk_gated"].to_numpy(dtype=bool)
    return frame[keep].reset_index(drop=True)


def feed_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    """KPI values: totals per action, risk-gated count, active BUY/SELL (directional, not gated), their ratio
    (``inf`` with no active SELL, NaN with neither) and the mean confidence of the active signals."""
    if frame.empty:
        return {"total": 0, "buy": 0, "sell": 0, "neutral": 0, "gated": 0, "active_buy": 0, "active_sell": 0,
                "buy_sell_ratio": math.nan, "mean_active_confidence": math.nan}
    action = frame["action"]
    gated = frame["risk_gated"].astype(bool)
    active = ~gated & action.isin([BUY, SELL])
    active_buy = int((active & (action == BUY)).sum())
    active_sell = int((active & (action == SELL)).sum())
    if active_sell:
        ratio = active_buy / active_sell
    else:
        ratio = math.inf if active_buy else math.nan
    mean_conf = float(frame.loc[active, "confidence_score"].mean()) if active.any() else math.nan
    return {"total": int(len(frame)), "buy": int((action == BUY).sum()), "sell": int((action == SELL).sum()),
            "neutral": int((action == NEUTRAL).sum()), "gated": int(gated.sum()), "active_buy": active_buy,
            "active_sell": active_sell, "buy_sell_ratio": ratio, "mean_active_confidence": mean_conf}


def fmt_ratio(ratio: float) -> str:
    """BUY : SELL ratio text (``∞`` without SELL, ``–`` without either)."""
    if math.isnan(ratio):
        return "–"
    if math.isinf(ratio):
        return "∞"
    return f"{ratio:.2f}"


def badge_text(action: str, gated: bool) -> str:
    """``🚀 BUY`` / ``⚠️ RISK GATED · 📉 SELL`` (icon + label, never colour alone)."""
    text = f"{ACTION_EMOJI[action]} {action}"
    return f"{GATED_EMOJI} RISK GATED · {text}" if gated else text


def signal_from_row(row: dict[str, Any]) -> TradeSignal:
    """Rebuild the signal of one feed row (same ``signal_id``)."""
    ref = row.get("event_ref")
    return TradeSignal(
        timestamp=iso_utc(pd.Timestamp(row["timestamp"])), target_instrument=str(row["target_instrument"]),
        action=row["action"], volume_mwh=float(row["volume_mwh"]), confidence_score=float(row["confidence_score"]),
        trigger_source=row["trigger_source"], reasoning=str(row["reasoning"]), risk_gated=bool(row["risk_gated"]),
        event_ref=None if is_missing(ref) else str(ref), signal_id=str(row["signal_id"]))


def table_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Display table (``TABLE_COLUMNS``)."""
    out = frame.copy()
    out["badge"] = [badge_text(a, bool(g)) for a, g in zip(out["action"], out["risk_gated"], strict=True)]
    out["volume_mwh"] = out["volume_mwh"].astype(float).round().astype("int64")
    return out.loc[:, list(TABLE_COLUMNS)]


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------
def build_confidence_bars(frame: pd.DataFrame, *, limit: int = MAX_BARS) -> go.Figure:
    """One bar per signal (oldest → newest of the latest ``limit``): height = confidence, colour = action,
    hatched overlay = risk-gated. The legend shows one plain swatch per action plus the hatch key; clicking an action
    toggles its gated and free bars together (``legendgroup``)."""
    data = frame.head(limit).iloc[::-1].reset_index(drop=True)
    labels = [f"{fmt_utc(t, '%m-%d %H:%M:%S')}<br>{i}" for t, i in zip(data["timestamp"], data["target_instrument"],
                                                                         strict=True)]
    data = data.assign(label=labels)
    fig = go.Figure()
    for action in ACTIONS:
        part = data[data["action"] == action]
        if part.empty:
            continue
        colour = ACTION_COLOURS[action]
        fig.add_trace(go.Bar(x=[None], y=[None], name=action, legendgroup=action, marker={"color": colour},
                             hoverinfo="skip"))
        for gated in (False, True):
            subset = part[part["risk_gated"].astype(bool) == gated]
            if subset.empty:
                continue
            pattern: dict[str, Any] = {"shape": GATED_PATTERN if gated else "", "fillmode": "overlay",
                                       "fgcolor": "#1a1a19", "size": 7, "solidity": 0.45}
            fig.add_trace(go.Bar(
                x=subset["label"], y=subset["confidence_score"], name=f"{action} · {'gated' if gated else 'aktiv'}",
                legendgroup=action, showlegend=False,
                marker={"color": colour, "cornerradius": 4, "pattern": pattern},
                customdata=list(zip(subset["trigger_source"], subset["volume_mwh"], strict=True)),
                hovertemplate="%{x}<br>" + badge_text(action, gated) + " · Konfidenz %{y:.0%}<br>Auslöser "
                              "%{customdata[0]}<br>Volumen %{customdata[1]:,.0f} MWh<extra></extra>"))
    if data["risk_gated"].astype(bool).any():
        fig.add_trace(go.Bar(x=[None], y=[None], name="Risk gated (schraffiert)",
                             marker={"color": MUTED_GRAY, "pattern": {"shape": GATED_PATTERN, "fillmode": "overlay",
                                                                      "fgcolor": "#1a1a19", "solidity": 0.45}},
                             hoverinfo="skip"))
    fig.update_layout(height=340, margin={"l": 10, "r": 10, "t": 30, "b": 10}, barmode="overlay", bargap=0.3,
                      legend={"orientation": "h", "y": 1.12, "x": 0},
                      xaxis={"type": "category", "categoryorder": "array", "categoryarray": labels,
                             "showgrid": False, "tickfont": {"color": TEXT_SECONDARY, "size": 10}},
                      yaxis={"title": "Konfidenz (unkalibriert)", "range": [0, 1], "tickformat": ".0%",
                             "gridcolor": "rgba(195,194,183,0.12)"})
    return fig


def build_confidence_gauge(mean_confidence: float, n_active: int) -> go.Figure:
    """Meter of the mean confidence of the active signals (bullet gauge, 0-100 %)."""
    value = None if math.isnan(mean_confidence) else mean_confidence * 100
    fig = go.Figure(go.Indicator(
        mode="number+gauge", value=value, number={"suffix": " %", "valueformat": ".0f"},
        title={"text": f"Ø Konfidenz<br>aktiv, n = {n_active}", "font": {"size": 12, "color": TEXT_SECONDARY}},
        gauge={"shape": "bullet", "axis": {"range": [0, 100], "ticksuffix": " %"},
               "bar": {"color": SERIES_BLUE, "thickness": 0.6}, "bgcolor": "rgba(139,138,132,0.18)",
               "borderwidth": 0}))
    fig.update_layout(height=110, margin={"l": 170, "r": 30, "t": 20, "b": 20})
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Streamlit
# ---------------------------------------------------------------------------------------------------------------------
def render_signal_feed(*, log_path: Path = SIGNALS_LOG_PATH, now: pd.Timestamp | None = None,
                       key_prefix: str = "signals", refresh_seconds: int | None = 30) -> None:
    """Draw the signal feed tab; refreshes itself every ``refresh_seconds`` (Streamlit fragment)."""
    import streamlit as st

    @st.cache_resource(max_entries=4, show_spinner=False)
    def _cached_frame(signature: tuple[tuple[str, int, int], ...], path: str) -> tuple[pd.DataFrame, str | None]:
        return load_signal_frame(Path(path))

    st.subheader("⚡ Live Signal Feed - Event-Driven Alpha Engine (Modul 5)")
    c1, c2, c3, c4 = st.columns([1, 2, 2, 1])
    window_label = c1.selectbox("Fenster", list(WINDOWS), index=list(WINDOWS).index(DEFAULT_WINDOW),
                                key=f"{key_prefix}_window")
    triggers = c2.multiselect("Auslöser", list(TRIGGER_SOURCES), default=list(TRIGGER_SOURCES),
                              key=f"{key_prefix}_triggers")
    actions = c3.multiselect("Aktion", list(ACTIONS), default=list(ACTIONS), key=f"{key_prefix}_actions")
    include_gated = c4.toggle("Gated zeigen", value=True, key=f"{key_prefix}_gated")

    def body() -> None:
        current = pd.Timestamp.now(tz="UTC") if now is None else now
        frame, problem = _cached_frame(file_signature([log_path]), str(log_path))
        if problem is not None:
            st.error(f"❌ Signal-Log nicht lesbar: {problem}")
            return
        if frame.empty:
            st.info(f"ℹ️ Noch keine Signale in `{log_path}`. Engine starten: "
                    "`docker compose --profile remit --profile signals up -d bot-remit-primary bot-signal-engine` "
                    "(Alerts: `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` / `WEBHOOK_URL` in `.env`).")
            return
        view = filter_signals(frame, now=current, window=WINDOWS[window_label], triggers=triggers, actions=actions,
                              include_gated=include_gated)
        k = feed_metrics(view)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Signals", k["total"], delta=f"{k['buy']} BUY · {k['sell']} SELL · {k['neutral']} NEUTRAL",
                  delta_color="off")
        m2.metric("Aktiv BUY : SELL", f"{k['active_buy']} : {k['active_sell']}",
                  delta=f"Ratio {fmt_ratio(k['buy_sell_ratio'])}", delta_color="off",
                  help="Aktiv = BUY/SELL ohne Risk Gate.")
        m3.metric("⚠️ Risk-Gated", k["gated"],
                  delta=f"{k['gated'] / k['total']:.0%} der Signale" if k["total"] else None, delta_color="off")
        m4.metric("Ø Konfidenz aktiv", "–" if math.isnan(k["mean_active_confidence"])
                  else f"{k['mean_active_confidence']:.0%}")
        st.caption(f"Stand {fmt_utc(current)} · {len(frame):,} Signale im Log · Spezifikation `{SPEC.version}` "
                   f"({SPEC.mode}) · Konfidenz = deterministischer, unkalibrierter Score - keine Wahrscheinlichkeit, "
                   "keine validierte Alpha.")
        if view.empty:
            st.info("Keine Signale im Fenster für die gewählten Filter.")
            return
        st.plotly_chart(build_confidence_gauge(k["mean_active_confidence"], k["active_buy"] + k["active_sell"]),
                        key=f"{key_prefix}_gauge")
        st.plotly_chart(build_confidence_bars(view), key=f"{key_prefix}_bars")
        st.dataframe(
            table_frame(view), hide_index=True, key=f"{key_prefix}_table",
            column_config={
                "timestamp": st.column_config.DatetimeColumn("Zeit (UTC)", format="YYYY-MM-DD HH:mm:ss"),
                "badge": st.column_config.TextColumn("Signal"),
                "target_instrument": st.column_config.TextColumn("Instrument"),
                "volume_mwh": st.column_config.NumberColumn("Volumen (MWh)", format="localized"),
                "confidence_score": st.column_config.ProgressColumn("Konfidenz", min_value=0.0, max_value=1.0,
                                                                    format="percent"),
                "trigger_source": st.column_config.TextColumn("Auslöser"),
                "reasoning": st.column_config.TextColumn("Begründung", width="large"),
                "event_ref": st.column_config.TextColumn("Ereignis"),
                "signal_id": st.column_config.TextColumn("ID"),
            })
        with st.expander("Neueste Alert-Karte im Fenster (wie versendet)"):
            st.markdown(format_signal_card(signal_from_row(records(view.head(1))[0]), "markdown"))

    if refresh_seconds:
        st.fragment(run_every=refresh_seconds)(body)()
    else:
        body()
