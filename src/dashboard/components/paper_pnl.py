"""Paper trading & PnL: the simulated executions of the module-5 signals (``data/paper_trades.json``) - table, sparklines.

Display layer of the paper-trading engine (``src.execution.paper_trader``, DOCUMENTATION.md §4v). It reads the paper
ledger only - prices and PnL as the paper trader recorded them - and never requests a price itself: the tab stays fast
and draws nothing it did not read. Every number is a simulation on a sparse, delayed Yahoo proxy (``TTF=F``) with a
frozen protocol (fill = first quote after T0 + 0.05 EUR/MWh adverse slippage, 720 MWh, 72 h window) - not a broker fill
and not validated alpha.

* **KPI row** - current TTF quote (weekend: Friday close), open positions with their MTM, closed with the realised PnL,
  orders waiting for their first quote.
* **Table** - every executed signal (PENDING / OPEN / CLOSED), newest first: signal time, action, status, entry price,
  current price, PnL in EUR - green above 0, red below 0, always signed (+ / −), so the sign never rests on colour.
  Rejected (NEUTRAL, risk-gated, no price proxy) and expired orders are listed separately with the reason.
* **Sparklines** - one small chart per signal for the latest five: PnL path since T0 (step line - a price holds until
  the next print), zero line, 72 h window mark, end value labelled.

Causal display: only records whose signal time is ≤ now are shown.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pandas as pd
import plotly.graph_objects as go  # type: ignore[import-untyped, unused-ignore]

from src.dashboard.components.common import (
    DIVERGING_WARM,
    MISSING_TEXT,
    MUTED_GRAY,
    STATUS_GOOD,
    TEXT_SECONDARY,
    file_signature,
    fmt_duration,
    fmt_utc,
    is_missing,
)
from src.execution.paper_trader import (
    CLOSED,
    EXPIRED,
    OPEN,
    PAPER_LEDGER_PATH,
    PAPER_SPEC,
    PENDING,
    REJECTED,
    ExecutionRecord,
    LedgerSnapshot,
    PaperLedger,
    PaperLedgerError,
)
from src.notifications.alert_manager import ACTION_EMOJI

if TYPE_CHECKING:
    from pandas.io.formats.style import Styler

logger = logging.getLogger(__name__)

# PnL polarity: green / red text and line colours, both ≥ 5:1 on the dark surface (#111110); every PnL is also signed
# and carries ▲ / ▼, so gain / loss never rests on colour alone (deutan ΔE 7.1 → secondary encoding required).
PNL_POSITIVE: Final[str] = STATUS_GOOD
PNL_NEGATIVE: Final[str] = DIVERGING_WARM
PNL_FLAT: Final[str] = MUTED_GRAY
SURFACE: Final[str] = "#111110"
GRID: Final[str] = "rgba(195,194,183,0.18)"
EXECUTED_STATUSES: Final[tuple[str, ...]] = (PENDING, OPEN, CLOSED)
NOT_EXECUTED_STATUSES: Final[tuple[str, ...]] = (REJECTED, EXPIRED)
STATUS_LABELS: Final[dict[str, str]] = {
    PENDING: "⏳ wartet auf Fill", OPEN: "📈 offen", CLOSED: "🏁 geschlossen", EXPIRED: "⌛ verfallen",
    REJECTED: "⛔ nicht ausgeführt"}
TABLE_COLUMNS: Final[tuple[str, ...]] = (
    "signal_time", "action", "status", "entry_price", "current_price", "pnl_eur", "instrument", "fill_time",
    "trigger_source", "signal_id")
SPARKLINES: Final[int] = 5
STALE_LEDGER: Final[pd.Timedelta] = pd.Timedelta(minutes=15)
START_HINT: Final[str] = "docker compose --profile signals up -d bot-paper-trader"


class PaperPnlError(ValueError):
    """Invalid display input (naive time)."""


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------
def load_ledger(path: Path = PAPER_LEDGER_PATH) -> tuple[LedgerSnapshot, str | None]:
    """The validated ledger, or an empty snapshot and the reason it could not be read (missing file = empty, no error)."""
    try:
        return PaperLedger(path).read(), None
    except PaperLedgerError as exc:
        logger.error("❌ Paper-Ledger nicht lesbar: %s", exc)
        return LedgerSnapshot(executions=()), str(exc)
    except OSError as exc:
        logger.error("❌ Paper-Ledger nicht lesbar: %s", exc)
        return LedgerSnapshot(executions=()), f"{type(exc).__name__}: {exc}"


def visible(records: Sequence[ExecutionRecord], *, now: pd.Timestamp,
            statuses: Sequence[str] = EXECUTED_STATUSES) -> list[ExecutionRecord]:
    """Records with signal time ≤ ``now`` and one of ``statuses``, newest signal first.

    Raises:
        PaperPnlError: naive ``now``.
    """
    if now.tzinfo is None:
        raise PaperPnlError("now muss zeitzonenbehaftet sein (UTC).")
    keep = [r for r in records if r.status in statuses and r.t0 <= now]
    return sorted(keep, key=lambda r: (r.signal_time, r.signal_id), reverse=True)


def fmt_pnl(value: Any) -> str:
    """``▲ +1,234.56 €`` / ``▼ −36.00 €`` / ``0.00 €`` / ``–`` (signed, with an arrow - never colour alone)."""
    if is_missing(value):
        return MISSING_TEXT
    number = float(value)
    if number > 0:
        return f"▲ +{number:,.2f} €"
    if number < 0:
        return f"▼ −{abs(number):,.2f} €"
    return "0.00 €"


def fmt_price(value: Any) -> str:
    """``74.760`` (EUR/MWh, three decimals) or ``–``."""
    return MISSING_TEXT if is_missing(value) else f"{float(value):.3f}"


def pnl_colour(value: Any) -> str:
    """Line / text colour of a PnL value: green > 0, red < 0, grey otherwise (None / NaN / 0)."""
    if is_missing(value) or float(value) == 0:
        return PNL_FLAT
    return PNL_POSITIVE if float(value) > 0 else PNL_NEGATIVE


def pnl_text_style(value: object) -> str:
    """CSS of a PnL table cell: green above 0, red below 0, no colour for 0 / missing."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or math.isnan(float(value)) or value == 0:
        return ""
    return f"color: {pnl_colour(float(value))}; font-weight: 600;"


def action_label(action: str) -> str:
    return f"{ACTION_EMOJI.get(action, '')} {action}".strip()


def table_frame(records: Sequence[ExecutionRecord]) -> pd.DataFrame:
    """Display table (``TABLE_COLUMNS``) in the given order; current price = last mark (CLOSED: exit market price)."""
    rows = [{
        "signal_time": pd.Timestamp(r.signal_time).tz_convert("UTC"), "action": action_label(r.action),
        "status": STATUS_LABELS[r.status], "entry_price": r.entry_price, "current_price": r.last_price,
        "pnl_eur": r.pnl_eur, "instrument": f"{r.instrument} ({r.ticker})" if r.ticker else r.instrument,
        "fill_time": None if r.fill_time is None else pd.Timestamp(r.fill_time).tz_convert("UTC"),
        "trigger_source": r.trigger_source, "signal_id": r.signal_id} for r in records]
    frame = pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
    for column in ("entry_price", "current_price", "pnl_eur"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    return frame


def styled_table(frame: pd.DataFrame) -> Styler:
    """The table as display text (signed PnL, three price decimals, ``–`` for missing values - Streamlit would print
    ``None`` for a missing value of a formatted numeric column) with the PnL cells coloured from the numeric values."""
    display = frame.copy()
    for column in ("signal_time", "fill_time"):
        display[column] = [fmt_utc(t, "%Y-%m-%d %H:%M") for t in frame[column]]
    for column in ("entry_price", "current_price"):
        display[column] = [fmt_price(v) for v in frame[column]]
    display["pnl_eur"] = [fmt_pnl(v) for v in frame["pnl_eur"]]
    styles = [pnl_text_style(v) for v in frame["pnl_eur"]]
    return display.style.apply(lambda _: styles, subset=["pnl_eur"])


def rejected_frame(records: Sequence[ExecutionRecord]) -> pd.DataFrame:
    """Rejected and expired records with their reason."""
    return pd.DataFrame([{
        "signal_time": fmt_utc(r.signal_time, "%Y-%m-%d %H:%M"), "action": action_label(r.action),
        "status": STATUS_LABELS[r.status], "instrument": r.instrument, "reason": r.reason,
        "signal_id": r.signal_id} for r in records],
        columns=["signal_time", "action", "status", "instrument", "reason", "signal_id"])


def ledger_metrics(records: Sequence[ExecutionRecord]) -> dict[str, Any]:
    """KPI values: counts per state, Σ MTM of the open, Σ realised of the closed positions (EUR)."""
    open_ = [r for r in records if r.status == OPEN]
    closed = [r for r in records if r.status == CLOSED]
    return {"open": len(open_), "closed": len(closed), "pending": sum(r.status == PENDING for r in records),
            "rejected": sum(r.status == REJECTED for r in records), "expired": sum(r.status == EXPIRED for r in records),
            "open_mtm": round(sum(r.pnl_eur or 0.0 for r in open_), 2),
            "realised": round(sum(r.pnl_eur or 0.0 for r in closed), 2),
            "winners": sum((r.pnl_eur or 0.0) > 0 for r in closed)}


def ledger_age(snapshot: LedgerSnapshot, now: pd.Timestamp) -> pd.Timedelta | None:
    """Time since the paper trader last wrote the ledger (None if unknown)."""
    if not snapshot.updated_at:
        return None
    return now - pd.Timestamp(snapshot.updated_at).tz_convert("UTC")


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------
def _rgba(hex_color: str, alpha: float) -> str:
    text = hex_color.lstrip("#")
    r, g, b = (int(text[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def sparkline_title(record: ExecutionRecord) -> str:
    """``📉 SELL TTF=F · 10-03 12:00 UTC`` / ``🏁 geschlossen · ▼ −3,459.60 €`` (two Markdown lines)."""
    return (f"{action_label(record.action)} {record.ticker or record.instrument} · "
            f"{fmt_utc(record.signal_time, '%m-%d %H:%M UTC')}  \n{STATUS_LABELS[record.status]} · "
            f"{fmt_pnl(record.pnl_eur)}")


def build_sparkline(record: ExecutionRecord) -> go.Figure:
    """PnL path since T0 (x = hours after T0): step line + 10 % area wash in the sign colour of the latest PnL,
    hairline zero line, a hairline at the end of the holding window, end dot with a surface ring and its signed value.
    A record without a fill gets an empty frame with the waiting note."""
    window_h = record.holding_window_h
    fig = go.Figure()
    path = record.pnl_path()
    layout: dict[str, Any] = {
        "height": 160, "margin": {"l": 6, "r": 6, "t": 22, "b": 6}, "showlegend": False,
        "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
        "xaxis": {"showgrid": False, "zeroline": False, "ticksuffix": " h", "nticks": 4,
                  "tickfont": {"color": TEXT_SECONDARY, "size": 9}},
        "yaxis": {"showgrid": True, "gridcolor": GRID, "gridwidth": 1, "zeroline": False, "nticks": 3,
                  "tickformat": ",.0f", "tickfont": {"color": TEXT_SECONDARY, "size": 9}},
        "hoverlabel": {"bgcolor": "#1a1a19", "font": {"color": "#f4f3ee"}}}
    if not path:
        fig.add_annotation(text="wartet auf den ersten Kurs nach T0", x=0.5, y=0.5, xref="paper", yref="paper",
                           showarrow=False, font={"color": TEXT_SECONDARY, "size": 11})
        layout["xaxis"].update(visible=False)
        layout["yaxis"].update(visible=False)
        fig.update_layout(**layout)
        return fig
    t0 = record.t0
    x = [(t - t0) / pd.Timedelta(hours=1) for t, _ in path]
    y = [p for _, p in path]
    colour = pnl_colour(y[-1])
    fig.add_hline(y=0, line={"color": MUTED_GRAY, "width": 1})
    fig.add_vline(x=window_h, line={"color": GRID, "width": 1})
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", line={"color": colour, "width": 2, "shape": "hv"}, fill="tozeroy",
        fillcolor=_rgba(colour, 0.10), name="PnL",
        hovertemplate="T0 + %{x:.1f} h<br>PnL %{y:+,.2f} €<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[x[-1]], y=[y[-1]], mode="markers+text", name="Stand",
        marker={"size": 9, "color": colour, "line": {"color": SURFACE, "width": 2}}, cliponaxis=False,
        text=[fmt_pnl(y[-1])], textposition=(f"{'top' if y[-1] >= 0 else 'bottom'} "
                                              f"{'right' if x[-1] < 0.5 * max(window_h, x[-1]) else 'left'}"),
        textfont={"color": TEXT_SECONDARY, "size": 10},
        hovertemplate="T0 + %{x:.1f} h<br>PnL %{y:+,.2f} €<extra></extra>"))
    low, high = min(*y, 0.0), max(*y, 0.0)
    pad = 0.25 * (high - low or abs(high) or 1.0)                             # head-room for the end label
    layout["xaxis"].update(range=[0, max(window_h, x[-1]) * 1.04])
    layout["yaxis"].update(range=[low - pad, high + pad])
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Streamlit
# ---------------------------------------------------------------------------------------------------------------------
def render_paper_pnl(*, ledger_path: Path = PAPER_LEDGER_PATH, now: pd.Timestamp | None = None,
                     key_prefix: str = "paper", refresh_seconds: int | None = 30) -> None:
    """Draw the paper-trading tab; refreshes itself every ``refresh_seconds`` (Streamlit fragment)."""
    import streamlit as st

    @st.cache_resource(max_entries=4, show_spinner=False)
    def _cached(signature: tuple[tuple[str, int, int], ...], path: str) -> tuple[LedgerSnapshot, str | None]:
        return load_ledger(Path(path))

    st.subheader("🧾 Paper Trading & PnL - simulierte Ausführung der Modul-5-Signale")

    def body() -> None:
        current = pd.Timestamp.now(tz="UTC") if now is None else now
        snapshot, problem = _cached(file_signature([ledger_path]), str(ledger_path))
        if problem is not None:
            st.error(f"❌ Paper-Ledger nicht lesbar: {problem}")
            return
        if not snapshot.executions and snapshot.updated_at is None:
            st.info(f"ℹ️ Noch kein Paper-Ledger in `{ledger_path}`. Paper-Trader starten: `{START_HINT}` "
                    "(liest `data/signals_log.json`, Kurse von Yahoo `TTF=F`).")
            return
        age = ledger_age(snapshot, current)
        if age is not None and age > STALE_LEDGER:
            st.warning(f"⚠️ Ledger zuletzt vor {fmt_duration(age.total_seconds())} geschrieben - läuft der "
                       f"Paper-Trader? `{START_HINT}`")
        executed = visible(snapshot.executions, now=current)
        others = visible(snapshot.executions, now=current, statuses=NOT_EXECUTED_STATUSES)
        k = ledger_metrics(executed)
        m1, m2, m3, m4 = st.columns(4)
        if snapshot.market_quotes:
            ticker, price, observed, weekend = snapshot.market_quotes[0]
            when = "Freitag-Close (Wochenende)" if weekend else f"Kurs {fmt_utc(observed, '%m-%d %H:%M')} UTC"
            m1.metric(f"{ticker} aktuell · {when}", f"{price:.3f} €/MWh")
        else:
            m1.metric("TTF=F aktuell", MISSING_TEXT, help="Noch kein Kurs im Ledger.")
        m2.metric(f"📈 Offen · {k['open']} Position(en), MTM", fmt_pnl(k["open_mtm"]) if k["open"] else MISSING_TEXT)
        m3.metric(f"🏁 Geschlossen · {k['closed']}" + (f" ({k['winners']} > 0)" if k["closed"] else "") + ", realisiert",
                  fmt_pnl(k["realised"]) if k["closed"] else MISSING_TEXT)
        m4.metric("⏳ Wartet auf Fill", k["pending"], help=f"{len(others)} Signal(e) nicht ausgeführt / verfallen "
                                                            "(Liste unten).")
        st.caption(
            f"Stand {fmt_utc(current)} · Ledger {fmt_utc(snapshot.updated_at)} · Protokoll `{PAPER_SPEC.version}`: "
            f"Fill = erster Kurs nach T0 ± {PAPER_SPEC.slippage_eur_per_mwh:.2f} €/MWh Slippage (Entry und Exit), "
            f"{PAPER_SPEC.size_mwh:,.0f} MWh, Exit nach {PAPER_SPEC.holding_window_h:.0f} h · PnL offen = MTM zum "
            "letzten Kurs, geschlossen = realisiert · Simulation auf einem dünnen, verzögerten Yahoo-Proxy - "
            "keine Broker-Fills, keine validierte Alpha.")
        if not executed:
            st.info("Noch keine ausgeführten Signale (BUY / SELL auf TTF ohne Risk Gate).")
        else:
            st.markdown("##### Ausgeführte Signale")
            st.dataframe(
                styled_table(table_frame(executed)), hide_index=True, key=f"{key_prefix}_table",
                column_config={
                    "signal_time": st.column_config.TextColumn("Signal Time (UTC)"),
                    "action": st.column_config.TextColumn("Action"),
                    "status": st.column_config.TextColumn("Status"),
                    "entry_price": st.column_config.TextColumn("Entry Price (€/MWh)"),
                    "current_price": st.column_config.TextColumn("Current Price (€/MWh)"),
                    "pnl_eur": st.column_config.TextColumn("PnL (EUR)"),
                    "instrument": st.column_config.TextColumn("Instrument"),
                    "fill_time": st.column_config.TextColumn("Fill (UTC)"),
                    "trigger_source": st.column_config.TextColumn("Auslöser"),
                    "signal_id": st.column_config.TextColumn("ID"),
                })
            latest = executed[:SPARKLINES]
            st.markdown(f"##### PnL-Verlauf seit T0 - letzte {len(latest)} Signal(e)")
            for column, record in zip(st.columns(SPARKLINES), latest, strict=False):
                with column:
                    st.caption(sparkline_title(record))
                    st.plotly_chart(build_sparkline(record), key=f"{key_prefix}_spark_{record.signal_id}",
                                    config={"displayModeBar": False})
        if others:
            with st.expander(f"Nicht ausgeführt / verfallen ({len(others)})"):
                st.dataframe(rejected_frame(others), hide_index=True, key=f"{key_prefix}_rejected",
                             column_config={"reason": st.column_config.TextColumn("Grund", width="large")})

    if refresh_seconds:
        st.fragment(run_every=refresh_seconds)(body)()
    else:
        body()
