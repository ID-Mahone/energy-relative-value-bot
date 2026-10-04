"""Quantamental StatArb tab: gas signal (+ fleet macro) → three-statement alpha → pair-cost hurdle → CVXPY weights.

Display layer of module 5.5 / 6 (DOCUMENTATION.md §4w, §4x). It reads the signal log and the macro log and computes
nothing the router and the optimizer do not compute: no price, no return, no order. Every alpha score rests on the
frozen, *uncalibrated* priors of ``equity-router-v3-2026-10-04`` and the covariance is the placeholder diagonal matrix
of ``statarb-optimizer-v1-2026-10-04`` - the tab shows a hypothesis book, not a validated one.

* **Cost hurdle (v3)** - the best tradeable pair must keep a net edge ≥ 15 bps after
  ``calculate_pair_costs`` (10 bps slippage per leg + FR / IT / UK / ES purchase taxes). A slider moves the slippage per
  leg as a what-if (default = frozen 10 bps; the project measured 30-40 bps round-trip spreads); a signal that misses
  the hurdle gets a red warning and a flat book. The simulation row counts how many logged gas signals pass and the
  break-even confidence per direction, with and without the macro upscaling.
* **Macro layer** - the latest ``FLEET_PIVOT_EU`` of ``data/macro_fleet_signals.json`` (trajectory engine) or a marked
  what-if; a direction-consistent macro signal multiplies the alphas by 2.5.
* **KPI row** - Net Exposure Σwᵢ (≈ 0.00; Σwᵢβᵢ beside it), Gross Exposure Σ|wᵢ|, Expected Signal Alpha Σwᵢαᵢ in
  bps of NAV (net of the book's round-trip costs beside it) and the best pair's net edge against the margin.
* **Alpha layer** - the universe with its priors, the routed alpha before and after the hurdle and each name's
  round-trip cost; **Risk layer** - Plotly bars of the optimal weights (long green ▲, short red ▼, signed labels).

The optimizer (cvxpy) is imported lazily: without it the tab shows the alpha layer and the rebuild command, and the
other terminal tabs stay up.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pandas as pd
import plotly.graph_objects as go  # type: ignore[import-untyped, unused-ignore]

from src.dashboard.components.common import DIVERGING_WARM, MUTED_GRAY, STATUS_GOOD, TEXT_SECONDARY
from src.execution.equity_router import (
    ROUTER_SPEC,
    AlphaDecision,
    FundamentalEquityRouter,
    RouterInputError,
    hypothetical_signal,
)
from src.signals.event_engine import BUY, SELL, SIGNALS_LOG_PATH, SignalLog, SignalLogError, TradeSignal
from src.signals.trajectory_engine import (
    MACRO_LOG_PATH,
    MacroLogError,
    MacroSignal,
    MacroSignalLog,
    hypothetical_fleet_pivot,
)

if TYPE_CHECKING:
    from src.execution.optimizer import OptimizationResult

logger = logging.getLogger(__name__)

LONG_COLOUR: Final[str] = STATUS_GOOD          # ≥ 5:1 on the dark surface, paired with ▲ and a signed label
SHORT_COLOUR: Final[str] = DIVERGING_WARM      # red of the dashboard's PnL polarity, paired with ▼
FLAT_COLOUR: Final[str] = MUTED_GRAY
GRID: Final[str] = "rgba(195,194,183,0.18)"
SOURCE_LOG: Final[str] = "Letztes Gas-Signal (Log)"
SOURCE_SCENARIO: Final[str] = "Szenario (what-if)"
MACRO_FROM_LOG: Final[str] = "Macro-Log"
MACRO_SCENARIO: Final[str] = "FLEET_PIVOT_EU (what-if)"
MACRO_OFF: Final[str] = "aus"
MACRO_CHOICES: Final[tuple[str, ...]] = (MACRO_FROM_LOG, MACRO_SCENARIO, MACRO_OFF)
BETA_FACTOR: Final[str] = "market_beta"
REBUILD_HINT: Final[str] = "docker compose up -d --build bot-dashboard"
TABLE_COLUMNS: Final[tuple[str, ...]] = (
    "Ticker", "Name", "IS_Revenue_Beta", "IS_COGS_Beta", "BS_Exposure", "CF_Collateral", "Hedge", "Markt-β",
    "RT-Kosten (bps)", "α vor Hurdle (bps)", "Alpha (bps)", "Gewicht", "Status")
SLIPPAGE_SLIDER_MIN_BPS: Final[int] = 5
SLIPPAGE_SLIDER_MAX_BPS: Final[int] = 40
UNREACHABLE: Final[str] = "unerreichbar"


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------
def latest_gas_signal(signals: Sequence[TradeSignal], *, now: pd.Timestamp,
                      instruments: Sequence[str] = ROUTER_SPEC.gas_instruments) -> TradeSignal | None:
    """Newest signal on a gas hub stamped ≤ ``now`` (any action - the router decides whether it is actionable).

    Raises:
        ValueError: naive ``now``.
    """
    if now.tzinfo is None:
        raise ValueError("now muss zeitzonenbehaftet sein (UTC).")
    eligible = [s for s in signals
                if s.target_instrument in instruments and pd.Timestamp(s.timestamp) <= now]
    if not eligible:
        return None
    return max(eligible, key=lambda s: (pd.Timestamp(s.timestamp), s.signal_id))


def load_signals(path: Path) -> tuple[list[TradeSignal], str | None]:
    """Validated signals of the log, or an empty list and the reason it could not be read."""
    try:
        return SignalLog(path).read(), None
    except SignalLogError as exc:
        logger.error("❌ Signal-Log nicht lesbar: %s", exc)
        return [], str(exc)
    except OSError as exc:
        logger.error("❌ Signal-Log nicht lesbar: %s", exc)
        return [], f"{type(exc).__name__}: {exc}"


def load_macro(path: Path, *, now: pd.Timestamp) -> tuple[MacroSignal | None, str | None]:
    """Newest fleet signal stamped ≤ ``now`` of the macro log, or None and the reason it could not be read."""
    try:
        return MacroSignalLog(path).latest(now=now), None
    except MacroLogError as exc:
        logger.error("❌ Macro-Log nicht lesbar: %s", exc)
        return None, str(exc)
    except OSError as exc:
        logger.error("❌ Macro-Log nicht lesbar: %s", exc)
        return None, f"{type(exc).__name__}: {exc}"


def default_slippage_bps(frozen_bps: float = ROUTER_SPEC.base_slippage_bps_per_leg) -> int:
    """Slider default: the frozen slippage per leg, clamped into the slider range."""
    return int(round(min(max(frozen_bps, SLIPPAGE_SLIDER_MIN_BPS), SLIPPAGE_SLIDER_MAX_BPS)))


def hurdle_pass_rate(router: FundamentalEquityRouter, signals: Sequence[TradeSignal], *, now: pd.Timestamp,
                     macro: MacroSignal | None = None) -> tuple[int, int]:
    """(passed, evaluated) over the gas-hub signals stamped ≤ ``now`` that carry a gas shock (BUY / SELL, not
    risk-gated): how many clear the router's pair-cost hurdle, each judged at its own stamp (with ``macro`` if it was
    valid then).

    Raises:
        ValueError: naive ``now``.
    """
    if now.tzinfo is None:
        raise ValueError("now muss zeitzonenbehaftet sein (UTC).")
    passed = evaluated = 0
    for signal in signals:
        if signal.target_instrument not in router.spec.gas_instruments or pd.Timestamp(signal.timestamp) > now:
            continue
        try:
            decision = router.explain(signal, macro=macro)
        except RouterInputError as exc:
            logger.error("❌ Signal %s nicht routbar: %s", signal.signal_id, exc)
            continue
        if decision.spread_evaluated:
            evaluated += 1
            passed += int(decision.actionable)
    return passed, evaluated


def fmt_break_even(confidence: float | None) -> str:
    """``≥ 0.53`` / ``unerreichbar`` (the direction cannot clear the hurdle even at confidence 1)."""
    if confidence is None or not math.isfinite(confidence):
        return UNREACHABLE
    return f"≥ {confidence:.2f}"


def fmt_bps(value: float) -> str:
    """``53.0 bps`` / ``–`` for an undefined value."""
    return "–" if not math.isfinite(value) else f"{value:.1f} bps"


def fmt_weight(weight: float) -> str:
    """``▲ +12.30 %`` / ``▼ −4.00 %`` / ``0.00 %`` (signed, with an arrow - never colour alone)."""
    if not math.isfinite(weight):
        return "–"
    if abs(weight) < 5e-5:
        return "0.00 %"
    return f"▲ +{weight * 100:.2f} %" if weight > 0 else f"▼ −{abs(weight) * 100:.2f} %"


def fmt_exposure(value: float) -> str:
    """Exposure with two decimals and no signed zero (``0.00`` for |x| < 0.005)."""
    if not math.isfinite(value):
        return "–"
    return "0.00" if abs(value) < 0.005 else f"{value:+.2f}"


def universe_table(router: FundamentalEquityRouter, decision: AlphaDecision,
                   weights: Mapping[str, float] | None = None, *,
                   trade_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Alpha-layer table: priors, round-trip cost, routed alpha before the hurdle, alpha the book trades on (bps; zero
    when blocked) and - if given - the optimal weight per ticker (universe order)."""
    alpha = decision.alpha_vector()
    raw = decision.pre_hurdle_alpha_vector()
    costs = router.round_trip_cost_bps(trade_date)
    rows: list[dict[str, Any]] = []
    for p in router.universe:
        if not p.investable:
            status = "⛔ nicht investierbar"
        elif not p.shortable:
            status = "nur Long"
        else:
            status = "Long / Short"
        weight = None if weights is None else weights.get(p.ticker, 0.0)
        rows.append({
            "Ticker": p.ticker, "Name": p.name, "IS_Revenue_Beta": p.is_revenue_beta, "IS_COGS_Beta": p.is_cogs_beta,
            "BS_Exposure": p.bs_inventory_exposure, "CF_Collateral": p.cf_collateral_exposure, "Hedge": p.hedge_ratio,
            "Markt-β": p.market_beta, "RT-Kosten (bps)": round(costs[p.ticker], 2),
            "α vor Hurdle (bps)": round(1e4 * raw[p.ticker], 2), "Alpha (bps)": round(1e4 * alpha[p.ticker], 2),
            "Gewicht": "–" if weight is None else fmt_weight(weight), "Status": status})
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS))


def book_kpis(result: OptimizationResult) -> dict[str, float]:
    """KPI values of an optimized book (exposures as fractions of NAV, alphas / costs in bps of NAV)."""
    return {
        "net": result.net_exposure, "gross": result.gross_exposure,
        "beta": result.factor_exposures.get(BETA_FACTOR, math.nan),
        "alpha_bps": 1e4 * result.expected_alpha, "cost_bps": 1e4 * result.expected_cost,
        "net_alpha_bps": 1e4 * result.net_alpha,
        "alpha_per_gross_bps": 1e4 * result.alpha_per_gross if result.gross_exposure > 0 else math.nan}


def weights_figure(weights: Mapping[str, float], *, names: Mapping[str, str] | None = None,
                   max_abs_weight: float | None = None) -> go.Figure:
    """Horizontal bars of the target weights (largest long on top): long green ▲, short red ▼, zero line; a book
    without positions gets an empty frame with a note."""
    fig = go.Figure()
    layout: dict[str, Any] = {
        "height": 420, "margin": {"l": 8, "r": 8, "t": 10, "b": 8}, "showlegend": False,
        "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
        "xaxis": {"showgrid": True, "gridcolor": GRID, "zeroline": False, "tickformat": "+.0%",
                  "tickfont": {"color": TEXT_SECONDARY, "size": 10}, "title": {"text": "Gewicht (Anteil NAV)",
                                                                                "font": {"color": TEXT_SECONDARY}}},
        "yaxis": {"showgrid": False, "tickfont": {"color": TEXT_SECONDARY, "size": 11}, "automargin": True},
        "hoverlabel": {"bgcolor": "#1a1a19", "font": {"color": "#f4f3ee"}}}
    held = {t: w for t, w in weights.items() if math.isfinite(w) and abs(w) >= 5e-5}
    if not held:
        fig.add_annotation(text="Kein Trade - leeres Buch", x=0.5, y=0.5, xref="paper", yref="paper",
                           showarrow=False, font={"color": TEXT_SECONDARY, "size": 13})
        layout["xaxis"].update(visible=False)
        layout["yaxis"].update(visible=False)
        fig.update_layout(**layout)
        return fig
    ordered = sorted(held.items(), key=lambda kv: kv[1])            # plotly draws the first category at the bottom
    labels = [f"{t} · {names[t]}" if names and t in names else t for t, _ in ordered]
    values = [w for _, w in ordered]
    fig.add_vline(x=0, line={"color": MUTED_GRAY, "width": 1})
    fig.add_trace(go.Bar(
        x=values, y=labels, orientation="h",
        marker={"color": [LONG_COLOUR if w > 0 else SHORT_COLOUR for w in values], "line": {"width": 0}},
        text=[fmt_weight(w) for w in values], textposition="outside", cliponaxis=False,
        textfont={"color": TEXT_SECONDARY, "size": 11},
        hovertemplate="%{y}<br>%{x:+.2%} NAV<extra></extra>"))
    if max_abs_weight is not None:
        reach = max_abs_weight * 1.35
        layout["xaxis"]["range"] = [-reach, reach]
    fig.update_layout(**layout)
    return fig


def _beta_caption(kpis: Mapping[str, float]) -> str:
    beta = kpis["beta"]
    beta_text = "nicht erzwungen" if math.isnan(beta) else f"{beta:+.1e}"
    return f"Σw = {kpis['net']:+.1e} · Σwβ = {beta_text}"


# ---------------------------------------------------------------------------------------------------------------------
# Streamlit
# ---------------------------------------------------------------------------------------------------------------------
def render_statarb_portfolio(*, log_path: Path = SIGNALS_LOG_PATH, macro_log_path: Path = MACRO_LOG_PATH,
                             now: pd.Timestamp | None = None, key_prefix: str = "statarb") -> None:
    """Draw the Quantamental StatArb tab."""
    import streamlit as st

    current = pd.Timestamp.now(tz="UTC") if now is None else now
    st.subheader("🧮 Quantamental StatArb - Three-Statement-Alpha × CVXPY (Modul 5.5 / 6)")
    st.caption(f"Forschungs-/Paper-Modus. Alpha = unkalibrierte Analysten-Priors (`{ROUTER_SPEC.version}`), "
               "Kovarianz = Platzhalter-Diagonalmatrix, kein Rendite-Kontakt, keine Orders. Ein Forward-Test dieses "
               "Buchs ist ein neuer, vorab zu registrierender Trial.")

    c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
    source = c1.radio("Signalquelle", [SOURCE_LOG, SOURCE_SCENARIO], horizontal=True, key=f"{key_prefix}_source")
    include_costs = c3.toggle("Kosten im Objective", value=True, key=f"{key_prefix}_costs",
                              help="Round-Trip-Kosten je gehandelter Gewichtseinheit (Slippage + FTT/SDRT). Aus = "
                                   "reines Alpha − Risiko-Penalty.")
    beta_neutral = c4.toggle("Markt-β-neutral", value=True, key=f"{key_prefix}_beta",
                             help="Zusätzlich Σwᵢβᵢ = 0 (Prior-Betas zum STOXX 600). Σwᵢ = 0 allein ist nur "
                                  "dollar-neutral.")
    h1, h2, h3 = st.columns([2, 2, 3])
    slippage = float(h1.slider(
        "Slippage pro Bein", min_value=SLIPPAGE_SLIDER_MIN_BPS, max_value=SLIPPAGE_SLIDER_MAX_BPS,
        value=default_slippage_bps(), step=1, format="%d bps", key=f"{key_prefix}_slippage",
        help="Basis-Slippage je Bein und Round Trip (eingefroren 10 bps). Paar-Kosten = 2 × Slippage + Kaufsteuer "
             "beider Titel; Hürde = Paar-Kosten + 15 bps Marge."))
    macro_choice = h2.radio("Macro-Layer", list(MACRO_CHOICES), horizontal=True, key=f"{key_prefix}_macro")
    router = FundamentalEquityRouter(slippage_bps_per_leg=slippage)
    if router.costs_are_frozen:
        h3.caption(f"Eingefrorene Kosten (`{ROUTER_SPEC.version}`): {ROUTER_SPEC.base_slippage_bps_per_leg:g} bps "
                   f"Slippage je Bein, Marge {ROUTER_SPEC.min_margin_bps:g} bps. Gemessene Round-Trip-Spreads des "
                   "Projekts: 30-40 bps (Corwin-Schultz / EDGE) - der Regler zeigt die Empfindlichkeit.")
    else:
        h3.caption(f"🧪 Simulation: Slippage {slippage:g} bps ≠ eingefroren {ROUTER_SPEC.base_slippage_bps_per_leg:g} "
                   f"bps (`{ROUTER_SPEC.version}`). Ein anderer Wert im Live-Pfad ist eine neue Router-Version und ein "
                   "neuer, vorab zu registrierender Trial.")

    macro: MacroSignal | None = None
    if macro_choice == MACRO_SCENARIO:
        macro = hypothetical_fleet_pivot(current)
        st.warning("🧪 What-if FLEET_PIVOT_EU (3 Schiffe) - kein Scanner-Signal, wird nicht geloggt.")
    elif macro_choice == MACRO_FROM_LOG:
        macro, macro_problem = load_macro(macro_log_path, now=current)
        if macro_problem is not None:
            st.error(f"❌ Macro-Log nicht lesbar: {macro_problem}")
        elif macro is None:
            st.caption(f"Kein FLEET_PIVOT_EU in `{macro_log_path}` - kein Upscaling (der AIS-Recorder hat keine "
                       "Mid-Ocean-Abdeckung, DOCUMENTATION.md §4x).")

    signals, log_problem = load_signals(log_path)
    signal: TradeSignal | None
    if source == SOURCE_SCENARIO:
        s1, s2, s3 = c2.columns(3)
        action = s1.selectbox("Aktion", [SELL, BUY], key=f"{key_prefix}_action")
        instrument = s2.selectbox("Hub", list(ROUTER_SPEC.gas_instruments), key=f"{key_prefix}_hub")
        confidence = s3.slider("Konfidenz", 0.0, 1.0, 0.8, 0.05, key=f"{key_prefix}_conf")
        signal = hypothetical_signal(action, float(confidence), instrument=instrument, timestamp=current)
        st.warning("🧪 What-if-Szenario - kein Engine-Signal, wird nicht geloggt.")
    else:
        if log_problem is not None:
            st.error(f"❌ Signal-Log nicht lesbar: {log_problem}")
            return
        signal = latest_gas_signal(signals, now=current)
        if signal is None:
            st.info(f"ℹ️ Kein Gas-Hub-Signal (TTF / NBP) in `{log_path}` - Alpha-Vektor = 0. Für die Mechanik "
                    "„Szenario (what-if)“ wählen.")
    if signal is None:
        decision = AlphaDecision(signal_id=None, actionable=False, reason="kein Signal", gas_shock_prompt=0.0,
                                 gas_shock_strip=0.0, components=router.components_for_shock(0.0, 0.0),
                                 min_margin_bps=router.min_margin_bps)
    else:
        decision = router.explain(signal, now=current, macro=macro)
        badge = "✅" if decision.actionable else "⛔"
        st.markdown(f"{badge} **Signal** `{signal.signal_id}` · {signal.timestamp} · {decision.reason}")
        if decision.hurdle_blocked:
            cost = "–" if decision.pair.cost is None else f"{decision.pair.cost.total_bps:g} bps"
            st.error(f"🚫 **Kosten-Hürde verfehlt - kein Trade.** Bestes Paar {decision.spread_long} long / "
                     f"{decision.spread_short} short: Spread {fmt_bps(decision.expected_gross_spread_bps)} − "
                     f"Paar-Kosten {cost} = Netto {fmt_bps(decision.net_edge_bps)} < Marge "
                     f"{decision.min_margin_bps:g} bps. Alpha-Vektor = 0 → flaches Buch.")

    passed, evaluated = hurdle_pass_rate(router, signals, now=current, macro=macro)
    st.markdown(f"##### Kosten-Hürde · Slippage {slippage:g} bps / Bein · Marge {router.min_margin_bps:g} bps")
    r1, r2, r3 = st.columns(3)
    r1.metric("Log-Signale über der Kosten-Hürde", f"{passed} / {evaluated}",
              help="Gas-Hub-Signale (BUY / SELL, nicht risk-gated) des Logs mit Stempel ≤ jetzt, jedes zu seinem "
                   "eigenen Zeitpunkt bewertet (mit dem gewählten Macro-Signal, falls damals gültig).")
    if log_problem is not None:
        r1.caption(f"Log nicht lesbar: {log_problem}")
    elif evaluated:
        r1.caption(f"{passed / evaluated:.0%} Durchlass")
    else:
        r1.caption("keine bewertbaren Gas-Signale im Log")
    for column, direction in ((r2, SELL), (r3, BUY)):
        plain = router.break_even_confidence(direction, trade_date=current)
        scaled = router.break_even_confidence(direction, trade_date=current, with_macro=True)
        column.metric(f"Break-even-Konfidenz {direction}", fmt_break_even(plain),
                      help="Kleinste Konfidenz, ab der ein Signal dieser Richtung die Paar-Kosten + Marge deckt: "
                           "c* = min über Paare (Kosten + Marge) / Spread(Konfidenz 1).")
        reach = router.full_confidence_pair(direction, trade_date=current)
        macro_text = (f" · mit FLEET_PIVOT_EU ×{ROUTER_SPEC.macro_multiplier:g}: {fmt_break_even(scaled)}"
                      if direction == SELL else " · FLEET_PIVOT_EU skaliert BUY nicht")
        column.caption(f"Konfidenz 1.0: {reach.long_ticker} long / {reach.short_ticker} short, netto "
                       f"{fmt_bps(reach.net_edge_bps)}{macro_text}" if reach.cost is not None
                       else "kein handelbares Paar")

    try:
        from src.execution.optimizer import OPTIMIZER_SPEC, PortfolioOptimizer, placeholder_covariance
    except ImportError as exc:
        logger.error("❌ Optimizer nicht importierbar: %s", exc, exc_info=True)
        st.error(f"**CVXPY-Optimizer nicht geladen:** `{exc}`\n\nNeue Abhängigkeit (cvxpy) → Image neu bauen: "
                 f"`{REBUILD_HINT}`")
        st.dataframe(universe_table(router, decision, trade_date=current), hide_index=True, width="stretch")
        return

    alpha = decision.alpha_vector()
    result = PortfolioOptimizer().optimize(
        alpha, placeholder_covariance(len(alpha)),
        factor_loadings={BETA_FACTOR: router.market_betas()} if beta_neutral else None,
        allowed_sides=router.allowed_sides(), round_trip_cost_bps=router.round_trip_cost_bps(current),
        include_costs=include_costs)
    k = book_kpis(result)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Net Exposure (Σw)", fmt_exposure(k["net"]),
              help="Dollar-neutral per Nebenbedingung Σwᵢ = 0; nach der Null-Raum-Projektion ≤ 1e-12.")
    m1.caption(_beta_caption(k))
    m2.metric("Gross Exposure (Σ|w|)", f"{k['gross']:.2f}")
    m2.caption(f"Cap {OPTIMIZER_SPEC.max_leverage:.2f} · |wᵢ| ≤ {OPTIMIZER_SPEC.max_abs_weight:.2f}")
    m3.metric("Expected Signal Alpha", f"{k['alpha_bps']:+.1f} bps",
              delta=(f"{k['net_alpha_bps']:+.1f} bps netto nach {k['cost_bps']:.1f} bps Kosten"
                     if result.gross_exposure > 0 else None),
              help="Σwᵢαᵢ über den 72-h-Horizont in bps des NAV (bei Gross 1.0 = gewichteter Ø-Alpha je Einheit "
                   "Brutto-Exposure). Netto = abzüglich Round-Trip-Kosten des Buchs.")
    if result.gross_exposure == 0:
        m3.caption("leeres Buch")
    edge_ok = decision.spread_evaluated and math.isfinite(decision.net_edge_bps)
    m4.metric("Best Pair Net Edge", fmt_bps(decision.net_edge_bps),
              delta=(f"{decision.net_edge_bps - decision.min_margin_bps:+.1f} bps vs. Marge" if edge_ok else None),
              help="Brutto-Spread des besten handelbaren Paars minus dessen Paar-Kosten (2 × Slippage + Kaufsteuern) "
                   "über 72 h. Nicht investierbare Titel (Uniper) bilden kein Bein.")
    m4.caption(f"{decision.spread_long} long / {decision.spread_short} short · Spread "
               f"{fmt_bps(decision.expected_gross_spread_bps)} − Kosten {fmt_bps(decision.pair_cost_bps)}"
               + (f" · Macro ×{decision.macro_multiplier:g}" if decision.macro_applied else "")
               if edge_ok else f"kein Gasschock · Marge {router.min_margin_bps:g} bps")

    if result.status == "solver_failed":
        st.error(f"❌ Optimierung fail-closed (Gewichte = 0): {result.message}")
    elif result.status == "no_trade" and decision.actionable:
        st.info(f"ℹ️ {result.message}." + (" Nach Risiko-Penalty und Round-Trip-Kosten bleibt keine Position "
                                           "lohnend - „Kosten im Objective“ aus zeigt die reine "
                                           "Alpha-Risiko-Allokation." if result.costs_included else ""))

    st.markdown("##### Alpha Layer - Universum & Three-Statement-Priors")
    table = universe_table(router, decision, result.weights, trade_date=current)
    st.dataframe(
        table, hide_index=True, width="stretch", height=38 + 35 * len(table),          # every name visible
        column_config={
            "IS_Revenue_Beta": st.column_config.NumberColumn(format="%.2f"),
            "IS_COGS_Beta": st.column_config.NumberColumn(format="%.2f"),
            "BS_Exposure": st.column_config.NumberColumn(format="%.3f"),
            "CF_Collateral": st.column_config.NumberColumn(format="%.3f"),
            "Hedge": st.column_config.NumberColumn(format="%.2f"),
            "Markt-β": st.column_config.NumberColumn(format="%.2f"),
            "RT-Kosten (bps)": st.column_config.NumberColumn(format="%.0f"),
            "α vor Hurdle (bps)": st.column_config.NumberColumn(format="%+.2f"),
            "Alpha (bps)": st.column_config.NumberColumn(format="%+.2f")})
    st.markdown("##### Risk Layer - optimale Gewichte (CVXPY)")
    st.plotly_chart(weights_figure(result.weights, names={p.ticker: p.name for p in router.universe},
                                   max_abs_weight=OPTIMIZER_SPEC.max_abs_weight),
                    width="stretch", key=f"{key_prefix}_weights")
    st.caption(f"{result.status} · Solver {result.solver or '–'} · Risiko σ_Buch "
               f"{math.sqrt(max(result.risk_variance, 0.0)) * 1e4:.0f} bps über 72 h (Platzhalter-Kovarianz)")

    with st.expander("Annahmen & Grenzen"):
        st.markdown(
            f"* α = (1 − Hedge)·(Rev − COGS)·g_Strip + Inventar·min(g_Prompt, 0) − Collateral·max(g_Prompt, 0); "
            f"g_Prompt = ±Konfidenz × {ROUTER_SPEC.prompt_shock_full_confidence:.0%}, g_Strip = "
            f"{ROUTER_SPEC.strip_pass_through:.2f} × g_Prompt (Priors, nicht geschätzt, unverändert seit v1).\n"
            f"* Kosten-Hürde: Paar-Kosten = 2 × {router.slippage_bps_per_leg:g} bps Slippage + Kaufsteuer beider "
            f"Titel (FR 0,40 % seit 04/2025, IT 0,20 % seit 2026, UK 0,50 %, ES 0,20 %, Shell AEB konservativ 0,50 %); "
            f"das beste Paar braucht netto ≥ {router.min_margin_bps:g} bps.\n"
            f"* Macro: FLEET_PIVOT_EU (> 2 Tanker mit Mid-Ocean-Diversion nach Europa in 48 h) multipliziert SELL-"
            f"Alphas mit {ROUTER_SPEC.macro_multiplier:g} (unkalibriert); BUY wird nicht skaliert.\n"
            f"* Kovarianz = σ²·h·I mit σ = {OPTIMIZER_SPEC.placeholder_daily_vol:.0%}/Tag, "
            f"h = {OPTIMIZER_SPEC.horizon_trading_days:.0f} Tage - ignoriert die Sektorkorrelation.\n"
            "* Uniper: Free Float ~1 %, laufende Privatisierung → nicht investierbar (Gewicht 0, kein Paar-Bein).")
