"""Tab "🧮 Quantamental StatArb" (src/dashboard/components/statarb_portfolio.py, DOCUMENTATION.md §4w, §4x).

Offline: a temporary signal log written by the real event engine and a temporary macro log; the tab runs in Streamlit's
AppTest runtime without logs, on the logs, on what-if scenarios with and without the cost term, with the slippage
slider at its frozen value and at the project's measured spread, with the FLEET_PIVOT_EU what-if, and with corrupt logs.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard.components import statarb_portfolio as sp
from src.execution import equity_router as er
from src.execution import optimizer as opt
from src.signals import event_engine as ee
from src.signals import trajectory_engine as te

ROOT = Path(__file__).resolve().parents[1]
NOW = pd.Timestamp("2026-10-05T10:00:00Z")


def engine_signals() -> list[ee.TradeSignal]:
    """Older free AIS SELL, newer gated AIS SELL, a REMIT power BUY, one signal from the future."""
    clock = {"now": NOW - pd.Timedelta(hours=5)}
    engine = ee.EventEngine(clock=lambda: clock["now"], kill_switch=lambda: False)
    free = engine.process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=0.02, vessel_ref=1)
    clock["now"] = NOW - pd.Timedelta(hours=2)
    gated = engine.process_ais_discrepancy("DE_WHV1", -2.4, 200.0, current_sti=-0.2, vessel_ref=2)
    clock["now"] = NOW - pd.Timedelta(hours=1)
    power = engine.process_remit_event({
        "event_id": "p1", "status": "Active", "unavailability_type": "unplanned", "bidding_zone": "DE_LU",
        "fuel": "gas", "capacity_mw": 900.0, "start_utc": clock["now"].isoformat(),
        "end_utc": (clock["now"] + pd.Timedelta(hours=6)).isoformat(),
        "published_at_utc": clock["now"].isoformat()}, current_sti=0.02)
    clock["now"] = NOW + pd.Timedelta(hours=1)
    future = engine.process_ais_discrepancy("NL_EET", -2.0, 100.0, current_sti=0.02, vessel_ref=3)
    out = [free, gated, power, future]
    assert all(s is not None for s in out)
    return [s for s in out if s is not None]


@pytest.fixture()
def log_path(tmp_path: Path) -> Path:
    path = tmp_path / "signals_log.json"
    ee.SignalLog(path).append(engine_signals())
    return path


# =====================================================================================================================
# Data functions
# =====================================================================================================================
def test_latest_gas_signal_skips_power_and_future_signals() -> None:
    signals = engine_signals()
    latest = sp.latest_gas_signal(signals, now=NOW)
    assert latest is signals[1] and latest.risk_gated                      # gated SELL is the newest gas signal ≤ now
    assert sp.latest_gas_signal(signals[:1], now=NOW) is signals[0]
    assert sp.latest_gas_signal(signals[2:3], now=NOW) is None              # power only
    with pytest.raises(ValueError):
        sp.latest_gas_signal(signals, now=pd.Timestamp("2026-10-05T10:00:00"))


def test_formatting() -> None:
    assert sp.fmt_weight(0.123) == "▲ +12.30 %" and sp.fmt_weight(-0.04) == "▼ −4.00 %"
    assert sp.fmt_weight(1e-9) == "0.00 %" and sp.fmt_weight(math.nan) == "–"
    assert sp.fmt_exposure(-3e-17) == "0.00" and sp.fmt_exposure(0.25) == "+0.25" and sp.fmt_exposure(math.inf) == "–"
    assert sp.fmt_break_even(None) == sp.UNREACHABLE and sp.fmt_break_even(0.5283) == "≥ 0.53"
    assert sp.fmt_bps(33.04) == "33.0 bps" and sp.fmt_bps(math.nan) == "–"
    assert sp.default_slippage_bps() == 10 and sp.default_slippage_bps(1.0) == 5 and sp.default_slippage_bps(99.0) == 40


def test_universe_table_shows_priors_costs_alpha_and_weights() -> None:
    router = er.FundamentalEquityRouter()
    decision = router.explain(er.hypothetical_signal("SELL", 0.8, timestamp=NOW), now=NOW)
    table = sp.universe_table(router, decision, {"EQNR.OL": -0.2, "ORSTED.CO": 0.2}, trade_date=NOW)
    assert list(table.columns) == list(sp.TABLE_COLUMNS) and len(table) == len(router.tickers)
    rows = table.set_index("Ticker")
    assert rows.loc["EQNR.OL", "IS_Revenue_Beta"] == 0.45 and rows.loc["EQNR.OL", "Alpha (bps)"] == pytest.approx(-54.4)
    assert rows.loc["EQNR.OL", "Gewicht"] == "▼ −20.00 %" and rows.loc["UN01.DE", "Status"] == "⛔ nicht investierbar"
    assert rows.loc["TTE.PA", "RT-Kosten (bps)"] == 50.0 and rows.loc["RWE.DE", "RT-Kosten (bps)"] == 10.0
    blocked = router.explain(er.hypothetical_signal("SELL", 0.4, timestamp=NOW), now=NOW)
    weak = sp.universe_table(router, blocked).set_index("Ticker")
    assert weak.loc["EQNR.OL", "α vor Hurdle (bps)"] == pytest.approx(-27.2)
    assert weak.loc["EQNR.OL", "Alpha (bps)"] == 0.0


def test_hurdle_pass_rate_over_the_log() -> None:
    """The free gas SELL (conf ≈ 0.81) is evaluated and passes at 10 bps / leg, fails at 35 bps / leg; the gated SELL,
    the power BUY and the future signal are not evaluated."""
    signals = engine_signals()
    assert sp.hurdle_pass_rate(er.FundamentalEquityRouter(), signals, now=NOW) == (1, 1)
    measured = er.FundamentalEquityRouter(slippage_bps_per_leg=35.0)
    assert sp.hurdle_pass_rate(measured, signals, now=NOW) == (0, 1)
    assert sp.hurdle_pass_rate(measured, signals, now=NOW,
                               macro=te.hypothetical_fleet_pivot(NOW - pd.Timedelta(hours=6))) == (1, 1)
    assert sp.hurdle_pass_rate(er.FundamentalEquityRouter(), [], now=NOW) == (0, 0)
    with pytest.raises(ValueError):
        sp.hurdle_pass_rate(er.FundamentalEquityRouter(), signals, now=pd.Timestamp("2026-10-05T10:00:00"))


def test_load_macro(tmp_path: Path) -> None:
    path = tmp_path / "macro.json"
    assert sp.load_macro(path, now=NOW) == (None, None)
    signal = te.hypothetical_fleet_pivot(NOW - pd.Timedelta(hours=3))
    te.MacroSignalLog(path).append(signal)
    assert sp.load_macro(path, now=NOW) == (signal, None)
    path.write_text("{broken", encoding="utf-8")
    macro, problem = sp.load_macro(path, now=NOW)
    assert macro is None and problem is not None and "JSON" in problem


def test_weights_figure_colours_and_labels() -> None:
    fig = sp.weights_figure({"A": 0.2, "B": -0.15, "C": 0.0, "D": -0.05}, names={"A": "Alpha"}, max_abs_weight=0.2)
    bar = fig.data[0]
    assert list(bar.y) == ["B", "D", "A · Alpha"]                          # sorted, flat names not drawn
    assert list(bar.marker.color) == [sp.SHORT_COLOUR, sp.SHORT_COLOUR, sp.LONG_COLOUR]
    assert list(bar.text) == ["▼ −15.00 %", "▼ −5.00 %", "▲ +20.00 %"]
    empty = sp.weights_figure({"A": 0.0})
    assert not empty.data and "Kein Trade" in empty.layout.annotations[0].text


def test_book_kpis() -> None:
    router = er.FundamentalEquityRouter()
    alpha = router.generate_alpha_vector(er.hypothetical_signal("SELL", 0.8, timestamp=NOW), now=NOW)
    result = opt.PortfolioOptimizer().optimize(alpha, opt.placeholder_covariance(len(alpha)),
                                               factor_loadings={sp.BETA_FACTOR: router.market_betas()},
                                               allowed_sides=router.allowed_sides(),
                                               round_trip_cost_bps=router.round_trip_cost_bps(NOW), include_costs=False)
    k = sp.book_kpis(result)
    assert abs(k["net"]) <= 1e-12 and abs(k["beta"]) <= 1e-12 and k["gross"] == pytest.approx(1.0, abs=1e-5)
    assert k["alpha_bps"] > 0 > k["net_alpha_bps"] and k["alpha_per_gross_bps"] == pytest.approx(k["alpha_bps"], rel=1e-6)


# =====================================================================================================================
# Streamlit runtime
# =====================================================================================================================
def _app(log_path: str, macro_path: str, now: str, scenario: bool, costs: bool, slippage: int | None = None,
         macro: str | None = None, confidence: float | None = None) -> None:
    from pathlib import Path

    import pandas as pd
    import streamlit as st

    from src.dashboard.components.statarb_portfolio import SOURCE_SCENARIO, render_statarb_portfolio

    if scenario:
        st.session_state.setdefault("t_source", SOURCE_SCENARIO)
    st.session_state.setdefault("t_costs", costs)
    if slippage is not None:
        st.session_state.setdefault("t_slippage", slippage)
    if macro is not None:
        st.session_state.setdefault("t_macro", macro)
    if confidence is not None:
        st.session_state.setdefault("t_conf", confidence)
    render_statarb_portfolio(log_path=Path(log_path), macro_log_path=Path(macro_path), now=pd.Timestamp(now),
                             key_prefix="t")


def _run(app: AppTest) -> AppTest:
    app.run(timeout=60)
    assert not app.exception, [e.value for e in app.exception]
    return app


def _metrics(app: AppTest) -> dict[str, Any]:
    return {m.label: m.value for m in app.metric}


def test_render_without_logs(tmp_path: Path) -> None:
    app = _run(AppTest.from_function(_app, args=(str(tmp_path / "none.json"), str(tmp_path / "m.json"),
                                                 NOW.isoformat(), False, True)))
    assert any("Kein Gas-Hub-Signal" in i.value for i in app.info)
    k = _metrics(app)
    assert k["Net Exposure (Σw)"] == "0.00" and k["Gross Exposure (Σ|w|)"] == "0.00"
    assert k["Expected Signal Alpha"] == "+0.0 bps" and k["Best Pair Net Edge"] == "–"
    assert k["Log-Signale über der Kosten-Hürde"] == "0 / 0" and k["Break-even-Konfidenz SELL"] == "≥ 0.53"
    assert not app.error and app.slider(key="t_slippage").value == 10
    assert any("Kein FLEET_PIVOT_EU" in c.value for c in app.caption)


def test_render_on_the_log_shows_the_gate(log_path: Path, tmp_path: Path) -> None:
    app = _run(AppTest.from_function(_app, args=(str(log_path), str(tmp_path / "m.json"), NOW.isoformat(), False,
                                                 True)))
    assert any("risk-gated" in m.value for m in app.markdown)
    k = _metrics(app)
    assert k["Gross Exposure (Σ|w|)"] == "0.00" and k["Log-Signale über der Kosten-Hürde"] == "1 / 1"
    assert not any("Kosten-Hürde verfehlt" in e.value for e in app.error)     # signal gate, not the hurdle


def test_render_scenario_passes_at_frozen_costs_and_fails_at_measured_spreads(tmp_path: Path) -> None:
    args = (str(tmp_path / "none.json"), str(tmp_path / "m.json"), NOW.isoformat(), True, True)
    frozen = _run(AppTest.from_function(_app, args=args))
    k = _metrics(frozen)
    assert k["Best Pair Net Edge"] == "33.0 bps" and float(k["Gross Exposure (Σ|w|)"]) > 0
    assert not frozen.error and any("What-if" in w.value for w in frozen.warning)
    measured = _run(AppTest.from_function(_app, args=(*args, 35)))
    assert any("Kosten-Hürde verfehlt" in e.value for e in measured.error)
    assert any("Simulation" in c.value for c in measured.caption)
    k = _metrics(measured)
    assert k["Gross Exposure (Σ|w|)"] == "0.00" and k["Best Pair Net Edge"] == "-17.0 bps"
    assert k["Break-even-Konfidenz SELL"] == sp.UNREACHABLE


def test_render_fleet_pivot_scenario_upscales(tmp_path: Path) -> None:
    args = (str(tmp_path / "none.json"), str(tmp_path / "m.json"), NOW.isoformat(), True, True)
    weak = _run(AppTest.from_function(_app, args=(*args, None, None, 0.4)))
    assert any("Kosten-Hürde verfehlt" in e.value for e in weak.error)
    lifted = _run(AppTest.from_function(_app, args=(*args, None, sp.MACRO_SCENARIO, 0.4)))
    assert not lifted.error and any("FLEET_PIVOT_EU (3 Schiffe)" in w.value for w in lifted.warning)
    assert any("× 2.5" in m.value for m in lifted.markdown)
    assert float(_metrics(lifted)["Gross Exposure (Σ|w|)"]) > 0


def test_render_with_macro_log(tmp_path: Path) -> None:
    macro_path = tmp_path / "macro.json"
    te.MacroSignalLog(macro_path).append(te.hypothetical_fleet_pivot(NOW - pd.Timedelta(hours=4)))
    app = _run(AppTest.from_function(_app, args=(str(tmp_path / "none.json"), str(macro_path), NOW.isoformat(), True,
                                                 True, None, None, 0.4)))
    assert any("× 2.5" in m.value for m in app.markdown) and not app.error


def test_render_with_corrupt_logs(tmp_path: Path) -> None:
    bad = tmp_path / "signals_log.json"
    bad.write_text("{not json", encoding="utf-8")
    app = _run(AppTest.from_function(_app, args=(str(bad), str(tmp_path / "m.json"), NOW.isoformat(), False, True)))
    assert any("Signal-Log nicht lesbar" in e.value for e in app.error)
    bad_macro = tmp_path / "macro.json"
    bad_macro.write_text("{not json", encoding="utf-8")
    app = _run(AppTest.from_function(_app, args=(str(tmp_path / "none.json"), str(bad_macro), NOW.isoformat(), True,
                                                 True)))
    assert any("Macro-Log nicht lesbar" in e.value for e in app.error)


# =====================================================================================================================
# Wiring
# =====================================================================================================================
def test_app_registers_the_statarb_tab_inside_the_guarded_import() -> None:
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert source.count("render_statarb_portfolio") == 2 and '"🧮 Quantamental StatArb"' in source
    tree = ast.parse(source)
    guarded = [n for n in ast.walk(tree) if isinstance(n, ast.Try)
               and any(isinstance(s, ast.ImportFrom) and s.module == "src.dashboard.components.statarb_portfolio"
                       for s in n.body)]
    assert len(guarded) == 1
    tabs = source.split("st.tabs([")[1].split("])")[0]
    assert tabs.index("Paper Trading & PnL") < tabs.index("Quantamental StatArb") < tabs.index("Research")


def test_component_imports_the_optimizer_lazily() -> None:
    """A missing cvxpy must not take the other terminal tabs down (they share one guarded import in app.py)."""
    tree = ast.parse((ROOT / "src" / "dashboard" / "components" / "statarb_portfolio.py").read_text(encoding="utf-8"))
    top_level = {n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
    top_level |= {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    assert "src.execution.optimizer" not in top_level and "cvxpy" not in top_level
