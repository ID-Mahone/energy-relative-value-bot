"""Tab "🧾 Paper Trading & PnL" (src/dashboard/components/paper_pnl.py, DOCUMENTATION.md §4v).

Offline: a temporary ledger written by the real paper engine (signals from the real event engine, prices from a fixed
series); the tab runs once in Streamlit's AppTest runtime with a populated, a missing, a stale and a corrupt ledger.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard.components import paper_pnl as pp
from src.execution import paper_trader as pt
from src.execution import price_feed as pf
from src.signals import event_engine as ee

ROOT = Path(__file__).resolve().parents[1]
T0 = pd.Timestamp("2026-10-05T10:00:00Z")
H = pd.Timedelta(hours=1)
NOW = T0 + 80 * H


class FixedFeed:
    def __init__(self, points: Sequence[tuple[pd.Timestamp, float]]) -> None:
        index = pd.DatetimeIndex([t for t, _ in points])
        self.series = pf.PriceSeries("TTF=F", pd.DataFrame(
            {"price": [p for _, p in points], "source": ["intraday"] * len(points)}, index=index))

    def history(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pf.PriceSeries:
        return self.series

    def latest_quote(self, ticker: str, now: pd.Timestamp | None = None) -> pf.PriceQuote:
        quote = self.series.asof(now or NOW)
        assert quote is not None
        return quote


def _sell(at: pd.Timestamp, vessel: int, sti: float = 0.02) -> ee.TradeSignal:
    signal = ee.EventEngine(clock=lambda: at, kill_switch=lambda: False).process_ais_discrepancy(
        "NL_GATE", -2.1, 300.0, current_sti=sti, vessel_ref=vessel)
    assert signal is not None
    return signal


def _buy(at: pd.Timestamp) -> ee.TradeSignal:
    signal = ee.EventEngine(clock=lambda: at, kill_switch=lambda: False).process_remit_event({
        "event_id": f"gas-{at.value}", "status": "Active", "unavailability_type": "unplanned",
        "asset_class": "gas_supply", "country": "NL", "capacity_mw": 900.0, "start_utc": at.isoformat(),
        "end_utc": (at + 10 * H).isoformat(), "published_at_utc": at.isoformat()}, current_sti=0.02)
    assert signal is not None
    return signal


PRICES = [(T0 + H, 70.0), (T0 + 2 * H, 69.0), (T0 + 30 * H, 68.0), (T0 + 73 * H, 67.0), (T0 + 76 * H, 73.0),
          (T0 + 79 * H, 74.0)]


@pytest.fixture()
def ledger_path(tmp_path: Path) -> Path:
    """CLOSED SELL (winner), OPEN BUY (winner), OPEN SELL (loser), PENDING SELL, REJECTED gated SELL, EXPIRED SELL."""
    ledger = pt.PaperLedger(tmp_path / "paper_trades.json")
    clock = {"now": NOW}
    engine = pt.PaperTradingEngine(feed=FixedFeed(PRICES), ledger=ledger, clock=lambda: clock["now"])
    engine.execute_signal(_sell(T0, 1))                                   # fill 70 → exit 67 (T0 + 73 h): winner
    engine.execute_signal(_buy(T0 + 40 * H))                              # fill 67 → mark 74: winner
    engine.execute_signal(_sell(T0 + 74 * H, 2))                          # fill 73 → mark 74: loser
    engine.execute_signal(_sell(T0 + 79.5 * H, 3))                        # no quote after T0 + 79.5 h yet
    engine.execute_signal(_sell(T0 + 3 * H, 4, sti=-0.172))               # risk-gated
    expired_feed = FixedFeed([(T0 - 100 * H, 70.0), (NOW, 70.0)])
    expired = pt.PaperTradingEngine(feed=expired_feed, clock=lambda: clock["now"])
    record = expired.execute_signal(_sell(T0 - 90 * H, 5))
    assert record.status == pt.EXPIRED
    engine._records[record.signal_id] = record
    engine.save()
    return ledger.path


def _records(path: Path) -> list[pt.ExecutionRecord]:
    snapshot, problem = pp.load_ledger(path)
    assert problem is None
    return list(snapshot.executions)


def test_visible_splits_executed_and_not_executed_newest_first(ledger_path: Path) -> None:
    records = _records(ledger_path)
    executed = pp.visible(records, now=NOW)
    assert [r.status for r in executed] == [pt.PENDING, pt.OPEN, pt.OPEN, pt.CLOSED]
    assert [r.signal_time for r in executed] == sorted((r.signal_time for r in executed), reverse=True)
    others = pp.visible(records, now=NOW, statuses=pp.NOT_EXECUTED_STATUSES)
    assert sorted(r.status for r in others) == [pt.EXPIRED, pt.REJECTED]
    assert len(pp.visible(records, now=T0 + 50 * H)) == 2                     # later signals are not shown yet
    with pytest.raises(pp.PaperPnlError):
        pp.visible(records, now=pd.Timestamp("2026-10-05 10:00"))


def test_table_has_the_mission_columns_and_pnl_values(ledger_path: Path) -> None:
    executed = pp.visible(_records(ledger_path), now=NOW)
    table = pp.table_frame(executed)
    assert list(table.columns) == list(pp.TABLE_COLUMNS)
    assert list(table.columns[:6]) == ["signal_time", "action", "status", "entry_price", "current_price", "pnl_eur"]
    closed = table[table["status"] == pp.STATUS_LABELS[pt.CLOSED]].iloc[0]
    assert (closed["action"], closed["entry_price"], closed["current_price"]) == ("📉 SELL", 69.95, 67.0)
    assert closed["pnl_eur"] == round((67.05 - 69.95) * -720, 2) == 2088.0
    pending = table[table["status"] == pp.STATUS_LABELS[pt.PENDING]].iloc[0]
    assert math.isnan(pending["entry_price"]) and math.isnan(pending["pnl_eur"])
    opened = table[table["status"] == pp.STATUS_LABELS[pt.OPEN]]
    assert sorted(opened["pnl_eur"]) == [round((74.0 - 72.95) * -720, 2), round((74.0 - 67.05) * 720, 2)]
    assert set(opened["instrument"]) == {"TTF_PROMPT (TTF=F)"}


@pytest.mark.parametrize(("value", "text", "colour"), [
    (2088.0, "▲ +2,088.00 €", pp.PNL_POSITIVE), (-36.0, "▼ −36.00 €", pp.PNL_NEGATIVE), (0.0, "0.00 €", pp.PNL_FLAT),
    (None, "–", pp.PNL_FLAT), (math.nan, "–", pp.PNL_FLAT),
])
def test_pnl_is_signed_and_coloured_green_or_red(value: Any, text: str, colour: str) -> None:
    assert pp.fmt_pnl(value) == text and pp.pnl_colour(value) == colour
    style = pp.pnl_text_style(value)
    if colour == pp.PNL_FLAT:
        assert style == ""
    else:
        assert style == f"color: {colour}; font-weight: 600;"


def test_styled_table_colours_only_the_pnl_column(ledger_path: Path) -> None:
    html = pp.styled_table(pp.table_frame(pp.visible(_records(ledger_path), now=NOW))).to_html()
    cells: dict[str, list[str]] = {}
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", html.split("</style>")[0].split(">", 1)[1]):
        colour = re.search(r"color: (#[0-9a-f]{6})", body)
        if colour:
            cells.setdefault(colour.group(1), []).extend(s.strip().rsplit("_", 1)[1] for s in selectors.split(","))
    pnl_col = f"col{pp.TABLE_COLUMNS.index('pnl_eur')}"
    assert cells == {pp.PNL_POSITIVE: [pnl_col, pnl_col], pp.PNL_NEGATIVE: [pnl_col]}     # only the PnL cells
    assert "▲ +2,088.00 €" in html and "▼ −756.00 €" in html and "69.950" in html and "2026-10-05 10:00" in html
    assert pp.PNL_POSITIVE == "#0ca30c" and pp.PNL_NEGATIVE == "#e66767"       # ≥ 5:1 on the dark surface


def test_metrics_and_rejected_reasons(ledger_path: Path) -> None:
    records = _records(ledger_path)
    k = pp.ledger_metrics(pp.visible(records, now=NOW))
    assert (k["open"], k["closed"], k["pending"], k["winners"]) == (2, 1, 1, 1)
    assert k["open_mtm"] == round((74.0 - 72.95) * -720 + (74.0 - 67.05) * 720, 2) and k["realised"] == 2088.0
    rejected = pp.rejected_frame(pp.visible(records, now=NOW, statuses=pp.NOT_EXECUTED_STATUSES))
    assert any("Risk Gate" in r for r in rejected["reason"]) and any("nie ausgeführt" in r for r in rejected["reason"])


def test_sparklines_show_the_pnl_path_since_t0(ledger_path: Path) -> None:
    executed = pp.visible(_records(ledger_path), now=NOW)
    closed = next(r for r in executed if r.status == pt.CLOSED)
    fig = pp.build_sparkline(closed)
    line, end = fig.data
    assert line.line.shape == "hv" and line.line.width == 2 and line.fill == "tozeroy"
    assert list(line.x) == [1.0, 2.0, 30.0, 73.0] and list(line.y) == [-36.0, 684.0, 1404.0, 2088.0]
    assert line.line.color == pp.PNL_POSITIVE and line.fillcolor == "rgba(12,163,12,0.1)"
    assert list(end.text) == ["▲ +2,088.00 €"] and end.marker.size >= 8 and end.marker.line.width == 2
    assert fig.layout.xaxis.range[1] >= 73.0 and any(s.x0 == 72.0 for s in fig.layout.shapes)
    loser = next(r for r in executed if r.status == pt.OPEN and r.action == "SELL")
    assert pp.build_sparkline(loser).data[0].line.color == pp.PNL_NEGATIVE
    pending = next(r for r in executed if r.status == pt.PENDING)
    empty = pp.build_sparkline(pending)
    assert not empty.data and "wartet" in empty.layout.annotations[0].text
    assert "📉 SELL TTF=F" in pp.sparkline_title(closed) and "🏁 geschlossen" in pp.sparkline_title(closed)


def test_missing_and_corrupt_ledgers_are_reported_not_raised(tmp_path: Path) -> None:
    snapshot, problem = pp.load_ledger(tmp_path / "missing.json")
    assert snapshot.executions == () and problem is None
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    snapshot, problem = pp.load_ledger(bad)
    assert snapshot.executions == () and problem is not None and "JSON" in problem


def test_dashboard_component_reads_the_ledger_only() -> None:
    tree = ast.parse((ROOT / "src" / "dashboard" / "components" / "paper_pnl.py").read_text(encoding="utf-8"))
    calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not calls & {"history", "latest_quote", "update_marks", "execute_signal", "write", "save"}


def test_app_registers_the_paper_tab_inside_the_guarded_import() -> None:
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert source.count("render_paper_pnl") == 2 and '"🧾 Paper Trading & PnL"' in source
    tree = ast.parse(source)
    guarded = [n for n in ast.walk(tree) if isinstance(n, ast.Try)
               and any(isinstance(s, ast.ImportFrom) and s.module == "src.dashboard.components.paper_pnl"
                       for s in n.body)]
    assert len(guarded) == 1
    tabs = source.split("st.tabs([")[1].split("])")[0]
    assert tabs.index("Live Signal Feed") < tabs.index("Paper Trading & PnL") < tabs.index("Research")


# =====================================================================================================================
# Streamlit runtime
# =====================================================================================================================
def _paper_app(ledger_path: str, now: str) -> None:
    from pathlib import Path

    import pandas as pd

    from src.dashboard.components.paper_pnl import render_paper_pnl

    render_paper_pnl(ledger_path=Path(ledger_path), now=pd.Timestamp(now), refresh_seconds=None)


def _run(app: AppTest) -> AppTest:
    app.run(timeout=60)
    assert not app.exception, [e.value for e in app.exception]
    return app


def test_render_paper_tab(ledger_path: Path, tmp_path: Path) -> None:
    missing = _run(AppTest.from_function(_paper_app, args=(str(tmp_path / "none.json"), NOW.isoformat())))
    assert any("Noch kein Paper-Ledger" in i.value for i in missing.info)
    app = _run(AppTest.from_function(_paper_app, args=(str(ledger_path), (NOW + pd.Timedelta(minutes=5)).isoformat())))
    assert [m.value for m in app.metric] == ["74.000 €/MWh", "▲ +4,248.00 €", "▲ +2,088.00 €", "1"]
    assert [m.label for m in app.metric][:3] == ["TTF=F aktuell · Kurs 10-08 17:00 UTC",
                                                 "📈 Offen · 2 Position(en), MTM",
                                                 "🏁 Geschlossen · 1 (1 > 0), realisiert"]
    assert len(app.dataframe) == 2 and len(app.get("plotly_chart")) == 4          # table + rejected; 4 sparklines
    assert not app.warning
    stale = _run(AppTest.from_function(_paper_app, args=(str(ledger_path), (NOW + 2 * H).isoformat())))
    assert any("läuft der Paper-Trader" in w.value for w in stale.warning)
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    broken = _run(AppTest.from_function(_paper_app, args=(str(bad), NOW.isoformat())))
    assert any("nicht lesbar" in e.value for e in broken.error)
