"""Tab "⚡ Live Signal Feed" (src/dashboard/components/signal_feed.py, DOCUMENTATION.md §4t).

Offline: a temporary signal log produced by the real engine; the tab runs once in Streamlit's AppTest runtime with and
without signals and with a corrupt log.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard.components import signal_feed as sf
from src.signals import event_engine as ee

NOW = pd.Timestamp("2026-10-01T12:00:00Z")


def produced_signals() -> list[ee.TradeSignal]:
    """Storage notice, 2 REMIT BUYs, 1 free AIS SELL, 1 gated AIS SELL, 1 signal 'from the future'."""
    clock = {"now": NOW - pd.Timedelta(days=2)}
    engine = ee.EventEngine(clock=lambda: clock["now"], kill_switch=lambda: False)
    out: list[ee.TradeSignal | None] = [engine.process_storage_regime(-0.172)]

    def remit(event_id: str, mw: float) -> ee.TradeSignal | None:
        return engine.process_remit_event({
            "event_id": event_id, "status": "Active", "unavailability_type": "unplanned", "bidding_zone": "DE_LU",
            "fuel": "gas", "capacity_mw": mw, "start_utc": clock["now"].isoformat(),
            "end_utc": (clock["now"] + pd.Timedelta(hours=10)).isoformat(),
            "published_at_utc": clock["now"].isoformat()}, current_sti=-0.172)

    out.append(remit("a", 800.0))
    clock["now"] = NOW - pd.Timedelta(hours=3)
    out.append(remit("b", 2_000.0))
    out.append(engine.process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=0.02, vessel_ref=1))
    clock["now"] = NOW - pd.Timedelta(hours=1)
    out.append(engine.process_ais_discrepancy("BE_ZEE", -2.1, 300.0, current_sti=-0.172, vessel_ref=2))
    clock["now"] = NOW + pd.Timedelta(hours=1)
    out.append(remit("future", 900.0))
    signals = [s for s in out if s is not None]
    assert len(signals) == 6
    return signals


@pytest.fixture()
def log_path(tmp_path: Path) -> Path:
    log = ee.SignalLog(tmp_path / "signals_log.json")
    log.append(produced_signals())
    return log.path


def test_frame_is_newest_first_and_filters_are_causal(log_path: Path) -> None:
    frame, problem = sf.load_signal_frame(log_path)
    assert problem is None and len(frame) == 6 and list(frame.columns) == list(sf.FEED_COLUMNS)
    assert frame["timestamp"].is_monotonic_decreasing
    view = sf.filter_signals(frame, now=NOW)
    assert len(view) == 5 and (view["timestamp"] <= NOW).all()                 # the future signal is hidden
    assert len(sf.filter_signals(frame, now=NOW, window=pd.Timedelta(hours=24))) == 3
    assert len(sf.filter_signals(frame, now=NOW, window=pd.Timedelta(hours=2))) == 1   # the gated SELL at now − 1 h
    assert len(sf.filter_signals(frame, now=NOW, window=pd.Timedelta(hours=1))) == 0   # (now − 1 h, now]: open start
    only_ais = sf.filter_signals(frame, now=NOW, triggers=["AIS_DISCREPANCY"])
    assert set(only_ais["action"]) == {"SELL"} and len(only_ais) == 2
    assert len(sf.filter_signals(frame, now=NOW, include_gated=False)) == 4
    assert len(sf.filter_signals(frame, now=NOW, actions=["NEUTRAL"])) == 1
    with pytest.raises(sf.SignalFeedError):
        sf.filter_signals(frame, now=NOW, triggers=["RSS"])
    with pytest.raises(sf.SignalFeedError):
        sf.filter_signals(frame, now=pd.Timestamp("2026-10-01T12:00"))


def test_metrics_active_ratio_and_gated_count(log_path: Path) -> None:
    frame, _ = sf.load_signal_frame(log_path)
    k = sf.feed_metrics(sf.filter_signals(frame, now=NOW))
    assert (k["total"], k["buy"], k["sell"], k["neutral"], k["gated"]) == (5, 2, 2, 1, 1)
    assert (k["active_buy"], k["active_sell"]) == (2, 1) and k["buy_sell_ratio"] == 2.0
    active = frame[(frame["timestamp"] <= NOW) & ~frame["risk_gated"] & frame["action"].isin(["BUY", "SELL"])]
    assert k["mean_active_confidence"] == pytest.approx(active["confidence_score"].mean())
    only_buy = sf.feed_metrics(sf.filter_signals(frame, now=NOW, actions=["BUY"]))
    assert math.isinf(only_buy["buy_sell_ratio"]) and sf.fmt_ratio(only_buy["buy_sell_ratio"]) == "∞"
    empty = sf.feed_metrics(sf.signals_frame([]))
    assert empty["total"] == 0 and math.isnan(empty["buy_sell_ratio"]) and sf.fmt_ratio(math.nan) == "–"
    assert sf.fmt_ratio(0.5) == "0.50"


def test_table_badges_and_row_round_trip(log_path: Path) -> None:
    frame, _ = sf.load_signal_frame(log_path)
    table = sf.table_frame(frame)
    assert list(table.columns) == list(sf.TABLE_COLUMNS)
    assert "⚠️ RISK GATED · 📉 SELL" in set(table["badge"]) and "🚀 BUY" in set(table["badge"])
    assert table["volume_mwh"].dtype == "int64"
    originals = {s.signal_id: s for s in ee.SignalLog(log_path).read()}
    for row in frame.to_dict("records"):
        rebuilt = sf.signal_from_row(row)
        assert rebuilt == originals[rebuilt.signal_id]


def test_confidence_figures(log_path: Path) -> None:
    frame, _ = sf.load_signal_frame(log_path)
    view = sf.filter_signals(frame, now=NOW)
    bars = sf.build_confidence_bars(view)
    by_name = {t.name: t for t in bars.data}
    legend = [t.name for t in bars.data if t.showlegend is not False]
    assert legend == ["BUY", "SELL", "NEUTRAL", "Risk gated (schraffiert)"]
    assert by_name["SELL"].marker.pattern is None or by_name["SELL"].marker.pattern.shape is None   # plain swatch
    assert by_name["SELL · gated"].marker.pattern.shape == "/" and len(by_name["SELL · gated"].x) == 1
    assert by_name["SELL · gated"].marker.pattern.fillmode == "overlay"     # colour stays visible under the hatch
    assert by_name["SELL · aktiv"].marker.pattern.shape == "" and len(by_name["SELL · aktiv"].x) == 1
    assert {t.legendgroup for t in bars.data if t.name.startswith("SELL")} == {"SELL"}
    assert by_name["BUY"].marker.color == sf.ACTION_COLOURS["BUY"] and len(by_name["BUY"].x) == 1   # legend dummy
    plotted = sum(len(t.x) for t in bars.data if t.showlegend is False)
    assert plotted == len(view)
    assert list(bars.layout.xaxis.categoryarray)[-1].endswith("TTF_PROMPT")   # newest bar on the right
    assert bars.layout.yaxis.range == (0, 1)
    k = sf.feed_metrics(view)
    gauge = sf.build_confidence_gauge(k["mean_active_confidence"], 3)
    assert gauge.data[0].value == pytest.approx(k["mean_active_confidence"] * 100)
    assert gauge.data[0].gauge.shape == "bullet"
    assert sf.build_confidence_gauge(math.nan, 0).data[0].value is None
    no_gated = sf.build_confidence_bars(sf.filter_signals(frame, now=NOW, include_gated=False))
    assert "Risk gated (schraffiert)" not in {t.name for t in no_gated.data}


def test_corrupt_log_is_reported_not_raised(tmp_path: Path) -> None:
    path = tmp_path / "signals_log.json"
    path.write_text("[]", encoding="utf-8")
    frame, problem = sf.load_signal_frame(path)
    assert frame.empty and problem is not None and "Schema" in problem
    frame, problem = sf.load_signal_frame(tmp_path / "missing.json")
    assert frame.empty and problem is None


# =====================================================================================================================
# Streamlit runtime
# =====================================================================================================================
def _feed_app(log_path: str, now: str) -> None:
    from pathlib import Path

    import pandas as pd

    from src.dashboard.components.signal_feed import render_signal_feed

    render_signal_feed(log_path=Path(log_path), now=pd.Timestamp(now), refresh_seconds=None)


def _run(app: AppTest) -> AppTest:
    app.run(timeout=60)
    assert not app.exception, [e.value for e in app.exception]
    return app


def _metrics(app: AppTest) -> list[Any]:
    return [m.value for m in app.metric]


def test_render_signal_feed_tab(log_path: Path, tmp_path: Path) -> None:
    empty = _run(AppTest.from_function(_feed_app, args=(str(tmp_path / "none.json"), NOW.isoformat())))
    assert any("Noch keine Signale" in i.value for i in empty.info)
    app = _run(AppTest.from_function(_feed_app, args=(str(log_path), NOW.isoformat())))
    assert _metrics(app) == ["5", "2 : 1", "1", "80%"]                         # (0.60 + 1.00 + 0.81) / 3 active
    assert len(app.dataframe) == 1 and len(app.get("plotly_chart")) == 2
    app.toggle(key="signals_gated").set_value(False)
    app.run(timeout=60)
    assert not app.exception and _metrics(app)[:3] == ["4", "2 : 1", "0"]
    app.selectbox(key="signals_window").set_value("24 h")
    app.run(timeout=60)
    assert not app.exception and _metrics(app)[0] == "2"
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    broken = _run(AppTest.from_function(_feed_app, args=(str(bad), NOW.isoformat())))
    assert any("nicht lesbar" in e.value for e in broken.error)
