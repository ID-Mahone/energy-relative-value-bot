"""Live engine parity: |Z|-ranked slot allocation, direction-aware exits, atomic state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.execution import hourly_job
from src.execution.hourly_job import PairSnapshot, process_cycle


class _NoWeatherVeto:
    def evaluate_pair_veto(self, stock_a: str, stock_b: str, raw_signal: str) -> tuple[bool, float, str]:
        return False, 0.0, "NONE"


def _snap(pair: str, z: float, spread: float = 0.0005, p_value: float = 0.01) -> PairSnapshot:
    a, b = pair.split("/")
    return PairSnapshot(pair_id=pair, stock_a=a, stock_b=b, p_value=p_value, z=z,
                        price_a=10.0, price_b=10.0, spread=spread, tradable=True)


def _signals(records: list[tuple[Any, ...]]) -> dict[str, str]:
    return {r[1]: r[6] for r in records}


def test_entries_are_allocated_by_abs_z(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(hourly_job, "MAX_CONCURRENT_PAIRS", 2)
    conn = duckdb.connect(str(tmp_path / "state.duckdb"))
    hourly_job._ensure_schema(conn)
    snapshots = {p.pair_id: p for p in [_snap("A/B", 2.5), _snap("C/D", -3.2), _snap("E/F", 2.9)]}
    records = process_cycle(conn, snapshots, pd.Timestamp("2026-09-24 10:00", tz="UTC"), 0.0, _NoWeatherVeto())
    signals = _signals(records)
    assert signals["C/D"] == "BUY_PAIR" and signals["E/F"] == "SELL_PAIR" and signals["A/B"] == "VETOED"
    conn.close()


def test_long_pair_overshoot_is_reversal_not_hard_stop(tmp_path: Path) -> None:
    conn = duckdb.connect(str(tmp_path / "state.duckdb"))
    hourly_job._ensure_schema(conn)
    t0 = pd.Timestamp("2026-09-24 09:00", tz="UTC")
    process_cycle(conn, {"A/B": _snap("A/B", -2.6)}, t0, 0.0, _NoWeatherVeto())
    records = process_cycle(conn, {"A/B": _snap("A/B", 3.9)}, t0 + pd.Timedelta(hours=1), 0.0, _NoWeatherVeto())
    assert _signals(records)["A/B"] == "CLOSED_REVERSAL"
    conn.close()


def test_no_reentry_in_same_cycle_and_css_missing_vetoes(tmp_path: Path) -> None:
    conn = duckdb.connect(str(tmp_path / "state.duckdb"))
    hourly_job._ensure_schema(conn)
    t0 = pd.Timestamp("2026-09-24 09:00", tz="UTC")
    process_cycle(conn, {"A/B": _snap("A/B", 2.6)}, t0, 0.0, _NoWeatherVeto())
    later = t0 + pd.Timedelta(hours=hourly_job.MAX_HOLDING_PERIOD_HOURS)
    records = process_cycle(conn, {"A/B": _snap("A/B", 2.6)}, later, 0.0, _NoWeatherVeto())
    assert _signals(records)["A/B"] == "CLOSED_TIME_STOP"
    records = process_cycle(conn, {"C/D": _snap("C/D", 2.6)}, later, None, _NoWeatherVeto())
    assert _signals(records)["C/D"] == "VETOED"
    conn.close()
