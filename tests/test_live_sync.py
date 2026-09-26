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


def _snap(pair: str, z: float, spread: float = 0.0005, p_value: float = 0.01, *,
          price_a: float = 10.0, ratio_mean: float = float("nan"), ratio_std: float = float("nan")) -> PairSnapshot:
    a, b = pair.split("/")
    return PairSnapshot(pair_id=pair, stock_a=a, stock_b=b, p_value=p_value, z=z,
                        price_a=price_a, price_b=10.0, spread=spread, tradable=True,
                        ratio_mean=ratio_mean, ratio_std=ratio_std)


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


def test_frozen_exit_frame_ignores_mean_drift(tmp_path: Path, monkeypatch: Any) -> None:
    """Ratio unchanged (1.03 vs μ_entry 1.00, σ_entry 0.01) but rolling z has decayed to 0.3."""
    t0 = pd.Timestamp("2026-09-24 09:00", tz="UTC")
    entry = _snap("A/B", 3.0, price_a=10.3, ratio_mean=1.0, ratio_std=0.01)
    later = _snap("A/B", 0.3, price_a=10.3, ratio_mean=1.02, ratio_std=0.012)

    signals = {}
    for mode in ("rolling", "frozen"):
        monkeypatch.setattr(hourly_job, "EXIT_Z_REFERENCE", mode)
        conn = duckdb.connect(str(tmp_path / f"{mode}.duckdb"))
        hourly_job._ensure_schema(conn)
        process_cycle(conn, {"A/B": entry}, t0, 0.0, _NoWeatherVeto())
        records = process_cycle(conn, {"A/B": later}, t0 + pd.Timedelta(hours=1), 0.0, _NoWeatherVeto())
        signals[mode] = _signals(records)["A/B"]
        conn.close()
    assert signals == {"rolling": "CLOSED_REVERSAL", "frozen": "HOLDING_OPEN"}


def test_schema_migration_adds_entry_moments_to_legacy_table(tmp_path: Path, monkeypatch: Any) -> None:
    conn = duckdb.connect(str(tmp_path / "legacy.duckdb"))
    conn.execute("""
        CREATE TABLE open_positions (
            pair VARCHAR NOT NULL, stock_a VARCHAR NOT NULL, stock_b VARCHAR NOT NULL,
            direction VARCHAR NOT NULL, entry_timestamp VARCHAR NOT NULL, entry_z_score DOUBLE NOT NULL,
            entry_price_a DOUBLE NOT NULL, entry_price_b DOUBLE NOT NULL,
            status VARCHAR NOT NULL DEFAULT 'OPEN', exit_timestamp VARCHAR, exit_z_score DOUBLE,
            exit_price_a DOUBLE, exit_price_b DOUBLE, exit_reason VARCHAR, pnl_proxy DOUBLE
        )
    """)
    conn.execute("INSERT INTO open_positions (pair, stock_a, stock_b, direction, entry_timestamp, entry_z_score, "
                 "entry_price_a, entry_price_b, status) VALUES ('A/B', 'A', 'B', 'SELL_PAIR', "
                 "'2026-09-24 09:00:00', 3.0, 10.3, 10.0, 'OPEN')")
    hourly_job._ensure_schema(conn)
    hourly_job._ensure_schema(conn)  # idempotent
    loaded = hourly_job._load_open_positions(conn)
    assert loaded["A/B"]["entry_ratio_mean"] is None
    # legacy position without stored moments falls back to the rolling z-score
    monkeypatch.setattr(hourly_job, "EXIT_Z_REFERENCE", "frozen")
    assert hourly_job.exit_zscore(loaded["A/B"], _snap("A/B", 0.3, price_a=10.3)) == 0.3
    conn.close()
