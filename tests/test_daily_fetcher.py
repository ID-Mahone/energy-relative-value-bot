"""Daily data layer (Phase D1): corporate actions, plausibility report, snapshot integrity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.daily_fetcher import (
    ADJUSTED_FILE, MANIFEST_FILE, RAW_FILE, DailyDataError, SnapshotIntegrityError, adjust_history,
    apply_split_adjustment, build_snapshot, dividend_adjustment_factors, download_histories, load_snapshot,
    normalize_history, run_download, save_snapshot,
)


def _yahoo_frame(close: list[float], *, start: str = "2024-03-04", tz: str | None = "Europe/Madrid",
                 dividends: dict[int, float] | None = None, splits: dict[int, float] | None = None,
                 volume: list[float] | None = None, adj_close: list[float] | None = None) -> pd.DataFrame:
    """Frame shaped like ``yf.Ticker(...).history(auto_adjust=False, actions=True)``."""
    index = pd.bdate_range(start, periods=len(close))
    if tz:
        index = index.tz_localize(tz)
    close_arr = np.asarray(close, dtype=float)
    frame = pd.DataFrame({
        "Open": close_arr, "High": close_arr * 1.01, "Low": close_arr * 0.99, "Close": close_arr,
        "Volume": volume if volume is not None else [1e6] * len(close),
        "Dividends": 0.0, "Stock Splits": 0.0,
    }, index=index)
    if adj_close is not None:
        frame["Adj Close"] = adj_close
    for pos, amount in (dividends or {}).items():
        frame.iloc[pos, frame.columns.get_loc("Dividends")] = amount
    for pos, ratio in (splits or {}).items():
        frame.iloc[pos, frame.columns.get_loc("Stock Splits")] = ratio
    return frame


def test_normalize_history_keeps_exchange_local_trading_dates() -> None:
    frame = _yahoo_frame([10.0, 10.5, 11.0])       # 00:00 Europe/Madrid = 23:00 UTC of the previous day
    out = normalize_history(frame)
    assert out.index.tz is None
    assert [d.date().isoformat() for d in out.index] == ["2024-03-04", "2024-03-05", "2024-03-06"]
    assert list(out.columns) == ["open", "high", "low", "close", "adj_close", "volume", "dividends", "splits"]
    assert out["adj_close"].isna().all()                             # missing Yahoo column → NaN, not a crash
    with pytest.raises(DailyDataError):
        normalize_history(frame.drop(columns=["Close"]))


def test_dividend_adjustment_is_exact_crsp_total_return() -> None:
    close = [10.0, 10.2, 9.9, 10.0, 10.1, 9.8]
    raw = normalize_history(_yahoo_frame(close, dividends={2: 0.5, 4: 0.2}))
    factor, events = dividend_adjustment_factors(raw["close"], raw["dividends"])
    f1, f2 = 9.9 / (9.9 + 0.5), 10.1 / (10.1 + 0.2)
    np.testing.assert_allclose(factor.to_numpy(), [f1 * f2, f1 * f2, f2, f2, 1.0, 1.0], rtol=1e-12)
    assert [e["status"] for e in events] == ["applied", "applied"]

    adjusted = adjust_history(raw).frame
    # the adjusted return across an ex-date equals the total return (price + dividend) / previous close
    assert adjusted["close"].iloc[2] / adjusted["close"].iloc[1] == pytest.approx((9.9 + 0.5) / 10.2, rel=1e-12)
    assert adjusted["close"].iloc[4] / adjusted["close"].iloc[3] == pytest.approx((10.1 + 0.2) / 10.0, rel=1e-12)
    assert adjusted["close"].iloc[-1] == pytest.approx(9.8)                          # latest price unadjusted
    ratios = adjusted[["open", "high", "low", "close"]].div(raw[["open", "high", "low", "close"]])
    assert np.allclose(ratios.to_numpy(), factor.to_numpy()[:, None])               # same factor on O/H/L/C


def test_split_detection_never_double_adjusts() -> None:
    unadjusted = normalize_history(_yahoo_frame([100.0, 102.0, 51.0, 52.0], splits={2: 2.0},
                                                volume=[1e6, 1e6, 2e6, 2e6]))
    frame, events = apply_split_adjustment(unadjusted)
    assert events[0]["action"] == "applied"
    np.testing.assert_allclose(frame["close"].to_numpy(), [50.0, 51.0, 51.0, 52.0])
    np.testing.assert_allclose(frame["volume"].to_numpy(), [2e6, 2e6, 2e6, 2e6])

    already = normalize_history(_yahoo_frame([50.0, 51.0, 51.0, 52.0], splits={2: 2.0}))
    frame, events = apply_split_adjustment(already)
    assert events[0]["action"] == "already_adjusted"
    np.testing.assert_allclose(frame["close"].to_numpy(), [50.0, 51.0, 51.0, 52.0])

    small = normalize_history(_yahoo_frame([50.0, 51.0, 49.0, 52.0], splits={2: 1.05}))
    assert apply_split_adjustment(small)[1][0]["action"] == "assumed_adjusted_small_ratio"


def _clean_history(n: int = 40, seed: int = 0, start: str = "2024-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 20.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return normalize_history(_yahoo_frame(list(close), start=start, tz=None))


def test_plausibility_report_flags_data_problems() -> None:
    clean = _clean_history(seed=1)
    dirty = _clean_history(seed=2).copy()
    dirty.iloc[10, dirty.columns.get_loc("close")] *= 1.5                           # +40 % print, reverts next day
    dirty.iloc[12, dirty.columns.get_loc("high")] = dirty.iloc[12]["low"] * 0.9     # high < low
    dirty.iloc[20:26, dirty.columns.get_loc("close")] = dirty.iloc[20]["close"]     # 6 identical closes
    dirty.iloc[20:26, dirty.columns.get_loc("high")] = dirty.iloc[20]["close"] * 1.01
    dirty.iloc[20:26, dirty.columns.get_loc("low")] = dirty.iloc[20]["close"] * 0.99
    dirty.iloc[20:26, dirty.columns.get_loc("open")] = dirty.iloc[20]["close"]
    dirty.iloc[30, dirty.columns.get_loc("volume")] = 0.0                           # zero volume → not live
    dirty = dirty.drop(dirty.index[33:35])                                          # two missing days
    broken = _clean_history(seed=3).copy()
    broken.iloc[5, broken.columns.get_loc("low")] = -1.0

    snapshot = build_snapshot({"CLEAN": clean, "DIRTY": dirty, "BROKEN": broken})
    rep = snapshot.plausibility
    assert rep["CLEAN"]["status"] == "ok" and rep["CLEAN"]["issues"] == []
    dirty_rep = rep["DIRTY"]
    assert dirty_rep["status"] == "warn"
    assert dirty_rep["outliers"]["count"] >= 2                                      # jump up and back down
    assert dirty_rep["ohlc_violations"] >= 1
    assert dirty_rep["stale_runs"]["count"] == 1 and dirty_rep["stale_runs"]["longest"] >= 6
    assert dirty_rep["zero_volume_days"] == 1
    assert dirty_rep["missing_vs_calendar"]["count"] == 3                           # 2 dropped + 1 zero-volume day
    assert rep["BROKEN"]["status"] == "error"


def test_adjusted_close_crosscheck_against_yahoo(tmp_path: Path) -> None:
    close = [10.0, 10.2, 9.9, 10.0]
    f_yahoo, f_exact = 1 - 0.5 / 10.2, 9.9 / 10.4                  # Yahoo's first-order factor vs exact TR
    yahoo_adj = [10.0 * f_yahoo, 10.2 * f_yahoo, 9.9, 10.0]
    raw = normalize_history(_yahoo_frame(close, dividends={2: 0.5}, adj_close=yahoo_adj))
    rep = build_snapshot({"X": raw}).plausibility["X"]
    assert rep["adj_close_crosscheck_max_rel_dev"] == pytest.approx(abs(f_exact / f_yahoo - 1), abs=1e-6)
    assert rep["status"] == "ok"                                    # 0.1 % method difference < 0.5 % threshold
    wrong = normalize_history(_yahoo_frame(close, dividends={2: 0.5}, adj_close=[c * 0.97 for c in close]))
    rep = build_snapshot({"X": wrong}).plausibility["X"]
    assert any("Adj-Close" in issue for issue in rep["issues"])


def test_snapshot_roundtrip_checksums_and_tamper_detection(tmp_path: Path) -> None:
    histories = {"AAA": _clean_history(seed=4), "BBB": _clean_history(seed=5)}
    snapshot = build_snapshot(histories, {"CCC": "HTTP 404"})
    directory = tmp_path / "2026-09-26"
    manifest = save_snapshot(snapshot, directory, {"tickers": ["AAA", "BBB", "CCC"], "start": "2024-01-01", "end": None})

    on_disk = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    for name in (RAW_FILE, ADJUSTED_FILE):
        assert on_disk["files"][name]["sha256"] == hashlib.sha256((directory / name).read_bytes()).hexdigest()
    assert on_disk["tickers_failed"] == {"CCC": "HTTP 404"} and on_disk["fingerprint"] == manifest["fingerprint"]
    assert on_disk["plausibility"]["summary"]["ok"] == 2

    loaded = load_snapshot(directory)
    assert loaded.fingerprint == manifest["fingerprint"] and loaded.tickers == ["AAA", "BBB"]
    assert loaded.wide("close").shape == (40, 2) and loaded.live().all().all()
    np.testing.assert_allclose(loaded.wide("close", adjusted=False)["AAA"].to_numpy(), histories["AAA"]["close"])

    with pytest.raises(DailyDataError):                                            # snapshots are immutable
        save_snapshot(snapshot, directory, {})
    with (directory / ADJUSTED_FILE).open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(SnapshotIntegrityError):
        load_snapshot(directory)


def test_download_retries_and_records_failures(tmp_path: Path) -> None:
    calls: dict[str, int] = {}

    def fake_fetcher(ticker: str, start: str, end: str | None) -> pd.DataFrame:
        calls[ticker] = calls.get(ticker, 0) + 1
        if ticker == "BAD":
            raise DailyDataError("BAD: keine Daten geliefert.")
        if ticker == "FLAKY" and calls[ticker] == 1:
            raise DailyDataError("FLAKY: Timeout")
        return _yahoo_frame([10.0, 10.1, 10.2, 10.3, 10.4], start="2024-01-02")

    histories, failures = download_histories(["OK", "FLAKY", "BAD"], "2024-01-01", fetcher=fake_fetcher,
                                             retries=2, pause_seconds=0.0)
    assert set(histories) == {"OK", "FLAKY"} and set(failures) == {"BAD"}
    assert calls == {"OK": 1, "FLAKY": 2, "BAD": 2}

    code = run_download(["OK", "BAD"], "2024-01-01", None, tmp_path / "snap", fetcher=fake_fetcher,
                        retries=1, pause_seconds=0.0)
    assert code == 1                                                                # partial failure is surfaced
    manifest = json.loads((tmp_path / "snap" / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert list(manifest["tickers_failed"]) == ["BAD"] and manifest["tickers_ok"] == ["OK"]
    assert run_download(["BAD"], "2024-01-01", None, tmp_path / "none", fetcher=fake_fetcher,
                        retries=1, pause_seconds=0.0) == 2
    assert not (tmp_path / "none").exists()
