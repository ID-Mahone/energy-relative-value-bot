"""Intraday 1H/1D data layer (src/data/intraday_fetcher.py) - offline, synthetic Yahoo-shaped frames only."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import intraday_fetcher as f

FAR_FUTURE = pd.Timestamp("2030-01-01", tz="UTC")


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic Yahoo answers
# ---------------------------------------------------------------------------------------------------------------------
def yahoo_hourly(days: Sequence[str], stamps_local: Sequence[str], tz: str, *, base: float = 10.0,
                 currency: str | None = "EUR") -> pd.DataFrame:
    """Yahoo-like 1h frame: one bar per (day, exchange-local stamp), exchange-tz index (unit s, like yfinance)."""
    index = pd.DatetimeIndex([pd.Timestamp(f"{d} {s}") for d in days for s in stamps_local]).tz_localize(tz)
    n = len(index)
    close = base + 0.01 * np.arange(n)
    frame = pd.DataFrame({"Open": close - 0.005, "High": close + 0.02, "Low": close - 0.02, "Close": close,
                          "Adj Close": close, "Volume": 1000.0}, index=index.as_unit("s"))
    frame.index.name = "Datetime"
    frame.attrs["currency"] = currency
    return frame


def yahoo_daily(days: Sequence[str], tz: str, *, dividends: dict[str, float] | None = None,
                currency: str | None = "EUR") -> pd.DataFrame:
    index = pd.DatetimeIndex(pd.to_datetime(list(days))).tz_localize(tz).as_unit("s")
    close = 10.0 + 0.1 * np.arange(len(index))
    frame = pd.DataFrame({"Open": close - 0.05, "High": close + 0.2, "Low": close - 0.2, "Close": close,
                          "Adj Close": close, "Volume": 1e5, "Dividends": 0.0, "Stock Splits": 0.0}, index=index)
    for day, amount in (dividends or {}).items():
        frame.loc[pd.Timestamp(day).tz_localize(tz), "Dividends"] = amount
    frame.index.name = "Date"
    frame.attrs["currency"] = currency
    return frame


XETRA_STAMPS = [f"{h:02d}:00" for h in range(9, 18)]          # 09:00 … 17:00 Europe/Berlin
VIENNA_STAMPS = [f"{h:02d}:55" for h in range(8, 17)]          # 08:55 … 16:55 (Europe/Amsterdam on Yahoo)
LISBON_STAMPS = [f"{h:02d}:00" for h in range(9, 17)]          # 09:00 … 16:00 WET = 10:00 … 17:00 CET


# ---------------------------------------------------------------------------------------------------------------------
# Naming, windows
# ---------------------------------------------------------------------------------------------------------------------
def test_file_names_follow_the_task_layout(tmp_path: Path) -> None:
    assert f.data_file("RWE.DE", "1h", tmp_path) == tmp_path / "1h" / "RWE.DE_1h.parquet"
    assert f.data_file("^STOXX50E", "1d", tmp_path) == tmp_path / "1d" / "IDX_STOXX50E_1d.parquet"
    with pytest.raises(ValueError):
        f.data_file("RWE.DE", "15m", tmp_path)
    with pytest.raises(ValueError):
        f.file_stem("A/B")
    assert f.INTRADAY_TICKERS == ("RWE.DE", "IBE.MC", "ENGI.PA", "ENEL.MI", "EDP.LS", "FORTUM.HE", "ELE.MC",
                                  "VER.VI")


def test_request_window_stays_inside_the_yahoo_hourly_limit() -> None:
    windows = f.request_window(pd.Timestamp("2026-09-27"))
    start, end = windows["1h"]
    assert (end - start).days == f.HOURLY_HISTORY_DAYS + 1 <= f.YAHOO_HOURLY_LIMIT_DAYS
    assert end == pd.Timestamp("2026-09-28")
    assert windows["1d"][0] == start - pd.Timedelta(days=f.DAILY_LEAD_DAYS)


# ---------------------------------------------------------------------------------------------------------------------
# Harmonisation and time zones
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("day", "tz", "stamp", "expected"), [
    ("2025-01-15", "Europe/Lisbon", "08:00", "09:00"),     # winter: WET +1 h
    ("2025-07-15", "Europe/Lisbon", "08:00", "09:00"),     # summer: WEST → CEST
    ("2025-01-15", "Europe/Helsinki", "10:00", "09:00"),   # EET −1 h
    ("2025-07-15", "Europe/Helsinki", "10:00", "09:00"),
    ("2025-07-15", "Europe/Amsterdam", "12:55", "12:55"),
])
def test_stamps_are_converted_to_berlin_wall_clock(day: str, tz: str, stamp: str, expected: str) -> None:
    hourly = f.harmonise_hourly(yahoo_hourly([day], [stamp], tz), "X", now_utc=FAR_FUTURE)
    assert str(hourly.index.tz) == f.LOCAL_TZ
    assert hourly.index[0].strftime("%H:%M") == expected
    assert hourly["session_date"].iloc[0] == pd.Timestamp(day)


def test_bar_end_is_capped_at_the_session_close() -> None:
    xetra = f.harmonise_hourly(yahoo_hourly(["2025-03-03"], XETRA_STAMPS, "Europe/Berlin"), "RWE.DE",
                               now_utc=FAR_FUTURE)
    ends = xetra["bar_end"].dt.strftime("%H:%M").tolist()
    assert ends[4] == "14:00" and ends[-1] == "17:30"        # 13:00 bar → 14:00, 17:00 bar → 17:30
    vienna = f.harmonise_hourly(yahoo_hourly(["2025-03-03"], VIENNA_STAMPS, "Europe/Amsterdam"), "VER.VI",
                                now_utc=FAR_FUTURE)
    by_start = dict(zip(vienna.index.strftime("%H:%M"), vienna["bar_end"].dt.strftime("%H:%M"), strict=True))
    assert by_start["12:55"] == "13:55" and by_start["16:55"] == "17:30"
    assert vienna.index.strftime("%H:%M").tolist() == VIENNA_STAMPS    # never re-stamped onto the full hour


def test_incomplete_session_is_dropped() -> None:
    raw = yahoo_hourly(["2025-03-03", "2025-03-04"], XETRA_STAMPS, "Europe/Berlin")
    now = pd.Timestamp("2025-03-04 16:00", tz="Europe/Berlin").tz_convert("UTC")      # session 03-04 still open
    hourly = f.harmonise_hourly(raw, "RWE.DE", now_utc=now)
    assert set(hourly["session_date"]) == {pd.Timestamp("2025-03-03")}
    after = pd.Timestamp("2025-03-04 18:00", tz="Europe/Berlin").tz_convert("UTC")
    assert f.harmonise_hourly(raw, "RWE.DE", now_utc=after)["session_date"].nunique() == 2


def test_hourly_hard_checks() -> None:
    with pytest.raises(f.IntradayDataError, match="Kurswährung"):
        f.harmonise_hourly(yahoo_hourly(["2025-03-03"], XETRA_STAMPS, "Europe/Berlin", currency="USD"), "X",
                           now_utc=FAR_FUTURE)
    naive = yahoo_hourly(["2025-03-03"], XETRA_STAMPS, "Europe/Berlin")
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(f.IntradayDataError, match="Zeitzone"):
        f.harmonise_hourly(naive, "X", now_utc=FAR_FUTURE)
    with pytest.raises(f.IntradayDataError, match="Handelszeit"):
        f.harmonise_hourly(yahoo_hourly(["2025-03-03"], ["17:30"], "Europe/Berlin"), "X", now_utc=FAR_FUTURE)
    with pytest.raises(f.IntradayDataError, match="Minuten-Offsets"):
        f.harmonise_hourly(yahoo_hourly(["2025-03-03"], ["09:00", "10:55"], "Europe/Berlin"), "X",
                           now_utc=FAR_FUTURE)
    bad = yahoo_hourly(["2025-03-03"], ["09:00", "10:00"], "Europe/Berlin")
    bad.iloc[1, bad.columns.get_loc("Close")] = -1.0
    with pytest.raises(f.IntradayDataError, match="nicht-positive"):
        f.harmonise_hourly(bad, "X", now_utc=FAR_FUTURE)


def test_missing_bar_is_a_soft_finding() -> None:
    stamps = [s for s in XETRA_STAMPS if s != "11:00"]
    hourly = f.harmonise_hourly(yahoo_hourly(["2025-03-03", "2025-03-04"], XETRA_STAMPS, "Europe/Berlin"), "X",
                                now_utc=FAR_FUTURE)
    gap = f.harmonise_hourly(yahoo_hourly(["2025-03-05"], stamps, "Europe/Berlin"), "X", now_utc=FAR_FUTURE)
    report = f.validate_hourly(pd.concat([hourly, gap]), "X")
    assert report["bars_per_session"] == {"8": 1, "9": 2} and report["sessions_below_modal"] == 1


def test_daily_keeps_local_dates_and_actions_even_with_second_resolution_index() -> None:
    raw = yahoo_daily(["2025-05-05", "2025-05-06", "2025-05-07"], "Europe/Amsterdam",
                      dividends={"2025-05-06": 2.8})
    assert str(raw.index.dtype) == "datetime64[s, Europe/Amsterdam]"   # regression: positional, not aligned copy
    daily = f.harmonise_daily(raw, "VER.VI", now_utc=FAR_FUTURE)
    assert daily.index.tolist() == list(pd.to_datetime(["2025-05-05", "2025-05-06", "2025-05-07"]))
    assert daily["close"].notna().all() and daily.loc["2025-05-06", "dividend"] == 2.8
    orphan = raw.copy()
    orphan.loc[orphan.index[1], ["Open", "High", "Low", "Close"]] = np.nan
    with pytest.raises(f.IntradayDataError, match="Kapitalmaßnahme"):
        f.harmonise_daily(orphan, "VER.VI", now_utc=FAR_FUTURE)


def test_crosscheck_detects_a_missing_closing_auction() -> None:
    hourly = f.harmonise_hourly(yahoo_hourly(["2025-03-03", "2025-03-04"], XETRA_STAMPS, "Europe/Berlin"), "X",
                                now_utc=FAR_FUTURE)
    session = hourly["session_date"]
    daily = pd.DataFrame({"open": hourly["open"].groupby(session).first(),
                          "close": hourly["close"].groupby(session).last() * 1.0015})   # auction 15 bps away
    report = f.crosscheck_session_prices(hourly, daily)
    assert report["first_1h_open_vs_official_open"]["share_identical"] == 1.0
    assert report["last_1h_close_vs_official_close"]["share_identical"] == 0.0
    assert report["last_1h_close_vs_official_close"]["median_abs_bps"] == pytest.approx(1e4 * (1 - 1 / 1.0015))


# ---------------------------------------------------------------------------------------------------------------------
# Merge, persistence, retry
# ---------------------------------------------------------------------------------------------------------------------
def test_merge_keeps_the_stored_vintage_and_appends_new_sessions() -> None:
    old = f.harmonise_hourly(yahoo_hourly(["2025-03-03", "2025-03-04"], XETRA_STAMPS, "Europe/Berlin"), "X",
                             now_utc=FAR_FUTURE)
    new = f.harmonise_hourly(yahoo_hourly(["2025-03-04", "2025-03-05"], XETRA_STAMPS, "Europe/Berlin", base=11.0),
                             "X", now_utc=FAR_FUTURE)
    merged, report = f.merge_sessions(old, new, "1h")
    assert merged["session_date"].nunique() == 3 and merged.index.is_monotonic_increasing
    kept = merged[merged["session_date"] == pd.Timestamp("2025-03-04")]
    pd.testing.assert_frame_equal(kept, old[old["session_date"] == pd.Timestamp("2025-03-04")])
    assert report["appended_sessions"] == 1 and report["overlap_sessions"] == 1
    assert report["overlap_max_abs_close_bps"] > 0


def fake_fetcher(calls: list[tuple[str, str]]) -> f.HistoryFetcher:
    days = ["2025-03-03", "2025-03-04", "2025-03-05"]

    def fetch(ticker: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        calls.append((ticker, interval))
        if interval == "1h":
            return yahoo_hourly(days, XETRA_STAMPS, "Europe/Berlin")
        return yahoo_daily(days, "Europe/Berlin")
    return fetch


def test_fetch_store_load_verify_round_trip(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []
    results, failures = f.fetch_all(["RWE.DE", "^STOXX50E"], as_of=pd.Timestamp("2025-03-06"), directory=tmp_path,
                                    fetcher=fake_fetcher(calls), now_utc=FAR_FUTURE, pause_seconds=0)
    assert not failures and set(results) == {"RWE.DE", "^STOXX50E"}
    assert (tmp_path / "1h" / "IDX_STOXX50E_1h.parquet").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["tickers"]["RWE.DE"]["1h"]["file"] == "1h/RWE.DE_1h.parquet"
    loaded = f.load_bars("RWE.DE", "1h", directory=tmp_path)
    pd.testing.assert_frame_equal(loaded, results["RWE.DE"].hourly, check_freq=False)
    assert f.content_sha256(loaded) == manifest["tickers"]["RWE.DE"]["1h"]["content_sha256"]
    assert f.verify_directory(tmp_path) == {}
    path = tmp_path / "1d" / "RWE.DE_1d.parquet"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(f.IntradayDataError, match="SHA-256"):
        f.load_bars("RWE.DE", "1d", directory=tmp_path)
    assert "RWE.DE/1d" in f.verify_directory(tmp_path)
    assert f.verify_directory(tmp_path / "empty") == {"manifest": f"keine Einträge in {tmp_path / 'empty' / 'manifest.json'}"}


def test_second_fetch_merges_instead_of_overwriting(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []
    f.fetch_all(["RWE.DE"], as_of=pd.Timestamp("2025-03-06"), directory=tmp_path, fetcher=fake_fetcher(calls),
                now_utc=FAR_FUTURE, pause_seconds=0)
    results, _ = f.fetch_all(["RWE.DE"], as_of=pd.Timestamp("2025-03-06"), directory=tmp_path,
                             fetcher=fake_fetcher(calls), now_utc=FAR_FUTURE, pause_seconds=0)
    merge = results["RWE.DE"].entry["1h"]["merge"]
    assert merge == {"stored_sessions": 3, "appended_sessions": 0, "overlap_sessions": 3,
                     "overlap_max_abs_close_bps": 0.0}


def test_failed_ticker_is_collected_and_nothing_is_written(tmp_path: Path) -> None:
    def broken(ticker: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return yahoo_hourly(["2025-03-03"], XETRA_STAMPS, "Europe/Berlin", currency="GBp")

    results, failures = f.fetch_all(["RWE.DE"], as_of=pd.Timestamp("2025-03-06"), directory=tmp_path,
                                    fetcher=broken, now_utc=FAR_FUTURE, pause_seconds=0)
    assert not results and "Kurswährung" in failures["RWE.DE"]
    assert not (tmp_path / "manifest.json").exists() and not (tmp_path / "1h").exists()


def test_retry_uses_exponential_backoff() -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def flaky(ticker: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        attempts.append(1)
        if len(attempts) < 3:
            raise f.IntradayFetchError("rate limited")
        return pd.DataFrame({"x": [1]})

    out = f.fetch_with_retry(flaky, "X", "1h", pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02"), retries=3,
                             pause_seconds=2.0, sleep=sleeps.append)
    assert len(out) == 1 and sleeps == [2.0, 4.0]
    attempts.clear()
    sleeps.clear()
    with pytest.raises(f.IntradayFetchError):
        f.fetch_with_retry(flaky, "X", "1h", pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02"), retries=2,
                           pause_seconds=1.0, sleep=sleeps.append)
    assert sleeps == [1.0]
