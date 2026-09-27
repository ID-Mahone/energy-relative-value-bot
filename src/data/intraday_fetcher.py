"""Intraday 1H bars of the core EUR utilities - data layer of Frontier 1 (post-auction impulse 13:00-17:30 CET).

Pipeline
--------
1. Download per ticker via ``yfinance`` (one request per ticker and interval, failures collected, never dropped):
   * hourly bars ``interval="1h"``, ``auto_adjust=False``, ``prepost=False`` over the longest window Yahoo serves
     (730 calendar days; requested: ``HOURLY_HISTORY_DAYS`` = 729 days back from the as-of date, so the edge day is
     never refused),
   * official daily bars ``interval="1d"``, ``actions=True`` over the same window plus ``DAILY_LEAD_DAYS`` of lead
     (warm-up of calendar-based rolling windows downstream). Daily bars carry the auction prices (official open =
     opening auction, official close = closing auction) and the corporate actions (dividends, splits).
2. Time zones: Yahoo stamps hourly bars with their *start* in exchange-local time (Europe/Lisbon, Europe/Helsinki,
   Europe/Amsterdam, ...). Every stamp is converted to ``Europe/Berlin`` (CET/CEST); the eight venues then share one
   clock (continuous trading 09:00-17:30 CET/CEST; Lisbon 08:00-16:30 WET and Helsinki 10:00-18:30 EET are the same
   instants). A bar is identified by ``bar_start``; its close is known at ``bar_end`` = min(bar_start + 1 h, 17:30 of
   the session). Daily bars keep the exchange-local session date (``session_date``, tz-naive), which equals the
   Berlin date for all eight venues.
3. Bars are stored **as delivered** - never re-stamped onto the full hour. Downstream code must pick prices by
   causal rules on ``bar_start``/``bar_end`` (e.g. "open of the first bar starting at or after 13:00").
4. Storage: ``data/intraday/1h/<TICKER>_1h.parquet`` and ``data/intraday/1d/<TICKER>_1d.parquet`` (gitignored)
   plus ``data/intraday/manifest.json`` (versioned): SHA-256 and content hash per file, request, coverage, soft
   plausibility report, 1h-vs-official cross-check, library versions. Yahoo's hourly history rolls off after 730
   days, so the stored files - not the API - are the reproducible artefact: an existing file is **merged**
   (stored sessions keep their first vintage, only new sessions are appended; overlap differences are reported)
   unless ``--refresh`` is given. The benchmark index is stored as ``IDX_<NAME>`` (``^STOXX50E`` →
   ``IDX_STOXX50E_1h.parquet``).

Structural findings of the vintage 2026-09-27 (497-508 sessions per name; timestamps and session prices only - no
signal or event contact):

* VER.VI stamps its bars at hh:55 (08:55 … 16:55 CET/CEST). Its 12:55 bar opens before a 13:00 publication, so the
  first causal post-auction price is the 13:55 open.
* EDP.LS has no 1h bar for the first trading hour (first stamp 10:00 CET/CEST); its first 1h open equals the
  official open in 2 % of sessions only (median 43 bps apart).
* The last 1h bar of Xetra, BME, Euronext Paris, Borsa Italiana and Wiener Börse does not contain the closing
  auction (last 1h close = official close in 5-10 % of sessions, median gap 11-15 bps, VER.VI 27 bps). Lisbon and
  Helsinki include it. → Session open/close prices for research come from the official daily bars; hourly bars carry
  the intraday path.
* The first 1h bar reports volume 0 on most venues (Yahoo quirk; its prices are valid).

Usage::

    python3 -m src.data.intraday_fetcher                    # 8 core tickers + ^STOXX50E, merge into existing files
    python3 -m src.data.intraday_fetcher --tickers RWE.DE --refresh
    python3 -m src.data.intraday_fetcher --verify           # offline: checksums + schema of every stored file
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.config import DATA_DIR

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Registry and constants
# ---------------------------------------------------------------------------------------------------------------------
INTRADAY_TICKERS: Final[tuple[str, ...]] = (
    "RWE.DE", "IBE.MC", "ENGI.PA", "ENEL.MI", "EDP.LS", "FORTUM.HE", "ELE.MC", "VER.VI")
BENCHMARK_TICKER: Final[str] = "^STOXX50E"              # EURO STOXX 50 (price index, EUR)
DEFAULT_TICKERS: Final[tuple[str, ...]] = (*INTRADAY_TICKERS, BENCHMARK_TICKER)
EXPECTED_CURRENCY: Final[str] = "EUR"

LOCAL_TZ: Final[str] = "Europe/Berlin"
SESSION_OPEN_LOCAL: Final[str] = "09:00"
SESSION_CLOSE_LOCAL: Final[str] = "17:30"
EARLIEST_BAR_LOCAL: Final[str] = "08:00"                # pre-open stamps such as VER.VI 08:55 are allowed
SESSION_SETTLE_MINUTES: Final[int] = 30                  # a session counts as complete 30 min after its close

HOURLY_INTERVAL: Final[str] = "1h"
DAILY_INTERVAL: Final[str] = "1d"
INTERVALS: Final[tuple[str, ...]] = (HOURLY_INTERVAL, DAILY_INTERVAL)
YAHOO_HOURLY_LIMIT_DAYS: Final[int] = 730
HOURLY_HISTORY_DAYS: Final[int] = 729
DAILY_LEAD_DAYS: Final[int] = 45

INTRADAY_DIR: Final[Path] = DATA_DIR / "intraday"
MANIFEST_NAME: Final[str] = "manifest.json"
MANIFEST_SCHEMA_VERSION: Final[int] = 1

PRICE_FIELDS: Final[tuple[str, ...]] = ("open", "high", "low", "close")
HOURLY_COLUMNS: Final[tuple[str, ...]] = (*PRICE_FIELDS, "volume", "session_date", "bar_end")
DAILY_COLUMNS: Final[tuple[str, ...]] = (*PRICE_FIELDS, "volume", "dividend", "split")
_YAHOO_COLUMNS: Final[dict[str, str]] = {
    "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume",
    "Dividends": "dividend", "Stock Splits": "split",
}
OHLC_TOLERANCE: Final[float] = 1e-6                      # relative tolerance of the soft OHLC consistency check
EXACT_MATCH_BPS: Final[float] = 0.5                      # |1h − official| below this counts as identical


class IntradayDataError(ValueError):
    """Structural, causal or checksum violation of intraday data (never silently repaired)."""


class IntradayFetchError(RuntimeError):
    """Download failed (after retries) or delivered no usable data."""


# yfinance-compatible fetcher: (ticker, interval, start, end) → raw history frame (``attrs["currency"]`` optional)
HistoryFetcher = Callable[[str, str, pd.Timestamp, pd.Timestamp], pd.DataFrame]


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------
def file_stem(ticker: str) -> str:
    """File-system safe stem: ``RWE.DE`` → ``RWE.DE``, ``^STOXX50E`` → ``IDX_STOXX50E``."""
    stem = f"IDX_{ticker[1:]}" if ticker.startswith("^") else ticker
    if not stem or any(ch in stem for ch in "/\\ ^:*?\"<>|"):
        raise ValueError(f"Ungültiger Ticker für einen Dateinamen: {ticker!r}")
    return stem


def data_file(ticker: str, interval: str, directory: Path = INTRADAY_DIR) -> Path:
    """``<directory>/<interval>/<stem>_<interval>.parquet``."""
    if interval not in INTERVALS:
        raise ValueError(f"Unbekanntes Intervall {interval!r}; erlaubt: {INTERVALS}")
    return directory / interval / f"{file_stem(ticker)}_{interval}.parquet"


def _clock(value: str) -> pd.Timedelta:
    hours, minutes = (int(part) for part in value.split(":"))
    return pd.Timedelta(hours=hours, minutes=minutes)


def local_time(days: pd.DatetimeIndex | pd.Series, clock: str) -> pd.DatetimeIndex:
    """Europe/Berlin timestamps at wall-clock ``clock`` (``"HH:MM"``) of tz-naive calendar days (DST-aware)."""
    naive = pd.DatetimeIndex(days).as_unit("ns").normalize() + _clock(clock)
    return naive.tz_localize(LOCAL_TZ)


def session_close_local(days: pd.DatetimeIndex | pd.Series) -> pd.DatetimeIndex:
    """Official session close 17:30 CET/CEST of each tz-naive session date."""
    return local_time(days, SESSION_CLOSE_LOCAL)


def bar_end_times(bar_start: pd.DatetimeIndex, session: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """``min(bar_start + 1 h, 17:30 of the session)`` in Europe/Berlin (the instant a bar's close is known)."""
    nominal = (pd.DatetimeIndex(bar_start) + pd.Timedelta(hours=1)).as_unit("ns").asi8
    capped = np.minimum(nominal, session_close_local(session).as_unit("ns").asi8)
    return pd.DatetimeIndex(pd.to_datetime(capped, unit="ns", utc=True)).tz_convert(LOCAL_TZ).as_unit("ns")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_sha256(frame: pd.DataFrame) -> str:
    """Order-sensitive content hash (index included) that survives Parquet round trips and dtype resolution."""
    flat = frame.reset_index()
    canonical = pd.DataFrame(index=pd.RangeIndex(len(flat)))
    for column in flat.columns:
        values = flat[column]
        if isinstance(values.dtype, pd.DatetimeTZDtype):
            canonical[column] = values.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]").to_numpy()
        elif pd.api.types.is_datetime64_any_dtype(values):
            canonical[column] = values.astype("datetime64[ns]").to_numpy()
        elif pd.api.types.is_numeric_dtype(values):
            canonical[column] = values.astype("float64").to_numpy()
        else:
            canonical[column] = values.astype(str).to_numpy(dtype=object)
    hashed = pd.util.hash_pandas_object(canonical, index=False).to_numpy()
    return _sha256_bytes(hashed.tobytes())


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _frame_to_parquet_bytes(frame: pd.DataFrame) -> bytes:
    import io

    buffer = io.BytesIO()
    frame.to_parquet(buffer, engine="pyarrow")
    return buffer.getvalue()


# ---------------------------------------------------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------------------------------------------------
def _yahoo_history(ticker: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Raw yfinance history (exchange-local stamps); Yahoo's quote currency in ``attrs["currency"]``.

    Raises:
        IntradayFetchError: on any yfinance/transport error or an empty answer.
    """
    import yfinance as yf  # local import: offline code paths (load/verify/tests) need no yfinance
    from yfinance.exceptions import YFException

    handle = yf.Ticker(ticker)
    try:
        frame = handle.history(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), interval=interval,
                               auto_adjust=False, actions=interval == DAILY_INTERVAL, prepost=False, repair=False)
    except (YFException, OSError, ValueError, KeyError) as exc:
        raise IntradayFetchError(f"{ticker} {interval}: yfinance-Download fehlgeschlagen: {exc}") from exc
    if frame is None or frame.empty:
        raise IntradayFetchError(f"{ticker} {interval}: keine Daten geliefert.")
    try:
        metadata = handle.history_metadata or {}
    except (YFException, OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("⚠️  %s: Metadaten (Währung) nicht lesbar: %s", ticker, exc)
        metadata = {}
    frame.attrs["currency"] = metadata.get("currency")
    return frame


def fetch_with_retry(fetcher: HistoryFetcher, ticker: str, interval: str, start: pd.Timestamp, end: pd.Timestamp,
                     *, retries: int = 3, pause_seconds: float = 2.0,
                     sleep: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    """Call ``fetcher`` with exponential backoff (2 s, 4 s, …) on :class:`IntradayFetchError`.

    Raises:
        IntradayFetchError: after the last failed attempt.
    """
    last: IntradayFetchError | None = None
    for attempt in range(1, retries + 1):
        try:
            return fetcher(ticker, interval, start, end)
        except IntradayFetchError as exc:
            last = exc
            logger.warning("⚠️  %s %s (Versuch %d/%d): %s", ticker, interval, attempt, retries, exc)
            if attempt < retries and pause_seconds > 0:
                sleep(pause_seconds * 2 ** (attempt - 1))
    assert last is not None
    raise last


def request_window(as_of: pd.Timestamp) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Calendar request windows ``{interval: (start, end_exclusive)}`` for an as-of date (Berlin calendar date)."""
    day = pd.Timestamp(as_of).normalize()
    if day.tzinfo is not None:
        day = day.tz_localize(None)
    start_hourly = day - pd.Timedelta(days=HOURLY_HISTORY_DAYS)
    end = day + pd.Timedelta(days=1)
    return {HOURLY_INTERVAL: (start_hourly, end),
            DAILY_INTERVAL: (start_hourly - pd.Timedelta(days=DAILY_LEAD_DAYS), end)}


# ---------------------------------------------------------------------------------------------------------------------
# Harmonisation
# ---------------------------------------------------------------------------------------------------------------------
def _check_currency(frame: pd.DataFrame, ticker: str) -> str | None:
    currency = frame.attrs.get("currency")
    if currency is not None and currency != EXPECTED_CURRENCY:
        raise IntradayDataError(f"{ticker}: Kurswährung {currency!r} ≠ {EXPECTED_CURRENCY}.")
    return currency


def harmonise_hourly(raw: pd.DataFrame, ticker: str, *, now_utc: pd.Timestamp | None = None) -> pd.DataFrame:
    """Yahoo 1h history → schema ``HOURLY_COLUMNS`` on a Europe/Berlin ``bar_start`` index.

    Only complete sessions (``now`` ≥ session close + 30 min) are kept; rows without any price are dropped.

    Raises:
        IntradayDataError: tz-naive stamps, missing price columns, wrong currency or a failed hard check.
    """
    currency = _check_currency(raw, ticker)
    index = pd.DatetimeIndex(raw.index)
    if index.tz is None:
        raise IntradayDataError(f"{ticker}: 1h-Zeitstempel ohne Zeitzone - Börsenzeit nicht rekonstruierbar.")
    renamed = raw.rename(columns=_YAHOO_COLUMNS)
    if missing := [c for c in PRICE_FIELDS if c not in renamed.columns]:
        raise IntradayDataError(f"{ticker}: Preisspalten fehlen: {missing}")
    out = pd.DataFrame({c: pd.to_numeric(renamed[c], errors="coerce").astype(float).to_numpy() for c in PRICE_FIELDS},
                       index=index.tz_convert(LOCAL_TZ).as_unit("ns"))
    out["volume"] = (pd.to_numeric(renamed["volume"], errors="coerce").astype(float).to_numpy()
                     if "volume" in renamed.columns else np.nan)
    out = out[out[list(PRICE_FIELDS)].notna().any(axis=1)]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.index.name = "bar_start"
    session = pd.DatetimeIndex(out.index.tz_localize(None)).normalize()
    out["session_date"] = session
    close_local = session_close_local(session)
    out["bar_end"] = bar_end_times(pd.DatetimeIndex(out.index), session)
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    complete = (close_local + pd.Timedelta(minutes=SESSION_SETTLE_MINUTES)) <= now.tz_convert(LOCAL_TZ)
    out = out[np.asarray(complete)]
    out.attrs["currency"] = currency
    validate_hourly(out, ticker)
    return out[list(HOURLY_COLUMNS)]


def harmonise_daily(raw: pd.DataFrame, ticker: str, *, now_utc: pd.Timestamp | None = None) -> pd.DataFrame:
    """Yahoo 1d history → schema ``DAILY_COLUMNS`` on a tz-naive ``session_date`` index (exchange-local date).

    Rows without prices are dropped; a corporate action on such a row is an error (it would be lost).

    Raises:
        IntradayDataError: missing columns, wrong currency, an orphaned corporate action or a failed hard check.
    """
    currency = _check_currency(raw, ticker)
    renamed = raw.rename(columns=_YAHOO_COLUMNS)
    if missing := [c for c in PRICE_FIELDS if c not in renamed.columns]:
        raise IntradayDataError(f"{ticker}: Preisspalten fehlen: {missing}")
    index = pd.DatetimeIndex(raw.index)
    if index.tz is not None:
        index = index.tz_localize(None)  # exchange-local wall time → local trading date
    out = pd.DataFrame({c: pd.to_numeric(renamed[c], errors="coerce").astype(float).to_numpy() for c in PRICE_FIELDS},
                       index=index.as_unit("ns").normalize())
    for column in ("volume", "dividend", "split"):
        values = renamed[column] if column in renamed.columns else pd.Series(0.0, index=renamed.index)
        out[column] = pd.to_numeric(values, errors="coerce").astype(float).to_numpy()
    out[["dividend", "split"]] = out[["dividend", "split"]].fillna(0.0)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.index.name = "session_date"
    has_price = out[list(PRICE_FIELDS)].notna().all(axis=1)
    orphan = ~has_price & ((out["dividend"] != 0) | (out["split"] != 0))
    if orphan.any():
        raise IntradayDataError(f"{ticker}: Kapitalmaßnahme ohne Kurszeile am {out.index[orphan][0].date()}.")
    out = out[has_price]
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    complete = (session_close_local(out.index) + pd.Timedelta(minutes=SESSION_SETTLE_MINUTES)) <= now.tz_convert(
        LOCAL_TZ)
    out = out[np.asarray(complete)]
    out.attrs["currency"] = currency
    validate_daily(out, ticker)
    return out[list(DAILY_COLUMNS)]


# ---------------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------------
def _hhmm(index: pd.DatetimeIndex) -> pd.Index:
    return pd.Index(index.strftime("%H:%M"))


def validate_hourly(frame: pd.DataFrame, ticker: str) -> dict[str, Any]:
    """Hard checks of a harmonised 1h frame; returns the soft plausibility report.

    Hard (``IntradayDataError``): Europe/Berlin index, unique and increasing; columns present; finite positive
    prices; bars start in [08:00, 17:30) local; ``session_date`` = local date of ``bar_start``; ``bar_end`` =
    min(start + 1 h, 17:30); one minute offset per session; bar spacing inside a session a whole number of hours.
    Soft (report): bars per session, offsets, first/last stamp, sessions with missing bars, OHLC inconsistencies,
    zero-volume bars.
    """
    if frame.empty:
        raise IntradayDataError(f"{ticker}: keine 1h-Bars.")
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or str(index.tz) != LOCAL_TZ:
        raise IntradayDataError(f"{ticker}: 1h-Index muss tz-aware {LOCAL_TZ} sein.")
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise IntradayDataError(f"{ticker}: 1h-Index nicht eindeutig/aufsteigend.")
    if missing := [c for c in HOURLY_COLUMNS if c not in frame.columns]:
        raise IntradayDataError(f"{ticker}: 1h-Spalten fehlen: {missing}")
    prices = frame[list(PRICE_FIELDS)].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise IntradayDataError(f"{ticker}: nicht-endliche oder nicht-positive 1h-Preise.")
    naive = pd.DatetimeIndex(index.tz_localize(None))
    minutes_of_day = naive.hour * 60 + naive.minute
    earliest, latest = (_clock(EARLIEST_BAR_LOCAL), _clock(SESSION_CLOSE_LOCAL))
    lo, hi = earliest.total_seconds() / 60, latest.total_seconds() / 60
    if ((minutes_of_day < lo) | (minutes_of_day >= hi)).any():
        bad = index[(minutes_of_day < lo) | (minutes_of_day >= hi)][0]
        raise IntradayDataError(f"{ticker}: 1h-Bar außerhalb der Handelszeit ({bad}).")
    session = pd.DatetimeIndex(frame["session_date"]).as_unit("ns")
    if not (session == naive.normalize()).all():
        raise IntradayDataError(f"{ticker}: session_date ≠ lokales Datum von bar_start.")
    expected_end = bar_end_times(index, session).asi8
    bar_end = pd.DatetimeIndex(frame["bar_end"])
    if bar_end.tz is None or not (bar_end.as_unit("ns").asi8 == expected_end).all():
        raise IntradayDataError(f"{ticker}: bar_end ≠ min(bar_start + 1 h, 17:30).")
    offsets = pd.Series(naive.minute, index=session)
    per_session = offsets.groupby(level=0).nunique()
    if (per_session > 1).any():
        raise IntradayDataError(f"{ticker}: gemischte Minuten-Offsets in Sitzung {per_session.index[per_session > 1][0].date()}.")
    step = pd.Series(index.asi8, index=session).groupby(level=0).diff().dropna()
    hour_ns = pd.Timedelta(hours=1).value
    if len(step) and ((step % hour_ns) != 0).any():
        raise IntradayDataError(f"{ticker}: Bar-Abstand innerhalb einer Sitzung kein Vielfaches einer Stunde.")

    bars_per_session = offsets.groupby(level=0).size()
    modal = int(bars_per_session.mode().iloc[0])
    high, low, open_, close = (frame[c].to_numpy(dtype=float) for c in ("high", "low", "open", "close"))
    tol = OHLC_TOLERANCE
    ohlc_bad = (high < np.maximum(open_, close) * (1 - tol)) | (low > np.minimum(open_, close) * (1 + tol))
    first_stamp = pd.Series(_hhmm(index), index=session).groupby(level=0).first()
    last_stamp = pd.Series(_hhmm(index), index=session).groupby(level=0).last()
    return {
        "n_bars": int(len(frame)), "n_sessions": int(len(bars_per_session)),
        "first_session": str(session.min().date()), "last_session": str(session.max().date()),
        "bars_per_session": {str(k): int(v) for k, v in bars_per_session.value_counts().sort_index().items()},
        "modal_bars_per_session": modal,
        "sessions_below_modal": int((bars_per_session < modal).sum()),
        "minute_offsets": {str(k): int(v) for k, v in offsets.groupby(level=0).first().value_counts().items()},
        "first_bar_local": {str(k): int(v) for k, v in first_stamp.value_counts().items()},
        "last_bar_local": {str(k): int(v) for k, v in last_stamp.value_counts().items()},
        "ohlc_inconsistent_bars": int(ohlc_bad.sum()),
        "zero_volume_bars": int((frame["volume"].fillna(0) <= 0).sum()),
        "currency": frame.attrs.get("currency"),
    }


def validate_daily(frame: pd.DataFrame, ticker: str) -> dict[str, Any]:
    """Hard checks of a harmonised 1d frame (naive unique increasing dates, finite positive prices, actions ≥ 0);
    returns the soft report (sessions, dividends, splits, OHLC inconsistencies)."""
    if frame.empty:
        raise IntradayDataError(f"{ticker}: keine Tagesbars.")
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is not None:
        raise IntradayDataError(f"{ticker}: Tagesindex muss tz-naive Kalenderdaten tragen.")
    if index.has_duplicates or not index.is_monotonic_increasing or not (index == index.normalize()).all():
        raise IntradayDataError(f"{ticker}: Tagesindex nicht eindeutig/aufsteigend/normalisiert.")
    if missing := [c for c in DAILY_COLUMNS if c not in frame.columns]:
        raise IntradayDataError(f"{ticker}: Tagesspalten fehlen: {missing}")
    prices = frame[list(PRICE_FIELDS)].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise IntradayDataError(f"{ticker}: nicht-endliche oder nicht-positive Tagespreise.")
    if (frame["dividend"] < 0).any() or (frame["split"] < 0).any():
        raise IntradayDataError(f"{ticker}: negative Dividende/Split-Faktor.")
    high, low, open_, close = (frame[c].to_numpy(dtype=float) for c in ("high", "low", "open", "close"))
    tol = OHLC_TOLERANCE
    ohlc_bad = (high < np.maximum(open_, close) * (1 - tol)) | (low > np.minimum(open_, close) * (1 + tol))
    dividends = frame.loc[frame["dividend"] > 0, "dividend"]
    splits = frame.loc[frame["split"] > 0, "split"]
    return {
        "n_sessions": int(len(frame)), "first_session": str(index.min().date()), "last_session": str(index.max().date()),
        "dividends": {str(k.date()): float(v) for k, v in dividends.items()},
        "splits": {str(k.date()): float(v) for k, v in splits.items()},
        "ohlc_inconsistent_days": int(ohlc_bad.sum()),
        "currency": frame.attrs.get("currency"),
    }


def crosscheck_session_prices(hourly: pd.DataFrame, daily: pd.DataFrame) -> dict[str, Any]:
    """First 1h open / last 1h close of each session vs. the official daily open / close (soft report).

    Decides which source can stand in for the auction prices: identical within ``EXACT_MATCH_BPS`` = the 1h bars
    contain the auction; otherwise the official daily bar must be used.
    """
    session = pd.DatetimeIndex(hourly["session_date"])
    first_open = hourly["open"].groupby(session).first()
    last_close = hourly["close"].groupby(session).last()
    common = first_open.index.intersection(daily.index)
    window = daily.index[(daily.index >= session.min()) & (daily.index <= session.max())]

    def stats(ours: pd.Series, official: pd.Series) -> dict[str, Any]:
        diff = (ours.reindex(common) / official.reindex(common) - 1.0) * 1e4
        diff = diff.dropna()
        if diff.empty:
            return {"n": 0}
        return {"n": int(len(diff)), "share_identical": float((diff.abs() < EXACT_MATCH_BPS).mean()),
                "median_abs_bps": float(diff.abs().median()), "p90_abs_bps": float(diff.abs().quantile(0.9)),
                "max_abs_bps": float(diff.abs().max())}

    return {
        "sessions_hourly": int(len(first_open)), "sessions_daily_in_window": int(len(window)),
        "sessions_only_hourly": [str(d.date()) for d in first_open.index.difference(daily.index)],
        "sessions_only_daily": [str(d.date()) for d in window.difference(first_open.index)],
        "first_1h_open_vs_official_open": stats(first_open, daily["open"]),
        "last_1h_close_vs_official_close": stats(last_close, daily["close"]),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Merge, persistence, manifest
# ---------------------------------------------------------------------------------------------------------------------
def _session_key(frame: pd.DataFrame, interval: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(frame["session_date"] if interval == HOURLY_INTERVAL else frame.index)


def merge_sessions(existing: pd.DataFrame, new: pd.DataFrame, interval: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep every stored session (first vintage), append sessions that are new; report overlap differences.

    Returns:
        ``(merged frame, {"stored_sessions", "appended_sessions", "overlap_sessions", "overlap_max_abs_close_bps"})``.
    """
    old_sessions = _session_key(existing, interval)
    new_sessions = _session_key(new, interval)
    appended = new[~new_sessions.isin(old_sessions)]
    overlap_days = new_sessions.unique().intersection(old_sessions.unique())
    max_bps = float("nan")
    if len(overlap_days):
        old_close = existing["close"].groupby(old_sessions).last().reindex(overlap_days)
        new_close = new["close"].groupby(new_sessions).last().reindex(overlap_days)
        diff = ((new_close / old_close - 1.0).abs() * 1e4).dropna()
        max_bps = float(diff.max()) if len(diff) else float("nan")
    merged = pd.concat([existing, appended]).sort_index()
    merged.attrs = dict(existing.attrs)
    report = {"stored_sessions": int(old_sessions.nunique()), "appended_sessions": int(_session_key(
        appended, interval).nunique()), "overlap_sessions": int(len(overlap_days)),
        "overlap_max_abs_close_bps": None if math.isnan(max_bps) else max_bps}
    return merged, report


def save_frame(frame: pd.DataFrame, path: Path) -> str:
    """Atomic Parquet write; returns the file's SHA-256."""
    data = _frame_to_parquet_bytes(frame)
    _atomic_write_bytes(path, data)
    return _sha256_bytes(data)


def read_manifest(directory: Path = INTRADAY_DIR) -> dict[str, Any]:
    """Manifest of an intraday directory (empty skeleton if none exists).

    Raises:
        IntradayDataError: if the manifest exists but is unreadable (never silently replaced).
    """
    path = directory / MANIFEST_NAME
    if not path.exists():
        return {"schema_version": MANIFEST_SCHEMA_VERSION, "timezone": LOCAL_TZ, "tickers": {}}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IntradayDataError(f"Manifest {path} unlesbar: {exc}") from None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("tickers"), dict):
        raise IntradayDataError(f"Manifest {path} ohne 'tickers'.")
    return manifest


def _write_manifest(directory: Path, manifest: Mapping[str, Any]) -> None:
    _atomic_write_bytes(directory / MANIFEST_NAME,
                        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _read_parquet(path: Path, interval: str) -> pd.DataFrame:
    try:
        frame = pd.read_parquet(path, engine="pyarrow")
    except (OSError, ValueError) as exc:
        raise IntradayDataError(f"{path.name} unlesbar: {exc}") from None
    if interval == HOURLY_INTERVAL:
        frame.index = pd.DatetimeIndex(frame.index).tz_convert(LOCAL_TZ).as_unit("ns")
        frame["bar_end"] = pd.DatetimeIndex(frame["bar_end"]).tz_convert(LOCAL_TZ).as_unit("ns")
        frame["session_date"] = pd.DatetimeIndex(frame["session_date"]).as_unit("ns")
        frame.index.name = "bar_start"
    else:
        frame.index = pd.DatetimeIndex(frame.index).as_unit("ns")
        frame.index.name = "session_date"
    return frame


def load_bars(ticker: str, interval: str = HOURLY_INTERVAL, *, directory: Path = INTRADAY_DIR,
              verify_checksum: bool = True) -> pd.DataFrame:
    """Stored bars of one ticker (checksum against the manifest, hard validation).

    Raises:
        FileNotFoundError: no stored file.
        IntradayDataError: checksum mismatch, missing manifest entry (with ``verify_checksum``) or failed validation.
    """
    path = data_file(ticker, interval, directory)
    if not path.exists():
        raise FileNotFoundError(f"{path} fehlt - erst `python3 -m src.data.intraday_fetcher --tickers {ticker}`.")
    if verify_checksum:
        entry = read_manifest(directory)["tickers"].get(ticker, {}).get(interval)
        if entry is None or entry.get("file") != str(path.relative_to(directory)):
            raise IntradayDataError(f"{path.name}: kein Manifest-Eintrag - Prüfsumme nicht verifizierbar.")
        if _sha256_file(path) != entry.get("sha256"):
            raise IntradayDataError(f"{path.name}: SHA-256 weicht vom Manifest ab.")
    frame = _read_parquet(path, interval)
    if interval == HOURLY_INTERVAL:
        validate_hourly(frame, ticker)
    else:
        validate_daily(frame, ticker)
    return frame


@dataclass(frozen=True, slots=True)
class TickerResult:
    """Harmonised frames of one ticker plus the manifest entries written for it."""

    ticker: str
    hourly: pd.DataFrame
    daily: pd.DataFrame
    entry: dict[str, Any]


def _library_versions() -> dict[str, str]:
    import pyarrow

    versions = {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
                "pyarrow": pyarrow.__version__}
    try:
        import yfinance

        versions["yfinance"] = yfinance.__version__
    except ImportError:
        versions["yfinance"] = "n/a"
    return versions


def fetch_ticker(ticker: str, *, as_of: pd.Timestamp, directory: Path = INTRADAY_DIR, refresh: bool = False,
                 fetcher: HistoryFetcher = _yahoo_history, now_utc: pd.Timestamp | None = None,
                 retries: int = 3, pause_seconds: float = 2.0) -> TickerResult:
    """Download, harmonise, merge and store 1h + 1d bars of one ticker; returns the manifest entry.

    Raises:
        IntradayFetchError: download failed after retries.
        IntradayDataError: a hard check failed (nothing is written for this ticker then).
    """
    windows = request_window(as_of)
    harmonised: dict[str, pd.DataFrame] = {}
    requests: dict[str, dict[str, str]] = {}
    for interval, harmonise in ((HOURLY_INTERVAL, harmonise_hourly), (DAILY_INTERVAL, harmonise_daily)):
        start, end = windows[interval]
        raw = fetch_with_retry(fetcher, ticker, interval, start, end, retries=retries, pause_seconds=pause_seconds)
        harmonised[interval] = harmonise(raw, ticker, now_utc=now_utc)
        requests[interval] = {"start": str(start.date()), "end_exclusive": str(end.date())}
    entry: dict[str, Any] = {}
    frames: dict[str, pd.DataFrame] = {}
    for interval, frame in harmonised.items():
        path = data_file(ticker, interval, directory)
        merge_report: dict[str, Any] | None = None
        if path.exists() and not refresh:
            stored = _read_parquet(path, interval)
            frame, merge_report = merge_sessions(stored, frame, interval)
        report = validate_hourly(frame, ticker) if interval == HOURLY_INTERVAL else validate_daily(frame, ticker)
        frames[interval] = frame
        entry[interval] = {"file": str(path.relative_to(directory)), "rows": int(len(frame)),
                           "request": requests[interval], "merge": merge_report, "report": report,
                           "content_sha256": content_sha256(frame)}
    entry["crosscheck"] = crosscheck_session_prices(frames[HOURLY_INTERVAL], frames[DAILY_INTERVAL])
    for interval, frame in frames.items():
        entry[interval]["sha256"] = save_frame(frame, data_file(ticker, interval, directory))
    logger.info("📥 %s: %d 1h-Bars (%d Sitzungen), %d Tagesbars", ticker, len(frames[HOURLY_INTERVAL]),
                entry[HOURLY_INTERVAL]["report"]["n_sessions"], len(frames[DAILY_INTERVAL]))
    return TickerResult(ticker, frames[HOURLY_INTERVAL], frames[DAILY_INTERVAL], entry)


def fetch_all(tickers: Sequence[str] = DEFAULT_TICKERS, *, as_of: pd.Timestamp | None = None,
              directory: Path = INTRADAY_DIR, refresh: bool = False, fetcher: HistoryFetcher = _yahoo_history,
              now_utc: pd.Timestamp | None = None, retries: int = 3, pause_seconds: float = 2.0,
              ) -> tuple[dict[str, TickerResult], dict[str, str]]:
    """Fetch every ticker (failures collected) and update the manifest for the successful ones.

    Returns:
        ``({ticker: result}, {ticker: error})``.
    """
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    day = (now.tz_convert(LOCAL_TZ).tz_localize(None).normalize() if as_of is None
           else pd.Timestamp(as_of).normalize())
    manifest = read_manifest(directory)
    results: dict[str, TickerResult] = {}
    failures: dict[str, str] = {}
    for ticker in tickers:
        try:
            result = fetch_ticker(ticker, as_of=day, directory=directory, refresh=refresh, fetcher=fetcher,
                                  now_utc=now, retries=retries, pause_seconds=pause_seconds)
        except (IntradayFetchError, IntradayDataError) as exc:
            failures[ticker] = str(exc)
            logger.error("❌ %s: %s", ticker, exc)
            continue
        results[ticker] = result
        manifest["tickers"][ticker] = {**result.entry, "fetched_at_utc": now.isoformat(timespec="seconds")}
    if results:
        manifest.update({
            "schema_version": MANIFEST_SCHEMA_VERSION, "timezone": LOCAL_TZ,
            "session_close_local": SESSION_CLOSE_LOCAL, "updated_at_utc": now.isoformat(timespec="seconds"),
            "as_of": str(day.date()),
            "request": {"source": "yfinance", "hourly_history_days": HOURLY_HISTORY_DAYS,
                        "yahoo_hourly_limit_days": YAHOO_HOURLY_LIMIT_DAYS, "daily_lead_days": DAILY_LEAD_DAYS,
                        "auto_adjust": False, "prepost": False, "repair": False, "actions_daily": True},
            "library_versions": _library_versions(),
        })
        _write_manifest(directory, manifest)
    return results, failures


def verify_directory(directory: Path = INTRADAY_DIR) -> dict[str, str]:
    """Offline check of every manifest entry (checksum + hard validation). Returns ``{ticker/interval: problem}``."""
    problems: dict[str, str] = {}
    entries = read_manifest(directory)["tickers"]
    if not entries:
        return {"manifest": f"keine Einträge in {directory / MANIFEST_NAME}"}
    for ticker, entry in entries.items():
        for interval in INTERVALS:
            if interval not in entry:
                problems[f"{ticker}/{interval}"] = "kein Manifest-Eintrag"
                continue
            try:
                frame = load_bars(ticker, interval, directory=directory)
            except (FileNotFoundError, IntradayDataError) as exc:
                problems[f"{ticker}/{interval}"] = str(exc)
                continue
            if content_sha256(frame) != entry[interval].get("content_sha256"):
                problems[f"{ticker}/{interval}"] = "Inhalts-Hash weicht ab"
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (exit 0 = ok, 2 = partial failure, 3 = verification failure)."""
    parser = argparse.ArgumentParser(description="1h-/Tagesbars der EUR-Kernversorger (yfinance, Europe/Berlin).")
    parser.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    parser.add_argument("--dir", type=Path, default=INTRADAY_DIR)
    parser.add_argument("--refresh", action="store_true", help="gespeicherte Sitzungen verwerfen statt mergen")
    parser.add_argument("--verify", action="store_true", help="nur offline prüfen (Prüfsummen + Schema)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    if args.verify:
        problems = verify_directory(args.dir)
        for key, problem in problems.items():
            logger.error("❌ %s: %s", key, problem)
        if not problems:
            logger.info("✅ alle Intraday-Dateien verifiziert.")
        return 3 if problems else 0
    results, failures = fetch_all(args.tickers, directory=args.dir, refresh=args.refresh)
    for ticker, result in results.items():
        cross = result.entry["crosscheck"]
        logger.info("   %s: 1h-Open = offizielles Open %.0f %%, letzter 1h-Close = offizieller Close %.0f %%", ticker,
                    100 * cross["first_1h_open_vs_official_open"].get("share_identical", float("nan")),
                    100 * cross["last_1h_close_vs_official_close"].get("share_identical", float("nan")))
    return 2 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
