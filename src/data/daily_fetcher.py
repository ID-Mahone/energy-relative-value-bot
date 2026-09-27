"""Daily OHLCV snapshots for the daily research universe - EUR + UK + US sleeve (Phase D1, #11/#12).

Pipeline
--------
1. Download per ticker via ``yfinance`` (``interval="1d"``, ``auto_adjust=False``,
   ``actions=True``, ``repair=False``): raw OHLC, volume, dividends, splits and
   Yahoo's own "Adj Close" (kept for a cross-check only). One request per
   ticker isolates failures and keeps every series on its exchange-local
   trading dates (no UTC shift of daily bars).
2. Split handling: Yahoo usually delivers split-adjusted prices already. Each
   split event is therefore *detected* from the price jump at the split date:
   a jump of ≈ -ln(r) means "unadjusted" (history is divided by r), a normal
   move means "already adjusted" (no-op). This prevents double adjustment.
3. Dividend (total-return) adjustment: for an ex-date t with cash dividend
   D_t, every price before t is multiplied by C_t / (C_t + D_t), so the
   adjusted return across the ex-date equals the total return
   (C_t + D_t) / C_{t-1} exactly (Yahoo's "Adj Close" uses the first-order
   variant 1 - D_t / C_{t-1}; it is kept as a cross-check). Factors are
   cumulated backwards, so the latest prices stay unadjusted. The same factor
   is applied to O/H/L/C, which keeps intraday ratios (Corwin-Schultz inputs)
   intact. Our own adjustment is reproducible, whereas Yahoo's series is
   rewritten with every new dividend.
4. Snapshot: ``raw_ohlcv.parquet`` (as delivered) and ``adjusted_ohlcv.parquet``
   (split-consistent, dividend-adjusted, with factors and live mask) plus
   ``manifest.json`` with SHA-256 checksums of both files, content hashes, the
   request, library versions and a per-ticker plausibility report (missing
   days, outliers, OHLC violations, stale prices, zero volume, splits,
   dividends, deviation from Yahoo's Adj Close).
5. Quote unit (#11): Yahoo's reported currency of every download is stored in
   the plausibility report and compared with the declared quote unit of the
   universe (``GBp`` = pence for LSE shares); a mismatch is an ``error``, because
   the stage-0 liquidity conversion and the dividend factor C_t/(C_t + D_t)
   assume one unit. Dividend yields below 0.1 % per event are flagged (typical
   symptom of dividends in GBP against prices in GBp).
6. Calendars (#12): the missing-day check of every ticker runs against the
   calendar of its currency sleeve (days on which ≥ 50 % of the sleeve's tickers
   printed; tickers without a declared quote unit form one sleeve), so US
   holidays with European markets open - or European holidays with the NYSE
   open - never count as missing days of the other sleeve. The manifest keeps
   the universe calendar (``calendar``, used for the holdout length) and adds
   the sleeve calendars (``calendar.per_sleeve``).

Usage (research container)::

    python3 -m src.data.daily_fetcher                       # 2014-01-01 → today, 25 EUR tickers (#13; run 7: 39)
    python3 -m src.data.daily_fetcher --out data/daily/2026-09-26
    python3 -m src.data.daily_fetcher --verify data/daily/2026-09-26
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import DATA_DIR
from src.data.daily_universe import (
    DAILY_RESEARCH_UNIVERSE, DOWNLOAD_START, QUOTE_UNITS, REGISTERED_MEMBERS, universe_by_ticker, universe_tickers,
)

try:  # yfinance >= 0.2.4x exposes a common exception base class
    from yfinance.exceptions import YFException as _YFException
except ImportError:  # pragma: no cover - older yfinance
    class _YFException(Exception):  # type: ignore[no-redef]
        """Placeholder when yfinance has no exception hierarchy."""

logger = logging.getLogger(__name__)

DAILY_DATA_DIR: Final[Path] = DATA_DIR / "daily"
RAW_FILE: Final[str] = "raw_ohlcv.parquet"
ADJUSTED_FILE: Final[str] = "adjusted_ohlcv.parquet"
MANIFEST_FILE: Final[str] = "manifest.json"
SCHEMA_VERSION: Final[int] = 1

PRICE_FIELDS: Final[tuple[str, ...]] = ("open", "high", "low", "close")
RAW_COLUMNS: Final[tuple[str, ...]] = ("open", "high", "low", "close", "adj_close", "volume", "dividends", "splits")
_YAHOO_COLUMNS: Final[dict[str, str]] = {
    "Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close",
    "Volume": "volume", "Dividends": "dividends", "Stock Splits": "splits",
}

# Plausibility thresholds (fixed before looking at the data)
OUTLIER_ABS_LOG_RETURN: Final[float] = 0.25
OUTLIER_ROBUST_Z: Final[float] = 12.0
MIN_ROBUST_OBSERVATIONS: Final[int] = 60
STALE_RUN_MIN_DAYS: Final[int] = 5
SUSPICIOUS_DIVIDEND_YIELD: Final[float] = 0.15
SUSPICIOUS_DIVIDEND_YIELD_MIN: Final[float] = 0.001   # #11: GBP dividends on GBp prices show up as ≈ 0.03 %
CALENDAR_QUORUM: Final[float] = 0.5
UNKNOWN_SLEEVE: Final[str] = "unbekannt"   # tickers without a declared quote unit share one calendar (#12)
MISSING_SHARE_WARN: Final[float] = 0.05
ADJ_CROSSCHECK_WARN: Final[float] = 0.005
OHLC_TOLERANCE: Final[float] = 1e-6
SPLIT_MIN_ABS_LOG_RATIO: Final[float] = 0.10
MAX_LISTED_EVENTS: Final[int] = 20

HistoryFetcher = Callable[[str, str, "str | None"], pd.DataFrame]

# Declared Yahoo quote unit per known ticker (every pre-registered name: research universe of #12 + extension
# candidates; since #13 independent of the active default universe, so UK/US names keep their check).
EXPECTED_QUOTE_CURRENCY: Final[dict[str, str]] = {
    t: m.quote_currency for t, m in universe_by_ticker(REGISTERED_MEMBERS).items()
}


class DailyDataError(RuntimeError):
    """Raised when daily data cannot be downloaded or processed."""


class SnapshotIntegrityError(DailyDataError):
    """Raised when a snapshot's files do not match the checksums in its manifest."""


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _yahoo_history(ticker: str, start: str, end: str | None) -> pd.DataFrame:
    """Raw daily history of one ticker (exchange-local dates, unadjusted except Yahoo's split handling).

    Yahoo's reported quote currency is attached as ``frame.attrs["currency"]`` (``None`` if unavailable).
    """
    handle = yf.Ticker(ticker)
    try:
        frame = handle.history(
            start=start, end=end, interval="1d", auto_adjust=False, actions=True, repair=False, raise_errors=True,
        )
    except (_YFException, OSError, ValueError, KeyError) as exc:
        raise DailyDataError(f"{ticker}: yfinance-Download fehlgeschlagen: {exc}") from exc
    if frame is None or frame.empty:
        raise DailyDataError(f"{ticker}: keine Daten geliefert.")
    try:
        metadata = handle.history_metadata or {}
    except (_YFException, OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("⚠️  %s: Metadaten (Währung) nicht lesbar: %s", ticker, exc)
        metadata = {}
    frame.attrs["currency"] = metadata.get("currency")
    return frame


def normalize_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Map a yfinance history frame onto ``RAW_COLUMNS`` with a tz-naive local-date index.

    Raises:
        DailyDataError: if price columns are missing.
    """
    renamed = frame.rename(columns=_YAHOO_COLUMNS)
    missing = [c for c in PRICE_FIELDS if c not in renamed.columns]
    if missing:
        raise DailyDataError(f"Preisspalten fehlen: {missing}")
    out = pd.DataFrame(index=renamed.index)
    for column in RAW_COLUMNS:
        if column in renamed.columns:
            out[column] = pd.to_numeric(renamed[column], errors="coerce").astype(float)
        else:
            out[column] = 0.0 if column in ("dividends", "splits") else np.nan
    out[["dividends", "splits"]] = out[["dividends", "splits"]].fillna(0.0)
    index = pd.DatetimeIndex(out.index)
    if index.tz is not None:
        index = index.tz_localize(None)  # keep the exchange-local wall time → local trading date
    out.index = index.normalize()
    out.index.name = "date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    has_price = out[list(PRICE_FIELDS)].notna().any(axis=1)
    has_action = (out["dividends"] != 0) | (out["splits"] != 0)
    out = out[has_price | has_action].copy()
    out.attrs["currency"] = frame.attrs.get("currency")
    return out


def download_histories(
    tickers: Sequence[str], start: str, end: str | None = None, *,
    fetcher: HistoryFetcher = _yahoo_history, retries: int = 3, pause_seconds: float = 2.0,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Download and normalise every ticker; failures are collected, never silently dropped.

    Returns:
        ``({ticker: normalised frame}, {ticker: error message})``.
    """
    histories: dict[str, pd.DataFrame] = {}
    failures: dict[str, str] = {}
    for ticker in tickers:
        last_error = ""
        for attempt in range(1, retries + 1):
            try:
                histories[ticker] = normalize_history(fetcher(ticker, start, end))
                logger.info("📥 %s: %d Tageszeilen", ticker, len(histories[ticker]))
                break
            except DailyDataError as exc:
                last_error = str(exc)
                logger.warning("⚠️  %s (Versuch %d/%d): %s", ticker, attempt, retries, exc)
                if attempt < retries and pause_seconds > 0:
                    time.sleep(pause_seconds * 2 ** (attempt - 1))
        else:
            failures[ticker] = last_error
            logger.error("❌ %s: Download endgültig fehlgeschlagen - %s", ticker, last_error)
    return histories, failures


# ---------------------------------------------------------------------------
# Corporate actions
# ---------------------------------------------------------------------------
def _previous_valid_close(close: pd.Series) -> pd.Series:
    """Last strictly positive close before each row (NaN if none)."""
    return close.where(close > 0).ffill().shift(1)


def apply_split_adjustment(history: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Detect per split whether Yahoo already adjusted the history; adjust only if it did not.

    Returns:
        ``(split-consistent frame, split events with the decision taken)``.
    """
    frame = history.copy()
    events: list[dict[str, Any]] = []
    for date, ratio in history.loc[history["splits"] > 0, "splits"].items():
        if ratio == 1.0:
            continue
        log_ratio = math.log(ratio)
        prev_close = _previous_valid_close(frame["close"]).loc[date]
        close_t = frame.at[date, "close"]
        jump = math.log(close_t / prev_close) if (prev_close > 0 and close_t > 0) else float("nan")
        if abs(log_ratio) < SPLIT_MIN_ABS_LOG_RATIO:
            action = "assumed_adjusted_small_ratio"
        elif math.isnan(jump):
            action = "ambiguous_no_prices"
        elif abs(jump) < abs(log_ratio) / 2:
            action = "already_adjusted"
        elif abs(jump + log_ratio) < abs(log_ratio) / 2:
            action = "applied"
            before = frame.index < date
            frame.loc[before, list(PRICE_FIELDS)] = frame.loc[before, list(PRICE_FIELDS)] / ratio
            frame.loc[before, "dividends"] = frame.loc[before, "dividends"] / ratio
            frame.loc[before, "volume"] = frame.loc[before, "volume"] * ratio
        else:
            action = "ambiguous"
        events.append({"date": str(pd.Timestamp(date).date()), "ratio": float(ratio),
                       "log_jump": None if math.isnan(jump) else round(jump, 6), "action": action})
    return frame, events


def dividend_adjustment_factors(close: pd.Series, dividends: pd.Series) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Exact total-return factors: price at date d is multiplied by Π_{t > d} C_t / (C_t + D_t).

    With this factor the adjusted return across an ex-date t equals the total
    return (C_t + D_t) / C_{t-1} exactly. Yahoo's "Adj Close" uses the
    first-order variant 1 - D_t / C_{t-1}, which matches only if the price drops
    by exactly D_t; if the ex-date close is missing, that variant is used as a
    documented fallback. Only returns *at* ex-dates change; within any window
    the factors of later dividends are a constant (absorbed by α in log space).

    Returns:
        ``(factor series aligned to close.index, dividend events)``.
    """
    prev_close = _previous_valid_close(close)
    step = pd.Series(1.0, index=close.index)
    events: list[dict[str, Any]] = []
    for date, amount in dividends[dividends != 0].items():
        c_prev = float(prev_close.loc[date])
        c_ex = float(close.loc[date]) if pd.notna(close.loc[date]) else float("nan")
        record: dict[str, Any] = {"date": str(pd.Timestamp(date).date()), "amount": float(amount),
                                  "prev_close": None if not math.isfinite(c_prev) else round(c_prev, 6)}
        if not math.isfinite(c_prev) or c_prev <= 0:
            record["status"] = "invalid_no_prev_close"
        elif amount < 0 or amount >= c_prev:
            record["status"] = "invalid_amount"
        else:
            ratio = amount / c_prev
            if math.isfinite(c_ex) and c_ex > 0:
                step.loc[date] = c_ex / (c_ex + amount)
                record["status"] = "applied"
            else:
                step.loc[date] = 1.0 - ratio
                record["status"] = "applied_fallback_prev_close"
            record["yield"] = round(ratio, 6)
            if ratio > SUSPICIOUS_DIVIDEND_YIELD:
                record["status"] = "suspicious_yield"
            elif ratio < SUSPICIOUS_DIVIDEND_YIELD_MIN:
                record["status"] = "suspicious_small_yield"
        events.append(record)
    factor = step.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
    return factor, events


@dataclass(frozen=True, slots=True)
class AdjustedHistory:
    """Adjusted frame of one ticker plus the corporate-action audit trail."""

    frame: pd.DataFrame
    split_events: list[dict[str, Any]]
    dividend_events: list[dict[str, Any]]


def adjust_history(history: pd.DataFrame) -> AdjustedHistory:
    """Split-consistent, dividend-adjusted OHLC (+ volume, factors and live mask) of one ticker."""
    split_consistent, split_events = apply_split_adjustment(history)
    split_factor = (split_consistent["close"] / history["close"]).where(history["close"] > 0).fillna(1.0)
    factor, dividend_events = dividend_adjustment_factors(split_consistent["close"], split_consistent["dividends"])
    adjusted = pd.DataFrame(index=history.index)
    for column in PRICE_FIELDS:
        adjusted[column] = split_consistent[column] * factor
    adjusted["volume"] = split_consistent["volume"]
    adjusted["split_factor"] = split_factor
    adjusted["dividend_factor"] = factor
    adjusted["live"] = (history["close"] > 0) & (history["volume"] > 0)
    return AdjustedHistory(adjusted, split_events, dividend_events)


# ---------------------------------------------------------------------------
# Plausibility
# ---------------------------------------------------------------------------
def universe_calendar(live_by_ticker: Mapping[str, pd.Series], quorum: float = CALENDAR_QUORUM) -> pd.DatetimeIndex:
    """Dates on which at least ``quorum`` of the tickers printed a live bar."""
    if not live_by_ticker:
        return pd.DatetimeIndex([])
    live = pd.DataFrame(live_by_ticker).fillna(False).astype(bool)
    return live.index[live.mean(axis=1) >= quorum]


def sleeve_calendars(live_by_ticker: Mapping[str, pd.Series], sleeve_of: Mapping[str, str],
                     quorum: float = CALENDAR_QUORUM) -> dict[str, pd.DatetimeIndex]:
    """:func:`universe_calendar` per sleeve (#12): dates on which ≥ ``quorum`` of the sleeve's tickers printed.

    Tickers missing from ``sleeve_of`` form the sleeve ``UNKNOWN_SLEEVE``. A sleeve's calendar is computed
    from its own tickers only, so it never depends on another sleeve's trading days.

    Returns:
        ``{sleeve: calendar}`` for every sleeve that has at least one ticker in ``live_by_ticker``.
    """
    groups: dict[str, dict[str, pd.Series]] = {}
    for ticker, live in live_by_ticker.items():
        groups.setdefault(sleeve_of.get(ticker, UNKNOWN_SLEEVE), {})[ticker] = live
    return {sleeve: universe_calendar(masks, quorum) for sleeve, masks in groups.items()}


def ticker_sleeves(tickers: Sequence[str], expected_quote_currency: Mapping[str, str]) -> dict[str, str]:
    """Currency sleeve per ticker from its declared quote unit (``UNKNOWN_SLEEVE`` if none is declared)."""
    sleeves: dict[str, str] = {}
    for ticker in tickers:
        unit = expected_quote_currency.get(ticker)
        sleeves[ticker] = QUOTE_UNITS[unit][0] if unit in QUOTE_UNITS else UNKNOWN_SLEEVE
    return sleeves


def _stale_runs(close: pd.Series, min_days: int = STALE_RUN_MIN_DAYS) -> tuple[int, int]:
    """(number of runs of ≥ min_days identical consecutive closes, longest run length)."""
    values = close.dropna().to_numpy()
    if len(values) == 0:
        return 0, 0
    runs, longest, current = 0, 1, 1
    for prev, cur in zip(values[:-1], values[1:]):
        if cur == prev:
            current += 1
        else:
            runs += int(current >= min_days)
            current = 1
        longest = max(longest, current)
    runs += int(current >= min_days)
    return runs, longest


def plausibility_report(raw: pd.DataFrame, adjusted: AdjustedHistory, calendar: pd.DatetimeIndex,
                        expected_quote_currency: str | None = None) -> dict[str, Any]:
    """Per-ticker data-quality report; ``status`` is ok / warn / error with the reasons in ``issues``.

    A reported quote currency (``raw.attrs["currency"]``) that differs from ``expected_quote_currency``
    is an error; a missing report is only recorded.
    """
    frame = adjusted.frame
    live = frame["live"].astype(bool)
    issues: list[str] = []
    report: dict[str, Any] = {"n_rows": int(len(raw)), "n_live": int(live.sum())}
    reported_currency = raw.attrs.get("currency")
    report["quote_currency"] = {"reported": reported_currency, "expected": expected_quote_currency}
    currency_mismatch = bool(expected_quote_currency and reported_currency
                             and reported_currency != expected_quote_currency)
    if not live.any():
        report.update(status="error", issues=["keine gültigen Handelstage"])
        return report
    first, last = frame.index[live][0], frame.index[live][-1]
    report["first_date"], report["last_date"] = str(first.date()), str(last.date())

    in_range = calendar[(calendar >= first) & (calendar <= last)]
    missing = in_range.difference(frame.index[live])
    missing_share = len(missing) / len(in_range) if len(in_range) else 0.0
    report["missing_vs_calendar"] = {"count": int(len(missing)), "share": round(missing_share, 4),
                                     "first_dates": [str(d.date()) for d in missing[:10]]}
    if missing_share > MISSING_SHARE_WARN:
        issues.append(f"{missing_share:.1%} fehlende Tage ggü. Universums-Kalender")

    live_close = frame.loc[live, "close"]
    log_ret = np.log(live_close).diff().dropna()
    big = log_ret[log_ret.abs() > OUTLIER_ABS_LOG_RETURN]
    mad = float((log_ret - log_ret.median()).abs().median())
    if mad > 0 and len(log_ret) >= MIN_ROBUST_OBSERVATIONS:
        robust_z = (log_ret - log_ret.median()).abs() / (1.4826 * mad)
    else:  # MAD is meaningless on a handful of returns
        robust_z = pd.Series(0.0, index=log_ret.index)
    robust = log_ret[robust_z > OUTLIER_ROBUST_Z]
    outliers = big.index.union(robust.index)
    report["outliers"] = {
        "count": int(len(outliers)), "abs_log_return_gt": OUTLIER_ABS_LOG_RETURN, "robust_z_gt": OUTLIER_ROBUST_Z,
        "events": [{"date": str(d.date()), "log_return": round(float(log_ret.loc[d]), 4)}
                   for d in outliers[:MAX_LISTED_EVENTS]],
    }
    if len(outliers):
        issues.append(f"{len(outliers)} Ausreißer-Renditen")

    rows = raw.loc[live]
    hi, lo = rows["high"], rows["low"]
    violations = (
        (hi < lo)
        | (rows["close"] > hi * (1 + OHLC_TOLERANCE)) | (rows["close"] < lo * (1 - OHLC_TOLERANCE))
        | (rows["open"] > hi * (1 + OHLC_TOLERANCE)) | (rows["open"] < lo * (1 - OHLC_TOLERANCE))
    )
    report["ohlc_violations"] = int(violations.sum())
    if violations.any():
        issues.append(f"{int(violations.sum())} OHLC-Inkonsistenzen")

    non_positive = int((raw[list(PRICE_FIELDS)] <= 0).any(axis=1).sum())
    report["non_positive_prices"] = non_positive
    zero_volume = int(((raw["close"] > 0) & ~(raw["volume"] > 0)).sum())
    report["zero_volume_days"] = zero_volume
    stale_runs, longest = _stale_runs(raw.loc[live, "close"])
    report["stale_runs"] = {"count": stale_runs, "longest": longest, "min_days": STALE_RUN_MIN_DAYS}
    if stale_runs:
        issues.append(f"{stale_runs} Stale-Serien ≥ {STALE_RUN_MIN_DAYS} Tage")

    report["splits"] = adjusted.split_events
    if any(e["action"].startswith("ambiguous") for e in adjusted.split_events):
        issues.append("Split-Erkennung mehrdeutig")
    bad_dividends = [e for e in adjusted.dividend_events if not e["status"].startswith("applied")]
    report["dividends"] = {"count": len(adjusted.dividend_events), "flagged": bad_dividends[:MAX_LISTED_EVENTS]}
    if bad_dividends:
        issues.append(f"{len(bad_dividends)} auffällige Dividenden")

    both = raw["adj_close"].notna() & (raw["adj_close"] > 0) & frame["close"].notna()
    if both.any():
        deviation = float((frame.loc[both, "close"] / raw.loc[both, "adj_close"] - 1.0).abs().max())
        report["adj_close_crosscheck_max_rel_dev"] = round(deviation, 6)
        if deviation > ADJ_CROSSCHECK_WARN:
            issues.append(f"Abweichung zu Yahoo-Adj-Close {deviation:.2%}")
    else:
        report["adj_close_crosscheck_max_rel_dev"] = None

    if currency_mismatch:
        issues.insert(0, f"Quote-Währung {reported_currency} ≠ erwartet {expected_quote_currency}")
    if non_positive:
        issues.insert(0, f"{non_positive} Zeilen mit Preisen ≤ 0")
    if non_positive or currency_mismatch:
        report["status"] = "error"
    else:
        report["status"] = "warn" if issues else "ok"
    report["issues"] = issues
    return report


# ---------------------------------------------------------------------------
# Snapshot assembly, persistence and verification
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(frame: pd.DataFrame) -> pd.DataFrame:
    """Dtype-normalised copy so that the hash survives Parquet round trips and pandas versions."""
    out = pd.DataFrame(index=pd.RangeIndex(len(frame)))
    for column in frame.columns:
        values = frame[column]
        if pd.api.types.is_datetime64_any_dtype(values):
            out[column] = pd.to_datetime(values).astype("datetime64[ns]").to_numpy()
        elif pd.api.types.is_bool_dtype(values):
            out[column] = values.astype(bool).to_numpy()
        elif pd.api.types.is_numeric_dtype(values):
            out[column] = values.astype("float64").to_numpy()
        else:
            out[column] = values.astype(str).to_numpy(dtype=object)
    return out


def content_sha256(frame: pd.DataFrame) -> str:
    """Order-sensitive content hash of a long frame (independent of Parquet encoding and dtype resolution)."""
    hashed = pd.util.hash_pandas_object(_canonical(frame), index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _long(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    parts = [frame.assign(ticker=ticker).rename_axis("date").reset_index() for ticker, frame in frames.items()]
    if not parts:
        return pd.DataFrame()
    long = pd.concat(parts, ignore_index=True)
    columns = ["date", "ticker", *[c for c in long.columns if c not in ("date", "ticker")]]
    return long[columns].sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)


@dataclass(frozen=True, slots=True)
class SnapshotData:
    """In-memory snapshot before persistence."""

    raw: pd.DataFrame
    adjusted: pd.DataFrame
    plausibility: dict[str, dict[str, Any]]
    failures: dict[str, str]
    calendar: pd.DatetimeIndex
    sleeve_calendars: dict[str, pd.DatetimeIndex] = field(default_factory=dict)
    ticker_sleeve: dict[str, str] = field(default_factory=dict)


def build_snapshot(histories: Mapping[str, pd.DataFrame], failures: Mapping[str, str] | None = None, *,
                   expected_quote_currency: Mapping[str, str] | None = None) -> SnapshotData:
    """Adjust every history, build the universe and sleeve calendars and the plausibility report.

    ``expected_quote_currency`` defaults to the declared units of the research universe and the
    extension candidates (unknown tickers are not checked). The missing-day check of each ticker runs
    against the calendar of its currency sleeve (#12); tickers without a declared unit share one calendar.
    """
    expected = EXPECTED_QUOTE_CURRENCY if expected_quote_currency is None else expected_quote_currency
    adjusted = {ticker: adjust_history(frame) for ticker, frame in histories.items()}
    live = {t: a.frame["live"] for t, a in adjusted.items()}
    calendar = universe_calendar(live)
    sleeve_of = ticker_sleeves(list(histories), expected)
    calendars = sleeve_calendars(live, sleeve_of)
    plausibility = {
        t: {**plausibility_report(histories[t], adjusted[t], calendars[sleeve_of[t]], expected.get(t)),
            "calendar_sleeve": sleeve_of[t]}
        for t in histories
    }
    return SnapshotData(
        raw=_long(histories), adjusted=_long({t: a.frame for t, a in adjusted.items()}),
        plausibility=plausibility, failures=dict(failures or {}), calendar=calendar,
        sleeve_calendars=calendars, ticker_sleeve=sleeve_of,
    )


def _calendar_summary(calendar: pd.DatetimeIndex) -> dict[str, Any]:
    return {"n_days": int(len(calendar)), "first": str(calendar[0].date()) if len(calendar) else None,
            "last": str(calendar[-1].date()) if len(calendar) else None}


def save_snapshot(snapshot: SnapshotData, directory: Path, request: Mapping[str, Any], *,
                  overwrite: bool = False) -> dict[str, Any]:
    """Write both Parquet files and the manifest (checksums, versions, plausibility).

    Raises:
        DailyDataError: if the directory already holds a snapshot and ``overwrite`` is False,
            or if there is nothing to write.
    """
    if snapshot.adjusted.empty:
        raise DailyDataError("Kein Ticker erfolgreich geladen - Snapshot wird nicht geschrieben.")
    manifest_path = directory / MANIFEST_FILE
    if manifest_path.exists() and not overwrite:
        raise DailyDataError(f"{directory} enthält bereits einen Snapshot (--overwrite zum Ersetzen).")
    directory.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for name, frame in ((RAW_FILE, snapshot.raw), (ADJUSTED_FILE, snapshot.adjusted)):
        path = directory / name
        frame.to_parquet(path, index=False)
        files[name] = {"sha256": _sha256_file(path), "bytes": path.stat().st_size, "rows": int(len(frame))}
    adjusted_hash = content_sha256(snapshot.adjusted)
    statuses = [r["status"] for r in snapshot.plausibility.values()]
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "snapshot_id": directory.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"provider": "Yahoo Finance via yfinance", "yfinance_version": getattr(yf, "__version__", "unknown"),
                   "pandas_version": pd.__version__, "auto_adjust": False, "repair": False, "interval": "1d"},
        "request": dict(request),
        "adjustment": {
            "splits": "detected per event from the price jump; applied only if Yahoo history is unadjusted",
            "dividends": "exact total return: prices before ex-date t × C_t / (C_t + D_t), cumulated backwards "
                         "(fallback 1 - D_t / C_{t-1} if C_t missing)",
            "fields": list(PRICE_FIELDS),
        },
        "tickers_ok": sorted(snapshot.plausibility),
        "tickers_failed": snapshot.failures,
        "calendar": {**_calendar_summary(snapshot.calendar), "quorum": CALENDAR_QUORUM,
                     "per_sleeve": {sleeve: {**_calendar_summary(cal),
                                             "n_tickers": sum(s == sleeve for s in snapshot.ticker_sleeve.values())}
                                    for sleeve, cal in snapshot.sleeve_calendars.items()}},
        "files": files,
        "content_sha256": {"raw": content_sha256(snapshot.raw), "adjusted": adjusted_hash},
        "fingerprint": adjusted_hash[:16],
        "plausibility": {
            "summary": {s: statuses.count(s) for s in ("ok", "warn", "error")},
            "thresholds": {"abs_log_return": OUTLIER_ABS_LOG_RETURN, "robust_z": OUTLIER_ROBUST_Z,
                           "stale_run_days": STALE_RUN_MIN_DAYS, "suspicious_dividend_yield": SUSPICIOUS_DIVIDEND_YIELD,
                           "suspicious_dividend_yield_min": SUSPICIOUS_DIVIDEND_YIELD_MIN,
                           "missing_share_warn": MISSING_SHARE_WARN, "adj_close_crosscheck_warn": ADJ_CROSSCHECK_WARN},
            "tickers": snapshot.plausibility,
        },
    }
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, manifest_path)
    return manifest


@dataclass(frozen=True, slots=True)
class DailySnapshot:
    """A verified snapshot loaded from disk."""

    directory: Path
    raw: pd.DataFrame
    adjusted: pd.DataFrame
    manifest: dict[str, Any]

    @property
    def fingerprint(self) -> str:
        return str(self.manifest["fingerprint"])

    @property
    def tickers(self) -> list[str]:
        return list(self.manifest["tickers_ok"])

    @property
    def plausibility(self) -> dict[str, dict[str, Any]]:
        return dict(self.manifest["plausibility"]["tickers"])

    def wide(self, field: str, *, adjusted: bool = True) -> pd.DataFrame:
        """Date × ticker matrix of one field (adjusted frame by default)."""
        source = self.adjusted if adjusted else self.raw
        return source.pivot(index="date", columns="ticker", values=field).sort_index()

    def live(self) -> pd.DataFrame:
        """Date × ticker boolean mask of real prints (close > 0 and volume > 0)."""
        return self.wide("live").fillna(False).astype(bool)

    def traded_value(self) -> pd.DataFrame:
        """Date × ticker traded value in listing currency (raw close × raw volume)."""
        return self.wide("close", adjusted=False) * self.wide("volume", adjusted=False)


def load_snapshot(directory: Path, *, verify: bool = True) -> DailySnapshot:
    """Load a snapshot; with ``verify`` the file checksums and the content hash are checked.

    Raises:
        SnapshotIntegrityError: missing manifest/file or checksum mismatch.
    """
    manifest_path = directory / MANIFEST_FILE
    if not manifest_path.is_file():
        raise SnapshotIntegrityError(f"Kein Manifest in {directory}.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SnapshotIntegrityError(f"Manifest unlesbar: {exc}") from exc
    for name, meta in manifest.get("files", {}).items():
        path = directory / name
        if not path.is_file():
            raise SnapshotIntegrityError(f"Datei fehlt: {path}")
        if verify and _sha256_file(path) != meta["sha256"]:
            raise SnapshotIntegrityError(f"SHA-256 stimmt nicht: {path}")
    raw = pd.read_parquet(directory / RAW_FILE)
    adjusted = pd.read_parquet(directory / ADJUSTED_FILE)
    if verify and content_sha256(adjusted) != manifest["content_sha256"]["adjusted"]:
        raise SnapshotIntegrityError(f"Inhalts-Hash der bereinigten Daten stimmt nicht: {directory}")
    return DailySnapshot(directory=directory, raw=raw, adjusted=adjusted, manifest=manifest)


def latest_snapshot_dir(base: Path = DAILY_DATA_DIR) -> Path:
    """Most recent snapshot directory (by name) under ``base``.

    Raises:
        SnapshotIntegrityError: if no snapshot exists.
    """
    candidates = sorted(p for p in base.glob("*") if (p / MANIFEST_FILE).is_file()) if base.is_dir() else []
    if not candidates:
        raise SnapshotIntegrityError(f"Kein Snapshot unter {base} - zuerst python3 -m src.data.daily_fetcher ausführen.")
    return candidates[-1]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def summary_table(manifest: Mapping[str, Any]) -> pd.DataFrame:
    """Compact per-ticker overview of the plausibility report."""
    rows = []
    for ticker, rep in manifest["plausibility"]["tickers"].items():
        missing = rep.get("missing_vs_calendar", {})
        rows.append({
            "ticker": ticker, "ccy": (rep.get("quote_currency") or {}).get("reported"),
            "first": rep.get("first_date"), "last": rep.get("last_date"), "live": rep.get("n_live"),
            "missing_%": round(100 * missing.get("share", 0.0), 2), "outliers": rep.get("outliers", {}).get("count"),
            "ohlc_viol": rep.get("ohlc_violations"), "zero_vol": rep.get("zero_volume_days"),
            "splits": ",".join(e["action"] for e in rep.get("splits", [])) or "-",
            "divs": rep.get("dividends", {}).get("count"), "adj_dev_%": (
                None if rep.get("adj_close_crosscheck_max_rel_dev") is None
                else round(100 * rep["adj_close_crosscheck_max_rel_dev"], 3)),
            "status": rep["status"],
        })
    return pd.DataFrame(rows)


def run_download(tickers: Sequence[str], start: str, end: str | None, out_dir: Path, *,
                 overwrite: bool = False, retries: int = 3, fetcher: HistoryFetcher = _yahoo_history,
                 pause_seconds: float = 2.0) -> int:
    """Download → adjust → persist → report. Returns a process exit code."""
    histories, failures = download_histories(tickers, start, end, fetcher=fetcher, retries=retries,
                                             pause_seconds=pause_seconds)
    if not histories:
        logger.error("❌ Kein einziger Ticker geladen.")
        return 2
    snapshot = build_snapshot(histories, failures)
    try:
        manifest = save_snapshot(snapshot, out_dir, {"tickers": list(tickers), "start": start, "end": end},
                                 overwrite=overwrite)
    except (DailyDataError, OSError, ValueError) as exc:
        logger.error("❌ Snapshot nicht gespeichert: %s", exc)
        return 2
    print("\n" + "=" * 110)
    print(f"📦 DAILY SNAPSHOT {out_dir} | Fingerprint {manifest['fingerprint']} | "
          f"Kalender {manifest['calendar']['first']} → {manifest['calendar']['last']} ({manifest['calendar']['n_days']} Tage)")
    print("=" * 110)
    print(summary_table(manifest).to_string(index=False))
    summary = manifest["plausibility"]["summary"]
    print(f"\nStatus: {summary} | fehlgeschlagen: {failures or 'keine'}")
    print("=" * 110 + "\n")
    return 1 if failures or summary.get("error") else 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Daily OHLCV snapshot for the daily research universe (EUR + UK + US).")
    parser.add_argument("--start", default=DOWNLOAD_START)
    parser.add_argument("--end", default=None, help="exklusives Enddatum (Default: heute)")
    parser.add_argument("--tickers", nargs="+", default=universe_tickers(DAILY_RESEARCH_UNIVERSE))
    parser.add_argument("--out", type=Path, default=None, help="Snapshot-Verzeichnis (Default: data/daily/<heute>)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--verify", type=Path, default=None, help="nur bestehenden Snapshot prüfen")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    if args.verify is not None:
        try:
            snapshot = load_snapshot(args.verify)
        except SnapshotIntegrityError as exc:
            logger.error("❌ %s", exc)
            return 3
        print(f"✅ {args.verify}: Checksummen OK | Fingerprint {snapshot.fingerprint} | {len(snapshot.tickers)} Ticker")
        print(summary_table(snapshot.manifest).to_string(index=False))
        return 0
    out_dir = args.out or DAILY_DATA_DIR / datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return run_download(args.tickers, args.start, args.end, out_dir, overwrite=args.overwrite, retries=args.retries)


if __name__ == "__main__":
    sys.exit(main())
