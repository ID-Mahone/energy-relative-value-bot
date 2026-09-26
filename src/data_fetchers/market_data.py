"""Hourly equity/commodity OHLC download shared by research and live engine.

The union hourly grid of all tickers is forward-filled (as before), but a
``live`` mask is kept per ticker (True where the instrument actually printed a
bar). Downstream code uses it to (a) compute spread estimators on real bars
only and (b) forbid fills at stale, forward-filled prices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
import yfinance as yf

try:  # yfinance >= 0.2.4x exposes a common exception base class
    from yfinance.exceptions import YFException as _YFException
except ImportError:  # pragma: no cover - older yfinance
    class _YFException(Exception):  # type: ignore[no-redef]
        """Placeholder when yfinance has no exception hierarchy."""

logger = logging.getLogger(__name__)


class MarketDataError(RuntimeError):
    """Raised when market data is missing or unusable."""


@dataclass(frozen=True, slots=True)
class HourlyOHLC:
    """Aligned hourly OHLC frames (columns = tickers, UTC index).

    Attributes:
        close/high/low/open: forward-filled prices on the union grid.
        live: boolean mask, True where the ticker printed a real bar.
    """

    close: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    open: pd.DataFrame
    live: pd.DataFrame

    @property
    def n_bars(self) -> int:
        """Number of bars on the union grid."""
        return len(self.close)


def extract_ohlc_field(df: pd.DataFrame, field: str) -> pd.DataFrame:
    """Extract one OHLC field from a (possibly MultiIndex) yfinance frame.

    Raises:
        KeyError: if the field is not present.
    """
    if isinstance(df.columns, pd.MultiIndex):
        if field in df.columns.get_level_values(0):
            return df.xs(field, axis=1, level=0)
        if field in df.columns.get_level_values(-1):
            return df.xs(field, axis=1, level=-1)
        raise KeyError(f"Field '{field}' not found in MultiIndex columns.")
    if field in df.columns:
        return df[[field]]
    raise KeyError(f"Field '{field}' not found in columns.")


def align_hourly_ohlc(df_raw: pd.DataFrame, min_bars: int = 2) -> HourlyOHLC:
    """Build the forward-filled union grid plus the per-ticker live mask.

    Raises:
        MarketDataError: if the frame is empty or too short after cleaning.
    """
    if df_raw.empty:
        raise MarketDataError("yfinance returned no data.")
    try:
        raw_close = extract_ohlc_field(df_raw, "Close").dropna(how="all")
        raw_high = extract_ohlc_field(df_raw, "High")
        raw_low = extract_ohlc_field(df_raw, "Low")
        raw_open = extract_ohlc_field(df_raw, "Open")
    except KeyError as exc:
        raise MarketDataError(f"OHLC extraction failed: {exc}") from exc

    close = raw_close.ffill().dropna()
    if len(close) < min_bars:
        raise MarketDataError(f"Only {len(close)} clean hourly bars after alignment (need >= {min_bars}).")

    index_utc = pd.DatetimeIndex(pd.to_datetime(close.index, utc=True))
    live = raw_close.notna().reindex(close.index, fill_value=False)
    high = raw_high.reindex(close.index).ffill()
    low = raw_low.reindex(close.index).ffill()
    open_ = raw_open.reindex(close.index).ffill()
    for frame in (close, high, low, open_, live):
        frame.index = index_utc
    return HourlyOHLC(close=close, high=high, low=low, open=open_, live=live.astype(bool))


def download_hourly_ohlc(
    tickers: list[str],
    *,
    period: str | None = None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    min_bars: int = 2,
) -> HourlyOHLC:
    """Download 1h bars via yfinance (unadjusted, ``auto_adjust=False``) and align them.

    Exactly one of ``period`` or ``start``/``end`` must be given.

    Raises:
        MarketDataError: on download failure or insufficient data.
    """
    if (period is None) == (start is None):
        raise ValueError("Pass either period or start/end.")
    try:
        df_raw = yf.download(
            tickers, period=period, start=start, end=end, interval="1h",
            auto_adjust=False, progress=False,
        )
    except (_YFException, OSError, ValueError, KeyError) as exc:
        raise MarketDataError(f"yfinance download failed: {exc}") from exc
    if df_raw is None:
        raise MarketDataError("yfinance returned None.")
    return align_hourly_ohlc(df_raw, min_bars=min_bars)


def tradable_pair_mask(live: pd.DataFrame, stock_a: str, stock_b: str) -> pd.Series:
    """True where both legs printed a real bar (a fill at that price is possible)."""
    return live[stock_a].astype(bool) & live[stock_b].astype(bool)
