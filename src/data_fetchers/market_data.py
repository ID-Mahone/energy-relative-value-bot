"""Hourly equity/commodity OHLC download shared by research and live engine.

Bar alignment (causal):
    Yahoo stamps hourly bars with their *start* time, and not every venue
    starts on the full hour (e.g. bars stamped hh:55). Such bars are mapped to
    the hourly slot ``ceil(stamp, 1h)``: the bar [07:55, 08:55) lands in slot
    08:00, whose decision is taken at ~09:00 - the bar's close is known then.
    Flooring (slot 07:00) would use a close from 08:55 at 08:00, i.e. 55
    minutes of look-ahead. Without any alignment, offset tickers never share a
    timestamp with the rest of the universe: every pair containing them is
    priced asynchronously and its Corwin-Schultz spread is always inflated by
    one forward-filled leg.

The union hourly grid of all tickers is forward-filled (as before), but a
``live`` mask is kept per ticker (True where the instrument actually printed a
bar). Downstream code uses it to (a) compute spread estimators on real bars
only and (b) forbid fills at stale, forward-filled prices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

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
        restamped_share: per ticker, fraction of bars moved onto the hour grid.
    """

    close: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    open: pd.DataFrame
    live: pd.DataFrame
    restamped_share: dict[str, float] = field(default_factory=dict)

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


_OHLC_AGGREGATION: dict[str, str] = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}


def restamp_to_hour_grid(df_raw: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """Map every ticker's bars onto the causal hourly slot ``ceil(stamp, 1h)``.

    Bars of one ticker that fall into the same slot are aggregated
    (open first, high max, low min, close last).

    Returns:
        ``({field: wide frame}, {ticker: share of re-stamped bars})``.

    Raises:
        KeyError: if an OHLC field is missing.
    """
    fields = {name: extract_ohlc_field(df_raw, name) for name in _OHLC_AGGREGATION}
    close_raw = fields["Close"]
    raw_index = pd.DatetimeIndex(pd.to_datetime(close_raw.index, utc=True))
    per_field: dict[str, dict[str, pd.Series]] = {name: {} for name in fields}
    restamped: dict[str, float] = {}
    for ticker in close_raw.columns:
        mask = close_raw[ticker].notna().to_numpy()
        if not mask.any():
            continue
        stamps = raw_index[mask]
        slots = stamps.ceil("h")
        restamped[str(ticker)] = float((slots != stamps).mean())
        bars = pd.DataFrame({name: frame[ticker].to_numpy()[mask] for name, frame in fields.items()}, index=slots)
        bars = bars.groupby(level=0).agg(_OHLC_AGGREGATION)
        for name in fields:
            per_field[name][str(ticker)] = bars[name]
    frames = {name: pd.DataFrame(cols).sort_index() for name, cols in per_field.items()}
    return frames, restamped


def align_hourly_ohlc(df_raw: pd.DataFrame, min_bars: int = 2) -> HourlyOHLC:
    """Build the causal hourly union grid, forward-filled, plus the per-ticker live mask.

    Raises:
        MarketDataError: if the frame is empty or too short after cleaning.
    """
    if df_raw.empty:
        raise MarketDataError("yfinance returned no data.")
    try:
        frames, restamped = restamp_to_hour_grid(df_raw)
    except KeyError as exc:
        raise MarketDataError(f"OHLC extraction failed: {exc}") from exc
    for ticker, share in restamped.items():
        if share > 0:
            logger.info("🕒 %s: %.1f%% of bars re-stamped onto the hour grid (ceil, causal).", ticker, share * 100)

    raw_close = frames["Close"].dropna(how="all")
    close = raw_close.ffill().dropna()
    if len(close) < min_bars:
        raise MarketDataError(f"Only {len(close)} clean hourly bars after alignment (need >= {min_bars}).")

    live = raw_close.notna().reindex(close.index, fill_value=False).astype(bool)
    high = frames["High"].reindex(close.index).ffill()
    low = frames["Low"].reindex(close.index).ffill()
    open_ = frames["Open"].reindex(close.index).ffill()
    return HourlyOHLC(close=close, high=high, low=low, open=open_, live=live, restamped_share=restamped)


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
