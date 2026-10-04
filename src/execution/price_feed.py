"""Price feed of the paper-trading engine (``src.execution.paper_trader``): yfinance quotes, read strictly causally.

A *quote* is a price together with the instant it became observable:

* intraday bar (default 5 min): ``Close``, observable at bar start + interval (the bar's last trade);
* daily bar: ``Close``, observable at the end of its exchange day (00:00 of the next day, exchange time zone).

Daily ``Open`` prices are never used - Yahoo returns ``Open = 0.0`` for ``TTF=F`` sessions without an opening print
(2026-10-02). Non-finite or non-positive closes are dropped. Reads are causal: :meth:`PriceSeries.asof` = the last quote
observed ≤ t, :meth:`PriceSeries.first_after` = the first quote observed > t - a quote is never used before it existed.

Current price and weekend fallback (:meth:`YahooPriceFeed.latest_quote`): the last quote observed ≤ now. Saturday and
Sunday have no session, so on a weekend this is the Friday close (``PriceQuote.weekend_fallback``). A last quote older
than ``max_quote_age`` (default 5 days, covers a weekend plus a holiday) raises :class:`PriceFeedError` - a dead feed is
never read as a current price (fail-closed).

Ticker ``TTF=F``: Dutch TTF natural gas front-month future in EUR/MWh (Yahoo symbol of the NYMEX contract). It is a
sparse, delayed proxy - 2026-09-23…10-02: 1-13 intraday prints per day in the 5 min grid. ``TTE.AS`` does not exist on
Yahoo (404, 2026-10-04) and TotalEnergies (``TTE.PA``) is an equity in EUR/share, not a TTF proxy: the feed never
switches tickers on its own; a paper position keeps the ticker it was filled with.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Final, Protocol, cast

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TICKER_TTF: Final[str] = "TTF=F"
EXCHANGE_TZ: Final[str] = "Europe/Amsterdam"            # ICE Endex TTF - defines the trading week for the weekend rule
SOURCE_INTRADAY: Final[str] = "intraday"
SOURCE_DAILY: Final[str] = "daily_close"
INTRADAY_INTERVALS: Final[dict[str, pd.Timedelta]] = {
    "1m": pd.Timedelta(minutes=1), "2m": pd.Timedelta(minutes=2), "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15), "30m": pd.Timedelta(minutes=30), "60m": pd.Timedelta(hours=1),
    "1h": pd.Timedelta(hours=1)}
DAILY_INTERVAL: Final[str] = "1d"
INTRADAY_MAX_LOOKBACK: Final[pd.Timedelta] = pd.Timedelta(days=59)    # Yahoo serves ≤ 60 days of sub-hourly bars
DEFAULT_MAX_QUOTE_AGE: Final[pd.Timedelta] = pd.Timedelta(days=5)
DEFAULT_LOOKBACK: Final[pd.Timedelta] = pd.Timedelta(days=7)

BarDownloader = Callable[[str, str, pd.Timestamp, pd.Timestamp], pd.DataFrame]
"""``(ticker, interval, start, end) → OHLC frame`` indexed by tz-aware bar start (the yfinance ``history`` shape)."""


class PriceFeedError(RuntimeError):
    """No usable price: download failed, no data, malformed bars, naive timestamps or a stale last quote."""


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def to_utc(value: object, what: str) -> pd.Timestamp:
    """Timezone-aware timestamp → UTC.

    Raises:
        PriceFeedError: missing, unparsable or naive.
    """
    try:
        ts = pd.Timestamp(cast(Any, value))
    except (TypeError, ValueError) as exc:
        raise PriceFeedError(f"{what}: {value!r} nicht lesbar ({exc}).") from None
    if pd.isna(ts):
        raise PriceFeedError(f"{what}: leer (NaT).")
    if ts.tzinfo is None:
        raise PriceFeedError(f"{what}: {value!r} ohne Zeitzone - UTC erwartet.")
    return ts.tz_convert("UTC")


def is_weekend(ts: pd.Timestamp, tz: str = EXCHANGE_TZ) -> bool:
    """Saturday or Sunday in the exchange time zone (no TTF session)."""
    return bool(to_utc(ts, "ts").tz_convert(tz).dayofweek >= 5)


@dataclass(frozen=True, slots=True)
class PriceQuote:
    """One observable price (EUR/MWh for ``TTF=F``)."""

    ticker: str
    price: float
    observed_at_utc: pd.Timestamp
    source: str                         # intraday | daily_close
    weekend_fallback: bool = False      # set by latest_quote: read on a Saturday / Sunday → the Friday close

    def age(self, now: pd.Timestamp) -> pd.Timedelta:
        return to_utc(now, "now") - self.observed_at_utc


class PriceSeries:
    """Quotes of one ticker, sorted by observation time (UTC, unique); every read is causal."""

    def __init__(self, ticker: str, quotes: pd.DataFrame) -> None:
        """``quotes``: columns ``price`` (float) and ``source`` (str), DatetimeIndex = observation time (tz-aware)."""
        if not isinstance(quotes.index, pd.DatetimeIndex) or quotes.index.tz is None:
            raise PriceFeedError(f"{ticker}: Quote-Index muss ein zeitzonenbehafteter DatetimeIndex sein.")
        frame = quotes.loc[:, ["price", "source"]].copy()
        frame.index = quotes.index.tz_convert("UTC")
        frame = frame[~frame.index.duplicated(keep="first")].sort_index(kind="stable")
        self.ticker = ticker
        self._times = pd.DatetimeIndex(frame.index)
        self._prices = frame["price"].to_numpy(dtype=float)
        self._sources = [str(s) for s in frame["source"].tolist()]

    def __len__(self) -> int:
        return len(self._times)

    @property
    def empty(self) -> bool:
        return len(self._times) == 0

    def _quote(self, i: int) -> PriceQuote:
        return PriceQuote(self.ticker, float(self._prices[i]), pd.Timestamp(self._times[i]), self._sources[i])

    def __iter__(self) -> Iterator[PriceQuote]:
        return (self._quote(i) for i in range(len(self._times)))

    def asof(self, t: pd.Timestamp) -> PriceQuote | None:
        """Last quote observed ≤ ``t`` (None if there is none)."""
        i = int(self._times.searchsorted(to_utc(t, "t"), side="right")) - 1
        return self._quote(i) if i >= 0 else None

    def first_after(self, t: pd.Timestamp, *, until: pd.Timestamp | None = None) -> PriceQuote | None:
        """First quote observed strictly after ``t`` (and ≤ ``until`` if given) - the earliest price tradable after a
        decision taken at ``t``."""
        i = int(self._times.searchsorted(to_utc(t, "t"), side="right"))
        if i >= len(self._times):
            return None
        quote = self._quote(i)
        if until is not None and quote.observed_at_utc > to_utc(until, "until"):
            return None
        return quote

    def between(self, start: pd.Timestamp, end: pd.Timestamp) -> list[PriceQuote]:
        """Quotes observed in ``(start, end]``."""
        lo = int(self._times.searchsorted(to_utc(start, "start"), side="right"))
        hi = int(self._times.searchsorted(to_utc(end, "end"), side="right"))
        return [self._quote(i) for i in range(lo, hi)]

    def until(self, t: pd.Timestamp) -> PriceSeries:
        """The series as known at ``t`` (quotes observed ≤ t)."""
        hi = int(self._times.searchsorted(to_utc(t, "t"), side="right"))
        frame = pd.DataFrame({"price": self._prices[:hi], "source": self._sources[:hi]}, index=self._times[:hi])
        return PriceSeries(self.ticker, frame)


def empty_quotes() -> pd.DataFrame:
    return pd.DataFrame({"price": pd.Series(dtype=float), "source": pd.Series(dtype=object)},
                        index=pd.DatetimeIndex([], tz="UTC"))


def quotes_from_bars(bars: pd.DataFrame, *, ticker: str, interval: str) -> pd.DataFrame:
    """yfinance OHLC bars → quotes (observation time, ``Close``, source); pure.

    Intraday: observable at bar start + interval. Daily: at the end of the exchange day (next local midnight). Rows with a
    non-finite or non-positive close are dropped (logged); ``Open`` is never read.

    Raises:
        PriceFeedError: unknown interval, no ``Close`` column, or a naive / non-datetime index.
    """
    if bars.empty:
        return empty_quotes()
    if interval != DAILY_INTERVAL and interval not in INTRADAY_INTERVALS:
        raise PriceFeedError(f"{ticker}: Intervall {interval!r} nicht unterstützt.")
    close_col: Any = "Close"
    if isinstance(bars.columns, pd.MultiIndex):                              # yf.download(…) layout: (field, ticker)
        matches = [c for c in bars.columns if c[0] == "Close"]
        if not matches:
            raise PriceFeedError(f"{ticker}: keine Close-Spalte in den Bars.")
        close_col = matches[0]
    elif "Close" not in bars.columns:
        raise PriceFeedError(f"{ticker}: keine Close-Spalte in den Bars.")
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise PriceFeedError(f"{ticker}: Bars ohne zeitzonenbehafteten DatetimeIndex.")
    close = pd.to_numeric(bars[close_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(close) & (close > 0)
    if not valid.all():
        logger.warning("⚠️  %s %s: %d Bar(s) mit ungültigem Close verworfen.", ticker, interval, int((~valid).sum()))
    starts = pd.DatetimeIndex(bars.index)
    if interval == DAILY_INTERVAL:
        observed = starts.normalize() + pd.Timedelta(days=1)                 # next midnight, exchange time zone
    else:
        observed = starts + INTRADAY_INTERVALS[interval]
    source = SOURCE_DAILY if interval == DAILY_INTERVAL else SOURCE_INTRADAY
    frame = pd.DataFrame({"price": close[valid], "source": [source] * int(valid.sum())},
                         index=observed[valid].tz_convert("UTC"))
    return frame.sort_index(kind="stable")


def merge_quotes(intraday: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Union of intraday and daily quotes; at an identical observation time the intraday quote wins."""
    frames = [f for f in (intraday, daily) if not f.empty]
    if not frames:
        return empty_quotes()
    merged = pd.concat(frames)
    merged = merged[~merged.index.duplicated(keep="first")]
    return merged.sort_index(kind="stable")


def yfinance_downloader(ticker: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Bars from Yahoo via ``yfinance.Ticker.history`` (unadjusted).

    Raises:
        PriceFeedError: the request failed (network, rate limit, unknown symbol, malformed answer).
    """
    import yfinance as yf  # type: ignore[import-untyped, unused-ignore]  # lazy: importing this module stays offline

    errors: tuple[type[BaseException], ...] = (OSError, ValueError, KeyError, TypeError)   # OSError ⊃ requests / curl
    try:
        from yfinance.exceptions import YFException  # type: ignore[import-untyped, unused-ignore]
        errors = (YFException, *errors)
    except ImportError:  # pragma: no cover - older yfinance without an exception hierarchy
        pass
    try:
        frame = yf.Ticker(ticker).history(start=start.to_pydatetime(), end=end.to_pydatetime(), interval=interval,
                                          auto_adjust=False, actions=False)
    except errors as exc:
        raise PriceFeedError(f"{ticker} {interval}: Download fehlgeschlagen ({type(exc).__name__}: {exc}).") from None
    if not isinstance(frame, pd.DataFrame):
        raise PriceFeedError(f"{ticker} {interval}: unerwartete Antwort {type(frame).__name__}.")
    return frame


class PriceSource(Protocol):
    """What the paper trader needs from a feed (Yahoo in production, a fixed series in tests)."""

    def history(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> PriceSeries: ...

    def latest_quote(self, ticker: str, now: pd.Timestamp | None = None) -> PriceQuote: ...


class YahooPriceFeed:
    """Yahoo quotes of a ticker: intraday bars merged with daily closes, cut at the read time (causal).

    Args:
        intraday_interval: bar size of the intraday request (``5m`` default; Yahoo serves ≤ 60 days).
        downloader: bar source (default :func:`yfinance_downloader`); injectable for tests and replays.
        clock: "now" of :meth:`latest_quote` and of the causal cut (tz-aware UTC).
        max_quote_age: a last quote older than this is stale → :class:`PriceFeedError`.
    """

    def __init__(self, *, intraday_interval: str = "5m", downloader: BarDownloader | None = None,
                 clock: Callable[[], pd.Timestamp] = utc_now,
                 max_quote_age: pd.Timedelta = DEFAULT_MAX_QUOTE_AGE) -> None:
        if intraday_interval not in INTRADAY_INTERVALS:
            raise ValueError(f"Intraday-Intervall {intraday_interval!r} ∉ {sorted(INTRADAY_INTERVALS)}.")
        if max_quote_age <= pd.Timedelta(0):
            raise ValueError("max_quote_age muss > 0 sein.")
        self.intraday_interval = intraday_interval
        self._download: BarDownloader = downloader or yfinance_downloader
        self._clock = clock
        self.max_quote_age = max_quote_age

    def _now(self) -> pd.Timestamp:
        return to_utc(self._clock(), "clock")

    def history(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> PriceSeries:
        """Quotes observed in ``[start, min(end, now)]``. Intraday failures fall back to daily closes (logged).

        Raises:
            PriceFeedError: both requests failed or the window holds no valid quote.
        """
        lo, hi = to_utc(start, "start"), min(to_utc(end, "end"), self._now())
        if hi < lo:
            raise PriceFeedError(f"{ticker}: leeres Fenster {lo} … {hi}.")
        request_end = hi + pd.Timedelta(days=1)                              # Yahoo's end is exclusive (daily: a date)
        intraday, daily = empty_quotes(), empty_quotes()
        problems: list[str] = []
        intraday_start = max(lo - pd.Timedelta(hours=1), hi - INTRADAY_MAX_LOOKBACK)
        try:
            intraday = quotes_from_bars(self._download(ticker, self.intraday_interval, intraday_start, request_end),
                                        ticker=ticker, interval=self.intraday_interval)
        except PriceFeedError as exc:
            problems.append(str(exc))
            logger.warning("⚠️  %s: Intraday-Kurse nicht verfügbar (%s) - nur Tages-Closes.", ticker, exc)
        try:
            daily = quotes_from_bars(self._download(ticker, DAILY_INTERVAL, lo - pd.Timedelta(days=5), request_end),
                                     ticker=ticker, interval=DAILY_INTERVAL)
        except PriceFeedError as exc:
            problems.append(str(exc))
            logger.warning("⚠️  %s: Tages-Closes nicht verfügbar (%s).", ticker, exc)
        merged = merge_quotes(intraday, daily)
        merged = merged[(merged.index >= lo) & (merged.index <= hi)]
        if merged.empty:
            detail = "; ".join(problems) if problems else "keine gültigen Kurse im Fenster"
            raise PriceFeedError(f"{ticker}: keine Kurse {lo:%Y-%m-%d %H:%M} … {hi:%Y-%m-%d %H:%M} UTC ({detail}).")
        return PriceSeries(ticker, merged)

    def latest_quote(self, ticker: str = TICKER_TTF, now: pd.Timestamp | None = None) -> PriceQuote:
        """Current price: the last quote observed ≤ now - on a weekend the Friday close.

        Raises:
            PriceFeedError: no quote in the last ``DEFAULT_LOOKBACK`` or the last one is older than ``max_quote_age``.
        """
        at = self._now() if now is None else min(to_utc(now, "now"), self._now())
        series = self.history(ticker, at - max(DEFAULT_LOOKBACK, self.max_quote_age), at)
        quote = series.asof(at)
        if quote is None:                                                    # pragma: no cover - history() ensures one
            raise PriceFeedError(f"{ticker}: kein Kurs bis {at}.")
        age = quote.age(at)
        if age > self.max_quote_age:
            raise PriceFeedError(f"{ticker}: letzter Kurs {quote.observed_at_utc:%Y-%m-%d %H:%M} UTC ist "
                                 f"{age / pd.Timedelta(hours=1):.0f} h alt (> {self.max_quote_age}) - Feed veraltet.")
        weekend = is_weekend(at)
        if weekend:
            logger.info("📅 Wochenende → %s Freitag-Close %.3f (%s UTC).", ticker, quote.price,
                        f"{quote.observed_at_utc:%Y-%m-%d %H:%M}")
        return PriceQuote(quote.ticker, quote.price, quote.observed_at_utc, quote.source, weekend_fallback=weekend)

    def latest_price(self, ticker: str = TICKER_TTF) -> float:
        """Current price as a float (see :meth:`latest_quote`)."""
        price = self.latest_quote(ticker).price
        if not (math.isfinite(price) and price > 0):                         # pragma: no cover - quotes are validated
            raise PriceFeedError(f"{ticker}: ungültiger Kurs {price!r}.")
        return price
