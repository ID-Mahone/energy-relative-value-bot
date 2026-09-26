"""Return construction and risk statistics for research evaluations.

Two return definitions are provided:

* :func:`daily_realized_returns` - legacy definition: net PnL booked on the
  *exit* date, calendar-day grid. Kept for comparability with registered trials.
* :func:`daily_mtm_returns` - mark-to-market on a business-day grid: the open
  position is revalued at every end of day from the ratio path, spread cost and
  commission are booked on the entry / exit day. Sum over days == net PnL.
  This is the definition used for Sharpe, moments and DSR in new studies,
  because exit-date booking hides intra-trade drawdowns and inflates
  skew/kurtosis (a 433h loser appears as a single-day jump).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as _kurtosis
from scipy.stats import skew as _skew

from src.config import CAPITAL_BASE, TRADING_DAYS_PER_YEAR

BUY_PAIR: str = "BUY_PAIR"


@dataclass(frozen=True, slots=True)
class ReturnStats:
    """Summary statistics of a daily return series."""

    n_obs: int
    sharpe_annualized: float
    sharpe_per_period: float
    skewness: float
    kurtosis: float
    total_return: float
    max_drawdown: float


def annualized_sharpe(daily_returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """mean/std · √periods_per_year (ddof=1); 0.0 for degenerate series."""
    if len(daily_returns) < 2:
        return 0.0
    std = float(daily_returns.std(ddof=1))
    if std == 0 or not math.isfinite(std):
        return 0.0
    return float(daily_returns.mean() / std * math.sqrt(periods_per_year))


def return_moments(daily_returns: pd.Series) -> tuple[float, float]:
    """Unbiased skewness and Pearson (non-excess) kurtosis; (0, 3) if flat."""
    if len(daily_returns) < 4 or float(daily_returns.std(ddof=1)) == 0:
        return 0.0, 3.0
    return (
        float(_skew(daily_returns, bias=False)),
        float(_kurtosis(daily_returns, fisher=False, bias=False)),
    )


def max_drawdown(daily_returns: pd.Series) -> float:
    """Maximum drawdown of the cumulative (additive) return path, as a negative fraction."""
    if daily_returns.empty:
        return 0.0
    equity = daily_returns.cumsum()
    running_peak = np.maximum.accumulate(np.concatenate([[0.0], equity.to_numpy()]))[1:]
    return float((equity.to_numpy() - running_peak).min())


def summarize_returns(daily_returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> ReturnStats:
    """Bundle Sharpe, moments, total return and drawdown."""
    sharpe_ann = annualized_sharpe(daily_returns, periods_per_year)
    skewness, kurt = return_moments(daily_returns)
    return ReturnStats(
        n_obs=int(len(daily_returns)),
        sharpe_annualized=sharpe_ann,
        sharpe_per_period=sharpe_ann / math.sqrt(periods_per_year),
        skewness=skewness,
        kurtosis=kurt,
        total_return=float(daily_returns.sum()),
        max_drawdown=max_drawdown(daily_returns),
    )


def daily_realized_returns(
    trades: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    capital_base: float = CAPITAL_BASE,
    freq: str = "D",
) -> pd.Series:
    """Legacy returns: net PnL booked on the exit date (``freq='D'`` = calendar days)."""
    idx = pd.date_range(window_start.normalize(), window_end.normalize(), freq=freq, tz=window_start.tz)
    if trades.empty:
        return pd.Series(0.0, index=idx)
    daily_pnl = trades.set_index(pd.to_datetime(trades["exit_time"]))["pnl"].resample("D").sum()
    daily_pnl = daily_pnl.reindex(idx, fill_value=0.0)
    return daily_pnl / capital_base


def _utc_naive_index(index: pd.Index) -> pd.DatetimeIndex:
    """Convert a (possibly tz-aware) index to tz-naive UTC timestamps."""
    dt_index = pd.DatetimeIndex(index)
    return dt_index.tz_convert("UTC").tz_localize(None) if dt_index.tz is not None else dt_index


def _utc_day(timestamp: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.normalize()


def _roll_to_business_day(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Map weekend dates to the following Monday (no PnL is ever dropped)."""
    rolled = np.busday_offset(dates.values.astype("datetime64[D]"), 0, roll="forward")
    return pd.DatetimeIndex(rolled)


def daily_mtm_returns(
    trades: pd.DataFrame,
    ratio_matrix: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    *,
    capital_per_leg: float,
    commission_per_trade: float,
    capital_base: float = CAPITAL_BASE,
    leg_a_matrix: pd.DataFrame | None = None,
    leg_b_matrix: pd.DataFrame | None = None,
) -> pd.Series:
    """Mark-to-market daily returns on a business-day grid (UTC dates).

    Position value of a trade entered at ratio R0:
        V(t) = s · (R_t / R0 - 1) · 2 · capital_per_leg,  s = +1 BUY_PAIR, -1 SELL_PAIR
    (identical to the ``gross_pnl`` convention of ``simulate_trades``). Costs:
    ``entry_spread · 2C + commission`` on the entry day and
    ``exit_spread · 2C + commission`` on the exit day, so that the sum over
    all days equals the trade's net PnL.

    β-weighted trades (finite ``hedge_beta`` column) are valued on the leg
    prices instead: V(t) = s · [N_A·(A_t/A_0 - 1) - N_B·(B_t/B_0 - 1)] with
    N_A = 2N/(1+β), N_B = β·2N/(1+β), N = 2·capital_per_leg (requires the leg
    matrices).

    Returns:
        Series indexed by tz-naive business dates, values = PnL / capital_base.
    """
    start_day, end_day = _utc_day(window_start), _utc_day(window_end)
    index = pd.bdate_range(start_day, end_day)
    pnl = pd.Series(0.0, index=index)
    if trades.empty:
        return pnl

    notional = 2.0 * capital_per_leg
    contributions: list[pd.Series] = []
    for trade in trades.itertuples(index=False):
        path = ratio_matrix[trade.pair].loc[pd.Timestamp(trade.entry_time):pd.Timestamp(trade.exit_time)].dropna()
        if path.empty:
            continue
        sign = 1.0 if trade.action == BUY_PAIR else -1.0
        beta = float(getattr(trade, "hedge_beta", float("nan")))
        if math.isfinite(beta):
            if leg_a_matrix is None or leg_b_matrix is None:
                raise ValueError("β-weighted trades require leg_a_matrix and leg_b_matrix for MtM valuation.")
            window = slice(pd.Timestamp(trade.entry_time), pd.Timestamp(trade.exit_time))
            leg_a = leg_a_matrix[trade.pair].loc[window].reindex(path.index)
            leg_b = leg_b_matrix[trade.pair].loc[window].reindex(path.index)
            n_a, n_b = 2.0 * notional / (1.0 + beta), beta * 2.0 * notional / (1.0 + beta)
            value = sign * (n_a * (leg_a / float(leg_a.iloc[0]) - 1.0) - n_b * (leg_b / float(leg_b.iloc[0]) - 1.0))
        else:
            value = sign * (path / float(path.iloc[0]) - 1.0) * notional
        value.index = _utc_naive_index(value.index)
        eod_value = value.groupby(value.index.normalize()).last()
        daily_change = eod_value.diff()
        daily_change.iloc[0] = eod_value.iloc[0]

        entry_spread = float(getattr(trade, "entry_spread", float("nan")))
        exit_spread = float(getattr(trade, "exit_spread", float("nan")))
        if math.isfinite(entry_spread) and math.isfinite(exit_spread):
            entry_cost, exit_cost = entry_spread * notional, exit_spread * notional
        else:  # legacy trade records without the cost split
            entry_cost = exit_cost = float(trade.spread_cost) / 2.0
        daily_change.iloc[0] -= entry_cost + commission_per_trade
        daily_change.iloc[-1] -= exit_cost + commission_per_trade
        contributions.append(daily_change)

    if not contributions:
        return pnl
    combined = pd.concat(contributions)
    rolled = _roll_to_business_day(pd.DatetimeIndex(combined.index))
    if len(index):
        # Defensive: PnL can only fall outside the grid through timestamp
        # anomalies; book it on the nearest grid day instead of dropping it.
        rolled = rolled.where(rolled >= index[0], index[0])
        rolled = rolled.where(rolled <= index[-1], index[-1])
    combined.index = rolled
    by_day = combined.groupby(level=0).sum()
    pnl = pnl.add(by_day, fill_value=0.0)
    return pnl / capital_base
