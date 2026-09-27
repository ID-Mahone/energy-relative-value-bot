"""Portfolio engine for the daily pair strategy (Phase D4).

Runs the per-pair rules of :mod:`src.signals.zscore_engine` for many pair
models at once and adds the portfolio constraints of the live engine:

* at most ``max_concurrent_pairs`` (3) open or pending pair positions,
* scarce slots allocated strictly by |Z| descending
  (:func:`src.strategies.pair_rules.rank_entry_candidates`, shared with live),
* at most ``max_pairs_per_ticker`` (2) positions containing the same ticker,
* at most one position per pair (a pair re-selected by a later fold waits
  until the previous position is closed),
* entries only inside each schedule's entry window (the fold's trading year);
  open positions are managed with their own model until they exit.

Timing and costs are those of the single-pair engine: signal at the close of
bar t, fill at the close of the pair's next bar, cost inputs from the close
before the fill, purchase taxes at the rate of the fill date (#11, IT/FR since #14), END_OF_DATA
liquidation at the end of the run. Exits and
entries that fill on the same close are processed exits first, so a slot freed
by an exit can be reused on that close. With unlimited capacity a single
schedule reproduces :func:`~src.signals.zscore_engine.simulate_pair` exactly.

Accounting per calendar day of the run (union of all pairs' trading days):
realized PnL (closed trades, net of all costs), unrealized PnL (mark-to-market
minus entry costs and accrued borrow), equity = capital + realized +
unrealized, cash = equity - net market value of open legs, gross and net
exposure, number of open pairs and drawdown.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pandas as pd

from src.config import MAX_CONCURRENT_PAIRS
from src.signals.zscore_engine import (
    ORDERS_PER_SIDE, TRADE_COLUMNS, EngineConfig, PairModel, PositionSize, borrow_cost_eur, entry_tax_eur,
    exit_tax_eur, leg_spread_estimates, log_spread, max_hold_bars, size_position, spread_cost_eur,
    validate_pair_frame, zscore_frame,
)
from src.strategies.pair_rules import (
    Direction, ExitReason, ExitRuleParams, entry_direction, evaluate_exit, rank_entry_candidates,
)

TRADING_DAYS_PER_YEAR: Final[int] = 252
_ZERO_VARIANCE: Final[float] = 1e-12   # std below this is floating-point noise of a constant series
BLOCK_CAPACITY: Final[str] = "KAPAZITÄT"
BLOCK_TICKER: Final[str] = "TICKER_LIMIT"
PORTFOLIO_TRADE_COLUMNS: Final[tuple[str, ...]] = (*TRADE_COLUMNS, "pair_key", "schedule")
# Capital base for returns and drawdown (run 3; runs 1/2: 30 000 EUR = 3 × 10 000 gross). With 3 pairs of
# 10 000 EUR gross the book can run 1.5× gross leverage. Daily returns are Δequity / capital base, so the base
# scales returns and drawdown in % but leaves the Sharpe ratio unchanged.
DEFAULT_CAPITAL_BASE_EUR: Final[float] = 20_000.0


@dataclass(frozen=True, slots=True)
class PortfolioConfig:
    """Portfolio constraints, capital base and the per-pair engine parameters."""

    max_concurrent_pairs: int = MAX_CONCURRENT_PAIRS
    max_pairs_per_ticker: int = 2
    initial_capital_eur: float = DEFAULT_CAPITAL_BASE_EUR
    engine: EngineConfig = field(default_factory=EngineConfig)

    def __post_init__(self) -> None:
        if self.max_concurrent_pairs < 1 or self.max_pairs_per_ticker < 1:
            raise ValueError("max_concurrent_pairs und max_pairs_per_ticker müssen ≥ 1 sein.")
        if not self.initial_capital_eur > 0:
            raise ValueError(f"initial_capital_eur muss > 0 sein, erhalten {self.initial_capital_eur}.")


@dataclass(frozen=True, slots=True, eq=False)
class PairSchedule:
    """One pair model, its synchronous price frame and the window in which it may open positions."""

    model: PairModel
    frame: pd.DataFrame
    entry_start: pd.Timestamp | None = None
    entry_end: pd.Timestamp | None = None
    label: str = ""
    spreads: pd.DataFrame | None = None

    @property
    def pair_key(self) -> str:
        """Orientation-free pair identity (tickers sorted)."""
        return "/".join(sorted((self.model.dependent, self.model.hedge_leg)))

    @property
    def tickers(self) -> tuple[str, str]:
        return self.model.dependent, self.model.hedge_leg

    def may_enter(self, date: pd.Timestamp) -> bool:
        """True if ``date`` lies inside the entry window."""
        return (self.entry_start is None or date >= self.entry_start) and (self.entry_end is None or date <= self.entry_end)


# ---------------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class _Book:
    sid: str
    schedule: PairSchedule
    dates: pd.DatetimeIndex
    pos_of: dict[pd.Timestamp, int]
    close_dep: np.ndarray
    close_hedge: np.ndarray
    spread: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    z: np.ndarray
    s_dep: np.ndarray
    s_hedge: np.ndarray
    exit_params: ExitRuleParams
    armed: bool = True

    def cost_spreads(self, idx: int) -> tuple[float, float]:
        """Spread estimates known before a fill at ``idx`` (previous close)."""
        ref = max(idx - 1, 0)
        return float(np.nan_to_num(self.s_dep[ref])), float(np.nan_to_num(self.s_hedge[ref]))

    def last_index_at(self, date: pd.Timestamp) -> int:
        """Index of the last bar on or before ``date`` (-1 if none)."""
        return int(self.dates.searchsorted(date, side="right")) - 1


@dataclass(slots=True)
class _Position:
    book: _Book
    size: PositionSize
    entry_signal_idx: int
    entry_idx: int
    entry_z: float
    frame_mean: float
    frame_std: float
    entry_cost: float
    exit_signal_idx: int | None = None
    exit_reason: ExitReason | None = None
    exit_z: float = float("nan")

    @property
    def entry_date(self) -> pd.Timestamp:
        return self.book.dates[self.entry_idx]

    def growth(self, idx: int) -> tuple[float, float]:
        book = self.book
        return (book.close_dep[idx] / book.close_dep[self.entry_idx],
                book.close_hedge[idx] / book.close_hedge[self.entry_idx])


@dataclass(slots=True)
class _PendingEntry:
    book: _Book
    direction: Direction
    signal_idx: int


@dataclass(slots=True)
class PortfolioResult:
    """Trades, daily book and blocked signals of one portfolio run."""

    config: PortfolioConfig
    start: pd.Timestamp
    end: pd.Timestamp
    trades: pd.DataFrame
    daily: pd.DataFrame
    blocked: pd.DataFrame
    entry_signals: int

    @property
    def total_net_pnl(self) -> float:
        return float(self.trades["net_pnl"].sum()) if not self.trades.empty else 0.0


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class PortfolioEngine:
    """Event-driven daily portfolio simulation over a set of pair schedules."""

    def __init__(self, schedules: Sequence[PairSchedule], config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()
        self.schedules = list(schedules)

    def _prepare(self, schedule: PairSchedule, sid: str, end: pd.Timestamp) -> _Book:
        frame = schedule.frame.loc[schedule.frame.index <= end]
        validate_pair_frame(frame)
        engine = self.config.engine
        zf = zscore_frame(log_spread(frame["close_dep"], frame["close_hedge"], schedule.model), schedule.model, engine)
        spreads = (schedule.spreads if schedule.spreads is not None else leg_spread_estimates(frame, engine))
        spreads = spreads.reindex(frame.index)
        dates = pd.DatetimeIndex(frame.index)
        return _Book(
            sid=sid, schedule=schedule, dates=dates, pos_of={d: i for i, d in enumerate(dates)},
            close_dep=frame["close_dep"].to_numpy(dtype=float), close_hedge=frame["close_hedge"].to_numpy(dtype=float),
            spread=zf["spread"].to_numpy(dtype=float), mean=zf["mean"].to_numpy(dtype=float),
            std=zf["std"].to_numpy(dtype=float), z=zf["z"].to_numpy(dtype=float),
            s_dep=spreads["spread_dep"].to_numpy(dtype=float), s_hedge=spreads["spread_hedge"].to_numpy(dtype=float),
            exit_params=ExitRuleParams(z_exit=engine.z_exit, hard_stop_z=engine.z_stop,
                                       max_holding_hours=float(max_hold_bars(schedule.model.half_life_days, engine))),
        )

    def run(self, start: pd.Timestamp, end: pd.Timestamp) -> PortfolioResult:
        """Simulate all schedules between ``start`` and ``end`` (inclusive).

        Data before ``start`` is only used for the z-score warm-up.
        """
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        config, engine = self.config, self.config.engine
        books = [self._prepare(s, f"S{k}", end) for k, s in enumerate(self.schedules)]
        books_by_sid = {b.sid: b for b in books}
        calendar = sorted({d for b in books for d in b.dates if start <= d <= end})

        open_positions: list[_Position] = []
        pending: list[_PendingEntry] = []
        trades: list[dict[str, Any]] = []
        blocked: list[dict[str, Any]] = []
        daily_rows: list[dict[str, Any]] = []
        realized = 0.0
        entry_signals = 0

        def close_position(pos: _Position, idx: int, reason: ExitReason, signal_idx: int) -> float:
            book, size = pos.book, pos.size
            growth_dep, growth_hedge = pos.growth(idx)
            gross = size.notional_dep * (growth_dep - 1.0) + size.notional_hedge * (growth_hedge - 1.0)
            entry_sd, entry_sh = book.cost_spreads(pos.entry_idx)
            exit_sd, exit_sh = book.cost_spreads(idx)
            spread_cost = (spread_cost_eur(size.notional_dep, size.notional_hedge, entry_sd, entry_sh)
                           + spread_cost_eur(size.notional_dep * growth_dep, size.notional_hedge * growth_hedge,
                                             exit_sd, exit_sh))
            commission = 2 * ORDERS_PER_SIDE * engine.commission_per_order_eur
            calendar_days = float((book.dates[idx] - pos.entry_date).days)
            borrow = borrow_cost_eur(size.short_notional, calendar_days, engine.borrow_fee_bps_pa)
            model = book.schedule.model
            tax = (entry_tax_eur(model, size, pos.entry_date, engine.tax_model)
                   + exit_tax_eur(model, size.notional_dep * growth_dep, size.notional_hedge * growth_hedge,
                                  book.dates[idx], engine.tax_model))
            net = gross - spread_cost - commission - borrow - tax
            trades.append({
                "pair": model.pair_id, "direction": size.direction.value,
                "entry_signal_date": book.dates[pos.entry_signal_idx], "entry_date": pos.entry_date,
                "exit_signal_date": book.dates[signal_idx], "exit_date": book.dates[idx], "reason": reason.value,
                "bars_held": idx - pos.entry_idx, "calendar_days": calendar_days,
                "z_entry": pos.entry_z, "z_exit": pos.exit_z,
                "notional_dep": size.notional_dep, "notional_hedge": size.notional_hedge,
                "shares_dep": size.shares_dep, "shares_hedge": size.shares_hedge,
                "price_dep_entry": book.close_dep[pos.entry_idx], "price_hedge_entry": book.close_hedge[pos.entry_idx],
                "price_dep_exit": book.close_dep[idx], "price_hedge_exit": book.close_hedge[idx],
                "gross_pnl": gross, "spread_cost": spread_cost, "commission": commission, "borrow_cost": borrow,
                "transaction_tax": tax, "net_pnl": net,
                "net_return": net / size.gross_exposure if size.gross_exposure > 0 else float("nan"),
                "pair_key": book.schedule.pair_key, "schedule": book.schedule.label,
            })
            open_positions.remove(pos)
            return net

        def active_positions() -> list[_Position]:
            """Positions that still occupy a slot tomorrow (no exit pending)."""
            return [p for p in open_positions if p.exit_signal_idx is None]

        for date in calendar:
            # 1) exit fills, then entry fills (close of this bar)
            for pos in list(open_positions):
                idx = pos.book.pos_of.get(date)
                if idx is not None and pos.exit_signal_idx is not None and idx == pos.exit_signal_idx + 1:
                    realized += close_position(pos, idx, pos.exit_reason or ExitReason.END_OF_DATA, pos.exit_signal_idx)
            for order in list(pending):
                book = order.book
                idx = book.pos_of.get(date)
                if idx is None or idx != order.signal_idx + 1:
                    continue
                size = size_position(order.direction, book.schedule.model.beta, book.close_dep[idx],
                                     book.close_hedge[idx], engine.gross_exposure_eur, whole_shares=engine.whole_shares)
                sd, sh = book.cost_spreads(idx)
                entry_cost = (spread_cost_eur(size.notional_dep, size.notional_hedge, sd, sh)
                              + ORDERS_PER_SIDE * engine.commission_per_order_eur
                              + entry_tax_eur(book.schedule.model, size, date, engine.tax_model))
                open_positions.append(_Position(
                    book=book, size=size, entry_signal_idx=order.signal_idx, entry_idx=idx,
                    entry_z=book.z[order.signal_idx], frame_mean=book.mean[order.signal_idx],
                    frame_std=book.std[order.signal_idx], entry_cost=entry_cost))
                pending.remove(order)

            # 2) re-arm and exit signals on the books that print today
            today = [(b, b.pos_of[date]) for b in books if date in b.pos_of]
            for book, i in today:
                if math.isfinite(book.z[i]) and abs(book.z[i]) < engine.z_entry:
                    book.armed = True
            for pos in open_positions:
                idx = pos.book.pos_of.get(date)
                if idx is None or pos.exit_signal_idx is not None or idx <= pos.entry_idx:
                    continue
                book = pos.book
                z_ref = ((book.spread[idx] - pos.frame_mean) / pos.frame_std if engine.exit_frame == "frozen"
                         else book.z[idx])
                if not math.isfinite(z_ref):
                    continue
                reason = evaluate_exit(pos.size.direction, z_ref, pos.entry_z, float(idx - pos.entry_idx),
                                       book.exit_params)
                if reason is not None:
                    pos.exit_signal_idx, pos.exit_reason, pos.exit_z = idx, reason, z_ref
                    book.armed = False

            # 3) entry candidates, ranked by |Z|
            busy_keys = {p.book.schedule.pair_key for p in open_positions} | {o.book.schedule.pair_key for o in pending}
            candidates: dict[str, tuple[_Book, Direction, int]] = {}
            for book, i in today:
                schedule = book.schedule
                if (not book.armed or i >= len(book.dates) - 2 or not schedule.may_enter(date)
                        or schedule.pair_key in busy_keys):
                    continue
                direction = entry_direction(book.z[i], engine.z_entry, max_entry_abs_z=engine.z_stop)
                if direction is not None:
                    candidates[book.sid] = (book, direction, i)
            entry_signals += len(candidates)
            ranked = rank_entry_candidates([(sid, books_by_sid[sid].z[c[2]]) for sid, c in candidates.items()])
            for sid, z_value in ranked:
                book, direction, i = candidates[sid]
                if book.schedule.pair_key in busy_keys:     # same pair re-selected by another schedule today
                    continue
                occupying = [p.book.schedule for p in active_positions()] + [o.book.schedule for o in pending]
                reason_blocked = ""
                if len(occupying) >= config.max_concurrent_pairs:
                    reason_blocked = BLOCK_CAPACITY
                else:
                    ticker_count = {t: sum(t in s.tickers for s in occupying) for t in book.schedule.tickers}
                    if max(ticker_count.values()) >= config.max_pairs_per_ticker:
                        reason_blocked = BLOCK_TICKER
                if reason_blocked:
                    blocked.append({"date": date, "pair": book.schedule.model.pair_id, "schedule": book.schedule.label,
                                    "z": z_value, "reason": reason_blocked})
                    continue
                pending.append(_PendingEntry(book=book, direction=direction, signal_idx=i))
                busy_keys.add(book.schedule.pair_key)
                book.armed = False

            daily_rows.append(self._mark_to_market(date, open_positions, realized))

        # 4) liquidate what is still open at each pair's last bar of the run
        for pos in list(open_positions):
            last = pos.book.last_index_at(end)
            if pos.exit_signal_idx is None:
                pos.exit_z = float((pos.book.spread[last] - pos.frame_mean) / pos.frame_std
                                   if engine.exit_frame == "frozen" else pos.book.z[last])
            realized += close_position(pos, last, ExitReason.END_OF_DATA, last)
        if daily_rows:
            daily_rows[-1] = self._mark_to_market(calendar[-1], open_positions, realized)

        daily = pd.DataFrame(daily_rows).set_index("date") if daily_rows else pd.DataFrame()
        if not daily.empty:
            peak = daily["equity"].cummax()
            daily["drawdown"] = daily["equity"] / peak - 1.0
            daily["daily_return"] = daily["equity"].diff().fillna(daily["equity"].iloc[0] - config.initial_capital_eur) \
                / config.initial_capital_eur
        return PortfolioResult(
            config=config, start=start, end=end,
            trades=pd.DataFrame(trades, columns=list(PORTFOLIO_TRADE_COLUMNS)),
            daily=daily, blocked=pd.DataFrame(blocked, columns=["date", "pair", "schedule", "z", "reason"]),
            entry_signals=entry_signals,
        )

    def _mark_to_market(self, date: pd.Timestamp, positions: Sequence[_Position], realized: float) -> dict[str, Any]:
        engine = self.config.engine
        unrealized = gross_exposure = net_exposure = 0.0
        for pos in positions:
            idx = pos.book.last_index_at(date)
            growth_dep, growth_hedge = pos.growth(idx)
            value_dep, value_hedge = pos.size.notional_dep * growth_dep, pos.size.notional_hedge * growth_hedge
            mtm = (value_dep - pos.size.notional_dep) + (value_hedge - pos.size.notional_hedge)
            accrued = borrow_cost_eur(pos.size.short_notional, float((date - pos.entry_date).days),
                                      engine.borrow_fee_bps_pa)
            unrealized += mtm - pos.entry_cost - accrued
            gross_exposure += abs(value_dep) + abs(value_hedge)
            net_exposure += value_dep + value_hedge
        equity = self.config.initial_capital_eur + realized + unrealized
        return {"date": date, "equity": equity, "realized_pnl": realized, "unrealized_pnl": unrealized,
                "cash": equity - net_exposure, "gross_exposure": gross_exposure, "net_exposure": net_exposure,
                "open_pairs": len(positions)}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def annualized_sharpe(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """mean/std·√periods (ddof = 1); NaN for fewer than 2 observations or zero variance."""
    clean = returns.dropna()
    if len(clean) < 2:
        return float("nan")
    std = float(clean.std(ddof=1))
    return float(clean.mean() / std * math.sqrt(periods_per_year)) if std > _ZERO_VARIANCE else float("nan")


@dataclass(frozen=True, slots=True)
class DrawdownStats:
    """Maximum drawdown and its timing (durations in bars of the equity curve)."""

    max_drawdown: float
    peak_date: pd.Timestamp | None
    trough_date: pd.Timestamp | None
    recovery_date: pd.Timestamp | None
    recovery_bars: int
    underwater_bars: int
    longest_underwater_bars: int

    @property
    def recovered(self) -> bool:
        return self.recovery_date is not None


def drawdown_stats(equity: pd.Series) -> DrawdownStats:
    """Max drawdown (fraction ≤ 0), recovery (trough → new high) and underwater durations.

    If the max drawdown has not been recovered by the end, ``recovery_bars``
    counts from the trough to the last bar and ``recovery_date`` is ``None``.
    """
    if equity.empty:
        return DrawdownStats(0.0, None, None, None, 0, 0, 0)
    values = equity.to_numpy(dtype=float)
    peaks = np.maximum.accumulate(values)
    dd = values / peaks - 1.0
    trough = int(np.argmin(dd))
    max_dd = float(dd[trough])
    underwater = dd < 0
    longest = current = 0
    for flag in underwater:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    if max_dd >= 0:
        return DrawdownStats(0.0, None, None, None, 0, 0, longest)
    peak = int(np.flatnonzero(values[: trough + 1] == peaks[trough])[-1])
    after = np.flatnonzero(values[trough:] >= peaks[trough])
    index = equity.index
    if len(after):
        recovery = trough + int(after[0])
        return DrawdownStats(max_dd, index[peak], index[trough], index[recovery], recovery - trough, recovery - peak,
                             longest)
    last = len(values) - 1
    return DrawdownStats(max_dd, index[peak], index[trough], None, last - trough, last - peak, longest)
