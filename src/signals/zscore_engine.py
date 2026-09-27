"""Daily z-score signal engine, β-neutral position sizing and cost model (Phase D3).

Inputs per pair (from the frozen scanner, fitted on the train window only):
dependent leg, hedge leg, OLS β/α of ln(dependent) on ln(hedge) and the OU
half-life t½ in trading days. Everything runs on the pair's synchronous
trading days (both legs printed a live bar), i.e. one bar = one trading day.

Signal (causal, evaluated at the close of bar t)
    s_t = ln P_dep - β·ln P_hedge - α
    rolling (default): z_t = (s_t - mean_W) / std_W with a dynamic window
        W = max(min_window, ⌈k·t½⌉), k = 10 (must be > 5: a rolling std over
        5·t½ recovers only ≈ 70 % of the stationary σ of an OU process,
        over 10·t½ ≈ 82 %)
    ou: z_t = (s_t - μ) / σ_eq with frozen OU parameters from the train fit

Rules (shared with the live engine via :mod:`src.strategies.pair_rules`)
    entry   z ≤ -2.4 → BUY_PAIR (long dependent / short hedge)
            z ≥ +2.4 → SELL_PAIR (short dependent / long hedge)
            no entry at |z| ≥ 3.8 (would be stopped at once) and, after an
            exit, only once |z| has been back inside ±2.4 ("re-arm")
            The daily entry ``DAILY_Z_ENTRY`` is kept separate from the hourly
            live ``src.config.Z_ENTRY`` (2.4) but equals it again since rule
            change #10. Inner WF run 2 used 2.0: 11 instead of 6 trades, but
            costs took 32 % of the gross PnL (Ø net +30 vs. +88 EUR per
            trade); run 5 (#9) used 2.1: EDP.LS/NTGY.MC -957 EUR net instead
            of +800 EUR at 2.4 (run 4). Lower entries buy trades with a
            smaller captured reversion (1.6σ at 2.1 vs. 1.9σ at 2.4) at the
            same round-trip cost. Exit 0.5 and stop 3.8 are shared with live.
    exit    REVERSAL   |z| back to 0.5 on the entry side
            HARD_STOP  |z| ≥ 3.8 against the position
            TIME_STOP  bars held ≥ ⌈2·t½⌉ (under OU, E|z| after 2·t½ is
                       |z_entry|/4 ≈ 0.5, i.e. at the exit level)
    Exits are evaluated in the frozen entry frame by default,
    z_exit = (s_t - mean_entry) / std_entry, so a rolling mean that follows the
    price cannot fake a reversion (mean-drift trap of trials #3/#4).

Execution (strict causal timing)
    A signal at the close of bar t is filled at the close of bar t+1
    (closing auction); a time stop signalled after ⌈2·t½⌉ bars is therefore
    filled one bar later. Cost estimates are taken from the close before the
    fill. An open position at the end of the data is liquidated at the last
    close (END_OF_DATA); no entry is signalled on the last two bars.

Sizing: gross exposure G = 10 000 EUR per trade, β-neutral
    N_dep = G / (1 + β),  N_hedge = β·G / (1 + β)
    so that the position's exposure to the hedge leg cancels in log space:
    N_dep·d ln P_dep - N_hedge·d ln P_hedge = N_dep·ds.

Costs per round trip
    spread      half of the (smoothed, causal) Corwin-Schultz spread of each
                leg on the traded notional, at entry and at exit
    commission  2.50 EUR per order, 4 orders (2 legs × entry/exit)
    borrow      50 bps p.a. on the short leg notional, calendar days held / 365
    tax         purchase taxes of :mod:`src.analysis.cost_model` (rule changes #11,
                #14): the long leg at entry and the short cover at exit, each at
                the rate in force on its fill date (settlement T+2): ES FTT 0.2 %
                from 2021-01-14 trade date, UK SDRT 0.5 % on ``.L``, IT FTT on
                ``.MI`` 0.1 % (0.2 % from 2025-12-30 trade date), FR FTT on ``.PA``
                0.2 % / 0.3 % from 2016-12-29 / 0.4 % from 2025-03-28 trade date.
                In the dev window only IT/FR legs are taxed, so the Iberian core
                pairs of runs 5b-7 are unchanged (runs 1-5: ``TAX_MODEL_11``)
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import pandas as pd

from src.analysis.cost_model import DEFAULT_TAX_MODEL, TransactionTaxModel
from src.config import COMMISSION_PER_TRADE, HARD_STOP_LOSS_Z, Z_EXIT
from src.features.microstructure import corwin_schultz_spread_series
from src.features.ou_spread import OUParams
from src.strategies.pair_rules import Direction, ExitReason, ExitRuleParams, entry_direction, evaluate_exit

if TYPE_CHECKING:  # pragma: no cover
    from src.data.daily_fetcher import DailySnapshot

ZScoreMode = Literal["rolling", "ou"]
ExitFrame = Literal["frozen", "rolling"]

MIN_ROLLING_HALF_LIVES: Final[float] = 5.0
ORDERS_PER_SIDE: Final[int] = 2          # one order per leg at entry and again at exit
CALENDAR_DAYS_PER_YEAR: Final[float] = 365.0
_STD_EPSILON: Final[float] = 1e-12

# Entry threshold of the daily research path. Run 1: 2.4, run 2: 2.0, runs 3/4 (26./27.09.2026): 2.4, the value
# of the hourly live engine (src.config.Z_ENTRY); run 5 (27.09.2026, rule change #9): 2.1; since rule change #10
# (27.09.2026, after run 5) back at 2.4. Kept as its own constant so daily research and live can move
# independently - the live Z_ENTRY is 2.4 and was never changed.
DAILY_Z_ENTRY: Final[float] = 2.4

# Per-bar event labels of the signal log
EVENT_ENTRY_SIGNAL: Final[str] = "ENTRY_SIGNAL"
EVENT_ENTRY_FILL: Final[str] = "ENTRY_FILL"
EVENT_EXIT_SIGNAL: Final[str] = "EXIT_SIGNAL"
EVENT_EXIT_FILL: Final[str] = "EXIT_FILL"

PRICE_COLUMNS: Final[tuple[str, ...]] = ("close_dep", "close_hedge", "high_dep", "low_dep", "high_hedge", "low_hedge")


# ---------------------------------------------------------------------------
# Configuration and pair model
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class EngineConfig:
    """Signal, sizing and cost parameters of the daily engine."""

    z_entry: float = DAILY_Z_ENTRY
    z_exit: float = Z_EXIT
    z_stop: float = HARD_STOP_LOSS_Z
    zscore_mode: ZScoreMode = "rolling"
    window_half_lives: float = 10.0
    min_window: int = 20
    exit_frame: ExitFrame = "frozen"
    max_hold_half_lives: float = 2.0
    gross_exposure_eur: float = 10_000.0
    whole_shares: bool = False
    commission_per_order_eur: float = COMMISSION_PER_TRADE
    borrow_fee_bps_pa: float = 50.0
    spread_smoothing_bars: int = 21
    close_open_at_end: bool = True
    tax_model: TransactionTaxModel = DEFAULT_TAX_MODEL

    def __post_init__(self) -> None:
        if not 0.0 < self.z_exit < self.z_entry < self.z_stop:
            raise ValueError(f"Erwartet 0 < z_exit < z_entry < z_stop, erhalten "
                             f"{self.z_exit} / {self.z_entry} / {self.z_stop}.")
        if self.zscore_mode == "rolling" and not self.window_half_lives > MIN_ROLLING_HALF_LIVES:
            raise ValueError(f"Rollierendes Z-Fenster muss > {MIN_ROLLING_HALF_LIVES:.0f}·t½ sein, "
                             f"erhalten {self.window_half_lives}·t½.")
        if self.min_window < 2 or self.max_hold_half_lives <= 0 or self.gross_exposure_eur <= 0:
            raise ValueError("min_window ≥ 2, max_hold_half_lives > 0 und gross_exposure_eur > 0 erforderlich.")
        if self.commission_per_order_eur < 0 or self.borrow_fee_bps_pa < 0 or self.spread_smoothing_bars < 1:
            raise ValueError("Kostenparameter dürfen nicht negativ sein (Glättung ≥ 1 Bar).")


@dataclass(frozen=True, slots=True)
class PairModel:
    """Frozen hedge model of one pair (fitted on the train window)."""

    dependent: str
    hedge_leg: str
    beta: float
    alpha: float
    half_life_days: float
    ou: OUParams | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.beta) and self.beta > 0):
            raise ValueError(f"β muss positiv und endlich sein, erhalten {self.beta}.")
        if not (math.isfinite(self.half_life_days) and self.half_life_days > 0):
            raise ValueError(f"t½ muss positiv und endlich sein, erhalten {self.half_life_days}.")

    @property
    def pair_id(self) -> str:
        """``dependent~hedge`` (regression direction)."""
        return f"{self.dependent}~{self.hedge_leg}"

    @classmethod
    def from_scan_row(cls, row: Mapping[str, Any]) -> PairModel:
        """Build from a scanner pair record (``dependent``, ``hedge_leg``, ``beta``, ``alpha``, ``half_life_days``)."""
        return cls(dependent=str(row["dependent"]), hedge_leg=str(row["hedge_leg"]), beta=float(row["beta"]),
                   alpha=float(row["alpha"]), half_life_days=float(row["half_life_days"]))


def rolling_window_bars(half_life_days: float, config: EngineConfig) -> int:
    """Dynamic z-score window W = max(min_window, ⌈k·t½⌉)."""
    return max(config.min_window, math.ceil(config.window_half_lives * half_life_days))


def max_hold_bars(half_life_days: float, config: EngineConfig) -> int:
    """Time stop in bars: ⌈m·t½⌉ (m = 2 by default), at least one bar."""
    return max(1, math.ceil(config.max_hold_half_lives * half_life_days))


# ---------------------------------------------------------------------------
# Signal series
# ---------------------------------------------------------------------------
def log_spread(close_dep: pd.Series, close_hedge: pd.Series, model: PairModel) -> pd.Series:
    """s_t = ln P_dep - β·ln P_hedge - α with the frozen hedge model."""
    return (np.log(close_dep.astype(float)) - model.beta * np.log(close_hedge.astype(float)) - model.alpha).rename("spread")


def zscore_frame(spread: pd.Series, model: PairModel, config: EngineConfig) -> pd.DataFrame:
    """Columns ``spread``, ``mean``, ``std``, ``z`` (NaN during the warm-up of the rolling window).

    Raises:
        ValueError: OU mode without mean-reverting OU parameters.
    """
    if config.zscore_mode == "ou":
        ou = model.ou
        if ou is None or not ou.is_mean_reverting or not ou.sigma_eq > 0:
            raise ValueError("zscore_mode='ou' braucht mean-revertierende OU-Parameter im PairModel.")
        mean = pd.Series(ou.mu, index=spread.index)
        std = pd.Series(ou.sigma_eq, index=spread.index)
    else:
        window = rolling_window_bars(model.half_life_days, config)
        mean = spread.rolling(window, min_periods=window).mean()
        std = spread.rolling(window, min_periods=window).std()
    z = (spread - mean) / std.where(std > _STD_EPSILON)
    return pd.DataFrame({"spread": spread, "mean": mean, "std": std, "z": z})


def leg_spread_estimates(frame: pd.DataFrame, config: EngineConfig) -> pd.DataFrame:
    """Causal, median-smoothed Corwin-Schultz spread (decimal) per leg, known at each close."""
    out = {}
    for leg in ("dep", "hedge"):
        raw = corwin_schultz_spread_series(frame[f"high_{leg}"], frame[f"low_{leg}"])
        out[f"spread_{leg}"] = raw.rolling(config.spread_smoothing_bars, min_periods=1).median()
    return pd.DataFrame(out, index=frame.index)


# ---------------------------------------------------------------------------
# Sizing and costs
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PositionSize:
    """Signed leg notionals (EUR) and share counts of a β-neutral pair position."""

    direction: Direction
    notional_dep: float
    notional_hedge: float
    shares_dep: float
    shares_hedge: float

    @property
    def gross_exposure(self) -> float:
        return abs(self.notional_dep) + abs(self.notional_hedge)

    @property
    def short_notional(self) -> float:
        """Notional of the short leg (basis of the borrow fee)."""
        return abs(self.notional_hedge) if self.direction == Direction.BUY_PAIR else abs(self.notional_dep)


def size_position(direction: Direction, beta: float, price_dep: float, price_hedge: float,
                  gross_exposure_eur: float, *, whole_shares: bool = False) -> PositionSize:
    """β-neutral sizing: N_dep = G/(1+β), N_hedge = β·G/(1+β); BUY_PAIR = long dependent / short hedge.

    With ``whole_shares`` the share counts are rounded towards zero and the
    notionals recomputed from them (the gross exposure then stays ≤ G).

    Raises:
        ValueError: if β ≤ 0 or a price is not strictly positive.
    """
    if not (math.isfinite(beta) and beta > 0):
        raise ValueError(f"β muss positiv sein, erhalten {beta}.")
    if not (price_dep > 0 and price_hedge > 0):
        raise ValueError(f"Preise müssen positiv sein, erhalten {price_dep} / {price_hedge}.")
    n_dep = gross_exposure_eur / (1.0 + beta)
    n_hedge = beta * gross_exposure_eur / (1.0 + beta)
    sign_dep = 1.0 if direction == Direction.BUY_PAIR else -1.0
    shares_dep, shares_hedge = sign_dep * n_dep / price_dep, -sign_dep * n_hedge / price_hedge
    if whole_shares:
        shares_dep, shares_hedge = float(math.trunc(shares_dep)), float(math.trunc(shares_hedge))
    return PositionSize(direction=direction, notional_dep=shares_dep * price_dep,
                        notional_hedge=shares_hedge * price_hedge, shares_dep=shares_dep, shares_hedge=shares_hedge)


def spread_cost_eur(notional_dep: float, notional_hedge: float, spread_dep: float, spread_hedge: float) -> float:
    """Half-spread paid on each leg for one transaction (entry or exit)."""
    return abs(notional_dep) * spread_dep / 2.0 + abs(notional_hedge) * spread_hedge / 2.0


def borrow_cost_eur(short_notional: float, calendar_days: float, fee_bps_pa: float) -> float:
    """Securities-lending fee on the short leg, pro rata temporis."""
    return short_notional * fee_bps_pa / 1e4 * max(calendar_days, 0.0) / CALENDAR_DAYS_PER_YEAR


def entry_tax_eur(model: PairModel, size: PositionSize, trade_date: pd.Timestamp, taxes: TransactionTaxModel) -> float:
    """Purchase tax at the entry fill: the long leg is bought (the short leg is sold, untaxed)."""
    return (taxes.order_tax_eur(model.dependent, size.notional_dep, trade_date)
            + taxes.order_tax_eur(model.hedge_leg, size.notional_hedge, trade_date))


def exit_tax_eur(model: PairModel, value_dep: float, value_hedge: float, trade_date: pd.Timestamp,
                 taxes: TransactionTaxModel) -> float:
    """Purchase tax at the exit fill: the short leg (negative signed value) is bought back."""
    return (taxes.order_tax_eur(model.dependent, -value_dep, trade_date)
            + taxes.order_tax_eur(model.hedge_leg, -value_hedge, trade_date))


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class _OpenPosition:
    size: PositionSize
    entry_signal_idx: int
    entry_idx: int
    entry_z: float
    frame_mean: float
    frame_std: float
    exit_signal_idx: int | None = None
    exit_reason: ExitReason | None = None
    exit_z: float = float("nan")


@dataclass(slots=True)
class PairSimulation:
    """Trades and per-bar signal log of one pair."""

    model: PairModel
    config: EngineConfig
    trades: pd.DataFrame
    signals: pd.DataFrame


TRADE_COLUMNS: Final[tuple[str, ...]] = (
    "pair", "direction", "entry_signal_date", "entry_date", "exit_signal_date", "exit_date", "reason",
    "bars_held", "calendar_days", "z_entry", "z_exit", "notional_dep", "notional_hedge", "shares_dep",
    "shares_hedge", "price_dep_entry", "price_hedge_entry", "price_dep_exit", "price_hedge_exit", "gross_pnl",
    "spread_cost", "commission", "borrow_cost", "transaction_tax", "net_pnl", "net_return",
)


def validate_pair_frame(frame: pd.DataFrame) -> None:
    """Check the pair frame contract (columns, sorted index, positive closes).

    Raises:
        ValueError: on missing columns, unsorted index or non-positive prices.
    """
    missing = [c for c in PRICE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Spalten fehlen: {missing}")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("Index muss aufsteigend sortiert sein.")
    if (frame[["close_dep", "close_hedge"]] <= 0).any().any():
        raise ValueError("Schlusskurse müssen positiv sein.")


def simulate_pair(frame: pd.DataFrame, model: PairModel, config: EngineConfig | None = None, *,
                  spreads: pd.DataFrame | None = None) -> PairSimulation:
    """Run the signal state machine and book trades with t+1 fills and full costs.

    Args:
        frame: Synchronous trading days of the pair with ``PRICE_COLUMNS``
            (total-return adjusted prices).
        model: Frozen hedge model (β, α, t½ from the train window).
        config: Engine parameters.
        spreads: Optional override of the per-leg spread estimates
            (columns ``spread_dep``, ``spread_hedge`` as decimals); by default
            the smoothed Corwin-Schultz estimate is used.

    Raises:
        ValueError: on missing columns, unsorted index or non-positive prices.
    """
    config = config or EngineConfig()
    validate_pair_frame(frame)
    zf = zscore_frame(log_spread(frame["close_dep"], frame["close_hedge"], model), model, config)
    leg_spreads = (spreads if spreads is not None else leg_spread_estimates(frame, config)).reindex(frame.index)
    # pair_rules is unit-agnostic in time: in the daily engine "holding" is measured in bars (trading days)
    exit_params = ExitRuleParams(z_exit=config.z_exit, hard_stop_z=config.z_stop,
                                 max_holding_hours=float(max_hold_bars(model.half_life_days, config)))

    dates = frame.index
    close_dep = frame["close_dep"].to_numpy(dtype=float)
    close_hedge = frame["close_hedge"].to_numpy(dtype=float)
    spread_arr, mean_arr, std_arr, z_arr = (zf[c].to_numpy(dtype=float) for c in ("spread", "mean", "std", "z"))
    s_dep = leg_spreads["spread_dep"].to_numpy(dtype=float)
    s_hedge = leg_spreads["spread_hedge"].to_numpy(dtype=float)
    n_bars = len(frame)

    events: list[str] = [""] * n_bars
    position_state = np.zeros(n_bars)
    trades: list[dict[str, Any]] = []
    position: _OpenPosition | None = None
    pending_entry: tuple[Direction, int] | None = None
    armed = True

    def add_event(idx: int, label: str) -> None:
        events[idx] = f"{events[idx]} {label}" if events[idx] else label

    def cost_spread_at(idx: int) -> tuple[float, float]:
        """Spread estimate known before a fill at ``idx`` (previous close; own bar for the first bar)."""
        ref = max(idx - 1, 0)
        return (float(np.nan_to_num(s_dep[ref])), float(np.nan_to_num(s_hedge[ref])))

    def book_exit(pos: _OpenPosition, exit_idx: int, reason: ExitReason, exit_signal_idx: int) -> None:
        size = pos.size
        growth_dep = close_dep[exit_idx] / close_dep[pos.entry_idx]
        growth_hedge = close_hedge[exit_idx] / close_hedge[pos.entry_idx]
        gross = size.notional_dep * (growth_dep - 1.0) + size.notional_hedge * (growth_hedge - 1.0)
        entry_sd, entry_sh = cost_spread_at(pos.entry_idx)
        exit_sd, exit_sh = cost_spread_at(exit_idx)
        spread_cost = (spread_cost_eur(size.notional_dep, size.notional_hedge, entry_sd, entry_sh)
                       + spread_cost_eur(size.notional_dep * growth_dep, size.notional_hedge * growth_hedge,
                                         exit_sd, exit_sh))
        commission = 2 * ORDERS_PER_SIDE * config.commission_per_order_eur
        calendar_days = float((dates[exit_idx] - dates[pos.entry_idx]).days)
        borrow = borrow_cost_eur(size.short_notional, calendar_days, config.borrow_fee_bps_pa)
        tax = (entry_tax_eur(model, size, dates[pos.entry_idx], config.tax_model)
               + exit_tax_eur(model, size.notional_dep * growth_dep, size.notional_hedge * growth_hedge,
                              dates[exit_idx], config.tax_model))
        net = gross - spread_cost - commission - borrow - tax
        trades.append({
            "pair": model.pair_id, "direction": size.direction.value,
            "entry_signal_date": dates[pos.entry_signal_idx], "entry_date": dates[pos.entry_idx],
            "exit_signal_date": dates[exit_signal_idx], "exit_date": dates[exit_idx], "reason": reason.value,
            "bars_held": exit_idx - pos.entry_idx, "calendar_days": calendar_days,
            "z_entry": pos.entry_z, "z_exit": pos.exit_z,
            "notional_dep": size.notional_dep, "notional_hedge": size.notional_hedge,
            "shares_dep": size.shares_dep, "shares_hedge": size.shares_hedge,
            "price_dep_entry": close_dep[pos.entry_idx], "price_hedge_entry": close_hedge[pos.entry_idx],
            "price_dep_exit": close_dep[exit_idx], "price_hedge_exit": close_hedge[exit_idx],
            "gross_pnl": gross, "spread_cost": spread_cost, "commission": commission, "borrow_cost": borrow,
            "transaction_tax": tax,
            "net_pnl": net, "net_return": net / size.gross_exposure if size.gross_exposure > 0 else float("nan"),
        })
        add_event(exit_idx, f"{EVENT_EXIT_FILL}:{reason.value}")

    for i in range(n_bars):
        # 1) fills scheduled by yesterday's signals (close of bar i)
        if position is not None and position.exit_signal_idx is not None and position.exit_signal_idx == i - 1:
            book_exit(position, i, position.exit_reason or ExitReason.END_OF_DATA, position.exit_signal_idx)
            position = None
        if pending_entry is not None and pending_entry[1] == i - 1:
            direction, signal_idx = pending_entry
            size = size_position(direction, model.beta, close_dep[i], close_hedge[i], config.gross_exposure_eur,
                                 whole_shares=config.whole_shares)
            position = _OpenPosition(size=size, entry_signal_idx=signal_idx, entry_idx=i, entry_z=z_arr[signal_idx],
                                     frame_mean=mean_arr[signal_idx], frame_std=std_arr[signal_idx])
            add_event(i, f"{EVENT_ENTRY_FILL}:{direction.value}")
            pending_entry = None

        z = z_arr[i]
        if math.isfinite(z) and abs(z) < config.z_entry:
            armed = True

        # 2) signals at the close of bar i (filled at i+1)
        if position is not None and position.exit_signal_idx is None and i > position.entry_idx:
            if config.exit_frame == "frozen":
                z_ref = (spread_arr[i] - position.frame_mean) / position.frame_std
            else:
                z_ref = z
            if math.isfinite(z_ref):
                reason = evaluate_exit(position.size.direction, z_ref, position.entry_z,
                                       float(i - position.entry_idx), exit_params)
                if reason is not None:
                    position.exit_signal_idx, position.exit_reason, position.exit_z = i, reason, z_ref
                    add_event(i, f"{EVENT_EXIT_SIGNAL}:{reason.value}")
                    armed = False
        elif position is None and pending_entry is None and armed and i < n_bars - 2:
            # (an entry filled on the very last bar could not be held for a single bar)
            direction = entry_direction(z, config.z_entry, max_entry_abs_z=config.z_stop)
            if direction is not None:
                pending_entry = (direction, i)
                armed = False
                add_event(i, f"{EVENT_ENTRY_SIGNAL}:{direction.value}")

        if position is not None:
            position_state[i] = 1.0 if position.size.direction == Direction.BUY_PAIR else -1.0

    # 3) end of data: liquidate what is still open at the last close (no t+1 bar exists)
    if position is not None and config.close_open_at_end:
        last = n_bars - 1
        if position.exit_signal_idx is None:
            position.exit_z = (float((spread_arr[last] - position.frame_mean) / position.frame_std)
                               if config.exit_frame == "frozen" else float(z_arr[last]))
        book_exit(position, last, ExitReason.END_OF_DATA, last)
        position_state[last] = 0.0

    signals = zf.assign(position=position_state, event=events)
    trade_frame = pd.DataFrame(trades, columns=list(TRADE_COLUMNS))
    return PairSimulation(model=model, config=config, trades=trade_frame, signals=signals)


def pair_frame_from_snapshot(snapshot: DailySnapshot, model: PairModel, start: pd.Timestamp | None = None,
                             end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Synchronous trading days of a pair from a :class:`~src.data.daily_fetcher.DailySnapshot`.

    Raises:
        KeyError: if a leg is not in the snapshot.
    """
    live = snapshot.live()
    for ticker in (model.dependent, model.hedge_leg):
        if ticker not in live.columns:
            raise KeyError(f"{ticker} nicht im Snapshot.")
    both = live[model.dependent] & live[model.hedge_leg]
    close, high, low = snapshot.wide("close"), snapshot.wide("high"), snapshot.wide("low")
    frame = pd.DataFrame({
        "close_dep": close[model.dependent], "close_hedge": close[model.hedge_leg],
        "high_dep": high[model.dependent], "low_dep": low[model.dependent],
        "high_hedge": high[model.hedge_leg], "low_hedge": low[model.hedge_leg],
    })[both]
    if start is not None:
        frame = frame[frame.index >= pd.Timestamp(start)]
    if end is not None:
        frame = frame[frame.index <= pd.Timestamp(end)]
    return frame
