"""Module 6 - backtest evaluator for macro spread signals: synthetic TTF / JKM market, spread P&L, Sharpe, drawdown,
hit rate and the Deflated Sharpe Ratio (Bailey & López de Prado 2014).

Branch ``feature/macro-pivot-engine`` (DOCUMENTATION.md §4w). **Evaluation of synthetic data - not a registered
trial.** ``data/dsr_trial_log.json`` is never read or written (AST guard in ``tests/test_analytics.py``); the number of
trials N is an explicit input, so a synthetic dry run cannot inflate the N of the real forward test.

DSR mathematics (single source of truth: :mod:`src.research.dsr_calculator`, :mod:`src.research.performance`)
----------------------------------------------------------------------------------------------------------------
Per-period Sharpe SR^ = mean / std (ddof 1) of the daily mark-to-market returns, T observations, sample skewness γ3
and Pearson kurtosis γ4 (``scipy.stats.skew`` / ``scipy.stats.kurtosis(fisher=False)``, bias-corrected)::

    σ(SR^) = √((1 − γ3·SR^ + (γ4 − 1)/4 · SR^²) / (T − 1))                       (Mertens 2002, non-normal returns)
    SR0    = √V[SR_n] · ((1 − γ_E) · Φ⁻¹(1 − 1/N) + γ_E · Φ⁻¹(1 − 1/(N·e)))      (expected max of N null trials)
    PSR(SR*) = Φ((SR^ − SR*) / σ(SR^)),     DSR = PSR(SR0)
    MinTRL(SR*) = 1 + (1 − γ3·SR^ + (γ4 − 1)/4 · SR^²) · (Φ⁻¹(α) / (SR^ − SR*))²   (observations for PSR ≥ α)

V[SR_n] defaults to the null estimation variance 1/(T − 1). Negative skew and fat tails widen σ(SR^) for SR^ > 0 and
lower the DSR - a sparse event strategy (mostly flat days, a few large ones) is penalised exactly for that shape.

Synthetic market (:func:`simulate_gas_market`)
----------------------------------------------
Hourly bars 07:00-16:00 UTC on weekdays (ICE Endex trading day, 10 bars), correlated log random walks for TTF M1 and
JKM (σ 55 % p.a., ρ 0.75; JKM in EUR/MWh-equivalent, FX and unit conversion not modelled), TTF M+1 = M1 · exp(c) with an
Ornstein-Uhlenbeck log calendar spread c (mean +3 % contango, half-life 10 days, sd 2.5 % → occasional backwardation).
**Forced reaction:** after the event time of every injected pivot (the generator's ground truth, never a detection)
the whole TTF curve (M1 and M+1, not JKM) drifts linearly by ``pivot_drift_total`` (−8 %) over 72 h calendar time and
stays there - the market reacts to the physical event, the signal arrives after the detector's latency. Floating
storage gets no injected reaction: its spread (SELL M1 / BUY M+1) is a built-in negative control. Daily settlements
(16:00 bar, published 16:30 UTC) become the ``CalendarSpreadQuote`` stream of the detector.

Trade accounting (:class:`BacktestEvaluator`)
---------------------------------------------
Legs of a spread are grouped by ``event_ref``; risk-gated spreads are not traded (counted). Entry at the first bar
strictly after the signal timestamp, exit at the first bar ≥ entry + ``holding_h`` (72 h) or the last bar. Per leg a
fixed notional (50 % of capital), costs per side in bps of the leg notional (TTF 1.5, JKM 7.5 - JKM swaps are far less
liquid), at most 3 concurrent spreads (higher confidence first at equal times). Daily mark-to-market at the last bar
of each trading day; Σ daily P&L = Σ net trade P&L. Hit rate = share of trades with net P&L > 0; max drawdown on the
additive equity path (:func:`src.research.performance.max_drawdown`).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.stats as st
from scipy.signal import lfilter

from src.config import TRADING_DAYS_PER_YEAR
from src.macro.pivot_detector import CalendarSpreadQuote
from src.research.dsr_calculator import calculate_dsr, expected_max_sharpe, sharpe_estimation_std
from src.research.performance import annualized_sharpe, max_drawdown, return_moments
from src.signals.event_engine import (
    BUY,
    INSTRUMENT_JKM,
    INSTRUMENT_TTF,
    INSTRUMENT_TTF_NEXT_MONTH,
    SELL,
    TradeSignal,
)

FloatArray = npt.NDArray[np.float64]

MARKET_SIM_VERSION: Final[str] = "synthetic-gas-market-v1-2026-10-03"
EVALUATOR_VERSION: Final[str] = "macro-dsr-evaluator-v1-2026-10-03"
BARS_PER_DAY: Final[int] = 10
DEFAULT_CONFIDENCE: Final[float] = 0.95
SKIP_GATED: Final[str] = "risk_gated"
SKIP_CAPACITY: Final[str] = "capacity"
SKIP_NO_PRICE: Final[str] = "no_price_after_signal"
_EPOCH: Final[pd.Timestamp] = pd.Timestamp("1970-01-01", tz="UTC")


class EvaluatorInputError(ValueError):
    """Malformed evaluator input: inconsistent spread legs, unknown instrument, invalid price frame or parameter."""


# ---------------------------------------------------------------------------------------------------------------------
# Deflated Sharpe Ratio
# ---------------------------------------------------------------------------------------------------------------------
def probabilistic_sharpe_ratio(sharpe_per_period: float, benchmark_per_period: float, n_observations: int,
                               skewness: float = 0.0, kurtosis: float = 3.0) -> float:
    """PSR = Φ((SR^ − SR*) / σ(SR^)) with the non-normal standard error (Pearson kurtosis, 3 = normal).

    Raises:
        ValueError: fewer than 2 observations.
    """
    sigma = sharpe_estimation_std(sharpe_per_period, n_observations, skewness, kurtosis)
    return float(st.norm.cdf((sharpe_per_period - benchmark_per_period) / sigma))


def min_track_record_length(sharpe_per_period: float, benchmark_per_period: float, skewness: float = 0.0,
                            kurtosis: float = 3.0, confidence: float = DEFAULT_CONFIDENCE) -> float:
    """Observations needed for PSR(benchmark) ≥ ``confidence`` at the observed moments; ∞ if SR^ ≤ SR*.

    Raises:
        ValueError: confidence outside (0.5, 1).
    """
    if not 0.5 < confidence < 1.0:
        raise ValueError(f"confidence {confidence} ∉ (0.5, 1).")
    edge = sharpe_per_period - benchmark_per_period
    if edge <= 0:
        return math.inf
    term = 1.0 - skewness * sharpe_per_period + (kurtosis - 1.0) / 4.0 * sharpe_per_period ** 2
    if term <= 0:
        term = 1.0 + 0.5 * sharpe_per_period ** 2          # same fallback as sharpe_estimation_std
    return float(1.0 + term * (st.norm.ppf(confidence) / edge) ** 2)


@dataclass(frozen=True, slots=True)
class DeflatedSharpe:
    """Sharpe and its deflation for one return series (all per-period values in the series' own unit)."""

    n_observations: int
    sharpe_annualized: float
    sharpe_per_period: float
    skewness: float
    kurtosis: float
    n_trials: int
    trial_sr_variance: float
    expected_max_sharpe_annualized: float
    sharpe_std_per_period: float
    z_score: float
    dsr: float
    psr_zero: float
    min_track_record_obs: float
    degenerate: bool

    @property
    def passes(self) -> bool:
        """DSR ≥ 95 % (the gate the registered trials used)."""
        return self.dsr >= DEFAULT_CONFIDENCE


def deflated_sharpe(returns: npt.ArrayLike | pd.Series, *, n_trials: int,
                    periods_per_year: int = TRADING_DAYS_PER_YEAR,
                    trial_sr_variance: float | None = None) -> DeflatedSharpe:
    """DSR of a periodic return series (delegates the arithmetic to :mod:`src.research.dsr_calculator`).

    Args:
        returns: periodic (daily) returns, flat periods included as 0.
        n_trials: N - every configuration evaluated on the same data, including this one (≥ 1).
        periods_per_year: annualisation factor of the series.
        trial_sr_variance: V[SR_n] per period; None → null estimation variance 1/(T − 1).

    Raises:
        EvaluatorInputError: fewer than 2 observations, non-finite returns, N < 1, negative variance.
    """
    series = pd.Series(np.asarray(returns, dtype=np.float64))
    if series.size < 2:
        raise EvaluatorInputError(f"DSR braucht ≥ 2 Beobachtungen, nicht {series.size}.")
    if not bool(np.all(np.isfinite(series.to_numpy()))):
        raise EvaluatorInputError("Renditen enthalten nicht endliche Werte.")
    if n_trials < 1:
        raise EvaluatorInputError(f"n_trials {n_trials} < 1.")
    if trial_sr_variance is not None and not (math.isfinite(trial_sr_variance) and trial_sr_variance >= 0):
        raise EvaluatorInputError(f"trial_sr_variance {trial_sr_variance} ungültig.")
    t = int(series.size)
    sharpe_ann = annualized_sharpe(series, periods_per_year)
    sharpe = sharpe_ann / math.sqrt(periods_per_year)
    skewness, kurt = return_moments(series)
    variance = trial_sr_variance if trial_sr_variance is not None else 1.0 / (t - 1)
    sr0_ann, z_value, dsr = calculate_dsr(sharpe_ann, n_trials, t, skewness, kurt, periods_per_year=periods_per_year,
                                          trial_sr_variance=variance)
    sigma = sharpe_estimation_std(sharpe, t, skewness, kurt)
    return DeflatedSharpe(
        n_observations=t, sharpe_annualized=sharpe_ann, sharpe_per_period=sharpe, skewness=skewness,
        kurtosis=kurt, n_trials=n_trials, trial_sr_variance=variance, expected_max_sharpe_annualized=sr0_ann,
        sharpe_std_per_period=sigma, z_score=z_value, dsr=dsr,
        psr_zero=probabilistic_sharpe_ratio(sharpe, 0.0, t, skewness, kurt),
        min_track_record_obs=min_track_record_length(sharpe, 0.0, skewness, kurt),
        degenerate=float(series.std(ddof=1)) == 0.0)


def expected_max_sharpe_annualized(n_trials: int, trial_sr_variance: float,
                                   periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """SR0 in annual units (``trial_sr_variance`` per period)."""
    return expected_max_sharpe(n_trials, trial_sr_variance) * math.sqrt(periods_per_year)


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic market
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MarketSimSpec:
    """Synthetic TTF M1 / M+1 and JKM paths (module docstring); ``pivot_drift_total`` = forced log move per pivot."""

    version: str = MARKET_SIM_VERSION
    seed: int = 20_261_003
    ttf_start_eur_mwh: float = 35.0
    jkm_start_eur_mwh: float = 38.0
    annual_vol: float = 0.55
    jkm_ttf_correlation: float = 0.75
    calendar_mean: float = 0.03
    calendar_sd: float = 0.025
    calendar_half_life_days: float = 10.0
    pivot_drift_total: float = -0.08
    pivot_drift_hours: float = 72.0
    first_bar_hour_utc: int = 7
    settlement_hour_utc: int = 16
    publication_delay_min: int = 30

    def __post_init__(self) -> None:
        if min(self.ttf_start_eur_mwh, self.jkm_start_eur_mwh, self.annual_vol, self.calendar_half_life_days,
               self.pivot_drift_hours) <= 0:
            raise EvaluatorInputError("Startpreise, Volatilität, Halbwertszeit und Driftdauer müssen > 0 sein.")
        if not -1.0 < self.jkm_ttf_correlation < 1.0 or self.calendar_sd < 0:
            raise EvaluatorInputError("Korrelation in (−1, 1), calendar_sd ≥ 0 verlangt.")
        if not math.isfinite(self.pivot_drift_total) or abs(self.pivot_drift_total) >= 1.0:
            raise EvaluatorInputError("pivot_drift_total muss endlich und |·| < 1 sein (Log-Bewegung).")
        if self.settlement_hour_utc != self.first_bar_hour_utc + BARS_PER_DAY - 1:
            raise EvaluatorInputError("Settlement = letzter Bar des Handelstags verlangt.")
        if not 0 <= self.publication_delay_min < 60:
            raise EvaluatorInputError("publication_delay_min in [0, 60).")


@dataclass(frozen=True, slots=True)
class SyntheticMarket:
    """Bar prices (index = bar time UTC, one column per instrument) and the published TTF curve."""

    spec: MarketSimSpec
    prices: pd.DataFrame
    curve: tuple[CalendarSpreadQuote, ...]
    pivot_times: tuple[pd.Timestamp, ...]

    @property
    def calendar_log_spread(self) -> pd.Series:
        ratio = (self.prices[INSTRUMENT_TTF_NEXT_MONTH] / self.prices[INSTRUMENT_TTF]).to_numpy(dtype=np.float64)
        return pd.Series(np.log(ratio), index=self.prices.index, name="calendar_log_spread")


def trading_bars(start: pd.Timestamp, end: pd.Timestamp, spec: MarketSimSpec = MarketSimSpec()) -> pd.DatetimeIndex:
    """Hourly bar times on weekdays, ``BARS_PER_DAY`` bars from ``first_bar_hour_utc``, inside [start, end)."""
    days = pd.date_range(start.tz_convert("UTC").normalize(), end.tz_convert("UTC").normalize(), freq="D", tz="UTC")
    days = days[days.dayofweek < 5]
    offsets = pd.to_timedelta(np.arange(spec.first_bar_hour_utc, spec.first_bar_hour_utc + BARS_PER_DAY), unit="h")
    bars = pd.DatetimeIndex((days.values[:, None] + offsets.values[None, :]).ravel(), tz="UTC")
    return bars[(bars >= start) & (bars < end)]


def pivot_drift(bars: pd.DatetimeIndex, pivot_times: Sequence[pd.Timestamp], total: float,
                hours: float) -> FloatArray:
    """Σ over pivots of ``total`` · clip((t − t_pivot) / hours, 0, 1) - the forced log move at every bar."""
    out: FloatArray = np.zeros(len(bars), dtype=np.float64)
    t = (bars - _EPOCH).total_seconds().to_numpy(dtype=np.float64)
    for pivot in pivot_times:
        out += total * np.clip((t - pivot.timestamp()) / (hours * 3600.0), 0.0, 1.0)
    return out


def simulate_gas_market(start: pd.Timestamp, end: pd.Timestamp, pivot_times: Sequence[pd.Timestamp], *,
                        spec: MarketSimSpec = MarketSimSpec()) -> SyntheticMarket:
    """Synthetic market over [start, end) (module docstring). Deterministic for a given spec and pivot list.

    Raises:
        EvaluatorInputError: naive timestamps or an empty bar grid.
    """
    for ts in (start, end, *pivot_times):
        if ts.tzinfo is None:
            raise EvaluatorInputError(f"Zeitstempel {ts} ohne Zeitzone.")
    bars = trading_bars(start, end, spec)
    n = len(bars)
    if n < 2:
        raise EvaluatorInputError("Weniger als 2 Handels-Bars im Fenster.")
    rng = np.random.default_rng([spec.seed, 7])
    shocks = rng.standard_normal((3, n))
    sigma = spec.annual_vol / math.sqrt(TRADING_DAYS_PER_YEAR * BARS_PER_DAY)
    rho = spec.jkm_ttf_correlation
    ttf = math.log(spec.ttf_start_eur_mwh) + np.concatenate([[0.0], np.cumsum(sigma * shocks[0, 1:])])
    jkm = math.log(spec.jkm_start_eur_mwh) + np.concatenate(
        [[0.0], np.cumsum(sigma * (rho * shocks[0, 1:] + math.sqrt(1.0 - rho * rho) * shocks[1, 1:]))])
    phi = 0.5 ** (1.0 / (spec.calendar_half_life_days * BARS_PER_DAY))
    innovations = spec.calendar_sd * math.sqrt(1.0 - phi * phi) * shocks[2]
    innovations[0] = 0.0                                                   # start at the long-run mean
    calendar = spec.calendar_mean + np.asarray(lfilter([1.0], [1.0, -phi], innovations), dtype=np.float64)
    drift = pivot_drift(bars, pivot_times, spec.pivot_drift_total, spec.pivot_drift_hours)
    prices = pd.DataFrame({INSTRUMENT_TTF: np.exp(ttf + drift), INSTRUMENT_TTF_NEXT_MONTH: np.exp(ttf + drift + calendar),
                           INSTRUMENT_JKM: np.exp(jkm)}, index=bars)
    settled = bars.hour == spec.settlement_hour_utc
    delay = pd.Timedelta(minutes=spec.publication_delay_min)
    prompt = prices[INSTRUMENT_TTF].to_numpy(dtype=np.float64)[settled]
    second = prices[INSTRUMENT_TTF_NEXT_MONTH].to_numpy(dtype=np.float64)[settled]
    curve = tuple(CalendarSpreadQuote(ts + delay, float(p1), float(p2), f"synthetic:{spec.version}")
                  for ts, p1, p2 in zip(bars[settled], prompt, second, strict=True))
    return SyntheticMarket(spec, prices, curve, tuple(sorted(pivot_times)))


# ---------------------------------------------------------------------------------------------------------------------
# Spread accounting
# ---------------------------------------------------------------------------------------------------------------------
DEFAULT_COSTS_BPS: Final[tuple[tuple[str, float], ...]] = (
    (INSTRUMENT_TTF, 1.5), (INSTRUMENT_TTF_NEXT_MONTH, 1.5), (INSTRUMENT_JKM, 7.5))


@dataclass(frozen=True, slots=True)
class EvaluatorSpec:
    """Trade accounting constants (module docstring)."""

    version: str = EVALUATOR_VERSION
    holding_h: float = 72.0
    leg_notional: float = 0.5
    cost_bps_per_side: tuple[tuple[str, float], ...] = DEFAULT_COSTS_BPS
    max_concurrent: int = 3
    include_gated: bool = False
    periods_per_year: int = TRADING_DAYS_PER_YEAR

    def __post_init__(self) -> None:
        if not (math.isfinite(self.holding_h) and self.holding_h > 0):
            raise EvaluatorInputError("holding_h muss > 0 sein.")
        if not (0 < self.leg_notional <= 1.0):
            raise EvaluatorInputError("leg_notional in (0, 1] (Anteil des Kapitals je Leg).")
        if any(not (math.isfinite(c) and c >= 0) for _, c in self.cost_bps_per_side):
            raise EvaluatorInputError("Kosten müssen endlich und ≥ 0 sein.")
        if self.max_concurrent < 1 or self.periods_per_year < 1:
            raise EvaluatorInputError("max_concurrent ≥ 1 und periods_per_year ≥ 1 verlangt.")

    def cost_bps(self, instrument: str) -> float:
        costs = dict(self.cost_bps_per_side)
        if instrument not in costs:
            raise EvaluatorInputError(f"Keine Kostenannahme für {instrument}.")
        return costs[instrument]

    def with_cost_multiplier(self, factor: float) -> EvaluatorSpec:
        return replace(self, cost_bps_per_side=tuple((i, c * factor) for i, c in self.cost_bps_per_side))


@dataclass(frozen=True, slots=True)
class Spread:
    """The legs of one spread signal (grouped by ``event_ref``)."""

    ref: str
    timestamp: pd.Timestamp
    trigger: str
    confidence: float
    gated: bool
    legs: tuple[tuple[int, str], ...]           # (+1 BUY / −1 SELL, instrument)


def group_spreads(signals: Iterable[TradeSignal]) -> list[Spread]:
    """Legs → spreads in order of first appearance.

    Raises:
        EvaluatorInputError: a leg without ``event_ref``, a NEUTRAL leg, inconsistent legs or < 2 legs.
    """
    groups: OrderedDict[str, list[TradeSignal]] = OrderedDict()
    for signal in signals:
        if not isinstance(signal, TradeSignal):
            raise EvaluatorInputError(f"TradeSignal erwartet, nicht {type(signal).__name__}.")
        if signal.event_ref is None:
            raise EvaluatorInputError(f"Leg {signal.signal_id} ohne event_ref - kein Spread zuordenbar.")
        groups.setdefault(signal.event_ref, []).append(signal)
    spreads: list[Spread] = []
    for ref, legs in groups.items():
        first = legs[0]
        if len(legs) < 2:
            raise EvaluatorInputError(f"Spread {ref}: nur {len(legs)} Leg.")
        if any((leg.timestamp, leg.trigger_source, leg.risk_gated) != (first.timestamp, first.trigger_source,
                                                                       first.risk_gated) for leg in legs):
            raise EvaluatorInputError(f"Spread {ref}: Legs mit abweichender Zeit / Quelle / Gate.")
        sides: list[tuple[int, str]] = []
        for leg in legs:
            if leg.action not in (BUY, SELL):
                raise EvaluatorInputError(f"Spread {ref}: Leg-Aktion {leg.action!r} nicht handelbar.")
            sides.append((1 if leg.action == BUY else -1, leg.target_instrument))
        if len({i for _, i in sides}) != len(sides):
            raise EvaluatorInputError(f"Spread {ref}: Instrument doppelt.")
        spreads.append(Spread(ref, pd.Timestamp(first.timestamp).tz_convert("UTC"), first.trigger_source,
                              float(first.confidence_score), first.risk_gated, tuple(sides)))
    return spreads


@dataclass(frozen=True, slots=True)
class TradeResult:
    """One executed spread (returns as fractions of capital)."""

    ref: str
    trigger: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    truncated: bool
    legs: tuple[tuple[int, str, float, float], ...]      # (side, instrument, entry price, exit price)
    gross_return: float
    cost: float

    @property
    def net_return(self) -> float:
        return self.gross_return - self.cost


@dataclass(frozen=True, slots=True)
class TriggerStats:
    trades: int
    hit_rate: float
    mean_net_bps: float
    total_net_return: float
    sharpe_annualized: float


@dataclass(frozen=True, slots=True)
class BacktestReport:
    """Everything one evaluation produced."""

    spec: EvaluatorSpec
    trades: tuple[TradeResult, ...]
    skipped: Mapping[str, int]
    daily_returns: pd.Series
    sharpe_annualized: float
    max_drawdown: float
    hit_rate: float
    total_net_return: float
    deflated: DeflatedSharpe
    by_trigger: Mapping[str, TriggerStats] = field(default_factory=dict)

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    def summary(self) -> dict[str, object]:
        """Flat JSON-friendly summary (for logs / reports)."""
        return {"trades": self.n_trades, "skipped": dict(self.skipped), "sharpe_annualized": self.sharpe_annualized,
                "max_drawdown": self.max_drawdown, "hit_rate": self.hit_rate,
                "total_net_return": self.total_net_return, "dsr": asdict(self.deflated),
                "by_trigger": {k: asdict(v) for k, v in self.by_trigger.items()}}


class BacktestEvaluator:
    """Spread signals × bar prices → trades, daily mark-to-market returns and the DSR metrics.

    Args:
        prices: bar prices, tz-aware UTC ``DatetimeIndex`` (strictly increasing), one positive column per instrument.
        n_trials: N for the DSR (no default - the caller states how many configurations touched the data).
        spec: accounting constants.
        trial_sr_variance: V[SR_n] per period (None → 1/(T − 1)).

    Raises:
        EvaluatorInputError: invalid price frame or N.
    """

    def __init__(self, prices: pd.DataFrame, *, n_trials: int, spec: EvaluatorSpec = EvaluatorSpec(),
                 trial_sr_variance: float | None = None) -> None:
        if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.tz is None:
            raise EvaluatorInputError("Preise brauchen einen tz-aware DatetimeIndex.")
        if len(prices) < 2 or not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
            raise EvaluatorInputError("Preis-Index muss streng steigend sein und ≥ 2 Bars haben.")
        values = prices.to_numpy(dtype=np.float64)
        if not bool(np.all(np.isfinite(values))) or bool(np.any(values <= 0)):
            raise EvaluatorInputError("Preise müssen endlich und > 0 sein.")
        if n_trials < 1:
            raise EvaluatorInputError(f"n_trials {n_trials} < 1.")
        self.prices = prices.tz_convert("UTC") if str(prices.index.tz) != "UTC" else prices
        self.spec = spec
        self.n_trials = n_trials
        self.trial_sr_variance = trial_sr_variance
        self._times = pd.DatetimeIndex(self.prices.index)
        self._values: dict[str, FloatArray] = {str(c): self.prices[c].to_numpy(dtype=np.float64)
                                               for c in self.prices.columns}
        self._days = self._times.normalize()
        self._day_index = pd.DatetimeIndex(self._days.unique())

    # -- trades ------------------------------------------------------------------------------------------------------
    def _trade(self, spread: Spread) -> TradeResult | str:
        for _, instrument in spread.legs:
            if instrument not in self._values:
                raise EvaluatorInputError(f"Spread {spread.ref}: keine Preise für {instrument}.")
            self.spec.cost_bps(instrument)
        entry = int(self._times.searchsorted(spread.timestamp, side="right"))
        if entry >= len(self._times):
            return SKIP_NO_PRICE
        target = self._times[entry] + pd.Timedelta(hours=self.spec.holding_h)
        exit_ = int(self._times.searchsorted(target, side="left"))
        truncated = exit_ >= len(self._times)
        exit_ = min(exit_, len(self._times) - 1)
        notional = self.spec.leg_notional
        legs: list[tuple[int, str, float, float]] = []
        gross = cost = 0.0
        for side, instrument in spread.legs:
            p0 = float(self._values[instrument][entry])
            p1 = float(self._values[instrument][exit_])
            legs.append((side, instrument, p0, p1))
            gross += side * notional * (p1 / p0 - 1.0)
            cost += 2.0 * notional * self.spec.cost_bps(instrument) / 1e4
        return TradeResult(spread.ref, spread.trigger, spread.timestamp, self._times[entry], self._times[exit_],
                           truncated, tuple(legs), gross, cost)

    def _daily_pnl(self, trade: TradeResult) -> FloatArray:
        """Mark-to-market P&L of one trade per trading day (entry cost on the entry day, exit cost on the exit day)."""
        entry = int(self._times.searchsorted(trade.entry_time))
        exit_ = int(self._times.searchsorted(trade.exit_time))
        value = np.zeros(exit_ - entry + 1)
        for side, instrument, p0, _ in trade.legs:
            path = self._values[instrument][entry:exit_ + 1]
            value += side * self.spec.leg_notional * (path / p0 - 1.0)
        half_cost = trade.cost / 2.0
        value -= half_cost
        value[-1] -= half_cost
        bar_days = self._days[entry:exit_ + 1]
        closes = np.flatnonzero(np.append(bar_days[1:] != bar_days[:-1], True))
        day_values = value[closes]
        pnl = np.diff(np.concatenate([[0.0], day_values]))
        out: FloatArray = np.zeros(len(self._day_index))
        positions = self._day_index.get_indexer(pd.DatetimeIndex(bar_days[closes]))
        out[positions] = pnl
        return out

    # -- evaluation --------------------------------------------------------------------------------------------------
    def evaluate(self, signals: Iterable[TradeSignal]) -> BacktestReport:
        """Trade every admissible spread and compute the metrics.

        Raises:
            EvaluatorInputError: inconsistent legs or an instrument without prices / cost assumption.
        """
        spreads = sorted(group_spreads(signals), key=lambda s: (s.timestamp, -s.confidence, s.ref))
        skipped = {SKIP_GATED: 0, SKIP_CAPACITY: 0, SKIP_NO_PRICE: 0}
        trades: list[TradeResult] = []
        for spread in spreads:
            if spread.gated and not self.spec.include_gated:
                skipped[SKIP_GATED] += 1
                continue
            outcome = self._trade(spread)
            if isinstance(outcome, str):
                skipped[outcome] += 1
                continue
            open_trades = sum(1 for t in trades if t.entry_time <= outcome.entry_time < t.exit_time)
            if open_trades >= self.spec.max_concurrent:
                skipped[SKIP_CAPACITY] += 1
                continue
            trades.append(outcome)
        daily = self._returns(trades)
        by_trigger = {trigger: self._trigger_stats([t for t in trades if t.trigger == trigger])
                      for trigger in sorted({t.trigger for t in trades})}
        hit = float(np.mean([t.net_return > 0 for t in trades])) if trades else 0.0
        return BacktestReport(
            spec=self.spec, trades=tuple(trades), skipped=skipped, daily_returns=daily,
            sharpe_annualized=annualized_sharpe(daily, self.spec.periods_per_year), max_drawdown=max_drawdown(daily),
            hit_rate=hit, total_net_return=float(sum(t.net_return for t in trades)),
            deflated=deflated_sharpe(daily, n_trials=self.n_trials, periods_per_year=self.spec.periods_per_year,
                                     trial_sr_variance=self.trial_sr_variance),
            by_trigger=by_trigger)

    def _returns(self, trades: Sequence[TradeResult]) -> pd.Series:
        total: FloatArray = np.zeros(len(self._day_index))
        for trade in trades:
            total += self._daily_pnl(trade)
        return pd.Series(total, index=self._day_index, name="daily_return")

    def _trigger_stats(self, trades: Sequence[TradeResult]) -> TriggerStats:
        daily = self._returns(trades)
        net = [t.net_return for t in trades]
        return TriggerStats(trades=len(trades), hit_rate=float(np.mean([r > 0 for r in net])),
                            mean_net_bps=float(np.mean(net) * 1e4), total_net_return=float(sum(net)),
                            sharpe_annualized=annualized_sharpe(daily, self.spec.periods_per_year))


# ---------------------------------------------------------------------------------------------------------------------
# Power analysis (resampled price paths, fixed signals)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PowerPoint:
    """Share of resampled market paths on which the fixed signal set passes the DSR gate at one injected drift."""

    pivot_drift_total: float
    paths: int
    pass_rate: float
    median_dsr: float
    median_sharpe: float


def power_curve(signals: Sequence[TradeSignal], start: pd.Timestamp, end: pd.Timestamp,
                pivot_times: Sequence[pd.Timestamp], *, drifts: Sequence[float], paths: int, n_trials: int,
                market: MarketSimSpec = MarketSimSpec(), spec: EvaluatorSpec = EvaluatorSpec(),
                trial_sr_variance: float | None = None) -> tuple[PowerPoint, ...]:
    """P(DSR ≥ 95 %) per forced drift over ``paths`` independent price paths (seeds ``market.seed + k``).

    The signals stay fixed (detection does not depend on prices except the contango sign of the floating rule) - a
    planning tool for the size of effect a 6-month forward test with this event count can detect at N trials.

    Raises:
        EvaluatorInputError: ``paths`` < 1 or invalid inputs of the evaluator.
    """
    if paths < 1:
        raise EvaluatorInputError("paths ≥ 1 verlangt.")
    out: list[PowerPoint] = []
    for drift in drifts:
        dsrs: list[float] = []
        sharpes: list[float] = []
        for k in range(paths):
            sim = simulate_gas_market(start, end, pivot_times,
                                      spec=replace(market, seed=market.seed + k, pivot_drift_total=drift))
            report = BacktestEvaluator(sim.prices, n_trials=n_trials, spec=spec,
                                       trial_sr_variance=trial_sr_variance).evaluate(signals)
            dsrs.append(report.deflated.dsr)
            sharpes.append(report.sharpe_annualized)
        out.append(PowerPoint(drift, paths, float(np.mean(np.array(dsrs) >= DEFAULT_CONFIDENCE)),
                              float(np.median(dsrs)), float(np.median(sharpes))))
    return tuple(out)


__all__ = [
    "BacktestEvaluator", "BacktestReport", "DeflatedSharpe", "EvaluatorInputError", "EvaluatorSpec", "MarketSimSpec",
    "PowerPoint", "Spread", "SyntheticMarket", "TradeResult", "TriggerStats", "deflated_sharpe",
    "expected_max_sharpe_annualized", "group_spreads", "min_track_record_length", "pivot_drift", "power_curve",
    "probabilistic_sharpe_ratio", "simulate_gas_market", "trading_bars",
]
