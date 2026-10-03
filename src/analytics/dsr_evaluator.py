"""Module 6 - backtest evaluator for macro spread signals: synthetic TTF / JKM market, spread P&L, Sharpe, drawdown,
hit rate, the Deflated Sharpe Ratio (Bailey & López de Prado 2014) and the event study of the TTF price around every
signal (CAR, t / BMP / bootstrap / sign-flip, Šidák-adjusted - the significance test of record for rare events).

Branch ``feature/macro-pivot-engine`` (DOCUMENTATION.md §4w; event study §4x). **Evaluation of synthetic data - not a
registered trial.** ``data/dsr_trial_log.json`` is never read or written (AST guard in ``tests/test_analytics.py``); the number of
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

Event study (:class:`EventStudyEvaluator`) - why it replaces the Sharpe ratio as the significance test
------------------------------------------------------------------------------------------------------
A daily book with ~10 events in 6 months is mostly flat days and a few large ones (kurtosis ≈ 20): σ(SR) is dominated
by that shape, the negative-control leg dilutes the pivot leg, and the test of "does the price move after the
signal?" is spread over ~130 empty days. The event study asks that question per trigger, on the event windows only.

For every spread signal (event time T0 = signal timestamp; gated spreads included by default - the gate is a risk
overlay, not part of the hypothesis) and the instrument ``TTF_PROMPT``:
    * as-of log prices on the bar grid, P(t) = last bar ≤ t; bar log returns r_k (an overnight / weekend gap is one
      step);
    * estimation window: the last 100 bar returns ending ≤ T0 − 24 h that lie outside every event window of the input
      (≥ 50 required, else the event is skipped and counted);
    * normal-return model, default **zero mean** (μ = 0, σ̂ = RMS of the estimation returns): a futures contract is a
      zero-investment position whose expected return over hours is ≈ 0, and an estimated mean would add ≈ n / L ≈ 30 %
      to Var(CAR) and correlate the CARs of neighbouring events through shared estimation data (measured on 600 null
      paths: zero mean t 5.7 % / Patell 4.7 % at nominal 5 %; power at −8 %, 8 events, α* 0.57 %: Patell 83 % vs
      68 % with the constant mean). Option ``normal_model="constant_mean"`` (MacKinlay 1997): μ̂ and σ̂ (ddof 1) of the
      estimation returns;
    * AR_k = r_k − μ; CAR(h) = Σ AR over the bars in (T0 − 24 h, T0 + h] on an hourly event-time grid h ∈ [−24, +72];
      CAR_pre = CAR(0) (moved before the detection: leakage / latency), CAR_post = CAR(+72) − CAR(0) (the drift after
      T0 - H0: E[CAR_post] = 0); Var(CAR over n returns) = σ̂² · n (zero mean) or σ̂² · n · (1 + n / L) (constant
      mean), L = estimation returns used;
    * events of one trigger whose windows overlap (|ΔT0| < 96 h) form one cluster = one observation (mean CAR, mean
      variance - conservative under positive correlation); a window without price before T0 − 24 h or without the
      full +72 h of prices is skipped (fail-closed, counted).
Tests per trigger (pre-specified; two-sided; H0: E[CAR_post] = 0):
    * primary: Student t on the cluster CARs (df = N − 1);
    * robustness: BMP standardised t (Boehmer, Musumeci & Poulsen 1991 - robust to event-induced variance), bootstrap
      percentile interval of the mean (10 000 resamples; null-centred p), Fisher sign-flip randomisation test (exact
      for N ≤ 16 - its floor 2 / 2^N shows when N is too small to ever reject);
    * report only: Patell (1976) Z - σ(CAR) borrowed from each event's estimation window instead of the N CARs, so no
      small-sample df loss (with 5 events the cross-sectional t has df = 4); valid only without event-induced variance.
    * multiple testing: every test is judged at the Šidák level α* = 1 − (1 − α)^(1/N), α = 5 %, N = the trials
      argument (the same N as the DSR) - e.g. α* = 0.57 % at N = 9.
Verdict: SIGNIFICANT ⇔ primary p ≤ α*, mean CAR in the hypothesised direction (the side of the trigger's TTF leg:
SELL → CAR < 0) and all three robustness checks at α* (BMP p, bootstrap interval at 1 − α* excludes 0, sign-flip p);
FRAGILE = primary only; WRONG_SIGN = significant against the hypothesis; NOT_SIGNIFICANT; INSUFFICIENT_EVENTS
(< 3 clusters). CAR_pre is reported, not gated. :func:`event_study_power_curve` resamples the same price paths as
:func:`power_curve`, so DSR and event study are compared like for like. Same caveat as above: the pivot reaction is
injected by construction; the floating-storage leg is the negative control.
"""

from __future__ import annotations

import math
import zlib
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
EVENT_STUDY_VERSION: Final[str] = "macro-event-study-v1-2026-10-03"
BARS_PER_DAY: Final[int] = 10
DEFAULT_CONFIDENCE: Final[float] = 0.95
SKIP_GATED: Final[str] = "risk_gated"
SKIP_CAPACITY: Final[str] = "capacity"
SKIP_NO_PRICE: Final[str] = "no_price_after_signal"
SKIP_NO_HISTORY: Final[str] = "no_price_before_window"
SKIP_WINDOW_INCOMPLETE: Final[str] = "window_incomplete"
SKIP_ESTIMATION: Final[str] = "insufficient_estimation"
NORMAL_ZERO_MEAN: Final[str] = "zero_mean"
NORMAL_CONSTANT_MEAN: Final[str] = "constant_mean"
VERDICT_SIGNIFICANT: Final[str] = "SIGNIFICANT"
VERDICT_FRAGILE: Final[str] = "FRAGILE"
VERDICT_WRONG_SIGN: Final[str] = "WRONG_SIGN"
VERDICT_NOT_SIGNIFICANT: Final[str] = "NOT_SIGNIFICANT"
VERDICT_INSUFFICIENT: Final[str] = "INSUFFICIENT_EVENTS"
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


def _checked_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Bar prices in UTC: tz-aware ``DatetimeIndex``, strictly increasing, ≥ 2 bars, every value finite and > 0.

    Raises:
        EvaluatorInputError: any violation.
    """
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.tz is None:
        raise EvaluatorInputError("Preise brauchen einen tz-aware DatetimeIndex.")
    if len(prices) < 2 or not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise EvaluatorInputError("Preis-Index muss streng steigend sein und ≥ 2 Bars haben.")
    values = prices.to_numpy(dtype=np.float64)
    if not bool(np.all(np.isfinite(values))) or bool(np.any(values <= 0)):
        raise EvaluatorInputError("Preise müssen endlich und > 0 sein.")
    return prices.tz_convert("UTC") if str(prices.index.tz) != "UTC" else prices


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
        frame = _checked_prices(prices)
        if n_trials < 1:
            raise EvaluatorInputError(f"n_trials {n_trials} < 1.")
        self.prices = frame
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
# Event study (CAR of the TTF price around every signal)
# ---------------------------------------------------------------------------------------------------------------------
def sidak_alpha(alpha: float, n_trials: int) -> float:
    """Per-test level that holds the family-wise error rate at ``alpha`` over N independent trials: 1 − (1 − α)^(1/N).

    Raises:
        EvaluatorInputError: α ∉ (0, 1) or N < 1.
    """
    if not 0.0 < alpha < 1.0:
        raise EvaluatorInputError(f"alpha {alpha} ∉ (0, 1).")
    if n_trials < 1:
        raise EvaluatorInputError(f"n_trials {n_trials} < 1.")
    return float(-math.expm1(math.log1p(-alpha) / n_trials))


def min_events_for_sign_flip(alpha: float) -> int:
    """Smallest N at which the exact two-sided sign-flip test can reach p ≤ ``alpha`` (its floor is 2 / 2^N).

    Raises:
        EvaluatorInputError: α ∉ (0, 1).
    """
    if not 0.0 < alpha < 1.0:
        raise EvaluatorInputError(f"alpha {alpha} ∉ (0, 1).")
    return max(1, math.ceil(math.log2(2.0 / alpha) - 1e-12))


def _finite_sample(values: npt.ArrayLike, *, minimum: int) -> FloatArray:
    sample: FloatArray = np.asarray(values, dtype=np.float64).ravel()
    if sample.size < minimum or not bool(np.all(np.isfinite(sample))):
        raise EvaluatorInputError(f"Stichprobe braucht ≥ {minimum} endliche Werte (n = {sample.size}).")
    return sample


def one_sample_t_test(values: npt.ArrayLike) -> tuple[float, float]:
    """Student t statistic and two-sided p-value of H0: E[x] = 0 (df = N − 1).

    A sample without dispersion gives t = ±∞, p = 0 (mean ≠ 0) or t = 0, p = 1 (all values zero).

    Raises:
        EvaluatorInputError: fewer than 2 values or a non-finite value.
    """
    sample = _finite_sample(values, minimum=2)
    mean = float(np.mean(sample))
    sd = float(np.std(sample, ddof=1))
    if sd == 0.0:
        return (0.0, 1.0) if mean == 0.0 else (math.copysign(math.inf, mean), 0.0)
    t_stat = mean / (sd / math.sqrt(sample.size))
    return t_stat, float(2.0 * st.t.sf(abs(t_stat), sample.size - 1))


def bmp_test(cars: npt.ArrayLike, variances: npt.ArrayLike) -> tuple[float, float]:
    """Boehmer, Musumeci & Poulsen (1991): the t-test on standardised CARs (CAR / σ(CAR) of the estimation window) -
    robust to event-induced variance. Observations with σ = 0 are left out; (nan, nan) with fewer than 2 usable.

    Raises:
        EvaluatorInputError: arrays of different length or non-finite CARs.
    """
    car = np.asarray(cars, dtype=np.float64).ravel()
    var = np.asarray(variances, dtype=np.float64).ravel()
    if car.shape != var.shape or not bool(np.all(np.isfinite(car))):
        raise EvaluatorInputError("BMP: CARs und Varianzen müssen gleich lang und endlich sein.")
    usable = np.isfinite(var) & (var > 0.0)
    if int(np.count_nonzero(usable)) < 2:
        return math.nan, math.nan
    return one_sample_t_test(car[usable] / np.sqrt(var[usable]))


def patell_test(cars: npt.ArrayLike, variances: npt.ArrayLike, estimation_sizes: npt.ArrayLike) -> tuple[float, float]:
    """Patell (1976): Z = Σ SCAR_i / √(Σ (L_i − 2) / (L_i − 4)), SCAR_i = CAR_i / σ(CAR_i) of the estimation window.

    The variance comes from the L_i estimation returns of every event instead of the N CARs, so a small N keeps its
    power - at the price of assuming no event-induced variance (the BMP test is the guard against that). Two-sided p
    from N(0, 1); observations with σ = 0 or L ≤ 4 are left out; (nan, nan) without a usable one.

    Raises:
        EvaluatorInputError: arrays of different length or non-finite CARs.
    """
    car = np.asarray(cars, dtype=np.float64).ravel()
    var = np.asarray(variances, dtype=np.float64).ravel()
    size = np.asarray(estimation_sizes, dtype=np.float64).ravel()
    if not car.shape == var.shape == size.shape or not bool(np.all(np.isfinite(car))):
        raise EvaluatorInputError("Patell: CARs, Varianzen und Schätzlängen müssen gleich lang und endlich sein.")
    usable = np.isfinite(var) & (var > 0.0) & (size > 4.0)
    if not bool(np.any(usable)):
        return math.nan, math.nan
    z = float(np.sum(car[usable] / np.sqrt(var[usable])) / math.sqrt(float(np.sum((size[usable] - 2.0)
                                                                                    / (size[usable] - 4.0)))))
    return z, float(2.0 * st.norm.sf(abs(z)))


def bootstrap_mean(values: npt.ArrayLike, *, rng: np.random.Generator, resamples: int = 10_000,
                   levels: Sequence[float] = (0.95,)) -> tuple[tuple[tuple[float, float], ...], float]:
    """Nonparametric bootstrap of the mean (events resampled with replacement).

    Returns the percentile interval per confidence level and the two-sided p-value of H0: mean = 0 from the
    null-centred bootstrap distribution, p = (1 + #{|m* − m̄| ≥ |m̄|}) / (B + 1). With few events the distribution is
    coarse (N = 5: at most 126 distinct means) and the percentile interval under-covers - read it next to the
    sign-flip floor.

    Raises:
        EvaluatorInputError: fewer than 2 values, ``resamples`` < 100 or a level outside (0, 1).
    """
    sample = _finite_sample(values, minimum=2)
    if resamples < 100:
        raise EvaluatorInputError(f"resamples {resamples} < 100.")
    if any(not 0.0 < level < 1.0 for level in levels):
        raise EvaluatorInputError(f"Konfidenzniveaus {tuple(levels)} müssen in (0, 1) liegen.")
    means = sample[rng.integers(0, sample.size, size=(resamples, sample.size))].mean(axis=1)
    centre = float(np.mean(sample))
    intervals = tuple((float(np.quantile(means, (1.0 - level) / 2.0)), float(np.quantile(means, (1.0 + level) / 2.0)))
                      for level in levels)
    tolerance = 1e-12 * max(1.0, abs(centre))
    exceed = int(np.count_nonzero(np.abs(means - centre) >= abs(centre) - tolerance))
    return intervals, (1.0 + exceed) / (resamples + 1.0)


def sign_flip_test(values: npt.ArrayLike, *, rng: np.random.Generator, exact_max_n: int = 16,
                   resamples: int = 100_000) -> tuple[float, float]:
    """Fisher's randomisation test of H0: the values are symmetric about 0 (two-sided, statistic |Σ x|).

    Exact over all 2^N sign vectors for N ≤ ``exact_max_n``, otherwise Monte Carlo with ``resamples`` draws
    (p = (1 + k) / (B + 1)). Returns (p, floor): the floor is the smallest p the test can attain at this N - 2 / 2^N -
    so a sample that is too small to ever reject is visible as such.

    Raises:
        EvaluatorInputError: no value, a non-finite value, ``exact_max_n`` ∉ [1, 20] or ``resamples`` < 100.
    """
    sample = _finite_sample(values, minimum=1)
    if not 1 <= exact_max_n <= 20 or resamples < 100:
        raise EvaluatorInputError("exact_max_n ∈ [1, 20] und resamples ≥ 100 verlangt.")
    n = sample.size
    magnitude = np.abs(sample)
    observed = abs(float(np.sum(sample)))
    tolerance = 1e-12 * max(1.0, float(np.sum(magnitude)))
    floor = 2.0 / 2.0 ** n
    if n <= exact_max_n:
        codes = np.arange(2 ** n, dtype=np.int64)
        bits = (codes[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1
        sums = np.abs((2.0 * bits.astype(np.float64) - 1.0) @ magnitude)
        return float(np.mean(sums >= observed - tolerance)), floor
    signs = rng.choice(np.array([-1.0, 1.0]), size=(resamples, n))
    exceed = int(np.count_nonzero(np.abs(signs @ magnitude) >= observed - tolerance))
    return (1.0 + exceed) / (resamples + 1.0), max(floor, 1.0 / (resamples + 1.0))


@dataclass(frozen=True, slots=True)
class EventStudySpec:
    """Event-study constants (module docstring) - echoed in every summary."""

    version: str = EVENT_STUDY_VERSION
    instrument: str = INSTRUMENT_TTF
    pre_window_h: float = 24.0
    post_window_h: float = 72.0
    path_step_h: float = 1.0
    normal_model: str = NORMAL_ZERO_MEAN
    estimation_bars: int = 100
    min_estimation_bars: int = 50
    alpha: float = 0.05
    min_events: int = 3
    include_gated: bool = True
    cluster_overlapping: bool = True
    bootstrap_resamples: int = 10_000
    sign_flip_exact_max_n: int = 16
    sign_flip_resamples: int = 100_000
    seed: int = 20_261_003

    def __post_init__(self) -> None:
        windows = (self.pre_window_h, self.post_window_h, self.path_step_h)
        if not all(math.isfinite(h) and h > 0 for h in windows):
            raise EvaluatorInputError("Fensterlängen und Raster müssen endlich und > 0 sein.")
        for length in (self.pre_window_h, self.post_window_h):
            steps = length / self.path_step_h
            if abs(steps - round(steps)) > 1e-9:
                raise EvaluatorInputError("pre_window_h und post_window_h müssen Vielfache von path_step_h sein.")
        if self.normal_model not in (NORMAL_ZERO_MEAN, NORMAL_CONSTANT_MEAN):
            raise EvaluatorInputError(f"normal_model {self.normal_model!r} unbekannt.")
        if not 2 <= self.min_estimation_bars <= self.estimation_bars:
            raise EvaluatorInputError("2 ≤ min_estimation_bars ≤ estimation_bars verlangt.")
        if not 0.0 < self.alpha < 0.5:
            raise EvaluatorInputError(f"alpha {self.alpha} ∉ (0, 0.5).")
        if self.min_events < 2:
            raise EvaluatorInputError("min_events ≥ 2 verlangt (t-Test mit df ≥ 1).")
        if self.bootstrap_resamples < 100 or self.sign_flip_resamples < 100 or not 1 <= self.sign_flip_exact_max_n <= 20:
            raise EvaluatorInputError("Resamples ≥ 100 und sign_flip_exact_max_n ∈ [1, 20] verlangt.")

    @property
    def event_hours(self) -> FloatArray:
        """Event-time grid of the CAR path in hours, −pre … +post."""
        steps = int(round((self.pre_window_h + self.post_window_h) / self.path_step_h))
        grid: FloatArray = -self.pre_window_h + self.path_step_h * np.arange(steps + 1, dtype=np.float64)
        return grid

    @property
    def zero_index(self) -> int:
        """Position of T0 on the event-time grid."""
        return int(round(self.pre_window_h / self.path_step_h))


@dataclass(frozen=True, slots=True)
class EventWindow:
    """Abnormal returns of one event (log returns as fractions; ``car_path`` from T0 − pre on the event-time grid)."""

    ref: str
    trigger: str
    event_time: pd.Timestamp
    expected_sign: int                      # side of the trigger's leg on the instrument: −1 SELL, +1 BUY, 0 none
    gated: bool
    car_pre: float                          # (T0 − pre, T0]
    car_post: float                         # (T0, T0 + post]
    var_pre: float
    var_post: float
    n_pre: int                              # bar returns in the window
    n_post: int
    mu_bar: float
    sigma_bar: float
    n_estimation: int
    car_path: tuple[float, ...]

    @property
    def scar_post(self) -> float:
        """Standardised post-event CAR (nan without a bar in the window)."""
        return self.car_post / math.sqrt(self.var_post) if self.var_post > 0 else math.nan


@dataclass(frozen=True, slots=True)
class CarTest:
    """Tests of H0: E[CAR] = 0 for one trigger and window over the clustered observations."""

    window: str
    n_events: int
    n_observations: int
    mean_car: float
    median_car: float
    sd_car: float
    positive_share: float
    t_stat: float
    p_value: float                          # two-sided Student t - the primary test
    p_value_directional: float | None       # one-sided in the hypothesised direction (report only)
    bmp_t: float
    bmp_p: float
    patell_z: float                         # report only (power without df loss; no event-induced variance assumed)
    patell_p: float
    bootstrap_ci: tuple[float, float]       # percentile interval at 1 − α*
    bootstrap_ci_95: tuple[float, float]
    bootstrap_p: float
    sign_flip_p: float
    sign_flip_floor: float


def event_study_verdict(test: CarTest | None, *, expected_sign: int, alpha_adjusted: float,
                        min_events: int) -> tuple[str, dict[str, bool]]:
    """Verdict of the primary test plus the robustness checks (module docstring)."""
    if test is None or test.n_observations < min_events:
        return VERDICT_INSUFFICIENT, {}
    low, high = test.bootstrap_ci
    checks = {"bmp": bool(test.bmp_p <= alpha_adjusted), "bootstrap_ci_excludes_zero": bool(low > 0.0 or high < 0.0),
              "sign_flip": bool(test.sign_flip_p <= alpha_adjusted)}
    if not test.p_value <= alpha_adjusted:
        return VERDICT_NOT_SIGNIFICANT, checks
    if expected_sign != 0 and math.copysign(1.0, test.mean_car) != expected_sign:
        return VERDICT_WRONG_SIGN, checks
    return (VERDICT_SIGNIFICANT if all(checks.values()) else VERDICT_FRAGILE), checks


@dataclass(frozen=True, slots=True)
class TriggerEventStudy:
    """Event study of one trigger."""

    trigger: str
    expected_sign: int
    events: tuple[EventWindow, ...]
    clusters: int
    gated_events: int
    post: CarTest | None
    pre: CarTest | None
    verdict: str
    checks: Mapping[str, bool]
    event_hours: tuple[float, ...]
    mean_car_path: tuple[float, ...]

    def summary(self) -> dict[str, object]:
        return {"verdict": self.verdict, "checks": dict(self.checks), "expected_sign": self.expected_sign,
                "events": len(self.events), "clusters": self.clusters, "gated_events": self.gated_events,
                "post": None if self.post is None else asdict(self.post),
                "pre": None if self.pre is None else asdict(self.pre),
                "event_hours": list(self.event_hours), "mean_car_path": list(self.mean_car_path),
                "windows": [{"ref": w.ref, "event_time": w.event_time.isoformat(), "gated": w.gated,
                             "car_pre": w.car_pre, "car_post": w.car_post, "scar_post": w.scar_post,
                             "n_post": w.n_post, "n_estimation": w.n_estimation} for w in self.events]}


@dataclass(frozen=True, slots=True)
class EventStudyReport:
    """Everything one event study produced."""

    spec: EventStudySpec
    n_trials: int
    alpha_adjusted: float
    by_trigger: Mapping[str, TriggerEventStudy]
    skipped: Mapping[str, int]

    @property
    def min_events_distribution_free(self) -> int:
        """Events (clusters) the sign-flip test needs before it can reject at α* at all."""
        return min_events_for_sign_flip(self.alpha_adjusted)

    def summary(self) -> dict[str, object]:
        """Flat JSON-friendly summary (for logs / reports)."""
        return {"spec": asdict(self.spec), "n_trials": self.n_trials, "alpha_adjusted": self.alpha_adjusted,
                "min_events_distribution_free": self.min_events_distribution_free, "skipped": dict(self.skipped),
                "by_trigger": {k: v.summary() for k, v in self.by_trigger.items()}}


class EventStudyEvaluator:
    """Spread signals × bar prices → CAR of ``spec.instrument`` around every signal, tests and verdict per trigger.

    Args:
        prices: bar prices, same contract as :class:`BacktestEvaluator`; ``spec.instrument`` must be a column.
        n_trials: N for the Šidák level of every test (no default - the caller states how many configurations touched
            the data).
        spec: event-study constants.

    Raises:
        EvaluatorInputError: invalid price frame, instrument without prices, N < 1.
    """

    def __init__(self, prices: pd.DataFrame, *, n_trials: int, spec: EventStudySpec = EventStudySpec()) -> None:
        frame = _checked_prices(prices)
        if spec.instrument not in frame.columns:
            raise EvaluatorInputError(f"Keine Preise für {spec.instrument}.")
        self.spec = spec
        self.n_trials = n_trials
        self.alpha_adjusted = sidak_alpha(spec.alpha, n_trials)
        self._times = pd.DatetimeIndex(frame.index)
        self._logp: FloatArray = np.log(frame[spec.instrument].to_numpy(dtype=np.float64))
        self._returns: FloatArray = np.diff(self._logp)          # return j ends at bar j + 1

    def evaluate(self, signals: Iterable[TradeSignal]) -> EventStudyReport:
        """CARs, tests and verdict per trigger.

        Raises:
            EvaluatorInputError: inconsistent spread legs.
        """
        spreads = sorted(group_spreads(signals), key=lambda s: (s.timestamp, s.ref))
        skipped = {SKIP_GATED: 0, SKIP_NO_HISTORY: 0, SKIP_WINDOW_INCOMPLETE: 0, SKIP_ESTIMATION: 0}
        mask = self._event_mask([s.timestamp for s in spreads])
        windows: list[EventWindow] = []
        for spread in spreads:
            if spread.gated and not self.spec.include_gated:
                skipped[SKIP_GATED] += 1
                continue
            outcome = self._window(spread, mask)
            if isinstance(outcome, str):
                skipped[outcome] += 1
                continue
            windows.append(outcome)
        by_trigger = {trigger: self._study(trigger, [w for w in windows if w.trigger == trigger])
                      for trigger in sorted({w.trigger for w in windows})}
        return EventStudyReport(self.spec, self.n_trials, self.alpha_adjusted, by_trigger, skipped)

    # -- per event ---------------------------------------------------------------------------------------------------
    def _event_mask(self, times: Sequence[pd.Timestamp]) -> npt.NDArray[np.bool_]:
        """True for every bar return that ends inside an event window (T0 − pre, T0 + post] - kept out of estimation."""
        pre, post = pd.Timedelta(hours=self.spec.pre_window_h), pd.Timedelta(hours=self.spec.post_window_h)
        marks = np.zeros(len(self._times) + 1, dtype=np.int64)
        for t0 in times:
            lo = int(self._times.searchsorted(t0 - pre, side="right"))
            hi = int(self._times.searchsorted(t0 + post, side="right"))
            if hi > lo:
                marks[lo] += 1
                marks[hi] -= 1
        inside: npt.NDArray[np.bool_] = np.cumsum(marks[:-1]) > 0
        return inside[1:]

    def _window(self, spread: Spread, mask: npt.NDArray[np.bool_]) -> EventWindow | str:
        spec = self.spec
        t0 = spread.timestamp
        start = t0 - pd.Timedelta(hours=spec.pre_window_h)
        end = t0 + pd.Timedelta(hours=spec.post_window_h)
        first = int(self._times.searchsorted(start, side="right")) - 1          # as-of bar of the window start
        if first < 0:
            return SKIP_NO_HISTORY
        if end > self._times[-1]:
            return SKIP_WINDOW_INCOMPLETE
        clean = np.flatnonzero(~mask[:first])                                   # returns ending at bars ≤ first
        estimation = self._returns[clean[-spec.estimation_bars:]]
        if estimation.size < spec.min_estimation_bars:
            return SKIP_ESTIMATION
        if spec.normal_model == NORMAL_ZERO_MEAN:
            mu, sigma = 0.0, float(np.sqrt(np.mean(estimation * estimation)))
            inflation = 0.0                                                     # no estimated mean to carry
        else:
            mu, sigma = float(np.mean(estimation)), float(np.std(estimation, ddof=1))
            inflation = 1.0 / estimation.size                                   # Var(μ̂) per return, relative to σ²
        grid = t0 + pd.to_timedelta(spec.event_hours, unit="h")
        asof = np.asarray(self._times.searchsorted(grid, side="right"), dtype=np.int64) - 1
        counts = asof - first
        path = self._logp[asof] - self._logp[first] - mu * counts
        zero = spec.zero_index
        n_pre, n_post = int(counts[zero]), int(counts[-1] - counts[zero])

        def variance(n: int) -> float:
            return sigma * sigma * n * (1.0 + n * inflation)

        expected = next((side for side, instrument in spread.legs if instrument == spec.instrument), 0)
        return EventWindow(
            ref=spread.ref, trigger=spread.trigger, event_time=t0, expected_sign=expected, gated=spread.gated,
            car_pre=float(path[zero]), car_post=float(path[-1] - path[zero]), var_pre=variance(n_pre),
            var_post=variance(n_post), n_pre=n_pre, n_post=n_post, mu_bar=mu, sigma_bar=sigma,
            n_estimation=int(estimation.size), car_path=tuple(float(v) for v in path))

    # -- per trigger -------------------------------------------------------------------------------------------------
    def _clusters(self, windows: Sequence[EventWindow]) -> list[list[EventWindow]]:
        """Events whose windows overlap (|ΔT0| < pre + post) form one observation; else one cluster per event."""
        ordered = sorted(windows, key=lambda w: (w.event_time, w.ref))
        if not self.spec.cluster_overlapping:
            return [[w] for w in ordered]
        span = pd.Timedelta(hours=self.spec.pre_window_h + self.spec.post_window_h)
        clusters: list[list[EventWindow]] = []
        for window in ordered:
            if clusters and window.event_time - clusters[-1][-1].event_time < span:
                clusters[-1].append(window)
            else:
                clusters.append([window])
        return clusters

    def _car_test(self, trigger: str, window: str, cars: Sequence[float], variances: Sequence[float],
                  estimation_sizes: Sequence[int], n_events: int, expected_sign: int) -> CarTest | None:
        if len(cars) < 2:
            return None
        spec = self.spec
        sample: FloatArray = np.asarray(cars, dtype=np.float64)
        t_stat, p_value = one_sample_t_test(sample)
        df = sample.size - 1
        directional = None if expected_sign == 0 else float(
            st.t.cdf(t_stat, df) if expected_sign < 0 else st.t.sf(t_stat, df))
        bmp_t, bmp_p = bmp_test(sample, variances)
        patell_z, patell_p = patell_test(sample, variances, estimation_sizes)
        rng = np.random.default_rng([spec.seed, zlib.crc32(f"{trigger}|{window}".encode())])
        intervals, boot_p = bootstrap_mean(sample, rng=rng, resamples=spec.bootstrap_resamples,
                                           levels=(1.0 - self.alpha_adjusted, 0.95))
        flip_p, floor = sign_flip_test(sample, rng=rng, exact_max_n=spec.sign_flip_exact_max_n,
                                       resamples=spec.sign_flip_resamples)
        return CarTest(window=window, n_events=n_events, n_observations=int(sample.size),
                       mean_car=float(np.mean(sample)), median_car=float(np.median(sample)),
                       sd_car=float(np.std(sample, ddof=1)), positive_share=float(np.mean(sample > 0.0)),
                       t_stat=t_stat, p_value=p_value, p_value_directional=directional, bmp_t=bmp_t, bmp_p=bmp_p,
                       patell_z=patell_z, patell_p=patell_p, bootstrap_ci=intervals[0], bootstrap_ci_95=intervals[1], bootstrap_p=boot_p,
                       sign_flip_p=flip_p, sign_flip_floor=floor)

    def _study(self, trigger: str, windows: Sequence[EventWindow]) -> TriggerEventStudy:
        spec = self.spec
        signs = {w.expected_sign for w in windows}
        expected = signs.pop() if len(signs) == 1 else 0
        clusters = self._clusters(windows)
        tests: dict[str, CarTest | None] = {}
        for label, car_of, var_of in (("post", _car_post, _var_post), ("pre", _car_pre, _var_pre)):
            cars = [float(np.mean([car_of(w) for w in c])) for c in clusters]
            variances = [float(np.mean([var_of(w) for w in c])) for c in clusters]
            sizes = [min(w.n_estimation for w in c) for c in clusters]
            tests[label] = self._car_test(trigger, label, cars, variances, sizes, len(windows), expected)
        verdict, checks = event_study_verdict(tests["post"], expected_sign=expected,
                                              alpha_adjusted=self.alpha_adjusted, min_events=spec.min_events)
        paths = np.array([w.car_path for w in windows], dtype=np.float64)
        return TriggerEventStudy(
            trigger=trigger, expected_sign=expected, events=tuple(windows), clusters=len(clusters),
            gated_events=sum(1 for w in windows if w.gated), post=tests["post"], pre=tests["pre"], verdict=verdict,
            checks=checks, event_hours=tuple(float(h) for h in spec.event_hours),
            mean_car_path=tuple(float(v) for v in paths.mean(axis=0)))


def _car_post(w: EventWindow) -> float:
    return w.car_post


def _var_post(w: EventWindow) -> float:
    return w.var_post


def _car_pre(w: EventWindow) -> float:
    return w.car_pre


def _var_pre(w: EventWindow) -> float:
    return w.var_pre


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


@dataclass(frozen=True, slots=True)
class EventStudyPowerPoint:
    """Share of resampled price paths on which the fixed signal set passes the event study of one trigger."""

    pivot_drift_total: float
    paths: int
    trigger: str
    significant_rate: float              # verdict SIGNIFICANT (primary and every robustness check)
    primary_rate: float                  # primary t-test p ≤ α* in the hypothesised direction (SIGNIFICANT or FRAGILE)
    patell_rate: float                   # Patell p ≤ α* in the hypothesised direction (report-only statistic)
    median_p: float
    median_mean_car: float


def study_alpha(n_trials: int, spec: EventStudySpec) -> float:
    """α* of an event study (Šidák over ``n_trials``)."""
    return sidak_alpha(spec.alpha, n_trials)


def _median(values: Sequence[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.median(finite)) if finite else math.nan


def event_study_power_curve(signals: Sequence[TradeSignal], start: pd.Timestamp, end: pd.Timestamp,
                            pivot_times: Sequence[pd.Timestamp], *, drifts: Sequence[float], paths: int,
                            n_trials: int, trigger: str, market: MarketSimSpec = MarketSimSpec(),
                            spec: EventStudySpec = EventStudySpec()) -> tuple[EventStudyPowerPoint, ...]:
    """P(event study passes for ``trigger``) per forced drift over ``paths`` price paths (seeds ``market.seed + k``) -
    the same paths and signals as :func:`power_curve`, so the two designs are compared like for like.

    Raises:
        EvaluatorInputError: ``paths`` < 1 or invalid inputs of the evaluator.
    """
    if paths < 1:
        raise EvaluatorInputError("paths ≥ 1 verlangt.")
    out: list[EventStudyPowerPoint] = []
    for drift in drifts:
        verdicts: list[str] = []
        patell: list[bool] = []
        p_values: list[float] = []
        mean_cars: list[float] = []
        for k in range(paths):
            sim = simulate_gas_market(start, end, pivot_times,
                                      spec=replace(market, seed=market.seed + k, pivot_drift_total=drift))
            study = EventStudyEvaluator(sim.prices, n_trials=n_trials, spec=spec).evaluate(signals).by_trigger.get(
                trigger)
            post = None if study is None else study.post
            verdicts.append(VERDICT_INSUFFICIENT if study is None else study.verdict)
            patell.append(study is not None and post is not None and post.patell_p <= study_alpha(n_trials, spec)
                          and (study.expected_sign == 0 or math.copysign(1.0, post.patell_z) == study.expected_sign))
            p_values.append(math.nan if post is None else post.p_value)
            mean_cars.append(math.nan if post is None else post.mean_car)
        out.append(EventStudyPowerPoint(
            drift, paths, trigger, float(np.mean([v == VERDICT_SIGNIFICANT for v in verdicts])),
            float(np.mean([v in (VERDICT_SIGNIFICANT, VERDICT_FRAGILE) for v in verdicts])),
            float(np.mean(patell)), _median(p_values), _median(mean_cars)))
    return tuple(out)


__all__ = [
    "BacktestEvaluator", "BacktestReport", "CarTest", "DeflatedSharpe", "EvaluatorInputError", "EvaluatorSpec",
    "EventStudyEvaluator", "EventStudyPowerPoint", "EventStudyReport", "EventStudySpec", "EventWindow", "MarketSimSpec",
    "PowerPoint", "Spread", "SyntheticMarket", "TradeResult", "TriggerEventStudy", "TriggerStats", "VERDICT_FRAGILE",
    "VERDICT_INSUFFICIENT", "VERDICT_NOT_SIGNIFICANT", "VERDICT_SIGNIFICANT", "VERDICT_WRONG_SIGN", "bmp_test",
    "bootstrap_mean", "deflated_sharpe", "event_study_power_curve", "event_study_verdict", "patell_test",
    "study_alpha",
    "expected_max_sharpe_annualized", "group_spreads", "min_events_for_sign_flip", "min_track_record_length",
    "one_sample_t_test", "pivot_drift", "power_curve", "probabilistic_sharpe_ratio", "sidak_alpha",
    "sign_flip_test", "simulate_gas_market", "trading_bars",
]
