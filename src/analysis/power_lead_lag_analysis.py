"""Lead-lag and event study: ENTSO-E day-ahead prices → EUR utility equity returns (exploratory, no DSR trial).

Branch ``feature/fundamental-power-signals``. First contact between the day-ahead price layer (DOCUMENTATION.md §4f)
and equity returns of the EUR sleeve. This is a **measurement, not a strategy trial**: no trading rule, no Sharpe,
no parameter search. The whole specification (``SPEC``, hashed into every report) was frozen and committed before
the first run on real data (blind analysis: thresholds, windows, models, tests and groups are fixed ex ante).
A trading rule derived from the results is a new hypothesis → own pre-registration, DSR trial N ≥ 6 and a forward
test: 2020-2026 of the EUR sleeve is consumed (holdout A1, §4d). ``data/dsr_trial_log.json`` is not touched.

Causal timing (strict)
----------------------
* SDAC auction for delivery day D: gate closure D-1 12:00, results published by D-1 13:00 CET/CEST
  (``published_by_utc`` of the price layer, schedule-derived, DST-aware).
* Equity close of trading day T: 17:30 CET/CEST on all eight venues of the sleeve (Xetra, Euronext Paris/Brussels/
  Lisbon, BME, Borsa Italiana, Wiener Börse, Nasdaq Helsinki; Lisbon 16:30 WET and Helsinki 18:30 EET = 17:30 CET).
* Trading-day grid: the EUR sleeve calendar of the daily path (days on which ≥ 50 % of the 25 names printed).
* Signal day T: a grid day whose next grid day T⁺ is the **next calendar day**. Only then is the price of T⁺ ("the
  day-ahead price for trading day T+1") published at T 13:00, 4.5 h before the close of T. Fridays and days before an
  exchange holiday are no signal days: the next trading day's price is published on Sunday / the holiday, after the
  close of T - the task premise does not hold there, and mixing them in would put information into lag 0 that
  arrives after the lag-0 return window has closed. Every signal row is checked: publication < close(T) and
  publication > close(T−1) (so lag −1 is a genuine pre-publication placebo).
* Baseload B(D) = mean of all hours of the CET/CEST delivery day D (23/25-hour days included); a day with any missing
  hour is missing. Only grid days (trading days) enter as delivery days - no weekend/holiday prices, hence no
  day-of-week artefact against the moving average.
* Primary signal ``deviation``  x_T = B(T⁺) / MA20(T⁺) − 1, MA20(T⁺) = mean baseload of the 20 grid days strictly
  before T⁺ (delivery days T, T−1, …; all published by T−1 13:00; all 20 required, MA20 ≥ 5 EUR/MWh).
  Secondary signal ``dod``  d_T = B(T⁺) / B(T) − 1 (consecutive trading days, B(T) ≥ 5 EUR/MWh).
* Returns: simple total returns of the adjusted close on the grid. A grid day on which the ticker did not print
  is NaN; the next live day carries the return since the last live close (gap ≤ 5 grid days). Lag k = return on the
  k-th grid day after T (k = 0: close(T−1) → close(T), contains the publication at 13:00; k = −1: placebo).

Statistics
----------
* Cross-correlation per ticker, signal (deviation / dod), return type (``raw`` / ``relative`` = raw minus the
  leave-region-out benchmark) and lag −1…+3: Pearson r, Spearman ρ, HAC t (Newey-West, 5 lags) of the standardised
  slope. Benjamini-Hochberg (q = 5 %) within each family signal × return type (25 tickers × 5 lags).
* Pooled per firm type: within-ticker standardised panel regression, Driscoll-Kraay standard errors (time clusters,
  5 lags) - robust to the cross-sectional correlation of names that share one zone signal.
* Event study: events = signal days with |x_T| ≥ 30 % (spike / drop), declustered per zone (≥ 7 grid days between
  counted events, so [−1, +5] windows never overlap within a zone). Day 0 = T. Abnormal returns from a market model
  estimated on [−260, −11] (≥ 120 obs) against the **leave-region-out** equal-weighted sleeve benchmark (all EUR
  names outside the event's power region; coupled zones share a region: DE_LU+AT, ES+PT, the IT zones) - primary;
  constant-mean model as the absolute (not sector-neutral) variant. CAR windows [−1,+5] (task), [−1,−1], [0,0],
  [0,+1], [+1,+5] (the part tradable at the close of T). Inference clustered by event date (mean CAR per date,
  t-test and Wilcoxon across dates); within-zone contrast generators − networks per zone-event.
* Firm types from the registered exposure categories (``power_zone_mapping``, fixed before any data contact):
  generators = integrated + renewables (17), networks = power + gas grids (7), grid_retail = E.ON (1).

Usage::

    python3 -m src.analysis.power_lead_lag_analysis                 # latest snapshot, 10 zones → JSON + Markdown
    python3 -m src.analysis.power_lead_lag_analysis --no-write      # print only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.config import DATA_DIR, PROJECT_ROOT
from src.data.daily_fetcher import CALENDAR_QUORUM, latest_snapshot_dir, load_snapshot, universe_calendar
from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.entsoe_fetcher import MARKET_TZ, POWER_PRICE_DIR, load_power_prices, read_manifest
from src.data.power_zone_mapping import (
    EXPOSURE_GAS_GRID,
    EXPOSURE_GRID_RETAIL,
    EXPOSURE_INTEGRATED,
    EXPOSURE_POWER_GRID,
    EXPOSURE_RENEWABLES,
    POWER_ZONE_ASSIGNMENTS,
    assignment_for,
)
from src.monitoring.code_version import read_git_commit

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Registered categories
# ---------------------------------------------------------------------------------------------------------------------
FIRM_GENERATORS: Final[str] = "generators"
FIRM_NETWORKS: Final[str] = "networks"
FIRM_GRID_RETAIL: Final[str] = "grid_retail"
FIRM_TYPES: Final[tuple[str, ...]] = (FIRM_GENERATORS, FIRM_NETWORKS, FIRM_GRID_RETAIL)
FIRM_TYPE_OF_EXPOSURE: Final[dict[str, str]] = {
    EXPOSURE_INTEGRATED: FIRM_GENERATORS,
    EXPOSURE_RENEWABLES: FIRM_GENERATORS,
    EXPOSURE_POWER_GRID: FIRM_NETWORKS,
    EXPOSURE_GAS_GRID: FIRM_NETWORKS,
    EXPOSURE_GRID_RETAIL: FIRM_GRID_RETAIL,
}
GROUP_ALL: Final[str] = "all"

# Power regions of the leave-region-out benchmark: market-coupled zones with (near-)identical prices share a region.
REGION_OF_ZONE: Final[dict[str, str]] = {
    "DE_LU": "DE_AT", "AT": "DE_AT",          # one zone DE-AT-LU until 2018-09-30
    "ES": "IBERIA", "PT": "IBERIA",           # MIBEL
    "IT_NORD": "IT", "IT_CSUD": "IT", "IT_SUD": "IT",
    "FR": "FR", "BE": "BE", "FI": "FI",
}

SIGNAL_DEVIATION: Final[str] = "deviation"
SIGNAL_DOD: Final[str] = "dod"
SIGNALS: Final[tuple[str, ...]] = (SIGNAL_DEVIATION, SIGNAL_DOD)
RETURN_RAW: Final[str] = "raw"
RETURN_RELATIVE: Final[str] = "relative"
RETURN_TYPES: Final[tuple[str, ...]] = (RETURN_RAW, RETURN_RELATIVE)
MODEL_MARKET: Final[str] = "market_model"
MODEL_CONSTANT_MEAN: Final[str] = "constant_mean"
MODELS: Final[tuple[str, ...]] = (MODEL_MARKET, MODEL_CONSTANT_MEAN)
SIGN_SPIKE: Final[str] = "spike"
SIGN_DROP: Final[str] = "drop"
SIGNS: Final[tuple[str, ...]] = (SIGN_SPIKE, SIGN_DROP)

SUMMARY_PATH: Final[Path] = DATA_DIR / "fundamental" / "lead_lag_summary.json"
REPORT_PATH: Final[Path] = PROJECT_ROOT / "docs" / "POWER_LEAD_LAG_RESULTS.md"
MANUAL_BEGIN: Final[str] = "<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->"
MANUAL_END: Final[str] = "<!-- MANUAL-END -->"
MIN_CORRELATION_OBS: Final[int] = 30
_EPOCH_UTC: Final[pd.Timestamp] = pd.Timestamp("1970-01-01", tz="UTC")


class LeadLagDataError(ValueError):
    """Inputs violate the causal timing or the data contract of the analysis."""


@dataclass(frozen=True, slots=True)
class LeadLagSpec:
    """Pre-registered specification (frozen 2026-09-27 before the first run on real data).

    Attributes:
        ma_window: Trading days in the moving average of the baseload price.
        price_floor_eur_mwh: Minimum denominator (MA20 or B(T)) for a percentage change; below → NaN.
        lags: Return lags in grid days relative to the signal day T (−1 = placebo before publication).
        event_threshold: |x_T| threshold of a power-price event (0.30 = ±30 % against MA20).
        sensitivity_thresholds: Alternative thresholds, reported for the pooled groups only.
        event_window: CAR window [lo, hi] in grid days around day 0.
        car_windows: Named sub-windows (label, lo, hi) inside ``event_window``.
        estimation_window: Market-model estimation window [lo, hi] relative to day 0.
        min_estimation_obs: Minimum valid (ticker, benchmark) return pairs in the estimation window.
        min_window_obs: Minimum valid abnormal returns in the event window.
        decluster_gap: Minimum distance in grid days between two counted events of one zone.
        hac_lags: Newey-West / Driscoll-Kraay lags.
        fdr_q: Benjamini-Hochberg level.
        calendar_quorum: Share of live tickers defining a grid day.
        max_return_gap: Longest distance (grid days) between two live closes that still yields a return.
        close_time_local: Equity close in CET/CEST.
        subperiods: (label, first day, last day) of the signal-day sub-samples.
    """

    version: str = "v1-2026-09-27"
    ma_window: int = 20
    price_floor_eur_mwh: float = 5.0
    lags: tuple[int, ...] = (-1, 0, 1, 2, 3)
    event_threshold: float = 0.30
    sensitivity_thresholds: tuple[float, ...] = (0.20, 0.50)
    event_window: tuple[int, int] = (-1, 5)
    car_windows: tuple[tuple[str, int, int], ...] = (
        ("[-1,+5]", -1, 5), ("[-1,-1]", -1, -1), ("[0,0]", 0, 0), ("[0,+1]", 0, 1), ("[+1,+5]", 1, 5))
    estimation_window: tuple[int, int] = (-260, -11)
    min_estimation_obs: int = 120
    min_window_obs: int = 5
    decluster_gap: int = 7
    hac_lags: int = 5
    fdr_q: float = 0.05
    calendar_quorum: float = CALENDAR_QUORUM
    max_return_gap: int = 5
    close_time_local: str = "17:30"
    subperiods: tuple[tuple[str, str, str], ...] = (
        ("2015-2019", "2015-01-01", "2019-12-31"), ("2020-2026", "2020-01-01", "2026-12-31"))

    def __post_init__(self) -> None:
        lo, hi = self.event_window
        if not lo <= 0 <= hi:
            raise ValueError("event_window muss Tag 0 enthalten.")
        for label, a, b in self.car_windows:
            if not lo <= a <= b <= hi:
                raise ValueError(f"CAR-Fenster {label} liegt nicht in {self.event_window}.")
        e_lo, e_hi = self.estimation_window
        if not e_lo < e_hi < lo:
            raise ValueError("Schätzfenster muss vollständig vor dem Ereignisfenster liegen.")
        if self.decluster_gap < hi - lo + 1:
            raise ValueError("decluster_gap < Fensterlänge: Ereignisfenster einer Zone würden überlappen.")
        if list(self.lags) != sorted(set(self.lags)):
            raise ValueError("lags müssen aufsteigend und eindeutig sein.")
        if self.event_threshold <= 0 or any(t <= 0 for t in self.sensitivity_thresholds):
            raise ValueError("Schwellen müssen positiv sein.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification (printed in every report)."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


SPEC: Final[LeadLagSpec] = LeadLagSpec()


# ---------------------------------------------------------------------------------------------------------------------
# Tickers, zones, firm types
# ---------------------------------------------------------------------------------------------------------------------
def firm_type(ticker: str) -> str:
    """Registered firm type of a ticker of the EUR sleeve (generators / networks / grid_retail)."""
    return FIRM_TYPE_OF_EXPOSURE[assignment_for(ticker).exposure]


def ticker_table() -> pd.DataFrame:
    """One row per ticker of the EUR sleeve: zone, power region, exposure, fit, firm type (universe order)."""
    rows = []
    for member in EU_UTILITY_UNIVERSE:
        a = assignment_for(member.ticker)
        rows.append({"ticker": a.ticker, "zone": a.zone, "region": REGION_OF_ZONE[a.zone], "exposure": a.exposure,
                     "fit": a.fit, "firm_type": FIRM_TYPE_OF_EXPOSURE[a.exposure]})
    return pd.DataFrame(rows).set_index("ticker")


def firm_groups(table: pd.DataFrame) -> dict[str, list[str]]:
    """Ticker lists per firm type plus ``all``."""
    groups = {ft: table.index[table["firm_type"] == ft].tolist() for ft in FIRM_TYPES}
    groups[GROUP_ALL] = table.index.tolist()
    return groups


# ---------------------------------------------------------------------------------------------------------------------
# Time grid, returns, benchmark
# ---------------------------------------------------------------------------------------------------------------------
def _as_grid(days: Iterable[Any]) -> pd.DatetimeIndex:
    grid = pd.DatetimeIndex(days)
    if grid.tz is not None:
        raise LeadLagDataError("Handelstage müssen naive Kalenderdaten sein.")
    grid = grid.as_unit("ns").normalize()
    if not grid.is_monotonic_increasing or grid.has_duplicates:
        raise LeadLagDataError("Handelstage müssen streng aufsteigend sein.")
    return grid


def close_utc(days: Iterable[Any], close_time_local: str = SPEC.close_time_local) -> pd.DatetimeIndex:
    """UTC timestamp of the equity close (``close_time_local`` CET/CEST) of each trading day."""
    hours, minutes = (int(part) for part in close_time_local.split(":"))
    local = pd.DatetimeIndex(days).as_unit("ns").normalize() + pd.Timedelta(hours=hours, minutes=minutes)
    return local.tz_localize(MARKET_TZ).tz_convert("UTC")


def trading_grid(live: pd.DataFrame, quorum: float = SPEC.calendar_quorum) -> pd.DatetimeIndex:
    """Sleeve calendar: days on which at least ``quorum`` of the tickers printed a live bar."""
    grid = universe_calendar({ticker: live[ticker] for ticker in live.columns}, quorum)
    return _as_grid(grid)


def grid_returns(close: pd.DataFrame, live: pd.DataFrame, grid: pd.DatetimeIndex,
                 max_gap: int = SPEC.max_return_gap) -> pd.DataFrame:
    """Simple returns on the grid from live closes only.

    A grid day without a live print is NaN; the next live day carries the return since the last live close if that
    close lies at most ``max_gap`` grid days back (else NaN). Days before the first live close are NaN.
    """
    grid = _as_grid(grid)
    close = close.copy()
    close.index = _as_grid(close.index)
    live_mask = live.copy()
    live_mask.index = _as_grid(live_mask.index)
    prices = close.reindex(grid).where(live_mask.reindex(grid).fillna(False).astype(bool))
    positions = np.arange(len(grid), dtype=float)
    out: dict[str, pd.Series] = {}
    for ticker in prices.columns:
        px = prices[ticker]
        if (px.dropna() <= 0).any():
            raise LeadLagDataError(f"{ticker}: nicht-positive Schlusskurse.")
        last_close = px.ffill().shift(1)
        last_pos = pd.Series(np.where(px.notna(), positions, np.nan), index=grid).ffill().shift(1)
        ret = px / last_close - 1.0
        ret[(positions - last_pos.to_numpy()) > max_gap] = np.nan
        out[ticker] = ret
    return pd.DataFrame(out, index=grid)


def leave_region_out_benchmark(returns: pd.DataFrame, region_of_ticker: Mapping[str, str]) -> pd.DataFrame:
    """Equal-weighted return of all sleeve names outside each ticker's power region (NaN names skipped)."""
    regions = {region_of_ticker[t] for t in returns.columns}
    by_region = {}
    for region in regions:
        others = [t for t in returns.columns if region_of_ticker[t] != region]
        if not others:
            raise LeadLagDataError(f"Region {region}: keine Titel außerhalb der Region für den Benchmark.")
        by_region[region] = returns[others].mean(axis=1, skipna=True)
    return pd.DataFrame({t: by_region[region_of_ticker[t]] for t in returns.columns}, index=returns.index)


# ---------------------------------------------------------------------------------------------------------------------
# Power signal
# ---------------------------------------------------------------------------------------------------------------------
def daily_baseload(prices: pd.DataFrame) -> pd.DataFrame:
    """Baseload per CET/CEST delivery day: mean of all hours; NaN unless every hour of the (23/24/25 h) day has a price.

    Args:
        prices: Hourly frame of ``entsoe_fetcher.load_power_prices`` (``price_eur_mwh``, ``delivery_day``,
            ``published_by_utc``).

    Raises:
        LeadLagDataError: missing columns or a publication time that is not constant within a delivery day.
    """
    required = {"price_eur_mwh", "delivery_day", "published_by_utc"}
    if missing := required - set(prices.columns):
        raise LeadLagDataError(f"Strompreis-Frame ohne Spalten {sorted(missing)}.")
    day = pd.DatetimeIndex(prices["delivery_day"]).as_unit("ns").normalize()
    grouped = prices.groupby(day)
    if (grouped["published_by_utc"].nunique() > 1).any():
        raise LeadLagDataError("published_by_utc ist innerhalb eines Liefertags nicht konstant.")
    out = pd.DataFrame({
        "baseload": grouped["price_eur_mwh"].mean(),
        "n_hours": grouped["price_eur_mwh"].size(),
        "n_valid": grouped["price_eur_mwh"].count(),
        "published_by_utc": grouped["published_by_utc"].max(),
    })
    idx = pd.DatetimeIndex(out.index)
    day_start = idx.tz_localize(MARKET_TZ)
    day_end = (idx + pd.Timedelta(days=1)).tz_localize(MARKET_TZ)
    expected = np.rint((day_end - day_start) / pd.Timedelta(hours=1)).astype(int)
    out["complete"] = (out["n_valid"] == out["n_hours"]) & (out["n_hours"].to_numpy() == expected)
    out.loc[~out["complete"], "baseload"] = np.nan
    out.index = idx
    out.index.name = "delivery_day"
    return out


def _utc_seconds(values: pd.Series) -> pd.Series:
    return (pd.to_datetime(values, utc=True) - _EPOCH_UTC).dt.total_seconds()


def build_power_signal(baseload: pd.DataFrame, grid: pd.DatetimeIndex, spec: LeadLagSpec = SPEC) -> pd.DataFrame:
    """Signal days T of one zone with x_T (``deviation``) and d_T (``dod``), strictly causal.

    Returns:
        Frame indexed by the signal day T (``signal_day``) with ``target_day`` T⁺, ``baseload_target`` B(T⁺),
        ``baseload_prev`` B(T), ``ma`` MA20(T⁺), ``deviation``, ``dod``, ``published_by_utc`` (of T⁺),
        ``ma_inputs_published_max_utc``, ``close_utc`` (T) and ``prev_close_utc`` (grid day before T).

    Raises:
        LeadLagDataError: on any violation of the causal ordering (see :func:`validate_signal_timing`).
    """
    grid = _as_grid(grid)
    base = baseload.copy()
    base.index = _as_grid(base.index)
    b = base["baseload"].reindex(grid)
    pub = base["published_by_utc"].reindex(grid)
    pub_seconds = _utc_seconds(pub)
    ma = b.shift(1).rolling(spec.ma_window, min_periods=spec.ma_window).mean()
    ma_pub_max = pub_seconds.shift(1).rolling(spec.ma_window, min_periods=spec.ma_window).max()

    grid_series = pd.Series(grid, index=grid)
    next_day = grid_series.shift(-1)
    prev_day = grid_series.shift(1)
    is_signal = ((next_day - grid_series) == pd.Timedelta(days=1)) & prev_day.notna()
    days = pd.DatetimeIndex(grid[is_signal.to_numpy()])
    target = pd.DatetimeIndex(next_day[is_signal])

    out = pd.DataFrame(index=days)
    out.index.name = "signal_day"
    out["target_day"] = target
    out["baseload_target"] = b.reindex(target).to_numpy()
    out["baseload_prev"] = b.reindex(days).to_numpy()
    out["ma"] = ma.reindex(target).to_numpy()
    out["published_by_utc"] = pd.to_datetime(pub.reindex(target).to_numpy(), utc=True)
    ma_pub = ma_pub_max.reindex(target).to_numpy()
    out["ma_inputs_published_max_utc"] = pd.to_datetime(ma_pub, unit="s", utc=True)
    out["close_utc"] = close_utc(days, spec.close_time_local)
    out["prev_close_utc"] = close_utc(pd.DatetimeIndex(prev_day[is_signal]), spec.close_time_local)
    floor = spec.price_floor_eur_mwh
    with np.errstate(divide="ignore", invalid="ignore"):
        out[SIGNAL_DEVIATION] = np.where(out["ma"] >= floor, out["baseload_target"] / out["ma"] - 1.0, np.nan)
        out[SIGNAL_DOD] = np.where(out["baseload_prev"] >= floor,
                                   out["baseload_target"] / out["baseload_prev"] - 1.0, np.nan)
    validate_signal_timing(out)
    return out


def validate_signal_timing(signal: pd.DataFrame) -> None:
    """Hard causal checks of every signal row that carries a value.

    * T⁺ is the calendar day after T.
    * The price of T⁺ was published before the close of T (information inside the lag-0 return window) and after
      the close of the grid day before T (lag −1 is a pre-publication placebo).
    * Every input of the moving average was published before the price of T⁺.

    Raises:
        LeadLagDataError: on the first violated condition.
    """
    if not ((pd.DatetimeIndex(signal["target_day"]) - pd.DatetimeIndex(signal.index)) == pd.Timedelta(days=1)).all():
        raise LeadLagDataError("Signaltag ohne unmittelbar folgenden Kalendertag als Handelstag.")
    has_value = signal[SIGNAL_DEVIATION].notna() | signal[SIGNAL_DOD].notna()
    rows = signal[has_value]
    if rows["published_by_utc"].isna().any():
        raise LeadLagDataError("Signalwert ohne Veröffentlichungszeit.")
    if not (rows["published_by_utc"] < rows["close_utc"]).all():
        bad = rows.index[~(rows["published_by_utc"] < rows["close_utc"])][0]
        raise LeadLagDataError(f"Look-Ahead: Preis für {bad.date()}+1 erst nach Börsenschluss veröffentlicht.")
    if not (rows["published_by_utc"] > rows["prev_close_utc"]).all():
        raise LeadLagDataError("Preis vor dem Vortagesschluss veröffentlicht - Lag −1 wäre kein Placebo.")
    with_ma = rows[rows[SIGNAL_DEVIATION].notna()]
    if not (with_ma["ma_inputs_published_max_utc"] < with_ma["published_by_utc"]).all():
        raise LeadLagDataError("MA-Eingang nach dem Zielpreis veröffentlicht.")


# ---------------------------------------------------------------------------------------------------------------------
# Cross-correlation
# ---------------------------------------------------------------------------------------------------------------------
def lagged_values(values: np.ndarray, positions: np.ndarray, lag: int) -> np.ndarray:
    """``values[positions + lag]`` with NaN outside the array (grid-day lags)."""
    target = positions + lag
    out = np.full(len(positions), np.nan)
    ok = (target >= 0) & (target < len(values))
    out[ok] = values[target[ok]]
    return out


def _standardise(a: np.ndarray) -> np.ndarray:
    sd = a.std(ddof=1)
    return (a - a.mean()) / sd if sd > 0 else np.full_like(a, np.nan)


def correlation_stats(x: np.ndarray, y: np.ndarray, hac_lags: int = SPEC.hac_lags) -> dict[str, float]:
    """Pearson, Spearman and the HAC (Newey-West) t of the standardised slope on the finite pairs (time order kept)."""
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    result: dict[str, float] = {"n": float(n), "pearson_r": np.nan, "pearson_p": np.nan, "spearman_rho": np.nan,
                                "spearman_p": np.nan, "hac_t": np.nan, "hac_p": np.nan}
    if n < MIN_CORRELATION_OBS:
        return result
    xv, yv = x[ok], y[ok]
    if np.std(xv) == 0 or np.std(yv) == 0:
        return result
    pearson = stats.pearsonr(xv, yv)
    spearman = stats.spearmanr(xv, yv)
    fit = sm.OLS(_standardise(yv), sm.add_constant(_standardise(xv))).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    result.update(pearson_r=float(pearson.statistic), pearson_p=float(pearson.pvalue),
                  spearman_rho=float(spearman.statistic), spearman_p=float(spearman.pvalue),
                  hac_t=float(fit.tvalues[1]), hac_p=float(fit.pvalues[1]))
    return result


def _period_mask(days: pd.DatetimeIndex, period: tuple[str, str, str] | None) -> np.ndarray:
    if period is None:
        return np.ones(len(days), dtype=bool)
    _, first, last = period
    return np.asarray((days >= pd.Timestamp(first)) & (days <= pd.Timestamp(last)))


def cross_correlations(signals: Mapping[str, pd.DataFrame], returns: Mapping[str, pd.DataFrame],
                       table: pd.DataFrame, grid: pd.DatetimeIndex, spec: LeadLagSpec = SPEC) -> pd.DataFrame:
    """Per ticker × signal × return type × lag statistics, with Benjamini-Hochberg per (signal, return type).

    Args:
        signals: Zone → frame of :func:`build_power_signal`.
        returns: Return type → date × ticker returns on ``grid``.
        table: :func:`ticker_table`.
    """
    grid = _as_grid(grid)
    rows: list[dict[str, Any]] = []
    for ticker, meta in table.iterrows():
        signal = signals[meta["zone"]]
        positions = grid.get_indexer(signal.index)
        if (positions < 0).any():
            raise LeadLagDataError(f"{meta['zone']}: Signaltage außerhalb des Handelsrasters.")
        for signal_name in SIGNALS:
            x = signal[signal_name].to_numpy(dtype=float)
            for return_type, frame in returns.items():
                y_all = frame[ticker].to_numpy(dtype=float)
                for lag in spec.lags:
                    stat = correlation_stats(x, lagged_values(y_all, positions, lag), spec.hac_lags)
                    rows.append({"ticker": ticker, "zone": meta["zone"], "firm_type": meta["firm_type"],
                                 "exposure": meta["exposure"], "signal": signal_name, "return_type": return_type,
                                 "lag": lag, **stat})
    frame = pd.DataFrame(rows)
    frame["hac_p_bh"] = np.nan
    frame["bh_reject"] = False
    for _, family in frame.groupby(["signal", "return_type"]):
        valid = family["hac_p"].notna()
        if valid.any():
            reject, p_adj, _, _ = multipletests(family.loc[valid, "hac_p"], alpha=spec.fdr_q, method="fdr_bh")
            frame.loc[family.index[valid], "hac_p_bh"] = p_adj
            frame.loc[family.index[valid], "bh_reject"] = reject
    return frame


def pooled_correlations(signals: Mapping[str, pd.DataFrame], returns: Mapping[str, pd.DataFrame],
                        table: pd.DataFrame, grid: pd.DatetimeIndex, spec: LeadLagSpec = SPEC, *,
                        period: tuple[str, str, str] | None = None) -> pd.DataFrame:
    """Pooled slope of within-ticker standardised returns on the standardised signal, per firm group.

    The slope is a pooled correlation; its t uses Driscoll-Kraay standard errors (sums of scores per signal day,
    Newey-West over days with ``hac_lags``), robust to names sharing one zone signal and to serial correlation.
    """
    grid = _as_grid(grid)
    groups = firm_groups(table)
    rows: list[dict[str, Any]] = []
    for group, members in groups.items():
        for signal_name in SIGNALS:
            for return_type, frame in returns.items():
                for lag in spec.lags:
                    xs, ys, ts, used = [], [], [], 0
                    for ticker in members:
                        signal = signals[table.loc[ticker, "zone"]]
                        positions = grid.get_indexer(signal.index)
                        in_period = _period_mask(pd.DatetimeIndex(signal.index), period)
                        x = signal[signal_name].to_numpy(dtype=float)
                        y = lagged_values(frame[ticker].to_numpy(dtype=float), positions, lag)
                        ok = np.isfinite(x) & np.isfinite(y) & in_period
                        if ok.sum() < MIN_CORRELATION_OBS:
                            continue
                        xz, yz = _standardise(x[ok]), _standardise(y[ok])
                        if not (np.isfinite(xz).all() and np.isfinite(yz).all()):
                            continue
                        xs.append(xz)
                        ys.append(yz)
                        ts.append(positions[ok])
                        used += 1
                    row: dict[str, Any] = {"group": group, "signal": signal_name, "return_type": return_type,
                                           "lag": lag, "period": period[0] if period else "all",
                                           "n_tickers": used, "n_obs": 0, "n_days": 0, "slope": np.nan,
                                           "t_dk": np.nan, "p_dk": np.nan}
                    if used:
                        x_all, y_all, t_all = np.concatenate(xs), np.concatenate(ys), np.concatenate(ts)
                        order = np.argsort(t_all, kind="stable")
                        x_all, y_all = x_all[order], y_all[order]
                        _, time_codes = np.unique(t_all[order], return_inverse=True)
                        fit = sm.OLS(y_all, sm.add_constant(x_all)).fit(
                            cov_type="hac-groupsum", cov_kwds={"time": time_codes, "maxlags": spec.hac_lags})
                        row.update(n_obs=len(y_all), n_days=int(time_codes.max()) + 1, slope=float(fit.params[1]),
                                   t_dk=float(fit.tvalues[1]), p_dk=float(fit.pvalues[1]))
                    rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Event study
# ---------------------------------------------------------------------------------------------------------------------
def detect_events(signal: pd.DataFrame, grid: pd.DatetimeIndex, threshold: float = SPEC.event_threshold,
                  gap: int = SPEC.decluster_gap) -> pd.DataFrame:
    """Declustered power-price events of one zone: |x_T| ≥ ``threshold``, ≥ ``gap`` grid days apart.

    The first qualifying day of a cluster is kept; any later qualifying day (either sign) closer than ``gap`` grid
    days to the last *counted* event is dropped, so the [−1, +5] windows of one zone never overlap.
    ``attrs["n_raw"]`` holds the number of qualifying days before declustering.
    """
    grid = _as_grid(grid)
    x = signal[SIGNAL_DEVIATION]
    hits = x[(x >= threshold) | (x <= -threshold)].dropna()
    positions = grid.get_indexer(hits.index)
    kept: list[dict[str, Any]] = []
    last: int | None = None
    for day, pos, value in zip(hits.index, positions, hits.to_numpy()):
        if last is None or pos - last >= gap:
            kept.append({"day0": day, "pos": int(pos), "deviation": float(value),
                         "sign": SIGN_SPIKE if value > 0 else SIGN_DROP,
                         "baseload_target": float(signal.loc[day, "baseload_target"]),
                         "ma": float(signal.loc[day, "ma"])})
            last = int(pos)
    events = pd.DataFrame(kept, columns=["day0", "pos", "deviation", "sign", "baseload_target", "ma"])
    events.attrs["n_raw"] = int(len(hits))
    events.attrs["n_raw_spike"] = int((hits > 0).sum())
    events.attrs["n_raw_drop"] = int((hits < 0).sum())
    return events


def event_abnormal_returns(events: Mapping[str, pd.DataFrame], returns: pd.DataFrame, benchmark: pd.DataFrame,
                           table: pd.DataFrame, grid: pd.DatetimeIndex, spec: LeadLagSpec = SPEC,
                           model: str = MODEL_MARKET) -> pd.DataFrame:
    """One row per ticker-event: model parameters, AR per event day and the CARs of ``spec.car_windows``.

    Market model: AR = r − (α + β·r_bench) with (α, β) by OLS on the estimation window (leave-region-out benchmark).
    Constant mean: AR = r − mean(r) over the estimation window. CAR = sum of the finite ARs of the sub-window.
    """
    if model not in MODELS:
        raise ValueError(f"Unbekanntes Modell {model!r}.")
    grid = _as_grid(grid)
    lo, hi = spec.event_window
    e_lo, e_hi = spec.estimation_window
    offsets = list(range(lo, hi + 1))
    rows: list[dict[str, Any]] = []
    for ticker, meta in table.iterrows():
        zone_events = events.get(meta["zone"])
        if zone_events is None or zone_events.empty:
            continue
        r = returns[ticker].to_numpy(dtype=float)
        b = benchmark[ticker].to_numpy(dtype=float)
        for event in zone_events.itertuples(index=False):
            p0 = int(event.pos)
            if p0 + e_lo < 0 or p0 + hi >= len(grid):
                continue
            est_r, est_b = r[p0 + e_lo:p0 + e_hi + 1], b[p0 + e_lo:p0 + e_hi + 1]
            if model == MODEL_MARKET:
                ok = np.isfinite(est_r) & np.isfinite(est_b)
                if ok.sum() < spec.min_estimation_obs or np.std(est_b[ok]) == 0:
                    continue
                beta, alpha = np.polyfit(est_b[ok], est_r[ok], 1)
                resid = est_r[ok] - (alpha + beta * est_b[ok])
            else:
                ok = np.isfinite(est_r)
                if ok.sum() < spec.min_estimation_obs:
                    continue
                alpha, beta = float(est_r[ok].mean()), 0.0
                resid = est_r[ok] - alpha
            win_r, win_b = r[p0 + lo:p0 + hi + 1], b[p0 + lo:p0 + hi + 1]
            expected = alpha + beta * win_b if model == MODEL_MARKET else np.full(len(win_r), alpha)
            ar = win_r - expected
            if np.isfinite(ar).sum() < spec.min_window_obs:
                continue
            row: dict[str, Any] = {"ticker": ticker, "zone": meta["zone"], "firm_type": meta["firm_type"],
                                   "exposure": meta["exposure"], "day0": event.day0, "sign": event.sign,
                                   "deviation": event.deviation, "model": model, "alpha": float(alpha),
                                   "beta": float(beta),
                                   "sigma_est": float(np.std(resid, ddof=2 if model == MODEL_MARKET else 1)),
                                   "n_est": int(ok.sum())}
            for k, value in zip(offsets, ar):
                row[f"ar_{k:+d}"] = float(value)
            for label, a, c in spec.car_windows:
                segment = ar[a - lo:c - lo + 1]
                row[f"car_{label}"] = float(np.nansum(segment)) if np.isfinite(segment).any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_car(values: pd.DataFrame, column: str, cluster: str = "day0") -> dict[str, float]:
    """CAAR with inference clustered by event date (mean per date, then t-test / Wilcoxon across dates)."""
    data = values[[cluster, column]].dropna()
    out: dict[str, float] = {"n_obs": float(len(data)), "n_dates": 0.0, "caar": np.nan, "t": np.nan, "p": np.nan,
                             "p_wilcoxon": np.nan, "mean_pooled": np.nan, "median_pooled": np.nan,
                             "pct_positive": np.nan}
    if data.empty:
        return out
    per_date = data.groupby(cluster)[column].mean()
    out.update(n_dates=float(len(per_date)), caar=float(per_date.mean()), mean_pooled=float(data[column].mean()),
               median_pooled=float(data[column].median()), pct_positive=float((data[column] > 0).mean()))
    if len(per_date) >= 3 and per_date.std(ddof=1) > 0:
        test = stats.ttest_1samp(per_date.to_numpy(), 0.0)
        out.update(t=float(test.statistic), p=float(test.pvalue))
    if len(per_date) >= 6 and (per_date != 0).any():
        try:
            out["p_wilcoxon"] = float(stats.wilcoxon(per_date.to_numpy()).pvalue)
        except ValueError as exc:  # all differences zero after ties
            logger.debug("Wilcoxon nicht berechenbar: %s", exc)
    return out


def car_table(cars: pd.DataFrame, by: Sequence[str], spec: LeadLagSpec = SPEC,
              windows: Sequence[str] | None = None) -> pd.DataFrame:
    """:func:`summarize_car` for every combination of ``by`` and CAR window."""
    labels = list(windows) if windows is not None else [label for label, _, _ in spec.car_windows]
    rows: list[dict[str, Any]] = []
    if cars.empty:
        return pd.DataFrame(rows)
    for keys, group in cars.groupby(list(by), sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for label in labels:
            rows.append({**dict(zip(by, keys)), "window": label, **summarize_car(group, f"car_{label}")})
    return pd.DataFrame(rows)


def group_car_table(cars: pd.DataFrame, table: pd.DataFrame, spec: LeadLagSpec = SPEC,
                    windows: Sequence[str] | None = None, extra_by: Sequence[str] = ()) -> pd.DataFrame:
    """CAR table per firm type and for ``all`` (keys: model, sign, *extra_by, group)."""
    if cars.empty:
        return pd.DataFrame()
    frames = []
    for group, members in firm_groups(table).items():
        subset = cars[cars["ticker"].isin(members)].assign(group=group)
        if not subset.empty:
            frames.append(car_table(subset, ["model", "sign", *extra_by, "group"], spec, windows))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def generator_network_contrast(cars: pd.DataFrame, spec: LeadLagSpec = SPEC) -> pd.DataFrame:
    """Within-zone contrast per zone-event: mean CAR of generators − mean CAR of networks (zones with both types)."""
    rows: list[dict[str, Any]] = []
    if cars.empty:
        return pd.DataFrame(rows)
    for (model, sign), data in cars.groupby(["model", "sign"]):
        for label, _, _ in spec.car_windows:
            column = f"car_{label}"
            means = data.groupby(["zone", "day0", "firm_type"])[column].mean().unstack("firm_type")
            if FIRM_GENERATORS not in means or FIRM_NETWORKS not in means:
                continue
            diff = (means[FIRM_GENERATORS] - means[FIRM_NETWORKS]).dropna().rename("diff").reset_index()
            summary = summarize_car(diff, "diff")
            rows.append({"model": model, "sign": sign, "window": label,
                         "zones": ",".join(sorted(diff["zone"].unique())), **summary})
    return pd.DataFrame(rows)


def caar_path(cars: pd.DataFrame, table: pd.DataFrame, spec: LeadLagSpec = SPEC) -> pd.DataFrame:
    """Date-clustered mean AR per event day and its cumulative sum, per model × sign × group."""
    rows: list[dict[str, Any]] = []
    if cars.empty:
        return pd.DataFrame(rows)
    lo, hi = spec.event_window
    for group, members in firm_groups(table).items():
        subset = cars[cars["ticker"].isin(members)]
        for (model, sign), data in subset.groupby(["model", "sign"]):
            cumulative = 0.0
            for k in range(lo, hi + 1):
                per_date = data.groupby("day0")[f"ar_{k:+d}"].mean().dropna()
                mean = float(per_date.mean()) if len(per_date) else np.nan
                cumulative += 0.0 if math.isnan(mean) else mean
                rows.append({"model": model, "sign": sign, "group": group, "k": k, "aar": mean, "caar": cumulative,
                             "n_dates": len(per_date)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Inputs and orchestration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AnalysisInputs:
    """Verified inputs: adjusted closes and live mask (date × ticker, EUR sleeve) and hourly prices per zone."""

    close: pd.DataFrame
    live: pd.DataFrame
    power: Mapping[str, pd.DataFrame]
    meta: Mapping[str, Any] = field(default_factory=dict)


def load_inputs(snapshot_dir: Path | None = None, power_dir: Path = POWER_PRICE_DIR) -> AnalysisInputs:
    """Latest (or given) daily snapshot with checksum verification + the verified price file of every mapped zone.

    Raises:
        LeadLagDataError: a sleeve ticker is missing in the snapshot or a mapped zone has no active price file.
    """
    directory = snapshot_dir if snapshot_dir is not None else latest_snapshot_dir()
    snapshot = load_snapshot(directory, verify=True)
    tickers = [member.ticker for member in EU_UTILITY_UNIVERSE]
    if missing := sorted(set(tickers) - set(snapshot.tickers)):
        raise LeadLagDataError(f"Snapshot {directory.name} ohne {missing}.")
    close = snapshot.wide("close")[tickers]
    live = snapshot.live().reindex(columns=tickers).fillna(False).astype(bool)
    manifest = read_manifest(power_dir)
    zones = sorted({a.zone for a in POWER_ZONE_ASSIGNMENTS})
    if inactive := [zone for zone in zones if zone not in manifest["zones"]]:
        raise LeadLagDataError(f"Zonen ohne Preisdatei: {inactive} - `python3 -m src.data.entsoe_fetcher --zones "
                               f"{' '.join(inactive)}` ausführen.")
    power = {zone: load_power_prices(zone, directory=power_dir) for zone in zones}
    meta = {
        "snapshot": {"dir": directory.name, "snapshot_id": snapshot.manifest.get("snapshot_id"),
                     "fingerprint": snapshot.fingerprint,
                     "content_sha256_adjusted": snapshot.manifest["content_sha256"]["adjusted"]},
        "power": {zone: {"file": manifest["zones"][zone]["file"], "sha256": manifest["zones"][zone]["sha256"]}
                  for zone in zones},
    }
    return AnalysisInputs(close=close, live=live, power=power, meta=meta)


def _signal_summary(zone: str, signal: pd.DataFrame, events: pd.DataFrame, grid_days: int) -> dict[str, Any]:
    x = signal[SIGNAL_DEVIATION].dropna()
    quantiles = x.quantile([0.01, 0.05, 0.5, 0.95, 0.99]) if len(x) else pd.Series(dtype=float)
    return {
        "zone": zone, "grid_days": grid_days, "signal_days": len(signal), "with_deviation": len(x),
        "first": str(x.index.min().date()) if len(x) else None, "mean": float(x.mean()) if len(x) else np.nan,
        "std": float(x.std()) if len(x) > 1 else np.nan,
        **{f"q{int(q * 100):02d}": float(v) for q, v in quantiles.items()},
        "raw_spike_days": events.attrs.get("n_raw_spike", 0), "raw_drop_days": events.attrs.get("n_raw_drop", 0),
        "events_spike": int((events["sign"] == SIGN_SPIKE).sum()),
        "events_drop": int((events["sign"] == SIGN_DROP).sum()),
    }


def run_analysis(inputs: AnalysisInputs, spec: LeadLagSpec = SPEC) -> dict[str, Any]:
    """Full pipeline on verified inputs → nested result dict (frames stay frames; see :func:`summary_to_json`)."""
    table = ticker_table()
    tickers = table.index.tolist()
    grid = trading_grid(inputs.live[tickers], spec.calendar_quorum)
    returns_raw = grid_returns(inputs.close[tickers], inputs.live[tickers], grid, spec.max_return_gap)
    benchmark = leave_region_out_benchmark(returns_raw, table["region"].to_dict())
    returns = {RETURN_RAW: returns_raw, RETURN_RELATIVE: returns_raw - benchmark}

    zones = sorted(table["zone"].unique())
    signals = {zone: build_power_signal(daily_baseload(inputs.power[zone]), grid, spec) for zone in zones}
    events = {zone: detect_events(signals[zone], grid, spec.event_threshold, spec.decluster_gap) for zone in zones}
    signal_summary = pd.DataFrame([_signal_summary(z, signals[z], events[z], len(grid)) for z in zones])

    xcorr = cross_correlations(signals, returns, table, grid, spec)
    pooled = pd.concat([pooled_correlations(signals, returns, table, grid, spec)]
                       + [pooled_correlations(signals, returns, table, grid, spec, period=p) for p in spec.subperiods],
                       ignore_index=True)

    cars = pd.concat([event_abnormal_returns(events, returns_raw, benchmark, table, grid, spec, model)
                      for model in MODELS], ignore_index=True)
    primary = cars[cars["model"] == MODEL_MARKET] if not cars.empty else cars
    car_groups = group_car_table(cars, table, spec)
    if not car_groups.empty:
        car_groups["p_bh"] = np.nan
        for _, family in car_groups.groupby("model"):
            valid = family["p"].notna()
            if valid.any():
                car_groups.loc[family.index[valid], "p_bh"] = multipletests(
                    family.loc[valid, "p"], alpha=spec.fdr_q, method="fdr_bh")[1]
    car_exposure = car_table(primary, ["model", "sign", "exposure"], spec, ["[-1,+5]", "[0,0]", "[+1,+5]"])
    car_zones = car_table(primary, ["model", "sign", "zone"], spec, ["[-1,+5]", "[0,0]", "[+1,+5]"])
    car_tickers = car_table(primary, ["model", "sign", "firm_type", "ticker"], spec, ["[-1,+5]"])
    contrast = generator_network_contrast(cars, spec)
    path = caar_path(cars, table, spec)

    periods = []
    for label, first, last in spec.subperiods:
        in_period = primary[(primary["day0"] >= pd.Timestamp(first)) & (primary["day0"] <= pd.Timestamp(last))]
        sub = group_car_table(in_period.assign(period=label), table, spec, ["[-1,+5]", "[0,0]", "[+1,+5]"],
                              extra_by=["period"])
        periods.append(sub)
    car_periods = pd.concat(periods, ignore_index=True) if periods else pd.DataFrame()

    sensitivity = []
    for threshold in spec.sensitivity_thresholds:
        alt_events = {z: detect_events(signals[z], grid, threshold, spec.decluster_gap) for z in zones}
        alt_cars = event_abnormal_returns(alt_events, returns_raw, benchmark, table, grid, spec, MODEL_MARKET)
        alt = group_car_table(alt_cars, table, spec, ["[-1,+5]", "[0,0]", "[+1,+5]"])
        if not alt.empty:
            sensitivity.append(alt.assign(threshold=threshold))
    car_sensitivity = pd.concat(sensitivity, ignore_index=True) if sensitivity else pd.DataFrame()

    event_list = pd.concat([ev.assign(zone=z) for z, ev in events.items() if not ev.empty], ignore_index=True)
    n_tests = {
        "cross_correlation_per_ticker": int(xcorr["hac_p"].notna().sum()),
        "pooled_correlation": int(pooled["p_dk"].notna().sum()),
        "event_study_groups": int(car_groups["p"].notna().sum()) if not car_groups.empty else 0,
        "event_study_zones_exposures_tickers": int(sum(t["p"].notna().sum() for t in (car_exposure, car_zones,
                                                                                         car_tickers) if not t.empty)),
        "event_study_contrast_subperiod_sensitivity": int(sum(
            t["p"].notna().sum() for t in (contrast, car_periods, car_sensitivity) if not t.empty)),
    }
    return {
        "spec": spec, "table": table, "grid": grid, "signals": signals, "events": event_list,
        "signal_summary": signal_summary, "xcorr": xcorr, "pooled": pooled, "cars": cars,
        "car_groups": car_groups, "car_exposure": car_exposure, "car_zones": car_zones, "car_tickers": car_tickers,
        "contrast": contrast, "caar_path": path, "car_periods": car_periods, "car_sensitivity": car_sensitivity,
        "n_tests": n_tests, "meta": dict(inputs.meta),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Serialisation and report
# ---------------------------------------------------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return [_jsonable(r) for r in value.to_dict(orient="records")]
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else (value.isoformat() if value.tzinfo else str(value.date()))
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else round(float(value), 8)
    if value is pd.NaT:
        return None
    return value


def headline(result: Mapping[str, Any]) -> dict[str, Any]:
    """Compact key numbers: pooled correlations (deviation signal) and group CARs [−1,+5] of the market model."""
    pooled = result["pooled"]
    corr = pooled[(pooled["signal"] == SIGNAL_DEVIATION) & (pooled["period"] == "all")]
    out: dict[str, Any] = {"pooled_correlation_deviation": {}, "car_market_model": {}}
    for (group, rtype), data in corr.groupby(["group", "return_type"]):
        out["pooled_correlation_deviation"].setdefault(group, {})[rtype] = {
            f"lag{int(r.lag):+d}": {"r": r.slope, "t_dk": r.t_dk, "p_dk": r.p_dk, "n_obs": r.n_obs}
            for r in data.itertuples()}
    cars = result["car_groups"]
    if not cars.empty:
        mm = cars[(cars["model"] == MODEL_MARKET) & (cars["window"].isin(["[-1,+5]", "[0,0]", "[+1,+5]"]))]
        for r in mm.itertuples():
            out["car_market_model"].setdefault(r.sign, {}).setdefault(r.group, {})[r.window] = {
                "caar": r.caar, "t": r.t, "p": r.p, "p_bh": r.p_bh, "n_dates": r.n_dates, "n_obs": r.n_obs}
    return out


def summary_to_json(result: Mapping[str, Any], *, generated_at: datetime | None = None,
                    commit: str | None = None) -> dict[str, Any]:
    """JSON-ready summary (aggregates, per-ticker correlations, event list; no per-ticker-event rows)."""
    spec: LeadLagSpec = result["spec"]
    grid: pd.DatetimeIndex = result["grid"]
    events = result["events"]
    return _jsonable({
        "title": "Power lead-lag & event study: ENTSO-E day-ahead prices vs. EUR utility returns",
        "status": "exploratory measurement - no strategy, no DSR trial; data/dsr_trial_log.json untouched",
        "generated_at_utc": (generated_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "code_commit": commit,
        "spec": asdict(spec), "spec_sha256": spec.sha256(),
        "inputs": result["meta"],
        "grid": {"n_days": len(grid), "first": grid.min(), "last": grid.max()},
        "tickers": result["table"].reset_index(),
        "headline": headline(result),
        "signal_summary": result["signal_summary"],
        "events": events[["zone", "day0", "sign", "deviation", "baseload_target", "ma"]] if not events.empty else [],
        "cross_correlation": result["xcorr"],
        "pooled_correlation": result["pooled"],
        "event_study": {
            "n_ticker_events": {m: int((result["cars"]["model"] == m).sum()) for m in MODELS}
            if not result["cars"].empty else {},
            "groups": result["car_groups"], "exposures": result["car_exposure"], "zones": result["car_zones"],
            "tickers": result["car_tickers"], "contrast_generators_minus_networks": result["contrast"],
            "caar_path": result["caar_path"], "subperiods": result["car_periods"],
            "sensitivity": result["car_sensitivity"],
        },
        "n_tests": {**result["n_tests"], "total": int(sum(result["n_tests"].values()))},
    })


def _num(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{value:.{digits}f}".replace("-", "−")


def _pct(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{100 * value:+.{digits}f} %".replace("-", "−")


def _p(value: Any) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def _md_table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _stars(p: Any) -> str:
    if p is None or not isinstance(p, float) or not math.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _car_cell(r: Any) -> str:
    return f"{_pct(r.caar)} (t {_num(r.t, 2)}{_stars(r.p)}, {int(r.n_dates)} Tage)"


def _manual_block(existing: str | None) -> str:
    if existing and MANUAL_BEGIN in existing and MANUAL_END in existing:
        start = existing.index(MANUAL_BEGIN)
        end = existing.index(MANUAL_END) + len(MANUAL_END)
        return existing[start:end]
    return (f"{MANUAL_BEGIN}\n## 0. Befund\n\n_Noch nicht kommentiert - wird nach Sichtung der Tabellen von Hand "
            f"ergänzt; dieser Block bleibt bei jeder Neuerzeugung erhalten._\n{MANUAL_END}")


def render_markdown(result: Mapping[str, Any], summary: Mapping[str, Any], existing: str | None = None) -> str:
    """Report ``docs/POWER_LEAD_LAG_RESULTS.md``; the manual block of ``existing`` is carried over verbatim."""
    spec: LeadLagSpec = result["spec"]
    lags = list(spec.lags)
    windows = ["[-1,+5]", "[-1,-1]", "[0,0]", "[0,+1]", "[+1,+5]"]
    group_order = [FIRM_GENERATORS, FIRM_NETWORKS, FIRM_GRID_RETAIL, GROUP_ALL]
    parts: list[str] = []
    snap = summary["inputs"].get("snapshot", {})
    parts.append(
        "# Power Lead-Lag & Event Study: Day-Ahead-Preise → EUR-Versorger\n\n"
        f"Erzeugt {summary['generated_at_utc']} von `src/analysis/power_lead_lag_analysis.py` · Code-Commit "
        f"`{(summary['code_commit'] or 'unbekannt')[:10]}` · Spezifikation `{spec.version}` (SHA-256 "
        f"`{summary['spec_sha256'][:16]}`) · Aktien-Snapshot `{snap.get('dir')}` (Fingerprint "
        f"`{str(snap.get('fingerprint'))[:12]}`) · 10 ENTSO-E-Zonen (SHA-256 je Datei in der JSON).\n\n"
        "**Explorative Messung, kein DSR-Trial:** keine Handelsregel, kein Sharpe, keine Parametersuche; die "
        "Spezifikation wurde vor dem ersten Lauf auf echten Daten committet (blind). `data/dsr_trial_log.json` "
        "unverändert. Tabellen und Zahlen sind generiert (`data/fundamental/lead_lag_summary.json`); nur Abschnitt 0 "
        "ist von Hand geschrieben.")
    parts.append(_manual_block(existing))

    grid = summary["grid"]
    parts.append(
        "## 1. Design (vorab eingefroren)\n\n" + _md_table(["Baustein", "Festlegung"], [
            ("Handelsraster", f"EUR-Sleeve-Kalender (≥ {spec.calendar_quorum:.0%} der 25 Titel mit Kurs), "
                              f"{grid['n_days']} Tage {grid['first']} → {grid['last']}"),
            ("Signaltag T", "Handelstag, dessen nächster Handelstag T⁺ der nächste Kalendertag ist; Preis für T⁺ "
                            "publiziert T 13:00 CET/CEST < Schluss T 17:30 CET/CEST (je Zeile geprüft). Freitage/"
                            "Vorfeiertage: Preis des nächsten Handelstags erst am Wochenende/Feiertag → kein Signal"),
            ("Baseload B(D)", "Mittel aller Stunden des CET/CEST-Liefertags, nur vollständige Tage"),
            ("Signal x_T (primär)", f"B(T⁺)/MA{spec.ma_window}(T⁺) − 1; MA über die {spec.ma_window} Handelstage vor "
                                    f"T⁺ (alle vor T 13:00 publiziert), MA ≥ {spec.price_floor_eur_mwh:g} EUR/MWh"),
            ("Signal d_T (sekundär)", "B(T⁺)/B(T) − 1 (B(T) ≥ 5 EUR/MWh)"),
            ("Renditen", "einfache Total-Return-Renditen (adjustierter Schluss) auf dem Raster; Lag k = Rendite des "
                         "k-ten Handelstags nach T; k = 0 enthält die Publikation, k = −1 = Placebo"),
            ("Relative Rendite", "Rendite − gleichgewichteter Sleeve ohne die eigene Strom-Region "
                                 "(DE_LU+AT, ES+PT, IT-Zonen, FR, BE, FI)"),
            ("Kreuzkorrelation", f"Pearson, Spearman, HAC-t (Newey-West {spec.hac_lags} Lags); BH q = "
                                 f"{spec.fdr_q:.0%} je Familie Signal × Renditetyp (25 × {len(lags)} Tests); gepoolt: "
                                 "Driscoll-Kraay je Firmentyp"),
            ("Ereignis", f"|x_T| ≥ {spec.event_threshold:.0%}, je Zone entclustert (≥ {spec.decluster_gap} "
                         f"Handelstage Abstand); Tag 0 = T; Sensitivität "
                         f"{', '.join(f'{t:.0%}' for t in spec.sensitivity_thresholds)}"),
            ("Abnormale Rendite", f"Marktmodell (primär) gegen den Leave-Region-out-Benchmark, Schätzfenster "
                                  f"[{spec.estimation_window[0]}, {spec.estimation_window[1]}] (≥ "
                                  f"{spec.min_estimation_obs} Beob.); Constant-Mean-Modell (absolut) sekundär"),
            ("Inferenz CAR", "Mittel je Ereignisdatum, t-Test + Wilcoxon über Daten (Cluster = Datum)"),
            ("Firmentypen", "aus `power_zone_mapping` (vor Datenkontakt): Erzeuger = integriert + erneuerbar (17), "
                            "Netze = Strom-/Gas-ÜNB/-Verteilnetz (7), grid_retail = E.ON (1)"),
        ]))

    ss = result["signal_summary"]
    parts.append(
        "## 2. Signal je Zone (x_T = Abweichung vom 20-Tage-Mittel)\n\n" + _md_table(
            ["Zone", "Signaltage", "mit x_T", "ab", "Median", "P5 / P95", "P1 / P99", "Tage ≥ +30 %",
             "Tage ≤ −30 %", "Events Spike", "Events Drop"],
            [(r.zone, r.signal_days, r.with_deviation, r.first, _pct(r.q50, 1), f"{_pct(r.q05, 1)} / {_pct(r.q95, 1)}",
              f"{_pct(r.q01, 1)} / {_pct(r.q99, 1)}", r.raw_spike_days, r.raw_drop_days, r.events_spike,
              r.events_drop) for r in ss.itertuples()])
        + f"\n\nSignaltage = {ss['signal_days'].iloc[0]} von {grid['n_days']} Handelstagen "
          f"({ss['signal_days'].iloc[0] / grid['n_days']:.0%}); Events nach Entclusterung.")

    pooled = result["pooled"]
    def pooled_rows(signal: str, period: str) -> list[list[Any]]:
        rows: list[list[Any]] = []
        for rtype in RETURN_TYPES:
            for group in group_order:
                data = pooled[(pooled["signal"] == signal) & (pooled["period"] == period)
                              & (pooled["return_type"] == rtype) & (pooled["group"] == group)].set_index("lag")
                if data.empty:
                    continue
                cells = [f"{_num(data.loc[k, 'slope'])} ({_num(data.loc[k, 't_dk'], 2)}{_stars(data.loc[k, 'p_dk'])})"
                         if k in data.index else "–" for k in lags]
                rows.append([rtype, group, int(data["n_tickers"].max()), int(data["n_obs"].max()), *cells])
        return rows
    lag_header = [f"Lag {k:+d}" + (" (Placebo)" if k < 0 else " (T)" if k == 0 else "") for k in lags]
    parts.append(
        "## 3. Kreuzkorrelation\n\n### 3.1 Gepoolt je Firmentyp - Signal x_T (Abweichung vom MA20)\n\n"
        "Zelle: gepoolte Korrelation (Driscoll-Kraay-t); * p < 0.05, ** < 0.01, *** < 0.001.\n\n"
        + _md_table(["Rendite", "Gruppe", "Titel", "Beob.", *lag_header], pooled_rows(SIGNAL_DEVIATION, "all"))
        + "\n\n### 3.2 Gepoolt - Signal d_T (Tagesveränderung B(T⁺)/B(T) − 1)\n\n"
        + _md_table(["Rendite", "Gruppe", "Titel", "Beob.", *lag_header], pooled_rows(SIGNAL_DOD, "all")))
    for label, _, _ in spec.subperiods:
        parts.append(f"### 3.3 Teilperiode {label} - Signal x_T\n\n"
                     + _md_table(["Rendite", "Gruppe", "Titel", "Beob.", *lag_header],
                                 pooled_rows(SIGNAL_DEVIATION, label)))

    xcorr = result["xcorr"]
    def ticker_rows(signal: str, rtype: str) -> list[list[Any]]:
        rows: list[list[Any]] = []
        data = xcorr[(xcorr["signal"] == signal) & (xcorr["return_type"] == rtype)]
        for ticker, meta in result["table"].iterrows():
            t = data[data["ticker"] == ticker].set_index("lag")
            cells = []
            for k in lags:
                if k not in t.index or not math.isfinite(t.loc[k, "pearson_r"]):
                    cells.append("–")
                    continue
                mark = "†" if t.loc[k, "bh_reject"] else ""
                cells.append(f"{_num(t.loc[k, 'pearson_r'])}{_stars(t.loc[k, 'hac_p'])}{mark}")
            n = int(t["n"].max()) if len(t) else 0
            rows.append([ticker, meta["zone"], meta["firm_type"], n, *cells])
        return rows
    parts.append(
        "### 3.4 Je Titel - Pearson r, Signal x_T, Rohrenditen\n\n* HAC-p < 0.05 (** < 0.01, *** < 0.001), "
        "† = hält Benjamini-Hochberg (q = 5 %) über die 125 Tests der Familie.\n\n"
        + _md_table(["Titel", "Zone", "Typ", "n", *lag_header], ticker_rows(SIGNAL_DEVIATION, RETURN_RAW))
        + "\n\n### 3.5 Je Titel - Pearson r, Signal x_T, relative Renditen (vs. Leave-Region-out)\n\n"
        + _md_table(["Titel", "Zone", "Typ", "n", *lag_header], ticker_rows(SIGNAL_DEVIATION, RETURN_RELATIVE)))
    bh = xcorr.groupby(["signal", "return_type"]).agg(tests=("hac_p", "count"),
                                                      nominal=("hac_p", lambda s: int((s < 0.05).sum())),
                                                      bh=("bh_reject", "sum")).reset_index()
    parts.append("### 3.6 Multiple Testing je Familie\n\n" + _md_table(
        ["Signal", "Rendite", "Tests", "nominal p < 0.05", "erwartet unter H0", "BH-signifikant (q = 5 %)"],
        [(r.signal, r.return_type, r.tests, r.nominal, f"{0.05 * r.tests:.1f}", int(r.bh)) for r in bh.itertuples()]))

    cars = result["car_groups"]
    n_events = summary["event_study"].get("n_ticker_events", {})
    def car_rows(frame: pd.DataFrame, model: str, key: str, keys: Sequence[str],
                 wins: Sequence[str]) -> list[list[Any]]:
        rows: list[list[Any]] = []
        if frame.empty:
            return rows
        for sign in SIGNS:
            for value in keys:
                data = frame[(frame["model"] == model) & (frame["sign"] == sign) & (frame[key] == value)]
                if data.empty:
                    continue
                data = data.set_index("window")
                n_obs = int(data["n_obs"].max())
                rows.append([sign, value, n_obs, *[_car_cell(data.loc[w]) if w in data.index else "–" for w in wins]])
        return rows
    parts.append(
        "## 4. Event-Study (|x_T| ≥ 30 %, Fenster [−1, +5])\n\n"
        f"Titel-Ereignisse: Marktmodell {n_events.get(MODEL_MARKET, 0)}, Constant-Mean "
        f"{n_events.get(MODEL_CONSTANT_MEAN, 0)}. Zelle: CAAR (datum-geclustert, t; * p < 0.05) und Anzahl "
        "Ereignisdaten. [+1,+5] = Drift ab Schluss T (handelbar, da Preis um 13:00 bekannt).\n\n"
        "### 4.1 Marktmodell vs. Leave-Region-out-Benchmark (primär, sektorneutral)\n\n"
        + _md_table(["Ereignis", "Gruppe", "Titel-Ev.", *windows], car_rows(cars, MODEL_MARKET, "group", group_order,
                                                                            windows))
        + "\n\n### 4.2 Constant-Mean-Modell (absolute Reaktion inkl. Markt/Sektor)\n\n"
        + _md_table(["Ereignis", "Gruppe", "Titel-Ev.", *windows],
                    car_rows(cars, MODEL_CONSTANT_MEAN, "group", group_order, windows)))

    contrast = result["contrast"]
    if not contrast.empty:
        parts.append("### 4.3 Kontrast Erzeuger − Netze innerhalb derselben Zone und desselben Ereignisses\n\n"
                     + _md_table(["Modell", "Ereignis", "Fenster", "Zonen", "Zonen-Ereignisse", "Differenz", "t", "p",
                                  "p Wilcoxon"],
                                 [(r.model, r.sign, r.window, r.zones, int(r.n_obs), _pct(r.caar), _num(r.t, 2),
                                   _p(r.p), _p(r.p_wilcoxon)) for r in contrast.itertuples()
                                  if r.window in ("[-1,+5]", "[0,0]", "[+1,+5]")]))
    short = ["[-1,+5]", "[0,0]", "[+1,+5]"]
    zones_order = sorted(result["table"]["zone"].unique())
    parts.append("### 4.4 Je Zone (Marktmodell, alle Titel der Zone)\n\n"
                 + _md_table(["Ereignis", "Zone", "Titel-Ev.", *short],
                             car_rows(result["car_zones"], MODEL_MARKET, "zone", zones_order, short))
                 + "\n\n### 4.5 Je Exposure-Kategorie (Marktmodell)\n\n"
                 + _md_table(["Ereignis", "Exposure", "Titel-Ev.", *short],
                             car_rows(result["car_exposure"], MODEL_MARKET, "exposure",
                                      sorted(result["table"]["exposure"].unique()), short)))
    ct = result["car_tickers"]
    if not ct.empty:
        rows = []
        for ticker, meta in result["table"].iterrows():
            cells = []
            for sign in SIGNS:
                d = ct[(ct["ticker"] == ticker) & (ct["sign"] == sign)]
                cells.append(f"{_pct(d['caar'].iloc[0])} ({_num(d['t'].iloc[0], 2)}, n {int(d['n_obs'].iloc[0])})"
                             if len(d) else "–")
            rows.append([ticker, meta["zone"], meta["firm_type"], *cells])
        parts.append("### 4.6 Je Titel, CAR [−1,+5] (Marktmodell)\n\n"
                     + _md_table(["Titel", "Zone", "Typ", "Spike: CAAR (t, n)", "Drop: CAAR (t, n)"], rows))
    path = result["caar_path"]
    if not path.empty:
        rows = []
        for sign in SIGNS:
            for group in (FIRM_GENERATORS, FIRM_NETWORKS):
                d = path[(path["model"] == MODEL_MARKET) & (path["sign"] == sign) & (path["group"] == group)]
                if len(d):
                    rows.append([sign, group, *[_pct(v) for v in d.sort_values("k")["caar"]]])
        lo, hi = spec.event_window
        parts.append("### 4.7 CAAR-Pfad (Marktmodell, kumuliert ab Tag −1)\n\n"
                     + _md_table(["Ereignis", "Gruppe", *[f"{k:+d}" for k in range(lo, hi + 1)]], rows))
    periods = result["car_periods"]
    if not periods.empty:
        rows = []
        for label, _, _ in spec.subperiods:
            for sign in SIGNS:
                for group in (FIRM_GENERATORS, FIRM_NETWORKS, GROUP_ALL):
                    d = periods[(periods["period"] == label) & (periods["sign"] == sign)
                                & (periods["group"] == group)].set_index("window")
                    if len(d):
                        rows.append([label, sign, group, int(d["n_obs"].max()),
                                     *[_car_cell(d.loc[w]) if w in d.index else "–" for w in short]])
        parts.append("### 4.8 Teilperioden (Marktmodell)\n\n"
                     + _md_table(["Periode", "Ereignis", "Gruppe", "Titel-Ev.", *short], rows))
    sens = result["car_sensitivity"]
    if not sens.empty:
        rows = []
        for threshold in spec.sensitivity_thresholds:
            for sign in SIGNS:
                for group in (FIRM_GENERATORS, FIRM_NETWORKS, GROUP_ALL):
                    d = sens[(sens["threshold"] == threshold) & (sens["sign"] == sign)
                             & (sens["group"] == group)].set_index("window")
                    if len(d):
                        rows.append([f"±{threshold:.0%}", sign, group, int(d["n_obs"].max()),
                                     *[_car_cell(d.loc[w]) if w in d.index else "–" for w in short]])
        parts.append("### 4.9 Sensitivität der Schwelle (Marktmodell)\n\n"
                     + _md_table(["Schwelle", "Ereignis", "Gruppe", "Titel-Ev.", *short], rows))

    n_tests = summary["n_tests"]
    bh_groups = cars[(cars["model"] == MODEL_MARKET) & (cars["p_bh"] < spec.fdr_q)] if not cars.empty else cars
    n_group_tests = int((cars["model"] == MODEL_MARKET).sum()) if not cars.empty else 0
    parts.append(
        "## 5. Multiple Testing\n\n"
        + _md_table(["Familie", "Tests"], [(k, v) for k, v in n_tests.items()])
        + f"\n\nEvent-Study-Gruppentabelle (Marktmodell, BH q = 5 % über {n_group_tests} Tests): "
          f"{len(bh_groups)} signifikant"
        + (": " + ", ".join(f"{r.sign}/{r.group}/{r.window}" for r in bh_groups.itertuples()) if len(bh_groups) else "")
        + ". Alle Tests zählen als Vorab-Exploration, falls aus diesem Befund ein Trial (N ≥ 6) registriert wird.")
    parts.append(
        "## 6. Grenzen (ex ante bekannt)\n\n"
        "- **Keine Überraschungsgröße:** x_T misst den DA-Preis gegen ein 20-Tage-Mittel, nicht gegen die Erwartung "
        "des Marktes. Wetterprognosen und Forwards kennen einen Großteil der Abweichung vor der Auktion; Reaktionen vor "
        "Tag 0 (Lag −1) sind deshalb Antizipation, kein Leakage.\n"
        "- **Primärzone je Titel:** Mehrzonen-Exposition (Fortum SE, EDPR USA, Enel Endesa/LatAm, RWE/ENGIE "
        "international) verdünnt jede Reaktion; Absicherungsquoten (Terminverkäufe 1-3 Jahre voraus) dämpfen die "
        "Wirkung von Spot-Preisen auf den Unternehmenswert zusätzlich.\n"
        "- **Überlappende Information:** gekoppelte Zonen bewegen sich gemeinsam (2021-2023 europaweit); das Datum-"
        "Clustering deckt Ereignisse verschiedener Zonen am selben Tag ab, die Leave-Region-out-Rendite entfernt "
        "gemeinsame Sektorbewegungen - und damit auch einen europaweit gemeinsamen Preiseffekt.\n"
        "- **Kalender:** Freitage/Vorfeiertage fehlen als Signaltage (≈ 21 %); nationale Feiertage an geöffneten "
        "Börsen (z. B. Pfingstmontag) drücken B(T⁺) - ein vorhersehbarer Kalendereffekt.\n"
        "- **Kurse:** Tagesschlusskurse (Yahoo) ohne Intraday-Zeitstempel; die Reaktion im Fenster 13:00-17:30 ist von "
        "der Vormittagsbewegung nicht zu trennen. 2020-2026 ist für den EUR-Sleeve als Holdout verbraucht (§4d).")
    parts.append(
        "## 7. Reproduktion\n\n```bash\n"
        "docker compose --profile research run --rm bot-research python3 -m src.data.entsoe_fetcher --verify\n"
        "docker compose --profile research run --rm bot-research python3 -m src.analysis.power_lead_lag_analysis\n"
        "docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_power_lead_lag_analysis.py\n"
        "```")
    return "\n\n".join(parts) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_outputs(result: Mapping[str, Any], json_path: Path = SUMMARY_PATH, md_path: Path = REPORT_PATH,
                  commit: str | None = None) -> dict[str, Any]:
    """Write the JSON summary and the Markdown report (keeping the manual block of an existing report)."""
    summary = summary_to_json(result, commit=commit)
    _atomic_write_text(json_path, json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    existing = md_path.read_text(encoding="utf-8") if md_path.is_file() else None
    _atomic_write_text(md_path, render_markdown(result, summary, existing))
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def _print_headline(result: Mapping[str, Any]) -> None:
    pooled = result["pooled"]
    view = pooled[(pooled["signal"] == SIGNAL_DEVIATION) & (pooled["period"] == "all")]
    table = view.pivot_table(index=["return_type", "group"], columns="lag", values="slope")
    print("\nGepoolte Korrelation x_T ↔ Rendite (Lag in Handelstagen):\n" + table.round(4).to_string())
    cars = result["car_groups"]
    if not cars.empty:
        mm = cars[(cars["model"] == MODEL_MARKET) & (cars["window"].isin(["[-1,+5]", "[0,0]", "[+1,+5]"]))]
        print("\nEvent-Study (Marktmodell, CAAR datum-geclustert):\n"
              + mm[["sign", "group", "window", "n_obs", "n_dates", "caar", "t", "p", "p_bh"]].round(5).to_string(
                  index=False))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Lead-Lag- und Event-Study DA-Strompreis → EUR-Versorger (explorativ).")
    parser.add_argument("--snapshot", type=Path, default=None, help="Snapshot-Verzeichnis (Default: neuester)")
    parser.add_argument("--power-dir", type=Path, default=POWER_PRICE_DIR, help="Verzeichnis der Strompreise")
    parser.add_argument("--json", type=Path, default=SUMMARY_PATH, help="JSON-Summary")
    parser.add_argument("--md", type=Path, default=REPORT_PATH, help="Markdown-Report")
    parser.add_argument("--no-write", action="store_true", help="nur ausgeben, nichts schreiben")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        inputs = load_inputs(args.snapshot, args.power_dir)
        result = run_analysis(inputs)
    except (LeadLagDataError, FileNotFoundError, OSError) as exc:
        logger.error("❌ %s", exc)
        return 3
    _print_headline(result)
    if not args.no_write:
        summary = write_outputs(result, args.json, args.md, commit=read_git_commit())
        logger.info("✅ %s + %s geschrieben (%d Tests).", args.json, args.md, summary["n_tests"]["total"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
