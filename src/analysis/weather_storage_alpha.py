"""Weather-shift × gas-storage alpha on TTF (EOD, 2-5 trading days) - registered trial N = 7.

Alt-data module 2, branch ``feature/agsi-weather-delta-engine`` (DOCUMENTATION.md §4p). The first contact of the AGSI+
storage layer (``src.data.agsi_fetcher``) and the forecast delta layer (``src.data.weather_forecast_delta``) with
prices. Registered as trial **N = 7** of ``data/dsr_trial_log.json`` (prior N = 6 on the research server after the
transfer of trial #6), run exactly once with ``--confirm-trial``. The specification ``SPEC``
(``agsi-weather-v1-2026-09-30``) is hashed, pinned here (``FROZEN_SPEC_SHA256``) and in
``tests/test_agsi_weather_engine.py``, and committed before the first run on real TTF returns.

Hypothesis
----------
When the newest ECMWF run turns *next week* markedly colder (warmer) than the run of the day before while European gas
storage is below (above) its 5-year seasonal norm, TTF gas drifts up (down) over the following trading days - the
weather shift meets a storage buffer that cannot absorb it:

* LONG  TTF  ⇔ Δ_t < −2.0 °C  ∧  STI_t < 0
* SHORT TTF  ⇔ Δ_t > +2.0 °C  ∧  STI_t > 0

Δ_t = F_t(t+7) − F_{t−1}(t+7) (NW-Europe gas-demand weighted daily mean 2 m temperature, ECMWF IFS HRES 00 UTC runs,
``weather_forecast_delta``); STI_t = EU4 (DE+NL+FR+IT) storage fill level of the latest published gas day minus its
5-year seasonal mean (``agsi_fetcher``).

Clock (every step checked row by row - :class:`WeatherStorageStudyError`)
---------------------------------------------------------------------------
Decision τ_t = trading day t 16:30 Europe/Brussels (before the ICE Endex TTF settlement window 17:00-17:15 CET). Inputs
must be available strictly before τ_t: the 00 UTC runs of t and t−1 (``run_available_utc`` = init + 10 h ≈ noon), the
storage of the latest gas day published by τ_t (gas day D published D+1 23:00 CET → normally D = t−2; older than 4 days
→ no signal). Entry = TTF settlement of t (trade-at-settlement), exits = settlements of the 2nd, 3rd and 5th next grid
day. The settlement of t is published only after τ_t (18:00 CET in the commodity layer) - checked.

Returns and costs
-----------------
TTF = the roll-neutralised front-month series of ``futures_fetcher`` (Yahoo TTF=F; changes inside the roll window
f−2…f are set to 0 - no contango is booked). Sleeve return r_h = Σ_{k=1..h} ΔP_{t+k} / P_t (bps of the entry notional).
**Primary cell = the ladder**: each event is split into three equal sleeves exiting at T+2, T+3 and T+5 (the registered
holding horizons); ladder return = mean of the three sleeve returns. Costs per sleeve round trip: 5 bps spread +
slippage (trade-at-settlement, both fills) + 1.25 EUR per 730-MWh lot and fill; a sleeve whose holding window contains
a roll-window day pays one more round trip (roll). No FTT on futures. Sensitivity 0 / 2 / 10 / 25 bps.

Inference and verdict (pre-registered)
--------------------------------------
Event means in trade direction; SE = max(Newey-West (5 lags), iid) on the date-ordered events (overlapping holding
windows of consecutive signal days), Student-t on n − 1 degrees of freedom. Strategy book: capital = 3 units, each
event trades 1 unit (three ⅓ sleeves), at most 3 concurrent events (later signals are skipped and counted), daily MtM
net of costs; Sharpe × √252; DSR (Bailey & López de Prado 2014) with N = 7.

PASS ⇔ (a) ladder gross mean > 0 with t ≥ 1.96; (b) ladder net mean > 0 at the primary cost; (c) long and short events
each > 0 (gross); (d) both sub-periods (2024-03-15 → 2025-06-30, 2025-07-01 → 2026-09-25) > 0 (gross); (e) mean excess
over the storage-regime baseline > 0 (event return minus the mean ladder return of *all* sample days of the same STI
sign in the same direction - the weather shift must add to the storage-regime drift); (f) strategy DSR (N = 7) ≥ 95 %;
(g) ≥ 30 events with ≥ 10 per side. A PASS qualifies a pre-registered **forward** paper test only (paper §6.2), never a
live signal. Report-only cells (BH, q = 5 %): single horizons, day-0 reaction (settlement t−1 → t: priced before
entry?), pre-signal placebo (t−3 → t−1), Δ-only and regime baselines, heating season, thresholds ±1.5 / ±3.0 °C, GFS
agreement, gas-exposed utilities (clean-spark earners RWE, ENGI, ENEL, IBE, NTGY, ELE; raw and vs. EXH9.DE).

Trial protocol
--------------
Without ``--confirm-trial`` only the pre-flight runs (exit 6): spec hash = pinned, data present and verified, study
modules committed (git), trial log holds exactly ``SPEC.expected_prior_trials`` (6) entries and not this trial
(``--stale-local-log``: the repository copy is known to be stale - fewer entries accepted, never more), no summary on
disk. It prints the signal funnel (counts only - no price is read). With ``--confirm-trial``: study →
``register_trial`` → summary + report + server log entry → print; a failed registration prints and saves nothing.
``--plumbing K`` / ``--power-check K`` run the pipeline on synthetic TTF prices on the real grid and the real signals.

Usage::

    python3 -m src.analysis.weather_storage_alpha                              # pre-flight (exit 6) + funnel
    python3 -m src.analysis.weather_storage_alpha --plumbing 30                # synthetic prices only
    python3 -m src.analysis.weather_storage_alpha --power-check 20             # injected effects, synthetic
    python3 -m src.analysis.weather_storage_alpha --confirm-trial --stale-local-log   # THE trial (once)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from src.config import DATA_DIR, PROJECT_ROOT
from src.research.dsr_calculator import (
    TRIAL_LOG_PATH,
    TrialLogError,
    calculate_dsr,
    load_trial_log,
    register_trial,
    trial_sr_variance_from_log,
)

logger = logging.getLogger(__name__)

SUMMARY_PATH: Final[Path] = DATA_DIR / "fundamental" / "agsi_weather_summary.json"
SERVER_LOG_ENTRY_PATH: Final[Path] = DATA_DIR / "fundamental" / "agsi_weather_trial7_log_entry.json"
REPORT_PATH: Final[Path] = PROJECT_ROOT / "docs" / "AGSI_WEATHER_RESULTS.md"
FROZEN_FILES: Final[tuple[str, ...]] = (
    "src/analysis/weather_storage_alpha.py", "src/data/agsi_fetcher.py", "src/data/weather_forecast_delta.py",
)
EXIT_PASS: Final[int] = 0
EXIT_FAIL: Final[int] = 1
EXIT_DATA: Final[int] = 3
EXIT_SPEC: Final[int] = 4
EXIT_TRIAL_LOG: Final[int] = 5
EXIT_PREFLIGHT_ONLY: Final[int] = 6
EXIT_TRIAL_COUNT: Final[int] = 7
EXIT_CONSUMED: Final[int] = 8
EXIT_OK_SYNTHETIC: Final[int] = 0

TRIAL_CONSUMED: Final[str | None] = "2026-09-30: trial #7 run on d32bc66 - FAIL (DSR 0.100); closed, no re-run"
LONG: Final[int] = 1
SHORT: Final[int] = -1


class WeatherStorageStudyError(ValueError):
    """Inputs violate the data contract, the pinned specification or the causal timing of the study."""


# ---------------------------------------------------------------------------------------------------------------------
# Specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class WeatherStorageSpec:
    """Pre-registered specification (frozen 2026-09-30 before the first run on real TTF returns).

    See the module docstring for the meaning of every field; ``sha256()`` is pinned in ``FROZEN_SPEC_SHA256``.
    """

    version: str = "agsi-weather-v1-2026-09-30"
    trial_number: int = 7
    expected_prior_trials: int = 6
    # signal
    forecast_model: str = "ecmwf"
    confirm_model: str = "gfs"
    lookahead_days: int = 7
    delta_threshold_c: float = 2.0
    storage_zone: str = "EU4"
    sti_threshold_pp: float = 0.0
    storage_max_age_days: int = 4
    decision_local: str = "16:30"
    market_tz: str = "Europe/Brussels"
    sample_first_day: str = "2024-03-15"
    sample_last_day: str = "2026-09-25"
    # trade
    instrument: str = "ttf"
    horizons: tuple[int, ...] = (2, 3, 5)
    placebo_offsets: tuple[int, int] = (-3, -1)
    # costs
    spread_bps_round_trip: float = 5.0
    commission_eur_per_lot_fill: float = 1.25
    lot_mwh: float = 730.0
    roll_extra_round_trip: bool = True
    sensitivity_round_trip_bps: tuple[float, ...] = (0.0, 2.0, 10.0, 25.0)
    # strategy book
    max_concurrent_events: int = 3
    capital_units: float = 3.0
    # inference and verdict
    hac_lags: int = 5
    t_critical: float = 1.96
    fdr_q: float = 0.05
    subperiods: tuple[tuple[str, str, str], ...] = (("H1", "2024-03-15", "2025-06-30"),
                                                    ("H2", "2025-07-01", "2026-09-25"))
    min_events: int = 30
    min_events_per_side: int = 10
    dsr_pass_probability: float = 0.95
    trading_days_per_year: int = 252
    # report-only cells
    threshold_sensitivity_c: tuple[float, ...] = (1.5, 3.0)
    heating_months: tuple[int, ...] = (10, 11, 12, 1, 2, 3)
    equity_tickers: tuple[str, ...] = ("RWE.DE", "ENGI.PA", "ENEL.MI", "IBE.MC", "NTGY.MC", "ELE.MC")
    equity_sector_benchmark: str = "EXH9.DE"
    equity_close_local: str = "17:30"
    equity_snapshot: str = "2026-09-27"
    # synthetic runs (plumbing / power) - never real prices
    synthetic_daily_vol: float = 0.03
    synthetic_start_price: float = 35.0
    power_effects_bps_per_day: tuple[float, ...] = (0.0, 25.0, 50.0, 100.0)

    def __post_init__(self) -> None:
        if self.trial_number != self.expected_prior_trials + 1:
            raise WeatherStorageStudyError("trial_number muss expected_prior_trials + 1 sein.")
        if self.delta_threshold_c <= 0 or self.lookahead_days < 1:
            raise WeatherStorageStudyError("delta_threshold_c > 0 und lookahead_days ≥ 1 verlangt.")
        if list(self.horizons) != sorted(set(self.horizons)) or self.horizons[0] < 1:
            raise WeatherStorageStudyError("horizons aufsteigend, ≥ 1.")
        if not _clock(self.decision_local) < _clock(self.equity_close_local):
            raise WeatherStorageStudyError("Entscheidung muss vor dem Aktienschluss liegen.")
        if self.spread_bps_round_trip < 0 or self.commission_eur_per_lot_fill < 0 or self.lot_mwh <= 0:
            raise WeatherStorageStudyError("Kosten ≥ 0 und Lotgröße > 0 verlangt.")
        if self.max_concurrent_events < 1 or self.capital_units <= 0:
            raise WeatherStorageStudyError("Buch: ≥ 1 gleichzeitiges Event, Kapital > 0.")
        lo, hi = self.placebo_offsets
        if not lo < hi < 0:
            raise WeatherStorageStudyError("Placebo-Fenster muss vor dem Signaltag enden.")

    @property
    def max_horizon(self) -> int:
        return max(self.horizons)

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _clock(value: str) -> pd.Timedelta:
    hours, minutes = (int(part) for part in value.split(":"))
    return pd.Timedelta(hours=hours, minutes=minutes)


SPEC: Final[WeatherStorageSpec] = WeatherStorageSpec()
FROZEN_SPEC_SHA256: Final[str] = "8fe18d39b915e02ca43fc4ced4ffe495042c4079b7b0b91a8041096b66ba0260"


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StudyInputs:
    """TTF series, forecast deltas, storage and (optionally) equity closes of every study input.

    Attributes:
        futures: ``futures_fetcher`` frame (index = grid day; ``ttf_price``, ``ttf_chg``, ``ttf_roll``,
            ``ttf_available_utc``).
        delta: Δ table of the forecast model (index ``run_date``; ``delta_temp_c``, ``delta_available_utc``).
        storage: one zone of the AGSI table (``gas_day``, ``sti_pp``, ``available_from_utc``, ``quality``, …).
        delta_confirm: Δ table of the confirmation model (report only) or ``None``.
        equities: date × ticker adjusted closes of the equity tickers and the sector benchmark, or ``None``.
        meta: input checksums (recorded in the summary and the trial log).
    """

    futures: pd.DataFrame
    delta: pd.DataFrame
    storage: pd.DataFrame
    delta_confirm: pd.DataFrame | None = None
    equities: pd.DataFrame | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


def load_inputs(spec: WeatherStorageSpec = SPEC, *, with_prices: bool = True) -> StudyInputs:
    """All inputs from their verified stores. ``with_prices=False`` loads the TTF grid with prices masked (NaN)."""
    from src.data.agsi_fetcher import AgsiDataError, load_storage
    from src.data.agsi_fetcher import read_manifest as agsi_manifest
    from src.data.futures_fetcher import FuturesDataError, load_futures_series
    from src.data.futures_fetcher import read_manifest as futures_manifest
    from src.data.weather_forecast_delta import ForecastDataError, load_delta
    from src.data.weather_forecast_delta import read_manifest as forecast_manifest

    try:
        futures = load_futures_series()
        delta = load_delta(spec.forecast_model)
        try:
            confirm = load_delta(spec.confirm_model)
        except ForecastDataError:
            confirm = None
        storage = load_storage(spec.storage_zone)
        meta: dict[str, Any] = {
            "futures_sha256": futures_manifest()["sha256"],
            "forecast_files": forecast_manifest()["files"],
            "storage_files": agsi_manifest()["files"],
        }
    except (FuturesDataError, ForecastDataError, AgsiDataError) as exc:
        raise WeatherStorageStudyError(f"Eingangsdaten: {exc}") from exc
    if not with_prices:
        futures = futures.copy()
        futures[["ttf_price", "ttf_chg", "ttf_logchg"]] = np.nan
    equities = load_equities(spec) if with_prices else None
    if equities is not None:
        meta["equity_snapshot"] = spec.equity_snapshot
    return StudyInputs(futures=futures, delta=delta, storage=storage, delta_confirm=confirm, equities=equities,
                       meta=meta)


def load_equities(spec: WeatherStorageSpec = SPEC) -> pd.DataFrame | None:
    """Adjusted closes (live days only) of the equity tickers + sector benchmark; ``None`` if a store is absent."""
    from src.data.benchmark_fetcher import BenchmarkDataError, benchmark_wide, load_benchmarks
    from src.data.daily_fetcher import DAILY_DATA_DIR, DailyDataError, load_snapshot

    try:
        snapshot = load_snapshot(DAILY_DATA_DIR / spec.equity_snapshot)
        bench = benchmark_wide(load_benchmarks())
    except (DailyDataError, BenchmarkDataError, OSError) as exc:
        logger.warning("⚠️  Aktien-Zellen ohne Daten (%s) - nur Bericht, kein Kriterium.", exc)
        return None
    close = snapshot.wide("close")
    live = snapshot.live()
    close = close.where(live.reindex_like(close).fillna(False).astype(bool))
    close.index = pd.DatetimeIndex(close.index).normalize()
    tickers = [t for t in spec.equity_tickers if t in close.columns]
    if spec.equity_sector_benchmark not in bench.columns:
        return None
    return pd.concat([close[tickers], bench[[spec.equity_sector_benchmark]]], axis=1).sort_index()


# ---------------------------------------------------------------------------------------------------------------------
# Signals (no prices)
# ---------------------------------------------------------------------------------------------------------------------
def decision_utc(days: pd.DatetimeIndex, spec: WeatherStorageSpec = SPEC) -> pd.DatetimeIndex:
    """τ_t = local date + ``decision_local`` in ``market_tz`` (DST-aware), in UTC."""
    local = pd.DatetimeIndex(days).normalize() + _clock(spec.decision_local)
    return local.tz_localize(spec.market_tz).tz_convert("UTC")


def sample_grid(futures: pd.DataFrame, spec: WeatherStorageSpec = SPEC) -> pd.DatetimeIndex:
    """TTF grid days of the sample window (the whole grid is kept for exits by position)."""
    grid = pd.DatetimeIndex(futures.index).normalize()
    return grid[(grid >= pd.Timestamp(spec.sample_first_day)) & (grid <= pd.Timestamp(spec.sample_last_day))]


def direction_of(delta: np.ndarray, sti: np.ndarray, threshold_c: float, sti_threshold: float) -> np.ndarray:
    """+1 (long TTF) if Δ < −threshold and STI < sti_threshold; −1 if Δ > +threshold and STI > sti_threshold; else 0."""
    d = np.asarray(delta, dtype=float)
    s = np.asarray(sti, dtype=float)
    with np.errstate(invalid="ignore"):
        long = (d < -threshold_c) & (s < sti_threshold)
        short = (d > threshold_c) & (s > sti_threshold)
    return np.where(long, LONG, np.where(short, SHORT, 0)).astype(int)


def signal_frame(inputs: StudyInputs, spec: WeatherStorageSpec = SPEC) -> pd.DataFrame:
    """One row per sample grid day: τ, Δ (primary and confirm), STI, direction - no price is read.

    Raises:
        WeatherStorageStudyError: an input would be used at or after τ, or the settlement of t before τ.
    """
    from src.data.agsi_fetcher import storage_asof
    from src.data.weather_forecast_delta import delta_asof

    days = sample_grid(inputs.futures, spec)
    tau = decision_utc(days, spec)
    fc = delta_asof(inputs.delta, tau, local_tz=spec.market_tz)
    st = storage_asof(inputs.storage, tau, max_age_days=spec.storage_max_age_days, local_tz=spec.market_tz)
    out = pd.DataFrame({
        "date": days, "decision_utc": tau,
        "run_date": pd.DatetimeIndex(fc["run_date"]), "delta_temp_c": fc["delta_temp_c"].to_numpy(dtype=float),
        "delta_wind_kmh": fc["delta_wind_kmh"].to_numpy(dtype=float),
        "delta_available_utc": pd.DatetimeIndex(fc["delta_available_utc"]),
        "gas_day": pd.DatetimeIndex(st["gas_day"]), "sti_pp": st["sti_pp"].to_numpy(dtype=float),
        "full_pct": st["full_pct"].to_numpy(dtype=float),
        "storage_available_utc": pd.DatetimeIndex(st["available_from_utc"]),
        "settlement_available_utc": pd.DatetimeIndex(inputs.futures.loc[days, "ttf_available_utc"]),
    })
    if inputs.delta_confirm is not None:
        cf = delta_asof(inputs.delta_confirm, tau, local_tz=spec.market_tz)
        out["delta_confirm_c"] = cf["delta_temp_c"].to_numpy(dtype=float)
    else:
        out["delta_confirm_c"] = np.nan
    out["direction"] = direction_of(out["delta_temp_c"].to_numpy(), out["sti_pp"].to_numpy(),
                                    spec.delta_threshold_c, spec.sti_threshold_pp)
    check_timing(out)
    return out


def check_timing(signals: pd.DataFrame) -> None:
    """Every value used at τ must be available strictly before τ; the settlement of t strictly after τ."""
    tau = pd.DatetimeIndex(signals["decision_utc"])
    has_delta = np.isfinite(signals["delta_temp_c"].to_numpy(dtype=float))
    if (np.asarray(pd.DatetimeIndex(signals["delta_available_utc"]) >= tau) & has_delta).any():
        raise WeatherStorageStudyError("Prognose-Delta erst ab/nach τ verfügbar.")
    if (pd.DatetimeIndex(signals["run_date"]) != pd.DatetimeIndex(signals["date"])).any():
        raise WeatherStorageStudyError("Delta nicht aus dem Lauf des Entscheidungstags.")
    has_sti = np.isfinite(signals["sti_pp"].to_numpy(dtype=float))
    if (np.asarray(pd.DatetimeIndex(signals["storage_available_utc"]) >= tau) & has_sti).any():
        raise WeatherStorageStudyError("Speicherstand erst ab/nach τ veröffentlicht.")
    if (pd.DatetimeIndex(signals["settlement_available_utc"]) <= tau).any():
        raise WeatherStorageStudyError("Settlement des Einstiegstags vor τ bekannt - Einstieg wäre nicht kausal.")


def funnel(signals: pd.DataFrame, spec: WeatherStorageSpec = SPEC) -> dict[str, int]:
    """Signal counts (no prices)."""
    d = signals["delta_temp_c"].to_numpy(dtype=float)
    s = signals["sti_pp"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        return {
            "grid_days": int(len(signals)), "with_delta": int(np.isfinite(d).sum()),
            "with_sti": int(np.isfinite(s).sum()), "with_both": int((np.isfinite(d) & np.isfinite(s)).sum()),
            "delta_cold": int((d < -spec.delta_threshold_c).sum()), "delta_warm": int((d > spec.delta_threshold_c).sum()),
            "sti_negative": int((s < spec.sti_threshold_pp).sum()), "sti_positive": int((s > spec.sti_threshold_pp).sum()),
            "long_signals": int((signals["direction"] == LONG).sum()),
            "short_signals": int((signals["direction"] == SHORT).sum()),
        }


# ---------------------------------------------------------------------------------------------------------------------
# Returns and costs
# ---------------------------------------------------------------------------------------------------------------------
def round_trip_bps(entry_price: np.ndarray | float, spec: WeatherStorageSpec = SPEC, *,
                   spread_bps: float | None = None) -> np.ndarray:
    """Spread + slippage + two commission fills per sleeve round trip, in bps of the entry notional."""
    spread = spec.spread_bps_round_trip if spread_bps is None else spread_bps
    price = np.asarray(entry_price, dtype=float)
    return spread + 2.0 * spec.commission_eur_per_lot_fill * 1e4 / (spec.lot_mwh * price)


def horizon_returns(futures: pd.DataFrame, entry_days: pd.DatetimeIndex, horizons: Sequence[int],
                    last_day: object) -> pd.DataFrame:
    """Unsigned long returns (bps of the entry notional) from the settlement of each entry day.

    Columns ``r_<h>`` = Σ_{k=1..h} ΔP / P_entry, ``roll_<h>`` (window contains a roll-neutralised change), ``exit_<h>``,
    plus ``p_entry``, ``r_day0`` (settlement t−1 → t) and placebo helpers. NaN where the exit lies after ``last_day``
    or a change is missing.
    """
    grid = pd.DatetimeIndex(futures.index).normalize()
    price = futures["ttf_price"].to_numpy(dtype=float)
    chg = futures["ttf_chg"].to_numpy(dtype=float)
    roll = futures["ttf_roll"].to_numpy(dtype=bool)
    last = int(np.searchsorted(grid, pd.Timestamp(last_day), side="right")) - 1
    cum = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(chg), chg, 0.0))])
    bad = np.concatenate([[0], np.cumsum(~np.isfinite(chg))])
    rolls = np.concatenate([[0], np.cumsum(roll)])
    pos = grid.get_indexer(pd.DatetimeIndex(entry_days).normalize())
    if (pos < 0).any():
        raise WeatherStorageStudyError("Einstiegstag nicht im TTF-Raster.")
    out = pd.DataFrame(index=pd.DatetimeIndex(entry_days))
    p0 = price[pos]
    out["p_entry"] = p0

    def window(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ok = (a >= 0) & (b <= last) & (b < len(grid))
        a_, b_ = np.clip(a, 0, len(grid) - 1), np.clip(b, 0, len(grid) - 1)
        total = cum[b_ + 1] - cum[a_ + 1]
        missing = bad[b_ + 1] - bad[a_ + 1]
        n_roll = rolls[b_ + 1] - rolls[a_ + 1]
        value = np.where(ok & (missing == 0), 1e4 * total / p0, np.nan)
        return value, n_roll > 0, ok

    for h in horizons:
        value, rolled, ok = window(pos, pos + h)
        out[f"r_{h}"] = value
        out[f"roll_{h}"] = rolled & ok
        out[f"exit_{h}"] = [grid[i] if ok_ and i < len(grid) else pd.NaT for i, ok_ in zip(pos + h, ok, strict=True)]
    prev = pos - 1
    day0 = np.where(prev >= 0, 1e4 * chg[pos] / np.where(prev >= 0, price[np.clip(prev, 0, None)], np.nan), np.nan)
    out["r_day0"] = day0
    return out


def placebo_returns(futures: pd.DataFrame, entry_days: pd.DatetimeIndex, offsets: tuple[int, int]) -> np.ndarray:
    """Unsigned return (bps) from the settlement ``offsets[0]`` grid days before t to ``offsets[1]`` days before t."""
    grid = pd.DatetimeIndex(futures.index).normalize()
    price = futures["ttf_price"].to_numpy(dtype=float)
    chg = futures["ttf_chg"].to_numpy(dtype=float)
    pos = grid.get_indexer(pd.DatetimeIndex(entry_days).normalize())
    a, b = pos + offsets[0], pos + offsets[1]
    out = np.full(len(pos), np.nan)
    for j, (i0, i1) in enumerate(zip(a, b, strict=True)):
        if i0 >= 0:
            window = chg[i0 + 1:i1 + 1]
            if np.isfinite(window).all():
                out[j] = 1e4 * window.sum() / price[i0]
    return out


def event_frame(signals: pd.DataFrame, futures: pd.DataFrame, spec: WeatherStorageSpec = SPEC, *,
                direction: np.ndarray | None = None, spread_bps: float | None = None) -> pd.DataFrame:
    """Signed gross / net sleeve and ladder returns of every signal day (``direction`` overrides the primary rule)."""
    dirs = signals["direction"].to_numpy() if direction is None else np.asarray(direction)
    mask = dirs != 0
    ev = signals.loc[mask].reset_index(drop=True).copy()
    ev["direction"] = dirs[mask]
    if ev.empty:
        return ev
    rets = horizon_returns(futures, pd.DatetimeIndex(ev["date"]), spec.horizons, spec.sample_last_day)
    s = ev["direction"].to_numpy(dtype=float)
    rt = round_trip_bps(rets["p_entry"].to_numpy(), spec, spread_bps=spread_bps)
    ev["p_entry"] = rets["p_entry"].to_numpy()
    ev["rt_bps"] = rt
    gross_cols, net_cols = [], []
    for h in spec.horizons:
        roll = rets[f"roll_{h}"].to_numpy(dtype=bool)
        gross = s * rets[f"r_{h}"].to_numpy(dtype=float)
        cost = rt * (1.0 + (roll if spec.roll_extra_round_trip else 0.0))
        ev[f"gross_{h}"] = gross
        ev[f"net_{h}"] = gross - cost
        ev[f"roll_{h}"] = roll
        ev[f"exit_{h}"] = rets[f"exit_{h}"].to_numpy()
        gross_cols.append(f"gross_{h}")
        net_cols.append(f"net_{h}")
    ev["ladder_gross"] = ev[gross_cols].mean(axis=1, skipna=False)
    ev["ladder_net"] = ev[net_cols].mean(axis=1, skipna=False)
    ev["day0_signed"] = s * rets["r_day0"].to_numpy(dtype=float)
    ev["placebo_signed"] = s * placebo_returns(futures, pd.DatetimeIndex(ev["date"]), spec.placebo_offsets)
    return ev


def all_day_ladder(signals: pd.DataFrame, futures: pd.DataFrame, spec: WeatherStorageSpec = SPEC) -> pd.Series:
    """Unsigned long ladder return (bps) of every sample day - the storage-regime baseline (report + criterion e)."""
    rets = horizon_returns(futures, pd.DatetimeIndex(signals["date"]), spec.horizons, spec.sample_last_day)
    ladder = rets[[f"r_{h}" for h in spec.horizons]].mean(axis=1, skipna=False)
    return pd.Series(ladder.to_numpy(), index=pd.DatetimeIndex(signals["date"]), name="ladder_long")


# ---------------------------------------------------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------------------------------------------------
def mean_test(values: np.ndarray, hac_lags: int, t_critical: float = 1.96) -> dict[str, float]:
    """Mean of a date-ordered series with SE = max(Newey-West, iid), Student-t (n − 1 df), 95 % CI, hit rate."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    out = {"n": float(len(v)), "mean": math.nan, "sd": math.nan, "se": math.nan, "t": math.nan, "p": math.nan,
           "ci_low": math.nan, "ci_high": math.nan, "hit_rate": math.nan}
    if len(v) == 0:
        return out
    out.update(mean=float(v.mean()), hit_rate=float((v > 0).mean()))
    if len(v) < 3 or float(np.std(v)) == 0.0:
        return out
    sd = float(v.std(ddof=1))
    se_iid = sd / math.sqrt(len(v))
    lags = min(hac_lags, len(v) - 2)
    fit = sm.OLS(v, np.ones(len(v))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    se = max(float(fit.bse[0]), se_iid)
    t = out["mean"] / se
    out.update(sd=sd, se=se, t=t, p=float(2 * stats.t.sf(abs(t), df=len(v) - 1)),
               ci_low=out["mean"] - t_critical * se, ci_high=out["mean"] + t_critical * se)
    return out


def _ordered(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame.sort_values("date", kind="stable")[column].to_numpy(dtype=float)


def bh_cells(cells: Mapping[str, Mapping[str, float]], q: float) -> dict[str, dict[str, float]]:
    """Benjamini-Hochberg over every cell with a finite p."""
    names = [n for n, c in cells.items() if math.isfinite(c.get("p", math.nan))]
    out = {n: dict(c) for n, c in cells.items()}
    if names:
        _, p_bh, _, _ = multipletests([cells[n]["p"] for n in names], alpha=q, method="fdr_bh")
        for n, p in zip(names, p_bh, strict=True):
            out[n]["p_bh"] = float(p)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Strategy book
# ---------------------------------------------------------------------------------------------------------------------
def strategy_book(events: pd.DataFrame, futures: pd.DataFrame, spec: WeatherStorageSpec = SPEC, *,
                  spread_bps: float | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """Daily MtM book: capital ``capital_units``; each accepted event = 1 unit in equal sleeves per horizon.

    An event is open from its entry settlement to its last exit; with ``max_concurrent_events`` open, a new signal is
    skipped. Costs: half a sleeve round trip at entry and at exit, one full round trip on the first roll-window change
    inside a sleeve. Returns the daily frame (``gross``, ``net``, ``n_open``) over the sample grid and counts.
    """
    grid = pd.DatetimeIndex(futures.index).normalize()
    days = sample_grid(futures, spec)
    price = futures["ttf_price"].to_numpy(dtype=float)
    chg = futures["ttf_chg"].to_numpy(dtype=float)
    roll = futures["ttf_roll"].to_numpy(dtype=bool)
    first, last = grid.get_loc(days[0]), grid.get_loc(days[-1])
    gross = np.zeros(len(grid))
    cost = np.zeros(len(grid))
    open_events = np.zeros(len(grid), dtype=int)
    counts = {"accepted": 0, "skipped_cap": 0, "skipped_incomplete": 0}
    w = 1.0 / len(spec.horizons)
    usable = events.dropna(subset=["ladder_gross"]).sort_values("date", kind="stable")
    for _, ev in usable.iterrows():
        i = grid.get_loc(pd.Timestamp(ev["date"]))
        end = i + spec.max_horizon
        if end > last:
            counts["skipped_incomplete"] += 1
            continue
        if open_events[i] >= spec.max_concurrent_events:
            counts["skipped_cap"] += 1
            continue
        counts["accepted"] += 1
        s = float(ev["direction"])
        rt = float(round_trip_bps(price[i], spec, spread_bps=spread_bps)[()]) / 1e4
        open_events[i:end] += 1
        for h in spec.horizons:
            window = slice(i + 1, i + h + 1)
            gross[window] += w * s * chg[window] / price[i]
            cost[i] += w * rt / 2
            cost[i + h] += w * rt / 2
            if spec.roll_extra_round_trip:
                rolled = np.flatnonzero(roll[i + 1:i + h + 1])
                if rolled.size:
                    cost[i + 1 + rolled[0]] += w * rt
    sl = slice(first, last + 1)
    book = pd.DataFrame({"gross": gross[sl] / spec.capital_units, "net": (gross[sl] - cost[sl]) / spec.capital_units,
                         "n_open": open_events[sl]}, index=grid[sl])
    return book, counts


def strategy_metrics(book: pd.DataFrame, spec: WeatherStorageSpec = SPEC, *, column: str = "net",
                     trial_sr_variance: float | None = None) -> dict[str, Any]:
    """Sharpe (× √252), moments, drawdown and DSR (N = ``trial_number``) of the daily book."""
    series = book[column].astype(float)
    out: dict[str, Any] = {"n_days": int(len(series)), "active_days": int((book["n_open"] > 0).sum())}
    sd = float(series.std(ddof=1)) if len(series) > 1 else 0.0
    if len(series) < 3 or sd == 0.0 or not math.isfinite(sd):
        out.update(sharpe_annualised=math.nan, dsr=math.nan, dsr_trials=spec.trial_number)
        return out
    mean = float(series.mean())
    sr_pp = mean / sd
    sr_ann = sr_pp * math.sqrt(spec.trading_days_per_year)
    skew = float(stats.skew(series, bias=False))
    kurt = float(stats.kurtosis(series, fisher=False, bias=False))
    equity = (1 + series).cumprod()
    sr0, z, dsr = calculate_dsr(sr_ann, spec.trial_number, len(series), skew, kurt,
                                periods_per_year=spec.trading_days_per_year, trial_sr_variance=trial_sr_variance)
    out.update(mean_daily_bps=1e4 * mean, sd_daily_bps=1e4 * sd, sharpe_per_period=sr_pp, sharpe_annualised=sr_ann,
               skewness=skew, kurtosis=kurt, total_return_pct=100 * float(equity.iloc[-1] - 1),
               max_drawdown_pct=100 * float((equity / equity.cummax() - 1).min()),
               expected_max_sharpe_annualised=sr0, dsr_z=z, dsr=dsr, dsr_trials=spec.trial_number,
               trial_sr_variance=trial_sr_variance)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Equity cells (report only)
# ---------------------------------------------------------------------------------------------------------------------
def equity_ladder(events: pd.DataFrame, equities: pd.DataFrame | None, spec: WeatherStorageSpec = SPEC
                  ) -> pd.DataFrame:
    """Signed basket returns (bps) of the gas-exposed utilities: close t → close of the h-th next benchmark day."""
    if equities is None or events.empty:
        return pd.DataFrame()
    bench = spec.equity_sector_benchmark
    cal = pd.DatetimeIndex(equities.index[equities[bench].notna()]).normalize()
    names = [t for t in spec.equity_tickers if t in equities.columns]
    rows = []
    for _, ev in events.dropna(subset=["ladder_gross"]).iterrows():
        day = pd.Timestamp(ev["date"]).normalize()
        if day not in cal:
            continue
        i = cal.get_loc(day)
        rec: dict[str, Any] = {"date": day, "direction": ev["direction"]}
        raw, exc = [], []
        for h in spec.horizons:
            if i + h >= len(cal):
                raw.append(np.nan)
                exc.append(np.nan)
                continue
            a, b = cal[i], cal[i + h]
            r_names = (equities.loc[b, names] / equities.loc[a, names] - 1).astype(float)
            basket = float(r_names.mean()) if r_names.notna().any() else np.nan
            r_bench = float(equities.loc[b, bench] / equities.loc[a, bench] - 1)
            raw.append(1e4 * ev["direction"] * basket)
            exc.append(1e4 * ev["direction"] * (basket - r_bench))
            rec[f"eq_excess_{h}"] = exc[-1]
        rec["eq_ladder_raw"] = float(np.mean(raw)) if np.isfinite(raw).all() else np.nan
        rec["eq_ladder_excess"] = float(np.mean(exc)) if np.isfinite(exc).all() else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------------------------------------------------
def verdict(result: Mapping[str, Any], spec: WeatherStorageSpec = SPEC) -> dict[str, Any]:
    """Pre-registered PASS/FAIL (module docstring, criteria a-g)."""
    p, net = result["primary"], result["primary_net"]
    sides, subs = result["sides"], result["subperiods"]
    checks = {
        "a_gross_t": bool(p["mean"] > 0 and p["t"] >= spec.t_critical),
        "b_net_positive": bool(net["mean"] > 0),
        "c_both_sides_positive": bool(sides["long"]["mean"] > 0 and sides["short"]["mean"] > 0),
        "d_both_subperiods_positive": bool(len(subs) == 2 and all(s["mean"] > 0 for s in subs.values())),
        "e_excess_over_regime": bool(result["excess_over_regime"]["mean"] > 0),
        "f_dsr": bool(result["strategy"].get("dsr", math.nan) >= spec.dsr_pass_probability),
        "g_min_events": bool(p["n"] >= spec.min_events and sides["long"]["n"] >= spec.min_events_per_side
                             and sides["short"]["n"] >= spec.min_events_per_side),
    }
    passed = all(checks.values())
    return {"passed": passed, "checks": checks,
            "label": "PASS (qualifies a forward paper test only)" if passed else "FAIL"}


def run_study(inputs: StudyInputs, spec: WeatherStorageSpec = SPEC, *,
              trial_sr_variance: float | None = None) -> dict[str, Any]:
    """Every number of the report (pure function of the inputs and the specification)."""
    signals = signal_frame(inputs, spec)
    events = event_frame(signals, inputs.futures, spec)
    primary = events.dropna(subset=["ladder_gross"]) if not events.empty else events
    t_crit, lags = spec.t_critical, spec.hac_lags
    empty = mean_test(np.array([]), lags)

    def test(frame: pd.DataFrame, column: str) -> dict[str, float]:
        return mean_test(_ordered(frame, column), lags, t_crit) if not frame.empty else dict(empty)

    result: dict[str, Any] = {"spec_version": spec.version, "spec_sha256": spec.sha256(),
                              "funnel": funnel(signals, spec)}
    result["funnel"]["events_full_ladder"] = int(len(primary))
    result["primary"] = test(primary, "ladder_gross")
    result["primary_net"] = test(primary, "ladder_net")
    result["sides"] = {"long": test(primary[primary["direction"] == LONG], "ladder_gross") if not primary.empty
                       else dict(empty),
                       "short": test(primary[primary["direction"] == SHORT], "ladder_gross") if not primary.empty
                       else dict(empty)}
    result["subperiods"] = {}
    for name, lo, hi in spec.subperiods:
        sub = primary[(primary["date"] >= pd.Timestamp(lo)) & (primary["date"] <= pd.Timestamp(hi))] \
            if not primary.empty else primary
        result["subperiods"][name] = test(sub, "ladder_gross")
    # storage-regime baseline (criterion e)
    base = all_day_ladder(signals, inputs.futures, spec)
    sti = signals.set_index("date")["sti_pp"]
    long_base = float(base[(sti < spec.sti_threshold_pp).to_numpy()].mean())
    short_base = float(-base[(sti > spec.sti_threshold_pp).to_numpy()].mean())
    excess = primary.copy()
    if not excess.empty:
        excess["excess"] = excess["ladder_gross"] - np.where(excess["direction"] == LONG, long_base, short_base)
    result["regime_baseline"] = {"long_when_sti_negative_bps": long_base, "short_when_sti_positive_bps": short_base}
    result["excess_over_regime"] = test(excess, "excess") if not excess.empty else dict(empty)
    # strategy book
    book, book_counts = strategy_book(events, inputs.futures, spec)
    result["strategy"] = {**strategy_metrics(book, spec, trial_sr_variance=trial_sr_variance), **book_counts}
    result["strategy_gross"] = strategy_metrics(book, spec, column="gross", trial_sr_variance=trial_sr_variance)
    # costs
    comm = float(np.nanmean(round_trip_bps(primary["p_entry"].to_numpy(), spec, spread_bps=0.0))) \
        if not primary.empty else math.nan
    roll_share = float(np.nanmean(np.mean([primary[f"roll_{h}"].to_numpy(dtype=float) for h in spec.horizons],
                                          axis=0))) if not primary.empty else math.nan
    result["costs"] = {"primary_round_trip_bps": spec.spread_bps_round_trip + comm if math.isfinite(comm) else math.nan,
                       "commission_round_trip_bps": comm, "roll_share": roll_share,
                       "break_even_spread_bps": ((result["primary"]["mean"] / (1 + roll_share)) - comm
                                                 if math.isfinite(comm) else math.nan),
                       "net_mean_by_spread": {}, "strategy_by_spread": {}}
    for spread in spec.sensitivity_round_trip_bps:
        ev_c = event_frame(signals, inputs.futures, spec, spread_bps=spread)
        ev_c = ev_c.dropna(subset=["ladder_net"]) if not ev_c.empty else ev_c
        result["costs"]["net_mean_by_spread"][str(spread)] = float(ev_c["ladder_net"].mean()) \
            if not ev_c.empty else math.nan
        book_c, _ = strategy_book(ev_c, inputs.futures, spec, spread_bps=spread)
        m = strategy_metrics(book_c, spec, trial_sr_variance=trial_sr_variance)
        result["costs"]["strategy_by_spread"][str(spread)] = {"sharpe_annualised": m.get("sharpe_annualised"),
                                                              "dsr": m.get("dsr")}
    # report-only cells
    cells: dict[str, dict[str, float]] = {}
    for h in spec.horizons:
        cells[f"horizon T+{h} gross"] = test(events.dropna(subset=[f"gross_{h}"]) if not events.empty else events,
                                             f"gross_{h}")
    cells["day-0 reaction t-1 → t (not tradeable)"] = test(primary, "day0_signed")
    cells["placebo t-3 → t-1"] = test(primary, "placebo_signed")
    cells["excess over storage regime"] = result["excess_over_regime"]
    long_days = pd.DataFrame({"date": base.index, "v": base.to_numpy()})[(sti < spec.sti_threshold_pp).to_numpy()]
    short_days = pd.DataFrame({"date": base.index, "v": -base.to_numpy()})[(sti > spec.sti_threshold_pp).to_numpy()]
    cells["regime only: long all STI<0 days"] = test(long_days, "v")
    cells["regime only: short all STI>0 days"] = test(short_days, "v")
    d = signals["delta_temp_c"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        delta_only = np.where(d < -spec.delta_threshold_c, LONG, np.where(d > spec.delta_threshold_c, SHORT, 0))
    ev_d = event_frame(signals, inputs.futures, spec, direction=delta_only)
    cells["delta only (no storage filter)"] = test(ev_d.dropna(subset=["ladder_gross"]) if not ev_d.empty else ev_d,
                                                   "ladder_gross")
    heating = primary[pd.DatetimeIndex(primary["date"]).month.isin(spec.heating_months)] if not primary.empty \
        else primary
    cells["heating season Oct-Mar"] = test(heating, "ladder_gross")
    for thr in spec.threshold_sensitivity_c:
        dirs = direction_of(d, signals["sti_pp"].to_numpy(), thr, spec.sti_threshold_pp)
        ev_t = event_frame(signals, inputs.futures, spec, direction=dirs)
        cells[f"threshold ±{thr:g} °C"] = test(ev_t.dropna(subset=["ladder_gross"]) if not ev_t.empty else ev_t,
                                               "ladder_gross")
    if not primary.empty:
        agree = primary[np.sign(primary["delta_confirm_c"]) == np.sign(primary["delta_temp_c"])]
        cells[f"{spec.confirm_model} agrees in sign"] = test(agree, "ladder_gross")
    eq = equity_ladder(primary, inputs.equities, spec)
    if not eq.empty:
        cells["utilities (CSS earners) ladder raw"] = test(eq, "eq_ladder_raw")
        cells[f"utilities ladder vs {spec.equity_sector_benchmark}"] = test(eq, "eq_ladder_excess")
    result["cells"] = bh_cells(cells, spec.fdr_q)
    result["verdict"] = verdict(result, spec)
    result["events"] = primary
    result["book"] = book
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic prices (plumbing / power) - real grid, real signals, never real returns
# ---------------------------------------------------------------------------------------------------------------------
def synthetic_inputs(inputs: StudyInputs, seed: int, spec: WeatherStorageSpec = SPEC, *,
                     effect_bps_per_day: float = 0.0) -> StudyInputs:
    """Replace TTF by a driftless GBM on the real grid (roll changes zeroed like the store) and drop the equities;
    ``effect_bps_per_day`` adds a drift in the direction of every primary signal on its next ``max_horizon`` days."""
    rng = np.random.default_rng(seed)
    futures = inputs.futures.copy()
    n = len(futures)
    log_ret = rng.normal(-0.5 * spec.synthetic_daily_vol ** 2, spec.synthetic_daily_vol, n)
    if effect_bps_per_day:
        signals = signal_frame(inputs, spec)
        grid = pd.DatetimeIndex(futures.index).normalize()
        for day, s in zip(signals["date"], signals["direction"], strict=True):
            if s:
                i = grid.get_loc(pd.Timestamp(day))
                log_ret[i + 1:i + 1 + spec.max_horizon] += s * effect_bps_per_day / 1e4
    log_ret[0] = 0.0
    price = spec.synthetic_start_price * np.exp(np.cumsum(log_ret))
    chg = np.diff(price, prepend=np.nan)
    roll = futures["ttf_roll"].to_numpy(dtype=bool)
    chg[roll] = 0.0
    futures["ttf_price"] = price
    futures["ttf_chg"] = chg
    futures["ttf_logchg"] = np.where(roll, 0.0, np.log(price / np.roll(price, 1)))
    return replace(inputs, futures=futures, equities=None)


def run_synthetic(inputs: StudyInputs, n_seeds: int, spec: WeatherStorageSpec = SPEC, *,
                  effects: Sequence[float] = (0.0,)) -> dict[str, Any]:
    """PASS rate and t distribution of the primary cell on synthetic prices per injected effect."""
    out: dict[str, Any] = {"seeds": n_seeds, "effects": {}}
    for effect in effects:
        rows = []
        for seed in range(n_seeds):
            res = run_study(synthetic_inputs(inputs, seed, spec, effect_bps_per_day=effect), spec)
            rows.append({"t": res["primary"]["t"], "mean": res["primary"]["mean"],
                         "dsr": res["strategy"].get("dsr"), "passed": res["verdict"]["passed"],
                         "a": res["verdict"]["checks"]["a_gross_t"]})
        frame = pd.DataFrame(rows)
        out["effects"][f"{effect:g}"] = {
            "t_mean": float(frame["t"].mean()), "t_sd": float(frame["t"].std(ddof=1)) if n_seeds > 1 else math.nan,
            "share_t_ge_1_96": float(frame["a"].mean()), "pass_rate": float(frame["passed"].mean()),
            "dsr_median": float(frame["dsr"].median()), "mean_bps": float(frame["mean"].mean()),
        }
    out["events"] = int(res["primary"]["n"]) if n_seeds else 0
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Pre-flight and trial execution
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Preflight:
    """Outcome of the pre-flight (problems block the trial)."""

    problems: tuple[tuple[int, str], ...]
    warnings: tuple[str, ...]
    prior_trials: int | None
    commit: str | None
    funnel: Mapping[str, Any]

    @property
    def exit_code(self) -> int:
        return self.problems[0][0] if self.problems else EXIT_PREFLIGHT_ONLY


def git_state(files: Sequence[str] = FROZEN_FILES, root: Path = PROJECT_ROOT) -> tuple[str | None, bool | None]:
    """``(HEAD commit, any frozen file uncommitted)``; ``(None, None)`` if git is unavailable."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True,
                              timeout=20).stdout.strip()
        status = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain", "--", *files], cwd=root,
                                capture_output=True, text=True, check=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("⚠️  git nicht verfügbar (%s) - Commit-Stand nicht prüfbar.", exc)
        return None, None
    return head, bool(status)


def preflight(spec: WeatherStorageSpec = SPEC, *, log_path: Path = TRIAL_LOG_PATH, summary_path: Path = SUMMARY_PATH,
              inputs: StudyInputs | None = None, check_git: bool = True, stale_local_log: bool = False) -> Preflight:
    """Every blocking check of the trial (no price is read; the funnel counts come from forecasts and storage only).

    ``stale_local_log``: the repository copy of the trial log is known to be stale (server N = 6 after the transfer of
    trial #6). The flag accepts a log with *fewer* than ``expected_prior_trials`` entries - never more.
    """
    problems: list[tuple[int, str]] = []
    warnings: list[str] = []
    if spec.sha256() != FROZEN_SPEC_SHA256:
        problems.append((EXIT_SPEC, f"Spezifikation {spec.sha256()[:12]}… ≠ eingefroren {FROZEN_SPEC_SHA256[:12]}…."))
    if TRIAL_CONSUMED is not None:
        problems.append((EXIT_CONSUMED, f"Trial {spec.trial_number} bereits verbraucht ({TRIAL_CONSUMED})."))
    if summary_path.exists():
        problems.append((EXIT_CONSUMED, f"Ergebnis existiert bereits: {summary_path} (Trial verbraucht)."))
    prior: int | None = None
    try:
        log = load_trial_log(log_path)
        prior = len(log)
        if any(spec.version in str(entry.get("description", "")) for entry in log):
            problems.append((EXIT_CONSUMED, f"{spec.version} steht bereits im Trial-Log {log_path}."))
        if prior != spec.expected_prior_trials and stale_local_log and prior < spec.expected_prior_trials:
            warnings.append(f"Lokale Trial-Log-Kopie veraltet ({prior} < {spec.expected_prior_trials} Einträge): "
                            f"Registrierung als N = {spec.trial_number} mit Übertragungsvermerk - Eintrag ins "
                            "Server-Log übernehmen.")
        elif prior != spec.expected_prior_trials:
            problems.append((EXIT_TRIAL_COUNT, f"Trial-Log {log_path} enthält {prior} Einträge, erwartet "
                                               f"{spec.expected_prior_trials} (maßgeblich: Server-Log)."))
    except TrialLogError as exc:
        problems.append((EXIT_TRIAL_LOG, str(exc)))
    commit: str | None = None
    if check_git:
        commit, dirty = git_state()
        if dirty:
            problems.append((EXIT_SPEC, "Studienmodule nicht committet - Spezifikation erst einfrieren (git commit)."))
        if commit is None:
            warnings.append("git nicht verfügbar - Commit-Stand nicht geprüft.")
    counts: dict[str, Any] = {}
    try:
        data = inputs if inputs is not None else load_inputs(spec, with_prices=False)
        signals = signal_frame(data, spec)
        counts = funnel(signals, spec)
        if counts["long_signals"] + counts["short_signals"] == 0:
            problems.append((EXIT_DATA, "Keine Signale nach den registrierten Regeln."))
    except WeatherStorageStudyError as exc:
        problems.append((EXIT_DATA, str(exc)))
    return Preflight(tuple(problems), tuple(warnings), prior, commit, counts)


def trial_description(result: Mapping[str, Any], spec: WeatherStorageSpec = SPEC, *, stale_note: str = "") -> str:
    p, s = result["primary"], result["strategy"]
    return (f"{stale_note}AGSI storage x ECMWF T+7 forecast shift on TTF {spec.version} (spec {spec.sha256()[:12]}): "
            f"ladder T+2/3/5 {p['mean']:+.1f} bps gross (t {p['t']:.2f}, {int(p['n'])} events), net "
            f"{result['primary_net']['mean']:+.1f} bps, Sharpe {s.get('sharpe_annualised', math.nan):.2f}, "
            f"DSR {s.get('dsr', math.nan):.3f} → {result['verdict']['label']}")


def trial_metrics(result: Mapping[str, Any], commit: str | None, meta: Mapping[str, Any],
                  spec: WeatherStorageSpec = SPEC) -> dict[str, Any]:
    s = result["strategy"]
    return {"trial_number": spec.trial_number, "spec_version": spec.version, "spec_sha256": spec.sha256(),
            "commit": commit, "sharpe_per_period": s.get("sharpe_per_period"),
            "sharpe_annualised": s.get("sharpe_annualised"), "n_observations": s.get("n_days"),
            "skewness": s.get("skewness"), "kurtosis": s.get("kurtosis"), "dsr": s.get("dsr"),
            "primary_mean_bps": result["primary"]["mean"], "primary_t": result["primary"]["t"],
            "n_events": result["primary"]["n"], "verdict": result["verdict"]["label"],
            "inputs": _jsonable(meta)}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else round(float(value), 6)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


EVENT_EXPORT_COLUMNS: Final[tuple[str, ...]] = (
    "date", "direction", "delta_temp_c", "delta_confirm_c", "sti_pp", "gas_day", "p_entry", "gross_2", "gross_3",
    "gross_5", "ladder_gross", "ladder_net", "day0_signed", "placebo_signed",
)


def summary_to_json(result: Mapping[str, Any], *, commit: str | None, trial_number: int | None,
                    meta: Mapping[str, Any], spec: WeatherStorageSpec = SPEC) -> dict[str, Any]:
    events = result.get("events", pd.DataFrame())
    cols = [c for c in EVENT_EXPORT_COLUMNS if c in events.columns]
    rows = [] if events.empty else events.loc[:, cols].to_dict("records")
    payload = {k: v for k, v in result.items() if k not in ("events", "book")}
    return _jsonable({"generated_utc": datetime.now(timezone.utc), "commit": commit, "trial_number": trial_number,
                      "spec": asdict(spec), "inputs": meta, **payload, "events": rows})


def _f(value: Any, digits: int = 1) -> str:
    return "–" if value is None or not isinstance(value, (int, float)) or not math.isfinite(value) else \
        f"{value:+.{digits}f}"


def _row(name: str, c: Mapping[str, Any]) -> str:
    p_bh = c.get("p_bh")
    n = c.get("n", math.nan)
    return (f"| {name} | {int(n) if isinstance(n, (int, float)) and math.isfinite(n) else 0} | {_f(c.get('mean'))} | "
            f"{_f(c.get('t'), 2)} | {_f(c.get('p'), 3).lstrip('+')} | "
            f"{'–' if p_bh is None else f'{p_bh:.3f}'} | {_f(c.get('ci_low'))} … {_f(c.get('ci_high'))} |")


def render_markdown(result: Mapping[str, Any], *, commit: str | None, trial_number: int | None,
                    spec: WeatherStorageSpec = SPEC) -> str:
    """Report ``docs/AGSI_WEATHER_RESULTS.md`` (numbers only; interpretation lives in DOCUMENTATION.md §4p)."""
    v, strat, costs = result["verdict"], result["strategy"], result["costs"]
    head = "| Cell | n | Mean (bps) | t | p | p_BH | 95 % CI |\n|---|---|---|---|---|---|---|"
    lines = [
        f"# AGSI Storage × ECMWF Forecast Shift on TTF - Results (trial N = {spec.trial_number})", "",
        f"Specification `{spec.version}` (SHA-256 `{spec.sha256()}`), code `{commit}`, trial #{trial_number}. "
        "Generated by `python3 -m src.analysis.weather_storage_alpha --confirm-trial`; interpretation: "
        "DOCUMENTATION.md §4p.", "",
        f"**Verdict: {v['label']}** - checks: " + ", ".join(f"{k} {'✅' if ok else '❌'}" for k, ok in v["checks"].items()),
        "", "## Signal funnel (no prices)", "", "| Step | Count |", "|---|---|",
        *[f"| {k} | {val} |" for k, val in result["funnel"].items()], "",
        "## Primary: ladder T+2 / T+3 / T+5 in trade direction (bps of notional)", "", head,
        _row("gross", result["primary"]), _row("net (primary cost)", result["primary_net"]),
        _row("long events", result["sides"]["long"]), _row("short events", result["sides"]["short"]),
        *[_row(f"sub-period {k}", c) for k, c in result["subperiods"].items()],
        _row("excess over storage regime", result["excess_over_regime"]), "",
        f"Regime baseline (all sample days): long when STI < 0 "
        f"{_f(result['regime_baseline']['long_when_sti_negative_bps'])} bps, short when STI > 0 "
        f"{_f(result['regime_baseline']['short_when_sti_positive_bps'])} bps (ladder).", "",
        "## Report-only cells (BH-adjusted)", "", head, *[_row(k, c) for k, c in result.get("cells", {}).items()], "",
        "## Costs and strategy", "",
        f"- Primary round trip ≈ {_f(costs.get('primary_round_trip_bps'), 2)} bps per sleeve "
        f"({spec.spread_bps_round_trip:g} bps spread + {_f(costs.get('commission_round_trip_bps'), 2)} bps commission); "
        f"roll share {_f(costs.get('roll_share'), 3)}; break-even spread {_f(costs.get('break_even_spread_bps'))} bps.",
        *[f"- Ladder net mean at {k} bps spread: {_f(val)} bps" for k, val in costs.get("net_mean_by_spread", {}).items()],
        f"- Strategy ({strat.get('n_days')} grid days, {strat.get('accepted')} events traded, "
        f"{strat.get('skipped_cap')} skipped at the cap of {spec.max_concurrent_events}): Sharpe "
        f"{_f(strat.get('sharpe_annualised'), 2)} (gross {_f(result['strategy_gross'].get('sharpe_annualised'), 2)}), "
        f"DSR (N = {spec.trial_number}) {_f(strat.get('dsr'), 3)}, total {_f(strat.get('total_return_pct'), 2)} %, "
        f"max DD {_f(strat.get('max_drawdown_pct'), 2)} %.",
        *[f"- Strategy at {k} bps spread: Sharpe {_f(m.get('sharpe_annualised'), 2)}, DSR {_f(m.get('dsr'), 3)}"
          for k, m in costs.get("strategy_by_spread", {}).items()], "",
    ]
    return "\n".join(lines)


def write_outputs(result: Mapping[str, Any], *, commit: str | None, trial_number: int | None,
                  meta: Mapping[str, Any], json_path: Path = SUMMARY_PATH, md_path: Path = REPORT_PATH,
                  spec: WeatherStorageSpec = SPEC) -> None:
    texts = ((json_path, json.dumps(summary_to_json(result, commit=commit, trial_number=trial_number, meta=meta,
                                                    spec=spec), indent=1, ensure_ascii=False)),
             (md_path, render_markdown(result, commit=commit, trial_number=trial_number, spec=spec)))
    for path, text in texts:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text + "\n", encoding="utf-8")
        tmp.replace(path)


def execute_trial(*, confirm_trial: bool, spec: WeatherStorageSpec = SPEC, log_path: Path = TRIAL_LOG_PATH,
                  summary_path: Path = SUMMARY_PATH, report_path: Path = REPORT_PATH,
                  server_entry_path: Path = SERVER_LOG_ENTRY_PATH, inputs: StudyInputs | None = None,
                  check_git: bool = True, stale_local_log: bool = False) -> int:
    """Pre-flight, then (only with ``confirm_trial``) study → register → save → print. Returns the exit code."""
    plan = preflight(spec, log_path=log_path, summary_path=summary_path, inputs=inputs, check_git=check_git,
                     stale_local_log=stale_local_log)
    print(f"AGSI×Wetter-Studie {spec.version} | Spec {spec.sha256()[:12]}… | Trial-Log: {plan.prior_trials} Einträge "
          f"(erwartet {spec.expected_prior_trials}) → dieser Trial N = {spec.trial_number} | Commit {plan.commit}")
    print("Funnel (nur Prognosen/Speicher, keine Preise): " + json.dumps(_jsonable(plan.funnel), ensure_ascii=False))
    for w in plan.warnings:
        print(f"⚠️  {w}")
    for code, msg in plan.problems:
        print(f"❌ [{code}] {msg}")
    if plan.problems:
        return plan.exit_code
    if not confirm_trial:
        print("ℹ️  Nur Pre-flight. Der Trial läuft einmalig mit --confirm-trial.")
        return EXIT_PREFLIGHT_ONLY
    data = load_inputs(spec) if inputs is None else inputs
    try:
        variance = trial_sr_variance_from_log(load_trial_log(log_path))
    except TrialLogError as exc:
        print(f"❌ [{EXIT_TRIAL_LOG}] {exc}")
        return EXIT_TRIAL_LOG
    result = run_study(data, spec, trial_sr_variance=variance)
    stale = plan.prior_trials is not None and plan.prior_trials < spec.expected_prior_trials
    note = (f"[TRIAL #{spec.trial_number} | lokale Log-Kopie veraltet: {plan.prior_trials} statt "
            f"{spec.expected_prior_trials} Einträge, Server-Log maßgeblich - Eintrag dorthin übertragen] ") if stale else ""
    metrics = {**trial_metrics(result, plan.commit, data.meta, spec), "stale_local_log": stale,
               "local_log_entries_before": plan.prior_trials}
    description = trial_description(result, spec, stale_note=note)
    try:
        position = register_trial(description, metrics=metrics, log_path=log_path)
    except TrialLogError as exc:
        print(f"❌ [{EXIT_TRIAL_LOG}] Registrierung fehlgeschlagen - kein Ergebnis gezeigt: {exc}")
        return EXIT_TRIAL_LOG
    entry = load_trial_log(log_path)[-1]
    server_entry_path.parent.mkdir(parents=True, exist_ok=True)
    server_entry_path.write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    result = {**result, "trial_log": {"trial_number": spec.trial_number, "local_log_position": position,
                                      "stale_local_log": stale, "log_path": str(log_path),
                                      "server_entry": str(server_entry_path)}}
    write_outputs(result, commit=plan.commit, trial_number=spec.trial_number, meta=data.meta, json_path=summary_path,
                  md_path=report_path, spec=spec)
    p, strat = result["primary"], result["strategy"]
    print(f"🧾 Trial #{spec.trial_number} registriert (Log-Position {position}"
          f"{', Vermerk: lokale Kopie veraltet' if stale else ''}). Ladder T+2/3/5: {p['mean']:+.1f} bps/Event gross "
          f"(t {p['t']:.2f}, {int(p['n'])} Events), netto {result['primary_net']['mean']:+.1f} bps | Sharpe "
          f"{strat.get('sharpe_annualised', math.nan):.2f} | DSR {strat.get('dsr', math.nan):.3f} → "
          f"{result['verdict']['label']}")
    return EXIT_PASS if result["verdict"]["passed"] else EXIT_FAIL


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AGSI storage × ECMWF T+7 forecast shift on TTF (trial N = 7).")
    parser.add_argument("--confirm-trial", action="store_true", help="run THE trial (once): study → register → report")
    parser.add_argument("--plumbing", type=int, default=0, metavar="K", help="K synthetic price sets (no real returns)")
    parser.add_argument("--power-check", type=int, default=0, metavar="K", help="K seeds per injected effect")
    parser.add_argument("--trial-log", type=Path, default=TRIAL_LOG_PATH)
    parser.add_argument("--stale-local-log", action="store_true",
                        help="accept a stale local log (< 6 entries): register as trial 7 with a transfer note")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        if args.plumbing or args.power_check:
            base = load_inputs(SPEC, with_prices=False)
            effects = (0.0,) if args.plumbing else SPEC.power_effects_bps_per_day
            print(json.dumps(_jsonable(run_synthetic(base, args.plumbing or args.power_check, SPEC, effects=effects)),
                             indent=1))
            return EXIT_OK_SYNTHETIC
        return execute_trial(confirm_trial=args.confirm_trial, log_path=args.trial_log,
                             stale_local_log=args.stale_local_log)
    except WeatherStorageStudyError as exc:
        print(f"❌ [{EXIT_DATA}] {exc}")
        return EXIT_DATA


if __name__ == "__main__":
    sys.exit(main())
