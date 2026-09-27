"""Frontier 1 - intraday post-auction impulse: ENTSO-E day-ahead auction (13:00 CET) → same-session equity drift.

Exploratory measurement on 1H bars, **not a DSR trial**. Question: does an extreme day-ahead price print (published at
13:00 CET/CEST for delivery day T+1) move the zone's utility stock in the same direction between the publication
and the close of the same session (13:00 → 17:30), or until the next open, by more than the round-trip cost?

Status and governance
---------------------
* The whole specification (``SPEC``, hashed into every report) is frozen and committed before the first run on real
  equity returns (blind analysis, as in DOCUMENTATION.md §4g/§4h); the only earlier runs use synthetic prices on the
  real bar timestamps (``--plumbing``). Changing ``SPEC`` after the real run is a new, documented research decision.
* The 730-day hourly window (2024-09 → 2026-09) lies inside the consumed holdout of the EUR sleeve (§4d): this is dev
  work. Performance metrics (Sharpe, PSR, DSR at N = ``dsr_reference_trials``) are **informational**; nothing is
  written to ``data/dsr_trial_log.json``. A positive result would only qualify the rule for a pre-registered forward
  paper trial (N ≥ 6) - it is never a live signal.

Causal timing (hard-checked per row, ``ImpulseDataError`` on any violation)
-----------------------------------------------------------------------------
* SDAC auction for delivery day D: results published by D−1 13:00 CET/CEST (``published_by_utc`` of the price layer,
  schedule-derived, DST-aware). Signal day T = a session of the ticker whose next session is the next calendar day
  (T⁺ = T+1): the auction published at T 13:00 then prices the next trading day. Fridays and days before an exchange
  holiday are no signal days (their auction prices a weekend/holiday, a systematic drop against a trading-day MA).
* Baseload B(D) = mean of all hours of the CET/CEST delivery day (complete days only, ``daily_baseload`` of §4g);
  MA10(T⁺) = mean of B over the 10 sessions of the ticker's calendar strictly before T⁺ (T, T−1, …; all published by
  T−1 13:00; all 10 required, MA ≥ 5 EUR/MWh). x_T = B(T⁺)/MA10 − 1. Spike: x_T > +20 %, drop: x_T < −20 %.
* Prices are picked by causal rules on the bars as delivered (``intraday_fetcher``, Europe/Berlin):
  - E1 (primary entry) = open of the first 1h bar of T starting at or after 13:00 (and no later than 14:00): 13:00 on
    the full-hour venues, 13:55 for VER.VI (hh:55 stamps - its 12:55 open would precede the publication).
  - E2 (latency variant) = close of that bar (14:00, VER.VI 14:55).
  - Checkpoints 14:00 / 15:00 / 16:00 = close of the last bar ending at or before the checkpoint and starting at or
    after E1 (none → NaN, e.g. VER.VI at 14:00).
  - Exit A = official close of T (closing auction 17:30; the last 1h bar misses the auction on 6 of 8 venues).
    Variant ``E1_Alast`` = close of the last 1h bar (continuous trading, ≈ 17:29).
  - Exit B = official open of T⁺ (opening auction 09:00), total-return adjusted for a dividend / split on T⁺.
  - Placebo = official open of T → close of the last 1h bar ending at or before 12:00 (entirely pre-publication:
    SDAC results usually appear ≈ 12:42-12:57, the 13:00 deadline is the schedule's upper bound). The publication
    hour 12:00 → E1 is reported separately (it holds the reaction an entry at the 13:00 deadline cannot capture).
* Benchmark (EURO STOXX 50): the price at a ticker's price time t is the open of the first index bar starting at or
  after t (≤ 5 min after t), the official index open/close at the session ends. Market model per ticker and window:
  β from the same window's returns of the previous 60 sessions (≥ 40, clipped to [0, 2]) - strictly before T.

Direction, costs, statistics
----------------------------
* All eight names are generators (``power_zone_mapping``: integrated). Hypothesis: spike → long, drop → short;
  signed return = sign × return.
* Round-trip cost (bps of the notional): spread 35 bps primary (project reference 30-40 bps, band reported) or the
  causal EDGE (Ardia-Guidotti-Kroencke 2024) estimate on the 20 sessions of 1h bars before T; commission 2 × 2.50 EUR
  at 5 000 EUR per trade = 10 bps (2 500 / 10 000 EUR as sensitivity); FTT: none on a same-day round trip (ES/IT/FR
  tax the net daily purchase), the purchase leg of an overnight trade (Exit B: long → bought at T, short → covered at
  T⁺) at the rate of ``cost_model.DEFAULT_TAX_MODEL``. Short borrow (≈ 0.3 bps/night) not modelled.
* Inference clustered by date (several zones spike together): mean signed return per signal day, Newey-West t (5
  lags) and Wilcoxon over dates; per ticker × sign Newey-West t with Benjamini-Hochberg (q = 5 %) per family.
  Control: event-day minus non-event-day return (unsigned, per sign). Sub-periods by delivery day: hourly MTU
  (≤ 2025-09-30) vs. 15-min MTU (≥ 2025-10-01). Threshold sensitivity ±10 % / ±30 % (reported, never selected).
* Pre-registered verdict (per entry × exit variant): PASS iff (1) pooled signed gross mean > 0 with t_HAC ≥ 1.96,
  (2) mean net per trade > 0 at the primary cost (35 bps + commission + FTT), (3) spikes and drops each positive,
  (4) both sub-periods positive. Otherwise FAIL. Placebo and control are reported as causal diagnostics.
* Strategy view (informational): equal-weight basket of the day's trades (``all``) or the 3 largest |x_T| of the day
  (``cap3`` = project cap of 3 concurrent positions, |signal| priority), 0 on days without trades; Sharpe annualised
  with √252, max drawdown, PSR, DSR at N = 6 (next trial number of the server log) without registration.

Usage::

    python3 -m src.analysis.intraday_auction_impulse                 # real run → JSON + Markdown
    python3 -m src.analysis.intraday_auction_impulse --no-write      # print only
    python3 -m src.analysis.intraday_auction_impulse --plumbing 7    # synthetic prices on the real timestamps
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

from src.analysis.cost_model import DEFAULT_TAX_MODEL, TransactionTaxModel
from src.analysis.power_lead_lag_analysis import daily_baseload
from src.config import DATA_DIR, PROJECT_ROOT
from src.data.entsoe_fetcher import POWER_PRICE_DIR, load_power_prices
from src.data.entsoe_fetcher import read_manifest as read_power_manifest
from src.data.intraday_fetcher import (
    BENCHMARK_TICKER,
    DAILY_INTERVAL,
    HOURLY_INTERVAL,
    INTRADAY_DIR,
    INTRADAY_TICKERS,
    LOCAL_TZ,
    load_bars,
)
from src.data.intraday_fetcher import read_manifest as read_intraday_manifest
from src.data.power_zone_mapping import EXPOSURE_INTEGRATED, EXPOSURE_RENEWABLES, assignment_for
from src.monitoring.code_version import read_git_commit
from src.research.dsr_calculator import calculate_dsr

logger = logging.getLogger(__name__)

SUMMARY_PATH: Final[Path] = DATA_DIR / "fundamental" / "intraday_summary.json"
REPORT_PATH: Final[Path] = PROJECT_ROOT / "docs" / "INTRADAY_IMPULSE_RESULTS.md"
MANUAL_BEGIN: Final[str] = "<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->"
MANUAL_END: Final[str] = "<!-- MANUAL-END -->"

SIGN_SPIKE: Final[str] = "spike"
SIGN_DROP: Final[str] = "drop"
SIGN_BOTH: Final[str] = "both"
SIGN_LABEL: Final[dict[int, str]] = {1: SIGN_SPIKE, -1: SIGN_DROP}

# Return windows: name → (start point, end point). Points are columns of ``session_points``.
WINDOWS: Final[dict[str, tuple[str, str]]] = {
    "placebo": ("open_official", "pre_price"),
    "pubhour": ("pre_price", "e1_price"),
    "E1_14": ("e1_price", "ck_14:00"),
    "E1_15": ("e1_price", "ck_15:00"),
    "E1_16": ("e1_price", "ck_16:00"),
    "E1_A": ("e1_price", "close_official"),
    "E1_Alast": ("e1_price", "lastbar_close"),
    "E1_B": ("e1_price", "next_open_adj"),
    "E2_A": ("e2_price", "close_official"),
    "E2_B": ("e2_price", "next_open_adj"),
}
PATH_WINDOWS: Final[tuple[str, ...]] = ("placebo", "pubhour", "E1_14", "E1_15", "E1_16", "E1_A", "E1_Alast", "E1_B")
# Tradable variants: name → (window, overnight?)
VARIANTS: Final[dict[str, tuple[str, bool]]] = {
    "E1→A": ("E1_A", False), "E2→A": ("E2_A", False), "E1→B": ("E1_B", True), "E2→B": ("E2_B", True)}
PRIMARY_VARIANT: Final[str] = "E1→A"
RETURN_RAW: Final[str] = "raw"
RETURN_EXCESS: Final[str] = "excess"
SELECTION_ALL: Final[str] = "all"
SELECTION_CAP: Final[str] = "cap3"


_EPOCH_UTC: Final[pd.Timestamp] = pd.Timestamp("1970-01-01", tz="UTC")


class ImpulseDataError(ValueError):
    """Inputs violate the causal timing or the data contract of the study."""


@dataclass(frozen=True, slots=True)
class ImpulseSpec:
    """Pre-registered specification (frozen 2026-09-27 before the first run on real equity returns).

    Attributes:
        tickers / benchmark: Universe (8 core generators) and market benchmark.
        ma_window: Sessions in the moving average of the baseload price.
        price_floor_eur_mwh: Minimum MA for a percentage deviation (below → NaN).
        event_threshold: |x_T| above which a day is an event (0.20 = ±20 % against MA10).
        sensitivity_thresholds: Alternative thresholds, reported only.
        publication_local: Auction publication deadline (CET/CEST), asserted against ``published_by_utc``.
        placebo_end_local: End of the pre-publication placebo window (last 1h close at or before it).
        latest_entry_local: E1 bar must start no later than this (else no trade that day).
        checkpoints_local: Intraday path checkpoints.
        min_last_bar_local: A session is regular if its last 1h bar starts at or after this (early closes excluded).
        spread_bps_primary / spread_bps_band: Round-trip spread cost (bps) and the reported band.
        edge_window_sessions / edge_min_sessions: Causal EDGE window (sessions before T) and minimum.
        commission_per_order_eur / orders_per_round_trip / notional_eur / notional_sensitivity_eur: Commission model.
        max_concurrent_positions: Portfolio cap of the ``cap3`` selection (ranked by |x_T|).
        beta_window_sessions / beta_min_obs / beta_bounds: Market model of the excess returns.
        hac_lags / fdr_q / t_critical: Inference.
        min_obs_per_ticker: Minimum trades for a per-ticker test.
        subperiods: (label, first delivery day, last delivery day).
        dsr_reference_trials: N used for the informational DSR (next trial number of the server log).
        trading_days_per_year: Annualisation of the strategy Sharpe.
    """

    version: str = "intraday-v1-2026-09-27"
    tickers: tuple[str, ...] = INTRADAY_TICKERS
    benchmark: str = BENCHMARK_TICKER
    ma_window: int = 10
    price_floor_eur_mwh: float = 5.0
    event_threshold: float = 0.20
    sensitivity_thresholds: tuple[float, ...] = (0.10, 0.30)
    publication_local: str = "13:00"
    placebo_end_local: str = "12:00"
    latest_entry_local: str = "14:00"
    checkpoints_local: tuple[str, ...] = ("14:00", "15:00", "16:00")
    min_last_bar_local: str = "16:55"
    spread_bps_primary: float = 35.0
    spread_bps_band: tuple[float, float] = (30.0, 40.0)
    edge_window_sessions: int = 20
    edge_min_sessions: int = 10
    commission_per_order_eur: float = 2.50
    orders_per_round_trip: int = 2
    notional_eur: float = 5_000.0
    notional_sensitivity_eur: tuple[float, ...] = (2_500.0, 10_000.0)
    max_concurrent_positions: int = 3
    beta_window_sessions: int = 60
    beta_min_obs: int = 40
    beta_bounds: tuple[float, float] = (0.0, 2.0)
    hac_lags: int = 5
    fdr_q: float = 0.05
    t_critical: float = 1.96
    min_obs_per_ticker: int = 10
    subperiods: tuple[tuple[str, str, str], ...] = (
        ("hourly MTU", "2024-01-01", "2025-09-30"), ("15-min MTU", "2025-10-01", "2026-12-31"))
    dsr_reference_trials: int = 6
    trading_days_per_year: int = 252

    def __post_init__(self) -> None:
        if self.ma_window < 2 or self.event_threshold <= 0 or any(t <= 0 for t in self.sensitivity_thresholds):
            raise ValueError("ma_window ≥ 2 und positive Schwellen verlangt.")
        if not _clock(self.placebo_end_local) <= _clock(self.publication_local) <= _clock(self.latest_entry_local):
            raise ValueError("Reihenfolge Placebo-Ende ≤ Publikation ≤ spätester Einstieg verletzt.")
        if list(self.checkpoints_local) != sorted(self.checkpoints_local):
            raise ValueError("checkpoints_local müssen aufsteigend sein.")
        lo, hi = self.spread_bps_band
        if not 0 <= lo <= self.spread_bps_primary <= hi:
            raise ValueError("Primärspread muss im Band liegen.")
        if self.notional_eur <= 0 or self.commission_per_order_eur < 0 or self.orders_per_round_trip < 1:
            raise ValueError("Ungültiges Kommissionsmodell.")
        if not self.beta_min_obs <= self.beta_window_sessions or not self.edge_min_sessions <= self.edge_window_sessions:
            raise ValueError("Mindestbeobachtungen > Fenster.")
        if self.benchmark in self.tickers:
            raise ValueError("Benchmark darf kein Handelstitel sein.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification (printed in every report)."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def commission_bps(self, notional_eur: float | None = None) -> float:
        """Round-trip commission in bps of the notional."""
        notional = self.notional_eur if notional_eur is None else notional_eur
        return 1e4 * self.orders_per_round_trip * self.commission_per_order_eur / notional


def _clock(value: str) -> pd.Timedelta:
    hours, minutes = (int(part) for part in value.split(":"))
    return pd.Timedelta(hours=hours, minutes=minutes)


SPEC: Final[ImpulseSpec] = ImpulseSpec()


# ---------------------------------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------------------------------
def ticker_table(tickers: Sequence[str] = SPEC.tickers) -> pd.DataFrame:
    """Zone and exposure per ticker (registered in ``power_zone_mapping`` before any data contact).

    Raises:
        ImpulseDataError: a ticker is not a generator (the direction hypothesis would not apply).
    """
    rows = []
    for ticker in tickers:
        a = assignment_for(ticker)
        if a.exposure not in (EXPOSURE_INTEGRATED, EXPOSURE_RENEWABLES):
            raise ImpulseDataError(f"{ticker}: kein Erzeuger ({a.exposure}) - Richtungshypothese gilt nicht.")
        rows.append({"ticker": ticker, "zone": a.zone, "exposure": a.exposure, "fit": a.fit})
    return pd.DataFrame(rows).set_index("ticker")


# ---------------------------------------------------------------------------------------------------------------------
# Power signal
# ---------------------------------------------------------------------------------------------------------------------
def _as_days(values: Iterable[Any]) -> pd.DatetimeIndex:
    days = pd.DatetimeIndex(values)
    if days.tz is not None:
        raise ImpulseDataError("Sitzungsdaten müssen tz-naive Kalenderdaten sein.")
    days = days.as_unit("ns").normalize()
    if not days.is_monotonic_increasing or days.has_duplicates:
        raise ImpulseDataError("Sitzungsdaten müssen streng aufsteigend sein.")
    return days


def local_stamp(days: pd.DatetimeIndex | Sequence[Any], clock: str) -> pd.DatetimeIndex:
    """Europe/Berlin timestamps at wall-clock ``clock`` on tz-naive days (DST-aware)."""
    return (pd.DatetimeIndex(days).as_unit("ns").normalize() + _clock(clock)).tz_localize(LOCAL_TZ)


def build_signal(baseload: pd.DataFrame, sessions: pd.DatetimeIndex, spec: ImpulseSpec = SPEC) -> pd.DataFrame:
    """Signal days T of one ticker (its session calendar) with x_T = B(T⁺)/MA(T⁺) − 1 and the event sign.

    Returns:
        Frame indexed by ``signal_day`` with ``target_day``, ``baseload_target``, ``ma``, ``x``, ``sign``
        (+1 spike, −1 drop, 0 none; NaN x → no row), ``published_by_utc`` (of T⁺), ``ma_inputs_published_max_utc``.

    Raises:
        ImpulseDataError: publication times inconsistent with the causal order.
    """
    sessions = _as_days(sessions)
    base = baseload.copy()
    base.index = pd.DatetimeIndex(base.index).as_unit("ns").normalize()
    b = base["baseload"].reindex(sessions)
    pub = pd.Series(pd.to_datetime(base["published_by_utc"].reindex(sessions), utc=True), index=sessions)
    pub_seconds = (pub - _EPOCH_UTC).dt.total_seconds()
    w = spec.ma_window
    ma = b.shift(1).rolling(w, min_periods=w).mean()
    ma_pub = pub_seconds.shift(1).rolling(w, min_periods=w).max()
    grid = pd.Series(sessions, index=sessions)
    nxt = grid.shift(-1)
    is_signal = (nxt - grid) == pd.Timedelta(days=1)
    days = pd.DatetimeIndex(sessions[is_signal.to_numpy()])
    target = pd.DatetimeIndex(nxt[is_signal])
    out = pd.DataFrame(index=days)
    out.index.name = "signal_day"
    out["target_day"] = target
    out["baseload_target"] = b.reindex(target).to_numpy()
    out["ma"] = ma.reindex(target).to_numpy()
    out["published_by_utc"] = pd.to_datetime(pub.reindex(target).to_numpy(), utc=True)
    out["ma_inputs_published_max_utc"] = pd.to_datetime(ma_pub.reindex(target).to_numpy(), unit="s", utc=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["x"] = np.where(out["ma"] >= spec.price_floor_eur_mwh, out["baseload_target"] / out["ma"] - 1.0, np.nan)
    out = out[out["x"].notna()].copy()
    out["sign"] = classify(out["x"], spec.event_threshold)
    _check_signal_publication(out, spec)
    return out


def classify(x: pd.Series, threshold: float) -> pd.Series:
    """+1 if x > threshold, −1 if x < −threshold, else 0."""
    return pd.Series(np.where(x > threshold, 1, np.where(x < -threshold, -1, 0)), index=x.index, dtype=int)


def _check_signal_publication(signal: pd.DataFrame, spec: ImpulseSpec) -> None:
    if not ((pd.DatetimeIndex(signal["target_day"]) - pd.DatetimeIndex(signal.index)) == pd.Timedelta(days=1)).all():
        raise ImpulseDataError("Zieltag ist nicht der Kalendertag nach dem Signaltag.")
    if signal["published_by_utc"].isna().any():
        raise ImpulseDataError("Signal ohne Veröffentlichungszeit.")
    expected = local_stamp(pd.DatetimeIndex(signal.index), spec.publication_local).tz_convert("UTC")
    if not (pd.DatetimeIndex(signal["published_by_utc"]) <= expected).all():
        raise ImpulseDataError(f"Auktion für T+1 nicht bis T {spec.publication_local} veröffentlicht.")
    if not (signal["ma_inputs_published_max_utc"] < signal["published_by_utc"]).all():
        raise ImpulseDataError("MA-Eingang nach dem Zielpreis veröffentlicht.")


# ---------------------------------------------------------------------------------------------------------------------
# Session price points
# ---------------------------------------------------------------------------------------------------------------------
def session_points(hourly: pd.DataFrame, daily: pd.DataFrame, spec: ImpulseSpec = SPEC) -> pd.DataFrame:
    """Causal price points of every session of one ticker (see module docstring).

    Returns:
        Frame indexed by ``session_date`` with ``open_official``, ``close_official``, ``pre_price``/``pre_time``,
        ``e1_price``/``e1_time``, ``e2_price``/``e2_time``, ``ck_<HH:MM>``/``ck_<HH:MM>_time``, ``lastbar_close``/
        ``lastbar_start``, ``regular`` (full session), ``next_session``, ``next_open_adj`` (T⁺ open + dividend, × split).
    """
    daily = daily.copy()
    daily.index = _as_days(daily.index)
    rows: list[dict[str, Any]] = []
    min_last = _clock(spec.min_last_bar_local)
    for day, bars in hourly.groupby("session_date", sort=True):
        day = pd.Timestamp(day)
        midnight = pd.Timestamp(day).tz_localize(LOCAL_TZ)
        t_pub = local_stamp([day], spec.publication_local)[0]
        t_placebo = local_stamp([day], spec.placebo_end_local)[0]
        t_latest = local_stamp([day], spec.latest_entry_local)[0]
        starts = pd.DatetimeIndex(bars.index)
        ends = pd.DatetimeIndex(bars["bar_end"])
        row: dict[str, Any] = {"session_date": day}
        pre = ends <= t_placebo
        row["pre_price"] = float(bars["close"].to_numpy()[pre][-1]) if pre.any() else np.nan
        row["pre_time"] = ends[pre][-1] if pre.any() else pd.NaT
        entry = (starts >= t_pub) & (starts <= t_latest)
        if entry.any():
            i = int(np.argmax(entry))
            row["e1_time"], row["e1_price"] = starts[i], float(bars["open"].iloc[i])
            row["e2_time"], row["e2_price"] = ends[i], float(bars["close"].iloc[i])
        else:
            row["e1_time"] = row["e2_time"] = pd.NaT
            row["e1_price"] = row["e2_price"] = np.nan
        for label in spec.checkpoints_local:
            t_ck = local_stamp([day], label)[0]
            ok = (ends <= t_ck) & (starts >= row["e1_time"]) if entry.any() else np.zeros(len(bars), dtype=bool)
            row[f"ck_{label}"] = float(bars["close"].to_numpy()[ok][-1]) if ok.any() else np.nan
            row[f"ck_{label}_time"] = ends[ok][-1] if ok.any() else pd.NaT
        row["lastbar_close"] = float(bars["close"].iloc[-1])
        row["lastbar_start"] = starts[-1]
        row["regular"] = bool((starts[-1] - midnight) >= min_last)
        rows.append(row)
    points = pd.DataFrame(rows).set_index("session_date")
    points.index = _as_days(points.index)
    points = points.join(daily[["open", "close", "dividend", "split"]].rename(
        columns={"open": "open_official", "close": "close_official"}), how="left")
    nxt = pd.Series(daily.index, index=daily.index).shift(-1)
    points["next_session"] = nxt.reindex(points.index)
    nxt_rows = daily.reindex(pd.DatetimeIndex(points["next_session"]))
    split = nxt_rows["split"].to_numpy(dtype=float)
    factor = np.where(np.isfinite(split) & (split > 0), split, 1.0)
    points["next_open_adj"] = (nxt_rows["open"].to_numpy(dtype=float)
                               + nxt_rows["dividend"].fillna(0.0).to_numpy(dtype=float)) * factor
    points["next_dividend"] = nxt_rows["dividend"].fillna(0.0).to_numpy(dtype=float)
    return points.drop(columns=["dividend", "split"])


def benchmark_prices(bench_hourly: pd.DataFrame, bench_daily: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Benchmark price at every price time of ``points`` (open of the first index bar starting at or after it;
    official open/close at the session ends; official open of the ticker's next session)."""
    bench_daily = bench_daily.copy()
    bench_daily.index = _as_days(bench_daily.index)
    by_day = {pd.Timestamp(d): g for d, g in bench_hourly.groupby("session_date", sort=True)}
    time_cols = {"pre_price": "pre_time", "e1_price": "e1_time", "e2_price": "e2_time",
                 **{c: f"{c}_time" for c in points.columns if c.startswith("ck_") and not c.endswith("_time")},
                 "lastbar_close": "lastbar_end"}
    out = pd.DataFrame(index=points.index)
    out["open_official"] = bench_daily["open"].reindex(points.index).to_numpy()
    out["close_official"] = bench_daily["close"].reindex(points.index).to_numpy()
    out["next_open_adj"] = bench_daily["open"].reindex(pd.DatetimeIndex(points["next_session"])).to_numpy()
    lastbar_end = pd.DatetimeIndex(points["lastbar_start"]) + pd.Timedelta(hours=1)
    for price_col, time_col in time_cols.items():
        times = lastbar_end if time_col == "lastbar_end" else pd.DatetimeIndex(points[time_col])
        values = np.full(len(points), np.nan)
        for i, (day, t) in enumerate(zip(points.index, times, strict=True)):
            if pd.isna(t):
                continue
            bars = by_day.get(pd.Timestamp(day))
            if bars is None:
                continue
            later = bars.index >= t
            if later.any():
                values[i] = float(bars["open"].to_numpy()[later][0])
            else:
                values[i] = out["close_official"].iloc[i]
        out[price_col] = values
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Spread estimate, market model
# ---------------------------------------------------------------------------------------------------------------------
def edge_spread_bps(hourly: pd.DataFrame, sessions: pd.DatetimeIndex, spec: ImpulseSpec = SPEC) -> pd.Series:
    """Causal EDGE (2024) full-spread estimate in bps per session: 1h bars of the ``edge_window_sessions`` sessions
    strictly before it, overnight links cut by NaN rows (fewer than ``edge_min_sessions`` → NaN)."""
    from bidask import edge

    groups = {pd.Timestamp(d): g[["open", "high", "low", "close"]].to_numpy(dtype=float)
              for d, g in hourly.groupby("session_date", sort=True)}
    ordered = sorted(groups)
    ordered_array = np.asarray(ordered, dtype="datetime64[ns]")
    gap = np.full((1, 4), np.nan)
    out = pd.Series(np.nan, index=_as_days(sessions))
    for day in out.index:
        i = int(np.searchsorted(ordered_array, np.datetime64(day, "ns"), side="left"))  # sessions strictly before
        window = ordered[max(0, i - spec.edge_window_sessions):i]
        if len(window) < spec.edge_min_sessions:
            continue
        stacked = np.vstack([np.vstack([groups[d], gap]) for d in window])
        value = edge(stacked[:, 0], stacked[:, 1], stacked[:, 2], stacked[:, 3])
        out[day] = 1e4 * value if value is not None and math.isfinite(value) else np.nan
    return out


def rolling_beta(r: pd.Series, rm: pd.Series, spec: ImpulseSpec = SPEC) -> pd.Series:
    """β of r on rm from the previous ``beta_window_sessions`` sessions (strictly before), pairwise-complete,
    at least ``beta_min_obs`` pairs, clipped to ``beta_bounds``."""
    both = r.notna() & rm.notna()
    x, y = rm.where(both), r.where(both)
    w, m = spec.beta_window_sessions, spec.beta_min_obs
    cov = y.rolling(w, min_periods=m).cov(x)
    var = x.rolling(w, min_periods=m).var()
    beta = (cov / var).where(var > 0).shift(1)
    lo, hi = spec.beta_bounds
    return beta.clip(lo, hi)


# ---------------------------------------------------------------------------------------------------------------------
# Trades
# ---------------------------------------------------------------------------------------------------------------------
def window_returns(points: pd.DataFrame) -> pd.DataFrame:
    """Simple returns of every window in ``WINDOWS`` (NaN if a point is missing)."""
    out = pd.DataFrame(index=points.index)
    for name, (start, end) in WINDOWS.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = points[end].to_numpy(dtype=float) / points[start].to_numpy(dtype=float) - 1.0
    return out


def validate_trade_timing(trades: pd.DataFrame, spec: ImpulseSpec = SPEC) -> None:
    """Row-wise causal checks: publication ≤ E1 < E2; placebo ends at or before the publication; T⁺ = T+1.

    Raises:
        ImpulseDataError: on the first violation.
    """
    has_entry = trades["e1_time"].notna()
    rows = trades[has_entry]
    pub = pd.DatetimeIndex(rows["published_by_utc"])
    e1 = pd.DatetimeIndex(rows["e1_time"]).tz_convert("UTC")
    if not (pub <= e1).all():
        raise ImpulseDataError("Look-Ahead: Einstieg vor der Veröffentlichung der Auktion.")
    if not (pd.DatetimeIndex(rows["e2_time"]).tz_convert("UTC") > e1).all():
        raise ImpulseDataError("E2 nicht nach E1.")
    pre = trades["pre_time"].notna()
    if not (pd.DatetimeIndex(trades.loc[pre, "pre_time"]).tz_convert("UTC")
            <= pd.DatetimeIndex(trades.loc[pre, "published_by_utc"])).all():
        raise ImpulseDataError("Placebo-Fenster endet nach der Veröffentlichung.")
    nxt = trades["next_session"].notna()
    if not (pd.DatetimeIndex(trades.loc[nxt, "next_session"]) == pd.DatetimeIndex(trades.loc[nxt, "target_day"])).all():
        raise ImpulseDataError("Exit B liegt nicht auf dem Liefertag T+1.")
    e1_local = pd.DatetimeIndex(rows["e1_time"])
    if not (e1_local.tz_localize(None).normalize() == pd.DatetimeIndex(rows["signal_day"])).all():
        raise ImpulseDataError("E1 liegt nicht in der Sitzung des Signaltags.")


def build_ticker_frame(ticker: str, zone: str, signal: pd.DataFrame, hourly: pd.DataFrame, daily: pd.DataFrame,
                       bench_hourly: pd.DataFrame, bench_daily: pd.DataFrame, spec: ImpulseSpec = SPEC,
                       tax_model: TransactionTaxModel = DEFAULT_TAX_MODEL) -> pd.DataFrame:
    """One row per signal day of ``ticker`` (events and non-events) with raw, benchmark and excess window returns,
    EDGE estimate and the FTT of the overnight variants."""
    points = session_points(hourly, daily, spec)
    bench = benchmark_prices(bench_hourly, bench_daily, points)
    raw = window_returns(points)
    mkt = window_returns(bench)
    betas = pd.DataFrame({w: rolling_beta(raw[w], mkt[w], spec) for w in WINDOWS}, index=points.index)
    excess = raw - betas * mkt
    edge_bps = edge_spread_bps(hourly, points.index, spec)

    days = pd.DatetimeIndex(signal.index).intersection(points.index)
    frame = signal.loc[days].copy()
    frame = frame.join(points.loc[days])
    frame = frame[frame["regular"].astype(bool) & frame["e1_time"].notna()]
    frame.index.name = "signal_day"
    for w in WINDOWS:
        frame[f"r_{w}"] = raw[w].reindex(frame.index).to_numpy()
        frame[f"rm_{w}"] = mkt[w].reindex(frame.index).to_numpy()
        frame[f"beta_{w}"] = betas[w].reindex(frame.index).to_numpy()
        frame[f"x_{w}"] = excess[w].reindex(frame.index).to_numpy()
    frame["edge_bps"] = edge_bps.reindex(frame.index).to_numpy()
    # FTT of the overnight variants (``cost_model`` convention): a long buys at T, a short covers (buys) at T⁺.
    frame["ftt_long_bps"] = [1e4 * tax_model.purchase_rate(ticker, pd.Timestamp(d)) for d in frame.index]
    frame["ftt_short_bps"] = [1e4 * tax_model.purchase_rate(ticker, pd.Timestamp(d)) for d in frame["target_day"]]
    frame.insert(0, "signal_day", frame.index)
    frame.insert(0, "zone", zone)
    frame.insert(0, "ticker", ticker)
    frame.index.name = "date"
    validate_trade_timing(frame, spec)
    return frame


def subperiod_of(target_days: pd.Series, spec: ImpulseSpec = SPEC) -> pd.Series:
    """Label of the delivery-day sub-period (``None`` outside every period)."""
    days = pd.DatetimeIndex(target_days)
    labels = pd.Series(None, index=target_days.index, dtype=object)
    for label, first, last in spec.subperiods:
        mask = (days >= pd.Timestamp(first)) & (days <= pd.Timestamp(last))
        labels[np.asarray(mask)] = label
    return labels


def add_trade_metrics(frame: pd.DataFrame, spec: ImpulseSpec = SPEC) -> pd.DataFrame:
    """Signed gross / net returns (bps) per variant and cost scenario; ``sign`` 0 rows get NaN signed values."""
    out = frame.copy()
    sign = out["sign"].astype(float).where(out["sign"] != 0)
    commission = spec.commission_bps()
    out["subperiod"] = subperiod_of(out["target_day"], spec)
    out["ftt_overnight_bps"] = np.where(out["sign"] < 0, out["ftt_short_bps"], out["ftt_long_bps"])
    for w in WINDOWS:
        out[f"s_{w}_bps"] = 1e4 * sign * out[f"r_{w}"]
        out[f"sx_{w}_bps"] = 1e4 * sign * out[f"x_{w}"]
    for variant, (w, overnight) in VARIANTS.items():
        ftt = out["ftt_overnight_bps"] if overnight else 0.0
        gross = out[f"s_{w}_bps"]
        out[f"net_{variant}_primary"] = gross - spec.spread_bps_primary - commission - ftt
        out[f"net_{variant}_edge"] = gross - out["edge_bps"] - commission - ftt
        out[f"breakeven_{variant}"] = gross - commission - ftt
        out[f"ftt_{variant}"] = ftt if overnight else 0.0
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------------
def hac_mean_test(values: np.ndarray, hac_lags: int = SPEC.hac_lags) -> tuple[float, float]:
    """Newey-West t and two-sided p of the mean of a time-ordered series (NaN if < 3 obs or zero variance)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 3 or np.std(v) == 0:
        return float("nan"), float("nan")
    lags = min(hac_lags, len(v) - 2)
    fit = sm.OLS(v, np.ones(len(v))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.tvalues[0]), float(fit.pvalues[0])


def clustered_mean_test(values: pd.Series, spec: ImpulseSpec = SPEC) -> dict[str, float]:
    """Mean of trade values with inference over per-date means (index = signal day, duplicates allowed).

    Returns ``n_obs``, ``n_dates``, ``mean_trade``, ``mean_date``, ``sd_date``, ``t`` (Newey-West on date means),
    ``p``, ``p_wilcoxon``, ``hit_rate`` (share of trades > 0), ``p_binom``.
    """
    v = values.dropna()
    result: dict[str, float] = {"n_obs": float(len(v)), "n_dates": float("nan"), "mean_trade": float("nan"),
                                "mean_date": float("nan"), "sd_date": float("nan"), "t": float("nan"),
                                "p": float("nan"), "p_wilcoxon": float("nan"), "hit_rate": float("nan"),
                                "p_binom": float("nan")}
    if v.empty:
        return result
    by_date = v.groupby(level=0).mean().sort_index()
    t, p = hac_mean_test(by_date.to_numpy(), spec.hac_lags)
    hits = int((v > 0).sum())
    result.update(n_dates=float(len(by_date)), mean_trade=float(v.mean()), mean_date=float(by_date.mean()),
                  sd_date=float(by_date.std(ddof=1)) if len(by_date) > 1 else float("nan"), t=t, p=p,
                  hit_rate=hits / len(v), p_binom=float(stats.binomtest(hits, len(v), 0.5).pvalue))
    if len(by_date) >= 10 and (by_date != 0).any():
        result["p_wilcoxon"] = float(stats.wilcoxon(by_date.to_numpy()).pvalue)
    return result


def difference_test(event: pd.Series, control: pd.Series) -> dict[str, float]:
    """Welch test of per-date means: event days minus non-event days (unsigned returns, bps)."""
    a = event.dropna().groupby(level=0).mean()
    b = control.dropna().groupby(level=0).mean()
    out = {"n_event_dates": float(len(a)), "n_control_dates": float(len(b)), "mean_event": float(a.mean()) if len(a) else
           float("nan"), "mean_control": float(b.mean()) if len(b) else float("nan"), "diff": float("nan"),
           "t": float("nan"), "p": float("nan")}
    if len(a) >= 3 and len(b) >= 3:
        test = stats.ttest_ind(a.to_numpy(), b.to_numpy(), equal_var=False)
        out.update(diff=float(a.mean() - b.mean()), t=float(test.statistic), p=float(test.pvalue))
    return out


def _selection(trades: pd.DataFrame, sign: str) -> pd.DataFrame:
    events = trades[trades["sign"] != 0]
    if sign == SIGN_SPIKE:
        return events[events["sign"] > 0]
    if sign == SIGN_DROP:
        return events[events["sign"] < 0]
    return events


def pooled_table(trades: pd.DataFrame, columns: Mapping[str, str], spec: ImpulseSpec = SPEC,
                 extra: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Date-clustered tests of ``columns`` (label → column) for spikes, drops and both."""
    rows = []
    for sign in (SIGN_BOTH, SIGN_SPIKE, SIGN_DROP):
        sel = _selection(trades, sign)
        for label, column in columns.items():
            rows.append({**(extra or {}), "sign": sign, "measure": label,
                         **clustered_mean_test(sel[column], spec)})
    return pd.DataFrame(rows)


def per_ticker_table(trades: pd.DataFrame, column: str, spec: ImpulseSpec = SPEC) -> pd.DataFrame:
    """Per ticker × sign: mean, Newey-West t, p and BH-adjusted p over the family (all tickers × both signs)."""
    rows = []
    for ticker, group in trades.groupby("ticker", sort=False):
        for sign in (SIGN_SPIKE, SIGN_DROP):
            sel = _selection(group, sign)[column].dropna().sort_index()
            n = len(sel)
            t, p = hac_mean_test(sel.to_numpy(), spec.hac_lags) if n >= spec.min_obs_per_ticker else (np.nan, np.nan)
            rows.append({"ticker": ticker, "sign": sign, "n": n, "mean": float(sel.mean()) if n else np.nan,
                         "hit_rate": float((sel > 0).mean()) if n else np.nan, "t": t, "p": p})
    table = pd.DataFrame(rows)
    ok = table["p"].notna()
    table["p_bh"] = np.nan
    if ok.any():
        table.loc[ok, "p_bh"] = multipletests(table.loc[ok, "p"], alpha=spec.fdr_q, method="fdr_bh")[1]
    return table


def cap_selection(trades: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Per signal day the ``cap`` events with the largest |x_T| (ties: ticker order of the registry)."""
    events = trades[trades["sign"] != 0].copy()
    order = {t: i for i, t in enumerate(SPEC.tickers)}
    events["_abs"] = events["x"].abs()
    events["_ord"] = events["ticker"].map(order).fillna(len(order))
    events = events.sort_values(["signal_day", "_abs", "_ord"], ascending=[True, False, True], kind="mergesort")
    kept = events.groupby("signal_day", sort=False).head(cap)
    return kept.drop(columns=["_abs", "_ord"]).sort_index(kind="mergesort")


def strategy_metrics(selected: pd.DataFrame, net_column: str, gross_column: str, calendar: pd.DatetimeIndex,
                     spec: ImpulseSpec = SPEC, *, overnight: bool = False) -> dict[str, float]:
    """Basket view: daily return = mean net return of the day's trades (0 without trades) on ``calendar``."""
    net = selected[net_column].dropna()
    if net.empty:
        return {"n_trades": 0.0}
    daily = (net / 1e4).groupby(level=0).mean().reindex(calendar, fill_value=0.0)
    mean, sd = float(daily.mean()), float(daily.std(ddof=1))
    sharpe = mean / sd * math.sqrt(spec.trading_days_per_year) if sd > 0 else float("nan")
    skew = float(stats.skew(daily.to_numpy())) if len(daily) > 2 else float("nan")
    kurt = float(stats.kurtosis(daily.to_numpy(), fisher=False)) if len(daily) > 3 else float("nan")
    equity = daily.cumsum()
    max_dd = float((equity - equity.cummax()).min())
    out: dict[str, float] = {
        "n_trades": float(len(net)), "n_days_traded": float(net.groupby(level=0).size().shape[0]),
        "n_days_calendar": float(len(calendar)), "hit_rate": float((net > 0).mean()),
        "mean_gross_bps": float(selected[gross_column].dropna().mean()), "mean_net_bps": float(net.mean()),
        "total_net_eur": float((net / 1e4 * spec.notional_eur).sum()), "sharpe_ann": sharpe, "skew": skew,
        "kurtosis": kurt, "max_drawdown": max_dd, "overnight": float(overnight),
    }
    if math.isfinite(sharpe) and len(daily) > 2 and math.isfinite(skew) and math.isfinite(kurt):
        _, z1, psr = calculate_dsr(sharpe, 1, len(daily), skew, kurt, periods_per_year=spec.trading_days_per_year)
        sr0, zn, dsr = calculate_dsr(sharpe, spec.dsr_reference_trials, len(daily), skew, kurt,
                                     periods_per_year=spec.trading_days_per_year)
        out.update(psr=psr, dsr=dsr, dsr_z=zn, dsr_sr0_ann=sr0)
    return out


def verdict(trades: pd.DataFrame, variant: str, spec: ImpulseSpec = SPEC) -> dict[str, Any]:
    """Pre-registered PASS/FAIL of one entry × exit variant (see module docstring)."""
    window, _ = VARIANTS[variant]
    gross_col, net_col = f"s_{window}_bps", f"net_{variant}_primary"
    events = _selection(trades, SIGN_BOTH)
    pooled = clustered_mean_test(events[gross_col], spec)
    net = clustered_mean_test(events[net_col], spec)
    spike = clustered_mean_test(_selection(trades, SIGN_SPIKE)[gross_col], spec)
    drop = clustered_mean_test(_selection(trades, SIGN_DROP)[gross_col], spec)
    periods = {label: clustered_mean_test(events.loc[events["subperiod"] == label, gross_col], spec)
               for label, _, _ in spec.subperiods}
    conditions = {
        "gross_significant": bool(pooled["mean_date"] > 0 and pooled["t"] >= spec.t_critical),
        "net_positive_primary_cost": bool(net["mean_trade"] > 0),
        "both_signs_positive": bool(spike["mean_trade"] > 0 and drop["mean_trade"] > 0),
        "both_subperiods_positive": bool(all(p["mean_trade"] > 0 for p in periods.values())),
    }
    return {"variant": variant, "passed": all(conditions.values()), "conditions": conditions,
            "gross": pooled, "net_primary": net, "spike": spike, "drop": drop, "subperiods": periods}


# ---------------------------------------------------------------------------------------------------------------------
# Inputs and orchestration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ImpulseInputs:
    """Verified inputs: hourly + official daily bars per ticker (and benchmark), hourly power prices per zone."""

    hourly: Mapping[str, pd.DataFrame]
    daily: Mapping[str, pd.DataFrame]
    power: Mapping[str, pd.DataFrame]
    meta: Mapping[str, Any] = field(default_factory=dict)


def load_inputs(intraday_dir: Path = INTRADAY_DIR, power_dir: Path = POWER_PRICE_DIR,
                spec: ImpulseSpec = SPEC) -> ImpulseInputs:
    """Checksum-verified intraday files (manifest) and power prices of every mapped zone.

    Raises:
        ImpulseDataError: a zone has no active price file.
        FileNotFoundError / IntradayDataError: missing or corrupt intraday file.
    """
    table = ticker_table(spec.tickers)
    names = [*spec.tickers, spec.benchmark]
    hourly = {t: load_bars(t, HOURLY_INTERVAL, directory=intraday_dir) for t in names}
    daily = {t: load_bars(t, DAILY_INTERVAL, directory=intraday_dir) for t in names}
    power_manifest = read_power_manifest(power_dir)
    zones = sorted(set(table["zone"]))
    if inactive := [z for z in zones if z not in power_manifest["zones"]]:
        raise ImpulseDataError(f"Zonen ohne Preisdatei: {inactive}")
    power = {z: load_power_prices(z, directory=power_dir) for z in zones}
    intraday_manifest = read_intraday_manifest(intraday_dir)
    meta = {
        "intraday": {"as_of": intraday_manifest.get("as_of"), "updated_at_utc": intraday_manifest.get("updated_at_utc"),
                     "files": {t: {i: intraday_manifest["tickers"][t][i]["sha256"] for i in
                                   (HOURLY_INTERVAL, DAILY_INTERVAL)} for t in names}},
        "power": {z: {"file": power_manifest["zones"][z]["file"], "sha256": power_manifest["zones"][z]["sha256"]}
                  for z in zones},
    }
    return ImpulseInputs(hourly=hourly, daily=daily, power=power, meta=meta)


def build_trades(inputs: ImpulseInputs, spec: ImpulseSpec = SPEC, *, threshold: float | None = None) -> pd.DataFrame:
    """Trade table of all tickers (events and non-events) restricted to the hourly window."""
    table = ticker_table(spec.tickers)
    baseload = {z: daily_baseload(p) for z, p in inputs.power.items()}
    parts = []
    for ticker in spec.tickers:
        zone = str(table.loc[ticker, "zone"])
        sessions = pd.DatetimeIndex(inputs.daily[ticker].index)
        signal = build_signal(baseload[zone], sessions, spec)
        if threshold is not None:
            signal["sign"] = classify(signal["x"], threshold)
        parts.append(build_ticker_frame(ticker, zone, signal, inputs.hourly[ticker], inputs.daily[ticker],
                                        inputs.hourly[spec.benchmark], inputs.daily[spec.benchmark], spec))
    trades = pd.concat(parts).sort_index(kind="mergesort")
    return add_trade_metrics(trades, spec)


def trading_calendar(inputs: ImpulseInputs, trades: pd.DataFrame, spec: ImpulseSpec = SPEC) -> pd.DatetimeIndex:
    """Union of the tickers' sessions between the first and the last signal day (strategy return calendar)."""
    days = pd.DatetimeIndex(sorted(set().union(*(set(pd.DatetimeIndex(inputs.daily[t].index)) for t in spec.tickers))))
    first, last = pd.DatetimeIndex(trades.index).min(), pd.DatetimeIndex(trades.index).max()
    return _as_days(days[(days >= first) & (days <= last)])


def run_analysis(inputs: ImpulseInputs, spec: ImpulseSpec = SPEC) -> dict[str, Any]:
    """Every table of the report (pure function of the inputs and the specification)."""
    trades = build_trades(inputs, spec)
    events = trades[trades["sign"] != 0]
    n_tests: dict[str, int] = {}
    calendar = trading_calendar(inputs, trades, spec)

    counts = []
    for ticker, g in trades.groupby("ticker", sort=False):
        counts.append({"ticker": ticker, "zone": g["zone"].iloc[0], "signal_days": len(g),
                       "spikes": int((g["sign"] > 0).sum()), "drops": int((g["sign"] < 0).sum()),
                       "first": g.index.min(), "last": g.index.max(),
                       "x_p05": float(g["x"].quantile(0.05)), "x_p50": float(g["x"].median()),
                       "x_p95": float(g["x"].quantile(0.95)),
                       "e1_local": pd.DatetimeIndex(g["e1_time"]).strftime("%H:%M").value_counts().idxmax(),
                       "edge_median_bps": float(g["edge_bps"].median()),
                       "ftt_overnight_bps_max": float(g["ftt_overnight_bps"].max())})
    counts_df = pd.DataFrame(counts)

    path_cols = {w: f"s_{w}_bps" for w in PATH_WINDOWS}
    path_raw = pooled_table(trades, path_cols, spec, {"return_type": RETURN_RAW})
    path_excess = pooled_table(trades, {w: f"sx_{w}_bps" for w in PATH_WINDOWS}, spec, {"return_type": RETURN_EXCESS})
    n_tests["path"] = len(path_raw) + len(path_excess)

    ticker_tables = {f"{w}|{rt}": per_ticker_table(trades, f"{'s' if rt == RETURN_RAW else 'sx'}_{w}_bps", spec)
                     for w in ("E1_A", "E1_B", "placebo") for rt in (RETURN_RAW, RETURN_EXCESS)}
    n_tests["per_ticker"] = int(sum(t["p"].notna().sum() for t in ticker_tables.values()))

    control = []
    non_events = trades[trades["sign"] == 0]
    for sign_label, sign_value in ((SIGN_SPIKE, 1), (SIGN_DROP, -1)):
        ev = trades[trades["sign"] == sign_value]
        for w in ("placebo", "E1_A", "E1_B"):
            for rt, prefix in ((RETURN_RAW, "r"), (RETURN_EXCESS, "x")):
                control.append({"sign": sign_label, "window": w, "return_type": rt,
                                **difference_test(1e4 * ev[f"{prefix}_{w}"], 1e4 * non_events[f"{prefix}_{w}"])})
    control_df = pd.DataFrame(control)
    n_tests["control"] = len(control_df)

    verdicts = {v: verdict(trades, v, spec) for v in VARIANTS}
    n_tests["verdict"] = len(VARIANTS) * (5 + len(spec.subperiods))

    commission = spec.commission_bps()
    cost_rows = []
    for variant, (w, overnight) in VARIANTS.items():
        gross = events[f"s_{w}_bps"]
        ftt = events["ftt_overnight_bps"] if overnight else 0.0
        scenarios: dict[str, pd.Series] = {"gross": gross, "commission+FTT only (break-even spread)":
                                           gross - commission - ftt}
        for s in sorted({*spec.spread_bps_band, spec.spread_bps_primary}):
            scenarios[f"spread {s:g} bps"] = gross - s - commission - ftt
        scenarios["EDGE"] = gross - events["edge_bps"] - commission - ftt
        for notional in spec.notional_sensitivity_eur:
            scenarios[f"{spec.spread_bps_primary:g} bps @ {notional:,.0f} EUR"] = (
                gross - spec.spread_bps_primary - spec.commission_bps(notional) - ftt)
        for label, series in scenarios.items():
            cost_rows.append({"variant": variant, "scenario": label, **clustered_mean_test(series, spec)})
    costs_df = pd.DataFrame(cost_rows)
    n_tests["costs"] = len(costs_df)

    strategy_rows = []
    capped = cap_selection(trades, spec.max_concurrent_positions)
    for selection, sel in ((SELECTION_ALL, events), (SELECTION_CAP, capped)):
        for variant, (w, overnight) in VARIANTS.items():
            for cost in ("primary", "edge"):
                strategy_rows.append({"selection": selection, "variant": variant, "cost": cost,
                                      **strategy_metrics(sel, f"net_{variant}_{cost}", f"s_{w}_bps", calendar, spec,
                                                         overnight=overnight)})
    strategy_df = pd.DataFrame(strategy_rows)

    period_rows = []
    for label, _, _ in spec.subperiods:
        sub = trades[trades["subperiod"] == label]
        for variant, (w, _) in VARIANTS.items():
            for sign in (SIGN_BOTH, SIGN_SPIKE, SIGN_DROP):
                period_rows.append({"period": label, "variant": variant, "sign": sign,
                                    **clustered_mean_test(_selection(sub, sign)[f"s_{w}_bps"], spec)})
    periods_df = pd.DataFrame(period_rows)
    n_tests["subperiods"] = len(periods_df)

    sensitivity_rows = []
    for threshold in (spec.event_threshold, *spec.sensitivity_thresholds):
        alt = trades.copy()
        alt["sign"] = classify(alt["x"], threshold)
        alt = add_trade_metrics(alt.drop(columns=[c for c in alt.columns if c.startswith(("s_", "sx_", "net_",
                                                                                           "breakeven_", "ftt_E"))]),
                                spec)
        for variant, (w, _) in VARIANTS.items():
            for sign in (SIGN_BOTH, SIGN_SPIKE, SIGN_DROP):
                sensitivity_rows.append({"threshold": threshold, "variant": variant, "sign": sign,
                                         "gross": clustered_mean_test(_selection(alt, sign)[f"s_{w}_bps"], spec),
                                         "net_primary": clustered_mean_test(
                                             _selection(alt, sign)[f"net_{variant}_primary"], spec)})
    n_tests["sensitivity"] = 2 * len(sensitivity_rows)

    return {"spec": spec, "meta": dict(inputs.meta), "trades": trades, "counts": counts_df,
            "path_raw": path_raw, "path_excess": path_excess, "ticker_tables": ticker_tables,
            "control": control_df, "verdicts": verdicts, "costs": costs_df, "strategy": strategy_df,
            "periods": periods_df, "sensitivity": sensitivity_rows, "calendar": calendar, "n_tests": n_tests}


# ---------------------------------------------------------------------------------------------------------------------
# Plumbing: synthetic prices on the real timestamps (blind protocol)
# ---------------------------------------------------------------------------------------------------------------------
def synthetic_inputs(inputs: ImpulseInputs, seed: int) -> ImpulseInputs:
    """Replace every equity/benchmark price by a random walk on the real bar timestamps (power prices unchanged).

    Official daily open/close are derived from the same walk (open = first 1h open, close = last 1h close plus
    noise), dividends and splits are zeroed, so the whole pipeline runs without any real equity return.
    """
    rng = np.random.default_rng(seed)
    hourly_out: dict[str, pd.DataFrame] = {}
    daily_out: dict[str, pd.DataFrame] = {}
    for ticker, bars in inputs.hourly.items():
        n = len(bars)
        log_close = np.log(20.0) + np.cumsum(rng.normal(0.0, 0.004, n))
        close = np.exp(log_close)
        open_ = np.exp(log_close - rng.normal(0.0, 0.002, n))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 0.002, n)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 0.002, n)))
        synth = bars.copy()
        synth[["open", "high", "low", "close"]] = np.column_stack([open_, high, low, close])
        hourly_out[ticker] = synth
        daily = inputs.daily[ticker].copy()
        session = synth.groupby("session_date")
        first_open, last_close = session["open"].first(), session["close"].last()
        level = pd.Series(np.exp(np.log(20.0) + np.cumsum(rng.normal(0, 0.01, len(daily)))), index=daily.index)
        d_open = first_open.reindex(daily.index).fillna(level)
        d_close = (last_close * np.exp(rng.normal(0, 0.001, len(last_close)))).reindex(daily.index).fillna(level)
        daily["open"], daily["close"] = d_open.to_numpy(), d_close.to_numpy()
        daily["high"] = np.maximum(daily["open"], daily["close"]) * 1.01
        daily["low"] = np.minimum(daily["open"], daily["close"]) * 0.99
        daily["dividend"], daily["split"] = 0.0, 0.0   # real cash amounts would be jumps on a synthetic price level
        daily_out[ticker] = daily
    return ImpulseInputs(hourly=hourly_out, daily=daily_out, power=inputs.power,
                         meta={**inputs.meta, "synthetic_seed": seed})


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
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else round(float(value), 8)
    if value is pd.NaT:
        return None
    return value


TRADE_EXPORT_COLUMNS: Final[tuple[str, ...]] = (
    "ticker", "zone", "signal_day", "target_day", "x", "sign", "subperiod", "e1_time", "e1_price", "close_official",
    "next_open_adj", "edge_bps", "ftt_overnight_bps", "s_placebo_bps", "s_E1_A_bps", "s_E1_B_bps", "s_E2_A_bps",
    "s_E2_B_bps", "sx_E1_A_bps", "net_E1→A_primary", "net_E1→B_primary")


def summary_to_json(result: Mapping[str, Any], *, generated_at: datetime | None = None,
                    commit: str | None = None) -> dict[str, Any]:
    """JSON summary: spec + hash, inputs, all aggregate tables, the event-trade list."""
    spec: ImpulseSpec = result["spec"]
    trades: pd.DataFrame = result["trades"]
    events = trades[trades["sign"] != 0]
    export = events[[c for c in TRADE_EXPORT_COLUMNS if c in events.columns]].copy()
    export["e1_time"] = pd.DatetimeIndex(export["e1_time"]).strftime("%Y-%m-%d %H:%M %Z")
    return _jsonable({
        "title": "Frontier 1 - intraday post-auction impulse (ENTSO-E day-ahead 13:00 CET → EUR utility 1H bars)",
        "status": ("exploratory dev measurement - no DSR trial registered; data/dsr_trial_log.json untouched; "
                   "DSR at N = %d is informational" % spec.dsr_reference_trials),
        "generated_at_utc": (generated_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "code_commit": commit,
        "spec": asdict(spec), "spec_sha256": spec.sha256(),
        "inputs": result["meta"],
        "sample": {"n_signal_rows": len(trades), "n_events": len(events), "n_dates": len(result["calendar"]),
                   "first": result["calendar"].min(), "last": result["calendar"].max()},
        "counts": result["counts"],
        "verdicts": result["verdicts"],
        "path": {"raw": result["path_raw"], "excess": result["path_excess"]},
        "per_ticker": result["ticker_tables"],
        "control": result["control"],
        "costs": result["costs"],
        "strategy": result["strategy"],
        "subperiods": result["periods"],
        "sensitivity": result["sensitivity"],
        "n_tests": {**result["n_tests"], "total": int(sum(result["n_tests"].values()))},
        "event_trades": export.reset_index(drop=True),
    })


def _num(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{value:.{digits}f}".replace("-", "−")


def _bps(value: Any, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{value:+.{digits}f}".replace("-", "−")


def _p(value: Any) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def _stars(p: Any) -> str:
    if p is None or not isinstance(p, float) or not math.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _cell(r: Mapping[str, Any]) -> str:
    return f"{_bps(r['mean_trade'])} (t {_num(r['t'])}{_stars(r['p'])}, n {int(r['n_obs'])})"


def _md_table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _manual_block(existing: str | None) -> str:
    if existing and MANUAL_BEGIN in existing and MANUAL_END in existing:
        start = existing.index(MANUAL_BEGIN)
        return existing[start:existing.index(MANUAL_END) + len(MANUAL_END)]
    return (f"{MANUAL_BEGIN}\n## 0. Befund\n\n_Noch nicht kommentiert - wird nach Sichtung der Tabellen von Hand "
            f"ergänzt; dieser Block bleibt bei jeder Neuerzeugung erhalten._\n{MANUAL_END}")


WINDOW_LABELS: Final[dict[str, str]] = {
    "placebo": "Placebo 09:00 → 12:00 (vor Publikation)", "pubhour": "12:00 → E1 (Publikationsstunde)",
    "E1_14": "E1 → 14:00", "E1_15": "E1 → 15:00",
    "E1_16": "E1 → 16:00", "E1_A": "E1 → 17:30 (offizieller Schluss)", "E1_Alast": "E1 → letzter 1h-Close",
    "E1_B": "E1 → T+1 09:00 (offizielles Open)"}


def render_markdown(result: Mapping[str, Any], summary: Mapping[str, Any], existing: str | None = None) -> str:
    """Report ``docs/INTRADAY_IMPULSE_RESULTS.md``; the manual block of ``existing`` is carried over verbatim."""
    spec: ImpulseSpec = result["spec"]
    trades: pd.DataFrame = result["trades"]
    events = trades[trades["sign"] != 0]
    commit = summary.get("code_commit") or "unbekannt"
    parts = [
        "# Frontier 1: Intraday Post-Auction Impulse (13:00-17:30 CET)",
        f"Erzeugt {summary['generated_at_utc']} von `src/analysis/intraday_auction_impulse.py` · Code-Commit "
        f"`{str(commit)[:10]}` · Spezifikation `{spec.version}` (SHA-256 `{spec.sha256()[:16]}`) · Intraday-Stand "
        f"`{result['meta'].get('intraday', {}).get('as_of')}` · SHA-256 je Datei in der JSON.",
        f"**Explorative Dev-Messung, kein DSR-Trial:** das 1h-Fenster ({summary['sample']['first']} → "
        f"{summary['sample']['last']}) liegt im verbrauchten Holdout des EUR-Sleeves (§4d). Spezifikation vor dem ersten "
        f"Lauf auf echten Renditen committet (blind); `data/dsr_trial_log.json` unverändert, DSR bei N = "
        f"{spec.dsr_reference_trials} nur informativ. Tabellen generiert (`data/fundamental/intraday_summary.json`); "
        f"nur Abschnitt 0 ist von Hand geschrieben.",
        _manual_block(existing),
    ]

    parts.append("## 1. Design (vorab eingefroren)")
    parts.append(_md_table(["Baustein", "Festlegung"], [
        ("Universum", ", ".join(spec.tickers) + f" (alle Erzeuger); Benchmark {spec.benchmark}"),
        ("Signaltag T", "Sitzung des Titels, deren nächste Sitzung der nächste Kalendertag ist (Auktion T 13:00 → "
                        "Liefertag T+1 = Handelstag); Freitage/Vorfeiertage ausgeschlossen"),
        ("Signal", f"x_T = B(T+1)/MA{spec.ma_window} − 1; B = Baseload des CET-Liefertags (vollständige Tage), MA über "
                   f"die {spec.ma_window} Sitzungen vor T+1 (alle vor T−1 13:00 publiziert), MA ≥ "
                   f"{spec.price_floor_eur_mwh:g} EUR/MWh"),
        ("Ereignis", f"Spike x_T > +{spec.event_threshold:.0%} → long, Drop x_T < −{spec.event_threshold:.0%} → short; "
                     f"Sensitivität ±{', ±'.join(f'{t:.0%}' for t in spec.sensitivity_thresholds)}"),
        ("Entry", f"E1 = Open des ersten 1h-Bars ab {spec.publication_local} (spätestens {spec.latest_entry_local}; "
                  "VER.VI 13:55); E2 = Close dieses Bars"),
        ("Exit", "A = offizieller Schluss T (Schlussauktion 17:30); A-last = letzter 1h-Close; B = offizielles Open T+1 "
                 "(Dividende/Split bereinigt)"),
        ("Placebo", f"offizielles Open T → letzter 1h-Close bis {spec.placebo_end_local} (vor der Publikation, real "
                    "≈ 12:42-12:57); Publikationsstunde 12:00 → E1 separat"),
        ("Kosten", f"Spread {spec.spread_bps_primary:g} bps Round Trip (Band {spec.spread_bps_band[0]:g}-"
                   f"{spec.spread_bps_band[1]:g}; EDGE kausal {spec.edge_window_sessions} Sitzungen) + Kommission "
                   f"{spec.orders_per_round_trip} × {spec.commission_per_order_eur:.2f} EUR bei "
                   f"{spec.notional_eur:,.0f} EUR = {spec.commission_bps():.0f} bps; FTT nur über Nacht (Kaufbein)"),
        ("Marktmodell", f"β je Titel und Fenster aus den {spec.beta_window_sessions} Sitzungen vor T (≥ "
                        f"{spec.beta_min_obs}, [{spec.beta_bounds[0]:g}, {spec.beta_bounds[1]:g}]) gegen "
                        f"{spec.benchmark}"),
        ("Inferenz", f"Mittel je Signaltag, Newey-West-t ({spec.hac_lags} Lags), Wilcoxon; je Titel BH q = "
                     f"{spec.fdr_q:.0%}"),
        ("Urteil", "PASS ⇔ gepoolt brutto t ≥ 1.96 und > 0, netto (Primärkosten) > 0, Spikes und Drops je > 0, beide "
                   "Teilperioden > 0"),
    ]))

    parts.append("## 2. Stichprobe")
    parts.append(_md_table(
        ["Titel", "Zone", "Signaltage", "Spikes", "Drops", "x P5 / P50 / P95", "E1", "EDGE Median", "FTT über Nacht"],
        [(r.ticker, r.zone, r.signal_days, r.spikes, r.drops,
          f"{_bps(100 * r.x_p05, 0)} / {_bps(100 * r.x_p50, 0)} / {_bps(100 * r.x_p95, 0)} %", r.e1_local,
          f"{_num(r.edge_median_bps, 1)} bps", f"{_num(r.ftt_overnight_bps_max, 0)} bps")
         for r in result["counts"].itertuples()]))
    parts.append(f"Signaltage {len(trades)}, davon Ereignisse {len(events)} ({int((events['sign'] > 0).sum())} Spikes, "
                 f"{int((events['sign'] < 0).sum())} Drops) an {events.index.nunique()} Signaltagen.")

    parts.append("## 3. Urteil je Variante (vorab registriert)")
    rows = []
    for variant, v in result["verdicts"].items():
        c = v["conditions"]
        rows.append((variant, _cell(v["gross"]), _cell(v["net_primary"]), _cell(v["spike"]), _cell(v["drop"]),
                     " / ".join(_bps(p["mean_trade"]) for p in v["subperiods"].values()),
                     "✅ PASS" if v["passed"] else "❌ FAIL",
                     ", ".join(k for k, ok in c.items() if not ok) or "–"))
    parts.append(_md_table(["Variante", "brutto (bps, gepoolt)", "netto 35 bps + Komm.", "Spikes brutto",
                            "Drops brutto", "Teilperioden brutto", "Urteil", "verfehlt"], rows))

    parts.append("## 4. Intraday-Pfad (kumulativ, vorzeichenbereinigt, bps)")
    parts.append("Zelle: mittlere signierte Rendite je Trade in bps (t: Newey-West über die Mittel je Signaltag; "
                 "* p < 0.05, ** < 0.01, *** < 0.001).")
    for label, frame in (("Rohrendite", result["path_raw"]), ("Marktmodell-Überrendite", result["path_excess"])):
        pivot = {(r["measure"], r["sign"]): r for r in frame.to_dict(orient="records")}
        parts.append(f"### {label}")
        parts.append(_md_table(["Fenster", "alle", "Spikes (long)", "Drops (short)"], [
            (WINDOW_LABELS[w], *(_cell(pivot[(w, s)]) for s in (SIGN_BOTH, SIGN_SPIKE, SIGN_DROP)))
            for w in PATH_WINDOWS]))

    parts.append("## 5. Kosten und Netto-Ergebnis je Trade (bps)")
    cost_pivot = {(r["variant"], r["scenario"]): r for r in result["costs"].to_dict(orient="records")}
    scenarios = list(dict.fromkeys(result["costs"]["scenario"]))
    parts.append(_md_table(["Szenario", *VARIANTS], [
        (s, *(_cell(cost_pivot[(v, s)]) for v in VARIANTS)) for s in scenarios]))

    parts.append("## 6. Strategie-Sicht (informativ, kein Trial)")
    parts.append("Tagesrendite = Mittel der Netto-Renditen der Trades des Tages (0 ohne Trade); Sharpe annualisiert "
                 f"(√{spec.trading_days_per_year}); DSR bei N = {spec.dsr_reference_trials} ohne Registrierung.")
    parts.append(_md_table(
        ["Auswahl", "Variante", "Kosten", "Trades", "Treffer", "Ø brutto", "Ø netto", "Σ netto EUR", "Sharpe",
         "MaxDD (Σ Tagesrendite)", "PSR", f"DSR (N={spec.dsr_reference_trials})"],
        [(r["selection"], r["variant"], r["cost"], int(r.get("n_trades", 0)), _num(r.get("hit_rate"), 3),
          _bps(r.get("mean_gross_bps")), _bps(r.get("mean_net_bps")), _num(r.get("total_net_eur"), 0),
          _num(r.get("sharpe_ann")), f"{_num(100 * r['max_drawdown'], 2)} %" if "max_drawdown" in r else "–",
          _num(r.get("psr"), 3), _num(r.get("dsr"), 3))
         for r in result["strategy"].to_dict(orient="records")]))

    parts.append("## 7. Kontrolle: Ereignistage minus Nicht-Ereignistage (unsigniert, bps)")
    parts.append(_md_table(["Ereignis", "Fenster", "Rendite", "Ereignis Ø", "Kontrolle Ø", "Differenz", "t", "p"], [
        (r["sign"], WINDOW_LABELS.get(r["window"], r["window"]), r["return_type"], _bps(r["mean_event"]),
         _bps(r["mean_control"]), _bps(r["diff"]), _num(r["t"]), _p(r["p"]))
        for r in result["control"].to_dict(orient="records")]))

    parts.append("## 8. Je Titel (E1 → 17:30, signiert, Rohrendite)")
    tt = result["ticker_tables"]["E1_A|raw"]
    placebo = {(r["ticker"], r["sign"]): r for r in result["ticker_tables"]["placebo|raw"].to_dict(orient="records")}
    overnight = {(r["ticker"], r["sign"]): r for r in result["ticker_tables"]["E1_B|raw"].to_dict(orient="records")}
    parts.append("† = hält Benjamini-Hochberg (q = 5 %) über die 16 Tests der Familie.")
    parts.append(_md_table(["Titel", "Ereignis", "n", "E1→A Ø bps (t)", "Treffer", "p", "p_BH", "E1→B Ø bps (t)",
                            "Placebo Ø bps (t)"], [
        (r["ticker"], r["sign"], r["n"], f"{_bps(r['mean'])} ({_num(r['t'])}{_stars(r['p'])})",
         _num(r["hit_rate"], 2), _p(r["p"]), _p(r["p_bh"]) + (" †" if (r["p_bh"] or 1) < spec.fdr_q else ""),
         f"{_bps(overnight[(r['ticker'], r['sign'])]['mean'])} ({_num(overnight[(r['ticker'], r['sign'])]['t'])})",
         f"{_bps(placebo[(r['ticker'], r['sign'])]['mean'])} ({_num(placebo[(r['ticker'], r['sign'])]['t'])})")
        for r in tt.to_dict(orient="records")]))

    parts.append("## 9. Teilperioden (Liefertag) und Schwellen-Sensitivität (brutto, signiert, bps)")
    per = result["periods"]
    parts.append(_md_table(["Periode", "Variante", "alle", "Spikes", "Drops"], [
        (period, variant, *(_cell(per[(per["period"] == period) & (per["variant"] == variant)
                                      & (per["sign"] == s)].iloc[0].to_dict()) for s in (SIGN_BOTH, SIGN_SPIKE,
                                                                                          SIGN_DROP)))
        for period in dict.fromkeys(per["period"]) for variant in VARIANTS]))
    parts.append(_md_table(["Schwelle", "Variante", "alle brutto", "alle netto (Primär)", "Spikes brutto",
                            "Drops brutto"], [
        (f"±{r_both['threshold']:.0%}", r_both["variant"], _cell(r_both["gross"]), _cell(r_both["net_primary"]),
         _cell(r_spike["gross"]), _cell(r_drop["gross"]))
        for r_both, r_spike, r_drop in zip(*(
            [r for r in result["sensitivity"] if r["sign"] == s] for s in (SIGN_BOTH, SIGN_SPIKE, SIGN_DROP)),
            strict=True)]))

    n_tests = summary["n_tests"]
    parts.append("## 10. Umfang der Tests und Reproduktion")
    parts.append(f"{n_tests['total']} Tests ({', '.join(f'{k} {v}' for k, v in n_tests.items() if k != 'total')}) - "
                 "zählen als Vorab-Exploration jeder späteren Registrierung.")
    parts.append(
        "```bash\n"
        "docker compose --profile research run --rm bot-research python3 -m src.data.intraday_fetcher --verify\n"
        "docker compose --profile research run --rm bot-research python3 -m src.analysis.intraday_auction_impulse\n"
        "docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_intraday_auction_impulse.py\n"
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
    rows = []
    for variant, v in result["verdicts"].items():
        rows.append({"variant": variant, "n": v["gross"]["n_obs"], "gross_bps": v["gross"]["mean_trade"],
                     "t": v["gross"]["t"], "net_bps": v["net_primary"]["mean_trade"],
                     "spike": v["spike"]["mean_trade"], "drop": v["drop"]["mean_trade"],
                     "verdict": "PASS" if v["passed"] else "FAIL"})
    print("\nUrteil je Variante (signiert, bps je Trade):\n" + pd.DataFrame(rows).round(2).to_string(index=False))
    path = result["path_raw"]
    print("\nPfad (Rohrendite, signiert, bps):\n" + path.pivot_table(
        index="measure", columns="sign", values="mean_trade").reindex(list(PATH_WINDOWS)).round(2).to_string())


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (0 = ok, 3 = data error)."""
    parser = argparse.ArgumentParser(description="Intraday Post-Auction Impulse (explorativ, kein DSR-Trial).")
    parser.add_argument("--intraday-dir", type=Path, default=INTRADAY_DIR)
    parser.add_argument("--power-dir", type=Path, default=POWER_PRICE_DIR)
    parser.add_argument("--json", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--md", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write", action="store_true", help="nur ausgeben, nichts schreiben")
    parser.add_argument("--plumbing", type=int, default=None, metavar="SEED",
                        help="synthetische Kurse auf den echten Zeitstempeln (nie geschrieben)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        inputs = load_inputs(args.intraday_dir, args.power_dir)
        if args.plumbing is not None:
            inputs = synthetic_inputs(inputs, args.plumbing)
        result = run_analysis(inputs)
    except (ImpulseDataError, FileNotFoundError, OSError, ValueError) as exc:
        logger.error("❌ %s", exc)
        return 3
    _print_headline(result)
    if args.plumbing is not None:
        logger.info("🔧 Plumbing-Lauf (Seed %d): synthetische Kurse - nichts geschrieben.", args.plumbing)
        return 0
    if not args.no_write:
        summary = write_outputs(result, args.json, args.md, commit=read_git_commit())
        logger.info("✅ %s + %s geschrieben (%d Tests).", args.json, args.md, summary["n_tests"]["total"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
