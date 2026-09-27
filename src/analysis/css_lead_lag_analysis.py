"""Margin lead-lag and event study: Clean Spark / Dark Spread → EUR utility returns (exploratory, no DSR trial).

Branch ``feature/fundamental-power-signals``, step after the day-ahead price study (docs/POWER_LEAD_LAG_RESULTS.md:
no robust lead-lag of the *price*). Question: does the *operating margin* of gas / coal plants (price minus fuel and
carbon cost, ``clean_spark_spread``) lead the returns of the utilities that earn it? Measurement, not a strategy:
no trading rule, no Sharpe, no parameter search; ``data/dsr_trial_log.json`` is not touched. The specification
``SPEC`` (hashed into every report) is committed **before** the first run on real equity returns (blind).

Causal timing (strict, checked row by row - ``CssStudyDataError``)
------------------------------------------------------------------
* Margin M(D) of delivery day D (baseload, complete days) = DA prices published D−1 13:00 CET/CEST minus fuel/CO₂
  settlements of the last trading day **before** D−1 (known ≥ 18:00, strictly before the gate closure D−1 12:00).
* Signal day T: trading day whose next trading day T⁺ is the next calendar day (as in the price study; Fridays and
  days before exchange holidays carry no signal - the next trading day's auction happens after the close).
  M(T⁺) is public at T 13:00 < equity close T 17:30; its fuel inputs are settlements of T−1 or earlier.
* Lag k = simple total return of the k-th grid day after T. k = 1, 2, 3 = the task's T+1…T+3 (the hypothesis);
  k = 0 (contains the 13:00 publication) and k = −1 (pre-publication placebo) are diagnostics.

Signals (per margin series ``css:<zone>`` / ``cds:<zone>``)
-----------------------------------------------------------
* ``z20`` (primary "Ausschlag"): z_T = (M(T⁺) − MA20) / SD20, MA/SD over the 20 grid days before T⁺ (all published
  before T 13:00), SD20 ≥ 0.5 EUR/MWh. Margins can be negative - a ratio to the MA (price study) is undefined here.
* ``dod`` (secondary): M(T⁺) − M(T) in EUR/MWh.
* Events (task: "CSS > 80. Perzentil / 20D-MA" and "< 20. Perzentil"): dev_T = M(T⁺) − MA20 is compared with the
  80th / 20th percentile of dev over the **previous** 250 signal days of the same series (≥ 120, causal) →
  ``expansion`` / ``collapse``. Declustered per series (≥ 7 grid days, first day of a cluster kept). Sensitivity:
  90/10 and 95/5.

Statistics
----------
* Cross-correlation per link (ticker × margin, ``MARGIN_LINKS``) × signal × return type (raw / relative to the
  leave-region-out sleeve) × lag: Pearson, Spearman, Newey-West t (5 lags). Benjamini-Hochberg q = 5 % per family
  signal × return type over the **hypothesis lags 1-3** (20 links × 3); lags −1/0 form their own BH family.
* Pooled per role (gas_generator, coal_generator, renewable_capture, control_network) with Driscoll-Kraay errors.
* Event study: CAR [−1,+5] (+ [−1,−1], [0,0], [0,+1], [+1,+5]) from a market model on [−260,−11] (≥ 120 obs)
  against the leave-region-out sleeve (primary) and a constant-mean model; inference clustered by event date;
  BH over the primary-model group tests (role × sign × window). Within-series contrast margin earners − control
  grids (same zone, same event). Sub-periods 2017-2019 / 2020-2026.

Usage::

    python3 -m src.analysis.css_lead_lag_analysis               # → data/fundamental/css_summary.json + docs report
    python3 -m src.analysis.css_lead_lag_analysis --no-write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from src.analysis.clean_spark_spread import (
    DEFAULT_PARAMS,
    MARGIN_LINKS,
    ROLE_CONTROL,
    ROLES,
    MarginDataError,
    MarginParams,
    annual_summary,
    link_table,
    margin_series,
    params_dict,
    required_series,
    zone_daily_margins,
)
from src.analysis.power_lead_lag_analysis import (
    MANUAL_BEGIN,
    MANUAL_END,
    MIN_CORRELATION_OBS,
    REGION_OF_ZONE,
    LeadLagDataError,
    _atomic_write_text,
    _jsonable,
    _md_table,
    _num,
    _p,
    _pct,
    _stars,
    close_utc,
    correlation_stats,
    event_abnormal_returns,
    grid_returns,
    lagged_values,
    leave_region_out_benchmark,
    load_inputs,
    summarize_car,
    trading_grid,
)
from src.config import DATA_DIR, PROJECT_ROOT
from src.data.commodity_fetcher import COMMODITY_DIR, CommodityDataError, read_manifest as read_commodity_manifest
from src.data.daily_fetcher import CALENDAR_QUORUM
from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.entsoe_fetcher import POWER_PRICE_DIR
from src.data.power_zone_mapping import assignment_for
from src.monitoring.code_version import read_git_commit

logger = logging.getLogger(__name__)

SIGNAL_Z: Final[str] = "z20"
SIGNAL_DOD: Final[str] = "dod"
SIGNALS: Final[tuple[str, ...]] = (SIGNAL_Z, SIGNAL_DOD)
RETURN_RAW: Final[str] = "raw"
RETURN_RELATIVE: Final[str] = "relative"
MODEL_MARKET: Final[str] = "market_model"
MODEL_CONSTANT_MEAN: Final[str] = "constant_mean"
MODELS: Final[tuple[str, ...]] = (MODEL_MARKET, MODEL_CONSTANT_MEAN)
SIGN_EXPANSION: Final[str] = "expansion"
SIGN_COLLAPSE: Final[str] = "collapse"
SIGNS: Final[tuple[str, ...]] = (SIGN_EXPANSION, SIGN_COLLAPSE)
GROUP_EARNERS: Final[str] = "margin_earners"    # gas + coal + renewable links

SUMMARY_PATH: Final[Path] = DATA_DIR / "fundamental" / "css_summary.json"
REPORT_PATH: Final[Path] = PROJECT_ROOT / "docs" / "CLEAN_SPARK_SPREAD_RESULTS.md"


class CssStudyDataError(ValueError):
    """Inputs violate the causal timing or the data contract of the margin study."""


@dataclass(frozen=True, slots=True)
class CssStudySpec:
    """Pre-registered specification (frozen 2026-09-27 before the first run on real equity returns).

    Attributes mirror ``power_lead_lag_analysis.LeadLagSpec`` where the concept is shared (event windows, market
    model, declustering, HAC lags, BH level, calendar) so that both studies are comparable.
    """

    version: str = "css-v1-2026-09-27"
    margin_level: str = "base"
    ma_window: int = 20
    sd_floor_eur_mwh: float = 0.5
    lags: tuple[int, ...] = (-1, 0, 1, 2, 3)
    hypothesis_lags: tuple[int, ...] = (1, 2, 3)
    event_upper_q: float = 0.80
    event_lower_q: float = 0.20
    percentile_window: int = 250
    percentile_min_obs: int = 120
    sensitivity_quantiles: tuple[tuple[float, float], ...] = ((0.90, 0.10), (0.95, 0.05))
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
        ("2017-2019", "2017-01-01", "2019-12-31"), ("2020-2026", "2020-01-01", "2026-12-31"))
    margin_params: MarginParams = field(default_factory=lambda: DEFAULT_PARAMS)

    def __post_init__(self) -> None:
        lo, hi = self.event_window
        if not lo <= 0 <= hi:
            raise ValueError("event_window muss Tag 0 enthalten.")
        for label, a, b in self.car_windows:
            if not lo <= a <= b <= hi:
                raise ValueError(f"CAR-Fenster {label} liegt nicht in {self.event_window}.")
        if not self.estimation_window[0] < self.estimation_window[1] < lo:
            raise ValueError("Schätzfenster muss vor dem Ereignisfenster liegen.")
        if self.decluster_gap < hi - lo + 1:
            raise ValueError("decluster_gap < Fensterlänge.")
        if not set(self.hypothesis_lags) <= set(self.lags) or min(self.hypothesis_lags) < 1:
            raise ValueError("Hypothesen-Lags müssen ≥ 1 und in lags enthalten sein.")
        for up, low in ((self.event_upper_q, self.event_lower_q), *self.sensitivity_quantiles):
            if not 0.5 < up < 1.0 or not 0.0 < low < 0.5:
                raise ValueError("Perzentilschwellen ungültig.")
        if self.percentile_min_obs > self.percentile_window:
            raise ValueError("percentile_min_obs > percentile_window.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification (printed in every report)."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


SPEC: Final[CssStudySpec] = CssStudySpec()


# ---------------------------------------------------------------------------------------------------------------------
# Links
# ---------------------------------------------------------------------------------------------------------------------
def study_table() -> pd.DataFrame:
    """One row per link, indexed by ticker (duplicates allowed: RWE has CSS and CDS).

    Columns follow ``power_lead_lag_analysis.event_abnormal_returns``: ``zone`` = margin series key (the event key),
    ``firm_type`` = role, ``exposure`` = margin; plus ``power_zone``, ``region``, ``link`` (ticker|margin).
    """
    links = link_table()
    table = pd.DataFrame({
        "ticker": links["ticker"], "zone": links["series"], "firm_type": links["role"], "exposure": links["margin"],
        "power_zone": links["zone"], "region": [REGION_OF_ZONE[z] for z in links["zone"]],
        "link": links["ticker"] + "|" + links["margin"],
    }).set_index("ticker")
    return table


def role_groups(table: pd.DataFrame) -> dict[str, list[str]]:
    """Link ids per role, the margin earners (all non-control roles) and ``all``."""
    groups = {role: table.loc[table["firm_type"] == role, "link"].tolist() for role in ROLES}
    groups[GROUP_EARNERS] = table.loc[table["firm_type"] != ROLE_CONTROL, "link"].tolist()
    return groups


# ---------------------------------------------------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------------------------------------------------
def build_margin_signal(daily: pd.DataFrame, series: str, grid: pd.DatetimeIndex,
                        spec: CssStudySpec = SPEC) -> pd.DataFrame:
    """Signal days T of one margin series with ``z20``, ``dod``, ``dev``, strictly causal.

    Args:
        daily: Daily margin frame of the series' zone (``clean_spark_spread.daily_margins``).
        series: ``css:<zone>`` or ``cds:<zone>``.
        grid: Trading-day grid (naive dates).

    Raises:
        CssStudyDataError: on any violation of the causal ordering (:func:`validate_signal_timing`).
    """
    grid = pd.DatetimeIndex(grid).as_unit("ns").normalize()
    frame = daily.copy()
    frame.index = pd.DatetimeIndex(frame.index).as_unit("ns").normalize()
    m = margin_series({series.split(":", 1)[1]: frame}, series, spec.margin_level).reindex(grid)
    pub = pd.to_datetime(frame["published_by_utc"], utc=True).reindex(grid)
    fuel_last = frame[["ttf_date", "eua_date", "coal_date"]].max(axis=1).reindex(grid) if series.startswith("cds") \
        else frame[["ttf_date", "eua_date"]].max(axis=1).reindex(grid)
    pub_s = (pub - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    prior = m.shift(1)
    ma = prior.rolling(spec.ma_window, min_periods=spec.ma_window).mean()
    sd = prior.rolling(spec.ma_window, min_periods=spec.ma_window).std(ddof=1)
    ma_pub = pub_s.shift(1).rolling(spec.ma_window, min_periods=spec.ma_window).max()

    g = pd.Series(grid, index=grid)
    nxt, prv = g.shift(-1), g.shift(1)
    is_signal = ((nxt - g) == pd.Timedelta(days=1)) & prv.notna()
    days = pd.DatetimeIndex(grid[is_signal.to_numpy()])
    target = pd.DatetimeIndex(nxt[is_signal])
    out = pd.DataFrame(index=days)
    out.index.name = "signal_day"
    out["series"] = series
    out["target_day"] = target
    out["margin_target"] = m.reindex(target).to_numpy()
    out["margin_prev"] = m.reindex(days).to_numpy()
    out["ma"] = ma.reindex(target).to_numpy()
    out["sd"] = sd.reindex(target).to_numpy()
    out["published_by_utc"] = pd.to_datetime(pub.reindex(target).to_numpy(), utc=True)
    out["ma_inputs_published_max_utc"] = pd.to_datetime(ma_pub.reindex(target).to_numpy(), unit="s", utc=True)
    out["fuel_last_date"] = pd.DatetimeIndex(fuel_last.reindex(target).to_numpy())
    out["close_utc"] = close_utc(days, spec.close_time_local)
    out["prev_close_utc"] = close_utc(pd.DatetimeIndex(prv[is_signal]), spec.close_time_local)
    out["dev"] = out["margin_target"] - out["ma"]
    out[SIGNAL_Z] = np.where(out["sd"] >= spec.sd_floor_eur_mwh, out["dev"] / out["sd"], np.nan)
    out[SIGNAL_DOD] = out["margin_target"] - out["margin_prev"]
    validate_signal_timing(out)
    return out


def validate_signal_timing(signal: pd.DataFrame) -> None:
    """Row-wise causal checks of every signal row that carries a value.

    * T⁺ is the calendar day after T; M(T⁺) published before close(T) and after close(T−1) (placebo lag −1).
    * Every MA/SD input was published before M(T⁺).
    * The fuel/CO₂ settlements inside M(T⁺) stem from a trading day **before** T (the auction day) - task rule
      "Auktion T 13:00 → höchstens Schlusskurs T−1".

    Raises:
        CssStudyDataError: on the first violated condition.
    """
    if not ((pd.DatetimeIndex(signal["target_day"]) - pd.DatetimeIndex(signal.index)) == pd.Timedelta(days=1)).all():
        raise CssStudyDataError("Signaltag ohne unmittelbar folgenden Kalendertag als Handelstag.")
    rows = signal[signal[SIGNAL_Z].notna() | signal[SIGNAL_DOD].notna()]
    if rows.empty:
        return
    if rows["published_by_utc"].isna().any():
        raise CssStudyDataError("Signalwert ohne Veröffentlichungszeit.")
    if not (rows["published_by_utc"] < rows["close_utc"]).all():
        raise CssStudyDataError("Look-Ahead: Marge erst nach Börsenschluss T bekannt.")
    if not (rows["published_by_utc"] > rows["prev_close_utc"]).all():
        raise CssStudyDataError("Marge vor dem Vortagesschluss bekannt - Lag −1 wäre kein Placebo.")
    fuel = pd.DatetimeIndex(rows["fuel_last_date"])
    if pd.isna(fuel).any() or not (fuel < pd.DatetimeIndex(rows.index)).all():
        raise CssStudyDataError("Look-Ahead: Brennstoff-/CO₂-Kurs vom Auktionstag T oder später.")
    with_ma = rows[rows[SIGNAL_Z].notna()]
    if not (with_ma["ma_inputs_published_max_utc"] < with_ma["published_by_utc"]).all():
        raise CssStudyDataError("MA-Eingang nach dem Zielwert veröffentlicht.")


def detect_margin_events(signal: pd.DataFrame, grid: pd.DatetimeIndex, upper_q: float = SPEC.event_upper_q,
                         lower_q: float = SPEC.event_lower_q, spec: CssStudySpec = SPEC) -> pd.DataFrame:
    """Declustered expansion/collapse events of one series from causal rolling percentiles of ``dev``.

    Thresholds of day T use only the ``dev`` values of earlier signal days (window ``percentile_window``, at least
    ``percentile_min_obs``). ``attrs`` carry the raw counts before declustering.
    """
    grid = pd.DatetimeIndex(grid).as_unit("ns").normalize()
    dev = signal["dev"].astype(float)
    hist = dev.shift(1).rolling(spec.percentile_window, min_periods=spec.percentile_min_obs)
    upper, lower = hist.quantile(upper_q), hist.quantile(lower_q)
    is_up = (dev > upper) & dev.notna() & upper.notna()
    is_down = (dev < lower) & dev.notna() & lower.notna()
    hits = signal.index[(is_up | is_down).to_numpy()]
    positions = grid.get_indexer(hits)
    if (positions < 0).any():
        raise CssStudyDataError("Ereignis außerhalb des Handelsrasters.")
    kept: list[dict[str, Any]] = []
    last: int | None = None
    for day, pos in zip(hits, positions):
        if last is None or pos - last >= spec.decluster_gap:
            kept.append({"day0": day, "pos": int(pos), "deviation": float(dev.loc[day]),
                         "sign": SIGN_EXPANSION if bool(is_up.loc[day]) else SIGN_COLLAPSE,
                         "margin_target": float(signal.loc[day, "margin_target"]), "ma": float(signal.loc[day, "ma"]),
                         "threshold": float(upper.loc[day] if is_up.loc[day] else lower.loc[day])})
            last = int(pos)
    events = pd.DataFrame(kept, columns=["day0", "pos", "deviation", "sign", "margin_target", "ma", "threshold"])
    events.attrs.update(n_raw_expansion=int(is_up.sum()), n_raw_collapse=int(is_down.sum()),
                        n_eligible=int((upper.notna() & dev.notna()).sum()))
    return events


# ---------------------------------------------------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------------------------------------------------
def _period_mask(days: pd.DatetimeIndex, period: tuple[str, str, str] | None) -> np.ndarray:
    if period is None:
        return np.ones(len(days), dtype=bool)
    return np.asarray((days >= pd.Timestamp(period[1])) & (days <= pd.Timestamp(period[2])))


def link_correlations(signals: Mapping[str, pd.DataFrame], returns: Mapping[str, pd.DataFrame],
                      table: pd.DataFrame, grid: pd.DatetimeIndex, spec: CssStudySpec = SPEC) -> pd.DataFrame:
    """Per link × signal × return type × lag statistics; BH per (signal, return type) over the hypothesis lags
    (``family = "hypothesis"``) and separately over lags −1/0 (``family = "diagnostic"``)."""
    grid = pd.DatetimeIndex(grid)
    rows: list[dict[str, Any]] = []
    for ticker, meta in table.iterrows():
        signal = signals[meta["zone"]]
        positions = grid.get_indexer(signal.index)
        if (positions < 0).any():
            raise CssStudyDataError(f"{meta['zone']}: Signaltage außerhalb des Rasters.")
        for signal_name in SIGNALS:
            x = signal[signal_name].to_numpy(dtype=float)
            for rtype, frame in returns.items():
                y_all = frame[ticker].to_numpy(dtype=float)
                for lag in spec.lags:
                    stat = correlation_stats(x, lagged_values(y_all, positions, lag), spec.hac_lags)
                    rows.append({"link": meta["link"], "ticker": ticker, "series": meta["zone"],
                                 "role": meta["firm_type"], "margin": meta["exposure"], "signal": signal_name,
                                 "return_type": rtype, "lag": lag,
                                 "family": "hypothesis" if lag in spec.hypothesis_lags else "diagnostic", **stat})
    frame = pd.DataFrame(rows)
    frame["hac_p_bh"] = np.nan
    frame["bh_reject"] = False
    for _, fam in frame.groupby(["signal", "return_type", "family"]):
        valid = fam["hac_p"].notna()
        if valid.any():
            reject, p_adj, _, _ = multipletests(fam.loc[valid, "hac_p"], alpha=spec.fdr_q, method="fdr_bh")
            frame.loc[fam.index[valid], "hac_p_bh"] = p_adj
            frame.loc[fam.index[valid], "bh_reject"] = reject
    return frame


def _z(a: np.ndarray) -> np.ndarray:
    sd = a.std(ddof=1)
    return (a - a.mean()) / sd if sd > 0 else np.full_like(a, np.nan)


def pooled_link_correlations(signals: Mapping[str, pd.DataFrame], returns: Mapping[str, pd.DataFrame],
                             table: pd.DataFrame, grid: pd.DatetimeIndex, spec: CssStudySpec = SPEC, *,
                             period: tuple[str, str, str] | None = None) -> pd.DataFrame:
    """Pooled slope of within-link standardised returns on the standardised signal per role (Driscoll-Kraay t)."""
    grid = pd.DatetimeIndex(grid)
    by_link = table.reset_index().set_index("link")
    rows: list[dict[str, Any]] = []
    for group, links in role_groups(table).items():
        for signal_name in SIGNALS:
            for rtype, frame in returns.items():
                for lag in spec.lags:
                    xs, ys, ts, used = [], [], [], 0
                    for link in links:
                        meta = by_link.loc[link]
                        signal = signals[meta["zone"]]
                        positions = grid.get_indexer(signal.index)
                        x = signal[signal_name].to_numpy(dtype=float)
                        y = lagged_values(frame[meta["ticker"]].to_numpy(dtype=float), positions, lag)
                        ok = np.isfinite(x) & np.isfinite(y) & _period_mask(pd.DatetimeIndex(signal.index), period)
                        if ok.sum() < MIN_CORRELATION_OBS:
                            continue
                        xz, yz = _z(x[ok]), _z(y[ok])
                        if not (np.isfinite(xz).all() and np.isfinite(yz).all()):
                            continue
                        xs.append(xz)
                        ys.append(yz)
                        ts.append(positions[ok])
                        used += 1
                    row: dict[str, Any] = {"group": group, "signal": signal_name, "return_type": rtype, "lag": lag,
                                           "period": period[0] if period else "all", "n_links": used, "n_obs": 0,
                                           "n_days": 0, "slope": np.nan, "t_dk": np.nan, "p_dk": np.nan}
                    if used:
                        xa, ya, ta = np.concatenate(xs), np.concatenate(ys), np.concatenate(ts)
                        order = np.argsort(ta, kind="stable")
                        _, codes = np.unique(ta[order], return_inverse=True)
                        fit = sm.OLS(ya[order], sm.add_constant(xa[order])).fit(
                            cov_type="hac-groupsum", cov_kwds={"time": codes, "maxlags": spec.hac_lags})
                        row.update(n_obs=len(ya), n_days=int(codes.max()) + 1, slope=float(fit.params[1]),
                                   t_dk=float(fit.tvalues[1]), p_dk=float(fit.pvalues[1]))
                    rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Event study
# ---------------------------------------------------------------------------------------------------------------------
def link_cars(events: Mapping[str, pd.DataFrame], returns_raw: pd.DataFrame, benchmark: pd.DataFrame,
              table: pd.DataFrame, grid: pd.DatetimeIndex, spec: CssStudySpec = SPEC) -> pd.DataFrame:
    """Ticker-event abnormal returns for both models (via ``power_lead_lag_analysis.event_abnormal_returns``)."""
    frames = []
    for model in MODELS:
        cars = event_abnormal_returns(events, returns_raw, benchmark, table, pd.DatetimeIndex(grid), spec, model)  # type: ignore[arg-type]
        if not cars.empty:
            cars = cars.rename(columns={"zone": "series", "firm_type": "role", "exposure": "margin"})
            cars["link"] = cars["ticker"] + "|" + cars["margin"]
            frames.append(cars)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def role_car_table(cars: pd.DataFrame, table: pd.DataFrame, spec: CssStudySpec = SPEC,
                   windows: Sequence[str] | None = None, extra_by: Sequence[str] = ()) -> pd.DataFrame:
    """Date-clustered CAAR per model × sign × (extra) × role group × window."""
    if cars.empty:
        return pd.DataFrame()
    labels = list(windows) if windows is not None else [label for label, _, _ in spec.car_windows]
    rows: list[dict[str, Any]] = []
    for group, links in role_groups(table).items():
        subset = cars[cars["link"].isin(links)]
        if subset.empty:
            continue
        for keys, data in subset.groupby(["model", "sign", *extra_by], sort=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            for label in labels:
                rows.append({**dict(zip(["model", "sign", *extra_by], keys)), "group": group, "window": label,
                             **summarize_car(data, f"car_{label}")})
    return pd.DataFrame(rows)


def per_link_cars(cars: pd.DataFrame, windows: Sequence[str] = ("[-1,+5]", "[0,0]", "[+1,+5]")) -> pd.DataFrame:
    """Date-clustered CAAR per link (market model) - one test per link × sign × window."""
    rows: list[dict[str, Any]] = []
    if cars.empty:
        return pd.DataFrame(rows)
    primary = cars[cars["model"] == MODEL_MARKET]
    for (link, series, role, sign), data in primary.groupby(["link", "series", "role", "sign"], sort=True):
        for label in windows:
            rows.append({"link": link, "series": series, "role": role, "sign": sign, "window": label,
                         **summarize_car(data, f"car_{label}")})
    return pd.DataFrame(rows)


def earners_vs_control(cars: pd.DataFrame, spec: CssStudySpec = SPEC) -> pd.DataFrame:
    """Within-series contrast per event: mean CAR of margin earners − mean CAR of control grids (same zone)."""
    rows: list[dict[str, Any]] = []
    if cars.empty:
        return pd.DataFrame(rows)
    data = cars.assign(side=np.where(cars["role"] == ROLE_CONTROL, "control", "earner"))
    for (model, sign), part in data.groupby(["model", "sign"]):
        for label, _, _ in spec.car_windows:
            means = part.groupby(["series", "day0", "side"])[f"car_{label}"].mean().unstack("side")
            if "control" not in means or "earner" not in means:
                continue
            diff = (means["earner"] - means["control"]).dropna().rename("diff").reset_index()
            rows.append({"model": model, "sign": sign, "window": label,
                         "series": ",".join(sorted(diff["series"].unique())), **summarize_car(diff, "diff")})
    return pd.DataFrame(rows)


def _bh(frame: pd.DataFrame, column: str = "p", q: float = SPEC.fdr_q) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index)
    valid = frame[column].notna()
    if valid.any():
        out[valid] = multipletests(frame.loc[valid, column], alpha=q, method="fdr_bh")[1]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class StudyInputs:
    """Adjusted closes + live mask (EUR sleeve) and daily margins per zone."""

    close: pd.DataFrame
    live: pd.DataFrame
    daily: Mapping[str, pd.DataFrame]
    meta: Mapping[str, Any] = field(default_factory=dict)


def load_study_inputs(snapshot_dir: Path | None = None, power_dir: Path = POWER_PRICE_DIR,
                      commodity_dir: Path = COMMODITY_DIR, spec: CssStudySpec = SPEC) -> StudyInputs:
    """Verified equity snapshot + power prices (``power_lead_lag_analysis.load_inputs``) + commodities → margins."""
    base = load_inputs(snapshot_dir, power_dir)
    zones = sorted({link.zone for link in MARGIN_LINKS})
    daily = zone_daily_margins(zones, commodity_dir=commodity_dir, params=spec.margin_params, power=base.power)
    manifest = read_commodity_manifest(commodity_dir)
    meta = dict(base.meta)
    meta["commodities"] = {k: {"file": v["file"], "sha256": v["sha256"], "provider": v["provider"],
                               "symbol": v["symbol"], "native_currency": v["native_currency"], "unit": v["unit"],
                               "first_valid": v["quality"]["first_valid"], "last_valid": v["quality"]["last_valid"]}
                           for k, v in manifest["series"].items()}
    meta["eua_crosscheck"] = manifest["fetch_report"]["sources"]["eua"]["crosscheck_icap"]
    return StudyInputs(close=base.close, live=base.live, daily=daily, meta=meta)


def _signal_summary(series: str, signal: pd.DataFrame, events: pd.DataFrame) -> dict[str, Any]:
    z = signal[SIGNAL_Z].dropna()
    m = signal["margin_target"].dropna()
    return {"series": series, "signal_days": int(len(signal)), "with_z": int(len(z)),
            "first": z.index.min() if len(z) else None, "last": z.index.max() if len(z) else None,
            "margin_mean": float(m.mean()) if len(m) else np.nan, "margin_sd": float(m.std()) if len(m) > 1 else np.nan,
            "dev_sd": float(signal["dev"].std()) if signal["dev"].notna().sum() > 1 else np.nan,
            "z_abs_gt2_share": float((z.abs() > 2).mean()) if len(z) else np.nan,
            "eligible_days": events.attrs.get("n_eligible", 0),
            "raw_expansion_days": events.attrs.get("n_raw_expansion", 0),
            "raw_collapse_days": events.attrs.get("n_raw_collapse", 0),
            "events_expansion": int((events["sign"] == SIGN_EXPANSION).sum()),
            "events_collapse": int((events["sign"] == SIGN_COLLAPSE).sum())}


def run_study(inputs: StudyInputs, spec: CssStudySpec = SPEC) -> dict[str, Any]:
    """Full pipeline → nested result dict (frames stay frames; see :func:`summary_to_json`)."""
    sleeve = [member.ticker for member in EU_UTILITY_UNIVERSE]
    region = {t: REGION_OF_ZONE[assignment_for(t).zone] for t in sleeve}
    grid = trading_grid(inputs.live[sleeve], spec.calendar_quorum)
    returns_raw = grid_returns(inputs.close[sleeve], inputs.live[sleeve], grid, spec.max_return_gap)
    benchmark = leave_region_out_benchmark(returns_raw, region)
    returns = {RETURN_RAW: returns_raw, RETURN_RELATIVE: returns_raw - benchmark}
    table = study_table()

    signals = {s: build_margin_signal(inputs.daily[s.split(":", 1)[1]], s, grid, spec) for s in required_series()}
    events = {s: detect_margin_events(sig, grid, spec.event_upper_q, spec.event_lower_q, spec)
              for s, sig in signals.items()}
    signal_summary = pd.DataFrame([_signal_summary(s, signals[s], events[s]) for s in signals])

    xcorr = link_correlations(signals, returns, table, grid, spec)
    pooled = pd.concat([pooled_link_correlations(signals, returns, table, grid, spec)]
                       + [pooled_link_correlations(signals, returns, table, grid, spec, period=p)
                          for p in spec.subperiods], ignore_index=True)

    cars = link_cars(events, returns_raw, benchmark, table, grid, spec)
    car_groups = role_car_table(cars, table, spec)
    if not car_groups.empty:
        car_groups["p_bh"] = np.nan
        for _, fam in car_groups.groupby("model"):
            car_groups.loc[fam.index, "p_bh"] = _bh(fam, q=spec.fdr_q)
    car_links = per_link_cars(cars)
    if not car_links.empty:
        car_links["p_bh"] = _bh(car_links, q=spec.fdr_q)
    contrast = earners_vs_control(cars, spec)
    primary = cars[cars["model"] == MODEL_MARKET] if not cars.empty else cars
    periods = []
    for label, first, last in spec.subperiods:
        part = primary[(primary["day0"] >= pd.Timestamp(first)) & (primary["day0"] <= pd.Timestamp(last))]
        if not part.empty:
            periods.append(role_car_table(part.assign(period=label), table, spec, ["[-1,+5]", "[0,0]", "[+1,+5]"],
                                          extra_by=["period"]))
    car_periods = pd.concat(periods, ignore_index=True) if periods else pd.DataFrame()
    sensitivity = []
    for up, low in spec.sensitivity_quantiles:
        alt_events = {s: detect_margin_events(sig, grid, up, low, spec) for s, sig in signals.items()}
        alt = link_cars(alt_events, returns_raw, benchmark, table, grid, spec)
        alt = alt[alt["model"] == MODEL_MARKET] if not alt.empty else alt
        tab = role_car_table(alt, table, spec, ["[-1,+5]", "[0,0]", "[+1,+5]"])
        if not tab.empty:
            sensitivity.append(tab.assign(quantiles=f"{up:.2f}/{low:.2f}"))
    car_sensitivity = pd.concat(sensitivity, ignore_index=True) if sensitivity else pd.DataFrame()

    event_list = pd.concat([ev.assign(series=s) for s, ev in events.items() if not ev.empty], ignore_index=True) \
        if any(not ev.empty for ev in events.values()) else pd.DataFrame()
    margins_annual = annual_summary({z: d[d.index.isin(grid)] for z, d in inputs.daily.items()})
    n_tests = {
        "cross_correlation_hypothesis_lags": int(xcorr.loc[xcorr["family"] == "hypothesis", "hac_p"].notna().sum()),
        "cross_correlation_diagnostic_lags": int(xcorr.loc[xcorr["family"] == "diagnostic", "hac_p"].notna().sum()),
        "pooled_correlation": int(pooled["p_dk"].notna().sum()),
        "event_study_groups": int(car_groups["p"].notna().sum()) if not car_groups.empty else 0,
        "event_study_links": int(car_links["p"].notna().sum()) if not car_links.empty else 0,
        "event_study_contrast_subperiod_sensitivity": int(sum(
            t["p"].notna().sum() for t in (contrast, car_periods, car_sensitivity) if not t.empty)),
    }
    return {"spec": spec, "table": table, "grid": grid, "signals": signals, "events": event_list,
            "signal_summary": signal_summary, "xcorr": xcorr, "pooled": pooled, "cars": cars,
            "car_groups": car_groups, "car_links": car_links, "contrast": contrast, "car_periods": car_periods,
            "car_sensitivity": car_sensitivity, "margins_annual": margins_annual, "n_tests": n_tests,
            "meta": dict(inputs.meta)}


# ---------------------------------------------------------------------------------------------------------------------
# Serialisation and report
# ---------------------------------------------------------------------------------------------------------------------
def headline(result: Mapping[str, Any]) -> dict[str, Any]:
    """Key numbers: pooled z20 correlations at T+1…T+3 and group CAR [−1,+5] (market model)."""
    pooled = result["pooled"]
    view = pooled[(pooled["signal"] == SIGNAL_Z) & (pooled["period"] == "all")]
    out: dict[str, Any] = {"pooled_z20": {}, "car_market_model": {}, "bh_significant": {}}
    for (group, rtype), data in view.groupby(["group", "return_type"]):
        out["pooled_z20"].setdefault(group, {})[rtype] = {
            f"lag{int(r.lag):+d}": {"r": r.slope, "t_dk": r.t_dk, "p_dk": r.p_dk} for r in data.itertuples()}
    cars = result["car_groups"]
    if not cars.empty:
        for r in cars[(cars["model"] == MODEL_MARKET)].itertuples():
            out["car_market_model"].setdefault(r.sign, {}).setdefault(r.group, {})[r.window] = {
                "caar": r.caar, "t": r.t, "p": r.p, "p_bh": r.p_bh, "n_dates": r.n_dates}
    x = result["xcorr"]
    out["bh_significant"] = {
        "cross_correlation_hypothesis": int(x.loc[x["family"] == "hypothesis", "bh_reject"].sum()),
        "cross_correlation_diagnostic": int(x.loc[x["family"] == "diagnostic", "bh_reject"].sum()),
        "event_groups_market_model": int((cars.loc[cars["model"] == MODEL_MARKET, "p_bh"] < SPEC.fdr_q).sum())
        if not cars.empty else 0,
        "event_links": int((result["car_links"]["p_bh"] < SPEC.fdr_q).sum()) if not result["car_links"].empty else 0}
    return out


def summary_to_json(result: Mapping[str, Any], *, generated_at: datetime | None = None,
                    commit: str | None = None) -> dict[str, Any]:
    """JSON-ready summary (aggregates, per-link statistics, event list; no per-ticker-event rows)."""
    spec: CssStudySpec = result["spec"]
    grid: pd.DatetimeIndex = result["grid"]
    events = result["events"]
    return _jsonable({
        "title": "Clean Spark / Dark Spread lead-lag & event study vs. EUR utility returns",
        "status": "exploratory measurement - no strategy, no DSR trial; data/dsr_trial_log.json untouched",
        "generated_at_utc": (generated_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "code_commit": commit, "spec": asdict(spec), "spec_sha256": spec.sha256(),
        "margin_params": params_dict(spec.margin_params), "inputs": result["meta"],
        "grid": {"n_days": len(grid), "first": grid.min(), "last": grid.max()},
        "links": result["table"].reset_index(),
        "headline": headline(result),
        "margins_annual": result["margins_annual"],
        "signal_summary": result["signal_summary"],
        "events": events[["series", "day0", "sign", "deviation", "margin_target", "ma", "threshold"]]
        if not events.empty else [],
        "cross_correlation": result["xcorr"],
        "pooled_correlation": result["pooled"],
        "event_study": {"n_ticker_events": {m: int((result["cars"]["model"] == m).sum()) for m in MODELS}
                        if not result["cars"].empty else {},
                        "groups": result["car_groups"], "links": result["car_links"],
                        "contrast_earners_minus_control": result["contrast"], "subperiods": result["car_periods"],
                        "sensitivity": result["car_sensitivity"]},
        "n_tests": {**result["n_tests"], "total": int(sum(result["n_tests"].values()))},
    })


def _manual_block(existing: str | None) -> str:
    if existing and MANUAL_BEGIN in existing and MANUAL_END in existing:
        return existing[existing.index(MANUAL_BEGIN):existing.index(MANUAL_END) + len(MANUAL_END)]
    return (f"{MANUAL_BEGIN}\n## 0. Befund\n\n_Noch nicht kommentiert - wird nach Sichtung der Tabellen von Hand "
            f"ergänzt; dieser Block bleibt bei jeder Neuerzeugung erhalten._\n{MANUAL_END}")


def _cell(r: Any) -> str:
    return f"{_pct(r.caar)} (t {_num(r.t, 2)}{_stars(r.p)}, {int(r.n_dates)})"


def render_markdown(result: Mapping[str, Any], summary: Mapping[str, Any], existing: str | None = None) -> str:
    """Report ``docs/CLEAN_SPARK_SPREAD_RESULTS.md``; the manual block of ``existing`` is kept verbatim."""
    spec: CssStudySpec = result["spec"]
    mp = spec.margin_params
    group_order = [*ROLES, GROUP_EARNERS]
    parts: list[str] = []
    snap = summary["inputs"].get("snapshot", {})
    parts.append(
        "# Clean Spark Spread (CSS) & Margen-Lead-Lag: Gas-/Kohlemarge → EUR-Versorger\n\n"
        f"Erzeugt {summary['generated_at_utc']} von `src/analysis/css_lead_lag_analysis.py` · Code-Commit "
        f"`{(summary['code_commit'] or 'unbekannt')[:10]}` · Spezifikation `{spec.version}` (SHA-256 "
        f"`{summary['spec_sha256'][:16]}`) · Aktien-Snapshot `{snap.get('dir')}` · Rohstoffe und Strompreise mit "
        "SHA-256 je Datei in `data/fundamental/css_summary.json`.\n\n"
        "**Explorative Messung, kein DSR-Trial:** keine Handelsregel, kein Sharpe, keine Parametersuche; die "
        "Spezifikation wurde vor dem ersten Lauf auf echten Aktienrenditen committet (blind). "
        "`data/dsr_trial_log.json` unverändert. Tabellen sind generiert; nur Abschnitt 0 ist von Hand geschrieben.")
    parts.append(_manual_block(existing))

    commodities = summary["inputs"].get("commodities", {})
    cross = summary["inputs"].get("eua_crosscheck", {})
    parts.append(
        "## 1. Daten und Formeln\n\n"
        f"CSS = P_Strom − P_Gas/{mp.eta_gas:g} − {mp.e_gas:g}·P_CO₂ · CDS = P_Strom − (P_Kohle/{mp.coal_mwh_th_per_tonne:.4f})"
        f"/{mp.eta_coal:g} − {mp.e_coal:g}·P_CO₂ (Kohle EUR/t → EUR/MWh_th über API2 6 000 kcal/kg). Alle Reihen in EUR; "
        "Brennstoff/CO₂ = Settlement des letzten Handelstags **vor** dem Auktionstag (bekannt ab 18:00, strikt vor Gate "
        "Closure 12:00).\n\n" + _md_table(
            ["Reihe", "Quelle", "Symbol", "Quellwährung", "Einheit", "gültig ab", "bis"],
            [(k, v["provider"], f"`{v['symbol']}`", v["native_currency"], v["unit"], v["first_valid"], v["last_valid"])
             for k, v in sorted(commodities.items())])
        + (f"\n\nEUA-Abgleich SendeCO2 ↔ ICAP (unabhängige EUR-Quelle): {cross.get('overlap_days')} Tage, Median |Δ| "
           f"{100 * cross.get('median_abs_rel', float('nan')):.2f} %, P95 {100 * cross.get('p95_abs_rel', float('nan')):.2f} %,"
           f" verworfen (> 5 %): {', '.join(cross.get('rejected', {})) or '–'}." if cross else ""))

    annual = result["margins_annual"]
    if not annual.empty:
        rows = []
        for zone, part in annual.groupby("zone"):
            for r in part.itertuples():
                if r.css_days or r.cds_days:
                    rows.append((zone, r.year, _num(r.power_base, 1), _num(r.css_base, 1), _num(r.cds_base, 1),
                                 r.css_days, r.cds_days, _num(r.css_positive_share, 2)))
        parts.append("## 2. Margen je Zone und Jahr (Baseload, Handelstage, EUR/MWh)\n\n" + _md_table(
            ["Zone", "Jahr", "Strom", "CSS", "CDS", "CSS-Tage", "CDS-Tage", "Anteil CSS > 0"], rows))

    ss = result["signal_summary"]
    parts.append("## 3. Signal je Margenreihe\n\n" + _md_table(
        ["Reihe", "Signaltage", "mit z20", "ab", "bis", "Ø Marge", "SD dev", "|z| > 2", "Expansion-Tage (roh)",
         "Kollaps-Tage (roh)", "Events Exp.", "Events Koll."],
        [(r.series, r.signal_days, r.with_z, str(r.first.date()) if pd.notna(r.first) else "–",
          str(r.last.date()) if pd.notna(r.last) else "–", _num(r.margin_mean, 1), _num(r.dev_sd, 1),
          _pct(r.z_abs_gt2_share, 1), r.raw_expansion_days, r.raw_collapse_days, r.events_expansion,
          r.events_collapse) for r in ss.itertuples()]))

    pooled = result["pooled"]
    lags = list(spec.lags)
    for signal_name, title in ((SIGNAL_Z, "z20"), (SIGNAL_DOD, "ΔM (dod)")):
        for period in ["all", *[p[0] for p in spec.subperiods]]:
            view = pooled[(pooled["signal"] == signal_name) & (pooled["period"] == period)]
            if view.empty:
                continue
            rows = []
            for rtype in (RETURN_RAW, RETURN_RELATIVE):
                for group in group_order:
                    d = view[(view["return_type"] == rtype) & (view["group"] == group)].set_index("lag")
                    if d.empty:
                        continue
                    rows.append((rtype, group, int(d["n_links"].max()), int(d["n_obs"].max()),
                                 *[f"{_num(d.loc[k, 'slope'])} ({_num(d.loc[k, 't_dk'], 2)}{_stars(d.loc[k, 'p_dk'])})"
                                   if k in d.index else "–" for k in lags]))
            parts.append(f"## 4. Gepoolte Korrelation - Signal {title}, Periode {period}\n\n"
                         "Zelle: gepoolte Korrelation (Driscoll-Kraay-t). Lag +1…+3 = Hypothese (T+1…T+3); "
                         "Lag −1 = Placebo, Lag 0 enthält die Auktion 13:00.\n\n" + _md_table(
                             ["Rendite", "Gruppe", "Links", "Beob.", *[f"Lag {k:+d}" for k in lags]], rows))

    x = result["xcorr"]
    view = x[(x["signal"] == SIGNAL_Z) & (x["return_type"] == RETURN_RAW)]
    rows = []
    for link, d in view.groupby("link", sort=False):
        d = d.set_index("lag")
        cells = []
        for k in lags:
            r = d.loc[k]
            cells.append(f"{_num(r['pearson_r'])}{_stars(r['hac_p'])}{'†' if r['bh_reject'] else ''}")
        rows.append((link, d["series"].iloc[0], d["role"].iloc[0], int(d["n"].max()), *cells))
    parts.append("## 5. Je Link - Pearson r, z20, Rohrenditen\n\n* HAC-p < 0.05 (** < 0.01, *** < 0.001); † = hält "
                 "Benjamini-Hochberg (q = 5 %) in seiner Familie (Lags 1-3 bzw. −1/0).\n\n" + _md_table(
                     ["Link", "Reihe", "Rolle", "n", *[f"Lag {k:+d}" for k in lags]], rows))
    fam = x.groupby(["signal", "return_type", "family"]).agg(
        tests=("hac_p", lambda s: int(s.notna().sum())), nominal=("hac_p", lambda s: int((s < 0.05).sum())),
        bh=("bh_reject", "sum"), min_p_bh=("hac_p_bh", "min")).reset_index()
    parts.append("### 5.1 Multiple Testing je Familie\n\n" + _md_table(
        ["Signal", "Rendite", "Familie", "Tests", "nominal p < 0.05", "erwartet unter H0", "BH-signifikant",
         "kleinstes BH-p"],
        [(r.signal, r.return_type, r.family, r.tests, r.nominal, _num(0.05 * r.tests, 1), int(r.bh), _p(r.min_p_bh))
         for r in fam.itertuples()]))

    cg = result["car_groups"]
    windows = [label for label, _, _ in spec.car_windows]
    for model in MODELS:
        part = cg[cg["model"] == model] if not cg.empty else cg
        if part.empty:
            continue
        rows = []
        for sign in SIGNS:
            for group in group_order:
                d = part[(part["sign"] == sign) & (part["group"] == group)].set_index("window")
                if d.empty:
                    continue
                rows.append((sign, group, int(d["n_obs"].max()),
                             *[_cell(d.loc[w].rename(None)) + (" ‡" if d.loc[w, "p_bh"] < spec.fdr_q else "")
                               if w in d.index else "–" for w in windows]))
        parts.append(f"## 6. Event-Study - {model} (Perzentile {spec.event_upper_q:.0%}/{spec.event_lower_q:.0%})\n\n"
                     "Zelle: CAAR (t, Anzahl Ereignisdaten), datum-geclustert; ‡ = BH-signifikant über die Gruppentests "
                     "des Modells.\n\n" + _md_table(["Ereignis", "Gruppe", "Link-Events", *windows], rows))

    cl = result["car_links"]
    if not cl.empty:
        rows = []
        for (link, sign), d in cl.groupby(["link", "sign"], sort=False):
            d = d.set_index("window")
            rows.append((link, d["series"].iloc[0], sign,
                         *[_cell(d.loc[w].rename(None)) + (" ‡" if d.loc[w, "p_bh"] < spec.fdr_q else "")
                           for w in ("[-1,+5]", "[0,0]", "[+1,+5]")]))
        parts.append("### 6.1 Je Link (Marktmodell)\n\n" + _md_table(
            ["Link", "Reihe", "Ereignis", "[-1,+5]", "[0,0]", "[+1,+5]"], rows))
    ct = result["contrast"]
    if not ct.empty:
        parts.append("### 6.2 Kontrast Margenverdiener − regulierte Netze (gleiche Reihe, gleiches Ereignis)\n\n"
                     + _md_table(["Modell", "Ereignis", "Fenster", "Reihen", "Ereignisse", "Differenz", "t", "p"],
                                 [(r.model, r.sign, r.window, r.series, int(r.n_dates), _pct(r.caar), _num(r.t, 2),
                                   _p(r.p)) for r in ct.itertuples()]))
    for key, title, col in (("car_periods", "6.3 Teilperioden (Marktmodell)", "period"),
                            ("car_sensitivity", "6.4 Sensitivität der Perzentile (Marktmodell)", "quantiles")):
        t = result[key]
        if t.empty:
            continue
        rows = []
        for (label, sign, group), d in t.groupby([col, "sign", "group"], sort=True):
            d = d.set_index("window")
            rows.append((label, sign, group, *[_cell(d.loc[w].rename(None)) if w in d.index else "–"
                                               for w in ("[-1,+5]", "[0,0]", "[+1,+5]")]))
        parts.append(f"### {title}\n\n" + _md_table([col, "Ereignis", "Gruppe", "[-1,+5]", "[0,0]", "[+1,+5]"], rows))

    n_tests = summary["n_tests"]
    parts.append("## 7. Multiple Testing\n\n" + _md_table(["Familie", "Tests"], list(n_tests.items())))
    parts.append(
        "## 8. Grenzen (ex ante bekannt)\n\n"
        "- **Gas erst ab 23.10.2017:** keine frei verfügbare EUR-Tagesreihe für TTF vor `TTF=F` gefunden (EGSI/ICE Endex "
        "nur kostenpflichtig) - CSS 2014-2017 fehlt (NaN, keine Ersatzwerte); CDS läuft ab 2015, endet aber mit "
        "`MTF=F` am 26.12.2025.\n"
        "- **Front-Month statt Spot:** TTF und API2 sind Monatsfutures (Roll-Sprünge, Winter-/Sommerprämie); die Marge "
        "ist die eines Terminhedges, nicht die exakte Tagesmarge. EUA (SendeCO2) liegt 2023-2026 im Median ≈ 2 % unter "
        "ICAP (Dezember-Future) - Spot vs. Future.\n"
        "- **Kohle in USD notiert:** API2 wird über den EZB-Referenzkurs desselben Tages in EUR umgerechnet (explizit, "
        "kein USD-ETF); Braunkohle (RWE, EVN historisch) hat keinen Marktpreis - CDS ist ein Steinkohle-Proxy.\n"
        "- **Regulierung:** Iberischer Gaspreisdeckel (06/2022-12/2023) senkt den ES/PT-Strompreis bei unverändertem TTF "
        "→ ES-CSS 2022/23 stark negativ, ohne dass Gaskraftwerke diese Marge real trugen (Ausgleichszahlung).\n"
        "- **Hedging:** Versorger verkaufen Erzeugung 1-3 Jahre auf Termin; die Spot-Marge wirkt nur auf den "
        "ungesicherten Anteil. Primärzone je Titel (Mehrzonen-Exposition verdünnt).\n"
        "- **Kalender/Kurse:** wie Preisstudie (Freitage ohne Signal, Tagesschlusskurse ohne Intraday-Stempel); "
        "2020-2026 ist für den EUR-Sleeve als Holdout verbraucht.")
    parts.append(
        "## 9. Reproduktion\n\n```bash\n"
        "docker compose --profile research run --rm bot-research python3 -m src.data.commodity_fetcher --verify\n"
        "docker compose --profile research run --rm bot-research python3 -m src.analysis.clean_spark_spread\n"
        "docker compose --profile research run --rm bot-research python3 -m src.analysis.css_lead_lag_analysis\n"
        "docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_clean_spark_spread.py\n"
        "```")
    return "\n\n".join(parts) + "\n"


def write_outputs(result: Mapping[str, Any], json_path: Path = SUMMARY_PATH, md_path: Path = REPORT_PATH,
                  commit: str | None = None) -> dict[str, Any]:
    """Write the JSON summary and the Markdown report (manual block of an existing report kept)."""
    summary = summary_to_json(result, commit=commit)
    _atomic_write_text(json_path, json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    existing = md_path.read_text(encoding="utf-8") if md_path.is_file() else None
    _atomic_write_text(md_path, render_markdown(result, summary, existing))
    return summary


def _print_headline(result: Mapping[str, Any]) -> None:
    pooled = result["pooled"]
    view = pooled[(pooled["signal"] == SIGNAL_Z) & (pooled["period"] == "all")]
    print("\nGepoolte Korrelation z20 ↔ Rendite:\n"
          + view.pivot_table(index=["return_type", "group"], columns="lag", values="t_dk").round(2).to_string())
    cg = result["car_groups"]
    if not cg.empty:
        mm = cg[(cg["model"] == MODEL_MARKET) & (cg["window"].isin(["[-1,+5]", "[0,0]", "[+1,+5]"]))]
        print("\nEvent-Study (Marktmodell):\n" + mm[["sign", "group", "window", "n_obs", "n_dates", "caar", "t", "p",
                                                   "p_bh"]].round(5).to_string(index=False))
    print("\nBH-signifikant:", headline(result)["bh_significant"])


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="CSS/CDS-Lead-Lag und Event-Study → EUR-Versorger (explorativ)")
    parser.add_argument("--snapshot", type=Path, default=None)
    parser.add_argument("--power-dir", type=Path, default=POWER_PRICE_DIR)
    parser.add_argument("--commodity-dir", type=Path, default=COMMODITY_DIR)
    parser.add_argument("--json", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--md", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        inputs = load_study_inputs(args.snapshot, args.power_dir, args.commodity_dir)
        result = run_study(inputs)
    except (CssStudyDataError, LeadLagDataError, MarginDataError, CommodityDataError, OSError) as exc:
        logger.error("❌ %s", exc)
        return 3
    _print_headline(result)
    if not args.no_write:
        summary = write_outputs(result, args.json, args.md, commit=read_git_commit())
        logger.info("✅ %s + %s geschrieben (%d Tests).", args.json, args.md, summary["n_tests"]["total"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
