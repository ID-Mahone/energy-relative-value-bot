"""Multi-factor feature store (Modul A): point-in-time daily panel date × ticker plus an hourly zone table.

Built on ``feature/fundamental-power-signals`` (DOCUMENTATION.md §4l). Merges every verified fundamental store of
the branch - ENTSO-E day-ahead prices of 10 zones (§4f), TTF / EUA / API2 coal and the Clean Spark / Dark Spread
(§4h, §4j), wind/solar forecast vs. actual (§4k), ERA5 temperature (``weather_fetcher``) - with the daily equity
snapshot and the STOXX 600 / Utilities benchmarks (``benchmark_fetcher``). Research layer only: no signal, no veto.

Decision clock (the only clock of the panel)
--------------------------------------------
Row (T, ticker) is the information set at **T 17:15 Europe/Berlin** (``decision_local``) of sleeve trading day T -
15 minutes before the closing auction in which a position would be opened (entry = official close T, exit = official
close of the next grid day; target in ``targets``). Every input carries its own availability timestamp and enters a
row only if it was available **strictly before** the decision time (``asof_strict``), and only if it is not older than
the family's staleness limit (a missing day is NaN, never the previous day's value):

================  =========================================  ================================================  ======
family            source (availability rule)                  value used at decision T 17:15                    stale
================  =========================================  ================================================  ======
power / spreads   SDAC D−1 13:00 (``published_by_utc``);      delivery day D = T + 1 (auction T 13:00); fuel =   D = T+1
                  fuel = settlement before gate closure        settlement of T − 1 (known T − 1 18:00)
cross-zone        same as power (all zones publish together)  D = T + 1                                          D = T+1
weather           local day end + 1 h (``weather_fetcher``)    last complete local day (T − 1)                    ≤ 3 d
imbalance         actual ≤ 1 h after the MTU, DA forecast      windows 08-12 (known 13:00) and 12-16 (known       day T
                  D−1 18:00 (``imbalance_fetcher``)            17:00) of day T
commodities       settlement 18:00 CET (coal 20:30)            settlement of T − 1 (roll-neutralised changes)     ≤ 5 d
equity controls   open 09:00, close 17:35 CET                  closes ≤ T − 1, open of T                          grid
================  =========================================  ================================================  ======

Every family stores its source availability (``src_<family>_utc``); :func:`validate_panel_timing` asserts
``src < decision`` row by row (``FeatureLeakageError``) and :func:`look_ahead_check` rebuilds the panel after
perturbing every input available at or after a cut time - all rows decided before the cut must stay bit-identical.

Features (``FEATURES``: name, family, set, unit, definition - registered 2026-09-29 before any model saw a target)
-------------------------------------------------------------------------------------------------------------------
* Weather anomaly: ERA5 zone temperature minus a rolling 5-year climatology (mean of the same calendar window ± 7 days
  in each of the 5 previous years - the "365-day" climatology; a plain trailing 365-day mean would only measure the
  season) - last day, 5-day mean, and the heating-degree-day anomaly (Eurostat HDD: 18 − T if T ≤ 15 °C).
* Spark / Dark spread compression & volatility: same-weekday z (8 weeks) of CSS/CDS baseload, margin share CSS/|P|,
  bounded gas-vs-coal ratio (CSS − CDS)/(|CSS| + |CDS| + 1), rolling Garman-Klass volatility of the hourly spread
  profile (daily O/H/L/C = first/max/min/last hour, level form σ² = ½(H−L)² − (2 ln 2 − 1)(C−O)², 20 delivery days;
  the fuel term is constant within a delivery day, so the intraday GK of CSS, CDS and power coincide) and the
  close-to-close volatility of daily CSS.
* Cross-zone differentials: home zone − registered reference neighbour (relative and 60-day z), plus two global
  spreads (DE_LU − FR z, ES − PT relative).
* Grid stress: renewable window deviation (actual − DA forecast, summed over the zone's wind/solar types, causal
  60-day z as in §4k) for both windows; shortfall × gas marginal cost (TTF/0.50 + 0.375·EUA) in kEUR/h, and the
  dimensionless multiplier −z_post × gas level / 250-day median.
* Commodities: roll-neutralised TTF / EUA / coal log returns, TTF realised volatility and 250-day level z.
* Equity controls (``CTRL`` set, the baseline any fundamental feature has to beat): past excess returns over the
  sector ETF, the overnight gap of T, Garman-Klass volatility (log form) and the benchmark trends. No calendar
  features (weekday / month) by design.

Storage: ``data/fundamental/features/feature_panel_daily.parquet`` and ``hourly_zone_features.parquet`` (gitignored,
reproducible) + ``manifest.json`` (versioned: config + hash, feature registry, input checksums, coverage per feature).

Usage::

    python3 -m src.features.feature_store                  # build → parquet + manifest
    python3 -m src.features.feature_store --leak-check     # + perturbation look-ahead check at two cut dates
    python3 -m src.features.feature_store --verify         # checksums + timing contract, offline

    from src.features.feature_store import load_feature_panel, FEATURE_SETS
    panel = load_feature_panel()
"""

from __future__ import annotations

import argparse
import hashlib
import io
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

from src.analysis.clean_spark_spread import (
    ETA_GAS,
    E_GAS_T_PER_MWH,
    daily_margins,
    hourly_margins,
    load_commodities,
)
from src.analysis.power_lead_lag_analysis import grid_returns, trading_grid
from src.analysis.renewable_imbalance_engine import SPEC as IMBALANCE_SPEC
from src.analysis.renewable_imbalance_engine import standardise, window_deviation
from src.config import DATA_DIR
from src.data.benchmark_fetcher import BENCHMARK_DIR, benchmark_wide, load_benchmarks
from src.data.benchmark_fetcher import read_manifest as read_benchmark_manifest
from src.data.commodity_fetcher import COMMODITY_DIR
from src.data.commodity_fetcher import read_manifest as read_commodity_manifest
from src.data.daily_fetcher import latest_snapshot_dir, load_snapshot
from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.entsoe_fetcher import POWER_PRICE_DIR, load_power_prices
from src.data.entsoe_fetcher import read_manifest as read_power_manifest
from src.data.futures_fetcher import FUTURES_DIR, load_futures_series
from src.data.futures_fetcher import read_manifest as read_futures_manifest
from src.data.imbalance_fetcher import IMBALANCE_DIR, load_imbalance
from src.data.imbalance_fetcher import read_manifest as read_imbalance_manifest
from src.data.power_zone_mapping import DOWNLOAD_ZONES, EXPOSURES, assignment_for
from src.data.weather_fetcher import WEATHER_DIR, load_zone_temperature
from src.data.weather_fetcher import read_manifest as read_weather_manifest

logger = logging.getLogger(__name__)

FEATURE_DIR: Final[Path] = DATA_DIR / "fundamental" / "features"
PANEL_FILE: Final[str] = "feature_panel_daily.parquet"
HOURLY_FILE: Final[str] = "hourly_zone_features.parquet"
MANIFEST_NAME: Final[str] = "manifest.json"
LOCAL_TZ: Final[str] = "Europe/Berlin"
MARKET_TZ: Final[str] = "Europe/Brussels"
SECTOR: Final[str] = "EXH9.DE"
MARKET: Final[str] = "EXSA.DE"
EXPOSURE_CODES: Final[dict[str, int]] = {name: i for i, name in enumerate(sorted(EXPOSURES))}

SET_FUND: Final[str] = "FUND"
SET_CTRL: Final[str] = "CTRL"
SET_ALL: Final[str] = "ALL"

FAMILY_POWER: Final[str] = "power"
FAMILY_WEATHER: Final[str] = "weather"
FAMILY_IMBALANCE: Final[str] = "imbalance"
FAMILY_COMMODITY: Final[str] = "commodity"
FAMILY_EQUITY: Final[str] = "equity"
FAMILY_STATIC: Final[str] = "static"
FAMILIES: Final[tuple[str, ...]] = (FAMILY_POWER, FAMILY_WEATHER, FAMILY_IMBALANCE, FAMILY_COMMODITY, FAMILY_EQUITY)


class FeatureStoreError(ValueError):
    """An input or the panel violates the feature-store contract."""


class FeatureLeakageError(FeatureStoreError):
    """A feature uses information that was not available at the decision time."""


# ---------------------------------------------------------------------------------------------------------------------
# Configuration and feature registry
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class FeatureStoreConfig:
    """Frozen parameters of the feature store (hashed into the manifest and into every ML report).

    Attributes:
        version: Version label.
        first_signal_day / last_signal_day: Sleeve grid days T of the panel (inclusive).
        decision_local: Wall-clock decision time (Europe/Berlin) on T.
        equity_open_local / equity_close_available_local: Availability of the official open / close of a session.
        tickers: Panel universe (the 25 names of the EUR sleeve).
        sector / market: Benchmark tickers (``benchmark_fetcher``).
        zdow_weeks / zdow_min_obs: Same-weekday z of delivery-day series.
        z_window / z_min_obs: Trailing z over delivery days (strictly before D).
        z_sd_floor: Floor (EUR/MWh) of the standard deviation of every price z - coupled zones (ES/PT, the Italian
            zones) show identical prices for weeks, where an unfloored z explodes on the first cent of decoupling.
        vol_window / vol_min_obs: Rolling GK / realised volatility windows (delivery days).
        price_floor: |price| floor (EUR/MWh) of relative features.
        clim_years / clim_halfwidth_days / clim_min_years: Rolling climatology of the temperature anomaly.
        hdd_base_c / hdd_threshold_c: Eurostat heating degree days (base − T if T ≤ threshold).
        anomaly_days: Averaging window of the multi-day anomalies.
        neighbour: Reference zone of every home zone (cross-zone differential).
        imbalance_zone: Imbalance zone of every price zone (None = no imbalance layer).
        imbalance_types: Generation types summed per imbalance zone (FR offshore excluded as in §4k).
        commodity_windows / gas_level_window / level_z_window: Commodity return windows and level windows (grid days).
        equity_windows / gk_window / gk_long_window / gk_min_obs: Equity control windows (grid days).
        max_age_days: Staleness limit per family (calendar days between decision day and source day).
        return_gap_max: Longest distance between two live closes for a control return (grid days).
    """

    version: str = "features-v1-2026-09-29"
    first_signal_day: str = "2018-01-02"
    last_signal_day: str = "2026-09-24"
    decision_local: str = "17:15"
    equity_open_local: str = "09:05"
    equity_close_available_local: str = "17:35"
    tickers: tuple[str, ...] = tuple(m.ticker for m in EU_UTILITY_UNIVERSE)
    sector: str = SECTOR
    market: str = MARKET
    zdow_weeks: int = 8
    zdow_min_obs: int = 6
    z_window: int = 60
    z_min_obs: int = 40
    z_sd_floor: float = 1.0
    vol_window: int = 20
    vol_min_obs: int = 15
    price_floor: float = 5.0
    clim_years: int = 5
    clim_halfwidth_days: int = 7
    clim_min_years: int = 5
    hdd_base_c: float = 18.0
    hdd_threshold_c: float = 15.0
    anomaly_days: int = 5
    neighbour: tuple[tuple[str, str], ...] = (
        ("DE_LU", "FR"), ("AT", "DE_LU"), ("FR", "DE_LU"), ("BE", "FR"), ("ES", "FR"), ("PT", "ES"),
        ("IT_NORD", "FR"), ("IT_CSUD", "IT_NORD"), ("IT_SUD", "IT_CSUD"), ("FI", "DE_LU"))
    imbalance_zone: tuple[tuple[str, str | None], ...] = (
        ("DE_LU", "DE_LU"), ("AT", "DE_LU"), ("FR", "FR"), ("BE", "FR"), ("ES", "ES"), ("PT", "ES"),
        ("IT_NORD", None), ("IT_CSUD", None), ("IT_SUD", None), ("FI", None))
    imbalance_types: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("DE_LU", ("solar", "wind_onshore", "wind_offshore")), ("ES", ("solar", "wind_onshore")),
        ("FR", ("solar", "wind_onshore")))
    commodity_windows: tuple[int, int] = (5, 20)
    gas_level_window: int = 250
    level_z_window: int = 250
    equity_windows: tuple[int, int] = (5, 20)
    gk_window: int = 20
    gk_long_window: int = 120
    gk_min_obs: int = 15
    max_age_days: tuple[tuple[str, int], ...] = (
        (FAMILY_POWER, -1), (FAMILY_WEATHER, 3), (FAMILY_IMBALANCE, 0), (FAMILY_COMMODITY, 5))
    return_gap_max: int = 5

    def __post_init__(self) -> None:
        zones = set(DOWNLOAD_ZONES)
        if {z for z, _ in self.neighbour} != zones or not {n for _, n in self.neighbour} <= zones:
            raise ValueError("neighbour muss jede Zone genau einmal auf eine Zone abbilden.")
        if any(z == n for z, n in self.neighbour):
            raise ValueError("Eine Zone darf nicht ihr eigener Nachbar sein.")
        if {z for z, _ in self.imbalance_zone} != zones:
            raise ValueError("imbalance_zone muss jede Zone abdecken.")
        types = dict(self.imbalance_types)
        if {i for _, i in self.imbalance_zone if i is not None} != set(types):
            raise ValueError("imbalance_types ≠ genutzte Imbalance-Zonen.")
        if not (self.zdow_min_obs <= self.zdow_weeks and self.z_min_obs <= self.z_window
                and self.vol_min_obs <= self.vol_window and self.gk_min_obs <= self.gk_window < self.gk_long_window):
            raise ValueError("Mindestbeobachtungen > Fenster.")
        if self.clim_min_years > self.clim_years or self.price_floor <= 0:
            raise ValueError("Klimatologie/Preisboden ungültig.")
        if set(self.tickers) != {m.ticker for m in EU_UTILITY_UNIVERSE}:
            raise ValueError("tickers ≠ EUR-Sleeve.")
        if dict(self.max_age_days).get(FAMILY_POWER) != -1 or dict(self.max_age_days).get(FAMILY_IMBALANCE) != 0:
            raise ValueError("Strom muss den Liefertag T+1, Imbalance den Tag T verwenden.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the configuration."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def age(self, family: str) -> int:
        return dict(self.max_age_days)[family]


CONFIG: Final[FeatureStoreConfig] = FeatureStoreConfig()


@dataclass(frozen=True, slots=True)
class FeatureDef:
    """One registered feature."""

    name: str
    family: str
    feature_set: str
    unit: str
    definition: str


def _f(name: str, family: str, feature_set: str, unit: str, definition: str) -> FeatureDef:
    return FeatureDef(name, family, feature_set, unit, definition)


FEATURES: Final[tuple[FeatureDef, ...]] = (
    # --- power & spreads (home zone, delivery day D = T + 1) ---
    _f("pw_zdow", FAMILY_POWER, SET_FUND, "σ", "baseload B(D) vs. the same weekday of the 8 previous weeks"),
    _f("css_zdow", FAMILY_POWER, SET_FUND, "σ", "CSS baseload vs. the same weekday of the 8 previous weeks"),
    _f("cds_zdow", FAMILY_POWER, SET_FUND, "σ", "CDS baseload vs. the same weekday of the 8 previous weeks"),
    _f("css_margin_share", FAMILY_POWER, SET_FUND, "1", "CSS / max(|B|, floor), clipped to [−5, 1]"),
    _f("cds_margin_share", FAMILY_POWER, SET_FUND, "1", "CDS / max(|B|, floor), clipped to [−5, 1]"),
    _f("css_cds_ratio", FAMILY_POWER, SET_FUND, "1", "(CSS − CDS) / (|CSS| + |CDS| + 1): gas vs. coal margin"),
    _f("css_gk_rel20", FAMILY_POWER, SET_FUND, "1",
       "Garman-Klass vol of the hourly CSS profile (level form, 20 delivery days) / mean |B|"),
    _f("css_rv_rel20", FAMILY_POWER, SET_FUND, "1", "std of daily ΔCSS baseload (20 delivery days) / mean |B|"),
    _f("xz_diff_rel", FAMILY_POWER, SET_FUND, "1", "(B_home − B_neighbour) / max(mean(|B_home|, |B_nb|), floor)"),
    _f("xz_diff_z60", FAMILY_POWER, SET_FUND, "σ", "B_home − B_neighbour vs. the 60 previous delivery days"),
    _f("g_de_fr_z60", FAMILY_POWER, SET_FUND, "σ", "global: B_DE_LU − B_FR vs. the 60 previous delivery days"),
    _f("g_es_pt_rel", FAMILY_POWER, SET_FUND, "1", "global: (B_ES − B_PT) / max(mean |B|, floor) (MIBEL split)"),
    # --- weather (home zone, last complete local day) ---
    _f("temp_anom_1d", FAMILY_WEATHER, SET_FUND, "°C", "T(d) − 5-year same-window climatology, last day"),
    _f("temp_anom_5d", FAMILY_WEATHER, SET_FUND, "°C", "mean anomaly of the last 5 days"),
    _f("hdd_anom_5d", FAMILY_WEATHER, SET_FUND, "K·d/d", "mean HDD − climatological HDD over the last 5 days"),
    # --- imbalance / grid stress (imbalance zone of the home zone, day T) ---
    _f("imb_z_pre", FAMILY_IMBALANCE, SET_FUND, "σ", "Σ types (actual − DA forecast) 08-12, causal 60-day z"),
    _f("imb_z_post", FAMILY_IMBALANCE, SET_FUND, "σ", "Σ types (actual − DA forecast) 12-16, causal 60-day z"),
    _f("grid_stress_keur_h", FAMILY_IMBALANCE, SET_FUND, "kEUR/h",
       "shortfall 12-16 (−Δ, MW) × gas marginal cost (TTF/0.50 + 0.375·EUA) / 1000"),
    _f("grid_stress_x", FAMILY_IMBALANCE, SET_FUND, "1", "−imb_z_post × gas marginal cost / its 250-day median"),
    # --- commodities (settlement T − 1) ---
    _f("ttf_ret5", FAMILY_COMMODITY, SET_FUND, "log", "TTF roll-neutralised log return, 5 grid days"),
    _f("ttf_ret20", FAMILY_COMMODITY, SET_FUND, "log", "TTF roll-neutralised log return, 20 grid days"),
    _f("ttf_rv20", FAMILY_COMMODITY, SET_FUND, "ann.", "TTF realised volatility, 20 grid days, √252"),
    _f("ttf_z250", FAMILY_COMMODITY, SET_FUND, "σ", "TTF level vs. the 250 grid days up to T − 1"),
    _f("eua_ret5", FAMILY_COMMODITY, SET_FUND, "log", "EUA log return, 5 grid days"),
    _f("eua_ret20", FAMILY_COMMODITY, SET_FUND, "log", "EUA log return, 20 grid days"),
    _f("coal_ret20", FAMILY_COMMODITY, SET_FUND, "log", "API2 roll-neutralised log return, 20 grid days"),
    # --- equity controls (closes ≤ T − 1, open of T) ---
    _f("eq_ret1_x", FAMILY_EQUITY, SET_CTRL, "log", "stock − sector log return of T − 1"),
    _f("eq_ret5_x", FAMILY_EQUITY, SET_CTRL, "log", "stock − sector log return T − 5 … T − 1"),
    _f("eq_ret20_x", FAMILY_EQUITY, SET_CTRL, "log", "stock − sector log return T − 20 … T − 1"),
    _f("eq_gap_x", FAMILY_EQUITY, SET_CTRL, "log", "overnight gap close T − 1 → open T, stock − sector"),
    _f("eq_gk_vol20", FAMILY_EQUITY, SET_CTRL, "ann.", "Garman-Klass vol (log form) of the stock, 20 sessions"),
    _f("eq_vol_ratio", FAMILY_EQUITY, SET_CTRL, "1", "GK vol 20 / GK vol 120 sessions"),
    _f("sec_ret5", FAMILY_EQUITY, SET_CTRL, "log", "sector ETF log return T − 5 … T − 1"),
    _f("sec_ret20", FAMILY_EQUITY, SET_CTRL, "log", "sector ETF log return T − 20 … T − 1"),
    _f("mkt_ret5", FAMILY_EQUITY, SET_CTRL, "log", "STOXX 600 ETF log return T − 5 … T − 1"),
    _f("sec_gk_vol20", FAMILY_EQUITY, SET_CTRL, "ann.", "Garman-Klass vol of the sector ETF, 20 sessions"),
    # --- static (both sets) ---
    _f("exposure", FAMILY_STATIC, "BOTH", "code", "power_zone_mapping exposure category (categorical)"),
)
FEATURE_NAMES: Final[tuple[str, ...]] = tuple(f.name for f in FEATURES)
CATEGORICAL_FEATURES: Final[tuple[str, ...]] = ("exposure",)
FEATURE_SETS: Final[dict[str, tuple[str, ...]]] = {
    SET_FUND: tuple(f.name for f in FEATURES if f.feature_set in (SET_FUND, "BOTH")),
    SET_CTRL: tuple(f.name for f in FEATURES if f.feature_set in (SET_CTRL, "BOTH")),
    SET_ALL: FEATURE_NAMES,
}
ID_COLUMNS: Final[tuple[str, ...]] = ("date", "ticker", "zone", "exposure_name", "decision_utc")
TARGET_COLUMNS: Final[tuple[str, ...]] = ("y_sector", "y_market", "r_stock", "r_sector", "r_market",
                                          "entry_utc", "exit_day", "exit_utc")
SOURCE_COLUMNS: Final[tuple[str, ...]] = tuple(f"src_{family}_utc" for family in FAMILIES)


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class FeatureInputs:
    """All raw inputs of the store (verified loads or synthetic frames in tests).

    Attributes:
        power: Hourly day-ahead frames per zone (``entsoe_fetcher`` schema).
        commodities: ``{"ttf", "eua", "coal"}`` daily frames (``commodity_fetcher`` schema).
        futures: Continuous futures frame (``futures_fetcher`` schema; roll-neutralised changes).
        imbalance: Hourly wind/solar frames per imbalance zone (``imbalance_fetcher`` schema).
        temperature: Daily zone temperature per zone (``weather_fetcher`` schema, index = local day).
        close / open / high / low / live: Daily equity snapshot (adjusted), date × ticker.
        bench_close / bench_open / bench_high / bench_low: Benchmarks (live days only), date × ticker.
        meta: Checksums of the inputs.
    """

    power: Mapping[str, pd.DataFrame]
    commodities: Mapping[str, pd.DataFrame]
    futures: pd.DataFrame
    imbalance: Mapping[str, pd.DataFrame]
    temperature: Mapping[str, pd.DataFrame]
    close: pd.DataFrame
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    live: pd.DataFrame
    bench_close: pd.DataFrame
    bench_open: pd.DataFrame
    bench_high: pd.DataFrame
    bench_low: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)


def _norm_days(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.index = pd.DatetimeIndex(out.index).as_unit("ns").normalize()
    return out


def load_inputs(config: FeatureStoreConfig = CONFIG, *, snapshot_dir: Path | None = None) -> FeatureInputs:
    """Checksum-verified loads of every store (``FeatureStoreError`` if a store or ticker is missing)."""
    power = {zone: load_power_prices(zone) for zone in DOWNLOAD_ZONES}
    commodities = load_commodities()
    futures = load_futures_series()
    imbalance_zones = sorted({i for _, i in config.imbalance_zone if i is not None})
    imbalance = {zone: load_imbalance(zone) for zone in imbalance_zones}
    temperature = {zone: load_zone_temperature(zone) for zone in DOWNLOAD_ZONES}
    directory = snapshot_dir if snapshot_dir is not None else latest_snapshot_dir()
    snapshot = load_snapshot(directory, verify=True)
    if missing := sorted(set(config.tickers) - set(snapshot.tickers)):
        raise FeatureStoreError(f"Snapshot {directory.name} ohne {missing}.")
    tickers = list(config.tickers)
    fields = {f: _norm_days(snapshot.wide(f)[tickers]) for f in ("close", "open", "high", "low")}
    live = _norm_days(snapshot.live().reindex(columns=tickers).fillna(False).astype(bool))
    bench = load_benchmarks()
    bench_fields = {f: benchmark_wide(bench, f) for f in ("close", "open", "high", "low")}
    for f, frame in bench_fields.items():
        if missing := {config.sector, config.market} - set(frame.columns):
            raise FeatureStoreError(f"Benchmark {sorted(missing)} fehlt ({f}).")
    meta = {
        "snapshot": {"dir": directory.name, "fingerprint": snapshot.fingerprint},
        "power": {z: read_power_manifest().get("zones", {}).get(z, {}).get("sha256") for z in DOWNLOAD_ZONES},
        "commodities": {k: v.get("sha256") for k, v in read_commodity_manifest().get("series", {}).items()},
        "futures": read_futures_manifest().get("sha256"),
        "imbalance": {z: read_imbalance_manifest()["zones"][z]["sha256"] for z in imbalance_zones},
        "weather": read_weather_manifest()["files"],
        "benchmarks": read_benchmark_manifest()["files"],
    }
    return FeatureInputs(power=power, commodities=commodities, futures=futures, imbalance=imbalance,
                         temperature=temperature, close=fields["close"], open=fields["open"], high=fields["high"],
                         low=fields["low"], live=live, bench_close=bench_fields["close"],
                         bench_open=bench_fields["open"], bench_high=bench_fields["high"],
                         bench_low=bench_fields["low"], meta=meta)


# ---------------------------------------------------------------------------------------------------------------------
# Generic point-in-time helpers
# ---------------------------------------------------------------------------------------------------------------------
def local_time(days: pd.DatetimeIndex | Sequence[Any], clock: str, tz: str = LOCAL_TZ) -> pd.DatetimeIndex:
    """UTC instants of wall-clock ``clock`` on naive days in ``tz`` (DST-aware)."""
    hours, minutes = (int(x) for x in clock.split(":"))
    naive = pd.DatetimeIndex(days).as_unit("ns").normalize() + pd.Timedelta(hours=hours, minutes=minutes)
    return naive.tz_localize(tz).tz_convert("UTC")


def asof_strict(values: pd.DataFrame, avail_col: str, day_col: str | None, decision_utc: pd.DatetimeIndex,
                decision_days: pd.DatetimeIndex, max_age_days: int | None) -> pd.DataFrame:
    """For each decision time: the latest row of ``values`` with ``avail_col`` strictly before it.

    Args:
        values: Frame with an availability column (tz-aware UTC) and value columns.
        avail_col: Availability column.
        day_col: Source-day column for the staleness check (``None`` = index).
        decision_utc / decision_days: Decision instants and their (naive) decision days, aligned.
        max_age_days: Maximum ``decision_day − source_day`` in calendar days (``None`` = no limit); older values are
            set to NaN. A negative limit demands a future source day (power: D = T + 1).

    Returns:
        Frame aligned 1:1 with ``decision_utc`` (RangeIndex): value columns, ``src_day`` and ``src_utc``.
    """
    frame = values.copy()
    src_day = pd.DatetimeIndex(frame.index if day_col is None else frame[day_col]).as_unit("ns").normalize()
    frame = frame.assign(src_day=src_day.to_numpy(), src_utc=pd.DatetimeIndex(frame[avail_col]).as_unit("ns"))
    frame = frame[frame["src_utc"].notna()]
    frame = frame.drop(columns=[c for c in (avail_col, day_col) if c is not None and c in frame.columns])
    frame = frame.reset_index(drop=True).sort_values("src_utc", kind="stable")
    left = pd.DataFrame({"t": pd.DatetimeIndex(decision_utc).as_unit("ns"), "order": np.arange(len(decision_utc))})
    merged = pd.merge_asof(left.sort_values("t", kind="stable"), frame, left_on="t", right_on="src_utc",
                           allow_exact_matches=False, direction="backward")
    merged = merged.sort_values("order").reset_index(drop=True).drop(columns=["t", "order"])
    if max_age_days is not None:
        age = (pd.DatetimeIndex(decision_days).as_unit("ns").normalize()
               - pd.DatetimeIndex(merged["src_day"])).days.to_numpy(dtype=float)
        stale = ~(age <= max_age_days) if max_age_days >= 0 else ~(age == max_age_days)
        value_cols = [c for c in merged.columns if c not in ("src_day", "src_utc")]
        merged.loc[stale, value_cols] = np.nan
        merged.loc[stale, "src_utc"] = pd.NaT
        merged.loc[stale, "src_day"] = pd.NaT
    return merged


def _complete_days(frame: pd.DataFrame) -> pd.DataFrame:
    """Reindex a day-indexed frame on the complete calendar between its first and last day."""
    days = pd.date_range(frame.index.min(), frame.index.max(), freq="D").as_unit("ns")
    return frame.reindex(days)


def same_weekday_z(series: pd.Series, weeks: int, min_obs: int, sd_floor: float) -> pd.Series:
    """z of x(D) against x(D − 7k), k = 1 … ``weeks`` (≥ ``min_obs`` valid; sd floored); calendar-daily series."""
    lagged = pd.concat([series.shift(7 * k) for k in range(1, weeks + 1)], axis=1)
    mean, sd, n = lagged.mean(axis=1), lagged.std(axis=1, ddof=1), lagged.count(axis=1)
    return ((series - mean) / sd.clip(lower=sd_floor)).where(n >= min_obs)


def trailing_z(series: pd.Series, window: int, min_obs: int, sd_floor: float) -> pd.Series:
    """z of x(D) against the ``window`` previous observations (strictly before D; sd floored)."""
    prior = series.shift(1).rolling(window, min_periods=min_obs)
    mean, sd = prior.mean(), prior.std(ddof=1)
    return ((series - mean) / sd.clip(lower=sd_floor)).where(sd.notna())


def garman_klass_level(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Level-form Garman-Klass variance ½(H − L)² − (2 ln 2 − 1)(C − O)² (valid for series that can be ≤ 0)."""
    return 0.5 * (high - low) ** 2 - (2.0 * np.log(2.0) - 1.0) * (close - open_) ** 2


def garman_klass_log(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Log-form Garman-Klass variance ½ ln(H/L)² − (2 ln 2 − 1) ln(C/O)² (positive prices)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * np.log(high / low) ** 2 - (2.0 * np.log(2.0) - 1.0) * np.log(close / open_) ** 2


# ---------------------------------------------------------------------------------------------------------------------
# Hourly zone table (power, spreads, renewables, temperature) - the hourly merge
# ---------------------------------------------------------------------------------------------------------------------
def zone_hourly_margins(inputs: FeatureInputs) -> dict[str, pd.DataFrame]:
    """Hourly CSS/CDS per zone with fuel known strictly before the gate closure (``clean_spark_spread``)."""
    return {zone: hourly_margins(inputs.power[zone], inputs.commodities) for zone in DOWNLOAD_ZONES}


def renewable_hourly(frame: pd.DataFrame, gen_types: Sequence[str]) -> pd.DataFrame:
    """Σ over ``gen_types`` of actual and DA forecast per hour (NaN unless every type has both)."""
    actual = frame[[f"{g}_actual_mw" for g in gen_types]].to_numpy(dtype=float)
    forecast = frame[[f"{g}_forecast_da_mw" for g in gen_types]].to_numpy(dtype=float)
    ok = np.isfinite(actual).all(axis=1) & np.isfinite(forecast).all(axis=1)
    out = pd.DataFrame(index=frame.index)
    out["re_actual_mw"] = np.where(ok, actual.sum(axis=1), np.nan)
    out["re_forecast_da_mw"] = np.where(ok, forecast.sum(axis=1), np.nan)
    out["re_delta_mw"] = out["re_actual_mw"] - out["re_forecast_da_mw"]
    out["re_actual_available_utc"] = pd.DatetimeIndex(frame["actual_published_by_utc"])
    out["re_forecast_available_utc"] = pd.DatetimeIndex(frame["forecast_da_published_by_utc"])
    return out


def build_hourly_table(inputs: FeatureInputs, margins: Mapping[str, pd.DataFrame],
                       config: FeatureStoreConfig = CONFIG) -> pd.DataFrame:
    """Hourly zone table: price, CSS/CDS, renewables of the imbalance zone and the local-day temperature, each with
    its availability timestamp (long: one row per zone-hour)."""
    imb_of = dict(config.imbalance_zone)
    types = dict(config.imbalance_types)
    parts = []
    for zone in DOWNLOAD_ZONES:
        m = margins[zone]
        fuel_avail = pd.concat([pd.to_datetime(m[f"{k}_available_from_utc"], utc=True) for k in ("ttf", "eua", "coal")],
                               axis=1).max(axis=1)
        out = pd.DataFrame({
            "zone": zone, "delivery_day": pd.DatetimeIndex(m["delivery_day"]).as_unit("ns"),
            "price_eur_mwh": m["price_eur_mwh"].to_numpy(dtype=float), "css": m["css"].to_numpy(dtype=float),
            "cds": m["cds"].to_numpy(dtype=float),
            "price_available_utc": pd.DatetimeIndex(m["published_by_utc"]).as_unit("ns"),
            "fuel_available_utc": pd.DatetimeIndex(fuel_avail).as_unit("ns"),
        }, index=pd.DatetimeIndex(m.index, name="timestamp_utc"))
        imb_zone = imb_of[zone]
        if imb_zone is not None:
            ren = renewable_hourly(inputs.imbalance[imb_zone], types[imb_zone]).reindex(out.index)
            out["imbalance_zone"] = imb_zone
            for column in ren.columns:
                out[column] = ren[column].to_numpy()
        else:
            out["imbalance_zone"] = None
            for column in ("re_actual_mw", "re_forecast_da_mw", "re_delta_mw"):
                out[column] = np.nan
            out["re_actual_available_utc"] = pd.NaT
            out["re_forecast_available_utc"] = pd.NaT
            out["re_actual_available_utc"] = pd.DatetimeIndex(out["re_actual_available_utc"]).tz_localize("UTC")
            out["re_forecast_available_utc"] = pd.DatetimeIndex(out["re_forecast_available_utc"]).tz_localize("UTC")
        temp = inputs.temperature[zone]
        local_day = pd.DatetimeIndex(out.index).tz_convert(MARKET_TZ).tz_localize(None).normalize()
        out["temp_c"] = temp["temp_c"].reindex(local_day).to_numpy(dtype=float)
        out["temp_available_utc"] = pd.DatetimeIndex(temp["available_from_utc"].reindex(local_day)).as_unit("ns")
        parts.append(out)
    return pd.concat(parts)


HOURLY_AVAILABILITY: Final[dict[str, str]] = {
    "price_eur_mwh": "price_available_utc", "css": "price_available_utc", "cds": "price_available_utc",
    "re_actual_mw": "re_actual_available_utc", "re_forecast_da_mw": "re_forecast_available_utc",
    "re_delta_mw": "re_actual_available_utc", "temp_c": "temp_available_utc",
}


def hourly_asof(table: pd.DataFrame, as_of_utc: pd.Timestamp) -> pd.DataFrame:
    """The hourly table as seen at ``as_of_utc``: every value whose availability is not strictly before it is NaN
    (spreads additionally need their fuel inputs)."""
    cut = pd.Timestamp(as_of_utc)
    cut = cut.tz_localize("UTC") if cut.tzinfo is None else cut.tz_convert("UTC")
    out = table.copy()
    for column, avail in HOURLY_AVAILABILITY.items():
        known = pd.DatetimeIndex(out[avail]) < cut
        out.loc[~np.asarray(known), column] = np.nan
    fuel_known = np.asarray(pd.DatetimeIndex(out["fuel_available_utc"]) < cut)
    out.loc[~fuel_known, ["css", "cds"]] = np.nan
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Daily zone features (delivery-day axis)
# ---------------------------------------------------------------------------------------------------------------------
def intraday_gk_variance(hourly: pd.DataFrame, column: str) -> pd.Series:
    """Level GK variance of the hourly profile per CET/CEST delivery day (complete days only, else NaN)."""
    day = pd.DatetimeIndex(hourly["delivery_day"]).as_unit("ns").normalize()
    values = hourly[column]
    g = values.groupby(day)
    n, n_ok = g.size(), g.count()
    idx = pd.DatetimeIndex(n.index)
    expected = np.rint(((idx + pd.Timedelta(days=1)).tz_localize(MARKET_TZ) - idx.tz_localize(MARKET_TZ))
                       / pd.Timedelta(hours=1)).astype(int)
    complete = (n.to_numpy() == expected) & (n_ok.to_numpy() == n.to_numpy())
    var = garman_klass_level(g.first().to_numpy(), g.max().to_numpy(), g.min().to_numpy(), g.last().to_numpy())
    return pd.Series(np.where(complete, var, np.nan), index=idx)


def zone_daily_table(margins: Mapping[str, pd.DataFrame], config: FeatureStoreConfig = CONFIG) -> pd.DataFrame:
    """Per delivery day D and zone: baseload, CSS/CDS and the power-family features (long)."""
    floor = config.price_floor
    daily = {zone: _complete_days(daily_margins(margins[zone])) for zone in DOWNLOAD_ZONES}
    base = pd.DataFrame({zone: d["power_base"] for zone, d in daily.items()})
    neighbour = dict(config.neighbour)
    rows = []
    for zone in DOWNLOAD_ZONES:
        d = daily[zone]
        b, css, cds = d["power_base"], d["css_base"], d["cds_base"]
        absb = b.abs()
        scale = absb.rolling(config.vol_window, min_periods=config.vol_min_obs).mean().clip(lower=floor)
        gk_var = intraday_gk_variance(margins[zone], "css").reindex(d.index)
        gk = np.sqrt(gk_var.rolling(config.vol_window, min_periods=config.vol_min_obs).mean())
        rv = css.diff().rolling(config.vol_window, min_periods=config.vol_min_obs).std(ddof=1)
        nb = base[neighbour[zone]].reindex(d.index)
        diff = b - nb
        out = pd.DataFrame(index=d.index)
        out["zone"] = zone
        out["power_base"] = b
        out["css_base"], out["cds_base"] = css, cds
        zdow = (config.zdow_weeks, config.zdow_min_obs, config.z_sd_floor)
        out["pw_zdow"] = same_weekday_z(b, *zdow)
        out["css_zdow"] = same_weekday_z(css, *zdow)
        out["cds_zdow"] = same_weekday_z(cds, *zdow)
        out["css_margin_share"] = (css / absb.clip(lower=floor)).clip(-5.0, 1.0)
        out["cds_margin_share"] = (cds / absb.clip(lower=floor)).clip(-5.0, 1.0)
        out["css_cds_ratio"] = (css - cds) / (css.abs() + cds.abs() + 1.0)
        out["css_gk_rel20"] = gk / scale
        out["css_rv_rel20"] = rv / scale
        out["xz_diff_rel"] = diff / ((absb + nb.abs()) / 2.0).clip(lower=floor)
        out["xz_diff_z60"] = trailing_z(diff, config.z_window, config.z_min_obs, config.z_sd_floor)
        out["published_by_utc"] = pd.DatetimeIndex(d["published_by_utc"])
        rows.append(out)
    table = pd.concat(rows)
    table.index.name = "delivery_day"
    de_fr = base["DE_LU"] - base["FR"]
    es_pt = base["ES"] - base["PT"]
    glob = pd.DataFrame({
        "g_de_fr_z60": trailing_z(de_fr, config.z_window, config.z_min_obs, config.z_sd_floor),
        "g_es_pt_rel": es_pt / ((base["ES"].abs() + base["PT"].abs()) / 2.0).clip(lower=floor),
    })
    table = table.join(glob, how="left")
    # a published_by time is needed for the as-of join even where the price is missing (NaN day, schedule known)
    return table


# ---------------------------------------------------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------------------------------------------------
def climatology(series: pd.Series, config: FeatureStoreConfig = CONFIG) -> pd.Series:
    """Rolling climatology: mean over the ``clim_years`` previous years of the ± ``clim_halfwidth_days`` window
    around the same calendar day (Feb 29 → Feb 28); NaN with fewer than ``clim_min_years`` years.

    Only strictly earlier years enter, so the climatology of day d uses data up to d − 358 days at the latest.
    """
    s = _complete_days(series.to_frame("v"))["v"]
    width = 2 * config.clim_halfwidth_days + 1
    smooth = s.rolling(width, center=True, min_periods=width).mean()
    days = pd.DatetimeIndex(s.index)
    lagged = []
    for k in range(1, config.clim_years + 1):
        target = pd.DatetimeIndex([_shift_years(d, -k) for d in days])
        lagged.append(pd.Series(smooth.reindex(target).to_numpy(), index=days))
    frame = pd.concat(lagged, axis=1)
    return frame.mean(axis=1).where(frame.count(axis=1) >= config.clim_min_years)


def _shift_years(day: pd.Timestamp, years: int) -> pd.Timestamp:
    try:
        return day.replace(year=day.year + years)
    except ValueError:       # Feb 29 → Feb 28
        return day.replace(year=day.year + years, day=28)


def hdd(temp_c: pd.Series, config: FeatureStoreConfig = CONFIG) -> pd.Series:
    """Eurostat heating degree days: base − T if T ≤ threshold, else 0 (NaN stays NaN)."""
    return (config.hdd_base_c - temp_c).where(temp_c <= config.hdd_threshold_c, 0.0).where(temp_c.notna())


def weather_daily_table(temperature: Mapping[str, pd.DataFrame], config: FeatureStoreConfig = CONFIG) -> pd.DataFrame:
    """Per zone and local day: anomalies (1 day, n-day mean) and the HDD anomaly with the day's availability."""
    rows = []
    for zone in DOWNLOAD_ZONES:
        t = _complete_days(temperature[zone][["temp_c"]])["temp_c"]
        avail = pd.DatetimeIndex(temperature[zone]["available_from_utc"]).as_unit("ns")
        avail_s = pd.Series(avail, index=pd.DatetimeIndex(temperature[zone].index).as_unit("ns")).reindex(t.index)
        anom = t - climatology(t, config)
        h = hdd(t, config)
        hdd_anom = h - climatology(h, config)
        n = config.anomaly_days
        out = pd.DataFrame({
            "zone": zone, "temp_c": t, "temp_anom_1d": anom,
            "temp_anom_5d": anom.rolling(n, min_periods=n).mean(),
            "hdd_anom_5d": hdd_anom.rolling(n, min_periods=n).mean(),
            "available_utc": avail_s,
        }, index=t.index)
        rows.append(out)
    table = pd.concat(rows)
    table.index.name = "day"
    return table


# ---------------------------------------------------------------------------------------------------------------------
# Imbalance / grid stress
# ---------------------------------------------------------------------------------------------------------------------
def imbalance_daily_table(imbalance: Mapping[str, pd.DataFrame], config: FeatureStoreConfig = CONFIG
                          ) -> pd.DataFrame:
    """Per imbalance zone and local day: summed window deviation (pre / post), causal z, availability (known_utc)."""
    rows = []
    for zone, types in config.imbalance_types:
        per_window = {}
        for window in ("pre", "post"):
            parts = [window_deviation(imbalance[zone], gen, window, IMBALANCE_SPEC) for gen in types]
            delta = pd.concat([p["delta_mw"] for p in parts], axis=1)
            valid = pd.concat([p["valid"] for p in parts], axis=1).fillna(False).all(axis=1)
            known = pd.concat([p["known_utc"] for p in parts], axis=1).max(axis=1)
            combined = pd.DataFrame({"delta_mw": delta.sum(axis=1, min_count=len(types)).where(valid),
                                     "valid": valid, "known_utc": known})
            z = standardise(combined, IMBALANCE_SPEC)
            per_window[window] = z
        pre, post = per_window["pre"], per_window["post"]
        days = pre.index.union(post.index)
        out = pd.DataFrame({
            "imbalance_zone": zone,
            "imb_z_pre": pre["z"].reindex(days), "delta_pre_mw": pre["delta_mw"].reindex(days),
            "known_pre_utc": pd.DatetimeIndex(pre["known_utc"].reindex(days)),
            "imb_z_post": post["z"].reindex(days), "delta_post_mw": post["delta_mw"].reindex(days),
            "known_post_utc": pd.DatetimeIndex(post["known_utc"].reindex(days)),
        }, index=days)
        rows.append(out)
    table = pd.concat(rows)
    table.index.name = "day"
    return table


# ---------------------------------------------------------------------------------------------------------------------
# Commodities
# ---------------------------------------------------------------------------------------------------------------------
def commodity_daily_table(futures: pd.DataFrame, config: FeatureStoreConfig = CONFIG) -> pd.DataFrame:
    """Per futures grid day t: commodity features from rows ≤ t, available at the settlement of t (max over legs)."""
    f = futures.copy()
    f.index = pd.DatetimeIndex(f.index).as_unit("ns").normalize()
    short, long_ = config.commodity_windows
    out = pd.DataFrame(index=f.index)
    for leg in ("ttf", "eua", "coal"):
        lc = f[f"{leg}_logchg"]
        out[f"{leg}_ret5"] = lc.rolling(short, min_periods=short).sum()
        out[f"{leg}_ret20"] = lc.rolling(long_, min_periods=long_).sum()
    out["ttf_rv20"] = f["ttf_logchg"].rolling(long_, min_periods=config.vol_min_obs).std(ddof=1) * np.sqrt(252.0)
    level = f["ttf_price"]
    window = level.rolling(config.level_z_window, min_periods=config.level_z_window // 2)
    out["ttf_z250"] = ((level - window.mean()) / window.std(ddof=1)).where(window.std(ddof=1) > 0)
    gas_mc = f["ttf_price"] / ETA_GAS + E_GAS_T_PER_MWH * f["eua_price"]
    out["gas_mc_eur_mwh"] = gas_mc
    median = gas_mc.rolling(config.gas_level_window, min_periods=config.gas_level_window // 2).median()
    out["gas_level_rel"] = gas_mc / median
    avail = pd.concat([pd.to_datetime(f["ttf_available_utc"], utc=True),
                       pd.to_datetime(f["eua_available_utc"], utc=True)], axis=1).max(axis=1)
    # coal is published later (20:30): its features carry their own availability
    out["available_utc"] = pd.DatetimeIndex(avail).as_unit("ns")
    out["coal_available_utc"] = pd.DatetimeIndex(pd.to_datetime(f["coal_available_utc"], utc=True)).as_unit("ns")
    out.index.name = "day"
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Equity controls and targets (sleeve grid)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class EquityLayer:
    """Grid-aligned equity inputs."""

    grid: pd.DatetimeIndex
    returns: pd.DataFrame          # grid returns of the stocks (live closes, gap ≤ return_gap_max)
    bench_returns: pd.DataFrame    # grid returns of sector / market ETF
    features: dict[str, pd.DataFrame]
    targets: dict[str, pd.DataFrame]


def _gk_log_table(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame,
                  mask: pd.DataFrame) -> pd.DataFrame:
    var = garman_klass_log(open_.to_numpy(float), high.to_numpy(float), low.to_numpy(float), close.to_numpy(float))
    out = pd.DataFrame(var, index=close.index, columns=close.columns)
    return out.where(mask & np.isfinite(out) & (out >= 0))


def equity_layer(inputs: FeatureInputs, config: FeatureStoreConfig = CONFIG) -> EquityLayer:
    """Controls from closes ≤ T − 1 (and the open of T) and the T → T + 1 targets on the sleeve grid."""
    tickers = list(config.tickers)
    live = inputs.live.reindex(columns=tickers).fillna(False).astype(bool)
    grid = trading_grid(live)
    close = inputs.close[tickers]
    returns = grid_returns(close, live, grid, max_gap=config.return_gap_max)
    bench_names = [config.sector, config.market]
    bench_live = inputs.bench_close[bench_names].notna()
    bench_returns = grid_returns(inputs.bench_close[bench_names], bench_live, grid, max_gap=config.return_gap_max)
    log_r = np.log1p(returns)
    log_b = np.log1p(bench_returns)
    sec, mkt = log_b[config.sector], log_b[config.market]
    x = log_r.sub(sec, axis=0)
    short, long_ = config.equity_windows
    feats: dict[str, pd.DataFrame] = {
        "eq_ret1_x": x.shift(1),
        "eq_ret5_x": x.rolling(short, min_periods=short).sum().shift(1),
        "eq_ret20_x": x.rolling(long_, min_periods=long_).sum().shift(1),
    }
    # overnight gap: open of T against the last live close before T (stock and sector), known at 09:05
    live_close = close.where(live).reindex(grid)
    prev_close = live_close.ffill().shift(1)
    open_t = inputs.open[tickers].where(live).reindex(grid)
    b_close = inputs.bench_close[bench_names].reindex(grid)
    b_open = inputs.bench_open[bench_names].reindex(grid)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.log(open_t / prev_close)
        b_gap = np.log(b_open / b_close.ffill().shift(1))
    feats["eq_gap_x"] = gap.sub(b_gap[config.sector], axis=0)
    gk = _gk_log_table(inputs.open[tickers], inputs.high[tickers], inputs.low[tickers], close,
                       live.reindex(close.index).fillna(False)).reindex(grid)
    gk20 = gk.rolling(config.gk_window, min_periods=config.gk_min_obs).mean()
    gk120 = gk.rolling(config.gk_long_window, min_periods=config.gk_long_window // 2).mean()
    feats["eq_gk_vol20"] = np.sqrt(252.0 * gk20).shift(1)
    feats["eq_vol_ratio"] = np.sqrt(gk20 / gk120).shift(1)
    b_gk = _gk_log_table(inputs.bench_open[bench_names], inputs.bench_high[bench_names],
                         inputs.bench_low[bench_names], inputs.bench_close[bench_names],
                         inputs.bench_close[bench_names].notna()).reindex(grid)
    sec_gk20 = np.sqrt(252.0 * b_gk[config.sector].rolling(config.gk_window, min_periods=config.gk_min_obs).mean())

    def broadcast(series: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({t: series for t in tickers}, index=grid)

    feats["sec_ret5"] = broadcast(sec.rolling(short, min_periods=short).sum().shift(1))
    feats["sec_ret20"] = broadcast(sec.rolling(long_, min_periods=long_).sum().shift(1))
    feats["mkt_ret5"] = broadcast(mkt.rolling(short, min_periods=short).sum().shift(1))
    feats["sec_gk_vol20"] = broadcast(sec_gk20.shift(1))
    # targets: official close of T → close of the next grid day, both live (no carry across missing prints)
    c = close.where(live).reindex(grid)
    r_next = c.shift(-1) / c - 1.0
    bc = inputs.bench_close[bench_names].reindex(grid)
    rb_next = bc.shift(-1) / bc - 1.0
    targets = {
        "r_stock": r_next,
        "r_sector": broadcast(rb_next[config.sector]),
        "r_market": broadcast(rb_next[config.market]),
    }
    targets["y_sector"] = r_next.sub(rb_next[config.sector], axis=0)
    targets["y_market"] = r_next.sub(rb_next[config.market], axis=0)
    return EquityLayer(grid=grid, returns=returns, bench_returns=bench_returns, features=feats, targets=targets)


# ---------------------------------------------------------------------------------------------------------------------
# Panel assembly
# ---------------------------------------------------------------------------------------------------------------------
def signal_days(grid: pd.DatetimeIndex, config: FeatureStoreConfig = CONFIG) -> pd.DatetimeIndex:
    """Grid days in [first_signal_day, last_signal_day] that have a next grid day."""
    days = grid[(grid >= pd.Timestamp(config.first_signal_day)) & (grid <= pd.Timestamp(config.last_signal_day))]
    return days[days < grid[-1]]


def build_panel(inputs: FeatureInputs, config: FeatureStoreConfig = CONFIG,
                margins: Mapping[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """The daily panel (one row per signal day × ticker with a live print on T), features + targets + sources."""
    margins = margins if margins is not None else zone_hourly_margins(inputs)
    eq = equity_layer(inputs, config)
    days = signal_days(eq.grid, config)
    if days.empty:
        raise FeatureStoreError("Keine Signaltage im Raster.")
    grid_pos = {d: i for i, d in enumerate(eq.grid)}
    next_day = pd.DatetimeIndex([eq.grid[grid_pos[d] + 1] for d in days])
    decision = local_time(days, config.decision_local)
    zones = zone_daily_table(margins, config)
    weather = weather_daily_table(inputs.temperature, config)
    imbalance = imbalance_daily_table(inputs.imbalance, config)
    commodity = commodity_daily_table(inputs.futures, config)
    imb_of = dict(config.imbalance_zone)

    # --- family joins per zone (decision times are common to all tickers of the zone) ---
    power_cols = [f.name for f in FEATURES if f.family == FAMILY_POWER]
    zone_power: dict[str, pd.DataFrame] = {}
    zone_weather: dict[str, pd.DataFrame] = {}
    zone_imb: dict[str, pd.DataFrame] = {}
    for zone in DOWNLOAD_ZONES:
        zt = zones[zones["zone"] == zone]
        zone_power[zone] = asof_strict(zt[[*power_cols, "published_by_utc"]], "published_by_utc", None, decision,
                                       days, config.age(FAMILY_POWER))
        wt = weather[weather["zone"] == zone]
        zone_weather[zone] = asof_strict(wt[["temp_anom_1d", "temp_anom_5d", "hdd_anom_5d", "available_utc"]],
                                         "available_utc", None, decision, days, config.age(FAMILY_WEATHER))
    for imb_zone in sorted({i for i in imb_of.values() if i is not None}):
        it = imbalance[imbalance["imbalance_zone"] == imb_zone]
        pre = asof_strict(it[["imb_z_pre", "known_pre_utc"]], "known_pre_utc", None, decision, days,
                          config.age(FAMILY_IMBALANCE))
        post = asof_strict(it[["imb_z_post", "delta_post_mw", "known_post_utc"]], "known_post_utc", None,
                           decision, days, config.age(FAMILY_IMBALANCE))
        src = pd.concat([pd.DatetimeIndex(pre["src_utc"]).to_series(index=pre.index),
                         pd.DatetimeIndex(post["src_utc"]).to_series(index=post.index)], axis=1).max(axis=1)
        zone_imb[imb_zone] = pd.DataFrame({"imb_z_pre": pre["imb_z_pre"], "imb_z_post": post["imb_z_post"],
                                           "delta_post_mw": post["delta_post_mw"], "src_utc": src})
    com = asof_strict(commodity.drop(columns=["coal_available_utc", "coal_ret5", "coal_ret20"]),
                      "available_utc", None, decision, days, config.age(FAMILY_COMMODITY))
    coal = asof_strict(commodity[["coal_ret20", "coal_available_utc"]], "coal_available_utc", None, decision, days,
                       config.age(FAMILY_COMMODITY))
    com["coal_ret20"] = coal["coal_ret20"].to_numpy()
    com_src = pd.concat([pd.DatetimeIndex(com["src_utc"]).to_series(index=com.index),
                         pd.DatetimeIndex(coal["src_utc"]).to_series(index=com.index)], axis=1).max(axis=1)

    rows = []
    for ticker in config.tickers:
        a = assignment_for(ticker)
        zone = a.zone
        live_t = inputs.live[ticker].reindex(days).fillna(False).to_numpy(dtype=bool)
        frame = pd.DataFrame({"date": days, "ticker": ticker, "zone": zone, "exposure_name": a.exposure,
                              "decision_utc": decision})
        zp = zone_power[zone]
        for column in power_cols:
            frame[column] = zp[column].to_numpy(dtype=float)
        frame["src_power_utc"] = pd.DatetimeIndex(zp["src_utc"]).as_unit("ns")
        zw = zone_weather[zone]
        for column in ("temp_anom_1d", "temp_anom_5d", "hdd_anom_5d"):
            frame[column] = zw[column].to_numpy(dtype=float)
        frame["src_weather_utc"] = pd.DatetimeIndex(zw["src_utc"]).as_unit("ns")
        imb_zone = imb_of[zone]
        gas_mc = com["gas_mc_eur_mwh"].to_numpy(dtype=float)
        if imb_zone is not None:
            zi = zone_imb[imb_zone]
            frame["imb_z_pre"] = zi["imb_z_pre"].to_numpy(dtype=float)
            frame["imb_z_post"] = zi["imb_z_post"].to_numpy(dtype=float)
            shortfall = -zi["delta_post_mw"].to_numpy(dtype=float)
            frame["grid_stress_keur_h"] = shortfall * gas_mc / 1000.0
            frame["grid_stress_x"] = -zi["imb_z_post"].to_numpy(dtype=float) * com["gas_level_rel"].to_numpy(float)
            own_src = pd.DatetimeIndex(zi["src_utc"]).to_series(index=zi.index)
            imb_src = pd.concat([own_src, com_src], axis=1).max(axis=1).where(own_src.notna())
            frame["src_imbalance_utc"] = pd.DatetimeIndex(imb_src).as_unit("ns")
        else:
            for column in ("imb_z_pre", "imb_z_post", "grid_stress_keur_h", "grid_stress_x"):
                frame[column] = np.nan
            frame["src_imbalance_utc"] = pd.DatetimeIndex([pd.NaT] * len(days)).tz_localize("UTC").as_unit("ns")
        for column in ("ttf_ret5", "ttf_ret20", "ttf_rv20", "ttf_z250", "eua_ret5", "eua_ret20", "coal_ret20"):
            frame[column] = com[column].to_numpy(dtype=float)
        frame["src_commodity_utc"] = pd.DatetimeIndex(com_src).as_unit("ns")
        for column, table in eq.features.items():
            frame[column] = table[ticker].reindex(days).to_numpy(dtype=float)
        frame["src_equity_utc"] = _equity_source_utc(days, eq.grid, config)
        frame["exposure"] = EXPOSURE_CODES[a.exposure]
        for column, table in eq.targets.items():
            frame[column] = table[ticker].reindex(days).to_numpy(dtype=float)
        frame["entry_utc"] = local_time(days, config.equity_close_available_local)
        frame["exit_day"] = next_day
        frame["exit_utc"] = local_time(next_day, config.equity_close_available_local)
        rows.append(frame[live_t])
    panel = pd.concat(rows, ignore_index=True)
    panel = panel.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
    columns = [*ID_COLUMNS, *FEATURE_NAMES, *TARGET_COLUMNS, *SOURCE_COLUMNS]
    return panel[columns]


def _equity_source_utc(days: pd.DatetimeIndex, grid: pd.DatetimeIndex, config: FeatureStoreConfig
                       ) -> pd.DatetimeIndex:
    """Latest equity input of the controls: the open of T (the closes used are ≤ T − 1)."""
    return local_time(days, config.equity_open_local).as_unit("ns")


# ---------------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------------
def validate_panel_timing(panel: pd.DataFrame, config: FeatureStoreConfig = CONFIG) -> dict[str, int]:
    """Every family's source availability lies strictly before the decision time; power stems from delivery day
    T + 1; targets start at or after the decision. Returns the number of rows with a source per family.

    Raises:
        FeatureLeakageError: on the first violation.
    """
    decision = pd.DatetimeIndex(panel["decision_utc"])
    counts: dict[str, int] = {}
    for family in FAMILIES:
        src = pd.DatetimeIndex(panel[f"src_{family}_utc"])
        has = np.asarray(src.notna())
        if (np.asarray(src[has] >= decision[has])).any():
            bad = panel.loc[has].loc[np.asarray(src[has] >= decision[has]), ["date", "ticker"]].head(3)
            raise FeatureLeakageError(f"Look-Ahead in {family}: Quelle nicht vor der Entscheidung ({bad.to_dict()}).")
        cols = [f.name for f in FEATURES if f.family == family]
        values = panel[cols].to_numpy(dtype=float)
        orphan = np.isfinite(values).any(axis=1) & ~has
        if orphan.any():
            raise FeatureLeakageError(f"{family}: Feature-Werte ohne Quellzeitstempel.")
        counts[family] = int(has.sum())
    if (pd.DatetimeIndex(panel["entry_utc"]) <= decision).any():
        raise FeatureLeakageError("Einstieg nicht nach der Entscheidung.")
    if (pd.DatetimeIndex(panel["exit_day"]) <= pd.DatetimeIndex(panel["date"])).any():
        raise FeatureLeakageError("Ausstiegstag nicht nach dem Signaltag.")
    decision_local = decision.tz_convert(LOCAL_TZ)
    if not (decision_local.strftime("%H:%M") == config.decision_local).all():
        raise FeatureLeakageError("Entscheidungszeit ≠ decision_local.")
    return counts


def validate_panel(panel: pd.DataFrame, config: FeatureStoreConfig = CONFIG) -> dict[str, Any]:
    """Schema, uniqueness, dimensions, NaN contract and timing. Returns the coverage report.

    NaN contract: features may be NaN (missing inputs stay missing, LightGBM treats them natively); ±inf is a
    violation; targets are NaN when the stock or a benchmark has no live close on T or T + 1.
    """
    missing = [c for c in (*ID_COLUMNS, *FEATURE_NAMES, *TARGET_COLUMNS, *SOURCE_COLUMNS) if c not in panel.columns]
    if missing:
        raise FeatureStoreError(f"Panel ohne Spalten {missing}.")
    if panel.duplicated(["date", "ticker"]).any():
        raise FeatureStoreError("Panel: (date, ticker) nicht eindeutig.")
    values = panel[list(FEATURE_NAMES)].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise FeatureStoreError("Panel enthält ±inf.")
    if not set(panel["ticker"]) <= set(config.tickers):
        raise FeatureStoreError("Panel: unbekannte Ticker.")
    counts = validate_panel_timing(panel, config)
    coverage = {name: {"nan_share": round(float(panel[name].isna().mean()), 4),
                       "first_valid": (str(pd.Timestamp(panel.loc[panel[name].notna(), "date"].min()).date())
                                       if panel[name].notna().any() else None)}
                for name in FEATURE_NAMES}
    return {"rows": int(len(panel)), "days": int(panel["date"].nunique()), "tickers": int(panel["ticker"].nunique()),
            "features": len(FEATURE_NAMES), "target_rows": int(panel["y_sector"].notna().sum()),
            "family_rows": counts, "coverage": coverage}


# ---------------------------------------------------------------------------------------------------------------------
# Look-ahead perturbation check
# ---------------------------------------------------------------------------------------------------------------------
def perturb_after(inputs: FeatureInputs, cut_utc: pd.Timestamp, seed: int = 0,
                  config: FeatureStoreConfig = CONFIG) -> FeatureInputs:
    """Copy of the inputs where every value available at or after ``cut_utc`` is scrambled (×U[0.5, 1.5] + noise)."""
    rng = np.random.default_rng(seed)
    cut = pd.Timestamp(cut_utc)

    def scramble(values: pd.Series, mask: np.ndarray) -> pd.Series:
        out = values.astype(float).copy()
        n = int(mask.sum())
        out[mask] = out[mask] * rng.uniform(0.5, 1.5, n) + rng.normal(0.0, 1.0, n)
        return out

    power = {}
    for zone, frame in inputs.power.items():
        mask = np.asarray(pd.DatetimeIndex(frame["published_by_utc"]) >= cut)
        power[zone] = frame.assign(price_eur_mwh=scramble(frame["price_eur_mwh"], mask))
    commodities = {}
    for key, frame in inputs.commodities.items():
        mask = np.asarray(pd.DatetimeIndex(frame["available_from_utc"]) >= cut)
        price = scramble(frame["price_eur"], mask)
        price[mask] = price[mask].abs() + 0.01                    # keep perturbed prices positive
        commodities[key] = frame.assign(price_eur=price)
    fut = inputs.futures.copy()
    for leg in ("ttf", "eua", "coal", "power"):
        mask = np.asarray(pd.DatetimeIndex(fut[f"{leg}_available_utc"]) >= cut)
        for column in (f"{leg}_price", f"{leg}_logchg", f"{leg}_chg"):
            fut[column] = scramble(fut[column], mask)
    imbalance = {}
    for zone, frame in inputs.imbalance.items():
        f = frame.copy()
        a_mask = np.asarray(pd.DatetimeIndex(f["actual_published_by_utc"]) >= cut)
        d_mask = np.asarray(pd.DatetimeIndex(f["forecast_da_published_by_utc"]) >= cut)
        for column in [c for c in f.columns if c.endswith("_actual_mw")]:
            f[column] = scramble(f[column], a_mask)
        for column in [c for c in f.columns if c.endswith("_forecast_da_mw")]:
            f[column] = scramble(f[column], d_mask)
        imbalance[zone] = f
    temperature = {}
    for zone, frame in inputs.temperature.items():
        mask = np.asarray(pd.DatetimeIndex(frame["available_from_utc"]) >= cut)
        temperature[zone] = frame.assign(temp_c=scramble(frame["temp_c"], mask))
    days = pd.DatetimeIndex(inputs.close.index)
    close_mask = np.asarray(local_time(days, config.equity_close_available_local) >= cut)
    open_mask = np.asarray(local_time(days, config.equity_open_local) >= cut)

    def scramble_frame(frame: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
        out = frame.copy()
        factor = rng.uniform(0.8, 1.2, size=(int(mask.sum()), frame.shape[1]))
        out.loc[mask] = out.loc[mask].to_numpy() * factor
        return out

    bdays = pd.DatetimeIndex(inputs.bench_close.index)
    b_close_mask = np.asarray(local_time(bdays, config.equity_close_available_local) >= cut)
    b_open_mask = np.asarray(local_time(bdays, config.equity_open_local) >= cut)
    return FeatureInputs(
        power=power, commodities=commodities, futures=fut, imbalance=imbalance, temperature=temperature,
        close=scramble_frame(inputs.close, close_mask), open=scramble_frame(inputs.open, open_mask),
        high=scramble_frame(inputs.high, close_mask), low=scramble_frame(inputs.low, close_mask), live=inputs.live,
        bench_close=scramble_frame(inputs.bench_close, b_close_mask),
        bench_open=scramble_frame(inputs.bench_open, b_open_mask),
        bench_high=scramble_frame(inputs.bench_high, b_close_mask),
        bench_low=scramble_frame(inputs.bench_low, b_close_mask), meta=inputs.meta)


def look_ahead_check(inputs: FeatureInputs, cut_utc: pd.Timestamp, config: FeatureStoreConfig = CONFIG,
                     baseline: pd.DataFrame | None = None) -> dict[str, Any]:
    """Rebuild after :func:`perturb_after`; every feature of every row decided before the cut must be identical.

    Raises:
        FeatureLeakageError: a feature of a row decided before the cut changed.
    """
    base = baseline if baseline is not None else build_panel(inputs, config)
    perturbed = build_panel(perturb_after(inputs, cut_utc, config=config), config)
    cut = pd.Timestamp(cut_utc)
    key = ["date", "ticker"]
    left = base[pd.DatetimeIndex(base["decision_utc"]) < cut].set_index(key)[list(FEATURE_NAMES)]
    right = perturbed[pd.DatetimeIndex(perturbed["decision_utc"]) < cut].set_index(key)[list(FEATURE_NAMES)]
    right = right.reindex(left.index)
    a, b = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    if not same.all():
        bad = [FEATURE_NAMES[j] for j in np.where(~same.all(axis=0))[0]]
        raise FeatureLeakageError(f"Look-Ahead: Features vor {cut} ändern sich nach der Störung: {bad}")
    after = base[pd.DatetimeIndex(base["decision_utc"]) >= cut].set_index(key)[list(FEATURE_NAMES)]
    after_p = perturbed[pd.DatetimeIndex(perturbed["decision_utc"]) >= cut].set_index(key)[list(FEATURE_NAMES)]
    after_p = after_p.reindex(after.index)
    changed = ~((after.to_numpy(float) == after_p.to_numpy(float))
                | (np.isnan(after.to_numpy(float)) & np.isnan(after_p.to_numpy(float))))
    return {"cut_utc": str(cut), "rows_before": int(len(left)), "identical_before": True,
            "rows_after": int(len(after)), "share_changed_after": round(float(changed.any(axis=1).mean()), 4)}


# ---------------------------------------------------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_sha256(frame: pd.DataFrame) -> str:
    """Order-sensitive content hash (dtype-normalised, tz-aware columns as naive UTC)."""
    out = pd.DataFrame(index=pd.RangeIndex(len(frame)))
    for column in frame.columns:
        values = frame[column]
        if isinstance(values.dtype, pd.DatetimeTZDtype):
            out[column] = values.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]").to_numpy()
        elif pd.api.types.is_datetime64_any_dtype(values):
            out[column] = values.astype("datetime64[ns]").to_numpy()
        elif pd.api.types.is_bool_dtype(values):
            out[column] = values.astype(bool).to_numpy()
        elif pd.api.types.is_numeric_dtype(values):
            arr = values.astype("float64").to_numpy()
            out[column] = np.where(np.isnan(arr), np.nan, arr) + 0.0     # one NaN bit pattern, −0.0 → 0.0
        else:
            out[column] = values.astype(str).to_numpy(dtype=object)
    return _sha256_bytes(pd.util.hash_pandas_object(out, index=False).to_numpy().tobytes())


def _save_parquet(frame: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    data = buffer.getvalue()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return _sha256_bytes(data)


def feature_registry() -> list[dict[str, str]]:
    """The feature registry as JSON-able rows."""
    return [asdict(f) for f in FEATURES]


def store_features(panel: pd.DataFrame, hourly: pd.DataFrame, report: Mapping[str, Any], meta: Mapping[str, Any],
                   config: FeatureStoreConfig = CONFIG, directory: Path = FEATURE_DIR,
                   leak_checks: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Write both parquet files and the manifest."""
    import pyarrow
    hourly_out = hourly.reset_index()
    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": asdict(config), "config_sha256": config.sha256(),
        "features": feature_registry(), "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()},
        "inputs": meta,
        "files": {
            PANEL_FILE: {"sha256": _save_parquet(panel, directory / PANEL_FILE),
                         "content_sha256": content_sha256(panel)},
            HOURLY_FILE: {"sha256": _save_parquet(hourly_out, directory / HOURLY_FILE),
                          "content_sha256": content_sha256(hourly_out)},
        },
        "report": dict(report),
        "hourly_rows": int(len(hourly_out)),
        "look_ahead_checks": list(leak_checks),
        "library_versions": {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__},
    }
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n",
                                           encoding="utf-8")
    return manifest


def read_manifest(directory: Path = FEATURE_DIR) -> dict[str, Any]:
    """Stored manifest (``FeatureStoreError`` if absent)."""
    path = directory / MANIFEST_NAME
    if not path.exists():
        raise FeatureStoreError(f"{path} fehlt - `python3 -m src.features.feature_store` ausführen.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_feature_panel(directory: Path = FEATURE_DIR, *, verify: bool = True,
                       config: FeatureStoreConfig = CONFIG) -> pd.DataFrame:
    """Checksum-verified daily panel; re-validates the timing contract.

    Raises:
        FeatureStoreError: missing file, checksum or config mismatch, contract violation.
    """
    manifest = read_manifest(directory)
    if manifest.get("config_sha256") != config.sha256():
        raise FeatureStoreError("Gespeichertes Panel wurde mit einer anderen Konfiguration gebaut.")
    path = directory / PANEL_FILE
    if verify and _sha256_bytes(path.read_bytes()) != manifest["files"][PANEL_FILE]["sha256"]:
        raise FeatureStoreError(f"{path}: SHA-256 stimmt nicht mit dem Manifest überein.")
    panel = pd.read_parquet(path)
    if verify and content_sha256(panel) != manifest["files"][PANEL_FILE]["content_sha256"]:
        raise FeatureStoreError(f"{path}: Inhalts-Hash weicht ab.")
    validate_panel(panel, config)
    return panel


def build_and_store(config: FeatureStoreConfig = CONFIG, *, directory: Path = FEATURE_DIR,
                    leak_check_cuts: Sequence[str] = ()) -> dict[str, Any]:
    """Load inputs, build hourly table + panel, validate, optional look-ahead checks, store."""
    inputs = load_inputs(config)
    margins = zone_hourly_margins(inputs)
    hourly = build_hourly_table(inputs, margins, config)
    panel = build_panel(inputs, config, margins)
    report = validate_panel(panel, config)
    checks = [look_ahead_check(inputs, pd.Timestamp(cut, tz="UTC"), config, baseline=panel) for cut in leak_check_cuts]
    return store_features(panel, hourly, report, inputs.meta, config, directory, checks)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-factor feature store (daily panel + hourly zone table).")
    parser.add_argument("--verify", action="store_true", help="checksums + timing contract of the stored panel")
    parser.add_argument("--leak-check", action="store_true", help="perturbation look-ahead check at two cut dates")
    parser.add_argument("--dir", type=Path, default=FEATURE_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.verify:
            panel = load_feature_panel(args.dir)
            print(json.dumps(validate_panel(panel)["family_rows"], indent=2))
            return 0
        cuts = ("2021-03-10 14:00", "2024-11-06 16:20") if args.leak_check else ()
        manifest = build_and_store(directory=args.dir, leak_check_cuts=cuts)
        print(json.dumps({k: manifest["report"][k] for k in ("rows", "days", "tickers", "features", "target_rows",
                                                             "family_rows")}, indent=2))
        if manifest["look_ahead_checks"]:
            print(json.dumps(manifest["look_ahead_checks"], indent=2))
    except FeatureStoreError as exc:
        logger.error("❌ %s", exc)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
