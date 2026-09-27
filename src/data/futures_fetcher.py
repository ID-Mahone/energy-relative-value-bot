"""Frontier 2 - daily continuous futures series: TTF front-month, EUA (front-December proxy), API2 coal, DE-LU power proxy.

Research data layer on ``feature/fundamental-power-signals`` (DOCUMENTATION.md §4j). No network: the series are built
from the verified stores of ``commodity_fetcher`` (§4h) and ``entsoe_fetcher`` (§4f); their SHA-256 are checked on load
and pinned in this module's manifest. No signal, no veto, no contact with equity returns.

Instruments (``INSTRUMENTS``)
-----------------------------
==========  ================================  =====================================  ============  =========  ==========
key         source in the repository          contract it stands for                 lot           tradeable  roll window
==========  ================================  =====================================  ============  =========  ==========
``ttf``     ``commodity_fetcher["ttf"]``      ICE Endex Dutch TTF Gas Month          730 MWh       yes        f−2 … f
            (Yahoo ``TTF=F``, EUR/MWh)        (1 MW × hours of the month)
``eua``     ``commodity_fetcher["eua"]``      ICE Endex EUA Futures, front December  1 000 t       yes        –
            (SendeCO2, EUR/t)                 (proxy: the series is the spot price)
``coal``    ``commodity_fetcher["coal"]``     ICE Rotterdam Coal (API2) Month        1 000 t       yes        f−1 … f+1
            (Yahoo ``MTF=F``, USD → EUR)
``power``   ``entsoe_fetcher`` DE_LU          EEX Phelix-DE Base Month               730 MWh       **no**     –
            (SDAC day-ahead baseload)         (**not in the data** - spot proxy)
==========  ================================  =====================================  ============  =========  ==========

``f`` = first weekday of a calendar month; offsets count weekdays (``f−1`` = last weekday of the previous month).

Data-layer findings that shaped the design (price levels only, 2026-09-27, before any spread was traded)
-----------------------------------------------------------------------------------------------------------
* **TTF=F is a spliced front-month series.** The expiring ICE Endex contract stops trading two UK business days before
  its delivery month; Yahoo then shows the next contract. The switch appears on the last weekday of the month (2019-07 …
  2019-10: +11.7 / +17.7 / +31.7 / +15.8 % on that day, 2020-05 +22.3 % - winter-contract contango), and with UK holidays
  one day earlier or later. A change across the window ``f−2 … f`` mixes two contracts and is **not** an attainable PnL:
  it is neutralised (set to 0 in ``ttf_chg`` / ``ttf_logchg``); the level stays as quoted (it is what a trader sees).
* **MTF=F (API2) switches at the start of the month** (|Δ| on the first weekday 4.2 % vs. 0.4-1.2 % at month end; the
  front contract is an averaging contract whose price is largely fixed late in its delivery month) → window
  ``f−1 … f+1`` neutralised.
* **SendeCO2 is the EUA spot price, not the December future.** Its ratio to the ICAP secondary-market series (the
  December contract) is a carry saw-tooth: 2023-2026 −3.3 % in January → ≈ 0 in December, ≈ 0 in 2014-2021 (rates ≈ 0).
  The series has no roll gap and is used as the front-December proxy; the carry (futures = spot · (1 + r·τ), ≤ 3.5 % p.a.)
  is **not** modelled. The measured basis per year is written to the manifest (``eua_basis_vs_icap``).
* **No free power futures series exists in the repository** (EEX Phelix-DE settlements are paid data). The power leg is
  the SDAC day-ahead baseload of delivery day *t* - the spot price of a non-storable commodity. A day-ahead price is the
  price of *one* delivery day; no position can be carried from day *t* to day *t+1*, so the day-to-day change of the proxy
  is not an attainable PnL (weekly/weather mean reversion of spot power is mechanical, not an arbitrage). It is provided
  because the task requests a baseload proxy - with ``tradeable = False``; every consumer must report it as such.

Grid and causal timing
----------------------
* Trading grid = weekdays in [first_day, last_day] on which **both** TTF and EUA printed (``quality = "ok"``) - exchange
  holidays drop out, no forward-filled day is a trading day. Changes are between consecutive grid days.
* Row *t* holds settlements of *t* (TTF/EUA known from 18:00 CET/CEST, coal 20:30) and the baseload of delivery day *t*
  (SDAC auction published by *t−1* 13:00, complete CET/CEST days only). Validation: every power price used on row *t* was
  published before the TTF settlement of *t* was known (``power_available_utc < ttf_available_utc``).
* A change from grid day *d′* to *d* is roll-affected if any weekday in (*d′*, *d*] lies in the instrument's roll window.

Schema (index ``date``: naive grid day; per leg ``k`` in ttf, eua, coal, power)
    ``k_price``          float  EUR per unit (NaN if missing; coal after 2025-12-26, power on incomplete days)
    ``k_quality``        str    commodity quality of the day (ttf/eua always ``ok``) or ``ok``/``missing`` (power)
    ``k_available_utc``  datetime64[UTC]  settlement known / auction published
    ``k_roll``           bool   change into this day spans a roll-window weekday (always False for eua, power)
    ``k_chg``            float  level change vs. the previous grid day; 0 if ``k_roll``; NaN if either side missing
    ``k_logchg``         float  log change, same rules; NaN for non-positive prices (negative power prices)

Usage::

    python3 -m src.data.futures_fetcher            # build from the verified stores → parquet + manifest
    python3 -m src.data.futures_fetcher --verify   # checksum + schema of the stored file (offline)

    from src.data.futures_fetcher import load_futures_series, INSTRUMENTS
    frame = load_futures_series()
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.data.commodity_fetcher import COMMODITY_DIR, MARKET_TZ, CommodityDataError, load_commodity
from src.data.commodity_fetcher import read_manifest as read_commodity_manifest
from src.data.entsoe_fetcher import POWER_PRICE_DIR, PowerPriceDataError, load_power_prices
from src.data.entsoe_fetcher import read_manifest as read_power_manifest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Constants and registry
# ---------------------------------------------------------------------------------------------------------------------
FUTURES_DIR: Final[Path] = DATA_DIR / "fundamental" / "futures"
SERIES_FILE: Final[str] = "futures_continuous_daily.parquet"
MANIFEST_NAME: Final[str] = "manifest.json"
MANIFEST_SCHEMA_VERSION: Final[int] = 1
DEFAULT_FIRST_DAY: Final[str] = "2017-10-23"          # first TTF=F print in the commodity store
DEFAULT_LAST_DAY: Final[str] = "2026-09-25"           # last day of the commodity and power stores
POWER_ZONE: Final[str] = "DE_LU"
GRID_LEGS: Final[tuple[str, ...]] = ("ttf", "eua")    # both must print for a day to be a trading day
LEGS: Final[tuple[str, ...]] = ("ttf", "eua", "coal", "power")
COMMODITY_KEYS: Final[tuple[str, ...]] = ("ttf", "eua", "coal")
QUALITY_OK: Final[str] = "ok"
QUALITY_MISSING: Final[str] = "missing"
_CHG_TOL: Final[float] = 1e-9


class FuturesDataError(ValueError):
    """The futures frame or one of its inputs violates the data contract."""


@dataclass(frozen=True, slots=True)
class FuturesInstrument:
    """One leg of the futures book.

    Attributes:
        key: Leg key (column prefix).
        label: Human-readable name.
        unit: Unit of ``<key>_price`` (EUR per MWh or per tonne).
        lot_size: Contract size in ``lot_unit`` (used for the per-lot commission).
        lot_unit: ``MWh`` or ``t``.
        tradeable: False if the series is not the price of an instrument whose position can be carried
            (power: day-ahead spot). Consumers must not count such a leg's PnL as attainable.
        roll_offsets: Weekday offsets relative to the first weekday of each month whose change is neutralised
            (empty = no roll).
        source: Where the series comes from inside the repository.
        contract: Exchange contract the leg stands for.
        caveat: What the series is not.
    """

    key: str
    label: str
    unit: str
    lot_size: float
    lot_unit: str
    tradeable: bool
    roll_offsets: tuple[int, ...]
    source: str
    contract: str
    caveat: str


INSTRUMENTS: Final[dict[str, FuturesInstrument]] = {
    "ttf": FuturesInstrument(
        "ttf", "TTF Gas Front-Month", "EUR/MWh", 730.0, "MWh", True, (-2, -1, 0),
        "commodity_fetcher['ttf'] = Yahoo TTF=F (NYMEX Dutch TTF month, ICE Endex settlement)",
        "ICE Endex Dutch TTF Gas Month Future (1 MW x hours of the month, ~730 MWh)",
        "front-month series spliced at expiry: changes in the roll window (last two weekdays of the month and the "
        "first weekday of the next) are neutralised; no per-contract history"),
    "eua": FuturesInstrument(
        "eua", "EUA Carbon Front-December (spot proxy)", "EUR/t", 1000.0, "t", True, (),
        "commodity_fetcher['eua'] = SendeCO2 EUA (EUR/t)",
        "ICE Endex EUA Futures, front December (1,000 t)",
        "the series is the spot price: December future = spot x (1 + r*tau), carry (<= 3.5 % p.a. in 2023-2026) "
        "not modelled; no roll gap"),
    "coal": FuturesInstrument(
        "coal", "Coal API2 CIF ARA Front-Month", "EUR/t", 1000.0, "t", True, (-1, 0, 1),
        "commodity_fetcher['coal'] = Yahoo MTF=F (USD) at the ECB rate of the day",
        "ICE Rotterdam Coal (API2) Month Future (1,000 t)",
        "monthly averaging contract spliced at the start of the month (window neutralised); USD -> EUR on the level "
        "(FX of the notional included); Yahoo stops 2025-12-26"),
    "power": FuturesInstrument(
        "power", "DE-LU Baseload Power (day-ahead proxy)", "EUR/MWh", 730.0, "MWh", False, (),
        f"entsoe_fetcher {POWER_ZONE}: SDAC day-ahead baseload of delivery day t (complete CET/CEST days)",
        "EEX Phelix-DE Base Month Future (1 MW x hours, ~730 MWh) - NOT in the data",
        "spot price of a non-storable commodity: each day-ahead price belongs to one delivery day, no position can "
        "be carried from day t to t+1 - the change of the proxy is not an attainable PnL (tradeable = False)"),
}


def _validate_registry() -> None:
    if tuple(INSTRUMENTS) != LEGS:
        raise ValueError("INSTRUMENTS muss genau die Legs in LEGS-Reihenfolge enthalten.")
    for key, inst in INSTRUMENTS.items():
        if inst.key != key or inst.lot_size <= 0 or inst.lot_unit not in {"MWh", "t"}:
            raise ValueError(f"{key}: ungültiger Registereintrag.")
        if list(inst.roll_offsets) != sorted(set(inst.roll_offsets)):
            raise ValueError(f"{key}: roll_offsets müssen aufsteigend und eindeutig sein.")


_validate_registry()


def tradeable_legs() -> tuple[str, ...]:
    """Legs whose series is the price of a position that can be carried."""
    return tuple(k for k, inst in INSTRUMENTS.items() if inst.tradeable)


def frame_columns() -> tuple[str, ...]:
    """Column order of the stored frame."""
    cols: list[str] = []
    for leg in LEGS:
        cols += [f"{leg}_price", f"{leg}_quality", f"{leg}_available_utc", f"{leg}_roll", f"{leg}_chg",
                 f"{leg}_logchg"]
    return tuple(cols)


# ---------------------------------------------------------------------------------------------------------------------
# Calendar helpers (pure)
# ---------------------------------------------------------------------------------------------------------------------
def _as_days(values: Any) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.as_unit("ns").normalize()


def roll_days(offsets: Sequence[int], first_day: object, last_day: object) -> pd.DatetimeIndex:
    """Weekdays of the roll window around every month start between ``first_day`` and ``last_day`` (± 1 month).

    Offset 0 = the first weekday of a month, −1 = the weekday before it (last weekday of the previous month), +1 the
    weekday after it; offsets count weekdays, holidays are ignored (the window absorbs a one-day holiday shift).
    """
    if not offsets:
        return pd.DatetimeIndex([], dtype="datetime64[ns]")
    lo = pd.Timestamp(first_day).normalize() - pd.DateOffset(months=1)
    hi = pd.Timestamp(last_day).normalize() + pd.DateOffset(months=1)
    weekdays = pd.bdate_range(lo - pd.Timedelta(days=10), hi + pd.Timedelta(days=10))
    position = {day: i for i, day in enumerate(weekdays)}
    firsts = pd.Series(weekdays).groupby([weekdays.year, weekdays.month]).min()
    out: list[pd.Timestamp] = []
    for first in firsts:
        i = position[first]
        for k in offsets:
            if 0 <= i + k < len(weekdays):
                out.append(weekdays[i + k])
    return pd.DatetimeIndex(sorted(set(out))).as_unit("ns")


def roll_flags(grid: pd.DatetimeIndex, window: pd.DatetimeIndex) -> np.ndarray:
    """True where the change from the previous grid day to this one spans a roll-window weekday (first row False)."""
    grid = _as_days(grid)
    flags = np.zeros(len(grid), dtype=bool)
    if len(window) == 0 or len(grid) < 2:
        return flags
    win = np.sort(_as_days(window).to_numpy())
    g = grid.to_numpy()
    # number of window days <= each grid day; a change (g[i-1], g[i]] spans one iff the counts differ
    counts = np.searchsorted(win, g, side="right")
    flags[1:] = counts[1:] > counts[:-1]
    return flags


def daily_baseload(prices: pd.DataFrame) -> pd.DataFrame:
    """Baseload per CET/CEST delivery day; NaN unless every hour of the (23/24/25 h) day carries a price.

    Args:
        prices: Hourly frame of ``entsoe_fetcher.load_power_prices`` (``price_eur_mwh``, ``delivery_day``,
            ``published_by_utc``).

    Returns:
        Frame indexed by ``delivery_day`` with ``baseload``, ``n_hours``, ``complete``, ``published_by_utc``.

    Raises:
        FuturesDataError: missing columns or a publication time that varies within a delivery day.
    """
    required = {"price_eur_mwh", "delivery_day", "published_by_utc"}
    if missing := required - set(prices.columns):
        raise FuturesDataError(f"Strompreis-Frame ohne Spalten {sorted(missing)}.")
    day = pd.DatetimeIndex(prices["delivery_day"]).as_unit("ns").normalize()
    grouped = prices.groupby(day)
    if (grouped["published_by_utc"].nunique() > 1).any():
        raise FuturesDataError("published_by_utc ist innerhalb eines Liefertags nicht konstant.")
    idx = pd.DatetimeIndex(grouped.size().index)
    expected = np.rint(((idx + pd.Timedelta(days=1)).tz_localize(MARKET_TZ) - idx.tz_localize(MARKET_TZ))
                       / pd.Timedelta(hours=1)).astype(int)
    n_hours = grouped["price_eur_mwh"].size().to_numpy()
    n_valid = grouped["price_eur_mwh"].count().to_numpy()
    complete = (n_valid == n_hours) & (n_hours == np.asarray(expected))
    out = pd.DataFrame(index=idx)
    out.index.name = "delivery_day"
    out["baseload"] = np.where(complete, grouped["price_eur_mwh"].mean().to_numpy(), np.nan)
    out["n_hours"] = n_hours
    out["complete"] = complete
    out["published_by_utc"] = pd.DatetimeIndex(pd.to_datetime(grouped["published_by_utc"].max(), utc=True))
    return out


def trading_grid(commodities: Mapping[str, pd.DataFrame], first_day: object, last_day: object) -> pd.DatetimeIndex:
    """Weekdays in [first_day, last_day] on which every leg of ``GRID_LEGS`` printed (quality ``ok``)."""
    lo, hi = pd.Timestamp(first_day).normalize(), pd.Timestamp(last_day).normalize()
    common: set[pd.Timestamp] | None = None
    for key in GRID_LEGS:
        frame = commodities[key]
        days = _as_days(frame.index)
        ok = (frame["quality"].astype(object).to_numpy() == QUALITY_OK) & frame["price_eur"].notna().to_numpy()
        printed = {day for day in days[ok] if lo <= day <= hi and day.dayofweek < 5}
        common = printed if common is None else common & printed
    grid = pd.DatetimeIndex(sorted(common or set())).as_unit("ns")
    if len(grid) == 0:
        raise FuturesDataError(f"Kein Handelstag mit TTF- und EUA-Kurs in [{lo.date()}, {hi.date()}].")
    return grid


def neutralised_changes(price: np.ndarray, roll: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(level change, log change) vs. the previous row; 0 where ``roll``; NaN if a side is missing (log: ≤ 0)."""
    prev = np.concatenate([[np.nan], price[:-1]])
    chg = price - prev
    with np.errstate(divide="ignore", invalid="ignore"):
        logchg = np.where((price > 0) & (prev > 0), np.log(price / prev), np.nan)
    chg = np.where(roll & np.isfinite(chg), 0.0, chg)
    logchg = np.where(roll & np.isfinite(logchg), 0.0, logchg)
    return chg, logchg


# ---------------------------------------------------------------------------------------------------------------------
# Build and validate
# ---------------------------------------------------------------------------------------------------------------------
def build_futures_series(commodities: Mapping[str, pd.DataFrame], power_prices: pd.DataFrame,
                         first_day: object = DEFAULT_FIRST_DAY, last_day: object = DEFAULT_LAST_DAY) -> pd.DataFrame:
    """Continuous daily futures frame on the trading grid (pure function, no IO).

    Args:
        commodities: Validated daily frames ``{"ttf", "eua", "coal"}`` of ``commodity_fetcher``.
        power_prices: Hourly day-ahead frame of ``POWER_ZONE`` (``entsoe_fetcher.load_power_prices``).
        first_day, last_day: Inclusive calendar bounds of the grid.

    Raises:
        FuturesDataError: wrong units/currency, empty grid or a causal violation.
    """
    expected_units = {"ttf": "EUR/MWh", "eua": "EUR/t", "coal": "EUR/t"}
    for key in COMMODITY_KEYS:
        if key not in commodities:
            raise FuturesDataError(f"Rohstoffreihe {key!r} fehlt.")
        frame = commodities[key]
        if set(frame["currency"].unique()) != {"EUR"} or set(frame["unit"].unique()) != {expected_units[key]}:
            raise FuturesDataError(f"{key}: Währung/Einheit {set(frame['currency'].unique())}/"
                                   f"{set(frame['unit'].unique())} statt EUR/{expected_units[key]}.")
    grid = trading_grid(commodities, first_day, last_day)
    out = pd.DataFrame(index=grid)
    out.index.name = "date"
    for key in COMMODITY_KEYS:
        frame = commodities[key].copy()
        frame.index = _as_days(frame.index)
        part = frame.reindex(grid)
        price = part["price_eur"].to_numpy(dtype=float)
        quality = part["quality"].astype(object).where(part["quality"].notna(), QUALITY_MISSING).to_numpy()
        price = np.where(quality == QUALITY_MISSING, np.nan, price)
        out[f"{key}_price"] = price
        out[f"{key}_quality"] = pd.array(quality.astype(str), dtype="string")
        out[f"{key}_available_utc"] = pd.DatetimeIndex(pd.to_datetime(part["available_from_utc"], utc=True))
    base = daily_baseload(power_prices).reindex(grid)
    out["power_price"] = base["baseload"].to_numpy(dtype=float)
    out["power_quality"] = pd.array(np.where(np.isfinite(out["power_price"].to_numpy()), QUALITY_OK,
                                             QUALITY_MISSING).astype(str), dtype="string")
    out["power_available_utc"] = pd.DatetimeIndex(pd.to_datetime(base["published_by_utc"], utc=True))
    for key, inst in INSTRUMENTS.items():
        window = roll_days(inst.roll_offsets, grid.min(), grid.max())
        roll = roll_flags(grid, window)
        chg, logchg = neutralised_changes(out[f"{key}_price"].to_numpy(dtype=float), roll)
        out[f"{key}_roll"] = roll
        out[f"{key}_chg"] = chg
        out[f"{key}_logchg"] = logchg
    out = out[list(frame_columns())]
    validate_futures_frame(out)
    return out


def validate_futures_frame(frame: pd.DataFrame) -> None:
    """Hard contract of the stored frame (schema, grid, roll neutralisation, causal timing).

    Raises:
        FuturesDataError: on the first violation.
    """
    if missing := set(frame_columns()) - set(frame.columns):
        raise FuturesDataError(f"Spalten fehlen: {sorted(missing)}.")
    idx = pd.DatetimeIndex(frame.index)
    if idx.tz is not None or not idx.is_monotonic_increasing or not idx.is_unique:
        raise FuturesDataError("Index muss naive, streng steigende, eindeutige Tage enthalten.")
    if len(idx) and ((idx != idx.normalize()).any() or (idx.dayofweek >= 5).any()):
        raise FuturesDataError("Index enthält Uhrzeiten oder Wochenendtage.")
    for key in GRID_LEGS:
        price = frame[f"{key}_price"].to_numpy(dtype=float)
        if not (np.isfinite(price).all() and (price > 0).all()):
            raise FuturesDataError(f"{key}: Handelstag ohne positiven Kurs.")
        if set(frame[f"{key}_quality"].unique()) - {QUALITY_OK}:
            raise FuturesDataError(f"{key}: Handelstag ohne eigenen Kurs (ffill/missing).")
    for key, inst in INSTRUMENTS.items():
        price = frame[f"{key}_price"].to_numpy(dtype=float)
        roll = frame[f"{key}_roll"].to_numpy(dtype=bool)
        if len(idx):
            expected_roll = roll_flags(idx, roll_days(inst.roll_offsets, idx.min(), idx.max()))
            if not np.array_equal(roll, expected_roll):
                raise FuturesDataError(f"{key}: Roll-Flags weichen vom Kalender ab.")
        chg, logchg = neutralised_changes(price, roll)
        for name, want in (("chg", chg), ("logchg", logchg)):
            got = frame[f"{key}_{name}"].to_numpy(dtype=float)
            same = (np.isnan(got) & np.isnan(want)) | (np.abs(got - want) <= _CHG_TOL)
            if not same.all():
                raise FuturesDataError(f"{key}_{name}: inkonsistent mit Kurs/Roll-Flag (Roll nicht neutralisiert?).")
    has_power = np.isfinite(frame["power_price"].to_numpy(dtype=float))
    if has_power.any():
        published = pd.DatetimeIndex(pd.to_datetime(frame["power_available_utc"], utc=True))[has_power]
        close = pd.DatetimeIndex(pd.to_datetime(frame["ttf_available_utc"], utc=True))[has_power]
        if not (published < close).all():
            raise FuturesDataError("Look-Ahead: Strompreis erst nach dem TTF-Settlement des Tages publiziert.")
        delivery = published.tz_convert(MARKET_TZ).tz_localize(None).normalize() + pd.Timedelta(days=1)
        if not (delivery == idx[has_power]).all():
            raise FuturesDataError("Power-Leg: Liefertag ≠ Handelstag (Proxy = Baseload des Liefertags t).")


# ---------------------------------------------------------------------------------------------------------------------
# Diagnostics for the manifest (data layer only)
# ---------------------------------------------------------------------------------------------------------------------
def coverage_report(frame: pd.DataFrame) -> dict[str, Any]:
    """Per leg: number of prices, first/last date, quality counts."""
    out: dict[str, Any] = {}
    for key in LEGS:
        price = frame[f"{key}_price"]
        valid = price.dropna()
        out[key] = {
            "n_price": int(valid.size),
            "first": str(valid.index.min().date()) if valid.size else None,
            "last": str(valid.index.max().date()) if valid.size else None,
            "quality": {str(k): int(v) for k, v in frame[f"{key}_quality"].value_counts().items()},
        }
    return out


def roll_report(frame: pd.DataFrame) -> dict[str, Any]:
    """Per rolled leg: neutralised changes and |log change| on roll vs. other days (raw, before neutralisation)."""
    out: dict[str, Any] = {}
    for key, inst in INSTRUMENTS.items():
        if not inst.roll_offsets:
            continue
        price = frame[f"{key}_price"].to_numpy(dtype=float)
        prev = np.concatenate([[np.nan], price[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = np.where((price > 0) & (prev > 0), np.log(price / prev), np.nan)
        roll = frame[f"{key}_roll"].to_numpy(dtype=bool)
        valid = np.isfinite(raw)
        out[key] = {
            "roll_offsets": list(inst.roll_offsets),
            "n_roll_changes": int((roll & valid).sum()),
            "n_other_changes": int((~roll & valid).sum()),
            "mean_abs_logchg_roll_pct": float(np.nanmean(np.abs(raw[roll & valid])) * 100) if (roll & valid).any()
            else None,
            "mean_abs_logchg_other_pct": float(np.nanmean(np.abs(raw[~roll & valid])) * 100) if (~roll & valid).any()
            else None,
            "sum_neutralised_logchg_pct": float(np.nansum(raw[roll & valid]) * 100),
        }
    return out


def eua_basis_vs_icap(eua: pd.DataFrame, icap: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Mean (SendeCO2 / ICAP − 1) in % per year for January, June and December (carry saw-tooth; ok prints only)."""
    a = eua["price_eur"].where(eua["quality"] == QUALITY_OK)
    b = icap["price_eur"].where(icap["quality"] == QUALITY_OK)
    a.index, b.index = _as_days(a.index), _as_days(b.index)
    ratio = (a / b - 1.0).dropna() * 100.0
    out: dict[str, dict[str, float | None]] = {}
    years = pd.DatetimeIndex(ratio.index).year
    months = pd.DatetimeIndex(ratio.index).month
    for year in sorted(set(years)):
        row: dict[str, float | None] = {}
        for label, month in (("jan", 1), ("jun", 6), ("dec", 12)):
            sel = ratio.to_numpy()[(years == year) & (months == month)]
            row[label] = round(float(sel.mean()), 3) if sel.size else None
        out[str(year)] = row
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def content_sha256(frame: pd.DataFrame) -> str:
    """Hash of the values (independent of the Parquet encoder)."""
    payload = pd.util.hash_pandas_object(frame.reset_index(), index=False).to_numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def read_manifest(directory: Path = FUTURES_DIR) -> dict[str, Any]:
    """Manifest of the stored series (empty dict if none)."""
    path = directory / MANIFEST_NAME
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FuturesDataError(f"{path}: kein gültiges JSON ({exc}).") from exc


def load_futures_series(directory: Path = FUTURES_DIR, *, verify_checksum: bool = True) -> pd.DataFrame:
    """Load and validate the stored continuous series.

    Raises:
        FuturesDataError: file/manifest missing, checksum mismatch or contract violation.
    """
    path = directory / SERIES_FILE
    manifest = read_manifest(directory)
    if not path.exists() or not manifest:
        raise FuturesDataError(f"{path} fehlt - erst `python3 -m src.data.futures_fetcher` ausführen.")
    if verify_checksum and _sha256_file(path) != manifest.get("sha256"):
        raise FuturesDataError(f"{path.name}: SHA-256 weicht vom Manifest ab.")
    frame = pd.read_parquet(path, engine="pyarrow")
    validate_futures_frame(frame)
    return frame


def _library_versions() -> dict[str, str]:
    import pyarrow  # noqa: PLC0415 - version only

    return {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
            "pyarrow": pyarrow.__version__}


def input_checksums(commodity_dir: Path = COMMODITY_DIR, power_dir: Path = POWER_PRICE_DIR) -> dict[str, Any]:
    """SHA-256 of every input file as pinned in the upstream manifests."""
    cm = read_commodity_manifest(commodity_dir)
    pm = read_power_manifest(power_dir)
    return {
        "commodities": {k: cm["series"][k]["sha256"] for k in (*COMMODITY_KEYS, "eua_icap")},
        "power": {POWER_ZONE: {"file": pm["zones"][POWER_ZONE]["file"], "sha256": pm["zones"][POWER_ZONE]["sha256"]}},
    }


def build_from_store(first_day: object = DEFAULT_FIRST_DAY, last_day: object = DEFAULT_LAST_DAY, *,
                     commodity_dir: Path = COMMODITY_DIR, power_dir: Path = POWER_PRICE_DIR
                     ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the frame from the verified stores; returns (frame, diagnostics for the manifest)."""
    commodities = {key: load_commodity(key, directory=commodity_dir) for key in COMMODITY_KEYS}
    icap = load_commodity("eua_icap", directory=commodity_dir)
    lo = (pd.Timestamp(first_day) - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    power = load_power_prices(POWER_ZONE, directory=power_dir)
    power = power[pd.DatetimeIndex(power["delivery_day"]) >= pd.Timestamp(lo)]
    frame = build_futures_series(commodities, power, first_day, last_day)
    diagnostics = {
        "coverage": coverage_report(frame),
        "roll": roll_report(frame),
        "eua_basis_vs_icap_pct": eua_basis_vs_icap(commodities["eua"], icap),
        "inputs": input_checksums(commodity_dir, power_dir),
    }
    return frame, diagnostics


def store_series(frame: pd.DataFrame, diagnostics: Mapping[str, Any], directory: Path = FUTURES_DIR,
                 first_day: object = DEFAULT_FIRST_DAY, last_day: object = DEFAULT_LAST_DAY) -> dict[str, Any]:
    """Write the Parquet file and the manifest atomically; returns the manifest."""
    validate_futures_frame(frame)
    path = directory / SERIES_FILE
    tmp = path.with_suffix(".parquet.tmp")
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(tmp, engine="pyarrow")
    tmp.replace(path)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file": SERIES_FILE,
        "sha256": _sha256_file(path),
        "content_sha256": content_sha256(frame),
        "window": {"first_day": str(pd.Timestamp(first_day).date()), "last_day": str(pd.Timestamp(last_day).date()),
                   "n_trading_days": int(len(frame)), "first_grid_day": str(frame.index.min().date()),
                   "last_grid_day": str(frame.index.max().date())},
        "power_zone": POWER_ZONE,
        "grid_rule": "weekdays with an own TTF and EUA print (quality ok)",
        "instruments": {k: asdict(v) for k, v in INSTRUMENTS.items()},
        **dict(diagnostics),
        "library_versions": _library_versions(),
    }
    _atomic_write_bytes(directory / MANIFEST_NAME,
                        (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def run_verify(directory: Path = FUTURES_DIR) -> int:
    """Offline check of the stored file (0 = ok, 2 = violation)."""
    try:
        frame = load_futures_series(directory)
    except FuturesDataError as exc:
        logger.error("❌ %s", exc)
        return 2
    manifest = read_manifest(directory)
    if content_sha256(frame) != manifest.get("content_sha256"):
        logger.error("❌ content_sha256 weicht vom Manifest ab.")
        return 2
    logger.info("✅ %s: %d Handelstage %s → %s, Schema und Roll-Neutralisierung ok.", SERIES_FILE, len(frame),
                frame.index.min().date(), frame.index.max().date())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (0 = ok, 2 = data error)."""
    parser = argparse.ArgumentParser(description="Frontier 2: tägliche Futures-Continuous-Serien (offline, aus den "
                                                 "verifizierten Stores).")
    parser.add_argument("--first-day", default=DEFAULT_FIRST_DAY)
    parser.add_argument("--last-day", default=DEFAULT_LAST_DAY)
    parser.add_argument("--dir", type=Path, default=FUTURES_DIR)
    parser.add_argument("--verify", action="store_true", help="nur Prüfsumme + Schema der gespeicherten Datei")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    if args.verify:
        return run_verify(args.dir)
    try:
        frame, diagnostics = build_from_store(args.first_day, args.last_day)
        manifest = store_series(frame, diagnostics, args.dir, args.first_day, args.last_day)
    except (FuturesDataError, CommodityDataError, PowerPriceDataError, FileNotFoundError, KeyError) as exc:
        logger.error("❌ Abbruch: %s", exc)
        return 2
    cov = manifest["coverage"]
    logger.info("✅ %s: %d Handelstage %s → %s | Kohle bis %s | Power %d Tage | Roll-Änderungen TTF %d, Kohle %d",
                SERIES_FILE, manifest["window"]["n_trading_days"], manifest["window"]["first_grid_day"],
                manifest["window"]["last_grid_day"], cov["coal"]["last"], cov["power"]["n_price"],
                manifest["roll"]["ttf"]["n_roll_changes"], manifest["roll"]["coal"]["n_roll_changes"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
