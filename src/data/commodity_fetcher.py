"""Daily EUR fuel and carbon prices for the Clean Spark / Clean Dark Spread: fetch → validate → cache → load.

Built from scratch on ``feature/fundamental-power-signals`` (docs/FUNDAMENTAL_AUDIT.md §8.2). The quarantined legacy
fetchers (``gas_carbon_client``: KRBN = USD ETF labelled "EUA", synthetic 35/65 constants, ``bfill``;
``co2_fetcher``: ``CFI.F`` "normalised" by ÷ 3) are neither imported nor reused. Research data only - no signal, no veto.

Registered sources (live check 2026-09-27)
------------------------------------------
============  ==========================================  ========  ===========  ====================================
key           source                                      currency  unit         coverage / role
============  ==========================================  ========  ===========  ====================================
``ttf``       Yahoo ``TTF=F`` - NYMEX *Dutch TTF Natural  EUR       EUR/MWh      2017-10-23 → ; front-month future
              Gas Calendar Month* futures (settles on the                         (no free EUR daily TTF source before
              ICE Endex TTF settlement)                                           10/2017 was found - see limitations)
``eua``       SendeCO2 yearly CSV (EUA €/t, Spanish       EUR       EUR/t        2008 → ; primary CO₂ series
              broker, daily EU ETS allowance price)
``coal``      Yahoo ``MTF=F`` - NYMEX *Coal (API2) CIF    USD → EUR  EUR/t        2010 → 2025-12-26 (Yahoo stops);
              ARA (Argus-McCloskey)* futures, converted                           CDS proxy only
              with the ECB reference rate of the same day
``eurusd``    ECB SDW ``EXR.D.USD.EUR.SP00.A`` (USD per   USD/EUR   rate         1999 → ; only for ``coal``
              EUR, 14:15 CET fixing, published ≈ 16:00)
``eua_icap``  ICAP Allowance Price Explorer, EU ETS       EUR       EUR/t        2005 → 2026-06-30 ; **verification
              secondary market (systems 33 + 34)                                  only** (never enters a spread)
============  ==========================================  ========  ===========  ====================================

Currency control (explicit, fail-loud - ``CurrencyError``)
    * Yahoo: ``history_metadata["currency"]`` must equal the registered currency (``TTF=F`` → EUR, ``MTF=F`` → USD).
    * SendeCO2 carries no currency column: the registered unit is €/t (site header "Precios CO2 €/t"); it is enforced
      indirectly by the ICAP cross-check below (median |Δ| ≈ 0.3 %, same day - a USD or a scaled series fails it).
    * ICAP: the system currency must be ``EUR``; each observation is ``[USD, EUR, …]`` and the implied USD/EUR of
      every observation must match the ECB reference rate within 3 % (otherwise the element order changed).
    * USD sources are converted only via ``eurusd`` (EUR = USD / (USD per EUR)); no USD ETF (KRBN) and no USD
      quote ever enters a spread unconverted. Every stored frame carries ``currency = "EUR"``.

Causal timing (task rule 2026-09-27)
    A settlement of trading day T is known from T 18:00 CET/CEST (``available_from_utc``; coal 20:30 because the
    NYMEX settlement is published later, the ECB rate 16:00). A spread for SDAC delivery day D is computed at the
    gate closure D-1 12:00 and may therefore use at most the settlement of the last trading day **before** D-1
    (the day-ahead auction on day T uses at most the close of T-1). :func:`commodity_asof` enforces this with a
    strict as-of join on ``available_from_utc``.

Gaps
    Daily grid = weekdays (Mon-Fri). A weekday without a print is forward-filled from the last print if that print
    is at most ``MAX_FFILL_DAYS`` = 3 weekdays old (``quality = "ffill"``, ``source_date`` = the print used);
    longer gaps and everything before the first print stay NaN (``quality = "missing"``). No backward fill, no
    constants, no substitute series. Conflicting duplicate prints of one day are rejected (NaN), weekend prints are
    dropped, EUA prints that disagree with ICAP by more than ``EUA_CROSSCHECK_REJECT`` (5 %) are rejected.

Storage
    ``data/fundamental/commodities/<key>_daily.parquet`` (gitignored, reproducible) + ``manifest.json`` (versioned:
    SHA-256 + content hash per file, raw-response SHA-256, coverage/quality report, cross-checks, library versions).
    Raw responses are cached under ``raw/`` (gitignored): reruns and ``--verify`` need no network.

Schema (index ``date``: naive weekday, the trading day of the settlement)
    price_eur          float64  EUR per ``unit`` (NaN if missing)
    quality            str      "ok" | "ffill" | "missing"
    source_date        datetime64 (naive)  trading day of the settlement used (NaT if missing)
    available_from_utc datetime64[UTC]     grid day + availability time (CET/CEST) - point-in-time
    currency, unit, key str
    (coal only) price_native_usd, eurusd, eurusd_date

Usage::

    python3 -m src.data.commodity_fetcher              # fetch all, 2014-01-01 → 2026-09-25, write parquet + manifest
    python3 -m src.data.commodity_fetcher --verify     # checksums + schema of the stored files, offline
    python3 -m src.data.commodity_fetcher --refresh    # ignore the raw cache

    from src.data.commodity_fetcher import load_commodity, commodity_asof
    ttf = load_commodity("ttf")
    fuel = commodity_asof(ttf, gate_closure_utc)        # latest settlement strictly before each decision time
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
import pandas as pd
import requests

from src.config import DATA_DIR

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Constants and registry
# ---------------------------------------------------------------------------------------------------------------------
MARKET_TZ: Final[str] = "Europe/Brussels"            # CET/CEST, identical to the SDAC schedule of entsoe_fetcher
DEFAULT_FIRST_DAY: Final[str] = "2014-01-01"
DEFAULT_LAST_DAY: Final[str] = "2026-09-25"
MAX_FFILL_DAYS: Final[int] = 3                        # task rule: forward fill at most 3 trading days
EUA_CROSSCHECK_REJECT: Final[float] = 0.05            # |SendeCO2 / ICAP − 1| above → print rejected
ICAP_FX_TOLERANCE: Final[float] = 0.03                # ICAP USD/EUR element vs ECB rate
COMMODITY_DIR: Final[Path] = DATA_DIR / "fundamental" / "commodities"
RAW_DIR_NAME: Final[str] = "raw"
MANIFEST_NAME: Final[str] = "manifest.json"
MANIFEST_SCHEMA_VERSION: Final[int] = 1

QUALITY_OK: Final[str] = "ok"
QUALITY_FFILL: Final[str] = "ffill"
QUALITY_MISSING: Final[str] = "missing"
QUALITY_LEVELS: Final[frozenset[str]] = frozenset({QUALITY_OK, QUALITY_FFILL, QUALITY_MISSING})
FRAME_COLUMNS: Final[tuple[str, ...]] = ("price_eur", "quality", "source_date", "available_from_utc", "currency",
                                         "unit", "key")

SENDECO2_URL: Final[str] = "https://www.sendeco2.com/site_sendeco/service/download-csv.php"
ECB_URL: Final[str] = "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A"
ICAP_URL: Final[str] = "https://allowancepriceexplorer.icapcarbonaction.com/api/systems"
ICAP_EU_SYSTEMS: Final[tuple[int, ...]] = (33, 34)    # EU ETS until 2018 / from 2019 (secondary market)
HTTP_TIMEOUT_S: Final[float] = 60.0
USER_AGENT: Final[str] = "energy-relative-value-bot/research (commodity_fetcher)"


class CommodityDataError(ValueError):
    """A commodity frame or raw response violates the data contract."""


class CurrencyError(CommodityDataError):
    """A source did not deliver the registered currency / unit."""


class CommodityFetchError(RuntimeError):
    """Transport failure after all retries."""


@dataclass(frozen=True, slots=True)
class CommoditySource:
    """Registered daily series.

    Attributes:
        key: Series key (file name, column prefix).
        provider: ``yahoo`` | ``sendeco2`` | ``ecb`` | ``icap``.
        symbol: Provider symbol (Yahoo ticker, ECB key, ICAP system ids).
        native_currency: Currency the provider quotes in (checked).
        unit: Unit of the stored EUR price.
        available_local: Wall-clock time (CET/CEST) from which the settlement of a trading day is known.
        plausible_eur: Soft plausibility band of the EUR price (warning only; the gas crisis is real data).
        description: Human-readable description for reports.
    """

    key: str
    provider: str
    symbol: str
    native_currency: str
    unit: str
    available_local: str
    plausible_eur: tuple[float, float]
    description: str


SOURCES: Final[dict[str, CommoditySource]] = {
    "ttf": CommoditySource("ttf", "yahoo", "TTF=F", "EUR", "EUR/MWh", "18:00", (1.0, 400.0),
                           "Dutch TTF Natural Gas front-month future (NYMEX TTF, ICE Endex settlement)"),
    "eua": CommoditySource("eua", "sendeco2", "EUA", "EUR", "EUR/t", "18:00", (2.0, 150.0),
                           "EU Allowance daily price (SendeCO2)"),
    "coal": CommoditySource("coal", "yahoo", "MTF=F", "USD", "EUR/t", "20:30", (20.0, 600.0),
                            "Coal API2 CIF ARA front-month future (NYMEX MTF), USD → EUR via ECB reference rate"),
    "eurusd": CommoditySource("eurusd", "ecb", "EXR.D.USD.EUR.SP00.A", "USD", "USD per EUR", "16:00", (0.8, 1.7),
                              "ECB euro reference rate USD/EUR (14:15 CET fixing)"),
    "eua_icap": CommoditySource("eua_icap", "icap", "33,34", "EUR", "EUR/t", "18:00", (2.0, 150.0),
                                "ICAP Allowance Price Explorer, EU ETS secondary market (verification only)"),
}
SPREAD_INPUTS: Final[tuple[str, ...]] = ("ttf", "eua", "coal")


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
class HttpSession(Protocol):
    """Subset of ``requests.Session`` used here (injectable for tests)."""

    def get(self, url: str, **kwargs: Any) -> requests.Response: ...


class YahooHistory(Protocol):
    """Callable returning (daily history with ``Close``, metadata dict) for a Yahoo symbol (injectable for tests)."""

    def __call__(self, symbol: str, first_day: str, last_day: str) -> tuple[pd.DataFrame, dict[str, Any]]: ...


def http_get_text(url: str, *, params: Mapping[str, Any] | None = None, session: HttpSession | None = None,
                  attempts: int = 4, backoff_s: float = 2.0) -> str:
    """GET with retries (timeouts, connection errors, HTTP 429/5xx); other 4xx fail immediately.

    Raises:
        CommodityFetchError: after the last attempt or on a non-retryable status.
    """
    sess = session if session is not None else requests.Session()
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            response = sess.get(url, params=params, timeout=HTTP_TIMEOUT_S, headers={"User-Agent": USER_AGENT})
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 200:
                return response.text
            last_error = f"HTTP {response.status_code}"
            if response.status_code not in (429, 500, 502, 503, 504):
                raise CommodityFetchError(f"{url}: {last_error} (nicht wiederholbar)")
        if attempt < attempts:
            wait = backoff_s * 2 ** (attempt - 1)
            logger.warning("%s: %s - Versuch %d/%d, warte %.0f s", url, last_error, attempt, attempts, wait)
            time.sleep(wait)
    raise CommodityFetchError(f"{url}: {last_error} nach {attempts} Versuchen")


def yahoo_history(symbol: str, first_day: str, last_day: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Daily Yahoo history (unadjusted) + metadata via yfinance, with retries on rate limits.

    Raises:
        CommodityFetchError: empty answer after all attempts.
    """
    import yfinance as yf  # local import: optional at test time

    end = (pd.Timestamp(last_day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    last_error = "leere Antwort"
    for attempt in range(1, 5):
        ticker = yf.Ticker(symbol)
        try:
            hist = ticker.history(start=first_day, end=end, interval="1d", auto_adjust=False, actions=False)
            meta = dict(ticker.history_metadata or {})
        except (requests.RequestException, KeyError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            hist, meta = pd.DataFrame(), {}
        if not hist.empty:
            return hist, meta
        if attempt < 4:
            time.sleep(5.0 * attempt)
    raise CommodityFetchError(f"Yahoo {symbol}: {last_error}")


# ---------------------------------------------------------------------------------------------------------------------
# Parsers (pure, offline-testable)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Prints:
    """Raw settlement prints of one source: ``values`` indexed by naive trading day (unique, sorted, weekdays)."""

    values: pd.Series
    report: dict[str, Any]


def _clean_prints(raw: pd.Series, what: str) -> Prints:
    """Drop weekend prints, reject conflicting duplicates (NaN), drop non-finite / non-positive values."""
    s = raw.copy()
    s.index = pd.DatetimeIndex(s.index).as_unit("ns").normalize()
    s = s.sort_index(kind="stable")
    weekend = s.index.dayofweek >= 5
    dup_groups = s.groupby(level=0).agg(["nunique", "size"])
    conflicting = dup_groups.index[(dup_groups["nunique"] > 1)]
    exact_dups = int((dup_groups["size"] > 1).sum() - len(conflicting))
    s = s[~weekend]
    s = s[~s.index.duplicated(keep="first")]
    s.loc[s.index.isin(conflicting)] = np.nan          # conflicting duplicate → rejected day (gap), never a guess
    invalid = s.notna() & ~(np.isfinite(s) & (s > 0))
    non_positive = invalid
    s = s[~invalid]
    report = {"prints_raw": int(len(raw)), "weekend_dropped": int(weekend.sum()),
              "duplicate_days_identical": exact_dups,
              "duplicate_days_conflicting": [str(d.date()) for d in conflicting],
              "non_positive_dropped": int(non_positive.sum())}
    if s.dropna().empty:
        raise CommodityDataError(f"{what}: keine gültigen Kurse.")
    return Prints(values=s.astype(float).rename(what), report=report)


def yahoo_prints(hist: pd.DataFrame, meta: Mapping[str, Any], source: CommoditySource) -> Prints:
    """Close prints of a Yahoo daily history, stamped with the exchange-local trading date.

    Raises:
        CurrencyError: the metadata currency differs from the registered currency (e.g. a USD ETF instead of EUR).
    """
    currency = meta.get("currency")
    if currency != source.native_currency:
        raise CurrencyError(f"{source.symbol}: Währung {currency!r}, registriert {source.native_currency!r}.")
    if "Close" not in hist.columns or hist.empty:
        raise CommodityDataError(f"{source.symbol}: Historie ohne Close-Spalte.")
    idx = pd.DatetimeIndex(hist.index)
    exchange_tz = meta.get("exchangeTimezoneName")
    if idx.tz is not None:
        idx = idx.tz_convert(exchange_tz) if exchange_tz else idx
        idx = idx.tz_localize(None)
    s = pd.Series(hist["Close"].to_numpy(dtype=float), index=idx.normalize())
    prints = _clean_prints(s, source.key)
    prints.report.update({"currency": currency, "exchange": meta.get("exchangeName"),
                          "exchange_tz": exchange_tz, "instrument": meta.get("shortName")})
    return prints


def parse_sendeco2_csv(text: str) -> pd.Series:
    """Parse one SendeCO2 yearly CSV (``Fecha;EUA;CER;SPREAD``, dd-mm-YYYY, decimal point or comma) → EUA €/t.

    Raises:
        CommodityDataError: unexpected header or unparsable rows.
    """
    frame = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
    if list(frame.columns[:2]) != ["Fecha", "EUA"]:
        raise CommodityDataError(f"SendeCO2: unerwarteter Kopf {list(frame.columns)}.")
    frame = frame.dropna(subset=["Fecha", "EUA"])
    try:
        days = pd.to_datetime(frame["Fecha"].str.strip(), format="%d-%m-%Y")
        values = frame["EUA"].str.strip().str.replace(",", ".", regex=False).astype(float)
    except ValueError as exc:
        raise CommodityDataError(f"SendeCO2: nicht lesbare Zeile ({exc}).") from exc
    return pd.Series(values.to_numpy(), index=pd.DatetimeIndex(days), name="eua")


def parse_ecb_csv(text: str) -> pd.Series:
    """Parse ECB SDW ``csvdata`` of EXR.D.USD.EUR.SP00.A → USD per EUR by date.

    Raises:
        CurrencyError: the series is not USD per EUR.
    """
    frame = pd.read_csv(io.StringIO(text), dtype={"OBS_VALUE": float})
    if not {"TIME_PERIOD", "OBS_VALUE", "CURRENCY", "CURRENCY_DENOM"} <= set(frame.columns):
        raise CommodityDataError("ECB: unerwartete Spalten.")
    if set(frame["CURRENCY"]) != {"USD"} or set(frame["CURRENCY_DENOM"]) != {"EUR"}:
        raise CurrencyError("ECB: Reihe ist nicht USD je EUR.")
    frame = frame.dropna(subset=["OBS_VALUE"])
    return pd.Series(frame["OBS_VALUE"].to_numpy(), index=pd.to_datetime(frame["TIME_PERIOD"]), name="eurusd")


def parse_icap_eua(payload: Sequence[Mapping[str, Any]], eurusd: pd.Series | None = None) -> tuple[pd.Series, dict[str, Any]]:
    """EU ETS secondary-market EUR prices from the ICAP systems payload (systems 33 and 34).

    Each observation is ``[USD, EUR, …]``. If ``eurusd`` is given, the implied USD/EUR of every observation is
    compared with the ECB rate of that day (as-of ≤ 3 weekdays) - the explicit check that element 1 is EUR.

    Raises:
        CurrencyError: a system is not quoted in EUR or the implied FX deviates by more than ``ICAP_FX_TOLERANCE``.
    """
    parts: list[pd.Series] = []
    for system in payload:
        if int(system.get("id", -1)) not in ICAP_EU_SYSTEMS:
            continue
        if list(system.get("currency", []))[:1] != ["EUR"]:
            raise CurrencyError(f"ICAP System {system.get('id')}: Währung {system.get('currency')}.")
        secondary = system.get("values", {}).get("secondary", {})
        data = {pd.Timestamp(day): (float(v[0]), float(v[1])) for day, v in secondary.items()
                if isinstance(v, list) and len(v) >= 2 and v[1] is not None and v[0] is not None}
        frame = pd.DataFrame.from_dict(data, orient="index", columns=["usd", "eur"]).sort_index()
        parts.append(frame)
    if not parts:
        raise CommodityDataError("ICAP: EU-ETS-Systeme 33/34 fehlen.")
    frame = pd.concat(parts).sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    report: dict[str, Any] = {"observations": int(len(frame))}
    if eurusd is not None and len(frame):
        fx = eurusd.sort_index()
        fx_at = fx.reindex(frame.index, method="ffill", limit=3)
        implied = frame["usd"] / frame["eur"]
        ok = fx_at.notna() & frame["eur"].gt(0)
        dev = (implied[ok] / fx_at[ok] - 1.0).abs()
        report.update({"fx_checked": int(ok.sum()), "fx_median_abs_dev": float(dev.median()),
                       "fx_max_abs_dev": float(dev.max())})
        if float(dev.median()) > ICAP_FX_TOLERANCE:
            raise CurrencyError(f"ICAP: impliziter USD/EUR weicht im Median um {dev.median():.1%} vom EZB-Kurs ab - "
                                "Element 1 ist nicht EUR.")
    return frame["eur"].rename("eua_icap"), report


# ---------------------------------------------------------------------------------------------------------------------
# Daily frame: weekday grid, ffill ≤ 3, availability
# ---------------------------------------------------------------------------------------------------------------------
def available_from_utc(days: pd.DatetimeIndex, local_time: str) -> pd.DatetimeIndex:
    """``days`` + wall-clock ``local_time`` in CET/CEST → UTC (DST-aware)."""
    hours, minutes = (int(p) for p in local_time.split(":"))
    local = pd.DatetimeIndex(days).as_unit("ns").normalize() + pd.Timedelta(hours=hours, minutes=minutes)
    return local.tz_localize(MARKET_TZ).tz_convert("UTC")


def build_daily_frame(prints: pd.Series, source: CommoditySource, first_day: str = DEFAULT_FIRST_DAY,
                      last_day: str = DEFAULT_LAST_DAY, max_ffill: int = MAX_FFILL_DAYS) -> pd.DataFrame:
    """Weekday grid ``[first_day, last_day]`` with prints, causal forward fill of ≤ ``max_ffill`` weekdays.

    A NaN print (rejected day) is a gap like a missing day. The fill value is the last valid print; its
    ``source_date`` is kept so the age of every value is auditable.
    """
    grid = pd.bdate_range(first_day, last_day, name="date").as_unit("ns")
    values = prints.dropna()
    values = values[(values.index >= grid[0] - pd.Timedelta(days=14)) & (values.index <= grid[-1])]
    position = pd.Series(np.arange(len(grid)), index=grid)
    on_grid = values.reindex(grid)
    src = pd.Series(pd.NaT, index=grid, dtype="datetime64[ns]")
    src[on_grid.notna()] = grid[on_grid.notna().to_numpy()]
    # prints before the grid start may seed the first days (still causal: they are older)
    before = values[values.index < grid[0]]
    seed_value = float(before.iloc[-1]) if len(before) else np.nan
    seed_date = before.index[-1] if len(before) else pd.NaT
    filled_value = on_grid.ffill()
    filled_src = src.ffill()
    if len(before):
        head = filled_value.isna()
        filled_value[head] = seed_value
        filled_src[head] = seed_date
    src_pos = pd.Series(np.searchsorted(grid.to_numpy(), filled_src.to_numpy()), index=grid).astype(float)
    src_pos[filled_src.isna()] = np.nan
    # age in weekdays between the print used and the grid day (seed prints: count weekdays explicitly)
    age = position - src_pos
    if len(before) and pd.notna(seed_date):
        seed_age = np.busday_count(np.datetime64(seed_date.date()), grid.to_numpy().astype("datetime64[D]"))
        is_seed = filled_src == seed_date
        age[is_seed] = seed_age[is_seed.to_numpy()]
    quality = np.where(on_grid.notna(), QUALITY_OK,
                       np.where(filled_value.notna() & (age <= max_ffill), QUALITY_FFILL, QUALITY_MISSING))
    price = np.where(quality == QUALITY_MISSING, np.nan, filled_value.to_numpy())
    source_date = filled_src.where(quality != QUALITY_MISSING)
    frame = pd.DataFrame({
        "price_eur": price.astype(float),
        "quality": pd.Series(quality, index=grid).astype(str),
        "source_date": pd.DatetimeIndex(source_date).as_unit("ns"),
        "available_from_utc": available_from_utc(grid, source.available_local),
        "currency": "EUR",
        "unit": source.unit,
        "key": source.key,
    }, index=grid)
    frame.index.name = "date"
    return frame


def convert_usd_to_eur(usd: pd.Series, eurusd: pd.Series, max_fx_age: int = MAX_FFILL_DAYS) -> pd.DataFrame:
    """USD prints → EUR with the ECB USD/EUR of the same day (or the last fixing ≤ ``max_fx_age`` weekdays before).

    Returns:
        Frame by print date with ``price_native_usd``, ``eurusd``, ``eurusd_date``, ``price_eur`` (NaN if no rate).
    """
    fx = eurusd.dropna().sort_index()
    fx_dates = pd.Series(fx.index, index=fx.index)
    usd = usd.dropna().sort_index()
    rate = fx.reindex(usd.index, method="ffill")
    rate_date = fx_dates.reindex(usd.index, method="ffill")
    age = pd.Series(np.busday_count(rate_date.fillna(usd.index.to_series()).to_numpy().astype("datetime64[D]"),
                                    usd.index.to_numpy().astype("datetime64[D]")), index=usd.index)
    stale = rate.isna() | (age > max_fx_age)
    rate[stale] = np.nan
    rate_date[stale] = pd.NaT
    return pd.DataFrame({"price_native_usd": usd, "eurusd": rate, "eurusd_date": rate_date,
                         "price_eur": usd / rate})


# ---------------------------------------------------------------------------------------------------------------------
# Validation and as-of access
# ---------------------------------------------------------------------------------------------------------------------
def validate_commodity_frame(frame: pd.DataFrame, source: CommoditySource,
                             max_ffill: int = MAX_FFILL_DAYS) -> dict[str, Any]:
    """Hard checks (``CommodityDataError``) + soft report.

    Hard: columns, weekday index unique/sorted/naive, currency EUR, quality flags consistent with NaN, ffill value
    equal to the price of its ``source_date`` and not older than ``max_ffill`` weekdays, ``source_date`` ≤ date,
    ``available_from_utc`` = date + availability time, positive prices.
    Soft: plausibility band, longest run of identical prints, coverage.
    """
    if missing := set(FRAME_COLUMNS) - set(frame.columns):
        raise CommodityDataError(f"{source.key}: Spalten fehlen {sorted(missing)}.")
    idx = pd.DatetimeIndex(frame.index)
    if idx.tz is not None or not idx.is_monotonic_increasing or idx.has_duplicates:
        raise CommodityDataError(f"{source.key}: Index muss naiv, eindeutig und aufsteigend sein.")
    if (idx.dayofweek >= 5).any():
        raise CommodityDataError(f"{source.key}: Wochenendtage im Raster.")
    if set(frame["currency"].unique()) != {"EUR"}:
        raise CurrencyError(f"{source.key}: gespeicherte Währung {set(frame['currency'].unique())} ≠ EUR.")
    if not set(frame["quality"].unique()) <= QUALITY_LEVELS:
        raise CommodityDataError(f"{source.key}: unbekannte Qualitätsflags.")
    price = frame["price_eur"]
    missing_mask = frame["quality"] == QUALITY_MISSING
    if price[missing_mask].notna().any() or price[~missing_mask].isna().any():
        raise CommodityDataError(f"{source.key}: Qualitätsflag und NaN inkonsistent.")
    if (price.dropna() <= 0).any():
        raise CommodityDataError(f"{source.key}: nicht-positive Preise.")
    src = pd.DatetimeIndex(frame["source_date"])
    has_src = ~missing_mask.to_numpy()
    if pd.isna(src[has_src]).any():
        raise CommodityDataError(f"{source.key}: Wert ohne source_date.")
    ok_mask = (frame["quality"] == QUALITY_OK).to_numpy()
    if not (src[ok_mask] == idx[ok_mask]).all():
        raise CommodityDataError(f"{source.key}: ok-Zeile mit fremdem source_date.")
    if (src[has_src] > idx[has_src]).any():
        raise CommodityDataError(f"{source.key}: Look-Ahead - Wert aus einem späteren Handelstag.")
    ages = np.busday_count(src[has_src].to_numpy().astype("datetime64[D]"), idx[has_src].to_numpy().astype("datetime64[D]"))
    if (ages > max_ffill).any():
        raise CommodityDataError(f"{source.key}: Forward-Fill älter als {max_ffill} Handelstage.")
    ffill_mask = (frame["quality"] == QUALITY_FFILL).to_numpy()
    if ffill_mask.any():
        by_date = price[ok_mask]
        by_date.index = idx[ok_mask]
        ref = by_date.reindex(src[ffill_mask]).to_numpy()
        inside = ~np.isnan(ref)  # seeds before the grid start have no ok row inside the frame
        if not np.allclose(price.to_numpy()[ffill_mask][inside], ref[inside], rtol=0, atol=1e-9):
            raise CommodityDataError(f"{source.key}: Fill-Wert ≠ Kurs des source_date.")
    expected = available_from_utc(idx, source.available_local)
    if not (pd.DatetimeIndex(frame["available_from_utc"]) == expected).all():
        raise CommodityDataError(f"{source.key}: available_from_utc ≠ Handelstag {source.available_local} CET/CEST.")
    valid = price.dropna()
    lo, hi = source.plausible_eur
    ok_prints = price[ok_mask]
    runs = (ok_prints.diff() != 0).cumsum()
    longest_identical = int(ok_prints.groupby(runs).size().max()) if len(ok_prints) else 0
    first_valid = valid.index.min() if len(valid) else None
    after_start = frame.loc[frame.index >= first_valid] if first_valid is not None else frame.iloc[0:0]
    return {
        "rows": int(len(frame)), "first_valid": str(first_valid.date()) if first_valid is not None else None,
        "last_valid": str(valid.index.max().date()) if len(valid) else None,
        "ok": int(ok_mask.sum()), "ffill": int(ffill_mask.sum()), "missing": int(missing_mask.sum()),
        "missing_after_first_valid": int((after_start["quality"] == QUALITY_MISSING).sum()),
        "min": float(valid.min()) if len(valid) else None, "max": float(valid.max()) if len(valid) else None,
        "date_min": str(valid.idxmin().date()) if len(valid) else None,
        "date_max": str(valid.idxmax().date()) if len(valid) else None,
        "outside_plausible_band": int(((valid < lo) | (valid > hi)).sum()),
        "longest_identical_print_run": longest_identical,
    }


def commodity_asof(frame: pd.DataFrame, decision_utc: pd.DatetimeIndex | pd.Series,
                   prefix: str | None = None) -> pd.DataFrame:
    """Latest daily value whose ``available_from_utc`` lies **strictly before** each decision time.

    Args:
        frame: Validated daily frame of :func:`load_commodity` / :func:`build_daily_frame`.
        decision_utc: Decision times (tz-aware UTC), any order, duplicates allowed.
        prefix: Column prefix of the result (default: the frame's key).

    Returns:
        Frame aligned 1:1 with ``decision_utc`` (same order, RangeIndex) with ``<p>_price``, ``<p>_date`` (grid day of
        the value), ``<p>_source_date``, ``<p>_quality``, ``<p>_available_from_utc``. A missing grid value stays NaN -
        the join never reaches further back than the last grid day (the ≤ 3-day fill already happened on the grid).
    """
    key = prefix or str(frame["key"].iloc[0])
    times = pd.DatetimeIndex(pd.to_datetime(decision_utc, utc=True)).as_unit("ns")
    left = pd.DataFrame({"t": times, "order": np.arange(len(times))}).sort_values("t", kind="stable")
    right = pd.DataFrame({
        "avail": pd.DatetimeIndex(frame["available_from_utc"]).as_unit("ns"),
        f"{key}_price": frame["price_eur"].to_numpy(),
        f"{key}_date": pd.DatetimeIndex(frame.index).as_unit("ns"),
        f"{key}_source_date": pd.DatetimeIndex(frame["source_date"]).as_unit("ns"),
        f"{key}_quality": frame["quality"].to_numpy(),
        f"{key}_available_from_utc": pd.DatetimeIndex(frame["available_from_utc"]).as_unit("ns"),
    }).sort_values("avail", kind="stable")
    merged = pd.merge_asof(left, right, left_on="t", right_on="avail", allow_exact_matches=False, direction="backward")
    merged = merged.sort_values("order").drop(columns=["t", "order", "avail"]).reset_index(drop=True)
    return merged


# ---------------------------------------------------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def content_sha256(frame: pd.DataFrame) -> str:
    """Hash of the values (independent of parquet encoding)."""
    hashed = pd.util.hash_pandas_object(frame.reset_index(), index=False).to_numpy()
    return _sha256_bytes(hashed.tobytes())


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def commodity_file(key: str, directory: Path = COMMODITY_DIR) -> Path:
    """Parquet path of a series."""
    return directory / f"{key}_daily.parquet"


def read_manifest(directory: Path = COMMODITY_DIR) -> dict[str, Any]:
    """Manifest of the stored series (``CommodityDataError`` if absent)."""
    path = directory / MANIFEST_NAME
    if not path.exists():
        raise CommodityDataError(f"{path} fehlt - `python3 -m src.data.commodity_fetcher` ausführen.")
    return json.loads(path.read_text(encoding="utf-8"))


def save_frame(frame: pd.DataFrame, path: Path) -> str:
    """Write parquet atomically, return its SHA-256."""
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=True)
    data = buffer.getvalue()
    _atomic_write_bytes(path, data)
    return _sha256_bytes(data)


def load_commodity(key: str, *, directory: Path = COMMODITY_DIR, as_of: object | None = None,
                   verify_checksum: bool = True) -> pd.DataFrame:
    """Load + validate a stored daily series; ``as_of`` keeps rows with ``available_from_utc`` ≤ as_of (UTC).

    Raises:
        CommodityDataError: unknown key, checksum mismatch or contract violation.
    """
    if key not in SOURCES:
        raise CommodityDataError(f"Unbekannte Reihe {key!r}.")
    path = commodity_file(key, directory)
    manifest = read_manifest(directory)
    entry = manifest.get("series", {}).get(key)
    if entry is None or not path.exists():
        raise CommodityDataError(f"{key}: nicht gespeichert.")
    if verify_checksum and _sha256_file(path) != entry["sha256"]:
        raise CommodityDataError(f"{key}: SHA-256 stimmt nicht mit dem Manifest überein.")
    frame = pd.read_parquet(path)
    validate_commodity_frame(frame, SOURCES[key])
    if as_of is not None:
        cut = pd.Timestamp(as_of)
        cut = cut.tz_localize("UTC") if cut.tz is None else cut.tz_convert("UTC")
        frame = frame[frame["available_from_utc"] <= cut]
    return frame


# ---------------------------------------------------------------------------------------------------------------------
# Fetch orchestration
# ---------------------------------------------------------------------------------------------------------------------
class RawCache:
    """Raw provider answers under ``<directory>/raw/`` (text), with SHA-256 bookkeeping."""

    def __init__(self, directory: Path | None, refresh: bool = False) -> None:
        self.directory = directory
        self.refresh = refresh
        self.hashes: dict[str, str] = {}

    def get(self, name: str, producer: Callable[[], str]) -> str:
        """Cached text of ``name`` or the producer's answer (then cached)."""
        path = self.directory / name if self.directory is not None else None
        if path is not None and path.exists() and not self.refresh:
            text = path.read_text(encoding="utf-8")
        else:
            text = producer()
            if path is not None:
                _atomic_write_bytes(path, text.encode("utf-8"))
        self.hashes[name] = _sha256_bytes(text.encode("utf-8"))
        return text


def _yahoo_raw(symbol: str, first_day: str, last_day: str, history: YahooHistory) -> str:
    hist, meta = history(symbol, first_day, last_day)
    frame = hist.copy()
    frame.index = pd.DatetimeIndex(frame.index).tz_convert("UTC") if pd.DatetimeIndex(frame.index).tz is not None \
        else pd.DatetimeIndex(frame.index)
    keep = {k: meta.get(k) for k in ("currency", "exchangeName", "fullExchangeName", "instrumentType",
                                     "exchangeTimezoneName", "shortName", "symbol")}
    return json.dumps({"meta": keep, "history": json.loads(frame.to_json(orient="split", date_format="iso"))})


def _yahoo_from_raw(text: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    payload = json.loads(text)
    split = payload["history"]
    hist = pd.DataFrame(split["data"], columns=split["columns"], index=pd.to_datetime(split["index"], utc=True))
    return hist, payload["meta"]


@dataclass(frozen=True, slots=True)
class CommodityDataset:
    """Built frames + report of one fetch run."""

    frames: dict[str, pd.DataFrame]
    report: dict[str, Any]


def eua_crosscheck(eua: pd.Series, icap: pd.Series, reject: float = EUA_CROSSCHECK_REJECT,
                   first_day: str | None = None) -> tuple[pd.Series, dict[str, Any]]:
    """Compare SendeCO2 with ICAP (same day, from ``first_day``); prints deviating by more than ``reject`` → NaN.

    Raises:
        CurrencyError: median |Δ| above 2 % (wrong currency, unit or a shifted date).
    """
    both = pd.concat([eua.rename("sendeco2"), icap.rename("icap")], axis=1, sort=True).dropna()
    if first_day is not None:
        both = both[both.index >= pd.Timestamp(first_day)]
    rel = both["sendeco2"] / both["icap"] - 1.0
    bad = rel.index[rel.abs() > reject]
    shifted = {str(k): float((eua.shift(k).reindex(both.index) / both["icap"] - 1).abs().median()) for k in (-1, 0, 1)}
    by_year = rel.abs().groupby(rel.index.year).median()
    report = {"overlap_days": int(len(both)), "median_abs_rel": float(rel.abs().median()),
              "p95_abs_rel": float(rel.abs().quantile(0.95)), "max_abs_rel": float(rel.abs().max()),
              "median_rel_by_year": {str(y): round(float(v), 5) for y, v in by_year.items()},
              "median_abs_rel_by_shift": shifted,
              "rejected": {str(d.date()): [float(both.loc[d, "sendeco2"]), float(both.loc[d, "icap"])] for d in bad},
              "icap_last_day": str(icap.index.max().date()) if len(icap) else None}
    if report["median_abs_rel"] > 0.02:
        raise CurrencyError(f"EUA: SendeCO2 weicht im Median um {report['median_abs_rel']:.1%} von ICAP (EUR) ab.")
    cleaned = eua.copy()
    cleaned.loc[cleaned.index.isin(bad)] = np.nan
    return cleaned, report


def fetch_all(first_day: str = DEFAULT_FIRST_DAY, last_day: str = DEFAULT_LAST_DAY, *,
              directory: Path | None = COMMODITY_DIR, refresh: bool = False, session: HttpSession | None = None,
              history: YahooHistory = yahoo_history) -> CommodityDataset:
    """Fetch every registered source, run currency/cross checks, build the daily EUR frames.

    Args:
        directory: Storage directory (raw cache in ``<directory>/raw``); ``None`` = no cache.
        session, history: Injectable transports (tests).
    """
    cache = RawCache(directory / RAW_DIR_NAME if directory is not None else None, refresh)
    fetch_first = (pd.Timestamp(first_day) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    report: dict[str, Any] = {"first_day": first_day, "last_day": last_day, "sources": {}}

    # ECB USD/EUR
    ecb_text = cache.get("ecb_usd_eur.csv", lambda: http_get_text(
        ECB_URL, params={"startPeriod": fetch_first, "endPeriod": last_day, "format": "csvdata"}, session=session))
    eurusd_prints = _clean_prints(parse_ecb_csv(ecb_text), "eurusd")

    # EUA: SendeCO2 (primary) + ICAP (verification)
    years = range(pd.Timestamp(fetch_first).year, pd.Timestamp(last_day).year + 1)
    eua_raw = pd.concat([parse_sendeco2_csv(cache.get(f"sendeco2_eua_{y}.csv", lambda y=y: http_get_text(
        SENDECO2_URL, params={"year": y}, session=session))) for y in years])
    eua_prints = _clean_prints(eua_raw, "eua")
    icap_text = cache.get("icap_systems.json", lambda: http_get_text(ICAP_URL, session=session))
    icap_series, icap_report = parse_icap_eua(json.loads(icap_text), eurusd_prints.values)
    icap_prints = _clean_prints(icap_series, "eua_icap")
    eua_checked, cross = eua_crosscheck(eua_prints.values, icap_prints.values, first_day=first_day)

    # Yahoo futures
    ttf_hist, ttf_meta = _yahoo_from_raw(cache.get("yahoo_TTF=F.json", lambda: _yahoo_raw(
        "TTF=F", fetch_first, last_day, history)))
    ttf_prints = yahoo_prints(ttf_hist, ttf_meta, SOURCES["ttf"])
    coal_hist, coal_meta = _yahoo_from_raw(cache.get("yahoo_MTF=F.json", lambda: _yahoo_raw(
        "MTF=F", fetch_first, last_day, history)))
    coal_prints = yahoo_prints(coal_hist, coal_meta, SOURCES["coal"])
    coal_eur = convert_usd_to_eur(coal_prints.values.dropna(), eurusd_prints.values.dropna())

    frames = {
        "ttf": build_daily_frame(ttf_prints.values, SOURCES["ttf"], first_day, last_day),
        "eua": build_daily_frame(eua_checked, SOURCES["eua"], first_day, last_day),
        "eurusd": build_daily_frame(eurusd_prints.values, SOURCES["eurusd"], first_day, last_day),
        "eua_icap": build_daily_frame(icap_prints.values, SOURCES["eua_icap"], first_day, last_day),
    }
    coal_frame = build_daily_frame(coal_eur["price_eur"], SOURCES["coal"], first_day, last_day)
    native = coal_eur.reindex(pd.DatetimeIndex(coal_frame["source_date"]))
    coal_frame["price_native_usd"] = native["price_native_usd"].to_numpy()
    coal_frame["eurusd"] = native["eurusd"].to_numpy()
    coal_frame["eurusd_date"] = pd.DatetimeIndex(native["eurusd_date"]).as_unit("ns")
    frames["coal"] = coal_frame
    # the ECB rate is a USD quote per EUR, stored as "currency EUR" only in the sense of the base currency
    frames["eurusd"]["unit"] = SOURCES["eurusd"].unit

    report["sources"] = {
        "ttf": ttf_prints.report, "eua": {**eua_prints.report, "crosscheck_icap": cross},
        "eua_icap": {**icap_prints.report, **icap_report}, "eurusd": eurusd_prints.report,
        "coal": {**coal_prints.report, "fx_missing_prints": int(coal_eur["price_eur"].isna().sum())},
    }
    report["raw_sha256"] = dict(sorted(cache.hashes.items()))
    return CommodityDataset(frames=frames, report=report)


def _library_versions() -> dict[str, str]:
    import pyarrow
    versions = {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__,
                "requests": requests.__version__}
    try:
        import yfinance
        versions["yfinance"] = yfinance.__version__
    except ImportError:  # optional in tests
        versions["yfinance"] = "n/a"
    return versions


def store_dataset(dataset: CommodityDataset, directory: Path = COMMODITY_DIR) -> dict[str, Any]:
    """Validate, write parquet files and the manifest; return the manifest."""
    series: dict[str, Any] = {}
    for key, frame in sorted(dataset.frames.items()):
        source = SOURCES[key]
        quality = validate_commodity_frame(frame, source)
        path = commodity_file(key, directory)
        sha = save_frame(frame, path)
        series[key] = {"file": path.name, "sha256": sha, "content_sha256": content_sha256(frame),
                       "provider": source.provider, "symbol": source.symbol, "native_currency": source.native_currency,
                       "unit": source.unit, "available_local": source.available_local,
                       "description": source.description, "quality": quality,
                       "role": "verification" if key == "eua_icap" else ("fx" if key == "eurusd" else "spread_input")}
    manifest = {"schema_version": MANIFEST_SCHEMA_VERSION,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "max_ffill_days": MAX_FFILL_DAYS, "market_tz": MARKET_TZ, "series": series,
                "fetch_report": dataset.report, "libraries": _library_versions()}
    _atomic_write_bytes(directory / MANIFEST_NAME,
                        (json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
    return manifest


def run_verify(directory: Path = COMMODITY_DIR) -> int:
    """Checksums + schema of every stored series; exit code 0 if all pass."""
    manifest = read_manifest(directory)
    failures = 0
    for key in manifest["series"]:
        try:
            frame = load_commodity(key, directory=directory)
        except CommodityDataError as exc:
            failures += 1
            print(f"FEHLER {key}: {exc}")
            continue
        print(f"ok  {key:9s} {len(frame):5d} Tage  {manifest['series'][key]['quality']}")
    return 1 if failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EUR-Tagespreise TTF / EUA / Kohle (API2) / USD-EUR")
    parser.add_argument("--first-day", default=DEFAULT_FIRST_DAY)
    parser.add_argument("--last-day", default=DEFAULT_LAST_DAY)
    parser.add_argument("--dir", type=Path, default=COMMODITY_DIR)
    parser.add_argument("--refresh", action="store_true", help="Rohantworten neu laden")
    parser.add_argument("--verify", action="store_true", help="nur gespeicherte Dateien prüfen (offline)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.verify:
        return run_verify(args.dir)
    try:
        dataset = fetch_all(args.first_day, args.last_day, directory=args.dir, refresh=args.refresh)
        manifest = store_dataset(dataset, args.dir)
    except (CommodityDataError, CommodityFetchError) as exc:
        logger.error("Abbruch: %s", exc)
        return 2
    for key, entry in manifest["series"].items():
        q = entry["quality"]
        print(f"{key:9s} {q['first_valid']} → {q['last_valid']}  ok {q['ok']:5d} ffill {q['ffill']:3d} "
              f"missing {q['missing']:5d}  min {q['min']:.2f} ({q['date_min']}) max {q['max']:.2f} ({q['date_max']})")
    cross = manifest["fetch_report"]["sources"]["eua"]["crosscheck_icap"]
    print(f"EUA vs ICAP: {cross['overlap_days']} Tage, Median |Δ| {cross['median_abs_rel']:.3%}, "
          f"abgelehnt {list(cross['rejected'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
