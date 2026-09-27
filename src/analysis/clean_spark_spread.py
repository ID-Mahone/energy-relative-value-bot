"""Clean Spark Spread (gas) and Clean Dark Spread (coal) per bidding zone - hourly and daily, strictly point-in-time.

Rebuilt from scratch on ``feature/fundamental-power-signals``. Replaces nothing yet: the live
``src/features/polars_spark_spread.py`` (η = 0.55, CO₂ term never supplied, TTF=F with New-York stamps) and the
quarantined legacy spreads are neither imported nor changed. Research layer only - no signal, no veto.

Formulas (EUR/MWh of electricity)
---------------------------------
    CSS = P_power − P_gas / η_gas − e_gas · P_CO₂          η_gas = 0.50,  e_gas = 0.375 t CO₂/MWh_el
    CDS = P_power − P_coal / η_coal − e_coal · P_CO₂       η_coal = 0.38, e_coal = 0.85 t CO₂/MWh_el

* P_power: SDAC day-ahead price of the zone (``entsoe_fetcher``), EUR/MWh_el.
* P_gas: TTF front-month settlement, EUR/MWh_th (``commodity_fetcher["ttf"]``).
* P_CO₂: EUA, EUR/t (``commodity_fetcher["eua"]``).
* P_coal: API2 CIF ARA, **EUR/t** after the ECB conversion; the formula needs EUR/MWh_th, so the price is divided by
  the API2 contract energy content 6 000 kcal/kg NAR = 25.1208 GJ/t = 6.978 MWh_th/t (``COAL_MWH_TH_PER_TONNE``).
  Without this conversion the fuel term would be ≈ 7× too large (a unit error, not a parameter choice).
* e_coal = 0.85 t/MWh_el ≈ 0.341 t/MWh_th / 0.38 (hard coal ≈ 94.6 t CO₂/TJ) - consistent with η_coal.

Causal timing (Zero Look-Ahead)
-------------------------------
The spread of delivery hour h of day D is what a generator could lock in at the SDAC gate closure D−1 12:00
CET/CEST: day-ahead price of h (auction D−1) minus fuel and carbon costs **as known at the gate closure**, i.e. the
settlement of the last trading day *before* D−1 (settlements are known from 18:00, ``commodity_fetcher``). For the
auction on day T (13:00) this is at most the close of T−1 - the task rule. :func:`validate_margin_timing` checks every
row: fuel ``available_from_utc`` < ``gate_closure_utc`` and fuel trading day < auction day. Weekend and Monday
deliveries use the Friday (or Thursday) settlement. The fuel term is therefore constant within a delivery day.

Daily level: baseload = mean over all hours of the CET/CEST delivery day (23/24/25 h), only complete days (every
hour priced and every fuel input present); peak = hours 08:00-20:00 local. Missing inputs give NaN, never a default.

Ticker mapping (registered 2026-09-27 before any margin was laid against equities)
---------------------------------------------------------------------------------
``MARGIN_LINKS``: gas margin (CSS) - RWE, Engie, Enel, Iberdrola, Naturgy, Endesa; coal margin (CDS) - RWE, Fortum,
EVN; renewable / hydro capture (CSS of the home zone as the driver of captured prices, inframarginal rent when gas
sets the price) - Verbund, EDPR, ERG, Solaria; control group - the seven regulated grids (no direct margin exposure,
expected null). Zone = the ticker's primary zone of ``power_zone_mapping`` (unchanged).

Usage::

    from src.analysis.clean_spark_spread import load_commodities, hourly_margins, daily_margins
    commodities = load_commodities()
    hourly = hourly_margins(load_power_prices("DE_LU"), commodities)
    daily = daily_margins(hourly)
    python3 -m src.analysis.clean_spark_spread            # all zones → annual summary (stdout)
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.data.commodity_fetcher import (
    COMMODITY_DIR,
    MARKET_TZ,
    SPREAD_INPUTS,
    CommodityDataError,
    commodity_asof,
    load_commodity,
)
from src.data.entsoe_fetcher import POWER_PRICE_DIR, load_power_prices
from src.data.power_zone_mapping import DOWNLOAD_ZONES, assignment_for

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------------------------------------------------
ETA_GAS: Final[float] = 0.50
E_GAS_T_PER_MWH: Final[float] = 0.375
ETA_COAL: Final[float] = 0.38
E_COAL_T_PER_MWH: Final[float] = 0.85
KCAL_TO_KJ: Final[float] = 4.1868
COAL_API2_KCAL_PER_KG: Final[float] = 6000.0
COAL_MWH_TH_PER_TONNE: Final[float] = COAL_API2_KCAL_PER_KG * KCAL_TO_KJ * 1000.0 / 3.6e6  # 6.9780 MWh_th/t
PEAK_HOURS_LOCAL: Final[tuple[int, int]] = (8, 20)   # [08:00, 20:00) CET/CEST

MARGIN_CSS: Final[str] = "css"
MARGIN_CDS: Final[str] = "cds"
MARGINS: Final[tuple[str, ...]] = (MARGIN_CSS, MARGIN_CDS)

ROLE_GAS: Final[str] = "gas_generator"
ROLE_COAL: Final[str] = "coal_generator"
ROLE_RENEWABLE: Final[str] = "renewable_capture"
ROLE_CONTROL: Final[str] = "control_network"
ROLES: Final[tuple[str, ...]] = (ROLE_GAS, ROLE_COAL, ROLE_RENEWABLE, ROLE_CONTROL)


class MarginDataError(ValueError):
    """Inputs of the margin engine violate units, timing or completeness."""


@dataclass(frozen=True, slots=True)
class MarginParams:
    """Plant parameters of the spread formulas (task defaults)."""

    eta_gas: float = ETA_GAS
    e_gas: float = E_GAS_T_PER_MWH
    eta_coal: float = ETA_COAL
    e_coal: float = E_COAL_T_PER_MWH
    coal_mwh_th_per_tonne: float = COAL_MWH_TH_PER_TONNE

    def __post_init__(self) -> None:
        for name in ("eta_gas", "eta_coal"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} muss in (0, 1] liegen.")
        for name in ("e_gas", "e_coal", "coal_mwh_th_per_tonne"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} muss positiv sein.")


DEFAULT_PARAMS: Final[MarginParams] = MarginParams()


@dataclass(frozen=True, slots=True)
class MarginLink:
    """Registered ticker ↔ margin series link (series key = ``<margin>:<zone>``)."""

    ticker: str
    margin: str
    role: str
    rationale: str

    @property
    def zone(self) -> str:
        """Primary day-ahead zone of the ticker (``power_zone_mapping``)."""
        return assignment_for(self.ticker).zone

    @property
    def series(self) -> str:
        """Key of the margin series this ticker is tested against."""
        return f"{self.margin}:{self.zone}"


def _l(ticker: str, margin: str, role: str, rationale: str) -> MarginLink:
    return MarginLink(ticker, margin, role, rationale)


# Registered 2026-09-27 (task spec) before any margin series was compared with equity returns.
MARGIN_LINKS: Final[tuple[MarginLink, ...]] = (
    _l("RWE.DE", MARGIN_CSS, ROLE_GAS, "Vorgabe; große GuD-Flotte DE/NL/UK"),
    _l("ENGI.PA", MARGIN_CSS, ROLE_GAS, "Vorgabe; thermische Flotte FR/BE, Gasportfolio"),
    _l("ENEL.MI", MARGIN_CSS, ROLE_GAS, "Vorgabe; GuD Italien (Gas setzt in IT meist den Preis)"),
    _l("IBE.MC", MARGIN_CSS, ROLE_GAS, "Vorgabe; GuD Spanien"),
    _l("NTGY.MC", MARGIN_CSS, ROLE_GAS, "Vorgabe; GuD-Flotte Spanien, Gas-Exposure dominiert"),
    _l("ELE.MC", MARGIN_CSS, ROLE_GAS, "Vorgabe (Endesa); GuD Spanien"),
    _l("RWE.DE", MARGIN_CDS, ROLE_COAL, "Vorgabe; Braun-/Steinkohle DE (Braunkohle nur über den CO₂-Term abgebildet)"),
    _l("FORTUM.HE", MARGIN_CDS, ROLE_COAL, "Vorgabe; Kohle-KWK FI (bis Ausstieg), Uniper-Anteil 2018-2022"),
    _l("EVN.VI", MARGIN_CDS, ROLE_COAL, "Vorgabe; Kohle AT (Dürnrohr bis 2019), thermisch"),
    _l("VER.VI", MARGIN_CSS, ROLE_RENEWABLE, "Wasserkraft AT/DE: Capture-Preis steigt mit der Gas-Marge"),
    _l("EDPR.LS", MARGIN_CSS, ROLE_RENEWABLE, "Wind/Solar Iberien, Merchant-Anteil"),
    _l("ERG.MI", MARGIN_CSS, ROLE_RENEWABLE, "Wind Süditalien"),
    _l("SLR.MC", MARGIN_CSS, ROLE_RENEWABLE, "Solar Spanien, Merchant"),
    _l("TRN.MI", MARGIN_CSS, ROLE_CONTROL, "Strom-ÜNB IT, reguliert - Kontrolle (Nullhypothese)"),
    _l("SRG.MI", MARGIN_CSS, ROLE_CONTROL, "Gas-ÜNB IT, reguliert - Kontrolle"),
    _l("RED.MC", MARGIN_CSS, ROLE_CONTROL, "Strom-ÜNB ES, reguliert - Kontrolle"),
    _l("ENG.MC", MARGIN_CSS, ROLE_CONTROL, "Gas-ÜNB ES, reguliert - Kontrolle"),
    _l("ELI.BR", MARGIN_CSS, ROLE_CONTROL, "Strom-ÜNB BE, reguliert - Kontrolle"),
    _l("RENE.LS", MARGIN_CSS, ROLE_CONTROL, "Strom-/Gas-ÜNB PT, reguliert - Kontrolle"),
    _l("IG.MI", MARGIN_CSS, ROLE_CONTROL, "Gasverteilnetz IT, reguliert - Kontrolle"),
)


def _validate_links() -> None:
    seen: set[tuple[str, str]] = set()
    for link in MARGIN_LINKS:
        if link.margin not in MARGINS or link.role not in ROLES:
            raise ValueError(f"{link}: unbekannte Marge/Rolle.")
        if (link.ticker, link.margin) in seen:
            raise ValueError(f"{link.ticker}/{link.margin} doppelt registriert.")
        seen.add((link.ticker, link.margin))
        if link.zone not in DOWNLOAD_ZONES:
            raise ValueError(f"{link.ticker}: Zone {link.zone} ohne Preisdaten.")


_validate_links()


def link_table() -> pd.DataFrame:
    """One row per link: ticker, margin, role, zone, series (registry order)."""
    return pd.DataFrame([{"ticker": l.ticker, "margin": l.margin, "role": l.role, "zone": l.zone,
                          "series": l.series, "rationale": l.rationale} for l in MARGIN_LINKS])


def required_series() -> tuple[str, ...]:
    """Sorted margin series keys needed by ``MARGIN_LINKS``."""
    return tuple(sorted({link.series for link in MARGIN_LINKS}))


# ---------------------------------------------------------------------------------------------------------------------
# Formulas (pure)
# ---------------------------------------------------------------------------------------------------------------------
def clean_spark_spread(power_eur_mwh: Any, gas_eur_mwh_th: Any, co2_eur_t: Any,
                       params: MarginParams = DEFAULT_PARAMS) -> Any:
    """CSS = P_power − P_gas / η_gas − e_gas · P_CO₂ (EUR/MWh_el); NaN propagates."""
    return power_eur_mwh - gas_eur_mwh_th / params.eta_gas - params.e_gas * co2_eur_t


def clean_dark_spread(power_eur_mwh: Any, coal_eur_t: Any, co2_eur_t: Any, params: MarginParams = DEFAULT_PARAMS) -> Any:
    """CDS = P_power − (P_coal[EUR/t] / MWh_th-per-t) / η_coal − e_coal · P_CO₂ (EUR/MWh_el); NaN propagates."""
    coal_eur_mwh_th = coal_eur_t / params.coal_mwh_th_per_tonne
    return power_eur_mwh - coal_eur_mwh_th / params.eta_coal - params.e_coal * co2_eur_t


# ---------------------------------------------------------------------------------------------------------------------
# Hourly and daily margins
# ---------------------------------------------------------------------------------------------------------------------
def load_commodities(directory: Path = COMMODITY_DIR) -> dict[str, pd.DataFrame]:
    """Validated daily EUR series of every spread input (``ttf``, ``eua``, ``coal``)."""
    return {key: load_commodity(key, directory=directory) for key in SPREAD_INPUTS}


def _check_commodity_units(commodities: Mapping[str, pd.DataFrame]) -> None:
    expected = {"ttf": "EUR/MWh", "eua": "EUR/t", "coal": "EUR/t"}
    for key, unit in expected.items():
        if key not in commodities:
            raise MarginDataError(f"Rohstoffreihe {key!r} fehlt.")
        frame = commodities[key]
        if set(frame["currency"].unique()) != {"EUR"}:
            raise MarginDataError(f"{key}: Währung {set(frame['currency'].unique())} statt EUR.")
        if set(frame["unit"].unique()) != {unit}:
            raise MarginDataError(f"{key}: Einheit {set(frame['unit'].unique())} statt {unit}.")


def hourly_margins(prices: pd.DataFrame, commodities: Mapping[str, pd.DataFrame],
                   params: MarginParams = DEFAULT_PARAMS) -> pd.DataFrame:
    """Hourly CSS/CDS of one zone with the fuel inputs known at the gate closure of each delivery day.

    Args:
        prices: Hourly frame of ``entsoe_fetcher.load_power_prices`` (``price_eur_mwh``, ``delivery_day``,
            ``gate_closure_utc``, ``published_by_utc``, ``zone``).
        commodities: ``{"ttf", "eua", "coal"}`` daily frames of ``commodity_fetcher``.

    Returns:
        The price columns plus ``ttf_*``, ``eua_*``, ``coal_*`` (price, date, source_date, quality,
        available_from_utc), ``gas_cost``, ``carbon_cost_gas``, ``coal_cost``, ``carbon_cost_coal``, ``css``, ``cds``.

    Raises:
        MarginDataError: wrong units/currency or a fuel input not known before the gate closure.
    """
    required = {"price_eur_mwh", "delivery_day", "gate_closure_utc", "published_by_utc"}
    if missing := required - set(prices.columns):
        raise MarginDataError(f"Strompreis-Frame ohne {sorted(missing)}.")
    _check_commodity_units(commodities)
    out = prices[[c for c in ("price_eur_mwh", "quality", "zone", "delivery_day", "gate_closure_utc",
                              "published_by_utc") if c in prices.columns]].copy()
    gate = pd.DatetimeIndex(pd.to_datetime(out["gate_closure_utc"], utc=True))
    for key in ("ttf", "eua", "coal"):
        fuel = commodity_asof(commodities[key], gate)
        for column in fuel.columns:
            out[column] = fuel[column].to_numpy()
    p = out["price_eur_mwh"].to_numpy(dtype=float)
    gas = out["ttf_price"].to_numpy(dtype=float)
    co2 = out["eua_price"].to_numpy(dtype=float)
    coal = out["coal_price"].to_numpy(dtype=float)
    out["gas_cost"] = gas / params.eta_gas
    out["carbon_cost_gas"] = params.e_gas * co2
    out["coal_cost"] = coal / params.coal_mwh_th_per_tonne / params.eta_coal
    out["carbon_cost_coal"] = params.e_coal * co2
    out["css"] = clean_spark_spread(p, gas, co2, params)
    out["cds"] = clean_dark_spread(p, coal, co2, params)
    validate_margin_timing(out)
    return out


def validate_margin_timing(frame: pd.DataFrame) -> None:
    """Every fuel value was known before the gate closure and stems from a trading day before the auction day.

    Raises:
        MarginDataError: on the first violation (look-ahead).
    """
    gate = pd.DatetimeIndex(pd.to_datetime(frame["gate_closure_utc"], utc=True))
    auction_day = gate.tz_convert(MARKET_TZ).tz_localize(None).normalize()
    delivery = pd.DatetimeIndex(frame["delivery_day"]).normalize()
    if not ((delivery - auction_day) == pd.Timedelta(days=1)).all():
        raise MarginDataError("gate_closure_utc liegt nicht am Vortag des Liefertags.")
    for key in ("ttf", "eua", "coal"):
        price = frame[f"{key}_price"]
        has = price.notna().to_numpy()
        if not has.any():
            continue
        avail = pd.DatetimeIndex(pd.to_datetime(frame[f"{key}_available_from_utc"], utc=True))[has]
        if not (avail < gate[has]).all():
            raise MarginDataError(f"Look-Ahead: {key}-Kurs erst nach der Gate Closure bekannt.")
        src = pd.DatetimeIndex(frame[f"{key}_source_date"])[has]
        if not (src < auction_day[has]).all():
            raise MarginDataError(f"Look-Ahead: {key}-Kurs vom Auktionstag oder später.")


def daily_margins(hourly: pd.DataFrame, peak_hours: tuple[int, int] = PEAK_HOURS_LOCAL) -> pd.DataFrame:
    """Baseload/peak CSS and CDS per CET/CEST delivery day; complete days only.

    A day is complete for a margin if every hour of the (23/24/25 h) day has a power price and the fuel inputs of
    that margin are present. The fuel inputs must be identical for all hours of a day (one gate closure).

    Returns:
        Frame indexed by ``delivery_day`` with ``power_base``, ``css_base``, ``css_peak``, ``cds_base``,
        ``cds_peak``, fuel prices and dates, ``n_hours``, ``published_by_utc``, ``gate_closure_utc``.
    """
    day = pd.DatetimeIndex(hourly["delivery_day"]).as_unit("ns").normalize()
    local_hour = pd.DatetimeIndex(hourly.index).tz_convert(MARKET_TZ).hour
    is_peak = (local_hour >= peak_hours[0]) & (local_hour < peak_hours[1])
    g = hourly.groupby(day)
    for key in ("ttf", "eua", "coal"):
        if (g[f"{key}_price"].nunique(dropna=False) > 1).any():
            raise MarginDataError(f"{key}: Brennstoffkurs innerhalb eines Liefertags nicht konstant.")
    idx = pd.DatetimeIndex(g.size().index)
    expected = np.rint(((idx + pd.Timedelta(days=1)).tz_localize(MARKET_TZ) - idx.tz_localize(MARKET_TZ))
                       / pd.Timedelta(hours=1)).astype(int)
    n_hours = g.size().to_numpy()
    n_price = g["price_eur_mwh"].count().to_numpy()
    complete_power = (n_hours == expected) & (n_price == n_hours)
    out = pd.DataFrame(index=idx)
    out.index.name = "delivery_day"
    out["n_hours"] = n_hours
    out["power_complete"] = complete_power
    out["power_base"] = np.where(complete_power, g["price_eur_mwh"].mean().to_numpy(), np.nan)
    peak = hourly[is_peak].groupby(day[is_peak])["price_eur_mwh"].mean().reindex(idx).to_numpy()
    out["power_peak"] = np.where(complete_power, peak, np.nan)
    for key in ("ttf", "eua", "coal"):
        out[f"{key}_price"] = g[f"{key}_price"].first().to_numpy()
        out[f"{key}_date"] = pd.DatetimeIndex(g[f"{key}_date"].first()).as_unit("ns")
        out[f"{key}_quality"] = g[f"{key}_quality"].first().to_numpy()
    for margin in MARGINS:
        base = g[margin].mean().to_numpy()
        pk = hourly[is_peak].groupby(day[is_peak])[margin].mean().reindex(idx).to_numpy()
        valid = complete_power & (g[margin].count().to_numpy() == n_hours)
        out[f"{margin}_base"] = np.where(valid, base, np.nan)
        out[f"{margin}_peak"] = np.where(valid, pk, np.nan)
    out["published_by_utc"] = pd.DatetimeIndex(g["published_by_utc"].max()).as_unit("ns")
    out["gate_closure_utc"] = pd.DatetimeIndex(g["gate_closure_utc"].max()).as_unit("ns")
    if "zone" in hourly.columns:
        out["zone"] = g["zone"].first().to_numpy()
    return out


def zone_daily_margins(zones: Sequence[str] | None = None, *, power_dir: Path = POWER_PRICE_DIR,
                       commodity_dir: Path = COMMODITY_DIR, params: MarginParams = DEFAULT_PARAMS,
                       power: Mapping[str, pd.DataFrame] | None = None,
                       commodities: Mapping[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    """Daily margins per zone (default: every zone in ``MARGIN_LINKS``)."""
    zones = list(zones) if zones is not None else sorted({link.zone for link in MARGIN_LINKS})
    fuels = dict(commodities) if commodities is not None else load_commodities(commodity_dir)
    out: dict[str, pd.DataFrame] = {}
    for zone in zones:
        prices = power[zone] if power is not None else load_power_prices(zone, directory=power_dir)
        out[zone] = daily_margins(hourly_margins(prices, fuels, params))
    return out


def margin_series(daily: Mapping[str, pd.DataFrame], key: str, level: str = "base") -> pd.Series:
    """Daily series ``<margin>:<zone>`` (e.g. ``css:DE_LU``) of :func:`zone_daily_margins`."""
    margin, zone = key.split(":", 1)
    if margin not in MARGINS:
        raise MarginDataError(f"Unbekannte Marge {margin!r}.")
    return daily[zone][f"{margin}_{level}"].rename(key)


def annual_summary(daily: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean baseload power, CSS and CDS per zone and calendar year (complete days only) + day counts."""
    rows = []
    for zone, frame in sorted(daily.items()):
        by_year = frame.groupby(frame.index.year)
        for year, part in by_year:
            rows.append({"zone": zone, "year": int(year), "power_base": part["power_base"].mean(),
                         "css_base": part["css_base"].mean(), "cds_base": part["cds_base"].mean(),
                         "css_days": int(part["css_base"].notna().sum()), "cds_days": int(part["cds_base"].notna().sum()),
                         "css_positive_share": float((part["css_base"].dropna() > 0).mean())
                         if part["css_base"].notna().any() else np.nan})
    return pd.DataFrame(rows)


def params_dict(params: MarginParams = DEFAULT_PARAMS) -> dict[str, float]:
    """Plain dict of the plant parameters (reports)."""
    return {k: float(v) for k, v in asdict(params).items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean Spark / Dark Spread je Zone (Jahresmittel)")
    parser.add_argument("--zones", nargs="*", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        daily = zone_daily_margins(args.zones)
    except (MarginDataError, CommodityDataError) as exc:
        logger.error("Abbruch: %s", exc)
        return 2
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(annual_summary(daily).round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
