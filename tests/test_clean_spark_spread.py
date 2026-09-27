"""Commodity fetcher, Clean Spark / Dark Spread engine and margin lead-lag study.

Offline and synthetic only: no network, no stored commodity or power file and no equity snapshot is read, so the
suite never touches the real margin ↔ equity relation (the study specification is frozen before the first real run).
Covers currency/units, the look-ahead protection (task rule: auction T 13:00 → at most the close of T−1) and the
mathematical correctness of the formulas.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.analysis import clean_spark_spread as css
from src.analysis import css_lead_lag_analysis as study
from src.data import commodity_fetcher as cf
from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.entsoe_fetcher import delivery_window_utc, publication_schedule

FROZEN_SPEC_SHA256 = "1fd913df3a5108dc4009a8aa89f2ec3c6fdaff5447f6b96dbc4f4e141d23efc7"  # registered 2026-09-27


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic builders
# ---------------------------------------------------------------------------------------------------------------------
def prints(values: dict[str, float]) -> pd.Series:
    return pd.Series(list(values.values()), index=pd.DatetimeIndex(list(values)), dtype=float)


def ramp_prints(first: str, last: str, start: float = 10.0, step: float = 1.0) -> pd.Series:
    days = pd.bdate_range(first, last)
    return pd.Series(start + step * np.arange(len(days)), index=days, dtype=float)


def commodity_frames(first: str, last: str, *, gas: pd.Series | None = None, eua: pd.Series | None = None,
                     coal: pd.Series | None = None) -> dict[str, pd.DataFrame]:
    """Validated daily frames of the three spread inputs (defaults: distinct value per trading day)."""
    lo = (pd.Timestamp(first) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    series = {"ttf": gas if gas is not None else ramp_prints(lo, last, 20.0, 0.01),
              "eua": eua if eua is not None else ramp_prints(lo, last, 30.0, 0.001),
              "coal": coal if coal is not None else ramp_prints(lo, last, 70.0, 0.02)}
    frames = {}
    for key, values in series.items():
        frame = cf.build_daily_frame(values, cf.SOURCES[key], first, last)
        cf.validate_commodity_frame(frame, cf.SOURCES[key])
        frames[key] = frame
    return frames


def hourly_prices(first_day: str, last_day: str, daily: Callable[[pd.Timestamp], float] | float = 60.0,
                  zone: str = "DE_LU", hourly_shape: bool = False) -> pd.DataFrame:
    start, end = delivery_window_utc(first_day, last_day)
    index = pd.date_range(start, end, freq="1h", inclusive="left", tz="UTC")
    frame = publication_schedule(index)
    base = frame["delivery_day"].map(daily) if callable(daily) else pd.Series(float(daily), index=index)
    shape = (index.hour.to_numpy() - 11.5) if hourly_shape else 0.0
    frame["price_eur_mwh"] = base.to_numpy(dtype=float) + shape
    frame["quality"] = "ok"
    frame["zone"] = zone
    return frame


class FakeResponse:
    def __init__(self, text: str, status: int = 200) -> None:
        self.text = text
        self.status_code = status


class FakeSession:
    """Routes the three HTTP sources to synthetic payloads; counts calls."""

    def __init__(self, sendeco2: dict[int, str], ecb: str, icap: str) -> None:
        self.sendeco2, self.ecb, self.icap = sendeco2, ecb, icap
        self.calls: list[str] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append(url)
        if url == cf.SENDECO2_URL:
            year = int(kwargs["params"]["year"])
            return FakeResponse(self.sendeco2.get(year, "Fecha;EUA;CER;SPREAD (EUA - CER)\n"))
        if url == cf.ECB_URL:
            return FakeResponse(self.ecb)
        if url == cf.ICAP_URL:
            return FakeResponse(self.icap)
        return FakeResponse("", 404)


def sendeco2_text(values: pd.Series, comma: bool = False) -> str:
    lines = ["Fecha;EUA;CER;SPREAD (EUA - CER)"]
    for day, v in values.items():
        s = f"{v:.2f}".replace(".", ",") if comma else f"{v:.2f}"
        lines.append(f"{day:%d-%m-%Y};{s};0.00;\"{s.replace('.', ',')}\"")
    return "\n".join(lines) + "\n"


def ecb_text(rates: pd.Series) -> str:
    lines = ["KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE"]
    lines += [f"EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,{d:%Y-%m-%d},{v}" for d, v in rates.items()]
    return "\n".join(lines) + "\n"


def icap_payload(eur: pd.Series, fx: float, swap: bool = False, currency: str = "EUR") -> list[dict[str, Any]]:
    values = {f"{d:%Y-%m-%d}": ([v, v * fx, v * fx] if swap else [v * fx, v, v]) for d, v in eur.items()}
    return [{"id": 34, "name": "European Union Emissions Trading System (from 2019)", "currency": [currency, "€"],
             "values": {"primary": {}, "secondary": values, "revenue": {}}}]


def yahoo_hist(values: pd.Series, tz: str = "America/New_York") -> pd.DataFrame:
    idx = pd.DatetimeIndex(values.index).tz_localize(tz)
    return pd.DataFrame({"Open": values.to_numpy(), "Close": values.to_numpy(), "Volume": 0}, index=idx)


# ---------------------------------------------------------------------------------------------------------------------
# 1. Commodity fetcher: currency, parsing, gaps, timing
# ---------------------------------------------------------------------------------------------------------------------
def test_registry_currencies_and_units() -> None:
    assert cf.SOURCES["ttf"].native_currency == "EUR" and cf.SOURCES["ttf"].unit == "EUR/MWh"
    assert cf.SOURCES["eua"].native_currency == "EUR" and cf.SOURCES["eua"].unit == "EUR/t"
    assert cf.SOURCES["coal"].native_currency == "USD" and cf.SOURCES["coal"].unit == "EUR/t"
    symbols = {s.symbol for s in cf.SOURCES.values()}
    assert not symbols & {"KRBN", "CFI.F", "ECF=F"}, "USD-ETF / falsche EUA-Proxys dürfen nicht registriert sein"
    assert cf.SPREAD_INPUTS == ("ttf", "eua", "coal")


def test_yahoo_currency_mismatch_is_rejected() -> None:
    hist = yahoo_hist(ramp_prints("2020-01-06", "2020-01-10"))
    with pytest.raises(cf.CurrencyError):
        cf.yahoo_prints(hist, {"currency": "USD", "exchangeTimezoneName": "America/New_York"}, cf.SOURCES["ttf"])
    with pytest.raises(cf.CurrencyError):  # a USD coal quote labelled EUR must not slip through either
        cf.yahoo_prints(hist, {"currency": "EUR", "exchangeTimezoneName": "America/New_York"}, cf.SOURCES["coal"])
    ok = cf.yahoo_prints(hist, {"currency": "EUR", "exchangeTimezoneName": "America/New_York"}, cf.SOURCES["ttf"])
    # New-York midnight stamps map to the same trading date (no shift to the previous UTC day)
    assert list(ok.values.index) == list(pd.bdate_range("2020-01-06", "2020-01-10"))


def test_sendeco2_parser_accepts_point_and_comma_and_checks_header() -> None:
    values = prints({"2019-03-04": 21.37, "2019-03-05": 22.10})
    for comma in (False, True):
        parsed = cf.parse_sendeco2_csv(sendeco2_text(values, comma))
        assert parsed.round(2).tolist() == [21.37, 22.10]
        assert list(parsed.index) == list(values.index)
    with pytest.raises(cf.CommodityDataError):
        cf.parse_sendeco2_csv("Date;Price\n04-03-2019;21.37\n")


def test_clean_prints_rejects_conflicting_duplicates_and_weekends() -> None:
    raw = pd.Series([10.0, 11.0, 12.0, 12.0, 13.0, 9.0, 99.0],
                    index=pd.DatetimeIndex(["2021-06-07", "2021-06-08", "2021-06-09", "2021-06-09",
                                            "2021-06-10", "2021-06-12", "2021-06-08"]))
    out = cf._clean_prints(raw, "eua")
    assert np.isnan(out.values.loc["2021-06-08"])          # 11 vs 99 → rejected, not guessed
    assert out.values.loc["2021-06-09"] == 12.0            # identical duplicate kept once
    assert pd.Timestamp("2021-06-12") not in out.values.index  # Saturday dropped
    assert out.report["duplicate_days_conflicting"] == ["2021-06-08"]


def test_forward_fill_is_causal_and_capped_at_three_trading_days() -> None:
    p = prints({"2021-03-01": 10.0, "2021-03-02": 11.0,            # then 3 weekdays without print → ffill
                "2021-03-08": 20.0,                                  # then 4 weekdays without print → 4th missing
                "2021-03-15": 30.0})
    frame = cf.build_daily_frame(p, cf.SOURCES["ttf"], "2021-02-24", "2021-03-16")
    q = frame["quality"]
    assert (q.loc["2021-02-24":"2021-02-26"] == "missing").all()   # no backward fill before the first print
    assert q.loc["2021-03-03":"2021-03-05"].eq("ffill").all()
    assert frame.loc["2021-03-05", "price_eur"] == 11.0
    assert frame.loc["2021-03-05", "source_date"] == pd.Timestamp("2021-03-02")
    assert q.loc["2021-03-09":"2021-03-11"].eq("ffill").all() and q.loc["2021-03-12"] == "missing"
    assert np.isnan(frame.loc["2021-03-12", "price_eur"])
    assert frame.loc["2021-03-15", "quality"] == "ok"
    cf.validate_commodity_frame(frame, cf.SOURCES["ttf"])


def test_availability_is_18_cet_dst_aware() -> None:
    frame = cf.build_daily_frame(ramp_prints("2021-01-04", "2021-07-09"), cf.SOURCES["eua"], "2021-01-04", "2021-07-09")
    assert frame.loc["2021-01-05", "available_from_utc"] == pd.Timestamp("2021-01-05 17:00", tz="UTC")  # CET
    assert frame.loc["2021-07-06", "available_from_utc"] == pd.Timestamp("2021-07-06 16:00", tz="UTC")  # CEST
    coal = cf.build_daily_frame(ramp_prints("2021-01-04", "2021-01-08"), cf.SOURCES["coal"], "2021-01-04", "2021-01-08")
    assert coal.loc["2021-01-05", "available_from_utc"] == pd.Timestamp("2021-01-05 19:30", tz="UTC")


def test_usd_coal_converted_with_same_day_ecb_rate() -> None:
    usd = prints({"2022-03-07": 400.0, "2022-03-08": 438.35, "2022-03-14": 300.0})
    fx = prints({"2022-03-07": 1.0892, "2022-03-08": 1.0903})
    out = cf.convert_usd_to_eur(usd, fx)
    assert out.loc["2022-03-08", "price_eur"] == pytest.approx(438.35 / 1.0903)
    assert out.loc["2022-03-08", "eurusd_date"] == pd.Timestamp("2022-03-08")
    assert np.isnan(out.loc["2022-03-14", "price_eur"])   # last fixing 4 weekdays old → no conversion


def test_icap_element_order_is_verified_against_ecb() -> None:
    eur = ramp_prints("2020-01-06", "2020-03-31", 24.0, 0.05)
    fx = pd.Series(1.11, index=eur.index)
    series, report = cf.parse_icap_eua(icap_payload(eur, 1.11), fx)
    assert np.allclose(series.to_numpy(), eur.to_numpy())
    assert report["fx_median_abs_dev"] < 1e-9
    with pytest.raises(cf.CurrencyError):
        cf.parse_icap_eua(icap_payload(eur, 1.11, swap=True), fx)
    with pytest.raises(cf.CurrencyError):
        cf.parse_icap_eua(icap_payload(eur, 1.11, currency="USD"), fx)


def test_eua_crosscheck_rejects_outliers_and_usd_series() -> None:
    icap = ramp_prints("2020-01-06", "2020-06-30", 20.0, 0.05)
    eua = icap * 1.002
    eua.iloc[40] = eua.iloc[40] * 0.90
    cleaned, report = cf.eua_crosscheck(eua, icap)
    assert np.isnan(cleaned.iloc[40]) and list(report["rejected"]) == [str(eua.index[40].date())]
    assert cleaned.drop(cleaned.index[40]).notna().all()
    with pytest.raises(cf.CurrencyError):
        cf.eua_crosscheck(icap * 1.12, icap)   # a USD-quoted EUA (×1.12) is caught


def test_validation_catches_look_ahead_stale_fill_and_currency() -> None:
    frame = cf.build_daily_frame(ramp_prints("2021-01-04", "2021-01-29"), cf.SOURCES["ttf"], "2021-01-04", "2021-01-29")
    bad = frame.copy()
    bad.loc["2021-01-12", "source_date"] = pd.Timestamp("2021-01-13")
    bad.loc["2021-01-12", "quality"] = "ffill"
    with pytest.raises(cf.CommodityDataError):
        cf.validate_commodity_frame(bad, cf.SOURCES["ttf"])
    stale = frame.copy()
    stale.loc["2021-01-15", "quality"] = "ffill"
    stale.loc["2021-01-15", "source_date"] = pd.Timestamp("2021-01-08")
    stale.loc["2021-01-15", "price_eur"] = frame.loc["2021-01-08", "price_eur"]
    with pytest.raises(cf.CommodityDataError, match="älter"):
        cf.validate_commodity_frame(stale, cf.SOURCES["ttf"])
    with pytest.raises(cf.CurrencyError):
        cf.validate_commodity_frame(frame.assign(currency="USD"), cf.SOURCES["ttf"])
    shifted = frame.copy()
    shifted["available_from_utc"] = shifted["available_from_utc"] - pd.Timedelta(hours=6)
    with pytest.raises(cf.CommodityDataError, match="available_from_utc"):
        cf.validate_commodity_frame(shifted, cf.SOURCES["ttf"])


def test_asof_join_is_strict_and_uses_previous_trading_day() -> None:
    frame = cf.build_daily_frame(ramp_prints("2021-03-01", "2021-03-19"), cf.SOURCES["ttf"], "2021-03-01", "2021-03-19")
    times = pd.DatetimeIndex([
        pd.Timestamp("2021-03-10 12:00", tz="Europe/Brussels"),   # Wed gate closure → Tue close
        pd.Timestamp("2021-03-10 18:00", tz="Europe/Brussels"),   # exactly at availability → still Tue (strict)
        pd.Timestamp("2021-03-10 18:01", tz="Europe/Brussels"),   # → Wed
        pd.Timestamp("2021-03-15 12:00", tz="Europe/Brussels"),   # Monday → Friday
        pd.Timestamp("2021-03-14 12:00", tz="Europe/Brussels"),   # Sunday (weekend delivery) → Friday
    ]).tz_convert("UTC")
    out = cf.commodity_asof(frame, times)
    assert out["ttf_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2021-03-09", "2021-03-09", "2021-03-10", "2021-03-12", "2021-03-12"]
    assert (pd.DatetimeIndex(out["ttf_available_from_utc"]) < times).all()


def _fake_sources(first: str, last: str) -> tuple[FakeSession, Callable[..., Any]]:
    days = pd.bdate_range(pd.Timestamp(first) - pd.Timedelta(days=14), last)
    eua = pd.Series(25.0 + 0.01 * np.arange(len(days)), index=days)
    fx = pd.Series(1.12, index=days)
    session = FakeSession({y: sendeco2_text(eua[eua.index.year == y]) for y in range(days[0].year, days[-1].year + 1)},
                          ecb_text(fx), json.dumps(icap_payload(eua * 1.001, 1.12)))

    def history(symbol: str, first_day: str, last_day: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        values = pd.Series(18.0 if symbol == "TTF=F" else 90.0, index=days) + 0.02 * np.arange(len(days))
        currency = "EUR" if symbol == "TTF=F" else "USD"
        return yahoo_hist(values), {"currency": currency, "exchangeTimezoneName": "America/New_York",
                                    "exchangeName": "NYM", "shortName": symbol}
    return session, history


def test_fetch_store_load_roundtrip_with_raw_cache(tmp_path: Path) -> None:
    session, history = _fake_sources("2020-01-01", "2020-03-31")
    dataset = cf.fetch_all("2020-01-01", "2020-03-31", directory=tmp_path, session=session, history=history)
    manifest = cf.store_dataset(dataset, tmp_path)
    assert set(manifest["series"]) == {"ttf", "eua", "coal", "eurusd", "eua_icap"}
    coal = cf.load_commodity("coal", directory=tmp_path)
    ok = coal[coal["quality"] == "ok"]
    assert np.allclose(ok["price_eur"], ok["price_native_usd"] / 1.12)
    assert set(coal["currency"]) == {"EUR"} and set(coal["unit"]) == {"EUR/t"}
    assert cf.run_verify(tmp_path) == 0
    calls = len(session.calls)   # second run is served from the raw cache (no HTTP call)
    cf.fetch_all("2020-01-01", "2020-03-31", directory=tmp_path, session=session, history=history)
    assert len(session.calls) == calls
    path = cf.commodity_file("ttf", tmp_path)   # tampering is detected
    frame = pd.read_parquet(path)
    frame.iloc[5, 0] += 1.0
    frame.to_parquet(path)
    with pytest.raises(cf.CommodityDataError, match="SHA-256"):
        cf.load_commodity("ttf", directory=tmp_path)
    cut = pd.Timestamp("2020-02-03 12:00", tz="Europe/Brussels")   # point-in-time load (Monday noon → Friday)
    eua = cf.load_commodity("eua", directory=tmp_path, as_of=cut)
    assert eua.index.max() == pd.Timestamp("2020-01-31")


# ---------------------------------------------------------------------------------------------------------------------
# 2. Spread engine: formulas, units, timing
# ---------------------------------------------------------------------------------------------------------------------
def test_formulas_match_hand_calculation() -> None:
    assert css.COAL_MWH_TH_PER_TONNE == pytest.approx(6.978, abs=1e-3)
    assert css.clean_spark_spread(100.0, 40.0, 80.0) == pytest.approx(-10.0)          # 100 − 80 − 30
    coal_mwh = 100.0 / (6000 * 4.1868 * 1000 / 3.6e6)
    assert css.clean_dark_spread(100.0, 100.0, 80.0) == pytest.approx(100 - coal_mwh / 0.38 - 0.85 * 80)
    assert css.clean_dark_spread(100.0, 100.0, 80.0) == pytest.approx(-5.7127, abs=1e-3)
    arr = css.clean_spark_spread(np.array([50.0, np.nan]), np.array([20.0, 20.0]), np.array([10.0, 10.0]))
    assert arr[0] == pytest.approx(50 - 40 - 3.75) and np.isnan(arr[1])
    p = css.MarginParams(eta_gas=0.55, e_gas=0.35)
    assert css.clean_spark_spread(80.0, 30.0, 60.0, p) == pytest.approx(80 - 30 / 0.55 - 0.35 * 60)
    with pytest.raises(ValueError):
        css.MarginParams(eta_gas=1.2)


def test_task_mapping_of_margins_to_tickers() -> None:
    table = css.link_table()
    gas = set(table.loc[table["role"] == css.ROLE_GAS, "ticker"])
    coal = set(table.loc[table["role"] == css.ROLE_COAL, "ticker"])
    assert gas == {"RWE.DE", "ENGI.PA", "ENEL.MI", "IBE.MC", "NTGY.MC", "ELE.MC"}
    assert coal == {"RWE.DE", "FORTUM.HE", "EVN.VI"}
    assert set(table.loc[table["role"] == css.ROLE_COAL, "margin"]) == {"cds"}
    assert set(table.loc[table["role"] != css.ROLE_COAL, "margin"]) == {"css"}
    assert set(table["ticker"]) <= {m.ticker for m in EU_UTILITY_UNIVERSE}
    assert table.loc[table["ticker"] == "RWE.DE", "series"].tolist() == ["css:DE_LU", "cds:DE_LU"]


def test_hourly_margins_use_fuel_known_before_gate_closure() -> None:
    fuels = commodity_frames("2021-03-01", "2021-03-31")
    daily = css.daily_margins(css.hourly_margins(hourly_prices("2021-03-08", "2021-03-21", 70.0), fuels))
    expected_fuel_day = {           # delivery day → trading day of the settlement used
        "2021-03-09": "2021-03-05",   # Tue: auction Mon 12:00 → Fri close
        "2021-03-10": "2021-03-08",   # Wed: auction Tue → Mon close
        "2021-03-13": "2021-03-11",   # Sat: auction Fri → Thu close
        "2021-03-14": "2021-03-12",   # Sun: auction Sat → Fri close
        "2021-03-15": "2021-03-12",   # Mon: auction Sun → Fri close
    }
    for delivery, fuel_day in expected_fuel_day.items():
        for key in ("ttf", "eua", "coal"):
            assert daily.loc[delivery, f"{key}_date"] == pd.Timestamp(fuel_day), (delivery, key)
    row = daily.loc["2021-03-10"]
    assert row["css_base"] == pytest.approx(70 - row["ttf_price"] / 0.5 - 0.375 * row["eua_price"])
    assert row["cds_base"] == pytest.approx(70 - row["coal_price"] / css.COAL_MWH_TH_PER_TONNE / 0.38
                                            - 0.85 * row["eua_price"])


def test_margins_do_not_change_when_future_fuel_prices_change() -> None:
    base = commodity_frames("2021-03-01", "2021-03-31")
    prices = hourly_prices("2021-03-08", "2021-03-26", lambda d: 50.0 + d.day, hourly_shape=True)
    ref = css.daily_margins(css.hourly_margins(prices, base))
    cut = pd.Timestamp("2021-03-16")   # auction day of delivery 2021-03-17
    shocked = {}
    for key, frame in base.items():
        f = frame.copy()
        f.loc[f.index >= cut, "price_eur"] *= 5.0
        shocked[key] = f
    out = css.daily_margins(css.hourly_margins(prices, shocked))
    cols = ["css_base", "cds_base", "css_peak", "cds_peak"]
    pd.testing.assert_frame_equal(ref.loc[:"2021-03-17", cols], out.loc[:"2021-03-17", cols])
    assert not np.allclose(ref.loc["2021-03-18":, "css_base"], out.loc["2021-03-18":, "css_base"])


def test_units_and_currency_are_enforced() -> None:
    fuels = commodity_frames("2021-03-01", "2021-03-31")
    prices = hourly_prices("2021-03-08", "2021-03-10")
    for key, column, value in (("ttf", "currency", "USD"), ("coal", "unit", "USD/t"), ("eua", "unit", "EUR/MWh")):
        broken = {k: v.copy() for k, v in fuels.items()}
        broken[key][column] = value
        with pytest.raises(css.MarginDataError):
            css.hourly_margins(prices, broken)
    with pytest.raises(css.MarginDataError):
        css.hourly_margins(prices, {k: v for k, v in fuels.items() if k != "eua"})


def test_timing_validator_flags_fuel_from_the_auction_day() -> None:
    fuels = commodity_frames("2021-03-01", "2021-03-31")
    hourly = css.hourly_margins(hourly_prices("2021-03-08", "2021-03-10"), fuels)
    leaked = hourly.copy()
    leaked["ttf_available_from_utc"] = leaked["gate_closure_utc"]
    with pytest.raises(css.MarginDataError, match="Look-Ahead"):
        css.validate_margin_timing(leaked)
    leaked = hourly.copy()
    auction = pd.DatetimeIndex(leaked["gate_closure_utc"]).tz_convert("Europe/Brussels").tz_localize(None).normalize()
    leaked["eua_source_date"] = auction
    with pytest.raises(css.MarginDataError, match="Look-Ahead"):
        css.validate_margin_timing(leaked)


def test_daily_margins_complete_days_only_and_dst() -> None:
    fuels = commodity_frames("2021-03-15", "2021-04-09")
    prices = hourly_prices("2021-03-27", "2021-03-29", 60.0, hourly_shape=True)   # 28 March = 23-hour day
    prices.loc[prices.index[5], "price_eur_mwh"] = np.nan                         # 27 March incomplete
    daily = css.daily_margins(css.hourly_margins(prices, fuels))
    assert daily.loc["2021-03-28", "n_hours"] == 23 and bool(daily.loc["2021-03-28", "power_complete"])
    assert np.isnan(daily.loc["2021-03-27", "css_base"]) and np.isnan(daily.loc["2021-03-27", "power_base"])
    one_day = prices[prices["delivery_day"] == pd.Timestamp("2021-03-29")]
    assert daily.loc["2021-03-29", "power_base"] == pytest.approx(one_day["price_eur_mwh"].mean())
    local = one_day.index.tz_convert("Europe/Brussels").hour
    peak = one_day.loc[(local >= 8) & (local < 20), "price_eur_mwh"].mean()
    assert daily.loc["2021-03-29", "power_peak"] == pytest.approx(peak)
    r = daily.loc["2021-03-29"]
    assert r["css_base"] == pytest.approx(r["power_base"] - r["ttf_price"] / 0.5 - 0.375 * r["eua_price"])
    no_gas = {k: v.copy() for k, v in fuels.items()}   # missing gas → CSS NaN, CDS still defined (no default price)
    no_gas["ttf"]["price_eur"] = np.nan
    no_gas["ttf"]["quality"] = "missing"
    no_gas["ttf"]["source_date"] = pd.NaT
    d2 = css.daily_margins(css.hourly_margins(prices, no_gas))
    assert d2["css_base"].isna().all() and d2.loc["2021-03-29", "cds_base"] == pytest.approx(r["cds_base"])


# ---------------------------------------------------------------------------------------------------------------------
# 3. Margin study: specification, causal signal, events, statistics
# ---------------------------------------------------------------------------------------------------------------------
def test_study_specification_is_frozen() -> None:
    assert study.SPEC.sha256() == FROZEN_SPEC_SHA256, "Spezifikation geändert: neue Registrierung nötig"
    assert study.SPEC.hypothesis_lags == (1, 2, 3)
    assert (study.SPEC.event_upper_q, study.SPEC.event_lower_q) == (0.80, 0.20)
    assert study.SPEC.margin_params == css.DEFAULT_PARAMS


def _daily_for(first: str, last: str, level: Callable[[pd.Timestamp], float], zone: str = "DE_LU") -> pd.DataFrame:
    fuels = commodity_frames(first, last)
    return css.daily_margins(css.hourly_margins(hourly_prices(first, last, level, zone), fuels))


def test_signal_is_causal_and_skips_fridays() -> None:
    rng = np.random.default_rng(3)
    shocks = dict(zip(pd.date_range("2021-01-01", "2021-12-31"), rng.normal(0, 8, 365)))
    daily = _daily_for("2021-01-04", "2021-12-31", lambda d: 80.0 + shocks[d])
    grid = pd.bdate_range("2021-01-04", "2021-12-30").as_unit("ns")
    sig = study.build_margin_signal(daily, "css:DE_LU", grid)
    assert (sig.index.dayofweek < 4).all()                             # Mon-Thu only (Friday → Monday is 3 days)
    has = sig["fuel_last_date"].notna()
    assert (pd.DatetimeIndex(sig.loc[has, "fuel_last_date"]) < sig.index[has]).all()
    day = sig.index[60]
    target = sig.loc[day, "target_day"]
    prior = daily["css_base"].reindex(grid)
    window = prior[prior.index < target].iloc[-20:]
    assert sig.loc[day, "z20"] == pytest.approx((daily.loc[target, "css_base"] - window.mean()) / window.std(ddof=1))
    assert sig.loc[day, "dod"] == pytest.approx(daily.loc[target, "css_base"] - daily.loc[day, "css_base"])
    shocked = daily.copy()   # rewriting every margin after T⁺ leaves the signal up to T bit-identical
    shocked.loc[shocked.index > target, "css_base"] += 500.0
    sig2 = study.build_margin_signal(shocked, "css:DE_LU", grid)
    pd.testing.assert_frame_equal(sig.loc[:day, ["z20", "dod", "dev"]], sig2.loc[:day, ["z20", "dod", "dev"]])


def test_signal_timing_validator_rejects_leaks() -> None:
    daily = _daily_for("2021-01-04", "2021-04-30", lambda d: 60.0 + (d.day % 7))
    grid = pd.bdate_range("2021-01-04", "2021-04-29").as_unit("ns")
    sig = study.build_margin_signal(daily, "css:DE_LU", grid)
    bad = sig.copy()
    bad["fuel_last_date"] = pd.DatetimeIndex(bad.index)          # fuel from the auction day itself
    with pytest.raises(study.CssStudyDataError, match="Brennstoff"):
        study.validate_signal_timing(bad)
    bad = sig.copy()
    bad["published_by_utc"] = bad["close_utc"] + pd.Timedelta(minutes=1)
    with pytest.raises(study.CssStudyDataError, match="Look-Ahead"):
        study.validate_signal_timing(bad)


def test_event_percentiles_are_causal_and_declustered() -> None:
    grid = pd.bdate_range("2020-01-06", "2021-12-31").as_unit("ns")
    rng = np.random.default_rng(11)
    sig = pd.DataFrame({"dev": rng.normal(0, 1, len(grid)), "margin_target": 0.0, "ma": 0.0}, index=grid)
    events = study.detect_margin_events(sig, grid)
    assert events["day0"].min() >= grid[study.SPEC.percentile_min_obs]
    assert (np.diff(events["pos"].to_numpy()) >= study.SPEC.decluster_gap).all()
    ev = events.iloc[3]
    hist = sig["dev"].loc[:ev["day0"]].iloc[:-1].iloc[-study.SPEC.percentile_window:]
    q = hist.quantile(0.8) if ev["sign"] == study.SIGN_EXPANSION else hist.quantile(0.2)
    assert ev["threshold"] == pytest.approx(q)
    changed = sig.copy()
    changed.loc[changed.index > ev["day0"], "dev"] *= 10.0
    ev2 = study.detect_margin_events(changed, grid)
    early = events[events["day0"] <= ev["day0"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(early, ev2[ev2["day0"] <= ev["day0"]].reset_index(drop=True))


def _synthetic_study_inputs(inject: dict[str, float] | None = None, lag: int = 2, seed: int = 5) -> study.StudyInputs:
    """Real sleeve tickers, synthetic prices; margins from synthetic hourly power + commodities (3 years)."""
    first, last = "2019-01-02", "2021-12-30"
    rng = np.random.default_rng(seed)
    cal = pd.date_range(first, last)
    zones = sorted({link.zone for link in css.MARGIN_LINKS})
    level = {z: dict(zip(cal, 70 + np.cumsum(rng.normal(0, 3, len(cal))) * 0.2 + rng.normal(0, 6, len(cal))))
             for z in zones}
    fuels = commodity_frames(first, last)
    daily = {z: css.daily_margins(css.hourly_margins(hourly_prices(first, last, level[z].__getitem__, z), fuels))
             for z in zones}
    grid = pd.bdate_range(first, last).as_unit("ns")
    tickers = [m.ticker for m in EU_UTILITY_UNIVERSE]
    rets = pd.DataFrame(rng.normal(0, 0.012, (len(grid), len(tickers))), index=grid, columns=tickers)
    for ticker, beta in (inject or {}).items():
        link = next(l for l in css.MARGIN_LINKS if l.ticker == ticker)
        sig = study.build_margin_signal(daily[link.zone], link.series, grid)
        pos = grid.get_indexer(sig.index) + lag
        ok = (pos < len(grid)) & sig["z20"].notna().to_numpy()
        rets.iloc[pos[ok], tickers.index(ticker)] += beta * sig["z20"].to_numpy()[ok] * 0.012
    close = 100 * (1 + rets).cumprod()
    live = pd.DataFrame(True, index=grid, columns=tickers)
    return study.StudyInputs(close=close, live=live, daily=daily, meta={"snapshot": {"dir": "synthetic"}})


def test_injected_lead_lag_is_recovered_at_the_right_lag_only() -> None:
    result = study.run_study(_synthetic_study_inputs({"IBE.MC": 0.5}, lag=2))
    x = result["xcorr"]
    ibe = x[(x["link"] == "IBE.MC|css") & (x["signal"] == "z20") & (x["return_type"] == "raw")].set_index("lag")
    assert ibe.loc[2, "pearson_r"] > 0.3 and bool(ibe.loc[2, "bh_reject"])
    assert abs(ibe.loc[1, "pearson_r"]) < 0.1 and abs(ibe.loc[3, "pearson_r"]) < 0.1
    others = x[(x["family"] == "hypothesis") & (x["ticker"] != "IBE.MC") & (x["signal"] == "z20")
               & (x["return_type"] == "raw")]
    assert others["bh_reject"].sum() <= 1
    pooled = result["pooled"]
    gas = pooled[(pooled["group"] == css.ROLE_GAS) & (pooled["signal"] == "z20") & (pooled["return_type"] == "raw")
                 & (pooled["period"] == "all")].set_index("lag")
    assert gas.loc[2, "t_dk"] > 3 and abs(gas.loc[0, "t_dk"]) < 3


def test_null_study_end_to_end_and_report(tmp_path: Path) -> None:
    result = study.run_study(_synthetic_study_inputs())
    assert result["n_tests"]["cross_correlation_hypothesis_lags"] == 20 * 2 * 2 * 3
    hyp = result["xcorr"][result["xcorr"]["family"] == "hypothesis"]
    assert hyp["bh_reject"].sum() <= 2                                    # null data: (almost) nothing survives BH
    assert not result["cars"].empty and set(result["cars"]["model"]) == set(study.MODELS)
    assert set(result["car_groups"]["group"]) >= set(css.ROLES)
    ev = result["events"]
    assert set(ev["sign"]) == set(study.SIGNS)
    for series, part in ev.groupby("series"):
        assert (np.diff(np.sort(part["pos"].to_numpy())) >= study.SPEC.decluster_gap).all(), series
    md, js = tmp_path / "r.md", tmp_path / "s.json"
    md.write_text("x\n" + study.MANUAL_BEGIN + "\nHAND\n" + study.MANUAL_END + "\n")
    summary = study.write_outputs(result, js, md, commit="abc")
    text = md.read_text()
    assert "HAND" in text and "## 6. Event-Study" in text and "## 2. Margen je Zone" in text
    loaded = json.loads(js.read_text())
    assert loaded["spec_sha256"] == FROZEN_SPEC_SHA256 and loaded["n_tests"]["total"] == summary["n_tests"]["total"]
    assert loaded["margin_params"]["eta_gas"] == 0.5 and loaded["margin_params"]["e_coal"] == 0.85


def test_modules_are_isolated_from_legacy_and_trial_log() -> None:
    for module in (cf, css, study):
        source = Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any("legacy_fundamentals" in m for m in imported), module.__name__
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        assert "DSR_TRIAL_LOG_PATH" not in names and not any("dsr_calculator" in m for m in imported)
        code = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                and "dsr_trial_log" in n.value and not n.value.lstrip().startswith(("Margin", "Daily", "Clean"))]
        assert all("unverändert" in s or "untouched" in s or "not touched" in s for s in code), module.__name__
