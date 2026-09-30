"""Alt-data module 2: AGSI+ storage, ECMWF/GFS forecast delta and the combined TTF study (trial N = 7).

Offline and synthetic only - no test touches the network, a real price, a real return or the real trial log.
"""

from __future__ import annotations

import ast
import gzip
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.analysis import weather_storage_alpha as wsa
from src.data import agsi_fetcher as ag
from src.data import weather_forecast_delta as wfd

ROOT = Path(__file__).resolve().parents[1]
PINNED_SPEC_SHA256 = "8fe18d39b915e02ca43fc4ced4ffe495042c4079b7b0b91a8041096b66ba0260"
KEY = "sEcReT-kEy-123"
REAL_TRIAL_CONSUMED = wsa.TRIAL_CONSUMED   # the lock as committed after the single real run


# =====================================================================================================================
# Specification freeze
# =====================================================================================================================
def test_specification_is_frozen() -> None:
    assert wsa.SPEC.sha256() == PINNED_SPEC_SHA256
    assert wsa.FROZEN_SPEC_SHA256 == PINNED_SPEC_SHA256
    assert wsa.SPEC.version == "agsi-weather-v1-2026-09-30"
    assert (wsa.SPEC.trial_number, wsa.SPEC.expected_prior_trials) == (7, 6)
    assert wsa.SPEC.delta_threshold_c == 2.0 and wsa.SPEC.sti_threshold_pp == 0.0
    assert wsa.SPEC.horizons == (2, 3, 5) and wsa.SPEC.lookahead_days == wfd.LOOKAHEAD_DAYS == 7


def test_spec_changes_change_the_hash_and_invalid_specs_are_refused() -> None:
    assert replace(wsa.SPEC, delta_threshold_c=1.9).sha256() != wsa.SPEC.sha256()
    assert replace(wsa.SPEC, horizons=(2, 3, 4)).sha256() != wsa.SPEC.sha256()
    with pytest.raises(wsa.WeatherStorageStudyError):
        replace(wsa.SPEC, trial_number=8)
    with pytest.raises(wsa.WeatherStorageStudyError):
        replace(wsa.SPEC, decision_local="17:45")
    with pytest.raises(wsa.WeatherStorageStudyError):
        replace(wsa.SPEC, placebo_offsets=(-1, 0))


def test_registered_weights_and_points_are_fixed() -> None:
    assert wfd.COUNTRY_WEIGHTS == {"DE": 78.0, "GB": 63.0, "NL": 32.0, "FR": 31.0, "BE": 14.0}
    weights = wfd.nwe_point_weights()
    assert math.isclose(sum(weights.values()), 1.0)
    assert math.isclose(weights["DE_rhine_ruhr"] + weights["DE_berlin"], 78 / 218)
    assert [p.key for p in wfd.FORECAST_POINTS] == ["DE_rhine_ruhr", "DE_berlin", "GB_london", "NL_amsterdam",
                                                    "FR_paris", "BE_brussels"]
    assert ag.COUNTRIES == ("DE", "NL", "FR", "IT") and ag.SEASONAL_YEARS == 5


def test_data_layers_never_read_prices() -> None:
    for module in ("src/data/agsi_fetcher.py", "src/data/weather_forecast_delta.py"):
        tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | \
                   {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any(("futures" in m or "daily_fetcher" in m or "intraday" in m or "yfinance" in m
                        or "benchmark" in m) for m in imported), module


# =====================================================================================================================
# AGSI+ fetcher
# =====================================================================================================================
def _record(day: str, cc: str, gas: Any = "50.0", wgv: Any = "100.0", inj: Any = "1.5", wd: Any = "0.5",
            status: str = "C") -> dict[str, Any]:
    return {"name": cc, "code": cc, "url": cc, "gasDayStart": day, "gasInStorage": gas, "workingGasVolume": wgv,
            "injection": inj, "withdrawal": wd, "full": None if gas in (None, "-") else f"{100 * float(gas) / float(wgv):.2f}",
            "trend": "0.1", "status": status, "updatedAt": f"{day} 20:00:00", "info": []}


def _page(records: list[dict[str, Any]], last_page: int = 1) -> bytes:
    return json.dumps({"last_page": last_page, "total": len(records), "dataset": "storage", "data": records}).encode()


def test_api_key_only_from_environment_and_never_in_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGSI_API_KEY", raising=False)
    with pytest.raises(ag.AgsiAuthError):
        ag.api_key()
    monkeypatch.setenv("AGSI_API_KEY", KEY)
    assert ag.api_key() == KEY
    params = ag.request_params(ag.Chunk("DE", "2024-01-01", "2024-12-31"), 1)
    assert KEY not in json.dumps(params) and "x-key" not in params


def test_fetch_page_auth_error_payload_retry_and_redaction() -> None:
    chunk = ag.Chunk("DE", "2024-01-01", "2024-01-31")
    denied = json.dumps({"error": "access denied", "message": "Invalid or missing API key"}).encode()
    with pytest.raises(ag.AgsiAuthError):
        ag.fetch_page(chunk, 1, KEY, getter=lambda u, p, h: (200, denied), sleeper=lambda s: None)
    answers = iter([(429, b""), (503, b""), (200, _page([_record("2024-01-01", "DE")]))])
    calls: list[dict[str, str]] = []
    waits: list[float] = []

    def getter(url: str, params: Any, headers: Any) -> tuple[int, bytes]:
        calls.append(dict(headers))
        return next(answers)

    body = ag.fetch_page(chunk, 1, KEY, getter=getter, sleeper=waits.append)
    transient = iter([(200, json.dumps({"error": "Try/Catch error", "message": f"API key: {KEY}"}).encode()),
                      (200, _page([_record("2024-01-01", "DE")]))])
    assert ag.fetch_page(chunk, 1, KEY, getter=lambda u, p, h: next(transient), sleeper=lambda s: None)
    assert json.loads(body)["data"][0]["code"] == "DE"
    assert all(c["x-key"] == KEY for c in calls) and waits[0] == 65.0 and len(waits) == 2
    with pytest.raises(ag.AgsiFetchError) as exc:
        ag.fetch_page(chunk, 1, KEY, getter=lambda u, p, h: (_ for _ in ()).throw(
            ag.requests.ConnectionError(f"boom {KEY}")), sleeper=lambda s: None, attempts=2)
    assert KEY not in str(exc.value)
    with pytest.raises(ag.AgsiFetchError):
        ag.fetch_page(chunk, 1, KEY, getter=lambda u, p, h: (404, b""), sleeper=lambda s: None)


def test_parse_page_contract() -> None:
    chunk = ag.Chunk("NL", "2024-01-01", "2024-01-31")
    frame = ag.parse_page(_page([_record("2024-01-02", "NL", gas="-"), _record("2024-01-01", "NL")]), chunk)
    assert list(frame["gas_day"]) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")]
    assert math.isnan(frame["gas_in_storage_twh"].iloc[1]) and frame["injection_gwh_d"].iloc[0] == 1.5
    for bad in ([_record("2024-01-01", "DE")], [_record("2024-02-01", "NL")], [_record("2024-01-01", "NL", inj="-1")],
                [_record("2024-01-01", "NL", gas="120", wgv="100")],
                [_record("2024-01-01", "NL"), _record("2024-01-01", "NL")]):
        with pytest.raises(ag.AgsiDataError):
            ag.parse_page(_page(bad), chunk)


def test_availability_is_next_day_23h_brussels_dst_aware() -> None:
    avail = ag.availability_utc(pd.DatetimeIndex(["2024-01-10", "2024-03-30", "2024-10-26"]))
    assert list(avail) == [pd.Timestamp("2024-01-11 22:00", tz="UTC"), pd.Timestamp("2024-03-31 21:00", tz="UTC"),
                           pd.Timestamp("2024-10-27 22:00", tz="UTC")]


def _country_pages(cc: str, days: pd.DatetimeIndex, level: np.ndarray, wgv: float = 100.0) -> pd.DataFrame:
    records = [_record(f"{d:%Y-%m-%d}", cc, gas=f"{v:.4f}", wgv=f"{wgv:.4f}") for d, v in zip(days, level)]
    return ag.parse_page(_page(records), ag.Chunk(cc, f"{days[0]:%Y-%m-%d}", f"{days[-1]:%Y-%m-%d}"))


def test_country_frame_gaps_status_n_and_aggregate_by_capacity() -> None:
    days = pd.date_range("2024-01-01", "2024-01-05", freq="D")
    pages = {c: _country_pages(c, days, np.full(5, 50.0), wgv=w) for c, w in zip(ag.COUNTRIES, (200, 100, 100, 200))}
    pages["DE"] = pages["DE"][pages["DE"]["gas_day"] != pd.Timestamp("2024-01-03")]
    pages["FR"].loc[pages["FR"]["gas_day"] == pd.Timestamp("2024-01-04"), "status"] = "N"
    countries = {c: ag.country_frame([pages[c]], c, days[0], days[-1]) for c in ag.COUNTRIES}
    de = countries["DE"].set_index("gas_day")
    assert de.loc["2024-01-03", "quality"] == "missing" and math.isnan(de.loc["2024-01-03", "full_pct"])
    assert countries["FR"].set_index("gas_day").loc["2024-01-04", "quality"] == "missing"
    agg = ag.aggregate_frame(countries).set_index("gas_day")
    assert math.isclose(agg.loc["2024-01-01", "full_pct"], 100 * 200 / 600)       # capacity-weighted, not 37.5
    assert agg.loc["2024-01-01", "gas_in_storage_twh"] == 200.0 and agg.loc["2024-01-01", "wgv_twh"] == 600.0
    assert agg.loc["2024-01-01", "injection_gwh_d"] == 6.0 and agg.loc["2024-01-01", "n_countries"] == 4
    assert agg.loc["2024-01-03", "quality"] == "missing" and agg.loc["2024-01-04", "quality"] == "missing"


def test_seasonal_mean_uses_only_the_five_previous_years() -> None:
    days = pd.date_range("2015-01-01", "2024-12-31", freq="D")
    rng = np.random.default_rng(1)
    full = pd.Series(rng.uniform(20, 90, len(days)), index=days)
    base = ag.seasonal_mean(full)
    d = pd.Timestamp("2024-03-01")
    expected = np.mean([full[d - pd.DateOffset(years=k)] for k in range(1, 6)])
    assert math.isclose(base[d], expected)
    changed = full.copy()
    changed[d] += 50                                            # the current year never enters its own baseline
    changed[d - pd.DateOffset(years=6)] += 50                   # nor the sixth year back
    assert math.isclose(ag.seasonal_mean(changed)[d], base[d])
    changed[d - pd.DateOffset(years=1)] += 50
    assert not math.isclose(ag.seasonal_mean(changed)[d], base[d])
    leap = pd.Timestamp("2024-02-29")                           # 29 Feb where it exists (2020), else 28 Feb
    prior = [pd.Timestamp("2023-02-28"), pd.Timestamp("2022-02-28"), pd.Timestamp("2021-02-28"),
             pd.Timestamp("2020-02-29"), pd.Timestamp("2019-02-28")]
    assert math.isclose(base[leap], np.mean([full[x] for x in prior]))
    assert math.isnan(base[pd.Timestamp("2019-06-01")])         # only four previous years available
    gap = full.copy()
    gap[d - pd.DateOffset(years=3)] = np.nan
    assert math.isnan(ag.seasonal_mean(gap)[d])


def _storage_zone(days: pd.DatetimeIndex, sti: np.ndarray, zone: str = "EU4") -> pd.DataFrame:
    frame = pd.DataFrame({"zone": zone, "gas_day": days, "gas_in_storage_twh": 50.0, "wgv_twh": 100.0,
                          "full_pct": 50.0, "full_pct_reported": np.nan, "injection_gwh_d": 1.0,
                          "withdrawal_gwh_d": 0.0, "net_injection_gwh_d": 1.0, "status": "AGG", "updated_at": "",
                          "quality": "ok", "n_countries": 4, "available_from_utc": ag.availability_utc(days),
                          "seasonal_mean_5y_pct": 50.0 - sti, "sti_pp": sti})
    return frame.loc[:, list(ag.FRAME_COLUMNS)]


def test_storage_asof_is_strict_and_stale_values_are_dropped() -> None:
    days = pd.date_range("2024-01-01", "2024-01-20", freq="D")
    zone = _storage_zone(days, np.arange(len(days), dtype=float))
    exact = ag.availability_utc(pd.DatetimeIndex(["2024-01-10"]))[0]            # gas day 10 published 11th 23:00
    out = ag.storage_asof(zone, pd.DatetimeIndex([exact, exact + pd.Timedelta(minutes=1)]))
    assert list(out["gas_day"]) == [pd.Timestamp("2024-01-09"), pd.Timestamp("2024-01-10")]
    tau = pd.Timestamp("2024-01-12 15:30", tz="UTC")                              # Friday 16:30 CET
    assert ag.storage_asof(zone, pd.DatetimeIndex([tau]))["gas_day"].iloc[0] == pd.Timestamp("2024-01-10")
    late = ag.storage_asof(zone, pd.DatetimeIndex([pd.Timestamp("2024-01-30 15:30", tz="UTC")]))
    assert bool(late["stale"].iloc[0]) and math.isnan(late["sti_pp"].iloc[0])


def test_download_paging_cache_without_key_and_resume(tmp_path: Path) -> None:
    requested: list[tuple[str, int]] = []

    def getter(url: str, params: Any, headers: Any) -> tuple[int, bytes]:
        requested.append((params["country"], params["page"]))
        days = pd.date_range(params["from"], params["to"], freq="D")
        half = len(days) // 2
        part = days[:half] if params["page"] == 1 else days[half:]
        return 200, _page([_record(f"{d:%Y-%m-%d}", params["country"]) for d in part], last_page=2)

    counts = ag.download("2023-12-30", "2024-01-03", countries=("DE",), directory=tmp_path, key=KEY, pace_s=0,
                         getter=getter, sleeper=lambda s: None)
    assert counts == {"cached": 0, "downloaded": 4, "pending": 0} and len(requested) == 4
    for path in (tmp_path / "raw").rglob("*.gz"):
        assert KEY.encode() not in gzip.decompress(path.read_bytes())
    again = ag.download("2023-12-30", "2024-01-03", countries=("DE",), directory=tmp_path, key=KEY, pace_s=0,
                        getter=lambda *a: pytest.fail("cache ignored"), sleeper=lambda s: None)
    assert again["cached"] == 4


def _fill_agsi_cache(directory: Path, first: str, last: str) -> None:
    def getter(url: str, params: Any, headers: Any) -> tuple[int, bytes]:
        days = pd.date_range(params["from"], params["to"], freq="D")
        level = 40 + days.month.to_numpy() + days.day.to_numpy() / 100 + (days.year.to_numpy() - 2020)
        return 200, _page([_record(f"{d:%Y-%m-%d}", params["country"], gas=f"{v:.4f}") for d, v in zip(days, level)])

    ag.download(first, last, directory=directory, key=KEY, pace_s=0, getter=getter, sleeper=lambda s: None)


def test_build_verify_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    _fill_agsi_cache(tmp_path, "2018-01-01", "2024-03-31")
    manifest = ag.build_store("2018-01-01", "2024-03-31", directory=tmp_path)
    assert manifest["report"]["EU4"]["first_sti"] == "2023-01-01"
    eu4 = ag.load_storage("EU4", directory=tmp_path)
    assert math.isclose(eu4.set_index("gas_day").loc["2024-03-01", "sti_pp"], 3.0, abs_tol=1e-9)  # +1 pp per year
    assert ag.verify_store(tmp_path)["zones"] == sorted(ag.ZONES)
    path = tmp_path / ag.STORAGE_FILE
    path.write_bytes(path.read_bytes()[:-8] + b"tampered")
    with pytest.raises(ag.AgsiDataError):
        ag.load_storage("EU4", directory=tmp_path)


# =====================================================================================================================
# Forecast delta engine
# =====================================================================================================================
def _run_answer(run_date: str, value_fn: Any = None, *, order: list[int] | None = None, tz: str = "GMT",
                horizon: int = 240) -> bytes:
    init = pd.Timestamp(run_date)
    times = pd.date_range(init, periods=horizon, freq="h")
    points = list(wfd.FORECAST_POINTS)
    if order is not None:
        points = [points[i] for i in order]
    out = []
    for j, p in enumerate(points):
        temp = [value_fn(init, t, p) if value_fn else 5.0 for t in times]
        out.append({"latitude": p.latitude + 0.03, "longitude": p.longitude - 0.02, "utc_offset_seconds": 0,
                    "timezone": tz, "hourly_units": {"time": "iso8601", "temperature_2m": "°C",
                                                     "wind_speed_100m": "km/h"},
                    "hourly": {"time": [f"{t:%Y-%m-%dT%H:%M}" for t in times], "temperature_2m": temp,
                               "wind_speed_100m": [20.0] * len(times)}})
    return json.dumps(out).encode()


def test_parse_run_contract() -> None:
    frame = wfd.parse_run(_run_answer("2024-03-14"), "ecmwf", "2024-03-14")
    assert frame.shape == (240, 12) and frame.index[0] == pd.Timestamp("2024-03-14", tz="UTC")
    for bad in (_run_answer("2024-03-14", order=[1, 0, 2, 3, 4, 5]), _run_answer("2024-03-14", tz="Europe/Berlin"),
                _run_answer("2024-03-13"), _run_answer("2024-03-14", horizon=200),
                _run_answer("2024-03-14", lambda i, t, p: 99.0), b'{"error":true,"reason":"x"}'):
        with pytest.raises(wfd.ForecastDataError):
            wfd.parse_run(bad, "ecmwf", "2024-03-14")


def test_local_daily_means_complete_days_only_across_dst() -> None:
    idx = pd.date_range("2024-03-29 00:00", "2024-04-02 23:00", freq="h", tz="UTC")
    frame = pd.DataFrame({"x": np.arange(len(idx), dtype=float)}, index=idx)
    daily = wfd.local_daily_means(frame)
    assert list(wfd.local_hours_per_day(pd.DatetimeIndex(["2024-03-30", "2024-03-31", "2024-10-27"]))) == [24, 23, 25]
    assert math.isnan(daily.loc["2024-03-29", "x"])                               # starts at 01:00 local
    sunday = frame.loc["2024-03-30 23:00":"2024-03-31 21:00", "x"]                # 23 hours of 31 March (CEST switch)
    assert len(sunday) == 23 and math.isclose(daily.loc["2024-03-31", "x"], sunday.mean())
    frame.iloc[60, 0] = np.nan
    assert daily.notna().sum().iloc[0] - wfd.local_daily_means(frame).notna().sum().iloc[0] == 1


def _truth(init: pd.Timestamp, valid: pd.Timestamp, point: wfd.ForecastPoint) -> float:
    """Known forecast field: depends on the run date, the valid hour and the point."""
    run_day = (init - pd.Timestamp("2024-03-01")).days
    return 10.0 + 0.1 * run_day + 0.01 * (valid - init) / pd.Timedelta(hours=1) + 0.5 * point.latitude / 50


def _runs(first: str, last: str, *, skip: tuple[str, ...] = ()) -> pd.DataFrame:
    frames = []
    for day in pd.date_range(first, last, freq="D"):
        if f"{day:%Y-%m-%d}" in skip:
            continue
        hourly = wfd.parse_run(_run_answer(f"{day:%Y-%m-%d}", _truth), "ecmwf", day)
        frames.append(wfd.run_daily_frame(hourly, "ecmwf", day))
    return pd.concat(frames, ignore_index=True)


def test_run_daily_frame_weights_by_hand() -> None:
    hourly = wfd.parse_run(_run_answer("2024-03-14", lambda i, t, p: {"DE": 1.0, "GB": 2.0, "NL": 3.0, "FR": 4.0,
                                                                        "BE": 5.0}[p.country]), "ecmwf", "2024-03-14")
    rows = wfd.run_daily_frame(hourly, "ecmwf", "2024-03-14").dropna(subset=["nwe_temp_c"])
    assert math.isclose(rows["nwe_temp_c"].iloc[0], (78 * 1 + 63 * 2 + 32 * 3 + 31 * 4 + 14 * 5) / 218)
    assert set(rows["lead_days"]) == set(range(1, 10))


def test_delta_is_the_same_valid_day_from_two_consecutive_runs() -> None:
    runs = _runs("2024-03-14", "2024-03-20", skip=("2024-03-17",))
    delta = wfd.delta_frame(runs, "ecmwf")
    wfd.validate_delta_frame(delta)
    keyed = runs.set_index(["run_date", "valid_date"])["nwe_temp_c"]
    t = pd.Timestamp("2024-03-16")
    v = t + pd.Timedelta(days=7)
    assert math.isclose(delta.loc[t, "delta_temp_c"], keyed[(t, v)] - keyed[(t - pd.Timedelta(days=1), v)])
    assert math.isclose(delta.loc[t, "delta_temp_c"], 0.1 - 0.24, abs_tol=1e-9)     # run +1 day, lead −24 h
    assert math.isnan(delta.loc["2024-03-17", "delta_temp_c"]) and math.isnan(delta.loc["2024-03-18", "delta_temp_c"])
    assert delta.loc[t, "delta_available_utc"] == pd.Timestamp("2024-03-16 10:00", tz="UTC")
    later = _runs("2024-03-14", "2024-03-20", skip=("2024-03-17",))
    later.loc[later["run_date"] >= pd.Timestamp("2024-03-19"), "nwe_temp_c"] += 7.0   # future runs
    assert math.isclose(wfd.delta_frame(later, "ecmwf").loc[t, "delta_temp_c"], delta.loc[t, "delta_temp_c"])


def test_delta_asof_never_uses_a_run_before_it_is_available() -> None:
    delta = wfd.delta_frame(_runs("2024-03-14", "2024-03-18"), "ecmwf")
    out = wfd.delta_asof(delta, pd.DatetimeIndex([pd.Timestamp("2024-03-16 09:59", tz="UTC"),
                                                  pd.Timestamp("2024-03-16 10:01", tz="UTC")]))
    assert math.isnan(out["delta_temp_c"].iloc[0]) and not out["usable"].iloc[0]       # not yesterday's Δ either
    assert math.isclose(out["delta_temp_c"].iloc[1], delta.loc["2024-03-16", "delta_temp_c"])


def test_fetch_run_limits_refusals_and_resumable_download(tmp_path: Path) -> None:
    daily = json.dumps({"error": True, "reason": "Daily API request limit exceeded"}).encode()
    with pytest.raises(wfd.ForecastFetchError):
        wfd.fetch_run("ecmwf", "2024-03-14", getter=lambda u, p: (429, daily), sleeper=lambda s: None)
    waits: list[float] = []
    answers = iter([(429, json.dumps({"reason": "Minutely API request limit exceeded"}).encode()),
                    (200, _run_answer("2024-03-14"))])
    wfd.fetch_run("ecmwf", "2024-03-14", getter=lambda u, p: next(answers), sleeper=waits.append)
    assert waits == [65.0]
    truncated = iter([(200, b'[{"latitude": 51.4'), (200, _run_answer("2024-03-14"))])
    assert wfd.fetch_run("ecmwf", "2024-03-14", getter=lambda u, p: next(truncated), sleeper=lambda s: None)

    def getter(url: str, params: Any) -> tuple[int, bytes]:
        assert params["latitude"].count(",") == len(wfd.FORECAST_POINTS) - 1 and params["timezone"] == "GMT"
        day = params["run"][:10]
        if day == "2024-03-15":
            return 400, json.dumps({"error": True, "reason": "No data for run"}).encode()
        return 200, _run_answer(day)

    ticks = iter(range(0, 1000, 10))
    counts = wfd.download_runs("ecmwf", "2024-03-14", "2024-03-20", directory=tmp_path, pace_s=0, getter=getter,
                               sleeper=lambda s: None, clock=lambda: float(next(ticks)), time_budget_s=35)
    assert counts["downloaded"] == 2 and counts["failed"] == 1 and counts["pending"] == 4
    assert "2024-03-15" in wfd.read_failures(tmp_path)["ecmwf"]
    with pytest.raises(wfd.ForecastFetchError):                                    # the daily quota stops a download
        wfd.download_runs("ecmwf", "2024-03-21", "2024-03-22", directory=tmp_path, pace_s=0,
                          getter=lambda u, p: (429, daily), sleeper=lambda s: None)
    assert "2024-03-21" not in wfd.read_failures(tmp_path)["ecmwf"]
    rest = wfd.download_runs("ecmwf", "2024-03-14", "2024-03-20", directory=tmp_path, pace_s=0, getter=getter,
                             sleeper=lambda s: None)
    assert rest == {"cached": 2, "downloaded": 4, "failed": 0, "skipped_failed": 1, "pending": 0}
    manifest = wfd.build_store(("ecmwf",), "2024-03-20", directory=tmp_path)
    assert manifest["coverage"]["ecmwf"]["runs_cached"] == 6
    assert wfd.verify_store(tmp_path)["models"] == ["ecmwf"]


# =====================================================================================================================
# Combined study - fully synthetic inputs
# =====================================================================================================================
TEST_SPEC = replace(wsa.SPEC, sample_first_day="2024-01-08", sample_last_day="2025-12-31",
                    subperiods=(("H1", "2024-01-08", "2024-12-31"), ("H2", "2025-01-01", "2025-12-31")),
                    min_events=10, min_events_per_side=3)


def _futures(first: str = "2023-06-01", last: str = "2026-03-31", seed: int = 0, vol: float = 0.0) -> pd.DataFrame:
    days = pd.bdate_range(first, last)
    rng = np.random.default_rng(seed)
    price = 30.0 * np.exp(np.cumsum(rng.normal(0, vol, len(days)))) if vol else np.full(len(days), 30.0)
    month_start = days.to_period("M") != days.shift(-1, freq="B").to_period("M")      # first weekday of a month
    roll = np.zeros(len(days), dtype=bool)
    roll[np.flatnonzero(month_start)] = True
    chg = np.diff(price, prepend=np.nan)
    chg[roll] = 0.0
    avail = (days + pd.Timedelta(hours=18)).tz_localize("Europe/Brussels").tz_convert("UTC")
    return pd.DataFrame({"ttf_price": price, "ttf_chg": chg, "ttf_roll": roll, "ttf_logchg": np.nan,
                         "ttf_available_utc": avail}, index=days.rename("date"))


def _delta(first: str = "2023-06-01", last: str = "2026-03-31", values: dict[str, float] | None = None,
           default: float = 0.0) -> pd.DataFrame:
    days = pd.date_range(first, last, freq="D", name="run_date")
    d = np.array([(values or {}).get(f"{x:%Y-%m-%d}", default) for x in days], dtype=float)
    frame = pd.DataFrame({"model": "ecmwf", "valid_date": days + pd.Timedelta(days=7), "f_new_temp_c": 10 + d,
                          "f_prev_temp_c": 10.0, "delta_temp_c": d, "delta_wind_kmh": 0.0, "run_present": True,
                          "prev_run_present": True,
                          "delta_available_utc": pd.DatetimeIndex([wfd.run_available_utc(x) for x in days])},
                         index=days)
    wfd.validate_delta_frame(frame)
    return frame


def _inputs(futures: pd.DataFrame, delta: pd.DataFrame, sti: float | np.ndarray = -5.0) -> wsa.StudyInputs:
    days = pd.date_range("2023-05-01", "2026-03-31", freq="D")
    values = np.full(len(days), sti, dtype=float) if np.isscalar(sti) else np.asarray(sti, dtype=float)
    return wsa.StudyInputs(futures=futures, delta=delta, storage=_storage_zone(days, values), meta={"synthetic": True})


def test_direction_rule_is_strict() -> None:
    d = np.array([-2.0, -2.01, 2.01, 2.0, -3.0, 3.0, np.nan, -3.0])
    s = np.array([-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, -1.0, np.nan])
    assert list(wsa.direction_of(d, s, 2.0, 0.0)) == [0, 1, -1, 0, 0, 0, 0, 0]


def test_signal_timing_and_look_ahead_invariance() -> None:
    fut = _futures(vol=0.02)
    inputs = _inputs(fut, _delta(values={"2024-02-07": -3.0}))
    sig = wsa.signal_frame(inputs, TEST_SPEC).set_index("date")
    assert sig.loc["2024-02-07", "direction"] == 1 and sig["direction"].abs().sum() == 1
    assert sig.loc["2024-02-07", "gas_day"] == pd.Timestamp("2024-02-05")          # D+1 23:00 → t−2
    assert sig.loc["2024-02-07", "decision_utc"] == pd.Timestamp("2024-02-07 15:30", tz="UTC")
    cut = pd.Timestamp("2024-06-01")
    later = fut.copy()
    later.loc[later.index >= cut, ["ttf_price", "ttf_chg"]] *= 3.0
    storage = inputs.storage.copy()
    storage.loc[storage["gas_day"] >= cut, "sti_pp"] = 9.0
    changed = wsa.signal_frame(replace(inputs, futures=later, storage=storage), TEST_SPEC).set_index("date")
    before = sig.index < pd.Timestamp("2024-05-30")
    pd.testing.assert_frame_equal(changed.loc[before], sig.loc[before])


def test_causality_violations_are_refused() -> None:
    inputs = _inputs(_futures(), _delta(values={"2024-02-07": -3.0}))
    late_delta = inputs.delta.copy()
    late_delta["delta_available_utc"] = late_delta["delta_available_utc"] + pd.Timedelta(hours=8)   # 18:00 UTC
    with pytest.raises(wfd.ForecastDataError):
        wfd.validate_delta_frame(late_delta)
    signals = wsa.signal_frame(inputs, TEST_SPEC)
    bad = signals.copy()
    bad.loc[bad.index[5], "delta_available_utc"] = bad.loc[bad.index[5], "decision_utc"]
    with pytest.raises(wsa.WeatherStorageStudyError):
        wsa.check_timing(bad)
    bad = signals.copy()
    bad.loc[bad.index[5], "storage_available_utc"] = bad.loc[bad.index[5], "decision_utc"] + pd.Timedelta(minutes=1)
    with pytest.raises(wsa.WeatherStorageStudyError):
        wsa.check_timing(bad)
    early = inputs.futures.copy()
    early["ttf_available_utc"] = early["ttf_available_utc"] - pd.Timedelta(hours=2)          # 16:00 CET
    with pytest.raises(wsa.WeatherStorageStudyError):
        wsa.signal_frame(replace(inputs, futures=early), TEST_SPEC)


def test_returns_roll_costs_and_ladder_by_hand() -> None:
    fut = _futures()
    days = fut.index
    i = days.get_loc(pd.Timestamp("2024-02-07"))
    fut.iloc[i + 1:i + 6, fut.columns.get_loc("ttf_chg")] = [0.3, 0.3, -0.15, 0.6, 0.3]
    rets = wsa.horizon_returns(fut, pd.DatetimeIndex([days[i]]), (2, 3, 5), "2026-03-31")
    assert np.allclose(rets[["r_2", "r_3", "r_5"]].to_numpy()[0], [200.0, 150.0, 450.0])
    rt = wsa.round_trip_bps(30.0, TEST_SPEC)
    assert math.isclose(float(rt), 5.0 + 2 * 1.25 * 1e4 / (730 * 30))
    inputs = _inputs(fut, _delta(values={"2024-02-07": 3.0}), sti=5.0)            # warm + loose → short
    ev = wsa.event_frame(wsa.signal_frame(inputs, TEST_SPEC), fut, TEST_SPEC)
    assert list(ev["direction"]) == [-1]
    assert math.isclose(ev["ladder_gross"].iloc[0], -(200 + 150 + 450) / 3)
    assert math.isclose(ev["ladder_net"].iloc[0], ev["ladder_gross"].iloc[0] - float(rt))
    j = days.get_loc(pd.Timestamp("2024-02-27"))                                   # sleeves over the 1 March roll
    rolled = wsa.horizon_returns(fut, pd.DatetimeIndex([days[j]]), (2, 3, 5), "2026-03-31")
    assert not rolled["roll_2"].iloc[0] and rolled["roll_3"].iloc[0] and rolled["roll_5"].iloc[0]
    end = wsa.horizon_returns(fut, pd.DatetimeIndex([days[-2]]), (2,), "2026-03-31")
    assert math.isnan(end["r_2"].iloc[0])
    roll_inputs = _inputs(fut, _delta(values={"2024-02-27": -3.0}))                 # sleeves T+3 / T+5 roll
    ev_roll = wsa.event_frame(wsa.signal_frame(roll_inputs, TEST_SPEC), fut, TEST_SPEC)
    assert math.isclose(ev_roll["ladder_gross"].iloc[0] - ev_roll["ladder_net"].iloc[0], float(rt) * (1 + 2 + 2) / 3)


def test_strategy_book_reproduces_event_pnl_and_respects_the_cap() -> None:
    fut = _futures(vol=0.02, seed=3)
    spec = replace(TEST_SPEC, max_concurrent_events=3)
    values = {d: -3.0 for d in ("2024-02-05", "2024-02-06", "2024-02-07", "2024-02-08", "2024-06-03")}
    inputs = _inputs(fut, _delta(values=values))
    events = wsa.event_frame(wsa.signal_frame(inputs, spec), fut, spec)
    book, counts = wsa.strategy_book(events, fut, spec)
    assert counts == {"accepted": 4, "skipped_cap": 1, "skipped_incomplete": 0}
    accepted = events[events["date"] != pd.Timestamp("2024-02-08")]
    expected = accepted["ladder_net"].sum() / 1e4 / spec.capital_units
    assert math.isclose(book["net"].sum(), expected, rel_tol=1e-9)
    assert book["n_open"].max() == 3


def test_mean_test_standard_error_never_below_iid() -> None:
    rng = np.random.default_rng(5)
    x = np.tile([1.0, -1.0], 30) + rng.normal(0, 0.01, 60)                       # negative autocorrelation
    res = wsa.mean_test(x, 5)
    assert res["se"] >= res["sd"] / math.sqrt(60) - 1e-12


def _injected_inputs(effect_bps: float, seed: int) -> wsa.StudyInputs:
    days = pd.date_range("2023-06-01", "2026-03-31", freq="D")
    rng = np.random.default_rng(100 + seed)
    delta_values = {f"{d:%Y-%m-%d}": v for d, v in zip(days, rng.normal(0, 2.0, len(days)))}
    sti = np.where(pd.date_range("2023-05-01", "2026-03-31", freq="D").month % 2 == 0, -4.0, 4.0)
    base = _inputs(_futures(), _delta(values=delta_values), sti=sti)
    return wsa.synthetic_inputs(base, seed, TEST_SPEC, effect_bps_per_day=effect_bps)


def test_injected_effect_passes_and_null_fails() -> None:
    strong = wsa.run_study(_injected_inputs(150.0, 0), TEST_SPEC)
    assert strong["verdict"]["passed"], strong["verdict"]
    assert strong["primary"]["mean"] > 300
    null = wsa.run_study(_injected_inputs(0.0, 1), TEST_SPEC)
    assert not null["verdict"]["passed"]
    assert set(null["cells"]) >= {"horizon T+2 gross", "day-0 reaction t-1 → t (not tradeable)", "placebo t-3 → t-1",
                                  "delta only (no storage filter)", "excess over storage regime"}


def test_regime_drift_alone_fails_criterion_e() -> None:
    fut = _futures()
    fut["ttf_roll"] = False
    fut["ttf_chg"] = 0.3                                                            # constant up-drift in the regime
    cold_wednesdays = {f"{d:%Y-%m-%d}": -3.0 for d in pd.date_range("2023-06-01", "2026-03-31") if d.dayofweek == 2}
    res = wsa.run_study(_inputs(fut, _delta(values=cold_wednesdays), sti=-4.0), TEST_SPEC)
    assert res["primary"]["mean"] > 0 and res["primary"]["t"] > 1.96
    assert abs(res["excess_over_regime"]["mean"]) < 1e-9                          # the baseline absorbs the drift
    assert not res["verdict"]["passed"]


def test_injected_effect_starts_after_the_entry_settlement() -> None:
    spec = replace(TEST_SPEC, synthetic_daily_vol=0.0)
    base = _inputs(_futures(), _delta(values={"2024-02-07": -3.0}))
    ev = wsa.event_frame(wsa.signal_frame(base, spec), wsa.synthetic_inputs(base, 0, spec, effect_bps_per_day=40.0)
                         .futures, spec)
    assert ev["day0_signed"].iloc[0] == 0.0 and ev["placebo_signed"].iloc[0] == 0.0
    assert math.isclose(ev["gross_5"].iloc[0], 1e4 * (math.exp(5 * 0.004) - 1), rel_tol=1e-9)


def test_synthetic_inputs_never_use_real_prices() -> None:
    inputs = _inputs(_futures(vol=0.02, seed=9), _delta(values={"2024-02-07": -3.0}))
    masked = replace(inputs, futures=inputs.futures.assign(ttf_price=np.nan, ttf_chg=np.nan))
    a = wsa.synthetic_inputs(inputs, 4, TEST_SPEC)
    b = wsa.synthetic_inputs(masked, 4, TEST_SPEC)
    np.testing.assert_array_equal(a.futures["ttf_price"].to_numpy(), b.futures["ttf_price"].to_numpy())
    assert (a.futures.loc[a.futures["ttf_roll"], "ttf_chg"] == 0).all() and a.equities is None


# =====================================================================================================================
# Trial protocol
# =====================================================================================================================
def _log(path: Path, n: int) -> None:
    path.write_text(json.dumps([{"timestamp": "t", "description": f"trial {i}"} for i in range(n)]), encoding="utf-8")


def _paths(tmp_path: Path) -> dict[str, Path]:
    return {"log_path": tmp_path / "log.json", "summary_path": tmp_path / "summary.json",
            "report_path": tmp_path / "report.md", "server_entry_path": tmp_path / "entry.json"}


def _frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wsa, "FROZEN_SPEC_SHA256", TEST_SPEC.sha256())
    monkeypatch.setattr(wsa, "TRIAL_CONSUMED", None)


def test_preflight_only_without_confirmation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _frozen(monkeypatch)
    paths = _paths(tmp_path)
    _log(paths["log_path"], 6)
    code = wsa.execute_trial(confirm_trial=False, spec=TEST_SPEC, inputs=_injected_inputs(0.0, 2), check_git=False,
                             **paths)
    assert code == wsa.EXIT_PREFLIGHT_ONLY
    assert not paths["summary_path"].exists() and len(json.loads(paths["log_path"].read_text())) == 6


def test_trial_registers_before_output_and_writes_the_server_entry(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    _frozen(monkeypatch)
    paths = _paths(tmp_path)
    _log(paths["log_path"], 6)
    order: list[str] = []
    real_register = wsa.register_trial
    real_write = wsa.write_outputs
    monkeypatch.setattr(wsa, "register_trial", lambda *a, **k: (order.append("register"), real_register(*a, **k))[1])
    monkeypatch.setattr(wsa, "write_outputs", lambda *a, **k: (order.append("write"), real_write(*a, **k))[1])
    code = wsa.execute_trial(confirm_trial=True, spec=TEST_SPEC, inputs=_injected_inputs(0.0, 3), check_git=False,
                             **paths)
    assert code in (wsa.EXIT_PASS, wsa.EXIT_FAIL) and order == ["register", "write"]
    log = json.loads(paths["log_path"].read_text())
    assert len(log) == 7 and log[-1]["metrics"]["trial_number"] == 7
    assert json.loads(paths["server_entry_path"].read_text()) == log[-1]
    summary = json.loads(paths["summary_path"].read_text())
    assert summary["spec"]["version"] == TEST_SPEC.version and "events" in summary
    assert wsa.execute_trial(confirm_trial=True, spec=TEST_SPEC, inputs=_injected_inputs(0.0, 3), check_git=False,
                             **paths) == wsa.EXIT_CONSUMED


def test_failed_registration_shows_and_saves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _frozen(monkeypatch)
    paths = _paths(tmp_path)
    _log(paths["log_path"], 6)

    def refuse(*args: Any, **kwargs: Any) -> int:
        raise wsa.TrialLogError("disk full")

    monkeypatch.setattr(wsa, "register_trial", refuse)
    assert wsa.execute_trial(confirm_trial=True, spec=TEST_SPEC, inputs=_injected_inputs(0.0, 4), check_git=False,
                             **paths) == wsa.EXIT_TRIAL_LOG
    assert not paths["summary_path"].exists() and not paths["report_path"].exists()


def test_trial_count_and_stale_log_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _frozen(monkeypatch)
    paths = _paths(tmp_path)
    inputs = _injected_inputs(0.0, 5)
    _log(paths["log_path"], 3)
    assert wsa.execute_trial(confirm_trial=False, spec=TEST_SPEC, inputs=inputs, check_git=False,
                             **paths) == wsa.EXIT_TRIAL_COUNT
    assert wsa.execute_trial(confirm_trial=False, spec=TEST_SPEC, inputs=inputs, check_git=False, stale_local_log=True,
                             **paths) == wsa.EXIT_PREFLIGHT_ONLY
    _log(paths["log_path"], 7)                                                      # more entries: never accepted
    assert wsa.execute_trial(confirm_trial=False, spec=TEST_SPEC, inputs=inputs, check_git=False, stale_local_log=True,
                             **paths) == wsa.EXIT_TRIAL_COUNT
    _log(paths["log_path"], 3)
    assert wsa.execute_trial(confirm_trial=True, spec=TEST_SPEC, inputs=inputs, check_git=False, stale_local_log=True,
                             **paths) in (wsa.EXIT_PASS, wsa.EXIT_FAIL)
    entry = json.loads(paths["log_path"].read_text())[-1]
    assert entry["description"].startswith("[TRIAL #7 | lokale Log-Kopie veraltet")
    assert entry["metrics"]["stale_local_log"] is True and entry["metrics"]["local_log_entries_before"] == 3


def test_consumed_trial_is_locked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert REAL_TRIAL_CONSUMED is not None and "FAIL" in REAL_TRIAL_CONSUMED and "d32bc66" in REAL_TRIAL_CONSUMED
    _frozen(monkeypatch)
    monkeypatch.setattr(wsa, "TRIAL_CONSUMED", REAL_TRIAL_CONSUMED)
    paths = _paths(tmp_path)
    _log(paths["log_path"], 6)
    assert wsa.execute_trial(confirm_trial=True, spec=TEST_SPEC, inputs=_injected_inputs(0.0, 8), check_git=False,
                             **paths) == wsa.EXIT_CONSUMED
    assert len(json.loads(paths["log_path"].read_text())) == 6 and not paths["summary_path"].exists()


def test_unfrozen_spec_blocks_the_trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wsa, "TRIAL_CONSUMED", None)
    paths = _paths(tmp_path)
    _log(paths["log_path"], 6)
    assert wsa.execute_trial(confirm_trial=True, spec=TEST_SPEC, inputs=_injected_inputs(0.0, 6), check_git=False,
                             **paths) == wsa.EXIT_SPEC
    assert len(json.loads(paths["log_path"].read_text())) == 6


def test_synthetic_runs_never_touch_the_trial_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wsa, "register_trial", lambda *a, **k: pytest.fail("synthetic run registered a trial"))
    out = wsa.run_synthetic(_injected_inputs(0.0, 7), 2, TEST_SPEC, effects=(0.0, 150.0))
    assert out["effects"]["150"]["share_t_ge_1_96"] > out["effects"]["0"]["share_t_ge_1_96"]
