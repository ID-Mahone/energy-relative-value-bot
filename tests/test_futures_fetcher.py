"""Futures data layer (Frontier 2): roll calendar, neutralisation, trading grid, power proxy timing, storage.

Offline and synthetic only - no stored commodity/power file is read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import commodity_fetcher as cf
from src.data import futures_fetcher as ff
from src.data.entsoe_fetcher import delivery_window_utc, publication_schedule


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic builders
# ---------------------------------------------------------------------------------------------------------------------
def commodity_frames(first: str, last: str, *, ttf: pd.Series | None = None, eua: pd.Series | None = None,
                     coal: pd.Series | None = None) -> dict[str, pd.DataFrame]:
    """Validated daily frames of the commodity layer from synthetic prints."""
    lo = (pd.Timestamp(first) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    days = pd.bdate_range(lo, last)
    series = {"ttf": ttf if ttf is not None else pd.Series(20.0 + 0.01 * np.arange(len(days)), index=days),
              "eua": eua if eua is not None else pd.Series(30.0 + 0.001 * np.arange(len(days)), index=days),
              "coal": coal if coal is not None else pd.Series(80.0 + 0.02 * np.arange(len(days)), index=days)}
    frames = {}
    for key, values in series.items():
        frame = cf.build_daily_frame(values.astype(float), cf.SOURCES[key], first, last)
        cf.validate_commodity_frame(frame, cf.SOURCES[key])
        frames[key] = frame
    return frames


def hourly_power(first_day: str, last_day: str, daily: float | dict[str, float] = 50.0) -> pd.DataFrame:
    """Hourly day-ahead frame with the real SDAC schedule; constant price per delivery day."""
    start, end = delivery_window_utc(first_day, last_day)
    index = pd.date_range(start, end, freq="1h", inclusive="left", tz="UTC")
    frame = publication_schedule(index)
    days = pd.DatetimeIndex(frame["delivery_day"]).strftime("%Y-%m-%d")
    if isinstance(daily, dict):
        values = np.array([daily.get(d, 50.0) for d in days], dtype=float)
    else:
        values = np.full(len(index), float(daily))
    frame["price_eur_mwh"] = values
    frame["quality"] = "ok"
    frame["zone"] = "DE_LU"
    return frame


def small_series(first: str = "2019-07-01", last: str = "2019-10-31", **kwargs: pd.Series) -> pd.DataFrame:
    frames = commodity_frames(first, last, **kwargs)
    power = hourly_power((pd.Timestamp(first) - pd.Timedelta(days=3)).strftime("%Y-%m-%d"), last)
    return ff.build_futures_series(frames, power, first, last)


# ---------------------------------------------------------------------------------------------------------------------
# Registry and calendar
# ---------------------------------------------------------------------------------------------------------------------
def test_registry_marks_the_power_proxy_as_not_tradeable() -> None:
    assert ff.tradeable_legs() == ("ttf", "eua", "coal")
    assert ff.INSTRUMENTS["power"].tradeable is False
    assert ff.INSTRUMENTS["ttf"].lot_size == 730.0 and ff.INSTRUMENTS["eua"].lot_size == 1000.0
    assert ff.INSTRUMENTS["ttf"].roll_offsets == (-2, -1, 0) and ff.INSTRUMENTS["coal"].roll_offsets == (-1, 0, 1)
    assert ff.INSTRUMENTS["eua"].roll_offsets == () and ff.INSTRUMENTS["power"].roll_offsets == ()


def test_roll_window_is_anchored_on_the_first_weekday_of_the_month() -> None:
    # September 2019 starts on Monday 2019-09-02; June 2019 starts on a Saturday → first weekday Monday 06-03
    ttf = ff.roll_days((-2, -1, 0), "2019-08-15", "2019-09-15")
    assert {"2019-08-29", "2019-08-30", "2019-09-02"} <= set(ttf.strftime("%Y-%m-%d"))
    assert "2019-09-03" not in set(ttf.strftime("%Y-%m-%d"))
    coal = ff.roll_days((-1, 0, 1), "2019-05-15", "2019-06-15")
    assert {"2019-05-31", "2019-06-03", "2019-06-04"} <= set(coal.strftime("%Y-%m-%d"))
    assert len(ff.roll_days((), "2019-01-01", "2019-12-31")) == 0


def test_roll_flag_catches_a_window_day_skipped_by_a_holiday_gap() -> None:
    grid = pd.DatetimeIndex(["2019-08-28", "2019-09-03", "2019-09-04"])      # 08-29 … 09-02 not trading days
    window = ff.roll_days((-2, -1, 0), "2019-08-01", "2019-09-30")
    assert ff.roll_flags(grid, window).tolist() == [False, True, False]


def test_neutralised_changes() -> None:
    price = np.array([10.0, 11.0, 15.0, 14.0, np.nan, 13.0])
    roll = np.array([False, False, True, False, False, False])
    chg, logchg = ff.neutralised_changes(price, roll)
    assert np.isnan(chg[0]) and chg[1] == pytest.approx(1.0) and chg[2] == 0.0 and chg[3] == pytest.approx(-1.0)
    assert np.isnan(chg[4]) and np.isnan(chg[5]) and logchg[2] == 0.0
    assert logchg[1] == pytest.approx(np.log(1.1))
    _, lg = ff.neutralised_changes(np.array([5.0, -2.0, 3.0]), np.zeros(3, dtype=bool))
    assert np.isnan(lg[1]) and np.isnan(lg[2])                                  # negative power price → no log


# ---------------------------------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------------------------------
def test_grid_needs_an_own_ttf_and_eua_print() -> None:
    days = pd.bdate_range("2019-06-20", "2019-07-31")
    eua = pd.Series(25.0, index=days).drop(pd.Timestamp("2019-07-10"))        # EUA holiday → ffill, not traded
    frame = small_series("2019-07-01", "2019-07-31", eua=eua)
    assert pd.Timestamp("2019-07-10") not in frame.index
    assert set(frame["ttf_quality"]) == {"ok"} and set(frame["eua_quality"]) == {"ok"}
    assert (frame.index.dayofweek < 5).all()


def test_roll_jump_is_neutralised_but_the_level_is_kept() -> None:
    days = pd.bdate_range("2019-06-20", "2019-10-31")
    ttf = pd.Series(10.0, index=days)
    ttf[ttf.index >= "2019-08-30"] = 13.0                                      # contract switch on the last weekday
    ttf[ttf.index >= "2019-09-10"] = 13.5                                      # a real move later
    frame = small_series("2019-07-01", "2019-10-31", ttf=ttf)
    assert frame.loc["2019-08-30", "ttf_roll"] and frame.loc["2019-08-30", "ttf_chg"] == 0.0
    assert frame.loc["2019-08-30", "ttf_price"] == 13.0
    assert frame.loc["2019-09-10", "ttf_chg"] == pytest.approx(0.5) and not frame.loc["2019-09-10", "ttf_roll"]
    assert frame["ttf_chg"].sum() == pytest.approx(0.5)                        # the 3.0 splice gap is gone
    assert not frame["eua_roll"].any() and not frame["power_roll"].any()


def test_power_proxy_is_the_baseload_of_delivery_day_t_published_the_day_before() -> None:
    frames = commodity_frames("2019-07-01", "2019-07-31")
    power = hourly_power("2019-06-28", "2019-07-31", {"2019-07-08": 80.0, "2019-07-09": 20.0})
    frame = ff.build_futures_series(frames, power, "2019-07-01", "2019-07-31")
    assert frame.loc["2019-07-08", "power_price"] == 80.0 and frame.loc["2019-07-09", "power_price"] == 20.0
    published = frame.loc["2019-07-08", "power_available_utc"]
    assert published == pd.Timestamp("2019-07-07 11:00", tz="UTC")               # D−1 13:00 CEST (a Sunday)
    assert (frame["power_available_utc"] < frame["ttf_available_utc"]).all()
    assert frame.loc["2019-07-09", "power_chg"] == pytest.approx(-60.0)


def test_incomplete_power_day_is_missing_not_filled() -> None:
    frames = commodity_frames("2019-07-01", "2019-07-31")
    power = hourly_power("2019-06-28", "2019-07-31")
    hole = pd.DatetimeIndex(power["delivery_day"]) == pd.Timestamp("2019-07-15")
    power.loc[power.index[hole][5], "price_eur_mwh"] = np.nan
    frame = ff.build_futures_series(frames, power, "2019-07-01", "2019-07-31")
    assert np.isnan(frame.loc["2019-07-15", "power_price"]) and frame.loc["2019-07-15", "power_quality"] == "missing"
    assert np.isnan(frame.loc["2019-07-16", "power_chg"])


def test_wrong_unit_or_currency_is_rejected() -> None:
    frames = commodity_frames("2019-07-01", "2019-07-31")
    frames["ttf"] = frames["ttf"].assign(unit="USD/MMBtu")
    with pytest.raises(ff.FuturesDataError, match="Währung/Einheit"):
        ff.build_futures_series(frames, hourly_power("2019-06-28", "2019-07-31"), "2019-07-01", "2019-07-31")


# ---------------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------------
def test_validation_catches_an_unneutralised_roll_change() -> None:
    days = pd.bdate_range("2019-06-20", "2019-10-31")
    ttf = pd.Series(10.0, index=days)
    ttf[ttf.index >= "2019-08-30"] = 13.0
    frame = small_series("2019-07-01", "2019-10-31", ttf=ttf)
    broken = frame.copy()
    broken.loc["2019-08-30", "ttf_chg"] = 3.0
    with pytest.raises(ff.FuturesDataError, match="Roll"):
        ff.validate_futures_frame(broken)
    flags = frame.copy()
    flags.loc["2019-08-30", "ttf_roll"] = False
    with pytest.raises(ff.FuturesDataError, match="Roll-Flags"):
        ff.validate_futures_frame(flags)


def test_validation_catches_power_published_after_the_close() -> None:
    frame = small_series("2019-07-01", "2019-07-31")
    late = frame.copy()
    late.loc["2019-07-10", "power_available_utc"] = late.loc["2019-07-10", "ttf_available_utc"] + pd.Timedelta(hours=1)
    with pytest.raises(ff.FuturesDataError, match="Look-Ahead"):
        ff.validate_futures_frame(late)


def test_validation_catches_a_forward_filled_grid_day() -> None:
    frame = small_series("2019-07-01", "2019-07-31")
    bad = frame.copy()
    bad["eua_quality"] = bad["eua_quality"].astype(object)
    bad.loc["2019-07-10", "eua_quality"] = "ffill"
    with pytest.raises(ff.FuturesDataError, match="eua"):
        ff.validate_futures_frame(bad)


# ---------------------------------------------------------------------------------------------------------------------
# Diagnostics and storage
# ---------------------------------------------------------------------------------------------------------------------
def test_eua_basis_reports_the_carry_saw_tooth() -> None:
    days = pd.bdate_range("2023-01-02", "2023-12-29")
    icap = pd.Series(100.0, index=days)
    spot = icap * (1 - 0.03 * (12 - days.month) / 11)                          # −3 % in January, 0 in December
    frames = {"eua": cf.build_daily_frame(spot, cf.SOURCES["eua"], "2023-01-02", "2023-12-29"),
              "icap": cf.build_daily_frame(icap, cf.SOURCES["eua_icap"], "2023-01-02", "2023-12-29")}
    basis = ff.eua_basis_vs_icap(frames["eua"], frames["icap"])
    assert basis["2023"]["jan"] == pytest.approx(-3.0, abs=1e-6) and basis["2023"]["dec"] == pytest.approx(0.0)


def test_store_load_round_trip_and_checksum(tmp_path: Path) -> None:
    frame = small_series("2019-07-01", "2019-10-31")
    manifest = ff.store_series(frame, {"coverage": ff.coverage_report(frame), "roll": ff.roll_report(frame)},
                               tmp_path, "2019-07-01", "2019-10-31")
    loaded = ff.load_futures_series(tmp_path)
    pd.testing.assert_frame_equal(loaded, frame, check_freq=False)
    assert manifest["instruments"]["power"]["tradeable"] is False
    assert ff.run_verify(tmp_path) == 0
    path = tmp_path / ff.SERIES_FILE
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ff.FuturesDataError, match="SHA-256"):
        ff.load_futures_series(tmp_path)
