"""Multi-factor feature store (src/features/feature_store.py): leakage, NaN handling, matrix dimensions, formulas.

Offline and synthetic only: every input (10 power zones, commodities, futures, imbalance, temperature, 25 equities,
2 benchmarks) is generated here with the builders of the data layers, so the suite never reads a stored file and never
lays a real feature against a real return.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import commodity_fetcher as cf
from src.data import futures_fetcher as ff
from src.data import imbalance_fetcher as imf
from src.data import weather_fetcher as wf
from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.entsoe_fetcher import delivery_window_utc, publication_schedule
from src.data.power_zone_mapping import DOWNLOAD_ZONES, assignment_for
from src.features import feature_store as fs

MODULE_PATH = Path(fs.__file__)
FROZEN_CONFIG_SHA256 = "2c9c4f9685a22d12e942bbd71f511a6d40fcda4c761c10edf2b65f8cef597355"  # frozen 2026-09-29
SLEEVE = [m.ticker for m in EU_UTILITY_UNIVERSE]
FIRST, LAST = "2020-01-01", "2021-06-10"
SMALL = dataclasses.replace(fs.CONFIG, first_signal_day="2021-02-01", last_signal_day="2021-05-31", clim_years=2,
                            clim_min_years=2)
IMB_GAP_DAY = pd.Timestamp("2021-03-10")        # ES actual missing all day → ES/PT imbalance features NaN on that T
TEMP_GAP = pd.date_range("2021-04-12", "2021-04-20")  # FR temperature missing → stale after 3 days
NOT_LIVE = ("RWE.DE", pd.Timestamp("2021-03-17"))    # RWE without a print → no row on T, no target on T − 1


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic builders
# ---------------------------------------------------------------------------------------------------------------------
def power_frames(seed: int = 0) -> dict[str, pd.DataFrame]:
    """Hourly day-ahead frames of the 10 zones: common random walk + zone offset + noise + daily shape; PT is
    coupled to ES (identical price on ≈ 90 % of the days, as MIBEL)."""
    rng = np.random.default_rng(seed)
    start, end = delivery_window_utc(FIRST, LAST)
    index = pd.date_range(start, end, freq="1h", inclusive="left", tz="UTC")
    schedule = publication_schedule(index)
    days = pd.DatetimeIndex(schedule["delivery_day"])
    unique = days.unique()
    common = 50.0 + np.cumsum(rng.normal(0, 3.0, len(unique)))
    daily = {zone: common + 3.0 * i + rng.normal(0, 6.0, len(unique)) for i, zone in enumerate(DOWNLOAD_ZONES)}
    daily["PT"] = daily["ES"] + rng.normal(0, 4.0, len(unique)) * (rng.random(len(unique)) < 0.1)
    shape = 10.0 * np.sin(2 * np.pi * (index.hour.to_numpy() - 6) / 24.0)
    frames = {}
    for zone in DOWNLOAD_ZONES:
        frame = schedule.copy()
        level = pd.Series(daily[zone], index=unique).reindex(days).to_numpy()
        frame["price_eur_mwh"] = level + shape + rng.normal(0, 2.0, len(index))
        frame["quality"] = "ok"
        frame["zone"] = zone
        frames[zone] = frame
    return frames


def commodity_frames(seed: int = 1) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    lo = (pd.Timestamp(FIRST) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    days = pd.bdate_range(lo, LAST)
    walks = {"ttf": 20.0 * np.exp(np.cumsum(rng.normal(0, 0.02, len(days)))),
             "eua": 25.0 * np.exp(np.cumsum(rng.normal(0, 0.015, len(days)))),
             "coal": 60.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))}
    frames = {}
    for key, values in walks.items():
        prints = pd.Series(values, index=days)
        if key == "coal":
            prints = prints[prints.index <= "2021-04-30"]          # coal series ends (as API2 in 12/2025)
        frame = cf.build_daily_frame(prints, cf.SOURCES[key], FIRST, LAST)
        cf.validate_commodity_frame(frame, cf.SOURCES[key])
        frames[key] = frame
    return frames


def imbalance_frames(seed: int = 2) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    start, end = imf.delivery_window_utc(FIRST, LAST)
    hours = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
    local_day = hours.tz_convert("Europe/Brussels").tz_localize(None).normalize()
    frames = {}
    for zone, z in imf.ZONES.items():
        per_series: dict[str, list[pd.DataFrame]] = {s: [] for s in imf.SERIES}
        for gen in z.gen_types:
            forecast = 3000.0 + 800.0 * np.sin(2 * np.pi * np.arange(len(hours)) / 24.0)
            actual = forecast + rng.normal(0.0, 150.0, len(hours))
            keep = np.ones(len(hours), dtype=bool)
            if zone == "ES":
                keep = local_day != IMB_GAP_DAY
            for series, values, mask in (("actual", actual, keep), ("forecast_da", forecast, np.ones_like(keep)),
                                         ("forecast_id", forecast, np.ones_like(keep))):
                per_series[series].append(pd.DataFrame({"timestamp_utc": hours[mask], "psr_type": imf.PSR_OF_TYPE[gen],
                                                        "value": values[mask], "n_mtu": np.int16(4)}))
        hourly = {s: pd.concat(parts, ignore_index=True) for s, parts in per_series.items()}
        frames[zone] = imf.build_frame(zone, hourly, start, end)
    return frames


def temperature_frames(seed: int = 3) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2019-01-01", LAST, freq="D", name="date")
    season = 10.0 - 8.0 * np.cos(2 * np.pi * (days.dayofyear.to_numpy() - 15) / 365.25)
    wide = pd.DataFrame({p.key: season + rng.normal(0, 2.5, len(days)) for p in wf.WEATHER_POINTS}, index=days)
    for p in wf.points_of("FR"):
        wide.loc[TEMP_GAP, p.key] = np.nan
    zones = wf.zone_frame(wide)
    wf.validate_zone_frame(zones)
    return {z: g.set_index("date") for z, g in zones.groupby("zone")}


def equity_frames(seed: int = 4) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = pd.DatetimeIndex(pd.bdate_range(FIRST, LAST), name="date").as_unit("ns")
    out: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("close", "open", "high", "low")}
    for ticker in [*SLEEVE, fs.SECTOR, fs.MARKET]:
        close = 20.0 * np.exp(np.cumsum(rng.normal(0, 0.012, len(days))))
        open_ = np.concatenate([[20.0], close[:-1]]) * np.exp(rng.normal(0, 0.004, len(days)))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, len(days))))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, len(days))))
        for key, values in (("close", close), ("open", open_), ("high", high), ("low", low)):
            out[key][ticker] = values
    frames = {k: pd.DataFrame(v, index=days) for k, v in out.items()}
    live = pd.DataFrame(True, index=days, columns=SLEEVE)
    live.loc[NOT_LIVE[1], NOT_LIVE[0]] = False
    frames["live"] = live
    return frames


def synthetic_inputs(seed: int = 0) -> fs.FeatureInputs:
    power = power_frames(seed)
    commodities = commodity_frames(seed + 1)
    futures = ff.build_futures_series(commodities, power["DE_LU"], FIRST, LAST)
    eq = equity_frames(seed + 4)
    bench = [fs.SECTOR, fs.MARKET]
    return fs.FeatureInputs(
        power=power, commodities=commodities, futures=futures, imbalance=imbalance_frames(seed + 2),
        temperature=temperature_frames(seed + 3), close=eq["close"][SLEEVE], open=eq["open"][SLEEVE],
        high=eq["high"][SLEEVE], low=eq["low"][SLEEVE], live=eq["live"], bench_close=eq["close"][bench],
        bench_open=eq["open"][bench], bench_high=eq["high"][bench], bench_low=eq["low"][bench], meta={})


@pytest.fixture(scope="module")
def inputs() -> fs.FeatureInputs:
    return synthetic_inputs()


@pytest.fixture(scope="module")
def panel(inputs: fs.FeatureInputs) -> pd.DataFrame:
    return fs.build_panel(inputs, SMALL)


def _row(panel: pd.DataFrame, day: str, ticker: str) -> pd.Series:
    sel = panel[(panel["date"] == pd.Timestamp(day)) & (panel["ticker"] == ticker)]
    assert len(sel) == 1
    return sel.iloc[0]


# ---------------------------------------------------------------------------------------------------------------------
# Registry, configuration, isolation
# ---------------------------------------------------------------------------------------------------------------------
def test_config_is_frozen() -> None:
    assert fs.CONFIG.sha256() == FROZEN_CONFIG_SHA256


def test_feature_registry_and_sets() -> None:
    names = [f.name for f in fs.FEATURES]
    assert len(names) == len(set(names)) == 37
    fund, ctrl, all_ = (set(fs.FEATURE_SETS[k]) for k in (fs.SET_FUND, fs.SET_CTRL, fs.SET_ALL))
    assert fund & ctrl == {"exposure"}
    assert all_ == fund | ctrl == set(names)
    assert all(f.family in (*fs.FAMILIES, fs.FAMILY_STATIC) for f in fs.FEATURES)
    assert {f.family for f in fs.FEATURES if f.feature_set == fs.SET_CTRL} == {fs.FAMILY_EQUITY}
    assert fs.CATEGORICAL_FEATURES == ("exposure",)


def test_config_rejects_inconsistent_mappings() -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(fs.CONFIG, neighbour=(("DE_LU", "DE_LU"),) + fs.CONFIG.neighbour[1:])
    with pytest.raises(ValueError):
        dataclasses.replace(fs.CONFIG, max_age_days=((fs.FAMILY_POWER, 0), (fs.FAMILY_WEATHER, 3),
                                                     (fs.FAMILY_IMBALANCE, 0), (fs.FAMILY_COMMODITY, 5)))
    with pytest.raises(ValueError):
        dataclasses.replace(fs.CONFIG, z_min_obs=100)


def test_module_never_reads_returns_into_features_or_touches_trial_log() -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "register_trial" not in names and "dsr_trial_log" not in source
    assert "legacy_fundamentals" not in source


# ---------------------------------------------------------------------------------------------------------------------
# Matrix dimensions and schema
# ---------------------------------------------------------------------------------------------------------------------
def test_panel_dimensions_and_schema(panel: pd.DataFrame, inputs: fs.FeatureInputs) -> None:
    assert list(panel.columns) == [*fs.ID_COLUMNS, *fs.FEATURE_NAMES, *fs.TARGET_COLUMNS, *fs.SOURCE_COLUMNS]
    assert not panel.duplicated(["date", "ticker"]).any()
    days = pd.DatetimeIndex(panel["date"].unique())
    assert days.min() >= pd.Timestamp(SMALL.first_signal_day) and days.max() <= pd.Timestamp(SMALL.last_signal_day)
    live = inputs.live.reindex(days)
    assert len(panel) == int(live.to_numpy().sum())                   # one row per live ticker per signal day
    assert set(panel["ticker"]) == set(SLEEVE)
    assert not ((panel["ticker"] == NOT_LIVE[0]) & (panel["date"] == NOT_LIVE[1])).any()
    report = fs.validate_panel(panel, SMALL)
    assert report["features"] == 37 and report["tickers"] == 25 and report["rows"] == len(panel)
    x = panel[list(fs.FEATURE_SETS[fs.SET_ALL])].to_numpy(dtype=float)
    assert x.shape == (len(panel), 37) and not np.isinf(x).any()


def test_zone_and_exposure_follow_registry(panel: pd.DataFrame) -> None:
    for ticker, g in panel.groupby("ticker"):
        a = assignment_for(str(ticker))
        assert set(g["zone"]) == {a.zone}
        assert set(g["exposure"]) == {fs.EXPOSURE_CODES[a.exposure]}


# ---------------------------------------------------------------------------------------------------------------------
# Leakage
# ---------------------------------------------------------------------------------------------------------------------
def test_timing_contract_holds(panel: pd.DataFrame) -> None:
    counts = fs.validate_panel_timing(panel, SMALL)
    assert counts["power"] == len(panel) and counts["equity"] == len(panel)
    decision = pd.DatetimeIndex(panel["decision_utc"])
    assert (decision.tz_convert("Europe/Berlin").strftime("%H:%M") == "17:15").all()
    for family in fs.FAMILIES:
        src = pd.DatetimeIndex(panel[f"src_{family}_utc"])
        assert (src[src.notna()] < decision[src.notna()]).all()


def test_power_uses_delivery_day_t_plus_1(panel: pd.DataFrame) -> None:
    src = pd.DatetimeIndex(panel["src_power_utc"]).tz_convert("Europe/Brussels")
    # published by D−1 13:00 → the source is the auction of T for delivery day T + 1
    assert (src.strftime("%H:%M") == "13:00").all()
    assert (src.tz_localize(None).normalize() == pd.DatetimeIndex(panel["date"])).all()


def test_imbalance_and_weather_days(panel: pd.DataFrame) -> None:
    has = panel["src_imbalance_utc"].notna()
    local = pd.DatetimeIndex(panel.loc[has, "src_imbalance_utc"]).tz_convert("Europe/Brussels")
    assert (local.tz_localize(None).normalize() == pd.DatetimeIndex(panel.loc[has, "date"])).all()
    assert (local.strftime("%H:%M") == "17:00").all()                  # post window 12-16 known 17:00
    w = pd.DatetimeIndex(panel["src_weather_utc"].dropna())
    decision = pd.DatetimeIndex(panel.loc[panel["src_weather_utc"].notna(), "decision_utc"])
    assert ((decision - w) > pd.Timedelta(hours=12)).all()             # last complete day ≤ T − 1


def test_commodities_are_settlements_before_t(panel: pd.DataFrame) -> None:
    src = pd.DatetimeIndex(panel["src_commodity_utc"]).tz_convert("Europe/Brussels")
    assert (src.tz_localize(None).normalize() < pd.DatetimeIndex(panel["date"])).all()


def test_perturbation_look_ahead_check(inputs: fs.FeatureInputs, panel: pd.DataFrame) -> None:
    cut = pd.Timestamp("2021-04-07 12:30", tz="UTC")           # between the auction (11:00 UTC) and the decision
    result = fs.look_ahead_check(inputs, cut, SMALL, baseline=panel)
    assert result["identical_before"] and result["rows_before"] > 0
    assert result["share_changed_after"] > 0.5                  # the perturbation has teeth


def test_look_ahead_check_catches_a_leak(inputs: fs.FeatureInputs, panel: pd.DataFrame,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    original = fs.asof_strict

    def leaky(values: pd.DataFrame, avail_col: str, day_col: str | None, decision_utc: pd.DatetimeIndex,
              decision_days: pd.DatetimeIndex, max_age_days: int | None) -> pd.DataFrame:
        return original(values, avail_col, day_col, decision_utc + pd.Timedelta(days=1), decision_days, None)

    monkeypatch.setattr(fs, "asof_strict", leaky)
    with pytest.raises(fs.FeatureLeakageError):
        fs.look_ahead_check(inputs, pd.Timestamp("2021-04-07 12:30", tz="UTC"), SMALL, baseline=panel)


def test_validation_rejects_future_source(panel: pd.DataFrame) -> None:
    bad = panel.copy()
    bad.loc[5, "src_weather_utc"] = bad.loc[5, "decision_utc"] + pd.Timedelta(minutes=1)
    with pytest.raises(fs.FeatureLeakageError):
        fs.validate_panel_timing(bad, SMALL)
    bad = panel.copy()
    bad.loc[7, "src_power_utc"] = pd.NaT
    with pytest.raises(fs.FeatureLeakageError):
        fs.validate_panel_timing(bad, SMALL)


def test_asof_strict_excludes_exact_time_and_stale_values() -> None:
    avail = pd.DatetimeIndex(["2021-01-04 10:00", "2021-01-05 10:00"], tz="UTC")
    values = pd.DataFrame({"v": [1.0, 2.0], "a": avail}, index=pd.DatetimeIndex(["2021-01-04", "2021-01-05"]))
    decision = pd.DatetimeIndex(["2021-01-05 10:00", "2021-01-05 10:01", "2021-01-12 10:00"], tz="UTC")
    days = pd.DatetimeIndex(["2021-01-05", "2021-01-05", "2021-01-12"])
    out = fs.asof_strict(values, "a", None, decision, days, max_age_days=3)
    assert out["v"].tolist()[:2] == [1.0, 2.0]                 # exactly-at-decision value not used
    assert np.isnan(out["v"].iloc[2]) and pd.isna(out["src_utc"].iloc[2])   # 7 days old → stale → NaN
    exact = fs.asof_strict(values, "a", None, decision, days, max_age_days=-1)
    assert exact["v"].isna().all()                              # power rule: source must be D = T + 1


def test_hourly_asof_masks_unpublished_values(inputs: fs.FeatureInputs) -> None:
    table = fs.build_hourly_table(inputs, fs.zone_hourly_margins(inputs), SMALL)
    assert set(table["zone"]) == set(DOWNLOAD_ZONES)
    cut = pd.Timestamp("2021-03-02 11:59", tz="UTC")          # before the auction of 2021-03-02 (13:00 CET)
    seen = fs.hourly_asof(table, cut)
    de = seen[seen["zone"] == "DE_LU"]
    day = pd.DatetimeIndex(de["delivery_day"])
    assert de.loc[day == pd.Timestamp("2021-03-02"), "price_eur_mwh"].notna().all()
    assert de.loc[day == pd.Timestamp("2021-03-03"), "price_eur_mwh"].isna().all()
    assert de.loc[day == pd.Timestamp("2021-03-03"), "css"].isna().all()
    hours = pd.DatetimeIndex(de.index)
    assert de.loc[hours >= cut - pd.Timedelta(hours=1), "re_actual_mw"].isna().all()   # ≥ 1 h after the hour end
    assert de.loc[(hours < cut - pd.Timedelta(hours=3)) & (hours > cut - pd.Timedelta(days=2)),
                  "re_actual_mw"].notna().all()
    assert de.loc[day == pd.Timestamp("2021-03-03"), "re_forecast_da_mw"].isna().all()    # published 02.03. 18:00
    it = seen[seen["zone"] == "IT_NORD"]
    assert it["re_actual_mw"].isna().all() and it["imbalance_zone"].isna().all()
    assert table.loc[table["zone"] == "FR", "temp_c"].notna().mean() > 0.9


# ---------------------------------------------------------------------------------------------------------------------
# NaN handling
# ---------------------------------------------------------------------------------------------------------------------
def test_zones_without_imbalance_are_nan(panel: pd.DataFrame) -> None:
    no_imb = panel["zone"].isin(["IT_NORD", "IT_CSUD", "IT_SUD", "FI"])
    cols = ["imb_z_pre", "imb_z_post", "grid_stress_keur_h", "grid_stress_x"]
    assert panel.loc[no_imb, cols].isna().all().all()
    assert panel.loc[no_imb, "src_imbalance_utc"].isna().all()
    assert panel.loc[~no_imb, "imb_z_post"].notna().mean() > 0.9


def test_missing_input_day_is_nan_not_carried(panel: pd.DataFrame) -> None:
    es = panel[(panel["zone"].isin(["ES", "PT"])) & (panel["date"] == IMB_GAP_DAY)]
    assert len(es) and es[["imb_z_pre", "imb_z_post"]].isna().all().all()
    prev = panel[(panel["zone"] == "ES") & (panel["date"] == IMB_GAP_DAY - pd.offsets.BDay(1))]
    assert prev["imb_z_post"].notna().all()
    fr = panel[panel["zone"] == "FR"].set_index("date")
    # FR temperature missing 12.-20.04.: the missing day is NaN (never the 11.04. value), the 5-day mean stays NaN
    # while its window overlaps the gap
    assert np.isfinite(fr.loc[pd.Timestamp("2021-04-12"), "temp_anom_1d"])        # uses 11.04.
    assert fr.loc[pd.Timestamp("2021-04-13"):pd.Timestamp("2021-04-21"), "temp_anom_1d"].isna().all()
    assert np.isfinite(fr.loc[pd.Timestamp("2021-04-22"), "temp_anom_1d"])        # uses 21.04.
    assert np.isnan(fr.loc[pd.Timestamp("2021-04-22"), "temp_anom_5d"])
    assert np.isfinite(fr.loc[pd.Timestamp("2021-04-27"), "temp_anom_5d"])


def test_coal_tail_is_nan(panel: pd.DataFrame) -> None:
    after = panel[panel["date"] > pd.Timestamp("2021-05-10")]
    assert after[["coal_ret20", "cds_zdow", "cds_margin_share", "css_cds_ratio"]].isna().all().all()
    before = panel[panel["date"] < pd.Timestamp("2021-04-20")]
    assert before["coal_ret20"].notna().all() and before["cds_zdow"].notna().mean() > 0.95


def test_lightgbm_accepts_the_nan_panel(panel: pd.DataFrame) -> None:
    import lightgbm as lgb

    rows = panel[panel["y_sector"].notna()]
    model = lgb.LGBMRegressor(n_estimators=5, num_leaves=4, min_child_samples=20, verbose=-1)
    model.fit(rows[list(fs.FEATURE_NAMES)], rows["y_sector"], categorical_feature=["exposure"])
    assert np.isfinite(model.predict(rows[list(fs.FEATURE_NAMES)])).all()


# ---------------------------------------------------------------------------------------------------------------------
# Formulas and targets
# ---------------------------------------------------------------------------------------------------------------------
def test_garman_klass_forms() -> None:
    o, h, l_, c = np.array([10.0]), np.array([14.0]), np.array([8.0]), np.array([12.0])
    assert fs.garman_klass_level(o, h, l_, c)[0] == pytest.approx(0.5 * 36 - (2 * np.log(2) - 1) * 4)
    assert fs.garman_klass_log(o, h, l_, c)[0] == pytest.approx(
        0.5 * np.log(14 / 8) ** 2 - (2 * np.log(2) - 1) * np.log(12 / 10) ** 2)
    assert fs.garman_klass_level(np.array([-5.0]), np.array([3.0]), np.array([-9.0]), np.array([-1.0]))[0] > 0


def test_intraday_gk_of_css_equals_power(inputs: fs.FeatureInputs) -> None:
    m = fs.hourly_margins(inputs.power["FR"], inputs.commodities)
    css = fs.intraday_gk_variance(m, "css").dropna()
    power = fs.intraday_gk_variance(m, "price_eur_mwh").reindex(css.index)
    assert np.allclose(css.to_numpy(), power.to_numpy())               # fuel term constant within a delivery day
    day = m[pd.DatetimeIndex(m["delivery_day"]) == pd.Timestamp("2021-03-15")]["price_eur_mwh"].to_numpy()
    assert power.loc["2021-03-15"] == pytest.approx(
        fs.garman_klass_level(day[:1], day.max(keepdims=True), day.min(keepdims=True), day[-1:])[0])


def test_z_scores_use_only_prior_values_and_floor() -> None:
    s = pd.Series(np.arange(100, dtype=float), index=pd.date_range("2021-01-01", periods=100))
    z = fs.trailing_z(s, 10, 5, sd_floor=0.0)
    prior = s.iloc[40:50]
    assert z.iloc[50] == pytest.approx((50 - prior.mean()) / prior.std(ddof=1))
    flat = pd.Series(np.r_[np.zeros(60), 0.02], index=pd.date_range("2021-01-01", periods=61))
    assert fs.trailing_z(flat, 60, 40, sd_floor=1.0).iloc[-1] == pytest.approx(0.02)
    w = fs.same_weekday_z(s, 8, 6, sd_floor=0.0)
    lags = s.shift(7).iloc[70], s.iloc[70 - 56:70:7]
    assert w.iloc[70] == pytest.approx((70 - lags[1].mean()) / lags[1].std(ddof=1))
    assert np.isnan(w.iloc[40])                                         # < 6 same-weekday observations


def test_climatology_uses_previous_years_only() -> None:
    days = pd.date_range("2016-01-01", "2021-12-31", freq="D")
    s = pd.Series(np.where(days.year == 2021, 100.0, 1.0), index=days)
    clim = fs.climatology(s, SMALL)
    assert clim.loc["2021-06-15"] == pytest.approx(1.0)                # 2021 itself never enters
    assert np.isnan(clim.loc["2017-06-15"])                              # only one previous year
    leap = pd.Series(np.arange(len(days), dtype=float), index=days)
    assert np.isfinite(fs.climatology(leap, SMALL).loc["2021-02-28"])
    assert fs._shift_years(pd.Timestamp("2020-02-29"), -1) == pd.Timestamp("2019-02-28")


def test_hdd_rule() -> None:
    t = pd.Series([20.0, 15.0, 10.0, np.nan])
    assert fs.hdd(t, SMALL).tolist()[:3] == [0.0, 3.0, 8.0] and np.isnan(fs.hdd(t, SMALL).iloc[3])


def test_targets_and_controls_by_hand(panel: pd.DataFrame, inputs: fs.FeatureInputs) -> None:
    day, nxt, prev = pd.Timestamp("2021-04-15"), pd.Timestamp("2021-04-16"), pd.Timestamp("2021-04-14")
    r = _row(panel, "2021-04-15", "IBE.MC")
    c, b = inputs.close["IBE.MC"], inputs.bench_close[fs.SECTOR]
    r_stock = c[nxt] / c[day] - 1
    assert r["r_stock"] == pytest.approx(r_stock)
    assert r["y_sector"] == pytest.approx(r_stock - (b[nxt] / b[day] - 1))
    assert r["exit_day"] == nxt
    prev2 = pd.Timestamp("2021-04-13")
    assert r["eq_ret1_x"] == pytest.approx(np.log(c[prev] / c[prev2]) - np.log(b[prev] / b[prev2]))
    gap = np.log(inputs.open["IBE.MC"][day] / c[prev]) - np.log(inputs.bench_open[fs.SECTOR][day] / b[prev])
    assert r["eq_gap_x"] == pytest.approx(gap)


def test_target_nan_when_next_print_missing(panel: pd.DataFrame) -> None:
    before = _row(panel, "2021-03-16", NOT_LIVE[0])
    assert np.isnan(before["y_sector"]) and np.isnan(before["r_stock"])


def test_equity_controls_ignore_the_close_of_t(inputs: fs.FeatureInputs, panel: pd.DataFrame) -> None:
    changed = dataclasses.replace(inputs, close=inputs.close.copy(), high=inputs.high.copy(), low=inputs.low.copy())
    day = pd.Timestamp("2021-04-15")
    changed.close.loc[day] *= 1.3
    changed.high.loc[day] *= 1.3
    changed.low.loc[day] *= 1.3
    other = fs.build_panel(changed, SMALL)
    a = panel[panel["date"] == day].set_index("ticker")
    b = other[other["date"] == day].set_index("ticker").reindex(a.index)
    ctrl = [f for f in fs.FEATURE_SETS[fs.SET_CTRL] if f != "exposure"]
    assert np.allclose(a[ctrl].to_numpy(float), b[ctrl].to_numpy(float), equal_nan=True)
    assert not np.allclose(a["r_stock"].to_numpy(float), b["r_stock"].to_numpy(float), equal_nan=True)


# ---------------------------------------------------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------------------------------------------------
def test_store_and_load_roundtrip(panel: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hourly = pd.DataFrame({"zone": ["DE_LU"], "price_eur_mwh": [1.0]},
                          index=pd.DatetimeIndex(["2021-01-01"], tz="UTC", name="timestamp_utc"))
    report = fs.validate_panel(panel, SMALL)
    fs.store_features(panel, hourly, report, {"synthetic": True}, SMALL, tmp_path)
    loaded = fs.load_feature_panel(tmp_path, config=SMALL)
    assert fs.content_sha256(loaded) == fs.content_sha256(panel)
    with pytest.raises(fs.FeatureStoreError):
        fs.load_feature_panel(tmp_path, config=fs.CONFIG)              # other configuration
    path = tmp_path / fs.PANEL_FILE
    path.write_bytes(path.read_bytes()[:-10] + b"0123456789")
    with pytest.raises(fs.FeatureStoreError):
        fs.load_feature_panel(tmp_path, config=SMALL)


def test_content_hash_normalises_nan_and_negative_zero() -> None:
    a = pd.DataFrame({"x": [np.nan, 0.0, 1.0]})
    b = pd.DataFrame({"x": [-np.nan, -0.0, 1.0]})
    assert fs.content_sha256(a) == fs.content_sha256(b)
    assert fs.content_sha256(a) != fs.content_sha256(pd.DataFrame({"x": [np.nan, 0.0, 1.5]}))
