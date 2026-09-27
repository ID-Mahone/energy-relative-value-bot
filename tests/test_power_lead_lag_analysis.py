"""Lead-lag / event-study module (src/analysis/power_lead_lag_analysis.py).

Offline and synthetic only: no ENTSO-E file and no equity snapshot is read, so the suite never touches the real
power ↔ equity relation (the specification is frozen before the first real run - blind analysis).
"""

from __future__ import annotations

import ast
import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis import power_lead_lag_analysis as pla
from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.entsoe_fetcher import delivery_window_utc, publication_schedule

MODULE_PATH = Path(pla.__file__)
FROZEN_SPEC_SHA256 = "bfe26bddfadb1e8c9bf455ccf76f6f7f1827378cb247db586a2ad73823e241ea"  # registered 2026-09-27


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic builders
# ---------------------------------------------------------------------------------------------------------------------
def hourly_prices(first_day: str, last_day: str, daily: pd.Series | float | None = None,
                  drop_hours: Sequence[pd.Timestamp] = ()) -> pd.DataFrame:
    """Hourly frame shaped like ``load_power_prices``: every hour of a day carries that day's baseload."""
    start, end = delivery_window_utc(first_day, last_day)
    index = pd.date_range(start, end, freq="1h", inclusive="left", tz="UTC")
    frame = publication_schedule(index)
    if daily is None or isinstance(daily, (int, float)):
        frame["price_eur_mwh"] = 50.0 if daily is None else float(daily)
    else:
        frame["price_eur_mwh"] = frame["delivery_day"].map(daily).astype(float)
    frame.loc[frame.index.isin(list(drop_hours)), "price_eur_mwh"] = np.nan
    return frame


def business_grid(first: str, last: str, holidays: Sequence[str] = ()) -> pd.DatetimeIndex:
    days = pd.bdate_range(first, last)
    return pd.DatetimeIndex(days[~days.isin(pd.DatetimeIndex(holidays))]).as_unit("ns")


def small_table(tickers: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """ticker → (zone, firm type) with the columns of ``ticker_table``."""
    rows = [{"ticker": t, "zone": z, "region": pla.REGION_OF_ZONE[z], "exposure": "x", "fit": "x", "firm_type": f}
            for t, (z, f) in tickers.items()]
    return pd.DataFrame(rows).set_index("ticker")


def baseload_series(grid: pd.DatetimeIndex, values: np.ndarray) -> pd.DataFrame:
    """Baseload frame on grid days (as ``daily_baseload`` returns it)."""
    pub = pd.DatetimeIndex(grid - pd.Timedelta(days=1) + pd.Timedelta(hours=13)).tz_localize(pla.MARKET_TZ)
    return pd.DataFrame({"baseload": values, "published_by_utc": pub.tz_convert("UTC")}, index=grid)


# ---------------------------------------------------------------------------------------------------------------------
# Registry, specification, isolation
# ---------------------------------------------------------------------------------------------------------------------
def test_firm_types_follow_the_registered_exposures() -> None:
    table = pla.ticker_table()
    assert table.index.tolist() == [m.ticker for m in EU_UTILITY_UNIVERSE]
    assert table["firm_type"].value_counts().to_dict() == {"generators": 17, "networks": 7, "grid_retail": 1}
    for ticker in ("RWE.DE", "EDP.LS", "ENEL.MI", "EDPR.LS", "SLR.MC"):
        assert pla.firm_type(ticker) == pla.FIRM_GENERATORS
    for ticker in ("RED.MC", "TRN.MI", "SRG.MI", "ENG.MC", "ELI.BR", "RENE.LS", "IG.MI"):
        assert pla.firm_type(ticker) == pla.FIRM_NETWORKS
    assert pla.firm_type("EOAN.DE") == pla.FIRM_GRID_RETAIL
    assert set(table["zone"]) <= set(pla.REGION_OF_ZONE)
    assert pla.REGION_OF_ZONE["ES"] == pla.REGION_OF_ZONE["PT"]
    assert pla.REGION_OF_ZONE["DE_LU"] == pla.REGION_OF_ZONE["AT"]


def test_specification_is_frozen() -> None:
    assert pla.SPEC.sha256() == FROZEN_SPEC_SHA256, "Spezifikation geändert: neue Registrierung nötig"
    assert pla.SPEC.event_threshold == 0.30 and pla.SPEC.event_window == (-1, 5) and pla.SPEC.ma_window == 20
    with pytest.raises(ValueError, match="Tag 0"):
        pla.LeadLagSpec(event_window=(1, 5), car_windows=())
    with pytest.raises(ValueError, match="Schätzfenster"):
        pla.LeadLagSpec(estimation_window=(-100, 0))
    with pytest.raises(ValueError, match="überlappen"):
        pla.LeadLagSpec(decluster_gap=3)


def test_module_never_touches_the_trial_log() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body
                  and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    strings = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
               and isinstance(node.value, str) and id(node) not in docstrings]
    assert not any("dsr" in module or "legacy_fundamentals" in module for module in imported)
    assert not names & {"DSR_TRIAL_LOG_PATH", "register_trial"}
    assert not any("dsr_trial_log.json" in s and "untouched" not in s and "unverändert" not in s for s in strings)


# ---------------------------------------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------------------------------------
def test_close_is_1730_cet_cest() -> None:
    closes = pla.close_utc(pd.DatetimeIndex(["2024-01-15", "2024-07-15"]))
    assert [c.strftime("%H:%M") for c in closes] == ["16:30", "15:30"]


def test_daily_baseload_handles_dst_and_missing_hours() -> None:
    frame = hourly_prices("2024-03-29", "2024-04-02")  # 2024-03-31 has 23 hours
    frame.loc[frame["delivery_day"] == pd.Timestamp("2024-03-29"), "price_eur_mwh"] = np.arange(24.0)
    missing_hour = frame.index[frame["delivery_day"] == pd.Timestamp("2024-04-01")][5]
    frame.loc[missing_hour, "price_eur_mwh"] = np.nan
    base = pla.daily_baseload(frame)
    assert base.loc["2024-03-31", "n_hours"] == 23 and base.loc["2024-03-31", "complete"]
    assert base.loc["2024-03-29", "baseload"] == pytest.approx(11.5)
    assert np.isnan(base.loc["2024-04-01", "baseload"])
    assert base.loc["2024-04-02", "published_by_utc"] == pd.Timestamp("2024-04-01 11:00", tz="UTC")
    broken = frame.copy()
    broken.iloc[3, broken.columns.get_loc("published_by_utc")] += pd.Timedelta(hours=1)
    with pytest.raises(pla.LeadLagDataError, match="nicht konstant"):
        pla.daily_baseload(broken)


def test_signal_days_exclude_fridays_and_days_before_holidays() -> None:
    grid = business_grid("2024-01-01", "2024-04-30", holidays=["2024-03-29", "2024-04-01"])  # Easter
    base = pla.daily_baseload(hourly_prices("2023-12-01", "2024-04-30"))
    signal = pla.build_power_signal(base, grid)
    assert (signal.index.dayofweek < 4).all()                                     # Mon-Thu only
    assert (pd.DatetimeIndex(signal["target_day"]) - signal.index == pd.Timedelta(days=1)).all()
    assert pd.Timestamp("2024-03-28") not in signal.index                          # Thursday before Good Friday
    assert pd.Timestamp("2024-04-02") in signal.index                              # Tuesday after Easter Monday
    assert pd.Timestamp("2024-04-01") not in signal.index                          # holiday is no grid day
    tuesday = signal.loc["2024-04-02"]
    assert tuesday["published_by_utc"] == pd.Timestamp("2024-04-02 11:00", tz="UTC")
    assert tuesday["prev_close_utc"] < tuesday["published_by_utc"] < tuesday["close_utc"]


def test_deviation_uses_the_20_trading_days_before_the_target_day() -> None:
    grid = business_grid("2024-01-01", "2024-03-29")
    values = np.full(len(grid), 50.0)
    target = grid.get_loc(pd.Timestamp("2024-03-06"))                             # a Wednesday
    values[target - 20:target] = np.linspace(40.0, 60.0, 20)                       # MA20 = 50
    values[target - 21] = 1_000.0                                                  # outside the window
    values[target] = 65.0
    signal = pla.build_power_signal(baseload_series(grid, values), grid)
    row = signal.loc["2024-03-05"]
    assert row["ma"] == pytest.approx(50.0)
    assert row[pla.SIGNAL_DEVIATION] == pytest.approx(0.30)
    assert row[pla.SIGNAL_DOD] == pytest.approx(65.0 / 60.0 - 1.0)
    target_pos = grid.get_indexer(pd.DatetimeIndex(signal["target_day"]))
    assert signal[pla.SIGNAL_DEVIATION][target_pos < 20].isna().all()              # MA needs 20 prior days
    assert signal[pla.SIGNAL_DEVIATION][target_pos >= 20].notna().all()


def test_signal_has_no_look_ahead() -> None:
    grid = business_grid("2023-01-02", "2024-06-28")
    rng = np.random.default_rng(1)
    values = 50.0 + rng.normal(0, 10, len(grid))
    reference = pla.build_power_signal(baseload_series(grid, values), grid)
    cut = grid.get_loc(pd.Timestamp("2024-01-10"))
    future = values.copy()
    future[cut + 1:] = rng.normal(500, 200, len(grid) - cut - 1)                   # rewrite everything after the cut
    perturbed = pla.build_power_signal(baseload_series(grid, future), grid)
    known = reference["target_day"] <= grid[cut]
    pd.testing.assert_frame_equal(reference[known], perturbed[known])
    assert not np.allclose(reference.loc[~known, pla.SIGNAL_DEVIATION].dropna(),
                           perturbed.loc[~known, pla.SIGNAL_DEVIATION].dropna())


def test_price_floor_blocks_percentage_changes_on_tiny_denominators() -> None:
    grid = business_grid("2024-01-01", "2024-03-29")
    values = np.full(len(grid), 3.0)
    values[-1] = 40.0
    signal = pla.build_power_signal(baseload_series(grid, values), grid)
    assert signal[pla.SIGNAL_DEVIATION].isna().all() and signal[pla.SIGNAL_DOD].isna().all()   # MA20 = B(T) = 3
    values = np.full(len(grid), 50.0)
    values[40] = 2.0
    signal = pla.build_power_signal(baseload_series(grid, values), grid)
    assert np.isnan(signal.loc[grid[40], pla.SIGNAL_DOD]) and signal[pla.SIGNAL_DOD].notna().sum() > 30


@pytest.mark.parametrize("shift,match", [(pd.Timedelta(hours=5), "Look-Ahead"), (pd.Timedelta(hours=-24), "Placebo")])
def test_timing_violations_fail_loud(shift: pd.Timedelta, match: str) -> None:
    grid = business_grid("2024-01-01", "2024-03-29")
    signal = pla.build_power_signal(baseload_series(grid, np.full(len(grid), 50.0)), grid)
    broken = signal.copy()
    broken["published_by_utc"] = broken["published_by_utc"] + shift
    with pytest.raises(pla.LeadLagDataError, match=match):
        pla.validate_signal_timing(broken)


# ---------------------------------------------------------------------------------------------------------------------
# Returns and benchmark
# ---------------------------------------------------------------------------------------------------------------------
def test_grid_returns_roll_holidays_into_the_next_live_day() -> None:
    grid = business_grid("2024-01-01", "2024-01-31")
    close = pd.DataFrame({"A": np.linspace(100, 130, len(grid)), "B": 100.0}, index=grid)
    live = pd.DataFrame(True, index=grid, columns=["A", "B"])
    live.loc[grid[5], "A"] = False                                                 # local holiday of A
    live.loc[grid[10:17], "B"] = False                                             # 7-day suspension of B
    ret = pla.grid_returns(close, live, grid, max_gap=5)
    assert np.isnan(ret.loc[grid[5], "A"])
    assert ret.loc[grid[6], "A"] == pytest.approx(close.loc[grid[6], "A"] / close.loc[grid[4], "A"] - 1)
    assert np.isnan(ret.loc[grid[17], "B"])                                        # gap 8 > 5 grid days
    assert np.isnan(ret.iloc[0]).all()
    with pytest.raises(pla.LeadLagDataError, match="nicht-positive"):
        pla.grid_returns(close.assign(A=0.0), live, grid)


def test_leave_region_out_benchmark_excludes_the_own_region() -> None:
    grid = business_grid("2024-01-01", "2024-01-10")
    ret = pd.DataFrame({"ES1": 0.01, "PT1": 0.03, "DE1": -0.02, "IT1": 0.04}, index=grid)
    regions = {"ES1": "IBERIA", "PT1": "IBERIA", "DE1": "DE_AT", "IT1": "IT"}
    bench = pla.leave_region_out_benchmark(ret, regions)
    assert bench["ES1"].iloc[0] == pytest.approx(0.01) and bench["PT1"].iloc[0] == pytest.approx(0.01)
    assert bench["DE1"].iloc[0] == pytest.approx((0.01 + 0.03 + 0.04) / 3)


# ---------------------------------------------------------------------------------------------------------------------
# Cross-correlation: the lag bookkeeping recovers an injected reaction
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("reaction_lag", [0, 2])
def test_cross_correlation_peaks_at_the_injected_lag(reaction_lag: int) -> None:
    rng = np.random.default_rng(7)
    grid = business_grid("2019-01-01", "2023-12-29")
    signal = pla.build_power_signal(baseload_series(grid, 50.0 * np.exp(rng.normal(0, 0.25, len(grid)))), grid)
    table = small_table({"G1": ("ES", "generators"), "G2": ("ES", "generators"), "N1": ("ES", "networks")})
    returns = pd.DataFrame(rng.normal(0, 0.01, (len(grid), 3)), index=grid, columns=table.index)
    positions = grid.get_indexer(signal.index) + reaction_lag
    inside = positions < len(grid)
    x = signal[pla.SIGNAL_DEVIATION].fillna(0.0).to_numpy()[inside]
    for ticker in ("G1", "G2"):
        returns.iloc[positions[inside], returns.columns.get_loc(ticker)] += 0.02 * x
    xcorr = pla.cross_correlations({"ES": signal}, {pla.RETURN_RAW: returns}, table, grid)
    g1 = xcorr[(xcorr["ticker"] == "G1") & (xcorr["signal"] == pla.SIGNAL_DEVIATION)].set_index("lag")
    assert g1["pearson_r"].idxmax() == reaction_lag and g1.loc[reaction_lag, "pearson_r"] > 0.3
    assert g1.loc[reaction_lag, "bh_reject"] and abs(g1.loc[-1, "pearson_r"]) < 0.1
    n1 = xcorr[(xcorr["ticker"] == "N1") & (xcorr["signal"] == pla.SIGNAL_DEVIATION)]
    assert not n1["bh_reject"].any()
    pooled = pla.pooled_correlations({"ES": signal}, {pla.RETURN_RAW: returns}, table, grid)
    gen = pooled[(pooled["group"] == "generators") & (pooled["signal"] == pla.SIGNAL_DEVIATION)].set_index("lag")
    assert gen["slope"].idxmax() == reaction_lag and gen.loc[reaction_lag, "p_dk"] < 1e-6
    assert gen.loc[reaction_lag, "n_tickers"] == 2


# ---------------------------------------------------------------------------------------------------------------------
# Event study
# ---------------------------------------------------------------------------------------------------------------------
def test_events_are_declustered_per_zone() -> None:
    grid = business_grid("2024-01-01", "2024-06-28")
    signal = pd.DataFrame({pla.SIGNAL_DEVIATION: 0.0, "baseload_target": 50.0, "ma": 50.0}, index=grid)
    for day, value in [(10, 0.35), (12, 0.5), (16, -0.4), (17, -0.31), (30, 0.29), (40, -0.30)]:
        signal.iloc[day, 0] = value
    events = pla.detect_events(signal, grid, threshold=0.30, gap=7)
    assert events["pos"].tolist() == [10, 17, 40]                                  # 12, 16 inside the gap
    assert events["sign"].tolist() == [pla.SIGN_SPIKE, pla.SIGN_DROP, pla.SIGN_DROP]
    assert events.attrs["n_raw"] == 5


def _event_fixture(n_days: int = 700) -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(3)
    grid = business_grid("2020-01-01", "2023-12-29")[:n_days]
    table = small_table({"G1": ("ES", "generators"), "N1": ("ES", "networks"), "D1": ("DE_LU", "generators")})
    bench = pd.DataFrame({t: rng.normal(0, 0.01, len(grid)) for t in table.index}, index=grid)
    bench["N1"] = bench["G1"]                                                      # same region, same benchmark
    returns = 0.0002 + 0.8 * bench + rng.normal(0, 0.002, bench.shape)
    positions = [300, 400, 500, 600]
    events = {"ES": pd.DataFrame({"day0": grid[positions], "pos": positions, "deviation": 0.5, "sign": pla.SIGN_SPIKE,
                                  "baseload_target": 75.0, "ma": 50.0})}
    for p in positions:
        returns.iloc[p, returns.columns.get_loc("G1")] += 0.03                      # day 0
        returns.iloc[p + 2, returns.columns.get_loc("G1")] += 0.01                  # drift on day +2
        returns.iloc[p, returns.columns.get_loc("N1")] += 0.005
    return grid, table, returns, bench, events


def test_market_model_recovers_injected_abnormal_returns() -> None:
    grid, table, returns, bench, events = _event_fixture()
    cars = pla.event_abnormal_returns(events, returns, bench, table, grid, model=pla.MODEL_MARKET)
    g1 = cars[cars["ticker"] == "G1"]
    assert len(g1) == 4 and set(cars["ticker"]) == {"G1", "N1"}                    # D1 has no DE_LU event
    assert g1["beta"].mean() == pytest.approx(0.8, abs=0.05)
    assert g1["car_[0,0]"].mean() == pytest.approx(0.03, abs=0.003)
    assert g1["car_[+1,+5]"].mean() == pytest.approx(0.01, abs=0.005)
    assert g1["car_[-1,-1]"].abs().max() < 0.01
    assert g1["car_[-1,+5]"].mean() == pytest.approx(0.04, abs=0.008)
    summary = pla.summarize_car(g1, "car_[0,0]")
    assert summary["n_dates"] == 4 and summary["t"] > 5
    contrast = pla.generator_network_contrast(cars)
    row = contrast[(contrast["window"] == "[0,0]")].iloc[0]
    assert row["caar"] == pytest.approx(0.025, abs=0.003) and row["zones"] == "ES"
    const = pla.event_abnormal_returns(events, returns, bench, table, grid, model=pla.MODEL_CONSTANT_MEAN)
    assert (const["beta"] == 0).all() and len(const) == len(cars)


def test_events_without_full_estimation_or_event_window_are_skipped() -> None:
    grid, table, returns, bench, _ = _event_fixture()
    early_late = {"ES": pd.DataFrame({"day0": grid[[100, len(grid) - 3]], "pos": [100, len(grid) - 3],
                                      "deviation": 0.5, "sign": pla.SIGN_SPIKE, "baseload_target": 1.0, "ma": 1.0})}
    assert pla.event_abnormal_returns(early_late, returns, bench, table, grid).empty
    sparse = returns.copy()
    sparse.iloc[:450, sparse.columns.get_loc("G1")] = np.nan                        # 40 estimation obs left
    events = {"ES": pd.DataFrame({"day0": grid[[500]], "pos": [500], "deviation": 0.5, "sign": pla.SIGN_SPIKE,
                                  "baseload_target": 1.0, "ma": 1.0})}
    cars = pla.event_abnormal_returns(events, sparse, bench, table, grid)
    assert set(cars["ticker"]) == {"N1"}                                           # G1: < 120 estimation obs


def test_car_inference_is_clustered_by_event_date() -> None:
    frame = pd.DataFrame({"day0": ["d1", "d1", "d1", "d2", "d3"], "car": [0.01, 0.01, 0.01, -0.01, 0.02]})
    summary = pla.summarize_car(frame, "car")
    assert summary["n_obs"] == 5 and summary["n_dates"] == 3
    assert summary["caar"] == pytest.approx((0.01 - 0.01 + 0.02) / 3)
    assert summary["mean_pooled"] == pytest.approx(0.008)


# ---------------------------------------------------------------------------------------------------------------------
# End to end on a synthetic sleeve (25 names, 10 zones)
# ---------------------------------------------------------------------------------------------------------------------
def synthetic_inputs(seed: int = 11) -> pla.AnalysisInputs:
    rng = np.random.default_rng(seed)
    grid = business_grid("2021-01-04", "2022-12-30")
    tickers = [m.ticker for m in EU_UTILITY_UNIVERSE]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.012, (len(grid), len(tickers))), axis=0)),
                         index=grid, columns=tickers)
    live = pd.DataFrame(True, index=grid, columns=tickers)
    live.iloc[:60, tickers.index("IG.MI")] = False                                 # late listing
    days = pd.date_range("2020-12-01", "2022-12-30", freq="D")
    power = {}
    for zone in sorted(pla.REGION_OF_ZONE):
        level = 60 * np.exp(np.cumsum(rng.normal(0, 0.05, len(days))))
        shocks = rng.random(len(days)) < 0.03
        level[shocks] *= rng.choice([0.4, 1.8], shocks.sum())
        power[zone] = hourly_prices(str(days[0].date()), str(days[-1].date()), pd.Series(level, index=days))
    return pla.AnalysisInputs(close=close, live=live, power=power, meta={"snapshot": {"dir": "synthetic"}})


def test_run_analysis_end_to_end_and_reports(tmp_path: Path) -> None:
    result = pla.run_analysis(synthetic_inputs())
    assert set(result["signals"]) == set(pla.REGION_OF_ZONE)
    assert len(result["xcorr"]) == 25 * 2 * 2 * 5
    assert not result["cars"].empty and set(result["cars"]["model"]) == set(pla.MODELS)
    assert result["n_tests"]["cross_correlation_per_ticker"] <= 500
    json_path, md_path = tmp_path / "summary.json", tmp_path / "report.md"
    md_path.write_text(f"alt\n{pla.MANUAL_BEGIN}\n## 0. Befund\nHANDGESCHRIEBEN\n{pla.MANUAL_END}\nalt\n",
                       encoding="utf-8")
    summary = pla.write_outputs(result, json_path, md_path, commit="abc123")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["spec_sha256"] == pla.SPEC.sha256() and loaded["code_commit"] == "abc123"
    assert loaded["n_tests"]["total"] == summary["n_tests"]["total"] > 0
    assert "generators" in loaded["headline"]["pooled_correlation_deviation"]
    report = md_path.read_text(encoding="utf-8")
    assert "HANDGESCHRIEBEN" in report and report.count(pla.MANUAL_BEGIN) == 1 and "alt\n" not in report
    assert "## 4. Event-Study" in report and "Lag -1 (Placebo)" in report


def test_noise_produces_no_false_discoveries() -> None:
    result = pla.run_analysis(synthetic_inputs(seed=5))
    xcorr = result["xcorr"]
    assert xcorr["bh_reject"].sum() <= 2
    assert (xcorr["hac_p"] < 0.05).mean() < 0.12


def test_load_inputs_refuses_a_zone_without_price_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tickers = [m.ticker for m in EU_UTILITY_UNIVERSE]
    grid = business_grid("2024-01-01", "2024-01-31")
    fake = SimpleNamespace(
        tickers=tickers, manifest={"snapshot_id": "x", "content_sha256": {"adjusted": "y"}}, fingerprint="f",
        wide=lambda field: pd.DataFrame(1.0, index=grid, columns=tickers),
        live=lambda: pd.DataFrame(True, index=grid, columns=tickers))
    monkeypatch.setattr(pla, "load_snapshot", lambda directory, verify=True: fake)
    zones = {z: {"file": f"{z}.parquet", "sha256": "s"} for z in pla.REGION_OF_ZONE if z != "FI"}
    monkeypatch.setattr(pla, "read_manifest", lambda directory: {"zones": zones})
    with pytest.raises(pla.LeadLagDataError, match="FI"):
        pla.load_inputs(tmp_path, tmp_path)
    missing_ticker = SimpleNamespace(**{**fake.__dict__, "tickers": tickers[1:]})
    monkeypatch.setattr(pla, "load_snapshot", lambda directory, verify=True: missing_ticker)
    with pytest.raises(pla.LeadLagDataError, match="RWE.DE"):
        pla.load_inputs(tmp_path, tmp_path)
