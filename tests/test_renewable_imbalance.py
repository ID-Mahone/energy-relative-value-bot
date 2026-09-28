"""Frontier 3 - renewable imbalance & grid shock engine (src/analysis/renewable_imbalance_engine.py).

Offline and synthetic only: no imbalance file, no snapshot, no 1h file and no trial log is read, so the suite never
touches the real imbalance ↔ equity relation. ``test_specification_is_frozen`` pins the SHA-256 of the specification
that was committed before the first run on real equity returns (blind analysis, as §4g-§4j).
"""

from __future__ import annotations

import ast
import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.analysis import renewable_imbalance_engine as rie
from src.data import imbalance_fetcher as imf
from src.data import intraday_fetcher as f
from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.power_zone_mapping import assignment_for

MODULE_PATH = Path(rie.__file__)
FROZEN_SPEC_SHA256 = "7f7d67322393accf4c89cd2a874a46eafc466a025333b5dbb0a22ddc9dd0798d"  # registered 2026-09-28 before the first real run
FAR_FUTURE = pd.Timestamp("2030-01-01", tz="UTC")
SLEEVE = [m.ticker for m in EU_UTILITY_UNIVERSE]
FULL_HOUR = [f"{h:02d}:00" for h in range(9, 18)]
VIENNA = [f"{h:02d}:55" for h in range(8, 17)]

SMALL = dataclasses.replace(
    rie.SPEC, first_day="2024-03-01", last_day="2025-06-30", z_lookback_days=30, z_min_obs=20,
    eod_beta_window=40, eod_beta_min_obs=20, intraday_beta_window=30, intraday_beta_min_obs=20,
    eod_subperiods=(("a", "2024-01-01", "2024-10-31"), ("b", "2024-11-01", "2025-12-31")),
    intraday_subperiods=(("a", "2024-01-01", "2024-10-31"), ("b", "2024-11-01", "2025-12-31")))


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic builders
# ---------------------------------------------------------------------------------------------------------------------
def imbalance_frames(first: str, last: str, shocks: Mapping[tuple[str, str, str], tuple[Sequence[pd.Timestamp], float]]
                     | None = None, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Hourly frames shaped like ``load_imbalance``: forecast = smooth profile, actual = forecast + N(0, 50 MW);
    ``shocks[(zone, type, window)] = (days, Δ MW)`` shifts the actual of every window hour of those days."""
    rng = np.random.default_rng(seed)
    start, end = imf.delivery_window_utc(first, last)
    hours = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
    local = hours.tz_convert("Europe/Brussels")
    day = local.tz_localize(None).normalize()
    minutes = np.asarray(local.hour * 60)
    frames = {}
    for zone, z in imf.ZONES.items():
        per_series: dict[str, list[pd.DataFrame]] = {s: [] for s in imf.SERIES}
        for gen in z.gen_types:
            psr = imf.PSR_OF_TYPE[gen]
            forecast = 3000.0 + 800.0 * np.sin(2 * np.pi * np.arange(len(hours)) / 24.0)
            actual = forecast + rng.normal(0.0, 50.0, len(hours))
            for (s_zone, s_gen, window), (days, delta) in (shocks or {}).items():
                if s_zone == zone and s_gen == gen:
                    lo, hi = (int(rie._clock(t) / pd.Timedelta(minutes=1)) for t in rie.SPEC.window_bounds(window))
                    mask = np.isin(day, pd.DatetimeIndex(days)) & (minutes >= lo) & (minutes < hi)
                    actual[mask] += delta
            for series, values in (("actual", actual), ("forecast_da", forecast),
                                   ("forecast_id", forecast + rng.normal(0.0, 20.0, len(hours)))):
                per_series[series].append(pd.DataFrame({"timestamp_utc": hours, "psr_type": psr, "value": values,
                                                        "n_mtu": np.int16(4)}))
        hourly = {s: pd.concat(parts, ignore_index=True) for s, parts in per_series.items()}
        frames[zone] = imf.build_frame(zone, hourly, start, end)
    return frames


def eod_prices(days: pd.DatetimeIndex, jumps: Mapping[str, Mapping[pd.Timestamp, float]] | None = None,
               seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Adjusted close/open and live mask of the 25 EUR names; ``jumps[ticker][session] = j`` moves the price by j
    between the open and the close of that session (permanently)."""
    rng = np.random.default_rng(seed)
    close, open_ = {}, {}
    for ticker in SLEEVE:
        steps = rng.normal(0.0, 0.01, len(days))
        level = 20.0 * np.exp(np.cumsum(steps))
        opens = np.concatenate([[20.0], level[:-1]]) * np.exp(rng.normal(0.0, 0.002, len(days)))
        factor = np.ones(len(days))
        for session, jump in (jumps or {}).get(ticker, {}).items():
            factor[days.get_loc(session):] *= 1.0 + jump
        open_factor = np.concatenate([[1.0], factor[:-1]])
        close[ticker], open_[ticker] = level * factor, opens * open_factor
    index = pd.DatetimeIndex(days, name="date")
    live = pd.DataFrame(True, index=index, columns=SLEEVE)
    return pd.DataFrame(close, index=index), pd.DataFrame(open_, index=index), live


def hourly_bars(days: pd.DatetimeIndex, stamps: Sequence[str], tz: str = "Europe/Berlin", *, seed: int = 0,
                jumps: Mapping[pd.Timestamp, float] | None = None, jump_from: str = "15:00",
                level: float = 20.0) -> pd.DataFrame:
    """Harmonised 1h bars (random walk); on ``jumps[day] = j`` the level moves by j inside the first bar starting at
    or after ``jump_from`` CET/CEST (its open is pre-jump)."""
    rng = np.random.default_rng(seed)
    rows, index = [], []
    for day in days:
        done = False
        for stamp in stamps:
            start = pd.Timestamp(f"{pd.Timestamp(day).date()} {stamp}").tz_localize(tz)
            open_ = level
            level *= float(np.exp(0.0008 * rng.standard_normal()))
            if jumps and day in jumps and not done and start.tz_convert("Europe/Berlin").strftime("%H:%M") >= jump_from:
                level *= 1.0 + jumps[day]
                done = True
            rows.append((open_, max(open_, level) * 1.0002, min(open_, level) * 0.9998, level, level, 1000.0))
            index.append(start)
    raw = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "Adj Close", "Volume"],
                       index=pd.DatetimeIndex(index))
    raw.attrs["currency"] = "EUR"
    return f.harmonise_hourly(raw, "SYN", now_utc=FAR_FUTURE)


def daily_from(hourly: pd.DataFrame) -> pd.DataFrame:
    session = hourly["session_date"]
    daily = pd.DataFrame({"open": hourly["open"].groupby(session).first(),
                          "high": hourly["high"].groupby(session).max(), "low": hourly["low"].groupby(session).min(),
                          "close": hourly["close"].groupby(session).last()})
    daily["volume"], daily["dividend"], daily["split"] = 1e5, 0.0, 0.0
    daily.index = pd.DatetimeIndex(daily.index).as_unit("ns")
    daily.index.name = "session_date"
    return daily


SESSIONS = pd.DatetimeIndex(pd.bdate_range("2023-10-02", "2025-07-15")).as_unit("ns")
SHOCK_DAYS = SESSIONS[(SESSIONS >= "2024-03-04") & (SESSIONS <= "2025-06-20")][::8]


def synthetic_inputs(effect: float, seed: int = 1) -> rie.ImbalanceInputs:
    """DE_LU solar shock A in the pre window and ES solar shock B in the post window on ``SHOCK_DAYS``; with
    ``effect`` the linked names move in the hypothesis direction: +effect on the next session (RWE, VER; EOD),
    +effect after 15:00 on the shock day (RWE, VER; 1h), −effect on the next session (SLR, EDPR; EOD)."""
    shocks = {("DE_LU", "solar", "pre"): (SHOCK_DAYS, -3000.0), ("ES", "solar", "post"): (SHOCK_DAYS, 3000.0)}
    imbalance = imbalance_frames("2024-01-01", "2025-06-30", shocks, seed=seed)
    nxt = {d: SESSIONS[SESSIONS.get_loc(d) + 1] for d in SHOCK_DAYS}
    jumps = {"RWE.DE": {nxt[d]: effect for d in SHOCK_DAYS}, "VER.VI": {nxt[d]: effect for d in SHOCK_DAYS},
             "SLR.MC": {nxt[d]: -effect for d in SHOCK_DAYS}, "EDPR.LS": {nxt[d]: -effect for d in SHOCK_DAYS}}
    close, open_, live = eod_prices(SESSIONS, jumps, seed=seed)
    days_1h = SESSIONS[SESSIONS >= "2024-01-02"]
    intraday_jumps = {d: effect for d in SHOCK_DAYS}
    hourly = {}
    for i, ticker in enumerate(rie.SPEC.tickers):
        stamps, tz = (VIENNA, "Europe/Amsterdam") if ticker == "VER.VI" else (FULL_HOUR, "Europe/Berlin")
        hourly[ticker] = hourly_bars(days_1h, stamps, tz, seed=seed + 10 + i,
                                     jumps=intraday_jumps if ticker in ("RWE.DE", "VER.VI") else None)
    hourly[rie.BENCHMARK_TICKER] = hourly_bars(days_1h, FULL_HOUR, seed=seed + 99, level=5000.0)
    daily = {t: daily_from(h) for t, h in hourly.items()}
    return rie.ImbalanceInputs(imbalance=imbalance, close=close, open=open_, live=live, hourly=hourly, daily=daily,
                               meta={"synthetic": True})


@pytest.fixture(scope="module")
def effect_result() -> dict:
    return rie.run_analysis(synthetic_inputs(0.015), SMALL)


@pytest.fixture(scope="module")
def null_result() -> dict:
    return rie.run_analysis(synthetic_inputs(0.0, seed=3), SMALL)


def _verdict(result: Mapping, group: str, gen: str, cell: str) -> dict:
    return next(v for v in result["verdicts"] if (v["group"], v["gen_type"], v["cell"]) == (group, gen, cell))


# ---------------------------------------------------------------------------------------------------------------------
# Specification, mapping, isolation
# ---------------------------------------------------------------------------------------------------------------------
def test_specification_is_frozen() -> None:
    assert rie.SPEC.sha256() == FROZEN_SPEC_SHA256, "Spezifikation geändert: neue Registrierung nötig"
    assert rie.SPEC.version == "imbalance-v1-2026-09-28"
    assert rie.SPEC.z_threshold == 2.0 and rie.SPEC.forecast_basis == "da"
    assert rie.SPEC.windows == (("pre", "08:00", "12:00"), ("post", "12:00", "16:00"))
    assert rie.SPEC.commission_bps() == pytest.approx(10.0) and rie.SPEC.spread_bps_primary == 35.0
    assert len(rie.SPEC.hypotheses()) * len(rie.SPEC.primary_cells) == 25


def test_links_follow_the_hypothesis_mapping() -> None:
    links = rie.link_table()
    a, b = links[links["group"] == "A"], links[links["group"] == "B"]
    assert set(a["ticker"]) == {"RWE.DE", "VER.VI", "ENGI.PA"} and (a["shock"] == -1).all() and (a["direction"] == 1).all()
    assert set(b["ticker"]) == {"EDPR.LS", "SLR.MC", "ERG.MI"} and (b["shock"] == 1).all() and (b["direction"] == -1).all()
    assert set(b.loc[b["ticker"] == "SLR.MC", "gen_type"]) == {"solar"}
    assert set(b.loc[b["ticker"] == "ERG.MI", "zone"]) == {"FR"} and set(a.loc[a["ticker"] == "VER.VI", "zone"]) == {"DE_LU"}
    assert set(b["exposure"]) == {"renewables"} and set(a["exposure"]) == {"integrated"}
    assert set(links["ticker"]) <= set(SLEEVE)
    assert ("FR", "wind_offshore") not in {(r.zone, r.gen_type) for r in links.itertuples()}


@pytest.mark.parametrize("changes", [
    {"cells": (("post|E1→C0", "post", "E1", "C0"),), "primary_cells": ("post|E1→C0",), "latency_of": ()},
    {"windows": (("pre", "08:00", "12:30"), ("post", "12:00", "16:00"))},
    {"links": ((rie.GROUP_A, "ENGI.PA", "FR", "wind_offshore", "partial"),)},
    {"links": ((rie.GROUP_A, "RWE.DE", "DE_LU", "solar", "partial"), (rie.GROUP_B, "RWE.DE", "DE_LU", "wind_onshore",
                                                                     "partial"))},
    {"spread_bps_primary": 50.0},
    {"z_min_obs": 90},
])
def test_spec_rejects_inconsistent_settings(changes: dict) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(rie.SPEC, **changes)


def test_module_never_touches_the_trial_log_or_the_legacy_quarantine() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not names & {"register_trial", "DSR_TRIAL_LOG_PATH", "TRIAL_LOG_PATH", "load_trial_log"}
    assert not any(m and m.startswith("src.legacy_fundamentals") for m in modules)


# ---------------------------------------------------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------------------------------------------------
def test_window_deviation_by_hand_and_publication_times() -> None:
    day_w, day_s = pd.Timestamp("2025-01-15"), pd.Timestamp("2025-07-15")
    frames = imbalance_frames("2025-01-10", "2025-07-20", {("ES", "wind_onshore", "pre"): ([day_w, day_s], -1000.0)})
    frame = frames["ES"]
    dev = rie.window_deviation(frame, "wind_onshore", "pre")
    for day, hours_utc in ((day_w, range(7, 11)), (day_s, range(6, 10))):     # 08-12 CET = 07-11 UTC, CEST 06-10
        rows = frame.loc[[pd.Timestamp(day) .tz_localize("UTC") + pd.Timedelta(hours=h) for h in hours_utc]]
        want = (rows["wind_onshore_actual_mw"] - rows["wind_onshore_forecast_da_mw"]).mean()
        assert dev.loc[day, "delta_mw"] == pytest.approx(want) and want < -900
        assert dev.loc[day, "known_utc"] == rie.local_stamp([day], "13:00").tz_convert("UTC")[0]
    post = rie.window_deviation(frame, "wind_onshore", "post")
    assert post.loc[day_s, "known_utc"] == rie.local_stamp([day_s], "17:00").tz_convert("UTC")[0]
    assert (dev["n_hours"] == 4).all()
    rie.check_signal_timing(rie.standardise(dev), "pre")


@pytest.mark.parametrize("how", ["missing", "glitch", "frozen"])
def test_invalid_windows_carry_no_signal(how: str) -> None:
    frame = imbalance_frames("2025-06-01", "2025-06-05")["DE_LU"].copy()
    hour = pd.Timestamp("2025-06-03 07:00", tz="UTC")                     # 09:00 CEST, inside the pre window
    if how == "missing":
        frame.loc[hour, ["solar_actual_mw", "solar_delta_da_mw"]] = np.nan
    elif how == "glitch":
        frame.loc[hour, "solar_actual_mw"] = 0.0
    else:
        hours = [pd.Timestamp("2025-06-03", tz="UTC") + pd.Timedelta(hours=h) for h in range(6, 10)]
        frame.loc[hours, "solar_actual_mw"] = 1234.0
    dev = rie.window_deviation(frame, "solar", "pre")
    assert not dev.loc[pd.Timestamp("2025-06-03"), "valid"] and np.isnan(dev.loc[pd.Timestamp("2025-06-03"), "delta_mw"])
    assert dev.drop(pd.Timestamp("2025-06-03"))["valid"].all()


def test_z_score_uses_only_prior_days_and_is_invariant_to_later_data() -> None:
    frame = imbalance_frames("2025-01-01", "2025-04-30", seed=5)["FR"]
    dev = rie.window_deviation(frame, "solar", "post")
    z = rie.standardise(dev)
    day = pd.Timestamp("2025-03-20")
    prior = dev.loc[day - pd.Timedelta(days=60):day - pd.Timedelta(days=1), "delta_mw"]
    want = (dev.loc[day, "delta_mw"] - prior.mean()) / prior.std(ddof=1)
    assert z.loc[day, "z"] == pytest.approx(want)
    changed = dev.copy()
    changed.loc[changed.index > day, "delta_mw"] = 1e6
    changed.loc[day, "delta_mw"] = 5e5                                     # own value: no effect on its mean/sd
    z2 = rie.standardise(changed)
    assert z2.loc[:day - pd.Timedelta(days=1), "z"].equals(z.loc[:day - pd.Timedelta(days=1), "z"])
    assert z2.loc[day, "z_mean"] == pytest.approx(z.loc[day, "z_mean"])
    assert np.isnan(z.iloc[:40]["z"]).all()                                # warm-up: < 40 prior windows


def test_shock_sign_and_timing_check() -> None:
    z = pd.Series([-2.5, -2.0, -1.99, np.nan, 1.99, 2.0, 3.0])
    assert rie.shock_sign(z, 2.0).tolist() == [-1, -1, 0, 0, 0, 1, 1]
    frame = imbalance_frames("2025-01-01", "2025-03-31")["ES"]
    signal = rie.standardise(rie.window_deviation(frame, "solar", "pre"))
    signal.loc[signal.index[10], "known_utc"] -= pd.Timedelta(hours=1)
    with pytest.raises(rie.ImbalanceStudyError, match="Veröffentlichung"):
        rie.check_signal_timing(signal, "pre")


# ---------------------------------------------------------------------------------------------------------------------
# Prices and trades
# ---------------------------------------------------------------------------------------------------------------------
def test_eod_points_by_hand_across_a_holiday() -> None:
    days = pd.DatetimeIndex(pd.bdate_range("2025-01-02", "2025-06-30")).as_unit("ns")
    close, open_, live = eod_prices(days, seed=4)
    holiday = pd.Timestamp("2025-04-18")                                  # RWE closed, grid open
    live.loc[holiday, "RWE.DE"] = False
    market = rie.eod_market(close, open_, live, SMALL)
    points = rie.eod_points("RWE.DE", close, open_, live, market, SMALL)
    d = pd.Timestamp("2025-04-17")
    c, o = close["RWE.DE"], open_["RWE.DE"]
    nxt1, nxt2 = pd.Timestamp("2025-04-21"), pd.Timestamp("2025-04-22")
    assert points.loc[d, "next1_day"] == nxt1 and points.loc[d, "next2_day"] == nxt2
    assert points.loc[d, "r_C0→C1"] == pytest.approx(c[nxt1] / c[d] - 1)
    assert points.loc[d, "r_C0→C2"] == pytest.approx(c[nxt2] / c[d] - 1)
    assert points.loc[d, "r_O1→C1"] == pytest.approx(c[nxt1] / o[nxt1] - 1)
    assert points.loc[d, "r_C-1→C0"] == pytest.approx(c[d] / c[pd.Timestamp("2025-04-16")] - 1)
    bench = market.bench_cc["RWE.DE"]
    want = (1 + bench[holiday]) * (1 + bench[nxt1]) - 1                   # benchmark compounds over the grid days
    assert points.loc[d, "rb_C0→C1"] == pytest.approx(want)
    assert holiday not in points.index
    assert points.loc[d, "entry_C0_utc"] == pd.Timestamp("2025-04-17 15:30", tz="UTC")
    assert points.loc[d, "entry_O1_utc"] == pd.Timestamp("2025-04-21 07:00", tz="UTC")
    assert points.loc[d, "beta"] == pytest.approx(market.beta.loc[d, "RWE.DE"])
    others = [t for t in SLEEVE if assignment_for(t).zone not in ("DE_LU", "AT")]
    assert bench[nxt1] == pytest.approx(market.returns.loc[nxt1, others].mean())


def test_trades_directions_costs_and_ftt(effect_result: dict) -> None:
    trades = effect_result["trades"]
    hyp = trades[trades["tradable"] & (trades["kind"] == rie.KIND_HYPOTHESIS)]
    assert set(hyp.loc[hyp["group"] == "A", "direction"]) == {1} and set(hyp.loc[hyp["group"] == "B", "direction"]) == {-1}
    assert np.allclose(hyp["gross_bps"], 1e4 * hyp["direction"] * hyp["r"])
    assert np.allclose(hyp["net_bps"], hyp["gross_bps"] - 45.0 - hyp["ftt_bps"])
    assert hyp["beta"].notna().mean() > 0.8 and np.allclose(
        hyp["excess_bps"], 1e4 * hyp["direction"] * (hyp["r"] - hyp["beta"] * hyp["rb"]), equal_nan=True)
    intraday = hyp["cell"].str.contains("E1|E2")
    assert (hyp.loc[intraday, "ftt_bps"] == 0).all() and (hyp.loc[hyp["ticker"] == "RWE.DE", "ftt_bps"] == 0).all()
    slr = hyp[(hyp["ticker"] == "SLR.MC") & ~intraday]
    assert not slr.empty and (slr["ftt_bps"] == 20.0).all()               # ES FTT on the cover purchase (short)
    engi = hyp[(hyp["ticker"] == "ENGI.PA") & ~intraday]
    if not engi.empty:                                                    # FR FTT 0.3 % → 0.4 % (2025) on the long buy
        assert set(engi["ftt_bps"]) <= {30.0, 40.0}
    assert (pd.DatetimeIndex(hyp["known_utc"]) <= pd.DatetimeIndex(hyp["entry_utc"])).all()


def test_look_ahead_is_caught(effect_result: dict) -> None:
    trades = effect_result["trades"].copy()
    row = trades.index[(trades["cell"] == "pre|E1→C0").to_numpy()][0]
    mask = (trades.index == row) & (trades["cell"] == "pre|E1→C0").to_numpy()
    trades.loc[mask, "entry_utc"] = pd.DatetimeIndex(trades.loc[mask, "known_utc"]) - pd.Timedelta(minutes=5)
    with pytest.raises(rie.ImbalanceStudyError, match="Look-Ahead"):
        rie.validate_trade_timing(trades, SMALL)


def test_first_intraday_entry_is_at_or_after_13_00(effect_result: dict) -> None:
    trades = effect_result["trades"]
    e1 = trades[trades["cell"] == "pre|E1→C0"]
    local = pd.DatetimeIndex(e1["entry_utc"]).tz_convert("Europe/Berlin").strftime("%H:%M")
    assert set(local[e1["ticker"] == "VER.VI"]) == {"13:55"} and set(local[e1["ticker"] == "RWE.DE"]) == {"13:00"}


# ---------------------------------------------------------------------------------------------------------------------
# Statistics and verdict
# ---------------------------------------------------------------------------------------------------------------------
def test_injected_effect_is_recovered_and_passes(effect_result: dict) -> None:
    for group, gen, cell in (("A", "solar", "pre|C0→C1"), ("A", "solar", "pre|E1→C0"),
                             ("B", "solar", "post|C0→C1"), ("B", "solar", "post|C0→C2")):
        v = _verdict(effect_result, group, gen, cell)
        assert v["passed"], (group, gen, cell, v["conditions"])
        assert v["gross"]["mean_trade"] == pytest.approx(150.0, abs=40.0) and v["p_bh"] < 0.001
    # the effect sits on T+1 only: the pre-signal day-0 windows carry nothing
    day0 = effect_result["day0"]
    row = day0[(day0["window"] == "pre|C−1→C0") & (day0["group"] == "A") & (day0["gen_type"] == "solar")].iloc[0]
    assert abs(row["mean_trade"]) < 40.0


def test_no_effect_fails(null_result: dict) -> None:
    assert not any(v["passed"] for v in null_result["verdicts"])
    fam = null_result["family_raw"]
    assert (fam["p_bh"].dropna() > 0.01).mean() > 0.9


def test_family_covers_groups_and_links_over_all_cells(effect_result: dict) -> None:
    fam = effect_result["family_raw"]
    assert len(fam) == len(SMALL.cells) * (len(SMALL.hypotheses()) + len(SMALL.links))
    small = (fam["n_obs"] < SMALL.min_obs) | ~(fam["n_dates"] >= SMALL.min_dates)
    assert small.any() and fam.loc[small, "p"].isna().all() and fam.loc[small, "p_bh"].isna().all()
    ok = fam["p"].notna()
    want = multipletests(fam.loc[ok, "p"], alpha=0.05, method="fdr_bh")[1]
    assert np.allclose(fam.loc[ok, "p_bh"], want) and (fam.loc[ok, "p_bh"] > fam.loc[ok, "p"]).any()


def test_standard_error_is_never_below_iid() -> None:
    alternating = np.array([100.0, -60.0] * 8)                           # strong negative autocorrelation
    t, p, se_hac, se_iid = rie.mean_test(alternating)
    assert se_hac < se_iid and t == pytest.approx(alternating.mean() / se_iid)
    assert p == pytest.approx(2 * stats.t.sf(abs(t), df=len(alternating) - 1))
    trending = np.cumsum(np.ones(30)) + np.array([0.0, 1.0] * 15)           # positive autocorrelation
    _, _, se_hac, se_iid = rie.mean_test(trending)
    t, *_ = rie.mean_test(trending)
    assert t == pytest.approx(trending.mean() / max(se_hac, se_iid))


class DayOfMonthTax:
    """FTT stub: the rate in bps equals the day of the month of the purchase - reveals which date is taxed."""

    def purchase_rate(self, ticker: str, trade_date: pd.Timestamp) -> float:
        return pd.Timestamp(trade_date).day / 1e4


def test_ftt_is_charged_on_the_purchase_date() -> None:
    inputs = synthetic_inputs(0.0, seed=2)
    signals = rie.build_signals(inputs.imbalance, SMALL)
    _, eod, intraday = rie.price_tables(inputs, SMALL)
    trades = rie.build_trades(signals, eod, intraday, SMALL, tax_model=DayOfMonthTax())  # type: ignore[arg-type]
    eod_rows = trades[trades["tradable"] & ~trades["cell"].str.contains("E1|E2")]
    long_c0 = eod_rows[(eod_rows["direction"] > 0) & eod_rows["cell"].str.contains("C0→")]
    assert not long_c0.empty and np.allclose(long_c0["ftt_bps"], pd.DatetimeIndex(long_c0.index).day)
    long_o1 = eod_rows[(eod_rows["direction"] > 0) & eod_rows["cell"].str.contains("O1→")]
    next1 = [eod[t].loc[d, "next1_day"].day for t, d in zip(long_o1["ticker"], long_o1.index, strict=True)]
    assert not long_o1.empty and np.allclose(long_o1["ftt_bps"], next1)
    short = eod_rows[eod_rows["direction"] < 0]
    assert not short.empty and np.allclose(short["ftt_bps"], pd.DatetimeIndex(short["exit_day"]).day)
    assert (trades.loc[trades["cell"].str.contains("E1|E2"), "ftt_bps"] == 0).all()


def test_clustered_test_uses_date_means() -> None:
    index = pd.DatetimeIndex(["2025-01-02"] * 3 + ["2025-01-03", "2025-01-06"] + [f"2025-02-{d:02d}" for d in range(3, 8)])
    values = pd.Series([10.0, 20.0, 30.0, -5.0, 5.0, 1, 2, 3, 4, 5], index=index)
    out = rie.clustered_test(values)
    assert out["n_obs"] == 10 and out["n_dates"] == 8 and out["mean_trade"] == pytest.approx(values.mean())
    assert out["mean_date"] == pytest.approx(np.mean([20.0, -5.0, 5.0, 1, 2, 3, 4, 5]))


def test_verdict_conditions_rule_by_rule(effect_result: dict) -> None:
    v = _verdict(effect_result, "A", "solar", "pre|C0→C1")
    assert set(v["conditions"]) == {"min_trades", "gross_significant_bh", "net_positive_primary_cost",
                                    "excess_positive", "both_subperiods_positive", "latency_variant_positive"}
    assert v["latency_cell"] is None
    post = _verdict(effect_result, "B", "solar", "post|C0→C1")
    assert post["latency_cell"] == "post|O1→C1" and post["latency"]["mean_trade"] > 100.0
    expensive = dataclasses.replace(SMALL, spread_bps_primary=40.0, spread_bps_band=(30.0, 400.0))
    trades = effect_result["trades"].copy()
    trades["net_bps"] = trades["gross_bps"] - 400.0
    again = rie.verdicts(trades, effect_result["family_raw"], expensive)
    blocked = next(x for x in again if (x["group"], x["gen_type"], x["cell"]) == ("A", "solar", "pre|C0→C1"))
    assert not blocked["passed"] and not blocked["conditions"]["net_positive_primary_cost"]


def test_dedupe_and_cap_selection() -> None:
    day = pd.Timestamp("2025-01-02")
    trades = pd.DataFrame({"ticker": ["RWE.DE", "RWE.DE", "VER.VI", "ENGI.PA"], "cell": ["x"] * 4,
                           "z": [-2.1, -3.5, -2.2, -2.9], "net_bps": [1.0, 2.0, 3.0, 4.0], "gross_bps": 0.0},
                          index=pd.DatetimeIndex([day] * 4))
    deduped = rie.dedupe_ticker_days(trades)
    assert len(deduped) == 3 and deduped.loc[deduped["ticker"] == "RWE.DE", "z"].iloc[0] == -3.5
    capped = rie.cap_selection(deduped, 2)
    assert set(capped["ticker"]) == {"RWE.DE", "ENGI.PA"}


# ---------------------------------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------------------------------
def test_report_and_json_round_trip_keep_the_manual_block(effect_result: dict, tmp_path: Path) -> None:
    md, js = tmp_path / "report.md", tmp_path / "summary.json"
    md.write_text("# alt\n\n" + rie.MANUAL_BEGIN + "\n## 0. Befund\n\nvon Hand\n" + rie.MANUAL_END + "\n",
                  encoding="utf-8")
    summary = rie.write_outputs(effect_result, js, md, commit="abc123")
    loaded = json.loads(js.read_text(encoding="utf-8"))
    assert loaded["spec_sha256"] == SMALL.sha256() and loaded["code_commit"] == "abc123"
    assert "no DSR trial" in loaded["status"] and summary["n_tests"]["total"] > 0 and loaded["n_pass"] >= 4
    assert len(loaded["verdicts"]) == 25 and loaded["hypothesis_trades"]
    text = md.read_text(encoding="utf-8")
    assert "von Hand" in text and text.count(rie.MANUAL_BEGIN) == 1
    assert "## 4. Urteil" in text and "✅ PASS" in text and "Gegen-Schock" in text


def test_plumbing_inputs_replace_every_equity_price() -> None:
    inputs = synthetic_inputs(0.015)
    synth = rie.synthetic_inputs(inputs, 7)
    assert not np.allclose(synth.close.to_numpy(), inputs.close.to_numpy())
    assert synth.imbalance is inputs.imbalance and synth.meta["synthetic_seed"] == 7
    assert (synth.close.notna() == inputs.close.notna()).all().all()
    for ticker in rie.SPEC.tickers:
        assert (synth.daily[ticker]["dividend"] == 0).all()
        assert not np.allclose(synth.hourly[ticker]["close"].to_numpy(), inputs.hourly[ticker]["close"].to_numpy())
