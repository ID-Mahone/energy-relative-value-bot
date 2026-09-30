"""REMIT UMM intraday event study (src/analysis/remit_event_study.py): frozen specification, event funnel, causal
entry/exit points, basket arithmetic, inference, verdict and the single-use trial protocol. Offline - synthetic bars
on a Europe/Berlin session grid, synthetic messages against the frozen plant registry; the real price files are never
read and ``data/dsr_trial_log.json`` is never touched (every trial-log path is a tmp path)."""

from __future__ import annotations

import ast
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.analysis import remit_event_study as rs
from src.data import plant_ownership_registry as reg
from src.data.remit_umm_scraper import AvailabilityInterval, EventStatus, UmmEvent
from src.features import exposure_mapper as xm
from src.research import dsr_calculator as dsr

REAL_TRIAL_CONSUMED = rs.TRIAL_CONSUMED   # the lock as committed after the single real run

# Frozen 2026-09-30 before the first run on real equity returns.
FROZEN_SPEC_SHA256 = "8953a0fdbc1db4c2368b43aed2b4ae0bbc07e93027ce1e70441c4483c6d772fa"

LOCAL = "Europe/Berlin"
PLANT = reg.get_plant("es_castellon")          # IBE.MC 100 % → victim; ENGI/ENEL/EDP/ELE (+ NTGY unpriced) beneficiaries
PLANT_PU = PLANT.units[0].eic
PLANT_GU = PLANT.units[0].generation_units[0] if PLANT.units[0].generation_units else None
NAMES = ("IBE.MC", "ENGI.PA", "ENEL.MI", "EDP.LS", "ELE.MC", "VER.VI")


def utc(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


def local(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz=LOCAL).tz_convert("UTC")


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic market: 1h bars 09:00…17:00 (17:00 = half bar to 17:30), VER.VI at hh:55, EDP.LS without the 09:00 bar
# ---------------------------------------------------------------------------------------------------------------------
def sessions(first: str = "2025-08-01", last: str = "2026-07-31") -> pd.DatetimeIndex:
    return pd.bdate_range(first, last)


def bar_grid(name: str, day: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    close = pd.Timestamp(f"{day.date()} 17:30", tz=LOCAL)
    if name == "VER.VI":
        starts = [pd.Timestamp(f"{day.date()} {h:02d}:55", tz=LOCAL) for h in range(8, 17)]
    else:
        first = 10 if name == "EDP.LS" else 9
        starts = [pd.Timestamp(f"{day.date()} {h:02d}:00", tz=LOCAL) for h in range(first, 18)]
    return [(s, min(s + pd.Timedelta(hours=1), close)) for s in starts]


def market(names: tuple[str, ...] = NAMES, *, days: pd.DatetimeIndex | None = None, sigma: float = 0.0003,
           jumps: dict[str, list[tuple[pd.Timestamp, float]]] | None = None,
           seed: int = 1) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Random-walk bars; ``jumps[name]`` = [(utc time, factor)]: every price *after* the time is multiplied."""
    days = sessions() if days is None else days
    rng = np.random.default_rng(seed)
    hourly, daily = {}, {}
    for name in (*names, "^STOXX50E"):
        rows, drows = [], []
        level = 100.0
        for day in days:
            day_open = level
            for start, end in bar_grid(name, day):
                o = level
                level *= math.exp(sigma * rng.standard_normal())
                rows.append({"bar_start": start, "open": o, "close": level, "bar_end": end, "session_date": day})
            level *= math.exp(sigma * rng.standard_normal())
            drows.append({"session_date": day, "open": day_open, "close": level})
        h = pd.DataFrame(rows).set_index("bar_start")
        d = pd.DataFrame(drows).set_index("session_date")
        for when, factor in (jumps or {}).get(name, []):
            starts = pd.DatetimeIndex(h.index).tz_convert("UTC")
            ends = pd.DatetimeIndex(h["bar_end"]).tz_convert("UTC")
            day = pd.Timestamp(when.tz_convert(LOCAL).date())
            same = (h["session_date"] == day).to_numpy()
            h.loc[same & (starts > when), "open"] *= factor
            h.loc[same & (ends > when), "close"] *= factor
            d.loc[day, "close"] *= factor
        h["high"] = h[["open", "close"]].max(axis=1)
        h["low"] = h[["open", "close"]].min(axis=1)
        h["volume"] = 1.0
        d["high"], d["low"], d["volume"], d["dividend"], d["split"] = d["close"], d["close"], 1.0, 0.0, 0.0
        hourly[name], daily[name] = h, d
    return hourly, daily


def load_frame(zone: str = "ES", mw: float = 27_000.0) -> pd.DataFrame:
    hours = pd.date_range("2024-09-01", "2026-08-01", freq="h", tz="UTC", inclusive="left")
    return pd.DataFrame({"zone": zone, "timestamp_utc": hours, "load_mw": mw,
                         "published_utc": hours + pd.Timedelta(hours=2), "n_mtu": 4})


def message(published: pd.Timestamp, *, mw: float = 500.0, lag_h: float = 0.5, status: EventStatus = EventStatus.NEW,
            revision: int = 1, business: str = "A54", zone: str | None = "ES", mrid: str | None = None,
            unit: str | None = PLANT_GU, pu: str | None = PLANT_PU, nominal: float = 800.0) -> UmmEvent:
    start = published - pd.Timedelta(hours=lag_h)
    end = start + pd.Timedelta(hours=48)
    doc = {EventStatus.CANCELLED: "A09", EventStatus.WITHDRAWN: "A13"}.get(status, "A05")
    return UmmEvent(
        document_mrid=mrid or f"M-{published.value}", revision_number=revision, series_mrid="1", document_type="A80",
        timestamp_published=published, fetched_at_utc=None, doc_status=doc, event_status=status,
        business_type=business, bidding_zone=zone, bidding_zone_eic=None, psr_type="B04", plant_type="gas",
        unit_eic=unit, unit_name="CASTELLON", production_unit_eic=pu, production_unit_name=None, location=None,
        nominal_mw=nominal, outage_start_utc=start, outage_end_utc=end,
        availability=(AvailabilityInterval(start, end, nominal - mw),), capacity_unavailable_mw=mw)


def event_days(n: int = 64) -> list[pd.Timestamp]:
    """n business days spread over both sub-periods (2025-11-12 → 2026-07-20)."""
    pool = pd.bdate_range("2025-11-12", "2026-07-20")
    return [pool[int(i)] for i in np.linspace(0, len(pool) - 1, n)]


def study(events: list[UmmEvent], hourly: dict, daily: dict, load: pd.DataFrame | None = None) -> rs.StudyInputs:
    return rs.StudyInputs(events=tuple(events), load=load_frame() if load is None else load, hourly=hourly, daily=daily)


def effect_scenario(bps_benef: float, bps_victim: float, n: int = 64, *, before_tau: bool = False,
                    seed: int = 3) -> rs.StudyInputs:
    """Messages at 10:20 local; beneficiaries × (1 + bps), victim IBE × (1 − bps) from the entry bar (11:00) on
    (or from the 09:00 bar on with ``before_tau``)."""
    days = event_days(n)
    events, jumps = [], {k: [] for k in NAMES}
    for day in days:
        tau = local(f"{day.date()} 10:20")
        events.append(message(tau))
        when = local(f"{day.date()} 09:00") if before_tau else local(f"{day.date()} 11:00")
        for name in ("ENGI.PA", "ENEL.MI", "EDP.LS", "ELE.MC"):
            jumps[name].append((when, 1 + bps_benef / 1e4))
        jumps["IBE.MC"].append((when, 1 - bps_victim / 1e4))
    hourly, daily = market(jumps=jumps, seed=seed)
    return study(events, hourly, daily)


# ---------------------------------------------------------------------------------------------------------------------
# Freeze
# ---------------------------------------------------------------------------------------------------------------------
def test_specification_is_frozen() -> None:
    assert rs.SPEC.sha256() == FROZEN_SPEC_SHA256 == rs.FROZEN_SPEC_SHA256, "Spezifikation geändert: neuer Trial nötig"
    s = rs.SPEC
    assert s.version == "remit-event-v1-2026-09-30" and (s.trial_number, s.expected_prior_trials) == (6, 5)
    assert s.min_delta_load_share == 0.005 and (s.session_open_local, s.session_close_local) == ("09:00", "17:30")
    assert (s.cost_bps_per_execution, s.executions_per_round_trip, s.ftt_bps, s.round_trip_bps) == (5.0, 2, 0.0, 10.0)
    assert s.business_type == "A54" and s.event_statuses == ("new",) and s.primary_exit == "close"
    assert s.exposure_spec_sha256 == xm.SPEC.sha256() and s.registry_sha256 == reg.registry_sha256()
    assert s.regime_start_utc == "2025-11-11T00:00:00+00:00" and s.lag_window_hours == (-168.0, 4.0)
    assert s.min_entry_latency_minutes == 5 and s.full_bar_minutes == 60 and s.benchmark == "^STOXX50E"
    assert len(s.tickers) == 11 and s.min_event_days == 50 and s.dsr_pass_probability == 0.95


@pytest.mark.parametrize("change", [
    {"min_delta_load_share": 0.01}, {"cost_bps_per_execution": 2.5}, {"primary_exit": "bar"},
    {"lag_window_hours": (-168.0, 24.0)}, {"regime_start_utc": "2025-10-09T00:00:00+00:00"},
    {"min_entry_latency_minutes": 0}, {"session_open_local": "09:30"}, {"beta_window_sessions": 120},
    {"backfill_sha256": "0" * 64}, {"tickers": rs.STUDY_TICKERS[:-1]}, {"subperiods": (("all", "2025", "2027"),)},
])
def test_every_rule_change_changes_the_hash(change: dict) -> None:
    assert dataclasses.replace(rs.SPEC, **change).sha256() != rs.SPEC.sha256()


@pytest.mark.parametrize("change", [
    {"trial_number": 5}, {"lag_window_hours": (4.0, -168.0)}, {"min_delta_load_share": 0.0},
    {"session_open_local": "18:00"}, {"primary_exit": "open"}, {"benchmark": "RWE.DE"}, {"ftt_bps": 10.0},
    {"beta_min_obs": 100}, {"both_legs_split": 0.7}, {"path_hours": (2, 1)},
])
def test_invalid_specifications_are_refused(change: dict) -> None:
    with pytest.raises(rs.RemitStudyError):
        dataclasses.replace(rs.SPEC, **change)


def test_study_module_never_imports_a_live_or_trading_path() -> None:
    tree = ast.parse(Path(rs.__file__).read_text(encoding="utf-8"))
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not any(m.startswith(("src.execution", "src.strategies", "src.signals", "src.portfolio")) for m in modules)


# ---------------------------------------------------------------------------------------------------------------------
# Funnel (no prices)
# ---------------------------------------------------------------------------------------------------------------------
def select(events: list[UmmEvent], load: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    inputs = study(events, {}, {}, load)
    return rs.select_events(events, rs.load_reference_for(inputs), rs.SPEC)


def test_only_unplanned_first_revisions_enter() -> None:
    t = local("2026-02-03 10:20")
    events = [message(t, mrid="A"), message(t, business="A53", mrid="B"), message(t, status=EventStatus.UPDATE,
              revision=2, mrid="C"), message(t, status=EventStatus.WITHDRAWN, revision=2, mrid="D")]
    frame, funnel = select(events)
    assert list(frame["event_id"]) == ["A/1@1"] and funnel["a54_new"] == 1


def test_regime_start_and_batch_days_exclude_restamped_messages() -> None:
    good = message(local("2026-02-03 10:20"), mrid="GOOD")
    early = message(local("2025-11-10 10:20"), mrid="EARLY")
    batch_day = utc("2026-01-14 01:00")
    stale = [message(batch_day + pd.Timedelta(seconds=i), lag_h=24 * 60, mrid=f"S{i}") for i in range(300)]
    fresh_on_batch_day = message(local("2026-01-14 10:20"), mrid="BATCH")
    frame, funnel = select([good, early, fresh_on_batch_day, *stale])
    assert set(frame["event_id"]) == {"GOOD/1@1"}
    assert rs.batch_days([good, early, fresh_on_batch_day, *stale]) == {"2026-01-14"}
    only_299 = stale[:299]
    assert rs.batch_days([good, *only_299]) == set()


@pytest.mark.parametrize(("lag", "kept"), [(-168.0, True), (-168.01, False), (4.0, True), (4.01, False), (0.0, True)])
def test_freshness_window_is_inclusive(lag: float, kept: bool) -> None:
    frame, _ = select([message(local("2026-02-03 10:20"), lag_h=lag)])
    assert (len(frame) == 1) is kept


def test_shock_must_exceed_half_a_percent_of_the_causal_zonal_load() -> None:
    t = local("2026-02-03 10:20")
    exactly = message(t, mw=135.0, mrid="EQ")            # 135 / 27 000 = 0.5 % → not strictly above
    above = message(t, mw=136.0, mrid="UP")
    foreign = message(t, mw=5_000.0, zone="FR", mrid="FR")  # no FR load → not known → out
    frame, funnel = select([exactly, above, foreign])
    assert list(frame["event_id"]) == ["UP/1@1"]
    assert funnel["load_known"] == 2 and funnel["shock_above_threshold"] == 1
    assert frame["delta_load_share"].iloc[0] == pytest.approx(136 / 27_000)


def test_load_published_after_tau_is_not_used() -> None:
    load = load_frame()
    load["published_utc"] = load["timestamp_utc"] + pd.Timedelta(days=400)   # nothing known in time
    frame, funnel = select([message(local("2026-02-03 10:20"))], load)
    assert frame.empty and funnel["load_known"] == 0


@pytest.mark.parametrize(("stamp", "kept"), [
    ("2026-02-03 08:59:59", False), ("2026-02-03 09:00", True), ("2026-02-03 17:29:59", True),
    ("2026-02-03 17:30", False), ("2026-02-07 11:00", False),                       # Saturday
    ("2026-03-30 09:30", True), ("2026-07-15 17:15", True), ("2026-07-15 08:45", False),   # CEST
])
def test_trading_hours_are_local_berlin_time(stamp: str, kept: bool) -> None:
    frame, _ = select([message(local(stamp))])
    assert (len(frame) == 1) is kept


def test_mapper_roles_and_unpriced_names() -> None:
    frame, _ = select([message(local("2026-02-03 10:20"))])
    priced, funnel = rs.map_selected(frame, [message(local("2026-02-03 10:20"))], rs.SPEC)
    roles = dict(zip(priced["ticker"], priced["role"], strict=True))
    assert roles["IBE.MC"] == rs.ROLE_VICTIM
    assert {t for t, r in roles.items() if r == rs.ROLE_BENEFICIARY} == {"ENGI.PA", "ENEL.MI", "EDP.LS", "ELE.MC"}
    assert "indirect_beneficiary:NTGY.MC" in funnel["unpriced_hypotheses"]


def test_mapper_drift_is_refused() -> None:
    frame, _ = select([message(local("2026-02-03 10:20"))])
    with pytest.raises(rs.RemitStudyError):
        rs.map_selected(frame, [], dataclasses.replace(rs.SPEC, exposure_spec_sha256="0" * 64))


# ---------------------------------------------------------------------------------------------------------------------
# Causal price points
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def mkt() -> tuple[dict, dict]:
    return market(days=pd.bdate_range("2026-01-05", "2026-01-30"), sigma=0.001)


def points(mkt: tuple[dict, dict], name: str, stamp: str) -> tuple[dict | None, str]:
    hourly, daily = mkt
    tau = local(stamp)
    day = pd.Timestamp(tau.tz_convert(LOCAL).date())
    return rs.leg_points(rs._bars(hourly[name]), float(daily[name]["close"][day]), tau, day)


@pytest.mark.parametrize(("name", "stamp", "entry"), [
    ("RWE", "2026-01-13 10:20", "11:00"), ("RWE", "2026-01-13 10:55", "11:00"), ("RWE", "2026-01-13 10:55:01", "12:00"),
    ("RWE", "2026-01-13 09:00", "10:00"), ("RWE", "2026-01-13 15:55", "16:00"), ("VER.VI", "2026-01-13 10:20", "10:55"),
    ("EDP.LS", "2026-01-13 09:10", "10:00"),
])
def test_entry_is_the_first_full_bar_at_least_five_minutes_after_publication(mkt, name: str, stamp: str,
                                                                              entry: str) -> None:
    name = "IBE.MC" if name == "RWE" else name
    p, status = points(mkt, name, stamp)
    assert status == "ok"
    assert pd.Timestamp(p["entry_ns"], tz="UTC").tz_convert(LOCAL).strftime("%H:%M") == entry
    assert p["entry_ns"] >= local(stamp).value + 5 * 60 * 10**9


@pytest.mark.parametrize("stamp", ["2026-01-13 15:55:01", "2026-01-13 16:40", "2026-01-13 17:10"])
def test_the_half_bar_never_serves_as_entry(mkt, stamp: str) -> None:
    assert points(mkt, "IBE.MC", stamp) == (None, "no_full_entry_bar")


def test_no_session_no_leg(mkt) -> None:
    hourly, daily = mkt
    tau = local("2026-01-13 10:20")
    day = pd.Timestamp("2026-01-13")
    thinned = hourly["IBE.MC"][hourly["IBE.MC"]["session_date"] != day]
    assert rs.leg_points(rs._bars(thinned), 100.0, tau, day) == (None, "no_session")
    assert rs.leg_points(rs._bars(hourly["IBE.MC"]), math.nan, tau, day) == (None, "no_session")


def test_close_exit_is_the_official_close_not_the_last_hourly_bar(mkt) -> None:
    p, _ = points(mkt, "IBE.MC", "2026-01-13 10:20")
    hourly, daily = mkt
    last_bar = hourly["IBE.MC"][hourly["IBE.MC"]["session_date"] == pd.Timestamp("2026-01-13")]["close"].iloc[-1]
    assert p["close_official"] == daily["IBE.MC"]["close"][pd.Timestamp("2026-01-13")] != last_bar
    assert p["path_8_price"] == p["close_official"]


def test_the_close_exit_carries_the_closing_auction() -> None:
    """Only the official close moves (+50 bps auction print): the close exit sees it, the last full 1h bar does not."""
    inputs = effect_scenario(0.0, 0.0, n=8)
    daily = {k: v.copy() for k, v in inputs.daily.items()}
    for ev in inputs.events:
        day = pd.Timestamp(ev.timestamp_published.tz_convert(LOCAL).date())
        for name in ("ENGI.PA", "ENEL.MI", "EDP.LS", "ELE.MC"):
            daily[name].loc[day, "close"] *= 1.005
    result = rs.run_study(rs.StudyInputs(inputs.events, inputs.load, inputs.hourly, daily))
    legs = result["legs_frame"]
    longs = legs[legs["role"] == rs.ROLE_BENEFICIARY]
    assert (longs["ar_close"] - longs["ar_path_6"]).mean() == pytest.approx(50.0, abs=5.0)
    assert abs(longs["ar_path_6"].mean()) < 5.0


def test_path_points_never_precede_the_entry_and_are_monotone(mkt) -> None:
    p, _ = points(mkt, "IBE.MC", "2026-01-13 10:20")
    stamps = [p[f"path_{h}_ns"] for h in rs.SPEC.path_hours]
    assert stamps == sorted(stamps) and stamps[0] == p["bar_end_ns"] > p["entry_ns"]
    assert p["path_1_price"] == p["bar_close"]


def test_prices_before_the_entry_and_after_the_session_do_not_move_the_returns(mkt) -> None:
    hourly, daily = mkt
    tau = local("2026-01-13 10:20")
    base, _ = points(mkt, "IBE.MC", "2026-01-13 10:20")
    h = hourly["IBE.MC"].copy()
    starts = pd.DatetimeIndex(h.index).tz_convert("UTC")
    before = np.asarray(starts < local("2026-01-13 11:00"))
    next_day = (h["session_date"] > pd.Timestamp("2026-01-13")).to_numpy()
    h.loc[before | next_day, ["open", "close"]] *= 1.37
    day = pd.Timestamp("2026-01-13")
    moved, _ = rs.leg_points(rs._bars(h), float(daily["IBE.MC"]["close"][day]), tau, day)
    for key in ("entry_price", "bar_close", "close_official", *[f"path_{k}_price" for k in rs.SPEC.path_hours]):
        assert moved[key] == pytest.approx(base[key])
    assert moved["pre_close"] != pytest.approx(base["pre_close"])       # only the placebo window sees it


def test_beta_uses_only_sessions_strictly_before_the_event_day() -> None:
    hourly, daily = market(days=pd.bdate_range("2025-08-01", "2026-01-30"), sigma=0.004)
    d, m = daily["IBE.MC"].copy(), daily["^STOXX50E"]
    base = rs.rolling_beta(d, m)
    day = d.index[-5]
    d.loc[day, "close"] *= 1.2
    moved = rs.rolling_beta(d, m)
    assert moved[:day].equals(base[:day])
    assert not math.isclose(moved.iloc[-4], base.iloc[-4])
    assert base.dropna().between(0.0, 2.0).all()


def test_index_price_is_the_first_index_bar_at_or_after_the_time(mkt) -> None:
    hourly, daily = mkt
    bars = rs._bars(hourly["^STOXX50E"])
    day = pd.Timestamp("2026-01-13")
    close = float(daily["^STOXX50E"]["close"][day])
    end = rs._local_ns(day, "17:30")
    h = hourly["^STOXX50E"]
    at_11 = float(h.loc[pd.Timestamp("2026-01-13 11:00", tz=LOCAL), "open"])
    assert rs.index_price_at(bars, close, day, local("2026-01-13 10:55").value, end) == at_11
    assert rs.index_price_at(bars, close, day, local("2026-01-13 11:00").value, end) == at_11
    assert rs.index_price_at(bars, close, day, local("2026-01-13 17:05").value, end) == close
    assert rs.index_price_at(bars, close, day, end, end) == close


# ---------------------------------------------------------------------------------------------------------------------
# Baskets
# ---------------------------------------------------------------------------------------------------------------------
def legs_frame(rows: list[tuple[str, str, str, float, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["event_id", "ticker", "role", "weight", "ar_close"])
    frame["session_day"] = pd.Timestamp("2026-02-03")
    for col in rs.value_columns():
        if col not in frame:
            frame[col] = frame["ar_close"]
    return frame


def selected_for(ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"event_id": ids, "published_local": pd.Timestamp("2026-02-03 10:20", tz=LOCAL),
                         "zone": "ES", "plant_type": "gas", "unit_name": "U", "delta_mw": 500.0,
                         "delta_load_share": 0.02, "shock_class": "1-3 %", "lag_hours": 0.5})


def test_basket_is_half_long_minus_half_short_with_weights_normalised_within_legs() -> None:
    legs = legs_frame([("E", "ENGI.PA", rs.ROLE_BENEFICIARY, 0.1, 30.0), ("E", "ELE.MC", rs.ROLE_BENEFICIARY, 0.3, 10.0),
                       ("E", "IBE.MC", rs.ROLE_VICTIM, 1.0, -40.0)])
    b = rs.basket_frame(legs, selected_for(["E"])).iloc[0]
    long_leg = (0.1 * 30 + 0.3 * 10) / 0.4
    assert b["long_ar_close"] == pytest.approx(long_leg)
    assert b["short_ar_close"] == pytest.approx(40.0)
    assert b["basket_ar_close"] == pytest.approx(0.5 * long_leg + 0.5 * 40.0)
    assert b["net_close"] == pytest.approx(b["basket_ar_close"] - 10.0)


def test_single_leg_baskets_carry_the_full_notional_with_the_registered_sign() -> None:
    legs = legs_frame([("L", "ENGI.PA", rs.ROLE_BENEFICIARY, 0.2, 25.0), ("S", "IBE.MC", rs.ROLE_VICTIM, 0.5, 25.0)])
    b = rs.basket_frame(legs, selected_for(["L", "S"])).set_index("event_id")
    assert b.loc["L", "basket_ar_close"] == pytest.approx(25.0) and math.isnan(b.loc["L", "short_ar_close"])
    assert b.loc["S", "basket_ar_close"] == pytest.approx(-25.0)          # victim rose → short loses
    assert (b["net_close"] == b["basket_ar_close"] - rs.SPEC.round_trip_bps).all()


# ---------------------------------------------------------------------------------------------------------------------
# Inference and strategy
# ---------------------------------------------------------------------------------------------------------------------
def test_events_of_one_day_are_one_observation() -> None:
    days = pd.Series(pd.to_datetime(["2026-01-05", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]))
    values = pd.Series([10.0, 30.0, -5.0, 7.0, 12.0])
    out = rs.day_clustered(values, days)
    by_day = np.array([20.0, -5.0, 7.0, 12.0])
    fit = sm.OLS(by_day, np.ones(4)).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    assert out["n_events"] == 5 and out["n_days"] == 4
    assert out["mean_event"] == pytest.approx(10.8) and out["mean_day"] == pytest.approx(by_day.mean())
    assert out["t"] == pytest.approx(float(fit.tvalues[0]))


def test_strategy_fills_days_without_events_with_zero_and_deflates_with_n_six() -> None:
    calendar = pd.bdate_range("2026-01-05", "2026-03-27")
    baskets = pd.DataFrame({"session_day": calendar[::3], "basket_ar_close": 30.0 + np.arange(len(calendar[::3]))})
    out = rs.strategy_metrics(baskets, calendar)
    series = pd.Series(0.0, index=calendar)
    series[calendar[::3]] = (baskets["basket_ar_close"].to_numpy() - 10.0) / 1e4
    sr = series.mean() / series.std(ddof=1) * math.sqrt(252)
    assert out["n_days"] == len(calendar) and out["n_event_days"] == len(calendar[::3])
    assert out["sharpe_annualised"] == pytest.approx(sr)
    _, _, expected = dsr.calculate_dsr(sr, 6, len(calendar), out["skewness"], out["kurtosis"])
    assert out["dsr"] == pytest.approx(expected) and out["dsr_trials"] == 6


# ---------------------------------------------------------------------------------------------------------------------
# End to end on synthetic markets
# ---------------------------------------------------------------------------------------------------------------------
def test_an_injected_post_publication_impulse_is_recovered_and_passes() -> None:
    result = rs.run_study(effect_scenario(40.0, 40.0))
    p = result["primary"]
    assert result["verdict"]["passed"], result["verdict"]
    assert p["n_days"] == 64 and p["mean_event"] == pytest.approx(40.0, abs=3.0)
    assert result["legs"]["victim_short"]["mean_day"] == pytest.approx(40.0, abs=3.0)
    assert result["legs"]["beneficiary_long"]["mean_day"] == pytest.approx(40.0, abs=3.0)
    assert result["primary_net"]["mean_event"] == pytest.approx(p["mean_event"] - 10.0)
    assert result["cells"]["exit bar (gross)"]["mean_event"] == pytest.approx(40.0, abs=3.0)
    assert abs(result["cells"]["placebo: bar before τ"]["mean_event"]) < 3.0


def test_no_impulse_fails() -> None:
    result = rs.run_study(effect_scenario(0.0, 0.0))
    assert not result["verdict"]["passed"]
    assert not result["verdict"]["checks"]["a_gross_t"] or not result["verdict"]["checks"]["e_dsr"]


def test_a_move_before_publication_is_not_counted_as_alpha() -> None:
    result = rs.run_study(effect_scenario(60.0, 60.0, before_tau=True))
    assert abs(result["primary"]["mean_event"]) < 3.0 and not result["verdict"]["passed"]
    assert result["cells"]["placebo: bar before τ"]["mean_event"] == pytest.approx(60.0, abs=3.0)


def test_an_effect_on_one_leg_only_fails_the_leg_criterion() -> None:
    result = rs.run_study(effect_scenario(80.0, -30.0))       # victim rises: the short leg loses
    assert result["verdict"]["checks"]["c_both_legs_positive"] is False and not result["verdict"]["passed"]


def test_an_effect_below_the_cost_fails_on_net() -> None:
    result = rs.run_study(effect_scenario(6.0, 6.0))
    assert result["primary"]["mean_event"] == pytest.approx(6.0, abs=2.0)
    assert result["verdict"]["checks"]["b_net_positive"] is False


def test_too_few_event_days_fail() -> None:
    result = rs.run_study(effect_scenario(40.0, 40.0, n=20))
    assert result["verdict"]["checks"]["f_min_event_days"] is False and not result["verdict"]["passed"]


def test_synthetic_inputs_keep_every_timestamp_and_never_reuse_real_prices() -> None:
    base = effect_scenario(0.0, 0.0, n=4)
    fake = rs.synthetic_inputs(base, 11)
    for name, frame in base.hourly.items():
        assert fake.hourly[name].index.equals(frame.sort_index().index)
        assert not np.allclose(fake.hourly[name]["open"], frame.sort_index()["open"])
    assert fake.events == base.events


# ---------------------------------------------------------------------------------------------------------------------
# Trial protocol
# ---------------------------------------------------------------------------------------------------------------------
def write_log(path: Path, n: int, extra: str = "") -> Path:
    path.write_text(json.dumps([{"timestamp": "2026-09-27T00:00:00+00:00", "description": f"trial {i + 1}{extra}"}
                                for i in range(n)]), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _protocol_unlocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """The protocol tests exercise a fresh trial; the real lock is tested on its own below."""
    monkeypatch.setattr(rs, "TRIAL_CONSUMED", None)


def test_trial_six_is_consumed_and_locked_in_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert REAL_TRIAL_CONSUMED is not None and "FAIL" in REAL_TRIAL_CONSUMED
    monkeypatch.setattr(rs, "TRIAL_CONSUMED", REAL_TRIAL_CONSUMED)
    for n, flag in ((5, False), (2, True)):
        plan = rs.preflight(log_path=write_log(tmp_path / f"log{n}.json", n), summary_path=tmp_path / "s.json",
                            inputs=effect_scenario(0.0, 0.0, n=3), check_git=False, stale_local_log=flag)
        assert plan.exit_code == rs.EXIT_CONSUMED


def test_preflight_refuses_a_stale_trial_log(tmp_path: Path) -> None:
    plan = rs.preflight(log_path=write_log(tmp_path / "log.json", 2), summary_path=tmp_path / "s.json",
                        inputs=effect_scenario(0.0, 0.0, n=3), check_git=False)
    assert plan.exit_code == rs.EXIT_TRIAL_COUNT and plan.prior_trials == 2


def test_preflight_passes_with_five_prior_trials_and_reads_no_price(tmp_path: Path) -> None:
    inputs = effect_scenario(0.0, 0.0, n=3)
    no_prices = rs.StudyInputs(events=inputs.events, load=inputs.load)
    plan = rs.preflight(log_path=write_log(tmp_path / "log.json", 5), summary_path=tmp_path / "s.json",
                        inputs=no_prices, check_git=False)
    assert plan.problems == () and plan.exit_code == rs.EXIT_PREFLIGHT_ONLY
    assert plan.funnel["trading_hours"] == 3 and plan.funnel["with_priced_hypothesis"] == 3


@pytest.mark.parametrize("state", ["summary", "log_entry"])
def test_a_consumed_trial_cannot_run_again(tmp_path: Path, state: str) -> None:
    summary = tmp_path / "s.json"
    log = write_log(tmp_path / "log.json", 5)
    if state == "summary":
        summary.write_text("{}", encoding="utf-8")
    else:
        write_log(log, 5, extra=f" {rs.SPEC.version}")
    plan = rs.preflight(log_path=log, summary_path=summary, inputs=effect_scenario(0.0, 0.0, n=3), check_git=False)
    assert plan.exit_code == rs.EXIT_CONSUMED


def test_without_confirmation_nothing_is_registered_or_written(tmp_path: Path) -> None:
    log = write_log(tmp_path / "log.json", 5)
    code = rs.execute_trial(confirm_trial=False, log_path=log, summary_path=tmp_path / "s.json",
                            report_path=tmp_path / "r.md", inputs=effect_scenario(40.0, 40.0), check_git=False)
    assert code == rs.EXIT_PREFLIGHT_ONLY and len(json.loads(log.read_text())) == 5
    assert not (tmp_path / "s.json").exists() and not (tmp_path / "r.md").exists()


def test_the_trial_registers_once_as_n_six_then_reports(tmp_path: Path) -> None:
    log = write_log(tmp_path / "log.json", 5)
    kwargs = dict(log_path=log, summary_path=tmp_path / "s.json", report_path=tmp_path / "r.md",
                  inputs=effect_scenario(40.0, 40.0), check_git=False)
    assert rs.execute_trial(confirm_trial=True, **kwargs) == rs.EXIT_PASS
    entries = json.loads(log.read_text())
    assert len(entries) == 6 and rs.SPEC.version in entries[-1]["description"]
    assert entries[-1]["metrics"]["trial_number"] == 6 and entries[-1]["metrics"]["sharpe_per_period"] > 0
    summary = json.loads((tmp_path / "s.json").read_text())
    assert summary["trial_number"] == 6 and summary["verdict"]["passed"] is True and len(summary["events"]) == 64
    assert "PASS" in (tmp_path / "r.md").read_text()
    assert rs.execute_trial(confirm_trial=True, **kwargs) == rs.EXIT_CONSUMED
    assert len(json.loads(log.read_text())) == 6


def test_a_failed_registration_shows_and_saves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    def refuse(*_: object, **__: object) -> int:
        raise dsr.TrialLogError("disk full")

    monkeypatch.setattr(rs, "register_trial", refuse)
    code = rs.execute_trial(confirm_trial=True, log_path=write_log(tmp_path / "log.json", 5),
                            summary_path=tmp_path / "s.json", report_path=tmp_path / "r.md",
                            inputs=effect_scenario(40.0, 40.0), check_git=False)
    assert code == rs.EXIT_TRIAL_LOG and not (tmp_path / "s.json").exists()
    assert "bps/Event" not in capsys.readouterr().out


def test_a_stale_local_log_registers_trial_six_with_a_transfer_note(tmp_path: Path) -> None:
    log = write_log(tmp_path / "log.json", 2)
    kwargs = dict(log_path=log, summary_path=tmp_path / "s.json", report_path=tmp_path / "r.md",
                  inputs=effect_scenario(0.0, 0.0), check_git=False)
    assert rs.execute_trial(confirm_trial=True, **kwargs) == rs.EXIT_TRIAL_COUNT      # never without the flag
    assert rs.execute_trial(confirm_trial=True, stale_local_log=True, **kwargs) in (rs.EXIT_PASS, rs.EXIT_FAIL)
    entries = json.loads(log.read_text())
    assert len(entries) == 3 and entries[-1]["description"].startswith("[TRIAL #6 | lokale Log-Kopie veraltet")
    assert entries[-1]["metrics"]["trial_number"] == 6 and entries[-1]["metrics"]["stale_local_log"] is True
    assert entries[-1]["metrics"]["local_log_entries_before"] == 2
    summary = json.loads((tmp_path / "s.json").read_text())
    assert summary["trial_number"] == 6 and summary["trial_log"]["local_log_position"] == 3
    assert summary["strategy"]["dsr_trials"] == 6


def test_the_stale_flag_never_accepts_a_longer_log(tmp_path: Path) -> None:
    plan = rs.preflight(log_path=write_log(tmp_path / "log.json", 6), summary_path=tmp_path / "s.json",
                        inputs=effect_scenario(0.0, 0.0, n=3), check_git=False, stale_local_log=True)
    assert plan.exit_code == rs.EXIT_TRIAL_COUNT
