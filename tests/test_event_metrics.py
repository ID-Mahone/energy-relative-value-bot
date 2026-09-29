"""Grid Shock Metric (src/features/event_metrics.py) on synthetic UMM events. Offline only."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from src.data.remit_umm_scraper import AvailabilityInterval, EventStatus, UmmEvent
from src.features import event_metrics as em

T0 = pd.Timestamp("2026-10-05 07:00", tz="UTC")  # after the registration of the static prior
LIVE = em.default_load_reference()


def _event(*, zone: str | None = "FR", mw: float = 1500.0, nominal: float = 1500.0, revision: int = 1,
           status: EventStatus = EventStatus.NEW, published: pd.Timestamp = T0, start: pd.Timestamp = T0,
           hours: float = 72.0, mrid: str = "OUT-1", plant: str = "nuclear",
           fetched: pd.Timestamp | None = None, profile: tuple[AvailabilityInterval, ...] | None = None) -> UmmEvent:
    end = start + pd.Timedelta(hours=hours)
    availability = profile or (AvailabilityInterval(start, end, nominal - mw),)
    capacity = max(max(0.0, nominal - i.available_mw) for i in availability) if not math.isnan(nominal) else math.nan
    doc_status = {EventStatus.CANCELLED: "A09", EventStatus.WITHDRAWN: "A13"}.get(status, "A05")
    return UmmEvent(
        document_mrid=mrid, revision_number=revision, series_mrid="1", document_type="A80",
        timestamp_published=published, fetched_at_utc=fetched, doc_status=doc_status, event_status=status,
        business_type="A54", bidding_zone=zone, bidding_zone_eic=None, psr_type="B14", plant_type=plant,
        unit_eic=f"{mrid}-EIC", unit_name=f"UNIT {mrid}", production_unit_eic=None, production_unit_name=None,
        location=None, nominal_mw=nominal, outage_start_utc=start, outage_end_utc=end, availability=availability,
        capacity_unavailable_mw=capacity)


# ---------------------------------------------------------------------------------------------------------------------
# The motivating example and the classes
# ---------------------------------------------------------------------------------------------------------------------
def test_the_same_1500_mw_is_extreme_in_austria_but_moderate_in_france() -> None:
    at = em.grid_shock(_event(zone="AT"), LIVE)
    fr = em.grid_shock(_event(zone="FR"), LIVE)
    assert at.load_share == pytest.approx(1500 / 8160) and at.shock_class == em.SHOCK_EXTREME
    assert fr.load_share == pytest.approx(1500 / 53730) and fr.shock_class == em.SHOCK_MODERATE
    assert at.load_share / fr.load_share == pytest.approx(53730 / 8160)
    assert at.load_status == em.LOAD_OK and "Ember" in at.load_source


@pytest.mark.parametrize(("share", "label"), [
    (0.0, "none"), (0.0049, "minor"), (0.0099, "minor"), (0.01, "moderate"), (0.0299, "moderate"),
    (0.03, "major"), (0.0999, "major"), (0.10, "extreme"), (0.5, "extreme"), (math.nan, "unknown"),
])
def test_shock_class_boundaries(share: float, label: str) -> None:
    assert em.classify_shock(share) == label


def test_reference_load_table_is_the_registered_prior() -> None:
    # Ember yearly data, "Demand" 2024 [TWh] / 8784 h, rounded to 10 MW (DE_LU = DEU 522.3 + LUX 6.7 TWh)
    assert em.REFERENCE_MEAN_LOAD_MW["DE_LU"] == 60_230.0 and em.REFERENCE_MEAN_LOAD_MW["FR"] == 53_730.0
    assert em.REFERENCE_MEAN_LOAD_MW["AT"] == 8_160.0 and em.REFERENCE_MEAN_LOAD_MW["ES"] == 30_820.0
    assert not any(zone.startswith(("IT_", "SE_", "NO_", "DK_")) for zone in em.REFERENCE_MEAN_LOAD_MW)
    with pytest.raises(TypeError):
        em.REFERENCE_MEAN_LOAD_MW["FR"] = 1.0  # type: ignore[index]


# ---------------------------------------------------------------------------------------------------------------------
# Look-ahead guards
# ---------------------------------------------------------------------------------------------------------------------
def test_static_prior_is_not_served_for_earlier_events() -> None:
    old = _event(zone="AT", published=pd.Timestamp("2024-03-01", tz="UTC"),
                 start=pd.Timestamp("2024-03-01", tz="UTC"))
    shock = em.grid_shock(old, LIVE)
    assert shock.load_status == em.LOAD_NOT_AVAILABLE
    assert math.isnan(shock.load_share) and shock.shock_class == em.SHOCK_UNKNOWN
    assert shock.capacity_unavailable_mw == 1500.0  # the message itself is kept


def test_unknown_zones_have_no_load() -> None:
    for zone in (None, "IT_NORD", "SE_3"):
        shock = em.grid_shock(_event(zone=zone), LIVE)
        assert shock.load_status == em.LOAD_ZONE_UNKNOWN and shock.shock_class == em.SHOCK_UNKNOWN


def _hourly_load(zone: str, start: str, end: str, level: float, publish_lag_h: float = 1.0) -> pd.DataFrame:
    stamps = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
    return pd.DataFrame({"zone": zone, "timestamp_utc": stamps, "load_mw": level,
                         "published_utc": stamps + pd.Timedelta(hours=publish_lag_h)})


def test_trailing_reference_is_causal() -> None:
    tau = pd.Timestamp("2024-06-01 12:00", tz="UTC")
    past = _hourly_load("AT", "2023-06-01", "2024-06-01 12:00", 7000.0)
    future = _hourly_load("AT", "2024-06-01 12:00", "2024-12-31", 7000.0)
    reference = em.TrailingLoadReference(pd.concat([past, future]), window=pd.Timedelta(days=30))
    base = reference.lookup("AT", tau)
    assert base.ok and base.mean_load_mw == pytest.approx(7000.0)
    scrambled = future.assign(load_mw=np.random.default_rng(7).uniform(0, 50_000, len(future)))
    perturbed = em.TrailingLoadReference(pd.concat([past, scrambled]), window=pd.Timedelta(days=30))
    assert perturbed.lookup("AT", tau) == base  # nothing at or after τ can move the reference


def test_trailing_reference_ignores_rows_not_yet_published() -> None:
    tau = pd.Timestamp("2024-06-01 12:00", tz="UTC")
    frame = _hourly_load("AT", "2024-05-31 12:00", "2024-06-01 12:00", 6000.0, publish_lag_h=1.0)
    frame.loc[frame.index[-1], "load_mw"] = 1_000_000.0  # hour 11:00-12:00, published 12:00 = τ: not usable
    reference = em.TrailingLoadReference(frame, window=pd.Timedelta(hours=24), min_coverage=0.9)
    assert reference.lookup("AT", tau).mean_load_mw == pytest.approx(6000.0)


def test_trailing_reference_requires_coverage() -> None:
    frame = _hourly_load("FR", "2024-05-01", "2024-06-01", 50_000.0)
    frame.loc[frame.index[: len(frame) // 2], "load_mw"] = np.nan
    reference = em.TrailingLoadReference(frame, window=pd.Timedelta(days=31), min_coverage=0.9)
    assert reference.lookup("FR", pd.Timestamp("2024-06-01", tz="UTC")).status == em.LOAD_INSUFFICIENT
    assert reference.lookup("AT", pd.Timestamp("2024-06-01", tz="UTC")).status == em.LOAD_ZONE_UNKNOWN


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda f: f.drop(columns="published_utc"), "Spalten"),
    (lambda f: f.assign(timestamp_utc=f["timestamp_utc"].dt.tz_localize(None)), "tz-aware"),
    (lambda f: f.assign(load_mw=-1.0), "negative"),
    (lambda f: f.assign(published_utc=f["timestamp_utc"] - pd.Timedelta(hours=1)), "Look-ahead"),
    (lambda f: pd.concat([f, f.iloc[:1]]), "doppelte"),
])
def test_trailing_reference_rejects_bad_input(mutate: object, match: str) -> None:
    frame = _hourly_load("FR", "2024-05-01", "2024-05-02", 50_000.0)
    with pytest.raises(ValueError, match=match):
        em.TrailingLoadReference(mutate(frame))  # type: ignore[operator]


def test_research_uses_the_trailing_reference_for_history() -> None:
    tau = pd.Timestamp("2024-06-01 12:00", tz="UTC")
    reference = em.TrailingLoadReference(_hourly_load("AT", "2023-06-01", "2024-06-01 12:00", 7500.0))
    shock = em.grid_shock(_event(zone="AT", published=tau, start=tau), reference)
    assert shock.load_status == em.LOAD_OK and shock.load_share == pytest.approx(1500 / 7500)


def test_fetched_basis_uses_the_measured_arrival() -> None:
    arrival = T0 + pd.Timedelta(minutes=20)
    event = _event(fetched=arrival)
    assert em.grid_shock(event, LIVE, basis="fetched").available_at_utc == arrival
    with pytest.raises(ValueError, match="fetched_at_utc"):
        em.grid_shock(_event(), LIVE, basis="fetched")
    with pytest.raises(ValueError, match="Zeitbasis"):
        em.grid_shock(event, LIVE, basis="event")


# ---------------------------------------------------------------------------------------------------------------------
# Duration, revisions and cancellations
# ---------------------------------------------------------------------------------------------------------------------
def test_energy_share_scales_with_duration_within_the_horizon() -> None:
    short = em.grid_shock(_event(zone="AT", hours=24.0), LIVE)
    week = em.grid_shock(_event(zone="AT", hours=24.0 * 30), LIVE)
    assert short.energy_share == pytest.approx(1500 * 24 / (8160 * 168))
    assert week.energy_share == pytest.approx(1500 / 8160)  # capped at the 168 h horizon
    assert short.load_share == week.load_share and short.expected_duration_hours == 24.0


def test_revisions_carry_the_news_content_and_cancellations_are_relief() -> None:
    first = _event(zone="AT", mw=1500.0, revision=1)
    update = _event(zone="AT", mw=600.0, revision=2, published=T0 + pd.Timedelta(hours=5))
    cancel = _event(zone="AT", mw=600.0, revision=3, status=EventStatus.CANCELLED,
                    published=T0 + pd.Timedelta(hours=9))
    frame = em.grid_shock_frame([cancel, update, first], LIVE).set_index("revision_number")
    assert frame.loc[1, "delta_capacity_mw"] == 1500.0 and pd.isna(frame.loc[1, "previous_revision"])
    assert frame.loc[2, "delta_capacity_mw"] == -900.0 and frame.loc[2, "previous_revision"] == 1
    assert frame.loc[3, "capacity_unavailable_mw"] == 0.0 and frame.loc[3, "shock_class"] == em.SHOCK_NONE
    assert frame.loc[3, "delta_capacity_mw"] == -600.0 and frame.loc[3, "energy_share"] == 0.0
    assert frame.loc[2, "delta_load_share"] == pytest.approx(-900 / 8160)
    assert list(em.grid_shock_frame([cancel, update, first], LIVE)["revision_number"]) == [1, 2, 3]


def test_an_update_without_a_known_predecessor_has_unknown_news_content() -> None:
    shock = em.grid_shock(_event(revision=4), LIVE)
    assert math.isnan(shock.delta_capacity_mw) and shock.previous_revision is None
    with pytest.raises(ValueError, match="keine frühere Revision"):
        em.grid_shock(_event(revision=2), LIVE, previous=_event(revision=3))
    with pytest.raises(ValueError, match="keine frühere Revision"):
        em.grid_shock(_event(revision=2), LIVE, previous=_event(revision=1, mrid="OTHER"))


def test_a_later_available_revision_is_not_used_as_predecessor() -> None:
    late_first = _event(revision=1, published=T0 + pd.Timedelta(hours=3))  # visible only after revision 2
    second = _event(revision=2, mw=500.0, published=T0 + pd.Timedelta(hours=1))
    frame = em.grid_shock_frame([late_first, second], LIVE).set_index("revision_number")
    assert pd.isna(frame.loc[2, "previous_revision"]) and math.isnan(frame.loc[2, "delta_capacity_mw"])


def test_frame_rejects_duplicates_and_handles_empty_input() -> None:
    with pytest.raises(ValueError, match="doppelte"):
        em.grid_shock_frame([_event(), _event()], LIVE)
    assert em.grid_shock_frame([], LIVE).empty
    assert list(em.grid_shock_frame([_event()], LIVE).columns) == list(em.GRID_SHOCK_COLUMNS)


def test_missing_capacity_is_unknown_not_zero() -> None:
    shock = em.grid_shock(_event(nominal=math.nan), LIVE)
    assert math.isnan(shock.load_share) and shock.shock_class == em.SHOCK_UNKNOWN


# ---------------------------------------------------------------------------------------------------------------------
# Point-in-time zone state
# ---------------------------------------------------------------------------------------------------------------------
def test_active_unavailability_is_point_in_time() -> None:
    a1 = _event(mrid="A", zone="AT", mw=1000.0, published=T0)
    a2 = _event(mrid="A", zone="AT", mw=400.0, revision=2, published=T0 + pd.Timedelta(hours=6))
    b1 = _event(mrid="B", zone="AT", mw=300.0, published=T0 + pd.Timedelta(hours=1), plant="gas")
    b2 = _event(mrid="B", zone="AT", mw=300.0, revision=2, status=EventStatus.CANCELLED,
                published=T0 + pd.Timedelta(hours=8), plant="gas")
    c1 = _event(mrid="C", zone="FR", mw=1300.0, published=T0 + pd.Timedelta(hours=2))
    events = [a1, a2, b1, b2, c1]

    at_publication = em.active_unavailability(events, T0, load_reference=LIVE)
    assert at_publication.empty  # strict: a message is usable only after its publication instant

    mid = em.active_unavailability(events, T0 + pd.Timedelta(hours=7), load_reference=LIVE).set_index("bidding_zone")
    assert mid.loc["AT", "unavailable_mw"] == 700.0 and mid.loc["AT", "n_outages"] == 2
    assert mid.loc["AT", "load_share"] == pytest.approx(700 / 8160) and mid.loc["AT", "shock_class"] == em.SHOCK_MAJOR
    assert mid.loc["FR", "unavailable_mw"] == 1300.0
    assert list(em.active_unavailability(events, T0 + pd.Timedelta(hours=7))["bidding_zone"]) == ["FR", "AT"]

    later = em.active_unavailability(events, T0 + pd.Timedelta(hours=9), load_reference=LIVE,
                                     by_plant_type=True).set_index(["bidding_zone", "plant_type"])
    assert later.loc[("AT", "nuclear"), "unavailable_mw"] == 400.0 and ("AT", "gas") not in later.index

    after_end = em.active_unavailability(events, T0 + pd.Timedelta(hours=80))
    assert after_end.empty


def test_active_unavailability_reads_the_profile_and_counts_unknown_capacity() -> None:
    profile = (AvailabilityInterval(T0, T0 + pd.Timedelta(hours=10), 0.0),
               AvailabilityInterval(T0 + pd.Timedelta(hours=10), T0 + pd.Timedelta(hours=72), 900.0))
    ramp = _event(mrid="R", zone="DE_LU", nominal=1200.0, profile=profile)
    unknown = _event(mrid="U", zone="DE_LU", nominal=math.nan)
    state = em.active_unavailability([ramp, unknown], T0 + pd.Timedelta(hours=12), load_reference=LIVE)
    row = state.set_index("bidding_zone").loc["DE_LU"]
    assert row["unavailable_mw"] == 300.0 and row["n_outages"] == 2 and row["n_unknown_capacity"] == 1
    unmapped = em.active_unavailability([_event(zone=None)], T0 + pd.Timedelta(hours=1), load_reference=LIVE)
    assert unmapped.loc[0, "bidding_zone"] == em.UNMAPPED_ZONE and unmapped.loc[0, "load_status"] == "zone_unknown"


def test_fetched_basis_delays_the_state_until_arrival() -> None:
    event = _event(fetched=T0 + pd.Timedelta(minutes=30))
    assert em.active_unavailability([event], T0 + pd.Timedelta(minutes=10), basis="fetched").empty
    assert not em.active_unavailability([event], T0 + pd.Timedelta(minutes=10)).empty


def test_static_reference_validation() -> None:
    with pytest.raises(ValueError, match="ungültig"):
        em.StaticLoadReference({"AT": 0.0}, "x", pd.Timestamp("2026-01-01", tz="UTC"))
    with pytest.raises(ValueError, match="tz-aware"):
        em.StaticLoadReference({"AT": 1.0}, "x", pd.Timestamp("2026-01-01"))
    event = dataclasses.replace(_event(zone="AT"))
    assert em.grid_shock(event, LIVE, horizon_hours=24).horizon_hours == 24.0
    with pytest.raises(ValueError, match="horizon_hours"):
        em.grid_shock(event, LIVE, horizon_hours=0)
