"""Exposure & direction mapper (src/features/exposure_mapper.py): frozen specification, eligibility, direct victims,
indirect beneficiaries, zone rules and fail-safes. Offline - synthetic messages against the frozen plant registry."""

from __future__ import annotations

import dataclasses
import math

import pandas as pd
import pytest

from src.data import plant_ownership_registry as reg
from src.data.remit_umm_scraper import AvailabilityInterval, EventStatus, UmmEvent
from src.features import event_metrics as em
from src.features import exposure_mapper as xm

# Frozen 2026-09-30 together with the registry, before any contact with an equity series.
FROZEN_SPEC_SHA256 = "7c05f3a26e41585faa54134b375ac12aaa95867bd0c3d4dc27c8b38e2b02b441"
FROZEN_REGISTRY_SHA256 = "b2098a2a193ee5a61385fd56748251e31203894dc9944f6091ac461e93719c59"

ALMARAZ = reg.get_plant("es_almaraz")
ALMARAZ_GU = ALMARAZ.units[0].generation_units[0]
ALMARAZ_PU = ALMARAZ.units[0].eic


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


def shock(plant_id: str, at: str, *, mw: float = 500.0, zone: str | None | bool = True, business_type: str | None = "A54",
          status: str = "new", unit: str | None | bool = True, pu: str | None | bool = True) -> xm.ShockInput:
    """A message about the first unit of ``plant_id``; ``True`` = take the value from the registry."""
    plant = reg.get_plant(plant_id)
    first = plant.units[0]
    unit_eic = (first.generation_units[0] if first.generation_units else None) if unit is True else unit
    pu_eic = first.eic if pu is True else pu
    bidding_zone = reg.zone_at(plant, ts(at)) if zone is True else zone
    return xm.ShockInput(f"{plant_id}@{at}", unit_eic, pu_eic, bidding_zone, business_type, status, ts(at), mw)


def by_role(result: xm.MappingResult) -> tuple[dict[str, xm.Hypothesis], dict[str, xm.Hypothesis]]:
    return ({h.ticker: h for h in result.victims}, {h.ticker: h for h in result.beneficiaries})


def flexible_mw(plant: reg.Plant, at: pd.Timestamp) -> float:
    """Independent restatement of 'producing flexible MW' for zones without Italian re-registration groups."""
    if (plant.closed_on is not None and at >= ts(plant.closed_on)) or plant.in_reserve(at):
        return 0.0
    return sum(u.capacity_mw for u in plant.units
               if u.counted and u.producing(at) and u.technology in reg.FLEXIBLE_TECHNOLOGIES)


# ---------------------------------------------------------------------------------------------------------------------
# Freeze
# ---------------------------------------------------------------------------------------------------------------------
def test_specification_is_frozen_and_bound_to_the_frozen_registry() -> None:
    assert xm.SPEC.sha256() == FROZEN_SPEC_SHA256, "Mapper-Spezifikation geändert: neue Registrierung nötig"
    assert xm.SPEC.registry_sha256 == xm.FROZEN_REGISTRY_SHA256 == FROZEN_REGISTRY_SHA256 == reg.registry_sha256()
    assert xm.SPEC.registry_version == reg.REGISTRY_VERSION == "plants-v1-2026-09-30"
    assert xm.SPEC.version == "exposure-v1-2026-09-30"
    assert xm.SPEC.eligible_business_types == ("A54",) and xm.SPEC.eligible_statuses == ("new", "update")
    assert (xm.SPEC.victim_direction, xm.SPEC.beneficiary_direction) == (-1, 1)
    assert set(xm.SPEC.flexible_technologies) == reg.FLEXIBLE_TECHNOLOGIES
    assert xm.SPEC.min_shock_mw == 0.0 and xm.SPEC.time_basis == "published"
    xm.check_registry()


@pytest.mark.parametrize("change", [
    {"min_shock_mw": 50.0}, {"eligible_statuses": ("new",)}, {"eligible_business_types": ("A53", "A54")},
    {"flexible_technologies": (reg.GAS,)}, {"exclude_victims_from_beneficiaries": False},
    {"exclude_event_plant_from_beneficiaries": False}, {"time_basis": "fetched"}, {"version": "exposure-v2"},
])
def test_every_rule_change_changes_the_specification_hash(change: dict[str, object]) -> None:
    assert dataclasses.replace(xm.SPEC, **change).sha256() != FROZEN_SPEC_SHA256


@pytest.mark.parametrize("change", [
    {"victim_direction": 1}, {"beneficiary_direction": -1}, {"time_basis": "decided"},
    {"flexible_technologies": ("wind",)}, {"flexible_technologies": ()}, {"min_shock_mw": -1.0},
    {"min_shock_mw": math.nan},
])
def test_invalid_specifications_are_rejected(change: dict[str, object]) -> None:
    with pytest.raises(xm.ExposureMapperError):
        dataclasses.replace(xm.SPEC, **change)


def test_mapper_refuses_a_different_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    other = dataclasses.replace(xm.SPEC, registry_sha256="0" * 64)
    with pytest.raises(xm.ExposureMapperError, match="neue Registrierung"):
        xm.map_shock(shock("es_almaraz", "2024-06-01"), other)
    plants = list(reg.PLANTS)
    plants[0] = dataclasses.replace(plants[0], name=plants[0].name + " (edited)")
    monkeypatch.setattr(reg, "PLANTS", tuple(plants))
    with pytest.raises(xm.ExposureMapperError):
        xm.map_shock(shock("es_almaraz", "2024-06-01"))
    with pytest.raises(xm.ExposureMapperError):
        xm.map_grid_shocks([], pd.DataFrame(columns=["event_id", "delta_capacity_mw"]))


def test_shock_input_requires_a_timezone() -> None:
    with pytest.raises(xm.ExposureMapperError):
        xm.ShockInput("E", ALMARAZ_GU, None, "ES", "A54", "new", pd.Timestamp("2024-06-01"), 100.0)


# ---------------------------------------------------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("kwargs", "status"), [
    ({"business_type": "A53"}, xm.STATUS_NOT_UNPLANNED),
    ({"business_type": None}, xm.STATUS_NOT_UNPLANNED),
    ({"status": "cancelled"}, xm.STATUS_NOT_ELIGIBLE_STATUS),
    ({"status": "withdrawn"}, xm.STATUS_NOT_ELIGIBLE_STATUS),
    ({"mw": 0.0}, xm.STATUS_SHOCK_NOT_POSITIVE),
    ({"mw": -300.0}, xm.STATUS_SHOCK_NOT_POSITIVE),
    ({"mw": math.nan}, xm.STATUS_SHOCK_NOT_POSITIVE),
    ({"mw": math.inf}, xm.STATUS_SHOCK_NOT_POSITIVE),
    ({"unit": "10X-NOT-A-UNIT-0", "pu": None}, xm.STATUS_UNIT_NOT_REGISTERED),
    ({"unit": None, "pu": None}, xm.STATUS_UNIT_NOT_REGISTERED),
])
def test_ineligible_messages_map_nothing(kwargs: dict[str, object], status: str) -> None:
    result = xm.map_shock(shock("es_almaraz", "2024-06-01", **kwargs))  # type: ignore[arg-type]
    assert result.status == status and result.hypotheses == () and result.plant_id is None


def test_update_messages_are_mapped_like_new_ones() -> None:
    new = xm.map_shock(shock("es_almaraz", "2024-06-01"))
    update = xm.map_shock(shock("es_almaraz", "2024-06-01", status="update"))
    assert new.status == update.status == xm.STATUS_MAPPED and new.hypotheses == update.hypotheses


# ---------------------------------------------------------------------------------------------------------------------
# Direct victims and indirect beneficiaries
# ---------------------------------------------------------------------------------------------------------------------
def test_almaraz_victims_are_the_look_through_owners_with_direction_minus_one() -> None:
    at = ts("2024-06-01")
    result = xm.map_shock(shock("es_almaraz", "2024-06-01", mw=1000.0))
    victims, beneficiaries = by_role(result)
    assert result.plant_id == "es_almaraz" and result.matched_by == "generation_unit" and result.zone == "ES"
    expected = {t: e.share for t, e in reg.ticker_exposures(ALMARAZ, at, ALMARAZ_GU).items()}
    assert expected.keys() == {"IBE.MC", "ELE.MC", "ENEL.MI", "NTGY.MC"}
    assert {t: h.share for t, h in victims.items()} == pytest.approx(expected)
    assert victims["IBE.MC"].share == pytest.approx(0.52687)
    assert victims["ELE.MC"].share == pytest.approx(0.36021)
    assert victims["ENEL.MI"].share == pytest.approx(0.70101 * 0.36021)         # Enel via its 70.1 % in Endesa
    for h in victims.values():
        assert h.direction == -1 and h.weight == h.share and h.attributable_mw == pytest.approx(h.share * 1000.0)
        assert h.plants == ("es_almaraz",) and h.zone == "ES" and h.as_of_utc == at
    assert not victims.keys() & beneficiaries.keys()
    for ticker in victims:
        if any(ticker in reg.ticker_exposures(p, at) for p in reg.PLANTS
               if p is not ALMARAZ and reg.zone_at(p, at) == "ES" and flexible_mw(p, at) > 0):
            assert f"{xm.FLAG_VICTIM_EXCLUDED}:{ticker}" in result.flags


def test_almaraz_beneficiaries_are_recomputed_independently() -> None:
    at = ts("2024-06-01")
    result = xm.map_shock(shock("es_almaraz", "2024-06-01"))
    zone_plants = [p for p in reg.PLANTS if p is not ALMARAZ and reg.zone_at(p, at) == "ES"]
    total = sum(flexible_mw(p, at) for p in zone_plants)
    assert result.zone_flexible_mw == pytest.approx(total) and total > 20_000
    victims = {h.ticker for h in result.victims}
    expected: dict[str, float] = {}
    for plant in zone_plants:
        mw = flexible_mw(plant, at)
        for ticker, e in reg.ticker_exposures(plant, at).items():
            if mw > 0 and ticker not in victims:
                expected[ticker] = expected.get(ticker, 0.0) + e.share * mw
    _, beneficiaries = by_role(result)
    assert beneficiaries.keys() == expected.keys() == {"ENGI.PA", "EDP.LS"}
    for ticker, h in beneficiaries.items():
        assert h.direction == 1 and h.attributable_mw == pytest.approx(expected[ticker])
        assert h.weight == h.share == pytest.approx(expected[ticker] / total)
        assert "es_almaraz" not in h.plants and all(reg.zone_at(reg.get_plant(p), at) == "ES" for p in h.plants)


def test_drawing_right_victim_and_no_listed_competitor_in_france() -> None:
    result = xm.map_shock(shock("fr_tricastin", "2024-06-01", mw=900.0))
    victims, beneficiaries = by_role(result)
    assert list(victims) == ["ENGI.PA"] and victims["ENGI.PA"].share == pytest.approx(0.125)
    assert victims["ENGI.PA"].attributable_mw == pytest.approx(112.5)
    assert beneficiaries == {} and f"{xm.FLAG_VICTIM_EXCLUDED}:ENGI.PA" in result.flags
    assert result.zone_flexible_mw > 0


def test_plant_without_a_universe_owner_still_yields_beneficiaries() -> None:
    result = xm.map_shock(shock("de_irsching", "2024-06-01"))
    victims, beneficiaries = by_role(result)
    assert victims == {} and xm.FLAG_NO_UNIVERSE_OWNER in result.flags
    assert result.status == xm.STATUS_MAPPED and result.zone == "DE_LU"
    assert "RWE.DE" in beneficiaries and all(h.direction == 1 for h in beneficiaries.values())


def test_generation_unit_override_beats_the_production_unit_stake() -> None:
    by_gu = xm.map_shock(shock("de_walsum", "2020-06-01", unit="11WD7WALS1S--10A", pu=None, mw=100.0))
    by_pu = xm.map_shock(shock("de_walsum", "2020-06-01", unit=None, pu="11WD7WALS1S--KW0", mw=100.0))
    assert by_gu.matched_by == "generation_unit" and by_pu.matched_by == "production_unit"
    assert by_role(by_gu)[0]["EVN.VI"].share == pytest.approx(0.49)
    assert by_role(by_pu)[0]["EVN.VI"].share == pytest.approx(0.3244)
    assert by_role(by_gu)[0]["EVN.VI"].attributable_mw == pytest.approx(49.0)
    after = xm.map_shock(shock("de_walsum", "2021-10-01", unit="11WD7WALS1S--10A", pu=None))
    assert "EVN.VI" not in by_role(after)[0]                                     # EVN sold on 2021-09-30


def test_uniper_owner_changes_move_the_victim_between_e_on_and_fortum() -> None:
    staudinger = "de_staudinger"
    assert set(by_role(xm.map_shock(shock(staudinger, "2016-06-01")))[0]) == {"EOAN.DE"}
    mid = by_role(xm.map_shock(shock(staudinger, "2017-06-01")))[0]
    assert set(mid) == {"EOAN.DE"} and mid["EOAN.DE"].share < 1.0
    assert set(by_role(xm.map_shock(shock(staudinger, "2021-06-01")))[0]) == {"FORTUM.HE"}
    late = xm.map_shock(shock(staudinger, "2024-06-01"))
    assert by_role(late)[0] == {} and xm.FLAG_NO_UNIVERSE_OWNER in late.flags   # Uniper nationalised 2022-12-21


# ---------------------------------------------------------------------------------------------------------------------
# Fail-safes: ambiguity, reserve/closure, zones
# ---------------------------------------------------------------------------------------------------------------------
def test_uncertain_ownership_boundary_gives_no_hypothesis_but_a_flag() -> None:
    result = xm.map_shock(shock("es_los_barrios", "2015-03-15"))                 # E.ON Spain sale: month precision
    assert f"{xm.FLAG_AMBIGUOUS}:EOAN.DE" in result.flags
    assert all(h.ticker != "EOAN.DE" for h in result.hypotheses)
    clear = xm.map_shock(shock("es_los_barrios", "2014-12-01"))
    assert "EOAN.DE" in by_role(clear)[0] and not any(f.startswith(xm.FLAG_AMBIGUOUS) for f in clear.flags)
    datteln = xm.map_shock(shock("de_datteln_4", "2019-01-10"))                  # Fortum stake step: quarter precision
    assert f"{xm.FLAG_AMBIGUOUS}:FORTUM.HE" in datteln.flags
    assert all(h.ticker != "FORTUM.HE" for h in datteln.hypotheses)


def test_reserve_and_closed_plants_are_flagged_and_never_beneficiary_capacity() -> None:
    reserve = xm.map_shock(shock("de_irsching", "2019-06-01"))
    assert xm.FLAG_PLANT_NOT_PRODUCING in reserve.flags
    neurath_2019 = xm.map_shock(shock("de_neurath", "2019-06-01"))
    neurath_2021 = xm.map_shock(shock("de_neurath", "2021-06-01"))
    in_2019 = {p for h in neurath_2019.beneficiaries for p in h.plants}
    in_2021 = {p for h in neurath_2021.beneficiaries for p in h.plants}
    assert "de_irsching" not in in_2019 and "de_irsching" in in_2021            # grid reserve until 2020-09-30


def test_german_and_austrian_plants_share_one_zone_before_the_split() -> None:
    before = xm.map_shock(shock("de_neurath", "2018-09-30 21:59"))
    after = xm.map_shock(shock("de_neurath", "2018-09-30 22:00"))
    assert before.zone == "DE_AT_LU" and after.zone == "DE_LU"
    assert {"VER.VI", "EVN.VI"} <= set(by_role(before)[1])
    assert not {"VER.VI", "EVN.VI"} & set(by_role(after)[1])
    assert before.zone_flexible_mw > after.zone_flexible_mw


def test_zone_from_registry_and_zone_mismatch_are_flagged() -> None:
    reference = xm.map_shock(shock("es_almaraz", "2024-06-01"))
    unmapped = xm.map_shock(shock("es_almaraz", "2024-06-01", zone=None))
    assert unmapped.zone == "ES" and xm.FLAG_ZONE_FROM_REGISTRY in unmapped.flags
    assert unmapped.hypotheses == reference.hypotheses
    mismatch = xm.map_shock(shock("es_almaraz", "2024-06-01", zone="PT"))
    assert mismatch.zone == "PT" and xm.FLAG_ZONE_MISMATCH in mismatch.flags  # the message wins
    assert all(reg.zone_at(reg.get_plant(p), ts("2024-06-01")) == "PT"
               for h in mismatch.beneficiaries for p in h.plants)
    assert by_role(mismatch)[0].keys() == by_role(reference)[0].keys()


# ---------------------------------------------------------------------------------------------------------------------
# Invariants over the whole registry
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("at", ["2016-06-01", "2019-06-01", "2023-06-01", "2026-06-01"])
def test_invariants_for_an_outage_at_every_registered_plant(at: str) -> None:
    tau = ts(at)
    universe = set(reg.UNIVERSE_TICKERS)
    for plant in reg.PLANTS:
        result = xm.map_shock(shock(plant.plant_id, at, mw=250.0), verify_registry=False)
        assert result.status == xm.STATUS_MAPPED and result.plant_id == plant.plant_id, plant.plant_id
        victims, beneficiaries = by_role(result)
        assert len(victims) + len(beneficiaries) == len(result.hypotheses)       # one hypothesis per ticker and role
        assert not victims.keys() & beneficiaries.keys()
        assert (victims.keys() | beneficiaries.keys()) <= universe
        for h in victims.values():
            assert h.direction == -1 and 0 < h.share <= 1 and h.attributable_mw == pytest.approx(250.0 * h.share)
        for h in beneficiaries.values():
            assert h.direction == 1 and 0 < h.weight <= 1 + 1e-9 and plant.plant_id not in h.plants
            for pid in h.plants:
                other = reg.get_plant(pid)
                assert reg.zone_at(other, tau) == result.zone
                assert reg.producing_capacity_mw(other, tau, flexible_only=True) > 0
        # Weights are no partition: a parent look-through (Enel via Endesa) counts the same MW twice. Without the
        # parent-only exposures the victims hold at most the plant and the beneficiaries at most the zone.
        gu = plant.units[0].generation_units[0] if plant.units[0].generation_units else None
        own = reg.ticker_exposures(plant, tau, gu)
        assert {t: h.share for t, h in victims.items()} == pytest.approx({t: own[t].share for t in victims})
        assert sum(h.share for t, h in victims.items() if set(own[t].relations) != {"parent"}) <= 1 + 1e-9
        direct_beneficiaries = [h for t, h in beneficiaries.items()
                                if any(set(reg.ticker_exposures(reg.get_plant(p), tau)[t].relations) != {"parent"}
                                       for p in h.plants)]
        assert sum(h.weight for h in direct_beneficiaries) <= 1 + 1e-9


def test_mapping_is_deterministic() -> None:
    message = shock("de_neurath", "2017-06-01")
    assert xm.map_shock(message) == xm.map_shock(dataclasses.replace(message))


# ---------------------------------------------------------------------------------------------------------------------
# End-to-end with parsed messages and the grid shock metric
# ---------------------------------------------------------------------------------------------------------------------
def _event(*, mrid: str, revision: int, mw: float, status: EventStatus = EventStatus.NEW, published: str,
           business_type: str = "A54", unit: str | None = ALMARAZ_GU, zone: str | None = "ES",
           fetched: str | None = None, nominal: float = 1049.0) -> UmmEvent:
    start = ts(published)
    end = start + pd.Timedelta(hours=72)
    availability = (AvailabilityInterval(start, end, nominal - mw),)
    doc_status = {EventStatus.CANCELLED: "A09", EventStatus.WITHDRAWN: "A13"}.get(status, "A05")
    return UmmEvent(
        document_mrid=mrid, revision_number=revision, series_mrid="1", document_type="A80",
        timestamp_published=start, fetched_at_utc=None if fetched is None else ts(fetched), doc_status=doc_status,
        event_status=status, business_type=business_type, bidding_zone=zone, bidding_zone_eic=None, psr_type="B14",
        plant_type="nuclear", unit_eic=unit, unit_name="ALMARAZ", production_unit_eic=None,
        production_unit_name=None, location=None, nominal_mw=nominal, outage_start_utc=start, outage_end_utc=end,
        availability=availability, capacity_unavailable_mw=mw)


def test_map_grid_shocks_uses_the_news_content_of_each_revision() -> None:
    events = [
        _event(mrid="OUT-A", revision=1, mw=1000.0, published="2024-06-01 06:00"),
        _event(mrid="OUT-A", revision=2, mw=1044.0, status=EventStatus.UPDATE, published="2024-06-01 09:00"),
        _event(mrid="OUT-A", revision=3, mw=500.0, status=EventStatus.UPDATE, published="2024-06-02 09:00"),
        _event(mrid="OUT-A", revision=4, mw=500.0, status=EventStatus.CANCELLED, published="2024-06-03 09:00"),
        _event(mrid="OUT-B", revision=1, mw=1000.0, published="2024-06-04 06:00", business_type="A53"),
        _event(mrid="OUT-C", revision=1, mw=700.0, published="2024-06-05 06:00", unit="10X-UNKNOWN-UNIT"),
    ]
    shocks = em.grid_shock_frame(events, em.default_load_reference())
    frame = xm.map_grid_shocks(events, shocks)
    assert tuple(frame.columns) == xm.HYPOTHESIS_COLUMNS
    status = frame.groupby("event_id")["status"].first().to_dict()
    assert status == {"OUT-A/1@1": xm.STATUS_MAPPED, "OUT-A/1@2": xm.STATUS_MAPPED,
                      "OUT-A/1@3": xm.STATUS_SHOCK_NOT_POSITIVE, "OUT-A/1@4": xm.STATUS_NOT_ELIGIBLE_STATUS,
                      "OUT-B/1@1": xm.STATUS_NOT_UNPLANNED, "OUT-C/1@1": xm.STATUS_UNIT_NOT_REGISTERED}
    iberdrola = frame[(frame["ticker"] == "IBE.MC") & (frame["role"] == xm.ROLE_VICTIM)].set_index("event_id")
    assert iberdrola.loc["OUT-A/1@1", "attributable_mw"] == pytest.approx(0.52687 * 1000.0)
    assert iberdrola.loc["OUT-A/1@2", "attributable_mw"] == pytest.approx(0.52687 * 44.0)  # only the increment
    assert (iberdrola["direction"] == -1).all()
    unmapped = frame[frame["status"] != xm.STATUS_MAPPED]
    assert unmapped["role"].isna().all() and (unmapped["direction"] == 0).all()
    assert len(unmapped) == 4                                                    # one row per unmapped message


def test_map_grid_shocks_fetched_basis_and_input_errors() -> None:
    events = [_event(mrid="OUT-F", revision=1, mw=800.0, published="2024-06-01 06:00",
                     fetched="2024-06-01 06:07")]
    shocks = em.grid_shock_frame(events, em.default_load_reference(), basis="fetched")
    frame = xm.map_grid_shocks(events, shocks, basis="fetched")
    assert (frame["as_of_utc"] == ts("2024-06-01 06:07")).all()
    offline = [_event(mrid="OUT-G", revision=1, mw=800.0, published="2024-06-01 06:00")]
    with pytest.raises(ValueError):
        xm.map_grid_shocks(offline, em.grid_shock_frame(offline, em.default_load_reference()), basis="fetched")
    with pytest.raises(xm.ExposureMapperError, match="doppelte"):
        xm.map_grid_shocks(events + events, shocks)
    with pytest.raises(xm.ExposureMapperError, match="ohne Meldung"):
        xm.map_grid_shocks([], shocks)


def test_results_frame_keeps_messages_without_hypotheses() -> None:
    results = [xm.map_shock(shock("es_almaraz", "2024-06-01")),
               xm.map_shock(shock("es_almaraz", "2024-06-01", business_type="A53"))]
    frame = xm.results_frame(results)
    assert len(frame) == len(results[0].hypotheses) + 1
    assert set(frame["role"].dropna()) == {xm.ROLE_VICTIM, xm.ROLE_BENEFICIARY}
    assert xm.results_frame([]).empty and tuple(xm.results_frame([]).columns) == xm.HYPOTHESIS_COLUMNS
