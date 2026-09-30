"""Plant-ownership registry (src/data/plant_ownership_registry.py): real EICs, 25-name coverage, point-in-time owners,
frozen content. Offline - checked against the versioned ENTSO-E extract (data/reference/entsoe_unit_master)."""

from __future__ import annotations

import ast
import dataclasses
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

from src.data import plant_ownership_registry as reg
from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.plant_unit_master import (
    load_generation_units,
    load_production_units,
    verify_extract,
)

# Frozen 2026-09-30, before any contact of the registry with an equity series. A change is a new registry version.
FROZEN_REGISTRY_SHA256 = "b2098a2a193ee5a61385fd56748251e31203894dc9944f6091ac461e93719c59"

UNIVERSE = [m.ticker for m in EU_UTILITY_UNIVERSE]
PU = load_production_units().set_index("pu_eic")
GU = load_generation_units().set_index("gu_eic")
IN_SCOPE_ZONES = reg.REGISTRY_ZONES | {"DE_AT_LU"}


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz="UTC")


def exposure(plant_id: str, at: str, gu: str | None = None) -> dict[str, float]:
    return {t: round(e.share, 6) for t, e in reg.ticker_exposures(reg.get_plant(plant_id), ts(at), gu).items()}


# ---------------------------------------------------------------------------------------------------------------------
# Freeze
# ---------------------------------------------------------------------------------------------------------------------
def test_registry_is_frozen() -> None:
    assert reg.registry_sha256() == FROZEN_REGISTRY_SHA256, "Register geändert: neue Registrierung nötig"
    assert reg.REGISTRY_VERSION == "plants-v1-2026-09-30"
    assert reg.CAPACITY_THRESHOLD_MW == 500.0 and reg.LOOK_THROUGH_MIN_SHARE == 0.25
    assert reg.FLEXIBLE_TECHNOLOGIES == {reg.GAS, reg.HYDRO_PUMPED, reg.HYDRO_RESERVOIR}


@pytest.mark.parametrize("mutate", [
    lambda p: dataclasses.replace(p, stakes=(dataclasses.replace(p.stakes[0], share=p.stakes[0].share - 0.01),)
                                  + p.stakes[1:]),
    lambda p: dataclasses.replace(p, zones=(dataclasses.replace(p.zones[0], zone="FR"),)),
    lambda p: dataclasses.replace(p, units=p.units[:-1]) if len(p.units) > 1 else dataclasses.replace(p, name="x"),
    lambda p: dataclasses.replace(p, technology=reg.OIL),
])
def test_any_content_change_changes_the_hash(monkeypatch: pytest.MonkeyPatch, mutate) -> None:
    plants = list(reg.PLANTS)
    index = [p.plant_id for p in plants].index("es_almaraz")
    plants[index] = mutate(plants[index])
    monkeypatch.setattr(reg, "PLANTS", tuple(plants))
    assert reg.registry_sha256() != FROZEN_REGISTRY_SHA256


def test_registry_contains_no_knowledge_after_its_registration_date() -> None:
    limit = ts(reg.REGISTRY_DATE)
    dates = []
    for plant in reg.PLANTS:
        for stake in (*plant.stakes, *(s for _, g in plant.unit_stakes for s in g)):
            dates += [stake.valid_from, stake.valid_to]
        dates += [plant.closed_on, *(u.closed_on for u in plant.units), *(z.valid_from for z in plant.zones)]
    for entity in reg.ENTITIES.values():
        for link in entity.links:
            dates += [link.valid_from, link.valid_to]
    assert all(ts(d) <= limit for d in dates if d is not None)


def test_registry_and_mapper_never_touch_prices_or_returns() -> None:
    forbidden = {"yfinance", "src.data.daily_fetcher", "src.data.intraday_fetcher", "src.data.benchmark_fetcher",
                 "src.signals", "src.backtest", "src.research", "src.portfolio"}
    root = Path(reg.__file__).resolve().parents[2]
    for rel in ("src/data/plant_ownership_registry.py", "src/features/exposure_mapper.py", "src/data/plant_unit_master.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert not {m for m in imported if any(m == f or m.startswith(f + ".") for f in forbidden)}, rel


# ---------------------------------------------------------------------------------------------------------------------
# Real EIC codes: every registered code exists in the ENTSO-E master data with the registered attributes
# ---------------------------------------------------------------------------------------------------------------------
def test_reference_extract_checksums_hold() -> None:
    manifest = verify_extract()
    assert manifest["vintage"] == reg.UNIT_MASTER_VINTAGE
    assert manifest["counts"]["production_eic_check_failures"] == 0


def test_every_production_unit_is_an_entsoe_unit_with_the_registered_attributes() -> None:
    for plant in reg.PLANTS:
        for unit in plant.units:
            assert unit.eic in PU.index, f"{plant.plant_id}: {unit.eic} nicht in den ENTSO-E-Stammdaten"
            row = PU.loc[unit.eic]
            assert row["eic_check_ok"] and reg.is_valid_eic(unit.eic)
            assert unit.name == row["name"]
            assert set(unit.psr_types) == set(filter(None, row["psr_types"].split("|")))
            assert set(unit.generation_units) == set(filter(None, row["generation_units"].split("|")))
            positive = {int(y): v for y, v in json.loads(row["capacity_by_year_mw"]).items() if v > 0}
            if positive:
                assert unit.capacity_mw == pytest.approx(max(positive.values()))
                assert (unit.first_year, unit.last_year) == (min(positive), max(positive))
            else:
                assert unit.capacity_mw == pytest.approx(row["nominal_mw"]) and unit.first_year is None


def test_every_generation_unit_is_an_entsoe_unit_of_its_production_unit() -> None:
    for plant in reg.PLANTS:
        for unit in plant.units:
            for gu in unit.generation_units:
                assert gu in GU.index and unit.eic in GU.loc[gu, "pu_eics"].split("|")
                assert reg.is_valid_eic(gu), f"{plant.plant_id}: {gu} verletzt die EIC-Prüfziffer"


def test_every_code_maps_to_exactly_one_plant() -> None:
    seen: dict[str, str] = {}
    for plant in reg.PLANTS:
        for eic in plant.eics:
            assert seen.setdefault(eic, plant.plant_id) == plant.plant_id
            assert reg.plant_for_eic(eic).plant_id == plant.plant_id
    assert len(seen) == len(reg.EIC_INDEX)


def test_unit_technology_follows_the_entsoe_psr_type() -> None:
    """Unit technology = ENTSO-E psrType, except the documented overrides (noise-only codes B09/B20)."""
    for plant in reg.PLANTS:
        for unit in plant.units:
            assert unit.psr_types == tuple(sorted(filter(None, PU.loc[unit.eic, "psr_types"].split("|"))))
            if unit.eic in reg.UNIT_TECHNOLOGY_OVERRIDES:
                assert unit.technology == reg.UNIT_TECHNOLOGY_OVERRIDES[unit.eic][0]
                continue
            core = set(unit.psr_types) - {"B09", "B20"} or set(unit.psr_types) - {"B09"}
            assert core, f"{unit.eic}: only noise psrTypes {unit.psr_types} and no documented override"
            expected = {reg.PSR_TECHNOLOGY[p] for p in core if p in reg.PSR_TECHNOLOGY}
            if core <= {"B10", "B11", "B12"}:
                expected = {reg.HYDRO_PUMPED if "B10" in core else reg.HYDRO_RESERVOIR if "B12" in core
                            else reg.HYDRO_ROR}
            assert unit.technology in expected | ({reg.MIXED_THERMAL} if len(expected) > 1 else set()), unit


def test_technology_overrides_are_few_documented_and_used() -> None:
    assert 0 < len(reg.UNIT_TECHNOLOGY_OVERRIDES) <= 10
    for eic, (technology, reason) in reg.UNIT_TECHNOLOGY_OVERRIDES.items():
        assert eic in reg.EIC_INDEX and technology in reg.TECHNOLOGIES and len(reason) > 20
        psr = set(PU.loc[eic, "psr_types"].split("|"))
        assert psr & {"B09", "B20"}, f"{eic}: override without a noise code"


def test_zone_history_matches_the_a71_zone_of_every_year() -> None:
    for plant in reg.PLANTS:
        years: dict[int, set[str]] = defaultdict(set)
        for unit in plant.units:
            for zone, ys in json.loads(PU.loc[unit.eic, "zone_years"]).items():
                for y in ys:
                    years[y].add("DE_LU" if zone == "DE_AT_LU" and plant.zone == "DE_LU" else
                                 "AT" if zone == "DE_AT_LU" else zone)
        for year, zones in years.items():
            at = ts(f"{year}-07-01")
            zone = reg.zone_at(plant, at)
            zone = plant.zone if zone == reg.DE_AT_LU else zone
            assert zone in zones, (plant.plant_id, year, zones, zone)


# ---------------------------------------------------------------------------------------------------------------------
# Scope: threshold and completeness
# ---------------------------------------------------------------------------------------------------------------------
def _site_capacity(units: list[reg.ProductionUnit]) -> float:
    """Independent re-computation: max over years of the concurrently registered A71 capacity, re-registrations once."""
    by_year: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for unit in units:
        for year, value in json.loads(PU.loc[unit.eic, "capacity_by_year_mw"]).items():
            if value > 0:
                by_year[int(year)][unit.registration] += value
    best = 0.0
    for groups in by_year.values():
        plain = groups.pop("", 0.0)
        best = max(best, plain + max(groups.values(), default=0.0))
    return best


def test_every_site_exceeds_500_mw() -> None:
    sites: dict[str, list[reg.ProductionUnit]] = defaultdict(list)
    for plant in reg.PLANTS:
        sites[plant.site].extend(u for u in plant.units if u.counted)
    assert set(sites) == set(reg.SITE_CAPACITY_MW)
    for site, units in sites.items():
        capacity = _site_capacity(units)
        assert capacity == pytest.approx(reg.SITE_CAPACITY_MW[site]), site
        assert capacity > reg.CAPACITY_THRESHOLD_MW, site


def test_every_dispatchable_unit_above_500_mw_is_registered_or_excluded_with_a_reason() -> None:
    registered = set(reg.EIC_INDEX)
    for eic, row in PU.iterrows():
        psr = set(filter(None, row["psr_types"].split("|")))
        dispatchable = psr - reg.EXCLUDED_PSR_TYPES - {"B20"}
        zones = set(filter(None, row["zones"].split("|")))
        if dispatchable and zones & IN_SCOPE_ZONES and row["capacity_max_mw"] > reg.CAPACITY_THRESHOLD_MW:
            assert eic in registered or eic in reg.EXCLUDED_UNITS, f"{eic} {row['name']} fehlt"
    for eic, reason in reg.EXCLUDED_UNITS.items():
        assert eic in PU.index and eic not in registered and reason


def test_scope_covers_the_requested_zones_and_technologies() -> None:
    zones = {z.zone for p in reg.PLANTS for z in p.zones}
    assert {"DE_LU", "AT", "FR", "BE", "ES", "PT", "FI", "IT_NORD", "IT_CSUD", "IT_SUD", "IT_CALA", "IT_SICI",
            "IT_SARD"} <= zones
    technologies = {p.technology for p in reg.PLANTS}
    assert {reg.NUCLEAR, reg.LIGNITE, reg.HARD_COAL, reg.GAS, reg.HYDRO_PUMPED, reg.HYDRO_RESERVOIR} <= technologies
    assert not any(set(u.psr_types) & {"B16", "B18", "B19", "B25"} for p in reg.PLANTS for u in p.units)


# ---------------------------------------------------------------------------------------------------------------------
# The 25 core names: every ticker is mapped to real EIC codes or carries a documented reason
# ---------------------------------------------------------------------------------------------------------------------
def _plants_of(ticker: str) -> list[reg.Plant]:
    out = []
    for plant in reg.PLANTS:
        stakes = (*plant.stakes, *(s for _, g in plant.unit_stakes for s in g))
        if any(link.ticker == ticker for s in stakes for link in reg.ENTITIES[s.owner].links):
            out.append(plant)
    return out


def test_universe_is_the_25_name_eur_sleeve() -> None:
    assert len(UNIVERSE) == 25 and list(reg.UNIVERSE_TICKERS) == UNIVERSE


@pytest.mark.parametrize("ticker", UNIVERSE)
def test_core_ticker_is_mapped_against_real_eic_codes(ticker: str) -> None:
    plants = _plants_of(ticker)
    if ticker in reg.NO_PLANT_TICKERS:
        assert not plants and reg.NO_PLANT_TICKERS[ticker]
        return
    assert plants, f"{ticker}: weder Kraftwerk noch Begründung"
    dates = pd.date_range("2015-01-15", "2026-09-15", freq="MS", tz="UTC")
    exposed = False
    for plant in plants:
        for unit in plant.units:
            assert unit.eic in PU.index and PU.loc[unit.eic, "eic_check_ok"], (ticker, unit.eic)
            assert set(filter(None, PU.loc[unit.eic, "zones"].split("|"))) & IN_SCOPE_ZONES
        exposed |= any(ticker in reg.ticker_exposures(plant, d) for d in dates[::3])
    assert exposed, f"{ticker}: registrierte Anteile nie wirksam"


EXPECTED_PLANT_COUNTS = {
    "RWE.DE": 16, "EOAN.DE": 26, "ENGI.PA": 17, "IBE.MC": 16, "ENEL.MI": 33, "EDP.LS": 12, "VER.VI": 4,
    "FORTUM.HE": 17, "ELE.MC": 17, "NTGY.MC": 16, "A2A.MI": 9, "IRE.MI": 2, "HER.MI": 1, "EVN.VI": 3,
}


def test_plant_counts_per_ticker_are_the_registered_ones() -> None:
    coverage = reg.ticker_coverage().set_index("ticker")
    assert {t: n for t, n in coverage["n_plants"].items() if n} == EXPECTED_PLANT_COUNTS
    assert set(coverage.index[coverage["n_plants"] == 0]) == set(reg.NO_PLANT_TICKERS)


# ---------------------------------------------------------------------------------------------------------------------
# Controlling ticker and point-in-time ownership (anchors from the research sources)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("eic, at, ticker, share, majority", [
    ("11WD7NEUR-B-KW-B", "2020-01-01", "RWE.DE", 1.0, True),          # Neurath
    ("18WALZ1-12345-0E", "2020-01-01", "IBE.MC", 0.52687, True),      # Almaraz I
    ("18WTRL1-12345-0Y", "2021-01-01", "IBE.MC", 0.49, False),        # Trillo
    ("18WASC1-12345-0Z", "2020-01-01", "ELE.MC", 1.0, True),          # Ascó I (Endesa, not its parent Enel)
    ("44W-T-YV-000000A", "2020-01-01", "FORTUM.HE", 1.0, True),       # Loviisa 1
    ("44W-T-YV-0000042", "2024-01-01", "FORTUM.HE", 0.25, False),     # Olkiluoto 3 via TVO B series
    ("22WDOELX40000793", "2024-01-01", "ENGI.PA", 0.89807, True),     # Doel 4 before BE-NUC
    ("22WDOELX40000793", "2025-06-01", "ENGI.PA", 0.449035, False),   # Doel 4 via BE-NUC
    ("17W100P100P0231Q", "2020-01-01", "ENGI.PA", 0.125, False),      # Tricastin 1 drawing right
    ("26WIMPI-S16BSCRY", "2018-01-01", "ENEL.MI", 1.0, True),         # Brindisi Sud
    ("26WIMPI-S01CHVSE", "2015-06-01", "A2A.MI", 0.795, True),        # Chivasso via Edipower 79.5 %
    ("26WIMPI-S01CHVSE", "2016-06-01", "A2A.MI", 1.0, True),
    ("26WIMPI-S03TRBGZ", "2019-01-01", "IRE.MI", 1.0, True),          # Turbigo
    ("14W-WGM-KW-----J", "2020-01-01", "VER.VI", 1.0, True),          # GDK Mellach
    ("14W-KW-THE-EVN-7", "2020-01-01", "EVN.VI", 1.0, True),          # Theiß
    ("26WIMPI-S15SCPRH", "2020-01-01", "HER.MI", 0.15, False),        # Sparanise (Calenia)
    ("16WSINES-------W", "2019-01-01", "EDP.LS", 1.0, True),          # Sines
    ("16WGVAES-------R", "2023-01-01", "IBE.MC", 1.0, True),          # Gouvães
    ("11WD72VIA2H-KW-0", "2020-01-01", "RWE.DE", 1.0, True),          # Vianden usage right
    ("11WD4GKM-2CD7--7", "2020-01-01", "RWE.DE", 1.0, True),          # GKM, RWE's entry
    ("11WD4SWSW5HD7--F", "2020-01-01", "RWE.DE", 1.0, True),          # Schluchseewerk, RWE's half
    ("16WRTG---------V", "2020-01-01", "ENGI.PA", 0.5, True),         # Tapada do Outeiro via Trustenergy
])
def test_controlling_ticker(eic: str, at: str, ticker: str, share: float, majority: bool) -> None:
    result = reg.controlling_ticker(reg.plant_for_eic(eic), ts(at))
    assert result is not None and result.ticker == ticker
    assert result.share == pytest.approx(share) and result.majority is majority


@pytest.mark.parametrize("eic, at", [
    ("11WD4GKM-2CD4--J", "2020-01-01"), ("11WD4WEHR1HS---G", "2020-01-01"), ("17W100P100P01857", "2020-01-01"),
    ("26WIMPI-S03TVZZK", "2016-01-01"), ("16WRTG---------V", "2025-01-01"), ("11WD8JAEN1L----Z", "2020-01-01"),
])
def test_plants_without_a_universe_owner(eic: str, at: str) -> None:
    assert reg.controlling_ticker(reg.plant_for_eic(eic), ts(at)) is None


def test_almaraz_splits_between_iberdrola_endesa_naturgy_and_enel_by_look_through() -> None:
    assert exposure("es_almaraz", "2020-01-01") == {"IBE.MC": 0.52687, "ELE.MC": 0.36021, "NTGY.MC": 0.11292,
                                                     "ENEL.MI": round(0.36021 * 0.70101, 6)}


def test_uniper_chain_moves_datteln_from_eon_to_fortum_and_out() -> None:
    assert exposure("de_datteln_4", "2016-03-01") == {"EOAN.DE": 1.0}
    assert exposure("de_datteln_4", "2016-09-11") == {"EOAN.DE": 1.0}
    assert exposure("de_datteln_4", "2016-09-12") == {"EOAN.DE": 0.4665}
    assert exposure("de_datteln_4", "2018-06-25") == {"EOAN.DE": 0.4665}
    assert exposure("de_datteln_4", "2018-06-26") == {"FORTUM.HE": 0.4712}
    assert exposure("de_datteln_4", "2020-03-26") == {"FORTUM.HE": 0.696}
    assert exposure("de_datteln_4", "2021-06-01") == {"FORTUM.HE": 0.7501}
    assert exposure("de_datteln_4", "2022-12-21") == {}


def test_eon_rwe_asset_swap_moves_the_nuclear_minorities_on_2019_09_30() -> None:
    assert exposure("de_gundremmingen", "2019-09-29") == {"RWE.DE": 0.75, "EOAN.DE": 0.25}
    assert exposure("de_gundremmingen", "2019-09-30") == {"RWE.DE": 1.0}
    assert exposure("de_emsland_kke", "2019-09-29") == {"RWE.DE": 0.875, "EOAN.DE": 0.125}
    assert exposure("de_emsland_kke", "2019-09-30") == {"RWE.DE": 1.0}


def test_generation_unit_overrides_beat_the_production_unit_share() -> None:
    assert exposure("de_walsum", "2020-01-01") == {"EVN.VI": 0.3244}
    assert exposure("de_walsum", "2020-01-01", "11WD7WALS1S--10A") == {"EVN.VI": 0.49}
    assert exposure("de_walsum", "2021-09-30", "11WD7WALS1S--10A") == {}
    assert exposure("de_irsching", "2021-01-01", "11WD2IRG5000062N") == {"FORTUM.HE": round(0.502 * 0.7501, 6)}
    assert exposure("de_irsching", "2021-01-01", "11WD2IRG4000061X") == {"FORTUM.HE": 0.7501}


def test_drawing_rights_take_precedence_over_equity() -> None:
    tricastin = reg.ticker_exposures(reg.get_plant("fr_tricastin"), ts("2020-01-01"))
    assert tricastin["ENGI.PA"].kind == reg.DRAWING_RIGHT and tricastin["ENGI.PA"].share == pytest.approx(0.125)
    assert exposure("fr_chooz", "2020-01-01") == {"ENGI.PA": 0.217}


def test_disposals_end_exposure_on_the_closing_day() -> None:
    assert exposure("de_wilhelmshaven_engie", "2019-11-29") == {"ENGI.PA": 0.52}
    assert exposure("de_wilhelmshaven_engie", "2019-11-30") == {}
    assert exposure("fr_emile_huchet", "2019-07-08") == {"FORTUM.HE": 0.4999}
    assert exposure("fr_emile_huchet", "2019-07-09") == {}
    assert exposure("it_ostiglia", "2015-06-30") == {"EOAN.DE": 1.0}
    assert exposure("it_ostiglia", "2015-07-01") == {}
    assert exposure("es_castejon_edp", "2020-11-30") == {"EDP.LS": 1.0}
    assert exposure("es_castejon_edp", "2020-12-01") == {}
    assert exposure("pt_tapada_outeiro", "2024-11-17") == {"ENGI.PA": 0.5}
    assert exposure("pt_tapada_outeiro", "2024-11-18") == {}
    assert exposure("pt_pego_ccgt", "2024-11-18") == {"ENGI.PA": 0.5, "ELE.MC": 0.5, "ENEL.MI": round(0.5 * 0.70101, 6)}
    assert exposure("es_los_barrios", "2020-12-16") == {"EDP.LS": 1.0}


def test_uncertain_boundaries_are_flagged_not_guessed() -> None:
    barrios = reg.get_plant("es_los_barrios")
    assert reg.ambiguous_tickers(barrios, ts("2015-03-15")) == ("EOAN.DE",)       # E.ON exit "March 2015"
    assert reg.ambiguous_tickers(barrios, ts("2015-05-15")) == ()
    datteln = reg.get_plant("de_datteln_4")
    assert reg.ambiguous_tickers(datteln, ts("2019-01-10")) == ("FORTUM.HE",)     # H2-2018 purchases undated
    assert reg.ambiguous_tickers(datteln, ts("2020-06-01")) == ()                 # the 2020 steps are exact
    assert reg.ambiguous_tickers(reg.get_plant("de_neurath"), ts("2019-01-10")) == ()


def test_zone_at_handles_the_de_at_lu_split_and_the_italian_poles() -> None:
    neurath, theiss = reg.get_plant("de_neurath"), reg.get_plant("at_theiss")
    assert reg.zone_at(neurath, ts("2018-09-30 21:59")) == reg.zone_at(theiss, ts("2018-09-30 21:59")) == "DE_AT_LU"
    assert reg.zone_at(neurath, ts("2018-09-30 22:00")) == "DE_LU" and reg.zone_at(theiss, ts("2018-09-30 22:00")) == "AT"
    assert reg.zone_at(reg.get_plant("lu_vianden"), ts("2020-01-01")) == "DE_LU"
    brindisi = reg.get_plant("it_brindisi_sud")
    assert reg.zone_at(brindisi, ts("2018-06-01")) == "IT_BRNN" and reg.zone_at(brindisi, ts("2019-06-01")) == "IT_SUD"
    rossano = reg.get_plant("it_rossano")
    assert reg.zone_at(rossano, ts("2020-06-01")) == "IT_ROSN"


def test_producing_capacity_respects_closures_reserve_and_re_registrations() -> None:
    doel = reg.get_plant("be_doel_3_4")
    assert reg.producing_capacity_mw(doel, ts("2022-01-01")) == pytest.approx(1006.0 + 1039.0)
    assert reg.producing_capacity_mw(doel, ts("2023-01-01")) == pytest.approx(1039.0)
    irsching = reg.get_plant("de_irsching")
    assert reg.producing_capacity_mw(irsching, ts("2019-06-01")) == 0.0          # grid reserve until 2020-09-30
    assert reg.producing_capacity_mw(irsching, ts("2021-06-01")) == pytest.approx(1822.0)
    casella = reg.get_plant("it_la_casella")                                     # 2022: legacy and new codes
    legacy = sum(u.capacity_mw for u in casella.units if u.registration == "IT-legacy")
    new = sum(u.capacity_mw for u in casella.units if u.registration == "IT-2022")
    assert reg.producing_capacity_mw(casella, ts("2022-06-01")) == pytest.approx(max(legacy, new))
    duero = reg.get_plant("es_duero")                                            # pumping side never counted
    generating = [u for u in duero.units if u.counted]
    assert [u.psr_types for u in generating] == [("B12",)] and any(not u.counted for u in duero.units)
    assert duero.capacity_mw == pytest.approx(3543.3)                            # generation side only (no +1308)


def test_resolve_unit_prefers_the_generation_unit() -> None:
    match = reg.resolve_unit("11WD7WALS1S--10A", "11WD7WALS1S--KW0")
    assert match is not None and match.matched_by == "generation_unit" and match.generation_unit == "11WD7WALS1S--10A"
    match = reg.resolve_unit("UNKNOWN-EIC-0000", "11WD7WALS1S--KW0")
    assert match is not None and match.matched_by == "production_unit" and match.generation_unit is None
    match = reg.resolve_unit("11WD7WALS1S--KW0", None)                           # a PU code in the unit field
    assert match is not None and match.matched_by == "production_unit"
    assert reg.resolve_unit("11WD2SILT000157E", None) is None                     # excluded (exactly 500 MW)
    with pytest.raises(reg.RegistryError):
        reg.plant_for_eic("10YDE-VE-------2")


# ---------------------------------------------------------------------------------------------------------------------
# Validation guards
# ---------------------------------------------------------------------------------------------------------------------
def test_share_sums_above_one_are_refused() -> None:
    with pytest.raises(reg.RegistryError, match="Anteile"):
        reg._check_stakes("x", (reg._s("RWE", 0.6), reg._s("STEAG", 0.5)))


def test_a_period_without_owner_is_refused() -> None:
    with pytest.raises(reg.RegistryError, match="kein Eigentümer"):
        reg._check_stakes("x", (reg._s("RWE", 1.0, None, "2018-01-01"), reg._s("STEAG", 1.0, "2019-01-01")))


def test_unknown_owner_and_bad_precision_are_refused() -> None:
    with pytest.raises(reg.RegistryError, match="unbekannter Eigentümer"):
        reg._check_stakes("x", (reg._s("NOBODY", 1.0),))
    with pytest.raises(reg.RegistryError, match="Präzision"):
        reg._check_stakes("x", (reg._s("RWE", 1.0, precision_from="week"),))


def test_a_wrong_check_character_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    plant = reg.get_plant("de_neurath")
    unit = dataclasses.replace(plant.units[0], eic="11WD7NEUR-B-KW-C")
    plants = tuple(dataclasses.replace(p, units=(unit,)) if p is plant else p for p in reg.PLANTS)
    monkeypatch.setattr(reg, "PLANTS", plants)
    with pytest.raises(reg.RegistryError, match="Prüfziffer"):
        reg._validate_registry()


def test_a_ticker_outside_the_universe_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    entities = dict(reg.ENTITIES)
    entities["STEAG"] = reg.OwnerEntity("STEAG", "STEAG", (reg._link("EBK.DE", 1.0),))
    monkeypatch.setattr(reg, "ENTITIES", entities)
    with pytest.raises(reg.RegistryError, match="nicht im EUR-Universum"):
        reg._validate_registry()


def test_a_small_look_through_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    entities = dict(reg.ENTITIES)
    entities["RHEINENERGIE"] = reg.OwnerEntity("RHEINENERGIE", "RheinEnergie",
                                               (reg._link("RWE.DE", 0.2, relation="associate"),))
    monkeypatch.setattr(reg, "ENTITIES", entities)
    with pytest.raises(reg.RegistryError, match="Durchsicht"):
        reg._validate_registry()


def test_an_uncovered_universe_ticker_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reg, "NO_PLANT_TICKERS", {k: v for k, v in reg.NO_PLANT_TICKERS.items() if k != "TRN.MI"})
    with pytest.raises(reg.RegistryError, match="nicht vollständig"):
        reg._validate_registry()


def test_mapping_table_has_one_row_per_production_unit() -> None:
    table = reg.mapping_table()
    assert len(table) == sum(len(p.units) for p in reg.PLANTS) and table["eic"].is_unique
    rwe = table[table["plant_id"] == "de_neurath"].iloc[0]
    assert rwe["universe_tickers"] == "RWE.DE" and rwe["zone"] == "DE_LU" and rwe["technology"] == reg.LIGNITE
