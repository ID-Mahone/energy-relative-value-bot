"""ENTSO-E unit master data (src/data/plant_unit_master.py): EIC check character, A95/A71 parsing, kW quirk, cache,
build/verify round trip and tamper detection. Offline - synthetic documents and a fake HTTP session."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import pytest
import requests

from src.data import plant_unit_master as um
from src.data.entsoe_fetcher import EntsoeAuthError, EntsoeFetchError, EntsoeRequestError, RetryPolicy

A95_NS = "urn:iec62325.351:tc57wg16:451-6:configurationdocument:3:0"
A71_NS = "urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0"
DATTELN_PU, DATTELN_GU = "11W0-0000-0043-Z", "11W0-0000-0044-W"
TOKEN = "secret-token-123"


def a95(*series: str) -> bytes:
    body = "".join(series)
    return (f'<Configuration_MarketDocument xmlns="{A95_NS}"><mRID>x</mRID><type>A95</type>{body}'
            f"</Configuration_MarketDocument>").encode()


def a95_series(pu: str = DATTELN_PU, name: str = "Datteln", psr: str = "B05", nominal: str = "1052",
               zone: str = "10Y1001A1001A82H", gus: tuple[tuple[str, str, str], ...] = ((DATTELN_GU, "Datteln 4", "1052"),)
               ) -> str:
    units = "".join(f"<GeneratingUnit_PowerSystemResources><mRID codingScheme=\"A01\">{g}</mRID><name>{n}</name>"
                    f"<nominalP unit=\"MAW\">{p}</nominalP><generatingUnit_PSRType.psrType>{psr}"
                    f"</generatingUnit_PSRType.psrType></GeneratingUnit_PowerSystemResources>" for g, n, p in gus)
    return (f"<TimeSeries><mRID>1</mRID><businessType>B11</businessType>"
            f"<biddingZone_Domain.mRID codingScheme=\"A01\">{zone}</biddingZone_Domain.mRID>"
            f"<registeredResource.mRID codingScheme=\"A01\">{pu}</registeredResource.mRID>"
            f"<registeredResource.name>{name}</registeredResource.name>"
            f"<registeredResource.location.name>intra_zonal</registeredResource.location.name>"
            f"<ControlArea_Domain><mRID codingScheme=\"A01\">10YDE-RWENET---I</mRID></ControlArea_Domain>"
            f"<Provider_MarketParticipant><mRID codingScheme=\"A01\">11XEEX--MIA----J</mRID></Provider_MarketParticipant>"
            f"<MktPSRType><psrType>{psr}</psrType><nominalIP_PowerSystemResources.nominalP unit=\"MAW\">{nominal}"
            f"</nominalIP_PowerSystemResources.nominalP>{units}</MktPSRType></TimeSeries>")


def a71(*series: str) -> bytes:
    return (f'<GL_MarketDocument xmlns="{A71_NS}"><mRID>y</mRID><type>A71</type>{"".join(series)}'
            f"</GL_MarketDocument>").encode()


def a71_series(pu: str = DATTELN_PU, quantity: str = "1052", zone: str = "10Y1001A1001A82H", psr: str = "B05") -> str:
    return (f"<TimeSeries><mRID>2</mRID><businessType>B11</businessType>"
            f"<inBiddingZone_Domain.mRID codingScheme=\"A01\">{zone}</inBiddingZone_Domain.mRID>"
            f"<registeredResource.mRID codingScheme=\"A01\">{pu}</registeredResource.mRID>"
            f"<registeredResource.name>Datteln</registeredResource.name>"
            f"<MktPSRType><psrType>{psr}</psrType></MktPSRType>"
            f"<Period><resolution>P1Y</resolution><Point><position>1</position><quantity>{quantity}</quantity></Point>"
            f"</Period></TimeSeries>")


# ---------------------------------------------------------------------------------------------------------------------
# EIC check character
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("code", [
    "10YDE-RWENET---I", "10Y1001A1001A82H", "10YAT-APG------L", "10YFR-RTE------C", "10YES-REE------0",
    "10Y1001C--00096J", DATTELN_PU, DATTELN_GU, "11WD7WALS1S--10A", *um.UNIT_MASTER_ZONES.values(),
])
def test_real_eic_codes_pass_the_check_character(code: str) -> None:
    assert um.is_valid_eic(code) and um.eic_check_character(code) == code[15]


@pytest.mark.parametrize("code", ["10YDE-RWENET---J", "11W0-0000-0043-A", "10Y1001A1001A82", "10y1001a1001a82h",
                                  "10Y1001A1001A82H0", "", None])
def test_wrong_or_malformed_codes_fail(code: str | None) -> None:
    assert not um.is_valid_eic(code)


def test_check_character_rejects_non_eic_input() -> None:
    with pytest.raises(um.UnitMasterError):
        um.eic_check_character("SHORT")


# ---------------------------------------------------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------------------------------------------------
def test_query_parameters_follow_the_api_guide_and_carry_no_token() -> None:
    q95 = um.MasterQuery("A95", "DE_LU", "2024-01-01")
    assert q95.params() == {"documentType": "A95", "businessType": "B11", "BiddingZone_Domain": "10Y1001A1001A82H",
                            "Implementation_DateAndOrTime": "2024-01-01"}
    q71 = um.MasterQuery("A71", "IT_BRNN", "2017")
    assert q71.params() == {"documentType": "A71", "processType": "A33", "in_Domain": "10Y1001A1001A699",
                            "periodStart": "201701010000", "periodEnd": "201801010000"}
    assert um.MasterQuery("A71", "FR", "2026").params()["periodEnd"] == um.A71_LAST_PERIOD_END
    assert len(um.planned_queries()) == len(um.UNIT_MASTER_ZONES) * (len(um.A95_DATES) + len(um.A71_YEARS))
    assert all("securityToken" not in q.params() for q in um.planned_queries(["AT"]))


@pytest.mark.parametrize(("kind", "zone", "period"), [
    ("A44", "DE_LU", "2024"), ("A71", "SE_3", "2024"), ("A95", "DE_LU", "2024"), ("A71", "DE_LU", "2024-01-01"),
])
def test_invalid_queries_are_rejected(kind: str, zone: str, period: str) -> None:
    with pytest.raises(ValueError):
        um.MasterQuery(kind, zone, period)


# ---------------------------------------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------------------------------------
def test_a95_and_a71_build_one_production_row_with_its_generation_unit() -> None:
    acc = um.parse_master_document(a95(a95_series()), um.MasterQuery("A95", "DE_LU", "2024-01-01"))
    um.parse_master_document(a71(a71_series(quantity="1052")), um.MasterQuery("A71", "DE_LU", "2021"), acc)
    um.parse_master_document(a71(a71_series(quantity="1100")), um.MasterQuery("A71", "DE_LU", "2022"), acc)
    prod, gen = um.production_table(acc), um.generation_table(acc)
    row = prod.set_index("pu_eic").loc[DATTELN_PU]
    assert row["name"] == "Datteln" and row["psr_types"] == "B05" and row["zones"] == "DE_LU"
    assert json.loads(row["zone_years"]) == {"DE_LU": [2021, 2022]}
    assert json.loads(row["capacity_by_year_mw"]) == {"2021": 1052.0, "2022": 1100.0}
    assert row["capacity_max_mw"] == 1100.0 and row["nominal_mw"] == 1052.0
    assert (row["first_year"], row["last_year"]) == (2021, 2022)
    assert row["generation_units"] == DATTELN_GU and row["eic_check_ok"] and not row["capacity_unit_suspect"]
    assert row["control_areas"] == "10YDE-RWENET---I" and row["locations"] == "intra_zonal"
    grow = gen.set_index("gu_eic").loc[DATTELN_GU]
    assert grow["pu_eics"] == DATTELN_PU and grow["names"] == "Datteln 4" and grow["nominal_mw"] == 1052.0
    assert tuple(prod.columns) == um.PRODUCTION_COLUMNS and tuple(gen.columns) == um.GENERATION_COLUMNS


def test_a71_zone_history_keeps_the_zone_of_each_year() -> None:
    brindisi = "26WIMPI-S16BNRSK"
    acc = um.parse_master_document(a71(a71_series(pu=brindisi, zone="10Y1001A1001A699")),
                                   um.MasterQuery("A71", "IT_BRNN", "2018"))
    um.parse_master_document(a71(a71_series(pu=brindisi, zone="10Y1001A1001A788")),
                             um.MasterQuery("A71", "IT_SUD", "2020"), acc)
    row = um.production_table(acc).set_index("pu_eic").loc[brindisi]
    assert json.loads(row["zone_years"]) == {"IT_BRNN": [2018], "IT_SUD": [2020]}
    assert row["zones"] == "IT_BRNN|IT_SUD"


def test_kw_reported_as_mw_is_normalised_and_flagged() -> None:
    acc = um.parse_master_document(a71(a71_series(quantity="838000")), um.MasterQuery("A71", "DE_LU", "2023"))
    row = um.production_table(acc).set_index("pu_eic").loc[DATTELN_PU]
    assert json.loads(row["capacity_by_year_mw"]) == {"2023": 838.0} and row["capacity_unit_suspect"]
    assert um._normalise_mw(um.KW_SUSPECT_THRESHOLD_MW) == (um.KW_SUSPECT_THRESHOLD_MW, False)


def test_series_without_a_unit_code_is_skipped_not_the_document() -> None:
    broken = a95_series().replace(f'<registeredResource.mRID codingScheme="A01">{DATTELN_PU}</registeredResource.mRID>',
                                  "")
    acc = um.parse_master_document(a95(broken, a95_series(pu="11WD7WALS1S--KW0", name="Walsum", gus=())),
                                   um.MasterQuery("A95", "DE_LU", "2024-01-01"))
    assert acc.rejected_series == 1 and set(acc.production) == {"11WD7WALS1S--KW0"}


@pytest.mark.parametrize("payload", [
    b"not xml at all",
    b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><GL_MarketDocument/>',
])
def test_broken_or_unsafe_xml_is_rejected(payload: bytes) -> None:
    with pytest.raises(um.UnitMasterError):
        um.parse_master_document(payload, um.MasterQuery("A71", "DE_LU", "2020"))


def test_a_document_of_the_wrong_type_is_rejected() -> None:
    with pytest.raises(um.UnitMasterError, match="unerwartetes Dokument"):
        um.parse_master_document(a95(a95_series()), um.MasterQuery("A71", "DE_LU", "2020"))


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
class FakeSession:
    """Returns the queued answers in order and records the parameters."""

    def __init__(self, answers: list[tuple[int, bytes] | Exception]) -> None:
        self.answers = list(answers)
        self.calls: list[dict[str, str]] = []

    def get(self, url: str, *, params: dict[str, str], timeout: float) -> requests.Response:
        self.calls.append(dict(params))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        response = requests.Response()
        response.status_code, response._content = answer  # type: ignore[attr-defined]
        return response


NO_DATA = (b'<Acknowledgement_MarketDocument xmlns="urn:x"><Reason><code>999</code>'
           b"<text>No matching data found for Data item ...</text></Reason></Acknowledgement_MarketDocument>")


def client(answers: list[tuple[int, bytes] | Exception], attempts: int = 3) -> tuple[um.UnitMasterClient, FakeSession]:
    session = FakeSession(answers)
    return um.UnitMasterClient(TOKEN, session=session, retry=RetryPolicy(max_attempts=attempts, base_delay_s=0,
                                                                          min_interval_s=0),
                               sleep=lambda _: None), session


def test_client_returns_documents_none_for_no_data_and_retries_transients() -> None:
    doc = a95(a95_series())
    c, session = client([(503, b""), requests.Timeout("slow"), (200, doc), (400, NO_DATA)])
    assert c.get(um.MasterQuery("A95", "DE_LU", "2024-01-01")) == doc
    assert c.get(um.MasterQuery("A71", "DE_LU", "2015")) is None
    assert c.n_requests == 4 and session.calls[0]["securityToken"] == TOKEN


def test_client_errors_never_leak_the_token() -> None:
    c, _ = client([requests.ConnectionError(f"https://x?securityToken={TOKEN}")] * 3)
    with pytest.raises(EntsoeFetchError) as excinfo:
        c.get(um.MasterQuery("A71", "AT", "2020"))
    assert TOKEN not in str(excinfo.value)
    c, _ = client([requests.RequestException(f"bad url securityToken={TOKEN}")])
    with pytest.raises(EntsoeRequestError) as excinfo2:
        c.get(um.MasterQuery("A71", "AT", "2020"))
    assert TOKEN not in str(excinfo2.value)
    c, _ = client([(401, b"")])
    with pytest.raises(EntsoeAuthError):
        c.get(um.MasterQuery("A71", "AT", "2020"))


def test_client_needs_a_token_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    with pytest.raises(EntsoeAuthError):
        um.UnitMasterClient()
    monkeypatch.setenv("ENTSOE_API_KEY", TOKEN)
    assert um.UnitMasterClient(session=FakeSession([]))._token == TOKEN


# ---------------------------------------------------------------------------------------------------------------------
# Cache, build, verify
# ---------------------------------------------------------------------------------------------------------------------
class ScriptedClient:
    """Answers every A95 with the Datteln document and every A71 with 'no data' except 2021."""

    def __init__(self) -> None:
        self.n = 0

    def get(self, query: um.MasterQuery) -> bytes | None:
        self.n += 1
        if query.kind == "A95":
            return a95(a95_series())
        return a71(a71_series()) if query.period == "2021" else None


def test_fetch_build_verify_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "ref"
    queries = um.planned_queries(["DE_LU"])
    scripted = ScriptedClient()
    counts = um.fetch_raw(scripted, queries, raw)  # type: ignore[arg-type]
    assert counts == {"fetched": len(um.A95_DATES) + 1, "nodata": len(um.A71_YEARS) - 1, "cached": 0,
                      "skipped_budget": 0}
    assert um.fetch_raw(scripted, queries, raw)["cached"] == len(queries) and scripted.n == len(queries)  # type: ignore[arg-type]
    marker = json.loads(um.nodata_path(raw, um.MasterQuery("A71", "DE_LU", "2015")).read_text())
    assert marker["answer"] == "No matching data" and "securityToken" not in json.dumps(marker)
    stored = um.raw_path(raw, um.MasterQuery("A71", "DE_LU", "2021"))
    assert gzip.decompress(stored.read_bytes()) == a71(a71_series())

    # parsing one zone works; the full build insists on every registered answer
    parsed, register = um.parse_raw_cache(raw, ["DE_LU"])
    assert len(register) == len(queries) and parsed.documents == len(um.A95_DATES) + 1
    with pytest.raises(um.UnitMasterError, match="Rohantwort fehlt"):
        um.parse_raw_cache(raw)  # every other zone is missing

    for zone in um.UNIT_MASTER_ZONES:  # complete the cache with 'no data' so that build_extract runs offline
        if zone != "DE_LU":
            um.fetch_raw(_NoData(), um.planned_queries([zone]), raw)  # type: ignore[arg-type]
    manifest = um.build_extract(raw, out, built_at="2026-09-29T00:00:00Z")
    assert manifest["counts"]["production_units"] == 1 and manifest["counts"]["generation_units"] == 1
    assert manifest["counts"]["raw_answers"] == len(um.A95_DATES) + 1
    assert TOKEN not in json.dumps(manifest)
    assert um.verify_extract(out)["files"] == manifest["files"]
    prod = um.load_production_units(out)
    assert prod.loc[0, "pu_eic"] == DATTELN_PU and prod.loc[0, "first_year"] == 2021
    assert math.isclose(prod.loc[0, "capacity_max_mw"], 1052.0)

    rebuilt = um.build_extract(raw, tmp_path / "again", built_at="2026-09-29T00:00:00Z")
    assert rebuilt["files"] == manifest["files"]  # deterministic

    path = out / um.PRODUCTION_UNITS_CSV
    path.write_text(path.read_text().replace("Datteln", "Dattel"), encoding="utf-8")
    with pytest.raises(um.UnitMasterError, match="SHA-256"):
        um.verify_extract(out)


class _NoData:
    def get(self, query: um.MasterQuery) -> None:
        return None


def test_fetch_respects_the_time_budget(tmp_path: Path) -> None:
    ticks = iter([0.0, 0.0, 100.0, 100.0, 100.0] + [100.0] * 100)
    counts = um.fetch_raw(_NoData(), um.planned_queries(["AT"])[:3], tmp_path, time_budget_s=10.0,  # type: ignore[arg-type]
                          clock=lambda: next(ticks))
    assert counts["nodata"] == 1 and counts["skipped_budget"] == 2


def test_versioned_extract_verifies() -> None:
    manifest = um.verify_extract()
    assert manifest["vintage"] == um.VINTAGE and manifest["zones"] == um.UNIT_MASTER_ZONES
    assert manifest["counts"]["production_eic_check_failures"] == 0
    assert "securityToken" not in json.dumps(manifest)


def test_cli_verify_and_missing_token(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert um.main(["--verify"]) == 0 and "Prüfsummen ok" in capsys.readouterr().out
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    assert um.main(["--fetch", "--zones", "AT"]) == 4
