"""Exposure & direction mapper: REMIT unavailability shock (Δ MW) → dual equity trading hypotheses.

Chapter 2 (event-driven alternative data), module 2, branch ``feature/remit-umm-engine``. **Hypothesis generation
only** - it states *which* listed names an unplanned outage should hit and in *which* direction, from the frozen plant
registry (``src.data.plant_ownership_registry``). It never reads a price or a return; whether any hypothesis carries a
tradeable effect is the event study of a later, separately registered trial (N ≥ 6, forward test; paper §6.2, §6.4).
The specification ``SPEC`` is hashed and pinned in ``tests/test_exposure_mapper.py`` before any return contact.

Economics (paper §6.4)
----------------------
An unplanned outage forces the owner to source already-sold (hedged) volumes at replacement cost, so the hedge turns
into a short position; the lost MW tighten the zone and lift intraday/day-ahead prices for competitors with free
flexible capacity.

* **DIRECT VICTIM** - every universe ticker with an economic exposure ``s`` to the plant at the message time τ
  (equity look-through or drawing right, ``ticker_exposures``): direction **−1** (short / sell impulse),
  ``attributable_mw = s · ΔMW``, ``weight = s``.
* **INDIRECT BENEFICIARY** - universe tickers owning producing *flexible* capacity (gas, pumped-storage and reservoir
  hydro; ``FLEXIBLE_TECHNOLOGIES``) in the **same bidding zone at τ** as the outage, other than the outage plant:
  direction **+1** (long / buy impulse), ``attributable_mw`` = the ticker's share-weighted flexible MW in the zone,
  ``weight`` = that MW / all registered producing flexible MW in the zone (all owners, listed or not).
* A ticker that is a direct victim of the event is never also a beneficiary of it (``victim_excluded`` flag); the two
  roles are kept apart, not netted.
* Weights are exposures, not a partition: a parent look-through (Enel via its 70.1 % in Endesa) attributes the same MW
  to parent and subsidiary, so the weights of one role can add up to more than 1. Without the parent-only exposures
  they add up to at most 1 (tested).

Eligibility (all fixed here, before any return contact)
------------------------------------------------------
* ``business_type`` A54 (unplanned) only - planned outages are known in advance and priced.
* ``event_status`` ``new`` or ``update``; cancelled / withdrawn messages give back capacity and are not mapped.
* ``ΔMW`` > 0: the news content of the message = ``GridShock.delta_capacity_mw`` (capacity of this revision minus the
  latest earlier revision known at τ; revision 1 against 0). NaN (predecessor unknown) and ΔMW ≤ 0 map nothing.
* The message must resolve to a registered plant (generation-unit EIC first, then the production unit).

Fail-safes (never guess)
------------------------
* Ownership near an uncertain boundary (stake/link ``precision`` window) or inside an unquantified stake: the ticker gets
  **no** hypothesis and the result carries ``ambiguous_ownership:<ticker>``.
* Zone: the message's own ``bidding_zone`` is used; if the scraper could not map its EIC (``None``) the registry zone at τ
  is used and flagged ``zone_from_registry``; a disagreement between the two is flagged ``zone_mismatch`` (the message
  wins). German/Austrian messages before 2018-09-30 22:00 UTC belong to DE_AT_LU.
* The mapper refuses to run against a registry whose content hash differs from ``SPEC.registry_sha256``.

Not modelled (candidates for the study specification): market coupling (AT ↔ DE_LU, ES ↔ PT, Italian zones),
interconnector headroom, the merit-order position of the lost unit, hedge ratios, and non-registered (< 500 MW) flexible
capacity in the beneficiary denominator.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Final

import pandas as pd

from src.data import plant_ownership_registry as reg
from src.data.remit_umm_scraper import BUSINESS_TYPE_UNPLANNED, EventStatus, UmmEvent

ROLE_VICTIM: Final[str] = "direct_victim"
ROLE_BENEFICIARY: Final[str] = "indirect_beneficiary"

STATUS_MAPPED: Final[str] = "mapped"
STATUS_NOT_UNPLANNED: Final[str] = "not_unplanned"
STATUS_NOT_ELIGIBLE_STATUS: Final[str] = "status_not_eligible"
STATUS_SHOCK_NOT_POSITIVE: Final[str] = "shock_not_positive"
STATUS_UNIT_NOT_REGISTERED: Final[str] = "unit_not_registered"

FLAG_AMBIGUOUS: Final[str] = "ambiguous_ownership"
FLAG_VICTIM_EXCLUDED: Final[str] = "victim_excluded"
FLAG_ZONE_FROM_REGISTRY: Final[str] = "zone_from_registry"
FLAG_ZONE_MISMATCH: Final[str] = "zone_mismatch"
FLAG_NO_ZONE: Final[str] = "zone_unresolved"
FLAG_PLANT_NOT_PRODUCING: Final[str] = "plant_not_producing_at_tau"
FLAG_NO_UNIVERSE_OWNER: Final[str] = "no_universe_owner"

# Content hash of the registry the specification was frozen against (plants-v1-2026-09-30).
FROZEN_REGISTRY_SHA256: Final[str] = "b2098a2a193ee5a61385fd56748251e31203894dc9944f6091ac461e93719c59"


class ExposureMapperError(ValueError):
    """Raised for an invalid input or a registry that differs from the one the specification was frozen with."""


@dataclass(frozen=True, slots=True)
class ExposureMapperSpec:
    """Frozen mapping rules (see module docstring); ``sha256()`` is pinned in the tests."""

    version: str = "exposure-v1-2026-09-30"
    registry_version: str = reg.REGISTRY_VERSION
    registry_sha256: str = FROZEN_REGISTRY_SHA256
    eligible_business_types: tuple[str, ...] = (BUSINESS_TYPE_UNPLANNED,)
    eligible_statuses: tuple[str, ...] = (EventStatus.NEW.value, EventStatus.UPDATE.value)
    shock_definition: str = "GridShock.delta_capacity_mw (this revision minus the latest earlier revision known at tau)"
    min_shock_mw: float = 0.0  # the shock must be strictly above
    time_basis: str = "published"
    victim_direction: int = -1
    beneficiary_direction: int = 1
    flexible_technologies: tuple[str, ...] = tuple(sorted(reg.FLEXIBLE_TECHNOLOGIES))
    beneficiary_scope: str = "same bidding zone at tau (DE_AT_LU before 2018-09-30 22:00 UTC)"
    beneficiary_weight: str = "ticker share-weighted producing flexible MW / all registered producing flexible MW in the zone"
    exclude_event_plant_from_beneficiaries: bool = True
    exclude_victims_from_beneficiaries: bool = True
    ambiguous_policy: str = "no hypothesis for the ticker, flag ambiguous_ownership"
    zone_policy: str = "message zone; registry zone at tau if the message zone is unmapped; mismatch flagged"
    unit_resolution: str = "generation-unit EIC first, then production-unit EIC"

    def __post_init__(self) -> None:
        if self.victim_direction != -1 or self.beneficiary_direction != 1:
            raise ExposureMapperError("Richtungen sind registriert: Opfer −1, Profiteur +1.")
        if self.time_basis not in ("published", "fetched"):
            raise ExposureMapperError(f"Unbekannte Zeitbasis {self.time_basis!r}.")
        if not set(self.flexible_technologies) <= reg.TECHNOLOGIES or not self.flexible_technologies:
            raise ExposureMapperError("Unbekannte flexible Technologie.")
        if not (self.min_shock_mw >= 0 and math.isfinite(self.min_shock_mw)):
            raise ExposureMapperError("min_shock_mw muss ≥ 0 sein.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


SPEC: Final[ExposureMapperSpec] = ExposureMapperSpec()


# ---------------------------------------------------------------------------------------------------------------------
# Input and output records
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ShockInput:
    """The fields of one message the mapper needs; ``shock_mw`` is the grid shock ΔMW of the message."""

    event_id: str
    unit_eic: str | None
    production_unit_eic: str | None
    bidding_zone: str | None
    business_type: str | None
    event_status: str
    available_at_utc: pd.Timestamp
    shock_mw: float

    def __post_init__(self) -> None:
        ts = pd.Timestamp(self.available_at_utc)
        if ts.tzinfo is None:
            raise ExposureMapperError(f"{self.event_id}: available_at_utc ohne Zeitzone.")


def shock_input(event: UmmEvent, shock_mw: float, *, basis: str = SPEC.time_basis) -> ShockInput:
    """Mapper input from a parsed message and its grid shock ΔMW (``GridShock.delta_capacity_mw``)."""
    return ShockInput(event_id=event.event_id, unit_eic=event.unit_eic, production_unit_eic=event.production_unit_eic,
                      bidding_zone=event.bidding_zone, business_type=event.business_type,
                      event_status=event.event_status.value, available_at_utc=event.available_at(basis),
                      shock_mw=float(shock_mw))


@dataclass(frozen=True, slots=True)
class Hypothesis:
    """One directional hypothesis for one ticker and one message."""

    event_id: str
    ticker: str
    role: str
    direction: int
    share: float
    attributable_mw: float
    weight: float
    plants: tuple[str, ...]
    zone: str | None
    as_of_utc: pd.Timestamp


@dataclass(frozen=True, slots=True)
class MappingResult:
    """Outcome for one message: status, resolved plant/zone, hypotheses and flags."""

    event_id: str
    status: str
    as_of_utc: pd.Timestamp
    shock_mw: float
    plant_id: str | None = None
    matched_by: str | None = None
    zone: str | None = None
    zone_flexible_mw: float = math.nan
    hypotheses: tuple[Hypothesis, ...] = ()
    flags: tuple[str, ...] = ()

    @property
    def victims(self) -> tuple[Hypothesis, ...]:
        return tuple(h for h in self.hypotheses if h.role == ROLE_VICTIM)

    @property
    def beneficiaries(self) -> tuple[Hypothesis, ...]:
        return tuple(h for h in self.hypotheses if h.role == ROLE_BENEFICIARY)


# ---------------------------------------------------------------------------------------------------------------------
# Mapping
# ---------------------------------------------------------------------------------------------------------------------
def check_registry(spec: ExposureMapperSpec = SPEC) -> None:
    """Refuse to map against a registry other than the frozen one.

    Raises:
        ExposureMapperError: registry version or content hash differ from the specification.
    """
    if reg.REGISTRY_VERSION != spec.registry_version or reg.registry_sha256() != spec.registry_sha256:
        raise ExposureMapperError(
            f"Register {reg.REGISTRY_VERSION} ({reg.registry_sha256()[:12]}…) ≠ Spezifikation {spec.registry_version} "
            f"({spec.registry_sha256[:12]}…) - neue Registrierung nötig.")


@dataclass(slots=True)
class _ZoneBook:
    """Producing flexible capacity of one zone at one time, per plant and per ticker."""

    total_mw: float = 0.0
    by_ticker: dict[str, float] = field(default_factory=dict)
    plants_by_ticker: dict[str, list[str]] = field(default_factory=dict)
    ambiguous: set[str] = field(default_factory=set)


def _zone_book(zone: str, at: pd.Timestamp, exclude_plant: str | None, spec: ExposureMapperSpec) -> _ZoneBook:
    book = _ZoneBook()
    flexible = set(spec.flexible_technologies)
    for plant in reg.PLANTS:
        if plant.plant_id == exclude_plant or reg.zone_at(plant, at) != zone:
            continue
        units = [u for u in plant.units if u.counted and u.producing(at) and u.technology in flexible]
        if not units or (plant.closed_on is not None and at >= pd.Timestamp(plant.closed_on, tz="UTC")) \
                or plant.in_reserve(at):
            continue
        mw = reg._group_sum(units, lambda u: u.capacity_mw)
        if mw <= 0:
            continue
        book.total_mw += mw
        ambiguous = set(reg.ambiguous_tickers(plant, at))
        book.ambiguous |= ambiguous
        for ticker, exposure in reg.ticker_exposures(plant, at).items():
            if ticker in ambiguous:
                continue
            book.by_ticker[ticker] = book.by_ticker.get(ticker, 0.0) + exposure.share * mw
            book.plants_by_ticker.setdefault(ticker, []).append(plant.plant_id)
    return book


def map_shock(shock: ShockInput, spec: ExposureMapperSpec = SPEC, *, verify_registry: bool = True) -> MappingResult:
    """Map one message to its direct-victim and indirect-beneficiary hypotheses (see module docstring)."""
    if verify_registry:
        check_registry(spec)
    at = pd.Timestamp(shock.available_at_utc).tz_convert("UTC")
    base = dict(event_id=shock.event_id, as_of_utc=at, shock_mw=shock.shock_mw)
    if shock.business_type not in spec.eligible_business_types:
        return MappingResult(status=STATUS_NOT_UNPLANNED, **base)
    if shock.event_status not in spec.eligible_statuses:
        return MappingResult(status=STATUS_NOT_ELIGIBLE_STATUS, **base)
    if not (math.isfinite(shock.shock_mw) and shock.shock_mw > spec.min_shock_mw):
        return MappingResult(status=STATUS_SHOCK_NOT_POSITIVE, **base)
    match = reg.resolve_unit(shock.unit_eic, shock.production_unit_eic)
    if match is None:
        return MappingResult(status=STATUS_UNIT_NOT_REGISTERED, **base)
    plant = match.plant
    flags: list[str] = []
    if reg.producing_capacity_mw(plant, at) <= 0:
        flags.append(FLAG_PLANT_NOT_PRODUCING)

    # --- zone at tau
    registry_zone = reg.zone_at(plant, at)
    zone = shock.bidding_zone
    if zone is None:
        zone = registry_zone
        flags.append(FLAG_ZONE_FROM_REGISTRY)
    elif zone != registry_zone:
        flags.append(FLAG_ZONE_MISMATCH)

    # --- direct victims
    ambiguous = set(reg.ambiguous_tickers(plant, at, match.generation_unit))
    exposures = reg.ticker_exposures(plant, at, match.generation_unit)
    hypotheses: list[Hypothesis] = []
    victims: set[str] = set()
    for ticker in reg.UNIVERSE_TICKERS:
        if ticker in ambiguous:
            flags.append(f"{FLAG_AMBIGUOUS}:{ticker}")
            victims.add(ticker)  # never a beneficiary of an event whose victim status is unclear
            continue
        exposure = exposures.get(ticker)
        if exposure is None:
            continue
        victims.add(ticker)
        hypotheses.append(Hypothesis(shock.event_id, ticker, ROLE_VICTIM, spec.victim_direction, exposure.share,
                                     exposure.share * shock.shock_mw, exposure.share, (plant.plant_id,),
                                     zone, at))
    if not exposures and not ambiguous:
        flags.append(FLAG_NO_UNIVERSE_OWNER)

    # --- indirect beneficiaries
    zone_mw = math.nan
    if zone is None:
        flags.append(FLAG_NO_ZONE)
    else:
        book = _zone_book(zone, at, plant.plant_id if spec.exclude_event_plant_from_beneficiaries else None, spec)
        zone_mw = book.total_mw
        for ticker in sorted(book.ambiguous, key=reg.UNIVERSE_TICKERS.index):
            flags.append(f"{FLAG_AMBIGUOUS}:{ticker}")
        for ticker in reg.UNIVERSE_TICKERS:
            mw = book.by_ticker.get(ticker, 0.0)
            if mw <= 0:
                continue
            if spec.exclude_victims_from_beneficiaries and ticker in victims:
                flags.append(f"{FLAG_VICTIM_EXCLUDED}:{ticker}")
                continue
            hypotheses.append(Hypothesis(shock.event_id, ticker, ROLE_BENEFICIARY, spec.beneficiary_direction,
                                         mw / zone_mw, mw, mw / zone_mw,
                                         tuple(dict.fromkeys(book.plants_by_ticker[ticker])), zone, at))
    return MappingResult(status=STATUS_MAPPED, plant_id=plant.plant_id, matched_by=match.matched_by, zone=zone,
                         zone_flexible_mw=zone_mw, hypotheses=tuple(hypotheses),
                         flags=tuple(dict.fromkeys(flags)), **base)


# ---------------------------------------------------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------------------------------------------------
HYPOTHESIS_COLUMNS: Final[tuple[str, ...]] = (
    "event_id", "status", "as_of_utc", "plant_id", "matched_by", "zone", "shock_mw", "zone_flexible_mw", "role",
    "ticker", "direction", "share", "attributable_mw", "weight", "plants", "flags",
)


def results_frame(results: Iterable[MappingResult]) -> pd.DataFrame:
    """One row per hypothesis; a message without hypotheses keeps one row (role/ticker empty) with its status."""
    rows: list[dict[str, Any]] = []
    for result in results:
        common = {"event_id": result.event_id, "status": result.status, "as_of_utc": result.as_of_utc,
                  "plant_id": result.plant_id, "matched_by": result.matched_by, "zone": result.zone,
                  "shock_mw": result.shock_mw, "zone_flexible_mw": result.zone_flexible_mw,
                  "flags": "|".join(result.flags)}
        if not result.hypotheses:
            rows.append({**common, "role": None, "ticker": None, "direction": 0, "share": math.nan,
                         "attributable_mw": math.nan, "weight": math.nan, "plants": ""})
            continue
        for h in result.hypotheses:
            rows.append({**common, "role": h.role, "ticker": h.ticker, "direction": h.direction, "share": h.share,
                         "attributable_mw": h.attributable_mw, "weight": h.weight, "plants": "|".join(h.plants)})
    return pd.DataFrame(rows, columns=list(HYPOTHESIS_COLUMNS))


def map_grid_shocks(events: Iterable[UmmEvent], shocks: pd.DataFrame, spec: ExposureMapperSpec = SPEC, *,
                    basis: str = SPEC.time_basis) -> pd.DataFrame:
    """Map every message of ``events`` with its ΔMW from ``shocks`` (``event_metrics.grid_shock_frame`` output).

    Raises:
        ExposureMapperError: a shock row without its message, duplicate event ids or a registry mismatch.
    """
    check_registry(spec)
    items = list(events)
    by_id: Mapping[str, UmmEvent] = {e.event_id: e for e in items}
    if len(by_id) != len(items):
        raise ExposureMapperError("map_grid_shocks: doppelte event_id.")
    missing = sorted(set(shocks["event_id"]) - set(by_id))
    if missing:
        raise ExposureMapperError(f"map_grid_shocks: Schocks ohne Meldung {missing[:3]}.")
    results = [map_shock(shock_input(by_id[row.event_id], row.delta_capacity_mw, basis=basis), spec,
                         verify_registry=False)
               for row in shocks.itertuples(index=False)]
    return results_frame(results)
