"""Grid Shock Metric: severity of a REMIT unavailability event relative to the load of its bidding zone.

Chapter 2, module 1 - feature layer on top of ``src/data/remit_umm_scraper.py``. **Descriptive only**: no signal, no
veto, nothing calibrated on prices or returns. A study that conditions returns on these numbers is a new trial (N ≥ 6)
with its own frozen specification (docs/INSTITUTIONAL_QUANT_RESEARCH_PAPER.md §6.2, §6.4).

Metric
------
For an event :math:`e` in zone :math:`z`, usable from :math:`\\tau` (``basis="published"``: TP ``createdDateTime``;
``basis="fetched"``: measured arrival - the only admissible basis for live decisions)::

    C_eff(e)       = capacity_unavailable_mw(e), 0 for a cancelled/withdrawn message (the capacity is back)
    load_share(e)  = C_eff(e) / L_z(τ)
    energy_share_H = unavailable energy of e on [τ, τ + H) / (L_z(τ) · H)        H = 168 h by default
    delta_share(e) = (C_eff(e) − C_eff(previous revision)) / L_z(τ)              news content of an update

``L_z(τ)`` is the mean load of zone ``z`` *known at* ``τ``:

* ``TrailingLoadReference`` - mean hourly actual load over ``[τ − 365 d, τ)`` using only rows published before ``τ``
  (strict), with a coverage floor. The research standard: causal by construction.
* ``StaticLoadReference`` / ``REFERENCE_MEAN_LOAD_MW`` - a registered prior (Ember 2024 annual demand / 8 784 h). Annual
  demand is published months after the year ends, so the prior is only served for ``τ`` at or after its registration
  (2026-09-29): a live-operation normaliser, never an input for historical events (look-ahead guard).

Shock classes (descriptive, fixed 2026-09-29 before any contact with returns; a change after the first study run is a
new study): ``none`` = 0, ``minor`` < 1 %, ``moderate`` 1-3 %, ``major`` 3-10 %, ``extreme`` ≥ 10 % of mean load,
``unknown`` if capacity or load is missing. With the prior, 1 500 MW are 18.4 % of the Austrian mean load (extreme) but
2.8 % of the French one (moderate) - roughly one French reactor.

Limitations (candidates for the study specification, deliberately not modelled here): the zonal ratio ignores market
coupling (AT clears at the DE_LU price in most hours), interconnector headroom, reserve margins, residual load and the
merit-order position of the lost unit; hourly load deviates ±30 % from its annual mean.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Protocol

import numpy as np
import pandas as pd

from src.data.remit_umm_scraper import UmmEvent

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------
SHOCK_NONE: Final[str] = "none"
SHOCK_MINOR: Final[str] = "minor"
SHOCK_MODERATE: Final[str] = "moderate"
SHOCK_MAJOR: Final[str] = "major"
SHOCK_EXTREME: Final[str] = "extreme"
SHOCK_UNKNOWN: Final[str] = "unknown"
# Upper bounds (exclusive) of the classes below "extreme", as a share of mean zonal load.
SHOCK_CLASS_BOUNDS: Final[tuple[tuple[float, str], ...]] = (
    (0.01, SHOCK_MINOR), (0.03, SHOCK_MODERATE), (0.10, SHOCK_MAJOR),
)
DEFAULT_HORIZON_HOURS: Final[float] = 168.0
DEFAULT_LOAD_WINDOW: Final[pd.Timedelta] = pd.Timedelta(days=365)
DEFAULT_MIN_COVERAGE: Final[float] = 0.9

LOAD_OK: Final[str] = "ok"
LOAD_ZONE_UNKNOWN: Final[str] = "zone_unknown"
LOAD_NOT_AVAILABLE: Final[str] = "not_available_as_of"
LOAD_INSUFFICIENT: Final[str] = "insufficient_coverage"

UNMAPPED_ZONE: Final[str] = "UNMAPPED"

# Registered prior: Ember yearly electricity data (public CSV ``yearly_full_release_long_format.csv``, downloaded
# 2026-09-29, SHA-256 prefix 259e1095ee8ffeaf), variable "Demand" [TWh] of 2024 (last year with final data) divided by
# 8 784 h (leap year), rounded to 10 MW. DE_LU = DEU + LUX. Only single-zone countries: IT, SE, NO, DK zones and GB/IE
# (country ≠ bidding zone) have no prior and need a TrailingLoadReference from zonal ENTSO-E load.
REFERENCE_LOAD_REGISTERED_UTC: Final[pd.Timestamp] = pd.Timestamp("2026-09-29", tz="UTC")
REFERENCE_LOAD_SOURCE: Final[str] = "Ember 2024 annual demand / 8784 h (registered 2026-09-29)"
REFERENCE_MEAN_LOAD_MW: Final[Mapping[str, float]] = MappingProxyType({
    "DE_LU": 60_230.0, "FR": 53_730.0, "ES": 30_820.0, "PL": 19_820.0, "NL": 13_450.0, "BE": 9_810.0,
    "FI": 9_760.0, "AT": 8_160.0, "CZ": 7_530.0, "CH": 7_280.0, "PT": 6_570.0, "GR": 6_460.0, "RO": 6_340.0,
    "HU": 5_550.0, "BG": 4_250.0, "SK": 3_020.0, "HR": 2_240.0, "SI": 1_630.0,
})


# ---------------------------------------------------------------------------------------------------------------------
# Load references
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class LoadLookup:
    """Mean load of a zone known at a point in time (``NaN`` with a status if unavailable)."""

    mean_load_mw: float
    status: str
    source: str

    @property
    def ok(self) -> bool:
        return self.status == LOAD_OK


class LoadReference(Protocol):
    """Point-in-time mean zonal load."""

    def lookup(self, zone: str | None, as_of: pd.Timestamp) -> LoadLookup: ...


def _as_utc(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)  # type: ignore[arg-type]
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


@dataclass(frozen=True, slots=True)
class StaticLoadReference:
    """Fixed mean load per zone, served only from ``available_from_utc`` on (look-ahead guard)."""

    table: Mapping[str, float]
    source: str
    available_from_utc: pd.Timestamp

    def __post_init__(self) -> None:
        for zone, value in self.table.items():
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"StaticLoadReference: Last {value!r} MW für {zone} ungültig.")
        if pd.Timestamp(self.available_from_utc).tzinfo is None:
            raise ValueError("available_from_utc muss tz-aware sein.")

    def lookup(self, zone: str | None, as_of: pd.Timestamp) -> LoadLookup:
        if zone is None or zone not in self.table:
            return LoadLookup(math.nan, LOAD_ZONE_UNKNOWN, self.source)
        if _as_utc(as_of) < self.available_from_utc:
            return LoadLookup(math.nan, LOAD_NOT_AVAILABLE, self.source)
        return LoadLookup(float(self.table[zone]), LOAD_OK, self.source)


def default_load_reference() -> StaticLoadReference:
    """The registered Ember 2024 prior (live operation from 2026-09-29 on)."""
    return StaticLoadReference(REFERENCE_MEAN_LOAD_MW, REFERENCE_LOAD_SOURCE, REFERENCE_LOAD_REGISTERED_UTC)


class TrailingLoadReference:
    """Causal trailing mean of hourly actual load per zone.

    Args:
        load: columns ``zone``, ``timestamp_utc`` (hour start), ``load_mw`` (NaN = missing) and ``published_utc``
            (earliest availability, e.g. MTU end + 1 h for ENTSO-E actual total load A65), both tz-aware.
        window: trailing window ending at ``as_of`` (exclusive).
        min_coverage: minimum share of the window's hours with a valid, already published value.

    Raises:
        ValueError: missing columns, naive timestamps, duplicates, negative load or a row published before its hour.
    """

    REQUIRED: Final[tuple[str, ...]] = ("zone", "timestamp_utc", "load_mw", "published_utc")

    def __init__(self, load: pd.DataFrame, *, window: pd.Timedelta = DEFAULT_LOAD_WINDOW,
                 min_coverage: float = DEFAULT_MIN_COVERAGE, source: str = "trailing hourly actual load") -> None:
        missing = [c for c in self.REQUIRED if c not in load.columns]
        if missing:
            raise ValueError(f"TrailingLoadReference: Spalten fehlen: {missing}.")
        if not (0.0 < min_coverage <= 1.0) or window <= pd.Timedelta(0):
            raise ValueError("TrailingLoadReference: min_coverage ∈ (0, 1] und window > 0 erforderlich.")
        frame = load.loc[:, list(self.REQUIRED)].copy()
        for column in ("timestamp_utc", "published_utc"):
            values = pd.to_datetime(frame[column])
            if values.dt.tz is None:
                raise ValueError(f"TrailingLoadReference: {column} muss tz-aware sein.")
            frame[column] = values.dt.tz_convert("UTC")
        loads = pd.to_numeric(frame["load_mw"], errors="raise").astype(float)
        if (loads < 0).any():
            raise ValueError("TrailingLoadReference: negative Last.")
        if (frame["published_utc"] < frame["timestamp_utc"]).any():
            raise ValueError("TrailingLoadReference: Wert vor Beginn seiner Stunde veröffentlicht (Look-ahead).")
        if frame.duplicated(["zone", "timestamp_utc"]).any():
            raise ValueError("TrailingLoadReference: doppelte (zone, timestamp_utc).")
        frame["load_mw"] = loads
        self._window = window
        self._window_hours = window / pd.Timedelta(hours=1)
        self._min_coverage = min_coverage
        self._source = source
        self._zones: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for zone, group in frame.groupby("zone", sort=True):
            group = group.sort_values("timestamp_utc")
            self._zones[str(zone)] = (
                group["timestamp_utc"].dt.tz_localize(None).to_numpy(dtype="datetime64[ns]"),
                group["published_utc"].dt.tz_localize(None).to_numpy(dtype="datetime64[ns]"),
                group["load_mw"].to_numpy(dtype=float),
            )

    def lookup(self, zone: str | None, as_of: pd.Timestamp) -> LoadLookup:
        if zone is None or zone not in self._zones:
            return LoadLookup(math.nan, LOAD_ZONE_UNKNOWN, self._source)
        stamps, published, values = self._zones[zone]
        tau = _as_utc(as_of).tz_localize(None).as_unit("ns").to_datetime64()
        start = (_as_utc(as_of) - self._window).tz_localize(None).as_unit("ns").to_datetime64()
        lo, hi = np.searchsorted(stamps, start, side="left"), np.searchsorted(stamps, tau, side="left")
        usable = (published[lo:hi] < tau) & np.isfinite(values[lo:hi])
        n = int(usable.sum())
        if n == 0 or n / self._window_hours < self._min_coverage:
            return LoadLookup(math.nan, LOAD_INSUFFICIENT, self._source)
        return LoadLookup(float(values[lo:hi][usable].mean()), LOAD_OK, self._source)


# ---------------------------------------------------------------------------------------------------------------------
# Grid shock per event
# ---------------------------------------------------------------------------------------------------------------------
def classify_shock(load_share: float) -> str:
    """Descriptive shock class of a load share (see module docstring)."""
    if not math.isfinite(load_share):
        return SHOCK_UNKNOWN
    if load_share <= 0.0:
        return SHOCK_NONE
    for bound, label in SHOCK_CLASS_BOUNDS:
        if load_share < bound:
            return label
    return SHOCK_EXTREME


def effective_capacity_mw(event: UmmEvent) -> float:
    """Announced unavailable capacity of the message; 0 if it cancels or withdraws the outage."""
    return 0.0 if event.event_status.removes_outage else event.capacity_unavailable_mw


@dataclass(frozen=True, slots=True)
class GridShock:
    """Severity of one message (see module docstring for the definitions)."""

    event_id: str
    outage_key: str
    revision_number: int
    event_status: str
    bidding_zone: str | None
    plant_type: str
    unit_name: str | None
    available_at_utc: pd.Timestamp
    capacity_unavailable_mw: float
    mean_load_mw: float
    load_status: str
    load_source: str
    load_share: float
    shock_class: str
    expected_duration_hours: float
    horizon_hours: float
    energy_share: float
    previous_revision: int | None
    delta_capacity_mw: float
    delta_load_share: float


def grid_shock(event: UmmEvent, load_reference: LoadReference, *, basis: str = "published",
               horizon_hours: float = DEFAULT_HORIZON_HOURS, previous: UmmEvent | None = None) -> GridShock:
    """Grid shock of one message.

    Args:
        event: the message.
        load_reference: point-in-time mean zonal load.
        basis: ``published`` (TP time; research on backfills) or ``fetched`` (measured arrival; live decisions).
        horizon_hours: horizon ``H`` of ``energy_share``.
        previous: the latest earlier revision of the same outage known at the same time, if any. For revision 1 the
            previous capacity is 0 by definition; for a later revision without a known predecessor the delta is
            ``NaN`` (news content unknown).

    Raises:
        ValueError: ``previous`` belongs to another outage or is not an earlier revision; invalid horizon or basis.
    """
    if not (horizon_hours > 0 and math.isfinite(horizon_hours)):
        raise ValueError(f"horizon_hours {horizon_hours} muss > 0 sein.")
    if previous is not None and (previous.outage_key != event.outage_key
                                 or previous.revision_number >= event.revision_number):
        raise ValueError(f"{previous.event_id} ist keine frühere Revision von {event.event_id}.")
    tau = event.available_at(basis)
    lookup = load_reference.lookup(event.bidding_zone, tau)
    capacity = effective_capacity_mw(event)
    load = lookup.mean_load_mw if lookup.ok else math.nan
    share = capacity / load if math.isfinite(load) and load > 0 else math.nan
    if event.event_status.removes_outage:
        energy = 0.0
    else:
        energy = event.unavailable_energy_mwh(tau, tau + pd.Timedelta(hours=horizon_hours))
    energy_share = energy / (load * horizon_hours) if math.isfinite(load) and load > 0 else math.nan
    if previous is not None:
        prior = effective_capacity_mw(previous)
    elif event.revision_number == 1:
        prior = 0.0
    else:
        prior = math.nan
    delta = capacity - prior
    return GridShock(
        event_id=event.event_id, outage_key=event.outage_key, revision_number=event.revision_number,
        event_status=event.event_status.value, bidding_zone=event.bidding_zone, plant_type=event.plant_type,
        unit_name=event.unit_name, available_at_utc=tau, capacity_unavailable_mw=capacity, mean_load_mw=load,
        load_status=lookup.status, load_source=lookup.source, load_share=share, shock_class=classify_shock(share),
        expected_duration_hours=event.expected_duration_hours, horizon_hours=float(horizon_hours),
        energy_share=energy_share, previous_revision=None if previous is None else previous.revision_number,
        delta_capacity_mw=delta, delta_load_share=delta / load if math.isfinite(load) and load > 0 else math.nan,
    )


def _previous_revisions(events: Sequence[UmmEvent], basis: str) -> dict[str, UmmEvent | None]:
    """For every event the highest earlier revision of its outage that was available no later than itself."""
    by_outage: dict[str, list[UmmEvent]] = {}
    for event in events:
        by_outage.setdefault(event.outage_key, []).append(event)
    previous: dict[str, UmmEvent | None] = {}
    for group in by_outage.values():
        for event in group:
            tau = event.available_at(basis)
            candidates = [o for o in group
                          if o.revision_number < event.revision_number and o.available_at(basis) <= tau]
            previous[event.event_id] = max(candidates, key=lambda o: o.revision_number) if candidates else None
    return previous


GRID_SHOCK_COLUMNS: Final[tuple[str, ...]] = tuple(GridShock.__dataclass_fields__)


def grid_shock_frame(events: Iterable[UmmEvent], load_reference: LoadReference, *, basis: str = "published",
                     horizon_hours: float = DEFAULT_HORIZON_HOURS) -> pd.DataFrame:
    """Grid shocks of many messages; the previous revision of each outage is resolved within ``events``.

    Returns:
        One row per event (columns ``GRID_SHOCK_COLUMNS``), sorted by availability time and event id.

    Raises:
        ValueError: duplicate ``event_id``.
    """
    items = list(events)
    ids = [e.event_id for e in items]
    if len(ids) != len(set(ids)):
        raise ValueError("grid_shock_frame: doppelte event_id.")
    previous = _previous_revisions(items, basis)
    rows = [grid_shock(e, load_reference, basis=basis, horizon_hours=horizon_hours, previous=previous[e.event_id])
            for e in items]
    frame = pd.DataFrame([{name: getattr(r, name) for name in GRID_SHOCK_COLUMNS} for r in rows],
                         columns=list(GRID_SHOCK_COLUMNS))
    if frame.empty:
        return frame
    return frame.sort_values(["available_at_utc", "event_id"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# Point-in-time zone state
# ---------------------------------------------------------------------------------------------------------------------
ACTIVE_COLUMNS: Final[tuple[str, ...]] = (
    "bidding_zone", "plant_type", "unavailable_mw", "n_outages", "n_unknown_capacity", "units", "mean_load_mw",
    "load_status", "load_share", "shock_class",
)


@dataclass(slots=True)
class _ZoneAccumulator:
    unavailable_mw: float = 0.0
    n_outages: int = 0
    n_unknown_capacity: int = 0
    units: list[str] = field(default_factory=list)

    def add(self, mw: float, unit: str) -> None:
        self.n_outages += 1
        self.units.append(unit)
        if math.isnan(mw):
            self.n_unknown_capacity += 1
        else:
            self.unavailable_mw += mw


def active_unavailability(events: Iterable[UmmEvent], as_of: pd.Timestamp, *, basis: str = "published",
                          load_reference: LoadReference | None = None,
                          by_plant_type: bool = False) -> pd.DataFrame:
    """Announced unavailable capacity per zone at ``as_of``, using only messages available *strictly before* it.

    For every outage the latest known revision counts; cancelled/withdrawn outages count zero; the capacity is read
    from the announced availability profile at ``as_of`` (0 outside the outage window). Outages without a known
    capacity are counted in ``n_unknown_capacity`` but not summed.

    Returns:
        One row per zone (and plant type if ``by_plant_type``) with at least one active outage, largest first.
    """
    tau = _as_utc(as_of)
    latest: dict[str, UmmEvent] = {}
    for event in events:
        if not event.available_at(basis) < tau:
            continue
        current = latest.get(event.outage_key)
        if current is None or (event.revision_number, event.available_at(basis)) > \
                (current.revision_number, current.available_at(basis)):
            latest[event.outage_key] = event
    groups: dict[tuple[str, str], _ZoneAccumulator] = {}
    for event in latest.values():
        if event.event_status.removes_outage:
            continue
        mw = event.unavailable_mw_at(tau)
        if mw == 0.0:
            continue
        zone = event.bidding_zone or UNMAPPED_ZONE
        group = groups.setdefault((zone, event.plant_type if by_plant_type else "all"), _ZoneAccumulator())
        group.add(mw, event.unit_name or event.unit_eic or event.outage_key)
    rows = []
    for (zone, plant), group in groups.items():
        lookup = (load_reference.lookup(None if zone == UNMAPPED_ZONE else zone, tau) if load_reference is not None
                  else LoadLookup(math.nan, LOAD_ZONE_UNKNOWN, "none"))
        load = lookup.mean_load_mw if lookup.ok else math.nan
        share = group.unavailable_mw / load if math.isfinite(load) and load > 0 else math.nan
        rows.append({
            "bidding_zone": zone, "plant_type": plant, "unavailable_mw": group.unavailable_mw,
            "n_outages": group.n_outages, "n_unknown_capacity": group.n_unknown_capacity,
            "units": ", ".join(sorted(group.units)), "mean_load_mw": load, "load_status": lookup.status,
            "load_share": share, "shock_class": classify_shock(share),
        })
    frame = pd.DataFrame(rows, columns=list(ACTIVE_COLUMNS))
    if frame.empty:
        return frame
    return frame.sort_values(["unavailable_mw", "bidding_zone", "plant_type"], ascending=[False, True, True],
                             kind="stable").reset_index(drop=True)
