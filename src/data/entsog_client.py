"""ENTSOG Transparency Platform client: hourly (re)nominations at the grid entry of NW-European LNG terminals.

Completes the AIS discrepancy path of module 5 (DOCUMENTATION.md §4t, §4u). **Data layer only:** no price or return is
read here. The point registry and the aggregation rule are frozen (``SPEC``, SHA-256 pinned in ``FROZEN_SPEC_SHA256``,
in ``tests/test_entsog_client.py`` and in the event-engine specification) before any contact with prices or returns.

Source
------
``GET https://transparency.entsog.eu/api/v1/operationalData`` - free, no key. One request per terminal: every grid
entry leg of the terminal as a comma-separated ``pointDirection`` (``<operatorKey><pointKey><direction>`` in lower
case), ``indicator=Renomination,Nomination``, ``periodType=hour``, ``from`` / ``to`` = gas days (06:00-06:00
Europe/Brussels; ``to`` is exclusive), ``limit=-1``. Values are ``kWh/h`` per hourly delivery period
(``periodFrom`` / ``periodTo`` with UTC offset); ``lastUpdateDateTime`` is the publication stamp of the value.
"No data" is answered with **HTTP 404** ``{"message": "No result found"}`` - an empty result, not a transport error.

Point registry (verified against ``/api/v1/connectionpoints`` + ``/api/v1/operatorpointdirections`` and live hourly
answers on 2026-10-02 ≈ 08:55 UTC; the mission's five terminal names map to six registry terminals)

=========  ==========================================================  =============================================
terminal   ENTSOG leg(s) (operator · point · direction · tsoItemIdentifier)   publication observed 2026-10-02
=========  ==========================================================  =============================================
NL_GATE    GTS · LNG-00027 Gate Terminal (I) · entry · 21W0000000000079    hourly *Renomination* only (D-1 ≈ 20:20 CEST)
NL_EET     GTS · LNG-00068 Eems Energy Terminal · entry · 52Z0000000001437 hourly *Renomination* only
DE_WHV1/2  OGE · LNG-00083 Wilhelmshaven, LNG-Zone · entry · 21Y000000000141E  hourly Nomination + Renomination;
           (one zone point for both FSRUs - the per-terminal points LNG-00066 / LNG-00080 answer 404)
FR_DKK     Fluxys Belgium · ITP-00519 Dunkerque DKB (BE) · entry · 22Z20150428----L  hourly Nomination + Renomination
           + NaTran · LNG-00003 Dunkerque LNG / PEG North · entry · 21Z000000000371K   **daily only, ex post**
FR_MTX     NaTran · LNG-00024 Montoir de Bretagne · entry · 21Z000000000029V          **daily only, ex post**
=========  ==========================================================  =============================================

Dunkerque LNG sends out into France (NaTran nomination = French commercial share) and Belgium (Fluxys "Dunkerque DKB"
= Belgian share; the gas transits NaTran to Alveringem): NaTran's daily *physical* flow of gas day 2026-09-30
(524 GWh) ≈ NaTran nomination (276 GWh) + Fluxys DKB (≈ 242 GWh) - the terminal send-out is the **sum of both legs**.
NaTran publishes daily values only, and the nomination of gas day D only on D+1 (gas day 2026-10-02 was still empty at
10:55 CEST on 2026-10-02), so neither leg set of FR_DKK nor FR_MTX can be covered for a forward horizon: both fail
closed (:class:`EntsogCoverageError`) until hourly forward nominations exist. Levels at the freeze (renomination,
gas day 2026-10-02): Gate ≈ 24 520, EET ≈ 10 830, Wilhelmshaven zone ≈ 9 850, Dunkerque DKB ≈ 10 410 MWh/h.

Send-out rule (``EntsogSpec``)
-----------------------------
* horizon = every hourly delivery period overlapping [τ, τ + 6 h) (τ = decision time; 6 periods at a full hour, else 7
  - the running hour counts, its renomination lead time has passed);
* per period and leg the latest valid value: ``Renomination`` if published, else ``Nomination``; ``isNA`` / empty =
  missing;
* terminal send-out of a period = Σ legs; **every leg must cover every period** - otherwise
  :class:`EntsogCoverageError` (missing ≠ zero: an unpublished nomination must never read as "the market sees no
  send-out");
* :meth:`EntsogClient.get_latest_terminal_sendout` = **maximum** over the horizon (MWh/h). The engine signals when the
  send-out is *below* a threshold, so the maximum is the fail-closed aggregate: one nominated hour above the threshold
  means the injection is already visible;
* a value published after τ + ``max_clock_skew_s``, a unit other than ``kWh/h``, a negative or non-finite value, an
  unregistered ``tsoItemIdentifier`` or two different values for one period, leg and indicator are refused
  (:class:`EntsogDataError`).

Baseline rule (v1.1, ``entsog-lng-sendout-v1.1-2026-10-02`` - input of the relative trigger of event engine v2.1)
-----------------------------------------------------------------------------------------------------------------
* window = the ``baseline_hours`` = 24 complete hourly delivery periods before the running hour, [⌊τ⌋ − 24 h, ⌊τ⌋) -
  disjoint from the forward horizon, which starts at ⌊τ⌋;
* per period and leg the same value choice as for the horizon (latest ``Renomination``, else ``Nomination``), terminal
  value = Σ legs, **every leg must cover every period** - otherwise :class:`EntsogCoverageError`. A missing hour is
  never dropped from the mean: an average over whichever hours happen to be published can be biased either way;
* :meth:`EntsogClient.get_terminal_baseline_24h` = **mean** of the 24 hourly terminal values (MWh/h);
* one request per terminal covers both windows (gas days from the one containing ⌊τ⌋ − 24 h to the one containing
  τ + 6 h), so the horizon and the baseline of one scan come from the same answer (cache) and the same snapshot record;
  every row of that answer passes the contract checks below, the baseline rows included.

Anchored baseline (caller option; input of event engine v2.3, DOCUMENTATION.md §4u)
------------------------------------------------------------------------------------
* ``get_terminal_baseline_24h(terminal, anchor=A)`` moves the reference instant of the window from the decision time
  τ to an earlier instant A (the engine passes the berth arrival of the discharging carrier): window
  [⌊A⌋ − 24 h, ⌊A⌋) - the same 24 complete hourly periods, value choice, coverage rule and mean, so nothing nominated
  for an hour at or after ⌊A⌋ can enter the baseline;
* values are those known at τ (a value published after τ + ``max_clock_skew_s`` is refused as before) - a
  renomination of a pre-anchor hour is past information at τ, not look-ahead;
* the request then starts at the gas day containing ⌊A⌋ − 24 h and still ends with the horizon (τ + 6 h), so the
  forward horizon of the same scan is served from the same answer (cache) and snapshot record;
* A > τ or a naive A is refused before any request (:class:`EntsogAnchorError`, fail-closed);
* the anchor is an argument of the call, not a field of this specification: window length and aggregation are
  unchanged, so ``FROZEN_SPEC_SHA256`` is unchanged. *Which* instant anchors the window is frozen in the event-engine
  specification (``EventEngineSpec.ais_baseline_anchor``).

v1.1 = v1 + the two baseline fields: :func:`v1_projection_sha256` re-derives the v1 hash ``bc6cccfc…3ee7517`` from the
v1.1 payload - the point registry and the forward send-out rule are unchanged.

Vintage (documented limitation): the API serves the current state only - a renomination overwrites the nomination it
replaces. The live client therefore appends every raw answer it used to ``data/fundamental/entsog/snapshots/<UTC
day>.jsonl`` (gitignored - **not reproducible, back it up**): together with the signal log it is the only record of
what the market had nominated at decision time.

Usage::

    python3 -m src.data.entsog_client --terminal NL_GATE        # send-out profile of the next 6 hours
    python3 -m src.data.entsog_client --all                      # every mapped terminal (fail-closed ones reported)
    python3 -m src.data.entsog_client --verify-spec              # exit 5 if the freeze is broken

    from src.data.entsog_client import EntsogClient
    EntsogClient().get_latest_terminal_sendout("NL_GATE")        # → MWh/h (max of the next 6 hours)
    EntsogClient().get_terminal_baseline_24h("NL_GATE")          # → MWh/h (mean of the last 24 hourly periods)
    EntsogClient().get_terminal_baseline_24h("NL_GATE", anchor=arrival)   # → MWh/h (mean of the 24 h before arrival)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd
import requests

from src.config import DATA_DIR
from src.data.lng_terminal_registry import TERMINALS_BY_ID

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------
API_URL: Final[str] = "https://transparency.entsog.eu/api/v1/operationalData"
ENTSOG_DIR: Final[Path] = DATA_DIR / "fundamental" / "entsog"
SNAPSHOT_DIR: Final[Path] = ENTSOG_DIR / "snapshots"
USER_AGENT: Final[str] = "energy-relative-value-bot/signals (entsog_client)"
HTTP_TIMEOUT_S: Final[float] = 30.0
NO_RESULT_MESSAGE: Final[str] = "no result found"

INDICATOR_RENOMINATION: Final[str] = "Renomination"
INDICATOR_NOMINATION: Final[str] = "Nomination"
DIRECTION_ENTRY: Final[str] = "entry"
PERIOD_HOUR: Final[str] = "hour"
UNIT_KWH_H: Final[str] = "kWh/h"
AGGREGATION_MAX: Final[str] = "max_of_hourly_terminal_sum"
AGGREGATION_MEAN: Final[str] = "mean_of_hourly_terminal_sum"

EXIT_OK: Final[int] = 0
EXIT_DATA: Final[int] = 3
EXIT_SPEC: Final[int] = 5

SNAPSHOT_FIELDS: Final[tuple[str, ...]] = (
    "indicator", "periodType", "periodFrom", "periodTo", "operatorKey", "pointKey", "directionKey",
    "tsoItemIdentifier", "unit", "value", "isNA", "flowStatus", "lastUpdateDateTime")


class EntsogError(Exception):
    """Base class of every ENTSOG client error (one ``except`` clause for the 24/7 engine)."""


class EntsogFetchError(EntsogError):
    """Transport failure after all retries, or a non-retryable HTTP status."""


class EntsogDataError(EntsogError):
    """An answer violates the data contract (unit, sign, stamp, identifier, ambiguity, not JSON)."""


class EntsogCoverageError(EntsogDataError):
    """A registered leg has no (re)nomination for at least one period of the horizon - send-out unknown."""


class EntsogAnchorError(EntsogError):
    """The anchor of a baseline window is naive or lies after the decision time - baseline refused (causality)."""


class EntsogUnmappedTerminalError(EntsogError):
    """The terminal has no frozen ENTSOG point mapping (no nomination can be read for it)."""


# ---------------------------------------------------------------------------------------------------------------------
# Frozen point registry and specification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class EntsogLeg:
    """One grid-entry operator point direction of a terminal's send-out."""

    operator_key: str
    operator_label: str
    point_key: str
    point_label: str
    direction: str
    tso_item_identifier: str
    observed_publication: str

    @property
    def point_direction(self) -> str:
        """API key of the leg (``nl-tso-0001lng-00027entry``)."""
        return f"{self.operator_key}{self.point_key}{self.direction}".lower()

    @property
    def label(self) -> str:
        return f"{self.operator_label} {self.point_key} {self.direction}"


@dataclass(frozen=True, slots=True)
class TerminalPoints:
    """Registered ENTSOG legs whose sum is the send-out of one LNG terminal (registry id)."""

    terminal_id: str
    legs: tuple[EntsogLeg, ...]
    note: str


_GATE = EntsogLeg("NL-TSO-0001", "GTS", "LNG-00027", "Gate Terminal (I)", DIRECTION_ENTRY, "21W0000000000079",
                  "hourly Renomination only (no hourly Nomination row)")
_EET = EntsogLeg("NL-TSO-0001", "GTS", "LNG-00068", "Eems Energy Terminal", DIRECTION_ENTRY, "52Z0000000001437",
                 "hourly Renomination only (no hourly Nomination row)")
_WHV_ZONE = EntsogLeg("DE-TSO-0009", "Open Grid Europe", "LNG-00083", "Wilhelmshaven, LNG-Zone", DIRECTION_ENTRY,
                      "21Y000000000141E", "hourly Nomination + Renomination")
_DKK_BE = EntsogLeg("BE-TSO-0001", "Fluxys Belgium", "ITP-00519", "Dunkerque DKB (BE)", DIRECTION_ENTRY,
                    "22Z20150428----L", "hourly Nomination + Renomination")
_DKK_FR = EntsogLeg("FR-TSO-0003", "NaTran", "LNG-00003", "Dunkerque LNG / PEG North", DIRECTION_ENTRY,
                    "21Z000000000371K", "daily only, nomination of gas day D published on D+1")
_MTX = EntsogLeg("FR-TSO-0003", "NaTran", "LNG-00024", "Montoir de Bretagne", DIRECTION_ENTRY, "21Z000000000029V",
                 "daily only, nomination of gas day D published on D+1")

TERMINAL_POINTS: Final[tuple[TerminalPoints, ...]] = (
    TerminalPoints("NL_GATE", (_GATE,), "GTS entry 'Rotterdam (GATE)'"),
    TerminalPoints("NL_EET", (_EET,), "GTS entry 'Eems Energy Terminal' (both FSRUs on one point)"),
    TerminalPoints("DE_WHV1", (_WHV_ZONE,), "OGE zone point shared with DE_WHV2 - zone send-out, not terminal"),
    TerminalPoints("DE_WHV2", (_WHV_ZONE,), "OGE zone point shared with DE_WHV1 - zone send-out, not terminal"),
    TerminalPoints("FR_DKK", (_DKK_BE, _DKK_FR), "Belgian share (Fluxys DKB) + French share (NaTran); NaTran leg "
                                                 "daily ex post → forward horizon never covered → fail-closed"),
    TerminalPoints("FR_MTX", (_MTX,), "NaTran daily ex post → forward horizon never covered → fail-closed"),
)


@dataclass(frozen=True, slots=True)
class EntsogSpec:
    """Point registry + send-out rule (module docstring) - hashed and pinned before any return contact."""

    version: str = "entsog-lng-sendout-v1.1-2026-10-02"
    api_url: str = API_URL
    period_type: str = PERIOD_HOUR
    indicators: tuple[str, ...] = (INDICATOR_RENOMINATION, INDICATOR_NOMINATION)   # priority per period and leg
    direction: str = DIRECTION_ENTRY
    unit: str = UNIT_KWH_H
    kwh_per_mwh: float = 1_000.0
    horizon_hours: int = 6
    aggregation: str = AGGREGATION_MAX
    require_every_leg_every_period: bool = True
    max_clock_skew_s: float = 300.0
    gas_day_tz: str = "Europe/Brussels"
    gas_day_start_hour: int = 6
    terminals: tuple[TerminalPoints, ...] = TERMINAL_POINTS
    # v1.1: trailing baseline of the relative trigger (event engine v2.1)
    baseline_hours: int = 24
    baseline_aggregation: str = AGGREGATION_MEAN

    def __post_init__(self) -> None:
        if not self.indicators or len(set(self.indicators)) != len(self.indicators) or \
                not set(self.indicators) <= {INDICATOR_RENOMINATION, INDICATOR_NOMINATION}:
            raise ValueError("indicators: Renomination/Nomination, eindeutig, nicht leer.")
        if self.horizon_hours < 1 or self.kwh_per_mwh <= 0 or self.max_clock_skew_s < 0:
            raise ValueError("horizon_hours ≥ 1, kwh_per_mwh > 0, max_clock_skew_s ≥ 0 verlangt.")
        if self.aggregation != AGGREGATION_MAX or not self.require_every_leg_every_period:
            raise ValueError("Nur die fail-closed Aggregation (Maximum, volle Abdeckung) ist registriert.")
        if self.period_type != PERIOD_HOUR or self.unit != UNIT_KWH_H or self.direction != DIRECTION_ENTRY:
            raise ValueError("Registriert sind nur stündliche Entry-Werte in kWh/h.")
        if not 0 <= self.gas_day_start_hour < 24:
            raise ValueError("gas_day_start_hour ∉ [0, 24).")
        if self.baseline_hours < 1 or self.baseline_aggregation != AGGREGATION_MEAN:
            raise ValueError("Basis: baseline_hours ≥ 1 und Mittelwert der stündlichen Terminalsumme verlangt.")
        ids = [t.terminal_id for t in self.terminals]
        if len(ids) != len(set(ids)):
            raise ValueError("terminals: Terminal doppelt.")
        for terminal in self.terminals:
            if terminal.terminal_id not in TERMINALS_BY_ID:
                raise ValueError(f"Terminal {terminal.terminal_id!r} nicht im LNG-Terminalregister.")
            if not terminal.legs or len({leg.point_direction for leg in terminal.legs}) != len(terminal.legs):
                raise ValueError(f"{terminal.terminal_id}: Legs leer oder doppelt.")
            if any(leg.direction != self.direction for leg in terminal.legs):
                raise ValueError(f"{terminal.terminal_id}: nur Entry-Legs.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification (registry included)."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def points_for(self, terminal_id: str) -> TerminalPoints:
        """Registered legs of a terminal.

        Raises:
            EntsogUnmappedTerminalError: terminal without a frozen mapping.
        """
        for terminal in self.terminals:
            if terminal.terminal_id == terminal_id:
                return terminal
        raise EntsogUnmappedTerminalError(
            f"Kein ENTSOG-Punkt für Terminal {terminal_id!r} registriert (gemappt: "
            f"{', '.join(t.terminal_id for t in self.terminals)}).")

    @property
    def terminal_ids(self) -> tuple[str, ...]:
        return tuple(t.terminal_id for t in self.terminals)


SPEC: Final[EntsogSpec] = EntsogSpec()
FROZEN_SPEC_SHA256: Final[str] = "50ce250e1fe72d20846b42e4dbc981b107bb0148c126112f1b7055103dd90e2d"


V1_SPEC_VERSION: Final[str] = "entsog-lng-sendout-v1-2026-10-02"
V1_SPEC_SHA256: Final[str] = "bc6cccfce3515be8c6f32cc669bd14c939c4b91deaa56c1cdfa51f3a33ee7517"
V11_FIELDS: Final[tuple[str, ...]] = ("baseline_hours", "baseline_aggregation")


def v1_projection_sha256(spec: EntsogSpec = SPEC) -> str:
    """Hash of the v1.1 payload without the baseline fields and with the v1 version string - equals ``V1_SPEC_SHA256``
    iff the point registry and the forward send-out rule are unchanged."""
    payload = {k: v for k, v in asdict(spec).items() if k not in V11_FIELDS}
    payload["version"] = V1_SPEC_VERSION
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_spec(spec: EntsogSpec = SPEC) -> list[str]:
    """Problems with the freeze (empty list = intact)."""
    problems: list[str] = []
    current = spec.sha256()
    if current != FROZEN_SPEC_SHA256:
        problems.append(f"ENTSOG-Spezifikation {current[:12]}… ≠ eingefroren {FROZEN_SPEC_SHA256[:12]}….")
    if v1_projection_sha256(spec) != V1_SPEC_SHA256:
        problems.append("ENTSOG-v1-Regeln (Punktregister / Send-out-Horizont) weichen von "
                        f"{V1_SPEC_VERSION} ab.")
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------------------------------------------------
def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _iso(ts: pd.Timestamp) -> str:
    return str(ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"))


def _utc(value: object, what: str) -> pd.Timestamp:
    """Timezone-aware timestamp → UTC.

    Raises:
        EntsogDataError: missing, unparsable or without offset.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        raise EntsogDataError(f"{what}: fehlt.")
    try:
        ts = pd.Timestamp(cast(Any, value))
    except (TypeError, ValueError) as exc:
        raise EntsogDataError(f"{what}: {value!r} nicht lesbar ({exc}).") from None
    if pd.isna(ts) or ts.tzinfo is None:
        raise EntsogDataError(f"{what}: {value!r} ohne Zeitzone.")
    return ts.tz_convert("UTC")


def gas_day(ts: pd.Timestamp, spec: EntsogSpec = SPEC) -> pd.Timestamp:
    """Gas day (naive date) containing ``ts``: 06:00-06:00 Europe/Brussels."""
    local = ts.tz_convert(spec.gas_day_tz) - pd.Timedelta(hours=spec.gas_day_start_hour)
    return pd.Timestamp(local.date())


def horizon_periods(now: pd.Timestamp, spec: EntsogSpec = SPEC) -> list[pd.Timestamp]:
    """UTC starts of every hourly period overlapping [now, now + horizon)."""
    end = now + pd.Timedelta(hours=spec.horizon_hours)
    start = now.floor("h")
    periods: list[pd.Timestamp] = []
    while start < end:
        periods.append(start)
        start = start + pd.Timedelta(hours=1)
    return periods


def baseline_periods(now: pd.Timestamp, spec: EntsogSpec = SPEC) -> list[pd.Timestamp]:
    """UTC starts of the ``baseline_hours`` complete hourly periods before the running hour of the reference instant
    ``now``: [⌊now⌋ − 24 h, ⌊now⌋). ``now`` is the decision time (trailing baseline) or the anchor (anchored baseline)."""
    end = now.floor("h")
    return [end - pd.Timedelta(hours=spec.baseline_hours - k) for k in range(spec.baseline_hours)]


def baseline_reference(now: pd.Timestamp, anchor: pd.Timestamp | None = None) -> pd.Timestamp:
    """Reference instant of the baseline window: the decision time ``now`` (trailing) or the ``anchor`` (UTC).

    Raises:
        EntsogAnchorError: naive anchor, or anchor after ``now`` (a baseline may only end at a past instant).
    """
    if anchor is None:
        return now
    if anchor.tzinfo is None:
        raise EntsogAnchorError(f"Basis-Anker {anchor!r} ohne Zeitzone - UTC-Zeitstempel erwartet.")
    reference = anchor.tz_convert("UTC")
    if reference > now:
        raise EntsogAnchorError(f"Basis-Anker {_iso(reference)} liegt nach der Entscheidungszeit {_iso(now)} - "
                                "Basis verweigert (Kausalität).")
    return reference


def request_window(now: pd.Timestamp, spec: EntsogSpec = SPEC, *,
                   anchor: pd.Timestamp | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last gas day of one terminal request: baseline start ⌊R⌋ − 24 h (R = ``anchor`` or ``now``) through
    horizon end now + 6 h - the anchored baseline and the horizon come from the same answer.

    Raises:
        EntsogAnchorError: see :func:`baseline_reference`.
    """
    reference = baseline_reference(now, anchor)
    first = gas_day(reference.floor("h") - pd.Timedelta(hours=spec.baseline_hours), spec)
    last = gas_day(now + pd.Timedelta(hours=spec.horizon_hours), spec)
    return first, last


# ---------------------------------------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class LegValue:
    """The value of one leg used for one period."""

    point_direction: str
    indicator: str
    mwh_h: float
    published_utc: pd.Timestamp


@dataclass(frozen=True, slots=True)
class HourlySendout:
    """Terminal send-out of one hourly delivery period (Σ legs)."""

    period_start_utc: pd.Timestamp
    period_end_utc: pd.Timestamp
    mwh_h: float
    legs: tuple[LegValue, ...]


@dataclass(frozen=True, slots=True)
class SendoutProfile:
    """Nominated send-out of a terminal over the horizon, as known at ``decision_utc``."""

    terminal_id: str
    decision_utc: pd.Timestamp
    horizon_end_utc: pd.Timestamp
    hours: tuple[HourlySendout, ...]
    fetched_at_utc: pd.Timestamp
    spec_version: str

    @property
    def max_mwh_h(self) -> float:
        return max(h.mwh_h for h in self.hours)

    @property
    def mean_mwh_h(self) -> float:
        return sum(h.mwh_h for h in self.hours) / len(self.hours)

    @property
    def last_published_utc(self) -> pd.Timestamp:
        return max(v.published_utc for h in self.hours for v in h.legs)

    @property
    def indicators(self) -> tuple[str, ...]:
        return tuple(sorted({v.indicator for h in self.hours for v in h.legs}))

    def describe(self) -> str:
        """One line for logs and signal reasoning."""
        return (f"ENTSOG {self.terminal_id}: max {self.max_mwh_h:,.0f} MWh/h (Ø {self.mean_mwh_h:,.0f}) über "
                f"{len(self.hours)} h ab {_iso(self.hours[0].period_start_utc)}, {'/'.join(self.indicators)}, "
                f"zuletzt publiziert {_iso(self.last_published_utc)}")


@dataclass(frozen=True, slots=True)
class BaselineProfile:
    """Nominated send-out of a terminal over the ``baseline_hours`` before the running hour of the reference instant,
    as known at ``decision_utc``: window [⌊τ⌋ − 24 h, ⌊τ⌋) (trailing, ``anchor_utc`` None) or [⌊A⌋ − 24 h, ⌊A⌋)
    (anchored at ``anchor_utc`` = A)."""

    terminal_id: str
    decision_utc: pd.Timestamp
    window_start_utc: pd.Timestamp
    window_end_utc: pd.Timestamp
    hours: tuple[HourlySendout, ...]
    fetched_at_utc: pd.Timestamp
    spec_version: str
    anchor_utc: pd.Timestamp | None = None

    @property
    def mean_mwh_h(self) -> float:
        return math.fsum(h.mwh_h for h in self.hours) / len(self.hours)

    @property
    def min_mwh_h(self) -> float:
        return min(h.mwh_h for h in self.hours)

    @property
    def max_mwh_h(self) -> float:
        return max(h.mwh_h for h in self.hours)

    @property
    def last_published_utc(self) -> pd.Timestamp:
        return max(v.published_utc for h in self.hours for v in h.legs)

    @property
    def indicators(self) -> tuple[str, ...]:
        return tuple(sorted({v.indicator for h in self.hours for v in h.legs}))

    def describe(self) -> str:
        """One line for logs and signal reasoning."""
        anchored = "" if self.anchor_utc is None else f" vor Anker {_iso(self.anchor_utc)}"
        return (f"ENTSOG {self.terminal_id} {len(self.hours)}-h-Basis{anchored}: Ø {self.mean_mwh_h:,.0f} MWh/h (min "
                f"{self.min_mwh_h:,.0f}, max {self.max_mwh_h:,.0f}) über [{_iso(self.window_start_utc)}, "
                f"{_iso(self.window_end_utc)}), {'/'.join(self.indicators)}, zuletzt publiziert "
                f"{_iso(self.last_published_utc)}")


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
Getter = Callable[[str, Mapping[str, Any], Mapping[str, str]], tuple[int, bytes]]
Sleeper = Callable[[float], None]


def _requests_get(url: str, params: Mapping[str, Any], headers: Mapping[str, str]) -> tuple[int, bytes]:
    response = requests.get(url, params=dict(params), headers=dict(headers), timeout=HTTP_TIMEOUT_S)
    return response.status_code, response.content


def _payload(body: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EntsogDataError(f"keine JSON-Antwort ({exc}).") from None
    if not isinstance(payload, dict):
        raise EntsogDataError("Antwort ist kein JSON-Objekt.")
    return payload


def request_params(legs: Sequence[EntsogLeg], first_gas_day: pd.Timestamp, last_gas_day: pd.Timestamp,
                   spec: EntsogSpec = SPEC) -> dict[str, Any]:
    """Query of one terminal: all legs, both indicators, gas days ``first … last`` (``to`` is exclusive)."""
    return {"pointDirection": ",".join(leg.point_direction for leg in legs), "indicator": ",".join(spec.indicators),
            "periodType": spec.period_type, "from": f"{first_gas_day:%Y-%m-%d}",
            "to": f"{last_gas_day + pd.Timedelta(days=1):%Y-%m-%d}", "limit": -1}


# ---------------------------------------------------------------------------------------------------------------------
# Row parsing
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Row:
    point_direction: str
    indicator: str
    period_start_utc: pd.Timestamp
    value_mwh_h: float | None          # None = not available (isNA / empty)
    published_utc: pd.Timestamp


def _parse_row(raw: Mapping[str, Any], legs: Mapping[str, EntsogLeg], now: pd.Timestamp,
               spec: EntsogSpec) -> _Row | None:
    """Validated row; None for an indicator outside the registry.

    Raises:
        EntsogDataError: contract violation (module docstring).
    """
    indicator = raw.get("indicator")
    if indicator not in spec.indicators:
        return None
    key = f"{raw.get('operatorKey', '')}{raw.get('pointKey', '')}{raw.get('directionKey', '')}".lower()
    leg = legs.get(key)
    if leg is None:
        raise EntsogDataError(f"Zeile für nicht angefragten Punkt {key!r}.")
    where = f"{leg.label} {indicator} {raw.get('periodFrom')}"
    if raw.get("tsoItemIdentifier") != leg.tso_item_identifier:
        raise EntsogDataError(f"{where}: tsoItemIdentifier {raw.get('tsoItemIdentifier')!r} ≠ registriert "
                              f"{leg.tso_item_identifier!r} - Punktregister prüfen (neue Version nötig).")
    if raw.get("periodType") != spec.period_type:
        raise EntsogDataError(f"{where}: periodType {raw.get('periodType')!r} ≠ {spec.period_type!r}.")
    start = _utc(raw.get("periodFrom"), f"{where}: periodFrom")
    end = _utc(raw.get("periodTo"), f"{where}: periodTo")
    if end - start != pd.Timedelta(hours=1) or start != start.floor("h"):
        raise EntsogDataError(f"{where}: Periode {raw.get('periodFrom')} → {raw.get('periodTo')} ist keine volle Stunde.")
    published = _utc(raw.get("lastUpdateDateTime"), f"{where}: lastUpdateDateTime")
    if published > now + pd.Timedelta(seconds=spec.max_clock_skew_s):
        raise EntsogDataError(f"{where}: publiziert {_iso(published)} nach der Entscheidungszeit {_iso(now)} "
                              "(Uhr prüfen - kein Wert aus der Zukunft).")
    value = raw.get("value")
    if value is None or (isinstance(value, str) and not value.strip()) or bool(raw.get("isNA")):
        return _Row(key, str(indicator), start, None, published)
    if raw.get("unit") != spec.unit:
        raise EntsogDataError(f"{where}: Einheit {raw.get('unit')!r} ≠ {spec.unit!r}.")
    if isinstance(value, bool):
        raise EntsogDataError(f"{where}: Wert {value!r} ungültig.")
    try:
        kwh_h = float(cast(Any, value))
    except (TypeError, ValueError):
        raise EntsogDataError(f"{where}: Wert {value!r} ist keine Zahl.") from None
    if not math.isfinite(kwh_h) or kwh_h < 0:
        raise EntsogDataError(f"{where}: Wert {kwh_h} ungültig (endlich, ≥ 0).")
    return _Row(key, str(indicator), start, kwh_h / spec.kwh_per_mwh, published)


def _latest_rows(terminal_id: str, rows: Iterable[Mapping[str, Any]], now: pd.Timestamp,
                 spec: EntsogSpec) -> tuple[TerminalPoints, dict[tuple[str, str, pd.Timestamp], _Row]]:
    """Validated rows of a terminal answer, latest publication per (leg, indicator, period).

    Raises:
        EntsogUnmappedTerminalError: terminal without mapping.
        EntsogDataError: contract violation in any row of the answer.
    """
    points = spec.points_for(terminal_id)
    legs = {leg.point_direction: leg for leg in points.legs}
    best: dict[tuple[str, str, pd.Timestamp], _Row] = {}
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise EntsogDataError(f"{terminal_id}: Zeile ist kein Objekt.")
        row = _parse_row(raw, legs, now, spec)
        if row is None:
            continue
        slot = (row.point_direction, row.indicator, row.period_start_utc)
        previous = best.get(slot)
        if previous is None or row.published_utc > previous.published_utc:
            best[slot] = row
        elif row.published_utc == previous.published_utc and row.value_mwh_h != previous.value_mwh_h:
            raise EntsogDataError(f"{terminal_id}: zwei Werte für {slot[0]} {slot[1]} {_iso(slot[2])} mit gleichem "
                                  f"Stempel ({previous.value_mwh_h} vs. {row.value_mwh_h}).")
    return points, best


def _terminal_hours(points: TerminalPoints, best: Mapping[tuple[str, str, pd.Timestamp], _Row],
                    periods: Sequence[pd.Timestamp], spec: EntsogSpec) -> tuple[list[HourlySendout], list[str]]:
    """Σ legs per period (``Renomination`` before ``Nomination``) and the leg-hours without a valid value."""
    hours: list[HourlySendout] = []
    missing: list[str] = []
    for start in periods:
        used: list[LegValue] = []
        for leg in points.legs:
            chosen = next((best[(leg.point_direction, ind, start)] for ind in spec.indicators
                           if (leg.point_direction, ind, start) in best
                           and best[(leg.point_direction, ind, start)].value_mwh_h is not None), None)
            if chosen is None or chosen.value_mwh_h is None:
                missing.append(f"{leg.label} {_iso(start)}")
                continue
            used.append(LegValue(leg.point_direction, chosen.indicator, chosen.value_mwh_h, chosen.published_utc))
        if len(used) == len(points.legs):
            hours.append(HourlySendout(start, start + pd.Timedelta(hours=1), sum(v.mwh_h for v in used), tuple(used)))
    return hours, missing


def _shown(missing: Sequence[str]) -> str:
    return ", ".join(missing[:4]) + (f" … (+{len(missing) - 4})" if len(missing) > 4 else "")


def build_profile(terminal_id: str, rows: Iterable[Mapping[str, Any]], *, now: pd.Timestamp,
                  fetched_at: pd.Timestamp | None = None, spec: EntsogSpec = SPEC) -> SendoutProfile:
    """Raw ``operationalData`` rows of a terminal → send-out profile over the horizon (pure, offline).

    Raises:
        EntsogUnmappedTerminalError: terminal without mapping.
        EntsogCoverageError: a leg lacks a value for a period of the horizon.
        EntsogDataError: any other contract violation.
    """
    points, best = _latest_rows(terminal_id, rows, now, spec)
    hours, missing = _terminal_hours(points, best, horizon_periods(now, spec), spec)
    if missing:
        raise EntsogCoverageError(f"{terminal_id}: keine (Re-)Nominierung für {len(missing)} Leg-Stunde(n) des "
                                  f"{spec.horizon_hours}-h-Horizonts ab {_iso(now)}: {_shown(missing)} - Send-out "
                                  "unbekannt (fail-closed).")
    return SendoutProfile(terminal_id, now, now + pd.Timedelta(hours=spec.horizon_hours), tuple(hours),
                          now if fetched_at is None else fetched_at, spec.version)


def build_baseline(terminal_id: str, rows: Iterable[Mapping[str, Any]], *, now: pd.Timestamp,
                   fetched_at: pd.Timestamp | None = None, spec: EntsogSpec = SPEC,
                   anchor: pd.Timestamp | None = None) -> BaselineProfile:
    """Raw ``operationalData`` rows of a terminal → nominated send-out over the ``baseline_hours`` complete periods
    before the running hour of ``now`` - or of ``anchor`` (anchored baseline, values as known at ``now``) - (pure,
    offline; same value choice and contract as :func:`build_profile`).

    Raises:
        EntsogAnchorError: naive anchor or anchor after ``now``.
        EntsogUnmappedTerminalError: terminal without mapping.
        EntsogCoverageError: a leg lacks a value for a period of the baseline window (baseline unknown).
        EntsogDataError: any other contract violation.
    """
    reference = baseline_reference(now, anchor)
    points, best = _latest_rows(terminal_id, rows, now, spec)
    periods = baseline_periods(reference, spec)
    end = periods[-1] + pd.Timedelta(hours=1)
    hours, missing = _terminal_hours(points, best, periods, spec)
    if missing:
        anchored = "" if anchor is None else f" vor Anker {_iso(reference)}"
        raise EntsogCoverageError(f"{terminal_id}: keine (Re-)Nominierung für {len(missing)} Leg-Stunde(n) der "
                                  f"{spec.baseline_hours}-h-Basis{anchored} [{_iso(periods[0])}, {_iso(end)}): "
                                  f"{_shown(missing)} - Basis unbekannt (fail-closed).")
    return BaselineProfile(terminal_id, now, periods[0], end, tuple(hours), now if fetched_at is None else fetched_at,
                           spec.version, None if anchor is None else reference)


# ---------------------------------------------------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _CacheEntry:
    fetched_at: pd.Timestamp
    first_gas_day: pd.Timestamp
    last_gas_day: pd.Timestamp
    rows: list[dict[str, Any]]


class EntsogClient:
    """Live reader of terminal send-out nominations (see module docstring).

    Args:
        spec: frozen specification (default ``SPEC``).
        getter: HTTP transport ``(url, params, headers) → (status, body)``; injectable for tests.
        sleeper: back-off sleep (injectable).
        clock: decision clock (tz-aware UTC); the horizon starts here.
        cache_ttl_s: answers are reused for this long per terminal (the engine scans every few minutes; renominations
            change at most hourly). 0 disables the cache.
        attempts / backoff_s: retries on timeouts, connection errors, 429 and 5xx (back-off · 2^k).
        snapshot_dir: append every raw answer used to ``<dir>/<UTC day>.jsonl`` (None = off).
    """

    def __init__(self, *, spec: EntsogSpec = SPEC, getter: Getter = _requests_get, sleeper: Sleeper = time.sleep,
                 clock: Callable[[], pd.Timestamp] = utc_now, cache_ttl_s: float = 300.0, attempts: int = 4,
                 backoff_s: float = 2.0, snapshot_dir: Path | None = None) -> None:
        if attempts < 1 or cache_ttl_s < 0 or backoff_s < 0:
            raise ValueError("attempts ≥ 1, cache_ttl_s ≥ 0, backoff_s ≥ 0 verlangt.")
        self.spec = spec
        self._getter = getter
        self._sleeper = sleeper
        self._clock = clock
        self.cache_ttl_s = cache_ttl_s
        self.attempts = attempts
        self.backoff_s = backoff_s
        self.snapshot_dir = snapshot_dir
        self._cache: dict[str, _CacheEntry] = {}
        self.requests_made = 0
        self.last_profile: SendoutProfile | None = None
        self.last_baseline: BaselineProfile | None = None

    # -- transport -------------------------------------------------------------------------------------------------
    def _fetch(self, params: Mapping[str, Any], label: str) -> list[dict[str, Any]]:
        """Rows of one request (HTTP 404 "No result found" = no rows).

        Raises:
            EntsogFetchError: non-retryable status or retries exhausted.
            EntsogDataError: answer is not the expected JSON.
        """
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        last_error = ""
        for attempt in range(1, self.attempts + 1):
            self.requests_made += 1
            try:
                status, body = self._getter(self.spec.api_url, params, headers)
            except (requests.Timeout, requests.ConnectionError) as exc:
                status, body, last_error = -1, b"", f"{type(exc).__name__}: {exc}"
            if status == 200:
                rows = _payload(body).get("operationalData")
                if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
                    raise EntsogDataError(f"{label}: 'operationalData' fehlt oder ist keine Liste von Objekten.")
                return cast(list[dict[str, Any]], rows)
            if status == 404:
                try:
                    message = str(_payload(body).get("message", ""))
                except EntsogDataError:
                    message = ""
                if message.strip().lower() == NO_RESULT_MESSAGE:
                    return []
                raise EntsogFetchError(f"{label}: HTTP 404 ({message or 'ohne Meldung'}) - URL/Parameter prüfen.")
            if status >= 0:
                last_error = f"HTTP {status}"
                if status != 429 and status < 500:
                    raise EntsogFetchError(f"{label}: {last_error} (nicht wiederholbar).")
            if attempt < self.attempts:
                wait = self.backoff_s * 2 ** (attempt - 1)
                logger.warning("⚠️  ENTSOG %s: %s - Versuch %d/%d, warte %.1f s", label, last_error, attempt,
                               self.attempts, wait)
                self._sleeper(wait)
        raise EntsogFetchError(f"{label}: {last_error} nach {self.attempts} Versuchen.")

    def _snapshot(self, terminal_id: str, params: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
                  fetched_at: pd.Timestamp) -> None:
        """Append the raw answer (vintage record); a failed write is logged, never raised."""
        if self.snapshot_dir is None:
            return
        record = {"fetched_at_utc": _iso(fetched_at), "terminal_id": terminal_id, "spec_version": self.spec.version,
                  "params": dict(params), "rows": [{k: r.get(k) for k in SNAPSHOT_FIELDS} for r in rows]}
        path = self.snapshot_dir / f"{fetched_at:%Y-%m-%d}.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            logger.error("❌ ENTSOG-Snapshot %s nicht schreibbar: %s - Vintage dieser Abfrage geht verloren.", path, exc)

    def _rows(self, points: TerminalPoints, now: pd.Timestamp, *,
              anchor: pd.Timestamp | None = None) -> tuple[list[dict[str, Any]], pd.Timestamp]:
        first, last = request_window(now, self.spec, anchor=anchor)        # baseline start … horizon end
        cache_key = ",".join(leg.point_direction for leg in points.legs)      # DE_WHV1 / DE_WHV2 share one point
        entry = self._cache.get(cache_key)
        if entry is not None and self.cache_ttl_s > 0 and entry.first_gas_day <= first and entry.last_gas_day >= last \
                and pd.Timedelta(0) <= now - entry.fetched_at < pd.Timedelta(seconds=self.cache_ttl_s):
            return entry.rows, entry.fetched_at
        params = request_params(points.legs, first, last, self.spec)
        rows = self._fetch(params, points.terminal_id)
        self._snapshot(points.terminal_id, params, rows, now)
        self._cache[cache_key] = _CacheEntry(now, first, last, rows)
        return rows, now

    # -- public ----------------------------------------------------------------------------------------------------
    def get_sendout_profile(self, terminal_code: str) -> SendoutProfile:
        """Hourly nominated send-out of a terminal over the next ``horizon_hours`` (as of the client clock).

        Raises:
            EntsogUnmappedTerminalError: no frozen mapping for the terminal.
            EntsogCoverageError: a leg lacks a value for a period of the horizon (send-out unknown).
            EntsogFetchError: transport failure.
            EntsogDataError: contract violation.
        """
        points = self.spec.points_for(terminal_code)
        now = _utc(self._clock(), "clock")
        rows, fetched_at = self._rows(points, now)
        profile = build_profile(terminal_code, rows, now=now, fetched_at=fetched_at, spec=self.spec)
        self.last_profile = profile
        logger.debug("%s", profile.describe())
        return profile

    def get_latest_terminal_sendout(self, terminal_code: str) -> float:
        """Nominated send-out of the terminal in MWh/h for the next 6 hours: the **maximum** hourly value (Σ legs,
        latest renomination per hour) - fail-closed for a "still below threshold" test.

        Raises:
            EntsogError: see :meth:`get_sendout_profile` - never 0.0 for an unknown send-out.
        """
        return self.get_sendout_profile(terminal_code).max_mwh_h

    def get_baseline_profile(self, terminal_code: str, *, anchor: pd.Timestamp | None = None) -> BaselineProfile:
        """Hourly nominated send-out of a terminal over the ``baseline_hours`` before the running hour (as of the client
        clock) - or, with ``anchor``, before the running hour of the anchor ([⌊A⌋ − 24 h, ⌊A⌋), values as known at the
        clock) - from the same cached answer as :meth:`get_sendout_profile`.

        Raises:
            EntsogUnmappedTerminalError: no frozen mapping for the terminal.
            EntsogAnchorError: naive anchor or anchor after the clock (checked before any request).
            EntsogCoverageError: a leg lacks a value for a period of the baseline window (baseline unknown).
            EntsogFetchError: transport failure.
            EntsogDataError: contract violation.
        """
        points = self.spec.points_for(terminal_code)
        now = _utc(self._clock(), "clock")
        baseline_reference(now, anchor)                                     # refuse a bad anchor before any request
        rows, fetched_at = self._rows(points, now, anchor=anchor)
        baseline = build_baseline(terminal_code, rows, now=now, fetched_at=fetched_at, spec=self.spec, anchor=anchor)
        self.last_baseline = baseline
        logger.debug("%s", baseline.describe())
        return baseline

    def get_terminal_baseline_24h(self, terminal_code: str, *, anchor: pd.Timestamp | None = None) -> float:
        """Average hourly nominated send-out of the terminal over 24 hours in MWh/h: the **mean** of the 24 complete
        hourly periods [⌊τ⌋ − 24 h, ⌊τ⌋) - or, anchored, [⌊A⌋ − 24 h, ⌊A⌋) with A = ``anchor`` (Σ legs, latest
        renomination per hour) - the reference level of the relative trigger (Nom_Increase = Nom_Next_6h −
        Baseline_24h; event engine v2.1 trailing, v2.3 anchored at the berth arrival).

        Raises:
            EntsogError: see :meth:`get_baseline_profile` - never a mean over an incomplete window, never 0.0 for an
                unknown baseline, never a window ending after the decision time.
        """
        return self.get_baseline_profile(terminal_code, anchor=anchor).mean_mwh_h


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ENTSOG LNG terminal send-out nominations (next 6 hours, 24 h "
                                                 "baseline).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--terminal", choices=SPEC.terminal_ids)
    mode.add_argument("--all", action="store_true", help="every mapped terminal")
    mode.add_argument("--verify-spec", action="store_true", help=f"exit {EXIT_SPEC} if the freeze is broken")
    parser.add_argument("--snapshot", action="store_true", help=f"append the raw answers to {SNAPSHOT_DIR}")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.verify_spec:
        problems = verify_spec()
        for problem in problems:
            print(f"❌ {problem}")
        if not problems:
            print(f"✅ {SPEC.version} intakt ({SPEC.sha256()[:12]}…)")
        return EXIT_SPEC if problems else EXIT_OK
    client = EntsogClient(snapshot_dir=SNAPSHOT_DIR if args.snapshot else None)
    failed = 0
    for terminal_id in (SPEC.terminal_ids if args.all else (args.terminal,)):
        try:
            profile = client.get_sendout_profile(terminal_id)
        except EntsogError as exc:
            failed += 1
            print(f"⛔ {terminal_id}: {type(exc).__name__}: {exc}")
            continue
        print(f"✅ {profile.describe()}")
        for hour in profile.hours:
            legs = " + ".join(f"{v.mwh_h:,.0f} ({v.indicator[:5]}.)" for v in hour.legs)
            print(f"   {_iso(hour.period_start_utc)}  {hour.mwh_h:>10,.0f} MWh/h  = {legs}")
        try:
            baseline = client.get_baseline_profile(terminal_id)
        except EntsogError as exc:
            print(f"   ⛔ Basis: {type(exc).__name__}: {exc}")
            continue
        print(f"   {baseline.describe()} → Δ max 6 h − Basis = {profile.max_mwh_h - baseline.mean_mwh_h:+,.0f} MWh/h")
    return EXIT_DATA if failed and not args.all else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
