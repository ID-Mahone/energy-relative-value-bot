"""REMIT latency detector: ENTSO-E TP (secondary) vs. the primary IIP disclosure (Nord Pool UMM, EEX Transparency).

Alt-data module 4, branch ``feature/eex-direct-remit``. **Measurement of publication channels only** - no price, no
return, no signal. It answers *how much later* the TP stamp of an outage message is than the first public appearance of
the same content on the primary inside information platform, and it feeds primary messages through the frozen
exposure mapper (victim / beneficiary hypotheses as of the primary stamp). A study that trades on the gap is a new,
separately registered trial (N ≥ 8, forward test - paper §6.2).

Matching (frozen in ``SPEC``; one row per TP message)
----------------------------------------------------
1. **Unit:** the TP generation-unit EIC equals the primary generation-unit EIC (``unit_match = generation_unit``);
   only if no such candidate exists, the TP production-unit EIC equals a primary *production-unit-level* entry (or a
   primary entry when the TP names no generation unit) → ``production_unit``. A primary entry for a *different*
   generation unit of the same production unit never matches (Vuosaari B4/B5/B6 share one production unit).
2. **Window:** primary publication in ``[τ_TP − lookback, τ_TP + lead]``; business type (A54/A53) and status class
   (active vs. cancelled/withdrawn/dismissed) must agree.
3. **Content level** (best level wins): ``exact`` - outage start and end within ``time_tolerance_s`` and the
   available-MW profile *or* the unavailable-MW profile equal within ``max(mw_tolerance_abs, mw_tolerance_rel · MW)``
   on every profile segment (installed capacities differ between the registers, see ``content_level``);
   ``start_peak`` - same start and same peak (unavailable) or trough (available) MW; ``overlap`` - the outage windows
   overlap (weak, never summarised).
4. **Which version:** per primary message, the latest version at the best level published no later than
   ``τ_TP + lead``, then back through the *uninterrupted* run of earlier versions at the same level → the earliest
   version from which this content has been public without interruption. A missing version number stops the walk
   (``version_gap``; conservative: later stamp, smaller latency). Across messages the earliest wins
   (``multiple_primary_messages`` flagged).

Latency definitions
-------------------
* ``delta_latency_s = timestamp_published(TP revision) − publication_timestamp_primary(matched version)`` - the
  mission's Delta_Latenz: how long the *same content* was public on the IIP before the TP stamp. Negative values
  (TP first) are kept and flagged ``tp_first``. TP stamps have 1 s resolution (``within_tp_resolution`` if |Δ| ≤ 1 s).
* ``delta_first_disclosure_s = timestamp_published(TP) − first publication (version 1) of the matched message`` - how
  long the outage was public *in any form* (NaN if version 1 is not in the primary data: ``first_version_unknown``).
* ``delta_fetched_s = fetched_at(TP) − fetched_at(primary)`` - the latency this system can actually exploit; only when
  both sides were measured live (TP poller log and a live primary channel), else NaN.

Caveats built in
----------------
* TP stamps before ``tp_credible_from_utc`` (2025-11-11, remit-event-v1) are batch re-stamps (§4o): such rows keep
  their match but ``tp_stamp_credible = False`` and are excluded from ``latency_summary``.
* The TP backfill serves only the *latest* revision of each outage (§4o). A late TP revision that re-publishes content
  the IIP showed hours earlier is measured as a long latency of that revision; the subset ``tp_revision == 1`` and
  ``delta_first_disclosure_s`` are reported separately. Only the live TP poller log is a complete revision history.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.data import eex_direct_remit_client as primary
from src.data.eex_direct_remit_client import (
    CHANNEL_EEX_DATASOURCE,
    CHANNEL_NORDPOOL_API,
    CHANNEL_NORDPOOL_RSS,
    CHANNEL_NORDPOOL_VERSION,
    LEVEL_GENERATION_UNIT,
    LEVEL_PRODUCTION_UNIT,
    LEVEL_UNIT,
    PrimaryUmmMessage,
    PrimaryUnit,
    to_umm_events,
)
from src.data.remit_umm_scraper import UmmEvent, read_events_jsonl
from src.features import event_metrics as em
from src.features import exposure_mapper as xm

logger = logging.getLogger(__name__)

LEVEL_EXACT: Final[str] = "exact"
LEVEL_START_PEAK: Final[str] = "start_peak"
LEVEL_OVERLAP: Final[str] = "overlap"
LEVEL_NONE: Final[str] = "none"

UNIT_MATCH_GU: Final[str] = "generation_unit"
UNIT_MATCH_PU: Final[str] = "production_unit"

REASON_NO_UNIT: Final[str] = "no_unit_in_primary"
REASON_NO_WINDOW: Final[str] = "no_candidate_in_window"
REASON_TYPE_STATUS: Final[str] = "type_or_status_mismatch"
REASON_CONTENT: Final[str] = "content_mismatch"

FLAG_TP_FIRST: Final[str] = "tp_first"
FLAG_MULTIPLE: Final[str] = "multiple_primary_messages"
FLAG_VERSION_GAP: Final[str] = "version_gap"
FLAG_FIRST_UNKNOWN: Final[str] = "first_version_unknown"
FLAG_NOT_CREDIBLE: Final[str] = "tp_stamp_not_credible"
FLAG_RESOLUTION: Final[str] = "within_tp_resolution"

# Hashes this specification was frozen against (fail-closed if a dependency changes).
FROZEN_CLIENT_SPEC_SHA256: Final[str] = "ef0ce36026e94552df1c4275e9fa4cbaad4b6897caf02a459e69caabf8c46ea0"
FROZEN_EXPOSURE_SPEC_SHA256: Final[str] = "7c05f3a26e41585faa54134b375ac12aaa95867bd0c3d4dc27c8b38e2b02b441"


@dataclass(frozen=True, slots=True)
class LatencySpec:
    """Matching rules and latency definitions (module docstring) - hashed and pinned in the tests."""

    version: str = "remit-latency-v1-2026-10-01"
    client_spec_version: str = "primary-remit-v1-2026-10-01"
    client_spec_sha256: str = FROZEN_CLIENT_SPEC_SHA256
    exposure_spec_version: str = "exposure-v1-2026-09-30"
    exposure_spec_sha256: str = FROZEN_EXPOSURE_SPEC_SHA256
    delta_latency: str = "timestamp_published(TP revision) - publication_timestamp_primary(matched version)"
    delta_first_disclosure: str = "timestamp_published(TP revision) - publication of version 1 of the matched message"
    delta_fetched: str = "fetched_at(TP) - fetched_at(primary), only if both were measured live"
    unit_match_order: tuple[str, ...] = (UNIT_MATCH_GU, UNIT_MATCH_PU)
    match_levels: tuple[str, ...] = (LEVEL_EXACT, LEVEL_START_PEAK, LEVEL_OVERLAP)
    profile_rule: str = "exact: same start and end and (available-MW profile equal or unavailable-MW profile equal)"
    peak_rule: str = "start_peak: same start and (peak unavailable MW equal or trough available MW equal)"
    summary_levels: tuple[str, ...] = (LEVEL_EXACT,)
    time_tolerance_s: float = 60.0
    mw_tolerance_abs: float = 1.0
    mw_tolerance_rel: float = 0.005
    lookback_days: float = 30.0
    lead_days: float = 1.0
    version_selection: str = "earliest version of the uninterrupted run at the best level ending at the latest one <= tau_TP + lead"
    tp_credible_from_utc: str = "2025-11-11T00:00:00+00:00"
    tp_stamp_resolution_s: float = 1.0
    live_primary_channels: tuple[str, ...] = (CHANNEL_NORDPOOL_API, CHANNEL_NORDPOOL_RSS, CHANNEL_NORDPOOL_VERSION,
                                              CHANNEL_EEX_DATASOURCE)
    summary_quantiles: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
    summary_thresholds_s: tuple[float, ...] = (60.0, 900.0, 3600.0)

    def __post_init__(self) -> None:
        if set(self.summary_levels) - set(self.match_levels) or LEVEL_OVERLAP in self.summary_levels:
            raise ValueError("summary_levels: nur exact/start_peak zulässig.")
        if not (self.time_tolerance_s >= 0 and self.mw_tolerance_abs >= 0 and self.mw_tolerance_rel >= 0):
            raise ValueError("Toleranzen müssen ≥ 0 sein.")
        if not (self.lookback_days > 0 and self.lead_days >= 0):
            raise ValueError("lookback_days > 0, lead_days ≥ 0.")

    def sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def credible_from(self) -> pd.Timestamp:
        return pd.Timestamp(self.tp_credible_from_utc).tz_convert("UTC")


SPEC: Final[LatencySpec] = LatencySpec()


class LatencySpecError(ValueError):
    """A dependency (client specification, exposure mapper) differs from the one this specification was frozen with."""


def check_dependencies(spec: LatencySpec = SPEC) -> None:
    """Fail closed if the client or the exposure-mapper specification changed.

    Raises:
        LatencySpecError: hash or version mismatch.
    """
    if primary.SPEC.version != spec.client_spec_version or primary.SPEC.sha256() != spec.client_spec_sha256:
        raise LatencySpecError(f"Client-Spezifikation {primary.SPEC.version} ({primary.SPEC.sha256()[:12]}…) ≠ "
                               f"{spec.client_spec_version} ({spec.client_spec_sha256[:12]}…).")
    if xm.SPEC.version != spec.exposure_spec_version or xm.SPEC.sha256() != spec.exposure_spec_sha256:
        raise LatencySpecError(f"Mapper-Spezifikation {xm.SPEC.version} ≠ {spec.exposure_spec_version}.")


# ---------------------------------------------------------------------------------------------------------------------
# Content comparison
# ---------------------------------------------------------------------------------------------------------------------
Profile = tuple[tuple[pd.Timestamp, pd.Timestamp, float], ...]


def tp_available_profile(event: UmmEvent) -> Profile:
    """Available MW per interval of a TP message (the quantity the TP document publishes)."""
    return tuple((i.start_utc, i.end_utc, i.available_mw) for i in event.availability)


def tp_unavailable_profile(event: UmmEvent) -> Profile | None:
    """Unavailable MW per interval of a TP message (``nominalP − available``; ``None`` without ``nominalP``)."""
    if math.isnan(event.nominal_mw):
        return None
    return tuple((i.start_utc, i.end_utc, max(0.0, event.nominal_mw - i.available_mw)) for i in event.availability)


def primary_available_profile(unit: PrimaryUnit) -> Profile:
    return tuple((p.start_utc, p.end_utc, p.available_mw) for p in unit.periods)


def primary_unavailable_profile(unit: PrimaryUnit) -> Profile:
    return tuple((p.start_utc, p.end_utc, p.unavailable_mw) for p in unit.periods)


def _value_at(profile: Profile, t: pd.Timestamp) -> float | None:
    for start, end, mw in profile:
        if start <= t < end:
            return mw
    return None  # not covered by the profile


def _mw_equal(a: float, b: float, spec: LatencySpec) -> bool:
    return abs(a - b) <= max(spec.mw_tolerance_abs, spec.mw_tolerance_rel * max(abs(a), abs(b)))


def profiles_equal(a: Profile, b: Profile, spec: LatencySpec = SPEC) -> bool:
    """Equal MW on every segment of the union of both profiles' breakpoints (a segment covered by only one profile is a
    difference).

    Segments no longer than ``2 · time_tolerance_s`` are skipped (breakpoints that differ by seconds or one minute, e.g.
    04:29 vs. 04:30 or 23:59:59 vs. 00:00:00, never decide); each remaining segment is compared at its midpoint.
    """
    if not a or not b:
        return False
    points = sorted({t for s, e, _ in (*a, *b) for t in (s, e)})
    min_len = pd.Timedelta(seconds=2 * spec.time_tolerance_s)
    for lo, hi in zip(points[:-1], points[1:], strict=True):
        if hi - lo <= min_len:
            continue
        mid = lo + (hi - lo) / 2
        va, vb = _value_at(a, mid), _value_at(b, mid)
        if va is None and vb is None:
            continue
        if va is None or vb is None or not _mw_equal(va, vb, spec):
            return False
    return True


def content_level(event: UmmEvent, unit: PrimaryUnit, spec: LatencySpec = SPEC) -> str:
    """Best content level of a primary unit-version against a TP message (``exact`` > ``start_peak`` > ``overlap``).

    Installed capacities differ between the registers (TP ``nominalP`` of a generation unit vs. IIP installed capacity
    of the production unit, net vs. gross: Combigolfe 425 vs. 444 MW, Flémalle 890 vs. 870 MW - observed 2026-10-01),
    while both publish the *available* capacity natively. Content is therefore equal if the available profile **or**
    the unavailable profile agrees (``profile_rule`` in ``SPEC``); peaks likewise (peak unavailable or trough available).
    """
    tol = pd.Timedelta(seconds=spec.time_tolerance_s)
    same_start = abs(event.outage_start_utc - unit.outage_start_utc) <= tol
    same_end = abs(event.outage_end_utc - unit.outage_end_utc) <= tol
    if same_start and same_end:
        if profiles_equal(tp_available_profile(event), primary_available_profile(unit), spec):
            return LEVEL_EXACT
        tp_unavailable = tp_unavailable_profile(event)
        if tp_unavailable is not None and profiles_equal(tp_unavailable, primary_unavailable_profile(unit), spec):
            return LEVEL_EXACT
    if same_start and event.availability:
        trough_tp = min(i.available_mw for i in event.availability)
        trough_primary = min(p.available_mw for p in unit.periods)
        peak_equal = not math.isnan(event.capacity_unavailable_mw) and _mw_equal(
            event.capacity_unavailable_mw, unit.peak_unavailable_mw, spec)
        if peak_equal or _mw_equal(trough_tp, trough_primary, spec):
            return LEVEL_START_PEAK
    if event.outage_start_utc < unit.outage_end_utc and unit.outage_start_utc < event.outage_end_utc:
        return LEVEL_OVERLAP
    return LEVEL_NONE


# ---------------------------------------------------------------------------------------------------------------------
# Primary index
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class UnitVersion:
    """One unit of one primary message version."""

    message: PrimaryUmmMessage
    unit: PrimaryUnit

    @property
    def published(self) -> pd.Timestamp:
        return self.message.publication_timestamp_primary

    @property
    def umm_outage_key(self) -> str:
        """``outage_key`` of the ``UmmEvent`` (message × unit, shared by all versions)."""
        return f"{self.message.key}/{self.unit.series_key}"

    @property
    def umm_event_id(self) -> str:
        """Id of the ``UmmEvent`` this unit-version becomes in ``to_umm_events`` (join key to the hypotheses)."""
        return f"{self.umm_outage_key}@{self.message.version}"


@dataclass(slots=True)
class PrimaryIndex:
    """Unit-versions by generation-unit EIC and by production-unit EIC, plus version-1 stamps per message."""

    by_gu: dict[str, list[UnitVersion]]
    by_pu: dict[str, list[UnitVersion]]
    first_publication: dict[str, pd.Timestamp]
    versions: dict[tuple[str, str], dict[int, UnitVersion]]

    @classmethod
    def build(cls, messages: Iterable[PrimaryUmmMessage]) -> PrimaryIndex:
        by_gu: dict[str, list[UnitVersion]] = defaultdict(list)
        by_pu: dict[str, list[UnitVersion]] = defaultdict(list)
        first: dict[str, pd.Timestamp] = {}
        versions: dict[tuple[str, str], dict[int, UnitVersion]] = defaultdict(dict)
        seen: set[str] = set()
        for message in messages:
            if message.event_id in seen:
                continue
            seen.add(message.event_id)
            if message.version == 1:
                first[message.key] = message.publication_timestamp_primary
            elif message.first_publication_timestamp_primary is not None and message.key not in first:
                first[message.key] = message.first_publication_timestamp_primary
            for unit in message.units:
                uv = UnitVersion(message, unit)
                versions[(message.key, unit.series_key)][message.version] = uv
                if unit.unit_level in (LEVEL_GENERATION_UNIT, LEVEL_UNIT) and unit.eic is not None:
                    by_gu[unit.eic].append(uv)
                if unit.unit_level == LEVEL_UNIT and unit.eic is not None:
                    by_pu[unit.eic].append(uv)  # EEX: the level is not stated - the EIC may be a production unit
                if unit.production_unit_eic is not None:
                    by_pu[unit.production_unit_eic].append(uv)
        return cls(dict(by_gu), dict(by_pu), first, dict(versions))

    def candidates(self, event: UmmEvent) -> tuple[str | None, list[UnitVersion]]:
        """(unit-match level, unit-versions) for a TP message - generation unit first."""
        if event.unit_eic is not None and event.unit_eic in self.by_gu:
            return UNIT_MATCH_GU, list(self.by_gu[event.unit_eic])
        pu = event.production_unit_eic
        if pu is not None and pu in self.by_pu:
            out = [uv for uv in self.by_pu[pu]
                   if uv.unit.unit_level in (LEVEL_PRODUCTION_UNIT, LEVEL_UNIT) or event.unit_eic is None]
            if out:
                return UNIT_MATCH_PU, out
        return None, []


# ---------------------------------------------------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------------------------------------------------
LATENCY_COLUMNS: Final[tuple[str, ...]] = (
    "tp_event_id", "tp_outage_key", "tp_revision", "tp_published_utc", "tp_fetched_utc", "tp_stamp_credible",
    "tp_unit_eic", "tp_production_unit_eic", "tp_unit_name", "bidding_zone", "plant_type", "business_type",
    "tp_event_status", "tp_capacity_mw", "match_level", "unit_match", "reason", "primary_source", "primary_channel",
    "primary_event_id", "primary_outage_key", "primary_message_id", "primary_version", "primary_published_utc",
    "primary_first_published_utc", "primary_fetched_utc", "primary_publisher", "n_primary_messages",
    "delta_latency_s", "delta_first_disclosure_s", "delta_fetched_s", "flags",
)


def _status_class_removed(event: UmmEvent) -> bool:
    return event.event_status.removes_outage


def _select(event: UmmEvent, cands: Sequence[UnitVersion], index: PrimaryIndex,
            spec: LatencySpec) -> tuple[str, str | None, UnitVersion | None, int, list[str]]:
    """(level, reason, chosen unit-version, number of messages at the best level, flags)."""
    tau = event.timestamp_published
    lo = tau - pd.Timedelta(days=spec.lookback_days)
    hi = tau + pd.Timedelta(days=spec.lead_days)
    in_window = [uv for uv in cands if lo <= uv.published <= hi]
    if not in_window:
        return LEVEL_NONE, REASON_NO_WINDOW, None, 0, []
    typed = [uv for uv in in_window
             if (event.business_type is None or uv.message.business_type is None
                 or event.business_type == uv.message.business_type)
             and _status_class_removed(event) == uv.message.removes_outage]
    if not typed:
        return LEVEL_NONE, REASON_TYPE_STATUS, None, 0, []
    levels = {uv.umm_event_id: content_level(event, uv.unit, spec) for uv in typed}
    best = next((lvl for lvl in spec.match_levels if lvl in levels.values()), None)
    if best is None:
        return LEVEL_NONE, REASON_CONTENT, None, 0, []
    flags: list[str] = []
    picks: list[UnitVersion] = []
    by_series: dict[tuple[str, str], list[UnitVersion]] = defaultdict(list)
    for uv in typed:
        if levels[uv.umm_event_id] == best:
            by_series[(uv.message.key, uv.unit.series_key)].append(uv)
    for series_key, hits in by_series.items():
        anchor = max(hits, key=lambda uv: uv.message.version)
        chain = index.versions[series_key]
        version = anchor.message.version
        pick = anchor
        while version > 1:
            previous = chain.get(version - 1)
            if previous is None:
                flags.append(FLAG_VERSION_GAP)
                break
            if not (lo <= previous.published <= hi) or previous.message.removes_outage != anchor.message.removes_outage \
                    or content_level(event, previous.unit, spec) != best:
                break
            pick, version = previous, version - 1
        picks.append(pick)
    chosen = min(picks, key=lambda uv: (uv.published, uv.umm_event_id))
    if len({uv.message.key for uv in picks}) > 1:
        flags.append(FLAG_MULTIPLE)
    return best, None, chosen, len({uv.message.key for uv in picks}), flags


def match_tp_to_primary(tp_events: Iterable[UmmEvent], messages: Iterable[PrimaryUmmMessage], *,
                        spec: LatencySpec = SPEC, tp_fetched_is_live: bool = False) -> pd.DataFrame:
    """One row per TP message (``LATENCY_COLUMNS``): the matched primary version and the latencies.

    Args:
        tp_events: TP messages (``remit_umm_scraper`` live log or backfill).
        messages: primary message versions (live log and/or Nord Pool backfill).
        tp_fetched_is_live: True only for the TP *poller* log; backfills carry a download time in ``fetched_at_utc``.

    Raises:
        LatencySpecError: a dependency specification changed.
    """
    check_dependencies(spec)
    index = PrimaryIndex.build(messages)
    rows: list[dict[str, Any]] = []
    credible_from = spec.credible_from
    for event in tp_events:
        unit_match, cands = index.candidates(event)
        flags: list[str] = []
        credible = event.timestamp_published >= credible_from
        if not credible:
            flags.append(FLAG_NOT_CREDIBLE)
        row: dict[str, Any] = {
            "tp_event_id": event.event_id, "tp_outage_key": event.outage_key, "tp_revision": event.revision_number,
            "tp_published_utc": event.timestamp_published, "tp_fetched_utc": event.fetched_at_utc,
            "tp_stamp_credible": credible, "tp_unit_eic": event.unit_eic,
            "tp_production_unit_eic": event.production_unit_eic, "tp_unit_name": event.unit_name,
            "bidding_zone": event.bidding_zone, "plant_type": event.plant_type, "business_type": event.business_type,
            "tp_event_status": event.event_status.value, "tp_capacity_mw": event.capacity_unavailable_mw,
            "unit_match": unit_match, "primary_source": None, "primary_channel": None, "primary_event_id": None,
            "primary_outage_key": None, "primary_message_id": None, "primary_version": np.nan, "primary_published_utc": pd.NaT,
            "primary_first_published_utc": pd.NaT, "primary_fetched_utc": pd.NaT, "primary_publisher": None,
            "n_primary_messages": 0, "delta_latency_s": np.nan, "delta_first_disclosure_s": np.nan,
            "delta_fetched_s": np.nan,
        }
        if unit_match is None:
            rows.append({**row, "match_level": LEVEL_NONE, "reason": REASON_NO_UNIT, "flags": "|".join(flags)})
            continue
        level, reason, chosen, n_messages, more = _select(event, cands, index, spec)
        flags.extend(more)
        if chosen is None:
            rows.append({**row, "match_level": level, "reason": reason, "flags": "|".join(dict.fromkeys(flags))})
            continue
        m = chosen.message
        delta = (event.timestamp_published - m.publication_timestamp_primary).total_seconds()
        first = index.first_publication.get(m.key)
        if first is None:
            flags.append(FLAG_FIRST_UNKNOWN)
        if delta < 0:
            flags.append(FLAG_TP_FIRST)
        if abs(delta) <= spec.tp_stamp_resolution_s:
            flags.append(FLAG_RESOLUTION)
        fetched_delta = np.nan
        if tp_fetched_is_live and event.fetched_at_utc is not None and m.fetched_at_utc is not None \
                and m.channel in spec.live_primary_channels:
            fetched_delta = (event.fetched_at_utc - m.fetched_at_utc).total_seconds()
        rows.append({
            **row, "match_level": level, "reason": None, "primary_source": m.source, "primary_channel": m.channel,
            "primary_event_id": chosen.umm_event_id, "primary_outage_key": chosen.umm_outage_key,
            "primary_message_id": m.message_id,
            "primary_version": m.version, "primary_published_utc": m.publication_timestamp_primary,
            "primary_first_published_utc": pd.NaT if first is None else first,
            "primary_fetched_utc": pd.NaT if m.fetched_at_utc is None else m.fetched_at_utc,
            "primary_publisher": m.publisher_name, "n_primary_messages": n_messages, "delta_latency_s": delta,
            "delta_first_disclosure_s": np.nan if first is None else (event.timestamp_published - first).total_seconds(),
            "delta_fetched_s": fetched_delta, "flags": "|".join(dict.fromkeys(flags)),
        })
    frame = pd.DataFrame(rows, columns=list(LATENCY_COLUMNS))
    if frame.empty:
        return frame
    return frame.sort_values(["tp_published_utc", "tp_event_id"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------------------------------
SUMMARY_SUBSETS: Final[tuple[str, ...]] = ("all_revisions", "tp_revision_1")


def _stats(values: pd.Series, first: pd.Series, spec: LatencySpec) -> dict[str, float]:
    v = values.to_numpy(dtype=float)
    out: dict[str, float] = {"n": float(v.size)}
    for q in spec.summary_quantiles:
        out[f"p{int(round(q * 100)):02d}_s"] = float(np.quantile(v, q)) if v.size else math.nan
    out["mean_s"] = float(v.mean()) if v.size else math.nan
    out["share_tp_first"] = float((v < 0).mean()) if v.size else math.nan
    for t in spec.summary_thresholds_s:
        out[f"share_gt_{int(t)}s"] = float((v > t).mean()) if v.size else math.nan
    f = first.dropna().to_numpy(dtype=float)
    out["n_first_disclosure"] = float(f.size)
    out["first_disclosure_p50_s"] = float(np.median(f)) if f.size else math.nan
    return out


def latency_summary(matches: pd.DataFrame, *, by: Sequence[str] = ("primary_source",),
                    spec: LatencySpec = SPEC) -> pd.DataFrame:
    """Distribution of ``delta_latency_s`` over matches at ``spec.summary_levels`` with a credible TP stamp.

    One row per subset (``all_revisions``, ``tp_revision_1``) × group of ``by`` (plus the pooled row ``*``).
    """
    use = matches[matches["match_level"].isin(spec.summary_levels) & matches["tp_stamp_credible"].astype(bool)]
    rows: list[dict[str, Any]] = []
    for subset in SUMMARY_SUBSETS:
        part = use if subset == "all_revisions" else use[use["tp_revision"] == 1]
        groups: list[tuple[tuple[Any, ...], pd.DataFrame]] = [(tuple("*" for _ in by), part)]
        if by:
            groups += [((key,) if not isinstance(key, tuple) else key, g)
                       for key, g in part.groupby(list(by), dropna=False, sort=True)]
        for key, g in groups:
            rows.append({"subset": subset, **dict(zip(by, key, strict=True)),
                         **_stats(g["delta_latency_s"], g["delta_first_disclosure_s"], spec)})
    return pd.DataFrame(rows)


def match_funnel(matches: pd.DataFrame) -> dict[str, int]:
    """Counts per match level and per no-match reason."""
    out = {f"level_{k}": int(v) for k, v in matches["match_level"].value_counts().items()}
    out.update({f"reason_{k}": int(v) for k, v in matches["reason"].dropna().value_counts().items()})
    out["tp_messages"] = int(len(matches))
    out["credible_tp_stamp"] = int(matches["tp_stamp_credible"].astype(bool).sum()) if len(matches) else 0
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Exposure integration (plant registry + frozen mapper, as of the primary stamp)
# ---------------------------------------------------------------------------------------------------------------------
def primary_umm_events(messages: Iterable[PrimaryUmmMessage]) -> list[UmmEvent]:
    """Primary messages as ``UmmEvent`` (one per unit), de-duplicated by event id."""
    out: dict[str, UmmEvent] = {}
    for message in messages:
        for event in to_umm_events(message):
            out.setdefault(event.event_id, event)
    return list(out.values())


def primary_exposure_hypotheses(messages: Iterable[PrimaryUmmMessage], load_reference: em.LoadReference, *,
                                basis: str = "published", spec: LatencySpec = SPEC) -> pd.DataFrame:
    """Victim / beneficiary hypotheses of primary messages via ``grid_shock_frame`` → ``map_grid_shocks``.

    ``basis="published"`` dates every hypothesis at the IIP stamp (research on the backfill); ``"fetched"`` at the
    measured arrival (live). ΔMW = this version minus the latest earlier version of the same message *in the data* known
    at τ (version 1 against 0) - a later version without its predecessor maps nothing (``shock_not_positive``).

    Raises:
        LatencySpecError: a dependency specification changed.
        ExposureMapperError: registry mismatch.
    """
    check_dependencies(spec)
    items = list(messages)
    events = primary_umm_events(items)
    if not events:
        return pd.DataFrame(columns=[*xm.HYPOTHESIS_COLUMNS, "primary_source", "primary_message_id",
                                     "primary_version", "publication_timestamp_primary",
                                     "first_publication_timestamp_primary", "fetched_at_utc"])
    shocks = em.grid_shock_frame(events, load_reference, basis=basis)
    frame = xm.map_grid_shocks(events, shocks, basis=basis)
    by_event: Mapping[str, UmmEvent] = {e.event_id: e for e in events}
    by_key: dict[str, PrimaryUmmMessage] = {m.key: m for m in items}
    firsts = PrimaryIndex.build(items).first_publication
    meta = []
    for event_id in frame["event_id"]:
        e = by_event[event_id]
        message = by_key[e.document_mrid]
        meta.append({"primary_source": message.source, "primary_message_id": message.message_id,
                     "primary_version": e.revision_number, "publication_timestamp_primary": e.timestamp_published,
                     "first_publication_timestamp_primary": firsts.get(e.document_mrid, pd.NaT),
                     "fetched_at_utc": e.fetched_at_utc if e.fetched_at_utc is not None else pd.NaT})
    return pd.concat([frame, pd.DataFrame(meta, index=frame.index)], axis=1)


def annotate_hypotheses_with_tp(hypotheses: pd.DataFrame, matches: pd.DataFrame, *,
                                spec: LatencySpec = SPEC) -> pd.DataFrame:
    """Add ``tp_first_seen_utc`` - the earliest credible TP stamp matched (at a summary level) to *any* version of the
    same primary message × unit - and ``lead_over_tp_s`` = that stamp − ``as_of_utc`` of the hypothesis (how long the
    hypothesis existed before the TP showed the outage at all)."""
    use = matches[matches["match_level"].isin(spec.summary_levels) & matches["tp_stamp_credible"].astype(bool)
                  & matches["primary_outage_key"].notna()]
    first_tp = use.groupby("primary_outage_key")["tp_published_utc"].min()
    out = hypotheses.copy()
    out["tp_first_seen_utc"] = out["event_id"].str.rsplit("@", n=1).str[0].map(first_tp)
    out["lead_over_tp_s"] = (pd.to_datetime(out["tp_first_seen_utc"], utc=True)
                             - pd.to_datetime(out["as_of_utc"], utc=True)).dt.total_seconds()
    return out


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def _fmt(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "n/a"
    sign = "-" if seconds < 0 else ""
    s = abs(seconds)
    return f"{sign}{s:.1f} s" if s < 120 else f"{sign}{s / 60:.1f} min" if s < 7200 else f"{sign}{s / 3600:.1f} h"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TP vs. primary IIP latency (Delta = TP stamp − primary stamp).")
    parser.add_argument("--tp", type=Path, nargs="+", help="TP event logs (remit_umm_scraper JSONL)")
    parser.add_argument("--primary", type=Path, nargs="+", help="primary message logs (eex_direct_remit_client JSONL)")
    parser.add_argument("--tp-live", action="store_true", help="the TP log is the live poller log (fetched_at live)")
    parser.add_argument("--zones", nargs="+", default=None, help="restrict TP messages to these zones")
    parser.add_argument("--out", type=Path, default=None, help="write the match table (CSV)")
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--verify-spec", action="store_true", help="exit 5 if a frozen dependency changed")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.verify_spec:
        try:
            check_dependencies()
        except LatencySpecError as exc:
            print(f"❌ {exc}")
            return 5
        print(f"✅ {SPEC.version} {SPEC.sha256()}")
        return 0
    if not args.tp or not args.primary:
        parser.error("--tp und --primary sind nötig.")
    tp_events = [e for path in args.tp for e in read_events_jsonl(path)]
    if args.zones:
        tp_events = [e for e in tp_events if e.bidding_zone in set(args.zones)]
    messages = primary.attach_first_publications(primary.dedupe_messages(
        m for path in args.primary for m in primary.read_messages_jsonl(path)))
    matches = match_tp_to_primary(tp_events, messages, tp_fetched_is_live=args.tp_live)
    summary = latency_summary(matches, by=("primary_source", "bidding_zone"))
    funnel = match_funnel(matches)
    print(json.dumps(funnel, indent=1))
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(summary.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))
    pooled = summary[(summary["subset"] == "all_revisions") & (summary["primary_source"] == "*")]
    if not pooled.empty:
        row = pooled.iloc[0]
        print(f"Delta_Latenz (exact, credible): n={int(row['n'])}, Median {_fmt(row['p50_s'])}, "
              f"p10 {_fmt(row['p10_s'])}, p90 {_fmt(row['p90_s'])}, TP zuerst {row['share_tp_first']:.1%}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        matches.to_csv(args.out, index=False)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps({
            "spec": {"version": SPEC.version, "sha256": SPEC.sha256()}, "funnel": funnel,
            "summary": json.loads(summary.to_json(orient="records")),
        }, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
