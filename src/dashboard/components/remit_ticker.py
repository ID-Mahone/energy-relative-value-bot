"""Zero-latency incident ticker: unplanned outages from the primary REMIT platforms, exposure badges, TP latency.

Display layer of alt-data module 4 (DOCUMENTATION.md §4r, §4s). Inputs are the persisted logs only:

* primary IIP messages - ``data/remit/primary/primary_umm_<source>.jsonl`` (live pollers ``bot-remit-primary``) and
  ``data/remit/primary/backfill/*.jsonl`` (Nord Pool history), read with ``eex_direct_remit_client``;
* ENTSO-E TP messages - ``data/remit/umm_events_<A80|A77>.jsonl`` (live poller ``bot-remit-tp``) and
  ``data/remit/backfill/umm_events_*.jsonl``, read with ``remit_umm_scraper``.

Every number comes from the frozen module-4 code: the latency from ``match_tp_to_primary`` (spec
``remit-latency-v1-2026-10-01``), the victim / beneficiary badges from ``primary_exposure_hypotheses`` (registry +
exposure mapper ``exposure-v1-2026-09-30``). Nothing is re-implemented; a changed dependency fails closed
(``LatencySpecError`` / ``ExposureMapperError`` → error banner, no ticker).

Feed: one row per *version × unit* of every **unplanned** production message whose unit lies in DE (DE_LU,
DE_AT_LU), FR, NL, BE or the Nordics (NO1-5, SE1-4, DK1-2, FI), published in the selected window, newest first.

Latency badge (per row, minutes):

* ``matched`` - Δ_Latenz = TP stamp − primary stamp of the TP message whose content matches *this* version at a
  summary level (``exact``) with a credible TP stamp (≥ 2025-11-11). Positive = the primary platform was faster.
* ``no_match`` - the TP data cover this row's time, but no TP message carries the same content (unit not on the TP,
  different MW profile, planned vs. unplanned, …). No latency is claimed.
* ``no_tp_data`` - the loaded TP logs end before this row was published (start ``bot-remit-tp``).

For a version-1 row (the Erstmeldung) the *outage lead* is also shown: earliest credible TP stamp of the same outage
in the loaded TP logs (any matched TP revision) − Erstmeldung. The TP backfill holds only the latest revision of each
outage, so on backfill data this lead is an upper bound; only the live TP poller log has every revision. Δ is a stamp difference, not proof of API visibility; the exploitable gap is
Δ_fetched of the two live pollers (§4r). The badges are **hypotheses of the exposure mapper, not trade signals**:
the REMIT event study (trial #6) failed.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd

from src.dashboard.components.common import (
    STATUS_CRITICAL,
    STATUS_GOOD,
    esc,
    file_signature,
    fmt_duration,
    fmt_utc,
    is_missing,
    records,
)
from src.data.eex_direct_remit_client import (
    MESSAGE_TYPE_PRODUCTION,
    PRIMARY_DIR,
    SOURCE_EEX,
    SOURCE_NORDPOOL,
    PrimaryDataError,
    PrimaryUmmMessage,
    attach_first_publications,
    dedupe_messages,
    default_primary_log,
    read_messages_jsonl,
)
from src.data.remit_umm_scraper import (
    DOCUMENT_TYPE_GENERATION,
    DOCUMENT_TYPE_PRODUCTION,
    REMIT_DIR,
    UmmDataError,
    UmmEvent,
    default_event_log,
    read_events_jsonl,
)
from src.features import exposure_mapper as xm
from src.features.event_metrics import default_load_reference
from src.features.remit_latency_detector import (
    SPEC as LATENCY_SPEC,
    LatencySpecError,
    latency_summary,
    match_tp_to_primary,
    primary_exposure_hypotheses,
)

logger = logging.getLogger(__name__)

REGION_ZONES: Final[dict[str, tuple[str, ...]]] = {
    "DE": ("DE_LU", "DE_AT_LU"),
    "FR": ("FR",),
    "NL": ("NL",),
    "BE": ("BE",),
    "Nordics": ("NO_1", "NO_2", "NO_3", "NO_4", "NO_5", "SE_1", "SE_2", "SE_3", "SE_4", "DK_1", "DK_2", "FI"),
}
ZONE_REGION: Final[dict[str, str]] = {zone: region for region, zones in REGION_ZONES.items() for zone in zones}
REGIONS: Final[tuple[str, ...]] = tuple(REGION_ZONES)

TP_MATCHED: Final[str] = "matched"
TP_NO_MATCH: Final[str] = "no_match"
TP_NO_DATA: Final[str] = "no_tp_data"

FEED_COLUMNS: Final[tuple[str, ...]] = (
    "row_id", "outage_key", "source", "channel", "message_id", "version", "published_utc", "first_published_utc",
    "fetched_at_utc", "publisher", "event_status", "unit_name", "unit_eic", "production_unit_name", "zone", "region",
    "plant_type", "installed_mw", "unavailable_mw", "available_mw", "outage_start_utc", "outage_end_utc",
    "reason_text", "mapping_status", "shock_mw", "victims", "beneficiaries", "tp_state", "latency_s",
    "tp_published_utc", "tp_revision", "outage_tp_first_utc", "outage_lead_s",
)
MAX_REASON_CHARS: Final[int] = 160
MIN_MW_CHOICES: Final[tuple[int, ...]] = (0, 50, 100, 300, 500)
DEFAULT_MIN_MW: Final[int] = 50


class TickerDataError(ValueError):
    """Invalid ticker input (naive timestamps, unknown region)."""


@dataclass(frozen=True, slots=True)
class Badge:
    """One exposure hypothesis shown as a badge (``direction`` −1 = short victim, +1 = long beneficiary)."""

    ticker: str
    role: str
    direction: int
    share: float | None
    attributable_mw: float | None

    @property
    def label(self) -> str:
        return "SHORT · Victim" if self.direction < 0 else "LONG · Beneficiary"


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------
def default_primary_paths(primary_dir: Path = PRIMARY_DIR) -> list[Path]:
    """Live logs of both sources plus every Nord Pool backfill file."""
    live = [primary_dir / default_primary_log(source).name for source in (SOURCE_NORDPOOL, SOURCE_EEX)]
    return [*live, *sorted((primary_dir / "backfill").glob("*.jsonl"))]


def default_tp_paths(remit_dir: Path = REMIT_DIR) -> list[Path]:
    """Live TP poller logs (A80, A77) plus the TP backfill files."""
    live = [remit_dir / default_event_log(doc).name for doc in (DOCUMENT_TYPE_GENERATION, DOCUMENT_TYPE_PRODUCTION)]
    return [*live, *sorted((remit_dir / "backfill").glob("umm_events_*.jsonl"))]


@dataclass(frozen=True, slots=True)
class RemitInputs:
    """Primary message versions (deduplicated, first publications attached), TP messages and read problems."""

    messages: tuple[PrimaryUmmMessage, ...]
    tp_events: tuple[UmmEvent, ...]
    problems: tuple[str, ...]

    @property
    def tp_coverage_end(self) -> pd.Timestamp | None:
        """Latest TP publication stamp in the loaded TP logs (None without TP data)."""
        return max((e.timestamp_published for e in self.tp_events), default=None)


def load_remit_inputs(primary_paths: Sequence[Path], tp_paths: Sequence[Path]) -> RemitInputs:
    """Read every existing log; a corrupt file is reported and skipped (never silently mixed)."""
    problems: list[str] = []
    messages: list[PrimaryUmmMessage] = []
    for path in primary_paths:
        try:
            messages.extend(read_messages_jsonl(path))
        except (PrimaryDataError, OSError, UnicodeDecodeError) as exc:
            logger.error("❌ Primär-Log %s nicht lesbar: %s", path, exc)
            problems.append(f"{path.name}: {exc}")
    tp: dict[str, UmmEvent] = {}
    for path in tp_paths:
        try:
            events = read_events_jsonl(path)
        except (UmmDataError, OSError, UnicodeDecodeError) as exc:
            logger.error("❌ TP-Log %s nicht lesbar: %s", path, exc)
            problems.append(f"{path.name}: {exc}")
            continue
        for event in events:
            held = tp.get(event.event_id)
            if held is None or (event.fetched_at_utc is not None and (
                    held.fetched_at_utc is None or event.fetched_at_utc < held.fetched_at_utc)):
                tp[event.event_id] = event
    unique = attach_first_publications(dedupe_messages(messages))
    return RemitInputs(tuple(unique), tuple(tp.values()), tuple(problems))


# ---------------------------------------------------------------------------------------------------------------------
# Feed
# ---------------------------------------------------------------------------------------------------------------------
def _require_tz(*stamps: pd.Timestamp) -> None:
    if any(ts.tzinfo is None for ts in stamps):
        raise TickerDataError("Zeitpunkte müssen zeitzonenbehaftet sein (UTC).")


def in_scope(message: PrimaryUmmMessage) -> bool:
    """Unplanned production message (the ticker's universe before the zone filter)."""
    return message.is_unplanned and message.message_type == MESSAGE_TYPE_PRODUCTION


def _badges(group: pd.DataFrame) -> tuple[tuple[Badge, ...], tuple[Badge, ...]]:
    victims: list[Badge] = []
    beneficiaries: list[Badge] = []
    for row in records(group):
        if is_missing(row["role"]) or is_missing(row["ticker"]):
            continue
        badge = Badge(str(row["ticker"]), str(row["role"]), int(row["direction"]),
                      None if is_missing(row["share"]) else float(row["share"]),
                      None if is_missing(row["attributable_mw"]) else float(row["attributable_mw"]))
        (victims if row["role"] == xm.ROLE_VICTIM else beneficiaries).append(badge)
    victims.sort(key=lambda b: -(b.share or 0.0))
    beneficiaries.sort(key=lambda b: -(b.attributable_mw or 0.0))
    return tuple(victims), tuple(beneficiaries)


def _content_latency(matches: pd.DataFrame) -> dict[str, Mapping[str, Any]]:
    """Per primary unit-version: the earliest credible TP message matched at a summary level."""
    if matches.empty:
        return {}
    use = matches[matches["match_level"].isin(LATENCY_SPEC.summary_levels)
                  & matches["tp_stamp_credible"].astype(bool) & matches["primary_event_id"].notna()]
    use = use.sort_values(["tp_published_utc", "tp_event_id"], kind="stable")
    out: dict[str, Mapping[str, Any]] = {}
    for row in records(use):
        out.setdefault(str(row["primary_event_id"]), row)
    return out


def _outage_first_tp(matches: pd.DataFrame) -> dict[str, pd.Timestamp]:
    if matches.empty:
        return {}
    use = matches[matches["match_level"].isin(LATENCY_SPEC.summary_levels)
                  & matches["tp_stamp_credible"].astype(bool) & matches["primary_outage_key"].notna()]
    return {str(k): pd.Timestamp(v) for k, v in use.groupby("primary_outage_key")["tp_published_utc"].min().items()}


def build_incident_feed(inputs: RemitInputs, *, since: pd.Timestamp, now: pd.Timestamp,
                        regions: Iterable[str] = REGIONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(feed, matches): the ticker rows (``FEED_COLUMNS``, newest first) and the TP match table used for them.

    Raises:
        TickerDataError: naive times, ``since`` after ``now`` or an unknown region.
        LatencySpecError / ExposureMapperError: a frozen dependency changed (fail closed).
    """
    _require_tz(since, now)
    if since > now:
        raise TickerDataError("since liegt nach now.")
    wanted = set(regions)
    if unknown := wanted - set(REGIONS):
        raise TickerDataError(f"Unbekannte Region(en) {sorted(unknown)}.")
    zones = {z for r in wanted for z in REGION_ZONES[r]}
    known = [m for m in inputs.messages if m.publication_timestamp_primary <= now]   # nothing from the future
    window = [m for m in known if in_scope(m) and since <= m.publication_timestamp_primary
              and any(u.bidding_zone in zones for u in m.units)]
    if not window:
        return pd.DataFrame(columns=list(FEED_COLUMNS)), pd.DataFrame()
    keys = {m.key for m in window}
    history = [m for m in known if m.key in keys]                                    # every earlier version (ΔMW)
    hypotheses = primary_exposure_hypotheses(history, default_load_reference(), basis="published")
    by_event = {str(k): g for k, g in hypotheses.groupby("event_id", sort=False)}
    tp_lo = since - pd.Timedelta(days=LATENCY_SPEC.lead_days)
    tp_window = [e for e in inputs.tp_events if tp_lo <= e.timestamp_published <= now]
    matches = match_tp_to_primary(tp_window, [m for m in known if in_scope(m)])
    content = _content_latency(matches)
    outage_tp = _outage_first_tp(matches)
    coverage_end = max((e.timestamp_published for e in tp_window), default=None)

    rows: list[dict[str, Any]] = []
    for message in window:
        for unit in message.units:
            if unit.bidding_zone not in zones:
                continue
            outage_key = f"{message.key}/{unit.series_key}"
            row_id = f"{outage_key}@{message.version}"
            group = by_event.get(row_id)
            victims, beneficiaries = _badges(group) if group is not None else ((), ())
            status = None if group is None else str(group["status"].iloc[0])
            shock = None if group is None or is_missing(group["shock_mw"].iloc[0]) else float(
                group["shock_mw"].iloc[0])
            hit = content.get(row_id)
            tp_published: pd.Timestamp | None = None
            tp_revision: int | None = None
            if hit is not None:
                tp_state, latency = TP_MATCHED, float(hit["delta_latency_s"])
                tp_published, tp_revision = pd.Timestamp(hit["tp_published_utc"]), int(hit["tp_revision"])
            else:
                tp_state = TP_NO_DATA if coverage_end is None or coverage_end < message.publication_timestamp_primary \
                    else TP_NO_MATCH
                latency = math.nan
            first_tp = outage_tp.get(outage_key)
            lead = (first_tp - message.publication_timestamp_primary).total_seconds() \
                if first_tp is not None and message.version == 1 else math.nan
            rows.append({
                "row_id": row_id, "outage_key": outage_key, "source": message.source, "channel": message.channel,
                "message_id": message.message_id, "version": message.version,
                "published_utc": message.publication_timestamp_primary,
                "first_published_utc": message.first_publication_timestamp_primary,
                "fetched_at_utc": message.fetched_at_utc, "publisher": message.publisher_name,
                "event_status": message.event_status, "unit_name": unit.name or unit.production_unit_name,
                "unit_eic": unit.eic, "production_unit_name": unit.production_unit_name, "zone": unit.bidding_zone,
                "region": ZONE_REGION.get(unit.bidding_zone or ""), "plant_type": unit.plant_type,
                "installed_mw": unit.installed_mw, "unavailable_mw": unit.peak_unavailable_mw,
                "available_mw": min(p.available_mw for p in unit.periods),
                "outage_start_utc": unit.outage_start_utc, "outage_end_utc": unit.outage_end_utc,
                "reason_text": message.reason_text, "mapping_status": status, "shock_mw": shock,
                "victims": victims, "beneficiaries": beneficiaries, "tp_state": tp_state, "latency_s": latency,
                "tp_published_utc": pd.NaT if tp_published is None else tp_published, "tp_revision": tp_revision,
                "outage_tp_first_utc": pd.NaT if first_tp is None or message.version != 1 else first_tp,
                "outage_lead_s": lead,
            })
    feed = pd.DataFrame(rows, columns=list(FEED_COLUMNS))
    if feed.empty:
        return feed, matches
    feed = feed.sort_values(["published_utc", "row_id"], ascending=[False, True], kind="stable").reset_index(drop=True)
    return feed, matches


def filter_feed(feed: pd.DataFrame, *, min_unavailable_mw: float = 0.0, only_exposure: bool = False) -> pd.DataFrame:
    """Display filter: peak unavailable MW ≥ ``min_unavailable_mw`` (dismissed versions always kept - a withdrawal
    of a large outage matters) and optionally only rows with a victim / beneficiary badge."""
    if feed.empty:
        return feed
    keep = (feed["unavailable_mw"] >= min_unavailable_mw) | (feed["event_status"] == "dismissed")
    if only_exposure:
        keep &= (feed["victims"].map(len) + feed["beneficiaries"].map(len)) > 0
    return feed[keep].reset_index(drop=True)


def feed_kpis(feed: pd.DataFrame) -> dict[str, float]:
    """Counts and latency quantiles of the visible feed."""
    if feed.empty:
        return {"rows": 0, "new_outages": 0, "new_mw": 0.0, "matched": 0, "median_latency_s": math.nan,
                "with_badges": 0}
    first = feed[(feed["version"] == 1) & (feed["event_status"] == "active")]
    matched = feed[feed["tp_state"] == TP_MATCHED]
    badges = feed["victims"].map(len) + feed["beneficiaries"].map(len)
    return {"rows": int(len(feed)), "new_outages": int(len(first)), "new_mw": float(first["unavailable_mw"].sum()),
            "matched": int(len(matched)),
            "median_latency_s": float(matched["latency_s"].median()) if len(matched) else math.nan,
            "with_badges": int((badges > 0).sum())}


# ---------------------------------------------------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------------------------------------------------
_CARD_CSS: Final[str] = (
    "<style>.rt-card{border-left:3px solid #3987e5;background:rgba(255,255,255,0.03);padding:6px 10px;margin:0 0 6px 0;"
    "font-family:ui-monospace,Menlo,monospace;font-size:12.5px;line-height:1.5}"
    ".rt-card.rt-dismissed{border-left-color:#8b8a84;opacity:0.75}"
    ".rt-chip{display:inline-block;padding:0 6px;margin:1px 4px 1px 0;border-radius:3px;font-size:11.5px;"
    "border:1px solid rgba(195,194,183,0.35);color:#c3c2b7}"
    ".rt-badge{display:inline-block;padding:0 7px;margin:2px 4px 0 0;border-radius:3px;font-size:11.5px;"
    "font-weight:600;color:#ffffff}"
    ".rt-muted{color:#c3c2b7}</style>"
)


def _badge_html(badge: Badge) -> str:
    colour = STATUS_CRITICAL if badge.direction < 0 else STATUS_GOOD
    icon = "▼" if badge.direction < 0 else "▲"
    detail = []
    if badge.share is not None:
        detail.append(f"s={badge.share:.2f}")
    if badge.attributable_mw is not None:
        detail.append(f"{badge.attributable_mw:,.0f} MW")
    extra = f" ({esc(', '.join(detail))})" if detail else ""
    return (f"<span class='rt-badge' style='background:{colour}'>{icon} {esc(badge.label)} {esc(badge.ticker)}"
            f"{extra}</span>")


def latency_html(row: Mapping[str, Any]) -> str:
    """The latency indicator of one feed row (escaped)."""
    state = row["tp_state"]
    if state == TP_MATCHED:
        latency = float(row["latency_s"])
        source = "EEX" if row["source"] == SOURCE_EEX else "Nord Pool"
        seconds = f" ({abs(latency):.0f} s)" if abs(latency) < 120 else ""
        if latency >= 0:
            text = f"⚡ {source} {latency / 60:.1f} min{seconds} vor ENTSO-E TP"
        else:
            text = f"⚠ ENTSO-E TP {abs(latency) / 60:.1f} min{seconds} früher als {source}"
        tp_time = fmt_utc(row["tp_published_utc"], "%H:%M:%S")
        detail = f"Δ_Latenz gleicher Inhalt, TP rev {row['tp_revision']} um {tp_time}"
        html = f"<b>{esc(text)}</b> <span class='rt-muted'>({esc(detail)})</span>"
    elif state == TP_NO_MATCH:
        html = "<span class='rt-muted'>TP: kein Gegenstück mit gleichem Inhalt</span>"
    else:
        html = "<span class='rt-muted'>TP-Daten enden vor dieser Meldung</span>"
    if not is_missing(row.get("outage_lead_s")):
        html += (f" · <span class='rt-muted'>Erstmeldung {esc(fmt_duration(float(row['outage_lead_s'])))} vor dem "
                 f"frühesten TP-Stempel dieses Ausfalls im geladenen TP-Log</span>")
    return html


def incident_card_html(row: Mapping[str, Any]) -> str:
    """One ticker card; every external string is escaped."""
    dismissed = row["event_status"] == "dismissed"
    version = "Erstmeldung" if row["version"] == 1 else f"Update v{row['version']}"
    status_chip = "✖ zurückgezogen" if dismissed else version
    chips = "".join(f"<span class='rt-chip'>{esc(text)}</span>" for text in (
        row["region"], row["zone"], row["plant_type"], status_chip))
    mw = (f"{row['unavailable_mw']:,.0f} MW nicht verfügbar / {row['installed_mw']:,.0f} MW installiert"
          if not dismissed else f"{row['installed_mw']:,.0f} MW installiert")
    badges = "".join(_badge_html(b) for b in (*row["victims"], *row["beneficiaries"]))
    if not badges and not is_missing(row["mapping_status"]) and row["mapping_status"] != xm.STATUS_MAPPED:
        badges = f"<span class='rt-muted'>Mapper: {esc(row['mapping_status'])}</span>"
    reason = row["reason_text"]
    if not is_missing(reason) and len(str(reason)) > MAX_REASON_CHARS:
        reason = str(reason)[:MAX_REASON_CHARS] + "…"
    start, end = fmt_utc(row["outage_start_utc"], "%d.%m. %H:%M"), fmt_utc(row["outage_end_utc"], "%d.%m. %H:%M")
    period = f"{start} → {end} UTC"
    return (
        f"<div class='rt-card{' rt-dismissed' if dismissed else ''}'>"
        f"<b>{esc(fmt_utc(row['published_utc'], '%d.%m. %H:%M:%S'))} UTC</b> {chips}<br/>"
        f"<b>{esc(row['unit_name'])}</b> <span class='rt-muted'>({esc(row['publisher'])})</span> - {esc(mw)}<br/>"
        f"{badges + '<br/>' if badges else ''}"
        f"{latency_html(row)}<br/>"
        f"<span class='rt-muted'>Ausfall {esc(period)} · {esc(reason)}</span></div>")


def feed_html(feed: pd.DataFrame, *, limit: int = 150) -> str:
    """CSS + the newest ``limit`` cards."""
    cards = "".join(incident_card_html(row) for row in records(feed.head(limit)))
    return _CARD_CSS + cards


# ---------------------------------------------------------------------------------------------------------------------
# Streamlit
# ---------------------------------------------------------------------------------------------------------------------
def render_remit_ticker(*, primary_paths: Sequence[Path] | None = None, tp_paths: Sequence[Path] | None = None,
                        now: pd.Timestamp | None = None, key_prefix: str = "remit",
                        refresh_seconds: int | None = 60) -> None:
    """Draw the ticker tab; refreshes itself every ``refresh_seconds`` (Streamlit fragment) when the run allows it."""
    import streamlit as st

    primary = list(primary_paths) if primary_paths is not None else default_primary_paths()
    tp = list(tp_paths) if tp_paths is not None else default_tp_paths()

    @st.cache_resource(max_entries=4, show_spinner="REMIT-Logs werden gelesen …")
    def _cached_inputs(primary_sig: tuple[tuple[str, int, int], ...],
                       tp_sig: tuple[tuple[str, int, int], ...]) -> RemitInputs:
        return load_remit_inputs([Path(p) for p, _, _ in primary_sig], [Path(p) for p, _, _ in tp_sig])

    st.subheader("⚡ Zero-Latency Incident Ticker - ungeplante Kraftwerksausfälle")
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    regions = c1.multiselect("Regionen", list(REGIONS), default=list(REGIONS), key=f"{key_prefix}_regions")
    days = c2.selectbox("Fenster", [1, 3, 7, 30, 90], index=2, key=f"{key_prefix}_days",
                        format_func=lambda d: f"{d} Tag(e)")
    min_mw = c3.selectbox("Min. MW", list(MIN_MW_CHOICES), index=MIN_MW_CHOICES.index(DEFAULT_MIN_MW),
                          key=f"{key_prefix}_min_mw", format_func=lambda v: f"≥ {v} MW",
                          help="Anzeige-Filter auf die nicht verfügbare Leistung (Spitze) der Version.")
    only_badges = c4.toggle("Nur mit Exposure", value=False, key=f"{key_prefix}_badges")

    def body() -> None:
        current = pd.Timestamp.now(tz="UTC") if now is None else now
        inputs = _cached_inputs(file_signature(primary), file_signature(tp))
        for problem in inputs.problems:
            st.error(f"Log übersprungen: {problem}")
        if not inputs.messages:
            st.info("ℹ️ Keine Primär-REMIT-Daten. Live: `docker compose --profile remit up -d bot-remit-primary "
                    "bot-remit-tp`; Historie: `python3 -m src.data.eex_direct_remit_client --backfill …` (§4r).")
            return
        try:
            feed, matches = build_incident_feed(inputs, since=current - pd.Timedelta(days=days), now=current,
                                                regions=regions)
        except (LatencySpecError, xm.ExposureMapperError) as exc:
            logger.error("❌ REMIT-Ticker fail-closed: %s", exc)
            st.error(f"❌ Eingefrorene Abhängigkeit geändert - Ticker gesperrt: {exc}")
            return
        feed = filter_feed(feed, min_unavailable_mw=float(min_mw), only_exposure=only_badges)
        k = feed_kpis(feed)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Meldungen (Version × Einheit)", k["rows"])
        m2.metric("Neue Ausfälle (v1)", k["new_outages"], delta=f"{k['new_mw']:,.0f} MW", delta_color="off")
        m3.metric("Mit Exposure-Badge", k["with_badges"])
        m4.metric("TP-Inhaltsmatch", k["matched"])
        m5.metric("Median Δ_Latenz", fmt_duration(k["median_latency_s"]))
        coverage = inputs.tp_coverage_end
        st.caption(
            f"Stand {fmt_utc(current)} · Primär: {len(inputs.messages):,} Versionen · TP: {len(inputs.tp_events):,} "
            f"Meldungen bis {fmt_utc(coverage)} · Badges = Hypothesen des Exposure-Mappers (kein Signal; "
            "Trial #6 FAIL) · Δ_Latenz = TP-Stempel − Primär-Stempel bei gleichem Inhalt (exact).")
        if feed.empty:
            st.info("Keine ungeplanten Ausfälle im Fenster für die gewählten Regionen.")
        else:
            with st.container(height=640):
                st.markdown(feed_html(feed), unsafe_allow_html=True)
        if not matches.empty:
            with st.expander("Latenz-Verteilung (alle TP-Matches im Fenster, credible + exact)"):
                summary = latency_summary(matches, by=("bidding_zone",))
                st.dataframe(summary, hide_index=True)

    if refresh_seconds:
        st.fragment(run_every=refresh_seconds)(body)()
    else:
        body()
    st.caption("Regionen: " + " · ".join(f"{r} = {', '.join(z)}" for r, z in REGION_ZONES.items())
               + f" · Spezifikation `{LATENCY_SPEC.version}`.")
