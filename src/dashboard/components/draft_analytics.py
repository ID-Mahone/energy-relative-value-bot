"""Live unloading & draught-drop analytics: draught history of LNG carriers at the berth + injection calculator.

Display layer of alt-data module 3 (DOCUMENTATION.md §4q, §4s). The draught timeline is the reported static
draught (AIS type 5, entered by the crew, 0.1 m resolution) of one vessel, plotted at its *receipt* time, with the
berth visits and the detected ``LNG_Terminal_Supply_Injection_Event``s of the frozen detector
(``src.features.lng_supply_metrics``, spec ``ais-lng-v1-2026-10-01``) - the dashboard runs the detector, it never
re-implements it.

Injection calculator
--------------------
:func:`estimate_injection` applies the detector's registered volume rule to any pair of draughts:
ΔD = round(D_dep − D_arr, 1) (< 0 = discharge), discharged fraction = min(1, |ΔD| / draught range of the vessel
class), volume = fraction × nominal class capacity (classes by length overall, registry priors), gas and energy by the
IGU conversion of the registry (1 m³ LNG = 585 m³ gas = 24.02 MMBtu). A test pins it to the detector's own event
numbers. The reported laden-minus-ballast draught spread is ≈ 1.9-2.6 m for every class, so a larger ΔD (e.g. the
mission example 11.5 m → 8.2 m = −3.3 m) is clipped at 100 % of the class capacity and flagged - the volume is an
order-of-magnitude estimate (± 30 %), the *detection* does not depend on it.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd
import plotly.graph_objects as go

from src.dashboard.components.common import (
    MUTED_GRAY,
    SERIES_BLUE,
    SERIES_ORANGE,
    TEXT_SECONDARY,
    fmt_utc,
)
from src.dashboard.components.common import records as frame_records  # 'records' is the AIS log here
from src.data.ais_ship_tracker import RECORD_DIR, AisRecord, AisStatic
from src.data.lng_terminal_registry import (
    LNG_TONNES_PER_M3,
    VESSEL_CLASSES,
    VesselClass,
    get_terminal,
    lng_m3_to_gas_mcm,
    lng_m3_to_gwh,
    vessel_class_for,
)
from src.features.lng_supply_metrics import (
    RELOAD,
    SPEC as LNG_SPEC,
    UNLOAD,
    BerthVisit,
    DetectionResult,
    LngSupplyError,
    LngSupplySpec,
    LngTerminalSupplyInjectionEvent,
    detect_events,
    events_to_frame,
    visit_quality_report,
)

logger = logging.getLogger(__name__)

NO_CHANGE: Final[str] = "none"
MAX_AIS_DRAUGHT_M: Final[float] = 25.5          # largest encodable static draught (ITU-R M.1371-5, 8 bit × 0.1 m)
DEFAULT_CALCULATOR: Final[tuple[float, float, str]] = (11.5, 8.2, "modern")   # mission example (clipped, flagged)
CLASSES_BY_NAME: Final[dict[str, VesselClass]] = {c.name: c for c in VESSEL_CLASSES}
DIRECTORY_COLUMNS: Final[tuple[str, ...]] = (
    "mmsi", "ship_name", "loa_m", "vessel_class", "n_visits", "n_events", "last_terminal_id", "last_terminal",
    "last_visit_start_utc", "last_visit_end_utc", "at_berth_now", "last_draught_m")


class DraftAnalyticsError(ValueError):
    """Invalid calculator input (non-finite or out-of-range draught, unknown class)."""


# ---------------------------------------------------------------------------------------------------------------------
# Injection calculator
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class InjectionEstimate:
    """Volume implied by a draught change under the detector's registered rule."""

    arrival_m: float
    departure_m: float
    delta_m: float
    direction: str
    vessel_class: str | None
    draught_range_m: float
    nominal_capacity_m3: float
    discharged_fraction: float
    clipped: bool
    below_threshold: bool
    threshold_m: float
    volume_lng_m3: float
    lng_tonnes: float
    gas_mcm: float
    energy_gwh: float
    supply_injection_gwh: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_draught(value: float, what: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number <= MAX_AIS_DRAUGHT_M:
        raise DraftAnalyticsError(f"{what} {value!r} m außerhalb (0, {MAX_AIS_DRAUGHT_M}] m.")
    return number


def estimate_injection(arrival_m: float, departure_m: float, *, loa_m: float | None = None,
                       class_name: str | None = None, spec: LngSupplySpec = LNG_SPEC) -> InjectionEstimate:
    """Volume, gas and energy of a draught change (see module docstring).

    The class is ``class_name`` if given, else derived from ``loa_m``; without either the volume is NaN (the
    detector flags such events ``unknown_dimensions``).

    Raises:
        DraftAnalyticsError: draught outside (0, 25.5] m or unknown class name.
    """
    arrival = _check_draught(arrival_m, "Ankunftstiefgang")
    departure = _check_draught(departure_m, "Abfahrtstiefgang")
    if class_name is not None:
        if class_name not in CLASSES_BY_NAME:
            raise DraftAnalyticsError(f"Unbekannte Schiffsklasse {class_name!r}.")
        cls: VesselClass | None = CLASSES_BY_NAME[class_name]
    else:
        cls = vessel_class_for(loa_m)
    delta = round(departure - arrival, 1)
    direction = UNLOAD if delta < 0 else RELOAD if delta > 0 else NO_CHANGE
    if cls is None:
        draught_range = capacity = fraction = volume = math.nan
        clipped = False
    else:
        draught_range, capacity = cls.draught_range_m, cls.nominal_capacity_m3
        clipped = abs(delta) > draught_range + 1e-9
        fraction = min(1.0, abs(delta) / draught_range)
        volume = fraction * capacity
    energy = lng_m3_to_gwh(volume)
    sign = 1.0 if direction == UNLOAD else -1.0 if direction == RELOAD else 0.0
    return InjectionEstimate(
        arrival_m=arrival, departure_m=departure, delta_m=delta, direction=direction,
        vessel_class=cls.name if cls else None, draught_range_m=draught_range, nominal_capacity_m3=capacity,
        discharged_fraction=fraction, clipped=clipped,
        below_threshold=abs(delta) < spec.event_threshold_m - 1e-9, threshold_m=spec.event_threshold_m,
        volume_lng_m3=volume, lng_tonnes=volume * LNG_TONNES_PER_M3, gas_mcm=lng_m3_to_gas_mcm(volume),
        energy_gwh=energy, supply_injection_gwh=sign * energy if sign else 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# Vessel data
# ---------------------------------------------------------------------------------------------------------------------
def all_visits(detection: DetectionResult) -> list[BerthVisit]:
    """Closed and open visits, sorted by start."""
    return sorted([*detection.visits, *detection.open_visits], key=lambda v: (v.visit_start_utc, v.mmsi))


def vessel_directory(records: Iterable[AisRecord], detection: DetectionResult) -> pd.DataFrame:
    """One row per vessel with at least one berth visit (``DIRECTORY_COLUMNS``), most recent visit first."""
    statics: dict[int, AisStatic] = {}
    for record in records:
        if isinstance(record, AisStatic):
            statics[record.mmsi] = record
    by_mmsi: dict[int, list[BerthVisit]] = {}
    for visit in all_visits(detection):
        by_mmsi.setdefault(visit.mmsi, []).append(visit)
    open_mmsi = {v.mmsi for v in detection.open_visits if v.visit_end_utc is None}
    n_events: dict[int, int] = {}
    for event in detection.events:
        n_events[event.mmsi] = n_events.get(event.mmsi, 0) + 1
    rows: list[dict[str, Any]] = []
    for mmsi, visits in by_mmsi.items():
        last = visits[-1]
        static = statics.get(mmsi)
        loa = static.loa_m if static else last.loa_m
        cls = vessel_class_for(loa)
        rows.append({
            "mmsi": mmsi, "ship_name": (static.ship_name if static else None) or last.ship_name, "loa_m": loa,
            "vessel_class": cls.name if cls else None, "n_visits": len(visits), "n_events": n_events.get(mmsi, 0),
            "last_terminal_id": last.terminal_id, "last_terminal": get_terminal(last.terminal_id).name,
            "last_visit_start_utc": last.visit_start_utc, "last_visit_end_utc": last.visit_end_utc,
            "at_berth_now": mmsi in open_mmsi,
            "last_draught_m": static.current_draft if static else None,
        })
    frame = pd.DataFrame(rows, columns=list(DIRECTORY_COLUMNS))
    if frame.empty:
        return frame
    return frame.sort_values(["last_visit_start_utc", "mmsi"], ascending=[False, True],
                             kind="stable").reset_index(drop=True)


def draught_series(records: Iterable[AisRecord], mmsi: int) -> pd.DataFrame:
    """Reported static draught of one vessel at its receipt time (``received_at_utc``, ``draught_m``, …)."""
    rows = [{"received_at_utc": r.received_at_utc, "draught_m": r.current_draft, "destination": r.destination_port,
             "source": r.source}
            for r in records if isinstance(r, AisStatic) and r.mmsi == mmsi and r.current_draft is not None]
    frame = pd.DataFrame(rows, columns=["received_at_utc", "draught_m", "destination", "source"])
    return frame.sort_values("received_at_utc", kind="stable").reset_index(drop=True)


def latest_visit_estimate(records: Iterable[AisRecord], detection: DetectionResult, mmsi: int, *,
                          loa_m: float | None) -> InjectionEstimate | None:
    """Live calculator input: the arrival draught of the vessel's latest visit vs. its latest reported draught.

    The detector freezes an event at the first report that crosses the threshold; the live estimate keeps
    following the crew's later reports (the unloading usually continues). None without both draughts.
    """
    visits = [v for v in all_visits(detection) if v.mmsi == mmsi]
    if not visits or visits[-1].draft_arrived_m is None:
        return None
    last = visits[-1]
    reports = [r for r in records if isinstance(r, AisStatic) and r.mmsi == mmsi and r.current_draft is not None
               and r.received_at_utc >= last.visit_start_utc]
    current = max(reports, key=lambda r: r.received_at_utc).current_draft if reports else last.last_draft_m
    if current is None:
        return None
    assert last.draft_arrived_m is not None
    try:
        return estimate_injection(last.draft_arrived_m, current, loa_m=loa_m)
    except DraftAnalyticsError as exc:
        logger.warning("⚠️  MMSI %s: Kalkulator-Eingabe aus dem Besuch ungültig (%s).", mmsi, exc)
        return None


# ---------------------------------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------------------------------
def _naive_utc(ts: Any) -> pd.Timestamp:
    """Plotly has no time zones: plot UTC as naive timestamps (the axis is labelled UTC)."""
    stamp = pd.Timestamp(ts)
    return (stamp.tz_convert("UTC") if stamp.tzinfo else stamp.tz_localize("UTC")).tz_localize(None)


def build_draught_figure(series: pd.DataFrame, visits: Sequence[BerthVisit],
                         events: Sequence[LngTerminalSupplyInjectionEvent], *, now: pd.Timestamp,
                         title: str = "") -> go.Figure:
    """Step line of the reported draught, shaded berth visits, event markers with ΔD → volume annotations."""
    fig = go.Figure()
    if not series.empty:
        fig.add_trace(go.Scatter(
            x=[_naive_utc(t) for t in series["received_at_utc"]], y=series["draught_m"], mode="lines+markers",
            line={"shape": "hv", "width": 2, "color": SERIES_BLUE}, marker={"size": 8, "color": SERIES_BLUE},
            name="gemeldeter Tiefgang (AIS Typ 5)",
            customdata=series[["destination", "source"]].fillna("–").to_numpy(),
            hovertemplate="%{x|%d.%m. %H:%M} UTC<br>Tiefgang %{y:.1f} m<br>Ziel %{customdata[0]}"
                          "<extra>%{customdata[1]}</extra>"))
    for visit in visits:
        end = visit.visit_end_utc if visit.visit_end_utc is not None else now
        label = f"{get_terminal(visit.terminal_id).name} · {visit.outcome}"
        fig.add_vrect(x0=_naive_utc(visit.visit_start_utc), x1=_naive_utc(end), fillcolor=MUTED_GRAY, opacity=0.18,
                      line_width=0, annotation_text=label, annotation_position="top left",
                      annotation_font={"size": 11, "color": TEXT_SECONDARY})
    for event in events:
        x = _naive_utc(event.draught_report_received_utc)
        volume = "Volumen unbekannt" if not math.isfinite(event.volume_gas_mcm) else \
            f"{event.volume_gas_mcm:.0f} Mio m³ Gas · {event.energy_gwh:,.0f} GWh"
        fig.add_trace(go.Scatter(
            x=[x], y=[event.draft_departed_m], mode="markers", name=f"Event {event.direction}",
            marker={"size": 13, "symbol": "diamond", "color": SERIES_ORANGE, "line": {"width": 2, "color": "#1a1a19"}},
            hovertemplate=f"{event.direction}: ΔD {event.delta_draft_m:+.1f} m<br>{volume}<extra></extra>",
            showlegend=False))
        fig.add_annotation(x=x, y=event.draft_departed_m, text=f"ΔD {event.delta_draft_m:+.1f} m → {volume}",
                           showarrow=True, arrowhead=0, ax=0, ay=-36, font={"size": 12})
        fig.add_hline(y=event.draft_arrived_m, line_dash="dot", line_color=MUTED_GRAY, line_width=1,
                      annotation_text=f"D_arr {event.draft_arrived_m:.1f} m", annotation_position="bottom right",
                      annotation_font={"size": 10, "color": TEXT_SECONDARY})
    fig.update_layout(
        title=title, height=420, margin={"l": 10, "r": 10, "t": 50 if title else 20, "b": 10},
        hovermode="closest", showlegend=False,
        xaxis={"title": "Empfangszeit (UTC)", "showgrid": False},
        yaxis={"title": "Tiefgang (m)", "zeroline": False, "gridcolor": "rgba(195,194,183,0.12)"})
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Streamlit
# ---------------------------------------------------------------------------------------------------------------------
def _render_estimate(st: Any, est: InjectionEstimate) -> None:
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("ΔD", f"{est.delta_m:+.1f} m", delta=est.direction, delta_color="off")
    m2.metric("Entladeanteil", "n/a" if math.isnan(est.discharged_fraction) else f"{est.discharged_fraction:.0%}")
    m3.metric("LNG (m³)", "n/a" if math.isnan(est.volume_lng_m3) else f"{est.volume_lng_m3:,.0f}")
    m4.metric("Erdgas (Mio m³)", "n/a" if math.isnan(est.gas_mcm) else f"{est.gas_mcm:,.1f}")
    m5.metric("Energie (GWh)", "n/a" if math.isnan(est.energy_gwh) else f"{est.energy_gwh:,.0f}",
              delta=None if math.isnan(est.supply_injection_gwh) else f"{est.supply_injection_gwh:+,.0f} GWh Supply",
              delta_color="off")
    if est.vessel_class is None:
        st.warning("⚠️ Länge unbekannt → keine Klasse, kein Volumen (Detektor-Flag `unknown_dimensions`).")
    if est.clipped:
        st.warning(f"⚠️ |ΔD| {abs(est.delta_m):.1f} m > registrierte Tiefgangsspanne {est.draught_range_m:.1f} m der "
                   f"Klasse `{est.vessel_class}` → Anteil auf 100 % gekappt. Gemeldete Laden-Ballast-Spannen liegen "
                   "bei ≈ 1.9-2.6 m; ein größerer Sprung ist meist eine Korrektur der Crew-Eingabe.")
    if est.below_threshold:
        st.info(f"ℹ️ |ΔD| < Ereignisschwelle {est.threshold_m:.1f} m - der Detektor meldet hier kein Event.")


def render_draft_analytics(*, record_dir: Path = RECORD_DIR, now: pd.Timestamp | None = None,
                           key_prefix: str = "draft") -> None:
    """Draw the draught-analytics tab: vessel picker, draught timeline, live calculator, event ledger."""
    import streamlit as st

    from src.dashboard.components.maritime_gis import read_recent_records

    now = pd.Timestamp.now(tz="UTC") if now is None else now
    st.subheader("📉 Live Unloading & Draft-Drop Analytics")
    lookback_days = st.selectbox("Historie", [7, 14, 30, 60], index=1, key=f"{key_prefix}_lookback",
                                 format_func=lambda d: f"{d} Tage")
    records, problems = read_recent_records(record_dir, now=now, lookback=pd.Timedelta(days=lookback_days))
    for problem in problems:
        st.error(f"AIS-Log-Datei übersprungen: {problem}")
    try:
        detection = detect_events(records, until=now)
    except LngSupplyError as exc:
        logger.error("❌ LNG-Detektor verweigert: %s", exc)
        st.error(f"❌ Detektor fail-closed (Spezifikation/Registry geändert?): {exc}")
        return
    directory = vessel_directory(records, detection)

    selected: int | None = None
    loa: float | None = None
    if directory.empty:
        st.info("ℹ️ Noch kein Liegeplatz-Besuch im Record-Log - die Tiefgangskurve erscheint mit dem ersten Carrier "
                "am Kai. Bis dahin: Rechner im manuellen Modus.")
    else:
        labels = {int(r["mmsi"]): f"{r['ship_name'] or '(ohne Name)'} · MMSI {r['mmsi']} · {r['last_terminal']} · "
                                  f"{'🟠 am Kai' if r['at_berth_now'] else 'ausgelaufen'} · {r['n_events']} Event(s)"
                  for r in frame_records(directory)}
        selected = st.selectbox("Tanker", list(labels), format_func=labels.__getitem__, key=f"{key_prefix}_mmsi")
        row = directory[directory["mmsi"] == selected].iloc[0]
        loa = None if pd.isna(row["loa_m"]) else float(row["loa_m"])
        visits = [v for v in all_visits(detection) if v.mmsi == selected]
        events = [e for e in detection.events if e.mmsi == selected]
        fig = build_draught_figure(draught_series(records, selected), visits, events, now=now,
                                   title=f"{row['ship_name'] or selected} - Tiefgangsverlauf")
        st.plotly_chart(fig, key=f"{key_prefix}_fig")

    st.markdown("#### 🧮 Injektionsrechner (registrierte Detektor-Regel)")
    live = latest_visit_estimate(records, detection, selected, loa_m=loa) if selected is not None else None
    arrival0, departure0, class0 = DEFAULT_CALCULATOR
    if live is not None:
        arrival0, departure0 = live.arrival_m, live.departure_m
        class0 = live.vessel_class or class0
        st.caption(f"Live aus dem letzten Besuch von MMSI {selected}: D_arr {arrival0:.1f} m → zuletzt gemeldet "
                   f"{departure0:.1f} m (Stand {fmt_utc(now, '%H:%M UTC')}).")
    else:
        st.caption("Manueller Modus (Beispiel aus der Mission: 11.5 m → 8.2 m, Klasse modern 170-180k m³).")
    suffix = f"{selected}" if selected is not None else "manual"
    c1, c2, c3 = st.columns(3)
    arrival = c1.number_input("Tiefgang Ankunft (m)", 0.1, MAX_AIS_DRAUGHT_M, float(arrival0), 0.1,
                              key=f"{key_prefix}_arr_{suffix}")
    departure = c2.number_input("Tiefgang aktuell / Abfahrt (m)", 0.1, MAX_AIS_DRAUGHT_M, float(departure0), 0.1,
                                key=f"{key_prefix}_dep_{suffix}")
    names = list(CLASSES_BY_NAME)
    class_name = c3.selectbox("Schiffsklasse", names, index=names.index(class0) if class0 in names else 3,
                              key=f"{key_prefix}_cls_{suffix}",
                              format_func=lambda n: f"{n} ({CLASSES_BY_NAME[n].nominal_capacity_m3:,.0f} m³, "
                                                    f"Spanne {CLASSES_BY_NAME[n].draught_range_m:.1f} m)")
    try:
        _render_estimate(st, estimate_injection(arrival, departure, class_name=class_name))
    except DraftAnalyticsError as exc:
        st.error(str(exc))

    with st.expander(f"Event-Ledger ({len(detection.events)} Events, {len(detection.visits)} geschlossene Besuche)"):
        frame = events_to_frame(detection.events)
        if frame.empty:
            st.caption("Keine Events im Fenster.")
        else:
            st.dataframe(frame, hide_index=True)
        quality = visit_quality_report(detection.visits)
        if not quality.empty:
            st.markdown("**Besuchsqualität je Terminal** (Event-Rate unter auswertbaren Besuchen - erste "
                        "Forward-Test-Statistik, §4q)")
            st.dataframe(quality, hide_index=True)
    st.caption(f"Detektor `{LNG_SPEC.version}` · Schwelle |ΔD| ≥ {LNG_SPEC.event_threshold_m:.1f} m · "
               f"Verweildauer ≥ {LNG_SPEC.min_dwell_hours:.0f} h · Zeitachse = Empfangszeit (UTC).")
