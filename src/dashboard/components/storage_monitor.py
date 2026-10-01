"""Macro regime & storage monitor: AGSI+ fill levels (DE, NL, FR, IT, EU4) in the 5-year seasonal corridor + STI.

Display layer of alt-data module 2 (DOCUMENTATION.md §4p, §4s). It reads the validated AGSI+ table
(``data/fundamental/agsi/storage_daily.parquet`` via ``src.data.agsi_fetcher.load_storage_table`` - checksum and
schema checked) and draws:

* the **seasonal corridor** of one zone: fill level against the min-max band and the mean of the same calendar day in
  the five previous years (the same lag rule as ``agsi_fetcher.seasonal_mean``: D − k years, 29 Feb → 28 Feb, all
  five years required - the band mean *is* ``seasonal_mean_5y_pct``);
* the **Storage Tightness Index** ``sti_pp`` = fill level − 5-year seasonal mean (pp), the index frozen on 2026-09-30
  (§4p) - not redefined here. Regime label = sign of the STI as in trial #7 (``sti_threshold_pp = 0``): STI < 0
  "tight", STI > 0 "loose". Trial #7 (weather × storage on TTF) failed; the label is descriptive.

Causal timing: only gas days published strictly before ``now`` are shown (``available_from_utc`` = D+1 23:00
Europe/Brussels); the headline uses ``storage_asof`` with its staleness limit (4 days).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.dashboard.components.common import (
    DIVERGING_WARM,
    MUTED_GRAY,
    SERIES_AQUA,
    SERIES_BLUE,
    SERIES_ORANGE,
    file_signature,
    fmt_utc,
    records,
)
from src.data.agsi_fetcher import (
    AGGREGATE,
    AGSI_DIR,
    COUNTRIES,
    MANIFEST_NAME,
    QUALITY_OK,
    SEASONAL_YEARS,
    STORAGE_FILE,
    ZONES,
    AgsiDataError,
    load_storage_table,
    read_manifest,
    storage_asof,
)

logger = logging.getLogger(__name__)

REGIME_TIGHT: Final[str] = "tight"
REGIME_LOOSE: Final[str] = "loose"
REGIME_NA: Final[str] = "n/a"
STI_REGIME_THRESHOLD_PP: Final[float] = 0.0       # trial #7 convention (weather_storage_alpha.SPEC.sti_threshold_pp)
ZONE_COLOURS: Final[dict[str, str]] = {"DE": SERIES_BLUE, "NL": SERIES_ORANGE, "FR": SERIES_AQUA, "IT": "#c98500",
                                       AGGREGATE: "#ffffff"}
HEADLINE_COLUMNS: Final[tuple[str, ...]] = (
    "zone", "gas_day", "available_from_utc", "full_pct", "seasonal_mean_5y_pct", "sti_pp", "regime",
    "sti_percentile", "fill_change_7d_pp", "net_injection_gwh_d", "stale")


class StorageMonitorError(ValueError):
    """Invalid monitor input (naive time, unknown zone)."""


def _require_tz(ts: pd.Timestamp) -> None:
    if ts.tzinfo is None:
        raise StorageMonitorError("Zeitpunkte müssen zeitzonenbehaftet sein (UTC).")


def published_before(table: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Rows whose gas day was published strictly before ``now`` (no future vintage on screen)."""
    _require_tz(now)
    available = pd.DatetimeIndex(pd.to_datetime(table["available_from_utc"], utc=True))
    return table[np.asarray(available < now)].copy()


def zone_frame(table: pd.DataFrame, zone: str) -> pd.DataFrame:
    """One zone, sorted by gas day.

    Raises:
        StorageMonitorError: unknown zone.
    """
    if zone not in ZONES:
        raise StorageMonitorError(f"Unbekannte Zone {zone!r} (erlaubt: {ZONES}).")
    return table[table["zone"] == zone].sort_values("gas_day", kind="stable").reset_index(drop=True)


def seasonal_band(frame: pd.DataFrame, years: int = SEASONAL_YEARS) -> pd.DataFrame:
    """Per gas day: fill level and min / max / mean of the same calendar day in each of the ``years`` previous years.

    NaN band unless all ``years`` values exist (the ``seasonal_mean`` rule); ``band_mean`` equals the stored
    ``seasonal_mean_5y_pct``.
    """
    days = pd.DatetimeIndex(frame["gas_day"])
    full = pd.Series(frame["full_pct"].to_numpy(dtype=float), index=days)
    lagged = np.vstack([full.reindex(days - pd.DateOffset(years=k)).to_numpy(dtype=float)
                        for k in range(1, years + 1)])
    complete = np.isfinite(lagged).all(axis=0)
    with np.errstate(invalid="ignore"):
        lo = np.where(complete, lagged.min(axis=0), np.nan)
        hi = np.where(complete, lagged.max(axis=0), np.nan)
        mean = np.where(complete, lagged.mean(axis=0), np.nan)
    return pd.DataFrame({"gas_day": days, "full_pct": full.to_numpy(), "band_min": lo, "band_max": hi,
                         "band_mean": mean,
                         "seasonal_mean_5y_pct": frame["seasonal_mean_5y_pct"].to_numpy(dtype=float),
                         "sti_pp": frame["sti_pp"].to_numpy(dtype=float)})


def regime_of(sti_pp: float) -> str:
    """Sign of the STI (trial #7 convention): < 0 tight, > 0 loose, NaN / 0 → n/a."""
    if not math.isfinite(sti_pp) or sti_pp == STI_REGIME_THRESHOLD_PP:
        return REGIME_NA
    return REGIME_TIGHT if sti_pp < STI_REGIME_THRESHOLD_PP else REGIME_LOOSE


def storage_headline(table: pd.DataFrame, now: pd.Timestamp, zones: Sequence[str] = ZONES) -> pd.DataFrame:
    """As-of state per zone at ``now`` (``HEADLINE_COLUMNS``).

    ``sti_percentile`` = share of all earlier valid gas days (≤ the shown gas day) whose STI is ≤ the current one -
    descriptive, no threshold. ``fill_change_7d_pp`` = fill level change over the 7 gas days before the shown day.
    """
    _require_tz(now)
    rows: list[dict[str, Any]] = []
    for zone in zones:
        frame = zone_frame(table, zone)
        asof = storage_asof(frame, pd.DatetimeIndex([now])).iloc[0]
        gas_day = asof["gas_day"]
        sti = float(asof["sti_pp"])
        percentile = change = injection = math.nan
        if pd.notna(gas_day) and math.isfinite(sti):
            past = frame[(pd.DatetimeIndex(frame["gas_day"]) <= gas_day) & (frame["quality"] == QUALITY_OK)]
            history = past["sti_pp"].to_numpy(dtype=float)
            history = history[np.isfinite(history)]
            percentile = float((history <= sti + 1e-12).mean()) if history.size else math.nan
            full = past.set_index("gas_day")["full_pct"]
            week_ago = pd.Timestamp(gas_day) - pd.Timedelta(days=7)
            if week_ago in full.index and math.isfinite(float(full.loc[week_ago])):
                change = float(asof["full_pct"]) - float(full.loc[week_ago])
            injection = float(past["net_injection_gwh_d"].iloc[-1]) if len(past) else math.nan
        rows.append({"zone": zone, "gas_day": gas_day, "available_from_utc": asof["available_from_utc"],
                     "full_pct": float(asof["full_pct"]), "seasonal_mean_5y_pct": float(asof["seasonal_mean_5y_pct"]),
                     "sti_pp": sti, "regime": regime_of(sti), "sti_percentile": percentile,
                     "fill_change_7d_pp": change, "net_injection_gwh_d": injection, "stale": bool(asof["stale"])})
    return pd.DataFrame(rows, columns=list(HEADLINE_COLUMNS))


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------
def _window(frame: pd.DataFrame, start: pd.Timestamp | None) -> pd.DataFrame:
    if start is None:
        return frame
    naive = start.tz_convert("UTC").tz_localize(None) if start.tzinfo is not None else start
    return frame[np.asarray(pd.DatetimeIndex(frame["gas_day"]) >= naive)]


def build_corridor_figure(band: pd.DataFrame, zone: str, *, start: pd.Timestamp | None = None) -> go.Figure:
    """Fill level vs. the 5-year min-max corridor and mean (one zone)."""
    data = _window(band, start)
    x = pd.DatetimeIndex(data["gas_day"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=data["band_max"], mode="lines", line={"width": 0}, hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=data["band_min"], mode="lines", line={"width": 0}, fill="tonexty",
                             fillcolor="rgba(139,138,132,0.28)", name=f"{SEASONAL_YEARS}-J-Korridor (min-max)",
                             hovertemplate="Korridor min %{y:.1f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=data["band_mean"], mode="lines",
                             line={"width": 1.5, "dash": "dash", "color": MUTED_GRAY},
                             name=f"{SEASONAL_YEARS}-J-Mittel", hovertemplate="5-J-Mittel %{y:.1f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=data["full_pct"], mode="lines", line={"width": 2.5, "color": SERIES_BLUE},
                             name=f"Füllstand {zone}", customdata=data[["sti_pp"]].to_numpy(),
                             hovertemplate="%{x|%d.%m.%Y}<br>Füllstand %{y:.1f} %<br>STI %{customdata[0]:+.1f} pp"
                                           "<extra></extra>"))
    fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 30, "b": 10}, hovermode="x unified",
                      legend={"orientation": "h", "y": 1.08, "x": 0},
                      yaxis={"title": "Füllstand (% WGV)", "range": [0, 105],
                             "gridcolor": "rgba(195,194,183,0.12)"},
                      xaxis={"title": "Gastag", "showgrid": False})
    return fig


def build_sti_figure(table: pd.DataFrame, zones: Sequence[str] = ZONES, *,
                     start: pd.Timestamp | None = None) -> go.Figure:
    """STI (pp) per zone; EU4 bold; the tight half-plane (STI < 0) shaded."""
    fig = go.Figure()
    fig.add_hrect(y0=-100, y1=0, fillcolor=DIVERGING_WARM, opacity=0.06, line_width=0)
    fig.add_hline(y=0, line_color=MUTED_GRAY, line_width=1)
    for zone in zones:
        data = _window(zone_frame(table, zone), start)
        bold = zone == AGGREGATE
        fig.add_trace(go.Scatter(
            x=pd.DatetimeIndex(data["gas_day"]), y=data["sti_pp"], mode="lines", name=zone,
            line={"width": 3 if bold else 1.5, "color": ZONE_COLOURS.get(zone, MUTED_GRAY)},
            hovertemplate=f"{zone} " + "%{y:+.1f} pp<extra></extra>"))
    values = pd.concat([_window(zone_frame(table, z), start)["sti_pp"] for z in zones])
    finite = values[np.isfinite(values.to_numpy(dtype=float))]
    bound = max(5.0, float(finite.abs().max()) * 1.1) if len(finite) else 30.0
    fig.update_layout(height=340, margin={"l": 10, "r": 10, "t": 30, "b": 10}, hovermode="x unified",
                      legend={"orientation": "h", "y": 1.1, "x": 0},
                      yaxis={"title": "STI = Füllstand − 5-J-Mittel (pp)", "range": [-bound, bound],
                             "gridcolor": "rgba(195,194,183,0.12)", "zeroline": False},
                      xaxis={"title": "Gastag", "showgrid": False})
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Streamlit
# ---------------------------------------------------------------------------------------------------------------------
def render_storage_monitor(*, agsi_dir: Path = AGSI_DIR, now: pd.Timestamp | None = None,
                           key_prefix: str = "storage") -> None:
    """Draw the storage tab: KPI row per zone, seasonal corridor, STI chart."""
    import streamlit as st

    @st.cache_resource(max_entries=2, show_spinner="AGSI+-Tabelle wird geprüft …")
    def _cached_table(signature: tuple[tuple[str, int, int], ...], directory: str) -> pd.DataFrame:
        return load_storage_table(directory=Path(directory))

    now = pd.Timestamp.now(tz="UTC") if now is None else now
    st.subheader("🛢️ Macro Regime & Storage Monitor - AGSI+")
    try:
        table = _cached_table(file_signature([agsi_dir / STORAGE_FILE, agsi_dir / MANIFEST_NAME]), str(agsi_dir))
    except (AgsiDataError, OSError, ValueError) as exc:
        logger.error("❌ AGSI+-Tabelle nicht ladbar: %s", exc)
        st.error(f"❌ AGSI+-Speichertabelle nicht verfügbar: {exc}\n\n"
                 "Aufbauen/aktualisieren: `AGSI_API_KEY=… python3 -m src.data.agsi_fetcher --update` "
                 "(oder `--build` aus dem Rohcache).")
        return
    visible = published_before(table, now)
    head = storage_headline(visible, now)
    cols = st.columns(len(head))
    for col, row in zip(cols, records(head), strict=True):
        zone_name, full, regime = str(row["zone"]), float(row["full_pct"]), str(row["regime"])
        if not math.isfinite(full):
            col.metric(zone_name, "n/a", delta="veraltet" if row["stale"] else None, delta_color="off")
            continue
        icon = "🔴" if regime == REGIME_TIGHT else "🔵" if regime == REGIME_LOOSE else "⚪"
        col.metric(f"{zone_name} · {icon} {regime}", f"{full:.1f} %", delta=f"{row['sti_pp']:+.1f} pp vs. 5J",
                   help=f"Gastag {fmt_utc(row['gas_day'], '%Y-%m-%d')} · STI-Perzentil {row['sti_percentile']:.0%} "
                        f"(seit Datenbeginn) · Δ7d {row['fill_change_7d_pp']:+.1f} pp · netto "
                        f"{row['net_injection_gwh_d']:,.0f} GWh/d")
    try:
        built = read_manifest(agsi_dir).get("generated_at_utc")
    except (AgsiDataError, OSError, ValueError) as exc:
        logger.warning("⚠️  AGSI+-Manifest nicht lesbar: %s", exc)
        built = None
    st.caption(f"Stand: Gastag {fmt_utc(head['gas_day'].max(), '%Y-%m-%d')} (publiziert D+1 23:00 Brüssel) · "
               f"Tabelle gebaut {built or 'unbekannt'} · Regime = Vorzeichen des STI (Konvention Trial #7, FAIL) - "
               "deskriptiv, kein Signal. Aktualisieren: `python3 -m src.data.agsi_fetcher --update`.")
    c1, c2 = st.columns([1, 1])
    zone = c1.radio("Zone", list(ZONES), index=list(ZONES).index(AGGREGATE), horizontal=True,
                    key=f"{key_prefix}_zone")
    years = c2.radio("Zeitraum", [1, 2, 5], index=1, horizontal=True, key=f"{key_prefix}_years",
                     format_func=lambda y: f"{y} J")
    start = now.tz_convert("UTC").tz_localize(None).normalize() - pd.DateOffset(years=years)
    band = seasonal_band(zone_frame(visible, zone))
    st.plotly_chart(build_corridor_figure(band, zone, start=start), key=f"{key_prefix}_corridor")
    st.markdown("##### Storage Tightness Index (STI, pp)")
    st.plotly_chart(build_sti_figure(visible, [*COUNTRIES, AGGREGATE], start=start), key=f"{key_prefix}_sti")
    with st.expander("Tabelle (Headline je Zone)"):
        st.dataframe(head, hide_index=True)
