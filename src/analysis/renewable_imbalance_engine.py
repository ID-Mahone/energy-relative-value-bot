"""Frontier 3 - renewable imbalance & grid shock engine: wind/solar forecast errors (ENTSO-E) → EUR utility returns.

Exploratory measurement on 1H and daily bars, **not a DSR trial**. Question: when realised wind or solar generation of a
zone deviates strongly from its day-ahead forecast (Actual − Forecast, ENTSO-E A75 vs. A69), do flexible generators
gain (under-supply, "Dunkelflaute") and pure-play renewables lose (over-supply, cannibalisation) - intraday until the
17:30 close or at the EOD horizon T+1 / T+2 - by more than the round-trip cost?

Status and governance
---------------------
* The whole specification (``SPEC``, hashed into every report) is frozen and committed before the first run on real
  equity returns (blind analysis as in DOCUMENTATION.md §4g-§4j); earlier runs use synthetic prices on the real
  timestamps and the real imbalance data (``--plumbing``). Changing ``SPEC`` after the real run is a new, documented
  research decision.
* 2018-2026 lies inside the consumed holdout of the EUR sleeve (§4d) and the 1h window 2024-09 → 2026-09 inside the
  window of Frontier 1: this is dev work. Performance metrics (Sharpe, PSR, DSR at N = ``dsr_reference_trials``) are
  **informational**; nothing is written to ``data/dsr_trial_log.json``. A PASS would only qualify the rule for a
  pre-registered forward paper trial - it is never a live signal or veto.

Signal (``imbalance_fetcher`` data layer, hard-checked per trade, ``ImbalanceStudyError`` on any violation)
-----------------------------------------------------------------------------------------------------------
* Per zone z, generation type g (strictly separate: solar, wind onshore, wind offshore) and local day d, the window
  deviation Δ_w(d) = mean over the hours of window w of (Actual − Forecast_DA) in MW; windows (CET/CEST):
  ``pre`` 08:00-12:00 ("Pre-Market", before the SDAC results) and ``post`` 12:00-16:00 ("Post-Auction").
  A window is valid iff every hour has actual and forecast, no hour shows an actual of exactly 0 MW against a
  forecast ≥ 100 MW (feed outage, not weather) and the actual is not constant over the window (frozen feed).
* z_w(d) = (Δ_w(d) − mean) / sd over the valid windows of the ``z_lookback_days`` calendar days strictly before d
  (≥ ``z_min_obs``) - de-meaned, so a persistent forecast bias is no shock.
* Shock A (under-supply / Dunkelflaute): z ≤ −2.0. Shock B (over-supply / cannibalisation): z ≥ +2.0.
* Publication (Regulation 543/2013, regulatory bounds, not measurements): day-ahead forecast by D−1 18:00, actual
  generation ≤ 1 h after each MTU → Δ_pre is known at 13:00, Δ_post at 17:00 CET/CEST on d.

Hypothesis mapping (registered before any return contact, ``SPEC.links``)
-------------------------------------------------------------------------
* Group A - flexible peakers / hydro, **long on shock A**: RWE.DE (DE_LU), VER.VI (DE_LU: Austrian hydro/storage
  sells into the coupled DE-AT market; AT has no imbalance series here), ENGI.PA (FR); all generation types of the
  zone (DE_LU: solar, wind onshore, wind offshore; FR: solar, wind onshore).
* Group B - pure-play renewables, **short on shock B**, only the types they own: EDPR.LS (ES wind onshore + solar),
  SLR.MC (ES solar), ERG.MI (FR wind onshore - the home market IT is out of scope; France is ERG's largest wind market
  outside Italy, fit "partial").
* FR offshore wind (from late 2022, capacity ramp from zero) is stored but not tested.

Trades (cells = window | entry → exit)
--------------------------------------
* Intraday (1h store, ``intraday_fetcher``, 2024-09-30 → 2026-09-25): ``pre|E1→C0`` = open of the first 1h bar
  starting at or after 13:00 (VER.VI 13:55) → official close 17:30 (primary); ``pre|E2→C0`` = close of that bar →
  17:30 (latency). ``post`` has no intraday cell (known at 17:00).
* EOD (daily snapshot, adjusted, 2018 → 2026-09-25): ``C0→C1`` / ``C0→C2`` = official close of d → close of the next
  1st / 2nd live session of the ticker (pre and post, primary); ``post|O1→C1`` / ``post|O1→C2`` = official open of the
  next session → close (latency: ≥ 16 h after the regulatory bound).
* Diagnostics (not tradable): day 0 ``C−1→C0`` (both windows) and intraday ``O0→12:00`` (pre: the window itself).
* Excess returns: intraday market model vs. EURO STOXX 50 1h (β from 60 prior sessions, ≥ 40, [0, 2]); EOD vs. the
  equal-weighted EUR sleeve outside the ticker's power region (§4g), β from 250 prior grid days (≥ 120, [0, 2]).
* Costs per round trip: spread 35 bps (band 30-40; EDGE on the 1h bars for the intraday cells) + commission
  2 × 2.50 EUR at 5 000 EUR = 10 bps + FTT on overnight trades only (purchase leg via ``cost_model``: long → buy at
  entry, short → cover at exit). Short borrow not modelled.

Statistics and verdict
----------------------
* Date-clustered inference: mean signed return per signal day; standard error = max(Newey-West (5 lags), iid) and
  Student-t p (n_dates − 1 df) - Newey-West alone produced t > 5 on 13 dates of a synthetic null before the freeze;
  Benjamini-Hochberg (q = 5 %) over **one family per return type**: every group × type hypothesis and every ticker
  link × all eight cells (tests with < 10 trades or < 10 dates carry no p-value).
* Pre-registered verdict per group × type × primary cell (25): PASS iff (1) gross signed mean > 0 with t ≥ 1.96 and
  p_BH < 5 %, (2) mean net per trade > 0 at the primary cost, (3) excess signed mean > 0, (4) both sub-periods > 0,
  (5) the latency variant of the cell (if any) > 0, (6) at least ``min_obs`` trades on ``min_dates`` dates.
  Otherwise FAIL.
* Diagnostics (nominal p only): day-0 reaction, opposite shock with the same position (control), thresholds ±1.5σ /
  ±2.5σ, intraday forecast (A40) instead of day-ahead, cost scenarios, informational strategy view (cap 3 by |z|).

Usage::

    python3 -m src.analysis.renewable_imbalance_engine                 # real run → JSON + Markdown
    python3 -m src.analysis.renewable_imbalance_engine --no-write      # print only
    python3 -m src.analysis.renewable_imbalance_engine --plumbing 7    # synthetic prices on the real timestamps
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.analysis.cost_model import DEFAULT_TAX_MODEL, TransactionTaxModel
from src.analysis.intraday_auction_impulse import (
    ImpulseInputs,
    ImpulseSpec,
    benchmark_prices,
    edge_spread_bps,
    session_points,
)
from src.analysis.intraday_auction_impulse import synthetic_inputs as intraday_synthetic_inputs
from src.analysis.power_lead_lag_analysis import REGION_OF_ZONE, grid_returns, leave_region_out_benchmark, trading_grid
from src.config import DATA_DIR, PROJECT_ROOT
from src.data.daily_fetcher import latest_snapshot_dir, load_snapshot
from src.data.daily_universe import EU_UTILITY_UNIVERSE
from src.data.entsoe_fetcher import MARKET_TZ
from src.data.imbalance_fetcher import (
    IMBALANCE_DIR,
    PCT_FLOOR_MW,
    load_imbalance,
    resolve_imbalance_zone,
)
from src.data.imbalance_fetcher import read_manifest as read_imbalance_manifest
from src.data.intraday_fetcher import DAILY_INTERVAL, HOURLY_INTERVAL, INTRADAY_DIR, LOCAL_TZ, load_bars
from src.data.intraday_fetcher import read_manifest as read_intraday_manifest
from src.data.power_zone_mapping import assignment_for
from src.monitoring.code_version import read_git_commit
from src.research.dsr_calculator import calculate_dsr

logger = logging.getLogger(__name__)

SUMMARY_PATH: Final[Path] = DATA_DIR / "fundamental" / "imbalance_summary.json"
REPORT_PATH: Final[Path] = PROJECT_ROOT / "docs" / "RENEWABLE_IMBALANCE_RESULTS.md"
MANUAL_BEGIN: Final[str] = "<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->"
MANUAL_END: Final[str] = "<!-- MANUAL-END -->"

GROUP_A: Final[str] = "A"
GROUP_B: Final[str] = "B"
GROUP_LABEL: Final[dict[str, str]] = {GROUP_A: "A: Flex/Hydro long bei Unterdeckung",
                                      GROUP_B: "B: Renewables short bei Überdeckung"}
RETURN_RAW: Final[str] = "raw"
RETURN_EXCESS: Final[str] = "excess"
KIND_HYPOTHESIS: Final[str] = "hypothesis"
KIND_CONTROL: Final[str] = "opposite_shock"
LEVEL_GROUP: Final[str] = "group_type"
LEVEL_LINK: Final[str] = "link"
BENCHMARK_TICKER: Final[str] = "^STOXX50E"
INTRADAY_ENTRIES: Final[frozenset[str]] = frozenset({"E1", "E2"})


class ImbalanceStudyError(ValueError):
    """Inputs violate the causal timing or the data contract of the study."""


def _clock(value: str) -> pd.Timedelta:
    hours, minutes = (int(part) for part in value.split(":"))
    return pd.Timedelta(hours=hours, minutes=minutes)


@dataclass(frozen=True, slots=True)
class ImbalanceSpec:
    """Pre-registered specification (frozen 2026-09-28 before the first run on real equity returns).

    Attributes:
        zones / gen_types: Zones of the data layer and the generation types tested per zone (strictly separate).
        forecast_basis / sensitivity_forecast_basis: Forecast behind Δ (``da`` = A69 day-ahead; ``id`` = intraday).
        windows: (label, start, end) in CET/CEST; hours whose local start lies in [start, end).
        actual_publication_lag_minutes: Regulatory bound after the MTU end (asserted against the data layer).
        zero_glitch_forecast_mw: An actual of exactly 0 MW against a forecast ≥ this marks a feed outage.
        z_lookback_days / z_min_obs: Calendar days strictly before d for the mean/sd of Δ, minimum valid windows.
        z_threshold / sensitivity_thresholds: Shock threshold in σ and the reported alternatives.
        links: (group, ticker, zone, gen_type, fit) - the hypothesis mapping.
        group_shock / group_direction: Shock sign (−1: z ≤ −thr, +1: z ≥ +thr) and position (+1 long, −1 short).
        cells: (name, window, entry, exit); entries E1/E2 (1h), C0 (close d), O1 (open next session); exits C0/C1/C2.
        primary_cells / latency_of: Verdict cells and their latency variant.
        diagnostic_windows: Non-tradable day-0 windows (name, window, start, end).
        first_day / last_day: Signal days (EOD sample; the 1h store bounds the intraday sample).
        publication_local / latest_entry_local / placebo_end_local / min_last_bar_local: 1h price picking (as §4i).
        close_local / open_local: Official auction times of the EOD entries (CET/CEST).
        max_session_gap_days: Longest calendar gap between two sessions of a ticker that still yields a return.
        spread_bps_primary / spread_bps_band / commission_* / notional_*: Cost model.
        edge_window_sessions / edge_min_sessions: Causal EDGE estimate on 1h bars (intraday cells).
        intraday_beta_* / eod_beta_*: Market models (window, minimum observations, bounds).
        hac_lags / se_rule / p_distribution: Inference on the per-date means: standard error = max(Newey-West with
            min(hac_lags, n−2) lags, iid) - Newey-West alone understates the error on few dates with negative sample
            autocorrelation (found in the synthetic null before the freeze) -, p from Student-t with n_dates − 1 df.
        fdr_q / t_critical / min_obs / min_dates: BH level, verdict t, minimum trades and signal dates per test.
        eod_subperiods / intraday_subperiods: (label, first day, last day) of the signal days.
        max_concurrent_positions: Cap of the informational strategy view (ranked by |z|).
        dsr_reference_trials: N of the informational DSR (5 registered trials + 25 verdict hypotheses).
        trading_days_per_year: Annualisation.
    """

    version: str = "imbalance-v1-2026-09-28"
    zones: tuple[str, ...] = ("DE_LU", "ES", "FR")
    gen_types: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("DE_LU", ("solar", "wind_onshore", "wind_offshore")), ("ES", ("solar", "wind_onshore")),
        ("FR", ("solar", "wind_onshore")))
    forecast_basis: str = "da"
    sensitivity_forecast_basis: str = "id"
    windows: tuple[tuple[str, str, str], ...] = (("pre", "08:00", "12:00"), ("post", "12:00", "16:00"))
    actual_publication_lag_minutes: int = 60
    zero_glitch_forecast_mw: float = PCT_FLOOR_MW
    z_lookback_days: int = 60
    z_min_obs: int = 40
    z_threshold: float = 2.0
    sensitivity_thresholds: tuple[float, ...] = (1.5, 2.5)
    links: tuple[tuple[str, str, str, str, str], ...] = (
        (GROUP_A, "RWE.DE", "DE_LU", "solar", "partial"),
        (GROUP_A, "RWE.DE", "DE_LU", "wind_onshore", "partial"),
        (GROUP_A, "RWE.DE", "DE_LU", "wind_offshore", "partial"),
        (GROUP_A, "VER.VI", "DE_LU", "solar", "partial"),
        (GROUP_A, "VER.VI", "DE_LU", "wind_onshore", "partial"),
        (GROUP_A, "VER.VI", "DE_LU", "wind_offshore", "partial"),
        (GROUP_A, "ENGI.PA", "FR", "solar", "partial"),
        (GROUP_A, "ENGI.PA", "FR", "wind_onshore", "partial"),
        (GROUP_B, "EDPR.LS", "ES", "wind_onshore", "partial"),
        (GROUP_B, "EDPR.LS", "ES", "solar", "partial"),
        (GROUP_B, "SLR.MC", "ES", "solar", "high"),
        (GROUP_B, "ERG.MI", "FR", "wind_onshore", "partial"),
    )
    group_shock: tuple[tuple[str, int], ...] = ((GROUP_A, -1), (GROUP_B, 1))
    group_direction: tuple[tuple[str, int], ...] = ((GROUP_A, 1), (GROUP_B, -1))
    cells: tuple[tuple[str, str, str, str], ...] = (
        ("pre|E1→C0", "pre", "E1", "C0"), ("pre|E2→C0", "pre", "E2", "C0"),
        ("pre|C0→C1", "pre", "C0", "C1"), ("pre|C0→C2", "pre", "C0", "C2"),
        ("post|C0→C1", "post", "C0", "C1"), ("post|C0→C2", "post", "C0", "C2"),
        ("post|O1→C1", "post", "O1", "C1"), ("post|O1→C2", "post", "O1", "C2"))
    primary_cells: tuple[str, ...] = ("pre|E1→C0", "pre|C0→C1", "pre|C0→C2", "post|C0→C1", "post|C0→C2")
    latency_of: tuple[tuple[str, str], ...] = (
        ("pre|E1→C0", "pre|E2→C0"), ("post|C0→C1", "post|O1→C1"), ("post|C0→C2", "post|O1→C2"))
    diagnostic_windows: tuple[tuple[str, str, str, str], ...] = (
        ("pre|O0→12:00", "pre", "O0", "12:00"), ("pre|C−1→C0", "pre", "C-1", "C0"),
        ("post|C−1→C0", "post", "C-1", "C0"))
    first_day: str = "2018-01-01"
    last_day: str = "2026-09-25"
    publication_local: str = "13:00"
    latest_entry_local: str = "14:00"
    placebo_end_local: str = "12:00"
    min_last_bar_local: str = "16:55"
    close_local: str = "17:30"
    open_local: str = "09:00"
    max_session_gap_days: int = 10
    spread_bps_primary: float = 35.0
    spread_bps_band: tuple[float, float] = (30.0, 40.0)
    commission_per_order_eur: float = 2.50
    orders_per_round_trip: int = 2
    notional_eur: float = 5_000.0
    notional_sensitivity_eur: tuple[float, ...] = (2_500.0, 10_000.0)
    edge_window_sessions: int = 20
    edge_min_sessions: int = 10
    intraday_beta_window: int = 60
    intraday_beta_min_obs: int = 40
    eod_beta_window: int = 250
    eod_beta_min_obs: int = 120
    beta_bounds: tuple[float, float] = (0.0, 2.0)
    hac_lags: int = 5
    se_rule: str = "max(newey_west, iid)"
    p_distribution: str = "student_t(n_dates-1)"
    fdr_q: float = 0.05
    t_critical: float = 1.96
    min_obs: int = 10
    min_dates: int = 10
    eod_subperiods: tuple[tuple[str, str, str], ...] = (
        ("2018-2021", "2018-01-01", "2021-12-31"), ("2022-2026", "2022-01-01", "2026-12-31"))
    intraday_subperiods: tuple[tuple[str, str, str], ...] = (
        ("2024-10→2025-09", "2024-09-01", "2025-09-30"), ("2025-10→2026-09", "2025-10-01", "2026-12-31"))
    max_concurrent_positions: int = 3
    dsr_reference_trials: int = 30
    trading_days_per_year: int = 252

    def __post_init__(self) -> None:
        types = dict(self.gen_types)
        if set(types) != set(self.zones):
            raise ValueError("gen_types muss jede Zone genau einmal enthalten.")
        for zone in self.zones:
            stored = resolve_imbalance_zone(zone).gen_types
            if not set(types[zone]) <= set(stored):
                raise ValueError(f"{zone}: Typen {types[zone]} nicht im Datenlayer {stored}.")
        for group, ticker, zone, gen, fit in self.links:
            if group not in (GROUP_A, GROUP_B) or zone not in types or gen not in types[zone]:
                raise ValueError(f"Ungültiger Link {(group, ticker, zone, gen)}.")
            if fit not in ("high", "partial"):
                raise ValueError(f"fit {fit!r} ungültig.")
        if len({(t, g) for _, t, _, g, _ in self.links}) != len(self.links):
            raise ValueError("Links müssen je Titel × Typ eindeutig sein.")
        in_a = {ticker for group, ticker, *_rest in self.links if group == GROUP_A}
        in_b = {ticker for group, ticker, *_rest in self.links if group == GROUP_B}
        if in_a & in_b:
            raise ValueError("Ein Titel darf nur einer Gruppe angehören.")
        if dict(self.group_shock).keys() != {GROUP_A, GROUP_B} or dict(self.group_direction).keys() != {GROUP_A,
                                                                                                          GROUP_B}:
            raise ValueError("group_shock/group_direction unvollständig.")
        names = [c[0] for c in self.cells]
        windows = {w for w, _, _ in self.windows}
        if len(set(names)) != len(names) or not set(self.primary_cells) <= set(names):
            raise ValueError("Zellen nicht eindeutig oder Primärzelle unbekannt.")
        for name, window, entry, exit_ in self.cells:
            if window not in windows or entry not in ("E1", "E2", "C0", "O1") or exit_ not in ("C0", "C1", "C2"):
                raise ValueError(f"Zelle {name} ungültig.")
            if (entry in INTRADAY_ENTRIES) != (exit_ == "C0"):
                raise ValueError(f"Zelle {name}: Intraday-Einstieg nur mit Ausstieg C0.")
            if entry in INTRADAY_ENTRIES and window != "pre":
                raise ValueError(f"Zelle {name}: Intraday nur für das Vormittagsfenster (Δ_post erst 17:00 bekannt).")
        for primary, latency in self.latency_of:
            if primary not in self.primary_cells or latency not in names or latency in self.primary_cells:
                raise ValueError(f"Latenz-Zuordnung {primary} → {latency} ungültig.")
        for label, start, end in self.windows:
            if not _clock(start) < _clock(end):
                raise ValueError(f"Fenster {label}: Start ≥ Ende.")
        pre_end = dict((w, e) for w, _, e in self.windows)["pre"]
        if _clock(pre_end) + pd.Timedelta(minutes=self.actual_publication_lag_minutes) > _clock(self.publication_local):
            raise ValueError("Einstieg E1 läge vor der Veröffentlichung des Vormittagsfensters.")
        post_end = dict((w, e) for w, _, e in self.windows)["post"]
        if _clock(post_end) + pd.Timedelta(minutes=self.actual_publication_lag_minutes) > _clock(self.close_local):
            raise ValueError("Schlusskurs läge vor der Veröffentlichung des Nachmittagsfensters.")
        if not self.z_min_obs <= self.z_lookback_days or self.z_threshold <= 0:
            raise ValueError("z-Fenster/Schwelle ungültig.")
        lo, hi = self.spread_bps_band
        if not 0 <= lo <= self.spread_bps_primary <= hi:
            raise ValueError("Primärspread muss im Band liegen.")
        if self.dsr_reference_trials < 1 or self.min_obs < 3 or self.min_dates < 3:
            raise ValueError("dsr_reference_trials ≥ 1, min_obs ≥ 3 und min_dates ≥ 3 verlangt.")
        if self.se_rule != "max(newey_west, iid)" or self.p_distribution != "student_t(n_dates-1)":
            raise ValueError("Nur die registrierte Inferenz ist implementiert.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification (printed in every report)."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def commission_bps(self, notional_eur: float | None = None) -> float:
        """Round-trip commission in bps of the notional."""
        notional = self.notional_eur if notional_eur is None else notional_eur
        return 1e4 * self.orders_per_round_trip * self.commission_per_order_eur / notional

    @property
    def tickers(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(t for _, t, *_ in self.links))

    def types_of(self, zone: str) -> tuple[str, ...]:
        return dict(self.gen_types)[zone]

    def window_bounds(self, window: str) -> tuple[str, str]:
        for label, start, end in self.windows:
            if label == window:
                return start, end
        raise KeyError(window)

    def cell(self, name: str) -> tuple[str, str, str]:
        for cell_name, window, entry, exit_ in self.cells:
            if cell_name == name:
                return window, entry, exit_
        raise KeyError(name)

    def hypotheses(self) -> list[tuple[str, str]]:
        """(group, gen_type) pairs in registry order."""
        return list(dict.fromkeys((g, gen) for g, _, _, gen, _ in self.links))

    def impulse_spec(self) -> ImpulseSpec:
        """§4i price-picking rules with this study's clocks (session points, EDGE, benchmark timing)."""
        return ImpulseSpec(version=f"{self.version}/1h", tickers=self.tickers, benchmark=BENCHMARK_TICKER,
                           publication_local=self.publication_local, placebo_end_local=self.placebo_end_local,
                           latest_entry_local=self.latest_entry_local, min_last_bar_local=self.min_last_bar_local,
                           spread_bps_primary=self.spread_bps_primary, spread_bps_band=self.spread_bps_band,
                           edge_window_sessions=self.edge_window_sessions, edge_min_sessions=self.edge_min_sessions,
                           beta_window_sessions=self.intraday_beta_window, beta_min_obs=self.intraday_beta_min_obs,
                           beta_bounds=self.beta_bounds, hac_lags=self.hac_lags)


SPEC: Final[ImbalanceSpec] = ImbalanceSpec()


def _group_shock(spec: ImbalanceSpec, group: str) -> int:
    return dict(spec.group_shock)[group]


def _group_direction(spec: ImbalanceSpec, group: str) -> int:
    return dict(spec.group_direction)[group]


def link_table(spec: ImbalanceSpec = SPEC) -> pd.DataFrame:
    """The registered hypothesis mapping with the registered price zone of each ticker (``power_zone_mapping``)."""
    rows = []
    for group, ticker, zone, gen, fit in spec.links:
        a = assignment_for(ticker)
        rows.append({"group": group, "ticker": ticker, "zone": zone, "gen_type": gen, "fit": fit,
                     "price_zone": a.zone, "exposure": a.exposure, "shock": _group_shock(spec, group),
                     "direction": _group_direction(spec, group)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Signal: window deviation and its causal z-score
# ---------------------------------------------------------------------------------------------------------------------
def local_stamp(days: pd.DatetimeIndex | Sequence[Any], clock: str) -> pd.DatetimeIndex:
    """Europe/Berlin timestamps at wall-clock ``clock`` on tz-naive days (DST-aware)."""
    return (pd.DatetimeIndex(days).as_unit("ns").normalize() + _clock(clock)).tz_localize(LOCAL_TZ)


def window_deviation(frame: pd.DataFrame, gen_type: str, window: str, spec: ImbalanceSpec = SPEC, *,
                     basis: str | None = None) -> pd.DataFrame:
    """Per CET/CEST day: window means of actual and forecast, Δ = actual − forecast (MW), Δ %, validity, publication.

    Returns:
        Frame indexed by the naive local day with ``actual_mw``, ``forecast_mw``, ``delta_mw`` / ``delta_pct`` (NaN if
        invalid), ``valid``, ``glitch``, ``frozen``, ``n_hours``, ``known_utc`` (latest actual publication bound of the
        window) and ``forecast_published_max_utc``.
    """
    basis = basis or spec.forecast_basis
    start, end = spec.window_bounds(window)
    lo, hi = _clock(start) / pd.Timedelta(minutes=1), _clock(end) / pd.Timedelta(minutes=1)
    local = pd.DatetimeIndex(frame.index).tz_convert(MARKET_TZ)
    minutes = np.asarray(local.hour * 60 + local.minute)
    sub = frame.loc[(minutes >= lo) & (minutes < hi)]
    actual = sub[f"{gen_type}_actual_mw"].to_numpy(dtype=float)
    forecast = sub[f"{gen_type}_forecast_{basis}_mw"].to_numpy(dtype=float)
    data = pd.DataFrame({
        "day": pd.DatetimeIndex(sub["delivery_day"]).as_unit("ns"), "a": actual, "f": forecast,
        "both": np.isfinite(actual) & np.isfinite(forecast),
        "glitch": (actual == 0) & (forecast >= spec.zero_glitch_forecast_mw),
        "known": pd.DatetimeIndex(sub["actual_published_by_utc"]),
        "fpub": pd.DatetimeIndex(sub[f"forecast_{basis}_published_by_utc"]),
    })
    grouped = data.groupby("day", sort=True)
    out = pd.DataFrame({
        "n_hours": grouped.size(), "n_valid": grouped["both"].sum(), "glitch": grouped["glitch"].any(),
        "actual_mw": grouped["a"].mean(), "forecast_mw": grouped["f"].mean(), "a_min": grouped["a"].min(),
        "a_max": grouped["a"].max(), "known_utc": grouped["known"].max(),
        "forecast_published_max_utc": grouped["fpub"].max()})
    expected = int((hi - lo) // 60)
    out["frozen"] = (out["a_min"] == out["a_max"]) & (out["a_max"] != 0)
    out["valid"] = (out["n_hours"] == expected) & (out["n_valid"] == expected) & ~out["glitch"] & ~out["frozen"]
    delta = (out["actual_mw"] - out["forecast_mw"]).where(out["valid"])
    out["delta_mw"] = delta
    with np.errstate(divide="ignore", invalid="ignore"):
        out["delta_pct"] = (delta / out["forecast_mw"]).where(out["forecast_mw"] >= PCT_FLOOR_MW)
    out.index = pd.DatetimeIndex(out.index, name="day").as_unit("ns")
    return out.drop(columns=["a_min", "a_max", "n_valid"])


def standardise(deviation: pd.DataFrame, spec: ImbalanceSpec = SPEC) -> pd.DataFrame:
    """Add the causal z-score of Δ: mean/sd over the valid windows of the ``z_lookback_days`` calendar days strictly
    before d (≥ ``z_min_obs``); NaN otherwise."""
    if deviation.empty:
        return deviation.assign(z=pd.Series(dtype=float), z_mean=pd.Series(dtype=float),
                                z_sd=pd.Series(dtype=float), n_lookback=pd.Series(dtype=float))
    days = pd.date_range(deviation.index.min(), deviation.index.max(), freq="D").as_unit("ns")
    out = deviation.reindex(days)
    out.index.name = "day"
    prior = out["delta_mw"].shift(1)
    window = prior.rolling(spec.z_lookback_days, min_periods=spec.z_min_obs)
    mean, sd = window.mean(), window.std(ddof=1)
    out["z_mean"], out["z_sd"] = mean, sd
    out["n_lookback"] = prior.rolling(spec.z_lookback_days, min_periods=1).count()
    out["z"] = ((out["delta_mw"] - mean) / sd).where(sd > 0)
    out["valid"] = out["valid"].fillna(False).astype(bool)
    return out


def shock_sign(z: pd.Series, threshold: float) -> pd.Series:
    """+1 if z ≥ threshold (over-supply), −1 if z ≤ −threshold (under-supply), else 0 (also for NaN)."""
    values = z.to_numpy(dtype=float)
    sign = np.where(values >= threshold, 1, np.where(values <= -threshold, -1, 0))
    return pd.Series(sign.astype(int), index=z.index)


def build_signals(imbalance: Mapping[str, pd.DataFrame], spec: ImbalanceSpec = SPEC, *,
                  basis: str | None = None) -> dict[tuple[str, str, str], pd.DataFrame]:
    """``{(zone, gen_type, window): standardised deviation}`` for every registered zone × type × window."""
    out = {}
    for zone in spec.zones:
        for gen in spec.types_of(zone):
            for window, _, _ in spec.windows:
                out[(zone, gen, window)] = standardise(
                    window_deviation(imbalance[zone], gen, window, spec, basis=basis), spec)
    return out


def check_signal_timing(signal: pd.DataFrame, window: str, spec: ImbalanceSpec = SPEC) -> None:
    """Every valid window: known at window end + publication lag (schedule), forecast published before.

    Raises:
        ImbalanceStudyError: on the first violation.
    """
    rows = signal[signal["valid"]]
    if rows.empty:
        return
    _, end = spec.window_bounds(window)
    expected = (local_stamp(pd.DatetimeIndex(rows.index), end).tz_convert("UTC")
                + pd.Timedelta(minutes=spec.actual_publication_lag_minutes))
    if not (pd.DatetimeIndex(rows["known_utc"]) == expected).all():
        raise ImbalanceStudyError(f"Fenster {window}: Veröffentlichung der Ist-Werte ≠ Fensterende + "
                                  f"{spec.actual_publication_lag_minutes} min.")
    if not (pd.DatetimeIndex(rows["forecast_published_max_utc"]) < pd.DatetimeIndex(rows["known_utc"])).all():
        raise ImbalanceStudyError(f"Fenster {window}: Prognose nach den Ist-Werten veröffentlicht.")


# ---------------------------------------------------------------------------------------------------------------------
# Prices: EOD (daily snapshot) and intraday (1h store)
# ---------------------------------------------------------------------------------------------------------------------
def rolling_beta(r: pd.Series, rm: pd.Series, window: int, min_obs: int, bounds: tuple[float, float]) -> pd.Series:
    """β of r on rm from the previous ``window`` observations (strictly before), pairwise-complete, ≥ ``min_obs``."""
    both = r.notna() & rm.notna()
    x, y = rm.where(both), r.where(both)
    cov = y.rolling(window, min_periods=min_obs).cov(x)
    var = x.rolling(window, min_periods=min_obs).var()
    return (cov / var).where(var > 0).shift(1).clip(*bounds)


@dataclass(frozen=True, slots=True)
class EodMarket:
    """Sleeve grid, close-to-close grid returns, leave-region-out benchmarks (close→close, open→close), β."""

    grid: pd.DatetimeIndex
    returns: pd.DataFrame
    bench_cc: pd.DataFrame
    bench_oc: pd.DataFrame
    beta: pd.DataFrame


def eod_market(close: pd.DataFrame, open_: pd.DataFrame, live: pd.DataFrame, spec: ImbalanceSpec = SPEC) -> EodMarket:
    """Benchmark layer of §4g on the EUR sleeve: grid, returns, leave-region-out benchmark and rolling β."""
    sleeve = [m.ticker for m in EU_UTILITY_UNIVERSE]
    if missing := sorted(set(sleeve) - set(close.columns)):
        raise ImbalanceStudyError(f"Snapshot ohne {missing}.")
    live = live.reindex(columns=sleeve).fillna(False).astype(bool)
    grid = trading_grid(live)
    returns = grid_returns(close[sleeve], live, grid)
    region = {t: REGION_OF_ZONE[assignment_for(t).zone] for t in sleeve}
    bench_cc = leave_region_out_benchmark(returns, region)
    with np.errstate(divide="ignore", invalid="ignore"):
        oc = (close[sleeve] / open_[sleeve] - 1.0).where(live.reindex(close.index).fillna(False).astype(bool))
    oc.index = pd.DatetimeIndex(oc.index).as_unit("ns").normalize()
    bench_oc = leave_region_out_benchmark(oc.reindex(grid), region)
    beta = pd.DataFrame({t: rolling_beta(returns[t], bench_cc[t], spec.eod_beta_window, spec.eod_beta_min_obs,
                                         spec.beta_bounds) for t in sleeve}, index=grid)
    return EodMarket(grid, returns, bench_cc, bench_oc, beta)


def _grid_position(grid: pd.DatetimeIndex, days: pd.DatetimeIndex) -> np.ndarray:
    """Index of the last grid day ≤ each day (−1 before the grid)."""
    return np.searchsorted(grid.to_numpy(), pd.DatetimeIndex(days).to_numpy(), side="right") - 1


def eod_points(ticker: str, close: pd.DataFrame, open_: pd.DataFrame, live: pd.DataFrame, market: EodMarket,
               spec: ImbalanceSpec = SPEC) -> pd.DataFrame:
    """Per live session d of ``ticker``: returns and benchmark returns of every EOD cell and the day-0 window.

    C_k = official (adjusted) close of the k-th live session after d, O1 = official open of the next session; a step
    longer than ``max_session_gap_days`` calendar days per session yields NaN. Benchmark returns compound the
    leave-region-out sleeve over the same grid days; β = sleeve β of the last grid day ≤ d (estimated before it).
    """
    mask = live[ticker].fillna(False).astype(bool) & close[ticker].notna() & (close[ticker] > 0)
    days = pd.DatetimeIndex(close.index[mask.to_numpy()]).as_unit("ns").normalize()
    c = close.loc[mask, ticker].to_numpy(dtype=float)
    o = open_.loc[mask, ticker].to_numpy(dtype=float)
    n = len(days)

    def shifted(values: np.ndarray, k: int) -> np.ndarray:
        out = np.full(n, np.nan)
        if k > 0:
            out[:n - k] = values[k:]
        elif k < 0:
            out[-k:] = values[:n + k]
        return out

    day_ns = days.to_numpy().astype("datetime64[ns]").view(np.int64).astype(float)
    gap_limit = spec.max_session_gap_days * 86_400e9

    def ok(k: int) -> np.ndarray:
        other = shifted(day_ns, k)
        return np.isfinite(other) & (np.abs(other - day_ns) <= abs(k) * gap_limit)

    frame = pd.DataFrame(index=pd.DatetimeIndex(days, name="day"))
    frame["prev_day"] = pd.to_datetime(shifted(day_ns, -1), unit="ns").where(ok(-1))
    for k in (1, 2):
        frame[f"next{k}_day"] = pd.to_datetime(shifted(day_ns, k), unit="ns").where(ok(k))
    with np.errstate(divide="ignore", invalid="ignore"):
        c1, c2, cp, o1 = shifted(c, 1), shifted(c, 2), shifted(c, -1), shifted(o, 1)
        raw = {"C0→C1": np.where(ok(1), c1 / c - 1, np.nan), "C0→C2": np.where(ok(2), c2 / c - 1, np.nan),
               "O1→C1": np.where(ok(1), c1 / o1 - 1, np.nan), "O1→C2": np.where(ok(2), c2 / o1 - 1, np.nan),
               "C-1→C0": np.where(ok(-1), c / cp - 1, np.nan)}
    grid = market.grid
    if ticker in market.bench_cc.columns:
        log_cum = np.log1p(market.bench_cc[ticker].fillna(0.0).to_numpy(dtype=float)).cumsum()
        oc = market.bench_oc[ticker].to_numpy(dtype=float)
        beta_series = market.beta[ticker].to_numpy(dtype=float)
    else:
        raise ImbalanceStudyError(f"{ticker} nicht im EUR-Sleeve (Benchmark).")

    def level(dates: pd.Series) -> np.ndarray:
        values = np.full(n, np.nan)
        valid = dates.notna().to_numpy()
        pos = _grid_position(grid, pd.DatetimeIndex(dates[valid]))
        good = pos >= 0
        filled = np.full(int(valid.sum()), np.nan)
        filled[good] = log_cum[pos[good]]
        values[valid] = filled
        return values

    def on_grid(dates: pd.Series, series: np.ndarray) -> np.ndarray:
        values = np.full(n, np.nan)
        valid = dates.notna().to_numpy()
        target = pd.DatetimeIndex(dates[valid])
        pos = _grid_position(grid, target)
        exact = (pos >= 0) & (grid.to_numpy()[np.clip(pos, 0, None)] == target.to_numpy())
        filled = np.full(int(valid.sum()), np.nan)
        filled[exact] = series[pos[exact]]
        values[valid] = filled
        return values

    here = pd.Series(frame.index, index=frame.index)
    l0, lp = level(here), level(frame["prev_day"])
    l1, l2 = level(frame["next1_day"]), level(frame["next2_day"])
    oc1 = on_grid(frame["next1_day"], oc)
    bench = {"C0→C1": np.expm1(l1 - l0), "C0→C2": np.expm1(l2 - l0),
             "O1→C1": oc1, "O1→C2": (1 + oc1) * np.exp(l2 - l1) - 1, "C-1→C0": np.expm1(l0 - lp)}
    pos0 = _grid_position(grid, frame.index)
    beta = np.where(pos0 >= 0, beta_series[np.clip(pos0, 0, None)], np.nan)
    for name, values in raw.items():
        frame[f"r_{name}"] = values
        frame[f"rb_{name}"] = bench[name]
    frame["beta"] = beta
    frame["entry_C0_utc"] = local_stamp(frame.index, spec.close_local).tz_convert("UTC")
    nxt = pd.DatetimeIndex(frame["next1_day"])
    entry_o1 = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    has_next = np.asarray(nxt.notna())
    entry_o1[has_next] = local_stamp(nxt[has_next], spec.open_local).tz_convert("UTC")
    frame["entry_O1_utc"] = entry_o1
    return frame


def intraday_points(ticker: str, hourly: pd.DataFrame, daily: pd.DataFrame, bench_hourly: pd.DataFrame,
                    bench_daily: pd.DataFrame, spec: ImbalanceSpec = SPEC) -> pd.DataFrame:
    """Per regular session of ``ticker`` in the 1h store: E1/E2 → official close and the pre-publication window
    (official open → last 1h close ≤ 12:00), raw and EURO STOXX 50 benchmark returns, β and causal EDGE."""
    ispec = spec.impulse_spec()
    points = session_points(hourly, daily, ispec)
    bench = benchmark_prices(bench_hourly, bench_daily, points)
    windows = {"E1→C0": ("e1_price", "close_official"), "E2→C0": ("e2_price", "close_official"),
               "O0→12:00": ("open_official", "pre_price")}
    frame = pd.DataFrame(index=pd.DatetimeIndex(points.index, name="day"))
    for name, (start, end) in windows.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            r = points[end].to_numpy(dtype=float) / points[start].to_numpy(dtype=float) - 1.0
            rb = bench[end].to_numpy(dtype=float) / bench[start].to_numpy(dtype=float) - 1.0
        frame[f"r_{name}"] = r
        frame[f"rb_{name}"] = rb
        frame[f"beta_{name}"] = rolling_beta(pd.Series(r, index=frame.index), pd.Series(rb, index=frame.index),
                                             spec.intraday_beta_window, spec.intraday_beta_min_obs,
                                             spec.beta_bounds).to_numpy()
    frame["regular"] = points["regular"].astype(bool).to_numpy()
    frame["entry_E1_utc"] = pd.DatetimeIndex(points["e1_time"]).tz_convert("UTC")
    frame["entry_E2_utc"] = pd.DatetimeIndex(points["e2_time"]).tz_convert("UTC")
    frame["pre_time_utc"] = pd.DatetimeIndex(points["pre_time"]).tz_convert("UTC")
    frame["exit_C0_utc"] = local_stamp(frame.index, spec.close_local).tz_convert("UTC")
    frame["edge_bps"] = edge_spread_bps(hourly, points.index, ispec).to_numpy()
    return frame[frame["regular"]]


# ---------------------------------------------------------------------------------------------------------------------
# Trades
# ---------------------------------------------------------------------------------------------------------------------
def _subperiod(days: pd.DatetimeIndex, periods: Sequence[tuple[str, str, str]]) -> np.ndarray:
    labels = np.full(len(days), None, dtype=object)
    for label, first, last in periods:
        labels[(days >= pd.Timestamp(first)) & (days <= pd.Timestamp(last))] = label
    return labels


def build_trades(signals: Mapping[tuple[str, str, str], pd.DataFrame], eod: Mapping[str, pd.DataFrame],
                 intraday: Mapping[str, pd.DataFrame], spec: ImbalanceSpec = SPEC, *, threshold: float | None = None,
                 tax_model: TransactionTaxModel = DEFAULT_TAX_MODEL) -> pd.DataFrame:
    """One row per link × shock day × cell (tradable cells and day-0 diagnostics), hypothesis and opposite-shock
    control, with signed gross, excess and net returns in bps.

    Raises:
        ImbalanceStudyError: a causal-timing violation (entry before the window is published).
    """
    threshold = spec.z_threshold if threshold is None else threshold
    first, last = pd.Timestamp(spec.first_day), pd.Timestamp(spec.last_day)
    commission = spec.commission_bps()
    parts: list[pd.DataFrame] = []
    for group, ticker, zone, gen, fit in spec.links:
        direction, shock = _group_direction(spec, group), _group_shock(spec, group)
        for window, _, _ in spec.windows:
            signal = signals[(zone, gen, window)]
            check_signal_timing(signal, window, spec)
            sign = shock_sign(signal["z"], threshold)
            for kind, wanted in ((KIND_HYPOTHESIS, shock), (KIND_CONTROL, -shock)):
                days = pd.DatetimeIndex(signal.index[(sign == wanted).to_numpy() & signal["valid"].to_numpy()])
                days = days[(days >= first) & (days <= last)]
                if days.empty:
                    continue
                base = signal.loc[days, ["z", "delta_mw", "delta_pct", "actual_mw", "forecast_mw", "known_utc",
                                         "forecast_published_max_utc"]]
                cells = [(c, e, x) for c, w, e, x in spec.cells if w == window]
                cells += [(d, e, x) for d, w, e, x in spec.diagnostic_windows if w == window]
                for cell, entry, exit_ in cells:
                    intraday_cell = entry in INTRADAY_ENTRIES or entry == "O0"
                    prices = intraday.get(ticker) if intraday_cell else eod.get(ticker)
                    if prices is None:
                        continue
                    key = f"{entry}→{exit_}"
                    common = days.intersection(prices.index)
                    if common.empty:
                        continue
                    p = prices.loc[common]
                    rows = base.loc[common].copy()
                    rows.insert(0, "cell", cell)
                    for column, value in (("kind", kind), ("window", window), ("gen_type", gen), ("zone", zone),
                                          ("ticker", ticker), ("group", group), ("fit", fit)):
                        rows.insert(0, column, value)
                    rows["direction"] = direction
                    rows["tradable"] = cell in {c for c, *_ in spec.cells}
                    r = p[f"r_{key}"].to_numpy(dtype=float)
                    rb = p[f"rb_{key}"].to_numpy(dtype=float)
                    beta = (p[f"beta_{key}"] if intraday_cell else p["beta"]).to_numpy(dtype=float)
                    rows["r"], rows["rb"], rows["beta"] = r, rb, beta
                    rows["gross_bps"] = 1e4 * direction * r
                    rows["excess_bps"] = 1e4 * direction * (r - beta * rb)
                    if entry == "E1":
                        entry_utc = pd.DatetimeIndex(p["entry_E1_utc"])
                    elif entry == "E2":
                        entry_utc = pd.DatetimeIndex(p["entry_E2_utc"])
                    elif entry == "C0":
                        entry_utc = pd.DatetimeIndex(p["entry_C0_utc"])
                    elif entry == "O1":
                        entry_utc = pd.DatetimeIndex(p["entry_O1_utc"])
                    else:
                        entry_utc = pd.DatetimeIndex([pd.NaT] * len(p), tz="UTC")
                    rows["entry_utc"] = entry_utc
                    if intraday_cell:
                        rows["exit_day"] = pd.DatetimeIndex(common)
                        rows["edge_bps"] = p["edge_bps"].to_numpy(dtype=float)
                        rows["ftt_bps"] = 0.0
                    else:
                        exit_day = (pd.DatetimeIndex(p[f"next{exit_[1]}_day"]) if exit_ in ("C1", "C2")
                                    else pd.DatetimeIndex(common))
                        rows["exit_day"] = exit_day
                        rows["edge_bps"] = np.nan
                        entry_day = pd.DatetimeIndex(common) if entry == "C0" else pd.DatetimeIndex(p["next1_day"])
                        purchase_day = entry_day if direction > 0 else exit_day
                        rows["ftt_bps"] = [1e4 * tax_model.purchase_rate(ticker, pd.Timestamp(d)) if pd.notna(d)
                                           else np.nan for d in purchase_day]
                    rows["cost_bps"] = spec.spread_bps_primary + commission + rows["ftt_bps"]
                    rows["net_bps"] = rows["gross_bps"] - rows["cost_bps"]
                    rows["net_edge_bps"] = rows["gross_bps"] - rows["edge_bps"] - commission - rows["ftt_bps"]
                    periods = spec.intraday_subperiods if intraday_cell else spec.eod_subperiods
                    rows["subperiod"] = _subperiod(pd.DatetimeIndex(common), periods)
                    rows = rows[np.isfinite(rows["gross_bps"].to_numpy(dtype=float))]
                    parts.append(rows)
    if not parts:
        return pd.DataFrame()
    trades = pd.concat(parts).sort_index(kind="mergesort")
    trades.index.name = "day"
    validate_trade_timing(trades, spec)
    return trades


def validate_trade_timing(trades: pd.DataFrame, spec: ImbalanceSpec = SPEC) -> None:
    """Row-wise causal checks of every tradable trade: window published ≤ entry < exit, forecast before the actual,
    entry/exit on the right sessions.

    Raises:
        ImbalanceStudyError: on the first violation.
    """
    tradable = trades[trades["tradable"].astype(bool)]
    if tradable.empty:
        return
    entry = pd.DatetimeIndex(tradable["entry_utc"])
    known = pd.DatetimeIndex(tradable["known_utc"])
    if entry.isna().any():
        raise ImbalanceStudyError("Handelbarer Trade ohne Einstiegszeit.")
    if not (known <= entry).all():
        bad = tradable[~(known <= entry)].iloc[0]
        raise ImbalanceStudyError(f"Look-Ahead: {bad['ticker']} {bad['cell']} {bad.name.date()} - Einstieg "
                                  f"{bad['entry_utc']} vor Veröffentlichung {bad['known_utc']}.")
    if not (pd.DatetimeIndex(tradable["forecast_published_max_utc"]) < known).all():
        raise ImbalanceStudyError("Prognose nach dem Ist-Wert veröffentlicht.")
    exit_close = local_stamp(pd.DatetimeIndex(tradable["exit_day"]), spec.close_local).tz_convert("UTC")
    if not (entry < exit_close).all():
        raise ImbalanceStudyError("Ausstieg nicht nach dem Einstieg.")
    entry_day = entry.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
    same_day = tradable["cell"].map(lambda c: spec.cell(c)[1] in ("E1", "E2", "C0")).to_numpy(dtype=bool)
    if not (entry_day[same_day] == pd.DatetimeIndex(tradable.index)[same_day]).all():
        raise ImbalanceStudyError("Einstieg E1/E2/C0 nicht in der Sitzung des Signaltags.")
    if (entry_day[~same_day] <= pd.DatetimeIndex(tradable.index)[~same_day]).any():
        raise ImbalanceStudyError("Einstieg O1 nicht nach dem Signaltag.")


# ---------------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------------
def mean_test(values: np.ndarray, hac_lags: int = SPEC.hac_lags) -> tuple[float, float, float, float]:
    """t, two-sided p, Newey-West and iid standard error of the mean of a time-ordered series.

    SE = max(Newey-West with min(hac_lags, n − 2) lags, iid); p from Student-t with n − 1 degrees of freedom
    (NaN if fewer than 3 observations or zero variance).
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 3 or np.std(v) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    se_iid = float(np.std(v, ddof=1) / math.sqrt(n))
    fit = sm.OLS(v, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": min(hac_lags, n - 2)})
    se_hac = float(fit.bse[0])
    se = max(se_iid, se_hac)
    t = float(v.mean() / se)
    return t, float(2.0 * stats.t.sf(abs(t), df=n - 1)), se_hac, se_iid


def clustered_test(values: pd.Series, spec: ImbalanceSpec = SPEC) -> dict[str, float]:
    """Mean of trade values with inference over per-date means (index = signal day, duplicates allowed).

    Returns ``n_obs``, ``n_dates``, ``mean_trade``, ``mean_date``, ``t`` / ``p`` (:func:`mean_test` on the date
    means), ``se_hac``, ``se_iid``, ``p_wilcoxon``, ``hit_rate``.
    """
    v = values.dropna()
    result = {"n_obs": float(len(v)), "n_dates": float("nan"), "mean_trade": float("nan"),
              "mean_date": float("nan"), "t": float("nan"), "p": float("nan"), "se_hac": float("nan"),
              "se_iid": float("nan"), "p_wilcoxon": float("nan"), "hit_rate": float("nan")}
    if v.empty:
        return result
    by_date = v.groupby(level=0).mean().sort_index()
    t, p, se_hac, se_iid = mean_test(by_date.to_numpy(), spec.hac_lags)
    result.update(n_dates=float(len(by_date)), mean_trade=float(v.mean()), mean_date=float(by_date.mean()),
                  t=t, p=p, se_hac=se_hac, se_iid=se_iid, hit_rate=float((v > 0).mean()))
    if len(by_date) >= 10 and (by_date != 0).any():
        result["p_wilcoxon"] = float(stats.wilcoxon(by_date.to_numpy()).pvalue)
    return result


def _select(trades: pd.DataFrame, *, kind: str = KIND_HYPOTHESIS, cell: str | None = None, group: str | None = None,
            gen_type: str | None = None, ticker: str | None = None) -> pd.DataFrame:
    mask = trades["kind"] == kind
    if cell is not None:
        mask &= trades["cell"] == cell
    if group is not None:
        mask &= trades["group"] == group
    if gen_type is not None:
        mask &= trades["gen_type"] == gen_type
    if ticker is not None:
        mask &= trades["ticker"] == ticker
    return trades[mask]


def family_table(trades: pd.DataFrame, spec: ImbalanceSpec = SPEC, *, column: str = "gross_bps") -> pd.DataFrame:
    """Every group × type hypothesis and every ticker link × every tradable cell, with BH over the whole family.

    Tests with fewer than ``min_obs`` trades or ``min_dates`` signal dates carry no p-value and are not part of the
    family.
    """
    rows = []
    for cell, *_ in spec.cells:
        for group, gen in spec.hypotheses():
            sel = _select(trades, cell=cell, group=group, gen_type=gen)
            rows.append({"level": LEVEL_GROUP, "group": group, "gen_type": gen, "ticker": "", "zone": "",
                         "cell": cell, **clustered_test(sel[column], spec)})
        for group, ticker, zone, gen, _ in spec.links:
            sel = _select(trades, cell=cell, ticker=ticker, gen_type=gen)
            rows.append({"level": LEVEL_LINK, "group": group, "gen_type": gen, "ticker": ticker, "zone": zone,
                         "cell": cell, **clustered_test(sel[column], spec)})
    table = pd.DataFrame(rows)
    table.loc[(table["n_obs"] < spec.min_obs) | ~(table["n_dates"] >= spec.min_dates), ["t", "p", "p_wilcoxon"]] = np.nan
    table["p_bh"] = np.nan
    ok = table["p"].notna()
    if ok.any():
        table.loc[ok, "p_bh"] = multipletests(table.loc[ok, "p"], alpha=spec.fdr_q, method="fdr_bh")[1]
    return table


def verdicts(trades: pd.DataFrame, family_raw: pd.DataFrame, spec: ImbalanceSpec = SPEC) -> list[dict[str, Any]]:
    """Pre-registered PASS/FAIL per group × type × primary cell (see module docstring)."""
    latency = dict(spec.latency_of)
    out = []
    for group, gen in spec.hypotheses():
        for cell in spec.primary_cells:
            sel = _select(trades, cell=cell, group=group, gen_type=gen)
            gross = clustered_test(sel["gross_bps"], spec)
            net = clustered_test(sel["net_bps"], spec)
            excess = clustered_test(sel["excess_bps"], spec)
            row = family_raw[(family_raw["level"] == LEVEL_GROUP) & (family_raw["group"] == group)
                             & (family_raw["gen_type"] == gen) & (family_raw["cell"] == cell)].iloc[0]
            periods = {label: clustered_test(sel.loc[sel["subperiod"] == label, "gross_bps"], spec)
                       for label, _, _ in (spec.intraday_subperiods if spec.cell(cell)[1] in INTRADAY_ENTRIES
                                           else spec.eod_subperiods)}
            lat = (clustered_test(_select(trades, cell=latency[cell], group=group, gen_type=gen)["gross_bps"], spec)
                   if cell in latency else None)
            conditions = {
                "min_trades": bool(gross["n_obs"] >= spec.min_obs and gross["n_dates"] >= spec.min_dates),
                "gross_significant_bh": bool(gross["mean_date"] > 0 and gross["t"] >= spec.t_critical
                                             and float(row["p_bh"]) < spec.fdr_q),
                "net_positive_primary_cost": bool(net["mean_trade"] > 0),
                "excess_positive": bool(excess["mean_trade"] > 0),
                "both_subperiods_positive": bool(all(p["mean_trade"] > 0 for p in periods.values())),
                "latency_variant_positive": bool(lat is None or lat["mean_trade"] > 0),
            }
            out.append({"group": group, "gen_type": gen, "cell": cell, "passed": all(conditions.values()),
                        "conditions": conditions, "gross": gross, "p_bh": float(row["p_bh"]), "net_primary": net,
                        "excess": excess, "subperiods": periods, "latency_cell": latency.get(cell),
                        "latency": lat})
    return out


def dedupe_ticker_days(trades: pd.DataFrame) -> pd.DataFrame:
    """One trade per ticker × signal day × cell (largest |z| across generation types)."""
    if trades.empty:
        return trades
    work = trades.assign(_abs=trades["z"].abs(), _day=trades.index)
    work = work.sort_values(["_day", "ticker", "cell", "_abs"], ascending=[True, True, True, False], kind="mergesort")
    kept = work.drop_duplicates(["_day", "ticker", "cell"])
    return kept.drop(columns=["_abs", "_day"]).sort_index(kind="mergesort")


def cap_selection(trades: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Per signal day and cell the ``cap`` trades with the largest |z| (ties: ticker name)."""
    if trades.empty:
        return trades
    work = trades.assign(_abs=trades["z"].abs(), _day=trades.index)
    work = work.sort_values(["_day", "cell", "_abs", "ticker"], ascending=[True, True, False, True], kind="mergesort")
    kept = work.groupby(["_day", "cell"], sort=False).head(cap)
    return kept.drop(columns=["_abs", "_day"]).sort_index(kind="mergesort")


def strategy_metrics(selected: pd.DataFrame, calendar: pd.DatetimeIndex, spec: ImbalanceSpec = SPEC,
                     *, net_column: str = "net_bps") -> dict[str, float]:
    """Basket view: daily return = mean net return of the day's trades (0 without trades), booked on the signal day."""
    net = selected[net_column].dropna()
    if net.empty or len(calendar) < 3:
        return {"n_trades": float(len(net))}
    daily = (net / 1e4).groupby(level=0).mean().reindex(calendar, fill_value=0.0)
    mean, sd = float(daily.mean()), float(daily.std(ddof=1))
    sharpe = mean / sd * math.sqrt(spec.trading_days_per_year) if sd > 0 else float("nan")
    skew = float(stats.skew(daily.to_numpy())) if len(daily) > 2 else float("nan")
    kurt = float(stats.kurtosis(daily.to_numpy(), fisher=False)) if len(daily) > 3 else float("nan")
    equity = daily.cumsum()
    out: dict[str, float] = {
        "n_trades": float(len(net)), "n_days_traded": float(net.groupby(level=0).size().shape[0]),
        "n_days_calendar": float(len(calendar)), "hit_rate": float((net > 0).mean()),
        "mean_gross_bps": float(selected["gross_bps"].mean()), "mean_net_bps": float(net.mean()),
        "total_net_eur": float((net / 1e4 * spec.notional_eur).sum()), "sharpe_ann": sharpe, "skew": skew,
        "kurtosis": kurt, "max_drawdown": float((equity - equity.cummax()).min()),
    }
    if math.isfinite(sharpe) and math.isfinite(skew) and math.isfinite(kurt):
        _, _, psr = calculate_dsr(sharpe, 1, len(daily), skew, kurt, periods_per_year=spec.trading_days_per_year)
        sr0, zn, dsr = calculate_dsr(sharpe, spec.dsr_reference_trials, len(daily), skew, kurt,
                                     periods_per_year=spec.trading_days_per_year)
        out.update(psr=psr, dsr=dsr, dsr_z=zn, dsr_sr0_ann=sr0)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Inputs and orchestration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ImbalanceInputs:
    """Verified inputs: imbalance frames per zone, daily snapshot (adjusted close/open, live mask), 1h store."""

    imbalance: Mapping[str, pd.DataFrame]
    close: pd.DataFrame
    open: pd.DataFrame
    live: pd.DataFrame
    hourly: Mapping[str, pd.DataFrame]
    daily: Mapping[str, pd.DataFrame]
    meta: Mapping[str, Any] = field(default_factory=dict)


def load_inputs(snapshot_dir: Path | None = None, imbalance_dir: Path = IMBALANCE_DIR,
                intraday_dir: Path = INTRADAY_DIR, spec: ImbalanceSpec = SPEC) -> ImbalanceInputs:
    """Checksum-verified imbalance files, the latest (or given) daily snapshot and the 1h store of the six tickers.

    Raises:
        ImbalanceStudyError: a zone or ticker is missing.
        FileNotFoundError / ImbalanceDataError / IntradayDataError / SnapshotIntegrityError: corrupt inputs.
    """
    manifest = read_imbalance_manifest(imbalance_dir)
    if missing := [z for z in spec.zones if z not in manifest["zones"]]:
        raise ImbalanceStudyError(f"Zonen ohne Imbalance-Datei: {missing} - `python3 -m src.data.imbalance_fetcher`.")
    imbalance = {z: load_imbalance(z, directory=imbalance_dir) for z in spec.zones}
    directory = snapshot_dir if snapshot_dir is not None else latest_snapshot_dir()
    snapshot = load_snapshot(directory, verify=True)
    sleeve = [m.ticker for m in EU_UTILITY_UNIVERSE]
    if missing := sorted(set(sleeve) - set(snapshot.tickers)):
        raise ImbalanceStudyError(f"Snapshot {directory.name} ohne {missing}.")
    close, open_ = snapshot.wide("close")[sleeve], snapshot.wide("open")[sleeve]
    live = snapshot.live().reindex(columns=sleeve).fillna(False).astype(bool)
    names = [*spec.tickers, BENCHMARK_TICKER]
    hourly = {t: load_bars(t, HOURLY_INTERVAL, directory=intraday_dir) for t in names}
    daily = {t: load_bars(t, DAILY_INTERVAL, directory=intraday_dir) for t in names}
    intraday_manifest = read_intraday_manifest(intraday_dir)
    meta = {
        "imbalance": {z: {"file": manifest["zones"][z]["file"], "sha256": manifest["zones"][z]["sha256"],
                          "eic": manifest["zones"][z]["eic"]} for z in spec.zones},
        "snapshot": {"dir": directory.name, "fingerprint": snapshot.fingerprint,
                     "content_sha256_adjusted": snapshot.manifest["content_sha256"]["adjusted"]},
        "intraday": {"as_of": intraday_manifest.get("as_of"),
                     "files": {t: {i: intraday_manifest["tickers"][t][i]["sha256"]
                                   for i in (HOURLY_INTERVAL, DAILY_INTERVAL)} for t in names}},
    }
    return ImbalanceInputs(imbalance=imbalance, close=close, open=open_, live=live, hourly=hourly, daily=daily,
                           meta=meta)


def price_tables(inputs: ImbalanceInputs, spec: ImbalanceSpec = SPEC) -> tuple[EodMarket, dict[str, pd.DataFrame],
                                                                                dict[str, pd.DataFrame]]:
    """EOD market layer and the per-ticker EOD / intraday price tables."""
    close, open_, live = (frame.copy() for frame in (inputs.close, inputs.open, inputs.live))
    for frame in (close, open_, live):
        frame.index = pd.DatetimeIndex(frame.index).as_unit("ns").normalize()
    market = eod_market(close, open_, live, spec)
    eod = {t: eod_points(t, close, open_, live, market, spec) for t in spec.tickers}
    intraday = {t: intraday_points(t, inputs.hourly[t], inputs.daily[t], inputs.hourly[BENCHMARK_TICKER],
                                   inputs.daily[BENCHMARK_TICKER], spec) for t in spec.tickers}
    return market, eod, intraday


def signal_summary(signals: Mapping[tuple[str, str, str], pd.DataFrame], spec: ImbalanceSpec = SPEC) -> pd.DataFrame:
    """Coverage, z distribution and shock counts per zone × type × window over the signal-day range."""
    rows = []
    first, last = pd.Timestamp(spec.first_day), pd.Timestamp(spec.last_day)
    for (zone, gen, window), s in signals.items():
        s = s[(s.index >= first) & (s.index <= last)]
        z = s["z"].dropna()
        sign = shock_sign(s["z"], spec.z_threshold)
        rows.append({
            "zone": zone, "gen_type": gen, "window": window, "days": len(s), "valid": int(s["valid"].sum()),
            "glitch": int(s["glitch"].fillna(False).sum()), "frozen": int(s["frozen"].fillna(False).sum()),
            "with_z": len(z), "first_z": None if z.empty else str(z.index.min().date()),
            "delta_mean_mw": float(s["delta_mw"].mean()), "delta_sd_mw": float(s["delta_mw"].std()),
            "delta_pct_p50": float(s["delta_pct"].median()),
            "z_p01": float(z.quantile(0.01)) if len(z) else np.nan, "z_p99": float(z.quantile(0.99)) if len(z) else np.nan,
            "shock_A": int((sign == -1).sum()), "shock_B": int((sign == 1).sum()),
            "share_abs_z_ge_thr": float((z.abs() >= spec.z_threshold).mean()) if len(z) else np.nan,
        })
    return pd.DataFrame(rows)


def _calendar(cell: str, market: EodMarket, intraday: Mapping[str, pd.DataFrame], spec: ImbalanceSpec
              ) -> pd.DatetimeIndex:
    if spec.cell(cell)[1] in INTRADAY_ENTRIES:
        days = sorted(set().union(*(set(p.index) for p in intraday.values())))
        grid = pd.DatetimeIndex(days)
    else:
        grid = market.grid
    return grid[(grid >= pd.Timestamp(spec.first_day)) & (grid <= pd.Timestamp(spec.last_day))]


def core_analysis(signals: Mapping[tuple[str, str, str], pd.DataFrame], eod: Mapping[str, pd.DataFrame],
                  intraday: Mapping[str, pd.DataFrame], spec: ImbalanceSpec = SPEC) -> dict[str, Any]:
    """Trades, both BH families and the pre-registered verdicts."""
    trades = build_trades(signals, eod, intraday, spec)
    family_raw = family_table(trades, spec, column="gross_bps")
    family_excess = family_table(trades, spec, column="excess_bps")
    return {"trades": trades, "family_raw": family_raw, "family_excess": family_excess,
            "verdicts": verdicts(trades, family_raw, spec)}


def run_analysis(inputs: ImbalanceInputs, spec: ImbalanceSpec = SPEC) -> dict[str, Any]:
    """Every table of the report (pure function of the inputs and the specification)."""
    signals = build_signals(inputs.imbalance, spec)
    market, eod, intraday = price_tables(inputs, spec)
    core = core_analysis(signals, eod, intraday, spec)
    trades, family_raw, family_excess, verdict_rows = (core["trades"], core["family_raw"], core["family_excess"],
                                                       core["verdicts"])
    n_tests: dict[str, int] = {}
    n_tests["family_raw"] = int(family_raw["p"].notna().sum())
    n_tests["family_excess"] = int(family_excess["p"].notna().sum())

    diag_rows = []
    for name, *_ in spec.diagnostic_windows:
        for group, gen in spec.hypotheses():
            diag_rows.append({"window": name, "group": group, "gen_type": gen,
                              **clustered_test(_select(trades, cell=name, group=group, gen_type=gen)["gross_bps"],
                                               spec)})
    diagnostics = pd.DataFrame(diag_rows)
    n_tests["day0"] = int(diagnostics["p"].notna().sum())

    control_rows = []
    for cell, *_ in spec.cells:
        for group, gen in spec.hypotheses():
            sel = _select(trades, kind=KIND_CONTROL, cell=cell, group=group, gen_type=gen)
            control_rows.append({"cell": cell, "group": group, "gen_type": gen,
                                 **clustered_test(sel["gross_bps"], spec)})
    control = pd.DataFrame(control_rows)
    n_tests["control"] = int(control["p"].notna().sum())

    commission = spec.commission_bps()
    cost_rows = []
    for group, gen in spec.hypotheses():
        for cell in spec.primary_cells:
            sel = _select(trades, cell=cell, group=group, gen_type=gen)
            gross, ftt = sel["gross_bps"], sel["ftt_bps"]
            scenarios: dict[str, pd.Series] = {"brutto": gross, "nur Kommission + FTT": gross - commission - ftt}
            for s in sorted({*spec.spread_bps_band, spec.spread_bps_primary}):
                scenarios[f"Spread {s:g} bps"] = gross - s - commission - ftt
            scenarios["EDGE (nur 1h)"] = sel["net_edge_bps"]
            for notional in spec.notional_sensitivity_eur:
                scenarios[f"{spec.spread_bps_primary:g} bps @ {notional:,.0f} EUR"] = (
                    gross - spec.spread_bps_primary - spec.commission_bps(notional) - ftt)
            for label, series in scenarios.items():
                cost_rows.append({"group": group, "gen_type": gen, "cell": cell, "scenario": label,
                                  "mean_ftt_bps": float(ftt.mean()) if len(ftt) else np.nan,
                                  **clustered_test(series, spec)})
    costs = pd.DataFrame(cost_rows)

    sensitivity_rows = []
    for threshold in spec.sensitivity_thresholds:
        alt = build_trades(signals, eod, intraday, spec, threshold=threshold)
        for group, gen in spec.hypotheses():
            for cell in spec.primary_cells:
                sel = _select(alt, cell=cell, group=group, gen_type=gen)
                sensitivity_rows.append({"variant": f"±{threshold:g}σ", "group": group, "gen_type": gen, "cell": cell,
                                         "gross": clustered_test(sel["gross_bps"], spec),
                                         "net": clustered_test(sel["net_bps"], spec)})
    id_signals = build_signals(inputs.imbalance, spec, basis=spec.sensitivity_forecast_basis)
    alt = build_trades(id_signals, eod, intraday, spec)
    for group, gen in spec.hypotheses():
        for cell in spec.primary_cells:
            sel = _select(alt, cell=cell, group=group, gen_type=gen)
            sensitivity_rows.append({"variant": "Intraday-Prognose (A40)", "group": group, "gen_type": gen,
                                     "cell": cell, "gross": clustered_test(sel["gross_bps"], spec),
                                     "net": clustered_test(sel["net_bps"], spec)})
    n_tests["sensitivity"] = 2 * len(sensitivity_rows)

    strategy_rows = []
    for group in (GROUP_A, GROUP_B):
        for cell in spec.primary_cells:
            sel = dedupe_ticker_days(_select(trades, cell=cell, group=group))
            calendar = _calendar(cell, market, intraday, spec)
            for selection, chosen in (("all", sel), (f"cap{spec.max_concurrent_positions}",
                                                     cap_selection(sel, spec.max_concurrent_positions))):
                strategy_rows.append({"group": group, "cell": cell, "selection": selection,
                                      **strategy_metrics(chosen, calendar, spec)})
    strategy = pd.DataFrame(strategy_rows)

    link_rows = []
    for group, ticker, zone, gen, fit in spec.links:
        for cell, *_ in spec.cells:
            sel = _select(trades, cell=cell, ticker=ticker, gen_type=gen)
            link_rows.append({"group": group, "ticker": ticker, "zone": zone, "gen_type": gen, "cell": cell,
                              "n": len(sel), "first": None if sel.empty else str(sel.index.min().date()),
                              "last": None if sel.empty else str(sel.index.max().date())})
    return {"spec": spec, "meta": dict(inputs.meta), "signals": signal_summary(signals, spec), "trades": trades,
            "links": link_table(spec), "link_counts": pd.DataFrame(link_rows), "family_raw": family_raw,
            "family_excess": family_excess, "verdicts": verdict_rows, "day0": diagnostics, "control": control,
            "costs": costs, "sensitivity": sensitivity_rows, "strategy": strategy, "n_tests": n_tests,
            "eod_grid": (str(market.grid.min().date()), str(market.grid.max().date()))}


# ---------------------------------------------------------------------------------------------------------------------
# Plumbing: synthetic equity prices on the real timestamps (blind protocol)
# ---------------------------------------------------------------------------------------------------------------------
def synthetic_inputs(inputs: ImbalanceInputs, seed: int) -> ImbalanceInputs:
    """Replace every equity/benchmark price by a random walk on the real calendars (imbalance data unchanged)."""
    rng = np.random.default_rng(seed)
    close = inputs.close.copy()
    open_ = inputs.open.copy()
    for ticker in close.columns:
        present = close[ticker].notna().to_numpy()
        steps = rng.normal(0.0, 0.015, int(present.sum()))
        level = 20.0 * np.exp(np.cumsum(steps))
        gap = np.exp(rng.normal(0.0, 0.005, len(level)))
        values = np.full(len(close), np.nan)
        values[present] = level
        close[ticker] = values
        opens = np.full(len(close), np.nan)
        opens[present] = np.concatenate([[level[0]], level[:-1]]) * gap
        open_[ticker] = opens
    intraday = intraday_synthetic_inputs(ImpulseInputs(hourly=inputs.hourly, daily=inputs.daily, power={}), seed)
    return ImbalanceInputs(imbalance=inputs.imbalance, close=close, open=open_, live=inputs.live,
                           hourly=intraday.hourly, daily=intraday.daily,
                           meta={**inputs.meta, "synthetic_seed": seed})


def inject_eod_effect(inputs: ImbalanceInputs, signals: Mapping[tuple[str, str, str], pd.DataFrame],
                      effect: float, spec: ImbalanceSpec = SPEC) -> ImbalanceInputs:
    """Power check: on every hypothesis shock day d of a ticker (any linked type, both windows) the ticker moves by
    direction × ``effect`` between the open and the close of its next live session - a tradeable EOD edge that the
    cells C0→C1/C2 and O1→C1/C2 can capture; 1h prices stay unchanged."""
    close, open_ = inputs.close.copy(), inputs.open.copy()
    first, last = pd.Timestamp(spec.first_day), pd.Timestamp(spec.last_day)
    for ticker in spec.tickers:
        links = [(g, z, gen) for g, t, z, gen, _ in spec.links if t == ticker]
        direction = _group_direction(spec, links[0][0])
        days: set[pd.Timestamp] = set()
        for group, zone, gen in links:
            for window, _, _ in spec.windows:
                sig = signals[(zone, gen, window)]
                hit = (shock_sign(sig["z"], spec.z_threshold) == _group_shock(spec, group)).to_numpy() & sig["valid"].to_numpy()
                days |= {d for d in sig.index[hit] if first <= d <= last}
        live = (inputs.live[ticker].fillna(False).astype(bool) & close[ticker].notna()).to_numpy()
        index = pd.DatetimeIndex(close.index).normalize()
        live_pos = np.flatnonzero(live)
        factor = np.ones(len(close))
        for day in sorted(days):
            i = int(np.searchsorted(index[live_pos].to_numpy(), np.datetime64(day, "ns"), side="left"))
            if i < len(live_pos) and index[live_pos[i]] == day and i + 1 < len(live_pos):
                factor[live_pos[i + 1]:] *= 1.0 + direction * effect
        close[ticker] = close[ticker].to_numpy() * factor
        open_factor = np.concatenate([[1.0], factor[:-1]])
        open_factor[live_pos[1:]] = factor[live_pos[:-1]]              # the open of session i+1 is still pre-jump
        open_[ticker] = open_[ticker].to_numpy() * open_factor
    return dataclasses.replace(inputs, close=close, open=open_, meta={**inputs.meta, "injected_effect": effect})


def power_check(inputs: ImbalanceInputs, n_seeds: int, spec: ImbalanceSpec = SPEC, effect: float = 0.01
                ) -> pd.DataFrame:
    """Synthetic PASS rates on the real calendars and imbalance signals: martingale prices (no edge) and the same
    prices with an injected tradeable EOD edge of ``effect`` (no real equity return is used)."""
    signals = build_signals(inputs.imbalance, spec)
    rows = []
    for seed in range(1, n_seeds + 1):
        synth = synthetic_inputs(inputs, seed)
        for kind, data in (("martingale", synth), (f"injected {1e4 * effect:.0f} bps",
                                                   inject_eod_effect(synth, signals, effect, spec))):
            _, eod, intraday = price_tables(data, spec)
            core = core_analysis(signals, eod, intraday, spec)
            fam = core["family_raw"]
            for v in core["verdicts"]:
                rows.append({"kind": kind, "seed": seed, "group": v["group"], "gen_type": v["gen_type"],
                             "cell": v["cell"], "passed": v["passed"], "gross_bps": v["gross"]["mean_trade"],
                             "t": v["gross"]["t"], "n_bh_family": int((fam["p_bh"] < spec.fdr_q).sum())})
            logger.info("🔧 Power-Check Seed %d %s: %d PASS", seed, kind,
                        sum(v["passed"] for v in core["verdicts"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Serialisation and report
# ---------------------------------------------------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return [_jsonable(r) for r in value.to_dict(orient="records")]
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else (value.isoformat() if value.tzinfo else str(value.date()))
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else round(float(value), 8)
    if value is pd.NaT:
        return None
    return value


TRADE_EXPORT_COLUMNS: Final[tuple[str, ...]] = (
    "group", "ticker", "zone", "gen_type", "window", "cell", "z", "delta_mw", "delta_pct", "direction",
    "entry_utc", "exit_day", "gross_bps", "excess_bps", "ftt_bps", "net_bps", "subperiod")


def summary_to_json(result: Mapping[str, Any], *, generated_at: datetime | None = None,
                    commit: str | None = None) -> dict[str, Any]:
    """JSON summary: spec + hash, inputs, every aggregate table, the list of hypothesis trades (tradable cells)."""
    spec: ImbalanceSpec = result["spec"]
    trades: pd.DataFrame = result["trades"]
    hyp = trades[(trades["kind"] == KIND_HYPOTHESIS) & trades["tradable"].astype(bool)] if len(trades) else trades
    export = hyp[[c for c in TRADE_EXPORT_COLUMNS if c in hyp.columns]].copy()
    if "entry_utc" in export:
        export["entry_utc"] = pd.DatetimeIndex(export["entry_utc"]).strftime("%Y-%m-%d %H:%M UTC")
    export.insert(0, "signal_day", pd.DatetimeIndex(export.index).strftime("%Y-%m-%d"))
    n_tests = dict(result["n_tests"])
    return _jsonable({
        "title": "Frontier 3 - renewable imbalance & grid shock engine (ENTSO-E wind/solar forecast error → EUR "
                 "utilities, 1H + EOD)",
        "status": ("exploratory dev measurement - no DSR trial registered; data/dsr_trial_log.json untouched; "
                   "DSR at N = %d is informational" % spec.dsr_reference_trials),
        "generated_at_utc": (generated_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "code_commit": commit,
        "spec": asdict(spec), "spec_sha256": spec.sha256(),
        "inputs": result["meta"], "eod_grid": result["eod_grid"],
        "signals": result["signals"], "links": result["links"], "link_counts": result["link_counts"],
        "verdicts": result["verdicts"],
        "n_pass": int(sum(v["passed"] for v in result["verdicts"])),
        "family_raw": result["family_raw"], "family_excess": result["family_excess"],
        "bh_significant": {"raw": int((result["family_raw"]["p_bh"] < spec.fdr_q).sum()),
                           "excess": int((result["family_excess"]["p_bh"] < spec.fdr_q).sum())},
        "day0": result["day0"], "opposite_shock_control": result["control"], "costs": result["costs"],
        "sensitivity": result["sensitivity"], "strategy": result["strategy"],
        "n_tests": {**n_tests, "total": int(sum(n_tests.values()))},
        "hypothesis_trades": export.reset_index(drop=True),
    })


def _num(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{value:.{digits}f}".replace("-", "−")


def _bps(value: Any, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{value:+.{digits}f}".replace("-", "−")


def _p(value: Any) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def _stars(p: Any) -> str:
    if p is None or not isinstance(p, float) or not math.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _cell(r: Mapping[str, Any], *, bh: Any = None, fdr_q: float = SPEC.fdr_q) -> str:
    if not r or not r.get("n_obs"):
        return "–"
    mark = " †" if isinstance(bh, float) and math.isfinite(bh) and bh < fdr_q else ""
    return f"{_bps(r['mean_trade'])} (t {_num(r['t'])}{_stars(r['p'])}, n {int(r['n_obs'])}){mark}"


def _md_table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _manual_block(existing: str | None) -> str:
    if existing and MANUAL_BEGIN in existing and MANUAL_END in existing:
        start = existing.index(MANUAL_BEGIN)
        return existing[start:existing.index(MANUAL_END) + len(MANUAL_END)]
    return (f"{MANUAL_BEGIN}\n## 0. Befund\n\n_Noch nicht kommentiert - wird nach Sichtung der Tabellen von Hand "
            f"ergänzt; dieser Block bleibt bei jeder Neuerzeugung erhalten._\n{MANUAL_END}")


CELL_LABELS: Final[dict[str, str]] = {
    "pre|E1→C0": "Vormittag 08-12 → 13:00-Bar-Open → Schluss 17:30 (1h)",
    "pre|E2→C0": "Vormittag → 14:00-Close → Schluss (1h, Latenz)",
    "pre|C0→C1": "Vormittag → Schluss T → Schluss T+1",
    "pre|C0→C2": "Vormittag → Schluss T → Schluss T+2",
    "post|C0→C1": "Nachmittag 12-16 → Schluss T → Schluss T+1",
    "post|C0→C2": "Nachmittag → Schluss T → Schluss T+2",
    "post|O1→C1": "Nachmittag → Open T+1 → Schluss T+1 (Latenz)",
    "post|O1→C2": "Nachmittag → Open T+1 → Schluss T+2 (Latenz)",
    "pre|O0→12:00": "Tag 0: Open → 12:00 (während des Fensters)",
    "pre|C−1→C0": "Tag 0: Schluss T−1 → Schluss T (Vormittagsschock)",
    "post|C−1→C0": "Tag 0: Schluss T−1 → Schluss T (Nachmittagsschock)",
}


def _family_lookup(table: pd.DataFrame) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    return {(r["level"], r["group"], r["gen_type"] + "|" + r["ticker"], r["cell"]): r
            for r in table.to_dict(orient="records")}


def render_markdown(result: Mapping[str, Any], summary: Mapping[str, Any], existing: str | None = None) -> str:
    """Report ``docs/RENEWABLE_IMBALANCE_RESULTS.md``; the manual block of ``existing`` is carried over verbatim."""
    spec: ImbalanceSpec = result["spec"]
    commit = summary.get("code_commit") or "unbekannt"
    cells = [c for c, *_ in spec.cells]
    parts = [
        "# Frontier 3: Renewable Imbalance & Grid Shock Engine (Wind/Solar-Prognosefehler → EUR-Versorger)",
        f"Erzeugt {summary['generated_at_utc']} von `src/analysis/renewable_imbalance_engine.py` · Code-Commit "
        f"`{str(commit)[:10]}` · Spezifikation `{spec.version}` (SHA-256 `{spec.sha256()[:16]}`) · Imbalance-Dateien, "
        f"Tages-Snapshot `{result['meta'].get('snapshot', {}).get('dir')}` und 1h-Store mit SHA-256 in der JSON.",
        f"**Explorative Dev-Messung, kein DSR-Trial:** 2018-2026 liegt im verbrauchten Holdout des EUR-Sleeves (§4d), "
        f"das 1h-Fenster im Fenster von Frontier 1. Spezifikation vor dem ersten Lauf auf echten Renditen committet "
        f"(blind); `data/dsr_trial_log.json` unverändert, DSR bei N = {spec.dsr_reference_trials} nur informativ. "
        f"Tabellen generiert (`data/fundamental/imbalance_summary.json`); nur Abschnitt 0 ist von Hand geschrieben.",
        _manual_block(existing),
    ]

    windows = ", ".join(f"{w} {s}-{e}" for w, s, e in spec.windows)
    parts.append("## 1. Design (vorab eingefroren)")
    parts.append(_md_table(["Baustein", "Festlegung"], [
        ("Daten", "ENTSO-E A75 (Ist, A16) vs. A69 (Day-Ahead-Prognose A01; Sensitivität Intraday A40) je Zone und "
                  "Erzeugungstyp, stündlich (`imbalance_fetcher`); DE_LU = Deutschland (10Y1001A1001A83F)"),
        ("Fenster (CET/CEST)", f"{windows}; Δ = Mittel(Ist − Prognose) über die Fensterstunden (MW); gültig nur mit "
                               f"allen Stunden, ohne 0-MW-Ist bei Prognose ≥ {spec.zero_glitch_forecast_mw:g} MW, "
                               "ohne konstanten Ist-Wert"),
        ("Standardisierung", f"z = (Δ − Mittel)/SD über die gültigen Fenster der {spec.z_lookback_days} Kalendertage "
                             f"vor d (≥ {spec.z_min_obs})"),
        ("Schocks", f"A (Unterdeckung) z ≤ −{spec.z_threshold:g} → Gruppe A long; B (Überdeckung) z ≥ "
                    f"+{spec.z_threshold:g} → Gruppe B short; Sensitivität ±"
                    + ", ±".join(f"{t:g}" for t in spec.sensitivity_thresholds) + " σ"),
        ("Veröffentlichung", f"Ist ≤ {spec.actual_publication_lag_minutes} min nach MTU-Ende (VO 543/2013 Art. 16), "
                             "DA-Prognose D−1 18:00 → Δ_pre bekannt 13:00, Δ_post 17:00"),
        ("Einstieg / Ausstieg", "1h: E1 = Open des ersten Bars ab 13:00 (VER 13:55), E2 = dessen Close → offizieller "
                                "Schluss 17:30; EOD: Schluss T (C0) bzw. Open T+1 (O1) → Schluss der 1./2. Folgesitzung"),
        ("Überrendite", f"1h: Marktmodell vs. {BENCHMARK_TICKER} (β {spec.intraday_beta_window} Sitzungen); EOD: vs. "
                        f"EUR-Sleeve außerhalb der Preisregion (β {spec.eod_beta_window} Handelstage)"),
        ("Kosten", f"Spread {spec.spread_bps_primary:g} bps (Band {spec.spread_bps_band[0]:g}-"
                   f"{spec.spread_bps_band[1]:g}; EDGE für 1h) + Kommission {spec.commission_bps():.0f} bps + FTT über "
                   "Nacht (Kaufbein, `cost_model`); Leihe nicht modelliert"),
        ("Inferenz", f"Mittel je Signaltag; SE = max(Newey-West {spec.hac_lags} Lags, iid), p aus Student-t; BH q = "
                     f"{spec.fdr_q:.0%} über eine Familie je Renditetyp (Gruppe × Typ und Titel-Links × alle 8 Zellen; "
                     f"nur Tests mit ≥ {spec.min_obs} Trades an ≥ {spec.min_dates} Tagen)"),
        ("Urteil", "PASS ⇔ ≥ %d Trades an ≥ %d Tagen, brutto t ≥ %.2f und p_BH < %.0f %%, netto > 0, Überrendite > 0, "
                   "beide Teilperioden > 0, Latenzvariante > 0" % (spec.min_obs, spec.min_dates, spec.t_critical,
                                                                  100 * spec.fdr_q)),
    ]))

    parts.append("## 2. Hypothesen-Mapping (vor Renditekontakt registriert)")
    parts.append(_md_table(["Gruppe", "Titel", "Imbalance-Zone", "Typ", "Fit", "Preiszone (Registry)", "Exposition",
                            "Position"], [
        (GROUP_LABEL[r.group], r.ticker, r.zone, r.gen_type, r.fit, r.price_zone, r.exposure,
         "long" if r.direction > 0 else "short") for r in result["links"].itertuples()]))

    parts.append("## 3. Signal: Abdeckung, Verteilung, Schocktage (Signaltage "
                 f"{spec.first_day} → {spec.last_day}, Kalendertage)")
    parts.append(_md_table(["Zone", "Typ", "Fenster", "gültig", "Glitch", "eingefroren", "erstes z", "Δ Ø / SD (MW)",
                            "Δ % Median", "z P1 / P99", "Schock A", "Schock B"], [
        (r["zone"], r["gen_type"], r["window"], f"{r['valid']}/{r['days']}", r["glitch"], r["frozen"], r["first_z"],
         f"{_num(r['delta_mean_mw'], 0)} / {_num(r['delta_sd_mw'], 0)}", f"{_num(100 * r['delta_pct_p50'], 1)} %",
         f"{_num(r['z_p01'])} / {_num(r['z_p99'])}", r["shock_A"], r["shock_B"])
        for r in result["signals"].to_dict(orient="records")]))

    parts.append("## 4. Urteil je Gruppe × Typ × Primärzelle (vorab registriert)")
    parts.append("Zelle: mittlere signierte Rendite je Trade in bps (t: Mittel je Signaltag, SE = max(Newey-West, iid), "
                 "Student-t; * p < 0.05, ** < 0.01, *** < 0.001; † hält BH über die Familie).")
    rows = []
    for v in result["verdicts"]:
        c = v["conditions"]
        rows.append((v["group"], v["gen_type"], v["cell"], _cell(v["gross"], bh=v["p_bh"], fdr_q=spec.fdr_q),
                     _p(v["p_bh"]), _cell(v["net_primary"]), _cell(v["excess"]),
                     " / ".join(_bps(p["mean_trade"]) for p in v["subperiods"].values()),
                     _bps(v["latency"]["mean_trade"]) if v["latency"] else "–",
                     "✅ PASS" if v["passed"] else "❌ FAIL", ", ".join(k for k, ok in c.items() if not ok) or "–"))
    parts.append(_md_table(["Gruppe", "Typ", "Zelle", "brutto", "p_BH", "netto (Primärkosten)", "Überrendite",
                            "Teilperioden brutto", "Latenz brutto", "Urteil", "verfehlt"], rows))
    parts.append(f"**{summary['n_pass']} von {len(result['verdicts'])} Urteilen PASS.**")

    for label, key in (("Rohrendite", "family_raw"), ("Überrendite", "family_excess")):
        table = result[key]
        look = _family_lookup(table)
        parts.append(f"## {'5' if key == 'family_raw' else '6'}. Hypothesen-Familie Gruppe × Typ, alle Zellen "
                     f"({label}, signiert, bps)")
        parts.append(_md_table(["Gruppe", "Typ", *cells], [
            (group, gen, *(_cell(look[(LEVEL_GROUP, group, gen + "|", c)], bh=look[(LEVEL_GROUP, group, gen + "|", c)]
                                 ["p_bh"], fdr_q=spec.fdr_q) for c in cells))
            for group, gen in spec.hypotheses()]))
        if key == "family_raw":
            parts.append("### Einzeltitel (Links, Rohrendite)")
            parts.append(_md_table(["Titel", "Zone", "Typ", *cells], [
                (ticker, zone, gen, *(_cell(look[(LEVEL_LINK, group, gen + "|" + ticker, c)],
                                            bh=look[(LEVEL_LINK, group, gen + "|" + ticker, c)]["p_bh"],
                                            fdr_q=spec.fdr_q) for c in cells))
                for group, ticker, zone, gen, _ in spec.links]))
            n_bh = int((table["p_bh"] < spec.fdr_q).sum())
            parts.append(f"BH-Familie Rohrendite: {int(table['p'].notna().sum())} Tests, davon {n_bh} mit p_BH < "
                         f"{spec.fdr_q:.0%}; kleinstes p_BH {_p(float(table['p_bh'].min()))}.")
        else:
            n_bh = int((table["p_bh"] < spec.fdr_q).sum())
            parts.append(f"BH-Familie Überrendite: {int(table['p'].notna().sum())} Tests, davon {n_bh} mit p_BH < "
                         f"{spec.fdr_q:.0%}; kleinstes p_BH {_p(float(table['p_bh'].min()))}.")

    parts.append("## 7. Tag-0-Reaktion (nicht handelbar) und Gegen-Schock-Kontrolle")
    day0 = {(r["window"], r["group"], r["gen_type"]): r for r in result["day0"].to_dict(orient="records")}
    parts.append("Tag 0 = Rendite, bevor das Signal bekannt ist (Hypothesen-Richtung signiert).")
    parts.append(_md_table(["Gruppe", "Typ", *(CELL_LABELS[d] for d, *_ in spec.diagnostic_windows)], [
        (group, gen, *(_cell(day0[(d, group, gen)]) for d, *_ in spec.diagnostic_windows))
        for group, gen in spec.hypotheses()]))
    control = {(r["cell"], r["group"], r["gen_type"]): r for r in result["control"].to_dict(orient="records")}
    parts.append("Gegen-Schock: dieselbe Position am entgegengesetzten Schock (Gruppe A long bei Überdeckung, Gruppe B "
                 "short bei Unterdeckung) - bei symmetrischer Hypothese ≤ 0 erwartet.")
    parts.append(_md_table(["Gruppe", "Typ", *cells], [
        (group, gen, *(_cell(control[(c, group, gen)]) for c in cells)) for group, gen in spec.hypotheses()]))

    parts.append("## 8. Kosten je Primärzelle (netto, bps je Trade)")
    cost = result["costs"]
    scenarios = list(dict.fromkeys(cost["scenario"]))
    look_cost = {(r["group"], r["gen_type"], r["cell"], r["scenario"]): r for r in cost.to_dict(orient="records")}
    parts.append(_md_table(["Gruppe", "Typ", "Zelle", "Ø FTT", *scenarios], [
        (group, gen, cell, _num(look_cost[(group, gen, cell, scenarios[0])]["mean_ftt_bps"], 1),
         *(_cell(look_cost[(group, gen, cell, s)]) for s in scenarios))
        for group, gen in spec.hypotheses() for cell in spec.primary_cells]))

    parts.append("## 9. Sensitivität (brutto / netto, bps je Trade)")
    parts.append(_md_table(["Variante", "Gruppe", "Typ", "Zelle", "brutto", "netto"], [
        (r["variant"], r["group"], r["gen_type"], r["cell"], _cell(r["gross"]), _cell(r["net"]))
        for r in result["sensitivity"]]))

    parts.append("## 10. Strategie-Sicht (informativ, kein Trial)")
    parts.append("Je Gruppe und Zelle ein Trade je Titel und Tag (größtes |z| über die Typen), Tagesrendite = Mittel "
                 f"der Netto-Renditen (0 ohne Trade) auf dem Handelskalender; Sharpe √{spec.trading_days_per_year}; DSR "
                 f"bei N = {spec.dsr_reference_trials} ohne Registrierung. Mehrtägige Trades werden am Signaltag gebucht.")
    parts.append(_md_table(["Gruppe", "Zelle", "Auswahl", "Trades", "Treffer", "Ø brutto", "Ø netto", "Σ netto EUR",
                            "Sharpe", "MaxDD (Σ Tagesrendite)", "PSR", f"DSR (N={spec.dsr_reference_trials})"], [
        (r["group"], r["cell"], r["selection"], int(r.get("n_trades", 0) or 0), _num(r.get("hit_rate"), 3),
         _bps(r.get("mean_gross_bps")), _bps(r.get("mean_net_bps")), _num(r.get("total_net_eur"), 0),
         _num(r.get("sharpe_ann")), f"{_num(100 * r['max_drawdown'], 2)} %" if isinstance(r.get("max_drawdown"), float)
         and math.isfinite(r["max_drawdown"]) else "–", _num(r.get("psr"), 3), _num(r.get("dsr"), 3))
        for r in result["strategy"].to_dict(orient="records")]))

    n_tests = summary["n_tests"]
    parts.append("## 11. Umfang der Tests und Reproduktion")
    parts.append(f"{n_tests['total']} Tests ({', '.join(f'{k} {v}' for k, v in n_tests.items() if k != 'total')}) - "
                 "zählen als Vorab-Exploration jeder späteren Registrierung.")
    parts.append(
        "```bash\n"
        "docker compose --profile research run --rm bot-research python3 -m src.data.imbalance_fetcher --verify\n"
        "docker compose --profile research run --rm bot-research python3 -m src.analysis.renewable_imbalance_engine\n"
        "docker compose --profile research run --rm bot-research python3 -m pytest -q tests/test_imbalance_fetcher.py "
        "tests/test_renewable_imbalance.py\n"
        "```")
    return "\n\n".join(parts) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_outputs(result: Mapping[str, Any], json_path: Path = SUMMARY_PATH, md_path: Path = REPORT_PATH,
                  commit: str | None = None) -> dict[str, Any]:
    """Write the JSON summary and the Markdown report (keeping the manual block of an existing report)."""
    summary = summary_to_json(result, commit=commit)
    _atomic_write_text(json_path, json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    existing = md_path.read_text(encoding="utf-8") if md_path.is_file() else None
    _atomic_write_text(md_path, render_markdown(result, summary, existing))
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def headline(result: Mapping[str, Any]) -> pd.DataFrame:
    """Compact verdict table (one row per group × type × primary cell)."""
    rows = []
    for v in result["verdicts"]:
        rows.append({"group": v["group"], "type": v["gen_type"], "cell": v["cell"], "n": v["gross"]["n_obs"],
                     "gross_bps": v["gross"]["mean_trade"], "t": v["gross"]["t"], "p_bh": v["p_bh"],
                     "net_bps": v["net_primary"]["mean_trade"], "excess_bps": v["excess"]["mean_trade"],
                     "verdict": "PASS" if v["passed"] else "FAIL"})
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (0 = ok, 3 = data error)."""
    parser = argparse.ArgumentParser(description="Renewable Imbalance & Grid Shock (explorativ, kein DSR-Trial).")
    parser.add_argument("--snapshot", type=Path, default=None, help="Snapshot-Verzeichnis (Default: neuester)")
    parser.add_argument("--imbalance-dir", type=Path, default=IMBALANCE_DIR)
    parser.add_argument("--intraday-dir", type=Path, default=INTRADAY_DIR)
    parser.add_argument("--json", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--md", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write", action="store_true", help="nur ausgeben, nichts schreiben")
    parser.add_argument("--plumbing", type=int, default=None, metavar="SEED",
                        help="synthetische Kurse auf den echten Zeitstempeln (nie geschrieben)")
    parser.add_argument("--power-check", type=int, default=None, metavar="N",
                        help="N Seeds: Martingal-Kurse und injizierter EOD-Edge (synthetisch, nie geschrieben)")
    parser.add_argument("--effect-bps", type=float, default=100.0, help="injizierter Edge je Trade (--power-check)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    if args.power_check is not None:
        try:
            table = power_check(load_inputs(args.snapshot, args.imbalance_dir, args.intraday_dir), args.power_check,
                                effect=args.effect_bps / 1e4)
        except (ImbalanceStudyError, FileNotFoundError, OSError, ValueError, KeyError) as exc:
            logger.error("❌ %s", exc)
            return 3
        summary = table.groupby(["kind", "group", "gen_type", "cell"], sort=False).agg(
            pass_rate=("passed", "mean"), median_gross_bps=("gross_bps", "median"), median_t=("t", "median"))
        print(summary.round(3).to_string())
        print(table.groupby("kind")[["passed", "n_bh_family"]].agg(["mean", "max"]).round(3).to_string())
        return 0
    try:
        inputs = load_inputs(args.snapshot, args.imbalance_dir, args.intraday_dir)
        if args.plumbing is not None:
            inputs = synthetic_inputs(inputs, args.plumbing)
        result = run_analysis(inputs)
    except (ImbalanceStudyError, FileNotFoundError, OSError, ValueError, KeyError) as exc:
        logger.error("❌ %s", exc)
        return 3
    print("\nUrteil je Gruppe × Typ × Primärzelle (signiert, bps je Trade):\n"
          + headline(result).round(3).to_string(index=False))
    if args.plumbing is not None:
        logger.info("🔧 Plumbing-Lauf (Seed %d): synthetische Kurse - nichts geschrieben.", args.plumbing)
        return 0
    if not args.no_write:
        summary = write_outputs(result, args.json, args.md, commit=read_git_commit())
        logger.info("✅ %s + %s geschrieben (%d Tests).", args.json, args.md, summary["n_tests"]["total"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
