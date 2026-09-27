"""Frontier 2 - commodity futures spread engine: futures-level CSS / CDS and TTF ↔ EUA stat-arb (mean reversion).

The equity sleeve is closed (holdout A1 failed, §4d; hedged generators and FTT leave no alpha, §4g-§4i). This module
tests the commodity legs directly: the implied Clean Spark / Clean Dark Spread on futures level and the TTF ↔ EUA
cointegration spread, traded by a rolling z-score mean-reversion rule after futures costs.

Status and governance
---------------------
* The whole specification (``SPEC``, hashed into every report) is frozen and committed before the first run on real
  prices (blind protocol as in §4g-§4i); before that only synthetic martingale prices on the real calendar and roll
  windows (``--plumbing``). Changing ``SPEC`` after the real run is a new, documented research decision.
* **Exploratory dev backtest, not a registered DSR trial.** Nothing is written to ``data/dsr_trial_log.json`` (the
  repository copy is stale - 2 of the server's 5 entries, §4d). DSR is computed at N = ``dsr_prior_trials`` (5, the
  server log) + the 9 variants of this study = 14, with V[SR] = max(cross-variant variance, 1/(T−1)). A PASS would only
  qualify a pre-registered forward paper trial (N ≥ 6), never a live signal.
* The CSS series of the power zone was already computed in §4h (lead-lag against equities); no rule has ever traded it.

Instruments (``futures_fetcher``) - read this before any number
---------------------------------------------------------------
* TTF front-month (Yahoo TTF=F), roll-window changes neutralised; EUA = SendeCO2 **spot** as front-December proxy (carry
  not modelled); API2 coal front-month (MTF=F, USD → EUR, ends 2025-12-31), roll-window changes neutralised.
* **Power = DE-LU SDAC day-ahead baseload of delivery day t, ``tradeable = False``.** No power futures series exists in
  the repository. The day-ahead price of day t belongs to one delivery day; the change from t to t+1 compares two
  different products and is not the PnL of any position. The CSS and CDS variants are run as requested, but their
  power-leg PnL is reported separately and the pre-registered verdict requires every leg to be tradeable - with this
  data CSS/CDS cannot PASS, whatever their Sharpe (tradeability test in §2 of the report: lag-1 autocorrelation of the
  day-to-day changes per leg, and the leg decomposition of every variant).

Spreads (EUR/MWh_el for CSS/CDS, log units for TTF↔EUA)
-------------------------------------------------------
    css      S = P − G/η_gas − e_gas·E                    η_gas = 0.50, e_gas = 0.375 t/MWh_el (task formula)
    cds      S = P − (C/6.978)/η_coal − e_coal·E          η_coal = 0.38, e_coal = 0.85, API2 6 000 kcal/kg = 6.978 MWh/t
    ttf_eua  s = ln G − β·ln E                            β from the TRAIN log-OLS (frozen), Engle-Granger p on TRAIN
Row t: settlements of t (known 18:00 CET/CEST, coal 20:30) and the day-ahead baseload of delivery day t (published t−1
13:00). z_W(t) = (S_t − mean_W)/sd_W over the W grid days ending at t (ddof 1), W ∈ {20, 60, 120}.

Trading rule (one position per variant, project rules §3 with entry 2.0)
-------------------------------------------------------------------------
* Signal at the close of t, fill at the **settlement of the next grid day** (trade-at-settlement); PnL accrues from that
  settlement on. Entry 2.0 ≤ |z| < 3.8: z > 0 → short the spread (css/cds: short power, long fuel + EUA; ttf_eua: short
  TTF, long EUA), z < 0 → long. Exit (next settlement): reversal |z| back inside 0.5 (direction-aware), hard stop |z| ≥ 3.8
  in the trade's direction, time stop = holding ≥ clip(⌈2.5 · t½⌉, 5, 120) grid days with the OU half-life t½ of the
  spread level on TRAIN (``features.half_life``); an open position is closed at the settlement of the window's last day.
* Size at entry: gross notional Σ|q_k·p_k| = 1 000 000 EUR (capital 1 000 000 EUR). css/cds: physical ratio of the
  formula (1 MWh_el : 1/η MWh_th gas or t coal : e t CO₂); ttf_eua: β-neutral in log space, N_TTF = G/(1+β),
  N_EUA = β·G/(1+β). Quantities are fixed for the life of the trade; daily PnL = Σ q_k·Δp_k (roll-neutralised Δp).
* Costs per fill and leg: half of the 2.0 bps round-trip spread on the leg notional, 1.25 EUR per lot (TTF / power
  730 MWh, EUA / coal 1 000 t; fractional lots), FTT 0 (futures are outside the equity transaction taxes). Sensitivity:
  0 / 2 / 5 / 10 / 25 bps round trip per leg, break-even spread. Daily MtM returns = net PnL / capital; Sharpe √252.

Protocol
--------
* Window 2018-01-02 → 2026-09-25 (CDS to the last coal print). Chronological 60/40 split of the grid days; embargo =
  the longest possible holding of any variant (max time stop + 1). TRAIN: β, Engle-Granger p, t½ and the selection of
  W* per family (highest TRAIN net Sharpe, rounded to 6 decimals, ties → larger W). TEST: flat start, W* evaluated once.
  FULL: continuous run with the TRAIN parameters (descriptive).
* Pre-registered verdict per family (W*): PASS ⇔ (1) every leg tradeable, (2) premise - ttf_eua: Engle-Granger
  p ≤ 0.05 on TRAIN and β ≥ 0.05, (3) TEST net Sharpe > 0, (4) TEST DSR ≥ 95 % (N = 14), (5) TEST net PnL > 0 at 10 bps
  round trip per leg, (6) FULL net PnL outside 2022 > 0 (no single-crisis dependence). Otherwise FAIL.
* Reading (pre-registered): FAIL with TEST net Sharpe ≤ 0 = falsified; FAIL on the DSR alone (every other rule met) =
  not proven - the rule is strict: in the power check (synthetic, real calendar) a true, tradeable TTF↔EUA OU edge with
  t½ = 5 days and sd = 8 % (median TEST net Sharpe ≈ 1.8) passes in only ≈ 15 % of runs, martingale prices in 0 %. Such
  a result would qualify at most a pre-registered forward paper trial, never a live signal.

Usage::

    python3 -m src.analysis.commodity_futures_engine                  # real run → JSON + Markdown
    python3 -m src.analysis.commodity_futures_engine --no-write       # print only
    python3 -m src.analysis.commodity_futures_engine --plumbing 7     # synthetic martingale prices (never written)
"""

from __future__ import annotations

import argparse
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
from statsmodels.tsa.stattools import coint

from src.analysis.clean_spark_spread import COAL_MWH_TH_PER_TONNE
from src.config import DATA_DIR, PROJECT_ROOT
from src.data.futures_fetcher import (
    FUTURES_DIR,
    INSTRUMENTS,
    FuturesDataError,
    load_futures_series,
    neutralised_changes,
    read_manifest,
)
from src.features.half_life import estimate_ou_half_life
from src.monitoring.code_version import read_git_commit
from src.research.dsr_calculator import calculate_dsr
from src.research.performance import annualized_sharpe, max_drawdown, return_moments

logger = logging.getLogger(__name__)

SUMMARY_PATH: Final[Path] = DATA_DIR / "fundamental" / "futures_summary.json"
REPORT_PATH: Final[Path] = PROJECT_ROOT / "docs" / "COMMODITY_FUTURES_RESULTS.md"
MANUAL_BEGIN: Final[str] = "<!-- MANUAL-BEGIN: kept verbatim when the report is regenerated -->"
MANUAL_END: Final[str] = "<!-- MANUAL-END -->"

FAMILY_CSS: Final[str] = "css"
FAMILY_CDS: Final[str] = "cds"
FAMILY_TTF_EUA: Final[str] = "ttf_eua"
FAMILIES: Final[tuple[str, ...]] = (FAMILY_CSS, FAMILY_CDS, FAMILY_TTF_EUA)
FAMILY_LEGS: Final[dict[str, tuple[str, ...]]] = {
    FAMILY_CSS: ("power", "ttf", "eua"), FAMILY_CDS: ("power", "coal", "eua"), FAMILY_TTF_EUA: ("ttf", "eua")}
FAMILY_LABEL: Final[dict[str, str]] = {
    FAMILY_CSS: "Clean Spark Spread (Power − TTF/0.50 − 0.375·EUA)",
    FAMILY_CDS: "Clean Dark Spread (Power − API2/6.978/0.38 − 0.85·EUA)",
    FAMILY_TTF_EUA: "TTF ↔ EUA log spread (ln TTF − β·ln EUA)"}

WINDOW_FULL: Final[str] = "full"
WINDOW_TRAIN: Final[str] = "train"
WINDOW_TEST: Final[str] = "test"
WINDOWS: Final[tuple[str, ...]] = (WINDOW_FULL, WINDOW_TRAIN, WINDOW_TEST)

EXIT_REVERSAL: Final[str] = "reversal"
EXIT_HARD_STOP: Final[str] = "hard_stop"
EXIT_TIME_STOP: Final[str] = "time_stop"
EXIT_WINDOW_END: Final[str] = "window_end"
EXIT_REASONS: Final[tuple[str, ...]] = (EXIT_REVERSAL, EXIT_HARD_STOP, EXIT_TIME_STOP, EXIT_WINDOW_END)

LONG: Final[int] = 1
SHORT: Final[int] = -1


class FuturesStudyError(ValueError):
    """Inputs or intermediate results violate the study's contract (timing, units, windows)."""


@dataclass(frozen=True, slots=True)
class FuturesSpreadSpec:
    """Pre-registered specification (frozen 2026-09-27 before the first run on real prices).

    Attributes:
        version: Specification id (printed in every report).
        families: Spread families (css, cds, ttf_eua).
        power_zone: Day-ahead zone of the power proxy (must equal ``futures_fetcher.POWER_ZONE``).
        z_windows: Rolling z-score windows in grid days.
        entry_z / exit_z / stop_z: Entry threshold, reversal exit band and hard stop (|z|).
        halflife_multiple / time_stop_bounds: Time stop = clip(⌈multiple · t½⌉, lo, hi) grid days (hi if t½ undefined).
        eta_gas / e_gas / eta_coal / e_coal / coal_mwh_th_per_t: Spread formula (task values, §4h).
        trade_start / trade_end: Backtest window (grid days inside).
        train_fraction: Chronological share of TRAIN grid days.
        capital_eur / gross_notional_eur: Capital base of the returns and gross notional per trade at entry.
        commission_per_lot_eur / spread_bps_round_trip / ftt_bps: Primary cost model (per leg; half spread per fill).
        cost_sensitivity_bps / stress_cost_bps: Round-trip spreads of the sensitivity table and of verdict rule 5.
        beta_min / eg_pvalue_max: Premise of the ttf_eua family (hedge ratio, Engle-Granger on TRAIN).
        dsr_prior_trials / dsr_threshold: N of earlier registered trials (server log) and the DSR hurdle.
        crisis_year: Calendar year excluded in verdict rule 6.
        trading_days_per_year: Sharpe annualisation.
        acf_lags: Lags of the tradeability autocorrelation table.
        selection_decimals: Rounding of the TRAIN Sharpe before the W* ranking.
        power_check_seeds / power_check_halflife / power_check_sd: Synthetic power check reported with every real run
            (martingale prices vs. an injected tradeable TTF↔EUA OU edge on the real calendar).
    """

    version: str = "futures-v1-2026-09-27"
    families: tuple[str, ...] = FAMILIES
    power_zone: str = "DE_LU"
    z_windows: tuple[int, ...] = (20, 60, 120)
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 3.8
    halflife_multiple: float = 2.5
    time_stop_bounds: tuple[int, int] = (5, 120)
    eta_gas: float = 0.50
    e_gas: float = 0.375
    eta_coal: float = 0.38
    e_coal: float = 0.85
    coal_mwh_th_per_t: float = COAL_MWH_TH_PER_TONNE
    trade_start: str = "2018-01-02"
    trade_end: str = "2026-09-25"
    train_fraction: float = 0.60
    capital_eur: float = 1_000_000.0
    gross_notional_eur: float = 1_000_000.0
    commission_per_lot_eur: float = 1.25
    spread_bps_round_trip: float = 2.0
    ftt_bps: float = 0.0
    cost_sensitivity_bps: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 25.0)
    stress_cost_bps: float = 10.0
    beta_min: float = 0.05
    eg_pvalue_max: float = 0.05
    dsr_prior_trials: int = 5
    dsr_threshold: float = 0.95
    crisis_year: int = 2022
    trading_days_per_year: int = 252
    acf_lags: tuple[int, ...] = (1, 2, 3, 4, 5)
    selection_decimals: int = 6
    power_check_seeds: int = 20
    power_check_halflife: float = 5.0
    power_check_sd: float = 0.08

    def __post_init__(self) -> None:
        if not 0 < self.exit_z < self.entry_z < self.stop_z:
            raise ValueError("0 < exit_z < entry_z < stop_z verlangt.")
        if not self.z_windows or any(w < 5 for w in self.z_windows) or list(self.z_windows) != sorted(self.z_windows):
            raise ValueError("z_windows aufsteigend und ≥ 5 verlangt.")
        lo, hi = self.time_stop_bounds
        if not 1 <= lo <= hi or self.halflife_multiple <= 0:
            raise ValueError("Ungültiger Time-Stop.")
        if not 0.1 < self.train_fraction < 0.9:
            raise ValueError("train_fraction muss in (0.1, 0.9) liegen.")
        if min(self.capital_eur, self.gross_notional_eur) <= 0 or self.commission_per_lot_eur < 0:
            raise ValueError("Kapital/Nominal positiv, Kommission ≥ 0 verlangt.")
        if self.spread_bps_round_trip not in self.cost_sensitivity_bps or self.stress_cost_bps not in \
                self.cost_sensitivity_bps:
            raise ValueError("Primär- und Stresskosten müssen in cost_sensitivity_bps liegen.")
        if set(self.families) - set(FAMILIES) or pd.Timestamp(self.trade_start) >= pd.Timestamp(self.trade_end):
            raise ValueError("Unbekannte Familie oder leeres Fenster.")
        if self.ftt_bps < 0 or self.dsr_prior_trials < 0 or not 0 < self.dsr_threshold < 1:
            raise ValueError("Ungültige FTT/DSR-Parameter.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification (printed in every report)."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def n_variants(self) -> int:
        """Variants evaluated in this study (families × windows)."""
        return len(self.families) * len(self.z_windows)

    @property
    def dsr_trials(self) -> int:
        """N of the DSR: earlier registered trials + every variant of this study."""
        return self.dsr_prior_trials + self.n_variants


SPEC: Final[FuturesSpreadSpec] = FuturesSpreadSpec()


def variant_key(family: str, window: int) -> str:
    """Stable variant id, e.g. ``css_W20``."""
    return f"{family}_W{window}"


# ---------------------------------------------------------------------------------------------------------------------
# Spread models (TRAIN estimation)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class FamilyModel:
    """Frozen TRAIN parameters and the spread level of one family on the grid."""

    family: str
    legs: tuple[str, ...]
    level: pd.Series
    unit_change: pd.Series
    beta: float | None
    alpha: float | None
    eg_pvalue: float | None
    halflife_bars: float
    time_stop: int
    data_end: pd.Timestamp


def unit_weights(family: str, spec: FuturesSpreadSpec = SPEC) -> dict[str, float]:
    """Physical quantities per long-spread unit (1 MWh_el) of css/cds: power +1 MWh, fuel and CO₂ short."""
    if family == FAMILY_CSS:
        return {"power": 1.0, "ttf": -1.0 / spec.eta_gas, "eua": -spec.e_gas}
    if family == FAMILY_CDS:
        return {"power": 1.0, "coal": -1.0 / (spec.coal_mwh_th_per_t * spec.eta_coal), "eua": -spec.e_coal}
    raise FuturesStudyError(f"{family}: keine physikalischen Gewichte (β-Spread).")


def spread_level(frame: pd.DataFrame, family: str, spec: FuturesSpreadSpec = SPEC,
                 beta: float | None = None) -> pd.Series:
    """Spread level on the grid from the quoted (unadjusted) prices; NaN where a leg is missing."""
    if family in (FAMILY_CSS, FAMILY_CDS):
        weights = unit_weights(family, spec)
        level = np.zeros(len(frame))
        for leg, w in weights.items():
            level = level + w * frame[f"{leg}_price"].to_numpy(dtype=float)
    elif family == FAMILY_TTF_EUA:
        if beta is None or not math.isfinite(beta):
            raise FuturesStudyError("ttf_eua: β fehlt.")
        with np.errstate(divide="ignore", invalid="ignore"):
            level = np.log(frame["ttf_price"].to_numpy(dtype=float)) - beta * np.log(
                frame["eua_price"].to_numpy(dtype=float))
    else:
        raise FuturesStudyError(f"Unbekannte Familie {family!r}.")
    return pd.Series(level, index=frame.index, name=family, dtype=float)


def unit_change(frame: pd.DataFrame, family: str, spec: FuturesSpreadSpec = SPEC,
                beta: float | None = None) -> pd.Series:
    """Attainable change of one long-spread unit (roll-neutralised; power leg included as delivered)."""
    if family in (FAMILY_CSS, FAMILY_CDS):
        weights = unit_weights(family, spec)
        chg = np.zeros(len(frame))
        for leg, w in weights.items():
            chg = chg + w * frame[f"{leg}_chg"].to_numpy(dtype=float)
    else:
        if beta is None:
            raise FuturesStudyError("ttf_eua: β fehlt.")
        chg = frame["ttf_logchg"].to_numpy(dtype=float) - beta * frame["eua_logchg"].to_numpy(dtype=float)
    return pd.Series(chg, index=frame.index, name=family, dtype=float)


def time_stop_from_halflife(halflife: float, spec: FuturesSpreadSpec = SPEC) -> int:
    """clip(⌈multiple · t½⌉, lo, hi); ``hi`` if t½ is undefined (no mean reversion on TRAIN)."""
    lo, hi = spec.time_stop_bounds
    if not math.isfinite(halflife) or halflife <= 0:
        return hi
    return int(min(max(math.ceil(spec.halflife_multiple * halflife), lo), hi))


def fit_family(frame: pd.DataFrame, family: str, train_days: pd.DatetimeIndex,
               spec: FuturesSpreadSpec = SPEC) -> FamilyModel:
    """Estimate β / Engle-Granger p (ttf_eua) and the OU half-life on TRAIN days only.

    Raises:
        FuturesStudyError: too few TRAIN observations.
    """
    legs = FAMILY_LEGS[family]
    train = frame.loc[frame.index.isin(train_days)]
    beta = alpha = eg_p = None
    if family == FAMILY_TTF_EUA:
        y = np.log(train["ttf_price"].to_numpy(dtype=float))
        x = np.log(train["eua_price"].to_numpy(dtype=float))
        ok = np.isfinite(y) & np.isfinite(x)
        if ok.sum() < 100:
            raise FuturesStudyError("ttf_eua: < 100 TRAIN-Beobachtungen.")
        slope, intercept = np.polyfit(x[ok], y[ok], 1)
        beta, alpha = float(slope), float(intercept)
        eg_p = float(coint(y[ok], x[ok], trend="c")[1])
    level = spread_level(frame, family, spec, beta)
    halflife = estimate_ou_half_life(level.loc[level.index.isin(train_days)])
    complete = frame[[f"{leg}_price" for leg in legs]].notna().all(axis=1)
    if not complete.any():
        raise FuturesStudyError(f"{family}: kein Tag mit allen Legs.")
    return FamilyModel(family=family, legs=legs, level=level, unit_change=unit_change(frame, family, spec, beta),
                       beta=beta, alpha=alpha, eg_pvalue=eg_p, halflife_bars=float(halflife),
                       time_stop=time_stop_from_halflife(halflife, spec),
                       data_end=pd.Timestamp(frame.index[complete.to_numpy()].max()))


def rolling_z(level: pd.Series, window: int) -> pd.Series:
    """z_W(t) = (S_t − mean)/sd over the W grid days ending at t (inclusive, ddof 1); NaN before W observations."""
    mean = level.rolling(window, min_periods=window).mean()
    std = level.rolling(window, min_periods=window).std(ddof=1)
    z = (level - mean) / std.where(std > 0)
    return z.rename(f"z{window}")


# ---------------------------------------------------------------------------------------------------------------------
# Execution and simulation
# ---------------------------------------------------------------------------------------------------------------------
def entry_quantities(family: str, direction: int, prices: Mapping[str, float], model: FamilyModel,
                     spec: FuturesSpreadSpec = SPEC) -> dict[str, float] | None:
    """Signed leg quantities (MWh / t) for a trade in ``direction`` at the fill prices; None if a price is unusable."""
    if any(not math.isfinite(prices.get(leg, float("nan"))) for leg in model.legs):
        return None
    if family in (FAMILY_CSS, FAMILY_CDS):
        weights = unit_weights(family, spec)
        per_unit = sum(abs(w) * abs(prices[leg]) for leg, w in weights.items())
        if per_unit <= 0:
            return None
        units = spec.gross_notional_eur / per_unit
        return {leg: direction * units * w for leg, w in weights.items()}
    beta = float(model.beta) if model.beta is not None else float("nan")
    if not beta > 0 or prices["ttf"] <= 0 or prices["eua"] <= 0:
        return None
    n_ttf = spec.gross_notional_eur / (1.0 + beta)
    n_eua = spec.gross_notional_eur * beta / (1.0 + beta)
    return {"ttf": direction * n_ttf / prices["ttf"], "eua": -direction * n_eua / prices["eua"]}


def fill_costs(quantities: Mapping[str, float], prices: Mapping[str, float], *, opening: bool,
               spec: FuturesSpreadSpec = SPEC) -> dict[str, float]:
    """Costs of one fill (entry or exit) over all legs: half spread, commission per lot, FTT on bought legs.

    Returns:
        ``notional`` (Σ|q·p|), ``spread`` (at the primary round trip), ``commission``, ``ftt``, ``total``.
    """
    notional = commission = ftt = 0.0
    for leg, q in quantities.items():
        leg_notional = abs(q) * abs(prices[leg])
        notional += leg_notional
        commission += spec.commission_per_lot_eur * abs(q) / INSTRUMENTS[leg].lot_size
        bought = q > 0 if opening else q < 0
        if bought:
            ftt += leg_notional * spec.ftt_bps / 1e4
    spread = notional * spec.spread_bps_round_trip / 2.0 / 1e4
    return {"notional": notional, "spread": spread, "commission": commission, "ftt": ftt,
            "total": spread + commission + ftt}


def exit_reason(direction: int, z: float, holding: int, time_stop: int, spec: FuturesSpreadSpec = SPEC) -> str | None:
    """Direction-aware exit at the close (precedence hard stop > reversal > time stop); None = hold."""
    if math.isfinite(z):
        if direction == LONG:
            if z <= -spec.stop_z:
                return EXIT_HARD_STOP
            if z >= -spec.exit_z:
                return EXIT_REVERSAL
        else:
            if z >= spec.stop_z:
                return EXIT_HARD_STOP
            if z <= spec.exit_z:
                return EXIT_REVERSAL
    if holding >= time_stop:
        return EXIT_TIME_STOP
    return None


def entry_direction(z: float, spec: FuturesSpreadSpec = SPEC) -> int:
    """+1 (long spread) for z ≤ −entry, −1 (short) for z ≥ +entry, 0 otherwise; never at or beyond the hard stop."""
    if not math.isfinite(z) or abs(z) < spec.entry_z or abs(z) >= spec.stop_z:
        return 0
    return SHORT if z > 0 else LONG


@dataclass
class SimResult:
    """Trades and daily PnL of one variant on one window."""

    trades: pd.DataFrame
    daily: pd.DataFrame
    start: pd.Timestamp
    end: pd.Timestamp


DAILY_COLUMNS: Final[tuple[str, ...]] = ("gross", "fill_notional", "spread", "commission", "ftt", "cost", "net",
                                         "position")


def simulate(frame: pd.DataFrame, model: FamilyModel, z: pd.Series, start: object, end: object,
             spec: FuturesSpreadSpec = SPEC) -> SimResult:
    """Run the trading rule on grid days [start, end] from a flat book.

    Timeline per grid day i: (1) mark the open position from settlement i−1 to i with the roll-neutralised changes,
    (2) execute the order decided at the close of i−1 at the settlement of i (costs booked on i), (3) decide at the
    close of i (exit rules or entry) - executed at i+1. An open position is closed at the settlement of ``end``.

    Raises:
        FuturesStudyError: empty window or a z-series that is not aligned with the frame.
    """
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    days = frame.index[(frame.index >= lo) & (frame.index <= hi)]
    if len(days) < 2:
        raise FuturesStudyError(f"{model.family}: Fenster {lo.date()} → {hi.date()} hat < 2 Handelstage.")
    if not z.index.equals(frame.index):
        raise FuturesStudyError("z-Reihe nicht auf dem Handelsraster.")
    legs = model.legs
    first, last = (int(i) for i in frame.index.get_indexer(pd.DatetimeIndex([days[0], days[-1]])))
    prices = {leg: frame[f"{leg}_price"].to_numpy(dtype=float) for leg in legs}
    changes = {leg: frame[f"{leg}_chg"].to_numpy(dtype=float) for leg in legs}
    zz = z.to_numpy(dtype=float)
    n = last - first + 1
    book = {name: np.zeros(n) for name in DAILY_COLUMNS}
    leg_pnl = {leg: np.zeros(n) for leg in legs}
    trades: list[dict[str, Any]] = []
    position: dict[str, Any] | None = None
    order: dict[str, Any] | None = None
    nan_marks = 0

    def book_fill(i: int, qty: Mapping[str, float], opening: bool) -> dict[str, float]:
        px = {leg: float(prices[leg][i]) for leg in legs}
        costs = fill_costs(qty, px, opening=opening, spec=spec)
        j = i - first
        book["fill_notional"][j] += costs["notional"]
        book["spread"][j] += costs["spread"]
        book["commission"][j] += costs["commission"]
        book["ftt"][j] += costs["ftt"]
        return costs

    def close(i: int, reason: str) -> None:
        nonlocal position
        assert position is not None
        costs = book_fill(i, position["q"], opening=False)
        gross = float(sum(leg_pnl[leg][position["fill_i"] - first:i - first + 1].sum() for leg in legs))
        leg_part = {f"gross_{leg}": float(leg_pnl[leg][position["fill_i"] - first:i - first + 1].sum())
                    for leg in legs}
        cost = position["entry_cost"] + costs["total"]
        trades.append({
            "signal_day": frame.index[position["signal_i"]], "entry_day": frame.index[position["fill_i"]],
            "exit_signal_day": frame.index[position["exit_signal_i"]] if position.get("exit_signal_i") is not None
            else frame.index[i], "exit_day": frame.index[i], "direction": position["direction"],
            "entry_z": position["entry_z"], "exit_z": float(zz[i]) if reason == EXIT_WINDOW_END
            else position.get("exit_z", float("nan")), "holding_days": i - position["fill_i"], "exit_reason": reason,
            "entry_notional": position["entry_notional"], **{f"q_{leg}": position["q"][leg] for leg in legs},
            **{f"entry_{leg}": position["entry_px"][leg] for leg in legs},
            **{f"exit_{leg}": float(prices[leg][i]) for leg in legs},
            "gross_pnl": gross, **leg_part, "cost": cost, "net_pnl": gross - cost})
        position = None

    for i in range(first, last + 1):
        j = i - first
        # (1) mark to market from the previous settlement
        if position is not None and i > position["fill_i"]:
            for leg in legs:
                change = changes[leg][i]
                if math.isfinite(change):
                    leg_pnl[leg][j] += position["q"][leg] * change
                else:
                    nan_marks += 1
        # (2) execute the order of the previous close at this settlement
        if order is not None:
            if order["kind"] == "exit" and position is not None:
                position["exit_signal_i"] = order["signal_i"]
                position["exit_z"] = order["z"]
                close(i, order["reason"])
            elif order["kind"] == "entry" and position is None:
                px = {leg: float(prices[leg][i]) for leg in legs}
                qty = entry_quantities(model.family, order["direction"], px, model, spec)
                if qty is not None:
                    costs = book_fill(i, qty, opening=True)
                    position = {"direction": order["direction"], "q": qty, "fill_i": i, "signal_i": order["signal_i"],
                                "entry_z": order["z"], "entry_px": px, "entry_cost": costs["total"],
                                "entry_notional": costs["notional"]}
            order = None
        # (3) decide at the close
        if position is not None:
            if i == last:
                close(i, EXIT_WINDOW_END)
            else:
                reason = exit_reason(position["direction"], float(zz[i]), i - position["fill_i"], model.time_stop,
                                     spec)
                if reason is not None:
                    order = {"kind": "exit", "reason": reason, "signal_i": i, "z": float(zz[i])}
        elif i < last - 1:
            direction = entry_direction(float(zz[i]), spec)
            if direction != 0:
                order = {"kind": "entry", "direction": direction, "signal_i": i, "z": float(zz[i])}
        if position is not None:
            book["position"][j] = position["direction"]

    gross = np.zeros(n)
    for leg in legs:
        gross += leg_pnl[leg]
    book["gross"] = gross
    book["cost"] = book["spread"] + book["commission"] + book["ftt"]
    book["net"] = gross - book["cost"]
    daily = pd.DataFrame(book, index=days)
    for leg in legs:
        daily[f"gross_{leg}"] = leg_pnl[leg]
    if nan_marks:
        logger.warning("%s: %d Leg-Tage ohne Kursänderung in offener Position (als 0 bewertet).", model.family,
                       nan_marks)
    trade_frame = pd.DataFrame(trades)
    return SimResult(trades=trade_frame, daily=daily, start=pd.Timestamp(days[0]), end=pd.Timestamp(days[-1]))


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------
def cost_at(daily: pd.DataFrame, bps_round_trip: float) -> pd.Series:
    """Daily cost at another round-trip spread (commission and FTT unchanged)."""
    return daily["fill_notional"] * bps_round_trip / 2.0 / 1e4 + daily["commission"] + daily["ftt"]


def window_metrics(sim: SimResult, legs: Sequence[str], spec: FuturesSpreadSpec = SPEC) -> dict[str, Any]:
    """Performance of one simulation: trades, win rate, PnL, Sharpe, moments, drawdown, costs, legs, break-even."""
    daily, trades = sim.daily, sim.trades
    returns = daily["net"] / spec.capital_eur
    gross_returns = daily["gross"] / spec.capital_eur
    skew, kurt = return_moments(returns)
    sharpe = annualized_sharpe(returns, spec.trading_days_per_year)
    n_obs = int(len(returns))
    psr = calculate_dsr(sharpe, 1, n_obs, skew, kurt, periods_per_year=spec.trading_days_per_year)[2] \
        if n_obs > 2 else float("nan")
    gross_pnl = float(daily["gross"].sum())
    fill_notional = float(daily["fill_notional"].sum())
    fixed = float(daily["commission"].sum() + daily["ftt"].sum())
    leg_gross = {leg: float(daily[f"gross_{leg}"].sum()) for leg in legs}
    non_tradeable = [leg for leg in legs if not INSTRUMENTS[leg].tradeable]
    n_trades = int(len(trades))
    wins = int((trades["net_pnl"] > 0).sum()) if n_trades else 0
    years = pd.DatetimeIndex(daily.index).year.to_numpy()
    return {
        "start": sim.start, "end": sim.end, "n_days": n_obs, "n_trades": n_trades,
        "win_rate": wins / n_trades if n_trades else float("nan"),
        "avg_holding_days": float(trades["holding_days"].mean()) if n_trades else float("nan"),
        "exposure_share": float((daily["position"] != 0).mean()),
        "gross_pnl": gross_pnl, "cost": float(daily["cost"].sum()), "spread_cost": float(daily["spread"].sum()),
        "commission": float(daily["commission"].sum()), "ftt": float(daily["ftt"].sum()),
        "net_pnl": float(daily["net"].sum()),
        "net_return_pct": 100.0 * float(returns.sum()),
        "sharpe_net": sharpe, "sharpe_gross": annualized_sharpe(gross_returns, spec.trading_days_per_year),
        "sharpe_per_period": sharpe / math.sqrt(spec.trading_days_per_year),
        "skewness": skew, "kurtosis": kurt, "psr": psr,
        "max_drawdown_eur": max_drawdown(returns) * spec.capital_eur,
        "max_drawdown_pct": 100.0 * max_drawdown(returns),
        "fill_notional": fill_notional,
        "breakeven_bps_round_trip": 2e4 * (gross_pnl - fixed) / fill_notional if fill_notional > 0 else float("nan"),
        "leg_gross_pnl": leg_gross,
        "gross_non_tradeable": float(sum(leg_gross[leg] for leg in non_tradeable)),
        "gross_tradeable": float(sum(v for leg, v in leg_gross.items() if leg not in non_tradeable)),
        "exit_reasons": {r: int((trades["exit_reason"] == r).sum()) if n_trades else 0 for r in EXIT_REASONS},
        "cost_sensitivity": {f"{bps:g}": {"net_pnl": float((daily["gross"] - cost_at(daily, bps)).sum()),
                                          "sharpe_net": annualized_sharpe((daily["gross"] - cost_at(daily, bps))
                                                                          / spec.capital_eur,
                                                                          spec.trading_days_per_year)}
                             for bps in spec.cost_sensitivity_bps},
        "yearly_net_pnl": {str(y): float(v) for y, v in daily["net"].groupby(years).sum().items()},
        "net_pnl_ex_crisis": float(daily["net"].to_numpy()[years != spec.crisis_year].sum()),
    }


def add_dsr(metrics: dict[str, dict[str, dict[str, Any]]], spec: FuturesSpreadSpec = SPEC) -> dict[str, Any]:
    """DSR per variant and window: N = prior + variants, V[SR] = max(cross-variant variance, 1/(T−1)) per window."""
    info: dict[str, Any] = {}
    for window in WINDOWS:
        per_period = [m[window]["sharpe_per_period"] for m in metrics.values() if window in m
                      and math.isfinite(m[window]["sharpe_per_period"])]
        cross = float(np.var(per_period, ddof=1)) if len(per_period) > 1 else float("nan")
        info[window] = {"cross_variant_sr_variance": cross, "n_variants": len(per_period)}
        for key, m in metrics.items():
            if window not in m:
                continue
            row = m[window]
            t_obs = row["n_days"]
            if t_obs < 3:
                row.update(dsr=float("nan"), dsr_sr0_annualized=float("nan"), dsr_variance=float("nan"))
                continue
            variance = max(cross if math.isfinite(cross) else 0.0, 1.0 / (t_obs - 1))
            sr0, _z, prob = calculate_dsr(row["sharpe_net"], spec.dsr_trials, t_obs, row["skewness"], row["kurtosis"],
                                          periods_per_year=spec.trading_days_per_year, trial_sr_variance=variance)
            row.update(dsr=prob, dsr_sr0_annualized=sr0, dsr_variance=variance)
    return info


def select_window(metrics: Mapping[str, Mapping[str, Mapping[str, Any]]], family: str,
                  spec: FuturesSpreadSpec = SPEC) -> int:
    """W* = highest TRAIN net Sharpe (rounded), ties → larger W (fewer, slower trades)."""
    ranked = sorted(spec.z_windows, key=lambda w: (round(metrics[variant_key(family, w)][WINDOW_TRAIN]["sharpe_net"],
                                                         spec.selection_decimals), w), reverse=True)
    return int(ranked[0])


def family_verdict(family: str, model: FamilyModel, chosen: Mapping[str, Mapping[str, Any]],
                   spec: FuturesSpreadSpec = SPEC) -> dict[str, Any]:
    """Pre-registered PASS/FAIL of one family for its selected window."""
    test, full = chosen[WINDOW_TEST], chosen[WINDOW_FULL]
    stress = test["cost_sensitivity"][f"{spec.stress_cost_bps:g}"]["net_pnl"]
    if family == FAMILY_TTF_EUA:
        premise = (model.eg_pvalue is not None and model.eg_pvalue <= spec.eg_pvalue_max
                   and model.beta is not None and model.beta >= spec.beta_min)
    else:
        premise = True
    checks = {
        "tradeable": all(INSTRUMENTS[leg].tradeable for leg in model.legs),
        "premise": bool(premise),
        "oos_sharpe_positive": bool(test["sharpe_net"] > 0),
        "oos_dsr": bool(math.isfinite(test["dsr"]) and test["dsr"] >= spec.dsr_threshold),
        "oos_stress_positive": bool(stress > 0),
        "ex_crisis_positive": bool(full["net_pnl_ex_crisis"] > 0),
    }
    return {"checks": checks, "passed": all(checks.values()), "failed": [k for k, v in checks.items() if not v],
            "test_net_pnl_stress": stress}


# ---------------------------------------------------------------------------------------------------------------------
# Tradeability diagnostics
# ---------------------------------------------------------------------------------------------------------------------
def autocorrelations(values: pd.Series, lags: Sequence[int]) -> dict[str, float]:
    """Sample autocorrelation of a change series at the given lags (NaN dropped, mean removed)."""
    x = values.dropna().to_numpy(dtype=float)
    out: dict[str, float] = {"n": float(len(x))}
    if len(x) < max(lags) + 3:
        return {**out, **{f"acf{k}": float("nan") for k in lags}}
    x = x - x.mean()
    denom = float(np.dot(x, x))
    for k in lags:
        out[f"acf{k}"] = float(np.dot(x[k:], x[:-k]) / denom) if denom > 0 else float("nan")
    out["band95"] = 1.96 / math.sqrt(len(x))
    return out


def tradeability_table(frame: pd.DataFrame, models: Mapping[str, FamilyModel], days: pd.DatetimeIndex,
                       spec: FuturesSpreadSpec = SPEC) -> list[dict[str, Any]]:
    """Lag-1…5 autocorrelation of the day-to-day changes per leg and per spread unit over the trading window."""
    rows: list[dict[str, Any]] = []
    sel = frame.index.isin(days)
    for leg, inst in INSTRUMENTS.items():
        rows.append({"series": leg, "kind": "leg", "tradeable": inst.tradeable,
                     **autocorrelations(frame.loc[sel, f"{leg}_chg"], spec.acf_lags)})
    for family, model in models.items():
        rows.append({"series": f"spread:{family}", "kind": "spread",
                     "tradeable": all(INSTRUMENTS[leg].tradeable for leg in model.legs),
                     **autocorrelations(model.unit_change.loc[sel], spec.acf_lags)})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class StudyWindows:
    """Grid-day windows of the protocol."""

    trade_days: pd.DatetimeIndex
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    end: pd.Timestamp
    embargo_days: int


def study_windows(frame: pd.DataFrame, embargo_days: int, spec: FuturesSpreadSpec = SPEC) -> StudyWindows:
    """60/40 split of the grid days in [trade_start, trade_end], TEST after an embargo of ``embargo_days`` grid days."""
    lo, hi = pd.Timestamp(spec.trade_start), pd.Timestamp(spec.trade_end)
    days = pd.DatetimeIndex(frame.index[(frame.index >= lo) & (frame.index <= hi)])
    split = int(math.floor(spec.train_fraction * len(days)))
    if split < 50 or split + embargo_days >= len(days) - 50:
        raise FuturesStudyError("Zu wenige Handelstage für Split + Embargo.")
    return StudyWindows(trade_days=days, train_start=pd.Timestamp(days[0]), train_end=pd.Timestamp(days[split - 1]),
                        test_start=pd.Timestamp(days[split + embargo_days]), end=pd.Timestamp(days[-1]),
                        embargo_days=embargo_days)


@dataclass
class StudyInputs:
    """Futures frame + provenance."""

    frame: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)


def load_inputs(directory: Path = FUTURES_DIR, spec: FuturesSpreadSpec = SPEC) -> StudyInputs:
    """Verified futures frame of ``futures_fetcher`` and its manifest (checksums).

    Raises:
        FuturesStudyError: manifest zone differs from the specification.
    """
    frame = load_futures_series(directory)
    manifest = read_manifest(directory)
    if manifest.get("power_zone") != spec.power_zone:
        raise FuturesStudyError(f"Power-Zone {manifest.get('power_zone')} ≠ SPEC {spec.power_zone}.")
    meta = {"futures_file": manifest.get("file"), "futures_sha256": manifest.get("sha256"),
            "futures_content_sha256": manifest.get("content_sha256"), "futures_generated_at": manifest.get(
                "generated_at_utc"), "upstream": manifest.get("inputs"), "roll": manifest.get("roll"),
            "coverage": manifest.get("coverage"), "eua_basis_vs_icap_pct": manifest.get("eua_basis_vs_icap_pct")}
    return StudyInputs(frame=frame, meta=meta)


def run_analysis(inputs: StudyInputs, spec: FuturesSpreadSpec = SPEC) -> dict[str, Any]:
    """Fit on TRAIN, simulate every variant on FULL / TRAIN / TEST, DSR, selection, verdicts, diagnostics."""
    frame = inputs.frame
    lo, hi = pd.Timestamp(spec.trade_start), pd.Timestamp(spec.trade_end)
    trade_days = pd.DatetimeIndex(frame.index[(frame.index >= lo) & (frame.index <= hi)])
    provisional_split = int(math.floor(spec.train_fraction * len(trade_days)))
    train_days = trade_days[:provisional_split]
    models = {family: fit_family(frame, family, train_days, spec) for family in spec.families}
    embargo = max(m.time_stop for m in models.values()) + 1
    windows = study_windows(frame, embargo, spec)
    if not windows.train_end == pd.Timestamp(train_days[-1]):
        raise FuturesStudyError("TRAIN-Ende inkonsistent.")
    metrics: dict[str, dict[str, dict[str, Any]]] = {}
    sims: dict[str, dict[str, SimResult]] = {}
    zscores: dict[str, pd.Series] = {}
    for family, model in models.items():
        end = min(windows.end, model.data_end)
        bounds = {WINDOW_FULL: (windows.train_start, end), WINDOW_TRAIN: (windows.train_start, windows.train_end),
                  WINDOW_TEST: (windows.test_start, end)}
        for w in spec.z_windows:
            key = variant_key(family, w)
            z = rolling_z(model.level, w)
            zscores[key] = z
            sims[key] = {name: simulate(frame, model, z, a, b, spec) for name, (a, b) in bounds.items()}
            metrics[key] = {name: window_metrics(sim, model.legs, spec) for name, sim in sims[key].items()}
    dsr_info = add_dsr(metrics, spec)
    selection = {family: select_window(metrics, family, spec) for family in spec.families}
    verdicts = {family: {"window": selection[family], "variant": variant_key(family, selection[family]),
                         **family_verdict(family, models[family], metrics[variant_key(family, selection[family])],
                                          spec)}
                for family in spec.families}
    params = {family: {"legs": list(m.legs), "beta": m.beta, "alpha": m.alpha, "eg_pvalue": m.eg_pvalue,
                       "halflife_bars": m.halflife_bars, "time_stop": m.time_stop, "data_end": m.data_end,
                       "tradeable": all(INSTRUMENTS[leg].tradeable for leg in m.legs)}
              for family, m in models.items()}
    return {
        "spec": spec, "meta": inputs.meta, "models": models, "params": params, "windows": windows,
        "metrics": metrics, "dsr_info": dsr_info, "selection": selection, "verdicts": verdicts,
        "tradeability": tradeability_table(frame, models, windows.trade_days, spec),
        "trades": {key: s[WINDOW_FULL].trades for key, s in sims.items()},
        "test_trades": {key: s[WINDOW_TEST].trades for key, s in sims.items()},
        "sims": sims,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Plumbing: synthetic martingale prices on the real calendar
# ---------------------------------------------------------------------------------------------------------------------
SYNTHETIC_VOL: Final[dict[str, float]] = {"ttf": 0.030, "eua": 0.020, "coal": 0.015, "power": 0.040}


def synthetic_inputs(inputs: StudyInputs, seed: int) -> StudyInputs:
    """Replace every price by a driftless geometric random walk (martingale) on the real grid and roll windows.

    No real price survives; missing-data masks (coal end) and roll flags are kept, changes are recomputed with the
    same neutralisation rule. Expected result: no edge before costs, negative after.
    """
    rng = np.random.default_rng(seed)
    frame = inputs.frame.copy()
    n = len(frame)
    for leg, vol in SYNTHETIC_VOL.items():
        start = {"ttf": 20.0, "eua": 20.0, "coal": 80.0, "power": 50.0}[leg]
        path = start * np.exp(np.cumsum(rng.normal(-0.5 * vol * vol, vol, n)))
        price = np.where(np.isfinite(frame[f"{leg}_price"].to_numpy(dtype=float)), path, np.nan)
        chg, logchg = neutralised_changes(price, frame[f"{leg}_roll"].to_numpy(dtype=bool))
        frame[f"{leg}_price"], frame[f"{leg}_chg"], frame[f"{leg}_logchg"] = price, chg, logchg
    return StudyInputs(frame=frame, meta={**inputs.meta, "synthetic_seed": seed})


def injected_inputs(inputs: StudyInputs, seed: int, halflife: float = SPEC.power_check_halflife,
                    sd: float = SPEC.power_check_sd) -> StudyInputs:
    """Synthetic *tradeable* edge on the real grid: martingale legs, TTF = EUA · exp(0.3 + OU(t½, sd)).

    Measures the power of the pre-registered verdict: how often a true, tradeable TTF↔EUA mean reversion of the given
    strength passes (never written, no real price involved).
    """
    base = synthetic_inputs(inputs, seed)
    frame = base.frame.copy()
    rng = np.random.default_rng(seed + 10_000)
    phi = 0.5 ** (1.0 / halflife)
    shocks = rng.normal(0.0, sd * math.sqrt(1.0 - phi * phi), len(frame))
    ou = np.zeros(len(frame))
    for i in range(1, len(frame)):
        ou[i] = phi * ou[i - 1] + shocks[i]
    ttf = frame["eua_price"].to_numpy(dtype=float) * np.exp(0.3 + ou)
    chg, logchg = neutralised_changes(ttf, frame["ttf_roll"].to_numpy(dtype=bool))
    frame["ttf_price"], frame["ttf_chg"], frame["ttf_logchg"] = ttf, chg, logchg
    return StudyInputs(frame=frame, meta={**base.meta, "injected_ou": {"halflife": halflife, "sd": sd}})


def power_check(inputs: StudyInputs, seeds: Sequence[int], spec: FuturesSpreadSpec = SPEC) -> pd.DataFrame:
    """Verdicts of the frozen rule on martingale prices (false positives) and on an injected OU edge (power)."""
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for kind in ("martingale", "injected_ou"):
            synthetic = synthetic_inputs(inputs, seed) if kind == "martingale" else \
                injected_inputs(inputs, seed, spec.power_check_halflife, spec.power_check_sd)
            result = run_analysis(synthetic, spec)
            for family, verdict in result["verdicts"].items():
                test = result["metrics"][verdict["variant"]][WINDOW_TEST]
                rows.append({"kind": kind, "seed": seed, "family": family, "passed": verdict["passed"],
                             "passed_ignoring_tradeability": all(ok for name, ok in verdict["checks"].items()
                                                                 if name != "tradeable"),
                             "test_sharpe": test["sharpe_net"], "test_dsr": test["dsr"]})
    return pd.DataFrame(rows)


def power_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Pass rates and median TEST Sharpe / DSR per kind × family."""
    return table.groupby(["kind", "family"]).agg(
        runs=("seed", "size"), pass_rate=("passed", "mean"),
        pass_rate_ignoring_tradeability=("passed_ignoring_tradeability", "mean"),
        median_test_sharpe=("test_sharpe", "median"), median_test_dsr=("test_dsr", "median")).reset_index()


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


def summary_to_json(result: Mapping[str, Any], *, generated_at: datetime | None = None,
                    commit: str | None = None) -> dict[str, Any]:
    """JSON summary: spec + hash, inputs, TRAIN parameters, all metrics, verdicts, diagnostics, trade lists."""
    spec: FuturesSpreadSpec = result["spec"]
    windows: StudyWindows = result["windows"]
    return _jsonable({
        "title": "Frontier 2 - commodity futures spread engine (CSS / CDS / TTF-EUA, mean reversion)",
        "status": ("exploratory dev backtest - no DSR trial registered; data/dsr_trial_log.json untouched; "
                   f"DSR at N = {spec.dsr_trials} ({spec.dsr_prior_trials} prior + {spec.n_variants} variants)"),
        "generated_at_utc": (generated_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "code_commit": commit,
        "spec": asdict(spec), "spec_sha256": spec.sha256(),
        "inputs": result["meta"],
        "instruments": {k: asdict(v) for k, v in INSTRUMENTS.items()},
        "windows": {"train_start": windows.train_start, "train_end": windows.train_end,
                    "test_start": windows.test_start, "end": windows.end, "embargo_days": windows.embargo_days,
                    "n_trade_days": len(windows.trade_days)},
        "params": result["params"],
        "selection": result["selection"],
        "verdicts": result["verdicts"],
        "dsr": result["dsr_info"],
        "metrics": result["metrics"],
        "tradeability": result["tradeability"],
        "power_check": result.get("power_check"),
        "trades_full": {k: v for k, v in result["trades"].items()},
    })


def _num(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{value:,.{digits}f}".replace(",", " ").replace("-", "−")


def _signed(value: Any, digits: int = 0) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{value:+,.{digits}f}".replace(",", " ").replace("-", "−")


def _pct(value: Any, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{100 * value:.{digits}f} %"


def _md_table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _manual_block(existing: str | None) -> str:
    if existing and MANUAL_BEGIN in existing and MANUAL_END in existing:
        start = existing.index(MANUAL_BEGIN)
        return existing[start:existing.index(MANUAL_END) + len(MANUAL_END)]
    return (f"{MANUAL_BEGIN}\n## 0. Befund\n\n_Noch nicht kommentiert - wird nach Sichtung der Tabellen von Hand "
            f"ergänzt; dieser Block bleibt bei jeder Neuerzeugung erhalten._\n{MANUAL_END}")


def _date(value: Any) -> str:
    return str(pd.Timestamp(value).date()) if value is not None and not pd.isna(value) else "–"


def render_markdown(result: Mapping[str, Any], summary: Mapping[str, Any], existing: str | None = None) -> str:
    """Generated report; only the MANUAL block survives regeneration."""
    spec: FuturesSpreadSpec = result["spec"]
    windows: StudyWindows = result["windows"]
    metrics = result["metrics"]
    params = result["params"]
    commit = summary.get("code_commit") or "unbekannt"
    parts: list[str] = []
    parts.append("# Frontier 2: Commodity Futures Spread Engine (TTF / EUA / Kohle / Power-Proxy)")
    parts.append(
        f"Erzeugt {summary['generated_at_utc']} von `src/analysis/commodity_futures_engine.py` · Code-Commit "
        f"`{str(commit)[:10]}` · Spezifikation `{spec.version}` (SHA-256 `{spec.sha256()[:16]}`) · Futures-Datei "
        f"SHA-256 `{str(result['meta'].get('futures_sha256'))[:16]}` · Tabellen generiert "
        f"(`data/fundamental/futures_summary.json`); nur Abschnitt 0 ist von Hand geschrieben.")
    parts.append(
        f"**Explorativer Dev-Backtest, kein registrierter DSR-Trial:** `data/dsr_trial_log.json` unverändert; DSR bei "
        f"N = {spec.dsr_trials} ({spec.dsr_prior_trials} registrierte Trials des Server-Logs + {spec.n_variants} "
        f"Varianten dieser Studie), V[SR] = max(Streuung über die Varianten, 1/(T−1)). Spezifikation vor dem ersten Lauf "
        f"auf echten Kursen committet (blind).")
    parts.append(_manual_block(existing))

    parts.append("## 1. Design (vorab eingefroren)")
    parts.append(_md_table(["Baustein", "Festlegung"], [
        ("Spreads", "CSS = Power − TTF/0.50 − 0.375·EUA · CDS = Power − (API2/6.978)/0.38 − 0.85·EUA (EUR/MWh_el) · "
                    "TTF↔EUA: s = ln TTF − β·ln EUA, β aus TRAIN-OLS"),
        ("Power-Leg", f"{spec.power_zone} Day-Ahead-Baseload des Liefertags t (publiziert t−1 13:00) - "
                      "**kein Future, tradeable = False**"),
        ("Signal", f"z_W = (S − MA_W)/SD_W über W ∈ {list(spec.z_windows)} Handelstage (inkl. t); Einstieg "
                   f"{spec.entry_z} ≤ |z| < {spec.stop_z}: z > 0 → Short Spread (Short Power / Long Gas+EUA), "
                   f"z < 0 → Long"),
        ("Ausstieg", f"Reversal |z| ≤ {spec.exit_z} (richtungsabhängig), Hard Stop |z| ≥ {spec.stop_z}, Time Stop "
                     f"clip(⌈{spec.halflife_multiple}·t½⌉, {spec.time_stop_bounds[0]}, {spec.time_stop_bounds[1]}) "
                     "Handelstage (t½ = OU-Halbwertszeit auf TRAIN)"),
        ("Ausführung", "Signal am Settlement t → Fill am Settlement des nächsten Handelstags; Roll-Fenster-Änderungen "
                       "(TTF, Kohle) neutralisiert"),
        ("Größe", f"Brutto-Nominal {spec.gross_notional_eur:,.0f} EUR je Trade bei Einstieg (css/cds physikalisch, "
                  f"ttf_eua β-neutral); Kapital {spec.capital_eur:,.0f} EUR".replace(",", " ")),
        ("Kosten", f"Spread {spec.spread_bps_round_trip} bps Round Trip je Leg (½ je Fill), {spec.commission_per_lot_eur}"
                   f" EUR je Lot/Leg/Fill (TTF/Power 730 MWh, EUA/Kohle 1 000 t), FTT {spec.ftt_bps} · Sensitivität "
                   f"{list(spec.cost_sensitivity_bps)} bps"),
        ("Protokoll", f"Handelstage {spec.trade_start} → {spec.trade_end}; 60/40 chronologisch; Embargo = längste "
                      f"mögliche Haltedauer; W* = bestes TRAIN-Netto-Sharpe (Gleichstand → größeres W)"),
        ("Lesart", "FAIL mit TEST-Sharpe ≤ 0 = falsifiziert; FAIL allein am DSR (alles andere erfüllt) = nicht belegt "
                   "(Teststärke Abschnitt 10); PASS qualifiziert höchstens einen Forward-Paper-Trial"),
        ("Urteil", f"PASS ⇔ alle Legs handelbar · Prämisse (ttf_eua: EG-p ≤ {spec.eg_pvalue_max}, β ≥ {spec.beta_min}) "
                   f"· TEST Sharpe > 0 · TEST DSR ≥ {spec.dsr_threshold:.0%} (N = {spec.dsr_trials}) · TEST netto > 0 "
                   f"bei {spec.stress_cost_bps:g} bps · FULL netto ohne {spec.crisis_year} > 0"),
    ]))

    parts.append("## 2. Instrumente und Handelbarkeit")
    parts.append(_md_table(["Leg", "Reihe", "steht für", "Lot", "handelbar", "Roll-Fenster", "Einschränkung"], [
        (k, v.source, v.contract, f"{v.lot_size:g} {v.lot_unit}", "✅" if v.tradeable else "❌ **nein**",
         (", ".join(f"f{o:+d}" for o in v.roll_offsets) if v.roll_offsets else "–"), v.caveat)
        for k, v in INSTRUMENTS.items()]))
    roll = result["meta"].get("roll") or {}
    if roll:
        parts.append(_md_table(["Leg", "Roll-Änderungen", "Ø |Δln| Roll", "Ø |Δln| sonst", "Σ neutralisiert"], [
            (k, v["n_roll_changes"], f"{v['mean_abs_logchg_roll_pct']:.2f} %", f"{v['mean_abs_logchg_other_pct']:.2f} %",
             f"{v['sum_neutralised_logchg_pct']:+.1f} %") for k, v in roll.items()]))
    parts.append("Autokorrelation der Tagesänderungen im Handelsfenster (roll-neutralisiert; Spread = Änderung einer "
                 "Long-Einheit). Ein handelbarer Future ist nahe einem Martingal (ACF ≈ 0); stark negative ACF "
                 "bedeutet mechanische Mean-Reversion eines nicht haltbaren Spotpreises.")
    parts.append(_md_table(["Reihe", "handelbar", "n", *[f"ACF{k}" for k in spec.acf_lags], "±95 %"], [
        (r["series"], "✅" if r["tradeable"] else "❌", int(r["n"]), *[_num(r.get(f"acf{k}"), 3) for k in spec.acf_lags],
         _num(r.get("band95"), 3)) for r in result["tradeability"]]))

    parts.append("## 3. TRAIN-Parameter und Fenster")
    parts.append(f"TRAIN {_date(windows.train_start)} → {_date(windows.train_end)} · Embargo {windows.embargo_days} "
                 f"Handelstage · TEST {_date(windows.test_start)} → {_date(windows.end)} (CDS bis zum letzten "
                 f"Kohlekurs) · {len(windows.trade_days)} Handelstage im Fenster.")
    parts.append(_md_table(["Familie", "Legs", "β", "EG-p (TRAIN)", "t½ (Tage)", "Time Stop", "Datenende", "W*"], [
        (f, " / ".join(p["legs"]), _num(p["beta"], 3), _num(p["eg_pvalue"], 3), _num(p["halflife_bars"], 1),
         p["time_stop"], _date(p["data_end"]), result["selection"][f]) for f, p in params.items()]))

    parts.append("## 4. Urteil je Familie (vorab registriert)")
    rows: list[tuple[Any, ...]] = []
    for family, v in result["verdicts"].items():
        m = metrics[v["variant"]]
        checks = v["checks"]
        rows.append((family, f"W{v['window']}", "✅" if checks["tradeable"] else "❌",
                     "✅" if checks["premise"] else "❌",
                     f"{_num(m[WINDOW_TEST]['sharpe_net'])} {'✅' if checks['oos_sharpe_positive'] else '❌'}",
                     f"{_pct(m[WINDOW_TEST]['dsr'])} {'✅' if checks['oos_dsr'] else '❌'}",
                     f"{_signed(v['test_net_pnl_stress'])} {'✅' if checks['oos_stress_positive'] else '❌'}",
                     f"{_signed(m[WINDOW_FULL]['net_pnl_ex_crisis'])} {'✅' if checks['ex_crisis_positive'] else '❌'}",
                     "✅ PASS" if v["passed"] else "❌ FAIL", ", ".join(v["failed"]) or "–"))
    parts.append(_md_table(["Familie", "W*", "handelbar", "Prämisse", "TEST Sharpe", "TEST DSR",
                            f"TEST netto @ {spec.stress_cost_bps:g} bps (EUR)", f"FULL netto ohne {spec.crisis_year}",
                            "Urteil", "verfehlt"], rows))

    parts.append("## 5. Alle Varianten × Fenster (Primärkosten)")
    rows = []
    for key, per_window in metrics.items():
        for window in WINDOWS:
            m = per_window[window]
            rows.append((key, window, f"{_date(m['start'])} → {_date(m['end'])}", m["n_trades"], _pct(m["win_rate"], 0),
                         _signed(m["gross_pnl"]), _signed(m["net_pnl"]), _num(m["sharpe_gross"]), _num(m["sharpe_net"]),
                         _pct(m["psr"]), _pct(m["dsr"]), _signed(m["max_drawdown_eur"]),
                         _num(m["breakeven_bps_round_trip"], 1), _num(m["avg_holding_days"], 1)))
    parts.append(_md_table(["Variante", "Fenster", "Zeitraum", "Trades", "Win", "Brutto EUR", "Netto EUR",
                            "Sharpe brutto", "Sharpe netto", "PSR", "DSR", "MaxDD EUR", "Break-even bps", "Ø Tage"],
                           rows))

    parts.append("## 6. Leg-Zerlegung des Brutto-PnL (FULL)")
    rows = []
    for key, per_window in metrics.items():
        m = per_window[WINDOW_FULL]
        legs = m["leg_gross_pnl"]
        rows.append((key, _signed(m["gross_pnl"]), *[_signed(legs.get(leg)) if leg in legs else "–"
                                                     for leg in INSTRUMENTS], _signed(m["gross_tradeable"]),
                     _signed(m["gross_non_tradeable"])))
    parts.append(_md_table(["Variante", "Brutto", *[f"{leg}" for leg in INSTRUMENTS], "handelbare Legs",
                            "nicht handelbar (Power)"], rows))

    parts.append("## 7. Kostensensitivität (Netto-PnL EUR / Sharpe)")
    rows = []
    for key, per_window in metrics.items():
        for window in (WINDOW_FULL, WINDOW_TEST):
            cs = per_window[window]["cost_sensitivity"]
            rows.append((key, window, *[f"{_signed(cs[f'{b:g}']['net_pnl'])} / {_num(cs[f'{b:g}']['sharpe_net'])}"
                                        for b in spec.cost_sensitivity_bps]))
    parts.append(_md_table(["Variante", "Fenster", *[f"{b:g} bps" for b in spec.cost_sensitivity_bps]], rows))

    parts.append("## 8. Netto-PnL je Kalenderjahr (FULL, EUR)")
    years = sorted({y for per_window in metrics.values() for y in per_window[WINDOW_FULL]["yearly_net_pnl"]})
    parts.append(_md_table(["Variante", *years], [
        (key, *[_signed(per_window[WINDOW_FULL]["yearly_net_pnl"].get(y)) for y in years])
        for key, per_window in metrics.items()]))

    parts.append("## 9. Exit-Gründe (FULL)")
    parts.append(_md_table(["Variante", *EXIT_REASONS], [
        (key, *[per_window[WINDOW_FULL]["exit_reasons"][r] for r in EXIT_REASONS]) for key, per_window in metrics.items()]))

    power = result.get("power_check")
    if isinstance(power, pd.DataFrame) and not power.empty:
        parts.append("## 10. Teststärke (synthetisch, echter Kalender, eingefrorene Regel)")
        parts.append(f"Je {spec.power_check_seeds} Seeds: Martingal-Kurse (kein Edge) und ein injizierter, handelbarer "
                     f"TTF↔EUA-Edge (TTF = EUA · exp(0.3 + OU), t½ = {spec.power_check_halflife:g} Tage, sd = "
                     f"{spec.power_check_sd:.0%}). Kein echter Kurs beteiligt.")
        parts.append(_md_table(["Art", "Familie", "Läufe", "PASS-Quote", "PASS ohne Handelbarkeit", "Median TEST-Sharpe",
                                "Median TEST-DSR"], [
            (r["kind"], r["family"], int(r["runs"]), _pct(r["pass_rate"], 0),
             _pct(r["pass_rate_ignoring_tradeability"], 0), _num(r["median_test_sharpe"]), _pct(r["median_test_dsr"]))
            for r in power.to_dict(orient="records")]))

    parts.append("## 11. Reproduktion")
    parts.append("```bash\n"
                 "docker compose --profile research run --rm bot-research python3 -m src.data.futures_fetcher --verify\n"
                 "docker compose --profile research run --rm bot-research python3 -m src.analysis.commodity_futures_engine\n"
                 "docker compose --profile research run --rm bot-research python3 -m pytest -q "
                 "tests/test_futures_fetcher.py tests/test_commodity_futures_engine.py\n```")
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
    """One row per variant × window: trades, win rate, net PnL, Sharpe, DSR, MaxDD."""
    rows = []
    for key, per_window in result["metrics"].items():
        for window in WINDOWS:
            m = per_window[window]
            rows.append({"variant": key, "window": window, "trades": m["n_trades"], "win": m["win_rate"],
                         "gross": m["gross_pnl"], "net": m["net_pnl"], "sharpe": m["sharpe_net"], "dsr": m["dsr"],
                         "maxdd": m["max_drawdown_eur"], "power_leg": m["leg_gross_pnl"].get("power", 0.0)})
    return pd.DataFrame(rows)


def _print_headline(result: Mapping[str, Any]) -> None:
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(headline(result).round(3).to_string(index=False))
    for family, v in result["verdicts"].items():
        print(f"{family}: W{v['window']} → {'PASS' if v['passed'] else 'FAIL'} (verfehlt: {', '.join(v['failed']) or '–'})")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (0 = ok, 3 = data error)."""
    parser = argparse.ArgumentParser(description="Frontier 2: Commodity-Futures-Spread-Engine (explorativ, kein Trial).")
    parser.add_argument("--futures-dir", type=Path, default=FUTURES_DIR)
    parser.add_argument("--json", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--md", type=Path, default=REPORT_PATH)
    parser.add_argument("--no-write", action="store_true", help="nur ausgeben, nichts schreiben")
    parser.add_argument("--plumbing", type=int, default=None, metavar="SEED",
                        help="synthetische Martingal-Kurse auf dem echten Kalender (nie geschrieben)")
    parser.add_argument("--power-check", type=int, default=None, metavar="N",
                        help="Teststärke: N Seeds Martingal vs. injizierter OU-Edge (synthetisch, nie geschrieben)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        inputs = load_inputs(args.futures_dir)
        if args.power_check is not None:
            logging.getLogger().setLevel(logging.ERROR)
            summary = power_summary(power_check(inputs, range(1, args.power_check + 1)))
            with pd.option_context("display.width", 200):
                print(f"Teststärke (OU t½ = {SPEC.power_check_halflife:g} Tage, sd = {SPEC.power_check_sd:.0%}; "
                      "synthetisch):")
                print(summary.round(3).to_string(index=False))
            return 0
        if args.plumbing is not None:
            inputs = synthetic_inputs(inputs, args.plumbing)
        result = run_analysis(inputs)
    except (FuturesStudyError, FuturesDataError, FileNotFoundError, OSError, ValueError) as exc:
        logger.error("❌ %s", exc)
        return 3
    _print_headline(result)
    if args.plumbing is not None:
        logger.info("🔧 Plumbing-Lauf (Seed %d): synthetische Kurse - nichts geschrieben.", args.plumbing)
        return 0
    if not args.no_write:
        level = logging.getLogger().level
        logging.getLogger().setLevel(logging.ERROR)
        result["power_check"] = power_summary(power_check(inputs, range(1, SPEC.power_check_seeds + 1)))
        logging.getLogger().setLevel(level)
        write_outputs(result, args.json, args.md, commit=read_git_commit())
        logger.info("✅ %s + %s geschrieben.", args.json, args.md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
