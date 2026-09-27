"""Seven-stage daily pair scanner on log prices (Phase D2, dev window only).

FROZEN MAIN SPECIFICATION v3.1 (``SCANNER_SPEC_VERSION``, 2026-09-27, rule
change #9, for inner walk-forward run 5): within-group test space, Engle-Granger
``min_bonferroni``, median traded value ≥ 2 m EUR, Benjamini-Hochberg q = 0.25,
β ∈ (0.4, 2.2), β stability ±45 %. These are the defaults of
:class:`SelectionRules`; CLI flags remain for documented dev diagnostics only and
every report states the rules it used. v3.1 = v3 with q back at 0.25, i.e. v2
with β stability ±45 %. v3 and v3.1 were chosen after looking at dev results
(near-miss diagnostics #7, inner WF run 4; DOCUMENTATION.md §4d). Earlier specs
are kept to reproduce their runs: v3 (#8; run 4) = q 0.35, ±45 %
(``SCANNER_SPEC_V3_RULES``); v2 (#6; run 3 and diagnostics #7) = q 0.25, ±30 %
(``SCANNER_SPEC_V2_RULES``); v1 (#3; runs 1 and 2) = q 0.25, β ∈ (0.5, 2.0),
±20 % (``SCANNER_SPEC_V1_RULES``).

Stage 0 (data eligibility, per ticker, inside the window only)
    history from the window start, coverage ≥ 95 % of the calendar of the
    ticker's currency sleeve (#12, ``calendar_family="currency"``: days on which
    ≥ 50 % of the sleeve's tickers printed - the definition of ``INCLUSION_RULE``;
    until #11 the universe calendar over all tickers, ``"global"``; identical for a
    single-currency universe), median traded value ≥ 2 m EUR (non-EUR names
    converted with the quote unit, e.g. GBp → GBP, and the conservative
    ``STAGE0_FX_TO_EUR`` rate, #11),
    strictly positive prices; pairs need ≥ 500 synchronous observations.
    Candidate pairs are formed within the economic groups of the universe
    (default) or across groups (``--allow-cross-group``), but never across
    currencies (#11); the pair id keeps the universe order A/B.
Stage 1  Engle-Granger cointegration on log prices in both directions.
         Frozen spec: ``min_bonferroni`` - p = min(1, 2·min(p_A|B, p_B|A)),
         a valid level-α test over both directions; the regression direction
         with the smaller p defines the hedge (dependent ~ hedge leg).
         Diagnostics: ``min`` (anti-conservative best of two tests) and
         ``max`` (both directions must reject, fixed order A|B).
         Pass if p ≤ q (unadjusted, same level as stage 2). Implied by
         stage 2, because the BH-adjusted p is never below the raw p; stage 1
         only labels the pairs that fail before any correction.
Stage 2  Benjamini-Hochberg FDR control over the tested pairs of each currency
         sleeve (``fdr_family="currency"``, #11; identical to one family over all
         pairs as long as the universe is EUR-only, i.e. for runs 1-5b; frozen
         q = 0.25, i.e. in expectation up to a quarter of the stage-2
         survivors may be false discoveries; v3: 0.35, v1/v2: 0.25; stages 3-6
         and the holdout DSR test are the further filters): rejects pairs that
         are only significant before the correction.
Stage 3  OLS hedge ratio (dependent on hedge leg, log prices) inside
         (0.4, 2.2) - rejects the "long/long" pseudo-cointegration of
         opposing trends (β < 0). v1: (0.5, 2.0).
Stage 4  β stability: OLS β on 3 equal sub-windows, max |β_k/β - 1| ≤ 45 %
         (v2: 30 %, v1: 20 %; OLS β is attenuated in quiet sub-windows, so the
         tighter rules also rejected truly cointegrated pairs). The bound is
         relative to the full-window β: ±45 % admits sub-window betas up to a
         factor 1.45/0.55 ≈ 2.6 apart - a deliberate allowance for regime drift
         (regulatory phases 2014-2018, diagnostics #7), not evidence of a
         constant hedge ratio.
Stage 5  OU/AR(1) half-life of the residual s_t = ln A - β ln B - α between
         3 and 40 trading days.
Stage 6  Economic viability: target profit per trade
         1e4·σ_eq·(Z_entry - Z_exit)/(1 + β) [bps of gross exposure] must be
         ≥ 3 × cost basis, where the cost basis is max(8 bps hurdle, estimated
         round-trip cost = Corwin-Schultz pair spread + commission + borrow fee
         + purchase taxes). Taxes (#11, :mod:`src.analysis.cost_model`):
         1e4·(r_dep + β·r_hedge)/(1 + β) with the highest rate of each leg over
         the trading horizon (window end, window end + 366 days], counting only
         taxes enacted by the window end - ES FTT 0.2 % (from 2021-01-14 trade
         date, i.e. 0 for every dev-window scan), UK SDRT 0.5 % (always) and
         since #14 IT FTT on ``.MI`` (0.1 %; 0.2 % for trades from 2025-12-30,
         priced by refits from 2025-12-31 on) and FR FTT on ``.PA`` (0.3 % over
         2017-2025, 0.4 % for trades from 2025-03-28, priced by refits from
         2025-12-31 on). A dev-window scan prices IT/FR pairs at 0.1 % / 0.3 %
         per purchase leg; pairs without a ``.MI``/``.PA`` leg are unchanged.
         Z_entry is the live ``src.config.Z_ENTRY`` (2.4); the daily
         ``DAILY_Z_ENTRY`` equals it again since #10 (run 5 entered at 2.1,
         i.e. at (2.1 - 0.5)/(2.4 - 0.5) ≈ 84 % of the stage-6 figure).
Stage 7  Concentration: at most 2 selected pairs per ticker (greedy by p).

Nothing here reads data after ``DEV_END``: the window is validated and the
matrices are sliced before any statistic is computed. The only exception is an
explicit ``HoldoutUnlock`` (#13), created solely by the registered holdout trial
(``src.backtest.holdout_trial --confirm-trial``) for its annual refits; the CLI
below never unlocks.

Usage (research container)::

    python3 -m src.analysis.daily_scanner                         # frozen spec, latest snapshot, 2014-2019
    python3 -m src.analysis.daily_scanner --inner-folds           # 2014-2016/17/18 and full dev
    python3 -m src.analysis.daily_scanner --inner-folds --allow-cross-group --eg-pvalue min --fdr-q 0.05  # diagnostics
    python3 -m src.analysis.daily_scanner --snapshot data/daily/2026-09-26 --save
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import sys
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from src.analysis.cost_model import DEFAULT_TAX_MODEL, TransactionTaxModel, round_trip_tax_bps
from src.config import CAPITAL_PER_LEG, COMMISSION_PER_TRADE, HARD_STOP_LOSS_Z, Z_ENTRY, Z_EXIT
from src.data.daily_fetcher import (
    DailySnapshot, SnapshotIntegrityError, latest_snapshot_dir, load_snapshot, sleeve_calendars,
)
from src.data.daily_universe import (
    DAILY_RESEARCH_UNIVERSE, DEV_END, DEV_START, INNER_VALIDATION_YEARS, UniverseMember,
)
from src.features.microstructure import corwin_schultz_spread_series
from src.features.ou_spread import OUParams, count_round_trips, fit_ou_ar1, ou_zscore

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR: Final[float] = 252.0
CALENDAR_QUORUM: Final[float] = 0.5
LINE: Final[str] = "=" * 118

STAGE_DATA: Final[str] = "0_daten"
STAGE_EG: Final[str] = "1_engle_granger"
STAGE_FDR: Final[str] = "2_fdr"
STAGE_BETA: Final[str] = "3_beta_band"
STAGE_STABILITY: Final[str] = "4_beta_stabilitaet"
STAGE_HALF_LIFE: Final[str] = "5_halbwertszeit"
STAGE_COST: Final[str] = "6_kosten"
STAGE_CONCENTRATION: Final[str] = "7_konzentration"
SELECTED: Final[str] = "ausgewählt"
STAGE_ORDER: Final[tuple[str, ...]] = (
    STAGE_DATA, STAGE_EG, STAGE_FDR, STAGE_BETA, STAGE_STABILITY, STAGE_HALF_LIFE, STAGE_COST, STAGE_CONCENTRATION,
)


EgMode = Literal["min", "min_bonferroni", "max"]
FdrFamily = Literal["currency", "global"]
CalendarFamily = Literal["currency", "global"]
EG_MODE_LABELS: Final[dict[str, str]] = {
    "min": "min(p_A|B, p_B|A), Richtung mit kleinerem p",
    "min_bonferroni": "min(1, 2·min(p_A|B, p_B|A)), Richtung mit kleinerem p",
    "max": "max(p_A|B, p_B|A), feste Richtung A|B",
}


SCANNER_SPEC_VERSION: Final[str] = ("daily-scanner-v3.1 (frozen 2026-09-27 for inner WF run 5: within-group, "
                                     "min_bonferroni, 2 m EUR, q=0.25, beta (0.4, 2.2), beta stability 45 %; "
                                     "#11: BH per currency sleeve, no cross-currency pairs, purchase taxes "
                                     "in stage 6; #12: stage-0 calendar per currency sleeve; #14: IT/FR FTT "
                                     "in stage 6)")
SCANNER_SPEC_V3_VERSION: Final[str] = ("daily-scanner-v3 (frozen 2026-09-27 for inner WF run 4: within-group, "
                                        "min_bonferroni, 2 m EUR, q=0.35, beta (0.4, 2.2), beta stability 45 %)")
SCANNER_SPEC_V2_VERSION: Final[str] = ("daily-scanner-v2 (frozen 2026-09-26 for inner WF run 3: within-group, "
                                        "min_bonferroni, 2 m EUR, q=0.25, beta (0.4, 2.2), beta stability 30 %)")


class HoldoutAccessError(RuntimeError):
    """Raised when a scan window reaches into the holdout period."""


@dataclass(frozen=True, slots=True)
class HoldoutUnlock:
    """Explicit, single-purpose permission to scan windows ending after ``DEV_END`` (rule change #13).

    Only the registered holdout trial (``src.backtest.holdout_trial``) creates one, after ``--confirm-trial`` and
    its pre-flight checks. Without it every scan stays locked to the dev window. ``until`` is the last date a window
    may reach (the snapshot's holdout end); ``trial`` names the trial for the log.
    """

    until: pd.Timestamp
    trial: str


@dataclass(frozen=True, slots=True)
class SelectionRules:
    """Pre-registered selection thresholds (serialised into every report)."""

    max_start_lag_days: int = 10
    min_coverage: float = 0.95
    min_median_traded_value_eur: float = 2e6
    min_pair_observations: int = 500
    eg_pvalue_mode: EgMode = "min_bonferroni"
    fdr_q: float = 0.25
    beta_min: float = 0.4
    beta_max: float = 2.2
    stability_subwindows: int = 3
    max_beta_rel_dev: float = 0.45
    half_life_min_days: float = 3.0
    half_life_max_days: float = 40.0
    z_entry: float = Z_ENTRY
    z_exit: float = Z_EXIT
    z_stop: float = HARD_STOP_LOSS_Z
    cost_hurdle_bps: float = 8.0
    profit_multiple: float = 3.0
    cost_basis: Literal["max", "hurdle"] = "max"
    borrow_fee_bps_pa: float = 50.0
    commission_per_ticket_eur: float = COMMISSION_PER_TRADE
    gross_exposure_eur: float = 4.0 * CAPITAL_PER_LEG   # simulator β-mode convention: N_A + N_B
    max_pairs_per_ticker: int = 2
    within_group_only: bool = True
    fdr_family: FdrFamily = "currency"     # BH family per currency sleeve (#11); "global" = one family
    tax_horizon_days: int = 366             # stage-6 tax horizon after the window end (#11)
    calendar_family: CalendarFamily = "currency"   # stage-0 coverage calendar per currency sleeve (#12);
    #                                                "global" = universe calendar of runs 1-6


# Earlier specs, kept to reproduce their runs (every field not listed equals the v3.1 default).
# v3 (frozen 2026-09-27, #8): inner WF run 4 - differs from v3.1 only in q.
SCANNER_SPEC_V3_RULES: Final[SelectionRules] = SelectionRules(fdr_q=0.35)
# v2 (frozen 2026-09-26, #6): inner WF run 3 (there with within_group_only=False) and near-miss diagnostics #7.
SCANNER_SPEC_V2_RULES: Final[SelectionRules] = SelectionRules(fdr_q=0.25, max_beta_rel_dev=0.30)
# v1 (frozen 2026-09-26 after G1-G3, #3): inner WF runs 1 (within-group) and 2 (cross-group).
SCANNER_SPEC_V1_RULES: Final[SelectionRules] = SelectionRules(fdr_q=0.25, beta_min=0.5, beta_max=2.0,
                                                              max_beta_rel_dev=0.20)


@dataclass(slots=True)
class ScanReport:
    """Result of one scan window."""

    window: tuple[pd.Timestamp, pd.Timestamp]
    snapshot_id: str
    fingerprint: str
    rules: SelectionRules
    universe: pd.DataFrame
    pairs: pd.DataFrame
    funnel: pd.DataFrame
    selected: list[str] = field(default_factory=list)
    tax_rules: list[str] = field(default_factory=list)

    def to_json_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation (NaN → null)."""
        def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
            return json.loads(frame.to_json(orient="records", date_format="iso"))
        return {
            "window": [str(self.window[0].date()), str(self.window[1].date())],
            "snapshot_id": self.snapshot_id, "fingerprint": self.fingerprint, "rules": asdict(self.rules),
            "tax_rules": self.tax_rules,
            "spec_version": SCANNER_SPEC_VERSION, "frozen_spec": self.rules == SelectionRules(),
            "selected": self.selected, "funnel": records(self.funnel),
            "universe": records(self.universe), "pairs": records(self.pairs),
        }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def benjamini_hochberg(p_values: Sequence[float], q: float) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg step-up procedure.

    NaN p-values are not counted as tests (never rejected, adjusted = NaN).

    Returns:
        ``(reject mask, BH-adjusted p-values)`` aligned with the input.
    """
    p = np.asarray(p_values, dtype=float)
    reject = np.zeros(len(p), dtype=bool)
    adjusted = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    m = len(valid)
    if m == 0:
        return reject, adjusted
    order = valid[np.argsort(p[valid], kind="mergesort")]
    ranked = p[order]
    ranks = np.arange(1, m + 1)
    adjusted[order] = np.minimum(np.minimum.accumulate((ranked * m / ranks)[::-1])[::-1], 1.0)
    below = np.flatnonzero(ranked <= ranks / m * q)
    if len(below):
        reject[order[: below[-1] + 1]] = True
    return reject, adjusted


def engle_granger_pvalue(y: np.ndarray, x: np.ndarray) -> float:
    """Engle-Granger p-value of y on x (statsmodels ``coint``, constant, AIC lags); NaN on failure."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # CollinearityWarning / FutureWarning from statsmodels
            return float(coint(y, x)[1])
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("Engle-Granger fehlgeschlagen: %s", exc)
        return float("nan")


def aggregate_eg_pvalues(p_ab: float, p_ba: float, mode: EgMode) -> tuple[float, str]:
    """Combine both Engle-Granger directions into one p-value and a hedge orientation.

    Returns:
        ``(p, orientation)`` with orientation ``"A|B"`` (ln A regressed on ln B) or ``"B|A"``.
        NaN if either direction could not be computed.

    Raises:
        ValueError: for an unknown mode.
    """
    if mode not in EG_MODE_LABELS:
        raise ValueError(f"Unbekannter EG-Modus: {mode!r}")
    if not (math.isfinite(p_ab) and math.isfinite(p_ba)):
        return float("nan"), "A|B"
    if mode == "max":
        return max(p_ab, p_ba), "A|B"
    orientation = "A|B" if p_ab <= p_ba else "B|A"
    p_min = min(p_ab, p_ba)
    return (min(1.0, 2.0 * p_min) if mode == "min_bonferroni" else p_min), orientation


def ols_hedge(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """OLS ``y = α + β·x``; returns ``(β, α)``."""
    design = np.column_stack([np.ones_like(x), x])
    (alpha, beta), *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(beta), float(alpha)


def subwindow_betas(y: np.ndarray, x: np.ndarray, n_windows: int) -> list[float]:
    """OLS β on ``n_windows`` equal consecutive chunks."""
    return [ols_hedge(y[idx], x[idx])[0] for idx in np.array_split(np.arange(len(y)), n_windows)]


# ---------------------------------------------------------------------------
# Stage 0: data eligibility
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class WindowData:
    """Matrices of one scan window (already sliced, nothing after the window end)."""

    close: pd.DataFrame        # adjusted close
    high: pd.DataFrame
    low: pd.DataFrame
    live: pd.DataFrame
    traded_value: pd.DataFrame
    calendar: pd.DatetimeIndex
    first_live: pd.Series      # first live date up to the window end


def validate_window(start: pd.Timestamp, end: pd.Timestamp, unlock: HoldoutUnlock | None = None) -> None:
    """Reject windows that are empty or reach into the holdout.

    Raises:
        HoldoutAccessError: if ``end`` > DEV_END (without ``unlock``) or ``end`` > ``unlock.until``.
        ValueError: if ``start`` >= ``end``.
    """
    if unlock is None and end > DEV_END:
        raise HoldoutAccessError(f"Fensterende {end.date()} liegt nach DEV_END {DEV_END.date()} (Holdout gesperrt).")
    if unlock is not None and end > pd.Timestamp(unlock.until):
        raise HoldoutAccessError(f"Fensterende {end.date()} liegt nach dem freigegebenen Holdout-Ende "
                                 f"{pd.Timestamp(unlock.until).date()} ({unlock.trial}).")
    if start >= end:
        raise ValueError(f"Leeres Fenster {start.date()} → {end.date()}.")


def window_data(snapshot: DailySnapshot, tickers: Sequence[str], start: pd.Timestamp, end: pd.Timestamp,
                unlock: HoldoutUnlock | None = None) -> WindowData:
    """Slice the snapshot to [start, end] for the given tickers (holdout never enters without ``unlock``)."""
    validate_window(start, end, unlock)
    present = [t for t in tickers if t in snapshot.tickers]
    live_all = snapshot.live().reindex(columns=present).fillna(False).astype(bool)
    live_until_end = live_all.loc[live_all.index <= end]
    first_live = live_until_end.apply(lambda col: col.index[col.to_numpy()][0] if col.any() else pd.NaT)

    def cut(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.reindex(columns=present)
        return frame.loc[(frame.index >= start) & (frame.index <= end)]

    live = cut(live_all).astype(bool)
    calendar = live.index[live.mean(axis=1) >= CALENDAR_QUORUM] if not live.empty else pd.DatetimeIndex([])
    return WindowData(
        close=cut(snapshot.wide("close")), high=cut(snapshot.wide("high")), low=cut(snapshot.wide("low")),
        live=live, traded_value=cut(snapshot.traded_value()), calendar=calendar, first_live=first_live,
    )


def stage0_calendars(data: WindowData, universe: Sequence[UniverseMember],
                     rules: SelectionRules) -> dict[str, pd.DatetimeIndex]:
    """Coverage calendar per ticker for stage 0.

    ``calendar_family="currency"`` (#12): the calendar of the ticker's currency sleeve, i.e. the days on which
    ≥ 50 % of the sleeve's snapshot tickers printed inside the window (same definition as ``INCLUSION_RULE``).
    A sleeve's coverage therefore never depends on another sleeve's trading days - US holidays with European
    markets open (Thanksgiving, 4 July) or European holidays with the NYSE open (Easter Monday, 1 May,
    26 December) count neither for nor against the other sleeve. ``"global"``: the universe calendar over all
    tickers (runs 1-6; identical for a single-currency universe).

    Raises:
        ValueError: for an unknown ``rules.calendar_family``.
    """
    if rules.calendar_family == "global":
        return {member.ticker: data.calendar for member in universe}
    if rules.calendar_family != "currency":
        raise ValueError(f"Unbekannte Kalender-Familie: {rules.calendar_family!r}")
    present = [m for m in universe if m.ticker in data.live.columns]
    calendars = sleeve_calendars({m.ticker: data.live[m.ticker] for m in present},
                                 {m.ticker: m.currency for m in present}, quorum=CALENDAR_QUORUM)
    return {m.ticker: calendars.get(m.currency, pd.DatetimeIndex([])) for m in universe}


def ticker_eligibility(data: WindowData, universe: Sequence[UniverseMember], start: pd.Timestamp,
                       rules: SelectionRules) -> pd.DataFrame:
    """Stage 0 per ticker; all statistics are computed inside the window (coverage: see :func:`stage0_calendars`)."""
    calendars = stage0_calendars(data, universe, rules)
    rows: list[dict[str, Any]] = []
    for member in universe:
        row: dict[str, Any] = {"ticker": member.ticker, "name": member.name, "group": member.group,
                               "currency": member.currency,
                               "first_live": None, "coverage_%": np.nan, "median_value_m_eur": np.nan,
                               "median_cs_bps": np.nan, "eligible": False, "reason": ""}
        if member.ticker not in data.live.columns:
            row["reason"] = "nicht im Snapshot (Download fehlgeschlagen)"
            rows.append(row)
            continue
        live = data.live[member.ticker]
        first = data.first_live.get(member.ticker, pd.NaT)
        row["first_live"] = None if pd.isna(first) else str(pd.Timestamp(first).date())
        calendar = calendars[member.ticker]
        coverage = float(live.reindex(calendar, fill_value=False).mean()) if len(calendar) else 0.0
        value = data.traded_value[member.ticker][live] * member.traded_value_to_eur   # quote units → EUR
        prices = data.close[member.ticker][live]
        spread = corwin_schultz_spread_series(data.high[member.ticker], data.low[member.ticker], live_mask=live)[live]
        row["coverage_%"] = round(100 * coverage, 2)
        row["median_value_m_eur"] = round(float(value.median()) / 1e6, 2) if not value.empty else np.nan
        row["median_cs_bps"] = round(float(spread.median()) * 1e4, 2) if not spread.empty else np.nan
        reasons: list[str] = []
        if pd.isna(first) or pd.Timestamp(first) > start + pd.Timedelta(days=rules.max_start_lag_days):
            reasons.append(f"Historie erst ab {row['first_live']}")
        if coverage < rules.min_coverage:
            reasons.append(f"Abdeckung {coverage:.1%} < {rules.min_coverage:.0%}")
        median_value = float(value.median()) if not value.empty else 0.0
        if not median_value >= rules.min_median_traded_value_eur:
            reasons.append(f"Median-Umsatz < {rules.min_median_traded_value_eur / 1e6:.1f} Mio. EUR")
        if (prices <= 0).any():
            reasons.append("Preise ≤ 0")
        row["eligible"] = not reasons
        row["reason"] = "; ".join(reasons)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stages 1-7
# ---------------------------------------------------------------------------
def candidate_pairs(eligible: Sequence[UniverseMember], within_group_only: bool) -> list[tuple[UniverseMember, UniverseMember]]:
    """Pairs in universe order (A before B); only within the same group unless cross-group is allowed.

    Pairs never cross currencies (#11): ln P_A - β·ln P_B of two currencies carries
    the exchange rate, so the signal would not be FX-free.
    """
    return [(a, b) for a, b in itertools.combinations(eligible, 2)
            if a.currency == b.currency and (not within_group_only or a.group == b.group)]


@dataclass(frozen=True, slots=True)
class TaxHorizon:
    """Stage-6 tax pricing: trade dates [start, end], taxes enacted by ``known_at`` (the window end)."""

    model: TransactionTaxModel
    start: pd.Timestamp
    end: pd.Timestamp
    known_at: pd.Timestamp

    @classmethod
    def after_window(cls, window_end: pd.Timestamp, rules: SelectionRules,
                     model: TransactionTaxModel = DEFAULT_TAX_MODEL) -> TaxHorizon:
        """Horizon (window end, window end + ``tax_horizon_days``], known at the window end."""
        end = pd.Timestamp(window_end)
        return cls(model=model, start=end + pd.Timedelta(days=1), end=end + pd.Timedelta(days=rules.tax_horizon_days),
                   known_at=end)


def _pair_metrics(a: str, b: str, data: WindowData, spreads_bps: dict[str, float],
                  rules: SelectionRules, taxes: TaxHorizon | None = None) -> dict[str, Any]:
    """All statistics of one pair (computed for every pair so the report is complete)."""
    both = data.live[a] & data.live[b]
    la = np.log(data.close.loc[both, a].to_numpy(dtype=float))
    lb = np.log(data.close.loc[both, b].to_numpy(dtype=float))
    n_obs = len(la)
    row: dict[str, Any] = {"n_obs": n_obs}
    if n_obs < rules.min_pair_observations:
        return row
    p_ab, p_ba = engle_granger_pvalue(la, lb), engle_granger_pvalue(lb, la)
    eg_p, orientation = aggregate_eg_pvalues(p_ab, p_ba, rules.eg_pvalue_mode)
    # regression direction: dependent ~ hedge leg (A|B = ln A on ln B)
    dependent, hedge_leg, y, x = (a, b, la, lb) if orientation == "A|B" else (b, a, lb, la)
    beta, alpha = ols_hedge(y, x)
    beta_rev, _ = ols_hedge(x, y)
    sub = subwindow_betas(y, x, rules.stability_subwindows)
    rel_dev = max(abs(bk / beta - 1.0) for bk in sub) if beta != 0 else float("nan")
    residual = pd.Series(y - beta * x - alpha, index=data.close.index[both])
    row.update({
        "eg_p_ab": p_ab, "eg_p_ba": p_ba, "eg_p": eg_p, "orientation": orientation,
        "dependent": dependent, "hedge_leg": hedge_leg,
        "beta": beta, "alpha": alpha, "beta_reverse": beta_rev, "beta_sub": [round(v, 4) for v in sub],
        "beta_max_rel_dev": rel_dev,
    })
    try:
        ou: OUParams | None = fit_ou_ar1(residual)
    except ValueError as exc:
        logger.warning("OU-Fit %s~%s fehlgeschlagen: %s", dependent, hedge_leg, exc)
        ou = None
    row["phi"] = ou.phi if ou else np.nan
    row["half_life_days"] = ou.half_life if ou else np.nan
    row["sigma_eq"] = ou.sigma_eq if ou else np.nan
    if ou is None or not ou.is_mean_reverting:
        return row

    spread_bps = (spreads_bps[a] + spreads_bps[b]) / 2.0
    commission_bps = 2.0 * rules.commission_per_ticket_eur / rules.gross_exposure_eur * 1e4
    hold_days = ou.expected_holding_steps(rules.z_entry, rules.z_exit) * 365.0 / TRADING_DAYS_PER_YEAR
    borrow_bps = 0.5 * rules.borrow_fee_bps_pa * hold_days / 365.0
    tax_bps = (round_trip_tax_bps(taxes.model, dependent, hedge_leg, beta, taxes.start, taxes.end,
                                  known_at=taxes.known_at) if taxes is not None else 0.0)
    round_trip = spread_bps + commission_bps + borrow_bps + tax_bps
    basis = max(rules.cost_hurdle_bps, round_trip) if rules.cost_basis == "max" else rules.cost_hurdle_bps
    profit = 1e4 * ou.sigma_eq * (rules.z_entry - rules.z_exit) / (1.0 + abs(beta))
    years = n_obs / TRADING_DAYS_PER_YEAR
    trades = count_round_trips(ou_zscore(residual, ou).to_numpy(), rules.z_entry, rules.z_exit, rules.z_stop)
    row.update({
        "spread_bps": spread_bps, "commission_bps": commission_bps, "borrow_bps": borrow_bps, "tax_bps": tax_bps,
        "round_trip_bps": round_trip, "cost_basis_bps": basis, "target_profit_bps": profit,
        "profit_cost_ratio": profit / basis if basis > 0 else np.nan,
        "hold_days_expected": hold_days, "is_trades_per_year": trades / years if years > 0 else np.nan,
    })
    return row


def _first_failure(row: dict[str, Any], rules: SelectionRules) -> tuple[str, str]:
    """First failed stage 1-6 and its reason; ``("", "")`` if all pass."""
    if row["n_obs"] < rules.min_pair_observations:
        return STAGE_DATA, f"nur {row['n_obs']} synchrone Beobachtungen (< {rules.min_pair_observations})"
    eg_p = row.get("eg_p", np.nan)
    if not math.isfinite(eg_p):
        return STAGE_EG, "Engle-Granger nicht berechenbar"
    if eg_p > rules.fdr_q:
        return STAGE_EG, (f"nicht kointegriert: p = {eg_p:.4f} > {rules.fdr_q} "
                          f"(p_A|B {row['eg_p_ab']:.4f}, p_B|A {row['eg_p_ba']:.4f})")
    if not row["fdr_reject"]:
        return STAGE_FDR, f"BH-adjustiertes p {row['eg_p_bh']:.4f} > q = {rules.fdr_q}"
    beta = row["beta"]
    if not rules.beta_min < beta < rules.beta_max:
        return STAGE_BETA, (f"β({row['dependent']}~{row['hedge_leg']}) = {beta:.3f} "
                            f"∉ ({rules.beta_min}, {rules.beta_max})")
    if not row["beta_max_rel_dev"] <= rules.max_beta_rel_dev:
        return STAGE_STABILITY, (f"β-Subfenster {row['beta_sub']} weichen bis {row['beta_max_rel_dev']:.0%} ab "
                                 f"(> {rules.max_beta_rel_dev:.0%})")
    hl = row.get("half_life_days", np.nan)
    if not (math.isfinite(hl) and rules.half_life_min_days <= hl <= rules.half_life_max_days):
        hl_text = f"{hl:.1f}" if math.isfinite(hl) else f"n/a (φ = {row.get('phi', np.nan):.3f})"
        return STAGE_HALF_LIFE, f"t½ = {hl_text} Tage ∉ [{rules.half_life_min_days:.0f}, {rules.half_life_max_days:.0f}]"
    profit, basis = row["target_profit_bps"], row["cost_basis_bps"]
    if not profit >= rules.profit_multiple * basis:
        return STAGE_COST, (f"Zielgewinn {profit:.1f} bps < {rules.profit_multiple:.0f} × Kostenbasis "
                            f"{basis:.1f} bps")
    return "", ""


def downstream_stage_without_fdr(row: dict[str, Any], rules: SelectionRules) -> str:
    """Verdict of stages 3-6 if stage 2 (BH) were passed; ``SELECTED`` if all of them pass.

    Diagnostic only: shows whether the FDR stage is the binding constraint. Stage 7
    (concentration) is not applied. The BH-adjusted p-value of such a pair is the
    smallest q at which it would pass stage 2.
    """
    shadow = dict(row)
    shadow["fdr_reject"] = True
    stage, _ = _first_failure(shadow, rules)
    return stage or SELECTED


def scan_window(snapshot: DailySnapshot, start: pd.Timestamp, end: pd.Timestamp, *,
                universe: Sequence[UniverseMember] = DAILY_RESEARCH_UNIVERSE,
                rules: SelectionRules | None = None,
                tax_model: TransactionTaxModel = DEFAULT_TAX_MODEL,
                unlock: HoldoutUnlock | None = None) -> ScanReport:
    """Run stages 0-7 on one window of the dev period (or, with ``unlock``, a holdout refit window).

    Raises:
        HoldoutAccessError: if the window reaches into the holdout (without ``unlock``) or past ``unlock.until``.
        ValueError: for an unknown ``rules.fdr_family``.
    """
    rules = rules or SelectionRules()
    if rules.fdr_family not in ("currency", "global"):
        raise ValueError(f"Unbekannte FDR-Familie: {rules.fdr_family!r}")
    if rules.calendar_family not in ("currency", "global"):
        raise ValueError(f"Unbekannte Kalender-Familie: {rules.calendar_family!r}")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    data = window_data(snapshot, [m.ticker for m in universe], start, end, unlock)
    uni = ticker_eligibility(data, universe, start, rules)
    eligible_set = set(uni.loc[uni["eligible"], "ticker"])
    eligible = [m for m in universe if m.ticker in eligible_set]
    spreads_bps = dict(zip(uni["ticker"], uni["median_cs_bps"]))

    taxes = TaxHorizon.after_window(end, rules, tax_model)
    rows: list[dict[str, Any]] = []
    for a, b in candidate_pairs(eligible, rules.within_group_only):
        row = {"pair": f"{a.ticker}/{b.ticker}", "stock_a": a.ticker, "stock_b": b.ticker, "group": a.group,
               "currency": a.currency}
        row.update(_pair_metrics(a.ticker, b.ticker, data, spreads_bps, rules, taxes))
        rows.append(row)
    pairs = pd.DataFrame(rows)
    if pairs.empty:
        pairs = pd.DataFrame(columns=["pair", "stock_a", "stock_b", "group", "currency", "n_obs", "stage", "reason"])
    else:
        p_values = pairs["eg_p"] if "eg_p" in pairs else pd.Series(np.nan, index=pairs.index)
        tested = pairs["n_obs"] >= rules.min_pair_observations
        reject, adjusted = fdr_by_family(p_values.where(tested), pairs["currency"], rules)
        pairs["eg_p_bh"], pairs["fdr_reject"] = adjusted, reject
        records = pairs.to_dict("records")
        verdicts = [_first_failure(r, rules) for r in records]
        pairs["stage"] = [v[0] or SELECTED for v in verdicts]
        pairs["reason"] = [v[1] for v in verdicts]
        pairs["stage_ohne_fdr"] = [downstream_stage_without_fdr(r, rules) if v[0] == STAGE_FDR else ""
                                   for r, v in zip(records, verdicts)]
        _apply_concentration(pairs, rules)
    funnel = _funnel(len(pairs), pairs)
    selected = pairs.loc[pairs["stage"] == SELECTED, "pair"].tolist() if not pairs.empty else []
    return ScanReport(window=(start, end), snapshot_id=str(snapshot.manifest.get("snapshot_id", snapshot.directory.name)),
                      fingerprint=snapshot.fingerprint, rules=rules, universe=uni, pairs=pairs, funnel=funnel,
                      selected=selected, tax_rules=sorted({r.name for r in tax_model.rules}))


def fdr_by_family(p_values: pd.Series, currency: pd.Series, rules: SelectionRules) -> tuple[np.ndarray, np.ndarray]:
    """Stage 2: Benjamini-Hochberg per currency sleeve (``fdr_family="currency"``) or over all pairs.

    NaN p-values (untested pairs) are never rejected. With a single currency both
    families are identical.

    Returns:
        ``(reject mask, BH-adjusted p-values)`` aligned with ``p_values``.
    """
    values = p_values.to_numpy(dtype=float)
    labels = currency.astype(str).to_numpy() if rules.fdr_family == "currency" else np.full(len(values), "all")
    reject = np.zeros(len(values), dtype=bool)
    adjusted = np.full(len(values), np.nan)
    for label in dict.fromkeys(labels):
        idx = np.flatnonzero(labels == label)
        reject[idx], adjusted[idx] = benjamini_hochberg(values[idx], rules.fdr_q)
    return reject, adjusted


def _apply_concentration(pairs: pd.DataFrame, rules: SelectionRules) -> None:
    """Stage 7 (in place): greedy by EG p-value, at most ``max_pairs_per_ticker`` pairs per ticker."""
    passing = pairs[pairs["stage"] == SELECTED].sort_values(["eg_p", "pair"], kind="mergesort")
    counts: dict[str, int] = {}
    for idx, row in passing.iterrows():
        a, b = row["stock_a"], row["stock_b"]
        if counts.get(a, 0) >= rules.max_pairs_per_ticker or counts.get(b, 0) >= rules.max_pairs_per_ticker:
            full = [t for t in (a, b) if counts.get(t, 0) >= rules.max_pairs_per_ticker]
            pairs.at[idx, "stage"] = STAGE_CONCENTRATION
            pairs.at[idx, "reason"] = f"bereits {rules.max_pairs_per_ticker} Paare mit {', '.join(full)}"
            continue
        counts[a] = counts.get(a, 0) + 1
        counts[b] = counts.get(b, 0) + 1


def _funnel(n_candidates: int, pairs: pd.DataFrame) -> pd.DataFrame:
    """Remaining pairs after each stage."""
    rows = [{"stufe": "Kandidaten (Paare zulässiger Titel)", "verbleibend": n_candidates, "abgelehnt": 0}]
    remaining = n_candidates
    for stage in STAGE_ORDER:
        rejected = int((pairs["stage"] == stage).sum()) if not pairs.empty else 0
        remaining -= rejected
        rows.append({"stufe": stage, "verbleibend": remaining, "abgelehnt": rejected})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reporting / CLI
# ---------------------------------------------------------------------------
_PAIR_VIEW: Final[dict[str, str]] = {
    "pair": "pair", "group": "group", "dependent": "abh.", "n_obs": "n", "beta": "β", "beta_max_rel_dev": "β_dev",
    "eg_p": "EG_p",
    "eg_p_bh": "BH_p", "half_life_days": "t½_d", "sigma_eq": "σ_eq", "target_profit_bps": "gewinn_bps",
    "tax_bps": "steuer_bps", "cost_basis_bps": "kosten_bps", "profit_cost_ratio": "ratio", "is_trades_per_year": "IS_trades/J",
}


def _pair_table(frame: pd.DataFrame) -> pd.DataFrame:
    view = frame[[c for c in _PAIR_VIEW if c in frame.columns]].rename(columns=_PAIR_VIEW).copy()
    for column, digits in (("β", 3), ("β_dev", 3), ("EG_p", 4), ("BH_p", 4), ("t½_d", 1), ("σ_eq", 4),
                           ("gewinn_bps", 1), ("steuer_bps", 1), ("kosten_bps", 1), ("ratio", 1), ("IS_trades/J", 2)):
        if column in view:
            view[column] = pd.to_numeric(view[column], errors="coerce").round(digits)
    return view


def print_report(report: ScanReport) -> None:
    """Human-readable report of one scan window."""
    start, end = report.window
    rules = report.rules
    print("\n" + LINE)
    print(f"🔎 DAILY PAIR SCANNER | Snapshot {report.snapshot_id} ({report.fingerprint}) | Fenster {start.date()} → "
          f"{end.date()} | Testraum: {'innerhalb der Gruppen' if rules.within_group_only else 'gruppenübergreifend'}")
    frozen = rules == SelectionRules()
    print(f"Spezifikation: {SCANNER_SPEC_VERSION if frozen else 'ABWEICHEND von der eingefrorenen Spezifikation (Diagnose)'}")
    print(f"EG-p: {EG_MODE_LABELS[rules.eg_pvalue_mode]} | BH q = {rules.fdr_q} "
          f"({'je Währungs-Sleeve' if rules.fdr_family == 'currency' else 'eine Familie'}) | Stufe-0-Kalender "
          f"{'je Währungs-Sleeve' if rules.calendar_family == 'currency' else 'Universum'} | "
          f"Liquidität ≥ {rules.min_median_traded_value_eur / 1e6:.1f} Mio. EUR | "
          f"Steuern Stufe 6: {', '.join(report.tax_rules) or 'keine'}")
    print(LINE)
    print("📋 Stufe 0 - Universum (Kennzahlen nur im Fenster)")
    print(report.universe.to_string(index=False))
    print("\n🧮 Selektionstrichter")
    print(report.funnel.to_string(index=False))
    pairs = report.pairs
    selected = pairs[pairs["stage"] == SELECTED] if not pairs.empty else pairs
    print(f"\n✅ Ausgewählte Paare ({len(selected)})")
    print(_pair_table(selected).to_string(index=False) if not selected.empty else "  (keine)")
    if not pairs.empty:
        rejected = pairs[pairs["stage"] != SELECTED].copy()
        rejected["_order"] = rejected["stage"].map({s: i for i, s in enumerate(STAGE_ORDER)})
        rejected = rejected.sort_values(["_order", "pair"], kind="mergesort")
        print(f"\n❌ Abgelehnte Paare ({len(rejected)}) - erste verletzte Stufe")
        print(rejected[["pair", "group", "stage", "reason"]].to_string(index=False) if not rejected.empty else "  (keine)")
        fdr_rejected = pairs[pairs["stage"] == STAGE_FDR]
        if not fdr_rejected.empty:
            blocked = fdr_rejected[fdr_rejected["stage_ohne_fdr"] == SELECTED].sort_values("eg_p_bh", kind="mergesort")
            downstream = fdr_rejected["stage_ohne_fdr"].value_counts().to_dict()
            print(f"\n🔬 FDR-Engpass (q = {rules.fdr_q}): {len(fdr_rejected)} Paare scheitern an Stufe 2; "
                  f"Urteil der Stufen 3-6 ohne FDR: {downstream}")
            print("   BH_p = kleinstes q, bei dem das Paar Stufe 2 bestünde (Stufe 7 hier nicht angewandt)")
            print(_pair_table(blocked).to_string(index=False) if not blocked.empty
                  else "   (kein Paar würde die Stufen 3-6 bestehen - q zu lockern ändert nichts)")
        counts = pd.Series([t for p in selected["pair"] for t in p.split("/")], dtype=object).value_counts()
        print("\n📦 Konzentration (ausgewählte Paare je Ticker): "
              + (", ".join(f"{t}={n}" for t, n in counts.items()) if not counts.empty else "-"))
    print(f"\nRegeln: {asdict(rules)}")
    print(LINE)


def inner_fold_windows() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Train windows of the inner walk-forward (validation years 2017-2019) plus the full dev window."""
    windows = [(DEV_START, pd.Timestamp(f"{year - 1}-12-31")) for year in INNER_VALIDATION_YEARS]
    windows.append((DEV_START, DEV_END))
    return windows


def fold_stability_table(reports: Sequence[ScanReport]) -> pd.DataFrame:
    """Pairs selected in at least one fold × fold windows → ✓ or the rejecting stage."""
    selected = sorted({pair for report in reports for pair in report.selected})
    table = pd.DataFrame(index=pd.Index(selected, name="pair"))
    for report in reports:
        label = f"{report.window[0].year}-{report.window[1].year}"
        stages = report.pairs.set_index("pair")["stage"] if not report.pairs.empty else pd.Series(dtype=object)
        table[label] = [("✓" if stages.get(p) == SELECTED else stages.get(p, "n/a")) for p in selected]
    return table


def fdr_bottleneck_table(reports: Sequence[ScanReport]) -> pd.DataFrame:
    """Pairs that pass stages 3-6 in at least one fold: ✓ (selected), BH-adjusted p if only stage 2 blocks, else stage."""
    def only_fdr(frame: pd.DataFrame) -> pd.Series:
        return (frame["stage"] == STAGE_FDR) & (frame["stage_ohne_fdr"] == SELECTED)

    candidates: set[str] = set()
    for report in reports:
        if not report.pairs.empty and "stage_ohne_fdr" in report.pairs:
            frame = report.pairs
            candidates |= set(frame.loc[(frame["stage"] == SELECTED) | only_fdr(frame), "pair"])
    pairs = sorted(candidates)
    table = pd.DataFrame(index=pd.Index(pairs, name="pair"))
    for report in reports:
        label = f"{report.window[0].year}-{report.window[1].year}"
        frame = report.pairs.set_index("pair") if not report.pairs.empty else pd.DataFrame()
        cells = []
        for pair in pairs:
            if frame.empty or pair not in frame.index:
                cells.append("n/a")
            elif frame.at[pair, "stage"] == SELECTED:
                cells.append("✓")
            elif frame.at[pair, "stage"] == STAGE_FDR and frame.at[pair, "stage_ohne_fdr"] == SELECTED:
                cells.append(f"BH {frame.at[pair, 'eg_p_bh']:.3f}")
            else:
                cells.append(str(frame.at[pair, "stage"]))
        table[label] = cells
    return table


def _fdr_q(value: str) -> float:
    """argparse type: FDR level strictly between 0 and 1."""
    q = float(value)
    if not 0.0 < q < 1.0:
        raise argparse.ArgumentTypeError(f"--fdr-q muss in (0, 1) liegen, erhalten {value}")
    return q


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="7-stage daily pair scanner (dev window only).")
    parser.add_argument("--snapshot", type=Path, default=None, help="Snapshot-Verzeichnis (Default: neuester)")
    parser.add_argument("--start", default=str(DEV_START.date()))
    parser.add_argument("--end", default=str(DEV_END.date()))
    parser.add_argument("--inner-folds", action="store_true", help="Train-Fenster 2014-2016/17/18 und volles Dev")
    parser.add_argument("--allow-cross-group", "--all-pairs", dest="allow_cross_group", action="store_true",
                        help="auch gruppenübergreifende Paare testen (Default: nur innerhalb der Gruppen)")
    parser.add_argument("--eg-pvalue", choices=("min", "min-bonferroni", "max"),
                        default=SelectionRules().eg_pvalue_mode.replace("_", "-"),
                        help="Kombination beider EG-Richtungen (eingefroren: min-bonferroni = 2·min, valide)")
    parser.add_argument("--fdr-q", type=_fdr_q, default=SelectionRules().fdr_q,
                        help=f"Benjamini-Hochberg-Niveau q für Stufe 2 (eingefroren: {SelectionRules().fdr_q:g})")
    parser.add_argument("--hurdle-only", action="store_true", help="Kostenbasis = nur 8-bps-Hürde (ohne CS/Kommission/Leihe)")
    parser.add_argument("--save", action="store_true", help="Report als JSON im Snapshot-Verzeichnis ablegen")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        snapshot = load_snapshot(args.snapshot or latest_snapshot_dir())
    except SnapshotIntegrityError as exc:
        logger.error("❌ %s", exc)
        return 3
    rules = SelectionRules(within_group_only=not args.allow_cross_group,
                           eg_pvalue_mode=args.eg_pvalue.replace("-", "_"),  # type: ignore[arg-type]
                           fdr_q=args.fdr_q, cost_basis="hurdle" if args.hurdle_only else "max")
    variant = (f"{'within' if rules.within_group_only else 'cross'}_{rules.eg_pvalue_mode}_q{rules.fdr_q:g}"
               + ("_hurdle" if args.hurdle_only else ""))
    windows = inner_fold_windows() if args.inner_folds else [(pd.Timestamp(args.start), pd.Timestamp(args.end))]
    reports: list[ScanReport] = []
    for start, end in windows:
        try:
            report = scan_window(snapshot, start, end, rules=rules)
        except (HoldoutAccessError, ValueError) as exc:
            logger.error("🛑 %s", exc)
            return 2
        reports.append(report)
        print_report(report)
        if args.save:
            path = snapshot.directory / f"scan_{start.date()}_{end.date()}_{variant}.json"
            path.write_text(json.dumps(report.to_json_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info("💾 Report gespeichert: %s", path)
    if len(reports) > 1:
        print("\n📊 STABILITÄT DER AUSWAHL ÜBER DIE FOLDS (✓ = ausgewählt, sonst erste verletzte Stufe)")
        print(fold_stability_table(reports).to_string())
        bottleneck = fdr_bottleneck_table(reports)
        print(f"\n🔬 FDR-ENGPASS ÜBER DIE FOLDS (✓ = ausgewählt, BH x = nur Stufe 2 blockiert, q = {rules.fdr_q})")
        print(bottleneck.to_string() if not bottleneck.empty else "  (kein Paar besteht die Stufen 3-6 in irgendeinem Fold)")
        print(LINE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
