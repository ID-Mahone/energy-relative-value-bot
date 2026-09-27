"""Near-miss diagnostics of the daily pair scanner (dev window only, never a trial).

For the three inner walk-forward folds (train 2014 → 2016 / 2017 / 2018, trading
years 2017 / 2018 / 2019) the scanner with spec v2 (``SCANNER_SPEC_V2_RULES``:
within-group, ``min_bonferroni``, q = 0.25, β stability 30 %) runs once per fold.
v2 is the baseline of diagnostics #7 and of ``DIAGNOSTIC_VARIANTS``; the frozen
spec is v3 since rule change #8 (derived from this output) and v3.1 since #9 (v2
with β stability 45 %, a threshold-only change of v2, so the #7 statistics
re-evaluate it exactly), but the default stays on v2 so that #7 remains
reproducible. From the pair table this module derives,
without recomputing a single statistic:

* for every pair and every failed stage the threshold that would admit it and the
  relative distance to the current threshold (all stages are checked, not only
  the first failure the scanner reports);
* the top-N near misses per fold (raw EG p both ways, 2·min p, BH-adjusted p,
  β with sub-window betas, β deviation, half-life, profit/cost ratio);
* per fold and single threshold the smallest relaxation that yields 3 / 4 / 5
  selected pairs, all other thresholds fixed and stage 7 included, plus the value
  that reaches the target in every fold;
* a small pre-defined grid of threshold variants: pairs per fold and pairs selected
  in all three folds.

Rule change #10 (``--spec v3.1``): the same analysis on the frozen spec v3.1 with its
own grid ``DIAGNOSTIC_VARIANTS_V31`` (t½ ≤ 60 d, β (0.3, 2.5), profit multiple 2.5 /
2.0 and combinations; q and β stability fixed; plus a control row), fixed before any
real-data run of it, and the G5 question "how many trades at entry 2.4":

* G5 arithmetic: pairs per fold that G5 needs at a given trade rate per pair-year;
* trade projection per variant from train statistics only (pair-years × rate, and the
  scanner's in-sample round trips per year at Z_entry 2.4);
* newly admitted and displaced pairs per variant and fold (with the baseline stage
  each new pair failed);
* ``--simulate``: the inner walk-forward trade count N per variant at entry 2.4 (count
  only - no PnL, Sharpe or drawdown is computed for display) and a train-only
  toxicity screen of every newly admitted pair (in-sample net PnL and hard-stop share
  on its own train window).

Exactness: BH-adjusted p-values do not depend on q (reject ⇔ p_BH ≤ q), and stages
1 and 3-7 only compare stored statistics with thresholds, so threshold-only changes
are re-evaluated exactly with the scanner's own stage functions. ``--verify``
re-runs the full scanner for every grid variant as a cross-check. Changes of the
test space, EG mode, liquidity rule or sub-window count alter the statistics (or the
BH family) and are refused.

Rule change #12: the default universe carries the USD sleeve (EUR + UK + US, BH family and
stage-0 calendar per currency sleeve); ``run_diagnostics`` adds a per-sleeve table (pairs per
fold and, with ``--simulate``, the simulated trade count N per sleeve - counts only).
Rule change #13: the default universe is the EUR sleeve alone again (path A); the #12 universe is
``DAILY_RESEARCH_UNIVERSE_12`` (pass it as ``universe`` to reproduce the #12 diagnostics).

Every threshold chosen from this output is a rule change after looking at dev
results and has to be logged in DOCUMENTATION.md §4d. Nothing here reads the holdout.

Usage (research container)::

    python3 -m src.analysis.scanner_diagnostics --save [--verify] [--top 5] [--targets 3 4 5]      # #7 (v2)
    python3 -m src.analysis.scanner_diagnostics --spec v3.1 --targets 4 5 6 7 --simulate --verify --save  # #10
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Final

import pandas as pd

from src.analysis.daily_scanner import (  # stage functions reused on purpose: identical verdict logic
    SCANNER_SPEC_V2_RULES, SCANNER_SPEC_V2_VERSION, SCANNER_SPEC_V3_RULES, SCANNER_SPEC_V3_VERSION,
    SCANNER_SPEC_VERSION, SELECTED, STAGE_BETA, STAGE_CONCENTRATION, STAGE_COST, STAGE_DATA, STAGE_EG, STAGE_FDR,
    STAGE_HALF_LIFE, STAGE_STABILITY, HoldoutAccessError, ScanReport, SelectionRules, _apply_concentration,
    _first_failure, inner_fold_windows, scan_window,
)
from src.backtest.inner_walk_forward import (
    INNER_WF_CAPITAL_EUR, INNER_WF_ENGINE, GateThresholds, build_schedules, holdout_length_years,
)
from src.data.daily_fetcher import DailySnapshot, SnapshotIntegrityError, latest_snapshot_dir, load_snapshot
from src.data.daily_universe import DAILY_RESEARCH_UNIVERSE, DEV_END, UniverseMember, currency_of
from src.portfolio.portfolio_engine import BLOCK_CAPACITY, BLOCK_TICKER, PairSchedule, PortfolioConfig, PortfolioEngine
from src.signals.zscore_engine import EngineConfig, PairModel, pair_frame_from_snapshot, simulate_pair

logger = logging.getLogger(__name__)

LINE: Final[str] = "=" * 118
NOT_REACHED: Final[str] = "–"

# Rule fields whose change leaves every stored statistic valid (re-evaluated exactly).
THRESHOLD_FIELDS: Final[frozenset[str]] = frozenset({
    "fdr_q", "beta_min", "beta_max", "max_beta_rel_dev", "half_life_min_days", "half_life_max_days",
    "profit_multiple", "max_pairs_per_ticker",
})
# Single thresholds scanned by the unlock analysis; the value that admits a pair is rounded in the relaxing
# direction (3 decimals for q and β deviation, 0.1 day for t½, 0.01 for β and the profit multiple).
RELAXABLE_PARAMETERS: Final[tuple[str, ...]] = (
    "fdr_q", "max_beta_rel_dev", "half_life_max_days", "half_life_min_days", "beta_min", "beta_max",
    "profit_multiple",
)
LOWER_IS_LOOSER: Final[frozenset[str]] = frozenset({"half_life_min_days", "beta_min", "profit_multiple"})
# Pre-defined before any real-data run (26.09.2026), relative to the v2 baseline; extend only with a protocol entry.
DIAGNOSTIC_VARIANTS: Final[dict[str, dict[str, float]]] = {
    "v2 (Basis)": {},
    "q 0.30": {"fdr_q": 0.30},
    "β-Stab. 40 %": {"max_beta_rel_dev": 0.40},
    "t½ ≤ 60 d": {"half_life_max_days": 60.0},
    "q 0.30 + β-Stab. 40 %": {"fdr_q": 0.30, "max_beta_rel_dev": 0.40},
}
# Rule change #10 (27.09.2026): grid relative to the frozen spec v3.1, fixed BEFORE any real-data run of it; extend
# only with a protocol entry. q (0.25) and β stability (45 %) stay fixed: #9 set q back to 0.25 because the pair
# only q 0.35 admitted (EDP.LS/ENEL.MI) lost in run 4, and the β-stability bound was relaxed twice already
# (20 → 30 → 45 %). The last row is a control, not a candidate: spec v3 (q 0.35) re-admits EDP.LS/ENEL.MI, the
# one pair known to be toxic in the validation years, and shows whether the train-only screen would flag it.
CONTROL_PREFIX: Final[str] = "Kontrolle"
DIAGNOSTIC_VARIANTS_V31: Final[dict[str, dict[str, float]]] = {
    "v3.1 (Basis)": {},
    "t½ ≤ 60 d": {"half_life_max_days": 60.0},
    "β (0.3, 2.5)": {"beta_min": 0.3, "beta_max": 2.5},
    "Multiple 2.5": {"profit_multiple": 2.5},
    "Multiple 2.0": {"profit_multiple": 2.0},
    "t½ ≤ 60 d + β (0.3, 2.5)": {"half_life_max_days": 60.0, "beta_min": 0.3, "beta_max": 2.5},
    "t½ ≤ 60 d + β (0.3, 2.5) + Multiple 2.5": {"half_life_max_days": 60.0, "beta_min": 0.3, "beta_max": 2.5,
                                               "profit_multiple": 2.5},
    f"{CONTROL_PREFIX}: q 0.35 (= v3, kein Kandidat)": {"fdr_q": 0.35},
}
# Realised trade rate per pair and validation year reported for run 5b (v3.1, entry 2.4): 9 trades on 2 pairs in
# each of 3 folds = 1.5. Only used for the G5 arithmetic and the rate-based projection.
REPORTED_TRADES_PER_PAIR_YEAR: Final[float] = 1.5
# Train-only toxicity screen of newly admitted pairs (#10, fixed before the server run): on its own train window at
# entry 2.4 (full costs, single pair) the pair is "toxisch" if its net PnL is ≤ 0 or at least this share of its
# exits are hard stops. In-sample PnL of a selected pair is biased upwards, so the screen can only reject.
IS_TOXIC_MAX_HARD_STOP_SHARE: Final[float] = 0.5
IS_VERDICT_TOXIC: Final[str] = "toxisch"
IS_VERDICT_CLEAN: Final[str] = "unauffällig"
IS_VERDICT_NO_TRADES: Final[str] = "keine IS-Trades"


# ---------------------------------------------------------------------------
# Per-pair stage gaps
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class StageGap:
    """One failed stage of a pair and the threshold value that would admit it."""

    stage: str
    parameter: str | None   # rule field that admits the pair (None: not relaxable, e.g. β ≤ 0)
    required: float         # admitting value, rounded in the relaxing direction
    gap: float              # relative distance to the current threshold (inf: not relaxable)

    def describe(self) -> str:
        """Short German label, e.g. ``2 FDR: q ≥ 0.312``."""
        if self.parameter is None:
            labels = {STAGE_DATA: "0 Daten", STAGE_EG: "1 EG nicht berechenbar", STAGE_BETA: "3 β ≤ 0",
                      STAGE_HALF_LIFE: "5 nicht mean-reverting", STAGE_COST: "6 Kosten n/a"}
            return f"{labels.get(self.stage, self.stage)} (nicht lockerbar)"
        text = {
            "fdr_q": f"2 FDR: q ≥ {self.required:.3f}",
            "beta_min": f"3 β: β_min ≤ {self.required:.2f}",
            "beta_max": f"3 β: β_max ≥ {self.required:.2f}",
            "max_beta_rel_dev": f"4 β-Stab.: ≥ {self.required:.1%}",
            "half_life_max_days": f"5 t½: max ≥ {self.required:.1f} d",
            "half_life_min_days": f"5 t½: min ≤ {self.required:.1f} d",
            "profit_multiple": f"6 Kosten: Multiple ≤ {self.required:.2f}",
        }
        return text[self.parameter]


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _round_up(value: float, digits: int) -> float:
    """Smallest ``digits``-decimal number ≥ value."""
    factor = 10 ** digits
    result = round(math.ceil(value * factor) / factor, digits)
    return result if result >= value else round(result + 1 / factor, digits)


def _round_down(value: float, digits: int) -> float:
    """Largest ``digits``-decimal number ≤ value."""
    factor = 10 ** digits
    result = round(math.floor(value * factor) / factor, digits)
    return result if result <= value else round(result - 1 / factor, digits)


def _strictly_below(value: float) -> float:
    result = _round_down(value, 2)
    return result if result < value else round(result - 0.01, 2)


def _strictly_above(value: float) -> float:
    result = _round_up(value, 2)
    return result if result > value else round(result + 0.01, 2)


def stage_gaps(row: Mapping[str, Any], rules: SelectionRules) -> list[StageGap]:
    """Every stage 1-6 the pair fails under ``rules`` (stage 1 folded into 2), empty if it passes 1-6.

    Stage 1 (raw p ≤ q) is implied by stage 2 because the BH-adjusted p is never below the raw p, so the
    admitting q is always the BH-adjusted p. Stage 7 (concentration) is not a threshold on the pair itself.
    """
    if not _num(row.get("n_obs")) >= rules.min_pair_observations:
        return [StageGap(STAGE_DATA, None, math.nan, math.inf)]
    gaps: list[StageGap] = []
    eg_p, bh_p = _num(row.get("eg_p")), _num(row.get("eg_p_bh"))
    if not (math.isfinite(eg_p) and math.isfinite(bh_p)):
        gaps.append(StageGap(STAGE_EG, None, math.nan, math.inf))
    elif bh_p > rules.fdr_q:
        gaps.append(StageGap(STAGE_FDR, "fdr_q", _round_up(bh_p, 3), bh_p / rules.fdr_q - 1.0))
    beta = _num(row.get("beta"))
    if not (math.isfinite(beta) and beta > 0):
        gaps.append(StageGap(STAGE_BETA, None, beta, math.inf))
    elif beta <= rules.beta_min:
        gaps.append(StageGap(STAGE_BETA, "beta_min", _strictly_below(beta), rules.beta_min / beta - 1.0))
    elif beta >= rules.beta_max:
        gaps.append(StageGap(STAGE_BETA, "beta_max", _strictly_above(beta), beta / rules.beta_max - 1.0))
    dev = _num(row.get("beta_max_rel_dev"))
    if not math.isfinite(dev):
        gaps.append(StageGap(STAGE_STABILITY, None, dev, math.inf))
    elif dev > rules.max_beta_rel_dev:
        gaps.append(StageGap(STAGE_STABILITY, "max_beta_rel_dev", _round_up(dev, 3),
                             dev / rules.max_beta_rel_dev - 1.0))
    half_life = _num(row.get("half_life_days"))
    if not (math.isfinite(half_life) and half_life > 0):
        gaps.append(StageGap(STAGE_HALF_LIFE, None, half_life, math.inf))
    elif half_life > rules.half_life_max_days:
        gaps.append(StageGap(STAGE_HALF_LIFE, "half_life_max_days", _round_up(half_life, 1),
                             half_life / rules.half_life_max_days - 1.0))
    elif half_life < rules.half_life_min_days:
        gaps.append(StageGap(STAGE_HALF_LIFE, "half_life_min_days", _round_down(half_life, 1),
                             rules.half_life_min_days / half_life - 1.0))
    profit, basis = _num(row.get("target_profit_bps")), _num(row.get("cost_basis_bps"))
    if not (math.isfinite(profit) and math.isfinite(basis) and profit > 0 and basis > 0):
        gaps.append(StageGap(STAGE_COST, None, math.nan, math.inf))
    elif profit < rules.profit_multiple * basis:
        gaps.append(StageGap(STAGE_COST, "profit_multiple", _round_down(profit / basis, 2),
                             rules.profit_multiple * basis / profit - 1.0))
    return gaps


# ---------------------------------------------------------------------------
# Exact re-evaluation under threshold changes
# ---------------------------------------------------------------------------
def reevaluate(report: ScanReport, rules: SelectionRules) -> pd.DataFrame:
    """Stages 1-7 of the report's pairs under ``rules`` (threshold changes only, statistics reused).

    Raises:
        ValueError: if ``rules`` differ from the report's rules outside ``THRESHOLD_FIELDS``.
    """
    base = asdict(report.rules)
    illegal = sorted(k for k, v in asdict(rules).items() if base[k] != v and k not in THRESHOLD_FIELDS)
    if illegal:
        raise ValueError(f"Nicht exakt nachrechenbar (Statistiken ändern sich): {illegal}. Scanner neu laufen lassen.")
    pairs = report.pairs.copy()
    if pairs.empty or "eg_p_bh" not in pairs:
        return pairs
    pairs["fdr_reject"] = (pairs["eg_p_bh"] <= rules.fdr_q).fillna(False).astype(bool)
    verdicts = [_first_failure(record, rules) for record in pairs.to_dict("records")]
    pairs["stage"] = [stage or SELECTED for stage, _ in verdicts]
    pairs["reason"] = [reason for _, reason in verdicts]
    _apply_concentration(pairs, rules)
    return pairs


def selected_pairs(report: ScanReport, rules: SelectionRules) -> list[str]:
    """Pairs selected under ``rules`` (sorted)."""
    frame = reevaluate(report, rules)
    return sorted(frame.loc[frame["stage"] == SELECTED, "pair"]) if not frame.empty else []


def fold_year(report: ScanReport) -> int:
    """Trading year of an inner fold (train window end + 1)."""
    return int(report.window[1].year) + 1


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def near_miss_table(report: ScanReport, top: int = 5) -> pd.DataFrame:
    """Top ``top`` rejected pairs by (number of failed stages, summed relative gap); unrelaxable pairs excluded.

    Pairs that pass stages 1-6 but lose at stage 7 (ticker limit) rank first with distance 0.
    """
    rows: list[dict[str, Any]] = []
    if not report.pairs.empty and "stage" in report.pairs:
        for record in report.pairs.to_dict("records"):
            if record.get("stage") == SELECTED:
                continue
            gaps = stage_gaps(record, report.rules)
            if any(not math.isfinite(g.gap) for g in gaps):
                continue
            missing = (f"7 Ticker-Limit (max. {report.rules.max_pairs_per_ticker} je Ticker)"
                       if record.get("stage") == STAGE_CONCENTRATION else "; ".join(g.describe() for g in gaps))
            rows.append({
                "pair": record["pair"], "abh~hedge": f"{record.get('dependent')}~{record.get('hedge_leg')}",
                "EG_p_A|B": _num(record.get("eg_p_ab")), "EG_p_B|A": _num(record.get("eg_p_ba")),
                "EG_p": _num(record.get("eg_p")), "BH_p": _num(record.get("eg_p_bh")),
                "β": _num(record.get("beta")), "β_sub": record.get("beta_sub"),
                "β_dev": _num(record.get("beta_max_rel_dev")), "t½_d": _num(record.get("half_life_days")),
                "ratio": _num(record.get("profit_cost_ratio")), "IS_trades/J": _num(record.get("is_trades_per_year")),
                "stufe": record.get("stage"), "fehlt": missing, "n_stufen": len(gaps),
                "abstand": float(sum(g.gap for g in gaps)),
            })
    columns = ["pair", "abh~hedge", "EG_p_A|B", "EG_p_B|A", "EG_p", "BH_p", "β", "β_sub", "β_dev", "t½_d", "ratio",
               "IS_trades/J", "stufe", "fehlt", "n_stufen", "abstand"]
    frame = pd.DataFrame(rows, columns=columns)
    return frame.sort_values(["n_stufen", "abstand", "pair"], kind="mergesort").head(top).reset_index(drop=True)


def unlock_table(report: ScanReport, targets: Sequence[int] = (3, 4, 5)) -> pd.DataFrame:
    """Per single threshold: the smallest relaxation that yields ≥ k selected pairs (others fixed, stage 7 applied).

    Candidates are the admitting values of pairs that fail exactly one stage 1-6 on that threshold. ``–`` means
    the target is not reachable with this threshold alone.
    """
    rules = report.rules
    base = selected_pairs(report, rules)
    candidates: dict[str, set[float]] = {p: set() for p in RELAXABLE_PARAMETERS}
    if not report.pairs.empty and "stage" in report.pairs:
        for record in report.pairs.to_dict("records"):
            if record.get("stage") == SELECTED:
                continue
            gaps = stage_gaps(record, rules)
            if len(gaps) == 1 and gaps[0].parameter in candidates:
                candidates[gaps[0].parameter].add(gaps[0].required)
    rows: list[dict[str, Any]] = []
    for parameter, values in candidates.items():
        current = getattr(rules, parameter)
        reached: dict[int, float | None] = {k: (current if len(base) >= k else None) for k in targets}
        best, best_value = base, None
        for value in sorted(values, reverse=parameter in LOWER_IS_LOOSER):
            chosen = selected_pairs(report, replace(rules, **{parameter: value}))
            for k in targets:
                if reached[k] is None and len(chosen) >= k:
                    reached[k] = value
            if len(chosen) > len(best):
                best, best_value = chosen, value
        rows.append({
            "parameter": parameter, "aktuell": current, "kandidaten": len(values),
            **{f"für {k}": (NOT_REACHED if reached[k] is None else reached[k]) for k in targets},
            "max_paare": len(best), "bei": NOT_REACHED if best_value is None else best_value,
            "neu": ", ".join(p for p in best if p not in base),
        })
    return pd.DataFrame(rows)


def cross_fold_summary(reports: Sequence[ScanReport], unlocks: Sequence[pd.DataFrame],
                       targets: Sequence[int] = (3, 4, 5)) -> pd.DataFrame:
    """Per threshold and target: the loosest per-fold value (reaches k in every fold) and its exact pair counts."""
    rows: list[dict[str, Any]] = []
    for parameter in RELAXABLE_PARAMETERS:
        for k in targets:
            values = [table.set_index("parameter").at[parameter, f"für {k}"] for table in unlocks]
            if any(v == NOT_REACHED for v in values):
                continue
            value = min(values) if parameter in LOWER_IS_LOOSER else max(values)
            chosen = [selected_pairs(r, replace(r.rules, **{parameter: value})) for r in reports]
            common = sorted(set.intersection(*(set(c) for c in chosen))) if chosen else []
            rows.append({"parameter": parameter, "ziel": k, "wert": value,
                         **{str(fold_year(r)): len(c) for r, c in zip(reports, chosen)},
                         "in_allen_folds": len(common), "stabile_paare": ", ".join(common)})
    return pd.DataFrame(rows)


def spec_label(rules: SelectionRules) -> str:
    """Version string of the scanner spec that ``rules`` equal (v3.1 frozen, v3 = run 4, v2 = baseline of #7)."""
    if rules == SelectionRules():
        return SCANNER_SPEC_VERSION
    if rules == SCANNER_SPEC_V3_RULES:
        return SCANNER_SPEC_V3_VERSION
    if rules == SCANNER_SPEC_V2_RULES:
        return SCANNER_SPEC_V2_VERSION
    return f"abweichend von {SCANNER_SPEC_VERSION}"


def variant_rules(base: SelectionRules, changes: Mapping[str, float]) -> SelectionRules:
    """``base`` with the threshold ``changes`` of one grid variant."""
    return replace(base, **dict(changes))


def variant_grid(reports: Sequence[ScanReport],
                 variants: Mapping[str, Mapping[str, float]] = DIAGNOSTIC_VARIANTS) -> pd.DataFrame:
    """Pairs per fold and pairs selected in every fold for each pre-defined threshold variant."""
    rows: list[dict[str, Any]] = []
    for name, changes in variants.items():
        chosen = [selected_pairs(r, variant_rules(r.rules, changes)) for r in reports]
        common = sorted(set.intersection(*(set(c) for c in chosen))) if chosen else []
        rows.append({"variante": name, **{str(fold_year(r)): len(c) for r, c in zip(reports, chosen)},
                     "in_allen_folds": len(common), "stabile_paare": ", ".join(common)})
    return pd.DataFrame(rows)


def spec_variants(rules: SelectionRules) -> dict[str, dict[str, float]]:
    """Pre-defined grid of a baseline: the #10 grid for the frozen spec v3.1, the #7 grid otherwise (v2)."""
    return {k: dict(v) for k, v in (DIAGNOSTIC_VARIANTS_V31 if rules == SelectionRules() else DIAGNOSTIC_VARIANTS).items()}


# ---------------------------------------------------------------------------
# G5: trade counts (rule change #10)
# ---------------------------------------------------------------------------
def required_pairs_per_fold(rate_per_pair_year: float, holdout_years: float, *, n_folds: int = 3,
                            thresholds: GateThresholds | None = None) -> float:
    """Pairs per fold (the same in every fold) that G5 needs at ``rate_per_pair_year`` trades per pair and year.

    G5a: k·n_folds·rate ≥ ``g5_min_trades``; G5b (annual trade rate k·rate scaled to the holdout):
    k·rate·holdout_years ≥ ``g5_min_projected_holdout_trades``. Returns the binding (larger) value, unrounded.

    Raises:
        ValueError: for a non-positive rate, fold count or holdout length.
    """
    thresholds = thresholds or GateThresholds()
    if not (rate_per_pair_year > 0 and n_folds > 0 and holdout_years > 0):
        raise ValueError(f"Rate, Fold-Zahl und Holdout-Länge müssen > 0 sein, erhalten "
                         f"{rate_per_pair_year} / {n_folds} / {holdout_years}.")
    return max(thresholds.g5_min_trades / (n_folds * rate_per_pair_year),
               thresholds.g5_min_projected_holdout_trades / (holdout_years * rate_per_pair_year))


def g5_arithmetic(rate_per_pair_year: float, holdout_years: float, *, pair_counts: Sequence[int] = (2, 3, 4, 5, 6, 7),
                  n_folds: int = 3, thresholds: GateThresholds | None = None) -> pd.DataFrame:
    """Expected trades and G5 verdict for k pairs in every fold at a constant trade rate (no data used).

    ``nötige_rate`` is the trade rate per pair-year that k pairs would need to pass G5.
    """
    thresholds = thresholds or GateThresholds()
    rows: list[dict[str, Any]] = []
    for k in pair_counts:
        expected = k * n_folds * rate_per_pair_year
        holdout = k * rate_per_pair_year * holdout_years
        rows.append({"paare_je_fold": k, "N_erwartet": round(expected, 1), "holdout_erwartet": round(holdout, 1),
                     "nötige_rate": round(required_pairs_per_fold(1.0, holdout_years, n_folds=n_folds,
                                                                  thresholds=thresholds) / k, 2),
                     "G5": bool(expected >= thresholds.g5_min_trades
                                and holdout >= thresholds.g5_min_projected_holdout_trades)})
    return pd.DataFrame(rows)


def _selected_rows(report: ScanReport, rules: SelectionRules) -> list[dict[str, Any]]:
    """Pair records selected under ``rules`` (threshold re-evaluation of the report)."""
    frame = reevaluate(report, rules)
    if frame.empty or "stage" not in frame:
        return []
    return frame[frame["stage"] == SELECTED].to_dict("records")


def trade_projection(reports: Sequence[ScanReport], variants: Mapping[str, Mapping[str, float]], *,
                     holdout_years: float, rate_per_pair_year: float = REPORTED_TRADES_PER_PAIR_YEAR,
                     thresholds: GateThresholds | None = None) -> pd.DataFrame:
    """Pairs per fold and projected trades per variant from train statistics only (no validation prices).

    ``N_rate`` = pair-years × ``rate_per_pair_year`` (realised rate of run 5b); ``N_IS`` = sum over folds and
    selected pairs of the scanner's in-sample round trips per year at Z_entry 2.4 (native OU z on the train
    residual, no time stop, no re-arm, no costs - an optimistic frequency proxy). Each fold trades one year.
    ``holdout_*`` scales the annual rate to ``holdout_years`` exactly like G5.
    """
    thresholds = thresholds or GateThresholds()
    n_folds = max(len(reports), 1)

    def g5(n: float) -> bool:
        return bool(n >= thresholds.g5_min_trades
                    and n / n_folds * holdout_years >= thresholds.g5_min_projected_holdout_trades)

    rows: list[dict[str, Any]] = []
    for name, changes in variants.items():
        chosen = [_selected_rows(r, variant_rules(r.rules, changes)) for r in reports]
        pair_years = sum(len(c) for c in chosen)
        n_rate = pair_years * rate_per_pair_year
        is_rates = [_num(row.get("is_trades_per_year")) for c in chosen for row in c]
        n_is = float(sum(v for v in is_rates if math.isfinite(v)))
        rows.append({"variante": name, **{str(fold_year(r)): len(c) for r, c in zip(reports, chosen, strict=True)},
                     "paar_jahre": pair_years, "N_rate": round(n_rate, 1),
                     "holdout_rate": round(n_rate / n_folds * holdout_years, 1), "G5_rate": g5(n_rate),
                     "N_IS": round(n_is, 1), "holdout_IS": round(n_is / n_folds * holdout_years, 1),
                     "G5_IS": g5(n_is)})
    return pd.DataFrame(rows)


def admitted_pairs_table(reports: Sequence[ScanReport], variants: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    """Per variant and fold: pairs selected beyond the baseline and baseline pairs pushed out at stage 7.

    ``basis`` names the baseline stage(s) a new pair failed (``7 Ticker-Limit`` if it passed stages 1-6 but lost
    the ticker slot); for a displaced pair it is the stage that now rejects it.
    """
    rows: list[dict[str, Any]] = []
    for name, changes in variants.items():
        if not changes:
            continue
        for report in reports:
            base = set(selected_pairs(report, report.rules))
            frame = reevaluate(report, variant_rules(report.rules, changes))
            if frame.empty or "stage" not in frame:
                continue
            records = {rec["pair"]: rec for rec in frame.to_dict("records")}
            chosen = {p for p, rec in records.items() if rec["stage"] == SELECTED}
            for status, pairs in (("neu", sorted(chosen - base)), ("verdrängt", sorted(base - chosen))):
                for pair in pairs:
                    rec = records[pair]
                    if status == "neu":
                        gaps = stage_gaps(rec, report.rules)
                        basis = "; ".join(g.describe() for g in gaps) or "7 Ticker-Limit"
                    else:
                        basis = f"{rec['stage']}: {rec.get('reason', '')}"
                    rows.append({
                        "variante": name, "fold": fold_year(report), "pair": pair, "status": status,
                        "abh~hedge": f"{rec.get('dependent')}~{rec.get('hedge_leg')}",
                        "BH_p": _num(rec.get("eg_p_bh")), "β": _num(rec.get("beta")),
                        "β_dev": _num(rec.get("beta_max_rel_dev")), "t½_d": _num(rec.get("half_life_days")),
                        "ratio": _num(rec.get("profit_cost_ratio")), "IS_trades/J": _num(rec.get("is_trades_per_year")),
                        "basis": basis,
                    })
    columns = ["variante", "fold", "pair", "status", "abh~hedge", "BH_p", "β", "β_dev", "t½_d", "ratio",
               "IS_trades/J", "basis"]
    return pd.DataFrame(rows, columns=columns)


def simulate_trade_counts(snapshot: DailySnapshot, reports: Sequence[ScanReport],
                          variants: Mapping[str, Mapping[str, float]], *, holdout_years: float,
                          engine: EngineConfig | None = None, capital_eur: float = INNER_WF_CAPITAL_EUR,
                          thresholds: GateThresholds | None = None) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Trade count N of the inner walk-forward per variant - counts only, no PnL, Sharpe or drawdown is reported.

    Reuses the fold scan reports (threshold re-evaluation instead of new scans) and builds the schedules exactly
    like :func:`src.backtest.inner_walk_forward.run_inner_walk_forward`, whose ``n_trades`` the baseline row
    reproduces. The counts use prices of the validation years (dev window; frames end at DEV_END, never the
    holdout) and are the G5 input only.

    Returns:
        ``(table, trades per pair key and variant)``.
    """
    engine = engine or INNER_WF_ENGINE
    thresholds = thresholds or GateThresholds()
    config = PortfolioConfig(initial_capital_eur=capital_eur, engine=engine)
    years = [fold_year(r) for r in reports]
    n_years = max(len(years), 1)
    rows: list[dict[str, Any]] = []
    per_pair: dict[str, dict[str, int]] = {}
    for name, changes in variants.items():
        schedules: list[PairSchedule] = []
        per_fold: list[int] = []
        for report, year in zip(reports, years, strict=True):
            models = [PairModel.from_scan_row(row) for row in _selected_rows(report, variant_rules(report.rules, changes))]
            per_fold.append(len(models))
            schedules += build_schedules(snapshot, models, pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31"),
                                         str(year))
        result = PortfolioEngine(schedules, config).run(pd.Timestamp(f"{min(years)}-01-01"), DEV_END)
        trades, blocked = result.trades, result.blocked
        n = int(len(trades))
        holdout = n / n_years * holdout_years
        pair_years = sum(per_fold)
        per_pair[name] = ({str(k): int(v) for k, v in trades.groupby("pair_key").size().items()} if n else {})
        rows.append({
            "variante": name, **{str(y): k for y, k in zip(years, per_fold, strict=True)}, "paar_jahre": pair_years,
            "N_sim": n, "N/Jahr": round(n / n_years, 2),
            "N/Paar-Jahr": round(n / pair_years, 2) if pair_years else math.nan,
            "holdout_sim": round(holdout, 1),
            "G5_sim": bool(n >= thresholds.g5_min_trades and holdout >= thresholds.g5_min_projected_holdout_trades),
            "signal_tage": int(result.entry_signals),
            "block_kapazität": int((blocked["reason"] == BLOCK_CAPACITY).sum()) if not blocked.empty else 0,
            "block_ticker": int((blocked["reason"] == BLOCK_TICKER).sum()) if not blocked.empty else 0,
        })
    return pd.DataFrame(rows), per_pair


def sleeve_counts(reports: Sequence[ScanReport], variants: Mapping[str, Mapping[str, float]],
                  universe: Sequence[UniverseMember],
                  trades_per_pair: Mapping[str, Mapping[str, int]] | None = None) -> pd.DataFrame:
    """Per variant and currency sleeve (#12): selected pairs per fold and, with the simulation, the trade count N.

    Counts only (no PnL). Pairs never cross currencies, so a pair's sleeve is the currency of its first leg;
    the per-sleeve N add up to the ``N_sim`` of :func:`simulate_trade_counts`.
    """
    currency = currency_of(tuple(universe))
    sleeves = list(dict.fromkeys(currency.values()))
    rows: list[dict[str, Any]] = []
    for name, changes in variants.items():
        chosen = [_selected_rows(r, variant_rules(r.rules, changes)) for r in reports]
        for sleeve in sleeves:
            per_fold = [sum(currency.get(str(row["stock_a"])) == sleeve for row in c) for c in chosen]
            row: dict[str, Any] = {"variante": name, "sleeve": sleeve,
                                   **{str(fold_year(r)): k for r, k in zip(reports, per_fold, strict=True)},
                                   "paar_jahre": sum(per_fold)}
            if trades_per_pair is not None:
                row["N_sim"] = int(sum(n for key, n in trades_per_pair.get(name, {}).items()
                                       if currency.get(str(key).split("/")[0]) == sleeve))
            rows.append(row)
    return pd.DataFrame(rows)


def is_screen(snapshot: DailySnapshot, reports: Sequence[ScanReport], variants: Mapping[str, Mapping[str, float]],
              *, engine: EngineConfig | None = None) -> pd.DataFrame:
    """Train-only toxicity screen of every pair a variant selects beyond the baseline.

    The pair is simulated with its frozen train model on its own train window (data end = train end; entry 2.4,
    full costs, single pair, no portfolio limits). ``IS_z_bars`` counts the bars with a valid rolling z (the
    warm-up of W = 10·t½ bars shortens the in-sample evidence of slow pairs). Verdict: ``toxisch`` if the IS net
    PnL is ≤ 0 or the hard-stop share ≥ ``IS_TOXIC_MAX_HARD_STOP_SHARE``. In-sample PnL of a selected pair is
    biased upwards (selection on the same data): a pair that loses even in-sample is toxic, a pair that wins
    in-sample is not validated.
    """
    engine = engine or INNER_WF_ENGINE
    cache: dict[tuple[int, str], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for name, changes in variants.items():
        if not changes:
            continue
        for report in reports:
            base = set(selected_pairs(report, report.rules))
            for row in _selected_rows(report, variant_rules(report.rules, changes)):
                if row["pair"] in base:
                    continue
                key = (fold_year(report), str(row["pair"]))
                if key not in cache:
                    model = PairModel.from_scan_row(row)
                    frame = pair_frame_from_snapshot(snapshot, model, start=report.window[0], end=report.window[1])
                    sim = simulate_pair(frame, model, engine)
                    trades = sim.trades
                    n = int(len(trades))
                    net = float(trades["net_pnl"].sum()) if n else 0.0
                    stops = int((trades["reason"] == "HARD_STOP").sum()) if n else 0
                    share = stops / n if n else math.nan
                    verdict = (IS_VERDICT_NO_TRADES if n == 0 else IS_VERDICT_TOXIC
                               if net <= 0 or share >= IS_TOXIC_MAX_HARD_STOP_SHARE else IS_VERDICT_CLEAN)
                    cache[key] = {"abh~hedge": model.pair_id, "IS_z_bars": int(sim.signals["z"].notna().sum()),
                                  "IS_trades": n, "IS_netto_eur": round(net, 2), "IS_hard_stops": stops,
                                  "IS_hs_anteil": round(share, 3) if n else math.nan, "IS_urteil": verdict}
                rows.append({"variante": name, "fold": key[0], "pair": key[1], **cache[key]})
    columns = ["variante", "fold", "pair", "abh~hedge", "IS_z_bars", "IS_trades", "IS_netto_eur", "IS_hard_stops",
               "IS_hs_anteil", "IS_urteil"]
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class FoldDiagnostics:
    """Diagnostics of one inner fold."""

    year: int
    report: ScanReport
    selected: list[str]
    near_misses: pd.DataFrame
    unlock: pd.DataFrame


@dataclass(slots=True)
class ScannerDiagnostics:
    """Diagnostics over all inner folds (``simulation`` / ``is_screen`` only with ``simulate=True``)."""

    rules: SelectionRules
    targets: tuple[int, ...]
    folds: list[FoldDiagnostics]
    summary: pd.DataFrame
    grid: pd.DataFrame
    variants: dict[str, dict[str, float]] = field(default_factory=lambda: {k: dict(v) for k, v in
                                                                             DIAGNOSTIC_VARIANTS.items()})
    holdout_years: float = math.nan
    rate_per_pair_year: float = REPORTED_TRADES_PER_PAIR_YEAR
    g5: pd.DataFrame = field(default_factory=pd.DataFrame)
    projection: pd.DataFrame = field(default_factory=pd.DataFrame)
    admitted: pd.DataFrame = field(default_factory=pd.DataFrame)
    simulation: pd.DataFrame | None = None
    trades_per_pair: dict[str, dict[str, int]] | None = None
    is_screen: pd.DataFrame | None = None
    verification: list[str] | None = None
    sleeves: pd.DataFrame = field(default_factory=pd.DataFrame)


def diagnose(reports: Sequence[ScanReport], *, top: int = 5, targets: Sequence[int] = (3, 4, 5),
             variants: Mapping[str, Mapping[str, float]] | None = None, holdout_years: float = math.nan,
             rate_per_pair_year: float = REPORTED_TRADES_PER_PAIR_YEAR) -> ScannerDiagnostics:
    """Near misses, unlock thresholds, cross-fold summary, variant grid and trade projection from scan reports.

    ``variants`` defaults to the pre-defined grid of the reports' baseline (:func:`spec_variants`). The G5
    arithmetic and the holdout projections need ``holdout_years`` (NaN: G5 table empty, projections NaN).

    Raises:
        ValueError: if the reports were produced with different rules.
    """
    if not reports:
        raise ValueError("Keine Scan-Reports übergeben.")
    if any(r.rules != reports[0].rules for r in reports):
        raise ValueError("Alle Folds müssen mit denselben Regeln gescannt sein.")
    targets = tuple(sorted(set(int(k) for k in targets)))
    grid_variants = {k: dict(v) for k, v in variants.items()} if variants is not None else spec_variants(reports[0].rules)
    folds = [FoldDiagnostics(year=fold_year(r), report=r, selected=selected_pairs(r, r.rules),
                             near_misses=near_miss_table(r, top), unlock=unlock_table(r, targets)) for r in reports]
    has_holdout = math.isfinite(holdout_years) and holdout_years > 0
    return ScannerDiagnostics(
        rules=reports[0].rules, targets=targets, folds=folds,
        summary=cross_fold_summary(reports, [f.unlock for f in folds], targets),
        grid=variant_grid(reports, grid_variants), variants=grid_variants, holdout_years=holdout_years,
        rate_per_pair_year=rate_per_pair_year,
        g5=(g5_arithmetic(rate_per_pair_year, holdout_years, n_folds=len(reports)) if has_holdout
            else pd.DataFrame()),
        projection=trade_projection(reports, grid_variants, holdout_years=holdout_years,
                                    rate_per_pair_year=rate_per_pair_year),
        admitted=admitted_pairs_table(reports, grid_variants),
    )


def verify_grid(snapshot: DailySnapshot, diagnostics: ScannerDiagnostics,
                universe: Sequence[UniverseMember]) -> list[str]:
    """Re-run the full scanner for every grid variant and fold; returns mismatches (empty = exact)."""
    mismatches: list[str] = []
    for name, changes in diagnostics.variants.items():
        for fold in diagnostics.folds:
            rules = variant_rules(diagnostics.rules, changes)
            start, end = fold.report.window
            full = sorted(scan_window(snapshot, start, end, universe=universe, rules=rules).selected)
            fast = selected_pairs(fold.report, rules)
            if full != fast:
                mismatches.append(f"{name} / {fold.year}: Scanner {full} ≠ Nachrechnung {fast}")
    return mismatches


def run_diagnostics(snapshot: DailySnapshot, *, universe: Sequence[UniverseMember] = DAILY_RESEARCH_UNIVERSE,
                    rules: SelectionRules | None = None, top: int = 5, targets: Sequence[int] = (3, 4, 5),
                    verify: bool = False, simulate: bool = False,
                    variants: Mapping[str, Mapping[str, float]] | None = None,
                    rate_per_pair_year: float = REPORTED_TRADES_PER_PAIR_YEAR,
                    engine: EngineConfig | None = None) -> ScannerDiagnostics:
    """Scan the three inner train windows with ``rules`` (default: spec v2 = baseline of #7) and diagnose.

    With ``simulate`` the inner walk-forward trade count per variant (``engine``, default ``INNER_WF_ENGINE`` =
    entry 2.4) and the train-only toxicity screen of newly admitted pairs are added.

    Raises:
        HoldoutAccessError: if a fold window reaches into the holdout (cannot happen for the inner folds).
    """
    rules = rules or SCANNER_SPEC_V2_RULES
    reports = [scan_window(snapshot, start, end, universe=universe, rules=rules) for start, end in inner_fold_windows()[:3]]
    holdout_years = holdout_length_years(snapshot)
    result = diagnose(reports, top=top, targets=targets, variants=variants, holdout_years=holdout_years,
                      rate_per_pair_year=rate_per_pair_year)
    if verify:
        result.verification = verify_grid(snapshot, result, universe)
    if simulate:
        result.simulation, result.trades_per_pair = simulate_trade_counts(
            snapshot, reports, result.variants, holdout_years=holdout_years, engine=engine)
        result.is_screen = is_screen(snapshot, reports, result.variants, engine=engine)
    result.sleeves = sleeve_counts(reports, result.variants, universe, result.trades_per_pair)
    return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _p_text(value: float) -> str:
    """p-value with 4 decimals, scientific below 1e-4 (tiny p-values must not print as 0.0)."""
    if not math.isfinite(value):
        return "n/a"
    return f"{value:.4f}" if value >= 1e-4 else f"{value:.1e}"


def _near_miss_view(frame: pd.DataFrame) -> pd.DataFrame:
    view = frame.drop(columns=["n_stufen"]).copy()
    for column in ("EG_p_A|B", "EG_p_B|A", "EG_p", "BH_p"):
        view[column] = [_p_text(_num(v)) for v in view[column]]
    for column, digits in (("β", 3), ("β_dev", 3), ("t½_d", 1), ("ratio", 2), ("IS_trades/J", 2), ("abstand", 3)):
        view[column] = pd.to_numeric(view[column], errors="coerce").round(digits)
    view["β_sub"] = [", ".join(f"{b:.2f}" for b in s) if isinstance(s, (list, tuple)) else "" for s in view["β_sub"]]
    return view


def print_diagnostics(result: ScannerDiagnostics) -> None:
    """Human-readable report."""
    rules = result.rules
    print("\n" + LINE)
    print(f"🩺 SCANNER-DIAGNOSE (innere Folds) | {spec_label(rules)}")
    print(f"Testraum: {'innerhalb der Gruppen' if rules.within_group_only else 'gruppenübergreifend'} | EG "
          f"{rules.eg_pvalue_mode} | q = {rules.fdr_q} | β ∈ ({rules.beta_min}, {rules.beta_max}) | β-Stab. "
          f"≤ {rules.max_beta_rel_dev:.0%} | t½ ∈ [{rules.half_life_min_days:g}, {rules.half_life_max_days:g}] d")
    print("Hinweis: Diagnose, kein Trial. Jede daraus gewählte Schwelle ist eine Regeländerung nach Ergebnis-Sicht "
          "(DOCUMENTATION.md §4d).")
    for fold in result.folds:
        start, end = fold.report.window
        tested = int((fold.report.pairs["n_obs"] >= rules.min_pair_observations).sum()) if not fold.report.pairs.empty else 0
        print("\n" + LINE)
        print(f"📅 Fold {fold.year} | Train {start.date()} → {end.date()} | m = {tested} getestete Paare | "
              f"ausgewählt ({len(fold.selected)}): {', '.join(fold.selected) or '-'}")
        print(f"\n🎯 Knapp gescheitert (Top {len(fold.near_misses)}; abstand = Summe der relativen Lücken)")
        print(_near_miss_view(fold.near_misses).to_string(index=False) if not fold.near_misses.empty else "  (keine)")
        print(f"\n🔓 Freischaltung je Einzelschwelle (Ziel {', '.join(map(str, result.targets))} Paare, Rest fix)")
        print(fold.unlock.to_string(index=False) if not fold.unlock.empty else "  (keine)")
    print("\n" + LINE)
    print("🧭 Eine Schwelle für alle Folds (lockerster Fold-Wert; Paare je Fold exakt nachgerechnet)")
    print(result.summary.to_string(index=False) if not result.summary.empty else "  (Ziel mit keiner Einzelschwelle "
                                                                                 "in allen Folds erreichbar)")
    print("\n🧪 Vorab definierte Varianten (Paare je Fold, stabil = in allen Folds ausgewählt)")
    print(result.grid.to_string(index=False))
    if result.verification is not None:
        print("\n✅ Verifikation: volle Scanner-Läufe = Nachrechnung" if not result.verification
              else "\n❌ Verifikation fehlgeschlagen:\n  " + "\n  ".join(result.verification))
    _print_trade_sections(result)
    print(LINE)


def _print_trade_sections(result: ScannerDiagnostics) -> None:
    """G5 arithmetic, trade projection, admitted pairs and (with ``--simulate``) trade counts and IS screen."""
    thresholds = GateThresholds()
    rate = result.rate_per_pair_year
    print("\n" + LINE)
    print(f"📐 G5-Arithmetik (keine Daten): ≥ {thresholds.g5_min_trades} Trades in {len(result.folds)} Jahren und "
          f"≥ {thresholds.g5_min_projected_holdout_trades:.0f} erwartete Holdout-Trades "
          f"(Holdout {result.holdout_years:.2f} J.) bei {rate:g} Trades je Paar-Jahr")
    if result.g5.empty:
        print("  (Holdout-Länge 0 oder unbekannt: Snapshot endet vor dem Holdout)")
    else:
        need = required_pairs_per_fold(rate, result.holdout_years, n_folds=len(result.folds))
        print(f"  nötig: {need:.2f} Paare je Fold (≥ {math.ceil(need - 1e-9)} bei gleicher Zahl in allen Folds); "
              "nötige_rate = Trades je Paar-Jahr, die k Paare für G5 bräuchten")
        print(result.g5.to_string(index=False))
    print("\n📈 Trade-Projektion je Variante (nur Train-Statistiken; N_rate = Paar-Jahre × Rate, N_IS = Σ IS-Round-"
          "Trips/Jahr bei Z 2.4, optimistisch)")
    print(result.projection.to_string(index=False) if not result.projection.empty else "  (keine)")
    print("\n🆕 Neu zugelassene / verdrängte Paare je Variante (basis = Stufe, an der das Paar in der Basis scheitert)")
    admitted = result.admitted.copy()
    if admitted.empty:
        print("  (keine)")
    else:
        admitted["BH_p"] = [_p_text(_num(v)) for v in admitted["BH_p"]]
        for column, digits in (("β", 3), ("β_dev", 3), ("t½_d", 1), ("ratio", 2), ("IS_trades/J", 2)):
            admitted[column] = pd.to_numeric(admitted[column], errors="coerce").round(digits)
        print(admitted.to_string(index=False))
    if result.simulation is not None:
        print("\n🎲 Simulierte Trade-Anzahl im inneren WF je Variante (nur Anzahl - kein PnL, keine Sharpe; "
              "Portfolio-Regeln wie inner_walk_forward)")
        print(result.simulation.to_string(index=False))
    if not result.sleeves.empty:
        print("\n💱 Je Währungs-Sleeve (Paare je Fold" + (", simulierte Trades N_sim" if "N_sim" in result.sleeves
                                                         else "") + "; BH und Stufe-0-Kalender je Sleeve)")
        print(result.sleeves.to_string(index=False))
    if result.is_screen is not None:
        print(f"\n🧫 Train-only-Screen neu zugelassener Paare (eigenes Train-Fenster, Entry 2.4, volle Kosten; "
              f"toxisch = IS netto ≤ 0 oder Hard-Stop-Anteil ≥ {IS_TOXIC_MAX_HARD_STOP_SHARE:.0%})")
        print(result.is_screen.to_string(index=False) if not result.is_screen.empty else "  (keine neuen Paare)")


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records", force_ascii=False)) if not frame.empty else []


def to_json_dict(result: ScannerDiagnostics) -> dict[str, Any]:
    """JSON-serialisable diagnostics (NaN → null)."""
    return {
        "spec_version": spec_label(result.rules), "rules": asdict(result.rules), "targets": list(result.targets),
        "variants": result.variants,
        "folds": [{"year": f.year, "train_window": [str(f.report.window[0].date()), str(f.report.window[1].date())],
                   "selected": f.selected, "near_misses": _records(f.near_misses), "unlock": _records(f.unlock)}
                  for f in result.folds],
        "summary": _records(result.summary), "grid": _records(result.grid), "verification": result.verification,
        "holdout_years": result.holdout_years if math.isfinite(result.holdout_years) else None,
        "rate_per_pair_year": result.rate_per_pair_year, "g5_arithmetic": _records(result.g5),
        "trade_projection": _records(result.projection), "admitted_pairs": _records(result.admitted),
        "simulation": None if result.simulation is None else _records(result.simulation),
        "trades_per_pair": result.trades_per_pair,
        "is_screen": None if result.is_screen is None else _records(result.is_screen),
        "sleeve_counts": _records(result.sleeves),
    }


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"muss ≥ 1 sein, erhalten {value}")
    return number


SPEC_BASELINES: Final[dict[str, SelectionRules]] = {"v2": SCANNER_SPEC_V2_RULES, "v3.1": SelectionRules()}


def _positive_float(value: str) -> float:
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise argparse.ArgumentTypeError(f"muss > 0 sein, erhalten {value}")
    return number


def diagnostics_filename(rules: SelectionRules) -> str:
    """JSON name: v2 keeps the #7 name, every other baseline carries its spec tag (v3.1 has the same q as v2)."""
    variant = f"{'within' if rules.within_group_only else 'cross'}_{rules.eg_pvalue_mode}_q{rules.fdr_q:g}"
    tag = next((f"{name}_" for name, spec in SPEC_BASELINES.items() if spec == rules and name != "v2"), "")
    return f"scanner_diagnostics_{tag}{variant}.json"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (default: spec v2 = baseline of diagnostics #7; ``--spec v3.1`` = diagnostics #10)."""
    parser = argparse.ArgumentParser(description="Near-miss diagnostics of the daily scanner (dev window only).")
    parser.add_argument("--snapshot", type=Path, default=None, help="Snapshot-Verzeichnis (Default: neuester)")
    parser.add_argument("--spec", choices=tuple(SPEC_BASELINES), default="v2",
                        help="Basis-Spezifikation: v2 (#7, Default) oder v3.1 (#10, eigenes Varianten-Grid)")
    parser.add_argument("--top", type=_positive_int, default=5, help="Knapp gescheiterte Paare je Fold (Default 5)")
    parser.add_argument("--targets", type=_positive_int, nargs="+", default=[3, 4, 5],
                        help="Ziel-Paarzahlen je Fold für die Freischalt-Analyse (Default 3 4 5)")
    parser.add_argument("--verify", action="store_true", help="Varianten zusätzlich mit vollen Scanner-Läufen prüfen")
    parser.add_argument("--simulate", action="store_true",
                        help="Trade-Anzahl je Variante im inneren WF (Entry 2.4, nur Anzahl) + Train-only-Screen")
    parser.add_argument("--rate", type=_positive_float, default=REPORTED_TRADES_PER_PAIR_YEAR,
                        help=f"Trades je Paar-Jahr für G5-Arithmetik/Projektion (Default {REPORTED_TRADES_PER_PAIR_YEAR:g})")
    parser.add_argument("--save", action="store_true", help="Diagnose als JSON im Snapshot-Verzeichnis ablegen")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        snapshot = load_snapshot(args.snapshot or latest_snapshot_dir())
    except SnapshotIntegrityError as exc:
        logger.error("❌ %s", exc)
        return 3
    try:
        result = run_diagnostics(snapshot, rules=SPEC_BASELINES[args.spec], top=args.top, targets=args.targets,
                                 verify=args.verify, simulate=args.simulate, rate_per_pair_year=args.rate)
    except (HoldoutAccessError, ValueError) as exc:
        logger.error("🛑 %s", exc)
        return 2
    print_diagnostics(result)
    if args.save:
        path = snapshot.directory / diagnostics_filename(result.rules)
        path.write_text(json.dumps(to_json_dict(result), indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("💾 Diagnose gespeichert: %s", path)
    return 4 if result.verification else 0


if __name__ == "__main__":
    sys.exit(main())
