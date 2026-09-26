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

Exactness: BH-adjusted p-values do not depend on q (reject ⇔ p_BH ≤ q), and stages
1 and 3-7 only compare stored statistics with thresholds, so threshold-only changes
are re-evaluated exactly with the scanner's own stage functions. ``--verify``
re-runs the full scanner for every grid variant as a cross-check. Changes of the
test space, EG mode, liquidity rule or sub-window count alter the statistics (or the
BH family) and are refused.

Every threshold chosen from this output is a rule change after looking at dev
results and has to be logged in DOCUMENTATION.md §4d. Nothing here reads the holdout.

Usage (research container)::

    python3 -m src.analysis.scanner_diagnostics --save [--verify] [--top 5] [--targets 3 4 5]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Final

import pandas as pd

from src.analysis.daily_scanner import (  # stage functions reused on purpose: identical verdict logic
    SCANNER_SPEC_V2_RULES, SCANNER_SPEC_V2_VERSION, SCANNER_SPEC_V3_RULES, SCANNER_SPEC_V3_VERSION,
    SCANNER_SPEC_VERSION, SELECTED, STAGE_BETA, STAGE_CONCENTRATION, STAGE_COST, STAGE_DATA, STAGE_EG, STAGE_FDR,
    STAGE_HALF_LIFE, STAGE_STABILITY, HoldoutAccessError, ScanReport, SelectionRules, _apply_concentration,
    _first_failure, inner_fold_windows, scan_window,
)
from src.data.daily_fetcher import DailySnapshot, SnapshotIntegrityError, latest_snapshot_dir, load_snapshot
from src.data.daily_universe import EU_UTILITY_UNIVERSE, UniverseMember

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
    """Diagnostics over all inner folds."""

    rules: SelectionRules
    targets: tuple[int, ...]
    folds: list[FoldDiagnostics]
    summary: pd.DataFrame
    grid: pd.DataFrame
    verification: list[str] | None = None


def diagnose(reports: Sequence[ScanReport], *, top: int = 5, targets: Sequence[int] = (3, 4, 5)) -> ScannerDiagnostics:
    """Near misses, unlock thresholds, cross-fold summary and variant grid from existing scan reports.

    Raises:
        ValueError: if the reports were produced with different rules.
    """
    if not reports:
        raise ValueError("Keine Scan-Reports übergeben.")
    if any(r.rules != reports[0].rules for r in reports):
        raise ValueError("Alle Folds müssen mit denselben Regeln gescannt sein.")
    targets = tuple(sorted(set(int(k) for k in targets)))
    folds = [FoldDiagnostics(year=fold_year(r), report=r, selected=selected_pairs(r, r.rules),
                             near_misses=near_miss_table(r, top), unlock=unlock_table(r, targets)) for r in reports]
    return ScannerDiagnostics(rules=reports[0].rules, targets=targets, folds=folds,
                              summary=cross_fold_summary(reports, [f.unlock for f in folds], targets),
                              grid=variant_grid(reports))


def verify_grid(snapshot: DailySnapshot, diagnostics: ScannerDiagnostics,
                universe: Sequence[UniverseMember]) -> list[str]:
    """Re-run the full scanner for every grid variant and fold; returns mismatches (empty = exact)."""
    mismatches: list[str] = []
    for name, changes in DIAGNOSTIC_VARIANTS.items():
        for fold in diagnostics.folds:
            rules = variant_rules(diagnostics.rules, changes)
            start, end = fold.report.window
            full = sorted(scan_window(snapshot, start, end, universe=universe, rules=rules).selected)
            fast = selected_pairs(fold.report, rules)
            if full != fast:
                mismatches.append(f"{name} / {fold.year}: Scanner {full} ≠ Nachrechnung {fast}")
    return mismatches


def run_diagnostics(snapshot: DailySnapshot, *, universe: Sequence[UniverseMember] = EU_UTILITY_UNIVERSE,
                    rules: SelectionRules | None = None, top: int = 5, targets: Sequence[int] = (3, 4, 5),
                    verify: bool = False) -> ScannerDiagnostics:
    """Scan the three inner train windows with ``rules`` (default: spec v2 = baseline of #7) and diagnose.

    Raises:
        HoldoutAccessError: if a fold window reaches into the holdout (cannot happen for the inner folds).
    """
    rules = rules or SCANNER_SPEC_V2_RULES
    reports = [scan_window(snapshot, start, end, universe=universe, rules=rules) for start, end in inner_fold_windows()[:3]]
    result = diagnose(reports, top=top, targets=targets)
    if verify:
        result.verification = verify_grid(snapshot, result, universe)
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
    print(LINE)


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records", force_ascii=False)) if not frame.empty else []


def to_json_dict(result: ScannerDiagnostics) -> dict[str, Any]:
    """JSON-serialisable diagnostics (NaN → null)."""
    return {
        "spec_version": spec_label(result.rules), "rules": asdict(result.rules), "targets": list(result.targets),
        "variants": DIAGNOSTIC_VARIANTS,
        "folds": [{"year": f.year, "train_window": [str(f.report.window[0].date()), str(f.report.window[1].date())],
                   "selected": f.selected, "near_misses": _records(f.near_misses), "unlock": _records(f.unlock)}
                  for f in result.folds],
        "summary": _records(result.summary), "grid": _records(result.grid), "verification": result.verification,
    }


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"muss ≥ 1 sein, erhalten {value}")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point (spec v2 = baseline of diagnostics #7, within-group, three inner folds)."""
    parser = argparse.ArgumentParser(description="Near-miss diagnostics of the daily scanner (dev window only).")
    parser.add_argument("--snapshot", type=Path, default=None, help="Snapshot-Verzeichnis (Default: neuester)")
    parser.add_argument("--top", type=_positive_int, default=5, help="Knapp gescheiterte Paare je Fold (Default 5)")
    parser.add_argument("--targets", type=_positive_int, nargs="+", default=[3, 4, 5],
                        help="Ziel-Paarzahlen je Fold für die Freischalt-Analyse (Default 3 4 5)")
    parser.add_argument("--verify", action="store_true", help="Varianten zusätzlich mit vollen Scanner-Läufen prüfen")
    parser.add_argument("--save", action="store_true", help="Diagnose als JSON im Snapshot-Verzeichnis ablegen")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        snapshot = load_snapshot(args.snapshot or latest_snapshot_dir())
    except SnapshotIntegrityError as exc:
        logger.error("❌ %s", exc)
        return 3
    try:
        result = run_diagnostics(snapshot, top=args.top, targets=args.targets, verify=args.verify)
    except (HoldoutAccessError, ValueError) as exc:
        logger.error("🛑 %s", exc)
        return 2
    print_diagnostics(result)
    if args.save:
        rules = result.rules
        variant = f"{'within' if rules.within_group_only else 'cross'}_{rules.eg_pvalue_mode}_q{rules.fdr_q:g}"
        path = snapshot.directory / f"scanner_diagnostics_{variant}.json"
        path.write_text(json.dumps(to_json_dict(result), indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("💾 Diagnose gespeichert: %s", path)
    return 4 if result.verification else 0


if __name__ == "__main__":
    sys.exit(main())
