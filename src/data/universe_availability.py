"""Data-availability check for universe extension candidates (rule change #11, path B).

Applies :data:`src.data.daily_universe.INCLUSION_RULE` - the stage-0 criteria of the
frozen scanner - to candidate tickers **before** they may enter the research
universe:

* the Yahoo download is requested for 2014-01-01 → 2019-12-31 only (``end`` =
  2020-01-01, exclusive), so no holdout bar is ever fetched;
* per ticker: Yahoo's quote currency vs. the declared unit, first live bar, coverage
  of the sleeve calendar (days on which ≥ 50 % of the same-currency candidates
  printed), median daily traded value in EUR (quote unit and conservative
  ``STAGE0_FX_TO_EUR`` conversion);
* no price level, return, correlation or pair statistic is computed or shown - the
  check cannot inform a choice by outcome.

Adding a checked name to ``DAILY_RESEARCH_UNIVERSE`` is a separate rule change,
committed before the first scan of that name (#12: the US sleeve). The default list
stays the 44 names of #11: UK sleeve + US sleeve (#12) + remaining ``EXTENSION_CANDIDATES``.

Usage (research container)::

    python3 -m src.data.universe_availability                 # UK sleeve + US sleeve + EXTENSION_CANDIDATES
    python3 -m src.data.universe_availability --save          # + JSON data/universe_availability_<date>.json
    python3 -m src.data.universe_availability --tickers NG.L SSE.L
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import pandas as pd

from src.config import DATA_DIR
from src.data.daily_fetcher import HistoryFetcher, _yahoo_history, download_histories
from src.data.daily_fetcher import sleeve_calendars as _sleeve_calendars
from src.data.daily_universe import (
    DEV_END, DEV_START, DOWNLOAD_START, EXTENSION_CANDIDATES, INCLUSION_RULE, UK_UTILITY_UNIVERSE,
    US_UTILITY_UNIVERSE, UniverseMember,
)

logger = logging.getLogger(__name__)

AVAILABILITY_END_EXCLUSIVE: Final[str] = "2020-01-01"     # = DEV_END + 1 day; the holdout is never requested
MAX_START_LAG_DAYS: Final[int] = 10                        # scanner SelectionRules.max_start_lag_days
MIN_COVERAGE: Final[float] = 0.95                          # scanner SelectionRules.min_coverage
MIN_MEDIAN_TRADED_VALUE_EUR: Final[float] = 2e6            # scanner SelectionRules.min_median_traded_value_eur
DEFAULT_CANDIDATES: Final[tuple[UniverseMember, ...]] = UK_UTILITY_UNIVERSE + US_UTILITY_UNIVERSE + EXTENSION_CANDIDATES
REPORT_COLUMNS: Final[tuple[str, ...]] = (
    "ticker", "name", "currency", "group", "quote_expected", "quote_reported", "first_live", "coverage_%",
    "median_value_m_eur", "eligible", "reason",
)


def _live_mask(history: pd.DataFrame) -> pd.Series:
    """Real prints inside the dev window (close > 0 and volume > 0)."""
    window = history.loc[(history.index >= DEV_START) & (history.index <= DEV_END)]
    return ((window["close"] > 0) & (window["volume"] > 0)).rename("live")


def sleeve_calendars(live: dict[str, pd.Series], members: Sequence[UniverseMember]) -> dict[str, pd.DatetimeIndex]:
    """Per currency: dates on which ≥ ``CALENDAR_QUORUM`` of the downloaded candidates printed a live bar.

    Same definition as the scanner's stage-0 calendar (:func:`src.data.daily_fetcher.sleeve_calendars`, #12).
    """
    sleeve_of = {m.ticker: m.currency for m in members}
    calendars = _sleeve_calendars({t: mask for t, mask in live.items() if t in sleeve_of}, sleeve_of)
    return {currency: calendars.get(currency, pd.DatetimeIndex([])) for currency in dict.fromkeys(sleeve_of.values())}


def evaluate_availability(histories: dict[str, pd.DataFrame], failures: dict[str, str],
                          members: Sequence[UniverseMember]) -> pd.DataFrame:
    """Stage-0 verdict per candidate from normalised histories (dev window only).

    Raises:
        ValueError: if a history contains a bar after ``DEV_END`` (holdout guard).
    """
    for ticker, history in histories.items():
        if len(history) and history.index.max() > DEV_END:
            raise ValueError(f"{ticker}: Daten nach DEV_END {DEV_END.date()} - Holdout darf nicht geladen werden.")
    live = {t: _live_mask(h) for t, h in histories.items()}
    calendars = sleeve_calendars(live, members)
    rows: list[dict[str, Any]] = []
    for member in members:
        row: dict[str, Any] = {"ticker": member.ticker, "name": member.name, "currency": member.currency,
                               "group": member.group, "quote_expected": member.quote_currency,
                               "quote_reported": None, "first_live": None, "coverage_%": None,
                               "median_value_m_eur": None, "eligible": False, "reason": ""}
        if member.ticker not in histories:
            row["reason"] = f"kein Download: {failures.get(member.ticker, 'unbekannt')}"
            rows.append(row)
            continue
        history = histories[member.ticker]
        mask = live[member.ticker]
        row["quote_reported"] = history.attrs.get("currency")
        reasons: list[str] = []
        if row["quote_reported"] and row["quote_reported"] != member.quote_currency:
            reasons.append(f"Quote-Währung {row['quote_reported']} ≠ {member.quote_currency}")
        if not mask.any():
            row["reason"] = "keine Handelstage 2014-2019"
            rows.append(row)
            continue
        first = mask.index[mask.to_numpy()][0]
        row["first_live"] = str(first.date())
        if first > DEV_START + pd.Timedelta(days=MAX_START_LAG_DAYS):
            reasons.append(f"Historie erst ab {row['first_live']}")
        calendar = calendars.get(member.currency, pd.DatetimeIndex([]))
        coverage = float(mask.reindex(calendar, fill_value=False).mean()) if len(calendar) else 0.0
        row["coverage_%"] = round(100 * coverage, 2)
        if coverage < MIN_COVERAGE:
            reasons.append(f"Abdeckung {coverage:.1%} < {MIN_COVERAGE:.0%}")
        window = history.loc[mask.index]
        value_eur = (window["close"] * window["volume"])[mask] * member.traded_value_to_eur
        median_value = float(value_eur.median()) if not value_eur.empty else 0.0
        row["median_value_m_eur"] = round(median_value / 1e6, 2)
        if not median_value >= MIN_MEDIAN_TRADED_VALUE_EUR:
            reasons.append(f"Median-Umsatz < {MIN_MEDIAN_TRADED_VALUE_EUR / 1e6:.1f} Mio. EUR")
        row["eligible"] = not reasons
        row["reason"] = "; ".join(reasons)
        rows.append(row)
    return pd.DataFrame(rows, columns=list(REPORT_COLUMNS))


def check_availability(members: Sequence[UniverseMember] = DEFAULT_CANDIDATES, *,
                       fetcher: HistoryFetcher = _yahoo_history, retries: int = 3,
                       pause_seconds: float = 2.0) -> pd.DataFrame:
    """Download the dev window of every candidate and apply the inclusion rule."""
    histories, failures = download_histories([m.ticker for m in members], DOWNLOAD_START, AVAILABILITY_END_EXCLUSIVE,
                                             fetcher=fetcher, retries=retries, pause_seconds=pause_seconds)
    # a provider that ignores ``end`` must not leak holdout bars into the check
    histories = {t: h.loc[h.index <= DEV_END] for t, h in histories.items()}
    return evaluate_availability(histories, failures, members)


def summary_by_sleeve(report: pd.DataFrame) -> pd.DataFrame:
    """Eligible names per currency and group, plus the within-sleeve pair count they would allow."""
    if report.empty:
        return pd.DataFrame(columns=["currency", "group", "candidates", "eligible", "within_group_pairs"])
    out = report.groupby(["currency", "group"], sort=False).agg(candidates=("ticker", "size"),
                                                                 eligible=("eligible", "sum")).reset_index()
    out["within_group_pairs"] = out["eligible"] * (out["eligible"] - 1) // 2
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Stage-0 data availability of universe candidates (dev window only).")
    parser.add_argument("--tickers", nargs="+", default=None, help="Teilmenge der Kandidaten (Default: alle)")
    parser.add_argument("--save", action="store_true", help="JSON unter data/universe_availability_<Datum>.json")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    members = [m for m in DEFAULT_CANDIDATES if args.tickers is None or m.ticker in set(args.tickers)]
    unknown = sorted(set(args.tickers or []) - {m.ticker for m in members})
    if unknown:
        logger.error("❌ Nicht vorregistriert (daily_universe.EXTENSION_CANDIDATES / UK_ / US_UTILITY_UNIVERSE): %s",
                     unknown)
        return 2
    report = check_availability(members, retries=args.retries)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 118)
    print(f"📋 DATENVERFÜGBARKEIT 2014-2019 (Inklusionsregel): {INCLUSION_RULE}")
    print("=" * 118)
    print(report.to_string(index=False))
    print("\n📦 Zulässige Titel je Sleeve/Gruppe")
    print(summary_by_sleeve(report).to_string(index=False))
    if args.save:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        path = DATA_DIR / f"universe_availability_{stamp}.json"
        payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "window": [str(DEV_START.date()), str(DEV_END.date())], "inclusion_rule": INCLUSION_RULE,
                   "candidates": json.loads(report.to_json(orient="records", force_ascii=False))}
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("💾 %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
