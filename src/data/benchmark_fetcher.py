"""Daily EUR benchmarks for excess returns: STOXX Europe 600 (market) and STOXX Europe 600 Utilities (sector).

Built on ``feature/fundamental-power-signals`` for the ML feature store (Modul A, DOCUMENTATION.md §4l). The daily
snapshot (``data/daily``) holds single names only; the task target "excess return over SXXP / sector index" needs
index series. Research data only.

Registered series (checked live 2026-09-29; Yahoo has no ``^SX6P``)
-------------------------------------------------------------------
==========  ==========================================================  ======  =========================================
ticker      instrument                                                  role    use
==========  ==========================================================  ======  =========================================
``EXH9.DE`` iShares STOXX Europe 600 Utilities UCITS ETF (DE), Xetra    sector  primary benchmark: tradeable, total return
``EXSA.DE`` iShares STOXX Europe 600 UCITS ETF (DE), Xetra              market  secondary benchmark (SXXP), total return
``^STOXX``  STOXX Europe 600 price index                                check   verification of ``EXSA.DE`` only
==========  ==========================================================  ======  =========================================

The ETFs are the tradeable hedge of a long-stock / short-benchmark position and close in the Xetra closing auction
(17:30 CET/CEST) like every venue of the EUR sleeve. They distribute dividends: the download goes through the daily
snapshot pipeline (``daily_fetcher.download_histories`` → ``adjust_history``: split detection, exact total-return
factor C_t / (C_t + D_t)), so benchmark returns are total returns like the stock returns. The index ``^STOXX`` is a
price index (no dividends) and never enters a return - it only checks that ``EXSA.DE`` tracks SXXP (daily return
correlation, soft threshold 0.95).

Storage: ``data/fundamental/benchmarks/benchmarks_daily.parquet`` (long, adjusted) and ``benchmarks_raw.parquet``
(as delivered) - gitignored - plus a versioned ``manifest.json`` (SHA-256 + content hash, request, currency per series,
cross-check, library versions). Yahoo rewrites history; the stored files are the vintage.

Usage::

    python3 -m src.data.benchmark_fetcher            # download → parquet + manifest
    python3 -m src.data.benchmark_fetcher --verify   # checksums, offline
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.data.daily_fetcher import PRICE_FIELDS, adjust_history, content_sha256, download_histories

logger = logging.getLogger(__name__)

BENCHMARK_DIR: Final[Path] = DATA_DIR / "fundamental" / "benchmarks"
ADJUSTED_FILE: Final[str] = "benchmarks_daily.parquet"
RAW_FILE: Final[str] = "benchmarks_raw.parquet"
MANIFEST_NAME: Final[str] = "manifest.json"
DEFAULT_FIRST_DAY: Final[str] = "2014-01-01"
DEFAULT_LAST_DAY: Final[str] = "2026-09-25"
TRACKING_MIN_CORR: Final[float] = 0.95
ROLE_SECTOR: Final[str] = "sector"
ROLE_MARKET: Final[str] = "market"
ROLE_CHECK: Final[str] = "check"


class BenchmarkDataError(ValueError):
    """A benchmark series violates the data contract."""


@dataclass(frozen=True, slots=True)
class Benchmark:
    """Registered benchmark series."""

    ticker: str
    role: str
    currency: str
    description: str


BENCHMARKS: Final[tuple[Benchmark, ...]] = (
    Benchmark("EXH9.DE", ROLE_SECTOR, "EUR", "iShares STOXX Europe 600 Utilities UCITS ETF (DE), Xetra"),
    Benchmark("EXSA.DE", ROLE_MARKET, "EUR", "iShares STOXX Europe 600 UCITS ETF (DE), Xetra"),
    Benchmark("^STOXX", ROLE_CHECK, "EUR", "STOXX Europe 600 price index (verification only)"),
)
TICKER_OF_ROLE: Final[dict[str, str]] = {b.role: b.ticker for b in BENCHMARKS}

HistoryFetcher = Callable[[str, str, "str | None"], pd.DataFrame]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _save_parquet(frame: pd.DataFrame, path: Path) -> str:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    data = buffer.getvalue()
    _atomic_write_bytes(path, data)
    return _sha256_bytes(data)


def build_tables(histories: Mapping[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Raw and adjusted long tables plus the per-series report.

    Raises:
        BenchmarkDataError: a registered series is missing or quoted in another currency.
    """
    raw_rows, adj_rows, report = [], [], {}
    for bench in BENCHMARKS:
        if bench.ticker not in histories:
            raise BenchmarkDataError(f"{bench.ticker}: keine Historie.")
        history = histories[bench.ticker]
        currency = history.attrs.get("currency")
        if currency != bench.currency:
            raise BenchmarkDataError(f"{bench.ticker}: Währung {currency!r} statt {bench.currency!r}.")
        adjusted = adjust_history(history)
        frame = adjusted.frame.copy()
        if bench.role == ROLE_CHECK:     # an index has no volume: live = positive close
            frame["live"] = history["close"] > 0
        raw = history.reset_index().assign(ticker=bench.ticker)
        adj = frame.reset_index().assign(ticker=bench.ticker, close_raw=history["close"].to_numpy(),
                                         dividends=history["dividends"].to_numpy())
        raw_rows.append(raw)
        adj_rows.append(adj)
        report[bench.ticker] = {
            "role": bench.role, "currency": currency, "rows": int(len(frame)), "live_days": int(frame["live"].sum()),
            "first": str(frame.index.min().date()), "last": str(frame.index.max().date()),
            "dividend_events": adjusted.dividend_events[:40], "split_events": adjusted.split_events,
        }
    raw_long = pd.concat(raw_rows, ignore_index=True)
    adj_long = pd.concat(adj_rows, ignore_index=True)
    return raw_long, adj_long, report


def tracking_check(adjusted: pd.DataFrame) -> dict[str, Any]:
    """Daily return correlation of the market ETF (total return) with the SXXP price index on common live days."""
    wide = adjusted[adjusted["live"]].pivot(index="date", columns="ticker", values="close").sort_index()
    etf, index = TICKER_OF_ROLE[ROLE_MARKET], TICKER_OF_ROLE[ROLE_CHECK]
    both = wide[[etf, index]].dropna()
    returns = both.pct_change().dropna()
    corr = float(returns[etf].corr(returns[index]))
    years = (both.index[-1] - both.index[0]).days / 365.25
    growth = both.iloc[-1] / both.iloc[0]
    carry = float(growth[etf] ** (1 / years) - growth[index] ** (1 / years))
    return {"corr_daily_returns": round(corr, 4), "common_days": int(len(returns)),
            "annual_tr_minus_pr": round(carry, 4), "ok": bool(corr >= TRACKING_MIN_CORR)}


def fetch_and_store(first_day: str = DEFAULT_FIRST_DAY, last_day: str = DEFAULT_LAST_DAY, *,
                    directory: Path = BENCHMARK_DIR, fetcher: HistoryFetcher | None = None) -> dict[str, Any]:
    """Download (via the snapshot pipeline), adjust, check and store every registered benchmark."""
    end = (pd.Timestamp(last_day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    kwargs: dict[str, Any] = {} if fetcher is None else {"fetcher": fetcher}
    histories, failures = download_histories([b.ticker for b in BENCHMARKS], first_day, end, **kwargs)
    if failures:
        raise BenchmarkDataError(f"Download fehlgeschlagen: {failures}")
    trimmed: dict[str, pd.DataFrame] = {}
    for ticker, history in histories.items():
        currency = history.attrs.get("currency")
        trimmed[ticker] = history.loc[:last_day].copy()
        trimmed[ticker].attrs["currency"] = currency
    histories = trimmed
    raw_long, adj_long, report = build_tables(histories)
    tracking = tracking_check(adj_long)
    if not tracking["ok"]:
        logger.warning("⚠️  %s folgt ^STOXX nur mit Korrelation %.3f", TICKER_OF_ROLE[ROLE_MARKET],
                       tracking["corr_daily_returns"])
    import pyarrow
    import yfinance
    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request": {"first_day": first_day, "last_day": last_day, "interval": "1d", "auto_adjust": False},
        "benchmarks": [{"ticker": b.ticker, "role": b.role, "description": b.description} for b in BENCHMARKS],
        "files": {
            ADJUSTED_FILE: {"sha256": _save_parquet(adj_long, directory / ADJUSTED_FILE),
                            "content_sha256": content_sha256(adj_long)},
            RAW_FILE: {"sha256": _save_parquet(raw_long, directory / RAW_FILE),
                       "content_sha256": content_sha256(raw_long)},
        },
        "report": report,
        "tracking_check": tracking,
        "library_versions": {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__,
                             "yfinance": yfinance.__version__},
    }
    _atomic_write_bytes(directory / MANIFEST_NAME,
                        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def read_manifest(directory: Path = BENCHMARK_DIR) -> dict[str, Any]:
    """Stored manifest (``BenchmarkDataError`` if absent)."""
    path = directory / MANIFEST_NAME
    if not path.exists():
        raise BenchmarkDataError(f"{path} fehlt - `python3 -m src.data.benchmark_fetcher` ausführen.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_benchmarks(directory: Path = BENCHMARK_DIR, *, verify: bool = True) -> pd.DataFrame:
    """Adjusted long table (``date``, ``ticker``, OHLC, ``live`` …), checksum-verified.

    Raises:
        BenchmarkDataError: missing file or checksum / content mismatch.
    """
    manifest = read_manifest(directory)
    path = directory / ADJUSTED_FILE
    if not path.exists():
        raise BenchmarkDataError(f"{path} fehlt.")
    entry = manifest["files"][ADJUSTED_FILE]
    if verify and _sha256_bytes(path.read_bytes()) != entry["sha256"]:
        raise BenchmarkDataError(f"{path}: SHA-256 stimmt nicht mit dem Manifest überein.")
    frame = pd.read_parquet(path)
    if verify and content_sha256(frame) != entry["content_sha256"]:
        raise BenchmarkDataError(f"{path}: Inhalts-Hash weicht ab.")
    missing = {b.ticker for b in BENCHMARKS} - set(frame["ticker"].unique())
    if missing:
        raise BenchmarkDataError(f"Benchmarks fehlen: {sorted(missing)}")
    if not set(PRICE_FIELDS) <= set(frame.columns):
        raise BenchmarkDataError("Preisspalten fehlen.")
    return frame


def benchmark_wide(frame: pd.DataFrame, field: str = "close") -> pd.DataFrame:
    """Date × ticker matrix of one field, only live days (else NaN)."""
    live = frame[frame["live"].astype(bool)]
    wide = live.pivot(index="date", columns="ticker", values=field).sort_index()
    wide.index = pd.DatetimeIndex(wide.index).as_unit("ns").normalize()
    return wide


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STOXX 600 / STOXX 600 Utilities benchmarks (EUR, total return).")
    parser.add_argument("--first-day", default=DEFAULT_FIRST_DAY)
    parser.add_argument("--last-day", default=DEFAULT_LAST_DAY)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--dir", type=Path, default=BENCHMARK_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.verify:
            frame = load_benchmarks(args.dir)
            print(frame.groupby("ticker")["date"].agg(["min", "max", "count"]).to_string())
            return 0
        manifest = fetch_and_store(args.first_day, args.last_day, directory=args.dir)
        print(json.dumps({"tracking_check": manifest["tracking_check"],
                          "rows": {t: r["rows"] for t, r in manifest["report"].items()}}, indent=2))
    except BenchmarkDataError as exc:
        logger.error("❌ %s", exc)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
