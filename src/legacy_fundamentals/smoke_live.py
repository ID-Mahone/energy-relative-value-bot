"""Live plumbing check for the restored legacy fundamental fetchers (network; ENTSO-E needs ``ENTSOE_API_KEY``).

Verifies only that each legacy fetcher still returns data and measures the known data defects it produces live
(fallback constants, mislabelled series, fail-open veto). It never evaluates a strategy - no equity return is
computed - and writes exclusively into a temporary directory (module-level output paths are redirected and restored).

Usage::

    docker compose --profile research run --rm bot-research python3 -m src.legacy_fundamentals.smoke_live \
        [--report /tmp/legacy_smoke.json]

Exit code 0: every fetcher returned data. Exit code 1: at least one check failed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import requests

try:
    from entsoe.exceptions import NoMatchingDataError as _NoMatchingDataError
except ImportError:  # pragma: no cover - older entsoe-py
    class _NoMatchingDataError(Exception):  # type: ignore[no-redef]
        """Placeholder when entsoe-py has no exception module."""

logger = logging.getLogger(__name__)

_EXPECTED_ERRORS: tuple[type[BaseException], ...] = (
    requests.RequestException, _NoMatchingDataError, sqlite3.Error, OSError, ValueError, KeyError, TypeError,
    IndexError, AttributeError, ImportError, RuntimeError,
)
_ZONE = "DE_LU"


@dataclass
class CheckResult:
    """Outcome of one fetcher check."""

    name: str
    ok: bool
    rows: int = 0
    details: dict[str, Any] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)
    error: str = ""


class _ListHandler(logging.Handler):
    """Collects log messages of the legacy modules (e.g. which CO2 ticker answered)."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@contextmanager
def _redirect(module: ModuleType, attribute: str, value: object) -> Iterator[None]:
    """Temporarily replace a module-level name (output directory, class) and restore it afterwards."""
    original = getattr(module, attribute)
    setattr(module, attribute, value)
    try:
        yield
    finally:
        setattr(module, attribute, original)


def _window(days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = pd.Timestamp.now(tz="UTC").floor("h")
    return end - pd.Timedelta(days=days), end


def _span(index: pd.Index) -> dict[str, str]:
    if len(index) == 0:
        return {}
    idx = pd.DatetimeIndex(index)
    return {"first": str(idx.min()), "last": str(idx.max()), "median_step": str(idx.to_series().diff().median())}


# ---------------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------------
def check_entsoe_client(tmp: Path) -> CheckResult:
    """SQLite-cached ENTSO-E fetcher (main@84f7b80): prices, 'residual' load, wind/solar."""
    from src.legacy_fundamentals import entsoe_client

    start, end = _window(3)
    fetcher = entsoe_client.ENTSOEDataFetcher(db_path=tmp / "energy_bot.db")
    if fetcher.client is None:
        return CheckResult("entsoe_client", False, error="ENTSOE_API_KEY missing")
    df = fetcher.fetch_market_data_incremental(start, end, country_code=_ZONE)
    res = CheckResult("entsoe_client", not df.empty, rows=len(df), details=_span(df.index))
    if df.empty:
        res.error = "no rows returned (API failure is swallowed by the legacy code, see log)"
        return res
    wind_fallback = float((df["wind_mw"] == 15000.0).mean())
    solar_fallback = float((df["solar_mw"] == 0.0).mean())
    res.details.update({"wind_mw_fallback_share": wind_fallback, "solar_mw_fallback_share": solar_fallback})
    if wind_fallback == 1.0:
        res.findings.append("wind_mw is the constant fallback 15000 MW in 100 % of rows "
                            "(query_generation_forecast has no wind/solar columns)")
    load_fc = fetcher.client.query_load_forecast(_ZONE, start=start, end=end)
    load_fc = (load_fc.iloc[:, 0] if isinstance(load_fc, pd.DataFrame) else load_fc)
    load_fc.index = pd.to_datetime(load_fc.index, utc=True)
    joined = df["residual_load_mw"].to_frame().join(load_fc.rename("load_forecast"), how="inner")
    if not joined.empty:
        max_diff = float((joined["residual_load_mw"] - joined["load_forecast"]).abs().max())
        res.details["max_abs_diff_residual_vs_total_load_forecast_mw"] = max_diff
        if max_diff < 1e-6:
            res.findings.append("residual_load_mw equals the TOTAL load forecast (A65) - it is not residual load")
    return res


def check_entsoe_client_stash(tmp: Path) -> CheckResult:  # noqa: ARG001 - uniform signature
    """stash@{0} fetcher: day-ahead prices and 'residual' load (actual load - generation forecast)."""
    from src.legacy_fundamentals.entsoe_client_stash import ENTSOEDataFetcher

    start, end = _window(3)
    fetcher = ENTSOEDataFetcher()
    if fetcher.client is None:
        return CheckResult("entsoe_client_stash", False, error="ENTSOE_API_KEY missing")
    prices = fetcher.fetch_day_ahead_prices(start, end, country_code=_ZONE)
    residual = fetcher.fetch_residual_load_data(start, end, country_code=_ZONE)
    ok = prices is not None and not prices.empty and residual is not None and not residual.empty
    res = CheckResult("entsoe_client_stash", ok, rows=0 if prices is None else len(prices))
    if prices is not None:
        res.details["prices"] = _span(prices.index)
    if residual is not None and not residual.empty:
        res.details["residual_load_median_mw"] = float(residual["residual_load"].median())
        res.findings.append("'residual_load' = actual load (realised, A65/A16) - TOTAL generation forecast (A71): "
                            "a load/generation balance mixing realised and forecast data, not load - (wind + solar)")
    if not ok:
        res.error = "prices or residual load missing (errors are swallowed by the legacy code, see log)"
    return res


def check_veto_oracle(tmp: Path) -> CheckResult:  # noqa: ARG001
    """EntsoeRiskOracle heartbeat and veto verdict for a DE/FR pair."""
    from src.legacy_fundamentals.veto_oracle import EntsoeRiskOracle

    oracle = EntsoeRiskOracle()
    heartbeat = oracle.check_api_status()
    verdict = oracle.evaluate_veto("RWE.DE", "ENGI.PA", "BUY_PAIR")
    res = CheckResult("veto_oracle", True, details={"base_url": oracle.base_url, "heartbeat_ok": heartbeat,
                                                     "verdict": verdict})
    if not verdict.get("veto", False):
        res.findings.append(f"veto=False with reason {verdict.get('reason')!r}: the oracle never vetoes "
                            "(stub) and fails open when the API is unavailable")
    if not heartbeat:
        res.findings.append("heartbeat fails against the legacy endpoint")
    return res


def check_weather_client(tmp: Path) -> CheckResult:
    """Open-Meteo archive, single point in central Germany (writes real_weather_data.csv - redirected)."""
    from src.legacy_fundamentals import weather_client

    with _redirect(weather_client, "RAW_DATA_DIR", tmp):
        df = weather_client.WeatherDataFetcher().fetch_weather_history(days=7)
    res = CheckResult("weather_client", not df.empty, rows=len(df), details=_span(pd.DatetimeIndex(df["timestamp"])))
    null_share = float(df[["wind_speed_100m_m_s", "solar_radiation_w_m2"]].isna().any(axis=1).mean())
    res.details["null_row_share"] = null_share
    if null_share > 0:
        res.findings.append(f"{null_share:.0%} of rows are NaN: the archive lags real time by several days, "
                            "the fetcher requests up to today")
    now = pd.Timestamp.now(tz="UTC")
    future = int((pd.DatetimeIndex(df["timestamp"]) > now).sum())
    res.details["rows_after_now"] = future
    if future > 0:
        res.findings.append(f"{future} 'archive' hours lie after the request time: recent days are model/forecast "
                            "fill that is revised later - not point-in-time, unusable as realised history")
    return res


def check_gas_carbon_client(tmp: Path) -> CheckResult:
    """yfinance TTF=F + KRBN (writes real_gas_carbon_prices.csv - redirected)."""
    from src.legacy_fundamentals import gas_carbon_client

    fetcher = gas_carbon_client.MarketDataFetcher()
    with _redirect(gas_carbon_client, "RAW_DATA_DIR", tmp):
        df = fetcher.fetch_market_prices(period="1mo")
    res = CheckResult("gas_carbon_client", not df.empty, rows=len(df),
                      details={"columns": [str(c) for c in df.columns], "carbon_ticker": fetcher.carbon_ticker})
    if "TTF_Gas" in df.columns and not df.empty:
        res.details["last_TTF_Gas"] = float(df["TTF_Gas"].iloc[-1])
        res.details["last_EUA_Carbon"] = float(df["EUA_Carbon"].iloc[-1])
        if (df["TTF_Gas"] == 35.0).all():
            res.findings.append("synthetic fallback 35/65 was served")
    res.findings.append(f"'EUA_Carbon' is {fetcher.carbon_ticker} (KraneShares Global Carbon ETF, USD), not the EUA "
                        "price in EUR/t; daily bars are back-filled")
    return res


def check_co2_fetcher(tmp: Path) -> CheckResult:  # noqa: ARG001
    """EUA candidates CFI.F / ECF=F / KRBN with the ad-hoc '/ 3' normalisation."""
    from src.legacy_fundamentals import co2_fetcher

    handler = _ListHandler()
    co2_fetcher.logger.addHandler(handler)
    previous_level = co2_fetcher.logger.level
    co2_fetcher.logger.setLevel(logging.INFO)
    try:
        df = co2_fetcher.CO2Fetcher().fetch_co2_prices(days_back=10)
    finally:
        co2_fetcher.logger.removeHandler(handler)
        co2_fetcher.logger.setLevel(previous_level)
    res = CheckResult("co2_fetcher", not df.empty, rows=len(df), details=_span(df.index))
    res.details["log"] = handler.messages[-3:]
    if not df.empty:
        res.details["last_co2_price"] = float(df["co2_price"].iloc[-1])
    if any("Normalizing" in m for m in handler.messages):
        res.findings.append("raw quote > 150 was divided by 3 - an arbitrary scaling, not a unit conversion")
    return res


def check_aligned_dataset(tmp: Path) -> CheckResult:
    """5-asset hourly grid on top of the current CachedEntsoeFetcher (cache redirected to tmp)."""
    from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher
    from src.legacy_fundamentals import aligned_dataset

    def _tmp_fetcher() -> CachedEntsoeFetcher:
        return CachedEntsoeFetcher(cache_file=tmp / "entsoe_de_lu_day_ahead.parquet")

    with _redirect(aligned_dataset, "CachedEntsoeFetcher", _tmp_fetcher):
        df = aligned_dataset.AlignedDatasetBuilder(days_back=5).fetch_and_align_1h()
    res = CheckResult("aligned_dataset", not df.empty, rows=len(df), details=_span(df.index))
    res.details["columns"] = [str(c) for c in df.columns]
    if not df.empty and "co2_price" in df.columns and df["co2_price"].nunique() == 1:
        res.findings.append(f"co2_price is constant ({df['co2_price'].iloc[0]:.2f})")
    res.findings.append("grid is ffill().bfill(): leading gaps are filled with future prices (look-ahead)")
    return res


CHECKS: dict[str, Callable[[Path], CheckResult]] = {
    "entsoe_client": check_entsoe_client,
    "entsoe_client_stash": check_entsoe_client_stash,
    "veto_oracle": check_veto_oracle,
    "weather_client": check_weather_client,
    "gas_carbon_client": check_gas_carbon_client,
    "co2_fetcher": check_co2_fetcher,
    "aligned_dataset": check_aligned_dataset,
}


def run(report_path: Path | None = None) -> int:
    """Run every check in an isolated temp dir; print a summary and optionally write a JSON report."""
    results: list[CheckResult] = []
    with tempfile.TemporaryDirectory(prefix="legacy_fundamentals_smoke_") as tmp_dir:
        for name, check in CHECKS.items():
            logger.info("▶ %s", name)
            try:
                results.append(check(Path(tmp_dir)))
            except _EXPECTED_ERRORS as exc:
                logger.error("❌ %s crashed: %s: %s", name, type(exc).__name__, exc)
                results.append(CheckResult(name, False, error=f"{type(exc).__name__}: {exc}"))
    print("\n" + "=" * 100)
    print(" LEGACY FUNDAMENTALS - LIVE SMOKE TEST")
    print("=" * 100)
    for r in results:
        print(f" {'✅' if r.ok else '❌'} {r.name:22s} rows={r.rows:5d} {r.error}")
        for finding in r.findings:
            print(f"      ⚠️  {finding}")
    print("=" * 100)
    if report_path is not None:
        payload = {"generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(), "results": [asdict(r) for r in results]}
        report_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        print(f" report: {report_path}")
    return 0 if all(r.ok for r in results) else 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=None, help="optional JSON report path")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    return run(args.report)


if __name__ == "__main__":
    sys.exit(main())
