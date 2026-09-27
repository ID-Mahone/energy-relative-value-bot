"""Quarantined legacy fundamentals (src/legacy_fundamentals): provenance, isolation, importability, pinned defects.

The restored modules are kept verbatim. These offline tests do not claim the modules are *correct* - they pin how
they behave, so every defect found in the audit (docs/FUNDAMENTAL_AUDIT.md) is an executable fact: fallback
constants, mislabelled series, look-ahead fills, a fail-open stub veto and UTC-day leakage of unpublished auctions.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import sqlite3
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "src" / "legacy_fundamentals"
PROVENANCE: dict[str, Any] = json.loads((PKG_DIR / "PROVENANCE.json").read_text(encoding="utf-8"))
RESTORED: list[str] = [entry["dest"].removesuffix(".py") for entry in PROVENANCE["files"]]
_IDX = pd.date_range("2026-01-05", periods=48, freq="h", tz="UTC")


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """``entsoe_client`` calls ``load_dotenv()`` at import - keep the repository .env out of the test process."""
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)


def _load(name: str) -> ModuleType:
    return importlib.import_module(f"src.legacy_fundamentals.{name}")


# ---------------------------------------------------------------------------------------------------------------------
# Provenance & quarantine
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("entry", PROVENANCE["files"], ids=lambda e: e["dest"])
def test_restored_file_is_verbatim_except_documented_substitutions(entry: dict[str, Any]) -> None:
    content = (PKG_DIR / entry["dest"]).read_bytes()
    for old, new in reversed(entry["substitutions"]):
        assert content.count(new.encode()) == 1, f"substitution {new!r} missing or duplicated"
        content = content.replace(new.encode(), old.encode())
    assert hashlib.sha256(content).hexdigest() == entry["original_sha256"], "file was edited after the restore"


def test_package_contains_only_registered_files() -> None:
    own = {"__init__.py", "_paths.py", "smoke_live.py"}
    assert {p.name for p in PKG_DIR.glob("*.py")} == own | {e["dest"] for e in PROVENANCE["files"]}


def _imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_quarantine_is_not_imported_by_live_or_research_code() -> None:
    offenders = [
        str(path.relative_to(REPO_ROOT))
        for path in [REPO_ROOT / "app.py", *(REPO_ROOT / "src").rglob("*.py")]
        if PKG_DIR not in path.parents
        and any(m == "src.legacy_fundamentals" or m.startswith("src.legacy_fundamentals.")
                for m in _imported_modules(path))
    ]
    assert offenders == []


@pytest.mark.parametrize("name", RESTORED)
def test_restored_module_imports(name: str) -> None:
    assert _load(name).__name__.endswith(name)


# ---------------------------------------------------------------------------------------------------------------------
# ENTSO-E clients (fake client with the shapes entsoe-py 0.8 returns for DE_LU, verified live 2026-09-27)
# ---------------------------------------------------------------------------------------------------------------------
class _FakeEntsoeClient:
    def __init__(self, prices: np.ndarray | None = None) -> None:
        self.prices = np.linspace(40.0, 90.0, len(_IDX)) if prices is None else prices

    def query_day_ahead_prices(self, country_code: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        return pd.Series(self.prices, index=_IDX)

    def query_load_forecast(self, country_code: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return pd.DataFrame({"Forecasted Load": 55_000.0}, index=_IDX)

    def query_generation_forecast(self, country_code: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return pd.DataFrame({"Actual Aggregated": 45_000.0}, index=_IDX)  # total generation, no wind/solar columns

    def query_load(self, country_code: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return pd.DataFrame({"Actual Load": 60_000.0}, index=_IDX)


def test_entsoe_client_wind_solar_are_constants_and_residual_is_total_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    mod = _load("entsoe_client")
    fetcher = mod.ENTSOEDataFetcher(db_path=tmp_path / "energy_bot.db")
    fetcher.client = _FakeEntsoeClient()
    df = fetcher.fetch_market_data_incremental(_IDX[0], _IDX[-1])
    assert len(df) == len(_IDX)
    np.testing.assert_allclose(df["power_price_eur_mwh"].to_numpy(), np.linspace(40.0, 90.0, len(_IDX)))
    assert (df["residual_load_mw"] == 55_000.0).all()  # = TOTAL load forecast, not residual load
    assert (df["wind_mw"] == 15_000.0).all()  # fallback constant: generation forecast has no wind column
    assert (df["solar_mw"] == 0.0).all()


def test_entsoe_client_writes_fallback_constants_into_the_cache(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    mod = _load("entsoe_client")
    prices = np.linspace(40.0, 90.0, len(_IDX))
    prices[3] = np.nan
    fetcher = mod.ENTSOEDataFetcher(db_path=tmp_path / "energy_bot.db")
    fetcher.client = _FakeEntsoeClient(prices)
    df = fetcher.fetch_market_data_incremental(_IDX[0], _IDX[-1])
    assert df["power_price_eur_mwh"].iloc[3] == 50.0  # a missing auction price is persisted as 50 EUR/MWh


def test_stash_residual_load_is_actual_load_minus_total_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    mod = _load("entsoe_client_stash")
    fetcher = mod.ENTSOEDataFetcher(api_key=None)
    assert fetcher.client is None
    fetcher.client = _FakeEntsoeClient()
    residual = fetcher.fetch_residual_load_data(_IDX[0], _IDX[-1])
    assert (residual["residual_load"] == 60_000.0 - 45_000.0).all()
    assert list(fetcher.fetch_day_ahead_prices(_IDX[0], _IDX[-1]).columns) == ["price"]


# ---------------------------------------------------------------------------------------------------------------------
# Veto oracle (the only historic ticker -> bidding-zone mapping)
# ---------------------------------------------------------------------------------------------------------------------
def test_veto_oracle_eic_map() -> None:
    assert _load("veto_oracle").EntsoeRiskOracle.EIC_MAP == {
        "RWE.DE": "10Y1001A1001A82H", "EOAN.DE": "10Y1001A1001A82H", "ENGI.PA": "10YFR-RTE------C",
        "ENEL.MI": "10YIT-1001A00090", "IBE.MC": "10YES-REE------0", "EDP.LS": "10YPT-REN------W",
        "VER.VI": "10YAT-APG------L", "ORSTED.CO": "10Y1001A1001A796",
    }


def test_veto_oracle_is_a_fail_open_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    mod = _load("veto_oracle")
    assert mod.EntsoeRiskOracle().evaluate_veto("RWE.DE", "ENGI.PA", "BUY_PAIR")["reason"] == "BYPASS_NO_KEY"
    oracle = mod.EntsoeRiskOracle(api_key="dummy")
    monkeypatch.setattr(oracle, "check_api_status", lambda: True)
    verdict = oracle.evaluate_veto("RWE.DE", "ENGI.PA", "BUY_PAIR")
    assert verdict["veto"] is False and verdict["reason"] == "FUNDAMENTALS_CLEAR"  # never vetoes
    monkeypatch.setattr(oracle, "check_api_status", lambda: False)
    verdict = oracle.evaluate_veto("RWE.DE", "ENGI.PA", "BUY_PAIR")
    assert verdict["veto"] is False and verdict["reason"] == "API_UNAVAILABLE_PASSTHROUGH"  # fails open


# ---------------------------------------------------------------------------------------------------------------------
# Weather, gas, CO2
# ---------------------------------------------------------------------------------------------------------------------
def test_weather_client_parses_archive_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("weather_client")
    payload = {"hourly": {"time": ["2026-09-20T00:00", "2026-09-20T01:00"],
                          "wind_speed_100m": [5.0, 6.0], "shortwave_radiation": [0.0, 10.0]}}
    captured: dict[str, Any] = {}

    class _Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return payload

    def fake_get(url: str, params: dict[str, Any] | None = None, **kwargs: Any) -> _Response:
        captured.update(url=url, params=params)
        return _Response()

    monkeypatch.setattr(mod.requests, "get", fake_get)
    monkeypatch.setattr(mod, "RAW_DATA_DIR", tmp_path)
    df = mod.WeatherDataFetcher().fetch_weather_history(days=2)
    assert list(df.columns) == ["timestamp", "wind_speed_100m_m_s", "solar_radiation_w_m2"]
    assert (tmp_path / "real_weather_data.csv").exists()
    assert captured["url"].startswith("https://archive-api.open-meteo.com")
    assert (captured["params"]["latitude"], captured["params"]["longitude"]) == (51.1657, 10.4515)  # one point


class _EmptyTicker:
    def __init__(self, symbol: str) -> None:
        self.symbol = symbol

    def history(self, **kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame()


def test_gas_carbon_client_serves_synthetic_constants_when_yahoo_is_empty(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("gas_carbon_client")
    monkeypatch.setattr(mod.yf, "Ticker", _EmptyTicker)
    monkeypatch.setattr(mod, "RAW_DATA_DIR", tmp_path)
    fetcher = mod.MarketDataFetcher()
    df = fetcher.fetch_market_prices()
    assert fetcher.carbon_ticker == "KRBN"  # USD carbon ETF used as "EUA_Carbon"
    assert (df["TTF_Gas"] == 35.0).all() and (df["EUA_Carbon"] == 65.0).all()


class _QuoteTicker:
    def __init__(self, symbol: str) -> None:
        self.symbol = symbol

    def history(self, period: str, interval: str) -> pd.DataFrame:
        idx = pd.date_range("2026-09-01", periods=3, freq="D", tz="Europe/Berlin")
        return pd.DataFrame({"Close": [262.0, 264.0, 266.0]}, index=idx)


def test_co2_fetcher_divides_quotes_above_150_by_three(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("co2_fetcher")
    monkeypatch.setattr(mod.yf, "Ticker", _QuoteTicker)
    df = mod.CO2Fetcher().fetch_co2_prices(days_back=3)
    assert df["co2_price"].iloc[-1] == pytest.approx(266.0 / 3.0)


# ---------------------------------------------------------------------------------------------------------------------
# Look-ahead fills (bfill) in the feature layer
# ---------------------------------------------------------------------------------------------------------------------
def test_spark_spread_backfills_gas_into_earlier_hours() -> None:
    mod = _load("spark_spread")
    power = pd.DataFrame({"price": 100.0}, index=pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC"))
    gas = pd.DataFrame({"gas_price": [40.0]}, index=pd.DatetimeIndex([pd.Timestamp("2026-01-02", tz="UTC")]))
    out = mod.SparkSpreadEngine(efficiency=0.5).calculate_css(power, gas)
    assert (out.loc["2026-01-01", "gas_price"] == 40.0).all()  # first printed on 2026-01-02, used a day earlier
    assert (out["css"] == 100.0 - 80.0).all()


class _GridTicker:
    """TTF prints from hour 5 on; equities / index print every hour."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol

    def history(self, period: str, interval: str) -> pd.DataFrame:
        idx = pd.date_range("2026-01-05", periods=24, freq="h", tz="UTC")
        if self.symbol == "TTF=F":
            return pd.DataFrame({"Close": 40.0}, index=idx[5:])
        return pd.DataFrame({"Close": 100.0}, index=idx)


def test_aligned_dataset_backfills_gas_and_uses_static_co2(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("aligned_dataset")
    idx = pd.date_range("2026-01-05", periods=24, freq="h", tz="UTC")

    class _Power:
        def fetch_day_ahead(self, start: object, end: object) -> pd.DataFrame:
            return pd.DataFrame({"price": 60.0}, index=idx)

    class _NoCO2:
        def fetch_co2_prices(self, days_back: int) -> pd.DataFrame:
            return pd.DataFrame(columns=["co2_price"])

    monkeypatch.setattr(mod, "CachedEntsoeFetcher", _Power)
    monkeypatch.setattr(mod, "CO2Fetcher", _NoCO2)
    monkeypatch.setattr(mod.yf, "Ticker", _GridTicker)
    out = mod.AlignedDatasetBuilder(days_back=1).fetch_and_align_1h()
    assert len(out) == 24
    assert (out["gas_price"].iloc[:5] == 40.0).all()  # hours 0-4 carry a price first printed at hour 5
    assert (out["co2_price"] == 70.0).all()  # static fallback in EUR/t


def _stress_frame(wind: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=len(wind), freq="h", tz="UTC"),
        "gas_price_eur_mwh": 35.0, "wind_mw": wind, "css_zscore": 0.0, "res_load_zscore": 0.0,
    })


def test_stress_index_wind_surprise_uses_future_hours() -> None:
    engine = _load("stress_index").CompositeEnergyStressIndex()
    wind = np.full(48, 10_000.0)
    changed = wind.copy()
    changed[23] = 34_000.0  # only hour 23 differs
    base = engine.calculate_stress_index(_stress_frame(wind))["energy_stress_score"]
    moved = engine.calculate_stress_index(_stress_frame(changed))["energy_stress_score"]
    assert base.iloc[0] == 0.0
    assert moved.iloc[0] != pytest.approx(0.0)  # hour 0 reacts to hour 23 (bfilled rolling mean)


# ---------------------------------------------------------------------------------------------------------------------
# Signal / regime models
# ---------------------------------------------------------------------------------------------------------------------
def test_css_residual_signal_uses_constant_carbon_when_missing() -> None:
    engine = _load("signals").SignalEngine()
    n = 200
    df = pd.DataFrame({"power_price_eur_mwh": 100.0, "gas_price_eur_mwh": 30.0,
                       "residual_load_mw": np.linspace(20_000.0, 40_000.0, n)})
    out = engine.process_data(df)
    assert out["clean_spark_spread"].iloc[0] == pytest.approx(100.0 - 30.0 * 1.8 - 35.0 * 0.37)
    assert {"res_load_zscore", "css_zscore", "signal"} <= set(out.columns)


def test_day_ahead_regime_trader_requires_stress_and_peak() -> None:
    trader = _load("day_ahead_directional").DayAheadRegimeTrader()
    calm = pd.DataFrame({"power_price_eur_mwh": [80.0] * 24, "energy_stress_score": [0.2] * 24,
                         "res_load_zscore": [0.0] * 24})
    assert trader.evaluate_t1_signals(calm)["signal"] == 0
    peak = calm.assign(power_price_eur_mwh=[80.0] * 23 + [120.0], energy_stress_score=[1.5] * 24)
    assert trader.evaluate_t1_signals(peak)["action"] == "BUY"


def _write_entsoe_cache(db: Path, prices: pd.Series) -> None:
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE entsoe_cache (timestamp TEXT PRIMARY KEY, power_price_eur_mwh REAL, "
                "residual_load_mw REAL, wind_mw REAL, solar_mw REAL)")
    con.executemany("INSERT INTO entsoe_cache VALUES (?, ?, 30000.0, 15000.0, 0.0)",
                    [(ts.strftime("%Y-%m-%d %H:%M:%S%z"), float(p)) for ts, p in prices.items()])
    con.commit()
    con.close()


def test_backtest_day_ahead_utc_day_leaks_unpublished_delivery_hours(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """UTC-day aggregation mixes the next delivery day into the signal (CEST: 2 of 24 hours).

    22:00-23:59 UTC of day X is delivery day X+1 (CEST), auctioned and published on day X at ~12:45. The strategy
    trades the UTC-day-X z-score on stock date X-1 (``shift(-1)``): an honest signal at the close of X-1 cannot
    depend on those two hours. Synthetic data only - the module is never run on real data without a DSR trial.
    """
    mod = _load("backtest_day_ahead")
    hours = pd.date_range("2026-06-01", "2026-07-31 23:00", freq="h", tz="UTC")
    day_no = np.asarray((hours.normalize() - hours[0].normalize()).days, dtype=float)
    base = pd.Series(100.0 - 0.1 * day_no, index=hours)  # strictly declining daily mean -> z < 0, never a signal
    stock_dates = pd.bdate_range("2026-06-01", "2026-07-31")
    pd.DataFrame({"Date": stock_dates.strftime("%Y-%m-%d"),
                  "RWE_Close": np.linspace(50.0, 55.0, len(stock_dates))}).to_csv(tmp_path / "stocks.csv", index=False)
    monkeypatch.setattr(mod, "STOCK_CSV", tmp_path / "stocks.csv")

    day_x = pd.Timestamp("2026-07-15", tz="UTC")  # Wednesday -> signal date X-1 = Tuesday 2026-07-14
    spiked = base.copy()
    spiked.loc[day_x + pd.Timedelta(hours=22): day_x + pd.Timedelta(hours=23)] = 3_000.0

    outputs: dict[str, str] = {}
    for name, series in (("base", base), ("spiked", spiked)):
        db = tmp_path / f"{name}.db"
        _write_entsoe_cache(db, series)
        monkeypatch.setattr(mod, "DB_PATH", db)
        mod.run_day_ahead_backtest(z_entry=0.8)
        outputs[name] = capsys.readouterr().out
    assert "Ausgeführte Long-Trades" not in outputs["base"]
    assert "2026-07-14" in outputs["spiked"]
