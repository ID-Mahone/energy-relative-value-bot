import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.execution.position_manager import PositionManager
from src.risk.timing_guard import TimingGuard


@pytest.fixture
def dummy_market_data():
    """Generates synthetic market data for clean spark spread verification."""
    dates = pd.date_range(start="2026-01-01", periods=48, freq="h", tz="UTC")
    power_prices = np.random.uniform(40, 90, 48)
    gas_prices = [35.0] * 48
    
    df_power = pd.DataFrame({"price": power_prices}, index=dates)
    df_gas = pd.DataFrame({"gas_price": gas_prices}, index=dates)
    
    return df_power, df_gas


def test_polars_spark_spread_engine(dummy_market_data):
    """Verifies Rust-accelerated Polars Clean Spark Spread feature engine."""
    df_power, df_gas = dummy_market_data
    engine = PolarsSparkSpreadEngine(efficiency=0.55)
    
    pl_result = engine.compute_features(df_power, df_gas)
    df_res = pl_result.to_pandas()
    
    assert "css" in df_res.columns
    assert "css_zscore" in df_res.columns
    assert not df_res["css"].isnull().any()


def test_xetra_easter_holiday_calculation():
    """Verifies dynamic Meeus/Jones/Butcher Easter calculation for XETRA holidays."""
    holidays_2026 = TimingGuard.get_xetra_holidays(2026)
    
    assert pd.Timestamp("2026-01-01").date() in holidays_2026
    assert pd.Timestamp("2026-04-03").date() in holidays_2026  # Karfreitag
    assert pd.Timestamp("2026-04-06").date() in holidays_2026  # Ostermontag
    assert pd.Timestamp("2026-05-01").date() in holidays_2026  # Tag der Arbeit


def test_position_manager_lifecycle(tmp_path: Path):
    """Tests persistent SQLite state handling across position open and close cycles."""
    db_file = tmp_path / "test_state.db"
    pm = PositionManager(db_path=db_file)

    assert not pm.is_in_position()
    assert pm.get_active_position() is None

    # Open Position
    opened = pm.open_position("RWE.DE", entry_price=30.00, allocated_capital=2500.0)
    assert opened
    assert pm.is_in_position()

    # Close Position & Verify PnL Calculation
    closed = pm.close_position(exit_price=33.00, reason="MEAN_REVERSION_ACHIEVED")
    assert closed is not None
    assert closed["pnl"] == 250.00
    assert not pm.is_in_position()


def test_cached_entsoe_fallback():
    """Verifies ENTSO-E fetcher gracefully handles data fetching."""
    from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher
    fetcher = CachedEntsoeFetcher()
    
    start_dt = pd.Timestamp("2026-01-01", tz="UTC")
    end_dt = pd.Timestamp("2026-01-02", tz="UTC")
    
    df = fetcher.fetch_day_ahead(start_dt, end_dt)
    assert isinstance(df, pd.DataFrame)
    assert "price" in df.columns
