import pytest
import pandas as pd
import numpy as np
from src.features.signals import SignalEngine
from src.features.stress_index import CompositeEnergyStressIndex
from src.execution.broker import PaperBroker

@pytest.fixture
def dummy_market_data():
    """Generiert kontrollierte Testdaten für Vorhersagbarkeit."""
    dates = pd.date_range(start="2026-01-01", periods=48, freq="h")
    wind = np.random.uniform(1000, 5000, 48)
    solar = np.random.uniform(0, 2000, 48)
    load = np.random.uniform(8000, 12000, 48)
    res_load = load - (wind + solar)
    
    return pd.DataFrame({
        "timestamp": dates,
        "wind_mw": wind,
        "solar_mw": solar,
        "load_mw": load,
        "residual_load_mw": res_load,
        "gas_price_eur_mwh": [35.0] * 48,
        "co2_price_eur_ton": [70.0] * 48,
        "power_price_eur_mwh": np.random.uniform(40, 90, 48)
    })

def test_clean_spark_spread_calculation(dummy_market_data):
    engine = SignalEngine()
    df_res = engine.process_data(dummy_market_data)
    
    assert "clean_spark_spread" in df_res.columns
    assert "css_zscore" in df_res.columns
    assert not df_res["clean_spark_spread"].isnull().any()

def test_composite_stress_index(dummy_market_data):
    engine = SignalEngine()
    df_sig = engine.process_data(dummy_market_data)
    
    indexer = CompositeEnergyStressIndex()
    df_out = indexer.calculate_stress_index(df_sig)
    
    assert "energy_stress_score" in df_out.columns
    assert isinstance(df_out["energy_stress_score"].iloc[-1], (float, np.floating))

def test_paper_broker_order_execution(tmp_path):
    broker = PaperBroker(initial_capital=100000.0, stop_loss_pct=0.02, take_profit_pct=0.04)
    broker.orders_file = tmp_path / "test_orders.csv"

    order = broker.execute_order(stock="RWE.DE", action="BUY", current_price=50.0, leverage=1.0)

    assert order["shares"] == 200.0
    assert order["stop_loss_price"] == 49.0
    assert order["take_profit_price"] == 52.0
    assert broker.orders_file.exists()

def test_kelly_position_sizer():
    from src.execution.risk import KellyPositionSizer
    sizer = KellyPositionSizer(half_kelly=True, max_position_pct=0.25)
    
    # Test positive expectation
    alloc = sizer.calculate_position_size(win_rate=0.60, avg_win=2.0, avg_loss=1.0, portfolio_value=10000.0)
    assert alloc > 0.0
    assert alloc <= 2500.0  # Max 25% Cap
    
    # Test negative expectation (kein Trade)
    alloc_neg = sizer.calculate_position_size(win_rate=0.30, avg_win=1.0, avg_loss=2.0, portfolio_value=10000.0)
    assert alloc_neg == 0.0

def test_entsoe_fetcher_without_key():
    from src.data_fetchers.entsoe_client import ENTSOEDataFetcher
    fetcher = ENTSOEDataFetcher()
    
    # Sollte ohne Key abfangen und leere DataFrames/Series zurückgeben
    prices = fetcher.fetch_day_ahead_prices(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"))
    assert prices.empty
    
    res_load = fetcher.fetch_residual_load_data(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"))
    assert res_load.empty
