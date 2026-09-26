"""Central Configuration & Parameter Registry.
Single source of truth for both Live Execution and Research/Backtesting.
"""

from pathlib import Path

# Database Paths
DUCKDB_PATH = Path("data/trading_bot.duckdb")

# Trading Universe (EUR-Only to eliminate unhedged FX risk)
TOP_EU_TICKERS = [
    "RWE.DE", "ENGI.PA", "EDP.LS", "VER.VI", "IBE.MC",
    "ENEL.MI", "FORTUM.HE"
]
EU_GAS_TICKER = "TTF=F"

# Core Strategy Parameters (STATARB)
COINT_THRESHOLD = 0.05
Z_ENTRY = 2.4
Z_EXIT = 0.5
HARD_STOP_LOSS_Z = 3.8
MAX_HOLDING_PERIOD_HOURS = 48

# Risk & Portfolio Limits
MAX_CONCURRENT_PAIRS = 3
FUNDAMENTAL_VETO_Z = 1.5
MAX_ALLOWED_SPREAD_BPS = 0.0008

# Backtest & Execution Reality
CAPITAL_PER_LEG = 2500.0
COMMISSION_PER_TRADE = 2.50
DEFAULT_FALLBACK_SPREAD_BPS = 0.0005
