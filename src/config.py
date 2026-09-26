"""Central configuration & parameter registry.

Single source of truth for both live execution (``src/execution/hourly_job.py``)
and research/backtesting (``src/research/*``). Every numeric parameter that
influences a trading decision lives here so that backtest and live engine can
never silently diverge.

Governance rule: parameters calibrated by a walk-forward study are only moved
into the *live* section after the study has passed the OOS/DSR gate and has been
registered in ``data/dsr_trial_log.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Paths (anchored at the repository root, identical to /app inside Docker)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
CACHE_DIR: Final[Path] = DATA_DIR / "cache"
DUCKDB_PATH: Final[Path] = DATA_DIR / "trading_bot.duckdb"
DSR_TRIAL_LOG_PATH: Final[Path] = DATA_DIR / "dsr_trial_log.json"

# ---------------------------------------------------------------------------
# Trading universe (EUR-only to eliminate unhedged FX risk)
# ---------------------------------------------------------------------------
TOP_EU_TICKERS: Final[list[str]] = [
    "RWE.DE", "ENGI.PA", "EDP.LS", "VER.VI", "IBE.MC",
    "ENEL.MI", "FORTUM.HE",
]
EU_GAS_TICKER: Final[str] = "TTF=F"

# Optional live whitelist of pair ids ("A/B"). Empty tuple = every pair that
# passes the rolling cointegration gate may trade (legacy behaviour).
LIVE_PAIR_WHITELIST: Final[tuple[str, ...]] = ()

# ---------------------------------------------------------------------------
# Core strategy parameters (STATARB)
# ---------------------------------------------------------------------------
COINT_THRESHOLD: Final[float] = 0.05
Z_ENTRY: Final[float] = 2.4
Z_EXIT: Final[float] = 0.5
HARD_STOP_LOSS_Z: Final[float] = 3.8
MAX_HOLDING_PERIOD_HOURS: Final[float] = 48

# Rolling ratio z-score (bars of the hourly grid)
ZSCORE_WINDOW_BARS: Final[int] = 168
ZSCORE_MIN_PERIODS: Final[int] = 24
MIN_PAIR_OBSERVATIONS: Final[int] = 168

# ---------------------------------------------------------------------------
# Dynamic Z-score decay stop (Leung & Li 2015 / Avellaneda & Lee 2010)
#   exit if holding_hours >= DECAY_STOP_HOURS and |Z(t)| >= GAMMA * |Z_entry|
# ``None`` disables the rule. Values are only set here after an OOS/DSR pass
# of ``src/research/walk_forward_decay_stop.py``.
# ---------------------------------------------------------------------------
DECAY_STOP_HOURS: Final[float | None] = None
DECAY_STOP_GAMMA: Final[float | None] = None

# Frame in which REVERSAL / HARD_STOP / DECAY_STOP are evaluated:
#   "rolling": rolling z-score (legacy; converges when the rolling mean drifts)
#   "frozen" : Z_frozen(t) = (R_t - μ_entry) / σ_entry  (trial #4 hypothesis)
# Switch to "frozen" only after an OOS/DSR pass.
EXIT_Z_REFERENCE: Final[str] = "rolling"

# ---------------------------------------------------------------------------
# Risk & portfolio limits
# ---------------------------------------------------------------------------
MAX_CONCURRENT_PAIRS: Final[int] = 3
FUNDAMENTAL_VETO_Z: Final[float] = 1.5
WEATHER_VETO_DELTA_Z: Final[float] = 1.8

# Spread guard. NOTE: despite the legacy ``_BPS`` suffix these values are
# decimal fractions (0.0008 == 8 bps).
MAX_ALLOWED_SPREAD_BPS: Final[float] = 0.0008
DEFAULT_FALLBACK_SPREAD_BPS: Final[float] = 0.0005
CS_SPREAD_FLOOR: Final[float] = 0.0005

# Smoothed spread guard (Ardia, Guidotti & Kroencke 2024): rolling mean of the
# Corwin-Schultz estimate over the last W *tradable* bars. 1 == instantaneous.
SPREAD_SMOOTHING_WINDOW_BARS: Final[int] = 1
# Per-pair thresholds calibrated in-sample (quantile of the smoothed spread).
# Empty dict == fall back to the absolute MAX_ALLOWED_SPREAD_BPS.
SPREAD_GUARD_THRESHOLDS: Final[dict[str, float]] = {}
SPREAD_GUARD_IS_QUANTILE: Final[float] = 0.80
# Window used to estimate the *cost* charged per crossing in research
# simulations (decoupled from the guard window to avoid selection bias).
COST_SPREAD_WINDOW_BARS: Final[int] = 12

# ---------------------------------------------------------------------------
# Backtest & execution reality
# ---------------------------------------------------------------------------
CAPITAL_PER_LEG: Final[float] = 2500.0
COMMISSION_PER_TRADE: Final[float] = 2.50
CAPITAL_BASE: Final[float] = 10_000.0
TRADING_DAYS_PER_YEAR: Final[int] = 252
