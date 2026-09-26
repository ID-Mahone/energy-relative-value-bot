"""Independent cross-check of Corwin-Schultz: Roll (1984) and EDGE (2024) spreads.

Version: roll-edge-crosscheck-v3 - now also reports Corwin-Schultz on live bars
only (stale-bar artefact removed), computed from the same data instead of
hard-coded reference values.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from src.config import TOP_EU_TICKERS
from src.data_fetchers.market_data import MarketDataError, download_hourly_ohlc
from src.features.microstructure import corwin_schultz_spread_series

try:
    from bidask import edge as edge_spread
    HAS_BIDASK = True
except ImportError:
    HAS_BIDASK = False

logger = logging.getLogger(__name__)

MIN_RETURNS: int = 100


def roll_spread_bps(prices: pd.Series) -> float:
    """Roll (1984) implied effective spread in bps over the full sample (nan if cov >= 0)."""
    log_returns = np.log(prices).diff().dropna()
    if len(log_returns) < MIN_RETURNS:
        return float("nan")
    cov = np.cov(log_returns.iloc[1:].to_numpy(), log_returns.iloc[:-1].to_numpy())[0, 1]
    if cov >= 0:
        return float("nan")
    return float(2 * math.sqrt(-cov) * 10000)


def _fmt(value: float) -> str:
    return f"{value:.2f} bps" if math.isfinite(value) else "n/a"


def run_crosscheck() -> None:
    """Print Roll / EDGE / Corwin-Schultz (all bars vs live bars) per ticker."""
    logger.info("🏷️  SCRIPT VERSION: roll-edge-crosscheck-v3")
    if not HAS_BIDASK:
        logger.warning("⚠️  Package 'bidask' not installed - EDGE column skipped (pip install bidask).")
    try:
        ohlc = download_hourly_ohlc(TOP_EU_TICKERS, period="729d")
    except MarketDataError as exc:
        logger.error("❌ %s", exc)
        return
    logger.info("✅ %d hourly bars, %s to %s.", ohlc.n_bars, ohlc.close.index[0], ohlc.close.index[-1])

    rows = []
    for ticker in TOP_EU_TICKERS:
        if ticker not in ohlc.close.columns:
            continue
        live = ohlc.live[ticker]
        live_close = ohlc.close[ticker][live]
        edge_bps = float("nan")
        if HAS_BIDASK:
            try:
                edge_bps = float(edge_spread(ohlc.open[ticker][live], ohlc.high[ticker][live],
                                             ohlc.low[ticker][live], live_close)) * 10000
            except (ValueError, ArithmeticError) as exc:
                logger.warning("⚠️  EDGE failed for %s: %s", ticker, exc)
        cs_all = corwin_schultz_spread_series(ohlc.high[ticker], ohlc.low[ticker])
        cs_live = corwin_schultz_spread_series(ohlc.high[ticker], ohlc.low[ticker], live_mask=live)
        rows.append({
            "ticker": ticker, "stale_share_%": round((1 - live.mean()) * 100, 1),
            "roll": _fmt(roll_spread_bps(live_close)), "edge": _fmt(edge_bps),
            "cs_all_bars": _fmt(float(cs_all.mean() * 10000)),
            "cs_live_bars": _fmt(float(cs_live[live].mean() * 10000)),
        })
    print("\n" + "=" * 80)
    print("📐 ROLL (1984) | EDGE (2024) | CORWIN-SCHULTZ (alle Bars vs. nur Live-Bars) je Ticker")
    print("=" * 80)
    print(pd.DataFrame(rows).to_string(index=False))
    print("=" * 80 + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    run_crosscheck()
