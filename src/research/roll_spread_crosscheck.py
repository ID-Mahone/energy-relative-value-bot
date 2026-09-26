"""Unabhaengige Gegenprobe zu Corwin-Schultz: Roll (1984) + EDGE (Ardia/Guidotti/
Kroencke 2024) Spread-Schaetzer.

Version: roll-edge-crosscheck-v2
"""

import logging
import numpy as np
import pandas as pd
import yfinance as yf

from src.config import TOP_EU_TICKERS

try:
    from bidask import edge as edge_spread
    HAS_BIDASK = True
except ImportError:
    HAS_BIDASK = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _extract_ohlc_field(df: pd.DataFrame, field: str) -> pd.DataFrame:
    """Robuste Feld-Extraktion, identisch zur Logik in compare_subsystems.py."""
    if isinstance(df.columns, pd.MultiIndex):
        if field in df.columns.get_level_values(0):
            return df.xs(field, axis=1, level=0)
        if field in df.columns.get_level_values(-1):
            return df.xs(field, axis=1, level=-1)
        raise KeyError(f"Feld '{field}' nicht in MultiIndex-Spalten gefunden.")
    return df[[field]] if field in df.columns else df


def roll_spread_bps(prices: pd.Series) -> float:
    """Roll (1984) implizierter Effective Spread in bps, ueber die volle Stichprobe."""
    log_returns = np.log(prices).diff().dropna()
    if len(log_returns) < 100:
        return float("nan")

    r_t = log_returns.iloc[1:].values
    r_tm1 = log_returns.iloc[:-1].values
    cov = np.cov(r_t, r_tm1)[0, 1]

    if cov >= 0:
        return float("nan")

    return float(2 * np.sqrt(-cov) * 10000)


def run_crosscheck() -> None:
    logger.info("🏷️  SCRIPT VERSION: roll-edge-crosscheck-v2")
    if not HAS_BIDASK:
        logger.warning("⚠️  Paket 'bidask' nicht installiert - EDGE-Spalte wird übersprungen. Installieren mit: pip install bidask")
    logger.info(f"📥 Downloading {len(TOP_EU_TICKERS)} Ticker über 729 Tage (1h) für Roll/EDGE-Gegenprobe...")

    df_raw = yf.download(TOP_EU_TICKERS, period="729d", interval="1h", auto_adjust=False, progress=False)
    if df_raw.empty:
        logger.error("❌ yfinance hat keine Daten zurückgegeben - Abbruch.")
        return

    try:
        df_open = _extract_ohlc_field(df_raw, "Open")
        df_high = _extract_ohlc_field(df_raw, "High")
        df_low = _extract_ohlc_field(df_raw, "Low")
        df_close = _extract_ohlc_field(df_raw, "Close").dropna(how="all").ffill().dropna()
        df_open = df_open.reindex(df_close.index).ffill()
        df_high = df_high.reindex(df_close.index).ffill()
        df_low = df_low.reindex(df_close.index).ffill()
    except KeyError as e:
        logger.error(f"❌ Spalten-Extraktion fehlgeschlagen: {e}")
        return

    if df_close.empty:
        logger.error("❌ df_close ist nach Bereinigung leer - Abbruch.")
        return

    logger.info(f"✅ {len(df_close)} saubere Stunden-Bars, {df_close.index[0]} bis {df_close.index[-1]}.")

    roll_by_ticker: dict[str, float] = {}
    edge_by_ticker: dict[str, float] = {}
    for ticker in TOP_EU_TICKERS:
        if ticker not in df_close.columns:
            continue
        roll_by_ticker[ticker] = roll_spread_bps(df_close[ticker])

        if HAS_BIDASK:
            try:
                edge_val = edge_spread(df_open[ticker], df_high[ticker], df_low[ticker], df_close[ticker])
                edge_by_ticker[ticker] = float(edge_val) * 10000  # in bps
            except Exception as e:
                logger.warning(f"⚠️  EDGE-Berechnung für {ticker} fehlgeschlagen: {e}")
                edge_by_ticker[ticker] = float("nan")
        else:
            edge_by_ticker[ticker] = float("nan")

    print("\n" + "=" * 80)
    print("📐 ROLL (1984) UND EDGE (2024) SPREAD JE TICKER")
    print("=" * 80)
    for ticker in roll_by_ticker:
        roll_val = f"{roll_by_ticker[ticker]:.2f} bps" if not np.isnan(roll_by_ticker[ticker]) else "n/a"
        edge_val = f"{edge_by_ticker[ticker]:.2f} bps" if not np.isnan(edge_by_ticker[ticker]) else "n/a"
        print(f"  {ticker:<12} Roll: {roll_val:<10} EDGE: {edge_val}")
    print("=" * 80 + "\n")

    known_cs_avg_bps = {
        "RWE.DE/FORTUM.HE": 40.38,
        "ENGI.PA/VER.VI": 36.33,
        "ENGI.PA/ENEL.MI": 31.10,
        "VER.VI/IBE.MC": 35.26,
        "VER.VI/ENEL.MI": 36.01,
        "VER.VI/FORTUM.HE": 41.32,
        "IBE.MC/ENEL.MI": 30.03,
    }

    print("=" * 80)
    print("📊 VERGLEICH: Corwin-Schultz (1h) vs. Roll (1984) vs. EDGE (2024) je Paar")
    print("=" * 80)
    rows = []
    for pair_id, cs_bps in known_cs_avg_bps.items():
        a, b = pair_id.split("/")
        roll_a, roll_b = roll_by_ticker.get(a, float("nan")), roll_by_ticker.get(b, float("nan"))
        edge_a, edge_b = edge_by_ticker.get(a, float("nan")), edge_by_ticker.get(b, float("nan"))
        roll_avg = np.nanmean([roll_a, roll_b]) if not (np.isnan(roll_a) and np.isnan(roll_b)) else float("nan")
        edge_avg = np.nanmean([edge_a, edge_b]) if not (np.isnan(edge_a) and np.isnan(edge_b)) else float("nan")
        rows.append({
            "pair": pair_id,
            "corwin_schultz_bps": cs_bps,
            "roll_bps": round(roll_avg, 2) if not np.isnan(roll_avg) else "n/a",
            "edge_bps": round(edge_avg, 2) if not np.isnan(edge_avg) else "n/a",
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_crosscheck()
