import pandas as pd
import numpy as np
import sqlite3
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta
import pytz
import sys

# Import Subsystem 2 (Fundamentaler Filter)
from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher
from src.data_fetchers.gas_fetcher import GasFetcher

DB_PATH = Path("data/energy_bot_backtest.db")

now_utc = datetime.now(pytz.UTC)
start_dt = now_utc - timedelta(days=720)

START_DATE = start_dt.strftime("%Y-%m-%d")
END_DATE = now_utc.strftime("%Y-%m-%d")

INITIAL_CAPITAL = 10000.0
FEE_BPS = 0.0005
SLIPPAGE_BPS = 0.0002

WINDOW_SIZE = 720
Z_ENTRY = 2.2
Z_EXIT = 0.5
Z_CSS_VETO_THRESHOLD = 1.5

# QUANT PARAMETER SETUP
MAX_CONCURRENT_PAIRS = 4
HARD_STOP_LOSS_Z = 3.8
MAX_HOLDING_PERIOD_HOURS = 252  # 10.5 Tage
MAX_CAPITAL_PER_PAIR_CAP = 10000.0  # Cap für Capped & Sweep Modus
PROFIT_SWEEP_RATIO = 0.30           # 30% Sweep in Cash Reserve

UNIVERSE = [
    'RWE.DE', 'ENGI.PA', 'IBE.MC', 'ENEL.MI', 'EDP.LS', 
    'VER.VI', 'ORSTED.CO', 'FORTUM.HE', 'SSE.L', 'DRX.L'
]

def fetch_all_data():
    print(f"📥 Lade Aktien-Daten ({START_DATE} bis {END_DATE})...")
    data_dict = {}
    for ticker in UNIVERSE:
        try:
            df = yf.download(ticker, start=START_DATE, end=END_DATE, interval="1h", progress=False)
            if not df.empty:
                df.index = df.index.tz_convert('UTC')
                series = df['Close'][ticker] if isinstance(df.columns, pd.MultiIndex) else df['Close']
                data_dict[ticker] = series
        except Exception as e:
            print(f"Fehler bei {ticker}: {e}")
            
    print("📥 Lade Subsystem 2 (ENTSO-E Power & TTF Gas)...")
    try:
        df_power = CachedEntsoeFetcher().fetch_day_ahead(start_dt, now_utc)
        df_gas = GasFetcher().fetch_ttf_prices(days_back=720)
        polars_engine = PolarsSparkSpreadEngine(efficiency=0.55)
        pl_css = polars_engine.compute_features(df_power, df_gas)
        df_css = pl_css.to_pandas().set_index("timestamp")
        df_css = df_css[~df_css.index.duplicated(keep="last")]
    except Exception as e:
        print(f"Subsystem 2 Fallback: {e}")
        df_css = pd.DataFrame()
        
    return pd.DataFrame(data_dict), df_css

def run_single_model(df_prices, df_css, mode="capped_compounding"):
    pairs = []
    for i in range(len(UNIVERSE)):
        for j in range(i + 1, len(UNIVERSE)):
            if UNIVERSE[i] in df_prices.columns and UNIVERSE[j] in df_prices.columns:
                pairs.append((UNIVERSE[i], UNIVERSE[j]))
                
    df_prices = df_prices.dropna(how='all').ffill().bfill()
    timestamps = df_prices.index
    
    active_cash = INITIAL_CAPITAL
    swept_reserve = 0.0
    open_positions = {}
    trade_logs = []
    equity_curve = []
    
    total_steps = len(timestamps) - WINDOW_SIZE
    
    for count, t_idx in enumerate(range(WINDOW_SIZE, len(timestamps))):
        current_time = timestamps[t_idx]
        current_prices = df_prices.iloc[t_idx]
        
        veto_active = False
        if not df_css.empty and current_time in df_css.index:
            css_z = df_css.loc[current_time, 'css_zscore']
            if abs(css_z) >= Z_CSS_VETO_THRESHOLD:
                veto_active = True

        window_data = df_prices.iloc[t_idx - WINDOW_SIZE : t_idx]
        active_pairs_count = len(open_positions)
        
        # Open Position Mark-to-Market PnL
        open_pnl = 0.0
        for pair, pos in open_positions.items():
            s1, s2 = pair
            p1_now, p2_now = current_prices[s1], current_prices[s2]
            p1_entry, p2_entry = pos['entry_prices']
            r1 = (p1_now - p1_entry) / p1_entry
            r2 = (p2_now - p2_entry) / p2_entry
            pnl_pct = (-r1 + r2) if pos['direction'] == 'short_spread' else (r1 - r2)
            open_pnl += pos['capital'] * (pnl_pct / 2.0)
            
        current_total_val = active_cash + swept_reserve + open_pnl
        equity_curve.append((current_time, current_total_val))

        for pair in pairs:
            s1, s2 = pair
            if pd.isna(current_prices[s1]) or pd.isna(current_prices[s2]):
                continue
                
            ratio = window_data[s1] / window_data[s2]
            std_val = ratio.std()
            if std_val == 0 or pd.isna(std_val):
                continue
                
            z_score = (current_prices[s1] / current_prices[s2] - ratio.mean()) / std_val
            
            # EXIT LOGIK
            if pair in open_positions:
                pos = open_positions[pair]
                holding_time = (current_time - pos['entry_time']).total_seconds() / 3600.0
                
                exit_signal = False
                exit_reason = ""
                
                if (pos['direction'] == 'short_spread' and z_score <= Z_EXIT) or \
                   (pos['direction'] == 'long_spread' and z_score >= -Z_EXIT):
                    exit_signal = True
                    exit_reason = "Mean_Reversion"
                elif abs(z_score) >= HARD_STOP_LOSS_Z:
                    exit_signal = True
                    exit_reason = f"Hard_Stop_Z_{HARD_STOP_LOSS_Z}"
                elif holding_time >= MAX_HOLDING_PERIOD_HOURS:
                    exit_signal = True
                    exit_reason = f"Time_Stop_{MAX_HOLDING_PERIOD_HOURS}h"
                    
                if exit_signal:
                    entry_p1, entry_p2 = pos['entry_prices']
                    exit_p1, exit_p2 = current_prices[s1], current_prices[s2]
                    
                    ret1 = (exit_p1 - entry_p1) / entry_p1
                    ret2 = (exit_p2 - entry_p2) / entry_p2
                    gross_pnl_pct = (-ret1 + ret2) if pos['direction'] == 'short_spread' else (ret1 - ret2)
                        
                    trade_capital = pos['capital']
                    gross_pnl = trade_capital * (gross_pnl_pct / 2.0)
                    total_costs = trade_capital * (2 * (FEE_BPS + SLIPPAGE_BPS))
                    net_pnl = gross_pnl - total_costs
                    
                    if mode == "profit_sweep" and net_pnl > 0:
                        sweep = net_pnl * PROFIT_SWEEP_RATIO
                        swept_reserve += sweep
                        active_cash += (net_pnl - sweep)
                    else:
                        active_cash += net_pnl
                    
                    trade_logs.append(net_pnl)
                    del open_positions[pair]
                    active_pairs_count -= 1
                    
            # ENTRY LOGIK
            elif abs(z_score) >= Z_ENTRY and not veto_active:
                if active_pairs_count < MAX_CONCURRENT_PAIRS:
                    direction = 'short_spread' if z_score > 0 else 'long_spread'
                    
                    if mode == "fixed":
                        capital_to_deploy = 5000.0
                    elif mode == "full_compounding":
                        capital_to_deploy = active_cash * 0.40
                    elif mode == "capped_compounding":
                        capital_to_deploy = min(active_cash * 0.40, MAX_CAPITAL_PER_PAIR_CAP)
                    elif mode == "profit_sweep":
                        capital_to_deploy = min(active_cash * 0.40, MAX_CAPITAL_PER_PAIR_CAP)

                    open_positions[pair] = {
                        'entry_z': z_score,
                        'entry_prices': (current_prices[s1], current_prices[s2]),
                        'entry_time': current_time,
                        'direction': direction,
                        'capital': capital_to_deploy
                    }
                    active_pairs_count += 1

    # METRIKEN BERECHNUNG
    df_eq = pd.DataFrame(equity_curve, columns=['timestamp', 'equity']).set_index('timestamp')
    df_eq['cummax'] = df_eq['equity'].cummax()
    df_eq['drawdown'] = (df_eq['equity'] - df_eq['cummax']) / df_eq['cummax']
    
    max_dd = df_eq['drawdown'].min() * 100.0
    final_val = active_cash + swept_reserve
    total_ret = ((final_val - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0
    
    years = total_steps / (24 * 365.25)
    cagr = (((final_val / INITIAL_CAPITAL) ** (1 / years)) - 1) * 100.0 if final_val > 0 else -100.0
    
    # Time Under Water (Max h unter All-Time-High)
    underwater = df_eq['equity'] < df_eq['cummax']
    tuw_groups = (~underwater).cumsum()[underwater]
    max_tuw_hours = tuw_groups.value_counts().max() if not tuw_groups.empty else 0
    tuw_days = round(max_tuw_hours / 24.0, 1)

    returns = df_eq['equity'].pct_change().dropna()
    mean_ret = returns.mean() * 24 * 365
    std_ret = returns.std() * np.sqrt(24 * 365)
    downside_std = returns[returns < 0].std() * np.sqrt(24 * 365)
    
    sharpe = (mean_ret / std_ret) if std_ret > 0 else 0.0
    sortino = (mean_ret / downside_std) if downside_std > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd != 0 else 0.0
    
    wins = [t for t in trade_logs if t > 0]
    losses = [t for t in trade_logs if t < 0]
    win_rate = (len(wins) / len(trade_logs) * 100) if trade_logs else 0.0
    profit_factor = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 0.0

    return {
        'mode': mode,
        'final_val': final_val,
        'swept_reserve': swept_reserve,
        'total_ret': total_ret,
        'cagr': cagr,
        'max_dd': max_dd,
        'tuw_days': tuw_days,
        'sharpe': sharpe,
        'sortino': sortino,
        'calmar': calmar,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'total_trades': len(trade_logs)
    }

if __name__ == "__main__":
    df_p, df_c = fetch_all_data()
    modes = ["fixed", "full_compounding", "capped_compounding", "profit_sweep"]
    
    results = []
    print("\n⏳ Starte Multi-Modell Vergleichs-Backtest über 720 Tage...\n")
    for m in modes:
        res = run_single_model(df_p, df_c, mode=m)
        results.append(res)
        
    df_res = pd.DataFrame(results)
    
    print("\n" + "="*95)
    print("📊 SENIOR QUANT CAPITAL MANAGEMENT COMPARISON MATRIX (720 TAGE LOOKBACK)")
    print("="*95)
    
    header = f"{'Modell':<20} | {'Endkapital':<10} | {'CAGR %':<7} | {'Max DD %':<8} | {'TUW (Tage)':<10} | {'Sharpe':<6} | {'Sortino':<7} | {'Calmar':<6} | {'PF':<5}"
    print(header)
    print("-" * 95)
    
    for r in results:
        line = f"{r['mode']:<20} | {r['final_val']:>8.2f}€ | {r['cagr']:>6.1f}% | {r['max_dd']:>7.1f}% | {r['tuw_days']:>9.1f}d | {r['sharpe']:>6.2f} | {r['sortino']:>7.2f} | {r['calmar']:>6.2f} | {r['profit_factor']:>5.2f}"
        print(line)
    print("="*95 + "\n")
