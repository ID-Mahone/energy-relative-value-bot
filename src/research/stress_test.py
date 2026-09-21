import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import pytz

from src.features.polars_spark_spread import PolarsSparkSpreadEngine
from src.data_fetchers.cached_entsoe import CachedEntsoeFetcher
from src.data_fetchers.gas_fetcher import GasFetcher

now_utc = datetime.now(pytz.UTC)
start_dt = now_utc - timedelta(days=720)
START_DATE = start_dt.strftime("%Y-%m-%d")
END_DATE = now_utc.strftime("%Y-%m-%d")

UNIVERSE = [
    'RWE.DE', 'ENGI.PA', 'IBE.MC', 'ENEL.MI', 'EDP.LS', 
    'VER.VI', 'ORSTED.CO', 'FORTUM.HE', 'SSE.L', 'DRX.L'
]

def load_data():
    data_dict = {}
    for ticker in UNIVERSE:
        try:
            df = yf.download(ticker, start=START_DATE, end=END_DATE, interval="1h", progress=False)
            if not df.empty:
                df.index = df.index.tz_convert('UTC')
                series = df['Close'][ticker] if isinstance(df.columns, pd.MultiIndex) else df['Close']
                data_dict[ticker] = series
        except Exception:
            pass
    df_prices = pd.DataFrame(data_dict).dropna(how='all').ffill().bfill()
    
    try:
        df_power = CachedEntsoeFetcher().fetch_day_ahead(start_dt, now_utc)
        df_gas = GasFetcher().fetch_ttf_prices(days_back=720)
        polars_engine = PolarsSparkSpreadEngine(efficiency=0.55)
        pl_css = polars_engine.compute_features(df_power, df_gas)
        df_css = pl_css.to_pandas().set_index("timestamp")
        df_css = df_css[~df_css.index.duplicated(keep="last")]
    except Exception:
        df_css = pd.DataFrame()
        
    return df_prices, df_css

def run_stress_simulation(ratios, z_scores, css_veto_mask, ze=2.4, latency_hours=0, cost_bps=0.0007):
    window = 720
    hp = 48
    mp = 3
    
    pnl = 0.0
    trades = 0
    wins = 0
    open_pos = {}
    
    for t in range(window, len(ratios) - latency_hours - 1):
        current_z = z_scores[t]
        is_css_veto = css_veto_mask[t]
        
        # Exits
        to_delete = []
        for p_idx, pos_data in open_pos.items():
            entry_t, entry_ratio, direction = pos_data
            hold_hours = t - entry_t
            
            exit_t = min(t + latency_hours, len(ratios) - 1)
            curr_ratio = ratios[exit_t, p_idx]
            
            ret = (curr_ratio - entry_ratio) / entry_ratio
            trade_pnl = -ret if direction == -1 else ret
            
            z_val = current_z[p_idx]
            is_mean_rev = (direction == 1 and z_val >= -0.5) or (direction == -1 and z_val <= 0.5)
            is_hard_stop = abs(z_val) >= 3.8
            is_time_stop = hold_hours >= hp
            
            if is_mean_rev or is_hard_stop or is_time_stop:
                net_trade_pnl = (trade_pnl * 2500.0) - (5000.0 * cost_bps)
                pnl += net_trade_pnl
                trades += 1
                if net_trade_pnl > 0:
                    wins += 1
                to_delete.append(p_idx)
                
        for p_idx in to_delete:
            del open_pos[p_idx]
            
        # Entries
        if len(open_pos) < mp and not is_css_veto:
            entry_exec_t = min(t + latency_hours, len(ratios) - 1)
            for p_idx in range(ratios.shape[1]):
                if p_idx in open_pos:
                    continue
                if len(open_pos) >= mp:
                    break
                    
                z_val = current_z[p_idx]
                if z_val >= ze:
                    open_pos[p_idx] = [entry_exec_t, ratios[entry_exec_t, p_idx], -1]
                elif z_val <= -ze:
                    open_pos[p_idx] = [entry_exec_t, ratios[entry_exec_t, p_idx], 1]
                    
    win_rate = (wins / trades * 100) if trades > 0 else 0.0
    return pnl, trades, win_rate

def execute_stress_tests():
    df_prices, df_css = load_data()
    tickers = list(df_prices.columns)
    
    ratio_matrices = []
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            s1, s2 = tickers[i], tickers[j]
            ratio_matrices.append(df_prices[s1].values / df_prices[s2].values)
            
    ratios = np.column_stack(ratio_matrices)
    window = 720
    r_df = pd.DataFrame(ratios)
    r_mean = r_df.rolling(window, min_periods=window).mean().values
    r_std = r_df.rolling(window, min_periods=window).std().values
    z_scores = np.where(r_std > 1e-8, (ratios - r_mean) / r_std, 0.0)
    
    css_veto_mask = np.zeros(len(df_prices), dtype=bool)
    if not df_css.empty:
        common_idx = df_prices.index.intersection(df_css.index)
        veto_times = df_css.loc[common_idx][abs(df_css.loc[common_idx, 'css_zscore']) >= 1.5].index
        css_veto_mask[df_prices.index.isin(veto_times)] = True

    print("\n💥 STRESSTEST MIT SELECTIVITY BOOST (Z-ENTRY COMPARISON)")
    print("="*95)
    print(f"{'Szenario':<35} | {'Z-Entry':<7} | {'Kosten':<8} | {'Net PnL (€)':<12} | {'Trades':<8} | {'Win Rate %':<10}")
    print("-" * 95)
    
    scenarios = [
        ("Base Case (Standard Z=2.4)", 2.4, 0, 0.0007),
        ("Higher Selective (Z=2.6)", 2.6, 0, 0.0007),
        ("High Cost (Z=2.4 @ 15 bps)", 2.4, 0, 0.0015),
        ("High Cost Selective (Z=2.6 @ 15 bps)", 2.6, 0, 0.0015),
        ("High Cost Extreme (Z=2.8 @ 15 bps)", 2.8, 0, 0.0015),
    ]
    
    for name, ze_val, lat, cost in scenarios:
        pnl, trades, wr = run_stress_simulation(ratios, z_scores, css_veto_mask, ze=ze_val, latency_hours=lat, cost_bps=cost)
        cost_str = f"{cost*10000:.0f} bps"
        print(f"{name:<35} | Z={ze_val:<4.1f} | {cost_str:<8} | {pnl:>10.2f}€ | {trades:>8} | {wr:>9.1f}%")
        
    print("="*95 + "\n")

if __name__ == "__main__":
    execute_stress_tests()
