import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import pytz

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
    return df_prices

def run_fast_grid_search(df_prices):
    tickers = list(df_prices.columns)
    n_tickers = len(tickers)
    
    # Pre-calculate all pair ratios as numpy array
    pairs = []
    ratio_matrices = []
    
    for i in range(n_tickers):
        for j in range(i + 1, n_tickers):
            s1, s2 = tickers[i], tickers[j]
            r = df_prices[s1].values / df_prices[s2].values
            pairs.append(f"{s1}/{s2}")
            ratio_matrices.append(r)
            
    ratios = np.column_stack(ratio_matrices) # Shape: (Time, Pairs)
    timestamps = df_prices.index
    
    print(f"⚡ Vektorisierter Datensatz geladen: {ratios.shape[0]} Kerzen, {ratios.shape[1]} Paare.")
    print("🚀 Teste Parameter-Raster (Holding Period x Z-Entry x Max Pairs)...")
    
    # GRID RASTER
    holding_periods = [48, 72, 120, 168, 216]  # Stunden
    z_entries = [2.0, 2.2, 2.4, 2.6]
    max_pairs_list = [2, 3, 4]
    
    results = []
    window = 720
    
    # Vectorized Rolling Z-Score Calculation
    r_df = pd.DataFrame(ratios)
    r_mean = r_df.rolling(window, min_periods=window).mean().values
    r_std = r_df.rolling(window, min_periods=window).std().values
    z_scores = np.where(r_std > 1e-8, (ratios - r_mean) / r_std, 0.0)
    
    for hp in holding_periods:
        for ze in z_entries:
            for mp in max_pairs_list:
                # Fast Simulation
                pnl = 0.0
                trades = 0
                wins = 0
                
                # Active position tracking: pair_idx -> [entry_time_idx, entry_ratio, direction]
                open_pos = {}
                
                for t in range(window, len(timestamps)):
                    current_z = z_scores[t]
                    
                    # Check exits
                    to_delete = []
                    for p_idx, pos_data in open_pos.items():
                        entry_t, entry_ratio, direction = pos_data
                        hold_hours = t - entry_t
                        curr_ratio = ratios[t, p_idx]
                        
                        # Ret %
                        ret = (curr_ratio - entry_ratio) / entry_ratio
                        if direction == -1: # Short spread
                            trade_pnl = -ret
                        else:
                            trade_pnl = ret
                            
                        # Exit conditions
                        z_val = current_z[p_idx]
                        is_mean_rev = (direction == 1 and z_val >= -0.5) or (direction == -1 and z_val <= 0.5)
                        is_hard_stop = abs(z_val) >= 3.8
                        is_time_stop = hold_hours >= hp
                        
                        if is_mean_rev or is_hard_stop or is_time_stop:
                            # Subtract fees (7 bps total)
                            net_trade_pnl = (trade_pnl * 2500.0) - (5000.0 * 0.0007)
                            pnl += net_trade_pnl
                            trades += 1
                            if net_trade_pnl > 0:
                                wins += 1
                            to_delete.append(p_idx)
                            
                    for p_idx in to_delete:
                        del open_pos[p_idx]
                        
                    # Check entries
                    if len(open_pos) < mp:
                        for p_idx in range(ratios.shape[1]):
                            if p_idx in open_pos:
                                continue
                            if len(open_pos) >= mp:
                                break
                                
                            z_val = current_z[p_idx]
                            if z_val >= ze: # Short Spread
                                open_pos[p_idx] = [t, ratios[t, p_idx], -1]
                            elif z_val <= -ze: # Long Spread
                                open_pos[p_idx] = [t, ratios[t, p_idx], 1]
                                
                win_rate = (wins / trades * 100) if trades > 0 else 0
                results.append({
                    'holding_hours': hp,
                    'z_entry': ze,
                    'max_pairs': mp,
                    'net_pnl': round(pnl, 2),
                    'total_trades': trades,
                    'win_rate': round(win_rate, 1)
                })
                
    df_res = pd.DataFrame(results).sort_values(by='net_pnl', ascending=False)
    
    print("\n" + "="*75)
    print("🏆 TOP 10 PARAMETER-KOMBINATIONEN (VEKTORISIERTES GRID SEARCH)")
    print("="*75)
    print(f"{'Haltedauer (h)':<15} | {'Z-Entry':<8} | {'Max Pairs':<10} | {'Net PnL (€)':<12} | {'Trades':<8} | {'Win Rate %':<10}")
    print("-" * 75)
    for _, r in df_res.head(10).iterrows():
        print(f"{int(r['holding_hours']):<15} | {r['z_entry']:<8.1f} | {int(r['max_pairs']):<10} | {r['net_pnl']:>10.2f}€ | {int(r['total_trades']):>8} | {r['win_rate']:>9.1f}%")
    print("="*75 + "\n")

if __name__ == "__main__":
    df_p = load_data()
    run_fast_grid_search(df_p)
