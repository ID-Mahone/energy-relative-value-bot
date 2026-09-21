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
    print("📥 Lade Preis- & Fundamentaldaten für Walk-Forward Engine...")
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
    
    # Subsystem 2 CSS Veto Data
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

def simulate_segment(ratios, z_scores, css_veto_mask, start_idx, end_idx, hp, ze, mp):
    pnl = 0.0
    trades = 0
    wins = 0
    open_pos = {}
    
    for t in range(start_idx, end_idx):
        current_z = z_scores[t]
        is_css_veto = css_veto_mask[t] if t < len(css_veto_mask) else False
        
        # Exits
        to_delete = []
        for p_idx, pos_data in open_pos.items():
            entry_t, entry_ratio, direction = pos_data
            hold_hours = t - entry_t
            curr_ratio = ratios[t, p_idx]
            
            ret = (curr_ratio - entry_ratio) / entry_ratio
            trade_pnl = -ret if direction == -1 else ret
            
            z_val = current_z[p_idx]
            is_mean_rev = (direction == 1 and z_val >= -0.5) or (direction == -1 and z_val <= 0.5)
            is_hard_stop = abs(z_val) >= 3.8
            is_time_stop = hold_hours >= hp
            
            if is_mean_rev or is_hard_stop or is_time_stop:
                net_trade_pnl = (trade_pnl * 2500.0) - (5000.0 * 0.0007)
                pnl += net_trade_pnl
                trades += 1
                if net_trade_pnl > 0:
                    wins += 1
                to_delete.append(p_idx)
                
        for p_idx in to_delete:
            del open_pos[p_idx]
            
        # Entries (Blockieren wenn CSS Veto aktiv)
        if len(open_pos) < mp and not is_css_veto:
            for p_idx in range(ratios.shape[1]):
                if p_idx in open_pos:
                    continue
                if len(open_pos) >= mp:
                    break
                    
                z_val = current_z[p_idx]
                if z_val >= ze:
                    open_pos[p_idx] = [t, ratios[t, p_idx], -1]
                elif z_val <= -ze:
                    open_pos[p_idx] = [t, ratios[t, p_idx], 1]
                    
    return pnl, trades, wins

def run_walk_forward():
    df_prices, df_css = load_data()
    tickers = list(df_prices.columns)
    n_tickers = len(tickers)
    
    ratio_matrices = []
    for i in range(n_tickers):
        for j in range(i + 1, n_tickers):
            s1, s2 = tickers[i], tickers[j]
            ratio_matrices.append(df_prices[s1].values / df_prices[s2].values)
            
    ratios = np.column_stack(ratio_matrices)
    
    window = 720
    r_df = pd.DataFrame(ratios)
    r_mean = r_df.rolling(window, min_periods=window).mean().values
    r_std = r_df.rolling(window, min_periods=window).std().values
    z_scores = np.where(r_std > 1e-8, (ratios - r_mean) / r_std, 0.0)
    
    # CSS Veto Array auf Index matchen
    css_veto_mask = np.zeros(len(df_prices), dtype=bool)
    if not df_css.empty:
        common_idx = df_prices.index.intersection(df_css.index)
        veto_times = df_css.loc[common_idx][abs(df_css.loc[common_idx, 'css_zscore']) >= 1.5].index
        css_veto_mask[df_prices.index.isin(veto_times)] = True
    
    # WALK-FORWARD PARAMETER (90 TAGE TRAIN / 30 TAGE TEST)
    train_hours = 90 * 24   # 90 Tage In-Sample
    test_hours = 30 * 24    # 30 Tage Out-of-Sample
    
    grid_hp = [48, 72]
    grid_ze = [2.2, 2.4, 2.6]
    grid_mp = [2, 3]
    
    total_candles = len(df_prices)
    current_start = window
    
    oos_results = []
    step = 1
    
    print("\n🔄 STARTE WALK-FORWARD MIT SUBSYSTEM-2 VETO (90d Train / 30d Test)...")
    print("="*90)
    
    while current_start + train_hours + test_hours <= total_candles:
        train_start = current_start
        train_end = current_start + train_hours
        test_start = train_end
        test_end = test_start + test_hours
        
        # 1. IN-SAMPLE OPTIMIERUNG
        best_pnl = -999999
        best_params = (48, 2.4, 3)
        
        for hp in grid_hp:
            for ze in grid_ze:
                for mp in grid_mp:
                    pnl, _, _ = simulate_segment(ratios, z_scores, css_veto_mask, train_start, train_end, hp, ze, mp)
                    if pnl > best_pnl:
                        best_pnl = pnl
                        best_params = (hp, ze, mp)
                        
        # 2. OUT-OF-SAMPLE TEST
        opt_hp, opt_ze, opt_mp = best_params
        oos_pnl, oos_trades, oos_wins = simulate_segment(ratios, z_scores, css_veto_mask, test_start, test_end, opt_hp, opt_ze, opt_mp)
        
        start_date_str = str(df_prices.index[test_start].strftime("%Y-%m-%d"))
        end_date_str = str(df_prices.index[test_end-1].strftime("%Y-%m-%d"))
        
        oos_results.append({
            'step': step,
            'period': f"{start_date_str} -> {end_date_str}",
            'opt_params': f"HP={opt_hp}h, Z={opt_ze}, MP={opt_mp}",
            'is_pnl': round(best_pnl, 2),
            'oos_pnl': round(oos_pnl, 2),
            'trades': oos_trades,
            'win_rate': round((oos_wins/oos_trades*100), 1) if oos_trades > 0 else 0.0
        })
        
        current_start += test_hours
        step += 1
        
    df_oos = pd.DataFrame(oos_results)
    
    print(f"{'Step':<5} | {'OOS Zeitraum':<23} | {'Params (IS)':<18} | {'IS PnL (€)':<11} | {'OOS PnL (€)':<11} | {'Trades':<6} | {'Win %':<6}")
    print("-" * 90)
    for _, r in df_oos.iterrows():
        print(f"{r['step']:<5} | {r['period']:<23} | {r['opt_params']:<18} | {r['is_pnl']:>9.2f}€ | {r['oos_pnl']:>9.2f}€ | {r['trades']:>6} | {r['win_rate']:>5.1f}%")
    print("="*90)
    
    total_oos_pnl = df_oos['oos_pnl'].sum()
    positive_steps = len(df_oos[df_oos['oos_pnl'] > 0])
    print(f"\n🎯 VALIDIERTER OUT-OF-SAMPLE ERTRAG: {total_oos_pnl:.2f} € | Positive Blöcke: {positive_steps}/{len(df_oos)}")
    print("="*90 + "\n")

if __name__ == "__main__":
    run_walk_forward()
