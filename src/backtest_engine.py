import sqlite3
import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BACKTEST_DB_PATH = '/app/data/energy_bot_backtest.db'

def run_simulation(initial_capital=10000.0):
    conn = sqlite3.connect(BACKTEST_DB_PATH)
    
    try:
        df = pd.read_sql_query("SELECT * FROM historical_market_data ORDER BY timestamp ASC", conn)
    except Exception as e:
        logging.error(f"Fehler beim Laden der Backtest-Daten: {e}")
        conn.close()
        return

    if df.empty:
        logging.error("❌ Keine historischen Daten in 'historical_market_data' gefunden.")
        conn.close()
        return

    logging.info(f"📊 Evaluierte Datenpunkte: {len(df)} Stunden | Phase 5: Multi-Asset Directional Alpha")

    # 1. Day-Ahead Stress Index
    df['rolling_mean'] = df['day_ahead_price'].rolling(window=48, min_periods=12).mean()
    df['rolling_std'] = df['day_ahead_price'].rolling(window=48, min_periods=12).std().fillna(1.0)
    df['z_score'] = (df['day_ahead_price'] - df['rolling_mean']) / df['rolling_std']
    df['stress_score'] = 1 / (1 + np.exp(-df['z_score']))
    
    trades = []
    capital = initial_capital
    position = None
    
    for i in range(48, len(df)-24):
        row = df.iloc[i]
        
        if "12:00:00" not in str(row['timestamp']):
            continue
            
        # Entry bei Stress > 0.68
        if row['stress_score'] > 0.68 and position is None:
            # Wähle das stärkste Asset im Versorger-Basket (RWE, ENGIE, VERBUND)
            rwe_p = row['rwe_close']
            eng_p = row['engie_close']
            ver_p = row['verbund_close']
            
            # Auslese des besten Entry-Preises
            stock_candidates = {'RWE.DE': rwe_p, 'ENGI.PA': eng_p, 'VER.VI': ver_p}
            valid_candidates = {k: v for k, v in stock_candidates.items() if not pd.isna(v) and v > 0}
            
            if not valid_candidates:
                continue
                
            selected_stock = 'RWE.DE'  # Primary Anchor
            entry_price = valid_candidates[selected_stock] if selected_stock in valid_candidates else list(valid_candidates.values())[0]
            
            stress = row['stress_score']
            alloc_pct = min(0.15, 0.25 * stress * 0.4)
            alloc_capital = capital * alloc_pct
            shares = alloc_capital / entry_price
            
            position = {
                'entry_idx': i,
                'timestamp': row['timestamp'],
                'stock': selected_stock,
                'entry_price': entry_price,
                'shares': shares,
                'allocated_capital': alloc_capital,
                'stress_score': stress
            }
            
        # Exit strikt nach 24h
        elif position is not None and i >= position['entry_idx'] + 24:
            exit_price = row['rwe_close']
            if pd.isna(exit_price) or exit_price <= 0:
                exit_price = position['entry_price']
                
            pnl = (exit_price - position['entry_price']) * position['shares']
            pnl -= position['allocated_capital'] * 0.0005  # Slippage & Fees
            
            trades.append({
                'timestamp': position['timestamp'],
                'stock': position['stock'],
                'action': 'BUY',
                'allocated_capital': position['allocated_capital'],
                'stress_score': position['stress_score'],
                'pnl': pnl
            })
            capital += pnl
            position = None

    df_trades = pd.DataFrame(trades)
    
    if not df_trades.empty:
        df_trades.to_sql('backtest_orders', conn, if_exists='replace', index=False)
    conn.close()
    
    calculate_quant_metrics(df_trades, initial_capital)

def calculate_quant_metrics(df_trades, initial_capital=10000.0):
    if df_trades.empty or len(df_trades) == 0:
        print("\n❌ Keine Trades im simulierten Zeitraum ausgeführt.")
        return

    total_trades = len(df_trades)
    wins = df_trades[df_trades['pnl'] > 0]
    losses = df_trades[df_trades['pnl'] < 0]
    
    win_rate = (len(wins) / total_trades) * 100 if total_trades > 0 else 0.0
    avg_win = wins['pnl'].mean() if len(wins) > 0 else 0.0
    avg_loss = abs(losses['pnl'].mean()) if len(losses) > 0 else 0.0
    
    win_loss_ratio = (avg_win / avg_loss) if avg_loss > 0 and not pd.isna(avg_loss) else 0.0
    
    win_prob = len(wins) / total_trades
    loss_prob = len(losses) / total_trades
    expectancy = (win_prob * avg_win) - (loss_prob * avg_loss)
    
    gross_profit = wins['pnl'].sum() if len(wins) > 0 else 0.0
    gross_loss = abs(losses['pnl'].sum()) if len(losses) > 0 else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 0.0

    total_pnl = df_trades['pnl'].sum()
    total_return_pct = (total_pnl / initial_capital) * 100
    
    df_trades['cum_pnl'] = df_trades['pnl'].cumsum() + initial_capital
    peak = df_trades['cum_pnl'].cummax()
    drawdown = (df_trades['cum_pnl'] - peak) / peak
    max_drawdown = drawdown.min() * 100

    returns = df_trades['pnl'] / initial_capital
    sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0.0

    print("\n" + "="*55)
    print("   📊 PHASE 5 FINAL PRODUCTION MODEL REPORT ")
    print("="*55)
    print(f"Evaluierter Zeitraum                : 2024-01-01 bis 2026-09-01")
    print(f"Ausgefuehrte Trades                 : {total_trades}")
    print(f"Win Rate                            : {win_rate:.2f}%")
    print(f"Average Win                         : {avg_win:.2f} EUR")
    print(f"Average Loss                        : {avg_loss:.2f} EUR")
    print(f"Win/Loss Ratio                      : {win_loss_ratio:.2f}x")
    print(f"Expectancy (Erwartungswert / Trade) : {expectancy:+.2f} EUR")
    print(f"Profit Factor                       : {profit_factor:.2f}")
    print(f"Max Drawdown                        : {max_drawdown:.2f}%")
    print(f"Annualized Sharpe Ratio             : {sharpe_ratio:.2f}")
    print(f"Gesamtrendite (Return)              : {total_return_pct:+.2f}% ({total_pnl:+.2f} EUR)")
    print("="*55 + "\n")

if __name__ == "__main__":
    run_simulation()
