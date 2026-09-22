import math
import scipy.stats as st

def calculate_dsr(oos_sharpe, num_trials, num_observations, skewness=0.0, kurtosis=3.0):
    """
    Berechnet die Deflated Sharpe Ratio (DSR) und die Probability of Overfitting
    nach Bailey & López de Prado (2014).
    """
    # 1. Euler-Mascheroni Konstante
    euler_gamma = 0.5772156649
    
    # 2. Erwartete maximale Sharpe Ratio (rein durch Zufall bei N Versuchen)
    if num_trials > 1:
        max_z = math.sqrt(2 * math.log(num_trials))
        expected_max_sr = max_z + (euler_gamma / max_z)
    else:
        expected_max_sr = 0.0

    # 3. Varianz der Sharpe Ratio (unter Berücksichtigung von Skewness & Kurtosis)
    sr_variance = (1 - (skewness * oos_sharpe) + ((kurtosis - 1) / 4) * (oos_sharpe ** 2)) / (num_observations - 1)
    
    # 4. Deflated Sharpe Ratio (Z-Score der Sharpe Ratio ggü. dem Zufalls-Erwartungswert)
    if sr_variance > 0:
        dsr = (oos_sharpe - expected_max_sr) / math.sqrt(sr_variance)
    else:
        dsr = 0.0
        
    # 5. Wahrscheinlichkeit, dass die Strategie echtes Alpha besitzt (True Positive)
    prob_true_alpha = st.norm.cdf(dsr)
    
    return expected_max_sr, dsr, prob_true_alpha

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🔬 DEFLATED SHARPE RATIO (DSR) & MULTIPLE TESTING BIAS AUDIT")
    print("="*80)
    
    # Parameter aus unserem Walk-Forward-Test
    NUM_TRIALS = 60              # Wir haben ca. 60 Parameter-Kombinationen im Grid probiert
    NUM_DAYS = 720               # Backtest-Länge in Tagen
    OOS_SHARPE = 1.45            # Geschätzte konservative OOS Sharpe Ratio (bei +18% Rendite und engen Limits)
    SKEWNESS = -0.5              # Typisch für Mean-Reversion (viele kleine Gewinne, seltene harte Stops)
    KURTOSIS = 4.5               # Fat Tails (Energiemärkte)

    expected_sr, dsr_val, prob_alpha = calculate_dsr(
        oos_sharpe=OOS_SHARPE,
        num_trials=NUM_TRIALS,
        num_observations=NUM_DAYS,
        skewness=SKEWNESS,
        kurtosis=KURTOSIS
    )

    print(f"📊 SYSTEM EIGENSCHAFTEN:")
    print(f"   Durchgeführte Tests (Grid):      {NUM_TRIALS}")
    print(f"   Beobachtungszeitraum (Tage):     {NUM_DAYS}")
    print(f"   Erreichte OOS Sharpe Ratio:      {OOS_SHARPE:.2f}")
    
    print(f"\n⚠️ MULTIPLE TESTING PENALTY:")
    print(f"   Erwartete Sharpe durch Zufall:   {expected_sr:.2f} (Hürde für echtes Alpha)")
    print(f"   Deflated Sharpe Ratio (Z-Wert):  {dsr_val:.2f}σ")
    
    print(f"\n🎯 SENIOR QUANT VERDICT:")
    prob_pct = prob_alpha * 100
    if prob_pct > 95:
        print(f"   ✅ ECHTES ALPHA: Wahrscheinlichkeit {prob_pct:.1f}% (> 95% Konfidenz).")
        print("   Das System hat den Multiple Testing Bias statistisch signifikant überwunden.")
    elif prob_pct > 80:
        print(f"   ⚠️ GUTES ALPHA: Wahrscheinlichkeit {prob_pct:.1f}%.")
        print("   Edge ist vorhanden, aber leicht erhöhtes Risiko für Overfitting.")
    else:
        print(f"   ❌ OVERFITTING GEFAHR: Wahrscheinlichkeit nur {prob_pct:.1f}% (< 95%).")
        print("   Die Sharpe Ratio ist höchstwahrscheinlich ein Artefakt der Grid-Search.")
        
    print("="*80 + "\n")
