import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class SignalGenerator:
    def __init__(self):
        pass

    def generate_live_signal(self, df_features: pd.DataFrame) -> dict:
        latest = df_features.iloc[-1]
        
        # Aggregation über die letzten 24h für T+1 Indikatoren
        last_24h = df_features.tail(96) if len(df_features) >= 96 else df_features
        max_power = last_24h['power_price'].max() if 'power_price' in last_24h else 0.0
        avg_stress = last_24h['energy_stress_score'].mean() if 'energy_stress_score' in last_24h else 0.0
        max_res_z = last_24h['res_load_zscore'].max() if 'res_load_zscore' in last_24h else 0.0
        css_z = latest.get('css_zscore', 0.0)

        # Logik für Signal-Erkennung
        if max_power > 250.0 or avg_stress > 0.60:
            action = "STRONG BUY"
            target_stock = "RWE.DE"
            reason = f"Dunkelflaute/Peak-Spike erkannt (Peak: {max_power:.1f} EUR/MWh, Stress: {avg_stress:.2f})"
        elif css_z > 1.5:
            action = "BUY"
            target_stock = "ENGI.PA"
            reason = f"Hoher Clean Spread Margin Spike (CSS Z-Score: {css_z:.2f}σ)"
        else:
            action = "HOLD"
            target_stock = "NONE"
            reason = "Keine extremen Marktbedingungen identifiziert"

        logger.info(f"🟢 {action} SIGNAL für {target_stock} ({reason})")

        return {
            "action": action,
            "target_stock": target_stock,
            "reason": reason,
            "stress_score": float(avg_stress),
            "css_zscore": float(css_z),
            "res_load_zscore": float(max_res_z),
            "recommended_leverage": 1.0 if action == "BUY" else 1.5
        }
