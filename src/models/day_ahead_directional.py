import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class DayAheadRegimeTrader:
    def __init__(self, target_stock: str = "RWE.DE", stress_threshold: float = 1.0, peak_price_threshold: float = 90.0):
        self.target_stock = target_stock
        self.stress_threshold = stress_threshold
        self.peak_price_threshold = peak_price_threshold

    def evaluate_t1_signals(self, df_signals: pd.DataFrame) -> dict:
        """
        Analysiert die T+1 ENTSO-E Signale auf Intraday Peak Stress und Dunkelflauten.
        Liefert Tradingsignal (1 = BUY, 0 = HOLD/FLAT) und Konfidenz zurück.
        """
        if df_signals is None or df_signals.empty:
            logger.warning("⚠️ Keine Signal-Daten zur Auswertung vorhanden.")
            return {"action": "HOLD", "signal": 0, "confidence": 0.0, "reason": "No data"}

        # Wir betrachten die aktuellsten T+1 Stundenwerte (morgiger Tag)
        latest_window = df_signals.tail(24)

        max_power_price = latest_window['power_price_eur_mwh'].max() if 'power_price_eur_mwh' in latest_window.columns else 0.0
        avg_stress_score = latest_window['energy_stress_score'].mean() if 'energy_stress_score' in latest_window.columns else 0.0
        max_res_load_z = latest_window['res_load_zscore'].max() if 'res_load_zscore' in latest_window.columns else 0.0

        logger.info(f"📊 T+1 Signal Analyse:")
        logger.info(f"   - Max Power Price: {max_power_price:.2f} EUR/MWh")
        logger.info(f"   - Avg Stress Score: {avg_stress_score:.3f}")
        logger.info(f"   - Max Res. Load Z-Score: {max_res_load_z:.3f}")

        # REGIME EXECUTION LOGIK:
        # Long-Einstieg nur wenn Stress-Score hoch UND Peak-Preise / Residuallast-Spike vorliegen
        if (avg_stress_score > self.stress_threshold or max_res_load_z > 1.2) and max_power_price >= self.peak_price_threshold:
            confidence = min(1.0, (avg_stress_score / 2.0) + (max_power_price / 200.0))
            reason = f"Dunkelflaute/Peak-Spike erkannt (Peak: {max_power_price:.1f} EUR/MWh, Stress: {avg_stress_score:.2f})"
            logger.info(f"🟢 STRONG BUY SIGNAL für {self.target_stock} ({reason})")
            return {"action": "BUY", "signal": 1, "confidence": confidence, "reason": reason}

        logger.info(f"⚪ NEUTRAL / HOLD SIGNAL für {self.target_stock} (Kein signifikanter T+1 Stress-Spike).")
        return {"action": "HOLD", "signal": 0, "confidence": 0.0, "reason": "Normal Market Regime"}
