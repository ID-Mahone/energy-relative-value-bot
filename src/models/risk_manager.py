import numpy as np
import logging

logger = logging.getLogger(__name__)

class QuantRiskManager:
    def __init__(self, total_capital: float = 10000.0, max_trade_pct: float = 0.15, kelly_fraction: float = 0.25):
        self.total_capital = total_capital
        self.max_trade_pct = max_trade_pct
        self.kelly_fraction = kelly_fraction

    def calculate_position_size(self, win_rate: float, win_loss_ratio: float, stress_score: float) -> dict:
        """
        Berechnet das optimale Sizing via Fractional Kelly + Energy Stress Adjuster.
        """
        # Standard Kelly Formula: f* = p - (q / b)
        p = win_rate
        q = 1.0 - p
        b = win_loss_ratio
        
        kelly_full = p - (q / b) if b > 0 else 0.0
        
        # 1. Fractional Kelly (0.25x)
        kelly_adj = max(0.0, kelly_full * self.kelly_fraction)
        
        # 2. Dampen Sizing during Extreme Volatility (High Stress Score > 0.80)
        if stress_score > 0.80:
            vol_penalty = 0.70  # Reduziere Position um 30% bei extremem Stress
            kelly_adj *= vol_penalty
            logger.info(f"⚠️ High Energy Stress ({stress_score:.2f}) -> Volatility Penalty (-30%) angewendet.")

        # 3. Apply Hard Cap (max_trade_pct)
        final_pct = min(kelly_adj, self.max_trade_pct)
        allocated_capital = self.total_capital * final_pct

        return {
            "allocated_capital": round(allocated_capital, 2),
            "position_pct": round(final_pct * 100, 2),
            "kelly_full": round(kelly_full, 4),
            "kelly_fractional": round(kelly_adj, 4)
        }
