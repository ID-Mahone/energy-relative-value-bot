import numpy as np

class KellyPositionSizer:
    """Berechnet die optimale Positionsgröße basierend auf dem Kelly-Kriterium."""

    def __init__(self, half_kelly: bool = True, max_position_pct: float = 0.25):
        self.half_kelly = half_kelly
        self.max_position_pct = max_position_pct  # Strikte Obergrenze pro Trade (z.B. max 25% Portfolio)

    def calculate_position_size(self, win_rate: float, avg_win: float, avg_loss: float, portfolio_value: float) -> float:
        """
        Berechnet den Allokationsbetrag in EUR.
        """
        if avg_loss <= 0 or win_rate <= 0:
            return 0.0

        b = avg_win / abs(avg_loss)  # Win/Loss Ratio
        p = win_rate
        q = 1.0 - p

        f_star = (p * b - q) / b

        if f_star <= 0:
            return 0.0  # Keinen Trade eingehen bei negativem Erwartungswert

        # Safety Scaling: Half-Kelly
        allocation_fraction = f_star * 0.5 if self.half_kelly else f_star
        
        # Capping auf maximal erlaubte Positionsgröße
        allocation_fraction = min(allocation_fraction, self.max_position_pct)

        target_allocation_eur = portfolio_value * allocation_fraction
        return round(target_allocation_eur, 2)

if __name__ == "__main__":
    sizer = KellyPositionSizer(half_kelly=True)
    # Beispiel mit Werten aus unserem RWE/ENGIE Backtest (Win Rate 58.3%, Avg Win 1.2%, Avg Loss 0.8%)
    alloc = sizer.calculate_position_size(win_rate=0.583, avg_win=0.012, avg_loss=0.008, portfolio_value=100000.0)
    print(f" Kelly Position Allocation für 100k Depot: {alloc:.2f} EUR")
