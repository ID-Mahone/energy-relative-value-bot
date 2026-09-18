import numpy as np
import pandas as pd

def calculate_half_life(series: pd.Series) -> float:
    """
    Calculates Ornstein-Uhlenbeck Half-Life of mean reversion:
    dy(t) = lambda * (y(t-1) - mu) * dt + eps
    Half-life = -ln(2) / lambda
    """
    ts = series.dropna()
    if len(ts) < 48:
        return 24.0  # Fallback default (24 hours)

    lag = ts.shift(1)
    delta = ts - lag
    
    # Remove NaN values
    valid_idx = lag.dropna().index.intersection(delta.dropna().index)
    lag_clean = lag.loc[valid_idx]
    delta_clean = delta.loc[valid_idx]

    # Linear Regression (Delta ~ Lag)
    X = np.vstack([lag_clean, np.ones(len(lag_clean))]).T
    gamma, _ = np.linalg.lstsq(X, delta_clean, rcond=None)[0]

    if gamma >= 0:
        return 48.0  # Non-stationary / Trend regime fallback max limit

    half_life = -np.log(2) / gamma
    return float(np.clip(half_life, 6.0, 72.0))
