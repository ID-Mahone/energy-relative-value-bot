import numpy as np
import pandas as pd


def calculate_half_life(series: pd.Series) -> float:
    """Calculates Ornstein-Uhlenbeck half-life of mean reversion safely."""
    clean_series = series.dropna()
    if len(clean_series) < 20 or clean_series.std() < 1e-5:
        return 24.0

    lagged = clean_series.shift(1).iloc[1:]
    delta = (clean_series - lagged).iloc[1:]
    lagged_clean = lagged.iloc[:-1]

    if lagged_clean.std() < 1e-5:
        return 24.0

    X = np.vstack([lagged_clean.values, np.ones(len(lagged_clean))]).T
    
    try:
        gamma, _ = np.linalg.lstsq(X, delta.values, rcond=None)[0]
        if gamma >= 0:
            return 24.0
        
        half_life = -np.log(2) / gamma
        return float(np.clip(half_life, 4.0, 72.0))
    except Exception:
        return 24.0
