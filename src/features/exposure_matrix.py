"""Operational exposure of each utility to weather vectors and geographic clusters."""

from __future__ import annotations

from typing import Final, TypedDict


class UtilityExposure(TypedDict):
    """Weather cluster and generation/demand weights of one utility."""

    cluster: str
    w_wind: float
    w_solar: float
    w_hdd: float


UTILITY_EXPOSURE: Final[dict[str, UtilityExposure]] = {
    "RWE.DE": {"cluster": "NORTH_SEA", "w_wind": 0.65, "w_solar": 0.20, "w_hdd": 0.15},
    "ORSTED.CO": {"cluster": "NORTH_SEA", "w_wind": 0.85, "w_solar": 0.10, "w_hdd": 0.05},
    "SSE.L": {"cluster": "NORTH_SEA", "w_wind": 0.75, "w_solar": 0.05, "w_hdd": 0.20},
    "DRX.L": {"cluster": "NORTH_SEA", "w_wind": 0.30, "w_solar": 0.10, "w_hdd": 0.60},
    "IBE.MC": {"cluster": "IBERIA", "w_wind": 0.40, "w_solar": 0.50, "w_hdd": 0.10},
    "EDP.LS": {"cluster": "IBERIA", "w_wind": 0.45, "w_solar": 0.45, "w_hdd": 0.10},
    "ENGI.PA": {"cluster": "FRANCE_CENTRAL", "w_wind": 0.25, "w_solar": 0.15, "w_hdd": 0.60},
    "ENEL.MI": {"cluster": "FRANCE_CENTRAL", "w_wind": 0.30, "w_solar": 0.40, "w_hdd": 0.30},
    "VER.VI": {"cluster": "NORDICS_ALPS", "w_wind": 0.35, "w_solar": 0.15, "w_hdd": 0.50},
    "FORTUM.HE": {"cluster": "NORDICS_ALPS", "w_wind": 0.40, "w_solar": 0.10, "w_hdd": 0.50},
}
