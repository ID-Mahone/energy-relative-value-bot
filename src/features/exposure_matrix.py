"""Defines operational exposure to weather vectors and geographic clusters per utility ticker."""

UTILITY_EXPOSURE = {
    "RWE.DE": {
        "cluster": "NORTH_SEA",
        "w_wind": 0.65, "w_solar": 0.20, "w_hdd": 0.15
    },
    "ORSTED.CO": {
        "cluster": "NORTH_SEA",
        "w_wind": 0.85, "w_solar": 0.10, "w_hdd": 0.05
    },
    "SSE.L": {
        "cluster": "NORTH_SEA",
        "w_wind": 0.75, "w_solar": 0.05, "w_hdd": 0.20
    },
    "DRX.L": {
        "cluster": "NORTH_SEA",
        "w_wind": 0.30, "w_solar": 0.10, "w_hdd": 0.60
    },
    "IBE.MC": {
        "cluster": "IBERIA",
        "w_wind": 0.40, "w_solar": 0.50, "w_hdd": 0.10
    },
    "EDP.LS": {
        "cluster": "IBERIA",
        "w_wind": 0.45, "w_solar": 0.45, "w_hdd": 0.10
    },
    "ENGI.PA": {
        "cluster": "FRANCE_CENTRAL",
        "w_wind": 0.25, "w_solar": 0.15, "w_hdd": 0.60
    },
    "ENEL.MI": {
        "cluster": "FRANCE_CENTRAL",
        "w_wind": 0.30, "w_solar": 0.40, "w_hdd": 0.30
    },
    "VER.VI": {
        "cluster": "NORDICS_ALPS",
        "w_wind": 0.35, "w_solar": 0.15, "w_hdd": 0.50
    },
    "FORTUM.HE": {
        "cluster": "NORDICS_ALPS",
        "w_wind": 0.40, "w_solar": 0.10, "w_hdd": 0.50
    }
}
