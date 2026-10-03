"""Module 6 - global LNG macro arbitrage layer (alert / paper mode, DOCUMENTATION.md §4v).

* :mod:`src.macro.trajectory_math` - great-circle geometry, hub / route / port registry, ETA arithmetic;
* :mod:`src.macro.pivot_detector` - :class:`~src.macro.pivot_detector.LngTrajectoryAnalyzer`: bounded rolling memory
  per MMSI, mid-voyage destination pivot (Asia → NW Europe) and floating storage / slow steaming detection.

The signal mapping (JKM-TTF spread, TTF calendar spread) lives in :mod:`src.signals.macro_engine`. Nothing here reads a
price or a return; the specification is frozen before any such contact.
"""
