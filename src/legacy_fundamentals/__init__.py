"""QUARANTINE: fundamental-data modules restored from the git history (branch feature/fundamental-power-signals).

The modules in this package were deleted in 5b4ea5c ("institutional-grade risk engine") or only ever lived in
``stash@{0}``. They are restored **verbatim** - the only edits are the import-line substitutions listed in
``PROVENANCE.json`` (the deleted ``src/utils/config.py`` is replaced by :mod:`src.legacy_fundamentals._paths`).
``tests/test_legacy_fundamentals.py`` enforces both rules below and pins the known defects as characterisation tests.

Rules:
    1. Nothing outside this package may import it - neither the live engine (``src/execution``) nor research
       (``src/research``, ``src/backtest``, ``src/analysis``). Components worth keeping are re-implemented in new,
       typed, causally-timed modules and validated there.
    2. The files are never edited in place (provenance check). A fix is a new module, not a patch here.
    3. ``backtest_day_ahead`` evaluates an equity strategy: running it on real data is a hypothesis test and must be
       pre-registered in ``data/dsr_trial_log.json`` first (next trial N = 6). Only synthetic tests run it.

Audit and defect list: ``docs/FUNDAMENTAL_AUDIT.md``. Live plumbing check (writes to a temp dir only):
``python -m src.legacy_fundamentals.smoke_live``.
"""
