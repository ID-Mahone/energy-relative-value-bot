"""Terminal components of ``app.py``: maritime GIS, LNG draught analytics, REMIT incident ticker, storage monitor.

Every component splits into pure data functions (tested without a Streamlit runtime) and a ``render_*`` function
that draws them. They read persisted logs and frozen registries only; none of them reads a price or a return.
"""
