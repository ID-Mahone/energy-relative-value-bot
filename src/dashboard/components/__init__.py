"""Terminal components of ``app.py``: maritime GIS, LNG draught analytics, REMIT incident ticker, storage monitor,
live signal feed, paper trading & PnL and the quantamental stat-arb book.

Every component splits into pure data functions (tested without a Streamlit runtime) and a ``render_*`` function
that draws them. They read persisted logs and frozen registries only; none of them requests a price. The one exception
in content is ``paper_pnl``: it shows the prices and PnL the paper trader (``src.execution.paper_trader``) recorded in
its ledger - read from that file, never fetched by the dashboard. ``statarb_portfolio`` computes on the frozen router
priors and a placeholder covariance (module 5.5, no price, no return, no order) and imports the CVXPY optimizer lazily.
"""
