"""IBKR execution skeleton (src/execution/ibkr_client.py, DOCUMENTATION.md §4w).

Offline and socket-free: the module is parsed to prove it never connects or places an order; plans are built from
synthetic weights and prices; ``ib_insync`` objects are built only if the library is installed.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import logging
import math
from pathlib import Path

import pandas as pd
import pytest

from src.execution import equity_router as er
from src.execution import ibkr_client as ib
from src.execution import optimizer as opt

ROOT = Path(__file__).resolve().parents[1]
FROZEN_EXECUTION_SHA256 = "fcb7b20fd8411948e6918fb2b2d3d033d6cb9b417feaafb9092215ce7e84f35a"
NOW = pd.Timestamp("2026-10-05T08:00:00Z")
NAV = 1_000_000.0
PRICES = {"RWE.DE": 38.0, "EOAN.DE": 15.5, "UN01.DE": 44.6, "ENGI.PA": 19.8, "ENEL.MI": 8.6, "FORTUM.HE": 15.9,
          "ORSTED.CO": 120.0, "EQNR.OL": 250.0, "SHELL.AS": 31.0, "TTE.PA": 55.0, "ENI.MI": 15.2, "REP.MC": 13.5,
          "BP.L": 4.1, "OMV.VI": 45.0}
FX = {"NOK": 0.085, "DKK": 0.134, "GBP": 1.17}


def engine(*, tripped: bool = False, audit: Path | None = None,
           config: ib.IbkrConnectionConfig | None = None) -> ib.IBKRExecutionEngine:
    return ib.IBKRExecutionEngine(config=config or ib.IbkrConnectionConfig(), kill_switch=lambda: tripped,
                                  clock=lambda: NOW, audit_path=audit)


# =====================================================================================================================
# Static guarantees
# =====================================================================================================================
def test_specification_is_frozen_and_live_routing_is_off() -> None:
    assert ib.EXECUTION_SPEC.sha256() == ib.FROZEN_EXECUTION_SPEC_SHA256 == FROZEN_EXECUTION_SHA256
    assert ib.verify_spec() == [] and ib.LIVE_ORDER_ROUTING_ENABLED is False
    assert ib.EXECUTION_SPEC.mode == "dry_run_only"


def test_module_never_connects_or_places_orders() -> None:
    tree = ast.parse((ROOT / "src" / "execution" / "ibkr_client.py").read_text(encoding="utf-8"))
    called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    called |= {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not called & {"connect", "connectAsync", "placeOrder", "IB", "reqMktData", "run"}


def test_live_submission_and_transmitting_stubs_are_refused() -> None:
    plan = engine().build_plan({"RWE.DE": 0.1, "EOAN.DE": -0.1}, nav_eur=NAV, prices=PRICES)
    with pytest.raises(ib.LiveTradingDisabledError):
        engine().submit(plan, dry_run=False)
    with pytest.raises(ib.LiveTradingDisabledError):
        ib.OrderStub(**{**dataclasses.asdict(plan.orders[0]), "transmit": True})


# =====================================================================================================================
# Translation
# =====================================================================================================================
def test_weights_become_truncated_share_orders() -> None:
    plan = engine().build_plan({"RWE.DE": 0.1, "EQNR.OL": -0.1}, nav_eur=NAV, prices=PRICES, fx_to_eur=FX)
    assert plan.refused is None and len(plan.orders) == 2
    rwe, eqnr = (next(o for o in plan.orders if o.ticker == t) for t in ("RWE.DE", "EQNR.OL"))
    assert (rwe.action, rwe.quantity, rwe.target_shares) == ("BUY", 2631, 2631)              # trunc(100 000 / 38)
    assert (eqnr.action, eqnr.quantity, eqnr.target_shares) == ("SELL", 4705, -4705)         # trunc(100 000 / 21.25)
    assert eqnr.opens_short and not rwe.opens_short and eqnr.currency == "NOK" and eqnr.primary_exchange == "OSE"
    assert all(abs(o.notional_eur) <= abs(o.target_weight) * NAV for o in plan.orders)       # never above the weight
    assert abs(plan.residual_net_eur) < PRICES["RWE.DE"] + PRICES["EQNR.OL"] * FX["NOK"]     # < one share per leg
    assert all(o.transmit is False and o.exchange == "SMART" and o.time_in_force == "DAY" for o in plan.orders)


def test_marketable_limits_and_market_orders() -> None:
    weights = {"RWE.DE": 0.1, "EOAN.DE": -0.1}
    limit = engine().build_plan(weights, nav_eur=NAV, prices=PRICES)
    buy, sell = (next(o for o in limit.orders if o.action == a) for a in ("BUY", "SELL"))
    assert buy.limit_price == pytest.approx(38.0 * 1.001) and sell.limit_price == pytest.approx(15.5 * 0.999)
    market = engine().build_plan(weights, nav_eur=NAV, prices=PRICES, order_type="MKT")
    assert all(o.order_type == "MKT" and o.limit_price is None for o in market.orders)
    with pytest.raises(ib.ExecutionInputError):
        engine().build_plan(weights, nav_eur=NAV, prices=PRICES, order_type="STP")
    with pytest.raises(ib.ExecutionInputError):
        engine().build_plan(weights, nav_eur=0.0, prices=PRICES)


def test_orders_are_deltas_to_the_current_book() -> None:
    plan = engine().build_plan({"RWE.DE": 0.1, "EOAN.DE": -0.1}, nav_eur=NAV, prices=PRICES,
                               current_positions={"RWE.DE": 2000, "EOAN.DE": 1000, "TTE.PA": 300})
    by = {o.ticker: o for o in plan.orders}
    assert (by["RWE.DE"].action, by["RWE.DE"].quantity) == ("BUY", 631)
    assert (by["EOAN.DE"].action, by["EOAN.DE"].quantity, by["EOAN.DE"].opens_short) == ("SELL", 7451, True)
    assert (by["TTE.PA"].action, by["TTE.PA"].quantity, by["TTE.PA"].target_shares) == ("SELL", 300, 0)   # flatten


def test_small_orders_are_skipped_but_a_full_close_is_not() -> None:
    plan = engine().build_plan({"RWE.DE": 0.1, "EOAN.DE": -0.1}, nav_eur=NAV, prices=PRICES,
                               current_positions={"RWE.DE": 2625, "OMV.VI": 2})
    assert [t for t, _ in plan.skipped] == ["RWE.DE"]                         # 6 shares ≈ 228 EUR < 500 EUR
    assert any(o.ticker == "OMV.VI" and o.target_shares == 0 for o in plan.orders)   # 90 EUR close still goes out


def test_pence_and_fx_conversion() -> None:
    assert ib.to_major_unit("BP.L", 410.0) == pytest.approx(4.10) and ib.to_major_unit("RWE.DE", 38.0) == 38.0
    plan = engine().build_plan({"BP.L": -0.05, "RWE.DE": 0.05}, nav_eur=NAV, prices=PRICES, fx_to_eur=FX)
    bp = next(o for o in plan.orders if o.ticker == "BP.L")
    assert bp.quantity == math.trunc(50_000 / (4.1 * 1.17)) and bp.ibkr_symbol == "BP." and bp.currency == "GBP"


# =====================================================================================================================
# Fail-closed gates
# =====================================================================================================================
@pytest.mark.parametrize(("weights", "kwargs", "fragment"), [
    ({"RWE.DE": 0.1, "EOAN.DE": -0.05}, {}, "dollar-neutral"),
    ({"RWE.DE": 0.6, "EOAN.DE": -0.6}, {}, "Brutto"),
    ({"RWE.DE": math.nan, "EOAN.DE": 0.0}, {}, "ungültig"),
    ({"XYZ.DE": 0.1, "EOAN.DE": -0.1}, {}, "kein IBKR-Kontrakt"),
    ({"RWE.DE": 0.1, "EQNR.OL": -0.1}, {"fx_to_eur": {}}, "FX NOK"),
    ({"RWE.DE": 0.1, "EOAN.DE": -0.1}, {"prices": {"RWE.DE": 38.0}}, "Preis für EOAN.DE"),
    ({"RWE.DE": 0.1, "EOAN.DE": -0.1}, {"prices": {**PRICES, "RWE.DE": -1.0}}, "Preis für RWE.DE"),
    ({"RWE.DE": 0.0, "EOAN.DE": 0.0}, {"current_positions": {"TTE.PA": 10}, "prices": {"RWE.DE": 1.0}},
     "Preis für TTE.PA"),                                                      # a held leg needs a price too
    ({"RWE.DE": 0.1, "EOAN.DE": -0.1}, {"current_positions": {"RWE.DE": 1.5}}, "ganze Stückzahl"),
])
def test_unsafe_plans_are_refused_whole(weights: dict[str, float], kwargs: dict[str, object], fragment: str,
                                        caplog: pytest.LogCaptureFixture) -> None:
    params: dict[str, object] = {"prices": PRICES, "fx_to_eur": FX, **kwargs}
    with caplog.at_level(logging.ERROR, logger=ib.__name__):
        plan = engine().build_plan(weights, nav_eur=NAV, **params)  # type: ignore[arg-type]
    assert plan.refused is not None and fragment in plan.refused and plan.orders == ()
    assert any("verweigert" in r.message for r in caplog.records)


def test_kill_switch_refuses_the_plan() -> None:
    plan = engine(tripped=True).build_plan({"RWE.DE": 0.1, "EOAN.DE": -0.1}, nav_eur=NAV, prices=PRICES)
    assert plan.refused is not None and "Kill-Switch" in plan.refused and not plan.orders


# =====================================================================================================================
# Logging, audit, IB objects, configuration
# =====================================================================================================================
def test_dry_run_logs_every_order(caplog: pytest.LogCaptureFixture) -> None:
    eng = engine()
    plan = eng.build_plan({"RWE.DE": 0.1, "EOAN.DE": -0.1}, nav_eur=NAV, prices=PRICES)
    with caplog.at_level(logging.INFO, logger=ib.__name__):
        assert eng.submit(plan) is plan
    lines = [r.message for r in caplog.records if "DRY RUN" in r.message]
    assert len(lines) == 1 + len(plan.orders) and any("BUY 2631 RWE@IBIS" in m for m in lines)


def test_audit_log_gets_one_line_per_plan(tmp_path: Path) -> None:
    audit = tmp_path / "audit" / "ibkr_order_stubs.jsonl"
    eng = engine(audit=audit)
    eng.build_plan({"RWE.DE": 0.1, "EOAN.DE": -0.1}, nav_eur=NAV, prices=PRICES)
    engine(tripped=True, audit=audit).build_plan({"RWE.DE": 0.1, "EOAN.DE": -0.1}, nav_eur=NAV, prices=PRICES)
    rows = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and rows[0]["refused"] is None and "Kill-Switch" in rows[1]["refused"]
    assert all(o["transmit"] is False for o in rows[0]["orders"]) and rows[0]["spec"] == ib.EXECUTION_SPEC.version


def test_ib_insync_objects_are_built_untransmitted() -> None:
    pytest.importorskip("ib_insync")
    eng = engine(config=ib.IbkrConnectionConfig(account="DU1234567"))
    plan = eng.build_plan({"RWE.DE": 0.1, "EOAN.DE": -0.1}, nav_eur=NAV, prices=PRICES)
    for order in plan.orders:
        contract, ib_order = eng.to_ib_objects(order)
        assert (contract.symbol, contract.exchange, contract.primaryExchange, contract.currency) == (
            order.ibkr_symbol, "SMART", "IBIS", "EUR")
        assert ib_order.transmit is False and ib_order.totalQuantity == order.quantity
        assert ib_order.orderRef == order.order_ref and ib_order.account == "DU1234567"
        assert ib_order.lmtPrice == pytest.approx(order.limit_price)


def test_missing_ib_library_raises_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ib, "IB_MODULES", ("no_such_ib_module",))
    plan = engine().build_plan({"RWE.DE": 0.1, "EOAN.DE": -0.1}, nav_eur=NAV, prices=PRICES)
    with pytest.raises(ib.IbkrUnavailableError):
        engine().to_ib_objects(plan.orders[0])


def test_connection_config_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("IBKR_HOST", "IBKR_PORT", "IBKR_CLIENT_ID", "IBKR_ACCOUNT"):
        monkeypatch.delenv(name, raising=False)
    assert ib.IbkrConnectionConfig.from_env() == ib.IbkrConnectionConfig()
    monkeypatch.setenv("IBKR_PORT", "4002")
    monkeypatch.setenv("IBKR_ACCOUNT", "DU1234567")
    config = ib.IbkrConnectionConfig.from_env()
    assert config.port == 4002 and "DU…67" in config.describe() and "1234" not in config.describe()
    monkeypatch.setenv("IBKR_CLIENT_ID", "abc")
    with pytest.raises(ib.ExecutionInputError):
        ib.IbkrConnectionConfig.from_env()


# =====================================================================================================================
# End to end: router → optimizer → stubs
# =====================================================================================================================
def test_router_optimizer_plan_end_to_end() -> None:
    router = er.FundamentalEquityRouter()                        # v3: SELL 0.8 clears the pair-cost hurdle
    alpha = router.generate_alpha_vector(er.hypothetical_signal("SELL", 0.8, timestamp=NOW), now=NOW)
    weights = opt.PortfolioOptimizer().calculate_optimal_weights(
        alpha, opt.placeholder_covariance(len(alpha)), factor_loadings={"mkt": router.market_betas()},
        allowed_sides=router.allowed_sides(), include_costs=False)
    plan = engine().build_plan(weights, nav_eur=NAV, prices=PRICES, fx_to_eur=FX)
    assert plan.refused is None and plan.orders and "UN01.DE" not in {o.ticker for o in plan.orders}
    assert abs(plan.residual_net_eur) < sum(PRICES[t] * FX.get(router.profile(t).currency, 1.0) for t in PRICES)
    assert plan.target_gross_eur <= NAV


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert ib.main(["--verify-spec"]) == ib.EXIT_OK
    assert ib.main(["--show-config"]) == ib.EXIT_OK
    assert "LIVE_ORDER_ROUTING_ENABLED=False" in capsys.readouterr().out
