"""Fundamental equity router v3 (src/execution/equity_router.py, DOCUMENTATION.md §4w, §4x).

Offline: signals come from the real event engine or are labelled what-if signals; no price or return is touched. The
alpha arithmetic is checked against the formula of the module docstring, the pair costs against the date-exact purchase
taxes of the cost model, the margin hurdle and the FLEET_PIVOT_EU upscaling against hand-computed cases, and every
fail-closed path gives a zero vector with a reason.
"""

from __future__ import annotations

import ast
import dataclasses
import math
from pathlib import Path

import pandas as pd
import pytest

from src.analysis.cost_model import NO_TAX_MODEL
from src.execution import equity_router as er
from src.signals import event_engine as ee
from src.signals import trajectory_engine as te

ROOT = Path(__file__).resolve().parents[1]
FROZEN_ROUTER_SHA256 = "7809c8d0debde12b6aaca5086b1dd7ac4cea6a9e624a961190089f8c5cf6fd92"
FROZEN_PRIORS_SHA256 = "f49a037d69c3a6f7bd3bde73953e087b7c897cc00becdec1718bfc00e6b998c9"     # = v1 priors
NOW = pd.Timestamp("2026-10-05T10:00:00Z")
SPEC = er.ROUTER_SPEC


def signal(action: str = "SELL", confidence: float = 0.8, *, instrument: str = ee.INSTRUMENT_TTF,
           at: pd.Timestamp = NOW, gated: bool = False) -> ee.TradeSignal:
    trigger: ee.TriggerSource = "AIS_DISCREPANCY" if action == "SELL" else "REMIT_FASTPATH"
    return ee.TradeSignal(timestamp=ee.iso_utc(at), target_instrument=instrument, action=action,  # type: ignore[arg-type]
                          volume_mwh=1.0, confidence_score=confidence, trigger_source=trigger, reasoning="test",
                          risk_gated=gated, event_ref="t")


@pytest.fixture(scope="module")
def router() -> er.FundamentalEquityRouter:
    return er.FundamentalEquityRouter()


def brute_force_break_even(router: er.FundamentalEquityRouter, action: str, factor: float = 1.0) -> float | None:
    """Independent check of ``break_even_confidence``: bisection on ``explain(...).actionable`` is not linear-exact, so
    recompute c* = min (cost + margin) / S₁ over every allowed pair directly from the components."""
    comps = {c.ticker: c.total * factor for c in router.components_for_shock(*router.gas_shocks(action, 1.0))}
    sides = router.allowed_sides()
    needed = [router.calculate_pair_costs(i, j, trade_date=NOW).required_spread_bps / (1e4 * (comps[i] - comps[j]))
              for i in comps for j in comps
              if i != j and sides[i][0] and sides[j][1] and comps[i] > comps[j]]
    best = min(needed) if needed else None
    return best if best is not None and best <= 1.0 else None


# =====================================================================================================================
# Freeze and universe
# =====================================================================================================================
def test_specification_is_frozen_and_pinned() -> None:
    assert SPEC.sha256() == er.FROZEN_ROUTER_SPEC_SHA256 == FROZEN_ROUTER_SHA256
    assert er.priors_sha256(SPEC) == er.FROZEN_PRIORS_SHA256 == FROZEN_PRIORS_SHA256
    assert er.verify_spec() == []
    assert SPEC.version == "equity-router-v3-2026-10-04"
    assert (SPEC.base_slippage_bps_per_leg, SPEC.min_margin_bps, SPEC.macro_multiplier) == (10.0, 15.0, 2.5)
    assert not hasattr(SPEC, "min_spread_bps")                               # the static v2 hurdle is gone
    changed = dataclasses.replace(SPEC.universe[0], is_revenue_beta=0.31)
    problems = er.verify_spec(dataclasses.replace(SPEC, universe=(changed, *SPEC.universe[1:])))
    assert len(problems) == 2                                                # spec and priors both break
    assert len(er.verify_spec(dataclasses.replace(SPEC, min_margin_bps=20.0))) == 1     # cost rule only


def test_universe_holds_the_mission_names(router: er.FundamentalEquityRouter) -> None:
    tickers = router.tickers
    assert 10 <= len(tickers) <= 15 and len(set(tickers)) == len(tickers)
    for name in ("RWE", "E.ON", "Uniper", "Equinor", "Shell", "TotalEnergies", "Ørsted", "Eni", "Repsol", "BP"):
        assert name in {p.name for p in router.universe}
    frame = router.profile_frame()
    assert list(frame.columns[:len(er.PROFILE_COLUMNS)]) == list(er.PROFILE_COLUMNS) and len(frame) == len(tickers)


def test_uniper_is_not_investable(router: er.FundamentalEquityRouter) -> None:
    uniper = router.profile("UN01.DE")
    assert not uniper.investable and not uniper.shortable and "Free Float" in uniper.note
    assert router.allowed_sides()["UN01.DE"] == (False, False)


def test_profile_and_spec_validation() -> None:
    base = SPEC.universe[0]
    with pytest.raises(er.RouterInputError):
        dataclasses.replace(base, sector="banks")
    with pytest.raises(er.RouterInputError):
        dataclasses.replace(base, hedge_ratio=1.2)
    with pytest.raises(er.RouterInputError):
        dataclasses.replace(SPEC, universe=SPEC.universe[:9])
    with pytest.raises(er.RouterInputError):
        dataclasses.replace(SPEC, macro_multiplier=0.5)
    with pytest.raises(er.RouterInputError):
        dataclasses.replace(SPEC, base_slippage_bps_per_leg=-1.0)
    with pytest.raises(er.RouterInputError):
        dataclasses.replace(SPEC, macro_signal_types=("FLEET_PIVOT_ASIA",))
    for bad in (math.nan, -5.0, 2_000.0, True):
        with pytest.raises(er.RouterInputError):
            er.FundamentalEquityRouter(slippage_bps_per_leg=bad)
    with pytest.raises(er.RouterInputError):
        er.FundamentalEquityRouter().profile("XYZ.DE")


# =====================================================================================================================
# Pair costs (dynamic, country-specific)
# =====================================================================================================================
def test_pair_costs_are_slippage_plus_both_purchase_taxes(router: er.FundamentalEquityRouter) -> None:
    cases = {("TTE.PA", "BP.L"): (40.0, 50.0), ("ORSTED.CO", "EQNR.OL"): (0.0, 0.0),
             ("ENEL.MI", "ENGI.PA"): (20.0, 40.0), ("REP.MC", "SHELL.AS"): (20.0, 50.0),
             ("RWE.DE", "ENI.MI"): (0.0, 20.0)}
    for (long_ticker, short_ticker), (long_tax, short_tax) in cases.items():
        cost = router.calculate_pair_costs(long_ticker, short_ticker, trade_date=NOW)
        assert (cost.long_tax_bps, cost.short_tax_bps) == pytest.approx((long_tax, short_tax))
        assert cost.slippage_bps == 20.0                                     # 10 bps per leg
        assert cost.total_bps == pytest.approx(20.0 + long_tax + short_tax)
        assert cost.required_spread_bps == pytest.approx(cost.total_bps + 15.0)
    assert router.calculate_pair_costs("TTE.PA", "BP.L", trade_date=NOW).total_bps == pytest.approx(110.0)
    with pytest.raises(er.RouterInputError):
        router.calculate_pair_costs("RWE.DE", "RWE.DE")
    with pytest.raises(er.RouterInputError):
        router.calculate_pair_costs("RWE.DE", "XYZ.DE")


def test_purchase_taxes_are_date_exact(router: er.FundamentalEquityRouter) -> None:
    """FR FTT 0.30 % before 2025-04-01 and 0.40 % after; IT FTT 0.10 % until 2025 and 0.20 % from 2026 (settlement)."""
    assert router.calculate_pair_costs("TTE.PA", "RWE.DE", trade_date=pd.Timestamp("2024-06-03")).long_tax_bps == 30.0
    assert router.calculate_pair_costs("TTE.PA", "RWE.DE", trade_date=pd.Timestamp("2025-06-02")).long_tax_bps == 40.0
    assert router.calculate_pair_costs("ENEL.MI", "RWE.DE", trade_date=pd.Timestamp("2025-06-02")).long_tax_bps == 10.0
    assert router.calculate_pair_costs("ENEL.MI", "RWE.DE", trade_date=NOW).long_tax_bps == 20.0


def test_round_trip_costs_feed_the_optimizer_consistently(router: er.FundamentalEquityRouter) -> None:
    costs = router.round_trip_cost_bps(NOW)
    assert costs["RWE.DE"] == 10.0 and costs["TTE.PA"] == 50.0 and costs["BP.L"] == 60.0 and costs["REP.MC"] == 30.0
    pair = router.calculate_pair_costs("TTE.PA", "BP.L", trade_date=NOW)
    assert pair.total_bps == pytest.approx(costs["TTE.PA"] + costs["BP.L"])   # pair cost = κ_long + κ_short
    assert router.undercosted(NOW) == []
    bare = er.FundamentalEquityRouter(tax_model=NO_TAX_MODEL)
    assert {"TTE.PA", "ENGI.PA", "ENEL.MI", "ENI.MI", "BP.L"} <= set(bare.undercosted(NOW))


# =====================================================================================================================
# Alpha arithmetic (priors unchanged since v1)
# =====================================================================================================================
def test_alpha_follows_the_three_statement_formula(router: er.FundamentalEquityRouter) -> None:
    for action, confidence in (("SELL", 0.8), ("BUY", 0.6)):
        decision = router.explain(signal(action, confidence), now=NOW)
        prompt = (1 if action == "BUY" else -1) * confidence * SPEC.prompt_shock_full_confidence
        strip = prompt * SPEC.strip_pass_through
        assert (decision.gas_shock_prompt, decision.gas_shock_strip) == pytest.approx((prompt, strip))
        for p, c in zip(router.universe, decision.pre_hurdle_components, strict=True):
            expected = ((1 - p.hedge_ratio) * (p.is_revenue_beta - p.is_cogs_beta) * strip
                        + p.bs_inventory_exposure * min(prompt, 0.0) - p.cf_collateral_exposure * max(prompt, 0.0))
            assert c.total == pytest.approx(expected, abs=1e-15)


def test_statement_channels_have_the_accounting_asymmetries(router: er.FundamentalEquityRouter) -> None:
    sell = {c.ticker: c for c in router.explain(signal("SELL", 0.8)).pre_hurdle_components}
    buy = {c.ticker: c for c in router.explain(signal("BUY", 0.8)).pre_hurdle_components}
    for ticker in router.tickers:
        assert buy[ticker].is_revenue == pytest.approx(-sell[ticker].is_revenue)
        assert buy[ticker].bs_inventory == 0.0 and sell[ticker].bs_inventory <= 0.0     # IAS 2: write-down only
        assert sell[ticker].cf_collateral == 0.0 and buy[ticker].cf_collateral <= 0.0   # margin calls on rises only


def test_pre_hurdle_alpha_is_linear_in_confidence(router: er.FundamentalEquityRouter) -> None:
    full = router.explain(signal("SELL", 0.8)).pre_hurdle_alpha_vector()
    half = router.explain(signal("SELL", 0.4)).pre_hurdle_alpha_vector()
    assert all(half[t] == pytest.approx(0.5 * full[t], abs=1e-15) for t in full)


def test_nbp_signal_maps_like_ttf(router: er.FundamentalEquityRouter) -> None:
    assert (router.generate_alpha_vector(signal(instrument=ee.INSTRUMENT_NBP))
            == router.generate_alpha_vector(signal(instrument=ee.INSTRUMENT_TTF)))


# =====================================================================================================================
# Margin hurdle (replaces the static 100 bps hurdle)
# =====================================================================================================================
def test_sell_08_clears_the_pair_cost_hurdle(router: er.FundamentalEquityRouter) -> None:
    """Ørsted long / Equinor short: 53.0 bps gross − 20 bps (no tax on DK / NO) = 33.0 bps ≥ 15 bps."""
    decision = router.explain(signal("SELL", 0.8), now=NOW)
    assert decision.actionable and not decision.hurdle_blocked and not decision.risk_gated
    assert (decision.spread_long, decision.spread_short) == ("ORSTED.CO", "EQNR.OL")
    assert decision.expected_gross_spread_bps == pytest.approx(53.0)
    assert decision.pair_cost_bps == pytest.approx(20.0) and decision.net_edge_bps == pytest.approx(33.0)
    assert decision.alpha_vector() == decision.pre_hurdle_alpha_vector()
    assert "Marge 15 bps" in decision.reason


def test_weak_signal_is_blocked_with_a_zero_vector(router: er.FundamentalEquityRouter) -> None:
    """SELL 0.4: 26.5 bps − 20 bps = 6.5 bps < 15 bps margin → risk-gated, flat."""
    decision = router.explain(signal("SELL", 0.4), now=NOW)
    assert not decision.actionable and decision.hurdle_blocked and decision.risk_gated
    assert decision.net_edge_bps == pytest.approx(6.5)
    assert decision.reason.startswith("Signal blocked: best net spread (6.5 bps")
    assert set(decision.alpha_vector().values()) == {0.0}
    assert router.generate_alpha_vector(signal("SELL", 0.4), now=NOW) == dict.fromkeys(router.tickers, 0.0)


def test_best_pair_is_chosen_after_costs_not_before(router: er.FundamentalEquityRouter) -> None:
    """A wider gross spread through taxed listings loses to a narrower untaxed one."""
    alpha = dict.fromkeys(router.tickers, 0.0) | {"TTE.PA": 0.0060, "BP.L": -0.0010, "RWE.DE": 0.0040,
                                                   "EQNR.OL": -0.0010}
    pair = router.best_pair(alpha, trade_date=NOW)
    # TTE/BP: 70 − 110 = −40; RWE/EQNR: 50 − 20 = +30; TTE/EQNR: 70 − 60 = +10 → RWE long / EQNR short
    assert (pair.long_ticker, pair.short_ticker) == ("RWE.DE", "EQNR.OL") and pair.net_edge_bps == pytest.approx(30.0)
    assert router.best_pair(alpha | {"RWE.DE": math.nan}, trade_date=NOW) is er.NO_PAIR


def test_break_even_confidence(router: er.FundamentalEquityRouter) -> None:
    sell = router.break_even_confidence("SELL", trade_date=NOW)
    buy = router.break_even_confidence("BUY", trade_date=NOW)
    assert sell is not None and buy is not None
    assert sell == pytest.approx(brute_force_break_even(router, "SELL")) and sell == pytest.approx(35 / 66.25)
    assert buy == pytest.approx(brute_force_break_even(router, "BUY"))
    assert router.explain(signal("SELL", round(sell + 0.01, 2)), now=NOW).actionable
    assert not router.explain(signal("SELL", round(sell - 0.01, 2)), now=NOW).actionable
    macro = router.break_even_confidence("SELL", trade_date=NOW, with_macro=True)
    assert macro == pytest.approx(sell / 2.5)


def test_measured_spreads_would_keep_the_book_flat() -> None:
    """With the project's measured 35 bps per leg instead of 10, SELL 0.8 (53 − 70 bps) is blocked again."""
    measured = er.FundamentalEquityRouter(slippage_bps_per_leg=35.0)
    assert not measured.costs_are_frozen and er.FundamentalEquityRouter().costs_are_frozen
    decision = measured.explain(signal("SELL", 0.8), now=NOW)
    assert decision.hurdle_blocked and decision.net_edge_bps == pytest.approx(53.0 - 70.0)
    assert measured.break_even_confidence("SELL", trade_date=NOW) is None


# =====================================================================================================================
# Macro upscaling (FLEET_PIVOT_EU × 2.5)
# =====================================================================================================================
def test_fleet_pivot_upscales_a_consistent_sell(router: er.FundamentalEquityRouter) -> None:
    macro = te.hypothetical_fleet_pivot(NOW - pd.Timedelta(hours=5))
    plain = router.explain(signal("SELL", 0.4), now=NOW)
    scaled = router.explain(signal("SELL", 0.4), now=NOW, macro=macro)
    assert plain.hurdle_blocked and scaled.actionable and scaled.macro_applied
    assert scaled.macro_multiplier == 2.5 and scaled.macro_signal_id == macro.signal_id
    raw = plain.pre_hurdle_alpha_vector()
    assert all(scaled.alpha_vector()[t] == pytest.approx(2.5 * raw[t], abs=1e-15) for t in raw)
    assert scaled.expected_gross_spread_bps == pytest.approx(2.5 * 26.5) and "× 2.5" in scaled.reason


def test_fleet_pivot_does_not_upscale_a_buy(router: er.FundamentalEquityRouter) -> None:
    macro = te.hypothetical_fleet_pivot(NOW)
    decision = router.explain(signal("BUY", 0.8), now=NOW, macro=macro)
    assert decision.macro_multiplier == 1.0 and "widerspricht BUY" in decision.macro_note
    assert decision.pre_hurdle_alpha_vector() == router.explain(signal("BUY", 0.8), now=NOW).pre_hurdle_alpha_vector()


@pytest.mark.parametrize(("macro_at", "fragment"), [
    (NOW - pd.Timedelta(hours=73), "verfallen"),
    (NOW + pd.Timedelta(minutes=5), "Zukunft"),
])
def test_stale_or_future_macro_is_ignored(router: er.FundamentalEquityRouter, macro_at: pd.Timestamp,
                                          fragment: str) -> None:
    decision = router.explain(signal("SELL", 0.8), now=NOW, macro=te.hypothetical_fleet_pivot(macro_at))
    assert decision.macro_multiplier == 1.0 and fragment in decision.macro_note


def test_macro_without_now_uses_the_signal_stamp(router: er.FundamentalEquityRouter) -> None:
    sig = signal("SELL", 0.8, at=NOW)
    assert router.explain(sig, macro=te.hypothetical_fleet_pivot(NOW - pd.Timedelta(hours=1))).macro_applied
    assert not router.explain(sig, macro=te.hypothetical_fleet_pivot(NOW + pd.Timedelta(hours=1))).macro_applied


# =====================================================================================================================
# Fail-closed
# =====================================================================================================================
@pytest.mark.parametrize(("sig", "fragment"), [
    (signal(gated=True), "risk-gated"),
    (signal(instrument=ee.INSTRUMENT_DE_POWER, action="BUY"), "kein Gas-Hub"),
    (signal(at=NOW - pd.Timedelta(hours=73)), "Horizont"),
    (signal(at=NOW + pd.Timedelta(minutes=5)), "Zukunft"),
])
def test_non_actionable_signals_give_a_zero_vector(router: er.FundamentalEquityRouter, sig: ee.TradeSignal,
                                                   fragment: str) -> None:
    decision = router.explain(sig, now=NOW, macro=te.hypothetical_fleet_pivot(NOW))
    assert not decision.actionable and fragment in decision.reason and not decision.spread_evaluated
    assert set(decision.alpha_vector().values()) == {0.0}


def test_neutral_notice_and_real_engine_signals(router: er.FundamentalEquityRouter) -> None:
    engine = ee.EventEngine(clock=lambda: NOW, kill_switch=lambda: False)
    notice = engine.process_storage_regime(-0.172)
    assert notice is not None and not router.explain(notice, now=NOW).actionable
    free = engine.process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=0.02, vessel_ref=1)
    gated = engine.process_ais_discrepancy("DE_WHV1", -2.1, 300.0, current_sti=-0.2, vessel_ref=2)
    assert free is not None and gated is not None and gated.risk_gated
    assert router.explain(free, now=NOW).spread_evaluated
    assert not router.explain(gated, now=NOW).actionable


def test_naive_now_and_bad_shocks_raise(router: er.FundamentalEquityRouter) -> None:
    with pytest.raises(er.RouterInputError):
        router.explain(signal(), now=pd.Timestamp("2026-10-05T10:00:00"))
    with pytest.raises(er.RouterInputError):
        router.gas_shocks("NEUTRAL", 0.5)
    with pytest.raises(er.RouterInputError):
        router.gas_shocks("BUY", 1.5)
    with pytest.raises(er.RouterInputError):
        er.hypothetical_signal("NEUTRAL", 0.5)


# =====================================================================================================================
# Boundaries
# =====================================================================================================================
def test_router_is_price_blind() -> None:
    tree = ast.parse((ROOT / "src" / "execution" / "equity_router.py").read_text(encoding="utf-8"))
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    modules |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not {m for m in modules if "yfinance" in m or "price_feed" in m or "paper_trader" in m}


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert er.main(["--verify-spec"]) == er.EXIT_OK
    assert er.main(["--alpha", "SELL", "0.4", "--macro"]) == er.EXIT_OK
    assert er.main(["--pair-costs", "TTE.PA", "BP.L"]) == er.EXIT_OK
    assert er.main(["--pair-costs", "RWE.DE", "RWE.DE"]) == er.EXIT_USAGE
    assert er.main(["--alpha", "SELL", "0.8", "--slippage-bps", "-3"]) == er.EXIT_USAGE
    out = capsys.readouterr().out
    assert "intakt" in out and "× 2.5" in out and "= 110 bps" in out
