"""Rule change #13: EUR-only default universe (path A) and the registered holdout trial A1 on synthetic data.

No test reads a real snapshot: the holdout 2020-2026 of the real data stays untouched.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.cost_model import TAX_MODEL_11
from src.analysis.daily_scanner import HoldoutAccessError, HoldoutUnlock, SelectionRules, scan_window
from src.analysis.scanner_diagnostics import run_diagnostics
from src.backtest import holdout_trial as ht
from src.backtest.inner_walk_forward import run_inner_walk_forward
from src.data.daily_fetcher import EXPECTED_QUOTE_CURRENCY, DailySnapshot, build_snapshot, load_snapshot, save_snapshot
from src.data.daily_universe import (
    ACTIVE_SLEEVES, DAILY_RESEARCH_UNIVERSE, DAILY_RESEARCH_UNIVERSE_12, DEV_END, EU_UTILITY_UNIVERSE, HOLDOUT_START,
    SLEEVES, UniverseMember, universe_tickers,
)
from src.research.dsr_calculator import TrialLogError, load_trial_log
from src.signals.zscore_engine import EngineConfig

TS = pd.Timestamp
DATES = pd.bdate_range("2014-01-01", "2021-06-30")


# --- rule change #13: default universe -------------------------------------------------------------
def test_default_universe_is_the_eur_sleeve_after_rule_change_13() -> None:
    assert DAILY_RESEARCH_UNIVERSE == EU_UTILITY_UNIVERSE and len(universe_tickers()) == 25
    assert ACTIVE_SLEEVES == ("EUR",) and set(SLEEVES) == {"EUR", "GBP", "USD"}      # registry kept
    assert len(DAILY_RESEARCH_UNIVERSE_12) == 39                                      # run 7 reproducible
    for func in (scan_window, run_inner_walk_forward, run_diagnostics):
        assert inspect.signature(func).parameters["universe"].default == EU_UTILITY_UNIVERSE, func.__name__
    # the fetcher still knows the quote unit of every registered name (a 39-name snapshot stays verifiable)
    assert EXPECTED_QUOTE_CURRENCY["NEE"] == "USD" and EXPECTED_QUOTE_CURRENCY["NG.L"] == "GBp"
    assert ht.HOLDOUT_UNIVERSE is EU_UTILITY_UNIVERSE                                 # pinned, not the default
    assert ht.HOLDOUT_RULES == SelectionRules() and ht.HOLDOUT_ENGINE.z_entry == 2.4
    assert ht.HOLDOUT_CAPITAL_EUR == 20_000.0 and ht.PREREGISTERED_PRIOR_TRIALS == 4
    assert ht.unmodelled_ftt_tickers(EU_UTILITY_UNIVERSE) == []                     # #14: IT/FR FTT priced
    assert set(ht.unmodelled_ftt_tickers(EU_UTILITY_UNIVERSE, TAX_MODEL_11)) == {    # the gap of #11-#13
        "ENGI.PA", "ENEL.MI", "A2A.MI", "IRE.MI", "ACE.MI", "HER.MI", "TRN.MI", "SRG.MI", "IG.MI", "ERG.MI"}


def test_required_sharpe_reproduces_the_preregistered_hurdle() -> None:
    assert ht.required_sharpe(5, 1_700) == pytest.approx(1.09, abs=0.01)             # DOCUMENTATION.md §4d
    assert ht.required_sharpe(5, 1_700) > ht.required_sharpe(1, 1_700) > 0            # deflation raises the bar
    assert math.isnan(ht.required_sharpe(5, 1))


def test_dsr_verdict_fails_closed_on_flat_or_empty_returns() -> None:
    for returns in (pd.Series(dtype=float), pd.Series(0.0, index=pd.bdate_range("2020-01-01", periods=300))):
        verdict = ht.evaluate_dsr(returns, float("nan"), 5)
        assert verdict.probability == 0.0 and not verdict.passed
    rng = np.random.default_rng(3)
    strong = pd.Series(rng.normal(0.002, 0.01, 1_700))                                # SR ≈ 3.2 annualised
    good = ht.evaluate_dsr(strong, float(strong.mean() / strong.std() * math.sqrt(252)), 5)
    assert good.passed and good.n_obs == 1_700 and good.probability > good.psr_probability - 1e-12


# --- synthetic snapshot 2014-01 → 2021-06 --------------------------------------------------------
def _ar1(rng: np.random.Generator, half_life: float, sigma_eq: float) -> np.ndarray:
    phi = 2.0 ** (-1.0 / half_life)
    eps = rng.normal(0.0, sigma_eq * math.sqrt(1.0 - phi * phi), len(DATES))
    out = np.zeros(len(DATES))
    for t in range(1, len(DATES)):
        out[t] = phi * out[t - 1] + eps[t]
    return out


def _history(log_close: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    close = np.exp(log_close)
    half_range = rng.uniform(0.003, 0.008, len(close))
    return pd.DataFrame({"open": close, "high": close * (1 + half_range), "low": close * (1 - half_range),
                         "close": close, "adj_close": np.nan, "volume": 1e6, "dividends": 0.0, "splits": 0.0},
                        index=pd.DatetimeIndex(DATES, name="date"))


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[UniverseMember]]:
    rng = np.random.default_rng(11)
    logs: dict[str, tuple[str, str, np.ndarray]] = {}
    for g, country in enumerate(("ES", "PT", "IT")):     # g0/g2: ES/IT names outside the ES list / ``.MI`` rule
        base = math.log(20.0) + np.cumsum(rng.normal(0.0, 0.012, len(DATES)))
        logs[f"B{g}"] = (f"g{g}", country, base)
        logs[f"A{g}"] = (f"g{g}", country, 0.3 + 0.9 * base + _ar1(rng, 8.0, 0.03))
    for name in ("R1", "R2"):
        logs[name] = ("noise", "DE", math.log(20.0) + np.cumsum(rng.normal(0.0, 0.012, len(DATES))))
    histories = {t: _history(v, rng) for t, (_, _, v) in logs.items()}
    directory = tmp_path_factory.mktemp("holdout") / "snap"
    save_snapshot(build_snapshot(histories), directory, {"tickers": list(histories)})
    universe = [UniverseMember(t, t, country, group) for t, (group, country, _) in logs.items()]
    return directory, universe


def _fresh_snapshot(synthetic: tuple[Path, list[UniverseMember]], tmp_path: Path) -> DailySnapshot:
    """Copy of the module snapshot (the trial writes its report into the snapshot directory)."""
    source, _ = synthetic
    target = tmp_path / "snap"
    target.mkdir()
    for item in source.iterdir():
        (target / item.name).write_bytes(item.read_bytes())
    return load_snapshot(target)


def _log(path: Path, n: int, *, holdout: bool = False) -> Path:
    entries = [{"timestamp": f"2026-09-2{k}T00:00:00+00:00", "description": f"trial {k + 1}"} for k in range(n)]
    if holdout:
        entries.append({"timestamp": "2026-09-28T00:00:00+00:00", "description": "x",
                        "metrics": {"protocol": ht.HOLDOUT_PROTOCOL}})
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_scanner_stays_locked_without_unlock(synthetic: tuple[Path, list[UniverseMember]]) -> None:
    directory, universe = synthetic
    snapshot = load_snapshot(directory)
    with pytest.raises(HoldoutAccessError):
        scan_window(snapshot, TS("2014-01-01"), TS("2020-12-31"), universe=universe)
    with pytest.raises(HoldoutAccessError):                                           # unlock is bounded
        scan_window(snapshot, TS("2014-01-01"), TS("2020-12-31"), universe=universe,
                    unlock=HoldoutUnlock(until=TS("2020-06-30"), trial="t"))
    report = scan_window(snapshot, TS("2014-01-01"), TS("2020-12-31"), universe=universe,
                         unlock=HoldoutUnlock(until=TS("2021-06-30"), trial="t"))
    assert report.window == (TS("2014-01-01"), TS("2020-12-31")) and len(report.pairs) == 4


def test_preflight_reads_no_prices_and_blocks_every_protocol_violation(
        synthetic: tuple[Path, list[UniverseMember]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory, universe = synthetic
    snapshot = load_snapshot(directory)

    def no_prices(*_: object, **__: object) -> None:
        raise AssertionError("Pre-flight darf keine Preise lesen")

    for name in ("wide", "live", "traded_value"):
        monkeypatch.setattr(DailySnapshot, name, no_prices)
    ok = ht.preflight(snapshot, log_path=_log(tmp_path / "ok.json", 4), universe=universe)
    assert ok.ok and ok.exit_code == ht.EXIT_PREFLIGHT_ONLY
    assert ok.years == (2020, 2021) and ok.data_end == TS("2021-06-30") and ok.prior_trials == 4
    assert any("FTT nicht im Kostenmodell" in w and "A2" in w and "A0" in w for w in ok.warnings)   # g0/g2 uncovered
    cases = {
        ht.EXIT_TRIAL_COUNT: dict(log_path=_log(tmp_path / "local.json", 2)),        # stale local log (N = 2)
        ht.EXIT_CONSUMED: dict(log_path=_log(tmp_path / "used.json", 3, holdout=True)),
        ht.EXIT_SPEC: dict(log_path=_log(tmp_path / "s.json", 4), rules=SelectionRules(fdr_q=0.35)),
        ht.EXIT_SNAPSHOT: dict(log_path=_log(tmp_path / "m.json", 4),
                               universe=[*universe, UniverseMember("MISSING", "M", "ES", "g0")]),
    }
    for code, kwargs in cases.items():
        plan = ht.preflight(snapshot, **{"universe": universe, **kwargs})              # type: ignore[arg-type]
        assert not plan.ok and plan.exit_code == code, (code, plan.problems)
    engine = ht.preflight(snapshot, log_path=_log(tmp_path / "e.json", 4), universe=universe,
                          engine=EngineConfig(z_entry=2.1))
    assert engine.exit_code == ht.EXIT_SPEC
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    assert ht.preflight(snapshot, log_path=tmp_path / "broken.json", universe=universe).exit_code == ht.EXIT_TRIAL_LOG


def test_cli_without_confirmation_runs_no_trial(synthetic: tuple[Path, list[UniverseMember]], tmp_path: Path) -> None:
    directory, universe = synthetic
    log = _log(tmp_path / "log.json", 4)
    before = log.read_text(encoding="utf-8")
    assert ht.execute_trial(load_snapshot(directory), confirm_trial=False, log_path=log,
                            universe=universe) == ht.EXIT_PREFLIGHT_ONLY
    # the CLI pins the EUR universe: the synthetic snapshot lacks those tickers → refused before anything runs
    assert ht.main(["--snapshot", str(directory), "--trial-log", str(log), "--confirm-trial"]) == ht.EXIT_SNAPSHOT
    assert log.read_text(encoding="utf-8") == before and not (directory / ht.REPORT_FILE).exists()


def test_holdout_trial_end_to_end_registers_once(synthetic: tuple[Path, list[UniverseMember]], tmp_path: Path,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    _, universe = synthetic
    snapshot = _fresh_snapshot(synthetic, tmp_path)
    log = _log(tmp_path / "log.json", 4)
    code = ht.execute_trial(snapshot, confirm_trial=True, log_path=log, universe=universe)
    assert code in (ht.EXIT_PASS, ht.EXIT_FAIL)
    entries = load_trial_log(log)
    assert len(entries) == 5 and entries[-1]["description"].startswith(ht.DESCRIPTION_PREFIX)
    logged = entries[-1]["metrics"]
    assert logged["protocol"] == ht.HOLDOUT_PROTOCOL and logged["num_trials"] == 5
    assert logged["passed"] == (code == ht.EXIT_PASS) and 0.0 <= logged["dsr_probability"] <= 1.0
    report = json.loads((snapshot.directory / ht.REPORT_FILE).read_text(encoding="utf-8"))
    assert report["window"] == {"start": "2020-01-01", "end": "2021-06-30", "years": pytest.approx(1.49, abs=0.01)}
    assert [f["year"] for f in report["folds"]] == [2020, 2021]
    assert [f["train_end"] for f in report["folds"]] == ["2019-12-31", "2020-12-31"]  # 2021 refit reads 2020
    assert report["engine"]["z_entry"] == 2.4 and report["portfolio"]["initial_capital_eur"] == 20_000.0
    assert report["dsr"]["num_trials"] == 5
    trades = pd.DataFrame(report["trades"])
    assert not trades.empty
    assert pd.to_datetime(trades["entry_signal_date"]).min() >= HOLDOUT_START
    assert pd.to_datetime(trades["exit_date"]).max() <= TS("2021-06-30")
    assert (pd.to_datetime(trades["entry_signal_date"]).dt.year.astype(str) == trades["schedule"]).all()
    italian = trades["pair_key"].str.contains("A2|B2", regex=True).sum()
    uncovered = trades["pair_key"].str.contains("A0|B0|A2|B2", regex=True).sum()     # ES/IT names outside the rules
    assert report["metrics"]["trades_with_unmodelled_ftt_leg"] == uncovered
    assert report["metrics"]["trades_with_it_fr_leg"] == italian
    out = capsys.readouterr().out
    assert "Deflated Sharpe Ratio" in out and "Trial N = 5" in out
    # single use: a second run is refused, nothing is registered or overwritten
    assert ht.execute_trial(snapshot, confirm_trial=True, log_path=log, universe=universe) == ht.EXIT_CONSUMED
    assert len(load_trial_log(log)) == 5


def test_holdout_result_is_not_shown_without_registration(synthetic: tuple[Path, list[UniverseMember]],
                                                          tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    _, universe = synthetic
    snapshot = _fresh_snapshot(synthetic, tmp_path)
    log = _log(tmp_path / "log.json", 4)

    def refuse(*_: object, **__: object) -> int:
        raise TrialLogError("disk full")

    monkeypatch.setattr(ht, "register_trial", refuse)
    assert ht.execute_trial(snapshot, confirm_trial=True, log_path=log, universe=universe) == ht.EXIT_TRIAL_LOG
    assert not (snapshot.directory / ht.REPORT_FILE).exists() and len(load_trial_log(log)) == 4
    assert "Deflated Sharpe Ratio" not in capsys.readouterr().out


def test_dev_scanner_cli_path_is_unchanged_by_the_unlock(synthetic: tuple[Path, list[UniverseMember]]) -> None:
    directory, universe = synthetic
    snapshot = load_snapshot(directory)
    locked = scan_window(snapshot, TS("2014-01-01"), DEV_END, universe=universe)
    unlocked = scan_window(snapshot, TS("2014-01-01"), DEV_END, universe=universe,
                           unlock=HoldoutUnlock(until=TS("2021-06-30"), trial="t"))
    pd.testing.assert_frame_equal(locked.pairs, unlocked.pairs)                     # same window → same result


# --- closure 2026-09-27: the consumed holdout is locked in code ------------------------------------------
def test_consumed_holdout_is_locked_for_the_pinned_universe(tmp_path: Path) -> None:
    """Trial A1 ran once (DSR 9.0 % < 95 %): no machine may read the EUR holdout again, whatever its trial log."""
    assert ht.HOLDOUT_CONSUMED is not None and "DSR 9.0 %" in ht.HOLDOUT_CONSUMED
    assert ht.holdout_locked(EU_UTILITY_UNIVERSE) and ht.holdout_locked(tuple(reversed(EU_UTILITY_UNIVERSE)))
    assert not ht.holdout_locked(EU_UTILITY_UNIVERSE[:24])                           # other universes: not this lock
    rng = np.random.default_rng(5)
    histories = {m.ticker: _history(math.log(20.0) + np.cumsum(rng.normal(0.0, 0.012, len(DATES))), rng)
                 for m in EU_UTILITY_UNIVERSE}                                        # all 25 names present
    save_snapshot(build_snapshot(histories), tmp_path / "eur", {"tickers": list(histories)})
    snapshot = load_snapshot(tmp_path / "eur")
    for prior in (2, 4):             # a stale local log (2) or the pre-registered count (4): refused either way
        log = _log(tmp_path / f"log{prior}.json", prior)
        before = log.read_text(encoding="utf-8")
        plan = ht.preflight(snapshot, log_path=log, expected_prior_trials=prior)
        assert plan.exit_code == ht.EXIT_CONSUMED and not plan.ok
        assert ht.execute_trial(snapshot, confirm_trial=True, log_path=log,
                                expected_prior_trials=prior) == ht.EXIT_CONSUMED
        assert log.read_text(encoding="utf-8") == before and not (snapshot.directory / ht.REPORT_FILE).exists()
    with pytest.raises(ht.HoldoutConsumedError):                                      # library path locked, too
        ht.run_holdout(snapshot)
