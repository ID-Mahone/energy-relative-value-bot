"""Paper-trading engine: every TradeSignal of module 5 → simulated fill on the TTF proxy → mark-to-market PnL ledger.

Branch ``feature/signal-execution-engine`` (DOCUMENTATION.md §4v). **Simulation only - no order leaves this process.**
The engine consumes the signal log (``data/signals_log.json``) - where the REMIT loop (``bot-signal-engine``) and the AIS
loop (``bot-signal-ais``) both publish - so every emitted signal is picked up exactly once (idempotent by
``signal_id``), including signals emitted while this process was down. The signal engine itself stays price-blind
(``tests/test_event_engine.py`` forbids price imports there); prices enter only here.

Execution protocol (``PaperTradingSpec``, SHA-256 pinned in ``FROZEN_PAPER_SPEC_SHA256`` and in the tests - frozen
2026-10-04 while ``data/signals_log.json`` held no signal, i.e. before any signal was priced):

* **Eligible:** ``BUY`` / ``SELL`` on an instrument with a registered price proxy (``TTF_PROMPT`` → ``TTF=F``), not
  risk-gated. ``NEUTRAL`` (notice / withdrawal), risk-gated signals (STI deficit, unknown STI, kill switch) and
  instruments without a proxy (power base-load, NBP) are recorded as ``REJECTED`` with the reason - fail-closed, never
  priced with a substitute instrument.
* **T0** = the signal's decision time (``TradeSignal.timestamp``). The latest quote observed ≤ T0 is stored as
  ``t0_reference_price`` (information only, never used for PnL).
* **Fill (entry):** the first quote observed strictly after T0 (:meth:`~src.execution.price_feed.PriceSeries.first_after`)
  plus adverse slippage: BUY pays ``price + 0.05``, SELL receives ``price − 0.05`` EUR/MWh. A signal on a Sunday is
  therefore filled at the first print of Monday - never at the Friday close (that would book the weekend gap, which was
  not tradable). Size: one ICE Endex TTF month lot = 1 MW × 720 h = 720 MWh (Nov-26 front month), fixed - the
  signal's ``volume_mwh`` is the affected energy of the event, not an order size, and its confidence is uncalibrated.
* **Holding window:** 72 h from T0. Marks (each new quote observed after the fill, append-only - a stored mark or fill
  is never revised when Yahoo rewrites history) give the MTM PnL ``(mark − entry) × direction × size``.
* **Exit:** the first quote observed strictly after T0 + 72 h, minus adverse slippage (a BUY sells at ``price − 0.05``,
  a SELL buys back at ``price + 0.05``) → ``CLOSED`` with the realised round-trip PnL. No fill before T0 + 72 h →
  ``EXPIRED`` (never traded).

States: ``PENDING`` (registered, waiting for the first quote after T0) → ``OPEN`` → ``CLOSED``; ``EXPIRED``;
``REJECTED``. The ledger ``data/paper_trades.json`` is derived state: it can be rebuilt from the signal log and the price
history (Yahoo serves 5 min bars for ≤ 60 days). ``data/dsr_trial_log.json`` is not touched - registering the forward
test of trial N = 8 is a separate, explicit step.

Usage::

    python3 -m src.execution.paper_trader --follow            # live loop (bot-paper-trader): log → fills → marks
    python3 -m src.execution.paper_trader --once              # one cycle, then print the ledger
    python3 -m src.execution.paper_trader --status            # print the ledger (no network)
    python3 -m src.execution.paper_trader --price             # current TTF=F quote (weekend: Friday close)
    python3 -m src.execution.paper_trader --verify-spec       # exit 5 if the freeze is broken
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Literal

import pandas as pd

from src.config import DATA_DIR
from src.execution.price_feed import (
    TICKER_TTF,
    PriceFeedError,
    PriceQuote,
    PriceSeries,
    PriceSource,
    YahooPriceFeed,
    is_weekend,
)
from src.signals.event_engine import (
    BUY,
    INSTRUMENT_TTF,
    NEUTRAL,
    SELL,
    SIGNALS_LOG_PATH,
    SignalLog,
    SignalLogError,
    TradeSignal,
    iso_utc,
)

logger = logging.getLogger(__name__)

PAPER_LEDGER_PATH: Final[Path] = DATA_DIR / "paper_trades.json"
LEDGER_SCHEMA_VERSION: Final[int] = 1
EXIT_OK: Final[int] = 0
EXIT_SPEC: Final[int] = 5

Status = Literal["PENDING", "OPEN", "CLOSED", "EXPIRED", "REJECTED"]
PENDING: Final[Status] = "PENDING"
OPEN: Final[Status] = "OPEN"
CLOSED: Final[Status] = "CLOSED"
EXPIRED: Final[Status] = "EXPIRED"
REJECTED: Final[Status] = "REJECTED"
STATUSES: Final[tuple[str, ...]] = (PENDING, OPEN, CLOSED, EXPIRED, REJECTED)
ACTIVE_STATUSES: Final[frozenset[str]] = frozenset({PENDING, OPEN})
Side = Literal["entry", "exit"]


class PaperTradingError(ValueError):
    """Invalid input of the paper engine (non-positive price, negative slippage, NEUTRAL slippage, bad record)."""


class PaperLedgerError(RuntimeError):
    """The paper ledger cannot be read (corrupt JSON, unknown schema, invalid record)."""


class PaperSpecError(RuntimeError):
    """The execution protocol changed without a new version."""


# ---------------------------------------------------------------------------------------------------------------------
# Frozen execution protocol
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PaperTradingSpec:
    """Every parameter of the simulated execution - hashed and pinned before the first signal was priced."""

    version: str = "paper-trader-v1-2026-10-04"
    mode: str = "paper_simulation_only"
    slippage_eur_per_mwh: float = 0.05
    slippage_rule: str = "adverse_entry_and_exit"
    size_mwh: float = 720.0
    holding_window_h: float = 72.0
    instrument_tickers: tuple[tuple[str, str], ...] = ((INSTRUMENT_TTF, TICKER_TTF),)
    price_interval: str = "5m"
    fill_rule: str = "first_quote_observed_after_t0"
    exit_rule: str = "first_quote_observed_after_t0_plus_window"
    execute_risk_gated: bool = False
    max_quote_age_h: float = 120.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.slippage_eur_per_mwh) and self.slippage_eur_per_mwh >= 0):
            raise ValueError("slippage_eur_per_mwh muss endlich und ≥ 0 sein.")
        if not (math.isfinite(self.size_mwh) and self.size_mwh > 0):
            raise ValueError("size_mwh muss endlich und > 0 sein.")
        if not (math.isfinite(self.holding_window_h) and self.holding_window_h > 0):
            raise ValueError("holding_window_h muss endlich und > 0 sein.")
        if not (math.isfinite(self.max_quote_age_h) and self.max_quote_age_h > 0):
            raise ValueError("max_quote_age_h muss endlich und > 0 sein.")
        instruments = [i for i, _ in self.instrument_tickers]
        if len(instruments) != len(set(instruments)):
            raise ValueError("instrument_tickers: Instrument doppelt.")

    def sha256(self) -> str:
        """Hash of the canonical JSON of the specification."""
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def ticker_for(self, instrument: str) -> str | None:
        """Price proxy of an instrument (None = not registered → no execution)."""
        return dict(self.instrument_tickers).get(instrument)

    @property
    def window(self) -> pd.Timedelta:
        return pd.Timedelta(hours=self.holding_window_h)


PAPER_SPEC: Final[PaperTradingSpec] = PaperTradingSpec()
FROZEN_PAPER_SPEC_SHA256: Final[str] = "d0a22d8fffeacb8139725c847f70a4f2dcd9ebbe927aeac42e8b4703ff466a47"


def verify_spec(spec: PaperTradingSpec = PAPER_SPEC) -> list[str]:
    """Problems with the freeze (empty list = intact)."""
    current = spec.sha256()
    if current != FROZEN_PAPER_SPEC_SHA256:
        return [f"Paper-Spezifikation {current[:12]}… ≠ eingefroren {FROZEN_PAPER_SPEC_SHA256[:12]}… - neue Version "
                "nötig (nach einer Preisberührung nie an bestehenden Parametern drehen)."]
    return []


# ---------------------------------------------------------------------------------------------------------------------
# Slippage and PnL (pure)
# ---------------------------------------------------------------------------------------------------------------------
def direction_of(action: str) -> int:
    """+1 for BUY (long), −1 for SELL (short).

    Raises:
        PaperTradingError: NEUTRAL or an unknown action has no direction.
    """
    if action == BUY:
        return 1
    if action == SELL:
        return -1
    raise PaperTradingError(f"Aktion {action!r} hat keine Richtung (nur BUY / SELL werden ausgeführt).")


def apply_slippage(market_price: float, action: str, slippage: float, *, side: Side = "entry") -> float:
    """Execution price after adverse slippage (EUR/MWh).

    Entry: BUY pays ``market + slippage``, SELL receives ``market − slippage``. Exit (closing trade, opposite side):
    a long (BUY) position sells at ``market − slippage``, a short (SELL) position buys back at ``market + slippage``.

    Raises:
        PaperTradingError: non-finite or non-positive price, negative or non-finite slippage, NEUTRAL action, unknown
            side, or a non-positive execution price.
    """
    if isinstance(market_price, bool) or not isinstance(market_price, (int, float)) \
            or not math.isfinite(market_price) or market_price <= 0:
        raise PaperTradingError(f"Marktpreis {market_price!r} ungültig (endlich, > 0).")
    if isinstance(slippage, bool) or not isinstance(slippage, (int, float)) \
            or not math.isfinite(slippage) or slippage < 0:
        raise PaperTradingError(f"Slippage {slippage!r} ungültig (endlich, ≥ 0).")
    if side not in ("entry", "exit"):
        raise PaperTradingError(f"Seite {side!r} ∉ (entry, exit).")
    sign = direction_of(action) * (1 if side == "entry" else -1)
    price = round(float(market_price) + sign * float(slippage), 6)
    if price <= 0:
        raise PaperTradingError(f"Ausführungspreis {price} ≤ 0 (Markt {market_price}, Slippage {slippage}).")
    return price


def position_pnl(entry_price: float, price: float, action: str, size_mwh: float) -> float:
    """PnL in EUR of a position opened at ``entry_price`` and valued at ``price``: ``(price − entry) × dir × size``."""
    return round((price - entry_price) * direction_of(action) * size_mwh, 2)


# ---------------------------------------------------------------------------------------------------------------------
# ExecutionRecord
# ---------------------------------------------------------------------------------------------------------------------
def _ts(value: str | None) -> pd.Timestamp | None:
    return None if value is None else pd.Timestamp(value).tz_convert("UTC")


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    """One simulated execution of one signal (immutable; every state change is a new record).

    Prices in EUR/MWh, PnL in EUR, times ISO-8601 UTC. ``marks`` = ``(observed_at, market price)`` from the fill to the
    exit (append-only). ``pnl_eur``: OPEN = MTM at the last mark (no exit cost); CLOSED = realised incl. both
    slippages; else None.
    """

    signal_id: str
    signal_time: str
    action: str
    instrument: str
    trigger_source: str
    confidence_score: float
    status: Status
    size_mwh: float
    slippage_eur_per_mwh: float
    holding_window_h: float
    paper_spec: str
    registered_at: str
    updated_at: str
    reason: str = ""
    engine_spec: str | None = None
    event_ref: str | None = None
    ticker: str | None = None
    t0_reference_price: float | None = None
    t0_reference_time: str | None = None
    fill_time: str | None = None
    fill_market_price: float | None = None
    entry_price: float | None = None
    exit_time: str | None = None
    exit_market_price: float | None = None
    exit_price: float | None = None
    last_price: float | None = None
    last_price_time: str | None = None
    pnl_eur: float | None = None
    marks: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise PaperTradingError(f"Status {self.status!r} ∉ {STATUSES}.")
        if self.status in (OPEN, CLOSED) and (self.entry_price is None or self.fill_time is None):
            raise PaperTradingError(f"{self.signal_id}: {self.status} ohne Fill.")
        if self.status == CLOSED and (self.exit_price is None or self.exit_time is None):
            raise PaperTradingError(f"{self.signal_id}: CLOSED ohne Exit.")

    # -- derived ---------------------------------------------------------------------------------------------------
    @property
    def t0(self) -> pd.Timestamp:
        return pd.Timestamp(self.signal_time).tz_convert("UTC")

    @property
    def horizon(self) -> pd.Timestamp:
        return self.t0 + pd.Timedelta(hours=self.holding_window_h)

    @property
    def direction(self) -> int:
        return direction_of(self.action) if self.action in (BUY, SELL) else 0

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE_STATUSES

    def pnl_path(self) -> list[tuple[pd.Timestamp, float]]:
        """``(time, PnL EUR)`` from the fill (= −slippage × size) over every mark; a CLOSED record ends at the realised
        PnL (exit incl. slippage)."""
        if self.entry_price is None:
            return []
        path = [(pd.Timestamp(t).tz_convert("UTC"), position_pnl(self.entry_price, p, self.action, self.size_mwh))
                for t, p in self.marks]
        if self.status == CLOSED and self.exit_price is not None and self.exit_time is not None:
            final = (pd.Timestamp(self.exit_time).tz_convert("UTC"),
                     position_pnl(self.entry_price, self.exit_price, self.action, self.size_mwh))
            path = [*path[:-1], final] if path and path[-1][0] == final[0] else [*path, final]
        return path

    # -- (de)serialisation -----------------------------------------------------------------------------------------
    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        record["marks"] = [[t, p] for t, p in self.marks]
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> ExecutionRecord:
        """Inverse of :meth:`to_record` (unknown keys are ignored).

        Raises:
            PaperLedgerError: missing or invalid fields.
        """
        names = {f.name for f in dataclasses.fields(cls)}
        try:
            values = {k: v for k, v in record.items() if k in names}
            values["marks"] = tuple((str(t), float(p)) for t, p in record.get("marks", ()))
            return cls(**values)
        except (TypeError, ValueError) as exc:
            raise PaperLedgerError(f"Ungültiger Ledger-Record: {type(exc).__name__}: {exc}") from None


def register_signal(signal: TradeSignal, *, now: pd.Timestamp, spec: PaperTradingSpec = PAPER_SPEC,
                    engine_spec: str | None = None) -> ExecutionRecord:
    """New ledger record of a signal: PENDING if eligible, else REJECTED with the reason (pure)."""
    stamp = iso_utc(now)
    ticker = spec.ticker_for(signal.target_instrument)
    reason = ""
    if signal.action == NEUTRAL:
        reason = "NEUTRAL - Hinweis / Rückzug, keine Position."
    elif signal.risk_gated and not spec.execute_risk_gated:
        reason = "Risk Gate aktiv (STI-Defizit / STI unbekannt / Kill-Switch) - Signal gesperrt, keine Ausführung."
    elif ticker is None:
        mapped = ", ".join(f"{i} → {t}" for i, t in spec.instrument_tickers)
        reason = (f"Kein Preis-Proxy für {signal.target_instrument} registriert (nur {mapped}) - fail-closed, "
                  "kein Ersatzinstrument.")
    return ExecutionRecord(
        signal_id=signal.signal_id, signal_time=signal.timestamp, action=signal.action,
        instrument=signal.target_instrument, trigger_source=signal.trigger_source,
        confidence_score=signal.confidence_score, status=REJECTED if reason else PENDING, size_mwh=spec.size_mwh,
        slippage_eur_per_mwh=spec.slippage_eur_per_mwh, holding_window_h=spec.holding_window_h,
        paper_spec=spec.version, registered_at=stamp, updated_at=stamp,
        reason=reason or "Wartet auf den ersten Kurs nach T0.", engine_spec=engine_spec, event_ref=signal.event_ref,
        ticker=None if reason else ticker)


def advance(record: ExecutionRecord, series: PriceSeries, now: pd.Timestamp) -> ExecutionRecord:
    """Move one record forward with the quotes known at ``now`` (pure): fill, new marks, exit or expiry.

    Only quotes observed ≤ ``now`` are used; a fill, a stored mark and an exit are never revised.
    """
    if not record.is_active:
        return record
    known = series.until(now)
    stamp = iso_utc(now)
    rec = record
    if rec.t0_reference_price is None:
        reference = known.asof(rec.t0)
        if reference is not None:
            rec = dataclasses.replace(rec, t0_reference_price=reference.price,
                                      t0_reference_time=iso_utc(reference.observed_at_utc))
    if rec.status == PENDING:
        fill = known.first_after(rec.t0)
        if fill is not None and fill.observed_at_utc < rec.horizon:
            entry = apply_slippage(fill.price, rec.action, rec.slippage_eur_per_mwh, side="entry")
            fill_time = iso_utc(fill.observed_at_utc)
            rec = dataclasses.replace(
                rec, status=OPEN, fill_time=fill_time, fill_market_price=fill.price, entry_price=entry,
                marks=((fill_time, fill.price),), last_price=fill.price, last_price_time=fill_time,
                pnl_eur=position_pnl(entry, fill.price, rec.action, rec.size_mwh), reason="", updated_at=stamp)
            logger.info("🧾 Paper-Fill %s %s %s @ %.3f (Markt %.3f, %s) | %s", rec.action, rec.size_mwh, rec.ticker,
                        entry, fill.price, fill_time, rec.signal_id)
        elif now >= rec.horizon:
            return dataclasses.replace(
                rec, status=EXPIRED, updated_at=stamp,
                reason=f"Kein Kurs zwischen T0 und T0 + {rec.holding_window_h:.0f} h beobachtet - nie ausgeführt.")
        else:
            return rec if rec == record else dataclasses.replace(rec, updated_at=stamp)
    entry_price = rec.entry_price
    if entry_price is None or not rec.marks:
        raise PaperTradingError(f"{rec.signal_id}: {rec.status} ohne Entry oder Marks.")
    last_time = pd.Timestamp(rec.marks[-1][0]).tz_convert("UTC")
    end = min(now, rec.horizon)
    new = [(iso_utc(q.observed_at_utc), q.price) for q in known.between(last_time, end)] if end > last_time else []
    marks = rec.marks + tuple(new)
    last_t, last_p = marks[-1]
    rec = dataclasses.replace(rec, marks=marks, last_price=last_p, last_price_time=last_t,
                              pnl_eur=position_pnl(entry_price, last_p, rec.action, rec.size_mwh))
    if now >= rec.horizon:
        exit_quote = known.first_after(rec.horizon)
        if exit_quote is None:
            rec = dataclasses.replace(rec, reason=f"Haltefenster {rec.holding_window_h:.0f} h abgelaufen - Exit wartet "
                                                  "auf den ersten Kurs danach.")
        else:
            exit_price = apply_slippage(exit_quote.price, rec.action, rec.slippage_eur_per_mwh, side="exit")
            exit_time = iso_utc(exit_quote.observed_at_utc)
            rec = dataclasses.replace(
                rec, status=CLOSED, exit_time=exit_time, exit_market_price=exit_quote.price, exit_price=exit_price,
                marks=rec.marks + ((exit_time, exit_quote.price),), last_price=exit_quote.price,
                last_price_time=exit_time, pnl_eur=position_pnl(entry_price, exit_price, rec.action, rec.size_mwh),
                reason="")
            logger.info("🏁 Paper-Exit %s %s @ %.3f (Markt %.3f) → PnL %+.2f EUR | %s", rec.action, rec.ticker,
                        exit_price, exit_quote.price, rec.pnl_eur, rec.signal_id)
    return rec if rec == record else dataclasses.replace(rec, updated_at=stamp)


# ---------------------------------------------------------------------------------------------------------------------
# Ledger (data/paper_trades.json)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class LedgerSnapshot:
    """What the ledger file holds: the executions plus the latest market quote per ticker (for the dashboard)."""

    executions: tuple[ExecutionRecord, ...]
    updated_at: str | None = None
    paper_spec: str | None = None
    market_quotes: tuple[tuple[str, float, str, bool], ...] = ()   # (ticker, price, observed_at, weekend_fallback)


class PaperLedger:
    """JSON ledger ``{"schema_version": 1, "executions": [...], ...}`` - atomic rewrite under an exclusive file lock.

    Readers (the dashboard) always see a complete file (``os.replace``). A corrupt file is never overwritten: it is
    renamed to ``<name>.corrupt-<UTC>`` (the ledger is rebuilt from the signal log and the price history).
    """

    def __init__(self, path: Path = PAPER_LEDGER_PATH) -> None:
        self.path = Path(path)

    @property
    def lock_path(self) -> Path:
        return self.path.with_name(self.path.name + ".lock")

    def read(self) -> LedgerSnapshot:
        """The ledger (empty if the file does not exist).

        Raises:
            PaperLedgerError: corrupt JSON, unknown schema, wrong structure or an invalid record.
        """
        if not self.path.exists():
            return LedgerSnapshot(executions=())
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise PaperLedgerError(f"{self.path}: kein gültiges JSON ({exc}).") from None
        if not isinstance(payload, dict) or payload.get("schema_version") != LEDGER_SCHEMA_VERSION:
            raise PaperLedgerError(f"{self.path}: unbekanntes Schema.")
        rows = payload.get("executions")
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise PaperLedgerError(f"{self.path}: 'executions' ist keine Liste von Objekten.")
        quotes_raw = payload.get("market_quotes") or []
        try:
            quotes = tuple((str(q["ticker"]), float(q["price"]), str(q["observed_at"]), bool(q["weekend_fallback"]))
                           for q in quotes_raw)
        except (KeyError, TypeError, ValueError) as exc:
            raise PaperLedgerError(f"{self.path}: market_quotes ungültig ({exc}).") from None
        return LedgerSnapshot(executions=tuple(ExecutionRecord.from_record(r) for r in rows),
                              updated_at=payload.get("updated_at"), paper_spec=payload.get("paper_spec"),
                              market_quotes=quotes)

    def write(self, executions: Iterable[ExecutionRecord], *, market_quotes: Sequence[PriceQuote] = (),
              spec: PaperTradingSpec = PAPER_SPEC, now: pd.Timestamp | None = None) -> None:
        """Atomic rewrite (oldest signal first).

        Raises:
            OSError: the ledger or its lock cannot be written.
        """
        rows = sorted(executions, key=lambda r: (r.signal_time, r.signal_id))
        payload = {
            "schema_version": LEDGER_SCHEMA_VERSION, "paper_spec": spec.version, "paper_spec_sha256": spec.sha256(),
            "updated_at": iso_utc(pd.Timestamp.now(tz="UTC") if now is None else now),
            "market_quotes": [{"ticker": q.ticker, "price": q.price, "observed_at": iso_utc(q.observed_at_utc),
                               "source": q.source, "weekend_fallback": q.weekend_fallback} for q in market_quotes],
            "executions": [r.to_record() for r in rows]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
                with tmp.open("w", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False, indent=1)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, self.path)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def quarantine(self) -> Path:
        """Move a corrupt ledger aside (never overwrite it) and return the new path.

        Raises:
            OSError: the file cannot be renamed.
        """
        target = self.path.with_name(f"{self.path.name}.corrupt-{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%SZ}")
        os.replace(self.path, target)
        return target


# ---------------------------------------------------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------------------------------------------------
def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


class PaperTradingEngine:
    """Simulated execution of TradeSignals and mark-to-market of the open paper positions.

    Args:
        spec: frozen execution protocol (default ``PAPER_SPEC``).
        feed: price source (default: :class:`~src.execution.price_feed.YahooPriceFeed` on the same clock).
        ledger: persistence (None = in memory only, e.g. tests and dry runs).
        clock: decision clock (tz-aware UTC); injectable for replays and tests.
    """

    def __init__(self, *, spec: PaperTradingSpec = PAPER_SPEC, feed: PriceSource | None = None,
                 ledger: PaperLedger | None = None, clock: Callable[[], pd.Timestamp] = utc_now) -> None:
        self.spec = spec
        self._clock = clock
        self.feed: PriceSource = feed or YahooPriceFeed(
            intraday_interval=spec.price_interval, clock=clock,
            max_quote_age=pd.Timedelta(hours=spec.max_quote_age_h))
        self.ledger = ledger
        self._records: dict[str, ExecutionRecord] = {}
        self._market: dict[str, PriceQuote] = {}
        self.last_errors: dict[str, str] = {}
        if ledger is not None:
            self._load(ledger)

    def _load(self, ledger: PaperLedger) -> None:
        try:
            snapshot = ledger.read()
        except PaperLedgerError as exc:
            target = ledger.quarantine()
            logger.error("❌ Paper-Ledger beschädigt (%s) → nach %s verschoben; wird aus dem Signal-Log neu aufgebaut.",
                         exc, target.name)
            return
        self._records = {r.signal_id: r for r in snapshot.executions}

    def _now(self) -> pd.Timestamp:
        return pd.Timestamp(self._clock()).tz_convert("UTC")

    # -- state -----------------------------------------------------------------------------------------------------
    @property
    def records(self) -> list[ExecutionRecord]:
        """All executions, oldest signal first."""
        return sorted(self._records.values(), key=lambda r: (r.signal_time, r.signal_id))

    def get(self, signal_id: str) -> ExecutionRecord | None:
        return self._records.get(signal_id)

    @property
    def market_quotes(self) -> list[PriceQuote]:
        return [self._market[t] for t in sorted(self._market)]

    def save(self) -> None:
        """Persist the ledger (no-op without one); a write failure is logged, the in-memory state stays valid."""
        if self.ledger is None:
            return
        try:
            self.ledger.write(self._records.values(), market_quotes=self.market_quotes, spec=self.spec,
                              now=self._now())
        except OSError as exc:
            logger.error("❌ Paper-Ledger %s nicht schreibbar: %s - nächster Versuch im nächsten Zyklus.",
                         self.ledger.path, exc)

    # -- execution -------------------------------------------------------------------------------------------------
    def _register(self, signal: TradeSignal, engine_spec: str | None) -> tuple[ExecutionRecord, bool]:
        existing = self._records.get(signal.signal_id)
        if existing is not None:
            return existing, False
        record = register_signal(signal, now=self._now(), spec=self.spec, engine_spec=engine_spec)
        self._records[record.signal_id] = record
        if record.status == REJECTED:
            logger.info("⛔ Paper: %s %s nicht ausgeführt - %s | %s", record.action, record.instrument, record.reason,
                        record.signal_id)
        else:
            logger.info("📝 Paper-Order %s %s (%s, %.0f MWh) registriert, Fill = erster Kurs nach %s | %s",
                        record.action, record.instrument, record.ticker, record.size_mwh, record.signal_time,
                        record.signal_id)
        return record, True

    def execute_signal(self, signal: TradeSignal, *, engine_spec: str | None = None) -> ExecutionRecord:
        """Simulated execution of one signal: register it (idempotent by ``signal_id``), read the TTF quotes and fill at
        the first quote observed after T0 with slippage - or keep it PENDING until that quote exists.

        Returns the current record (REJECTED with the reason for a NEUTRAL, risk-gated or unpriced signal). A price-feed
        failure is logged and leaves the order PENDING (retried by :meth:`update_marks`).
        """
        record, _ = self._register(signal, engine_spec)
        if record.is_active:
            self.update_marks(only=(record.signal_id,))
        else:
            self.save()
        return self._records[record.signal_id]

    def sync_from_log(self, log: SignalLog) -> int:
        """Register every signal of the log not yet in the ledger (decision time ≤ now); returns the number added.

        An invalid single record is logged and skipped.

        Raises:
            SignalLogError: the log cannot be read.
        """
        now = self._now()
        added = 0
        for raw in log.read_records():
            try:
                signal = TradeSignal.from_record(raw)
            except SignalLogError as exc:
                logger.error("❌ Signal-Record verworfen: %s", exc)
                continue
            if signal.signal_id in self._records:
                continue
            if pd.Timestamp(signal.timestamp).tz_convert("UTC") > now:
                logger.warning("⚠️  Signal %s liegt nach der Entscheidungszeit (%s) - später.", signal.signal_id,
                               signal.timestamp)
                continue
            engine_spec = raw.get("engine_spec")
            self._register(signal, str(engine_spec) if engine_spec else None)
            added += 1
        return added

    def update_marks(self, now: pd.Timestamp | None = None, *, only: Sequence[str] | None = None) -> int:
        """Fill / mark / close every active record with one price request per ticker; persists the ledger.

        Returns the number of records that changed. A price-feed failure for a ticker is logged (``last_errors``) and
        leaves its records untouched - an unknown price is never read as a fill, a mark or an exit.
        """
        at = self._now() if now is None else pd.Timestamp(now).tz_convert("UTC")
        active = [r for r in self._records.values() if r.is_active and (only is None or r.signal_id in only)]
        by_ticker: dict[str, list[ExecutionRecord]] = {}
        for record in active:
            if record.ticker is not None:
                by_ticker.setdefault(record.ticker, []).append(record)
        changed = 0
        self.last_errors = {}
        for ticker, records in sorted(by_ticker.items()):
            start = min(r.t0 for r in records) - pd.Timedelta(days=1)
            try:
                series = self.feed.history(ticker, start, at)
            except PriceFeedError as exc:
                self.last_errors[ticker] = str(exc)
                logger.error("❌ Paper: Kurse %s nicht verfügbar (%s) - %d Position(en) unverändert.", ticker, exc,
                             len(records))
                continue
            latest = series.asof(at)
            if latest is not None:
                self._market[ticker] = dataclasses.replace(latest, weekend_fallback=is_weekend(at))
            for record in records:
                try:
                    updated = advance(record, series, at)
                except PaperTradingError as exc:
                    self.last_errors[record.signal_id] = str(exc)
                    logger.error("❌ Paper: %s nicht fortschreibbar: %s", record.signal_id, exc)
                    continue
                if updated != record:
                    self._records[record.signal_id] = updated
                    changed += 1
        if only is None and not by_ticker:
            self.refresh_market_quote(at)
        self.save()
        return changed

    def refresh_market_quote(self, now: pd.Timestamp | None = None, ticker: str = TICKER_TTF) -> PriceQuote | None:
        """Current quote of ``ticker`` for the dashboard header (weekend: Friday close); None if the feed fails."""
        try:
            quote = self.feed.latest_quote(ticker, now)
        except PriceFeedError as exc:
            self.last_errors[ticker] = str(exc)
            logger.warning("⚠️  Aktueller Kurs %s nicht verfügbar: %s", ticker, exc)
            return None
        self._market[ticker] = quote
        return quote

    def summary(self) -> str:
        counts = {s: sum(r.status == s for r in self._records.values()) for s in STATUSES}
        open_pnl = sum(r.pnl_eur or 0.0 for r in self._records.values() if r.status == OPEN)
        closed_pnl = sum(r.pnl_eur or 0.0 for r in self._records.values() if r.status == CLOSED)
        return (f"Paper: {counts[OPEN]} offen ({open_pnl:+,.2f} EUR MTM), {counts[CLOSED]} geschlossen "
                f"({closed_pnl:+,.2f} EUR realisiert), {counts[PENDING]} wartend, {counts[EXPIRED]} verfallen, "
                f"{counts[REJECTED]} nicht ausgeführt")


# ---------------------------------------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------------------------------------
def run_paper_cycle(engine: PaperTradingEngine, log: SignalLog) -> int:
    """One cycle: new signals of the log → paper orders → fills / marks / exits → ledger. Returns the signals added."""
    try:
        added = engine.sync_from_log(log)
    except SignalLogError as exc:
        logger.error("❌ Signal-Log nicht lesbar (%s) - nur Marks werden fortgeschrieben.", exc)
        added = 0
    engine.update_marks()
    return added


def run_paper_follow(engine: PaperTradingEngine, *, log: SignalLog, interval_s: float = 300.0,
                     max_cycles: int | None = None, sleeper: Callable[[float], None] = time.sleep) -> int:
    """24/7 loop of ``bot-paper-trader``: every ``interval_s`` one :func:`run_paper_cycle`.

    Returns the number of signals registered (the loop ends only after ``max_cycles`` - tests - or an interrupt).
    """
    registered = 0
    cycle = 0
    while max_cycles is None or cycle < max_cycles:
        cycle += 1
        registered += run_paper_cycle(engine, log)
        logger.info("📈 %s", engine.summary())
        if max_cycles is None or cycle < max_cycles:
            sleeper(interval_s)
    return registered


def format_ledger(records: Sequence[ExecutionRecord]) -> str:
    """Plain-text table of the ledger (CLI)."""
    lines = [f"{'Signal (UTC)':<20} {'Aktion':<6} {'Status':<8} {'Entry':>9} {'Kurs':>9} {'PnL EUR':>11}  Instrument"]
    for r in sorted(records, key=lambda x: x.signal_time, reverse=True):
        entry = "–" if r.entry_price is None else f"{r.entry_price:.3f}"
        price = "–" if r.last_price is None else f"{r.last_price:.3f}"
        pnl = "–" if r.pnl_eur is None else f"{r.pnl_eur:+,.2f}"
        lines.append(f"{r.signal_time[:19]:<20} {r.action:<6} {r.status:<8} {entry:>9} {price:>9} {pnl:>11}  "
                     f"{r.instrument}" + (f" - {r.reason}" if r.status in (REJECTED, EXPIRED) else ""))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paper-trading engine of module 5 (simulation only, no orders).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--follow", action="store_true", help="live loop: signal log → fills → marks (bot-paper-trader)")
    mode.add_argument("--once", action="store_true", help="one cycle, then print the ledger")
    mode.add_argument("--status", action="store_true", help="print the ledger (no network)")
    mode.add_argument("--price", action="store_true", help="current TTF=F quote (weekend: Friday close)")
    mode.add_argument("--verify-spec", action="store_true", help=f"exit {EXIT_SPEC} if the freeze is broken")
    parser.add_argument("--interval", type=float, default=300.0, help="loop interval in seconds (follow mode)")
    parser.add_argument("--signals-log", type=Path, default=SIGNALS_LOG_PATH)
    parser.add_argument("--ledger", type=Path, default=PAPER_LEDGER_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.verify_spec:
        problems = verify_spec()
        for problem in problems:
            print(f"❌ {problem}")
        if not problems:
            print(f"✅ {PAPER_SPEC.version} intakt ({PAPER_SPEC.sha256()[:12]}…)")
        return EXIT_SPEC if problems else EXIT_OK
    if args.price:
        try:
            quote = YahooPriceFeed().latest_quote(TICKER_TTF)
        except PriceFeedError as exc:
            print(f"❌ {exc}")
            return 1
        label = " (Wochenende → Freitag-Close)" if quote.weekend_fallback else ""
        print(f"{quote.ticker} = {quote.price:.3f} EUR/MWh, beobachtet {iso_utc(quote.observed_at_utc)} "
              f"[{quote.source}]{label}")
        return EXIT_OK
    ledger = PaperLedger(args.ledger)
    if args.status:
        try:
            print(format_ledger(ledger.read().executions))
        except PaperLedgerError as exc:
            print(f"❌ {exc}")
            return 1
        return EXIT_OK
    problems = verify_spec()
    if problems:
        for problem in problems:
            logger.error("❌ %s", problem)
        return EXIT_SPEC
    engine = PaperTradingEngine(ledger=ledger)
    log = SignalLog(args.signals_log)
    if args.once:
        run_paper_cycle(engine, log)
        print(format_ledger(engine.records))
        print(f"# {engine.summary()}", file=sys.stderr)
        return EXIT_OK
    logger.info("🧾 Paper-Trader %s (%s) folgt %s alle %.0f s: Slippage %.2f EUR/MWh, Size %.0f MWh, Fenster %.0f h, "
                "Proxies %s", PAPER_SPEC.version, PAPER_SPEC.mode, args.signals_log, args.interval,
                PAPER_SPEC.slippage_eur_per_mwh, PAPER_SPEC.size_mwh, PAPER_SPEC.holding_window_h,
                dict(PAPER_SPEC.instrument_tickers))
    try:
        run_paper_follow(engine, log=log, interval_s=args.interval)
    except KeyboardInterrupt:
        logger.info("Paper-Trader beendet.")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
