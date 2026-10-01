"""Real-time alert matrix for module 5 TradeSignals: Telegram, Slack / Teams webhooks, structured-log fallback.

Branch ``feature/signal-execution-engine`` (DOCUMENTATION.md §4t). Every signal of :mod:`src.signals.event_engine` is
rendered as a Markdown card with an action badge - 🚀 BUY, 📉 SELL, ⏸️ NEUTRAL, ⚠️ RISK GATED - and sent to every
configured channel. Alert / paper mode: a card is information, never an order.

Channels (credentials only from the environment via ``os.getenv`` - docker compose passes them from ``.env``; never
logged, never part of an exception text that is logged)
------------------------------------------------------------------------------------------------------------------
* **Telegram** - ``TELEGRAM_BOT_TOKEN`` + ``TELEGRAM_CHAT_ID``; ``sendMessage`` with ``parse_mode=MarkdownV2``. Every
  reserved character is escaped: an instrument such as ``DE_POWER_BASE`` would otherwise open an italic entity and
  Telegram answers ``400 can't parse entities`` - in that case the card is re-sent once as plain text.
* **Webhook** - ``WEBHOOK_URL`` (https only); payload by host: ``hooks.slack.com`` → Slack ``mrkdwn``,
  ``*.webhook.office.com`` → Teams MessageCard (legacy connector), ``*.logic.azure.com`` / ``*.powerplatform.com`` →
  Teams Workflows (Adaptive Card), ``discord.com`` → Discord, anything else → ``{"text": …}``. ``WEBHOOK_FORMAT``
  (slack | teams | teams_workflow | discord | generic) overrides the detection.
* **Fallback** - no channel configured: one structured log record per signal (``TRADE_SIGNAL {json}``, also passed
  as ``extra={"trade_signal": …}``). The structured record is written for every signal anyway (audit trail).

Delivery: timeout 5 s; up to 3 attempts on connection errors, timeouts, HTTP 429 and 5xx (backoff 0.5 s · 2^k,
``Retry-After`` / Telegram ``retry_after`` honoured up to 10 s). Failures are logged with secrets redacted and returned
in the :class:`DispatchReport` - never raised, so an alert outage cannot stop the signal loop. ``dispatch`` is
synchronous (channels in sequence); ``dispatch_async`` sends the channels concurrently (``asyncio.to_thread``).

Usage::

    python3 -m src.notifications.alert_manager --show-config     # which channels are configured (redacted)
    python3 -m src.notifications.alert_manager --test            # one clearly labelled test card to every channel
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Protocol
from urllib.parse import urlparse

import pandas as pd
import requests

from src.signals.event_engine import (
    BUY,
    INSTRUMENT_TTF,
    NEUTRAL,
    SELL,
    TRIGGER_STORAGE,
    TradeSignal,
    iso_utc,
)

logger = logging.getLogger(__name__)

TELEGRAM_TOKEN_ENV: Final[str] = "TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ENV: Final[str] = "TELEGRAM_CHAT_ID"
WEBHOOK_URL_ENV: Final[str] = "WEBHOOK_URL"
WEBHOOK_FORMAT_ENV: Final[str] = "WEBHOOK_FORMAT"
TELEGRAM_API: Final[str] = "https://api.telegram.org/bot{token}/sendMessage"

HTTP_TIMEOUT_S: Final[float] = 5.0
MAX_ATTEMPTS: Final[int] = 3
BACKOFF_BASE_S: Final[float] = 0.5
MAX_RETRY_WAIT_S: Final[float] = 10.0
RETRYABLE_STATUS: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
TELEGRAM_MAX_CHARS: Final[int] = 4_096
DISCORD_MAX_CHARS: Final[int] = 2_000
REASONING_MAX_CHARS: Final[int] = 1_500

CHANNEL_TELEGRAM: Final[str] = "telegram"
CHANNEL_WEBHOOK: Final[str] = "webhook"
CHANNEL_LOG: Final[str] = "log"
STATUS_SENT: Final[str] = "sent"
STATUS_FAILED: Final[str] = "failed"
STATUS_LOGGED: Final[str] = "logged"

FORMAT_SLACK: Final[str] = "slack"
FORMAT_TEAMS: Final[str] = "teams"
FORMAT_TEAMS_WORKFLOW: Final[str] = "teams_workflow"
FORMAT_DISCORD: Final[str] = "discord"
FORMAT_GENERIC: Final[str] = "generic"
WEBHOOK_FORMATS: Final[tuple[str, ...]] = (FORMAT_SLACK, FORMAT_TEAMS, FORMAT_TEAMS_WORKFLOW, FORMAT_DISCORD,
                                           FORMAT_GENERIC)

ACTION_EMOJI: Final[dict[str, str]] = {BUY: "🚀", SELL: "📉", NEUTRAL: "⏸️"}
GATED_EMOJI: Final[str] = "⚠️"
ACTION_COLOUR: Final[dict[str, str]] = {BUY: "3987e5", SELL: "d95926", NEUTRAL: "8b8a84"}   # dashboard palette
GATED_COLOUR: Final[str] = "fab219"
FOOTER_TEXT: Final[str] = "Paper-Modus · keine Order · keine validierte Alpha"

_MDV2_SPECIAL: Final[str] = "_*[]()~`>#+-=|{}.!\\"


# ---------------------------------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AlertConfig:
    """Channel credentials (``repr`` never shows a secret)."""

    telegram_token: str | None = field(default=None, repr=False)
    telegram_chat_id: str | None = field(default=None, repr=False)
    webhook_url: str | None = field(default=None, repr=False)
    webhook_format: str | None = None

    @classmethod
    def from_env(cls) -> AlertConfig:
        """Read the channels from the process environment (empty values count as missing)."""
        def env(name: str) -> str | None:
            value = os.getenv(name)
            return value.strip() if value and value.strip() else None

        return cls(telegram_token=env(TELEGRAM_TOKEN_ENV), telegram_chat_id=env(TELEGRAM_CHAT_ENV),
                   webhook_url=env(WEBHOOK_URL_ENV), webhook_format=env(WEBHOOK_FORMAT_ENV))

    @property
    def telegram_configured(self) -> bool:
        return bool(self.telegram_token and self.telegram_chat_id)

    @property
    def webhook_configured(self) -> bool:
        return bool(self.webhook_url)

    @property
    def any_channel(self) -> bool:
        return self.telegram_configured or self.webhook_configured

    def secrets(self) -> tuple[str, ...]:
        """Strings that must never appear in a log line (token, webhook URL and its path)."""
        out: list[str] = []
        if self.telegram_token:
            out.append(self.telegram_token)
        if self.webhook_url:
            out.append(self.webhook_url)
            parsed = urlparse(self.webhook_url)
            tail = parsed.path + (f"?{parsed.query}" if parsed.query else "")
            if len(tail) > 1:
                out.append(tail)
        return tuple(sorted(out, key=len, reverse=True))

    def describe(self) -> str:
        """Redacted one-line summary for operators."""
        webhook = "–"
        if self.webhook_url:
            webhook = f"{urlparse(self.webhook_url).hostname or '?'} ({resolve_webhook_format(self)})"
        telegram = "konfiguriert" if self.telegram_configured else (
            "unvollständig" if self.telegram_token or self.telegram_chat_id else "–")
        return f"Telegram: {telegram} · Webhook: {webhook}"


def redact(text: str, secrets: Iterable[str]) -> str:
    """Replace every secret (longest first) with ``***``."""
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def detect_webhook_format(url: str) -> str:
    """Payload family of a webhook URL by its host."""
    host = (urlparse(url).hostname or "").lower()
    if host == "hooks.slack.com":
        return FORMAT_SLACK
    if host.endswith(".webhook.office.com") or host == "outlook.office.com":
        return FORMAT_TEAMS
    if host.endswith(".logic.azure.com") or host.endswith(".powerplatform.com"):
        return FORMAT_TEAMS_WORKFLOW
    if host in ("discord.com", "discordapp.com", "ptb.discord.com", "canary.discord.com"):
        return FORMAT_DISCORD
    return FORMAT_GENERIC


def resolve_webhook_format(config: AlertConfig) -> str:
    """``WEBHOOK_FORMAT`` if valid, else the host detection (an invalid override is logged and ignored)."""
    if config.webhook_format:
        fmt = config.webhook_format.lower()
        if fmt in WEBHOOK_FORMATS:
            return fmt
        logger.error("❌ %s=%r unbekannt (%s) - Format wird aus dem Host erkannt.", WEBHOOK_FORMAT_ENV,
                     config.webhook_format, ", ".join(WEBHOOK_FORMATS))
    return detect_webhook_format(config.webhook_url or "")


# ---------------------------------------------------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SignalCard:
    """Channel-neutral content of one alert."""

    badge: str                              # "🚀 BUY" / "⚠️ RISK GATED · 📉 SELL"
    action: str
    instrument: str
    gated: bool
    fields: tuple[tuple[str, str], ...]     # (label, value)
    reasoning: str
    footer: str
    colour: str                             # hex without '#'

    @property
    def title(self) -> str:
        return f"{self.badge} · {self.instrument}"


def confidence_bar(score: float, width: int = 10) -> str:
    """``▰▰▰▱▱`` meter of a score in [0, 1] (text, so it also renders in plain-text channels)."""
    filled = 0 if not math.isfinite(score) else max(0, min(width, round(score * width)))
    return "▰" * filled + "▱" * (width - filled)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def build_card(signal: TradeSignal) -> SignalCard:
    """Card content of a signal."""
    badge = f"{ACTION_EMOJI[signal.action]} {signal.action}"
    if signal.risk_gated:
        badge = f"{GATED_EMOJI} RISK GATED · {badge}"
    stamp = pd.Timestamp(signal.timestamp).tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S UTC")
    fields: list[tuple[str, str]] = [
        ("Volumen", f"{signal.volume_mwh:,.0f} MWh"),
        ("Konfidenz", f"{signal.confidence_score:.0%} {confidence_bar(signal.confidence_score)}"),
        ("Auslöser", signal.trigger_source),
        ("Zeit", stamp),
    ]
    if signal.event_ref:
        fields.append(("Ereignis", signal.event_ref))
    return SignalCard(badge=badge, action=signal.action, instrument=signal.target_instrument,
                      gated=signal.risk_gated, fields=tuple(fields),
                      reasoning=_clip(signal.reasoning, REASONING_MAX_CHARS),
                      footer=f"{FOOTER_TEXT} · Signal {signal.signal_id}",
                      colour=GATED_COLOUR if signal.risk_gated else ACTION_COLOUR[signal.action])


def escape_markdown_v2(text: str) -> str:
    """Telegram MarkdownV2: backslash before every reserved character."""
    return "".join(f"\\{ch}" if ch in _MDV2_SPECIAL else ch for ch in text)


def _escape_code_v2(text: str) -> str:
    """Telegram MarkdownV2 inside ``code``: only ` and \\ are reserved."""
    return text.replace("\\", "\\\\").replace("`", "\\`")


def _escape_slack(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def format_signal_card(signal: TradeSignal, flavor: str = "markdown") -> str:
    """Render a signal as a card: ``markdown`` (CommonMark), ``telegram`` (MarkdownV2), ``slack`` (mrkdwn), ``plain``.

    Raises:
        ValueError: unknown flavor.
    """
    card = build_card(signal)
    if flavor == "markdown":
        lines = [f"### {card.badge} · `{card.instrument}`", ""]
        lines += [f"- **{label}:** {value}" for label, value in card.fields]
        lines += ["", f"**Begründung:** {card.reasoning}", "", f"_{card.footer}_"]
        return "\n".join(lines)
    if flavor == "telegram":
        lines = [f"{escape_markdown_v2(card.badge)} · `{_escape_code_v2(card.instrument)}`"]
        lines += [f"*{escape_markdown_v2(label)}:* {escape_markdown_v2(value)}" for label, value in card.fields]
        lines += ["", f"_Begründung:_ {escape_markdown_v2(card.reasoning)}", "",
                  f"_{escape_markdown_v2(card.footer)}_"]
        return "\n".join(lines)
    if flavor == "slack":
        lines = [f"*{_escape_slack(card.badge)}* · `{_escape_slack(card.instrument)}`"]
        lines += [f"*{_escape_slack(label)}:* {_escape_slack(value)}" for label, value in card.fields]
        lines += [f"_Begründung:_ {_escape_slack(card.reasoning)}", f"_{_escape_slack(card.footer)}_"]
        return "\n".join(lines)
    if flavor == "plain":
        lines = [card.title]
        lines += [f"{label}: {value}" for label, value in card.fields]
        lines += [f"Begründung: {card.reasoning}", card.footer]
        return "\n".join(lines)
    raise ValueError(f"Unbekanntes Kartenformat {flavor!r} (markdown | telegram | slack | plain).")


def webhook_payload(signal: TradeSignal, fmt: str) -> dict[str, Any]:
    """JSON body of a webhook POST for the given payload family.

    Raises:
        ValueError: unknown format.
    """
    card = build_card(signal)
    if fmt == FORMAT_SLACK:
        text = format_signal_card(signal, "slack")
        return {"text": text, "blocks": [{"type": "section", "text": {"type": "mrkdwn", "text": text}}]}
    if fmt == FORMAT_TEAMS:
        body = "\n\n".join([*(f"**{label}:** {value}" for label, value in card.fields),
                            f"**Begründung:** {card.reasoning}", f"_{card.footer}_"])
        return {"@type": "MessageCard", "@context": "https://schema.org/extensions", "summary": card.title,
                "themeColor": card.colour, "title": card.title, "text": body}
    if fmt == FORMAT_TEAMS_WORKFLOW:
        return {"type": "message", "attachments": [{
            "contentType": "application/vnd.microsoft.card.adaptive", "contentUrl": None,
            "content": {
                "$schema": "http://adaptivecards.io/schemas/adaptive-card.json", "type": "AdaptiveCard",
                "version": "1.4",
                "body": [
                    {"type": "TextBlock", "text": card.title, "weight": "Bolder", "size": "Medium", "wrap": True,
                     "color": "Warning" if card.gated else "Default"},
                    {"type": "FactSet", "facts": [{"title": label, "value": value} for label, value in card.fields]},
                    {"type": "TextBlock", "text": card.reasoning, "wrap": True},
                    {"type": "TextBlock", "text": card.footer, "isSubtle": True, "size": "Small", "wrap": True},
                ]}}]}
    if fmt == FORMAT_DISCORD:
        return {"content": _clip(format_signal_card(signal, "markdown"), DISCORD_MAX_CHARS)}
    if fmt == FORMAT_GENERIC:
        return {"text": format_signal_card(signal, "markdown")}
    raise ValueError(f"Unbekanntes Webhook-Format {fmt!r} ({', '.join(WEBHOOK_FORMATS)}).")


# ---------------------------------------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------------------------------------
class HttpPoster(Protocol):
    """``requests.post``-compatible transport (injectable for tests)."""

    def post(self, url: str, *, json: Any, timeout: float) -> requests.Response: ...


class RequestsPoster:
    """Default transport: one ``requests.post`` per call (no shared session → safe across ``to_thread`` workers)."""

    def post(self, url: str, *, json: Any, timeout: float) -> requests.Response:
        return requests.post(url, json=json, timeout=timeout)


@dataclass(frozen=True, slots=True)
class ChannelResult:
    """Outcome of one channel for one signal."""

    channel: str
    status: str                 # sent | failed | logged
    attempts: int = 0
    http_status: int | None = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in (STATUS_SENT, STATUS_LOGGED)


@dataclass(frozen=True, slots=True)
class DispatchReport:
    """Per-channel outcome of one signal."""

    signal_id: str
    results: tuple[ChannelResult, ...]

    @property
    def delivered(self) -> bool:
        """At least one external channel accepted the card."""
        return any(r.status == STATUS_SENT for r in self.results)

    @property
    def failed(self) -> tuple[ChannelResult, ...]:
        return tuple(r for r in self.results if r.status == STATUS_FAILED)


def _retry_after(response: requests.Response) -> float | None:
    """Seconds from ``Retry-After`` or Telegram's ``parameters.retry_after``."""
    header = response.headers.get("Retry-After")
    if header:
        try:
            return max(0.0, float(header))
        except ValueError:
            pass
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, dict) and isinstance(body.get("parameters"), dict):
        value = body["parameters"].get("retry_after")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0.0, float(value))
    return None


def _body_snippet(response: requests.Response, limit: int = 200) -> str:
    try:
        return response.text[:limit]
    except (UnicodeDecodeError, AttributeError):
        return ""


# ---------------------------------------------------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------------------------------------------------
class AlertManager:
    """Dispatches TradeSignals to Telegram and a Slack/Teams webhook; structured logging if neither is configured.

    Args:
        config: channels (default: :meth:`AlertConfig.from_env`).
        poster: HTTP transport (default ``requests.post``).
        sleeper: wait function between retries (injectable).
    """

    def __init__(self, config: AlertConfig | None = None, *, poster: HttpPoster | None = None,
                 sleeper: Callable[[float], None] = time.sleep) -> None:
        self.config = AlertConfig.from_env() if config is None else config
        self._poster: HttpPoster = poster or RequestsPoster()
        self._sleep = sleeper
        self._secrets = self.config.secrets()
        self._webhook_format = resolve_webhook_format(self.config) if self.config.webhook_configured else None
        if (self.config.telegram_token is None) != (self.config.telegram_chat_id is None):
            logger.warning("⚠️  Telegram unvollständig konfiguriert (%s und %s nötig) - Kanal deaktiviert.",
                           TELEGRAM_TOKEN_ENV, TELEGRAM_CHAT_ENV)
        if not self.config.any_channel:
            logger.warning("⚠️  Kein Alert-Kanal konfiguriert (%s/%s, %s) - Signale nur im strukturierten Log.",
                           TELEGRAM_TOKEN_ENV, TELEGRAM_CHAT_ENV, WEBHOOK_URL_ENV)

    def __repr__(self) -> str:
        return f"AlertManager({self.config.describe()})"

    def _redact(self, text: str) -> str:
        return redact(text, self._secrets)

    # -- HTTP with retries -------------------------------------------------------------------------------------------
    def _post(self, channel: str, url: str, payload: dict[str, Any]) -> tuple[ChannelResult, requests.Response | None]:
        last_detail = ""
        last_status: int | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            wait = BACKOFF_BASE_S * 2 ** (attempt - 1)
            try:
                response = self._poster.post(url, json=payload, timeout=HTTP_TIMEOUT_S)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_detail = self._redact(f"{type(exc).__name__}: {exc}")
                last_status = None
            except requests.RequestException as exc:
                detail = self._redact(f"{type(exc).__name__}: {exc}")
                logger.error("❌ Alert %s fehlgeschlagen (nicht wiederholbar): %s", channel, detail)
                return ChannelResult(channel, STATUS_FAILED, attempt, None, detail), None
            else:
                status = response.status_code
                if 200 <= status < 300:
                    return ChannelResult(channel, STATUS_SENT, attempt, status), response
                last_status = status
                last_detail = self._redact(f"HTTP {status}: {_body_snippet(response)}")
                if status not in RETRYABLE_STATUS:
                    logger.error("❌ Alert %s abgelehnt: %s", channel, last_detail)
                    return ChannelResult(channel, STATUS_FAILED, attempt, status, last_detail), response
                hinted = _retry_after(response)
                wait = hinted if hinted is not None else wait
            if attempt < MAX_ATTEMPTS:
                logger.warning("⚠️  Alert %s Versuch %d/%d: %s - neuer Versuch in %.1f s.", channel, attempt,
                               MAX_ATTEMPTS, last_detail, min(wait, MAX_RETRY_WAIT_S))
                self._sleep(min(wait, MAX_RETRY_WAIT_S))
        logger.error("❌ Alert %s nach %d Versuchen nicht zugestellt: %s", channel, MAX_ATTEMPTS, last_detail)
        return ChannelResult(channel, STATUS_FAILED, MAX_ATTEMPTS, last_status, last_detail), None

    # -- channels ----------------------------------------------------------------------------------------------------
    def send_telegram(self, signal: TradeSignal) -> ChannelResult:
        """MarkdownV2 card; one plain-text retry if Telegram rejects the entities."""
        token, chat_id = self.config.telegram_token, self.config.telegram_chat_id
        if not (token and chat_id):
            return ChannelResult(CHANNEL_TELEGRAM, STATUS_FAILED, 0, None, "nicht konfiguriert")
        url = TELEGRAM_API.format(token=token)
        text = format_signal_card(signal, "telegram")
        if len(text) > TELEGRAM_MAX_CHARS:
            text = format_signal_card(signal, "plain")[:TELEGRAM_MAX_CHARS]
            payload: dict[str, Any] = {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
        else:
            payload = {"chat_id": chat_id, "text": text, "parse_mode": "MarkdownV2",
                       "disable_web_page_preview": True}
        result, _ = self._post(CHANNEL_TELEGRAM, url, payload)
        if result.status == STATUS_FAILED and result.http_status == 400 and "parse" in result.detail.lower():
            logger.warning("⚠️  Telegram lehnt MarkdownV2 ab - sende die Karte als Klartext.")
            plain = {"chat_id": chat_id, "text": format_signal_card(signal, "plain")[:TELEGRAM_MAX_CHARS],
                     "disable_web_page_preview": True}
            retry, _ = self._post(CHANNEL_TELEGRAM, url, plain)
            return ChannelResult(CHANNEL_TELEGRAM, retry.status, result.attempts + retry.attempts, retry.http_status,
                                 f"Klartext-Fallback: {retry.detail}".rstrip(": "))
        return result

    def send_webhook(self, signal: TradeSignal) -> ChannelResult:
        """Slack / Teams / Discord / generic webhook (https only)."""
        url = self.config.webhook_url
        if not url or self._webhook_format is None:
            return ChannelResult(CHANNEL_WEBHOOK, STATUS_FAILED, 0, None, "nicht konfiguriert")
        if urlparse(url).scheme != "https":
            detail = f"{WEBHOOK_URL_ENV} muss https sein - nicht gesendet."
            logger.error("❌ %s", detail)
            return ChannelResult(CHANNEL_WEBHOOK, STATUS_FAILED, 0, None, detail)
        result, _ = self._post(CHANNEL_WEBHOOK, url, webhook_payload(signal, self._webhook_format))
        return result

    def log_signal(self, signal: TradeSignal, results: Sequence[ChannelResult] = ()) -> None:
        """Structured audit record (always written; the only output when no channel is configured)."""
        record = {**signal.to_record(), "alert_channels": {r.channel: r.status for r in results}}
        logger.info("TRADE_SIGNAL %s", json.dumps(record, ensure_ascii=False, sort_keys=True),
                    extra={"trade_signal": record})

    # -- dispatch ----------------------------------------------------------------------------------------------------
    def _finish(self, signal: TradeSignal, results: list[ChannelResult]) -> DispatchReport:
        if not results:
            results.append(ChannelResult(CHANNEL_LOG, STATUS_LOGGED))
        self.log_signal(signal, results)
        return DispatchReport(signal.signal_id, tuple(results))

    def dispatch(self, signal: TradeSignal) -> DispatchReport:
        """Synchronous: every configured channel in sequence, then the structured log record."""
        results: list[ChannelResult] = []
        if self.config.telegram_configured:
            results.append(self.send_telegram(signal))
        if self.config.webhook_configured:
            results.append(self.send_webhook(signal))
        return self._finish(signal, results)

    async def dispatch_async(self, signal: TradeSignal) -> DispatchReport:
        """Asynchronous: the configured channels concurrently in worker threads, then the structured log record."""
        jobs: list[Callable[[TradeSignal], ChannelResult]] = []
        if self.config.telegram_configured:
            jobs.append(self.send_telegram)
        if self.config.webhook_configured:
            jobs.append(self.send_webhook)
        results = list(await asyncio.gather(*(asyncio.to_thread(job, signal) for job in jobs)))
        return self._finish(signal, results)

    def dispatch_many(self, signals: Iterable[TradeSignal]) -> list[DispatchReport]:
        return [self.dispatch(s) for s in signals]

    async def dispatch_many_async(self, signals: Iterable[TradeSignal]) -> list[DispatchReport]:
        return list(await asyncio.gather(*(self.dispatch_async(s) for s in signals)))


def channel_test_signal(now: pd.Timestamp | None = None) -> TradeSignal:
    """A clearly labelled NEUTRAL card for channel checks (never written to the signal log)."""
    stamp = pd.Timestamp.now(tz="UTC") if now is None else now
    return TradeSignal(timestamp=iso_utc(stamp), target_instrument=INSTRUMENT_TTF, action=NEUTRAL, volume_mwh=0.0,
                       confidence_score=0.0, trigger_source=TRIGGER_STORAGE, risk_gated=False, event_ref="alert-test",
                       reasoning="TESTALARM des Alert-Managers - Kanalprüfung, kein Signal, keine Position.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Module 5 alert manager (Telegram / Slack / Teams).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--show-config", action="store_true", help="configured channels (redacted)")
    mode.add_argument("--test", action="store_true", help="send one labelled test card to every channel")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    manager = AlertManager()
    if args.show_config:
        print(manager.config.describe())
        return 0
    report = manager.dispatch(channel_test_signal())
    for result in report.results:
        print(f"{result.channel}: {result.status} {result.detail}".rstrip())
    return 0 if all(r.ok for r in report.results) else 1


if __name__ == "__main__":
    sys.exit(main())
