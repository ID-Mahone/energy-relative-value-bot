"""Module 5 alert manager (src/notifications/alert_manager.py, DOCUMENTATION.md §4t).

Offline: every HTTP call goes to a recording fake transport. Checks the cards (emoji badges, MarkdownV2 / Slack
escaping), the webhook payload families, retries and Retry-After, the Telegram plain-text fallback, secret redaction,
the structured-log fallback and the async dispatcher.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import pandas as pd
import pytest
import requests

from src.notifications import alert_manager as am
from src.signals import event_engine as ee

TOKEN = "123456:SECRET-telegram-token"
CHAT = "-100987654"
SLACK = "https://hooks.slack.com/services/T000/B000/SECRETPATHxyz"
NOW = pd.Timestamp("2026-10-01T12:00:00Z")


def signal(action: str = "BUY", gated: bool = False, **overrides: Any) -> ee.TradeSignal:
    fields: dict[str, Any] = {
        "timestamp": "2026-10-01T12:00:00.000000Z", "target_instrument": "DE_POWER_BASE", "action": action,
        "volume_mwh": 38_400.0, "confidence_score": 0.6, "trigger_source": "REMIT_FASTPATH", "risk_gated": gated,
        "reasoning": "REMIT ungeplanter Ausfall: CCGT_5 (gas, DE_LU) 800 MW × 48.00 h = 38,400 MWh [v1] - a.b!",
        "event_ref": "manual:ccgt_5"}
    if action != "BUY":
        fields.update(target_instrument="TTF_PROMPT", trigger_source="AIS_DISCREPANCY")
    fields.update(overrides)
    return ee.TradeSignal(**fields)


class FakeResponse(requests.Response):
    def __init__(self, status: int, body: Any = None, headers: dict[str, str] | None = None) -> None:
        super().__init__()
        self.status_code = status
        self._content = json.dumps(body if body is not None else {"ok": True}).encode()
        self.headers.update(headers or {})


class FakePoster:
    """Returns (or raises) the queued outcomes in order and records every call."""

    def __init__(self, *outcomes: FakeResponse | Exception) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, Any]] = []

    def post(self, url: str, *, json: Any, timeout: float) -> requests.Response:
        self.calls.append((url, json))
        outcome = self.outcomes.pop(0) if self.outcomes else FakeResponse(200)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def manager(poster: FakePoster, *, telegram: bool = True, webhook: str | None = SLACK,
            webhook_format: str | None = None) -> tuple[am.AlertManager, list[float]]:
    waits: list[float] = []
    config = am.AlertConfig(telegram_token=TOKEN if telegram else None, telegram_chat_id=CHAT if telegram else None,
                            webhook_url=webhook, webhook_format=webhook_format)
    return am.AlertManager(config, poster=poster, sleeper=waits.append), waits


# =====================================================================================================================
# Configuration and redaction
# =====================================================================================================================
def test_config_from_env_and_repr_never_shows_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", CHAT)
    monkeypatch.setenv("WEBHOOK_URL", SLACK)
    monkeypatch.setenv("WEBHOOK_FORMAT", " ")
    config = am.AlertConfig.from_env()
    assert config.telegram_configured and config.webhook_configured and config.webhook_format is None
    for text in (repr(config), config.describe(), repr(am.AlertManager(config, poster=FakePoster()))):
        assert TOKEN not in text and "SECRETPATH" not in text and CHAT not in text
    assert "hooks.slack.com (slack)" in config.describe()
    assert am.redact(f"GET https://api.telegram.org/bot{TOKEN}/sendMessage {SLACK}", config.secrets()) == \
        "GET https://api.telegram.org/bot***/sendMessage ***"
    assert am.redact("url: /services/T000/B000/SECRETPATHxyz", config.secrets()) == "url: ***"


def test_partial_telegram_config_disables_the_channel(caplog: pytest.LogCaptureFixture) -> None:
    poster = FakePoster()
    mgr = am.AlertManager(am.AlertConfig(telegram_token=TOKEN), poster=poster)
    report = mgr.dispatch(signal())
    assert "unvollständig" in caplog.text and poster.calls == []
    assert [(r.channel, r.status) for r in report.results] == [("log", "logged")]


@pytest.mark.parametrize(("url", "fmt"), [
    (SLACK, "slack"), ("https://contoso.webhook.office.com/webhookb2/abc", "teams"),
    ("https://outlook.office.com/webhook/abc", "teams"),
    ("https://prod-12.westeurope.logic.azure.com:443/workflows/abc/triggers/manual", "teams_workflow"),
    ("https://default123.environment.api.powerplatform.com/powerautomate/abc", "teams_workflow"),
    ("https://discord.com/api/webhooks/1/abc", "discord"), ("https://example.org/hook", "generic"),
    ("https://hooks.slack.com.evil.example/x", "generic"),
])
def test_webhook_format_detection_by_host(url: str, fmt: str) -> None:
    assert am.detect_webhook_format(url) == fmt


def test_webhook_format_override_and_invalid_override(caplog: pytest.LogCaptureFixture) -> None:
    assert am.resolve_webhook_format(am.AlertConfig(webhook_url=SLACK, webhook_format="Generic")) == "generic"
    assert am.resolve_webhook_format(am.AlertConfig(webhook_url=SLACK, webhook_format="pager")) == "slack"
    assert "pager" in caplog.text


# =====================================================================================================================
# Cards
# =====================================================================================================================
@pytest.mark.parametrize(("action", "gated", "badge"), [
    ("BUY", False, "🚀 BUY"), ("SELL", False, "📉 SELL"), ("NEUTRAL", False, "⏸️ NEUTRAL"),
    ("SELL", True, "⚠️ RISK GATED · 📉 SELL"), ("BUY", True, "⚠️ RISK GATED · 🚀 BUY")])
def test_card_badges_carry_emoji_and_label(action: str, gated: bool, badge: str) -> None:
    card = am.build_card(signal(action, gated))
    assert card.badge == badge
    for flavor in ("markdown", "telegram", "slack", "plain"):
        text = am.format_signal_card(signal(action, gated), flavor)
        assert badge.split(" · ")[-1].split(" ")[0] in text                  # action emoji
        assert ("⚠️" in text) is gated


def test_markdown_card_content() -> None:
    text = am.format_signal_card(signal(), "markdown")
    assert text.startswith("### 🚀 BUY · `DE_POWER_BASE`")
    for part in ("**Volumen:** 38,400 MWh", "**Konfidenz:** 60% ▰▰▰▰▰▰▱▱▱▱", "**Auslöser:** REMIT_FASTPATH",
                 "**Zeit:** 2026-10-01 12:00:00 UTC", "**Ereignis:** manual:ccgt_5", "**Begründung:** REMIT",
                 "Paper-Modus"):
        assert part in text
    assert signal().signal_id in text
    with pytest.raises(ValueError):
        am.format_signal_card(signal(), "html")


def _unescaped_specials(text: str) -> list[str]:
    """Reserved MarkdownV2 characters outside code spans that are not escaped (entity markers * and _ excluded)."""
    bad: list[str] = []
    in_code = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
        elif not in_code and ch in "[]()~>#+-=|{}.!":
            bad.append(ch)
        i += 1
    return bad


def test_telegram_card_escapes_every_reserved_character() -> None:
    hostile = signal(reasoning="a_b*c[d](e)~f`g>h#i+j-k=l|m{n}o.p!q\\r", event_ref="x_y.z-1")
    text = am.format_signal_card(hostile, "telegram")
    assert _unescaped_specials(text) == []
    assert "`DE_POWER_BASE`" in text                                         # instrument as code: no italic entity
    assert "a\\_b\\*c\\[d\\]\\(e\\)\\~f\\`g\\>h\\#i\\+j\\-k\\=l\\|m\\{n\\}o\\.p\\!q\\\\r" in text
    assert am.escape_markdown_v2("1.5 m (x)") == "1\\.5 m \\(x\\)"


def test_slack_card_escapes_control_characters_and_long_reasoning_is_clipped() -> None:
    text = am.format_signal_card(signal(reasoning="<script> & <@here> " + "x" * 3_000), "slack")
    assert "<script>" not in text and "&lt;script&gt; &amp; &lt;@here&gt;" in text
    assert len(am.build_card(signal(reasoning="y" * 3_000)).reasoning) == am.REASONING_MAX_CHARS
    assert am.confidence_bar(0.0) == "▱" * 10 and am.confidence_bar(1.0) == "▰" * 10
    assert am.confidence_bar(float("nan")) == "▱" * 10


@pytest.mark.parametrize("fmt", am.WEBHOOK_FORMATS)
def test_webhook_payload_families(fmt: str) -> None:
    payload = am.webhook_payload(signal("SELL", True), fmt)
    json.dumps(payload)                                                        # serialisable
    if fmt == "slack":
        assert payload["blocks"][0]["text"]["type"] == "mrkdwn" and "*⚠️ RISK GATED" in payload["text"]
    elif fmt == "teams":
        assert payload["@type"] == "MessageCard" and payload["themeColor"] == am.GATED_COLOUR
        assert payload["title"].startswith("⚠️ RISK GATED")
    elif fmt == "teams_workflow":
        content = payload["attachments"][0]["content"]
        assert payload["type"] == "message" and content["type"] == "AdaptiveCard"
        assert content["body"][0]["color"] == "Warning"
        assert {"title": "Volumen", "value": "38,400 MWh"} in content["body"][1]["facts"]
    elif fmt == "discord":
        assert len(payload["content"]) <= am.DISCORD_MAX_CHARS and "📉 SELL" in payload["content"]
    else:
        assert payload["text"].startswith("### ⚠️ RISK GATED")
    with pytest.raises(ValueError):
        am.webhook_payload(signal(), "pager")


# =====================================================================================================================
# Dispatch
# =====================================================================================================================
def test_dispatch_sends_telegram_markdown_v2_and_slack(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=am.__name__)
    poster = FakePoster(FakeResponse(200), FakeResponse(200))
    mgr, waits = manager(poster)
    report = mgr.dispatch(signal())
    assert report.delivered and not report.failed and waits == []
    assert [(r.channel, r.status, r.attempts) for r in report.results] == [("telegram", "sent", 1),
                                                                             ("webhook", "sent", 1)]
    (tg_url, tg_body), (hook_url, hook_body) = poster.calls
    assert tg_url == f"https://api.telegram.org/bot{TOKEN}/sendMessage" and hook_url == SLACK
    assert tg_body["chat_id"] == CHAT and tg_body["parse_mode"] == "MarkdownV2"
    assert tg_body["text"].startswith("🚀 BUY · `DE_POWER_BASE`")
    assert "blocks" in hook_body
    record = next(r for r in caplog.records if r.getMessage().startswith("TRADE_SIGNAL"))
    assert record.trade_signal["signal_id"] == signal().signal_id                        # type: ignore[attr-defined]
    assert record.trade_signal["alert_channels"] == {"telegram": "sent", "webhook": "sent"}  # type: ignore[attr-defined]
    assert TOKEN not in caplog.text and "SECRETPATH" not in caplog.text


def test_without_any_key_the_signal_goes_to_the_structured_log(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=am.__name__)
    poster = FakePoster()
    mgr = am.AlertManager(am.AlertConfig(), poster=poster)
    report = mgr.dispatch(signal("SELL", True))
    assert poster.calls == [] and not report.delivered and not report.failed
    assert [(r.channel, r.status) for r in report.results] == [("log", "logged")]
    assert "Kein Alert-Kanal konfiguriert" in caplog.text
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("TRADE_SIGNAL "))
    payload = json.loads(line.removeprefix("TRADE_SIGNAL "))
    assert payload["action"] == "SELL" and payload["risk_gated"] is True and payload["alert_channels"] == {
        "log": "logged"}


def test_retry_after_on_429_then_success() -> None:
    poster = FakePoster(FakeResponse(429, {"ok": False, "parameters": {"retry_after": 3}}), FakeResponse(200))
    mgr, waits = manager(poster, webhook=None)
    result = mgr.dispatch(signal()).results[0]
    assert (result.status, result.attempts) == ("sent", 2) and waits == [3.0]
    poster = FakePoster(FakeResponse(503, headers={"Retry-After": "60"}), FakeResponse(200))
    mgr, waits = manager(poster, telegram=False)
    assert mgr.dispatch(signal()).delivered and waits == [am.MAX_RETRY_WAIT_S]               # capped at 10 s


def test_server_errors_exhaust_the_attempts_with_backoff_and_never_raise() -> None:
    poster = FakePoster(FakeResponse(500), FakeResponse(502), FakeResponse(504))
    mgr, waits = manager(poster, telegram=False)
    report = mgr.dispatch(signal())
    assert not report.delivered and report.failed[0].attempts == 3 and report.failed[0].http_status == 504
    assert waits == [0.5, 1.0]


def test_connection_errors_are_retried_and_redacted(caplog: pytest.LogCaptureFixture) -> None:
    leak = requests.ConnectionError(f"HTTPSConnectionPool: Max retries exceeded with url: /bot{TOKEN}/sendMessage")
    poster = FakePoster(leak, requests.Timeout("read timed out"), leak)
    mgr, waits = manager(poster, webhook=None)
    result = mgr.dispatch(signal()).results[0]
    assert result.status == "failed" and result.attempts == 3 and waits == [0.5, 1.0]
    assert TOKEN not in result.detail and "/bot***/sendMessage" in result.detail
    assert TOKEN not in caplog.text


def test_client_errors_are_not_retried_and_invalid_url_fails_once() -> None:
    poster = FakePoster(FakeResponse(403, {"ok": False, "description": "Forbidden: bot was blocked"}))
    mgr, waits = manager(poster, webhook=None)
    result = mgr.dispatch(signal()).results[0]
    assert (result.status, result.attempts, result.http_status, waits) == ("failed", 1, 403, [])
    poster = FakePoster(requests.exceptions.InvalidURL(f"bad {SLACK}"))
    mgr, waits = manager(poster, telegram=False)
    result = mgr.dispatch(signal()).results[0]
    assert result.status == "failed" and result.attempts == 1 and "SECRETPATH" not in result.detail


def test_telegram_parse_error_falls_back_to_plain_text_once() -> None:
    poster = FakePoster(FakeResponse(400, {"ok": False, "description": "Bad Request: can't parse entities"}),
                        FakeResponse(200))
    mgr, _ = manager(poster, webhook=None)
    result = mgr.dispatch(signal()).results[0]
    assert result.status == "sent" and result.attempts == 2
    assert "parse_mode" not in poster.calls[1][1] and poster.calls[1][1]["text"].startswith("🚀 BUY · DE_POWER_BASE")


def test_non_https_webhook_is_refused_without_a_request() -> None:
    poster = FakePoster()
    mgr, _ = manager(poster, telegram=False, webhook="http://example.org/hook")
    result = mgr.dispatch(signal()).results[0]
    assert result.status == "failed" and "https" in result.detail and poster.calls == []


def test_async_dispatch_sends_both_channels_concurrently() -> None:
    poster = FakePoster(FakeResponse(200), FakeResponse(200), FakeResponse(200), FakeResponse(200))
    mgr, _ = manager(poster)
    reports = asyncio.run(mgr.dispatch_many_async([signal(), signal("SELL", True)]))
    assert [r.delivered for r in reports] == [True, True]
    assert sorted(r.channel for rep in reports for r in rep.results) == ["telegram", "telegram", "webhook", "webhook"]
    assert len(poster.calls) == 4
    single = asyncio.run(am.AlertManager(am.AlertConfig(), poster=FakePoster()).dispatch_async(signal()))
    assert [r.channel for r in single.results] == ["log"]


def test_engine_publish_with_the_alert_manager_end_to_end(tmp_path: Any) -> None:
    engine = ee.EventEngine(clock=lambda: NOW, kill_switch=lambda: False)
    produced = engine.process_ais_discrepancy("NL_GATE", -2.1, 300.0, current_sti=-0.172)
    assert produced is not None
    poster = FakePoster(FakeResponse(200))
    mgr, _ = manager(poster, telegram=False, webhook="https://contoso.webhook.office.com/webhookb2/abc")
    log = ee.SignalLog(tmp_path / "signals_log.json")
    assert ee.publish([produced], log=log, sink=mgr) == 1
    assert log.read() == [produced]
    body = poster.calls[0][1]
    assert body["@type"] == "MessageCard" and body["title"] == "⚠️ RISK GATED · 📉 SELL · TTF_PROMPT"
    assert re.search(r"Konfidenz:\*\* \d+%", body["text"])


def test_cli_show_config_and_test_card(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "WEBHOOK_URL", "WEBHOOK_FORMAT"):
        monkeypatch.delenv(name, raising=False)
    assert am.main(["--show-config"]) == 0
    assert "Telegram: – · Webhook: –" in capsys.readouterr().out
    assert am.main(["--test"]) == 0
    assert "log: logged" in capsys.readouterr().out
    card = am.channel_test_signal(NOW)
    assert card.action == "NEUTRAL" and "TESTALARM" in card.reasoning
