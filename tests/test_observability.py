import asyncio
import json
import os
from decimal import Decimal
from threading import Event
from time import perf_counter

import httpx
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.observability import tracing
from app.observability.events import TraceEvent
from app.routing.gateway import Gateway
from app.schemas import Generation, ProviderError, ProviderFailure, Usage

TOKEN = "private-test-key-12345678901234567890"
CHAT = "/v1/chat/completions"
BODY = {
    "model": "routewise-rule",
    "messages": [{"role": "user", "content": "private prompt"}],
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(name)
    from app.main import create_app

    settings = Settings(
        gateway_token=TOKEN,
        fallback_enabled=True,
        fallback_model={"provider": "fixture", "model_id": "backup"},
    )
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(settings)),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    )


@pytest.fixture
def events(monkeypatch):
    tracing._pending.join()
    records = []
    monkeypatch.setattr(
        tracing, "_write", lambda line: records.append(json.loads(line))
    )
    yield records
    tracing._pending.join()
    for sentinel in (
        TOKEN,
        "private prompt",
        "private answer",
        "private reasoning",
        "private error",
        "private upstream",
        "Synthetic fixture",
    ):
        assert sentinel not in json.dumps(records)


@pytest.mark.parametrize("field", ["prompt", "output", "reasoning", "headers", "error"])
def test_event_rejects_private_fields(field):
    with pytest.raises(ValidationError, match="extra_forbidden"):
        TraceEvent(event="request", request_id="a" * 32, **{field: "secret"})


@pytest.mark.asyncio
async def test_cached_request_has_no_generation(client, events):
    async with client:
        first = await client.post(CHAT, json=BODY)
        hit = await client.post(CHAT, json=BODY)
    tracing._pending.join()
    assert first.status_code == hit.status_code == 200
    for response, status in [(first, "miss"), (hit, "hit")]:
        rows = [
            e for e in events if e["request_id"] == response.headers["x-request-id"]
        ]
        expected = ["request", "routing", "cache"]
        if status == "miss":
            expected.append("attempt")
        assert [row["event"] for row in rows] == [*expected, "completion"]
        assert rows[1]["strategy"] == "rule" and rows[1]["selected_role"] == "small"
        assert rows[2]["cache_status"] == status
        assert rows[-1]["status_code"] == 200 and rows[-1]["duration_ms"] >= 0
        assert rows[-1]["estimated_cost_usd"] == "0"


@pytest.mark.asyncio
async def test_rejection_logs_no_body_or_url(client, events):
    async with client:
        denied = await client.post(
            CHAT + "?secret=private", headers={"Authorization": "Bearer bad"}, json=BODY
        )
    tracing._pending.join()
    assert [e["event"] for e in events] == ["request", "completion"]
    assert events[-1]["status_code"] == denied.status_code == 401
    assert "secret" not in json.dumps(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
async def test_correlated_attempts(client, events, monkeypatch, recover):
    async def generate(self, request, model, timeout_s, *, request_id):
        if model.model_id == "small" or not recover:
            raise ProviderError(
                ProviderFailure(
                    model=model,
                    category="temporary",
                    latency_ms=1,
                    upstream_request_id="private upstream",
                    usage=Usage(input_tokens=3),
                )
            ) from RuntimeError("private error")
        return Generation(
            request_id=request_id,
            model=model,
            text="private answer",
            latency_ms=5,
            finish_reason="stop",
            usage=Usage(input_tokens=6, output_tokens=2),
            estimated_cost_usd=Decimal("0.00012"),
            upstream_request_id="private reasoning",
        )

    monkeypatch.setattr(Gateway, "_generate", generate)
    async with client:
        response = await client.post(CHAT, json=BODY)
    tracing._pending.join()
    assert {e["request_id"] for e in events} == {response.headers["x-request-id"]}
    primary, backup = [e for e in events if e["event"] == "attempt"]
    assert primary["attempt"] == "primary" and primary["failure"] == "temporary"
    assert primary["input_tokens"] == 3 and "output_tokens" not in primary
    assert backup["attempt"] == "fallback" and backup["model_id"] == "backup"
    assert (
        events[-1]["status_code"] == response.status_code == (200 if recover else 503)
    )
    if recover:
        assert backup["input_tokens"] == 6 and backup["output_tokens"] == 2
        assert backup["estimated_cost_usd"] == "0.00012"
        assert events[-1]["fallback_used"] and not events[-1]["cost_complete"]
    else:
        assert backup["failure"] == "temporary"


@pytest.mark.asyncio
async def test_exporter_failure(client, monkeypatch):
    tracing._pending.join()
    entered, release = Event(), Event()
    lines = []

    def stalled(line):
        lines.append(line)
        entered.set()
        release.wait(3)
        raise RuntimeError("private error")

    monkeypatch.setattr(tracing, "_write", stalled)
    try:
        async with client:
            start = perf_counter()
            response = await client.post(CHAT, json=BODY)
            assert response.status_code == 200 and perf_counter() - start < 1
            assert entered.wait(1)
    finally:
        release.set()
        tracing._pending.join()
    assert len(lines) == 5
    for sentinel in (TOKEN, "private prompt", "Synthetic fixture", "private error"):
        assert sentinel not in "".join(lines)


@pytest.mark.asyncio
async def test_cancelled_attempt_is_not_a_provider_timeout(client, events, monkeypatch):
    started = asyncio.Event()

    async def stall(self, request, model, timeout_s, *, request_id):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(Gateway, "_generate", stall)
    async with client:
        task = asyncio.create_task(client.post(CHAT, json=BODY))
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    tracing._pending.join()
    attempts = [e for e in events if e["event"] == "attempt"]
    assert len(attempts) == 1 and attempts[0]["failure"] == "cancelled"
    (completion,) = [e for e in events if e["event"] == "completion"]
    assert completion["failure"] == "cancelled" and "status_code" not in completion


@pytest.mark.asyncio
async def test_telemetry_setup_failure_does_not_break_chat(client, monkeypatch):
    def broken(event):
        raise RuntimeError("private error")

    monkeypatch.setattr(tracing, "emit", broken)
    async with client:
        response = await client.post(CHAT, json=BODY)
    assert response.status_code == 200 and "private error" not in response.text


def test_log_level_filters_info_and_unknown_fields(events, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    settings = Settings.model_construct(log_level="WARNING")
    tracing.record(settings, "a" * 32, "request")
    tracing.record(
        settings, "a" * 32, "completion", status_code=503, prompt="private prompt"
    )
    tracing.record(settings, "a" * 32, "completion", status_code=401)
    tracing._pending.join()
    assert [e["level"] for e in events] == ["WARNING"]


def test_full_queue_drops_new_events(monkeypatch):
    from queue import Full

    def saturated(event):
        raise Full

    monkeypatch.setattr(tracing._pending, "put_nowait", saturated)
    tracing.emit(TraceEvent(event="request", request_id="b" * 32))
