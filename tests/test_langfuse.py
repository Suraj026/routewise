import asyncio
import json
import os
from decimal import Decimal

import httpx
import pytest

from app.config import Settings
from app.routing.gateway import Gateway
from app.schemas import Generation, ProviderError, ProviderFailure, Usage
from evals.replay import PolicyConfig, replay

BASE = "https://langfuse.test"
TRACES = BASE + "/api/public/otel/v1/traces"
SCORES = BASE + "/api/public/scores"
TOKEN = "temporary-gateway-token-1234567890"
KEY = "test-telemetry-credential"
PATH = "/v1/chat/completions"
BODY = {
    "model": "routewise-rule",
    "messages": [{"role": "user", "content": "private prompt"}],
}


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(name)
    return Settings(
        mode="fixture",
        gateway_token=TOKEN,
        log_level="ERROR",
        fallback_enabled=True,
        fallback_model={"provider": "fixture", "model_id": "backup"},
        langfuse_enabled=True,
        langfuse_base_url=BASE,
        langfuse_secret_key=KEY,
        langfuse_project_id="project",
        langfuse_timeout_s=0.5,
    )


def api(config):
    from app.main import create_app

    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(config)),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    )


def spans(request):
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["langfuse-project-id"] == "project"
    assert request.headers["x-langfuse-ingestion-version"] == "4"
    for value in (
        KEY,
        TOKEN,
        "private prompt",
        "private answer",
        "private upstream",
        "private reasoning",
        "private exception",
        "Synthetic fixture",
    ):
        assert value.encode() not in request.content
    return json.loads(request.content)["resourceSpans"][0]["scopeSpans"][0]["spans"]


def attrs(span):
    return {a["key"]: a["value"]["stringValue"] for a in span["attributes"]}


def test_default_and_secret(config):
    assert not Settings().langfuse_enabled
    assert KEY not in repr(config) and KEY not in config.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result,outcome",
    [
        (httpx.Response(200, json={}), "accepted"),
        (httpx.Response(401, text="private error"), "http_error"),
        (
            httpx.Response(200, json={"partialSuccess": {"rejectedSpans": 1}}),
            "rejected",
        ),
        (httpx.ReadTimeout("private error"), "timeout"),
        (httpx.ConnectError("private error"), "connection_error"),
        (None, "invalid_config"),
    ],
)
async def test_export_logs_safe_outcome_without_breaking_chat(
    config, respx_mock, monkeypatch, result, outcome
):
    from app.observability import tracing

    config.log_level = "INFO"
    if result is None:
        config.langfuse_project_id = None
    else:
        respx_mock.post(TRACES).mock(side_effect=[result])
    tracing._pending.join()
    lines = []
    monkeypatch.setattr(tracing, "_write", lines.append)
    async with api(config) as client:
        response = await client.post(PATH, json=BODY)
    tracing._pending.join()
    assert response.status_code == 200
    events = [json.loads(line) for line in lines]
    [export] = [event for event in events if event["event"] == "langfuse_export"]
    assert export["request_id"] == response.headers["x-request-id"]
    assert export["export_status"] == outcome
    assert export["level"] == ("INFO" if outcome == "accepted" else "WARNING")
    if outcome == "http_error":
        assert export["status_code"] == 401
    for value in (TOKEN, KEY, "private prompt", "private error"):
        assert value not in "".join(lines)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override",
    [
        {"langfuse_enabled": False},
        {"langfuse_project_id": None},
        {"langfuse_secret_key": None},
        {"langfuse_base_url": "http://unsafe.test"},
        {"langfuse_base_url": "https://name@unsafe.test"},
    ],
)
async def test_disabled_or_unusable_config_stays_local(config, override, respx_mock):
    async with api(config.model_copy(update=override)) as client:
        assert (await client.post(PATH, json=BODY)).status_code == 200
    assert not respx_mock.calls


@pytest.mark.asyncio
async def test_otlp_cache_and_routing(config, respx_mock):
    route = respx_mock.post(TRACES).respond(200, json={})
    async with api(config) as client:
        denied = await client.post(
            PATH, json=BODY, headers={"Authorization": "Bearer wrong"}
        )
        assert denied.status_code == 401 and not route.called
        responses = [await client.post(PATH, json=BODY) for _ in range(2)]
    assert route.call_count == 2
    for response, call, status in zip(
        responses, route.calls, ("miss", "hit"), strict=True
    ):
        root, routing, cache, *attempts = spans(call.request)
        assert root["traceId"] == response.headers["x-request-id"]
        assert attrs(root)["langfuse.observation.metadata.status_code"] == "200"
        assert attrs(routing)["langfuse.observation.metadata.strategy"] == "rule"
        assert attrs(cache)["langfuse.observation.metadata.cache_status"] == status
        assert len(attempts) == int(status == "miss")
        for child in (routing, cache, *attempts):
            assert child["parentSpanId"] == root["spanId"]
            assert child["traceId"] == root["traceId"]
            assert int(child["startTimeUnixNano"]) <= int(child["endTimeUnixNano"])


@pytest.mark.asyncio
async def test_private_fallback_generations(config, respx_mock, monkeypatch):
    async def generate(self, request, model, timeout_s, *, request_id):
        if model.model_id == "small":
            raise ProviderError(
                ProviderFailure(
                    model=model,
                    category="temporary",
                    latency_ms=1,
                    upstream_request_id="private upstream",
                )
            ) from RuntimeError("private exception")
        return Generation(
            request_id=request_id,
            model=model,
            text="private answer",
            finish_reason="stop",
            latency_ms=1,
            usage=Usage(input_tokens=10, output_tokens=4),
            estimated_cost_usd=Decimal("0.0003"),
            upstream_request_id="private reasoning",
        )

    monkeypatch.setattr(Gateway, "_generate", generate)
    route = respx_mock.post(TRACES).respond(200, json={})
    async with api(config) as client:
        response = await client.post(PATH, json=BODY)
    assert response.status_code == 200
    root, _, _, primary, backup = spans(route.calls[0].request)
    for span in (primary, backup):
        assert span["parentSpanId"] == root["spanId"]
        assert attrs(span)["langfuse.observation.type"] == "generation"
    assert primary["status"]["code"] == 2
    assert attrs(primary)["langfuse.observation.metadata.failure"] == "temporary"
    assert attrs(backup)["langfuse.observation.model.name"] == "backup"
    assert json.loads(attrs(backup)["langfuse.observation.usage_details"]) == {
        "input": 10,
        "output": 4,
    }
    assert json.loads(attrs(backup)["langfuse.observation.cost_details"]) == {
        "total": 0.0003
    }


@pytest.mark.asyncio
async def test_stalled_export_is_bounded(config, respx_mock):
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def stalled(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    respx_mock.post(TRACES).mock(side_effect=stalled)
    config.langfuse_timeout_s = 0.1
    async with api(config) as client, asyncio.timeout(1):
        response = await client.post(PATH, json=BODY)
    assert response.status_code == 200 and started.is_set() and cancelled.is_set()


@pytest.mark.asyncio
async def test_replay_scores_opt_in(config, respx_mock, make_row, training_rows):
    from evals.replay import export_replay_scores
    from training.train import fit

    rows = [
        make_row(51, False, split="validation"),
        make_row(51, True, split="validation", model_id="strong"),
        make_row(52, True, split="validation"),
    ]
    policy = PolicyConfig(
        rows[0].attempt.model, rows[1].attempt.model, fit(training_rows), 0.0, 94
    )
    expected = replay(rows, policy)
    assert not respx_mock.calls
    traces = respx_mock.post(TRACES).respond(200, json={})
    scores = respx_mock.post(SCORES).respond(200, json={})
    for _ in range(2):
        assert await export_replay_scores(rows, policy, config) == 1
    assert replay(rows, policy) == expected
    assert traces.call_count == scores.call_count == 2
    score = json.loads(scores.calls[0].request.content)
    assert score == json.loads(scores.calls[1].request.content)
    assert score["value"] == 0 and score["dataType"] == "BOOLEAN"
    assert score["traceId"] == spans(traces.calls[0].request)[0]["traceId"]
    assert (
        spans(traces.calls[0].request)[0]["spanId"]
        == spans(traces.calls[1].request)[0]["spanId"]
    )
    for call in respx_mock.calls:
        assert rows[0].question.question.encode() not in call.request.content
        assert b"####" not in call.request.content


@pytest.mark.asyncio
async def test_concurrent_traces_are_isolated(config, respx_mock):
    route = respx_mock.post(TRACES).respond(200, json={})
    async with api(config) as client:
        small, strong = await asyncio.gather(
            *[
                client.post(PATH, json={**BODY, "model": f"routewise-{role}"})
                for role in ("small", "strong")
            ]
        )
    traces = [spans(call.request) for call in route.calls]
    indexed = {rows[0]["traceId"]: rows for rows in traces}
    for response, role in ((small, "small"), (strong, "strong")):
        request_id = response.headers["x-request-id"]
        rows = indexed[request_id]
        assert len(rows) == 4 and all(s["traceId"] == request_id for s in rows)
        assert attrs(rows[-1])["langfuse.observation.model.name"] == role


@pytest.mark.asyncio
async def test_export_deadline_and_failures(config, respx_mock):
    from app.observability.events import TraceEvent
    from app.observability.langfuse import export_trace

    route = respx_mock.post(TRACES).respond(503)
    event = TraceEvent(event="completion", request_id="b" * 32)
    assert not await export_trace(config, [event], asyncio.get_running_loop().time())
    assert not route.called
    async with api(config) as client:
        assert (await client.post(PATH, json=BODY)).status_code == 200
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_rejected_replay_span_has_no_score(config, respx_mock):
    from app.observability.events import TraceEvent
    from app.observability.langfuse import export_scores

    route = respx_mock.post(TRACES).respond(
        200, json={"partialSuccess": {"rejectedSpans": "1"}}
    )
    event = TraceEvent(event="replay", request_id="c" * 32)
    assert await export_scores(config, [(event, True)]) == 0
    assert route.call_count == len(respx_mock.calls) == 1
