import asyncio
import os

import httpx
import pytest

from app import schemas
from app.config import Settings
from app.providers.groq import GroqProvider
from app.providers.openrouter import OpenRouterProvider
from app.routing.fallback import generate_with_fallback
from app.routing.gateway import Gateway


def test_fallback_preserves_original_decision(chat_result):
    decision, answer = chat_result
    answer.model = schemas.ModelRef(provider="groq", model_id="backup")
    response = schemas.ChatResponse.from_generation(
        decision, answer, request_id="req-1", cache_status="miss", fallback_used=True
    )
    assert response.routing.selected_model.model_id == "small"
    assert response.routing.served_provider == "groq"
    assert response.model == response.routing.served_model == "backup"
    assert response.routing.fallback_used
    assert response.routing.estimated_cost_usd == answer.estimated_cost_usd
    assert not response.routing.cost_complete


@pytest.mark.parametrize(
    ("model", "fallback_used", "cache_status"),
    [
        ("backup", True, "hit"),
        ("backup", False, "miss"),
        ("small", True, "miss"),
    ],
)
def test_reject_inconsistent_fallback(chat_result, model, fallback_used, cache_status):
    decision, answer = chat_result
    answer.model = schemas.ModelRef(provider="fixture", model_id=model)
    with pytest.raises(ValueError, match="fallback"):
        schemas.ChatResponse.from_generation(
            decision,
            answer,
            request_id="req-1",
            cache_status=cache_status,
            fallback_used=fallback_used,
        )


REQUEST = schemas.ChatRequest(
    model="routewise-small", messages=[{"role": "user", "content": "Hello"}]
)
BACKUP = schemas.ModelRef(provider="fixture", model_id="backup")


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(name)
    return Gateway(Settings(fallback_enabled=True, fallback_model=BACKUP))


def failure(model, category, retry_after=None):
    return schemas.ProviderError(
        schemas.ProviderFailure(
            model=model,
            category=category,
            latency_ms=50,
            retry_after_s=retry_after,
            upstream_request_id="private-upstream-id",
            usage=schemas.Usage(input_tokens=12),
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "category", ["timeout", "rate_limit", "temporary", "connection"]
)
async def test_one_fallback(gateway, monkeypatch, category):
    attempts = []
    generate = gateway._generate

    async def complete(request, model, timeout_s, *, request_id):
        attempts.append((model.model_id, timeout_s, request_id))
        if len(attempts) == 1:
            raise failure(model, category)
        return await generate(request, model, timeout_s, request_id=request_id)

    monkeypatch.setattr(gateway, "_generate", complete)
    recovered = await gateway.dispatch(REQUEST, "one")
    assert attempts == [("small", 14, "one"), ("backup", 8, "one")]
    assert recovered.routing.selected_model.model_id == "small"
    assert recovered.model == "backup"
    assert recovered.routing.fallback_used
    assert recovered.routing.fallback_reason == category
    assert recovered.routing.failed_primary_usage.prompt_tokens == 12
    assert not recovered.routing.cost_complete
    assert "private-upstream-id" not in recovered.model_dump_json()

    primary = await gateway.dispatch(REQUEST, "two")
    cached = await gateway.dispatch(REQUEST, "three")
    assert primary.model == cached.model == "small"
    assert primary.routing.cache_status == "miss"
    assert cached.routing.cache_status == "hit"
    assert not cached.routing.fallback_used
    assert len(attempts) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "category",
    ["auth", "quota", "invalid_request", "policy", "refusal", "invalid_response"],
)
async def test_permanent_error_stops_immediately(gateway, monkeypatch, category):
    attempts = []

    async def complete(request, model, timeout_s, *, request_id):
        attempts.append(model.model_id)
        raise failure(model, category)

    monkeypatch.setattr(gateway, "_generate", complete)
    with pytest.raises(schemas.ProviderError, match=category):
        await gateway.dispatch(REQUEST, "one")
    assert attempts == ["small"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason", ["disabled", "same", "external", "retry_after", "both_down"]
)
async def test_no_retry_loop(gateway, monkeypatch, reason):
    attempts = []
    if reason == "disabled":
        gateway.settings.fallback_enabled = False
    if reason == "same":
        gateway.settings.fallback_model = gateway.models["small"]
    if reason == "external":
        gateway.settings.fallback_model = schemas.ModelRef(
            provider="groq", model_id="real"
        )

    async def complete(request, model, timeout_s, *, request_id):
        attempts.append(model.model_id)
        raise failure(model, "rate_limit", 60 if reason == "retry_after" else None)

    monkeypatch.setattr(gateway, "_generate", complete)
    with pytest.raises(schemas.ProviderError, match="rate_limit"):
        await gateway.dispatch(REQUEST, "one")
    assert attempts == (["small", "backup"] if reason == "both_down" else ["small"])


@pytest.mark.asyncio
async def test_primary_timeout_cancels_before_backup(gateway, monkeypatch):
    gateway.settings.primary_timeout_s = 0.01
    generate = gateway._generate
    events = []

    async def complete(request, model, timeout_s, *, request_id):
        if model != BACKUP:
            try:
                await asyncio.Event().wait()
            finally:
                events.append("cancelled")
        events.append("backup")
        return await generate(request, model, timeout_s, request_id=request_id)

    monkeypatch.setattr(gateway, "_generate", complete)
    async with asyncio.timeout(1):
        result = await gateway.dispatch(REQUEST, "one")
    assert events == ["cancelled", "backup"]
    assert result.routing.fallback_reason == "timeout"


@pytest.mark.asyncio
async def test_retry_after_uses_remaining_request_budget(gateway, monkeypatch):
    loop = asyncio.get_running_loop()
    now = loop.time()
    attempts = []
    generate = gateway._generate

    async def advance(seconds):
        nonlocal now
        now += seconds

    async def complete(request, model, timeout_s, *, request_id):
        attempts.append((model.model_id, timeout_s))
        if model != BACKUP:
            await advance(2)
            raise failure(model, "rate_limit", 3)
        return await generate(request, model, timeout_s, request_id=request_id)

    with monkeypatch.context() as patch:
        patch.setattr(loop, "time", lambda: now)
        patch.setattr(asyncio, "sleep", advance)
        patch.setattr(gateway, "_generate", complete)
        await gateway.dispatch(REQUEST, "one", deadline=now + 7)
    assert attempts == [("small", 7), ("backup", 2)]


@pytest.mark.asyncio
async def test_exhausted_deadline_never_starts_backup(gateway, monkeypatch):
    loop = asyncio.get_running_loop()
    now = loop.time()
    attempts = []

    async def complete(request, model, timeout_s, *, request_id):
        nonlocal now
        attempts.append(model.model_id)
        now += 1
        raise failure(model, "temporary")

    with monkeypatch.context() as patch:
        patch.setattr(loop, "time", lambda: now)
        patch.setattr(gateway, "_generate", complete)
        with pytest.raises(TimeoutError):
            await gateway.dispatch(REQUEST, "one", deadline=now + 1)
    assert attempts == ["small"]


@pytest.mark.asyncio
async def test_caller_cannot_extend_configured_deadline(gateway, monkeypatch):
    loop = asyncio.get_running_loop()
    now = loop.time()
    attempts = []

    async def complete(request, model, timeout_s, *, request_id):
        nonlocal now
        attempts.append(model.model_id)
        now += 25
        raise failure(model, "temporary")

    with monkeypatch.context() as patch:
        patch.setattr(loop, "time", lambda: now)
        patch.setattr(gateway, "_generate", complete)
        with pytest.raises(TimeoutError):
            await gateway.dispatch(REQUEST, "one", deadline=now + 120)
    assert attempts == ["small"]


@pytest.mark.asyncio
async def test_cancellation_never_starts_fallback(gateway, monkeypatch):
    attempts = []

    async def complete(request, model, timeout_s, *, request_id):
        attempts.append(model.model_id)
        raise asyncio.CancelledError

    monkeypatch.setattr(gateway, "_generate", complete)
    with pytest.raises(asyncio.CancelledError):
        await gateway.dispatch(REQUEST, "one")
    assert attempts == ["small"]


@pytest.mark.asyncio
async def test_cross_provider_fallback_with_mock_http(gateway):
    primary = schemas.ModelRef(provider="groq", model_id="primary")
    backup = schemas.ModelRef(provider="openrouter", model_id="example/backup")
    settings = gateway.settings.model_copy(
        update={"mode": "local", "fallback_model": backup}
    )
    hosts = []

    def respond(request):
        hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(429, headers={"Retry-After": "60"})
        return httpx.Response(
            200,
            json={
                "model": backup.model_id,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "recovered"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        adapters = {
            "groq": GroqProvider(client, api_key="mock"),
            "openrouter": OpenRouterProvider(
                client, api_key="mock", upstream="example"
            ),
        }

        async def complete(request, model, timeout_s, *, request_id):
            return await adapters[model.provider].complete(
                request, model, timeout_s, request_id=request_id
            )

        answer, failed = await generate_with_fallback(
            complete,
            REQUEST,
            primary,
            settings=settings,
            request_id="one",
            deadline=asyncio.get_running_loop().time() + 24,
        )
    assert hosts == ["api.groq.com", "openrouter.ai"]
    assert failed.category == "rate_limit"
    assert answer.model == backup and answer.text == "recovered"
