import os
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr, ValidationError

from app import schemas
from app.cache.keys import cache_key
from app.cache.memory import MemoryCache
from app.config import Settings
from app.routing.gateway import Gateway


def test_cache_hit_has_fresh_identity_and_no_new_charge(chat_result):
    first = schemas.ChatResponse.from_generation(
        *chat_result, request_id="req-1", cache_status="miss"
    )
    cached = schemas.ChatResponse.from_generation(
        *chat_result, request_id="req-2", cache_status="hit"
    )
    assert cached.id != first.id
    assert cached.routing.request_id == "req-2"
    assert cached.routing.estimated_cost_usd == 0
    assert cached.routing.cost_complete
    assert cached.routing.usage_historical
    assert cached.usage == first.usage
    assert cached.choices == first.choices


def test_truncated_answer_cannot_be_a_cache_hit(chat_result):
    decision, answer = chat_result
    answer.finish_reason = "length"
    with pytest.raises(ValueError, match="cache"):
        schemas.ChatResponse.from_generation(
            decision, answer, request_id="req-2", cache_status="hit"
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("estimated_cost_usd", Decimal("0.0001")),
        ("usage_historical", False),
        ("cost_complete", False),
    ],
)
def test_reject_inconsistent_cache_accounting(chat_result, field, value):
    response = schemas.ChatResponse.from_generation(
        *chat_result, request_id="req-2", cache_status="hit"
    )
    data = response.model_dump()
    data["routing"][field] = value
    with pytest.raises(ValidationError, match="cache hit"):
        schemas.ChatResponse.model_validate(data)


@pytest.fixture
def settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for key in os.environ.copy():
        if key.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(key)
    return Settings()


def chat(text="Hello", **options):
    return schemas.ChatRequest(
        model=options.pop("model", "routewise-small"),
        messages=[{"role": "user", "content": text}],
        **options,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl", [900, 2])
async def test_cache_expires_without_sliding_on_hits(settings, ttl, monkeypatch):
    now = 1000.0
    settings.cache_ttl_s = ttl
    gateway = Gateway(settings, clock=lambda: now)
    generate = AsyncMock(wraps=gateway._generate)
    monkeypatch.setattr(gateway, "_generate", generate)
    first = await gateway.dispatch(chat(), "one")
    now += ttl - 0.1
    second = await gateway.dispatch(chat(), "two")
    assert first.routing.cache_status == "miss"
    assert second.routing.cache_status == "hit"
    assert generate.await_count == 1
    now = 1000 + ttl
    expired = await gateway.dispatch(chat(), "three")
    assert expired.routing.cache_status == "miss"
    assert generate.await_count == 2


@pytest.mark.asyncio
async def test_exact_request_match(settings):
    gateway = Gateway(settings)
    history = schemas.ChatRequest(
        model="routewise-small",
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
        ],
    )
    for request in (
        chat(),
        chat(" Hello"),
        chat("Hello\n"),
        history,
        chat(temperature=0.1),
        chat(max_tokens=100),
        chat(model="routewise-rule"),
        chat(model="routewise-strong"),
    ):
        assert (await gateway.dispatch(request, "first")).routing.cache_status == "miss"
        assert (await gateway.dispatch(request, "second")).routing.cache_status == "hit"


def test_cache_isolation(settings, chat_result):
    decision, _ = chat_result
    request = chat(model="routewise-auto")
    options = {"prompt_version": "v2", "word_limit": 94, "endpoint_id": "fixture"}
    key = cache_key(request, decision, settings, **options)
    assert len(key) == 64 and int(key, 16) >= 0
    for attr, value in [
        ("threshold", 0.65),
        ("selected_model", schemas.ModelRef(provider="fixture", model_id="other")),
        ("router_version", "another-artifact"),
    ]:
        changed = decision.model_copy(update={attr: value})
        assert cache_key(request, changed, settings, **options) != key
    for attr, value in [
        ("cache_ttl_s", 30),
        ("random_small_rate", 0.1),
        ("aws_region", "us-west-2"),
        ("fallback_model", schemas.ModelRef(provider="fixture", model_id="other")),
    ]:
        changed = settings.model_copy(update={attr: value})
        assert cache_key(request, decision, changed, **options) != key
    for attr, value in [
        ("prompt_version", "v3"),
        ("word_limit", 10),
        ("endpoint_id", "other"),
        ("tenant", "another-tenant"),
    ]:
        assert cache_key(request, decision, settings, **{**options, attr: value}) != key
    later = decision.model_copy(update={"routing_ms": 18.4})
    settings.gateway_token = SecretStr("rotated")
    assert cache_key(request, later, settings, **options) == key


@pytest.mark.asyncio
async def test_random_routes_do_not_share_cached_answers(settings, monkeypatch):
    draws = iter([0.1, 0.9, 0.2])
    monkeypatch.setattr("app.routing.gateway.random.random", lambda: next(draws))
    gateway = Gateway(settings)
    routes = [
        (await gateway.dispatch(chat(model="routewise-random"), str(i))).routing
        for i in range(3)
    ]
    assert [(r.selected_role, r.cache_status) for r in routes] == [
        ("small", "miss"),
        ("strong", "miss"),
        ("small", "hit"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["disabled", "get", "put"])
async def test_cache_bypass_keeps_serving(settings, failure, monkeypatch):
    settings.cache_enabled = failure != "disabled"
    gateway = Gateway(settings)
    if failure != "disabled":

        def unavailable(*args, **kwargs):
            raise OSError("cache unavailable")

        monkeypatch.setattr(gateway.cache, failure, unavailable)
    for request_id in ("a", "b"):
        response = await gateway.dispatch(chat(), request_id)
        assert response.routing.cache_status == "bypass"
        assert response.choices[0].message.content


@pytest.mark.asyncio
async def test_failed_and_truncated_answers_are_not_cached(
    settings, chat_result, monkeypatch
):
    _, answer = chat_result
    gateway = Gateway(settings)
    generate = AsyncMock(
        side_effect=[
            TimeoutError(),
            answer.model_copy(update={"finish_reason": "length"}),
            answer,
        ]
    )
    monkeypatch.setattr(gateway, "_generate", generate)
    with pytest.raises(TimeoutError):
        await gateway.dispatch(chat(), "a")
    partial = await gateway.dispatch(chat(), "b")
    complete = await gateway.dispatch(chat(), "c")
    cached = await gateway.dispatch(chat(), "d")
    assert partial.choices[0].finish_reason == "length"
    assert complete.routing.cache_status == "miss"
    assert complete.routing.estimated_cost_usd == Decimal("0.0001")
    assert cached.routing.cache_status == "hit"
    assert cached.routing.estimated_cost_usd == 0
    assert cached.usage.total_tokens == 10


def test_memory_cache_bounds_and_copy_isolation(chat_result):
    _, answer = chat_result
    cache = MemoryCache(clock=lambda: 10, max_entries=2)
    cache.put("b", answer, expires_at=20)
    cache.put("a", answer, expires_at=20)
    answer.text = "changed"
    cached = cache.get("b")
    assert cached.text == "  Four.\n"
    cached.usage.input_tokens = 99
    assert cache.get("b").usage.input_tokens == 8
    cache.put("c", answer, expires_at=20)
    assert cache.get("a") is None
    assert cache.get("b").text == "  Four.\n"
    assert cache.get("c").text == "changed"


def test_invalid_cache_capacity():
    with pytest.raises(ValueError, match="max_entries"):
        MemoryCache(max_entries=0)


def test_invalid_writes_do_not_evict_valid_entries(chat_result):
    _, answer = chat_result
    cache = MemoryCache(clock=lambda: 10, max_entries=1)
    cache.put("valid", answer, expires_at=20)
    cache.put("expired", answer, expires_at=10)
    answer.finish_reason = "length"
    cache.put("partial", answer, expires_at=20)
    assert cache.get("valid").finish_reason == "stop"
    assert cache.get("expired") is None
    assert cache.get("partial") is None
