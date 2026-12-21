import asyncio
import json

import httpx
import pytest

from app.providers.openrouter import OpenRouterProvider
from app.schemas import ChatRequest, Message, ModelRef, ProviderError

pytestmark = pytest.mark.asyncio
MODEL = ModelRef(provider="openrouter", model_id="example/math-1")
URL = "https://mock.invalid/api/v1/chat/completions"


@pytest.fixture
def chat():
    return ChatRequest(
        model="routewise-auto",
        messages=[
            Message(role="system", content="Be concise."),
            Message(role="user", content="  Pick one.  "),
        ],
        max_tokens=128,
    )


@pytest.fixture
def reply():
    return {
        "id": "gen-1",
        "model": MODEL.model_id,
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "Answer: B",
                    "reasoning": "Answer: A",
                },
            }
        ],
        "usage": {
            "prompt_tokens": 30,
            "completion_tokens": 20,
            "completion_tokens_details": {"reasoning_tokens": 12},
        },
    }


async def call(chat, handler, *, model=MODEL, timeout=2):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenRouterProvider(
            client, api_key="test-key", upstream="example-host/us", endpoint=URL
        )
        return await provider.complete(chat, model, timeout, request_id="local-1")


async def test_single_provider_and_final_text(chat, reply):
    calls = []

    def handler(request):
        calls.append(request)
        assert request.method == "POST"
        assert str(request.url) == URL
        assert request.headers["authorization"] == "Bearer test-key"
        assert json.loads(request.content) == {
            "model": MODEL.model_id,
            "messages": [m.model_dump() for m in chat.messages],
            "temperature": 0.0,
            "max_tokens": 128,
            "stream": False,
            "reasoning": {"exclude": True},
            "provider": {
                "only": ["example-host/us"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        }
        return httpx.Response(200, json=reply)

    result = await call(chat, handler)
    assert len(calls) == 1
    assert result.model == MODEL
    assert result.text == "Answer: B"
    assert "Answer: A" not in result.model_dump_json()
    assert result.usage.total_tokens == 50
    assert result.request_id == "local-1"
    assert result.upstream_request_id == "gen-1"
    assert result.estimated_cost_usd is None


async def test_truncated_and_missing_usage(chat, reply):
    reply.pop("usage")
    reply["choices"][0]["finish_reason"] = "length"
    result = await call(chat, lambda _: httpx.Response(200, json=reply))
    assert result.finish_reason == "length"
    assert result.usage.total_tokens is None


@pytest.mark.parametrize(
    ("location", "code", "category"),
    [
        ("root", 429, "rate_limit"),
        ("root", 402, "invalid_request"),
        ("root", 403, "auth"),
        ("choice", 502, "temporary"),
        ("choice", "503", "temporary"),
        ("choice", "unknown", "invalid_response"),
        ("choice", None, "invalid_response"),
    ],
)
async def test_embedded_error(chat, reply, location, code, category):
    target = reply if location == "root" else reply["choices"][0]
    target["error"] = {"code": code, "message": "private error text"}
    if location == "root":
        reply.pop("choices")
        reply.pop("model")
    with pytest.raises(ProviderError) as caught:
        await call(
            chat,
            lambda _: httpx.Response(200, json=reply, headers={"Retry-After": "2"}),
        )
    failure = caught.value.failure
    assert failure.status_code == 200
    assert failure.category == category
    assert failure.usage.total_tokens == 50
    assert failure.retry_after_s == 2
    assert "private" not in failure.model_dump_json()


@pytest.mark.parametrize(
    ("change", "category"),
    [
        ({"finish_reason": "content_filter"}, "policy"),
        ({"finish_reason": "error"}, "invalid_response"),
        ({"finish_reason": "tool_calls"}, "invalid_response"),
        ({"message": {"role": "assistant", "refusal": "declined"}}, "refusal"),
        (
            {"message": {"role": "assistant", "content": "<think>A</think>B"}},
            "invalid_response",
        ),
        ({"message": {"role": "assistant", "content": ""}}, "invalid_response"),
    ],
)
async def test_unusable_output(chat, reply, change, category):
    reply["choices"][0].update(change)
    with pytest.raises(ProviderError, match=category):
        await call(chat, lambda _: httpx.Response(200, json=reply))


@pytest.mark.parametrize(
    "change",
    [{"model": "other/model"}, {"choices": []}, {"usage": {"prompt_tokens": -1}}],
)
async def test_malformed_response(chat, reply, change):
    reply.update(change)
    with pytest.raises(ProviderError, match="invalid_response"):
        await call(chat, lambda _: httpx.Response(200, json=reply))


@pytest.mark.parametrize(
    ("status", "category"),
    [
        (401, "auth"),
        (402, "invalid_request"),
        (429, "rate_limit"),
        (502, "temporary"),
        (503, "temporary"),
    ],
)
async def test_one_call_on_failure(chat, status, category):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, headers={"Retry-After": "4"}, text="private")

    with pytest.raises(ProviderError, match=category) as caught:
        await call(chat, handler)
    assert len(calls) == 1
    assert caught.value.failure.status_code == status
    assert caught.value.failure.retry_after_s == 4
    assert "private" not in str(caught.value)


async def test_timeout(chat):
    async def handler(_):
        await asyncio.Event().wait()

    with pytest.raises(ProviderError, match="timeout"):
        await call(chat, handler, timeout=0.01)


@pytest.mark.parametrize(
    "model",
    [
        ModelRef(provider="groq", model_id="example/math-1"),
        ModelRef(provider="openrouter", model_id="openrouter/auto"),
        ModelRef(provider="openrouter", model_id="openrouter/free"),
    ],
)
async def test_reject_before_dispatch(chat, model):
    def forbidden(_):
        pytest.fail("Unexpected HTTP request")

    with pytest.raises(ProviderError, match="invalid_request"):
        await call(chat, forbidden, model=model)


@pytest.mark.parametrize("slug", ["", "a,b", "two names", "https://other.invalid"])
async def test_invalid_upstream(slug):
    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError, match="slug"):
            OpenRouterProvider(client, api_key="test-key", upstream=slug)
