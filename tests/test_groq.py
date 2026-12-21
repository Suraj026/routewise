import asyncio
import json

import httpx
import pytest

from app.providers.groq import GroqProvider
from app.schemas import ChatRequest, Message, ModelRef, ProviderError

pytestmark = pytest.mark.asyncio
MODEL = ModelRef(provider="groq", model_id="openai/gpt-oss-20b")
URL = "https://mock.invalid/openai/v1/chat/completions"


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
        "model": MODEL.model_id,
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "reasoning": "Answer: A",
                    "content": "Answer: B",
                },
            }
        ],
        "usage": {
            "prompt_tokens": 30,
            "completion_tokens": 20,
            "completion_tokens_details": {"reasoning_tokens": 12},
        },
        "x_groq": {"id": "upstream-1"},
    }


async def call(chat, handler, *, model=MODEL, timeout=2):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = GroqProvider(client, api_key="test-key", endpoint=URL)
        return await provider.complete(chat, model, timeout, request_id="local-1")


async def test_groq_final_text_only(chat, reply):
    def handler(request):
        assert request.method == "POST"
        assert str(request.url) == URL
        assert request.headers["authorization"] == "Bearer test-key"
        assert json.loads(request.content) == {
            "model": MODEL.model_id,
            "messages": [m.model_dump() for m in chat.messages],
            "max_completion_tokens": 128,
            "temperature": 0.0,
            "stream": False,
            "include_reasoning": False,
        }
        return httpx.Response(200, json=reply)

    result = await call(chat, handler)
    assert result.text == "Answer: B"
    assert "Answer: A" not in result.model_dump_json()
    assert result.request_id == "local-1"
    assert result.upstream_request_id == "upstream-1"
    assert result.model == MODEL
    assert result.finish_reason == "stop"
    assert result.usage.total_tokens == 50
    assert result.estimated_cost_usd is None


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 0}])
async def test_truncated_with_partial_usage(chat, reply, usage):
    reply["choices"][0]["finish_reason"] = "length"
    reply["usage"] = usage
    result = await call(chat, lambda _: httpx.Response(200, json=reply))
    assert result.finish_reason == "length"
    assert result.usage.input_tokens == (usage or {}).get("prompt_tokens")
    assert result.usage.output_tokens is None


@pytest.mark.parametrize(
    ("changes", "category"),
    [
        ({"finish_reason": "content_filter"}, "policy"),
        ({"finish_reason": "tool_calls"}, "invalid_response"),
        ({"message": {"role": "assistant", "refusal": "declined"}}, "refusal"),
        ({"message": {"role": "assistant", "content": "  "}}, "invalid_response"),
        ({"message": {"role": "assistant", "content": None}}, "invalid_response"),
        ({"message": {"role": "user", "content": "A"}}, "invalid_response"),
        (
            {"message": {"role": "assistant", "content": "<think>A</think>B"}},
            "invalid_response",
        ),
    ],
)
async def test_non_answer(chat, reply, changes, category):
    reply["choices"][0].update(changes)
    with pytest.raises(ProviderError) as caught:
        await call(chat, lambda _: httpx.Response(200, json=reply))
    failure = caught.value.failure
    assert failure.category == category
    assert failure.usage.total_tokens == 50
    assert failure.status_code == 200
    assert not failure.retryable


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "unrequested-model"},
        {"choices": []},
        {"choices": [{}, {}]},
        {"usage": {"completion_tokens": -1}},
        {"usage": {"prompt_tokens": "30"}},
        {"error": {"message": "private"}},
    ],
)
async def test_invalid_payload(chat, reply, changes):
    reply.update(changes)
    with pytest.raises(ProviderError, match="invalid_response"):
        await call(chat, lambda _: httpx.Response(200, json=reply))


@pytest.mark.parametrize("content", [b"invalid-json", b"null", b"[]"])
async def test_invalid_body(chat, content):
    with pytest.raises(ProviderError, match="invalid_response"):
        await call(chat, lambda _: httpx.Response(200, content=content))


@pytest.mark.parametrize(
    ("status", "category"),
    [
        (302, "invalid_request"),
        (400, "invalid_request"),
        (401, "auth"),
        (403, "auth"),
        (408, "timeout"),
        (429, "rate_limit"),
        (498, "temporary"),
        (500, "temporary"),
        (503, "temporary"),
    ],
)
async def test_http_failure(chat, status, category):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            status,
            headers={
                "retry-after": "3",
                "x-request-id": "remote-3",
                "location": "https://other.invalid",
            },
            text="private error text",
        )

    with pytest.raises(ProviderError) as caught:
        await call(chat, handler)
    failure = caught.value.failure
    assert len(calls) == 1
    assert failure.status_code == status
    assert failure.category == category
    assert failure.upstream_request_id == "remote-3"
    assert failure.retry_after_s == 3
    assert "private error text" not in failure.model_dump_json()
    assert "test-key" not in str(caught.value)


@pytest.mark.parametrize("header", ["-1", "NaN", "inf", "invalid"])
async def test_bad_retry_after(chat, header):
    with pytest.raises(ProviderError) as caught:
        await call(chat, lambda _: httpx.Response(429, headers={"Retry-After": header}))
    assert caught.value.failure.retry_after_s is None


@pytest.mark.parametrize(
    ("exception", "category"),
    [(httpx.ReadTimeout, "timeout"), (httpx.ConnectError, "connection")],
)
async def test_transport_failure(chat, exception, category):
    def handler(_):
        raise exception("private transport details")

    with pytest.raises(ProviderError, match=category) as caught:
        await call(chat, handler)
    assert caught.value.failure.status_code is None
    assert "private" not in str(caught.value)


async def test_deadline(chat):
    async def handler(_):
        await asyncio.Event().wait()

    with pytest.raises(ProviderError, match="timeout"):
        await call(chat, handler, timeout=0.01)


async def test_before_dispatch(chat):
    def forbidden(_):
        pytest.fail("Unexpected HTTP request")

    wrong = ModelRef(provider="bedrock", model_id="example")
    with pytest.raises(ProviderError, match="invalid_request"):
        await call(chat, forbidden, model=wrong)
    with pytest.raises(ProviderError, match="timeout"):
        await call(chat, forbidden, timeout=0)


async def test_configuration():
    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError):
            GroqProvider(client, api_key=" ")
        with pytest.raises(ValueError):
            GroqProvider(client, api_key="invalid\nkey")
        with pytest.raises(ValueError):
            GroqProvider(client, api_key="test-key", endpoint="http://mock.invalid")


async def test_general_model(chat, reply):
    model = ModelRef(provider="groq", model_id="test-model")
    reply["model"] = model.model_id
    reply.pop("x_groq")
    reply["choices"][0]["message"] = {"role": "assistant", "content": "I can't answer."}

    async def handler(req):
        assert "include_reasoning" not in json.loads(req.content)
        return httpx.Response(200, json=reply)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await GroqProvider(client, api_key="test-key").complete(chat, model, 2)
    assert result.text == "I can't answer."
    assert result.request_id
    assert result.upstream_request_id is None
