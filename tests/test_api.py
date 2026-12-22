import os

import httpx
import pytest
from pydantic import ValidationError

from app import schemas
from app.config import Settings


def test_chat_completion(chat_result):
    response = schemas.ChatResponse.from_generation(
        *chat_result, request_id="req-1", cache_status="miss"
    )
    data = response.model_dump(mode="json")
    assert data["id"] == "chatcmpl-req-1"
    assert data["object"] == "chat.completion"
    assert data["created"] > 0
    assert data["model"] == "small"
    assert data["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "  Four.\n"},
            "finish_reason": "stop",
        }
    ]
    assert data["usage"] == {
        "prompt_tokens": 8,
        "completion_tokens": 2,
        "total_tokens": 10,
    }
    route = data["routing"]
    assert route["request_id"] == "req-1"
    assert route["confidence"] == route["threshold"] == 0.75
    assert route["cache_status"] == "miss"
    assert route["estimated_cost_usd"] == "0.0001"
    assert route["cost_complete"] and not route["usage_historical"]
    assert not route["fallback_used"]
    assert "private-id" not in response.model_dump_json()


def test_unknown_usage_is_not_zero(chat_result):
    decision, answer = chat_result
    answer.usage = schemas.Usage(input_tokens=8)
    answer.estimated_cost_usd = None
    response = schemas.ChatResponse.from_generation(
        decision, answer, request_id="req-1", cache_status="bypass"
    )
    assert response.usage.prompt_tokens == 8
    assert response.usage.completion_tokens is None
    assert response.usage.total_tokens is None
    assert response.routing.estimated_cost_usd is None
    assert not response.routing.cost_complete


@pytest.mark.parametrize("field", ["id", "model", "choices", "raw_body"])
def test_reject_inconsistent_or_private_response_fields(chat_result, field):
    response = schemas.ChatResponse.from_generation(
        *chat_result, request_id="req-1", cache_status="miss"
    )
    data = response.model_dump()
    schemas.ChatResponse.model_validate(data)
    data[field] = [] if field == "choices" else "unexpected"
    with pytest.raises(ValidationError):
        schemas.ChatResponse.model_validate(data)


def test_inconsistent_usage_totals_are_rejected():
    with pytest.raises(ValidationError, match="total_tokens"):
        schemas.ChatUsage(prompt_tokens=8, completion_tokens=2, total_tokens=8)


def test_unknown_cost_cannot_be_marked_complete(chat_result):
    response = schemas.ChatResponse.from_generation(
        *chat_result, request_id="req-1", cache_status="miss"
    )
    data = response.model_dump()
    data["routing"]["estimated_cost_usd"] = None
    with pytest.raises(ValidationError, match="estimate"):
        schemas.ChatResponse.model_validate(data)


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "invalid_request"),
        (401, "unauthorized"),
        (413, "request_too_large"),
        (429, "rate_limit"),
        (502, "upstream_error"),
        (503, "unavailable"),
        (504, "timeout"),
    ],
)
def test_public_error(status, code):
    response = schemas.ErrorResponse.for_status(status, request_id="req-2")
    error = response.model_dump()["error"]
    assert error["code"] == code
    assert error["request_id"] == "req-2"
    assert error["type"] and error["message"]
    with pytest.raises(ValidationError):
        schemas.ErrorResponse(error={**error, "raw_body": "private"})


def test_unexpected_failure_has_safe_default():
    response = schemas.ErrorResponse.for_status(500, request_id="req-3")
    assert response.error.code == "internal_error"
    assert response.error.request_id == "req-3"


TOKEN = "example-test-token-1234567890-abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
CHAT = "/v1/chat/completions"
BODY = {
    "model": "routewise-auto",
    "messages": [{"role": "user", "content": "private question"}],
}


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(name)
    from app.main import create_app

    def client(token=TOKEN, mode="fixture", host="127.0.0.1", scheme="http"):
        settings = Settings(mode=mode, gateway_token=token)
        transport = httpx.ASGITransport(app=create_app(settings), client=(host, 1234))
        return httpx.AsyncClient(transport=transport, base_url=f"{scheme}://localhost")

    return client


def assert_api_error(response, status, code):
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert TOKEN not in response.text
    assert "private question" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,path", [("GET", "/health"), ("GET", "/models"), ("POST", CHAT)]
)
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": f"Basic {TOKEN}"},
        {"Authorization": "Bearer"},
        {"Authorization": f"Bearer {TOKEN} extra"},
        [("Authorization", f"Bearer {TOKEN}"), ("Authorization", "Bearer wrong")],
    ],
)
async def test_all_routes_authenticate_before_parsing(gateway, method, path, headers):
    async with gateway() as client:
        response = await client.request(
            method, path, headers=headers, content=b'{"private question"'
        )
    assert_api_error(response, 401, "unauthorized")
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_authorized_requests_get_fresh_ids_and_no_secrets(gateway):
    headers = {"Authorization": f"bEaReR {TOKEN}", "X-Request-ID": "caller-id"}
    async with gateway() as client:
        health = await client.get("/health", headers=headers)
        models = await client.get("/models", headers=AUTH)
        rejected = await client.get("/health")
    assert health.status_code == models.status_code == 200
    assert health.json()["mode"] == "fixture"
    assert health.json()["router_available"] is False
    assert models.json() == {"object": "list", "data": []}
    assert TOKEN not in health.text + models.text
    ids = {r.headers["X-Request-ID"] for r in (health, models, rejected)}
    assert len(ids) == 3 and "caller-id" not in ids


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["fixture", "local", "aws"])
@pytest.mark.parametrize("token", [None, "", "weak", "invalid token " * 4])
async def test_invalid_configuration_never_enables_access(gateway, mode, token):
    async with gateway(token=token, mode=mode) as client:
        response = await client.get("/health", headers=AUTH)
    assert_api_error(response, 503, "unavailable")


@pytest.mark.asyncio
async def test_token_is_specific_to_this_gateway(gateway):
    async with gateway(token=TOKEN.upper()) as client:
        denied = await client.get("/health", headers=AUTH)
        accepted = await client.get(
            "/health", headers={"Authorization": f"Bearer {TOKEN.upper()}"}
        )
    assert_api_error(denied, 401, "unauthorized")
    assert accepted.status_code == 200


@pytest.mark.asyncio
async def test_only_loopback_can_use_plain_http(gateway):
    async with gateway(host="192.0.2.1") as client:
        denied = await client.get("/health", headers=AUTH)
    assert_api_error(denied, 400, "invalid_request")
    async with gateway(host="192.0.2.1", scheme="https") as client:
        accepted = await client.get("/health", headers=AUTH)
    assert accepted.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides", [{"stream": True}, {"model": "routewise-oracle"}, {"tools": []}]
)
async def test_authenticated_invalid_chat_is_sanitized(gateway, overrides):
    async with gateway() as client:
        response = await client.post(CHAT, headers=AUTH, json={**BODY, **overrides})
    assert_api_error(response, 400, "invalid_request")


@pytest.mark.asyncio
async def test_authenticated_chat_without_router_is_unavailable(gateway):
    async with gateway() as client:
        response = await client.post(CHAT, headers=AUTH, json=BODY)
    assert_api_error(response, 503, "unavailable")
