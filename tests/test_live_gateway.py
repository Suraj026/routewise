import asyncio
import json
import os
from contextlib import AsyncExitStack, asynccontextmanager
from decimal import Decimal
from unittest.mock import Mock

import boto3
import httpx
import pytest

from app.config import Settings
from evals.live import loopback

TOKEN = "local-only-test-token-123456789012345"
AUTH = {"Authorization": "Bearer " + TOKEN}
PATH = "/v1/chat/completions"
BODY = {
    "model": "routewise-small",
    "messages": [
        {"role": "system", "content": "Answer briefly"},
        {"role": "user", "content": "private input"},
    ],
}
GROQ = {"provider": "groq", "model_id": "fast"}
OPEN = {"provider": "openrouter", "model_id": "example/strong"}
SMALL = {"provider": "bedrock", "model_id": "qwen.qwen3-235b-a22b-2507-v1:0"}
STRONG = {"provider": "bedrock", "model_id": "openai.gpt-oss-120b-1:0"}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(
        boto3, "client", Mock(side_effect=AssertionError("Unexpected AWS call"))
    )


@pytest.fixture
def options(tmp_path):
    prices = tmp_path / "rates.json"
    prices.write_text(
        json.dumps(
            [
                {
                    "price_id": str(i),
                    "model": model,
                    "region": "us-west-2",
                    "service_tier": "standard",
                    "input_usd_per_million": str(i),
                    "output_usd_per_million": str(i * 2),
                    "source_url": "https://example.org/prices",
                    "captured_at": "2026-12-20T00:00:00Z",
                }
                for i, model in enumerate([GROQ, OPEN, SMALL, STRONG], 1)
            ]
        )
    )
    return {
        "mode": "local",
        "live_enabled": True,
        "gateway_token": TOKEN,
        "small_model": GROQ,
        "strong_model": OPEN,
        "aws_region": "us-west-2",
        "pricing_file": prices,
        "groq_api_key": "private-groq",
        "openrouter_api_key": "private-or",
        "openrouter_upstream": "example",
        "groq_endpoint": "https://groq.test/v1/chat",
    }


@asynccontextmanager
async def api(options):
    from app.main import create_app

    app = create_app(Settings(**options))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost",
            headers=AUTH,
        ) as client,
    ):
        yield client


@asynccontextmanager
async def loopback_api(options):
    """Exercise Uvicorn on an OS-assigned local port with no external services."""
    async with AsyncExitStack() as stack:
        try:
            url = await stack.enter_async_context(loopback(Settings(**options)))
        except PermissionError:
            pytest.skip("Loopback sockets are blocked in this environment")
        async with httpx.AsyncClient(
            base_url=url, headers=AUTH, trust_env=False
        ) as client:
            yield client


def http_answer(model):
    return {
        "model": model["model_id"],
        "choices": [
            {
                "message": {"role": "assistant", "content": "answer"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    }


@pytest.mark.asyncio
async def test_local_provider_pricing_and_cache(options, respx_mock):
    route = respx_mock.post(options["groq_endpoint"]).respond(
        200, json=http_answer(GROQ)
    )
    async with api(options) as client:
        assert (await client.get("/health")).status_code == 200
        assert not route.called
        result = await client.post(PATH, json=BODY)
        cached = await client.post(PATH, json=BODY)
    assert result.status_code == 200
    assert route.call_count == 1
    sent = route.calls[0].request
    assert sent.headers["authorization"] == "Bearer private-groq"
    assert json.loads(sent.content)["messages"] == BODY["messages"]
    info = result.json()["routing"]
    assert info["served_provider"] == "groq" and not info["synthetic"]
    assert Decimal(info["estimated_cost_usd"]) == Decimal("0.0002")
    assert info["cost_complete"] and "private-groq" not in result.text
    assert cached.json()["routing"]["cache_status"] == "hit"
    assert cached.json()["routing"]["estimated_cost_usd"] == "0"


@pytest.mark.asyncio
@pytest.mark.parametrize("known", [True, False])
async def test_external_fallback_cost(options, respx_mock, known):
    options.update(fallback_enabled=True, fallback_model=OPEN)
    failure = {"error": {"code": 429}}
    if known:
        failure["usage"] = {"prompt_tokens": 100, "completion_tokens": 0}
    respx_mock.post(options["groq_endpoint"]).respond(200, json=failure)
    backup = respx_mock.post("https://openrouter.ai/api/v1/chat/completions").respond(
        200, json=http_answer(OPEN)
    )
    async with api(options) as client:
        result = await client.post(PATH, json=BODY)
    assert result.status_code == 200
    assert json.loads(backup.calls[0].request.content)["provider"]["only"] == [
        "example"
    ]
    info = result.json()["routing"]
    assert info["fallback_used"] and info["served_provider"] == "openrouter"
    assert info["cost_complete"] is known
    assert Decimal(info["estimated_cost_usd"]) == Decimal(
        "0.0005" if known else "0.0004"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        {"live_enabled": False},
        {"groq_api_key": None},
        {"pricing_file": None},
        {"openrouter_upstream": None},
        {"strong_model": {"provider": "fixture", "model_id": "stub"}},
        {
            "fallback_enabled": True,
            "fallback_model": {"provider": "groq", "model_id": "unpriced"},
        },
    ],
)
async def test_unready_configuration_never_dispatches(options, bad, respx_mock):
    async with api(options | bad) as client:
        assert (await client.get("/health")).status_code == 503
        assert (await client.post(PATH, json=BODY)).status_code == 503
    assert not respx_mock.calls


@pytest.mark.asyncio
async def test_bad_token_never_constructs_provider_clients(options):
    options.update(mode="aws", small_model=SMALL, strong_model=STRONG)
    async with api(options) as client:
        response = await client.post(
            PATH, json=BODY, headers={"Authorization": "Bearer wrong"}
        )
    assert response.status_code == 401
    boto3.client.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("secret_type", ["SecureString", "String", "unavailable"])
async def test_aws_langfuse_secret_is_optional_and_isolated(
    options, monkeypatch, respx_mock, secret_type
):
    options.update(
        mode="aws",
        small_model=SMALL,
        strong_model=STRONG,
        langfuse_enabled=True,
        langfuse_base_url="https://langfuse.test",
        langfuse_project_id="test-project",
        langfuse_secret_key_parameter=f"/demo/trace/{secret_type}",
        langfuse_timeout_s=3,
    )
    ssm, bedrock = Mock(), Mock()
    if secret_type == "unavailable":
        ssm.get_parameter.side_effect = OSError("unavailable")
    else:
        ssm.get_parameter.return_value = {
            "Parameter": {"Type": secret_type, "Value": "trace-test-key"}
        }
    bedrock.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "answer"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 5},
    }
    clients = {"ssm": ssm, "bedrock-runtime": bedrock}
    monkeypatch.setattr(boto3, "client", lambda name, **kw: clients[name])
    if secret_type == "SecureString":
        respx_mock.post("https://langfuse.test/api/public/otel/v1/traces").respond(200)
    async with api(options) as client:
        for _ in range(2):
            response = await client.post(PATH, json=BODY)
            assert response.status_code == 200 and "trace-test-key" not in response.text
    assert ssm.get_parameter.called
    if secret_type == "SecureString":
        ssm.get_parameter.assert_called_once_with(
            Name="/demo/trace/SecureString", WithDecryption=True
        )
        assert len(respx_mock.calls) == 2
        for call in respx_mock.calls:
            assert call.request.headers["authorization"] == "Bearer trace-test-key"
    else:
        assert not respx_mock.calls


@pytest.mark.asyncio
async def test_aws_requires_encrypted_parameters(options, monkeypatch):
    options.update(
        mode="aws",
        small_model=SMALL,
        strong_model=STRONG,
        gateway_token_parameter="/demo/token",
    )
    ssm = Mock()
    ssm.get_parameter.return_value = {"Parameter": {"Type": "String", "Value": TOKEN}}
    monkeypatch.setattr(boto3, "client", Mock(return_value=ssm))
    async with api(options) as client:
        result = await client.get("/health")
    assert result.status_code == 503
    assert TOKEN not in result.text
    assert boto3.client.call_count == 1


@pytest.mark.asyncio
async def test_large_chat_rejected_before_inference(options, respx_mock):
    async with api(options) as client:
        response = await client.post(
            PATH, json={**BODY, "messages": [{"role": "user", "content": "界" * 12000}]}
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert not respx_mock.calls


@pytest.mark.asyncio
async def test_aws_bedrock_dynamo_and_encrypted_token(options, monkeypatch):
    options.update(
        mode="aws",
        small_model=SMALL,
        strong_model=STRONG,
        cache_table="answers",
        gateway_token=None,
        gateway_token_parameter="/demo/token",
    )
    db, bedrock, ssm = Mock(), Mock(), Mock()
    ssm.get_parameter.return_value = {
        "Parameter": {"Type": "SecureString", "Value": TOKEN}
    }
    bedrock.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "answer"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 100, "outputTokens": 50},
    }
    db.get_item.return_value = {}
    services = {"ssm": ssm, "bedrock-runtime": bedrock, "dynamodb": db}

    def aws(service, *, region_name, config, **kwargs):
        assert region_name == "us-west-2" and config.retries["total_max_attempts"] == 1
        return services[service]

    monkeypatch.setattr(boto3, "client", aws)
    async with api(options) as client:
        first = await client.post(PATH, json=BODY)
        assert first.status_code == 200
        assert Decimal(first.json()["routing"]["estimated_cost_usd"]) == Decimal(
            "0.0006"
        )
        item = db.put_item.call_args.kwargs["Item"]
        assert "private input" not in str(item) and TOKEN not in str(item)
        db.get_item.return_value = {"Item": item}
        second = await client.post(PATH, json=BODY)
        assert second.json()["routing"]["cache_status"] == "hit"
        db.get_item.side_effect = OSError("unreachable")
        bypass = await client.post(PATH, json=BODY)
        assert bypass.json()["routing"]["cache_status"] == "bypass"
    assert bedrock.converse.call_count == 2
    assert bedrock.converse.call_args.kwargs["modelId"] == SMALL["model_id"]
    assert bedrock.converse.call_args.kwargs["system"] == [{"text": "Answer briefly"}]
    ssm.get_parameter.assert_called_once_with(Name="/demo/token", WithDecryption=True)


def test_lambda_http_api_v2(monkeypatch):
    from app import main

    monkeypatch.setattr(main, "app", main.create_app(Settings(gateway_token=TOKEN)))
    event = {
        "version": "2.0",
        "headers": {**AUTH, "content-type": "application/json"},
        "requestContext": {
            "http": {"method": "POST", "sourceIp": "192.0.2.1", "path": PATH}
        },
        "body": json.dumps(BODY),
    }
    with asyncio.Runner() as runner:
        runner.get_loop()
        first = main.handler(event, None)
        second = main.handler(event, None)
    assert first["statusCode"] == second["statusCode"] == 200
    assert json.loads(first["body"])["routing"]["cache_status"] == "miss"
    assert json.loads(second["body"])["routing"]["cache_status"] == "hit"
    assert first["headers"]["x-request-id"] != second["headers"]["x-request-id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["asgi", "uvicorn"])
async def test_fixture_smoke(transport):
    options = {"mode": "fixture", "gateway_token": TOKEN, "cache_enabled": True}
    body = {**BODY, "model": "routewise-rule"}
    connect = api if transport == "asgi" else loopback_api
    async with connect(options) as client:
        denied = await client.post(
            PATH, headers={"Authorization": "Bearer wrong"}, json=body
        )
        assert denied.status_code == 401
        health = await client.get("/health")
        assert health.status_code == 200 and health.json()["mode"] == "fixture"
        models = await client.get("/models")
        assert body["model"] in {model["id"] for model in models.json()["data"]}

        first = await client.post(PATH, json=body)
        second = await client.post(PATH, json=body)
        for response, status in [(first, "miss"), (second, "hit")]:
            assert response.status_code == 200
            info = response.json()["routing"]
            assert info["request_id"] == response.headers["x-request-id"]
            assert info["synthetic"] and info["selected_role"] == "small"
            assert info["cache_status"] == status
        assert first.headers["x-request-id"] != second.headers["x-request-id"]
        assert first.json()["choices"] == second.json()["choices"]


@pytest.mark.asyncio
async def test_aws_fallback_recovery_and_expiry(options, monkeypatch):
    from app import main
    from app.routing.gateway import Gateway

    options.update(
        mode="aws",
        small_model=SMALL,
        strong_model=STRONG,
        fallback_enabled=True,
        fallback_model=STRONG,
        cache_table="answers",
        cache_ttl_s=10,
    )
    now = 1000
    monkeypatch.setattr(
        main, "Gateway", lambda settings: Gateway(settings, clock=lambda: now)
    )
    db, bedrock = Mock(), Mock()
    services = {"bedrock-runtime": bedrock, "dynamodb": db}
    monkeypatch.setattr(boto3, "client", lambda service, **kwargs: services[service])
    db.get_item.return_value = {}
    answer = {
        "output": {"message": {"role": "assistant", "content": [{"text": "answer"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 100, "outputTokens": 50},
    }
    bedrock.converse.side_effect = [TimeoutError(), answer, answer, answer]
    async with api(options) as client:
        fallback = await client.post(PATH, json=BODY)
        info = fallback.json()["routing"]
        assert info["fallback_used"] and info["fallback_reason"] == "timeout"
        assert info["served_model"] == STRONG["model_id"]
        db.put_item.assert_not_called()

        recovered = await client.post(PATH, json=BODY)
        info = recovered.json()["routing"]
        assert info["cache_status"] == "miss" and not info["fallback_used"]
        assert info["served_model"] == SMALL["model_id"]
        item = db.put_item.call_args.kwargs["Item"]
        assert item["expires_at"] == {"N": "1010"}
        db.get_item.return_value = {"Item": item}

        now = 1009
        cached = await client.post(PATH, json=BODY)
        assert cached.json()["routing"]["cache_status"] == "hit"
        assert bedrock.converse.call_count == 3
        now = 1010
        expired = await client.post(PATH, json=BODY)
        assert expired.json()["routing"]["cache_status"] == "miss"
        assert db.put_item.call_count == 2
    assert [call.kwargs["modelId"] for call in bedrock.converse.call_args_list] == [
        model["model_id"] for model in (SMALL, STRONG, SMALL, SMALL)
    ]
