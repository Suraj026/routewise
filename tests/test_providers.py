import asyncio
from unittest.mock import Mock

import pytest
from botocore import exceptions as aws
from botocore.session import get_session
from botocore.validate import validate_parameters

from app.config import default_pilot_models
from app.providers.bedrock import BedrockProvider, create_client
from app.schemas import ChatRequest, Message, ModelRef, ProviderError
from evals.scoring import extract

MODELS = default_pilot_models()
MODEL = MODELS[0]
pytestmark = pytest.mark.asyncio


@pytest.fixture
def chat():
    return ChatRequest(
        model="routewise-auto",
        messages=[
            Message(role="system", content="Answer briefly."),
            Message(role="user", content="  Pick one.  "),
        ],
        max_tokens=128,
    )


@pytest.fixture
def client():
    stub = Mock()
    stub.converse.return_value = {
        "ResponseMetadata": {"RequestId": "aws-1", "HTTPStatusCode": 200},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "Answer: A"}}},
                    {"text": "Answer: B"},
                ],
            }
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 30, "outputTokens": 20, "totalTokens": 50},
    }
    return stub


async def test_count_tokens_uses_converse_messages(chat, client):
    client.count_tokens.return_value = {"inputTokens": 42}
    assert await BedrockProvider(client).count_tokens(chat, MODEL) == 42
    body = client.count_tokens.call_args.kwargs
    service = get_session().get_service_model("bedrock-runtime")
    validate_parameters(body, service.operation_model("CountTokens").input_shape)
    assert body == {
        "modelId": MODEL.model_id,
        "input": {
            "converse": {
                "system": [{"text": "Answer briefly."}],
                "messages": [{"role": "user", "content": [{"text": "  Pick one.  "}]}],
            }
        },
    }
    client.converse.assert_not_called()


async def test_count_tokens_fails_closed(chat, client):
    client.count_tokens.side_effect = aws.ClientError(
        {"Error": {"Code": "ValidationException", "Message": "sensitive"}},
        "CountTokens",
    )
    with pytest.raises(RuntimeError, match="count") as error:
        await BedrockProvider(client).count_tokens(chat, MODEL)
    assert "sensitive" not in str(error.value)
    client.converse.assert_not_called()


async def test_count_tokens_rejects_fixture_model(chat, client):
    model = ModelRef(provider="fixture", model_id="offline")
    with pytest.raises(ValueError):
        await BedrockProvider(client).count_tokens(chat, model)
    client.count_tokens.assert_not_called()


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.model_id)
async def test_final_text_only(chat, client, model):
    result = await BedrockProvider(client).complete(chat, model, 2, request_id="req-1")
    client.converse.assert_called_once()
    body = client.converse.call_args.kwargs
    service = get_session().get_service_model("bedrock-runtime")
    validate_parameters(body, service.operation_model("Converse").input_shape)
    assert body == {
        "modelId": model.model_id,
        "system": [{"text": "Answer briefly."}],
        "messages": [{"role": "user", "content": [{"text": "  Pick one.  "}]}],
        "inferenceConfig": {"temperature": 0.0, "maxTokens": 128},
    }
    assert result.model == model
    assert result.request_id == "req-1"
    assert result.upstream_request_id == "aws-1"
    assert result.text == "Answer: B"
    assert extract("mmlu", result.text) == "B"
    assert result.finish_reason == "stop"
    assert result.usage.output_tokens == 20
    assert result.usage.total_tokens == 50
    assert result.latency_ms >= 0


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
    ],
)
async def test_history_and_missing_usage(chat, client, reason, expected):
    chat.messages = [
        Message(role="user", content="Hi"),
        Message(role="assistant", content="Hello"),
        Message(role="user", content="Pick one."),
    ]
    raw = client.converse.return_value
    raw.pop("usage")
    raw["stopReason"] = reason
    raw["output"]["message"]["content"] = [{"text": "Answer: "}, {"text": "B"}]
    result = await BedrockProvider(client).complete(chat, MODEL, 2)
    body = client.converse.call_args.kwargs
    assert "system" not in body
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert result.finish_reason == expected
    assert result.text == "Answer: B"
    assert result.request_id
    assert result.usage.total_tokens is None
    assert result.estimated_cost_usd is None


@pytest.mark.parametrize("reason", ["content_filtered", "guardrail_intervened"])
async def test_policy_block(chat, client, reason):
    raw = client.converse.return_value
    raw["stopReason"] = reason
    raw.pop("output")
    with pytest.raises(ProviderError) as caught:
        await BedrockProvider(client).complete(chat, MODEL, 2)
    failure = caught.value.failure
    assert failure.category == "policy"
    assert failure.usage.total_tokens == 50
    assert not failure.retryable


@pytest.mark.parametrize(
    "change",
    [
        {"stopReason": "tool_use"},
        {"output": {}},
        {"output": {"message": {"role": "user", "content": [{"text": "A"}]}}},
        {"output": {"message": {"role": "assistant", "content": "Answer: B"}}},
        {"usage": {"inputTokens": -1}},
        {"usage": "invalid"},
    ],
)
async def test_invalid_envelope(chat, client, change):
    client.converse.return_value.update(change)
    with pytest.raises(ProviderError, match="invalid_response"):
        await BedrockProvider(client).complete(chat, MODEL, 2)


@pytest.mark.parametrize(
    "blocks",
    [
        [],
        [{"text": " "}],
        [{"reasoningContent": {"reasoningText": {"text": "A"}}}],
        [{"text": "Answer: A", "reasoningContent": {}}],
        [{"text": 42}],
        [{"toolUse": {}}],
    ],
)
async def test_invalid_blocks(chat, client, blocks):
    client.converse.return_value["output"]["message"]["content"] = blocks
    with pytest.raises(ProviderError, match="invalid_response") as caught:
        await BedrockProvider(client).complete(chat, MODEL, 2)
    assert caught.value.failure.usage.total_tokens == 50


@pytest.mark.parametrize(
    ("code", "status", "category"),
    [
        ("ThrottlingException", 429, "rate_limit"),
        ("ServiceQuotaExceededException", 400, "quota"),
        ("ModelNotReadyException", 429, "temporary"),
        ("ServiceUnavailableException", 503, "temporary"),
        ("InternalServerException", 500, "temporary"),
        ("ModelTimeoutException", 408, "timeout"),
        ("AccessDeniedException", 403, "auth"),
        ("ValidationException", 400, "invalid_request"),
    ],
)
async def test_aws_error(chat, client, code, status, category):
    client.converse.side_effect = aws.ClientError(
        {
            "Error": {"Code": code, "Message": "private upstream text"},
            "ResponseMetadata": {
                "HTTPStatusCode": status,
                "RequestId": "aws-2",
                "HTTPHeaders": {"retry-after": "3"},
            },
        },
        "Converse",
    )
    with pytest.raises(ProviderError) as caught:
        await BedrockProvider(client).complete(chat, MODEL, 2)
    failure = caught.value.failure
    assert failure.category == category
    assert failure.status_code == status
    assert failure.upstream_request_id == "aws-2"
    assert failure.retry_after_s == 3
    assert "private upstream text" not in failure.model_dump_json()
    assert str(caught.value) == category
    client.converse.assert_called_once()


@pytest.mark.parametrize(
    ("error", "category"),
    [
        (aws.NoCredentialsError(), "auth"),
        (aws.ReadTimeoutError(endpoint_url="test"), "timeout"),
        (aws.EndpointConnectionError(endpoint_url="test"), "connection"),
        (aws.ParamValidationError(report="bad parameter"), "invalid_request"),
    ],
)
async def test_sdk_failure(chat, client, error, category):
    client.converse.side_effect = error
    with pytest.raises(ProviderError, match=category):
        await BedrockProvider(client).complete(chat, MODEL, 2)
    client.converse.assert_called_once()


async def test_outer_deadline(chat, client, monkeypatch):
    async def stalled(*args, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(asyncio, "to_thread", stalled)
    with pytest.raises(ProviderError, match="timeout"):
        await BedrockProvider(client).complete(chat, MODEL, 0.01)


async def test_reject_before_dispatch(chat, client):
    other = ModelRef(provider="fixture", model_id="small")
    with pytest.raises(ProviderError, match="invalid_request"):
        await BedrockProvider(client).complete(chat, other, 2)
    with pytest.raises(ProviderError, match="timeout"):
        await BedrockProvider(client).complete(chat, MODEL, 0)
    client.converse.assert_not_called()


async def test_client_configuration(monkeypatch):
    factory = Mock()
    monkeypatch.setattr("app.providers.bedrock.boto3.client", factory)
    create_client("us-east-1", timeout_s=8, endpoint_url="https://example.invalid")
    kwargs = factory.call_args.kwargs
    assert kwargs["region_name"] == "us-east-1"
    assert kwargs["config"].read_timeout == 8
    assert kwargs["config"].retries["total_max_attempts"] == 1
    assert kwargs["endpoint_url"] == "https://example.invalid"


async def test_invalid_client_timeout(monkeypatch):
    factory = Mock()
    monkeypatch.setattr("app.providers.bedrock.boto3.client", factory)
    with pytest.raises(ValueError, match="timeout"):
        create_client("us-east-1", timeout_s=float("inf"))
    factory.assert_not_called()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Wed, 21 Oct 2015 07:28:00 GMT", 0),
        ("later", None),
        (" 12 ", 12),
    ],
)
async def test_retry_after(chat, client, value, expected):
    client.converse.side_effect = aws.ClientError(
        {
            "Error": {"Code": "ThrottlingException"},
            "ResponseMetadata": {"HTTPHeaders": {"retry-after": value}},
        },
        "Converse",
    )
    with pytest.raises(ProviderError) as caught:
        await BedrockProvider(client).complete(chat, MODEL, 2)
    assert caught.value.failure.retry_after_s == expected


async def test_partial_usage_and_missing_metadata(chat, client):
    raw = client.converse.return_value
    raw.pop("ResponseMetadata")
    raw["usage"] = {"inputTokens": 0}
    result = await BedrockProvider(client).complete(chat, MODEL, 2)
    assert result.upstream_request_id is None
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens is None
    assert result.usage.total_tokens is None
