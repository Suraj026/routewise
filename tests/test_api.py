import pytest
from pydantic import ValidationError

from app import schemas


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
