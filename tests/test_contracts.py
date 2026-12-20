from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.schemas import (
    Decision,
    Generation,
    ModelRef,
    ProviderError,
    ProviderFailure,
    Usage,
)

MODEL = ModelRef(
    provider="fixture",
    model_id="example",
)


def test_generation():
    result = Generation(
        request_id="req-1",
        model=MODEL,
        text="  Answer: B\n",
        finish_reason="stop",
        usage=Usage(
            input_tokens=300,
            output_tokens=200,
        ),
        latency_ms=50,
        estimated_cost_usd=Decimal("0.0007"),
    )

    assert result.text == "  Answer: B\n"
    assert result.usage.total_tokens == 500
    assert "Answer: B" not in repr(result)


def test_truncated_generation_with_unknown_usage():
    result = Generation(
        request_id="req-2",
        model=MODEL,
        text="partial",
        finish_reason="length",
        latency_ms=10,
    )

    assert result.usage.total_tokens is None
    assert result.estimated_cost_usd is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("text", "  "),
        ("finish_reason", "unknown"),
        ("latency_ms", -1),
        ("estimated_cost_usd", Decimal(-1)),
        ("reasoning", "private"),
    ],
)
def test_invalid_generation(field, value):
    data = {
        "request_id": "req-1",
        "model": MODEL,
        "text": "ok",
        "finish_reason": "stop",
        "latency_ms": 1,
    }

    data[field] = value

    with pytest.raises(ValidationError, match=field):
        Generation(**data)


@pytest.mark.parametrize(
    ("category", "retryable"),
    [
        ("timeout", True),
        ("rate_limit", True),
        ("connection", True),
        ("temporary", True),
        ("auth", False),
        ("invalid_request", False),
        ("refusal", False),
        ("policy", False),
        ("invalid_response", False),
    ],
)
def test_provider_error(category, retryable):
    failure = ProviderFailure(
        model=MODEL,
        category=category,
        latency_ms=20,
    )

    with pytest.raises(ProviderError) as exc:
        raise ProviderError(failure)

    assert exc.value.failure.retryable is retryable
    assert str(exc.value) == category


def test_rate_limit_metadata():
    failure = ProviderFailure(
        model=MODEL,
        category="rate_limit",
        latency_ms=1,
        status_code=429,
        retry_after_s=5,
    )

    assert failure.retry_after_s == 5
    assert failure.status_code == 429


def test_provider_failure_rejects_raw_body():
    with pytest.raises(ValidationError, match="raw_body"):
        ProviderFailure(
            model=MODEL,
            category="auth",
            latency_ms=1,
            raw_body="sensitive",
        )


@pytest.mark.parametrize(
    ("score", "role"),
    [
        (0.79, "strong"),
        (0.80, "small"),
        (0.81, "small"),
    ],
)
def test_intelligent_decision(score, role):
    decision = Decision(
        strategy="intelligent",
        selected_role=role,
        selected_model=MODEL,
        confidence=score,
        threshold=0.8,
        router_version="v1",
        routing_ms=1,
    )

    assert decision.selected_role == role


@pytest.mark.parametrize(
    "options",
    [
        {
            "strategy": "intelligent",
        },
        {
            "strategy": "intelligent",
            "confidence": 0.5,
            "threshold": 0.8,
        },
        {
            "strategy": "intelligent",
            "confidence": 1.1,
            "threshold": 0.8,
        },
        {
            "strategy": "strong",
        },
        {
            "strategy": "random",
            "confidence": 0.5,
        },
        {
            "strategy": "oracle",
        },
    ],
)
def test_invalid_decision(options):
    with pytest.raises(ValidationError):
        Decision(
            selected_role="small",
            selected_model=MODEL,
            router_version="v1",
            routing_ms=1,
            **options,
        )
