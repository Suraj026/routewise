from decimal import Decimal

import pytest
from pydantic import ValidationError

from app import schemas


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
