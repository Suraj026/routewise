import pytest

from app import schemas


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
