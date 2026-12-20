import pytest
from pydantic import ValidationError

from app.schemas import ModelRef


@pytest.mark.parametrize(
    "provider",
    ["bedrock", "groq", "openrouter", "fixture"],
)
def test_valid_model_ref(provider):
    model = ModelRef(provider=provider, model_id="  test_model  ")

    assert model.provider == provider
    assert model.model_id == "test_model"


def test_invalid_provider():
    with pytest.raises(ValidationError, match="provider"):
        ModelRef(provider="unknown", model_id="test_model")


@pytest.mark.parametrize("model_id", ["", "   ", "\t"])
def test_blank_model_id(model_id):
    with pytest.raises(ValidationError, match="model_id"):
        ModelRef(provider="bedrock", model_id=model_id)
