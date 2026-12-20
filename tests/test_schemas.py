from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.schemas import ModelRef, Price, Usage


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


@pytest.mark.parametrize(
    ("inputs", "outputs", "total"),
    [
        (300, 200, 500),
        (0, 0, 0),
        (0, 12, 12),
        (300, None, None),
        (None, 200, None),
    ],
)
def test_total_tokens(inputs, outputs, total):
    usage = Usage(
        input_tokens=inputs,
        output_tokens=outputs,
    )

    assert usage.input_tokens == inputs
    assert usage.output_tokens == outputs
    assert usage.total_tokens == total
    assert usage.model_dump()["total_tokens"] == total


def test_missing_usage():
    usage = Usage()

    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.total_tokens is None


@pytest.mark.parametrize(
    "field",
    ["input_tokens", "output_tokens"],
)
@pytest.mark.parametrize(
    "value",
    [-1, 1.5, True, "100"],
)
def test_invalid_token_count(field, value):
    with pytest.raises(ValidationError, match=field):
        Usage(**{field: value})


@pytest.fixture
def price_data():
    return {
        "price_id": "fixture-v1",
        "model": ModelRef(
            provider="fixture",
            model_id="example",
        ),
        "region": "us-east-1",
        "service_tier": "standard",
        "input_usd_per_million": "1.25",
        "output_usd_per_million": "2.50",
        "source_url": "https://example.com/pricing",
        "captured_at": "2026-12-20T12:00:00Z",
    }


def test_valid_price(price_data):
    price = Price(**price_data)

    assert price.model == price_data["model"]
    assert isinstance(price.input_usd_per_million, Decimal)
    assert price.input_usd_per_million == Decimal("1.25")
    assert price.output_usd_per_million == Decimal("2.50")
    assert price.captured_at.utcoffset() is not None


def test_zero_price(price_data):
    price_data.update(
        input_usd_per_million="0",
        output_usd_per_million="0",
    )

    price = Price(**price_data)

    assert price.input_usd_per_million == Decimal(0)
    assert price.output_usd_per_million == Decimal(0)


@pytest.mark.parametrize("field", ["input_usd_per_million", "output_usd_per_million"])
@pytest.mark.parametrize("value", ["-0.01", "NaN", "Infinity", "-Infinity", None])
def test_invalid_rate(price_data, field, value):
    price_data[field] = value

    with pytest.raises(ValidationError, match=field):
        Price(**price_data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("price_id", ""),
        ("price_id", "   "),
        ("model", {"provider": "unknown", "model_id": "example"}),
        ("region", " "),
        ("service_tier", ""),
        ("source_url", "invalid"),
        ("captured_at", "2026-12-20T12:00:00"),
    ],
)
def test_invalid_price_metadata(price_data, field, value):
    price_data[field] = value

    with pytest.raises(ValidationError, match=field):
        Price(**price_data)
