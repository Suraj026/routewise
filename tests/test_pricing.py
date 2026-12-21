import json
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.providers.pricing import (
    estimate,
    get_price,
    load_prices,
    validate_price_coverage,
)
from app.schemas import ModelRef, Usage

EXAMPLE = Path(__file__).resolve().parents[1] / "config" / "pricing.example.json"
SMALL = ModelRef(provider="fixture", model_id="small")
STRONG = ModelRef(provider="fixture", model_id="strong")


@pytest.fixture
def rows():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def write_prices(tmp_path, rows):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(rows), encoding="utf-8")

    return path


def test_load_valid_prices():
    prices = load_prices(EXAMPLE)

    assert len(prices) == 2


def test_missing_pricing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_prices(tmp_path / "missing.json")


def test_invalid_pricing_json(tmp_path):
    path = tmp_path / "prices.json"
    path.write_text("{broken", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_prices(path)


def test_invalid_pricing_record(tmp_path, rows):
    rows[0]["input_usd_per_million"] = "-1"

    with pytest.raises(ValidationError, match="input_usd_per_million"):
        load_prices(write_prices(tmp_path, rows))


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("model", "Duplicate price identity"),
        ("price_id", "Duplicate price_id"),
    ],
)
def test_duplicate_prices(tmp_path, rows, field, message):
    rows[1][field] = rows[0][field]

    with pytest.raises(ValueError, match=message):
        load_prices(write_prices(tmp_path, rows))


def test_get_price_success():
    prices = load_prices(EXAMPLE)

    price = get_price(
        prices,
        SMALL,
        "us-east-1",
        "standard",
    )

    assert price.price_id == "fixture-small-v1"
    assert price.input_usd_per_million == Decimal("1.00")


@pytest.mark.parametrize(
    ("provider", "model_id", "region", "tier"),
    [
        ("fixture", "unknown", "us-east-1", "standard"),
        ("bedrock", "small", "us-east-1", "standard"),
        ("fixture", "small", "us-west-2", "standard"),
        ("fixture", "small", "us-east-1", "priority"),
    ],
)
def test_get_price_requires_exact_match(provider, model_id, region, tier):
    model = ModelRef(provider=provider, model_id=model_id)

    with pytest.raises(ValueError, match="Missing price"):
        get_price(load_prices(EXAMPLE), model, region, tier)


def test_complete_price_coverage():
    prices = load_prices(EXAMPLE)
    validate_price_coverage(prices, [SMALL, STRONG], "us-east-1", "standard")


def test_incomplete_price_coverage(tmp_path, rows):
    prices = load_prices(write_prices(tmp_path, rows[:1]))
    validate_price_coverage(prices, [SMALL], "us-east-1", "standard")

    with pytest.raises(ValueError, match="strong"):
        validate_price_coverage(prices, [SMALL, STRONG], "us-east-1", "standard")


@pytest.mark.parametrize(
    ("model", "input_tokens", "output_tokens", "expected"),
    [
        (SMALL, 300, 200, Decimal("0.0007")),
        (SMALL, 0, 0, Decimal(0)),
        (SMALL, 100, 0, Decimal("0.0001")),
        (SMALL, 0, 100, Decimal("0.0002")),
        (SMALL, None, 200, None),
        (SMALL, 300, None, None),
        (SMALL, None, None, None),
        (STRONG, 300, 200, Decimal("0.0021")),
        (SMALL, 1_000_000, 1_000_000, Decimal(3)),
    ],
)
def test_estimate(model, input_tokens, output_tokens, expected):
    price = get_price(load_prices(EXAMPLE), model, "us-east-1", "standard")
    usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
    assert estimate(usage, price) == expected


def test_estimate_zero_rates(tmp_path, rows):
    rows[0]["input_usd_per_million"] = "0"
    rows[0]["output_usd_per_million"] = "0"
    prices = load_prices(write_prices(tmp_path, rows))
    price = get_price(prices, SMALL, "us-east-1", "standard")
    usage = Usage(input_tokens=300, output_tokens=200)
    assert estimate(usage, price) == Decimal(0)
