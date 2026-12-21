from decimal import Decimal
from pathlib import Path

from pydantic import TypeAdapter

from app.schemas import ModelRef, Price, Usage

PriceKey = tuple[str, str, str, str]  # (provider, model_id, region, service_tier)
PriceCatalog = dict[PriceKey, Price]

PRICE_LIST = TypeAdapter(list[Price])


def load_prices(path: Path) -> PriceCatalog:
    """Load and validate pricing records from a JSON file."""
    records = PRICE_LIST.validate_json(path.read_bytes())

    catalog: PriceCatalog = {}
    seen_ids: set[str] = set()

    for price in records:
        key = (
            price.model.provider,
            price.model.model_id,
            price.region,
            price.service_tier,
        )
        if price.price_id in seen_ids:
            raise ValueError(f"Duplicate price_id found: {price.price_id}")
        if key in catalog:
            raise ValueError(
                f"Duplicate price identity found for {key} with price_id {price.price_id}"
            )
        seen_ids.add(price.price_id)
        catalog[key] = price

    return catalog


def get_price(prices: PriceCatalog, model: ModelRef, region: str, tier: str) -> Price:
    """Retrieve the exact pricing record for a model."""
    key = (model.provider, model.model_id, region, tier)
    if key not in prices:
        raise ValueError(f"Missing price for {key}")
    return prices[key]


def validate_price_coverage(
    prices: PriceCatalog, models: list[ModelRef], region: str, tier: str
) -> None:
    """Ensure every requested model has a pricing record."""
    for model in models:
        get_price(prices, model, region, tier)


def estimate(usage: Usage, price: Price) -> Decimal | None:
    """Estimate cost in USD, or return None if token usage is incomplete."""
    if usage.input_tokens is None or usage.output_tokens is None:
        return None

    input_cost = usage.input_tokens * price.input_usd_per_million
    output_cost = usage.output_tokens * price.output_usd_per_million

    return (input_cost + output_cost) / 1_000_000
