import re
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import boto3
import httpx
from botocore.config import Config

from app.config import default_pilot_models
from app.providers.pricing import PriceCatalog, estimate, get_price, load_prices
from app.schemas import Usage
from evals.runner import RateLimits
from evals.store import MAX_ATTEMPTS

REGION = "us-west-2"
TIER = "standard"
INPUT_ALLOWANCE = 4096
OUTPUT_LIMIT = 2048
MODELS = default_pilot_models()
PRICE_FILE = Path(__file__).resolve().parents[1] / "config/pricing.oregon.json"
OFFER_URL = f"https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/{REGION}/index.json"

# Match only these families, excluding Qwen VL and OpenAI Safeguard.
FAMILIES = {
    "openai.gpt-oss-20b-1:0": "gptoss20b",
    "openai.gpt-oss-120b-1:0": "gptoss120b",
    "qwen.qwen3-235b-a22b-2507-v1:0": "qwen3235b",
}


def prices(*, models=MODELS) -> PriceCatalog:
    catalog = load_prices(PRICE_FILE)
    for model in models:
        get_price(catalog, model, REGION, TIER)
    return catalog


def projection(
    catalog: PriceCatalog, *, models=MODELS, question_count: int = 50
) -> dict:
    usage = Usage(input_tokens=INPUT_ALLOWANCE, output_tokens=OUTPUT_LIMIT)
    costs = {
        m.model_id: question_count
        * estimate(usage, get_price(catalog, m, REGION, TIER))
        for m in models
    }
    total = sum(costs.values())
    return {
        "region": REGION,
        "planned_calls": question_count * len(models),
        "max_attempts": question_count * len(models) * MAX_ATTEMPTS,
        "input_allowance_per_call": INPUT_ALLOWANCE,
        "output_limit_per_call": OUTPUT_LIMIT,
        "per_model_usd": costs,
        "planned_usd": total,
        "with_retries_usd": total * MAX_ATTEMPTS,
    }


def _compact(text: str) -> str:
    return re.sub("[^a-z0-9]", "", text.lower())


def verify_rates(catalog: PriceCatalog, offer: dict, *, models=MODELS) -> None:
    """Compare the frozen rates with unambiguous regional on-demand SKU prices."""
    rates = {}
    units = {
        "tokens": 1,
        "token": 1,
        "1ktokens": 1000,
        "1000tokens": 1000,
        "1mtokens": 1_000_000,
        "1milliontokens": 1_000_000,
    }
    for sku, product in offer["products"].items():
        attrs = product["attributes"]
        if attrs.get("regionCode") != REGION:
            continue
        label = _compact(" ".join(str(v) for v in attrs.values()))
        if any(
            word in label
            for word in (
                "batch",
                "flex",
                "priority",
                "mantle",
                "cache",
                "custom",
                "global",
                "crossregion",
                "safeguard",
                "reserved",
            )
        ):
            continue
        for model_id, family in FAMILIES.items():
            if family not in label:
                continue
            for term in offer["terms"]["OnDemand"].get(sku, {}).values():
                for dim in term["priceDimensions"].values():
                    unit = units.get(_compact(dim["unit"]))
                    text = _compact(
                        attrs.get("usagetype", "") + dim.get("description", "")
                    )
                    for kind in ("input", "output"):
                        if unit and kind in text:
                            amount = (
                                Decimal(dim["pricePerUnit"]["USD"]) * 1_000_000 / unit
                            )
                            rates.setdefault((model_id, kind), set()).add(amount)
    for model in models:
        price = get_price(catalog, model, REGION, TIER)
        for kind in ("input", "output"):
            expected = getattr(price, kind + "_usd_per_million")
            found = rates.get((model.model_id, kind), set())
            if found != {expected}:
                raise ValueError(
                    f"Verify {model.model_id} {kind} price in {REGION}. Expected {expected} per million, found {sorted(found)}"
                )


def check_account(
    freetier,
    bedrock,
    quotas,
    budget: Decimal,
    *,
    models=MODELS,
    output_limit=OUTPUT_LIMIT,
) -> dict:
    """Do not log account identifiers, credentials, or raw service responses."""
    plan = freetier.get_account_plan_state()
    expiry = plan.get("accountPlanExpirationDate")
    credits = plan.get("accountPlanRemainingCredits", {})
    if (
        plan.get("accountPlanType") != "FREE"
        or plan.get("accountPlanStatus") != "ACTIVE"
        or not expiry
        or expiry <= datetime.now(UTC)
        or credits.get("unit") != "USD"
        or Decimal(str(credits["amount"])) < budget
    ):
        raise ValueError(
            "Check Free plan status, expiry and remaining credits before collection"
        )
    print(
        f"Active Free plan expires {expiry.isoformat()}. Verify Bedrock credit eligibility separately."
    )
    pages = quotas.get_paginator("list_service_quotas").paginate(ServiceCode="bedrock")
    values = {
        _compact(q["QuotaName"]): int(q["Value"])
        for page in pages
        for q in page["Quotas"]
        if "Value" in q
    }
    limits = {}
    for model in models:
        mid = model.model_id
        access = bedrock.get_foundation_model_availability(modelId=mid)
        details = bedrock.get_foundation_model(modelIdentifier=mid)["modelDetails"]
        if (
            access.get("regionAvailability") != "AVAILABLE"
            or access.get("authorizationStatus") != "AUTHORIZED"
            or access.get("entitlementAvailability") != "AVAILABLE"
            or access.get("agreementAvailability", {}).get("status") != "AVAILABLE"
            or "ON_DEMAND" not in details["inferenceTypesSupported"]
        ):
            raise ValueError(
                f"Verify existing Bedrock access and on-demand support for {mid} in {REGION}"
            )

        def applied(unit, family=FAMILIES[mid]):
            prefix = f"ondemandmodelinference{unit}perminutefor"
            return min(
                (
                    v
                    for name, v in values.items()
                    if name.startswith(prefix) and family in name
                ),
                default=0,
            )

        rpm, tpm = applied("requests"), applied("tokens")
        if rpm < 1 or tpm < INPUT_ALLOWANCE + output_limit:
            raise ValueError(
                f"Missing or insufficient applied RPM/TPM quotas for {mid} in {REGION}"
            )
        print(f"{mid} applied limits {rpm} requests/min, {tpm} tokens/min")
        limits[model.provider, mid] = RateLimits(
            requests_per_minute=rpm, tokens_per_minute=tpm
        )
    return limits


def preflight(
    catalog: PriceCatalog, budget: Decimal, *, models=MODELS, output_limit=OUTPUT_LIMIT
) -> dict:
    """Read regional prices, current plan, permissions and applied quotas only."""
    response = httpx.get(OFFER_URL, timeout=30)
    response.raise_for_status()
    verify_rates(catalog, response.json(), models=models)
    config = Config(
        ignore_configured_endpoint_urls=True,
        connect_timeout=4,
        read_timeout=15,
        retries={"total_max_attempts": 2, "mode": "standard"},
    )
    return check_account(
        boto3.client("freetier", region_name="us-east-1", config=config),
        boto3.client("bedrock", region_name=REGION, config=config),
        boto3.client("service-quotas", region_name=REGION, config=config),
        budget,
        models=models,
        output_limit=output_limit,
    )
