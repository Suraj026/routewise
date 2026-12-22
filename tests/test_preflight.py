from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import Mock

import pytest

from evals import preflight


@pytest.fixture
def aws():
    client = Mock()
    client.get_account_plan_state.return_value = {
        "accountPlanType": "FREE",
        "accountPlanStatus": "ACTIVE",
        "accountPlanExpirationDate": datetime.now(UTC) + timedelta(days=4),
        "accountPlanRemainingCredits": {"amount": "15.5", "unit": "USD"},
    }
    client.get_foundation_model_availability.return_value = {
        "regionAvailability": "AVAILABLE",
        "authorizationStatus": "AUTHORIZED",
        "entitlementAvailability": "AVAILABLE",
        "agreementAvailability": {"status": "AVAILABLE"},
    }
    client.get_foundation_model.return_value = {
        "modelDetails": {"inferenceTypesSupported": ["ON_DEMAND"]}
    }
    quotas = [
        {
            "QuotaName": f"On-demand model inference {unit} per minute for {model}",
            "Value": value,
        }
        for model in (
            "OpenAI GPT OSS 20B",
            "OpenAI GPT OSS 120B",
            "Qwen3 235B a22b 2507 V1",
        )
        for unit, value in (("requests", 8), ("tokens", 25000))
    ]
    client.get_paginator.return_value.paginate.return_value = [
        {"Quotas": quotas[:3]},
        {"Quotas": quotas[3:]},
    ]
    return client


def test_projection():
    costs = preflight.projection(preflight.prices())
    assert costs["output_limit_per_call"] == 2048
    assert costs["planned_calls"] == 150
    assert costs["max_attempts"] == 450
    assert costs["planned_usd"] == Decimal("0.272384")
    assert costs["with_retries_usd"] == Decimal("0.817152")


def test_read_only_check(aws):
    limits = preflight.check_account(aws, aws, aws, Decimal("1.00"))
    assert len(limits) == 3
    assert all(
        v.requests_per_minute == 8 and v.tokens_per_minute == 25000
        for v in limits.values()
    )
    aws.converse.assert_not_called()
    aws.count_tokens.assert_not_called()


@pytest.mark.parametrize(
    "bad", ["expired", "low", "paid", "access", "on_demand", "quota"]
)
def test_account_checks_fail_closed(aws, bad):
    plan = aws.get_account_plan_state.return_value
    if bad == "expired":
        plan["accountPlanExpirationDate"] = datetime.now(UTC) - timedelta(seconds=1)
    elif bad == "low":
        plan["accountPlanRemainingCredits"]["amount"] = "0"
    elif bad == "paid":
        plan["accountPlanType"] = "PAID"
    elif bad == "access":
        aws.get_foundation_model_availability.return_value["authorizationStatus"] = (
            "NOT_AUTHORIZED"
        )
    elif bad == "on_demand":
        aws.get_foundation_model.return_value["modelDetails"][
            "inferenceTypesSupported"
        ] = []
    else:
        aws.get_paginator.return_value.paginate.return_value = [{"Quotas": []}]
    with pytest.raises(ValueError):
        preflight.check_account(aws, aws, aws, Decimal("0.60"))
    aws.converse.assert_not_called()


def test_verify_regional_rates(monkeypatch, aws):
    catalog = preflight.prices()
    offer = {"products": {}, "terms": {"OnDemand": {}}}
    for price in catalog.values():
        for kind in ("input", "output"):
            sku = price.model.model_id + kind
            model = price.model.model_id.split(".")[1].split(":")[0]
            offer["products"][sku] = {
                "attributes": {
                    "regionCode": "us-west-2",
                    "model": model,
                    "usagetype": f"USW2-{model}-{kind}-tokens",
                }
            }
            rate = getattr(price, kind + "_usd_per_million") / 1000
            offer["terms"]["OnDemand"][sku] = {
                "term": {
                    "priceDimensions": {
                        "dim": {"unit": "1K tokens", "pricePerUnit": {"USD": str(rate)}}
                    }
                }
            }
    offer["products"]["foreign"] = {"attributes": {"regionCode": "us-east-1"}}
    offer["products"]["batch"] = {
        "attributes": {"regionCode": "us-west-2", "model": "gpt-oss-20b batch"}
    }
    response = Mock()
    response.json.return_value = offer
    monkeypatch.setattr(preflight.httpx, "get", Mock(return_value=response))
    monkeypatch.setattr(preflight.boto3, "client", Mock(return_value=aws))
    assert len(preflight.preflight(catalog, Decimal("0.60"))) == 3
    response.raise_for_status.assert_called_once()
    offer["terms"]["OnDemand"][sku]["term"]["priceDimensions"]["dim"]["pricePerUnit"][
        "USD"
    ] = "1"
    with pytest.raises(ValueError, match="price"):
        preflight.verify_rates(catalog, offer)
    offer["products"].clear()
    with pytest.raises(ValueError, match="price"):
        preflight.verify_rates(catalog, offer)


def test_study_only_checks_selected_pair(aws):
    pair = tuple(preflight.MODELS[1:])
    limits = preflight.check_account(aws, aws, aws, Decimal(2), models=pair)
    assert set(limits) == {(m.provider, m.model_id) for m in pair}
    assert aws.get_foundation_model_availability.call_count == 2


def test_shorter_probe_limit_preserves_study_quota_check(aws):
    for page in aws.get_paginator.return_value.paginate.return_value:
        for entry in page["Quotas"]:
            if "tokens" in entry["QuotaName"]:
                entry["Value"] = 4352
    assert preflight.check_account(aws, aws, aws, Decimal(1), output_limit=256)
    with pytest.raises(ValueError, match="quotas"):
        preflight.check_account(aws, aws, aws, Decimal(1))
