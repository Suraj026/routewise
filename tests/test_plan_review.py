import json
from base64 import b64encode
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from unittest.mock import Mock

import pytest

from infrastructure import review

NOW = datetime(2026, 12, 23, tzinfo=UTC)


@pytest.fixture
def plan():
    resources = {
        name: {
            "address": name,
            "mode": "managed",
            "change": {"actions": ["create"], "after": {}},
        }
        for name in review.EXPECTED
    }
    env = {
        "ROUTEWISE_MODE": "aws",
        "ROUTEWISE_LIVE_ENABLED": "true",
        "ROUTEWISE_AWS_REGION": "us-west-2",
        "ROUTEWISE_POLICY_DIGEST": "a" * 64,
        "ROUTEWISE_GATEWAY_TOKEN_PARAMETER": "/demo/token",
        "ROUTEWISE_LANGFUSE_ENABLED": "false",
        "ROUTEWISE_FALLBACK_ENABLED": "false",
    }
    resources["aws_lambda_function.gateway"]["change"]["after"] = {
        "environment": [{"variables": env}],
        "source_code_hash": b64encode(sha256(b"archive").digest()).decode(),
        "memory_size": 512,
        "timeout": 28,
    }
    return {
        "applyable": True,
        "complete": True,
        "resource_changes": list(resources.values()),
        "planned_values": {
            "root_module": {
                "resources": [
                    {
                        "address": "data.aws_caller_identity.current",
                        "values": {"account_id": "private-account"},
                    }
                ]
            }
        },
    }


def test_plan_only_accepts_expected_initial_resources(plan):
    env = review.check_plan(plan, "private-account", sha256(b"archive").digest())
    assert env["ROUTEWISE_GATEWAY_TOKEN_PARAMETER"] == "/demo/token"
    with pytest.raises(ValueError, match="account"):
        review.check_plan(plan, "different", sha256(b"archive").digest())
    with pytest.raises(ValueError, match="ZIP"):
        review.check_plan(plan, "private-account", sha256(b"other").digest())


def test_identity_read_during_refresh_is_in_prior_state(plan):
    plan["prior_state"] = {"values": plan.pop("planned_values")}
    plan["planned_values"] = {"root_module": {"resources": []}}
    review.check_plan(plan, "private-account", sha256(b"archive").digest())
    with pytest.raises(ValueError, match="account"):
        review.check_plan(plan, "other-account", sha256(b"archive").digest())
    plan.pop("prior_state")
    with pytest.raises(ValueError, match="account"):
        review.check_plan(plan, "private-account", sha256(b"archive").digest())


@pytest.mark.parametrize(
    "change", ["replace", "extra", "missing", "secret", "incomplete"]
)
def test_refuse_unexpected_plan(plan, change):
    rows = plan["resource_changes"]
    if change == "replace":
        rows[0]["change"]["actions"] = ["delete", "create"]
    elif change == "extra":
        rows.append(
            {
                "address": "aws_db_instance.other",
                "mode": "managed",
                "change": {"actions": ["create"]},
            }
        )
    elif change == "missing":
        rows.pop()
    elif change == "secret":
        row = next(r for r in rows if r["address"] == "aws_lambda_function.gateway")
        row["change"]["after"]["environment"][0]["variables"][
            "ROUTEWISE_GATEWAY_TOKEN"
        ] = "private-value"
    else:
        plan["complete"] = False
    with pytest.raises(ValueError) as exc:
        review.check_plan(plan, "private-account", sha256(b"archive").digest())
    assert "private-value" not in str(exc.value)


def test_parameter_metadata_only():
    ssm = Mock()
    pages = ssm.get_paginator.return_value
    pages.paginate.return_value = [
        {"Parameters": []},
        {
            "Parameters": [
                {
                    "Name": "/demo/token",
                    "Type": "SecureString",
                    "KeyId": "alias/aws/ssm",
                }
            ]
        },
    ]
    assert review.parameter_status(ssm, "/demo/token") == "existing_secure"
    pages.paginate.return_value = [{"Parameters": []}]
    assert review.parameter_status(ssm, "/demo/token") == "missing"
    pages.paginate.return_value = [
        {"Parameters": [{"Name": "/demo/token", "Type": "String"}]}
    ]
    assert review.parameter_status(ssm, "/demo/token") == "wrong_type"
    assert {call.args[0] for call in ssm.get_paginator.call_args_list} == {
        "describe_parameters"
    }
    ssm.get_parameter.assert_not_called()
    ssm.put_parameter.assert_not_called()


def test_deadline_preserves_final_day():
    state = {
        "accountPlanStatus": "ACTIVE",
        "accountPlanType": "FREE",
        "accountPlanRemainingCredits": {"amount": 20, "unit": "USD"},
        "accountPlanExpirationDate": NOW + timedelta(days=2),
    }
    report = review.window(state, NOW)
    assert report["cleanup_by_utc"] == (NOW + timedelta(days=1)).isoformat()
    assert report["time_remaining"] is True
    assert not review.window(state, NOW + timedelta(days=1))["time_remaining"]
    state["accountPlanStatus"] = "EXPIRED"
    with pytest.raises(ValueError):
        review.window(state, NOW)


def test_reservation_uses_frozen_prices():
    env = {"ROUTEWISE_FALLBACK_ENABLED": "false"}
    assert float(review.reservation(env)) == 0.067584
    env.update(
        ROUTEWISE_FALLBACK_ENABLED="true",
        ROUTEWISE_FALLBACK_MODEL=json.dumps(
            {"provider": "bedrock", "model_id": "openai.gpt-oss-20b-1:0"}
        ),
    )
    assert float(review.reservation(env)) > 0.067584


def test_review_reads_metadata_and_only_returns_shareable_fields(
    tmp_path, monkeypatch, plan
):
    from zipfile import ZipFile

    monkeypatch.setattr(review, "TF", tmp_path)
    monkeypatch.setattr(review, "BUILD", tmp_path)
    saved = tmp_path / "demo.tfplan"
    saved.write_bytes(b"private-plan")
    monkeypatch.setattr(review, "PLAN", saved)
    models = [model.model_dump() for model in review.experiment().models]
    raw = json.dumps(
        {"source_policy_sha256": review.POLICY_DIGEST, "models": models}
    ).encode()
    archive = tmp_path / "routewise.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("config/policy.json", raw)

    fn = next(
        r
        for r in plan["resource_changes"]
        if r["address"] == "aws_lambda_function.gateway"
    )["change"]["after"]
    fn["source_code_hash"] = b64encode(sha256(archive.read_bytes()).digest()).decode()
    fn["environment"][0]["variables"].update(
        ROUTEWISE_POLICY_DIGEST=sha256(raw).hexdigest(),
        ROUTEWISE_SMALL_MODEL=json.dumps(models[0]),
        ROUTEWISE_STRONG_MODEL=json.dumps(models[1]),
    )
    cli = Mock(return_value=Mock(stdout=json.dumps(plan)))
    monkeypatch.setattr(review.subprocess, "run", cli)
    services = {name: Mock() for name in ("freetier", "sts", "ssm")}
    services["sts"].get_caller_identity.return_value = {"Account": "private-account"}
    services["freetier"].get_account_plan_state.return_value = {
        "accountId": "private-account",
        "accountPlanExpirationDate": datetime.now(UTC) + timedelta(days=2),
        "accountPlanType": "FREE",
        "accountPlanStatus": "ACTIVE",
        "accountPlanRemainingCredits": {"amount": 22, "unit": "USD"},
    }
    services["ssm"].get_paginator.return_value.paginate.return_value = [
        {"Parameters": []}
    ]
    monkeypatch.setattr(
        review.boto3, "client", lambda name, region_name: services[name]
    )
    report = review.review()
    assert cli.call_count == 1 and cli.call_args.args[0][1:] == [
        "show",
        "-json",
        "demo.tfplan",
    ]
    assert report["create"] == 20 and report["destroy"] == report["change"] == 0
    assert report["time_remaining"] and report["credits_remaining"]
    assert report["parameters"] == {"gateway": "missing"}
    assert report["plan_sha256"] == sha256(saved.read_bytes()).hexdigest()
    for private in ("private-account", "private-plan", "/demo/token", "ROUTEWISE_"):
        assert private not in json.dumps(report)
    fn["environment"][0]["variables"]["ROUTEWISE_POLICY_DIGEST"] = "0" * 64
    cli.return_value.stdout = json.dumps(plan)
    with pytest.raises(ValueError, match="policy"):
        review.review()
