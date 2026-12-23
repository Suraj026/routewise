import json
import subprocess
from base64 import b64encode
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from app.providers.pricing import estimate, get_price
from app.routing.artifacts import POLICY_DIGEST
from app.routing.gateway import probe_reservation
from app.schemas import ModelRef
from evals.bedrock_study import experiment
from evals.preflight import REGION, TIER, prices
from evals.probes import workload

ROOT = Path(__file__).resolve().parents[1]
TF = ROOT / "infrastructure/terraform"
PLAN = TF / "demo.tfplan"
BUILD = ROOT / "build"
ROUTES = ("GET /health", "GET /models", "POST /v1/chat/completions")
COUNTERS = (
    "ApplicationErrors",
    "ProviderFailures",
    "FallbackAttempts",
    "FallbackRecoveries",
)
EXPECTED = {
    "aws_dynamodb_table.cache",
    "aws_lambda_function.gateway",
    "aws_iam_role.gateway",
    "aws_iam_role_policy.gateway",
    "aws_apigatewayv2_api.gateway",
    "aws_apigatewayv2_integration.gateway",
    "aws_apigatewayv2_stage.demo",
    "aws_cloudwatch_dashboard.gateway",
    "aws_cloudwatch_log_group.lambda",
    "aws_cloudwatch_log_group.api",
    *(f'aws_apigatewayv2_route.gateway["{route}"]' for route in ROUTES),
    *(f'aws_lambda_permission.api["{route}"]' for route in ROUTES),
    *(f'aws_cloudwatch_log_metric_filter.gateway["{metric}"]' for metric in COUNTERS),
}


def check_plan(plan, account, zip_digest):
    if not plan.get("applyable") or not plan.get("complete") or plan.get("errored"):
        raise ValueError("Expected a complete, applicable plan")
    # Terraform can place data sources resolved during refresh in prior_state.
    identities = {
        resource["values"]["account_id"]
        for state in (
            plan["planned_values"],
            plan.get("prior_state", {}).get("values", {}),
        )
        for resource in state.get("root_module", {}).get("resources", [])
        if resource["address"] == "data.aws_caller_identity.current"
    }
    if identities != {account}:
        raise ValueError("Plan and current AWS account differ or identity is missing")
    changes = [r for r in plan["resource_changes"] if r["mode"] == "managed"]
    if (
        len(changes) != len(EXPECTED)
        or {r["address"] for r in changes} != EXPECTED
        or any(r["change"]["actions"] != ["create"] for r in changes)
    ):
        raise ValueError(
            "Expected only the initial 20 RouteWise creates. Review changes manually."
        )
    function = next(
        r for r in changes if r["address"] == "aws_lambda_function.gateway"
    )["change"]["after"]
    if function["source_code_hash"] != b64encode(zip_digest).decode():
        raise ValueError("Lambda ZIP changed since planning")
    env = function["environment"][0]["variables"]
    if any(k.endswith(("_TOKEN", "_KEY", "_PASSWORD")) for k in env):
        raise ValueError("Unexpected secret setting in the Lambda environment")
    if (
        env["ROUTEWISE_MODE"] != "aws"
        or env["ROUTEWISE_AWS_REGION"] != REGION
        or env["ROUTEWISE_LIVE_ENABLED"] != "true"
    ):
        raise ValueError("Unexpected gateway mode or region")
    return env


def parameter_status(ssm, name):
    pages = ssm.get_paginator("describe_parameters").paginate(
        ParameterFilters=[{"Key": "Name", "Option": "Equals", "Values": [name]}]
    )
    for page in pages:
        for p in page["Parameters"]:
            if p["Name"] == name:
                if p["Type"] != "SecureString":
                    return "wrong_type"
                if p.get("KeyId") != "alias/aws/ssm":
                    return "verify_kms_key"
                return "existing_secure"
    return "missing"


def window(state, now):
    if state["accountPlanType"] != "FREE" or state["accountPlanStatus"] != "ACTIVE":
        raise ValueError("Check AWS Free plan status before deployment")
    expires = state["accountPlanExpirationDate"]
    cleanup = expires - timedelta(days=1)
    credits = state["accountPlanRemainingCredits"]
    return {
        "expires_utc": expires.astimezone(UTC).isoformat(),
        "cleanup_by_utc": cleanup.astimezone(UTC).isoformat(),
        "time_remaining": now < cleanup,
        "credits_remaining": credits["unit"] == "USD"
        and Decimal(str(credits["amount"])) > 0,
    }


def reservation(env):
    pair = experiment().models
    backup = None
    if env["ROUTEWISE_FALLBACK_ENABLED"] == "true":
        backup = ModelRef.model_validate_json(env["ROUTEWISE_FALLBACK_MODEL"])
    catalog = prices(models=pair)

    def cost(model, usage):
        return estimate(usage, get_price(catalog, model, REGION, TIER))

    return str(len(workload(42, "estimate")) * probe_reservation(pair, backup, cost))


def review():
    if not PLAN.is_file():
        raise ValueError("Generate infrastructure/terraform/demo.tfplan first")
    binary = BUILD / "tools/terraform"
    fingerprint = sha256(PLAN.read_bytes()).hexdigest()
    result = subprocess.run(
        [str(binary) if binary.is_file() else "terraform", "show", "-json", PLAN.name],
        cwd=TF,
        check=True,
        capture_output=True,
        timeout=60,
    )
    if sha256(PLAN.read_bytes()).hexdigest() != fingerprint:
        raise ValueError("Saved plan changed during review")
    account = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
    archive = BUILD / "routewise.zip"
    digest = sha256(archive.read_bytes()).digest()
    env = check_plan(json.loads(result.stdout), account, digest)
    with ZipFile(archive) as z:
        policy = z.read("config/policy.json")
        if (
            sha256(policy).hexdigest() != env["ROUTEWISE_POLICY_DIGEST"]
            or json.loads(policy)["source_policy_sha256"] != POLICY_DIGEST
            or json.loads(policy)["models"]
            != [
                json.loads(env[f"ROUTEWISE_{role}_MODEL"])
                for role in ("SMALL", "STRONG")
            ]
        ):
            raise ValueError("Package policy differs from the planned configuration")
    state = boto3.client("freetier", region_name="us-east-1").get_account_plan_state()
    if state["accountId"] != account:
        raise ValueError("Free plan account mismatch")
    timing = window(state, datetime.now(UTC))
    ssm = boto3.client("ssm", region_name=REGION)
    parameters = {
        "gateway": parameter_status(ssm, env["ROUTEWISE_GATEWAY_TOKEN_PARAMETER"])
    }
    if env["ROUTEWISE_LANGFUSE_ENABLED"] == "true":
        parameters["langfuse"] = parameter_status(
            ssm, env["ROUTEWISE_LANGFUSE_SECRET_KEY_PARAMETER"]
        )
    return {
        "plan_sha256": fingerprint,
        "zip_sha256": digest.hex(),
        "region": REGION,
        "create": len(EXPECTED),
        "change": 0,
        "destroy": 0,
        "parameters": parameters,
        "fallback_enabled": env["ROUTEWISE_FALLBACK_ENABLED"] == "true",
        "probe_inference_reservation_usd": reservation(env),
        **timing,
    }


if __name__ == "__main__":
    try:
        report = review()
    except (
        BotoCoreError,
        ClientError,
        OSError,
        subprocess.SubprocessError,
        BadZipFile,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        # Raw plan JSON, AWS errors and validation values can contain private data.
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        raise SystemExit(f"Plan review stopped ({reason})") from None
    print(json.dumps(report, indent=2))
