import argparse
import asyncio
import json
import socket
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from secrets import token_urlsafe

import httpx
import uvicorn
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import SecretStr

from app.config import Settings
from app.observability.langfuse import langfuse_client
from app.providers.pricing import estimate as usage_cost
from app.providers.pricing import get_price
from app.routing.artifacts import POLICY_DIGEST, load_policy
from app.routing.gateway import PROBE_USAGE, probe_reservation
from evals import bedrock_study as study
from evals.preflight import PRICE_FILE, REGION, TIER, preflight
from evals.probes import probe, workload


def study_settings(config: Settings) -> Settings:
    """Keep the caller's .env untouched. Only this local server gets a live token."""
    pair = study.experiment().models
    policy = load_policy(
        config.router_path, config.policy_dir, POLICY_DIGEST, expected_pair=pair
    )
    if policy.threshold is None:
        raise ValueError("No frozen ML threshold")
    if config.fallback_enabled and config.fallback_model.provider != "bedrock":
        raise ValueError("This study requires a backup priced in the Oregon snapshot")
    return config.model_copy(
        update={
            "mode": "local",
            "live_enabled": True,
            "cache_enabled": True,
            "gateway_token": SecretStr(token_urlsafe(32)),
            "aws_region": REGION,
            "service_tier": TIER,
            "bedrock_endpoint": None,
            "small_model": pair[0],
            "strong_model": pair[1],
            "pricing_file": PRICE_FILE,
            "policy_digest": POLICY_DIGEST,
        }
    )


def models(settings):
    pair = (settings.small_model, settings.strong_model)
    if settings.fallback_enabled and settings.fallback_model not in pair:
        return (*pair, settings.fallback_model)
    return pair


def estimate(settings: Settings) -> dict:
    catalog = settings.prices_for(models(settings))
    backup = settings.fallback_model if settings.fallback_enabled else None

    def cost(model, usage):
        return usage_cost(usage, get_price(catalog, model, REGION, TIER))

    reserve = probe_reservation(
        (settings.small_model, settings.strong_model), backup, cost
    )
    if not reserve:
        raise ValueError("Missing a reference price")
    count = len(workload(42, "estimate"))
    return {
        "region": REGION,
        "planned": count,
        "models": [model.model_id for model in models(settings)],
        "backup": backup.model_id if backup else None,
        "input_allowance": PROBE_USAGE.input_tokens,
        "max_tokens": PROBE_USAGE.output_tokens,
        "reserved_usd": str(count * reserve),
    }


async def observations(
    settings: Settings, start: datetime, end: datetime, wanted: set[str] | None = None
) -> dict[str, list[dict]]:
    """Fetch only core fields. A readiness check reads one page and retains nothing."""
    grouped = defaultdict(list)
    client = langfuse_client(settings)
    if client is None:
        raise ValueError(
            "Configure Langfuse export, HTTPS origin, project ID and secret key"
        )
    params = {
        "fromStartTime": start.isoformat(),
        "toStartTime": end.isoformat(),
        "fields": "core,basic",
        "limit": 1 if wanted is None else 1000,
    }
    if wanted and len(wanted) == 1:
        params["traceId"] = next(iter(wanted))
    async with client, asyncio.timeout(30):
        while True:
            result = await client.get(
                "/api/public/v2/observations", params=params, timeout=10
            )
            if result.status_code != 200:
                raise ValueError(f"Langfuse read failed (HTTP {result.status_code})")
            page = result.json()
            if not isinstance(page, dict) or not isinstance(page.get("data"), list):
                raise TypeError("Invalid Langfuse observations response")
            if wanted is None:
                return {}
            for item in page["data"]:
                if item["traceId"] in wanted:
                    grouped[item["traceId"]].append(item)
            cursor = page.get("meta", {}).get("cursor")
            if not cursor:
                return grouped
            params["cursor"] = cursor


async def check_access(settings: Settings, required: Decimal) -> float:
    now = datetime.now(UTC)
    await observations(settings, now - timedelta(minutes=1), now)
    selected = models(settings)
    limits = preflight(
        settings.prices_for(selected),
        required,
        models=selected,
        output_limit=PROBE_USAGE.output_tokens,
    )
    return max(limit.interval(PROBE_USAGE.total_tokens) for limit in limits.values())


@asynccontextmanager
async def loopback(settings: Settings):
    from app.main import create_app

    server = uvicorn.Server(
        uvicorn.Config(
            create_app(settings), ws="none", access_log=False, log_config=None
        )
    )
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Local gateway exited during startup")
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=settings.request_timeout_s + 5)


async def run(config: Settings, output: Path, *, live: bool, budget: Decimal | None):
    if not live or budget is None or not budget.is_finite() or budget <= 0:
        raise ValueError("Run requires --live and a positive --budget-usd")
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    settings = study_settings(config)
    required = Decimal(estimate(settings)["reserved_usd"])
    if budget < required:
        raise ValueError(f"Budget below the USD {required} reservation")
    interval = await check_access(settings, required)
    async with loopback(settings) as url:
        await probe(
            url,
            42,
            settings=settings,
            live=True,
            budget_usd=budget,
            output=output,
            interval_s=interval,
        )


def matches(row, spans):
    roots = [
        s
        for s in spans
        if s["name"] == "routewise.chat" and not s.get("parentObservationId")
    ]
    attempts = row["attempts"]
    if len(roots) != 1 or attempts is None or len(attempts) > 2:
        return False
    if roots[0]["type"] != "SPAN" or (row["cache_status"] == "hit" and attempts):
        return False
    root = roots[0]
    expected = [("routewise.routing", "SPAN"), ("routewise.cache", "SPAN")]
    if attempts:
        expected.append(("routewise.primary", "GENERATION"))
    if len(attempts) == 2:
        expected.append(("routewise.fallback", "GENERATION"))
    children = [s for s in spans if s.get("parentObservationId") == root["id"]]
    return len(children) == len(spans) - 1 and Counter(
        (s["name"], s["type"]) for s in children
    ) == Counter(expected)


async def verify(settings: Settings, output: Path) -> dict:
    """Read only span names and relationships. Do not repeat model requests."""
    report = json.loads((output / "summary.json").read_text())
    with (output / "ledger.jsonl").open() as ledger:
        header = json.loads(ledger.readline())
        rows = [row for row in map(json.loads, ledger) if "dispatch" not in row]
    if header["run_id"] != report["run_id"] or len(rows) != report["attempted"]:
        raise ValueError("Mismatched probe summary and ledger")
    if not report["profile"]["tracing_enabled"]:
        raise ValueError("This run had tracing disabled")
    wanted = {
        r["trace_id"]: r
        for r in rows
        if r["trace_id"] and r["trace_id"] == r["request_id"]
    }
    start = datetime.fromisoformat(report["started_at"]) - timedelta(seconds=1)
    end = datetime.fromisoformat(report["finished_at"]) + timedelta(seconds=1)
    grouped = await observations(settings, start, end, set(wanted))
    missing = [tid for tid in wanted if tid not in grouped]
    mismatched = [
        tid
        for tid, row in wanted.items()
        if tid in grouped and not matches(row, grouped[tid])
    ]
    verified = len(wanted) - len(missing) - len(mismatched)
    evidence = {
        "run_id": report["run_id"],
        "verified": verified,
        "missing": missing,
        "mismatched": mismatched,
        "unlinked": len(rows) - len(wanted),
        "complete": verified == len(rows) == report["planned"] and verified > 0,
    }
    (output / "traces.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


async def trace_check(config: Settings) -> dict:
    """Exercise the gateway exporter with one synthetic chat, without AWS or a server."""
    if not config.langfuse_enabled:
        raise ValueError("Set ROUTEWISE_LANGFUSE_ENABLED=true in .env to send a trace")
    from app.main import create_app

    token = token_urlsafe(32)
    settings = config.model_copy(
        update={
            "mode": "fixture",
            "live_enabled": False,
            "fallback_enabled": False,
            "cache_enabled": True,
            "gateway_token": SecretStr(token),
            "log_level": "INFO",
        }
    )
    start = datetime.now(UTC) - timedelta(seconds=1)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(settings)),
        base_url="http://localhost",
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "model": "routewise-rule",
                "messages": [{"role": "user", "content": "Trace check"}],
            },
        )
    if not response.is_success:
        raise ValueError(f"Fixture chat failed (HTTP {response.status_code})")
    tid = response.headers["x-request-id"]
    row = {"attempts": ["success"], "cache_status": "miss"}
    # Indexing may lag behind ingestion. Retry reads only, never the upload.
    for delay in (0, 1, 2, 4):
        await asyncio.sleep(delay)
        grouped = await observations(settings, start, datetime.now(UTC), {tid})
        if matches(row, grouped.get(tid, [])):
            return {"trace_id": tid, "verified": True}
    raise ValueError(
        f"Trace {tid} not fully visible yet. Check the langfuse_export log and "
        "the fixture environment in Langfuse."
    )


async def execute(args):
    config = Settings()
    if args.command == "trace":
        return await trace_check(config)
    if args.command == "verify":
        return await verify(config, args.output)
    if args.command == "run":
        budget = Decimal(args.budget_usd) if args.budget_usd else None
        await run(config, args.output, live=args.live, budget=budget)
        return json.loads((args.output / "summary.json").read_text())
    settings = study_settings(config)
    report = estimate(settings)
    if args.command == "check":
        report["interval_s"] = await check_access(
            settings, Decimal(report["reserved_usd"])
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("estimate", help="Offline reservation with the frozen policy")
    commands.add_parser(
        "trace", help="Send and verify one Langfuse fixture trace without AWS"
    )
    commands.add_parser(
        "check", help="Read Langfuse and AWS readiness without inference"
    )
    launch = commands.add_parser(
        "run", help="Start a temporary gateway and dispatch 60 probes"
    )
    launch.add_argument("--live", action="store_true")
    launch.add_argument("--budget-usd")
    launch.add_argument("--output", type=Path, required=True)
    commands.add_parser("verify", help="Check existing Langfuse spans").add_argument(
        "--output", type=Path, required=True
    )
    args = parser.parse_args()
    try:
        result = asyncio.run(execute(args))
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    except (
        OSError,
        InvalidOperation,
        TypeError,
        KeyError,
        httpx.HTTPError,
        ClientError,
        BotoCoreError,
    ) as exc:
        parser.error(f"{args.command} failed ({type(exc).__name__})")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
