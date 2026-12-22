import argparse
import asyncio
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from math import ceil
from pathlib import Path

import boto3
import httpx
from botocore.exceptions import BotoCoreError, ClientError

from app.providers.bedrock import BedrockProvider, create_client
from app.schemas import ProviderError
from evals.contracts import Attempt, Experiment
from evals.manifest import SOURCE_REVISIONS, load_split
from evals.pilot import screen
from evals.preflight import (
    INPUT_ALLOWANCE,
    MODELS,
    OUTPUT_LIMIT,
    PRICE_FILE,
    REGION,
    TIER,
    preflight,
    prices,
    projection,
)
from evals.prompts import render_prompt
from evals.runner import collect
from evals.store import _committed, _path, read_matrix

TEMPLATE_VERSION = "v2"
MANIFEST = "benchmark-500-v2"
MANIFEST_DIGEST = "5457161efd51de910bc624d455c6829e309eac49880c02e93ace92e8385a0e3b"
RUN_ID = "pilot-oregon-v2"
REPORT = Path("results/pilot-v2.json")


def experiment() -> Experiment:
    root = Path(__file__).resolve().parents[1]
    source = sha256()
    for package in ("app", "evals"):
        for path in sorted((root / package).rglob("*.py")):
            source.update(path.relative_to(root).as_posix().encode())
            source.update(sha256(path.read_bytes()).digest())
    return Experiment(
        run_id=RUN_ID,
        source_revisions=SOURCE_REVISIONS,
        manifest_digest=MANIFEST_DIGEST,
        models=tuple(MODELS),
        endpoint_ids={"bedrock": f"bedrock-runtime.{REGION}.amazonaws.com"},
        region=REGION,
        service_tier=TIER,
        temperature=0.0,
        synthetic=False,
        input_reservation_tokens=INPUT_ALLOWANCE,
        max_tokens={"mmlu": OUTPUT_LIMIT, "gsm8k": OUTPUT_LIMIT},
        template_version=TEMPLATE_VERSION,
        extractor_version="v1",
        price_snapshot_id=sha256(PRICE_FILE.read_bytes()).hexdigest(),
        software_revision=source.hexdigest(),
    )


def questions(run):
    rows = load_split(
        MANIFEST, "pilot", expected_digest=MANIFEST_DIGEST, experiment=run
    )
    if (
        Counter(q.dataset for q in rows) != {"mmlu": 25, "gsm8k": 25}
        or len({q.question_id for q in rows}) != 50
    ):
        raise ValueError("Expected 50 distinct pilot questions, 25 from each dataset")
    # A size sanity check for the frozen prompts, not a tokenizer.
    if any(
        len(render_prompt(q.question, q.choices, version=run.template_version).encode())
        >= INPUT_ALLOWANCE
        for q in rows
    ):
        raise ValueError("Prompt too large for this input allowance")
    return rows


def snapshot(run_id=RUN_ID, *, models=MODELS, expected=150):
    """Read progress without changing pending requests into interrupted ones."""
    path = _path(run_id).resolve()
    if not path.is_file():
        return None, {"state": "not_started", "run_id": run_id}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        config, budget = db.execute("SELECT config,budget FROM experiment").fetchone()
        run = Experiment.model_validate_json(
            json.dumps(json.loads(config)["experiment"])
        )
        if (
            run.synthetic
            or run.run_id != run_id
            or run.models != tuple(models)
            or run.region != REGION
        ):
            raise ValueError(
                "Unexpected pilot database"
                if run_id == RUN_ID
                else "Unexpected study database"
            )
        attempts = [
            Attempt.model_validate_json(row[0])
            for row in db.execute("SELECT payload FROM attempts ORDER BY rowid")
        ]
        completed = db.execute("SELECT count(*) FROM terminals").fetchone()[0]
        committed = _committed(db)
    costs = [a.estimated_cost for a in attempts]
    return run, {
        "state": "complete" if completed == expected else "incomplete",
        "run_id": run.run_id,
        "region": run.region,
        "attempts": len(attempts),
        "terminal_rows": completed,
        "pending": sum(a.result is None for a in attempts),
        "upstream_ids": len(
            {
                a.result.upstream_request_id
                for a in attempts
                if a.result and a.result.upstream_request_id
            }
        ),
        "outcomes": dict(Counter(a.request_status for a in attempts)),
        "started_at": attempts[0].started_at.isoformat() if attempts else None,
        "last_dispatch": attempts[-1].started_at.isoformat() if attempts else None,
        "estimated_usd": sum((cost for cost in costs if cost is not None), Decimal(0)),
        "unknown_cost_attempts": costs.count(None),
        "committed_usd": committed,
        "budget_usd": budget,
    }


def verify_cloudwatch(progress, *, models=MODELS):
    """Aggregate AWS activity is corroborating evidence, not per-run attribution."""
    if not progress.get("started_at"):
        raise ValueError("No local attempts to check")
    start = datetime.fromisoformat(progress["started_at"]).replace(
        second=0, microsecond=0
    )
    end = min(
        datetime.now(UTC),
        datetime.fromisoformat(progress["last_dispatch"]) + timedelta(minutes=2),
    )
    cw = boto3.client("cloudwatch", region_name=REGION)
    period = 60 * max(1, ceil((end - start).total_seconds() / (60 * 1400)))
    totals = []
    for model in models:
        metrics = cw.get_metric_statistics(
            Namespace="AWS/Bedrock",
            MetricName="Invocations",
            Dimensions=[{"Name": "ModelId", "Value": model.model_id}],
            StartTime=start,
            EndTime=end,
            Period=period,
            Statistics=["Sum"],
        )
        points = metrics["Datapoints"]
        totals.append(
            {
                "model_id": model.model_id,
                "Invocations": sum(p["Sum"] for p in points) if points else None,
            }
        )
    return {"start": start, "end": end, "account_region_metrics": totals}


def report():
    run, progress = snapshot()
    if progress["state"] != "complete" or progress["pending"]:
        raise ValueError("Pilot incomplete. Use status before reporting")
    rows = read_matrix(RUN_ID)
    expected = {(q.question_id, m.model_id): q for q in questions(run) for m in MODELS}
    if (
        len(rows) != len(expected)
        or any(
            expected.get((r.question.question_id, r.attempt.model.model_id))
            != r.question
            for r in rows
        )
        or not progress["upstream_ids"]
    ):
        raise ValueError("Missing AWS request IDs or mismatched pilot rows")
    decision = screen(rows, MODELS, experiment=run, quota_verified=MODELS)
    payload = (
        json.dumps(
            {"collection": progress, "decision": decision.model_dump(mode="json")},
            default=str,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    REPORT.parent.mkdir(exist_ok=True)
    if REPORT.exists():
        if REPORT.read_text(encoding="utf-8") != payload:
            raise ValueError("Refusing to overwrite a different report")
    else:
        with REPORT.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    return {
        "report": str(REPORT),
        "common_count": decision.common_count,
        "selected": decision.selected.model_dump() if decision.selected else None,
        "stop_reason": decision.stop_reason,
    }


def execute(args):
    if args.command == "status":
        return snapshot()[1]
    if args.command == "verify":
        return verify_cloudwatch(snapshot()[1])
    if args.command == "report":
        return report()

    run = experiment()
    rows = questions(run)
    catalog = prices()
    summary = projection(catalog)
    if args.command == "estimate":
        return summary
    if args.command == "preflight":
        preflight(catalog, summary["planned_usd"])
        return {"preflight": "passed", **summary}
    _, progress = snapshot()
    if progress["state"] == "complete":
        return report()
    if progress.get("pending"):
        raise ValueError("Reconcile pending attempts before restarting")
    if REPORT.exists():
        raise ValueError(
            "A pilot report already exists. Review it before starting a new run"
        )
    limits = preflight(catalog, args.budget_usd)
    asyncio.run(collect_splits(run, [rows], catalog, args.budget_usd, limits))
    return report()


async def collect_splits(run, splits, catalog, budget, limits):
    """Use a single provider, run ledger and spending limit across splits."""
    client = create_client(
        REGION, timeout_s=30, endpoint_url=f"https://{run.endpoint_ids['bedrock']}"
    )
    try:
        providers = {"bedrock": BedrockProvider(client)}
        for rows in splits:
            await collect(
                run,
                rows,
                list(run.models),
                manifest_id=MANIFEST,
                providers=providers,
                prices=catalog,
                budget_usd=budget,
                limits=limits,
                allow_live=True,
            )
    finally:
        client.close()


def run_cli(argv, handler, description):
    parser = argparse.ArgumentParser(description=description)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("estimate", "preflight", "status", "verify", "report"):
        commands.add_parser(action)
    live = commands.add_parser("run")
    live.add_argument("--live", action="store_true", required=True)
    live.add_argument("--budget-usd", type=Decimal, required=True)
    try:
        args = parser.parse_args(argv)
    except InvalidOperation:
        parser.error("Provide the USD limit as a decimal number")
    if args.command == "run" and (
        not args.budget_usd.is_finite() or args.budget_usd <= 0
    ):
        parser.error("Provide a positive finite USD limit")
    try:
        result = handler(args)
    except ClientError as exc:
        raise SystemExit(
            f"AWS {exc.operation_name} failed ({exc.response['Error']['Code']})"
        ) from None
    except (BotoCoreError, httpx.HTTPError) as exc:
        raise SystemExit(
            f"{type(exc).__name__}. Check AWS credentials, permissions and connectivity"
        ) from None
    except (ProviderError, RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(result, default=str, indent=2))


def main(argv=None):
    run_cli(argv, execute, "Screen the three Bedrock pilot candidates.")


if __name__ == "__main__":
    main()
