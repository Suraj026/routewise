"""Run the frozen RouteWise policy on the original 120 held-out questions."""

import asyncio
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from evals import bedrock_pilot as pilot
from evals import bedrock_study as study
from evals import manifest
from evals.preflight import INPUT_ALLOWANCE, preflight, prices, projection
from evals.prompts import build_request
from evals.replay import replay, scored_accuracy
from evals.store import read_matrix
from training.freeze import (
    load_policy,
    summarize_strategies,
    write_comparison,
    write_json,
)

RUN_ID = "heldout-oregon-v2"
COUNT = 120
POLICY_DIR = Path("results/validation")
POLICY_DIGEST = "2df182afa69fbb9882fad6cd3263663ffe35f8136a544d576c324870d4dcae4f"
MODEL = Path("artifacts") / study.RUN_ID / "router.joblib"
OUTPUT = Path("results/heldout")


def locked_policy():
    """Verify both checksums before deserializing the local model."""
    policy = load_policy(MODEL, POLICY_DIR, POLICY_DIGEST)
    frozen = json.loads((POLICY_DIR / "policy.json").read_bytes())["experiment"]
    current = study.experiment().model_dump(mode="json")
    # The collector has changed since training. All experiment settings must match.
    if frozen != {**current, "software_revision": frozen["software_revision"]}:
        raise ValueError("Study settings differ from the frozen policy")
    return policy


def questions(run):
    rows = manifest.build_manifest(
        seed=run.seed, size=500, template_version=run.template_version
    )
    test = [q for q in rows if q.split == "test"]
    manifest.verify_heldout(pilot.MANIFEST, run, test)
    if Counter(q.dataset for q in test) != {"mmlu": 60, "gsm8k": 60}:
        raise ValueError("Expected 60 held-out questions per dataset")
    if any(
        len(build_request(q, run).routing_text.encode()) >= INPUT_ALLOWANCE
        for q in test
    ):
        raise ValueError("Prompt exceeds the input allowance")
    return test


def snapshot(run):
    return pilot.snapshot(RUN_ID, models=run.models, expected=COUNT * 2)


def evaluation(rows, run, policy):
    """Require both terminal records per ID, keeping failed attempts out of accuracy."""
    questions_by_id = {}
    cells = set()
    scored, priced = Counter(), Counter()
    errors, formats = Counter(), Counter()
    for row in rows:
        q, a = row.question, row.attempt
        cell = (q.question_id, a.model.model_id)
        if (
            cell in cells
            or a.model not in run.models
            or a.run_id != RUN_ID
            or questions_by_id.setdefault(q.question_id, q) != q
        ):
            raise ValueError("Unexpected or duplicate held-out response")
        cells.add(cell)
        record = row.to_record()
        formats[record["parse_status"]] += 1
        if record["is_correct"] is None:
            errors[record["error_category"]] += 1
        else:
            scored[q.question_id] += 1
            if record["estimated_cost"] is not None:
                priced[q.question_id] += 1
    if len(cells) != COUNT * 2 or len(questions_by_id) != COUNT:
        raise ValueError("Missing held-out responses")
    manifest.verify_heldout(pilot.MANIFEST, run, list(questions_by_id.values()))
    coverage = {
        "questions": COUNT,
        "scored_rows": scored.total(),
        "priced_rows": priced.total(),
        "scored_pairs": sum(n == 2 for n in scored.values()),
        "priced_pairs": sum(n == 2 for n in priced.values()),
        "errors": dict(errors),
        "parse_status": dict(formats),
    }
    result = {"coverage": coverage}
    if coverage["scored_pairs"] > coverage["priced_pairs"]:
        result["all_scored_accuracy"] = scored_accuracy(rows, policy)
        result["pricing_warning"] = (
            "Excluding unpriced pairs may bias the cost comparison"
        )
    if not coverage["priced_pairs"]:
        result["unavailable"] = "No common scored and priced pairs"
        return result
    results = replay(rows, policy, split="test")
    result.update(summarize_strategies(results))
    result["excluded"] = results[0].excluded
    return result


def report(run, policy):
    saved, progress = snapshot(run)
    if progress["state"] != "complete" or progress["pending"]:
        raise ValueError("Held-out collection incomplete. Check status")
    if saved.model_copy(update={"software_revision": run.software_revision}) != run:
        raise ValueError("Held-out collection does not match the frozen experiment")
    data = {
        "split": "test",
        "policy_sha256": POLICY_DIGEST,
        "threshold": policy.threshold,
        "word_limit": policy.word_limit,
        "collection": progress,
        "experiment": saved.model_dump(mode="json"),
        **evaluation(read_matrix(RUN_ID), saved, policy),
    }
    # Publish together and never replace an earlier test result with a different one.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        staging = Path(tmp)
        write_json(staging / "report.json", data)
        if "strategies" in data:
            write_comparison(staging / "comparison.csv", data["strategies"])
        if OUTPUT.exists():
            for path in staging.iterdir():
                if (OUTPUT / path.name).read_bytes() != path.read_bytes():
                    raise ValueError("Refusing to overwrite different held-out results")
        else:
            staging.rename(OUTPUT)
    return {
        "report": str(OUTPUT / "report.json"),
        "coverage": data["coverage"],
        "ml": data.get("strategies", {}).get("ml"),
        "unavailable": data.get("unavailable"),
    }


def execute(args):
    run = study.experiment().model_copy(
        update={"run_id": RUN_ID, "policy_digest": POLICY_DIGEST}
    )
    saved, progress = snapshot(run)
    if args.command == "status":
        return progress
    if args.command == "verify":
        return pilot.verify_cloudwatch(progress, models=run.models)
    policy = locked_policy()
    if (policy.small, policy.strong) != run.models:
        raise ValueError("Frozen model pair mismatch")
    if args.command == "report":
        return report(run, policy)

    catalog = prices(models=run.models)
    estimate = projection(catalog, models=run.models, question_count=COUNT)
    if args.command == "estimate":
        return {
            **estimate,
            "threshold": policy.threshold,
            "word_limit": policy.word_limit,
        }
    if args.command == "preflight":
        preflight(catalog, estimate["planned_usd"], models=run.models)
        return {"preflight": "passed", **estimate}
    if args.command != "run" or not args.live:
        raise ValueError("Explicit live opt-in required")
    if progress["state"] == "complete":
        return report(run, policy)
    if progress.get("pending"):
        raise ValueError("Reconcile pending attempts before restarting")
    if OUTPUT.exists():
        raise ValueError("Held-out results already exist. Check the original ledger")
    if saved and (saved != run or Decimal(progress["budget_usd"]) != args.budget_usd):
        raise ValueError("Resume with the original code, policy and budget")

    rows = questions(run)
    limits = preflight(catalog, args.budget_usd, models=run.models)
    asyncio.run(pilot.collect_splits(run, [rows], catalog, args.budget_usd, limits))
    return report(run, policy)


def main(argv=None):
    pilot.run_cli(argv, execute, __doc__)


if __name__ == "__main__":
    main()
