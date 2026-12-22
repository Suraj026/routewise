import asyncio
import json
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from evals import bedrock_pilot as pilot
from evals.contracts import Experiment
from evals.manifest import load_split
from evals.pilot import PilotDecision
from evals.preflight import INPUT_ALLOWANCE, preflight, prices, projection
from evals.prompts import build_request
from evals.store import read_matrix

RUN_ID = "study-oregon-v2"
SIZES = {"train": 250, "validation": 80}
PILOT_REPORT = Path(__file__).resolve().parents[1] / pilot.REPORT
# Lock the reviewed decision and its reference price snapshot before spending.
PILOT_DIGEST = "59c2389e03972e66cbb4e35159635e9873ef1583993d6c0c549dc2098ec42643"
PRICE_DIGEST = "74778b9334ca3d4ed9eb66a9b8b5141ee47e2150d2a6ff74ded7a8db00b5a9ea"


def experiment() -> Experiment:
    text = PILOT_REPORT.read_text(encoding="utf-8")
    if sha256(text.encode()).hexdigest() != PILOT_DIGEST:
        raise ValueError("Expected the reviewed pilot v2 report")
    decision = PilotDecision.model_validate(json.loads(text)["decision"])
    pair = decision.selected
    if decision.synthetic or decision.run_id != pilot.RUN_ID or not pair:
        raise ValueError("Expected a successful live pilot decision")
    run = pilot.experiment()
    if run.price_snapshot_id != PRICE_DIGEST:
        raise ValueError("Reference prices differ from the pilot snapshot")
    return run.model_copy(
        update={
            "run_id": RUN_ID,
            "models": (pair.small, pair.strong),
            "pilot_report_digest": PILOT_DIGEST,
        }
    )


def questions(run):
    """Check both frozen development splits before allowing any inference."""
    splits = {}
    seen = set()
    for split, size in SIZES.items():
        rows = load_split(
            pilot.MANIFEST, split, expected_digest=run.manifest_digest, experiment=run
        )
        if Counter(q.dataset for q in rows) != {"mmlu": size // 2, "gsm8k": size // 2}:
            raise ValueError(f"Expected {size} balanced {split} questions")
        for q in rows:
            if q.split != split or q.question_id in seen:
                raise ValueError(f"Unexpected or duplicate question in {split}")
            seen.add(q.question_id)
            # Same conservative byte-size check as the pilot. Usage comes from Bedrock.
            if len(build_request(q, run).routing_text.encode()) >= INPUT_ALLOWANCE:
                raise ValueError("Prompt too large for this input allowance")
        splits[split] = rows
    return splits


def snapshot(run):
    return pilot.snapshot(
        RUN_ID, models=run.models, expected=sum(SIZES.values()) * len(run.models)
    )


def report(run, splits):
    """Verify the complete matrix locally and report coverage without raw text."""
    saved, progress = snapshot(run)
    if progress["state"] != "complete" or progress["pending"]:
        raise ValueError("Study incomplete. Check status before reporting")
    if (
        saved.pilot_report_digest != PILOT_DIGEST
        or saved.price_snapshot_id != PRICE_DIGEST
    ):
        raise ValueError("Study provenance mismatch")

    rows = read_matrix(RUN_ID)
    expected = {
        (q.question_id, m.model_id): q
        for questions in splits.values()
        for q in questions
        for m in run.models
    }
    for row in rows:
        key = (row.question.question_id, row.attempt.model.model_id)
        if expected.pop(key, None) != row.question or row.attempt.run_id != RUN_ID:
            raise ValueError("Unexpected study response")
    if expected:
        raise ValueError("Missing study responses")

    summaries = {}
    for split, size in SIZES.items():
        records = [r.to_record() for r in rows if r.question.split == split]
        scored = [r for r in records if r["is_correct"] is not None]
        priced = [r for r in scored if r["estimated_cost"] is not None]
        pairs = Counter(r["question_id"] for r in priced)
        summaries[split] = {
            "questions": size,
            "terminal_rows": len(records),
            "scored_rows": len(scored),
            "priced_rows": len(priced),
            "priced_pairs": sum(n == 2 for n in pairs.values()),
            "by_model": {
                model.model_id: {
                    "scored": sum(r["model_id"] == model.model_id for r in scored),
                    "priced": sum(r["model_id"] == model.model_id for r in priced),
                }
                for model in run.models
            },
            "errors": dict(
                Counter(r["error_category"] for r in records if r["error_category"])
            ),
            "parse_status": dict(Counter(r["parse_status"] for r in records)),
        }
    return {
        "collection": progress,
        "splits": summaries,
        "pilot_report_digest": PILOT_DIGEST,
    }


def execute(args):
    run = experiment()
    saved, progress = snapshot(run)
    if args.command == "status":
        return progress
    if args.command == "verify":
        return pilot.verify_cloudwatch(progress, models=run.models)
    splits = questions(run)
    if args.command == "report":
        return report(run, splits)

    catalog = prices(models=run.models)
    summary = projection(catalog, models=run.models, question_count=sum(SIZES.values()))
    summary["calls_by_split"] = {
        s: len(qs) * len(run.models) for s, qs in splits.items()
    }
    if args.command == "estimate":
        return summary
    if args.command == "preflight":
        preflight(catalog, summary["planned_usd"], models=run.models)
        return {"preflight": "passed", **summary}

    if args.command != "run" or not args.live:
        raise ValueError("Explicit live opt-in required")
    if progress["state"] == "complete":
        return report(run, splits)
    if progress.get("pending"):
        raise ValueError("Reconcile pending attempts before restarting")
    if saved and (saved != run or Decimal(progress["budget_usd"]) != args.budget_usd):
        raise ValueError("Resume with the original code, configuration and budget")
    limits = preflight(catalog, args.budget_usd, models=run.models)
    asyncio.run(
        pilot.collect_splits(run, splits.values(), catalog, args.budget_usd, limits)
    )
    return report(run, splits)


def main(argv=None):
    pilot.run_cli(argv, execute, __doc__)


if __name__ == "__main__":
    main()
