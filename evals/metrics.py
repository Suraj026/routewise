from dataclasses import dataclass
from decimal import Decimal

from evals.contracts import ResponseRow


@dataclass(frozen=True)
class Metrics:
    count: int
    accuracy: float
    quality_retention: float | None
    total_cost: Decimal | None
    cost_reduction: Decimal | None
    cost_per_correct: Decimal | None
    undefined: dict[str, str]


def outcome(row: ResponseRow) -> tuple[bool, Decimal | None]:
    correct = row.to_record()["is_correct"]

    if correct is None:
        raise ValueError("Exclude unscored responses before comparison")

    return correct, row.attempt.estimated_cost


def _totals(rows):
    correct = 0
    total = Decimal(0)

    for row in rows:
        right, cost = outcome(row)

        correct += int(right)

        if cost is None:
            total = None

        elif total is not None:
            total += cost

    return correct, total


def summarize(
    selected: list[ResponseRow],
    strong: list[ResponseRow],
) -> Metrics:
    baseline = {r.question.question_id: r.question for r in strong}

    ids = {r.question.question_id for r in selected}

    n = len(selected)

    if not n or len(baseline) != len(strong) or len(ids) != n:
        raise ValueError("Expected nonempty, unique question IDs")

    if ids != baseline.keys() or any(
        baseline[r.question.question_id] != r.question for r in selected
    ):
        raise ValueError("Mismatched benchmark questions")

    if len({(r.attempt.run_id, r.question.split) for r in selected + strong}) != 1:
        raise ValueError("Compare one run and split at a time")

    if any(r.attempt.model != strong[0].attempt.model for r in strong):
        raise ValueError("Expected one strong baseline model")

    correct, cost = _totals(selected)
    reference, ref_cost = _totals(strong)

    reasons = {}

    if not reference:
        reasons["quality_retention"] = "No correct strong answers"

    if cost is None:
        reasons["total_cost"] = "Missing selected cost"

    if cost is None or ref_cost is None:
        reasons["cost_reduction"] = "Incomplete pricing"

    elif ref_cost == 0:
        reasons["cost_reduction"] = "Zero baseline cost"

    if cost is None or not correct:
        reasons["cost_per_correct"] = "Missing cost or no correct answers"

    return Metrics(
        count=n,
        accuracy=correct / n,
        quality_retention=(correct / reference if reference else None),
        total_cost=cost,
        cost_reduction=(1 - cost / ref_cost if cost is not None and ref_cost else None),
        cost_per_correct=(cost / correct if cost is not None and correct else None),
        undefined=reasons,
    )
