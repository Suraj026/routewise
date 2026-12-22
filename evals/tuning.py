from dataclasses import dataclass, replace
from decimal import Decimal

from app.routing.policies import choose_small, rule_small
from evals.contracts import ResponseRow
from evals.metrics import Metrics, summarize
from evals.replay import PolicyConfig, prepare


@dataclass(frozen=True)
class Point:
    cutoff: int | float | None
    small_count: int
    metrics: Metrics


@dataclass(frozen=True)
class Sweep:
    points: list[Point]
    best: Point
    saves: bool
    alternative: Point | None


def select(points: list[Point], baseline_cost: Decimal) -> Sweep:
    """Select the lowest-cost qualifying point. Input order breaks exact ties."""
    eligible = [p for p in points if p.metrics.quality_retention >= 0.95]
    best = min(
        eligible,
        key=lambda p: (p.metrics.total_cost, -p.metrics.accuracy, p.small_count),
    )
    saves = best.metrics.total_cost < baseline_cost
    alternative = None
    if not saves:
        cheaper = [p for p in points if p.metrics.total_cost < baseline_cost]
        alternative = max(
            cheaper, key=lambda p: p.metrics.quality_retention, default=None
        )
    return Sweep(points, best, saves, alternative)


def tune(
    rows: list[ResponseRow], policy: PolicyConfig
) -> tuple[PolicyConfig, Sweep, Sweep]:
    """Return a new policy plus independent ML and word-count validation sweeps."""
    if any(r.question.split != "validation" for r in rows):
        raise ValueError("Tune on validation rows only")
    pairs, _, texts, probabilities = prepare(rows, policy)
    strong = [b for _, b in pairs.values()]
    baseline = summarize(strong, strong)
    if baseline.quality_retention is None:
        raise ValueError("Strong baseline has no correct answers")

    def score(cutoff, mask):
        selected = [
            a if use_small else b
            for (a, b), use_small in zip(pairs.values(), mask, strict=True)
        ]
        return Point(cutoff, sum(mask), summarize(selected, strong))

    ml_points = []
    for i in range(101):
        t = i / 100
        ml_points.append(score(t, [choose_small(p, t) for p in probabilities]))
    # At threshold 1.0, a probability of exactly 1 still routes to small.
    ml_points.append(Point(None, 0, baseline))

    # Zero and the longest prompt cover both constant routes on validation.
    limits = sorted({0} | {len(text.split()) for text in texts})
    rule_points = [
        score(limit, [rule_small(text, limit) for text in texts]) for limit in limits
    ]

    ml = select(ml_points, baseline.total_cost)
    rule = select(rule_points, baseline.total_cost)
    tuned = replace(policy, threshold=ml.best.cutoff, word_limit=rule.best.cutoff)
    return tuned, ml, rule
