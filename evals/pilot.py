import json
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from math import ceil
from statistics import fmean

from pydantic import BaseModel

from app.schemas import ModelRef
from evals.contracts import Experiment, ResponseRow
from evals.prompts import build_request

MIN_COMMON = 45
DATASETS = ("mmlu", "gsm8k")


class Metrics(BaseModel):
    received: int
    missing: int
    successful: int
    coverage: float
    errors: dict[str, int]
    unpriced: int
    malformed: int
    truncated: int
    format_rate: float | None
    mean_latency_ms: float | None
    p95_latency_ms: float | None
    scored_count: int
    scored_accuracy: float | None
    common_count: int
    correct: int
    accuracy: float | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: Decimal | None


class CandidateReport(BaseModel):
    model: ModelRef
    quota_verified: bool
    overall: Metrics
    by_dataset: dict[str, Metrics]


class Disagreement(BaseModel):
    count: int
    small_only_correct: int
    strong_only_correct: int
    accuracy_gap: float | None


class Pair(BaseModel):
    small: ModelRef
    strong: ModelRef


class Comparison(Pair):
    overall: Disagreement
    by_dataset: dict[str, Disagreement]
    cost_reduction: Decimal | None
    reasons: list[str]
    rank: int | None = None


class PilotDecision(BaseModel):
    run_id: str | None
    synthetic: bool
    config_digest: str | None
    ranking_version: str = "v1"
    common_count: int
    common_digest: str
    models: list[CandidateReport]
    comparisons: list[Comparison]
    selected: Pair | None
    stop_reason: str | None


def _digest(value: object) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return sha256(text.encode()).hexdigest()


def _key(model: ModelRef) -> tuple[str, str]:
    return model.model_id, model.provider


def _index(rows, candidates, experiment):
    """Reject ambiguous cells before computing any denominators."""
    records = {_key(model): {} for model in candidates}
    if len(candidates) not in (2, 3) or len(records) != len(candidates):
        raise ValueError("Expected two or three distinct candidates")
    run_id = rows[0].attempt.run_id if rows else None
    if experiment:
        if set(records) != {_key(m) for m in experiment.models}:
            raise ValueError("Candidates differ from the experiment")
        run_id = experiment.run_id

    questions, prices = {}, {}
    for row in rows:
        q, attempt = row.question, row.attempt
        key, qid = _key(attempt.model), q.question_id
        if q.split != "pilot" or attempt.run_id != run_id or key not in records:
            raise ValueError("Expected only this pilot run and its candidates")
        if qid in records[key] or questions.setdefault(qid, q) != q:
            raise ValueError("Duplicate response or conflicting question")
        price = attempt.price
        if price is not None:
            if prices.setdefault(key, price) != price:
                raise ValueError("Inconsistent pilot price")
            if experiment and (price.region, price.service_tier) != (
                experiment.region,
                experiment.service_tier,
            ):
                raise ValueError("Price region or tier differs from the experiment")
        if experiment:
            build_request(q, experiment)
        records[key][qid] = row.to_record()

    counts = Counter(q.dataset for q in questions.values())
    if any(n > 25 for n in counts.values()):
        raise ValueError("Pilot exceeds 25 questions per dataset")
    return run_id, questions, records


def _metrics(records, ids, scored, common, expected):
    # All successful completions matter for format and latency, even without a price.
    received = [records[i] for i in sorted(ids) if i in records]
    successes = [r for r in received if r["is_correct"] is not None]
    latencies = sorted(r["latency_ms"] for r in successes)
    formats = Counter(r["parse_status"] for r in successes)
    n = len(successes)
    scored_answers = [records[i]["is_correct"] for i in ids & scored]
    paired = [records[i] for i in sorted(ids & common)]
    correct = sum(r["is_correct"] for r in paired)
    return Metrics(
        received=len(received),
        missing=expected - len(received),
        successful=n,
        coverage=n / expected,
        errors=Counter(r["error_category"] for r in received if r["error_category"]),
        unpriced=sum(r["estimated_cost"] is None for r in successes),
        malformed=formats["malformed"],
        truncated=formats["truncated"],
        format_rate=formats["parsed"] / n if n else None,
        mean_latency_ms=fmean(latencies) if n else None,
        p95_latency_ms=latencies[ceil(0.95 * n) - 1] if n else None,
        scored_count=len(scored_answers),
        scored_accuracy=fmean(scored_answers) if scored_answers else None,
        common_count=len(paired),
        correct=correct,
        accuracy=correct / len(paired) if paired else None,
        input_tokens=sum(r["input_tokens"] for r in paired) if paired else None,
        output_tokens=sum(r["output_tokens"] for r in paired) if paired else None,
        cost_usd=sum(r["estimated_cost"] for r in paired) if paired else None,
    )


def _disagreement(small, strong, ids):
    small_only = strong_only = 0
    for qid in ids:
        a, b = small[qid]["is_correct"], strong[qid]["is_correct"]
        small_only += a and not b
        strong_only += b and not a
    return Disagreement(
        count=len(ids),
        small_only_correct=small_only,
        strong_only_correct=strong_only,
        accuracy_gap=(strong_only - small_only) / len(ids) if ids else None,
    )


def _compare(left, right, records, common, subsets):
    # Lower total cost defines the small role. Ties are ineligible.
    small, strong = sorted((left, right), key=lambda r: r.overall.cost_usd or 0)
    a, b = small.overall, strong.overall
    reasons = []
    if len(common) < MIN_COMMON:
        reasons.append("insufficient_common_questions")
    for role, report in (("small", small), ("strong", strong)):
        stats = report.overall
        invalid = stats.truncated + stats.malformed
        if not stats.successful or 100 * invalid > 5 * stats.successful:
            reasons.append(f"{role}_format_below_95_percent")
        if not report.quota_verified:
            reasons.append(f"{role}_quota_unverified")
    if common and a.cost_usd == b.cost_usd:
        reasons.append("equal_cost")
    if common and 100 * (b.correct - a.correct) < 10 * len(common):
        reasons.append("insufficient_accuracy_gap")

    cheap = records[_key(small.model)]
    costly = records[_key(strong.model)]
    reduction = 1 - a.cost_usd / b.cost_usd if b.cost_usd else None
    return Comparison(
        small=small.model,
        strong=strong.model,
        cost_reduction=reduction,
        reasons=reasons,
        overall=_disagreement(cheap, costly, common),
        by_dataset={
            name: _disagreement(cheap, costly, ids & common)
            for name, ids in subsets.items()
        },
    )


def screen(
    rows: list[ResponseRow],
    candidates: list[ModelRef],
    *,
    experiment: Experiment | None = None,
    quota_verified: list[ModelRef] | None = None,
) -> PilotDecision:
    """Compare every pair on shared priced IDs. Only fixtures assume viable quotas.

    Pass the collection experiment for its configuration digest and consistency
    checks. Format and latency use each candidate's successful completions.
    """
    run_id, questions, records = _index(rows, candidates, experiment)
    ids = set(questions)
    subsets = {d: {i for i, q in questions.items() if q.dataset == d} for d in DATASETS}
    scored = ids.copy()
    for model_rows in records.values():
        scored.intersection_update(
            i for i, record in model_rows.items() if record["is_correct"] is not None
        )
    common = {
        i
        for i in scored
        if all(m[i]["estimated_cost"] is not None for m in records.values())
    }

    reports = []
    for model in sorted(candidates, key=_key):
        data = records[_key(model)]
        verified = (
            model.provider == "fixture"
            if quota_verified is None
            else model in quota_verified
        )
        reports.append(
            CandidateReport(
                model=model,
                quota_verified=verified,
                overall=_metrics(data, ids, scored, common, 50),
                by_dataset={
                    d: _metrics(data, subset, scored, common, 25)
                    for d, subset in subsets.items()
                },
            )
        )

    comparisons = [
        _compare(a, b, records, common, subsets) for a, b in combinations(reports, 2)
    ]
    stats = {_key(r.model): r.overall for r in reports}

    def ranking(pair):
        a, b = stats[_key(pair.small)], stats[_key(pair.strong)]
        # All pairs share the same denominator. Compare counts and exact cost ratios.
        return (
            -b.correct,
            -a.correct,
            Fraction(a.cost_usd) / Fraction(b.cost_usd),
            pair.small.model_id,
            pair.strong.model_id,
            pair.small.provider,
            pair.strong.provider,
        )

    eligible = sorted((p for p in comparisons if not p.reasons), key=ranking)
    for rank, pair in enumerate(eligible, 1):
        pair.rank = rank
    selected = None
    stop_reason = None
    if eligible:
        selected = Pair(small=eligible[0].small, strong=eligible[0].strong)
    elif len(common) < MIN_COMMON:
        stop_reason = "insufficient_common_questions"
    elif any(p.reasons == ["insufficient_accuracy_gap"] for p in comparisons):
        stop_reason = "insufficient_accuracy_gap"
    else:
        stop_reason = "no_eligible_pair"
    return PilotDecision(
        run_id=run_id,
        synthetic=experiment.synthetic
        if experiment
        else all(m.provider == "fixture" for m in candidates),
        config_digest=_digest(experiment.model_dump(mode="json"))
        if experiment
        else None,
        common_count=len(common),
        common_digest=_digest(sorted(common)),
        models=reports,
        comparisons=eligible + [p for p in comparisons if p.reasons],
        selected=selected,
        stop_reason=stop_reason,
    )
