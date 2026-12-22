from dataclasses import dataclass
from hashlib import sha256
from math import ceil
from random import Random
from statistics import fmean

from app.config import Settings
from app.observability.events import TraceEvent
from app.observability.langfuse import export_scores
from app.routing.artifacts import PolicyConfig
from app.routing.policies import choose_small, rule_small
from evals.contracts import ResponseRow
from evals.metrics import Metrics, outcome, summarize
from evals.prompts import prompt_digest, render_prompt


def random_routes(
    ids: list[str],
    small_count: int,
    seed: int,
) -> set[str]:
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate question IDs")

    if not 0 <= small_count <= len(ids):
        raise ValueError("Invalid small route count")

    ordered = sorted(ids)

    Random(seed).shuffle(ordered)

    return set(ordered[:small_count])


def oracle_small(
    small: ResponseRow,
    strong: ResponseRow,
) -> bool:
    if (
        small.question != strong.question
        or small.attempt.run_id != strong.attempt.run_id
    ):
        raise ValueError("Expected the same question and run")

    if small.attempt.model == strong.attempt.model:
        raise ValueError("Expected two distinct models")

    small_ok, small_cost = outcome(small)
    strong_ok, strong_cost = outcome(strong)

    if small_cost is None or strong_cost is None:
        raise ValueError("Oracle comparison requires priced responses")

    if small_ok != strong_ok:
        return small_ok

    return small_cost <= strong_cost


@dataclass(frozen=True)
class PolicyResult:
    name: str
    metrics: Metrics
    small_rate: float
    incorrect_rate: float
    wrong_small: int
    wrong_strong: int
    mean_ms: float
    p95_ms: float
    seed: int | None
    excluded: dict[str, str]


def paired_rows(rows, policy, *, split="validation", require_price=True):
    if not rows or len({r.attempt.run_id for r in rows}) != 1:
        raise ValueError("Expected one nonempty run")

    if split not in ("validation", "test") or any(
        r.question.split != split for r in rows
    ):
        raise ValueError(f"Expected only {split} rows for replay")

    models = [policy.small, policy.strong]
    meta = policy.pipeline.training_metadata_

    if policy.small == policy.strong or meta["small"] != policy.small.model_dump():
        raise ValueError("Invalid model pair")

    if meta["template_version"] != policy.version:
        raise ValueError("Prompt version mismatch")

    grouped = {}

    for row in rows:
        key = row.question.question_id
        slot = models.index(row.attempt.model)

        pair = grouped.setdefault(key, [None, None])

        if pair[slot] is not None:
            raise ValueError("Duplicate model response")

        pair[slot] = row

    pairs = {}
    excluded = {}

    for key, (a, b) in sorted(grouped.items()):
        if a is None or b is None:
            excluded[key] = "missing"

        elif a.question != b.question:
            raise ValueError("Mismatched question content")

        elif any(r.attempt.request_status != "success" for r in (a, b)):
            excluded[key] = "failed"

        elif require_price and any(r.attempt.estimated_cost is None for r in (a, b)):
            excluded[key] = "unpriced"

        else:
            pairs[key] = (a, b)

    if not pairs:
        raise ValueError("No scored and priced pairs")

    return pairs, excluded


def prepare(
    rows: list[ResponseRow],
    policy: PolicyConfig,
    *,
    split="validation",
    require_price=True,
):
    """Align verified prompts, pairs and probabilities in question ID order."""
    pairs, excluded = paired_rows(
        rows, policy, split=split, require_price=require_price
    )

    texts = []

    for small, _ in pairs.values():
        q = small.question

        text = render_prompt(
            q.question,
            q.choices,
            version=policy.version,
        )

        if prompt_digest(text) != q.rendered_prompt_digest:
            raise ValueError("Prompt mismatch")

        texts.append(text)

    probabilities = policy.pipeline.predict_proba(texts)[:, 1]
    return pairs, excluded, texts, probabilities


def _routes(pairs, texts, probabilities, policy, *, accuracy_only=False):
    ids = list(pairs)

    ml = {
        k
        for k, p in zip(ids, probabilities, strict=True)
        if policy.threshold is not None and choose_small(p, policy.threshold)
    }

    rule = {
        k
        for k, text in zip(ids, texts, strict=True)
        if rule_small(text, policy.word_limit)
    }

    if accuracy_only:
        # On equal correctness, the oracle tie has no effect on accuracy.
        oracle = {k for k, (a, _) in pairs.items() if outcome(a)[0]}
    else:
        oracle = {k for k, (a, b) in pairs.items() if oracle_small(a, b)}
    yield "small", set(ids), None
    yield "strong", set(), None
    yield "rule", rule, None
    yield "ml", ml, None
    yield "oracle", oracle, None
    for seed in range(policy.seed, policy.seed + 100):
        yield "random", random_routes(ids, len(ml), seed), seed


def scored_accuracy(rows, policy):
    """Keep an accuracy-only comparison if any scored test pair lacks pricing."""
    pairs, _, texts, probabilities = prepare(
        rows, policy, split="test", require_price=False
    )
    answers = {k: (outcome(a)[0], outcome(b)[0]) for k, (a, b) in pairs.items()}
    scores = {}
    for name, routes, _ in _routes(
        pairs, texts, probabilities, policy, accuracy_only=True
    ):
        hits = sum(a if k in routes else b for k, (a, b) in answers.items())
        scores.setdefault(name, []).append(hits / len(pairs))
    return {name: fmean(values) for name, values in scores.items()}


def replay(
    rows: list[ResponseRow],
    policy: PolicyConfig,
    *,
    split="validation",
) -> list[PolicyResult]:
    pairs, excluded, texts, probabilities = prepare(rows, policy, split=split)
    baseline = [b for _, b in pairs.values()]

    answers = {k: (outcome(a)[0], outcome(b)[0]) for k, (a, b) in pairs.items()}

    def evaluate(name, routes, seed=None):
        selected = [a if k in routes else b for k, (a, b) in pairs.items()]

        latencies = sorted(r.attempt.result.latency_ms for r in selected)

        wrong_small = sum(k in routes and not a and b for k, (a, b) in answers.items())

        wrong_strong = sum(
            k not in routes and a and not b for k, (a, b) in answers.items()
        )

        n = len(pairs)

        return PolicyResult(
            name=name,
            metrics=summarize(selected, baseline),
            small_rate=len(routes) / n,
            incorrect_rate=(wrong_small + wrong_strong) / n,
            wrong_small=wrong_small,
            wrong_strong=wrong_strong,
            mean_ms=fmean(latencies),
            p95_ms=latencies[ceil(0.95 * n) - 1],
            seed=seed,
            excluded=excluded,
        )

    return [
        evaluate(name, routes, seed)
        for name, routes, seed in _routes(pairs, texts, probabilities, policy)
    ]


async def export_replay_scores(
    rows: list[ResponseRow],
    policy: PolicyConfig,
    settings: Settings,
    *,
    split="validation",
) -> int:
    """Explicitly publish only scored, priced ML decisions from a frozen replay."""
    if not settings.langfuse_enabled or policy.threshold is None:
        return 0
    pairs, _, _, probabilities = prepare(rows, policy, split=split)
    scores = []
    for (small, strong), probability in zip(pairs.values(), probabilities, strict=True):
        use_small = choose_small(probability, policy.threshold)
        row = small if use_small else strong
        attempt = row.attempt
        identity = (
            f"{attempt.run_id}|{split}|{row.question.question_id}|"
            f"{attempt.request_id}|{policy.threshold}"
        )
        event = TraceEvent(
            event="replay",
            request_id=sha256(identity.encode()).hexdigest()[:32],
            mode=settings.mode,
            split=split,
            strategy="intelligent",
            selected_role="small" if use_small else "strong",
            confidence=float(probability),
            threshold=policy.threshold,
            provider=attempt.model.provider,
            model_id=attempt.model.model_id,
        )
        scores.append((event, outcome(row)[0]))
    return await export_scores(settings, scores)
