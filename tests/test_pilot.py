from datetime import UTC, datetime
from decimal import Decimal

import pytest

from app.schemas import Generation, ModelRef, Price, ProviderFailure, Usage
from evals import manifest
from evals.contracts import Attempt, Experiment, Question, ResponseRow
from evals.pilot import screen
from evals.prompts import prompt_digest, render_prompt
from evals.runner import collect
from evals.store import read_matrix

NOW = datetime(2026, 1, 1, tzinfo=UTC)
A, B, C = MODELS = [ModelRef(provider="fixture", model_id=m) for m in "abc"]


def question(i):
    mmlu = i < 25
    dataset = "mmlu" if mmlu else "gsm8k"
    stem = f"Synthetic question {i}"
    choices = ("one", "two", "three", "four") if mmlu else None
    return Question(
        dataset=dataset,
        source_config="all" if mmlu else "main",
        source_revision=manifest.SOURCE_REVISIONS[dataset],
        source_split="validation" if mmlu else "train",
        source_index=i,
        split="pilot",
        question=stem,
        choices=choices,
        ground_truth="A" if mmlu else "1",
        content_digest=prompt_digest(stem),
        rendered_prompt_digest=prompt_digest(render_prompt(stem, choices)),
    )


def price(model, rate):
    return Price(
        price_id=model.model_id,
        model=model,
        region="us-east-1",
        service_tier="standard",
        input_usd_per_million=Decimal(rate),
        output_usd_per_million=Decimal(rate),
        source_url="https://example.com/fixture",
        captured_at=NOW,
    )


def matrix(
    scores=(25, 35, 45),
    rates=(1, 2, 4),
    *,
    missing=(),
    failed=(),
    unpriced=(),
    malformed=(),
    truncated=(),
    models=MODELS,
):
    rows = []
    for i in range(50):
        q = question(i)
        for model, score, rate in zip(models, scores, rates, strict=True):
            cell = (model.model_id, i)
            if cell in missing:
                continue
            request_id = f"{model.model_id}-{i}"
            right = i < score
            text = (
                ("A" if right else "B") if i < 25 else ("#### 1" if right else "#### 2")
            )
            if cell in failed:
                result = ProviderFailure(
                    model=model, category="timeout", latency_ms=1000
                )
            else:
                result = Generation(
                    model=model,
                    request_id=request_id,
                    text="invalid" if cell in malformed else text,
                    finish_reason="length" if cell in truncated else "stop",
                    usage=Usage()
                    if cell in unpriced
                    else Usage(input_tokens=10, output_tokens=2),
                    latency_ms=i + 1,
                )
            attempt = Attempt(
                run_id="pilot",
                question_id=q.question_id,
                model=model,
                attempt_number=1,
                request_id=request_id,
                started_at=NOW,
                price=price(model, rate),
                result=result,
            )
            rows.append(ResponseRow(question=q, attempt=attempt))
    return rows


def test_common_pilot():
    missing = {(name, 2 * i + j) for i, name in enumerate("abc") for j in range(2)}
    decision = screen(matrix(missing=missing), MODELS)
    assert decision.common_count == 44
    assert decision.selected is None
    assert decision.stop_reason == "insufficient_common_questions"
    assert len(decision.comparisons) == 3
    for pair in decision.comparisons:
        assert pair.overall.count == 44
        assert "insufficient_common_questions" in pair.reasons


def test_45_common_includes_bad_answers_but_excludes_failures_and_unknown_costs():
    rows = matrix(
        missing={("a", 0), ("b", 1)},
        failed={("c", 2)},
        unpriced={("a", 3), ("b", 4)},
        malformed={("a", 5)},
        truncated={("a", 6)},
    )
    decision = screen(rows, MODELS)
    assert decision.common_count == 45
    assert decision.selected.strong == C
    assert decision.selected.small == B
    assert all(pair.overall.count == 45 for pair in decision.comparisons)
    first = decision.models[0].overall
    assert first.successful == 49 and first.unpriced == 1
    assert first.malformed == first.truncated == 1
    assert first.correct == 18
    assert first.scored_count == 47
    assert first.format_rate == pytest.approx(47 / 49)
    assert decision.models[2].overall.errors == {"timeout": 1}
    assert decision.models[2].overall.p95_latency_ms == 48


@pytest.mark.parametrize("invalid,accepted", [(2, True), (3, False)])
def test_format_boundary_on_all_successes(invalid, accepted):
    # 38/40 is exactly 95%. The common-count gate still fails separately.
    rows = matrix(
        missing={("a", i) for i in range(40, 50)},
        malformed={("a", i) for i in range(invalid)},
    )
    decision = screen(rows, MODELS)
    assert decision.models[0].overall.format_rate == (40 - invalid) / 40
    for pair in decision.comparisons:
        if pair.small == A:
            assert ("small_format_below_95_percent" not in pair.reasons) == accepted


def test_format_failure_on_unpriced_answers_is_visible():
    cells = {("a", i) for i in range(3)}
    decision = screen(matrix(unpriced=cells, malformed=cells), MODELS)
    assert decision.common_count == 47
    assert decision.models[0].overall.format_rate == 0.94
    assert decision.selected.small == B
    assert all(p.reasons for p in decision.comparisons if p.small == A)


@pytest.mark.parametrize("gap,eligible", [(4, False), (5, True)])
def test_inclusive_ten_point_gap_for_two_model_contingency(gap, eligible):
    rows = matrix(scores=(30, 30 + gap), rates=(1, 2), models=[A, B])
    decision = screen(rows, [A, B])
    assert (decision.selected is not None) == eligible
    assert decision.comparisons[0].overall.accuracy_gap == gap / 50
    if not eligible:
        assert decision.stop_reason == "insufficient_accuracy_gap"


def test_cost_order_is_strict_and_determines_roles():
    tied = screen(matrix(rates=(2, 2, 2)), MODELS)
    assert tied.selected is None
    assert all("equal_cost" in pair.reasons for pair in tied.comparisons)
    reversed_cost = screen(matrix(rates=(4, 2, 1)), MODELS)
    assert reversed_cost.selected is None
    assert all(p.overall.accuracy_gap < 0 for p in reversed_cost.comparisons)


@pytest.mark.parametrize(
    "scores,rates,small,strong",
    [
        ((25, 35, 45), (1, 2, 4), B, C),
        ((25, 25, 45), (2, 1, 4), B, C),
        ((25, 25, 45), (1, 1, 4), A, C),
        ((25, 45, 45), (1, 4, 4), A, B),
    ],
)
def test_ranking_is_independent_of_input_order(scores, rates, small, strong):
    rows = matrix(scores, rates)
    decision = screen(rows, MODELS)
    assert decision == screen(rows[::-1], MODELS[::-1])
    assert (decision.selected.small, decision.selected.strong) == (small, strong)
    assert decision.comparisons[0].rank == 1
    assert len(decision.common_digest) == 64


def test_metrics_and_disagreements():
    rows = matrix()
    # One question that the cheaper model alone gets right.
    rows[1].attempt.result.text = "B"
    decision = screen(rows, MODELS)
    stats = decision.models[0]
    assert stats.overall.accuracy == 0.5
    assert stats.overall.cost_usd == Decimal("0.0006")
    assert stats.overall.input_tokens == 500 and stats.overall.output_tokens == 100
    assert stats.overall.mean_latency_ms == 25.5
    assert stats.overall.p95_latency_ms == 48
    assert stats.by_dataset["mmlu"].accuracy == 1
    assert stats.by_dataset["gsm8k"].accuracy == 0
    pair = next(p for p in decision.comparisons if p.strong == B)
    assert pair.overall.small_only_correct == 1
    assert pair.overall.strong_only_correct == 10
    assert pair.by_dataset["mmlu"].small_only_correct == 1
    assert pair.by_dataset["gsm8k"].strong_only_correct == 10
    assert pair.cost_reduction == Decimal("0.5")
    assert "Synthetic question" not in decision.model_dump_json()


def test_quota_rejection_and_absent_candidate():
    decision = screen(matrix(), MODELS, quota_verified=[A, B])
    assert decision.selected.strong == B
    assert all(
        "strong_quota_unverified" in p.reasons
        for p in decision.comparisons
        if p.strong == C
    )
    absent = screen(matrix(scores=(25, 35), rates=(1, 2), models=[A, B]), MODELS)
    assert absent.common_count == 0 and absent.selected is None
    assert absent.models[2].overall.format_rate is None
    assert absent.models[0].overall.cost_usd is None
    assert absent.comparisons[0].cost_reduction is None


def test_non_fixture_models_need_quota_confirmation():
    models = [ModelRef(provider="bedrock", model_id=m.model_id) for m in MODELS]
    rows = matrix(models=models)
    decision = screen(rows, models)
    assert decision.selected is None
    assert decision.stop_reason == "no_eligible_pair"
    assert all(not m.quota_verified for m in decision.models)
    assert all("small_quota_unverified" in p.reasons for p in decision.comparisons)


def test_more_than_25_questions_from_one_dataset_is_invalid():
    rows = matrix()
    extra = question(50)
    attempt = rows[-1].attempt.model_copy(update={"question_id": extra.question_id})
    with pytest.raises(ValueError, match="25"):
        screen([*rows, ResponseRow(question=extra, attempt=attempt)], MODELS)


def test_wrong_model_cannot_win_by_being_more_expensive():
    decision = screen(matrix(scores=(40, 39, 35)), MODELS)
    assert decision.selected is None
    assert all("insufficient_accuracy_gap" in p.reasons for p in decision.comparisons)


@pytest.mark.parametrize(
    "bad", ["duplicate", "run", "split", "conflict", "unexpected", "models", "price"]
)
def test_reject_mixed_or_ambiguous_inputs(bad):
    rows = matrix()
    candidates = MODELS
    if bad == "duplicate":
        rows.append(rows[0])
    elif bad == "run":
        rows[0] = rows[0].model_copy(
            update={"attempt": rows[0].attempt.model_copy(update={"run_id": "other"})}
        )
    elif bad == "split":
        rows[0] = rows[0].model_copy(
            update={"question": rows[0].question.model_copy(update={"split": "train"})}
        )
    elif bad == "conflict":
        rows[0] = rows[0].model_copy(
            update={
                "question": rows[0].question.model_copy(update={"ground_truth": "B"})
            }
        )
    elif bad == "unexpected":
        candidates = [A, B]
    elif bad == "models":
        candidates = [A, B, B]
    else:
        rows[0].attempt.price.input_usd_per_million = Decimal(100)
    with pytest.raises(ValueError):
        screen(rows, candidates)


@pytest.mark.asyncio
async def test_runner_to_pilot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    questions = [question(i) for i in range(50)]
    monkeypatch.setattr(
        manifest, "build_manifest", lambda seed, size, template_version: questions
    )
    digest = manifest.freeze_manifest("sample")
    run = Experiment(
        run_id="pilot",
        source_revisions=manifest.SOURCE_REVISIONS,
        manifest_digest=digest,
        models=tuple(MODELS),
        endpoint_ids={"fixture": "local"},
        region="us-east-1",
        service_tier="standard",
        temperature=0.0,
        max_tokens={"mmlu": 1024, "gsm8k": 1024},
        template_version="v1",
        extractor_version="v1",
        price_snapshot_id="synthetic",
        software_revision="test",
        synthetic=True,
    )
    calls = []

    class Fixture:
        async def count_tokens(self, request, model):
            return 10

        async def complete(self, request, model, timeout_s, *, request_id):
            assert request.max_tokens == 1024 and request.temperature == 0
            calls.append((request.routing_text, model.model_id))
            text = "A" if "A. one" in request.routing_text else "#### 1"
            return Generation(
                model=model,
                request_id=request_id,
                text=text,
                finish_reason="stop",
                latency_ms=1,
                usage=Usage(input_tokens=10, output_tokens=2),
            )

    prices = {
        (m.provider, m.model_id, run.region, run.service_tier): price(m, i)
        for i, m in enumerate(MODELS, 1)
    }
    await collect(
        run,
        questions,
        MODELS,
        manifest_id="sample",
        providers={"fixture": Fixture()},
        prices=prices,
        budget_usd=Decimal(1),
    )
    rows = read_matrix(run.run_id)
    assert len(calls) == len(set(calls)) == len(rows) == 150
    decision = screen(rows, MODELS, experiment=run)
    assert decision.synthetic and len(decision.config_digest) == 64
    assert len(decision.comparisons) == 3
    assert decision.common_count == 50
    assert decision.selected is None
    assert decision.stop_reason == "insufficient_accuracy_gap"
    for dataset in ("mmlu", "gsm8k"):
        assert decision.models[0].by_dataset[dataset].common_count == 25
    with pytest.raises(ValueError):
        screen(rows, MODELS, experiment=run.model_copy(update={"run_id": "other"}))
    with pytest.raises(ValueError, match="Candidates"):
        screen(rows, [A, B], experiment=run)
    with pytest.raises(ValueError, match="region"):
        screen(rows, MODELS, experiment=run.model_copy(update={"region": "other"}))
