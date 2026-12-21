from datetime import datetime
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.providers.pricing import get_price, load_prices
from app.schemas import Generation, ModelRef, ProviderFailure, Usage
from evals.contracts import Attempt, Experiment, Question, ResponseRow


@pytest.fixture
def row():
    return {
        "dataset": "mmlu",
        "source_config": "all",
        "source_revision": "rev1",
        "source_split": "validation",
        "source_index": 7,
        "split": "pilot",
        "subject": "math",
        "question": "  What is 2 + 2?  ",
        "choices": ("3", "4", "5", "6"),
        "ground_truth": "B",
        "content_digest": "a" * 64,
        "rendered_prompt_digest": "b" * 64,
    }


def test_question_identity(row):
    q = Question(**row)

    assert q.question_id == "cais/mmlu/all/rev1/validation/7"
    assert q.question == row["question"]
    assert Question(**(row | {"split": "train"})).question_id == q.question_id
    assert Question.model_validate_json(q.model_dump_json(round_trip=True)) == q


@pytest.mark.parametrize(
    "change",
    [
        {"source_split": "test"},
        {"split": "test"},
        {"source_index": -1},
        {"question": " "},
        {"choices": ("A", "B")},
        {"choices": None},
        {"ground_truth": "E"},
        {"content_digest": "bad"},
    ],
)
def test_invalid_question(row, change):
    with pytest.raises(ValidationError):
        Question(**(row | change))


def test_gsm8k_question(row):
    row.update(
        dataset="gsm8k",
        source_config="main",
        source_split="train",
        subject=None,
        choices=None,
        ground_truth="4",
    )

    assert Question(**row).question_id == "openai/gsm8k/main/rev1/train/7"

    with pytest.raises(ValidationError, match="normalized"):
        Question(**(row | {"ground_truth": "4.00"}))

    with pytest.raises(ValidationError, match="choices"):
        Question(**(row | {"choices": ("3", "4", "5", "6")}))


@pytest.fixture
def run():
    return {
        "run_id": "pilot-01",
        "source_revisions": {"mmlu": "rev1", "gsm8k": "rev2"},
        "manifest_digest": "a" * 64,
        "models": (
            {"provider": "fixture", "model_id": "small"},
            {"provider": "fixture", "model_id": "strong"},
        ),
        "endpoint_ids": {"fixture": "local"},
        "region": "us-east-1",
        "service_tier": "standard",
        "temperature": 0.0,
        "max_tokens": {"mmlu": 1024, "gsm8k": 1024},
        "template_version": "v1",
        "extractor_version": "v1",
        "price_snapshot_id": "fixture-v1",
        "software_revision": "test-revision",
        "synthetic": True,
    }


def test_experiment(run):
    experiment = Experiment(**run)

    assert experiment.seed == 42
    assert Experiment.model_validate_json(experiment.model_dump_json()) == experiment


@pytest.mark.parametrize(
    "change",
    [
        {"synthetic": False},
        {"endpoint_ids": {}},
        {"endpoint_ids": {"fixture": "https://example.com"}},
        {"source_revisions": {"gsm8k": "rev2"}},
        {"max_tokens": {"mmlu": 1025, "gsm8k": 10}},
        {"api_key": "unexpected"},
    ],
)
def test_invalid_run(run, change):
    with pytest.raises(ValidationError):
        Experiment(**(run | change))


def test_duplicate_models(run):
    run["models"] = (run["models"][0],) * 2

    with pytest.raises(ValidationError, match="Duplicate"):
        Experiment(**run)


@pytest.fixture
def dispatch(row):
    model = ModelRef(provider="fixture", model_id="small")
    path = Path(__file__).resolve().parents[1] / "config" / "pricing.example.json"

    return {
        "run_id": "pilot-01",
        "question_id": Question(**row).question_id,
        "model": model,
        "attempt_number": 1,
        "request_id": "req-1",
        "started_at": datetime.fromisoformat("2026-01-01T12:00:00+05:30"),
        "price": get_price(load_prices(path), model, "us-east-1", "standard"),
    }


@pytest.mark.parametrize("interrupted", [False, True])
def test_unresolved_attempt(row, dispatch, interrupted):
    attempt = Attempt(**dispatch, interrupted=interrupted)

    assert attempt.request_status == ("unknown" if interrupted else "in_flight")
    assert attempt.started_at.isoformat() == "2026-01-01T06:30:00+00:00"
    assert attempt.estimated_cost is None

    with pytest.raises(ValidationError, match="unresolved"):
        ResponseRow(question=Question(**row), attempt=attempt)


@pytest.mark.parametrize(
    ("text", "finish", "status", "answer", "correct"),
    [
        ("Answer: B", "stop", "parsed", "B", True),
        ("Answer: A", "stop", "parsed", "A", False),
        ("A or B", "stop", "malformed", None, False),
        ("I can't answer.", "stop", "malformed", None, False),
        ("Answer: B", "length", "truncated", None, False),
    ],
)
def test_matrix_success(row, dispatch, text, finish, status, answer, correct):
    result = Generation(
        model=dispatch["model"],
        request_id="req-1",
        text=text,
        finish_reason=finish,
        usage=Usage(input_tokens=300, output_tokens=200),
        latency_ms=20,
    )

    attempt = Attempt(**dispatch, result=result)

    response = ResponseRow(
        question=Question(**row),
        attempt=attempt,
    )

    record = response.to_record()

    assert record["request_status"] == "success"
    assert record["parse_status"] == status
    assert record["extracted_answer"] == answer
    assert record["is_correct"] is correct
    assert record["estimated_cost"] == Decimal("0.0007")

    saved = response.model_dump_json(round_trip=True)

    assert ResponseRow.model_validate_json(saved).to_record() == record


@pytest.mark.parametrize("category", ["timeout", "rate_limit", "refusal", "policy"])
def test_matrix_failure(row, dispatch, category):
    failure = ProviderFailure(
        model=dispatch["model"],
        category=category,
        latency_ms=25,
    )

    attempt = Attempt(**dispatch, result=failure)

    record = ResponseRow(
        question=Question(**row),
        attempt=attempt,
    ).to_record()

    assert record["request_status"] == "failed"
    assert record["error_category"] == category
    assert record["parse_status"] == "not_scored"
    assert record["is_correct"] is None
    assert record["estimated_cost"] is None


def test_mismatched_question(row, dispatch):
    failure = ProviderFailure(
        model=dispatch["model"],
        category="timeout",
        latency_ms=1,
    )

    with pytest.raises(ValidationError, match="Question ID"):
        ResponseRow(
            question=Question(**(row | {"source_index": 99})),
            attempt=Attempt(**dispatch, result=failure),
        )


def test_invalid_attempt(dispatch):
    other = ModelRef(provider="fixture", model_id="strong")

    result = Generation(
        model=dispatch["model"],
        request_id="req-1",
        text="B",
        finish_reason="stop",
        latency_ms=3,
    )

    for change in [
        {"model": other},
        {"model": other, "price": None},
        {"interrupted": True},
        {"request_id": "req-2"},
        {"attempt_number": 0},
        {"started_at": datetime(2026, 1, 1)},
    ]:
        with pytest.raises(ValidationError):
            Attempt(**(dispatch | change), result=result)

    result.estimated_cost_usd = Decimal("0.01")

    with pytest.raises(ValidationError, match="Cost"):
        Attempt(**dispatch, result=result)


def test_gsm8k_retry(row, dispatch):
    question = Question(
        **(
            row
            | {
                "dataset": "gsm8k",
                "source_config": "main",
                "source_split": "train",
                "subject": None,
                "choices": None,
                "ground_truth": "4",
            }
        )
    )

    dispatch.update(
        question_id=question.question_id,
        attempt_number=2,
        request_id="req-2",
    )

    result = Generation(
        model=dispatch["model"],
        request_id="req-2",
        text="#### 4.00",
        finish_reason="stop",
        latency_ms=17,
    )

    attempt = Attempt(**dispatch, result=result)

    record = ResponseRow(
        question=question,
        attempt=attempt,
    ).to_record()

    assert record["attempt_count"] == 2
    assert record["is_correct"] is True
    assert record["estimated_cost"] is None
