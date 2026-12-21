import pytest
from pydantic import ValidationError

from evals.contracts import Experiment, Question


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
