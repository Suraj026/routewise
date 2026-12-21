import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.providers.pricing import load_prices
from app.schemas import Generation, ModelRef, ProviderFailure, Usage
from evals.contracts import Experiment, Question
from evals.prompts import prompt_digest, render_prompt
from evals.store import (
    BudgetExceeded,
    RetryDeferred,
    RunStore,
    UnresolvedAttempt,
    read_matrix,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SMALL = ModelRef(provider="fixture", model_id="small")
STRONG = ModelRef(provider="fixture", model_id="strong")
LIMIT = Decimal("0.001")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def prices():
    return load_prices(
        Path(__file__).resolve().parents[1] / "config/pricing.example.json"
    )


@pytest.fixture
def run():
    return Experiment(
        run_id="pilot-01",
        models=(SMALL, STRONG),
        synthetic=True,
        source_revisions={"mmlu": "rev1", "gsm8k": "rev2"},
        manifest_digest="a" * 64,
        endpoint_ids={"fixture": "local"},
        region="us-east-1",
        service_tier="standard",
        temperature=0.0,
        max_tokens={"mmlu": 100, "gsm8k": 100},
        template_version="v1",
        extractor_version="v1",
        price_snapshot_id="fixture-v1",
        software_revision="test",
    )


@pytest.fixture
def question():
    return Question(
        dataset="gsm8k",
        source_config="main",
        source_revision="rev2",
        source_split="train",
        source_index=7,
        split="pilot",
        question="2+2?",
        ground_truth="4",
        content_digest="a" * 64,
        rendered_prompt_digest=prompt_digest(render_prompt("2+2?", None)),
    )


@pytest.fixture
def store(run, prices):
    return RunStore(run, prices, budget_usd=LIMIT)


def start(store, question, request_id="r1", model=SMALL, now=NOW):
    return store.reserve(
        question, model, input_tokens=100, request_id=request_id, now=now
    )


def answer(attempt, text="#### 4"):
    return Generation(
        model=attempt.model,
        request_id=attempt.request_id,
        text=text,
        finish_reason="stop",
        latency_ms=15,
        usage=Usage(input_tokens=100, output_tokens=10),
    )


def failure(category="timeout"):
    return ProviderFailure(model=SMALL, category=category, latency_ms=20)


def test_resume_after_dispatch(store, run, prices, question):
    provider = Mock()
    attempt = start(store, question)
    provider(attempt.request_id)
    assert store.history()[0].request_status == "in_flight"
    assert store.committed_usd() == Decimal("0.0003")

    restarted = RunStore(run, prices, budget_usd=LIMIT)
    assert restarted.history()[0].request_status == "unknown"
    with pytest.raises(ValueError, match="fresh"):
        restarted.release_unsent(restarted.history()[0])
    restarted.release_unsent(attempt)
    assert restarted.history()[0].request_status == "unknown"
    assert read_matrix(run.run_id) == []
    with pytest.raises(UnresolvedAttempt, match="r1"):
        retry = start(restarted, question, "r2")
        provider(retry.request_id)
    assert provider.call_count == 1
    assert restarted.committed_usd() == Decimal("0.0003")
    # Reconcile a recovered response without making another request.
    restarted.finish("r1", answer(attempt))
    assert read_matrix(run.run_id)[0].to_record()["is_correct"] is True
    assert restarted.committed_usd() == Decimal("0.00012")


@pytest.mark.parametrize(
    "text,correct", [("#### 4", True), ("#### 9", False), ("bad", False)]
)
def test_completed_cell_skipped_after_restart(
    store, run, prices, question, text, correct
):
    result = answer(start(store, question), text)
    saved = store.finish("r1", result)
    restarted = RunStore(run, prices, budget_usd=LIMIT)
    assert restarted.finish("r1", result) == saved
    assert start(restarted, question, "r2") is None
    assert len(restarted.history()) == 1
    with pytest.raises(ValueError, match="conflict"):
        restarted.finish("r1", failure())
    rows = read_matrix(run.run_id)
    assert len(rows) == 1
    assert rows[0].to_record()["is_correct"] is correct


def test_retry_wait_and_original_cap_survive_restart(store, run, prices, question):
    later = NOW + timedelta(seconds=10)
    start(store, question)
    store.finish("r1", failure("rate_limit"), retry_at=later)
    assert read_matrix(run.run_id) == []
    restarted = RunStore(run, prices, budget_usd=LIMIT)
    with pytest.raises(RetryDeferred) as exc:
        start(restarted, question, "early")
    assert exc.value.retry_at == later
    for i in (2, 3):
        current = NOW + timedelta(seconds=10 * (i - 1))
        attempt = start(restarted, question, f"r{i}", now=current)
        assert attempt.attempt_number == i
        restarted.finish(
            attempt.request_id, failure(), retry_at=current + timedelta(seconds=10)
        )
    assert start(restarted, question, "r4", now=NOW + timedelta(minutes=1)) is None
    assert len(restarted.history()) == 3
    assert restarted.committed_usd() == Decimal("0.0009")
    rows = read_matrix(run.run_id)
    assert len(rows) == 1
    assert rows[0].attempt.attempt_number == 3
    assert rows[0].to_record()["is_correct"] is None


def test_non_retryable_failure_terminal(store, question, run):
    start(store, question)
    store.finish("r1", failure("auth"), retry_at=NOW)
    assert start(store, question, "r2") is None
    assert read_matrix(run.run_id)[0].to_record()["error_category"] == "auth"


def test_budget_boundary_includes_unknown_usage_and_all_models(run, prices, question):
    budget = Decimal("0.0012")
    store = RunStore(run, prices, budget_usd=budget)
    first = start(store, question)
    store.finish("r1", answer(first).model_copy(update={"usage": Usage()}))
    assert store.committed_usd() == Decimal("0.0003")
    assert read_matrix(run.run_id)[0].attempt.estimated_cost is None
    strong = start(store, question, "r2", STRONG)
    assert store.committed_usd() == budget
    other = question.model_copy(update={"source_index": 8})
    with pytest.raises(BudgetExceeded):
        start(store, other, "r3")
    assert len(store.history()) == 2
    store.finish("r2", answer(strong))
    assert store.committed_usd() == Decimal("0.00066")
    assert start(store, other, "r3").attempt_number == 1
    assert len(read_matrix(run.run_id)) == 2


@pytest.mark.parametrize("value", ["-1", "NaN", "Infinity"])
def test_invalid_budget(run, prices, value):
    with pytest.raises(ValueError, match="budget"):
        RunStore(run, prices, budget_usd=Decimal(value))


def test_reject_changed_experiment_or_budget(store, run, prices):
    for change in ({"manifest_digest": "b" * 64}, {"temperature": 0.5}):
        with pytest.raises(ValueError, match="mismatch"):
            RunStore(run.model_copy(update=change), prices, budget_usd=LIMIT)
    with pytest.raises(ValueError, match="mismatch"):
        RunStore(run, prices, budget_usd=Decimal(1))
    next(iter(prices.values())).input_usd_per_million = Decimal(999)
    with pytest.raises(ValueError, match="mismatch"):
        RunStore(run, prices, budget_usd=LIMIT)


def test_invalid_dispatches(store, question):
    with pytest.raises(ValueError, match="model"):
        start(store, question, model=ModelRef(provider="fixture", model_id="unknown"))
    with pytest.raises(ValueError, match="input"):
        store.reserve(question, SMALL, request_id="x", input_tokens=None)
    with pytest.raises(ValueError, match="revision"):
        start(store, question.model_copy(update={"source_revision": "wrong"}))
    with pytest.raises(ValueError, match="timestamp"):
        start(store, question, now=NOW.replace(tzinfo=None))
    assert store.history() == []


def test_changed_question_or_duplicate_request(store, question):
    start(store, question)
    with pytest.raises(ValueError, match="question"):
        start(store, question.model_copy(update={"ground_truth": "3"}), "r2")
    with pytest.raises(ValueError, match="request"):
        start(store, question.model_copy(update={"source_index": 9}))
    assert len(store.history()) == 1


def test_missing_and_mismatched_results(store, question):
    with pytest.raises(KeyError):
        store.finish("missing", failure())
    first = start(store, question)
    with pytest.raises(ValueError, match="Request ID"):
        store.finish("r1", answer(first).model_copy(update={"request_id": "wrong"}))
    assert store.history() == [first]


def test_missing_response_cannot_become_terminal(store, run, question):
    first = start(store, question)
    with pytest.raises(TypeError, match="result"):
        store.finish(first.request_id, None)
    assert store.history() == [first]
    assert read_matrix(run.run_id) == []


def test_reservations_keep_original_rates(store, question):
    attempt = start(store, question)
    attempt.price.output_usd_per_million = Decimal(0)
    start(store, question.model_copy(update={"source_index": 8}), "r2")
    assert store.committed_usd() == Decimal("0.0006")


def test_retry_success_charges_both_attempts_but_scores_once(store, run, question):
    start(store, question)
    timeout = failure().model_copy(
        update={"usage": Usage(input_tokens=100, output_tokens=0)}
    )
    store.finish("r1", timeout, retry_at=NOW + timedelta(seconds=3))
    retry = start(store, question, "r2", now=NOW + timedelta(seconds=3))
    store.finish("r2", answer(retry))
    assert store.committed_usd() == Decimal("0.00022")
    rows = read_matrix(run.run_id)
    assert len(rows) == 1
    assert rows[0].attempt.request_id == "r2"
    assert rows[0].to_record()["estimated_cost"] == Decimal("0.00012")


def test_terminal_write_failure_rolls_back(store, run, question):
    first = start(store, question)
    db = sqlite3.connect(store.path)
    db.execute("""CREATE TRIGGER fail_write BEFORE INSERT ON terminals
                  BEGIN SELECT RAISE(ABORT, 'forced failure'); END""")
    db.close()
    with pytest.raises(sqlite3.IntegrityError, match="forced failure"):
        store.finish("r1", answer(first))
    assert store.history() == [first]
    assert store.committed_usd() == Decimal("0.0003")
    assert read_matrix(run.run_id) == []


def test_read_missing_run_never_creates_database():
    with pytest.raises(FileNotFoundError):
        read_matrix("missing")
    with pytest.raises(ValueError):
        read_matrix("../escape")
    assert not Path("data").exists()
