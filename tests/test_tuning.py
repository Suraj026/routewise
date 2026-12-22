from unittest.mock import Mock

import numpy as np
import pytest

from evals.prompts import prompt_digest, render_prompt
from evals.replay import PolicyConfig, replay
from evals.tuning import tune
from training.train import fit


@pytest.fixture
def case(training_rows, make_row):
    rows = []
    for i in range(100, 120):
        rows.append(make_row(i, i < 118, split="validation"))
        rows.append(make_row(i, True, split="validation", model_id="strong", rate=2))

    pipeline = fit(training_rows)
    p = np.array([0.8] * 19 + [0.2])
    pipeline.predict_proba = Mock(return_value=np.column_stack([1 - p, p]))
    policy = PolicyConfig(
        rows[0].attempt.model, rows[1].attempt.model, pipeline, None, 0
    )
    return rows, policy


def test_tune(case):
    rows, policy = case
    tuned, ml, rule = tune(rows, policy)
    policy.pipeline.predict_proba.assert_called_once()
    assert len(ml.points) == 102
    assert tuned.threshold == 0.21
    assert ml.best.metrics.quality_retention == 0.95
    assert ml.best.small_count == 19
    assert ml.saves and not rule.saves
    assert tuned.word_limit == 0
    assert rule.alternative.metrics.quality_retention == 0.9
    result = next(r for r in replay(rows, tuned) if r.name == "ml")
    assert result.metrics == ml.best.metrics


def test_always_strong_endpoint(case):
    rows, policy = case
    policy.pipeline.predict_proba.return_value = np.tile([0.0, 1.0], (20, 1))
    tuned, ml, _ = tune(rows, policy)
    assert tuned.threshold is None
    assert not ml.saves
    assert ml.alternative.metrics.quality_retention == 0.9


@pytest.mark.parametrize("split", ["train", "pilot", "test"])
def test_reject_non_validation_split(case, make_row, split):
    _, policy = case
    with pytest.raises(ValueError, match="validation"):
        tune([make_row(200, True, split=split)], policy)
    policy.pipeline.predict_proba.assert_not_called()


def test_zero_strong_accuracy(case, make_row):
    rows, policy = case
    for i in range(20):
        rows[2 * i + 1] = make_row(
            100 + i, False, split="validation", model_id="strong"
        )
    with pytest.raises(ValueError, match="no correct"):
        tune(rows, policy)


def test_equal_cost_prefers_accuracy_then_fewer_small_routes(case, make_row):
    rows, policy = case
    for i in range(20):
        rows[2 * i] = make_row(100 + i, i != 19, split="validation", rate=2)

    tuned, ml, rule = tune(rows, policy)

    # Thresholds 0.21 and 0.81 have equal cost and accuracy.
    # The latter uses zero small routes and is the first such threshold.
    assert tuned.threshold == 0.81
    assert ml.best.small_count == 0
    assert not ml.saves and ml.alternative is None
    assert not rule.saves and rule.alternative is None


def test_rule_cutoff_uses_full_prompt(case):

    rows, policy = case
    for i in (18, 19):
        for slot in (0, 1):
            index = 2 * i + slot
            row = rows[index]
            stem = row.question.question + " Explain the calculation."
            prompt = render_prompt(stem, None, version="v2")
            question = row.question.model_copy(
                update={
                    "question": stem,
                    "content_digest": prompt_digest(stem),
                    "rendered_prompt_digest": prompt_digest(prompt),
                }
            )
            rows[index] = row.model_copy(update={"question": question})

    tuned, _, rule = tune(rows, policy)
    short = render_prompt(rows[0].question.question, None, version="v2")
    assert tuned.word_limit == len(short.split())
    assert [p.small_count for p in rule.points] == [0, 18, 20]
    assert rule.saves
    result = next(r for r in replay(rows, tuned) if r.name == "rule")
    assert result.metrics == rule.best.metrics
