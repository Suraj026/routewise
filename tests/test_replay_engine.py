import pytest

from evals.replay import PolicyConfig, replay
from training.train import fit


def test_replay(training_rows, make_row):
    rows = []

    for i, (a, b) in enumerate(
        [
            (True, False),
            (False, True),
            (False, False),
        ],
        100,
    ):
        rows.append(make_row(i, a, split="validation"))

        rows.append(
            make_row(
                i,
                b,
                split="validation",
                model_id="strong",
                rate=2,
            )
        )

    missing = make_row(
        200,
        True,
        split="validation",
    )

    rows.append(missing)

    config = PolicyConfig(
        small=rows[0].attempt.model,
        strong=rows[1].attempt.model,
        pipeline=fit(training_rows),
        threshold=0.5,
        word_limit=0,
    )

    results = replay(rows, config)

    fixed = {r.name: r for r in results if r.name != "random"}

    random = [r for r in results if r.name == "random"]

    assert len(fixed) == 5
    assert len(random) == 100

    assert all(r.metrics.count == 3 for r in results)

    assert all(r.small_rate == fixed["ml"].small_rate for r in random)

    assert fixed["rule"].small_rate == 0

    assert fixed["small"].incorrect_rate == pytest.approx(1 / 3)

    assert fixed["strong"].wrong_strong == 1

    assert fixed["oracle"].metrics.accuracy == pytest.approx(2 / 3)

    assert fixed["oracle"].incorrect_rate == 0

    assert fixed["ml"].p95_ms == 100

    assert fixed["ml"].excluded == {missing.question.question_id: "missing"}

    with pytest.raises(ValueError, match="Duplicate"):
        replay(rows + [rows[0]], config)

    with pytest.raises(ValueError, match="validation"):
        replay(training_rows, config)
