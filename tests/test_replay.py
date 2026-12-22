from decimal import Decimal

import pytest

from evals.metrics import summarize
from evals.replay import oracle_small, random_routes


def test_random_routing_reproducible():
    ids = [f"q-{i}" for i in range(100)]

    first = random_routes(
        ids,
        small_count=40,
        seed=42,
    )

    second = random_routes(
        ids,
        small_count=40,
        seed=42,
    )

    assert first == second
    assert len(first) == 40
    assert len(set(first)) == 40
    assert set(first).issubset(ids)


def test_random_routing_different_seeds():
    ids = [f"q-{i}" for i in range(100)]

    first = random_routes(ids, small_count=40, seed=42)
    second = random_routes(ids, small_count=40, seed=43)

    assert set(first) != set(second)


def test_random_routing_100_replicates():
    ids = [f"q-{i}" for i in range(100)]

    for seed in range(42, 142):
        selected = random_routes(
            ids,
            small_count=35,
            seed=seed,
        )

        assert len(selected) == 35
        assert len(set(selected)) == 35
        assert set(selected).issubset(ids)


@pytest.mark.parametrize("count", [0, 100])
def test_random_routing_endpoints(count):
    ids = [f"q-{i}" for i in range(100)]

    selected = random_routes(
        ids,
        small_count=count,
        seed=42,
    )

    assert len(selected) == count


@pytest.mark.parametrize("count", [-1, 101])
def test_invalid_random_count(count):
    ids = [f"q-{i}" for i in range(100)]

    with pytest.raises(ValueError):
        random_routes(
            ids,
            small_count=count,
            seed=42,
        )


@pytest.mark.parametrize(
    "small_correct,strong_correct,small_rate,strong_rate,expected",
    [
        (True, False, 1, 3, True),
        (False, True, 1, 3, False),
        (True, True, 1, 3, True),
        (False, False, 1, 3, True),
        (True, True, 3, 1, False),
        (False, False, 3, 1, False),
        (True, True, 2, 2, True),
        (False, False, 2, 2, True),
        (True, False, 3, 1, True),
    ],
)
def test_oracle_routing(
    make_row,
    small_correct,
    strong_correct,
    small_rate,
    strong_rate,
    expected,
):
    small = make_row(
        1,
        correct=small_correct,
        model_id="small",
        rate=small_rate,
    )

    strong = make_row(
        1,
        correct=strong_correct,
        model_id="strong",
        rate=strong_rate,
    )

    assert oracle_small(small, strong) is expected


def test_quality_retention(make_row):
    selected = [make_row(i, correct=i < 19, rate=1) for i in range(20)]

    strong = [
        make_row(
            i,
            correct=True,
            model_id="strong",
            rate=2,
        )
        for i in range(20)
    ]

    metrics = summarize(selected, strong)

    assert metrics.accuracy == pytest.approx(0.95)
    assert metrics.quality_retention == pytest.approx(0.95)
    assert metrics.cost_reduction == Decimal("0.5")


def test_cost_per_correct_answer(make_row):
    selected = [make_row(i, correct=i < 10, rate=1) for i in range(20)]

    strong = [
        make_row(
            i,
            correct=True,
            model_id="strong",
            rate=2,
        )
        for i in range(20)
    ]

    metrics = summarize(selected, strong)

    assert metrics.total_cost == Decimal("0.002")
    assert metrics.cost_per_correct == Decimal("0.0002")


def test_zero_correct_answers(make_row):
    selected = [make_row(i, correct=False) for i in range(10)]

    strong = [
        make_row(
            i,
            correct=False,
            model_id="strong",
        )
        for i in range(10)
    ]

    metrics = summarize(selected, strong)

    assert metrics.accuracy == 0.0
    assert metrics.quality_retention is None
    assert metrics.cost_per_correct is None


def test_zero_strong_cost(make_row):
    selected = [make_row(i, correct=True, rate=1) for i in range(10)]

    strong = [
        make_row(
            i,
            correct=True,
            model_id="strong",
            rate=0,
        )
        for i in range(10)
    ]

    metrics = summarize(selected, strong)

    assert metrics.cost_reduction is None


def test_mismatched_question_ids(make_row):
    selected = [
        make_row(1, correct=True),
        make_row(2, correct=True),
    ]

    strong = [
        make_row(1, correct=True, model_id="strong"),
        make_row(3, correct=True, model_id="strong"),
    ]

    with pytest.raises(ValueError, match="question"):
        summarize(selected, strong)
