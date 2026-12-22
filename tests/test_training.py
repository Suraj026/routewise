import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from app.routing.policies import choose_small
from app.schemas import ModelRef
from training.train import fit, load_router, save_router

SMALL = ModelRef(
    provider="fixture",
    model_id="small",
)

STRONG = ModelRef(
    provider="fixture",
    model_id="strong",
)

PAIR = (SMALL, STRONG)


def test_fit_returns_pipeline(training_rows):
    pipeline = fit(training_rows, seed=42)

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.classes_) == [0, 1]


@pytest.mark.parametrize(
    "split",
    ["pilot", "validation", "test"],
)
def test_train_only(training_rows, make_row, split):
    rows = training_rows + [make_row(100, correct=True, split=split)]

    with pytest.raises(ValueError, match="train"):
        fit(rows, seed=42)


@pytest.mark.parametrize("correct", [True, False])
def test_reject_single_class(make_row, correct):
    rows = [make_row(i, correct=correct) for i in range(20)]

    with pytest.raises(ValueError, match="class"):
        fit(rows, seed=42)


def test_reject_empty_training_data():
    with pytest.raises(ValueError):
        fit([], seed=42)


def test_probability_range(training_rows):
    pipeline = fit(training_rows, seed=42)

    queries = [
        "What is 2 plus 2?",
        "Calculate the total distance travelled in three hours.",
    ]

    probabilities = pipeline.predict_proba(queries)

    assert probabilities.shape == (2, 2)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )


@pytest.mark.parametrize(
    "probability,threshold,expected",
    [
        (0.90, 0.70, True),
        (0.70, 0.70, True),
        (0.69, 0.70, False),
        (0.00, 0.00, True),
        (1.00, 1.00, True),
        (0.00, 1.00, False),
    ],
)
def test_threshold_logic(probability, threshold, expected):
    assert choose_small(probability, threshold) is expected


@pytest.mark.parametrize(
    "probability,threshold",
    [
        (-0.1, 0.7),
        (1.1, 0.7),
        (0.5, -0.1),
        (0.5, 1.1),
        (float("nan"), 0.7),
        (0.5, float("inf")),
    ],
)
def test_invalid_probability_or_threshold(probability, threshold):
    with pytest.raises(ValueError):
        choose_small(probability, threshold)


def test_training_reproducibility(training_rows):
    first = fit(training_rows, seed=42)
    second = fit(training_rows, seed=42)

    queries = [
        "What is 10 plus 5?",
        "Find the area of a rectangle.",
    ]

    np.testing.assert_allclose(
        first.predict_proba(queries),
        second.predict_proba(queries),
    )


def test_router_reload_parity(training_rows, tmp_path):
    pipeline = fit(training_rows, seed=42)

    path = tmp_path / "router.joblib"

    save_router(
        path,
        pipeline,
        pair=PAIR,
    )

    restored = load_router(
        path,
        expected_pair=PAIR,
    )

    queries = [
        "What is 15 plus 20?",
        "Calculate the average speed.",
    ]

    np.testing.assert_allclose(
        pipeline.predict_proba(queries),
        restored.predict_proba(queries),
    )


def test_reject_wrong_model_pair(training_rows, tmp_path):
    pipeline = fit(training_rows, seed=42)

    path = tmp_path / "router.joblib"

    save_router(path, pipeline, pair=PAIR)

    wrong_model = ModelRef(
        provider="fixture",
        model_id="different-model",
    )

    with pytest.raises(ValueError, match="pair"):
        load_router(
            path,
            expected_pair=(wrong_model, STRONG),
        )
