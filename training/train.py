import warnings
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.schemas import ModelRef
from evals.contracts import ResponseRow
from evals.prompts import prompt_digest, render_prompt
from training.features import build_features

Pair = tuple[ModelRef, ModelRef]


def fit(
    rows: list[ResponseRow], seed: int = 42, *, small: ModelRef | None = None
) -> Pipeline:
    if not rows or any(row.question.split != "train" for row in rows):
        raise ValueError("Expected nonempty training data only")

    if len({row.attempt.run_id for row in rows}) != 1:
        raise ValueError("Expected a single training run")

    if small is None:
        small = ModelRef(provider="fixture", model_id="small")

    texts, labels = [], []
    ids = set()
    revisions = {}

    for row in rows:
        if row.attempt.model != small:
            continue

        correct = row.to_record()["is_correct"]

        if correct is None:
            continue

        q = row.question

        if q.question_id in ids:
            raise ValueError("Duplicate training question")

        text = render_prompt(q.question, q.choices, version="v2")

        if prompt_digest(text) != q.rendered_prompt_digest:
            raise ValueError("Training prompt mismatch")

        if revisions.setdefault(q.dataset, q.source_revision) != q.source_revision:
            raise ValueError("Mixed dataset revisions")

        ids.add(q.question_id)
        texts.append(text)
        labels.append(int(correct))

    if set(labels) != {0, 1}:
        raise ValueError("Training requires both correctness classes")

    pipeline = Pipeline(
        [
            ("features", build_features()),
            (
                "classifier",
                LogisticRegression(
                    solver="liblinear",
                    alpha=1.0,
                    l1_ratio=0.0,
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )

    with warnings.catch_warnings():
        # Preserve the approved solver on the locked sklearn version.
        warnings.filterwarnings(
            "ignore",
            message="The solver 'liblinear' was deprecated",
            category=FutureWarning,
        )
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(texts, labels)

    if not np.isfinite(pipeline.predict_proba(texts)).all():
        raise ValueError("Non-finite training probabilities")

    pipeline.training_metadata_ = {
        "small": small.model_dump(),
        "seed": seed,
        "run_id": rows[0].attempt.run_id,
        "template_version": "v2",
        "dataset_revisions": revisions,
        "training_count": len(ids),
        "training_ids_digest": sha256("\n".join(sorted(ids)).encode()).hexdigest(),
    }

    return pipeline


def save_router(path: Path, pipeline: Pipeline, *, pair: Pair) -> None:
    small, strong = pair
    metadata = pipeline.training_metadata_

    if small == strong or metadata["small"] != small.model_dump():
        raise ValueError("Model pair conflicts with training data")

    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "version": 1,
            "sklearn_version": sklearn.__version__,
            "pair": [model.model_dump() for model in pair],
            "metadata": metadata,
            "pipeline": pipeline,
        },
        path,
    )


def load_router(path: Path, *, expected_pair: Pair) -> Pipeline:
    bundle = joblib.load(path)

    if bundle["version"] != 1 or bundle["sklearn_version"] != sklearn.__version__:
        raise ValueError("Incompatible router version")

    if bundle["pair"] != [model.model_dump() for model in expected_pair]:
        raise ValueError("Router model pair mismatch")

    return bundle["pipeline"]
