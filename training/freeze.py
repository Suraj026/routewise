import csv
import json
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import TemporaryDirectory

import numpy as np

from app.schemas import ModelRef
from evals import bedrock_study as study
from evals.contracts import Experiment, ResponseRow
from evals.replay import PolicyConfig, prepare, replay
from evals.store import read_matrix
from evals.tuning import tune
from training.curve import plot_curve
from training.train import fit, load_router, save_router


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(
        json.dumps(data, default=str, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_comparison(path, strategies):
    fields = [
        "strategy",
        "count",
        "accuracy",
        "quality_retention",
        "total_cost",
        "cost_reduction",
        "cost_per_correct",
        "small_rate",
        "incorrect_rate",
        "mean_ms",
        "p95_ms",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        for name in ("small", "strong", "random", "rule", "ml", "oracle"):
            writer.writerow({"strategy": name, **strategies[name]})


def load_policy(model: Path, directory: Path, expected_digest: str) -> PolicyConfig:
    """Use a trusted policy digest and local bundle. Verify before deserialization."""
    path = directory / "policy.json"
    if digest(path) != expected_digest:
        raise ValueError("Policy digest mismatch")
    meta = json.loads(path.read_bytes())
    if digest(model) != meta["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    pair = tuple(ModelRef.model_validate(m) for m in meta["models"])
    pipeline = load_router(model, expected_pair=pair)
    return PolicyConfig(
        *pair,
        pipeline,
        meta["threshold"],
        meta["word_limit"],
        seed=meta["seed"],
        version=meta["template_version"],
    )


def summarize_strategies(results):
    """Report one row per strategy, with population spread across random seeds."""
    fixed = {r.name: r for r in results if r.seed is None}
    random = [r for r in results if r.seed is not None]

    def values(r):
        return {
            **asdict(r.metrics),
            "small_rate": r.small_rate,
            "incorrect_rate": r.incorrect_rate,
            "wrong_small": r.wrong_small,
            "wrong_strong": r.wrong_strong,
            "mean_ms": r.mean_ms,
            "p95_ms": r.p95_ms,
        }

    strategies = {name: values(r) for name, r in fixed.items()}
    trials = [values(r) for r in random]
    mean, spread = {"undefined": {}}, {}
    for key in trials[0]:
        if key == "undefined":
            continue
        column = [trial[key] for trial in trials]
        # Never average away a missing denominator.
        if None in column:
            mean[key] = spread[key] = None
            mean["undefined"][key] = "Undefined in at least one random replicate"
        else:
            mean[key] = fmean(column)
            spread[key] = pstdev(column)
    strategies["random"] = mean
    return {
        "strategies": strategies,
        "random_seeds": [r.seed for r in random],
        "random_stddev": spread,
    }


def freeze(rows: list[ResponseRow], run: Experiment, model: Path, dest: Path):
    """Fit once on training labels, select on validation and verify the saved model."""
    if {r.question.split for r in rows} != {"train", "validation"}:
        raise ValueError("Expected only train and validation splits")
    if any(
        r.attempt.run_id != run.run_id or r.attempt.model not in run.models
        for r in rows
    ):
        raise ValueError("Unexpected run or model")
    train = [r for r in rows if r.question.split == "train"]
    validation = [r for r in rows if r.question.split == "validation"]
    for field in ("question_id", "content_digest"):
        seen = {getattr(r.question, field) for r in train}
        if any(getattr(r.question, field) in seen for r in validation):
            raise ValueError("Training and validation overlap")

    small, strong = run.models
    pipeline = fit(train, seed=run.seed, small=small)
    initial = PolicyConfig(
        small, strong, pipeline, None, 0, run.seed, run.template_version
    )
    policy, ml, rule = tune(validation, initial)
    pairs, excluded, texts, probabilities = prepare(validation, policy)
    metadata = {
        **pipeline.training_metadata_,
        "features": [
            "word_unigram_tfidf_l2",
            "standardized_characters",
            "standardized_words",
        ],
        "classes": pipeline.classes_.tolist(),
        "classifier": pipeline.named_steps["classifier"].get_params(),
        "dependencies": {
            pkg: version(pkg) for pkg in ("scikit-learn", "joblib", "numpy", "scipy")
        },
        "experiment": run.model_dump(mode="json"),
        "validation_ids_digest": sha256("\n".join(pairs).encode()).hexdigest(),
        "validation_count": len(pairs),
        "threshold": policy.threshold,
        "word_limit": policy.word_limit,
        "models": [m.model_dump() for m in run.models],
        "policy_version": 1,
    }
    # Stage the files so a validation error cannot publish a partial decision.
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        bundle = stage / "router.joblib"
        save_router(bundle, pipeline, pair=run.models)
        metadata["model_sha256"] = digest(bundle)
        write_json(stage / "policy.json", metadata)
        policy_digest = digest(stage / "policy.json")
        restored = load_policy(bundle, stage, policy_digest)
        if not np.array_equal(
            probabilities, restored.pipeline.predict_proba(texts)[:, 1]
        ):
            raise ValueError("Router predictions changed after reload")
        results = replay(validation, restored)
        by_name = {r.name: r for r in results}
        if (
            by_name["ml"].metrics != ml.best.metrics
            or by_name["rule"].metrics != rule.best.metrics
        ):
            raise ValueError("Replay differs from the validation sweep")

        report = {
            "run_id": run.run_id,
            "split": "validation",
            "synthetic": run.synthetic,
            "policy_sha256": policy_digest,
            "excluded": excluded,
            "sweeps": {"ml": asdict(ml), "rule": asdict(rule)},
            **summarize_strategies(results),
        }
        write_json(stage / "report.json", report)
        write_comparison(stage / "comparison.csv", report["strategies"])
        plot_curve(ml, rule, stage / "curve.png")
        outputs = {bundle: model}
        for name in ("report.json", "comparison.csv", "curve.png", "policy.json"):
            outputs[stage / name] = dest / name
        for source, target in outputs.items():
            if target.exists() and digest(source) != digest(target):
                raise ValueError(f"Refusing to overwrite different output at {target}")
        for source, target in outputs.items():
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(source.read_bytes())
    return report


def main():
    current = study.experiment()
    saved, _ = study.snapshot(current)
    study.report(current, study.questions(current))
    # Preserve the recorded collection revision as training provenance.
    if (
        saved.model_copy(update={"software_revision": current.software_revision})
        != current
    ):
        raise ValueError("Collection settings differ from the locked study")
    model = Path("artifacts") / saved.run_id / "router.joblib"
    dest = Path("results/validation")
    report = freeze(read_matrix(saved.run_id), saved, model, dest)
    print(f"Frozen model at {model} and validation results in {dest}")
    print("Policy SHA-256", report["policy_sha256"])
    for name, result in report["strategies"].items():
        print(
            name,
            "accuracy",
            result["accuracy"],
            "cost reduction",
            result["cost_reduction"],
        )


if __name__ == "__main__":
    main()
