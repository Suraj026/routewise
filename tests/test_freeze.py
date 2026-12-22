import json
from hashlib import sha256

import pytest

from evals import bedrock_study as study
from evals.replay import replay
from training.freeze import freeze, load_policy


@pytest.fixture
def sample(make_row, training_rows):
    validation = []
    for i in range(100, 110):
        validation.append(make_row(i, i != 101, split="validation"))
        validation.append(
            make_row(i, True, model_id="strong", rate=2, split="validation")
        )
    pair = tuple(r.attempt.model for r in validation[:2])
    run = study.experiment().model_copy(
        update={
            "run_id": "fixture-run",
            "models": pair,
            "synthetic": True,
            "source_revisions": {"gsm8k": "fixture-v1", "mmlu": "fixture-v1"},
            "endpoint_ids": {"fixture": "local"},
        }
    )
    return training_rows + validation, run


def test_frozen_validation(sample, tmp_path):
    rows, run = sample
    model = tmp_path / "router.joblib"
    dest = tmp_path / "validation"
    freeze(rows, run, model, dest)
    report = json.loads((dest / "report.json").read_text())
    digest = report["policy_sha256"]
    assert digest == sha256((dest / "policy.json").read_bytes()).hexdigest()
    policy = load_policy(model, dest, digest)
    assert policy.pipeline.training_metadata_["training_count"] == 20
    assert len(report["sweeps"]["ml"]["points"]) == 102
    assert set(report["strategies"]) == {
        "small",
        "strong",
        "random",
        "rule",
        "ml",
        "oracle",
    }
    assert report["random_seeds"] == list(range(42, 142))
    assert report["random_stddev"]["accuracy"] >= 0
    assert "What is" not in str(report)
    assert len((dest / "comparison.csv").read_text().splitlines()) == 7
    assert (dest / "curve.png").read_bytes().startswith(b"\x89PNG")
    results = replay(rows[20:], policy)
    for r in results:
        if r.seed is None:
            assert report["strategies"][r.name]["accuracy"] == r.metrics.accuracy
        else:
            assert r.small_rate == report["strategies"]["ml"]["small_rate"]

    # Reproducing the same experiment is safe. Changes must not overwrite it.
    freeze(rows, run, model, dest)
    with pytest.raises(ValueError, match="digest"):
        load_policy(model, dest, "0" * 64)
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_policy(model, dest, digest)
    with pytest.raises(ValueError, match="overwrite"):
        freeze(rows, run, model, dest)
    assert model.read_bytes() == b"changed"


@pytest.mark.parametrize("split", ["test", "pilot", "validation"])
def test_disjoint_development_only(sample, make_row, tmp_path, split):
    rows, run = sample
    rows.append(make_row(0, True, split=split))
    with pytest.raises(ValueError, match="split|overlap"):
        freeze(rows, run, tmp_path / "router.joblib", tmp_path / "validation")
    assert not list(tmp_path.iterdir())
