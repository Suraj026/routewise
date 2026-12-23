"""Offline checks for the evidence used by the final report."""

import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest

from evals.report import load_report_inputs

RESULTS = Path(__file__).resolve().parents[1] / "results"
POLICY = Path("validation/policy.json")
VALIDATION = Path("validation/report.json")
TEST = Path("heldout/report.json")
AWS = Path("aws-oregon-v1/summary.json")


@pytest.fixture
def study(tmp_path):
    # Mutate only disposable copies of the public summaries.
    for name in (POLICY, VALIDATION, TEST, AWS):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        copyfile(RESULTS / name, tmp_path / name)
    return tmp_path


def change(path, field, value):
    data = json.loads(path.read_bytes())
    target = data
    *parents, key = field.split(".")
    for parent in parents:
        target = target[parent]
    target[key] = value
    path.write_text(json.dumps(data))


@pytest.mark.parametrize(
    ("file", "field", "value"),
    [
        (VALIDATION, "synthetic", True),
        (TEST, "experiment.synthetic", True),
        (TEST, "synthetic", True),
        (AWS, "synthetic", True),
        (AWS, "environment", "fixture"),
        (AWS, "profile.mode", "fixture"),
        (AWS, "profile.models.small.provider", "fixture"),
    ],
)
def test_report_provenance(study, file, field, value):
    change(study / file, field, value)
    with pytest.raises(ValueError, match="provenance"):
        load_report_inputs(study)


def test_fixture_study_requires_explicit_opt_in_and_has_six_strategies(study):
    (study / AWS).unlink()
    for file, field in [
        (VALIDATION, "synthetic"),
        (POLICY, "experiment.synthetic"),
        (TEST, "experiment.synthetic"),
    ]:
        change(study / file, field, True)
    digest = sha256((study / POLICY).read_bytes()).hexdigest()
    for file in (VALIDATION, TEST):
        change(study / file, "policy_sha256", digest)
    change(study / TEST, "experiment.policy_digest", digest)

    with pytest.raises(ValueError, match="provenance"):
        load_report_inputs(study)
    report = load_report_inputs(study, synthetic=True)
    assert report.synthetic is True
    assert len(report.policy_table) == 6
    assert set(report.policy_table) == {
        "small",
        "strong",
        "random",
        "rule",
        "ml",
        "oracle",
    }


def test_incomplete_policy_table_is_rejected(study):
    data = json.loads((study / TEST).read_bytes())
    del data["strategies"]["random"]
    (study / TEST).write_text(json.dumps(data))
    with pytest.raises(ValueError, match="strategies"):
        load_report_inputs(study)


def test_missing_probes_are_unavailable_instead_of_zero(study):
    assert load_report_inputs(study).probes["aws"]["successful"] == 60
    (study / AWS).unlink()
    report = load_report_inputs(study)
    assert report.probes == {"local": "unavailable", "aws": "unavailable"}


def test_local_probe_must_use_the_frozen_policy(study):
    local = study / "local.json"
    copyfile(study / AWS, local)
    change(local, "environment", "local")
    change(local, "profile.mode", "local")
    # The compact AWS scorer has its own digest. Local serving uses policy.json.
    with pytest.raises(ValueError, match="policy"):
        load_report_inputs(study, local_probe=local)
    change(local, "profile.policy", sha256((study / POLICY).read_bytes()).hexdigest())
    assert (
        load_report_inputs(study, local_probe=local).probes["local"]["successful"] == 60
    )


def test_aws_probe_must_match_the_deployed_compact_scorer(study):
    change(study / AWS, "profile.policy", "0" * 64)
    with pytest.raises(ValueError, match="policy"):
        load_report_inputs(study)


def test_pending_collection_cannot_be_published(study):
    change(study / TEST, "collection.pending", 1)
    with pytest.raises(ValueError, match="incomplete"):
        load_report_inputs(study)


def test_only_validation_is_swept_and_test_point_stays_locked(study):
    before = {file: (study / file).read_bytes() for file in (VALIDATION, POLICY, TEST)}
    report = load_report_inputs(study)
    sweeps = json.loads(before[VALIDATION])["sweeps"]
    assert report.validation_sweeps == {
        name: sweeps[name]["points"] for name in ("ml", "rule")
    }
    assert report.test_point["cutoff"] == 0.75
    assert report.test_point["metrics"] == report.policy_table["ml"]
    assert report.test_point["metrics"]["accuracy"] == pytest.approx(104 / 120)
    assert report.policy_table["strong"]["accuracy"] == pytest.approx(111 / 120)
    assert report.policy_table["ml"]["total_cost"] == "0.00857070"
    assert all((study / file).read_bytes() == data for file, data in before.items())


@pytest.mark.parametrize(
    ("file", "field", "value"),
    [
        (VALIDATION, "split", "test"),
        (VALIDATION, "policy_sha256", "0" * 64),
        (VALIDATION, "sweeps.ml.best.cutoff", 0.5),
        (POLICY, "threshold", 0.5),
        (TEST, "split", "validation"),
        (TEST, "threshold", 0.5),
        (TEST, "word_limit", 100),
        (TEST, "experiment.policy_digest", "0" * 64),
        (TEST, "experiment.manifest_digest", "0" * 64),
        (TEST, "sweeps", {"ml": {"points": []}}),
    ],
)
def test_rejects_different_study_or_retuned_test(study, file, field, value):
    change(study / file, field, value)
    with pytest.raises(ValueError, match="split|policy|experiment|sweep"):
        load_report_inputs(study)
