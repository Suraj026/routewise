"""Read frozen benchmark summaries without training or contacting providers."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from app.routing.artifacts import POLICY_DIGEST

# SHA-256 of config/policy.json from the Oregon v1 Lambda ZIP.
# Its source_policy_sha256 refers to the original local POLICY_DIGEST.
AWS_POLICY_DIGEST = "523a45f81bdd958cfb71cf5cfc29f0ecb45f3cf56d7fc4d91e16b56ff82fd89e"


@dataclass(frozen=True)
class ReportInputs:
    synthetic: bool
    policy_table: dict
    validation_sweeps: dict
    test_point: dict
    probes: dict


def _probe(path: Path | None, environment: str, models: dict, synthetic: bool):
    if path is None or not path.exists():
        return "unavailable"
    summary = json.loads(path.read_bytes())
    profile = summary["profile"]
    if (
        synthetic
        or summary.get("synthetic", False) is not False
        or profile.get("synthetic", False) is not False
        or summary.get("environment") != environment
        or profile.get("mode") != environment
        or profile.get("models") != models
    ):
        raise ValueError(f"Invalid {environment} probe provenance")
    expected = AWS_POLICY_DIGEST if environment == "aws" else POLICY_DIGEST
    if profile.get("policy") != expected:
        raise ValueError(f"Unexpected {environment} probe policy")
    return summary


def load_report_inputs(
    results: Path, *, synthetic: bool = False, local_probe: Path | None = None
) -> ReportInputs:
    """Keep offline policy results separate from optional live timings."""
    raw = (results / "validation/policy.json").read_bytes()
    digest = sha256(raw).hexdigest()
    policy = json.loads(raw)
    validation = json.loads((results / "validation/report.json").read_bytes())
    test = json.loads((results / "heldout/report.json").read_bytes())
    training = policy["experiment"]
    heldout = test["experiment"]
    if test.get("synthetic", synthetic) is not synthetic or any(
        source.get("synthetic") is not synthetic
        for source in (training, validation, heldout)
    ):
        raise ValueError("Report provenance conflicts with synthetic mode")
    if validation.get("split") != "validation" or test.get("split") != "test":
        raise ValueError("Unexpected report split")
    if "sweeps" in test:
        raise ValueError("Threshold sweeps belong only to validation")
    collection = test["collection"]
    if collection.get("state") != "complete" or collection.get("pending") != 0:
        raise ValueError("Held-out collection is incomplete")
    if (
        (not synthetic and digest != POLICY_DIGEST)
        or validation.get("policy_sha256") != digest
        or test.get("policy_sha256") != digest
        or heldout.get("policy_digest") != digest
    ):
        raise ValueError("Report does not match frozen policy digest")

    # Collection used a separate run and software revision after the policy freeze.
    expected = {
        **training,
        "run_id": collection["run_id"],
        "software_revision": heldout["software_revision"],
        "policy_digest": digest,
    }
    if heldout != expected or validation["run_id"] != training["run_id"]:
        raise ValueError("Report experiment differs from the frozen study")

    sweeps = validation["sweeps"]
    for name, field in (("ml", "threshold"), ("rule", "word_limit")):
        if (
            test[field] != policy[field]
            or sweeps[name]["best"]["cutoff"] != policy[field]
        ):
            raise ValueError("Selected cutoff differs from the frozen policy")
    table = test["strategies"]
    if set(table) != {"small", "strong", "random", "rule", "ml", "oracle"}:
        raise ValueError("Expected all six routing strategies")

    models = dict(zip(("small", "strong"), training["models"], strict=True))
    return ReportInputs(
        synthetic=synthetic,
        policy_table=table,
        validation_sweeps={name: sweeps[name]["points"] for name in ("ml", "rule")},
        test_point={"cutoff": policy["threshold"], "metrics": table["ml"]},
        probes={
            "local": _probe(local_probe, "local", models, synthetic),
            "aws": _probe(
                results / "aws-oregon-v1/summary.json", "aws", models, synthetic
            ),
        },
    )
