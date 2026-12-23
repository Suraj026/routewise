"""Read frozen benchmark summaries without training or contacting providers."""

import argparse
import csv
import json
from dataclasses import dataclass
from hashlib import sha256
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from app.providers.pricing import get_price, load_prices
from app.routing.artifacts import POLICY_DIGEST
from app.schemas import ModelRef
from evals.preflight import PRICE_FILE
from evals.report_stats import STRATEGIES, tables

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


def _aws_verification(folder, probe):
    """Use only matching monitoring evidence and a complete, empty inventory."""
    result = {"matched_completions": None, "cleanup_verified": False}
    monitoring = folder / "cloudwatch.json"
    if monitoring.exists() and probe != "unavailable":
        record = json.loads(monitoring.read_bytes())
        matched = record.get("logs", {}).get("matched_completions")
        if (
            record.get("run_id") == probe["run_id"]
            and matched == record.get("request_ids") == probe["attempted"]
        ):
            result["matched_completions"] = matched

    cleanup = folder / "cleanup.json"
    if cleanup.exists():
        record = json.loads(cleanup.read_bytes())
        names = (
            "api",
            "lambda",
            "dynamodb",
            "iam_role",
            "dashboard",
            "gateway_token",
            "lambda_logs",
            "api_logs",
        )
        result["cleanup_verified"] = (
            record.get("region") == "us-west-2"
            and record.get("verified") is True
            and record.get("state_empty") is True
            and record.get("terraform_destroyed") == 20
            and record.get("inventory") == dict.fromkeys(names, "absent")
        )
    return result


def _analysis(run_id, results, inputs):
    evidence = results / "evidence"
    checksums = json.loads((evidence / "checksums.json").read_bytes())
    for name in (
        "validation/report.json",
        "heldout/report.json",
        "evidence/collection.json",
        "evidence/pairs.jsonl",
        "evidence/local.json",
        "aws-oregon-v1/summary.json",
    ):
        path = results / name
        if not path.exists() and name in (
            "evidence/local.json",
            "aws-oregon-v1/summary.json",
        ):
            continue
        if sha256(path.read_bytes()).hexdigest() != checksums.get(name):
            raise ValueError(f"Evidence checksum mismatch for {name}")
    meta = json.loads((evidence / "collection.json").read_bytes())
    heldout = json.loads((results / "heldout/report.json").read_bytes())
    experiment = heldout["experiment"]
    if run_id != experiment["run_id"] or meta["experiment"] != experiment:
        raise ValueError("Mismatched run or experiment")
    raw = (evidence / "pairs.jsonl").read_bytes()
    if sha256(raw).hexdigest() != meta["rows_sha256"]:
        raise ValueError("Pair checksum mismatch")
    if sha256(PRICE_FILE.read_bytes()).hexdigest() != experiment["price_snapshot_id"]:
        raise ValueError("Pricing checksum mismatch")

    prices = load_prices(PRICE_FILE)
    rates = {}
    for role, model in zip(("small", "strong"), experiment["models"], strict=True):
        price = get_price(
            prices, ModelRef(**model), experiment["region"], experiment["service_tier"]
        )
        rates[role] = (
            float(price.input_usd_per_million),
            float(price.output_usd_per_million),
        )

    rows = [json.loads(line) for line in raw.splitlines()]
    if any(
        r.get("synthetic", False) is not False
        or "/test/" not in r["question_id"]
        or not r["question_id"].startswith(
            {"mmlu": "cais/mmlu/", "gsm8k": "openai/gsm8k/"}[r["dataset"]]
        )
        for r in rows
    ):
        raise ValueError("Invalid test pair provenance")
    seeds = heldout["random_seeds"]
    if seeds != list(range(experiment["seed"], experiment["seed"] + 100)):
        raise ValueError("Unexpected random seeds")
    groups = tables(rows, rates, seeds)
    for name, reference in inputs.policy_table.items():
        values = groups["pooled"]["strategies"][name]
        for key in (
            "count",
            "accuracy",
            "quality_retention",
            "total_cost",
            "cost_reduction",
            "cost_per_correct",
            "mean_ms",
            "p95_ms",
            "small_rate",
            "incorrect_rate",
        ):
            if not isclose(
                values[key], float(reference[key]), rel_tol=1e-10, abs_tol=1e-12
            ):
                raise ValueError(f"Replay differs from held-out {name} {key}")
    return {
        "experiment": experiment,
        "coverage": heldout["coverage"],
        "threshold": heldout["threshold"],
        "word_limit": heldout["word_limit"],
        "random_seeds": seeds,
        "prices_per_million_usd": rates,
        "collections": meta["collections"],
        "rows_sha256": meta["rows_sha256"],
        "groups": groups,
        "probes": inputs.probes,
        "aws_verification": _aws_verification(
            results / "aws-oregon-v1", inputs.probes["aws"]
        ),
    }


def render_report(
    run_id: str, output: Path, *, results: Path = Path("results")
) -> Path:
    """Publish only a verified replay. Never write into a source report directory."""
    from evals.report_plots import plot_all
    from evals.report_text import markdown

    sources = ("heldout", "validation", "evidence", "aws-oregon-v1")
    if output.resolve() == results.resolve() or any(
        output.resolve().is_relative_to((results / sub).resolve()) for sub in sources
    ):
        raise ValueError("Choose a separate output folder")
    inputs = load_report_inputs(results, local_probe=results / "evidence/local.json")
    data = _analysis(run_id, results, inputs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder)
        (stage / "report.json").write_text(
            json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        with (stage / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
            fields = list(data["groups"]["pooled"]["strategies"]["ml"])
            writer = csv.DictWriter(
                file, fieldnames=["dataset", "strategy", *fields], lineterminator="\n"
            )
            writer.writeheader()
            for label, group in data["groups"].items():
                for name in STRATEGIES:
                    writer.writerow(
                        {
                            "dataset": label,
                            "strategy": name,
                            **group["strategies"][name],
                        }
                    )
        plot_all(inputs, data, stage)
        (stage / "report.md").write_text(markdown(data), encoding="utf-8")
        if (output / "latency.png").exists() and not (stage / "latency.png").exists():
            raise ValueError(
                "Choose a new output folder to avoid a stale latency chart"
            )
        output.mkdir(exist_ok=True)
        for path in stage.iterdir():
            path.replace(output / path.name)
    return output / "report.md"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="heldout-oregon-v2")
    parser.add_argument("--output", type=Path, default=Path("results/final"))
    args = parser.parse_args()
    print(render_report(args.run_id, args.output))
