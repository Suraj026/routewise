"""Export the frozen Oregon study from private ledgers without publishing any text."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from app.routing.policies import choose_small, rule_small
from evals import bedrock_pilot as pilot
from evals import bedrock_study as study
from evals import heldout
from evals.probes import LiveProbe, ProbeProfile, summarize
from evals.replay import prepare
from evals.store import read_matrix


def observation(row):
    if row.attempt.price is None:
        raise ValueError("Missing pricing for held-out response")
    usage = row.attempt.result.usage
    if not usage or usage.input_tokens is None or usage.output_tokens is None:
        raise ValueError("Missing token usage")
    record = row.to_record()
    if record["is_correct"] is None:
        raise ValueError("Unscored response")
    return {
        "correct": record["is_correct"],
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "latency_ms": record["latency_ms"],
    }


def _diagnostics(rows):
    counts = defaultdict(Counter)
    for row in rows:
        r = row.to_record()
        key = (r["split"], r["dataset"], r["model_id"])
        counts[key][r["error_category"] or r["parse_status"]] += 1
    return [
        {"split": split, "dataset": dataset, "model": model, "outcomes": outcomes}
        for (split, dataset, model), outcomes in sorted(counts.items())
    ]


def _local_summary(folder):
    lines = (folder / "ledger.jsonl").read_bytes().splitlines()
    summary = json.loads((folder / "summary.json").read_bytes())
    meta = json.loads(lines[0])
    traces = json.loads((folder / "traces.json").read_bytes())
    rows = []
    for line in lines[2::2]:
        values = json.loads(line)
        for field in ("fallback_attempted", "fallback_succeeded"):
            values.pop(field)
        rows.append(LiveProbe.model_validate(values))
    if (
        meta["run_id"] != traces["run_id"]
        or meta["environment"] != "local"
        or any(r.environment != "local" for r in rows)
        or len(lines) != 1 + 2 * len(rows)
        or any(summary[k] != v for k, v in {**meta, **summarize(rows)}.items())
    ):
        raise ValueError("Local probe summary differs from ledger")
    return {
        **summarize(rows),
        "profile": ProbeProfile.model_validate(meta["profile"]).model_dump(mode="json"),
        "environment": "local",
        "run_id": meta["run_id"],
        "seed": meta["seed"],
        "verified_traces": traces["verified"],
        "traces_complete": traces["complete"],
        "errors": dict(Counter(r.http_status for r in rows if r.error)),
    }


def export(output: Path):
    """Verify the original study before writing a portable, content-free snapshot."""
    policy = heldout.locked_policy()
    dev = study.experiment()
    development = study.report(dev, study.questions(dev))
    run, progress = heldout.snapshot(dev)
    published = json.loads((heldout.OUTPUT / "report.json").read_bytes())
    if (
        not run
        or run.model_dump(mode="json") != published["experiment"]
        or json.loads(json.dumps(progress, default=str)) != published["collection"]
    ):
        raise ValueError("Held-out ledger does not match the published study")
    rows = read_matrix(heldout.RUN_ID)
    checked = heldout.evaluation(rows, run, policy)
    if any(
        published[k] != v
        for k, v in json.loads(json.dumps(checked, default=str)).items()
    ):
        raise ValueError("Locked replay differs from published evaluation")
    pairs, excluded, texts, scores = prepare(rows, policy, split="test")
    if excluded or len(pairs) != heldout.COUNT:
        raise ValueError("Expected all frozen held-out pairs")
    records = []
    for (qid, (a, b)), text, score in zip(pairs.items(), texts, scores, strict=True):
        records.append(
            {
                "question_id": qid,
                "dataset": a.question.dataset,
                "small": observation(a),
                "strong": observation(b),
                "ml": choose_small(score, policy.threshold),
                "rule": rule_small(text, policy.word_limit),
            }
        )
    collections = {}
    for run_id, info in [
        ("pilot-oregon-v1", pilot.snapshot("pilot-oregon-v1")[1]),
        (pilot.RUN_ID, pilot.snapshot()[1]),
        (study.RUN_ID, development["collection"]),
        (heldout.RUN_ID, progress),
    ]:
        if info["state"] != "complete" or info["pending"]:
            raise ValueError("Incomplete collection")
        collections[run_id] = {
            k: info[k]
            for k in (
                "attempts",
                "terminal_rows",
                "outcomes",
                "unknown_cost_attempts",
                "estimated_usd",
            )
        }
        collections[run_id]["breakdown"] = _diagnostics(read_matrix(run_id))
    raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records).encode()
    metadata = {
        "experiment": run.model_dump(mode="json"),
        "collections": collections,
        "rows_sha256": sha256(raw).hexdigest(),
    }
    files = {"pairs.jsonl": raw, "collection.json": metadata}
    probes = Path("data/probes/oregon-v1")
    if probes.exists():
        files["local.json"] = _local_summary(probes)
    output.mkdir(exist_ok=True, parents=True)
    payloads = {}
    for name, data in files.items():
        payloads[name] = (
            data
            if isinstance(data, bytes)
            else (
                json.dumps(data, default=str, sort_keys=True, indent=2) + "\n"
            ).encode()
        )
    hashes = {
        f"evidence/{name}": sha256(payload).hexdigest()
        for name, payload in payloads.items()
    }
    for source in (
        "validation/report.json",
        "heldout/report.json",
        "aws-oregon-v1/summary.json",
    ):
        path = Path("results") / source
        if path.exists():
            hashes[source] = sha256(path.read_bytes()).hexdigest()
    payloads["checksums.json"] = (
        json.dumps(hashes, indent=2, sort_keys=True) + "\n"
    ).encode()
    for name, payload in payloads.items():
        path = output / name
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError(f"Refusing to replace different evidence in {path}")
        else:
            with path.open("xb") as stream:
                stream.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/evidence"))
    export(parser.parse_args().output)
