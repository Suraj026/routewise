import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unicodedata import normalize

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import TypeAdapter

from evals.contracts import Experiment, Identifier, Question
from evals.prompts import TEMPLATE_VERSION, prompt_digest, render_prompt
from evals.scoring import gsm8k_reference

SOURCE_REVISIONS = {
    "mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "gsm8k": "740312add88f781978c0658806c59bc2815b9866",
}

# SHA-256 of each original Parquet file at the pinned Hugging Face revision.
SOURCE_HASHES = {
    (
        "mmlu",
        "validation",
    ): "66cdf0b090ccb657d18d13cd81e31fdc55c3467da9642ffb178653268a97c8ef",
    (
        "mmlu",
        "test",
    ): "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    (
        "gsm8k",
        "train",
    ): "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    (
        "gsm8k",
        "test",
    ): "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
}

# Per dataset, (reduced count, full count).
COUNTS = {
    "pilot": (25, 25),
    "train": (70, 125),
    "validation": (25, 40),
    "test": (30, 60),
}


def _ordered_rows(rows, dataset, rng):
    """Shuffle original indices, then cycle through MMLU subjects."""
    groups = defaultdict(list)

    for index, row in enumerate(rows):
        subject = row["subject"] if dataset == "mmlu" else None
        groups[subject].append((index, row))

    buckets = list(groups.values())

    rng.shuffle(buckets)

    for bucket in buckets:
        rng.shuffle(bucket)

    while buckets:
        for bucket in buckets:
            yield bucket.pop()

        buckets = [bucket for bucket in buckets if bucket]


def _question(dataset, revision, source, index, row, split, digest, template_version):
    stem = row["question"]
    answer = row["answer"]
    choices = None

    if dataset == "mmlu":
        if type(answer) is not int or not 0 <= answer <= 3:
            raise ValueError("Invalid MMLU label")

        choices = tuple(row["choices"])
        label = "ABCD"[answer]

    else:
        label = gsm8k_reference(answer)

    return Question(
        dataset=dataset,
        source_config="all" if dataset == "mmlu" else "main",
        source_revision=revision,
        source_split=source,
        source_index=index,
        split=split,
        subject=row.get("subject"),
        question=stem,
        choices=choices,
        ground_truth=label,
        content_digest=digest,
        rendered_prompt_digest=prompt_digest(
            render_prompt(stem, choices, version=template_version)
        ),
    )


def _validate_settings(seed: int, size: int) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError("Manifest seed must be a nonnegative integer")
    if size not in (300, 500):
        raise ValueError("Manifest size must be 300 or 500")


def sample_manifest(
    pools: dict,
    revisions: dict,
    *,
    seed: int,
    size: int,
    template_version: str = TEMPLATE_VERSION,
) -> list[Question]:
    """Build the full allocation first so reducing size never moves a question."""
    _validate_settings(seed, size)
    rng = Random(seed)

    streams = {key: _ordered_rows(rows, key[0], rng) for key, rows in pools.items()}

    seen = set()
    result = []

    for split, (reduced, full) in COUNTS.items():
        base, extra = [], []

        for dataset, development in (("mmlu", "validation"), ("gsm8k", "train")):
            source = "test" if split == "test" else development
            selected = []

            for index, row in streams[dataset, source]:
                text = normalize("NFKC", row["question"]).casefold()
                canonical = " ".join(text.split())

                digest = sha256(canonical.encode("utf-8")).hexdigest()

                if digest in seen:
                    continue

                seen.add(digest)

                selected.append(
                    _question(
                        dataset,
                        revisions[dataset],
                        source,
                        index,
                        row,
                        split,
                        digest,
                        template_version,
                    )
                )

                if len(selected) == full:
                    break

            else:
                raise ValueError(f"Insufficient unique rows for {dataset}/{split}")

            base.extend(selected[:reduced])
            extra.extend(selected[reduced:])

        rng.shuffle(base)
        rng.shuffle(extra)

        result.extend(base)

        if size == 500:
            result.extend(extra)

    return result


def build_manifest(
    seed: int, size: int, *, template_version: str = TEMPLATE_VERSION
) -> list[Question]:
    """Read only the pinned local files, preserving original source indices."""
    _validate_settings(seed, size)
    pools = {}
    for (dataset, split), expected in SOURCE_HASHES.items():
        config = "all" if dataset == "mmlu" else "main"
        path = (
            Path("data/sources") / dataset / config / f"{split}-00000-of-00001.parquet"
        )
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Source checksum mismatch for {path}")
        pools[dataset, split] = pq.read_table(pa.BufferReader(raw)).to_pylist()

    return sample_manifest(
        pools, SOURCE_REVISIONS, seed=seed, size=size, template_version=template_version
    )


def _directory(run_id: str) -> Path:
    name = TypeAdapter(Identifier).validate_python(run_id, strict=True)
    return Path("data/manifests") / name


def _digest(inputs: dict) -> str:
    """Exclude the run name and creation time so identical samples compare equal."""
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def freeze_manifest(
    run_id: str,
    *,
    seed: int = 42,
    size: int = 500,
    template_version: str = TEMPLATE_VERSION,
) -> str:
    """Publish a complete run directory once and return its experiment digest."""
    target = _directory(run_id)
    if target.exists():
        raise FileExistsError(f"Manifest already exists at {target}")

    rows = build_manifest(seed, size, template_version=template_version)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        folder = Path(staging)
        splits = {}
        for split in COUNTS:
            selected = [q for q in rows if q.split == split]
            payload = "".join(
                q.model_dump_json(round_trip=True) + "\n" for q in selected
            ).encode()
            splits[split] = {
                "ids": [q.question_id for q in selected],
                "sha256": sha256(payload).hexdigest(),
            }
            # Retain only IDs and the digest for later held-out reconstruction.
            if split != "test":
                (folder / f"{split}.jsonl").write_bytes(payload)

        inputs = {
            "schema_version": "v1",
            "seed": seed,
            "size": size,
            "source_revisions": SOURCE_REVISIONS,
            "template_version": template_version,
            "splits": splits,
        }
        digest = _digest(inputs)
        metadata = {
            "run_id": run_id,
            "created_at": datetime.now(UTC).isoformat(),
            "manifest_digest": digest,
            "inputs": inputs,
        }
        (folder / "manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        folder.rename(target)
    return digest


def _verified_inputs(run_id, expected_digest, experiment):
    folder = _directory(run_id)
    metadata = json.loads((folder / "manifest.json").read_bytes())
    inputs = metadata["inputs"]
    if (
        metadata["run_id"] != run_id
        or metadata["manifest_digest"] != expected_digest
        or _digest(inputs) != expected_digest
    ):
        raise ValueError("Manifest identity or digest mismatch")
    if experiment is not None and (
        experiment.manifest_digest != expected_digest
        or inputs["seed"] != experiment.seed
        or inputs["source_revisions"] != experiment.source_revisions
        or inputs["template_version"] != experiment.template_version
    ):
        raise ValueError("Experiment settings do not match the manifest")

    return inputs


def verify_heldout(run_id: str, experiment: Experiment, rows: list[Question]) -> None:
    """Verify the original ordered test payload without publishing a test JSONL."""
    if not experiment.policy_digest:
        raise ValueError("A frozen policy is required for held-out questions")
    inputs = _verified_inputs(run_id, experiment.manifest_digest, experiment)
    expected = inputs["splits"]["test"]
    if (
        any(q.split != "test" for q in rows)
        or [q.question_id for q in rows] != expected["ids"]
    ):
        raise ValueError("Unexpected held-out questions or order")
    payload = "".join(q.model_dump_json(round_trip=True) + "\n" for q in rows).encode()
    if sha256(payload).hexdigest() != expected["sha256"]:
        raise ValueError("Held-out question checksum mismatch")


def load_split(
    run_id: str,
    split: str,
    *,
    expected_digest: str,
    experiment: Experiment | None = None,
) -> list[Question]:
    """Read a development split using a digest pinned by the caller."""
    if split not in ("pilot", "train", "validation"):
        raise ValueError("Only pilot, train and validation splits are available")
    folder = _directory(run_id)
    inputs = _verified_inputs(run_id, expected_digest, experiment)
    payload = (folder / f"{split}.jsonl").read_bytes()
    if sha256(payload).hexdigest() != inputs["splits"][split]["sha256"]:
        raise ValueError(f"Split checksum mismatch for {split}")
    return [Question.model_validate_json(line) for line in payload.splitlines()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Freeze a local RouteWise benchmark.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, choices=(300, 500), default=500)
    parser.add_argument(
        "--template-version", choices=("v1", "v2"), default=TEMPLATE_VERSION
    )
    args = parser.parse_args(argv)
    digest = freeze_manifest(
        args.run_id,
        seed=args.seed,
        size=args.size,
        template_version=args.template_version,
    )
    print(f"Saved {args.size} question IDs in {_directory(args.run_id)}")
    print(f"Manifest digest {digest}")


if __name__ == "__main__":
    main()
