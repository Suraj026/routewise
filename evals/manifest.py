from collections import defaultdict
from hashlib import sha256
from random import Random
from unicodedata import normalize

from evals.contracts import Question
from evals.prompts import prompt_digest, render_prompt
from evals.scoring import gsm8k_reference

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


def _question(dataset, revision, source, index, row, split, digest):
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
        rendered_prompt_digest=prompt_digest(render_prompt(stem, choices)),
    )


def sample_manifest(
    pools: dict, revisions: dict, *, seed: int, size: int
) -> list[Question]:
    """Build the full allocation first so reducing size never moves a question."""
    if size not in (300, 500):
        raise ValueError("Manifest size must be 300 or 500")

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
                        dataset, revisions[dataset], source, index, row, split, digest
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
