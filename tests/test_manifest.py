from collections import Counter

import pytest

from evals.manifest import sample_manifest
from evals.prompts import prompt_digest, render_prompt

REVISIONS = {"mmlu": "mock1", "gsm8k": "mock2"}


@pytest.fixture
def pools():
    data = {}

    for source in ("validation", "test"):
        data["mmlu", source] = [
            {
                "question": f"  Café {source} {i}  ",
                "subject": f"subject{i % 5}",
                "choices": ["A1", "B2", "C3", "D4"],
                "answer": 1,
            }
            for i in range(200)
        ]

    for source in ("train", "test"):
        data["gsm8k", source] = [
            {
                "question": f"Math {source} {i}",
                "answer": "Work\n#### 1,200.00",
            }
            for i in range(200)
        ]

    return data


@pytest.mark.parametrize(
    "size,counts", [(500, [25, 125, 40, 60]), (300, [25, 70, 25, 30])]
)
def test_disjoint_splits(pools, size, counts):
    rows = sample_manifest(pools, REVISIONS, seed=42, size=size)

    assert rows == sample_manifest(pools, REVISIONS, seed=42, size=size)

    assert len({q.question_id for q in rows}) == size
    assert len({q.content_digest for q in rows}) == size

    splits = ["pilot", "train", "validation", "test"]

    for dataset, revision in REVISIONS.items():
        selected = [q for q in rows if q.dataset == dataset]

        assert Counter(q.split for q in selected) == dict(zip(splits, counts))

        for q in selected:
            development = "validation" if dataset == "mmlu" else "train"
            assert q.source_split == ("test" if q.split == "test" else development)

            raw = pools[dataset, q.source_split][q.source_index]
            assert q.question == raw["question"]

            expected = render_prompt(
                q.question, tuple(raw["choices"]) if dataset == "mmlu" else None
            )
            assert q.rendered_prompt_digest == prompt_digest(expected)
            assert q.source_revision == revision
            assert q.ground_truth == ("B" if dataset == "mmlu" else "1200")

    pilot = [q.subject for q in rows if q.dataset == "mmlu" and q.split == "pilot"]

    assert Counter(pilot) == {f"subject{i}": 5 for i in range(5)}


def test_reduced_run_preserves_split_prefixes(pools):
    full = sample_manifest(pools, REVISIONS, seed=42, size=500)
    small = sample_manifest(pools, REVISIONS, seed=42, size=300)

    assert full != sample_manifest(pools, REVISIONS, seed=43, size=500)

    for split in ("pilot", "train", "validation", "test"):
        subset = [q for q in small if q.split == split]
        assert subset == [q for q in full if q.split == split][: len(subset)]


def test_replace_duplicate_across_datasets(pools):
    pools["mmlu", "validation"] = pools["mmlu", "validation"][:190]

    pools["gsm8k", "test"] = [
        {"question": f"CAFE\u0301   VALIDATION {i}", "answer": "#### 2"}
        for i in range(80)
    ] + pools["gsm8k", "test"][:60]

    rows = sample_manifest(pools, REVISIONS, seed=42, size=500)

    held_out = [q for q in rows if q.dataset == "gsm8k" and q.split == "test"]

    assert len(held_out) == 60
    assert all(q.question.startswith("Math") for q in held_out)


def test_too_few_unique_questions(pools):
    pools["gsm8k", "train"] = [pools["gsm8k", "train"][0]] * 200

    with pytest.raises(ValueError, match="Insufficient"):
        sample_manifest(pools, REVISIONS, seed=42, size=500)


@pytest.mark.parametrize("label", [-1, 4, True, "1"])
def test_invalid_mmlu_label(pools, label):
    for row in pools["mmlu", "validation"]:
        row["answer"] = label

    with pytest.raises(ValueError, match="MMLU"):
        sample_manifest(pools, REVISIONS, seed=42, size=500)


def test_unsupported_size(pools):

    with pytest.raises(ValueError, match="size"):
        sample_manifest(pools, REVISIONS, seed=42, size=400)
