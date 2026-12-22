import json
import runpy
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from evals import manifest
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


@pytest.fixture
def local_sources(tmp_path, monkeypatch, pools):
    """Exercise real Parquet reads without downloading benchmark data in CI."""
    monkeypatch.chdir(tmp_path)
    hashes = {}
    for (dataset, split), rows in pools.items():
        config = "all" if dataset == "mmlu" else "main"
        path = (
            Path("data/sources") / dataset / config / f"{split}-00000-of-00001.parquet"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=37)
        hashes[dataset, split] = sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(manifest, "SOURCE_HASHES", hashes)
    return pools


@pytest.mark.parametrize("size", [300, 500])
def test_load_parquet_preserves_source_order(local_sources, size):
    rows = manifest.build_manifest(seed=42, size=size)
    assert rows == sample_manifest(
        local_sources, manifest.SOURCE_REVISIONS, seed=42, size=size
    )


def test_changed_source_rejected_before_sampling(local_sources):
    path = Path("data/sources/mmlu/all/validation-00000-of-00001.parquet")
    path.write_bytes(b"wrong revision")
    with pytest.raises(ValueError, match="checksum"):
        manifest.freeze_manifest("bad")
    assert not Path("data/manifests/bad").exists()


@pytest.mark.parametrize("run_id", ["../outside", "/tmp/unsafe", ""])
def test_unsafe_run_id_rejected(run_id, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        manifest.freeze_manifest(run_id)


@pytest.mark.parametrize("seed,size", [(-1, 500), (42, 400)])
def test_bad_settings_rejected_before_io(tmp_path, monkeypatch, seed, size):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        manifest.build_manifest(seed=seed, size=size)


def test_freeze_and_reload(local_sources):
    expected = manifest.build_manifest(seed=42, size=500)
    digest = manifest.freeze_manifest("baseline")
    assert manifest.freeze_manifest("repeat") == digest
    assert manifest.freeze_manifest("reduced", size=300) != digest
    assert manifest.freeze_manifest("changed", seed=43) != digest

    directory = Path("data/manifests/baseline")
    metadata = json.loads((directory / "manifest.json").read_bytes())
    assert metadata["manifest_digest"] == digest
    assert metadata["run_id"] == "baseline"
    assert metadata["created_at"]
    assert metadata["inputs"]["seed"] == 42
    assert metadata["inputs"]["source_revisions"] == manifest.SOURCE_REVISIONS

    for split in ("pilot", "train", "validation"):
        rows = manifest.load_split("baseline", split, expected_digest=digest)
        assert rows == [q for q in expected if q.split == split]

    held_out = [q for q in expected if q.split == "test"]
    assert metadata["inputs"]["splits"]["test"]["ids"] == [
        q.question_id for q in held_out
    ]
    assert {p.name for p in directory.iterdir()} == {
        "manifest.json",
        "pilot.jsonl",
        "train.jsonl",
        "validation.jsonl",
    }
    for path in directory.iterdir():
        text = path.read_text()
        assert "Café test" not in text and "Math test" not in text

    with pytest.raises(FileExistsError):
        manifest.freeze_manifest("baseline", seed=43)
    assert (
        manifest.load_split("baseline", "pilot", expected_digest=digest)
        == expected[:50]
    )


@pytest.mark.parametrize("split", ["test", "../pilot", "unknown"])
def test_development_reader_rejects_other_splits(split):
    with pytest.raises(ValueError, match="split"):
        manifest.load_split("baseline", split, expected_digest="0" * 64)


def test_detect_changed_metadata_or_split(local_sources):
    digest = manifest.freeze_manifest("run")
    directory = Path("data/manifests/run")
    with pytest.raises(ValueError, match="digest"):
        manifest.load_split("run", "pilot", expected_digest="0" * 64)

    (directory / "pilot.jsonl").write_bytes((directory / "train.jsonl").read_bytes())
    with pytest.raises(ValueError, match="checksum"):
        manifest.load_split("run", "pilot", expected_digest=digest)

    path = directory / "manifest.json"
    metadata = json.loads(path.read_bytes())
    metadata["inputs"]["seed"] = 5
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="digest"):
        manifest.load_split("run", "train", expected_digest=digest)


def test_cli_reports_only_summary(local_sources, capsys):
    manifest.main(["--run-id", "demo", "--size", "300"])
    output = capsys.readouterr().out
    assert "data/manifests/demo" in output and "300" in output
    assert "Café" not in output and "Math" not in output


def test_cli_requires_run_id(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["evals.manifest"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(manifest.__file__, run_name="__main__")
    assert exc.value.code == 2
    assert "--run-id" in capsys.readouterr().err


def test_interrupted_write_leaves_no_partial_run(local_sources, monkeypatch):
    write_bytes = Path.write_bytes

    def fail_after_pilot(path, payload):
        if path.name == "train.jsonl":
            raise OSError("disk full")
        return write_bytes(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", fail_after_pilot)
        with pytest.raises(OSError, match="disk full"):
            manifest.freeze_manifest("interrupted")

    assert not list(Path("data/manifests").iterdir())
    digest = manifest.freeze_manifest("interrupted")
    assert (
        len(manifest.load_split("interrupted", "pilot", expected_digest=digest)) == 50
    )


def test_revised_prompts_preserve_all_assignments(local_sources):
    original = manifest.freeze_manifest("original")
    manifest.main(["--run-id", "revised", "--template-version", "v2"])
    root = Path("data/manifests")
    old, new = [
        json.loads((root / name / "manifest.json").read_bytes())
        for name in ("original", "revised")
    ]
    assert new["inputs"]["template_version"] == "v2"
    assert new["manifest_digest"] != original
    for split in manifest.COUNTS:
        assert (
            old["inputs"]["splits"][split]["ids"]
            == new["inputs"]["splits"][split]["ids"]
        )
    assert not (root / "revised/test.jsonl").exists()
    before = manifest.load_split("original", "pilot", expected_digest=original)
    after = manifest.load_split(
        "revised", "pilot", expected_digest=new["manifest_digest"]
    )
    for a, b in zip(before, after, strict=True):
        digest = prompt_digest(render_prompt(a.question, a.choices, version="v2"))
        assert digest != a.rendered_prompt_digest
        assert a.model_copy(update={"rendered_prompt_digest": digest}) == b
