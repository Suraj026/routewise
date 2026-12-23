import json
import math
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from app.routing.artifacts import POLICY_DIGEST, load_policy
from app.routing.compact import CompactRouter
from evals import bedrock_study as study
from evals.preflight import PRICE_FILE
from evals.prompts import build_request

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "results/validation/policy.json"
MAX_ZIP = 50 * 1024**2
MAX_EXPANDED = 250 * 1024**2
EXAMPLES = ("", "a !", "WHAT is what?", "café 123\n42", "unknown_word " * 1000)


def verified_inputs(bundle: Path):
    """Check the source before deserialization and use only the development splits."""
    run = study.experiment()
    policy = load_policy(bundle, POLICY.parent, POLICY_DIGEST, expected_pair=run.models)
    metadata = json.loads(POLICY.read_bytes())
    if policy.threshold is None:
        raise ValueError("Expected a frozen threshold")
    texts = [
        build_request(question, run).routing_text
        for split in study.questions(run).values()
        for question in split
    ]
    return policy.pipeline, metadata, [*texts, *EXAMPLES]


def export_router(pipeline) -> bytes:
    features = pipeline["features"].named_transformers
    vectorizer = features.tfidf
    scaler = features.lengths[-1]
    classifier = pipeline["classifier"]
    if vectorizer.ngram_range != (1, 1) or vectorizer.norm != "l2":
        raise ValueError("Expected L2-normalized unigram features")
    weights = classifier.coef_[0].tolist()
    idf = vectorizer.idf_.tolist()
    terms = {
        term: (idf[i], weights[i]) for term, i in sorted(vectorizer.vocabulary_.items())
    }
    model = CompactRouter(
        terms=terms,
        token_pattern=vectorizer.token_pattern,
        lowercase=vectorizer.lowercase,
        means=scaler.mean_.tolist(),
        scales=scaler.scale_.tolist(),
        length_weights=weights[-2:],
        intercept=classifier.intercept_[0],
    )
    return model.model_dump_json().encode()


def check_parity(
    pipeline, compact: CompactRouter, texts: list[str], threshold: float
) -> float:
    expected = pipeline.predict_proba(texts)[:, 1]
    largest = 0.0
    for text, reference in zip(texts, expected, strict=True):
        actual = compact.probability(text)
        difference = abs(actual - float(reference))
        if (
            not math.isfinite(difference)
            or difference > 1e-6
            or ((actual >= threshold) != (reference >= threshold))
        ):
            raise ValueError("Router parity check failed")
        largest = max(largest, difference)
    return largest


def install_runtime(stage: Path) -> None:
    """Install locked Lambda wheels without resolving them against the index again."""
    # A fresh uv sync can cache the wheels without caching PyPI's index pages.
    # pylock preserves the wheel URLs and hashes needed for an offline install.
    lockfile = stage.parent / "pylock.toml"
    subprocess.run(
        [
            "uv",
            "export",
            "--locked",
            "--no-dev",
            "--no-emit-project",
            "--prune",
            "uvicorn",
            "--format",
            "pylock.toml",
            "--output-file",
            str(lockfile),
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--preview-features",
            "pylock",
            "--target",
            str(stage),
            "--require-hashes",
            "--no-deps",
            "--only-binary",
            ":all:",
            "--python-platform",
            "x86_64-manylinux_2_28",
            "--python-version",
            "3.12",
            "--link-mode",
            "copy",
            "-r",
            str(lockfile),
        ],
        cwd=ROOT,
        check=True,
    )


def archive(stage: Path, output: Path) -> int:
    """Use stable file order, timestamps and permissions across builds."""
    expanded = 0
    with ZipFile(output, "x") as package:
        for path in sorted(stage.rglob("*")):
            relative = path.relative_to(stage)
            if (
                not path.is_file()
                or relative.parts[0] in {"bin", ".lock"}
                or "__pycache__" in relative.parts
                or path.suffix == ".pyc"
            ):
                continue
            expanded += path.stat().st_size
            if expanded > MAX_EXPANDED:
                raise ValueError("Lambda expanded size exceeds 250 MiB")
            entry = ZipInfo(relative.as_posix())
            entry.external_attr = 0o100644 << 16
            package.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED)
    if output.stat().st_size > MAX_ZIP:
        raise ValueError("Lambda ZIP size exceeds 50 MiB")
    return expanded


def build_zip(bundle: Path, output: Path) -> Path:
    """Publish a verified archive and the non-secret settings needed to load it."""
    if output.suffix != ".zip":
        raise ValueError("Expected a .zip output")
    pipeline, metadata, texts = verified_inputs(bundle)
    data = export_router(pipeline)
    error = check_parity(
        pipeline, CompactRouter.model_validate_json(data), texts, metadata["threshold"]
    )
    print(
        f"Parity passed for {len(texts)} prompts, maximum probability difference {error:.3g}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work).resolve() / "runtime"
        install_runtime(stage)
        for source in (ROOT / "app").rglob("*.py"):
            target = stage / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

        config = stage / "config"
        config.mkdir()
        shutil.copyfile(PRICE_FILE, config / PRICE_FILE.name)
        (config / "router.json").write_bytes(data)
        deployed = {
            **metadata,
            "model_format": "compact-v1",
            "source_policy_sha256": POLICY_DIGEST,
            "model_sha256": sha256(data).hexdigest(),
        }
        policy = json.dumps(deployed, sort_keys=True, allow_nan=False).encode()
        (config / "policy.json").write_bytes(policy)
        env = {
            "ROUTEWISE_ROUTER_PATH": "config/router.json",
            "ROUTEWISE_POLICY_DIR": "config",
            "ROUTEWISE_POLICY_DIGEST": sha256(policy).hexdigest(),
            "ROUTEWISE_PRICING_FILE": f"config/{PRICE_FILE.name}",
            "ROUTEWISE_AWS_REGION": metadata["experiment"]["region"],
        }
        manifest = Path(work) / "settings.json"
        manifest.write_text(json.dumps(env, indent=2) + "\n")
        candidate = Path(work) / "lambda.zip"
        expanded = archive(stage, candidate)
        candidate.replace(output)
        manifest.replace(output.with_suffix(".json"))
    print(
        f"{output} ({output.stat().st_size:,} bytes zipped, {expanded:,} bytes expanded)"
    )
    return output


if __name__ == "__main__":
    build_zip(
        ROOT / "artifacts/study-oregon-v2/router.joblib", ROOT / "build/routewise.zip"
    )
