import json
import subprocess
import sys
from hashlib import sha256
from zipfile import ZipFile

import pytest

from app.routing.artifacts import load_policy
from app.routing.compact import CompactRouter
from infrastructure import package
from training.train import fit

PROMPTS = [
    "What is 14 plus 2?",
    "PLUS plus plus",
    "x _",
    "école / café",
    "",
    "a " * 500,
]


def test_compact_parity(training_rows):
    pipeline = fit(training_rows)
    compact = CompactRouter.model_validate_json(package.export_router(pipeline))
    for text, expected in zip(
        PROMPTS, pipeline.predict_proba(PROMPTS)[:, 1], strict=True
    ):
        actual = compact.probability(text)
        assert abs(actual - expected) <= 1e-6
        assert (actual >= 0.75) == (expected >= 0.75)


def test_parity_rejects_changed_route_even_inside_tolerance(training_rows):
    pipeline = fit(training_rows)
    compact = CompactRouter.model_validate_json(package.export_router(pipeline))
    expected = pipeline.predict_proba([PROMPTS[0]])[0, 1]
    changed = compact.model_copy(update={"intercept": compact.intercept - 1e-7})
    with pytest.raises(ValueError, match="parity"):
        package.check_parity(pipeline, changed, [PROMPTS[0]], expected)


@pytest.mark.parametrize("limit", ["MAX_ZIP", "MAX_EXPANDED"])
def test_reject_oversize(tmp_path, monkeypatch, limit):
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "app.py").write_text("print('hello')")
    monkeypatch.setattr(package, limit, 1)
    with pytest.raises(ValueError, match="size"):
        package.archive(stage, tmp_path / "invalid.zip")


def test_reject_changed_joblib(tmp_path):
    bundle = tmp_path / "router.joblib"
    bundle.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="checksum"):
        package.build_zip(bundle, tmp_path / "gateway.zip")
    assert not (tmp_path / "gateway.zip").exists()


def test_lambda_package(tmp_path, training_rows, monkeypatch):
    # CI has no private study files. Export a real fitted fixture through the same builder.
    monkeypatch.setenv("UV_OFFLINE", "1")
    pipeline = fit(training_rows)
    metadata = json.loads(package.POLICY.read_bytes())
    monkeypatch.setattr(
        package, "verified_inputs", lambda bundle: (pipeline, metadata, PROMPTS)
    )
    output = tmp_path / "gateway.zip"
    assert package.build_zip(tmp_path / "fixture.joblib", output) == output
    env = json.loads(output.with_suffix(".json").read_text())
    assert all("SECRET" not in name and "TOKEN" not in name for name in env)
    stage = tmp_path / "expanded"
    with ZipFile(output) as archive:
        names = archive.namelist()
        assert {
            "app/main.py",
            "config/pricing.oregon.json",
            "mangum/__init__.py",
        } <= set(names)
        assert not any(
            name.startswith(
                (
                    "sklearn/",
                    "scipy/",
                    "numpy/",
                    "training/",
                    "evals/",
                    "uvicorn/",
                    "data/",
                    "tests/",
                )
            )
            or name.endswith((".env", ".joblib", ".pyc"))
            for name in names
        )
        archive.extractall(stage)

    model = stage / env["ROUTEWISE_ROUTER_PATH"]
    policy_dir = stage / env["ROUTEWISE_POLICY_DIR"]
    digest = env["ROUTEWISE_POLICY_DIGEST"]
    assert sha256((policy_dir / "policy.json").read_bytes()).hexdigest() == digest
    policy = load_policy(model, policy_dir, digest)
    token = "a" * 40
    event = {
        "version": "2.0",
        "headers": {
            "authorization": f"Bearer {token}",
            "content-type": "application/json",
        },
        "requestContext": {
            "http": {
                "method": "POST",
                "sourceIp": "192.0.2.1",
                "path": "/v1/chat/completions",
            }
        },
        "body": json.dumps(
            {
                "model": "routewise-auto",
                "messages": [{"role": "user", "content": PROMPTS[0]}],
            }
        ),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            """
import json
import sys
sys.path.insert(0, ".")
from app.main import handler
print(json.dumps(handler(json.load(sys.stdin), None)))
""",
        ],
        cwd=stage,
        input=json.dumps(event),
        text=True,
        capture_output=True,
        check=True,
        env={
            **env,
            "ROUTEWISE_MODE": "fixture",
            "ROUTEWISE_GATEWAY_TOKEN": token,
            "ROUTEWISE_LOG_LEVEL": "ERROR",
        },
        timeout=30,
    )
    response = json.loads(result.stdout)
    assert response["statusCode"] == 200
    route = json.loads(response["body"])["routing"]
    expected = float(pipeline.predict_proba([PROMPTS[0]])[0, 1])
    assert route["synthetic"] and abs(route["confidence"] - expected) <= 1e-6
    assert (route["selected_role"] == "small") == (expected >= policy.threshold)
    model.write_bytes(b"{}")
    with pytest.raises(ValueError, match="checksum"):
        load_policy(model, policy_dir, digest)
