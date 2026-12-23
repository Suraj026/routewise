from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from app.routing.compact import CompactRouter
from app.schemas import ModelRef

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline


POLICY_DIGEST = "2df182afa69fbb9882fad6cd3263663ffe35f8136a544d576c324870d4dcae4f"
Pair = tuple[ModelRef, ModelRef]


@dataclass(frozen=True)
class PolicyConfig:
    small: ModelRef
    strong: ModelRef
    pipeline: Pipeline | CompactRouter
    threshold: float | None
    word_limit: int
    seed: int = 42
    version: str = "v2"

    def probability(self, text: str) -> float:
        if isinstance(self.pipeline, CompactRouter):
            return self.pipeline.probability(text)
        return float(self.pipeline.predict_proba([text])[0, 1])


def load_router(path: Path | BytesIO, *, expected_pair: Pair) -> Pipeline:
    """Deserialize only a trusted training output or verified policy bytes."""
    import joblib
    import sklearn

    bundle = joblib.load(path)
    if bundle["version"] != 1 or bundle["sklearn_version"] != sklearn.__version__:
        raise ValueError("Incompatible router version")
    if bundle["pair"] != [model.model_dump() for model in expected_pair]:
        raise ValueError("Router model pair mismatch")
    return bundle["pipeline"]


def load_policy(
    model: Path,
    directory: Path,
    expected_digest: str,
    *,
    expected_pair: Pair | None = None,
) -> PolicyConfig:
    """Check the trusted policy, dependencies and exact bytes before Joblib loads them."""
    raw = (directory / "policy.json").read_bytes()
    if sha256(raw).hexdigest() != expected_digest:
        raise ValueError("Policy digest mismatch")
    meta = json.loads(raw)
    if meta["policy_version"] != 1 or meta["classes"] != [0, 1]:
        raise ValueError("Incompatible policy version or classes")
    threshold, word_limit = meta["threshold"], meta["word_limit"]
    if threshold is not None and (
        type(threshold) not in (float, int) or not 0 <= threshold <= 1
    ):
        raise ValueError("Invalid policy threshold")
    if type(word_limit) is not int or word_limit < 0:
        raise ValueError("Invalid word limit")
    small, strong = (ModelRef.model_validate(m) for m in meta["models"])
    pair = (small, strong)
    if small == strong or (expected_pair is not None and expected_pair != pair):
        raise ValueError("Policy model pair mismatch")
    data = model.read_bytes()
    if sha256(data).hexdigest() != meta["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    model_format = meta.get("model_format", "joblib")
    if model_format == "compact-v1":
        pipeline = CompactRouter.model_validate_json(data)
    elif model_format == "joblib":
        for name in ("joblib", "numpy", "scipy", "scikit-learn"):
            if version(name) != meta["dependencies"][name]:
                raise ValueError("Incompatible router dependencies")
        pipeline = load_router(BytesIO(data), expected_pair=pair)
        if pipeline.classes_.tolist() != [0, 1] or any(
            meta.get(key) != value for key, value in pipeline.training_metadata_.items()
        ):
            raise ValueError("Router metadata mismatch")
    else:
        raise ValueError("Unsupported router format")
    return PolicyConfig(
        small,
        strong,
        pipeline,
        threshold,
        word_limit,
        seed=meta["seed"],
        version=meta["template_version"],
    )
