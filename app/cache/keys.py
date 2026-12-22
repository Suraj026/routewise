import json
from hashlib import sha256

from app.config import Settings
from app.schemas import ChatRequest, Decision


def cache_key(
    request: ChatRequest,
    decision: Decision,
    settings: Settings,
    *,
    endpoint_id: str,
    prompt_version: str,
    word_limit: int,
    tenant: str = "demo",
) -> str:
    """Hash effective inputs, preserving message order and exact whitespace."""
    identity = {
        "version": 1,
        "tenant": tenant,
        "endpoint": endpoint_id,
        "prompt_version": prompt_version,
        "request": request.model_dump(mode="json"),
        "decision": decision.model_dump(
            mode="json",
            include={
                "strategy",
                "selected_role",
                "selected_model",
                "threshold",
                "router_version",
            },
        ),
        "word_limit": word_limit,
        "settings": settings.model_dump(
            mode="json",
            include={
                "mode",
                "aws_region",
                "service_tier",
                "small_model",
                "strong_model",
                "fallback_enabled",
                "fallback_model",
                "random_small_rate",
                "cache_ttl_s",
            },
        ),
    }
    payload = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(payload.encode()).hexdigest()
