import asyncio
import json
import os
from hashlib import sha256
from importlib.metadata import version

import httpx
import pytest
from pydantic import ValidationError

from app import schemas
from app.config import Settings


def test_chat_completion(chat_result):
    response = schemas.ChatResponse.from_generation(
        *chat_result, request_id="req-1", cache_status="miss"
    )
    data = response.model_dump(mode="json")
    assert data["id"] == "chatcmpl-req-1"
    assert data["object"] == "chat.completion"
    assert data["created"] > 0
    assert data["model"] == "small"
    assert data["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "  Four.\n"},
            "finish_reason": "stop",
        }
    ]
    assert data["usage"] == {
        "prompt_tokens": 8,
        "completion_tokens": 2,
        "total_tokens": 10,
    }
    route = data["routing"]
    assert route["request_id"] == "req-1"
    assert route["confidence"] == route["threshold"] == 0.75
    assert route["cache_status"] == "miss"
    assert route["estimated_cost_usd"] == "0.0001"
    assert route["cost_complete"] and not route["usage_historical"]
    assert not route["fallback_used"]
    assert "private-id" not in response.model_dump_json()


def test_unknown_usage_is_not_zero(chat_result):
    decision, answer = chat_result
    answer.usage = schemas.Usage(input_tokens=8)
    answer.estimated_cost_usd = None
    response = schemas.ChatResponse.from_generation(
        decision, answer, request_id="req-1", cache_status="bypass"
    )
    assert response.usage.prompt_tokens == 8
    assert response.usage.completion_tokens is None
    assert response.usage.total_tokens is None
    assert response.routing.estimated_cost_usd is None
    assert not response.routing.cost_complete


@pytest.mark.parametrize("field", ["id", "model", "choices", "raw_body"])
def test_reject_inconsistent_or_private_response_fields(chat_result, field):
    response = schemas.ChatResponse.from_generation(
        *chat_result, request_id="req-1", cache_status="miss"
    )
    data = response.model_dump()
    schemas.ChatResponse.model_validate(data)
    data[field] = [] if field == "choices" else "unexpected"
    with pytest.raises(ValidationError):
        schemas.ChatResponse.model_validate(data)


def test_inconsistent_usage_totals_are_rejected():
    with pytest.raises(ValidationError, match="total_tokens"):
        schemas.ChatUsage(prompt_tokens=8, completion_tokens=2, total_tokens=8)


def test_unknown_cost_cannot_be_marked_complete(chat_result):
    response = schemas.ChatResponse.from_generation(
        *chat_result, request_id="req-1", cache_status="miss"
    )
    data = response.model_dump()
    data["routing"]["estimated_cost_usd"] = None
    with pytest.raises(ValidationError, match="estimate"):
        schemas.ChatResponse.model_validate(data)


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "invalid_request"),
        (401, "unauthorized"),
        (413, "request_too_large"),
        (429, "rate_limit"),
        (502, "upstream_error"),
        (503, "unavailable"),
        (504, "timeout"),
    ],
)
def test_public_error(status, code):
    response = schemas.ErrorResponse.for_status(status, request_id="req-2")
    error = response.model_dump()["error"]
    assert error["code"] == code
    assert error["request_id"] == "req-2"
    assert error["type"] and error["message"]
    with pytest.raises(ValidationError):
        schemas.ErrorResponse(error={**error, "raw_body": "private"})


def test_unexpected_failure_has_safe_default():
    response = schemas.ErrorResponse.for_status(500, request_id="req-3")
    assert response.error.code == "internal_error"
    assert response.error.request_id == "req-3"


TOKEN = "example-test-token-1234567890-abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
CHAT = "/v1/chat/completions"
BODY = {
    "model": "routewise-auto",
    "messages": [{"role": "user", "content": "private question"}],
}


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(name)
    from app.main import create_app

    def client(token=TOKEN, mode="fixture", host="127.0.0.1", scheme="http", **options):
        settings = Settings(mode=mode, gateway_token=token, **options)
        transport = httpx.ASGITransport(app=create_app(settings), client=(host, 1234))
        return httpx.AsyncClient(transport=transport, base_url=f"{scheme}://localhost")

    return client


def assert_api_error(response, status, code):
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert TOKEN not in response.text
    assert "private question" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,path", [("GET", "/health"), ("GET", "/models"), ("POST", CHAT)]
)
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": f"Basic {TOKEN}"},
        {"Authorization": "Bearer"},
        {"Authorization": f"Bearer {TOKEN} extra"},
        [("Authorization", f"Bearer {TOKEN}"), ("Authorization", "Bearer wrong")],
    ],
)
async def test_all_routes_authenticate_before_parsing(gateway, method, path, headers):
    async with gateway() as client:
        response = await client.request(
            method, path, headers=headers, content=b'{"private question"'
        )
    assert_api_error(response, 401, "unauthorized")
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_authorized_requests_get_fresh_ids_and_no_secrets(gateway):
    headers = {"Authorization": f"bEaReR {TOKEN}", "X-Request-ID": "caller-id"}
    async with gateway() as client:
        health = await client.get("/health", headers=headers)
        models = await client.get("/models", headers=AUTH)
        rejected = await client.get("/health")
    assert health.status_code == models.status_code == 200
    assert health.json()["mode"] == "fixture"
    assert health.json()["router_available"] is False
    assert models.json()["object"] == "list"
    assert {item["id"] for item in models.json()["data"]} == {
        "routewise-small",
        "routewise-strong",
        "routewise-rule",
        "routewise-random",
    }
    assert TOKEN not in health.text + models.text
    ids = {r.headers["X-Request-ID"] for r in (health, models, rejected)}
    assert len(ids) == 3 and "caller-id" not in ids


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["fixture", "local", "aws"])
@pytest.mark.parametrize("token", [None, "", "weak", "invalid token " * 4])
async def test_invalid_configuration_never_enables_access(gateway, mode, token):
    async with gateway(token=token, mode=mode) as client:
        response = await client.get("/health", headers=AUTH)
    assert_api_error(response, 503, "unavailable")


@pytest.mark.asyncio
async def test_token_is_specific_to_this_gateway(gateway):
    async with gateway(token=TOKEN.upper()) as client:
        denied = await client.get("/health", headers=AUTH)
        accepted = await client.get(
            "/health", headers={"Authorization": f"Bearer {TOKEN.upper()}"}
        )
    assert_api_error(denied, 401, "unauthorized")
    assert accepted.status_code == 200


@pytest.mark.asyncio
async def test_only_loopback_can_use_plain_http(gateway):
    async with gateway(host="192.0.2.1") as client:
        denied = await client.get("/health", headers=AUTH)
    assert_api_error(denied, 400, "invalid_request")
    async with gateway(host="192.0.2.1", scheme="https") as client:
        accepted = await client.get("/health", headers=AUTH)
    assert accepted.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides", [{"stream": True}, {"model": "routewise-oracle"}, {"tools": []}]
)
async def test_authenticated_invalid_chat_is_sanitized(gateway, overrides):
    async with gateway() as client:
        response = await client.post(CHAT, headers=AUTH, json={**BODY, **overrides})
    assert_api_error(response, 400, "invalid_request")


@pytest.mark.asyncio
async def test_authenticated_chat_without_router_is_unavailable(gateway):
    async with gateway() as client:
        response = await client.post(CHAT, headers=AUTH, json=BODY)
    assert_api_error(response, 503, "unavailable")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "category,status,code",
    [
        ("timeout", 504, "timeout"),
        ("rate_limit", 429, "rate_limit"),
        ("temporary", 503, "unavailable"),
        ("invalid_response", 502, "upstream_error"),
        ("auth", 503, "unavailable"),
        ("invalid_request", 400, "invalid_request"),
    ],
)
async def test_provider_failures_are_sanitized(
    gateway, monkeypatch, category, status, code
):
    async def unavailable(self, request, model, timeout_s, *, request_id):
        raise schemas.ProviderError(
            schemas.ProviderFailure(
                model=model,
                category=category,
                latency_ms=1,
                upstream_request_id="sensitive-id",
            )
        )

    monkeypatch.setattr("app.routing.gateway.Gateway._generate", unavailable)
    async with gateway() as client:
        response = await client.post(
            CHAT, headers=AUTH, json={**BODY, "model": "routewise-small"}
        )
    assert_api_error(response, status, code)
    assert "sensitive-id" not in response.text


@pytest.mark.asyncio
async def test_fallback_timeout_returns_504(gateway, monkeypatch):
    async def timeout(self, request, model, timeout_s, *, request_id):
        raise TimeoutError

    monkeypatch.setattr("app.routing.gateway.Gateway._generate", timeout)
    async with gateway(
        fallback_enabled=True,
        fallback_model={"provider": "fixture", "model_id": "backup"},
    ) as client:
        response = await client.post(
            CHAT, headers=AUTH, json={**BODY, "model": "routewise-small"}
        )
    assert_api_error(response, 504, "timeout")


@pytest.mark.asyncio
async def test_request_deadline_includes_body_read(gateway):
    async def stalled_body():
        await asyncio.Event().wait()
        yield b"{}"

    async with gateway(
        request_timeout_s=0.05, primary_timeout_s=0.02, fallback_timeout_s=0.01
    ) as client:
        async with asyncio.timeout(1):
            response = await client.post(
                CHAT,
                headers={**AUTH, "Content-Type": "application/json"},
                content=stalled_body(),
            )
    assert_api_error(response, 504, "timeout")


@pytest.mark.asyncio
async def test_http_fallback_keeps_request_id(gateway, monkeypatch):
    from app.routing.gateway import Gateway

    original = Gateway._generate

    async def fail_primary(self, request, model, timeout_s, *, request_id):
        if model.model_id == "small":
            raise schemas.ProviderError(
                schemas.ProviderFailure(model=model, category="temporary", latency_ms=1)
            )
        return await original(self, request, model, timeout_s, request_id=request_id)

    monkeypatch.setattr(Gateway, "_generate", fail_primary)
    async with gateway(
        fallback_enabled=True,
        fallback_model={"provider": "fixture", "model_id": "backup"},
    ) as client:
        response = await client.post(
            CHAT, headers=AUTH, json={**BODY, "model": "routewise-small"}
        )
    assert response.status_code == 200
    route = response.json()["routing"]
    assert route["request_id"] == response.headers["X-Request-ID"]
    assert route["fallback_used"] and route["fallback_reason"] == "temporary"
    assert route["selected_model"]["model_id"] == "small"
    assert route["served_model"] == "backup"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy,words,rate,role",
    [
        ("small", 120, 0, "small"),
        ("strong", 1, 1, "strong"),
        ("rule", 94, 0, "small"),
        ("rule", 95, 1, "strong"),
        ("random", 1, 0, "strong"),
        ("random", 1, 1, "small"),
    ],
)
async def test_fixture_routes_without_artifact(gateway, strategy, words, rate, role):
    body = {
        "model": f"routewise-{strategy}",
        "messages": [
            {"role": "system", "content": "ignored " * 100},
            {"role": "user", "content": "word " * words},
        ],
    }
    async with gateway(random_small_rate=rate) as client:
        response = await client.post(CHAT, headers=AUTH, json=body)
    assert response.status_code == 200
    data = response.json()
    route = data["routing"]
    assert route["request_id"] == response.headers["X-Request-ID"]
    assert route["strategy"] == strategy
    assert route["selected_role"] == role
    assert route["selected_model"] == {"provider": "fixture", "model_id": role}
    assert data["model"] == route["served_model"] == role
    assert route["served_provider"] == "fixture" and route["synthetic"]
    assert route["confidence"] is route["threshold"] is None
    assert route["routing_ms"] >= 0
    assert route["cache_status"] == "miss" and not route["fallback_used"]
    assert route["estimated_cost_usd"] == "0"
    assert "synthetic" in data["choices"][0]["message"]["content"].lower()


@pytest.mark.asyncio
async def test_authenticated_cache_hit(gateway, frozen_router):
    _, options = frozen_router
    async with gateway(**options) as client:
        first = await client.post(CHAT, headers=AUTH, json=BODY)
        assert_api_error(await client.post(CHAT, json=BODY), 401, "unauthorized")
        second = await client.post(
            CHAT, headers=AUTH, json={**BODY, "temperature": 0.0}
        )
    assert first.status_code == second.status_code == 200
    a, b = first.json(), second.json()
    assert a["routing"]["cache_status"] == "miss"
    assert b["routing"]["cache_status"] == "hit"
    assert a["id"] != b["id"]
    assert b["routing"]["request_id"] == second.headers["X-Request-ID"]
    assert b["routing"]["usage_historical"]
    assert a["choices"] == b["choices"]
    assert b["routing"]["estimated_cost_usd"] == "0"


@pytest.fixture
def frozen_router(tmp_path, training_rows):
    from training.train import fit, save_router

    pair = tuple(
        schemas.ModelRef(provider="fixture", model_id=i) for i in ("small", "large")
    )
    pipeline = fit(training_rows)
    path = tmp_path / "router.joblib"
    save_router(path, pipeline, pair=pair)
    metadata = {
        **pipeline.training_metadata_,
        "policy_version": 1,
        "classes": [0, 1],
        "models": [m.model_dump() for m in pair],
        "threshold": 0.75,
        "word_limit": 3,
        "dependencies": {
            name: version(name) for name in ("joblib", "numpy", "scikit-learn", "scipy")
        },
        "model_sha256": sha256(path.read_bytes()).hexdigest(),
    }
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(metadata))
    return pipeline, {
        "router_path": path,
        "policy_dir": tmp_path,
        "policy_digest": sha256(policy.read_bytes()).hexdigest(),
    }


@pytest.mark.asyncio
async def test_auto_uses_frozen_classifier_and_exact_last_text(gateway, frozen_router):
    pipeline, options = frozen_router
    text = "  What is 1 plus 2?\n"
    expected = float(pipeline.predict_proba([text])[0, 1])
    body = {
        **BODY,
        "messages": [
            {"role": "user", "content": "unrelated " * 80},
            {"role": "assistant", "content": "previous answer"},
            {"role": "user", "content": text},
        ],
    }
    async with gateway(**options, routing_threshold=0.5) as client:
        # Loading is a startup operation. Repeated requests use the verified copy.
        options["router_path"].unlink()
        assert (await client.get("/health", headers=AUTH)).json()["router_available"]
        aliases = (await client.get("/models", headers=AUTH)).json()["data"]
        assert len(aliases) == 5 and "routewise-auto" in {
            item["id"] for item in aliases
        }
        response = await client.post(CHAT, headers=AUTH, json=body)
        rule = await client.post(
            CHAT, headers=AUTH, json={**body, "model": "routewise-rule"}
        )
    assert response.status_code == 200
    route = response.json()["routing"]
    assert route["strategy"] == "intelligent"
    assert route["threshold"] == 0.75
    assert route["confidence"] == pytest.approx(expected)
    assert route["selected_role"] == ("small" if expected >= 0.75 else "strong")
    assert route["router_version"] == options["policy_digest"]
    assert rule.json()["model"] == "large"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "problem",
    ["policy", "model", "pair", "dependencies", "threshold", "word_limit", "classes"],
)
async def test_incompatible_artifact_disables_only_auto(
    gateway, frozen_router, monkeypatch, problem
):
    import joblib

    _, options = frozen_router
    policy = options["policy_dir"] / "policy.json"
    if problem == "policy":
        policy.write_text("{}")
    elif problem == "model":
        options["router_path"].write_bytes(b"changed")
    elif problem == "pair":
        options.update(
            small_model={"provider": "fixture", "model_id": "different"},
            strong_model={"provider": "fixture", "model_id": "large"},
        )
    else:
        metadata = json.loads(policy.read_bytes())
        if problem == "dependencies":
            metadata["dependencies"]["scikit-learn"] = "0.1"
        else:
            metadata[problem] = {"threshold": 1.1, "word_limit": -1, "classes": [1, 0]}[
                problem
            ]
        policy.write_text(json.dumps(metadata))
        options["policy_digest"] = sha256(policy.read_bytes()).hexdigest()

    def unexpected_load(*args, **kwargs):
        pytest.fail("Unverified artifact was deserialized")

    monkeypatch.setattr(joblib, "load", unexpected_load)
    async with gateway(**options) as client:
        assert not (await client.get("/health", headers=AUTH)).json()[
            "router_available"
        ]
        aliases = (await client.get("/models", headers=AUTH)).json()["data"]
        assert "routewise-auto" not in {item["id"] for item in aliases}
        assert_api_error(
            await client.post(CHAT, headers=AUTH, json=BODY), 503, "unavailable"
        )
        manual = await client.post(
            CHAT, headers=AUTH, json={**BODY, "model": "routewise-small"}
        )
        assert manual.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["local", "aws"])
async def test_no_simulated_inference_outside_fixture_mode(gateway, mode):
    async with gateway(mode=mode) as client:
        assert_api_error(await client.get("/health", headers=AUTH), 503, "unavailable")
        assert (await client.get("/models", headers=AUTH)).json()["data"] == []
        response = await client.post(
            CHAT, headers=AUTH, json={**BODY, "model": "routewise-small"}
        )
    assert_api_error(response, 503, "unavailable")


@pytest.mark.asyncio
async def test_invalid_prediction_never_selects_a_model(
    gateway, frozen_router, monkeypatch
):
    import numpy as np
    from sklearn.pipeline import Pipeline

    _, options = frozen_router
    async with gateway(**options) as client:
        monkeypatch.setattr(
            Pipeline, "predict_proba", lambda self, texts: np.array([[np.nan, np.nan]])
        )
        assert_api_error(
            await client.post(CHAT, headers=AUTH, json=BODY), 503, "unavailable"
        )
