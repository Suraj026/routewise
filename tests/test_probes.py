import json
import os
from decimal import Decimal
from unittest.mock import Mock

import httpx
import pytest

from app.config import Settings
from app.routing.artifacts import PolicyConfig
from app.routing.gateway import Gateway
from app.schemas import ModelRef, ProviderError, ProviderFailure
from evals.probes import LiveProbe, probe, summarize, workload

TOKEN = "fixture-probe-gateway-token-123456789"
URL = "http://127.0.0.1:8000"


@pytest.fixture
def setup(monkeypatch, tmp_path, training_rows):
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(name)
    from app.main import create_app
    from training.train import fit

    policy = PolicyConfig(
        ModelRef(provider="fixture", model_id="small"),
        ModelRef(provider="fixture", model_id="strong"),
        fit(training_rows),
        0.5,
        94,
    )
    monkeypatch.setattr("app.routing.gateway.load_policy", lambda *a, **kw: policy)
    settings = Settings(
        gateway_token=TOKEN,
        log_level="CRITICAL",
        fallback_enabled=True,
        fallback_model={"provider": "fixture", "model_id": "backup"},
    )
    return settings, httpx.ASGITransport(app=create_app(settings))


def test_workload_is_matched_and_reproducible():
    tasks = workload(42, "namespace")
    assert tasks == workload(42, "namespace") != workload(43, "namespace")
    assert tasks[:40] == workload(42, "other")[:40]
    assert tasks[40:] != workload(42, "other")[40:]
    for role in ("strong", "intelligent"):
        texts = {t.prompt for t in tasks[:40] if t.strategy == role}
        assert len(texts) == 20
        assert texts == {t.prompt for t in tasks[:40]}
    assert len({t.prompt for t in tasks[40:]}) == 10
    assert [t.prompt for t in tasks[40:50]] == [t.prompt for t in tasks[50:]]


@pytest.mark.asyncio
async def test_probe_lifecycle(setup, tmp_path, monkeypatch):
    settings, transport = setup
    calls = []
    original = Gateway._generate

    async def counted(self, request, model, timeout_s, *, request_id):
        calls.append((request.routing_text, request.max_tokens, request.temperature))
        return await original(self, request, model, timeout_s, request_id=request_id)

    monkeypatch.setattr(Gateway, "_generate", counted)
    out = tmp_path / "run"
    rows = await probe(URL, 42, settings=settings, transport=transport, output=out)
    assert len(rows) == len({r.request_id for r in rows}) == 60
    assert len(calls) == 50 and len(set(calls)) == 30
    assert [r.cache_status for r in rows] == ["bypass"] * 40 + ["miss"] * 10 + [
        "hit"
    ] * 10
    assert all(
        r.wall_ms >= 0 and r.routing_ms >= 0 and r.environment == "fixture"
        for r in rows
    )
    assert all(r.attempts == [] and r.estimated_cost_usd == 0 for r in rows[-10:])
    report = json.loads((out / "summary.json").read_text())
    assert report["matched_pairs"] == 20
    assert report["cache_hit_rate"] == 0.5 and report["repeat_hits"] == 10
    assert report["success_rate"] == 1 and report["fallback_success_rate"] is None
    assert report["latency"]["strong"]["count"] == 20
    assert report["latency"]["intelligent"]["p95_ms"] > 0
    for path in out.iterdir():
        text = path.read_text()
        assert (
            TOKEN not in text
            and "Synthetic fixture" not in text
            and calls[0][0] not in text
        )
    with pytest.raises(FileExistsError):
        await probe(URL, 42, settings=settings, transport=transport, output=out)
    assert len(calls) == 50


@pytest.mark.asyncio
async def test_fallback_denominators(setup, monkeypatch):
    settings, transport = setup
    original = Gateway._generate
    failures = iter(
        ["temporary", None, "rate_limit", "connection", "timeout", None, "auth"]
    )

    async def faults(self, request, model, timeout_s, *, request_id):
        failure = next(failures, None)
        if failure:
            raise ProviderError(
                ProviderFailure(model=model, category=failure, latency_ms=1)
            )
        return await original(self, request, model, timeout_s, request_id=request_id)

    monkeypatch.setattr(Gateway, "_generate", faults)
    rows = await probe(URL, 42, settings=settings, transport=transport)
    assert rows[0].fallback_succeeded and rows[0].attempts == ["temporary", "success"]
    assert (
        rows[1].attempts == ["rate_limit", "connection"] and rows[1].http_status == 503
    )
    assert rows[2].attempts == ["timeout", "success"]
    assert rows[3].attempts == ["auth"] and not rows[3].fallback_attempted
    report = summarize(rows)
    assert report["fallback_success_rate"] == 2 / 3
    assert report["success_rate"] == 58 / 60
    assert report["matched_pairs"] == 18


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://remote.example",
        "https://user@example.test",
        "https://example.test/?key=secret",
    ],
)
async def test_refuse_unsafe_urls(url, setup):
    settings, _ = setup
    sender = Mock()
    with pytest.raises(ValueError):
        await probe(url, 42, settings=settings, transport=httpx.MockTransport(sender))
    sender.assert_not_called()


@pytest.mark.asyncio
async def test_missing_router_fails_before_chat(setup, monkeypatch):
    from app.main import create_app

    settings, _ = setup
    monkeypatch.setattr("app.routing.gateway.load_policy", lambda *args, **kw: None)
    with pytest.raises(ValueError, match="router"):
        await probe(
            URL,
            42,
            settings=settings,
            transport=httpx.ASGITransport(app=create_app(settings)),
        )


def test_summary_excludes_unmatched_failures():
    rows = [
        LiveProbe(
            probe_id=f"{role}-{i}",
            pair_id=i,
            scenario="latency",
            environment="fixture",
            strategy=role,
            wall_ms=i + 1,
            http_status=200,
            routing_ms=0.5,
            cache_status="bypass",
            attempts=["success"],
        )
        for role in ("strong", "intelligent")
        for i in range(20)
    ]
    report = summarize(rows)
    assert report["latency"]["strong"]["p95_ms"] == 19
    assert report["latency"]["intelligent"]["mean_ms"] == 10.5
    rows[0].error = "timeout"
    assert summarize(rows)["latency"]["intelligent"]["count"] == 19


@pytest.mark.asyncio
async def test_no_store_and_profile_change(setup):
    _settings, transport = setup
    body = {
        "model": "routewise-auto",
        "messages": [{"role": "user", "content": "hello"}],
    }
    async with httpx.AsyncClient(
        base_url=URL, transport=transport, headers={"Authorization": f"Bearer {TOKEN}"}
    ) as client:
        path = "/v1/chat/completions"
        wrong = await client.post(
            path, json=body, headers={"X-RouteWise-Probe": "stale"}
        )
        assert wrong.status_code == 400
        for headers, status in [
            ({"Cache-Control": "no-store"}, "bypass"),
            ({}, "miss"),
            ({"Cache-Control": "no-store"}, "bypass"),
            ({}, "hit"),
        ]:
            result = await client.post(path, headers=headers, json=body)
            assert result.json()["routing"]["cache_status"] == status


@pytest.mark.asyncio
async def test_live_guard_reserves_fallback_before_dispatch(setup, tmp_path):
    settings, _ = setup
    profile = {
        "id": "f" * 64,
        "mode": "local",
        "reservation_usd": "0.002",
        "max_tokens": 256,
        "cache_enabled": True,
    }
    posts = []

    def send(request):
        if request.method == "GET":
            return httpx.Response(
                200, json={"mode": "local", "router_available": True, "probe": profile}
            )
        posts.append(request)
        assert (tmp_path / "paid" / "ledger.jsonl").read_text().strip().splitlines()[-1]
        raise httpx.ReadTimeout("private timeout")

    options = {
        "settings": settings,
        "transport": httpx.MockTransport(send),
        "output": tmp_path / "paid",
    }
    for kwargs in ({}, {"live": True}, {"live": True, "budget_usd": Decimal("0.119")}):
        with pytest.raises(ValueError):
            await probe(URL, 42, **kwargs, **options)
    assert not posts
    rows = await probe(URL, 42, live=True, budget_usd=Decimal("0.12"), **options)
    assert len(posts) == len(rows) == 60
    assert all(r.error == "timeout" and r.fallback_attempted is None for r in rows)
    assert summarize(rows)["success_rate"] == 0
    assert "private timeout" not in (tmp_path / "paid" / "ledger.jsonl").read_text()


def test_quote_includes_distinct_backup(setup):
    settings, _ = setup
    gateway = Gateway(settings)
    gateway.live = Mock()
    gateway.live.cost.side_effect = lambda model, usage: {
        "small": Decimal("0.003"),
        "strong": Decimal("0.002"),
        "backup": Decimal("0.004"),
    }[model.model_id]
    assert Decimal(gateway.probe_profile()["reservation_usd"]) == Decimal("0.007")
    gateway.live.cost.return_value = None
    gateway.live.cost.side_effect = None
    assert gateway.probe_profile()["reservation_usd"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "profile",
    [
        {},
        {"reservation_usd": None},
        {"reservation_usd": "NaN"},
        {"cache_enabled": False},
        {"id": "bad"},
        {"mode": "fixture"},
        {"max_tokens": 1024},
    ],
)
async def test_invalid_profile_stops_without_dispatch(setup, profile):
    settings, _ = setup

    def send(request):
        assert request.method == "GET"
        return httpx.Response(
            200,
            json={
                "mode": "local",
                "router_available": True,
                "probe": {
                    "id": "a" * 64,
                    "mode": "local",
                    "max_tokens": 256,
                    "cache_enabled": True,
                    "reservation_usd": "0.001",
                    **profile,
                }
                if profile
                else {},
            },
        )

    with pytest.raises(ValueError):
        await probe(
            URL,
            42,
            settings=settings,
            transport=httpx.MockTransport(send),
            live=True,
            budget_usd=Decimal(1),
        )


@pytest.mark.asyncio
async def test_unusable_response_is_not_a_success(setup, tmp_path):
    settings, _ = setup
    profile = {
        "id": "a" * 64,
        "mode": "fixture",
        "max_tokens": 256,
        "cache_enabled": True,
        "reservation_usd": "0",
        "unexpected": "sensitive-value",
    }

    def send(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                json={"mode": "fixture", "router_available": True, "probe": profile},
            )
        return httpx.Response(200, json={"bad": "private error"})

    rows = await probe(
        URL,
        42,
        settings=settings,
        transport=httpx.MockTransport(send),
        output=tmp_path / "invalid",
    )
    assert all(r.error == "invalid_response" for r in rows)
    assert summarize(rows)["matched_pairs"] == 0
    for path in (tmp_path / "invalid").iterdir():
        assert "sensitive-value" not in path.read_text()
        assert "private error" not in path.read_text()
