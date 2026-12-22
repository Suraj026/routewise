import json
import os
from contextlib import asynccontextmanager
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import boto3
import pytest

from app.config import Settings
from app.routing.artifacts import PolicyConfig
from evals import live
from evals.runner import RateLimits

URL = "https://langfuse.test"
OBSERVATIONS = URL + "/api/public/v2/observations"


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in os.environ.copy():
        if name.upper().startswith("ROUTEWISE_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(
        boto3, "client", Mock(side_effect=AssertionError("Unexpected AWS call"))
    )
    small, strong = live.study.experiment().models
    monkeypatch.setattr(
        live,
        "load_policy",
        lambda *a, **kw: PolicyConfig(small, strong, None, 0.75, 94),
    )
    return Settings(
        langfuse_base_url=URL,
        langfuse_project_id="project",
        langfuse_enabled=True,
        langfuse_secret_key="test-private-key",
        gateway_token="old-private-key",
    )


def test_offline_estimate_uses_study_pair(config, respx_mock):
    settings = live.study_settings(config)
    assert settings.mode == "local" and settings.aws_region == "us-west-2"
    assert settings.gateway_token != config.gateway_token
    assert not config.live_enabled and settings.live_enabled
    report = live.estimate(settings)
    assert report["planned"] == 60
    assert Decimal(report["reserved_usd"]) == Decimal("0.067584")
    assert "private-key" not in json.dumps(report)
    config.fallback_enabled = True
    config.fallback_model = settings.strong_model
    with_backup = live.estimate(live.study_settings(config))
    assert Decimal(with_backup["reserved_usd"]) == Decimal("0.113664")
    assert not respx_mock.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "enabled,budget", [(False, "1"), (True, "NaN"), (True, "0.001")]
)
async def test_no_external_calls_without_approval(
    config, enabled, budget, respx_mock, tmp_path
):
    with pytest.raises(ValueError):
        await live.run(config, tmp_path / "run", live=enabled, budget=Decimal(budget))
    assert not respx_mock.calls and not (tmp_path / "run").exists()


@pytest.mark.asyncio
async def test_bad_langfuse_credentials_stop_before_bedrock(
    config, respx_mock, tmp_path
):
    respx_mock.get(OBSERVATIONS).respond(401, json={"error": "private error"})
    with pytest.raises(ValueError, match="Langfuse") as exc:
        await live.run(config, tmp_path / "run", live=True, budget=Decimal("0.1"))
    assert "private" not in str(exc.value)
    assert not (tmp_path / "run").exists()


@pytest.mark.asyncio
async def test_missing_secret_stops_live_run(config, respx_mock, tmp_path):
    config.langfuse_secret_key = None
    with pytest.raises(ValueError, match="Langfuse"):
        await live.run(config, tmp_path / "run", live=True, budget=Decimal("0.1"))
    assert not respx_mock.calls


@pytest.mark.asyncio
async def test_run_checks_quota_uses_same_token_and_closes(
    config, respx_mock, tmp_path, monkeypatch
):
    respx_mock.get(OBSERVATIONS).respond(200, json={"data": [], "meta": {}})
    limits = RateLimits(requests_per_minute=60, tokens_per_minute=1000000)
    check = Mock(return_value={"model": limits})
    monkeypatch.setattr(live, "preflight", check)
    seen = []

    @asynccontextmanager
    async def fake_server(settings):
        seen.append(settings.gateway_token)
        try:
            yield "http://127.0.0.1:12345"
        finally:
            seen.append("closed")

    monkeypatch.setattr(live, "loopback", fake_server)
    probe = AsyncMock()
    monkeypatch.setattr(live, "probe", probe)
    await live.run(config, tmp_path / "run", live=True, budget=Decimal("0.1"))
    options = probe.await_args.kwargs
    assert seen == [options["settings"].gateway_token, "closed"]
    assert len(seen[0].get_secret_value()) >= 32
    assert options["live"] and options["interval_s"] == 1
    assert options["budget_usd"] == Decimal("0.1")
    assert check.call_args.kwargs["models"] == live.study.experiment().models
    assert len(respx_mock.calls) == 1


def trace(tid, names):
    return [
        {
            "id": "root",
            "traceId": tid,
            "type": "SPAN",
            "name": "routewise.chat",
            "parentObservationId": None,
        }
    ] + [
        {
            "id": name,
            "traceId": tid,
            "type": "GENERATION" if name in ("primary", "fallback") else "SPAN",
            "name": "routewise." + name,
            "parentObservationId": "root",
        }
        for name in ("routing", "cache", *names)
    ]


@pytest.mark.asyncio
async def test_trace_command_loads_dotenv_and_verifies_one_fixture_chat(
    config, tmp_path, respx_mock
):
    from argparse import Namespace

    (tmp_path / ".env").write_text(
        "ROUTEWISE_MODE=local\nROUTEWISE_LIVE_ENABLED=true\n"
        "ROUTEWISE_LANGFUSE_ENABLED=true\n"
        f"ROUTEWISE_LANGFUSE_BASE_URL={URL}\n"
        "ROUTEWISE_LANGFUSE_SECRET_KEY=test-private-key\n"
        "ROUTEWISE_LANGFUSE_PROJECT_ID=project\n"
    )
    post = respx_mock.post(URL + "/api/public/otel/v1/traces").respond(200, json={})

    def read(request):
        tid = request.url.params["traceId"]
        return live.httpx.Response(200, json={"data": trace(tid, ["primary"])})

    respx_mock.get(OBSERVATIONS).mock(side_effect=read)
    result = await live.execute(Namespace(command="trace"))
    assert post.call_count == 1 and len(respx_mock.calls) == 2
    request = post.calls[0].request
    assert request.headers["authorization"] == "Bearer test-private-key"
    assert request.headers["langfuse-project-id"] == "project"
    spans = json.loads(request.content)["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert spans[0]["name"] == "routewise.chat"
    assert b'"stringValue":"fixture"' in request.content
    assert result["trace_id"] == spans[0]["traceId"]
    assert result["verified"] is True
    assert "test-private-key" not in json.dumps(result)


@pytest.mark.asyncio
async def test_trace_command_disabled_stays_offline(config, respx_mock):
    config.langfuse_enabled = False
    with pytest.raises(ValueError, match="ROUTEWISE_LANGFUSE_ENABLED"):
        await live.trace_check(config)
    assert not respx_mock.calls


@pytest.mark.asyncio
async def test_readback_matches_ids_and_checks_cached_and_fallback_spans(
    config, respx_mock, tmp_path
):
    ids = [c * 32 for c in "abcdef"]
    rows = [
        {
            "request_id": tid,
            "trace_id": tid,
            "attempts": attempts,
            "cache_status": "hit" if not attempts else "miss",
        }
        for tid, attempts in zip(
            ids,
            [[], ["temporary", "success"], ["success"], [], ["success"], ["success"]],
            strict=True,
        )
    ]
    summary = {
        "run_id": "sample",
        "started_at": "2026-12-22T12:00:00Z",
        "finished_at": "2026-12-22T12:02:00Z",
        "attempted": len(rows),
        "planned": len(rows),
        "profile": {"tracing_enabled": True},
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "ledger.jsonl").write_text(
        "\n".join(json.dumps(row) for row in [{"run_id": "sample"}, *rows])
    )
    broken = trace(ids[5], ["primary"])
    broken[-1]["parentObservationId"] = "foreign"
    page = (
        trace(ids[0], [])
        + trace(ids[1], ["primary", "fallback"])
        + trace(ids[3], ["primary"])
        + trace(ids[4], ["primary"])
        + broken
    )
    route = respx_mock.get(OBSERVATIONS).mock(
        side_effect=[
            live.httpx.Response(200, json={"data": [], "meta": {"cursor": "more"}}),
            live.httpx.Response(
                200, json={"data": page + trace("unrelated", []), "meta": {}}
            ),
        ]
    )
    result = await live.verify(config, tmp_path)
    assert route.call_count == 2
    assert route.calls[1].request.url.params["cursor"] == "more"
    assert route.calls[1].request.url.params["fields"] == "core,basic"
    assert result["verified"] == 3 and result["missing"] == [ids[2]]
    assert result["mismatched"] == [ids[3], ids[5]]
    assert result["complete"] is False
    output = (tmp_path / "traces.json").read_text()
    assert "test-private-key" not in output and "unrelated" not in output


def test_extra_generation_for_cached_reply_is_not_verified():
    row = {"attempts": ["success"], "cache_status": "hit"}
    assert not live.matches(row, trace("abc", ["primary"]))


@pytest.mark.asyncio
async def test_reject_preexisting_output_before_network(config, tmp_path, respx_mock):
    with pytest.raises(FileExistsError):
        await live.run(config, tmp_path, live=True, budget=Decimal("0.10"))
    assert not respx_mock.calls


@pytest.mark.asyncio
async def test_no_trace_check_for_untraced_run(config, tmp_path, respx_mock):
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {"run_id": "demo", "attempted": 0, "profile": {"tracing_enabled": False}}
        )
    )
    (tmp_path / "ledger.jsonl").write_text('{"run_id":"demo"}\n')
    with pytest.raises(ValueError, match="disabled"):
        await live.verify(config, tmp_path)
    assert not respx_mock.calls
