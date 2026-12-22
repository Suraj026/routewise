import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.providers.pricing import load_prices
from app.schemas import Generation, ModelRef, ProviderError, ProviderFailure, Usage
from evals import manifest, runner
from evals.contracts import Experiment, Question
from evals.prompts import prompt_digest, render_prompt
from evals.store import (
    BudgetExceeded,
    RetryDeferred,
    RunStore,
    UnresolvedAttempt,
    read_matrix,
)

pytestmark = pytest.mark.asyncio


def success(request, model, timeout_s, *, request_id):
    return Generation(
        model=model,
        request_id=request_id,
        text="#### 4",
        finish_reason="stop",
        usage=Usage(input_tokens=20, output_tokens=2),
        latency_ms=10,
    )


def error(model, category, delay=None):
    return ProviderError(
        ProviderFailure(
            model=model,
            category=category,
            retry_after_s=delay,
            latency_ms=1,
        )
    )


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prices = load_prices(
        Path(__file__).resolve().parents[1] / "config/pricing.example.json"
    )
    models = [p.model for p in prices.values()]
    rows = []
    for i in range(2):
        stem = f"What is {i} + {4 - i}?"
        rows.append(
            Question(
                dataset="gsm8k",
                source_config="main",
                source_revision=manifest.SOURCE_REVISIONS["gsm8k"],
                source_split="train",
                source_index=i,
                split="pilot",
                question=stem,
                ground_truth="4",
                content_digest=prompt_digest(stem),
                rendered_prompt_digest=prompt_digest(render_prompt(stem, None)),
            )
        )
    monkeypatch.setattr(
        manifest, "build_manifest", lambda seed, size, template_version: rows
    )
    digest = manifest.freeze_manifest("questions")
    run = Experiment(
        run_id="experiment",
        models=tuple(models),
        synthetic=True,
        source_revisions=manifest.SOURCE_REVISIONS,
        manifest_digest=digest,
        endpoint_ids={"fixture": "local"},
        region="us-east-1",
        service_tier="standard",
        temperature=0.0,
        max_tokens={"mmlu": 100, "gsm8k": 100},
        template_version="v1",
        extractor_version="v1",
        price_snapshot_id="fixture-v1",
        software_revision="test",
    )
    provider = AsyncMock(spec=["count_tokens", "complete"])
    provider.count_tokens = AsyncMock(return_value=20)
    provider.complete = AsyncMock(side_effect=success)
    return {
        "run": run,
        "rows": rows,
        "models": models,
        "providers": {"fixture": provider},
        "prices": prices,
        "budget_usd": Decimal("0.01"),
        "manifest_id": "questions",
    }


@pytest.fixture
def provider(job):
    return job["providers"]["fixture"]


def reopen(job):
    return RunStore(job["run"], job["prices"], budget_usd=job["budget_usd"])


@pytest.fixture
def clock(monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(runner, "_now", lambda: start + timedelta(seconds=sum(sleeps)))
    monkeypatch.setattr(runner, "monotonic", lambda: sum(sleeps))
    monkeypatch.setattr(runner, "sleep", sleep)
    return sleeps


async def test_rotates_models_and_skips_completed(job, provider):
    await runner.collect(**job)
    calls = provider.complete.await_args_list
    small, strong = job["models"]
    assert [call.args[1] for call in calls] == [small, strong, strong, small]
    assert calls[0].args[0] == calls[1].args[0]
    assert calls[0].args[0] != calls[2].args[0]
    assert all(0 < call.args[2] <= 30 for call in calls)
    assert len({call.kwargs["request_id"] for call in calls}) == 4
    assert len(read_matrix("experiment")) == 4
    provider.reset_mock()
    await runner.collect(**job)
    provider.complete.assert_not_called()
    provider.count_tokens.assert_not_called()


async def test_resume_after_dispatch(job, provider):
    provider.complete.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await runner.collect(**job)
    with pytest.raises(UnresolvedAttempt):
        await runner.collect(**job)
    assert provider.complete.call_count == 1
    assert provider.count_tokens.call_count == 1
    assert reopen(job).history()[0].request_status == "unknown"
    assert read_matrix("experiment") == []


async def test_capped_retries_and_no_fallback(job, provider, clock):
    async def fail_small(request, model, timeout_s, *, request_id):
        if model.model_id == "small":
            raise error(model, "temporary")
        return success(request, model, timeout_s, request_id=request_id)

    provider.complete.side_effect = fail_small
    await runner.collect(**job)
    assert provider.complete.call_count == 8
    assert provider.count_tokens.call_count == 4
    assert len(clock) == 4
    assert 1 <= clock[0] <= 1.5 and 2 <= clock[1] <= 2.5
    rows = read_matrix("experiment")
    assert [r.attempt.attempt_number for r in rows] == [3, 1, 1, 3]
    assert rows[0].to_record()["is_correct"] is None


async def test_retry_after_and_deadline(job, provider, clock):
    async def limit_once(*args, **kwargs):
        if provider.complete.call_count == 1:
            raise error(args[1], "rate_limit", 7)
        return success(*args, **kwargs)

    provider.complete.side_effect = limit_once
    await runner.collect(**job, cell_timeout_s=10)
    assert clock == [7]
    assert provider.complete.await_args_list[1].args[2] == 3
    assert read_matrix("experiment")[0].attempt.attempt_number == 2


async def test_long_wait_persists_across_restart(job, provider, clock):
    provider.complete.side_effect = error(job["models"][0], "rate_limit", 3600)
    for _ in range(2):
        with pytest.raises(RetryDeferred):
            await runner.collect(**job)
    assert clock == []
    assert provider.complete.call_count == provider.count_tokens.call_count == 1
    assert read_matrix("experiment") == []
    clock.append(3600)
    provider.complete.side_effect = success
    await runner.collect(**job)
    assert read_matrix("experiment")[0].attempt.attempt_number == 2


async def test_attempt_timeout(job, provider):
    async def slow(*args, **kwargs):
        await asyncio.sleep(10)

    provider.complete.side_effect = slow
    with pytest.raises(RetryDeferred):
        await runner.collect(**job, attempt_timeout_s=0.015, cell_timeout_s=0.5)
    assert reopen(job).history()[0].result.category == "timeout"
    assert provider.complete.call_count == 1


@pytest.mark.parametrize("category", ["auth", "quota"])
async def test_stop_for_credentials_or_quota(job, provider, category):
    provider.complete.side_effect = error(job["models"][0], category)
    with pytest.raises(ProviderError, match=category):
        await runner.collect(**job)
    assert provider.complete.call_count == 1
    assert read_matrix("experiment")[0].to_record()["is_correct"] is None


async def test_model_specific_pacing(job, clock):
    limits = {
        ("fixture", "small"): runner.RateLimits(
            requests_per_minute=10, tokens_per_minute=12000
        ),
        ("fixture", "strong"): runner.RateLimits(
            requests_per_minute=60, tokens_per_minute=1800
        ),
    }
    await runner.collect(**job, limits=limits)
    assert clock == [4, 2]


async def test_budget_stop_before_inference(job, provider):
    job["budget_usd"] = Decimal("0.000219")
    with pytest.raises(BudgetExceeded):
        await runner.collect(**job)
    provider.complete.assert_not_called()
    assert reopen(job).history() == []


async def test_reservation_is_not_reported_usage(job, provider):
    job["run"].input_reservation_tokens = 4096
    job["budget_usd"] = Decimal(1)
    await runner.collect(**job)
    provider.count_tokens.assert_not_called()
    row = read_matrix("experiment")[0].to_record()
    assert row["input_tokens"] == 20
    assert row["estimated_cost"] == Decimal("0.000024")
    job["run"].input_reservation_tokens = 2048
    with pytest.raises(ValueError, match="mismatch"):
        await runner.collect(**job)


async def test_reservation_excess_stops_and_blocks_resume(job, provider):
    job["run"].input_reservation_tokens = 19
    for _ in range(2):
        with pytest.raises(BudgetExceeded, match="allowance"):
            await runner.collect(**job)
    assert provider.complete.call_count == 1
    assert read_matrix("experiment")[0].to_record()["input_tokens"] == 20


async def test_reservation_counts_against_budget(job, provider):
    job["run"].input_reservation_tokens = 4096
    job["budget_usd"] = Decimal("0.004295")
    with pytest.raises(BudgetExceeded):
        await runner.collect(**job)
    provider.complete.assert_not_called()
    provider.count_tokens.assert_not_called()


@pytest.mark.parametrize("value", [None, True, 0, -1])
async def test_missing_input_counts(job, provider, value):
    provider.count_tokens.return_value = value
    with pytest.raises(ValueError, match="token"):
        await runner.collect(**job)
    provider.complete.assert_not_called()
    assert reopen(job).history() == []


@pytest.mark.parametrize(
    "change",
    [
        "seed",
        "digest",
        "row",
        "order",
        "test",
        "model",
        "empty",
        "price",
        "provider",
        "synthetic",
        "timeout",
    ],
)
async def test_preflight_rejects_before_requests(job, provider, change):
    if change == "seed":
        job["run"].seed = 100
    elif change == "digest":
        job["run"].manifest_digest = "0" * 64
    elif change == "row":
        job["rows"][1] = job["rows"][1].model_copy(update={"ground_truth": "5"})
    elif change == "order":
        job["rows"].reverse()
    elif change == "test":
        job["rows"][0] = job["rows"][0].model_copy(update={"split": "test"})
    elif change == "model":
        job["models"].reverse()
    elif change == "empty":
        job["rows"] = []
    elif change == "price":
        job["prices"].clear()
    elif change == "provider":
        job["providers"] = {}
    elif change == "synthetic":
        job["run"].synthetic = False
        job["allow_live"] = True
    else:
        job["cell_timeout_s"] = float("nan")
    with pytest.raises(TypeError if change == "provider" else ValueError):
        await runner.collect(**job)
    provider.complete.assert_not_called()
    provider.count_tokens.assert_not_called()


async def test_live_requires_opt_in_and_limits(job, provider):
    models = [ModelRef(provider="bedrock", model_id=m.model_id) for m in job["models"]]
    job["run"] = job["run"].model_copy(
        update={
            "models": tuple(models),
            "synthetic": False,
            "endpoint_ids": {"bedrock": "regional"},
        }
    )
    job.update(models=models, providers={"bedrock": provider})
    with pytest.raises(ValueError, match="live"):
        await runner.collect(**job)
    with pytest.raises(ValueError, match="live"):
        await runner.collect(**job, allow_live="false")
    with pytest.raises(ValueError, match="limit"):
        await runner.collect(**job, allow_live=True)
    provider.count_tokens.assert_not_called()


async def test_request_larger_than_token_quota(job, provider):
    limits = {
        ("fixture", "small"): runner.RateLimits(
            requests_per_minute=10, tokens_per_minute=119
        )
    }
    with pytest.raises(ValueError, match="token limit"):
        await runner.collect(**job, limits=limits)
    provider.complete.assert_not_called()
    assert reopen(job).history() == []


async def test_counting_uses_cell_deadline(job, provider, clock):
    async def count(*args):
        clock.append(90)
        return 20

    provider.count_tokens.side_effect = count
    with pytest.raises(TimeoutError):
        await runner.collect(**job)
    provider.complete.assert_not_called()
    assert reopen(job).history() == []


async def test_deadline_during_reservation_prevents_dispatch(
    job, provider, clock, monkeypatch
):
    reserve = RunStore.reserve

    def slow_reserve(*args, **kwargs):
        attempt = reserve(*args, **kwargs)
        clock.append(91)
        return attempt

    monkeypatch.setattr(RunStore, "reserve", slow_reserve)
    with pytest.raises(TimeoutError):
        await runner.collect(**job)
    provider.complete.assert_not_called()
    assert reopen(job).committed_usd() == 0
    assert reopen(job).history() == []


async def test_skip_terminal_if_finalized_during_count(job, provider):
    async def count(request, model):
        if provider.count_tokens.call_count == 1:
            db = reopen(job)
            db.reserve(job["rows"][0], model, input_tokens=20, request_id="saved")
            db.finish("saved", success(request, model, 30, request_id="saved"))
        return 20

    provider.count_tokens.side_effect = count
    await runner.collect(**job)
    assert provider.complete.call_count == 3
    assert len(read_matrix("experiment")) == 4


async def test_oversized_provider_wait_is_deferred(job, provider):
    provider.complete.side_effect = error(job["models"][0], "rate_limit", 1e30)
    with pytest.raises(RetryDeferred):
        await runner.collect(**job)
    assert reopen(job).history()[0].request_status == "failed"
