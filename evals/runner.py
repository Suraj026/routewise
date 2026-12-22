from asyncio import sleep, timeout
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from math import isfinite
from random import Random
from time import monotonic
from typing import Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, PositiveInt

from app.providers.pricing import PriceCatalog
from app.schemas import (
    ChatRequest,
    Generation,
    ModelRef,
    ProviderError,
    ProviderFailure,
)
from evals.contracts import Experiment, Question
from evals.manifest import load_split, verify_heldout
from evals.prompts import build_request
from evals.store import (
    MAX_ATTEMPTS,
    BudgetExceeded,
    RetryDeferred,
    RunStore,
    UnresolvedAttempt,
    read_matrix,
)


class BenchmarkProvider(Protocol):
    async def count_tokens(self, request: ChatRequest, model: ModelRef) -> int: ...

    async def complete(
        self,
        request: ChatRequest,
        model: ModelRef,
        timeout_s: float,
        *,
        request_id: str,
    ) -> Generation: ...


class RateLimits(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    requests_per_minute: PositiveInt
    tokens_per_minute: PositiveInt

    def interval(self, tokens: int) -> float:
        """Space dispatches using the larger request or token interval."""
        if tokens > self.tokens_per_minute:
            raise ValueError("One request would exceed the configured token limit")
        return max(60 / self.requests_per_minute, 60 * tokens / self.tokens_per_minute)


def _now() -> datetime:
    return datetime.now(UTC)


async def _wait_until(ready: datetime | None, deadline: float) -> None:
    if ready is not None:
        wait = (ready - _now()).total_seconds()
        if wait >= deadline - monotonic():
            raise RetryDeferred(ready)
        if wait > 0:
            await sleep(wait)


async def _dispatch(
    provider: BenchmarkProvider,
    request: ChatRequest,
    model: ModelRef,
    request_id: str,
    seconds: float,
) -> Generation | ProviderFailure:
    # Unexpected errors and cancellation leave the reservation unresolved.
    started = monotonic()
    try:
        async with timeout(seconds):
            return await provider.complete(
                request, model, seconds, request_id=request_id
            )
    except ProviderError as exc:
        return exc.failure
    except TimeoutError:
        return ProviderFailure(
            model=model,
            category="timeout",
            latency_ms=(monotonic() - started) * 1000,
        )


def _check_allowance(
    result: Generation | ProviderFailure, allowance: int | None
) -> None:
    actual = result.usage.input_tokens
    if allowance is not None and actual is not None and actual > allowance:
        raise BudgetExceeded("Reported input exceeded the reservation allowance")


async def _collect_cell(
    store: RunStore,
    question: Question,
    request: ChatRequest,
    model: ModelRef,
    provider: BenchmarkProvider,
    limits: RateLimits | None,
    seed: int,
    attempt_timeout_s: float,
    cell_timeout_s: float,
    allowance: int | None,
) -> None:
    """Use an explicit allowance or count once before reserving each dispatch."""
    deadline = monotonic() + cell_timeout_s
    await _wait_until(store.ready_at(model), deadline)
    count = allowance
    if count is None:
        async with timeout(min(attempt_timeout_s, deadline - monotonic())):
            count = await provider.count_tokens(request, model)
    if type(count) is not int or count <= 0:
        raise ValueError("Missing or invalid input token count")
    interval = limits.interval(count + request.max_tokens) if limits else 0

    while True:
        if monotonic() >= deadline:
            raise TimeoutError("Cell deadline reached before dispatch")
        attempt = store.reserve(
            question,
            model,
            input_tokens=count,
            request_id=uuid4().hex,
            now=_now(),
        )
        if attempt is None:
            return
        seconds = min(attempt_timeout_s, deadline - monotonic())
        if seconds <= 0:
            store.release_unsent(attempt)
            raise TimeoutError("Cell deadline reached before dispatch")
        result = await _dispatch(provider, request, model, attempt.request_id, seconds)
        ready = attempt.started_at + timedelta(seconds=interval)
        retry_at = None
        if isinstance(result, ProviderFailure):
            if result.retry_after_s:
                try:
                    ready = max(ready, _now() + timedelta(seconds=result.retry_after_s))
                except OverflowError:
                    ready = datetime.max.replace(tzinfo=UTC)
            if result.retryable and attempt.attempt_number < MAX_ATTEMPTS:
                # Derive jitter per attempt so a restart preserves the schedule.
                rng = Random(
                    f"{seed}:{question.question_id}:{model.provider}:{model.model_id}:{attempt.attempt_number}"
                )
                delay = min(8, 2 ** (attempt.attempt_number - 1) + rng.uniform(0, 0.5))
                retry_at = max(ready, _now() + timedelta(seconds=delay))
                ready = retry_at

        store.finish(attempt.request_id, result, retry_at=retry_at, ready_at=ready)
        _check_allowance(result, allowance)
        if isinstance(result, ProviderFailure) and result.category in {
            "auth",
            "quota",
            "invalid_request",
        }:
            raise ProviderError(result)
        if retry_at is None:
            return
        await _wait_until(retry_at, deadline)


async def collect(
    run: Experiment,
    rows: list[Question],
    models: list[ModelRef],
    *,
    manifest_id: str,
    providers: dict[str, BenchmarkProvider],
    prices: PriceCatalog,
    budget_usd: Decimal,
    limits: dict[tuple[str, str], RateLimits] | None = None,
    allow_live: bool = False,
    attempt_timeout_s: float = 30,
    cell_timeout_s: float = 90,
) -> None:
    """Collect one complete, ordered, manifest-verified split using supplied adapters."""
    if not rows or tuple(models) != run.models:
        raise ValueError(
            "Expected a nonempty split and the experiment's ordered models"
        )
    if any(not isfinite(t) or t <= 0 for t in (attempt_timeout_s, cell_timeout_s)):
        raise ValueError("Timeouts must be finite and positive")
    if not run.synthetic and allow_live is not True:
        raise ValueError("Explicit opt-in required for live inference")
    limits = limits or {}
    for model in models:
        if (model.provider == "fixture") != run.synthetic:
            raise ValueError("Synthetic runs require fixture models")
        if not run.synthetic and not isinstance(
            limits.get((model.provider, model.model_id)), RateLimits
        ):
            raise ValueError(
                "Provide verified per-model rate limits for live inference"
            )
        provider = providers.get(model.provider)
        if not callable(getattr(provider, "count_tokens", None)) or not callable(
            getattr(provider, "complete", None)
        ):
            raise TypeError("A provider with token counting and completion is required")

    if run.policy_digest is not None or rows[0].split == "test":
        verify_heldout(manifest_id, run, rows)
    else:
        frozen = load_split(
            manifest_id,
            rows[0].split,
            expected_digest=run.manifest_digest,
            experiment=run,
        )
        if rows != frozen:
            raise ValueError("Questions differ from the frozen split or its order")
    requests = [build_request(q, run) for q in rows]
    store = RunStore(run, prices, budget_usd=budget_usd)
    for prior in store.history():
        if prior.result is None:
            raise UnresolvedAttempt(
                f"Reconcile request {prior.request_id} before replay"
            )
        _check_allowance(prior.result, run.input_reservation_tokens)
    completed = {
        (r.question.question_id, r.attempt.model.provider, r.attempt.model.model_id)
        for r in read_matrix(run.run_id)
    }

    # The manifest already fixes the seeded order. Rotate who answers first.
    for index, (question, request) in enumerate(zip(rows, requests, strict=True)):
        offset = index % len(models)
        for model in models[offset:] + models[:offset]:
            key = (model.provider, model.model_id)
            if (question.question_id, *key) in completed:
                continue
            await _collect_cell(
                store,
                question,
                request,
                model,
                providers[model.provider],
                limits.get(key),
                run.seed,
                attempt_timeout_s,
                cell_timeout_s,
                run.input_reservation_tokens,
            )
