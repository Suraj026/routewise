import asyncio
from collections.abc import Awaitable, Callable

from app.config import Settings
from app.schemas import (
    ChatRequest,
    Generation,
    ModelRef,
    ProviderError,
    ProviderFailure,
)


async def generate_with_fallback(
    complete: Callable[..., Awaitable[Generation]],
    request: ChatRequest,
    primary: ModelRef,
    *,
    settings: Settings,
    request_id: str,
    deadline: float,
) -> tuple[Generation, ProviderFailure | None]:
    """Return the served answer and any failed primary attempt."""
    loop = asyncio.get_running_loop()

    async def attempt(model: ModelRef, ceiling: float) -> Generation:
        start = loop.time()
        timeout_s = min(ceiling, deadline - start)
        if timeout_s <= 0:
            raise TimeoutError
        async with asyncio.timeout_at(start + timeout_s):
            answer = await complete(request, model, timeout_s, request_id=request_id)
        # A blocking adapter can return late before the timer callback runs.
        if loop.time() >= start + timeout_s:
            raise TimeoutError
        if answer.model != model:
            raise ProviderError(
                ProviderFailure(
                    model=model,
                    category="invalid_response",
                    latency_ms=(loop.time() - start) * 1000,
                )
            )
        return answer

    started = loop.time()
    try:
        return await attempt(primary, settings.primary_timeout_s), None
    except (ProviderError, TimeoutError) as exc:
        if loop.time() >= deadline:
            raise TimeoutError from exc
        failure = (
            exc.failure
            if isinstance(exc, ProviderError)
            else ProviderFailure(
                model=primary,
                category="timeout",
                latency_ms=(loop.time() - started) * 1000,
            )
        )
        backup = settings.fallback_model
        if (
            not settings.fallback_enabled
            or not failure.retryable
            or backup is None
            or backup == primary
            or (settings.mode == "fixture" and backup.provider != "fixture")
        ):
            raise
        # Retry-After applies only when returning to the same provider.
        if backup.provider == primary.provider and failure.retry_after_s:
            if failure.retry_after_s >= deadline - loop.time():
                raise
            await asyncio.sleep(failure.retry_after_s)

    # A second failure propagates to the caller without re-entering recovery.
    return await attempt(backup, settings.fallback_timeout_s), failure
