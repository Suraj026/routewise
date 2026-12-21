import asyncio
from math import isfinite
from time import perf_counter

import httpx
from pydantic import SecretStr

from app.schemas import ModelRef, ProviderError, ProviderFailure


def _retry_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if isfinite(seconds) and seconds >= 0 else None


def _category(model: ModelRef, status: int) -> str:
    if status in (401, 403):
        return "auth"
    if status == 408:
        return "timeout"
    if status == 429:
        return "rate_limit"
    if status in (500, 502, 503, 504) or (model.provider == "groq" and status == 498):
        return "temporary"
    return "invalid_request"


async def post_chat(
    client: httpx.AsyncClient,
    *,
    endpoint: httpx.URL,
    api_key: SecretStr,
    model: ModelRef,
    payload: dict,
    timeout_s: float,
) -> tuple[httpx.Response, float]:
    """Return a successful response and elapsed milliseconds, or a safe error."""
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ProviderError(
            ProviderFailure(model=model, category="timeout", latency_ms=0)
        )

    started = perf_counter()
    response = None
    try:
        async with asyncio.timeout(timeout_s):
            response = await client.post(
                endpoint,
                headers={"Authorization": f"Bearer {api_key.get_secret_value()}"},
                json=payload,
                auth=None,
                timeout=timeout_s,
                follow_redirects=False,
            )
    except (TimeoutError, httpx.TimeoutException):
        category = "timeout"
    except httpx.RequestError:
        category = "connection"
    else:
        if response.is_success:
            return response, (perf_counter() - started) * 1000
        category = _category(model, response.status_code)

    headers = response.headers if response is not None else {}
    raise ProviderError(
        ProviderFailure(
            model=model,
            category=category,
            latency_ms=(perf_counter() - started) * 1000,
            status_code=response.status_code if response is not None else None,
            upstream_request_id=headers.get("x-request-id"),
            retry_after_s=_retry_seconds(headers.get("retry-after")),
        )
    )
