import asyncio
from math import isfinite
from time import perf_counter

import httpx
from pydantic import SecretStr

from app.schemas import Generation, ModelRef, ProviderError, ProviderFailure, Usage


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


def chat_credentials(endpoint: str, api_key: str) -> tuple[httpx.URL, SecretStr]:
    api_key = api_key.strip()
    if not api_key or not all("!" <= c <= "~" for c in api_key):
        raise ValueError("Expected a nonempty API key without whitespace")
    url = httpx.URL(endpoint)
    if url.scheme != "https" or not url.host or url.userinfo:
        raise ValueError("Use a trusted HTTPS endpoint without credentials")
    return url, SecretStr(api_key)


def _embedded_category(model: ModelRef, error: object) -> str:
    """Classify an error carried inside an HTTP success response."""
    if isinstance(error, dict):
        code = str(error.get("code"))
        if (
            len(code) == 3
            and code.isascii()
            and code.isdigit()
            and 400 <= int(code) <= 599
        ):
            return _category(model, int(code))
    return "invalid_response"


def normalize_chat(
    response: httpx.Response, model: ModelRef, request_id: str, latency_ms: float
) -> Generation:
    """Validate a single assistant choice and keep only the final text."""
    usage = Usage()
    upstream = response.headers.get("x-request-id")
    category = "invalid_response"

    try:
        raw = response.json()
        if not isinstance(raw, dict):
            raise TypeError("Invalid envelope")

        meta = raw.get("x_groq") if model.provider == "groq" else raw
        if isinstance(meta, dict) and isinstance(meta.get("id"), str):
            upstream = upstream or meta["id"]

        counts = raw.get("usage")
        if counts is not None:
            usage = Usage(
                input_tokens=counts.get("prompt_tokens"),
                output_tokens=counts.get("completion_tokens"),
            )

        if raw.get("error") is not None:
            category = _embedded_category(model, raw["error"])
        else:
            if raw["model"] != model.model_id:
                raise ValueError("Unexpected model")
            choices = raw["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("Expected exactly one choice")

            choice = choices[0]
            reason = choice.get("finish_reason")
            message = choice.get("message")
            if choice.get("error") is not None:
                category = _embedded_category(model, choice["error"])
            elif reason == "content_filter":
                category = "policy"
            elif message["role"] != "assistant":
                raise ValueError("Unexpected role")
            elif message.get("refusal"):
                category = "refusal"
            elif reason in ("stop", "length"):
                text = message["content"]
                if (
                    not isinstance(text, str)
                    or "<think>" in text.lower()
                    or "</think>" in text.lower()
                ):
                    raise ValueError("Expected final assistant text")
                return Generation(
                    model=model,
                    request_id=request_id,
                    upstream_request_id=upstream,
                    text=text,
                    finish_reason=reason,
                    usage=usage,
                    latency_ms=latency_ms,
                )
    except (KeyError, TypeError, ValueError, AttributeError):
        # Never forward a raw response or validation error to callers.
        pass

    raise ProviderError(
        ProviderFailure(
            model=model,
            category=category,
            status_code=response.status_code,
            upstream_request_id=upstream,
            latency_ms=latency_ms,
            usage=usage,
            retry_after_s=_retry_seconds(response.headers.get("retry-after")),
        )
    )
