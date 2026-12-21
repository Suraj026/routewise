from uuid import uuid4

import httpx
from pydantic import SecretStr

from app.providers.http_chat import post_chat
from app.schemas import (
    ChatRequest,
    Generation,
    ModelRef,
    ProviderError,
    ProviderFailure,
    Usage,
)

DEFAULT_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"


def _normalize(
    response: httpx.Response, model: ModelRef, request_id: str, latency_ms: float
) -> Generation:
    usage = Usage()
    upstream = response.headers.get("x-request-id")
    category = "invalid_response"

    try:
        raw = response.json()
        if not isinstance(raw, dict) or raw.get("error"):
            raise ValueError("Invalid envelope")

        meta = raw.get("x_groq")
        if isinstance(meta, dict) and isinstance(meta.get("id"), str):
            upstream = upstream or meta["id"]

        counts = raw.get("usage")
        if counts is not None:
            usage = Usage(
                input_tokens=counts.get("prompt_tokens"),
                output_tokens=counts.get("completion_tokens"),
            )

        if raw["model"] != model.model_id:
            raise ValueError("Unexpected model")
        choices = raw["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("Expected exactly one choice")

        choice = choices[0]
        reason = choice["finish_reason"]
        message = choice.get("message")
        if reason == "content_filter":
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
        )
    )


class GroqProvider:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        endpoint: str = DEFAULT_ENDPOINT,
    ) -> None:
        api_key = api_key.strip()
        if not api_key or not all("!" <= c <= "~" for c in api_key):
            raise ValueError("Expected a nonempty Groq API key without whitespace")
        self.endpoint = httpx.URL(endpoint)
        if (
            self.endpoint.scheme != "https"
            or not self.endpoint.host
            or self.endpoint.userinfo
        ):
            raise ValueError("Use a trusted HTTPS endpoint without credentials")
        self.client = client
        self._key = SecretStr(api_key)

    async def complete(
        self,
        request: ChatRequest,
        model: ModelRef,
        timeout_s: float,
        *,
        request_id: str | None = None,
    ) -> Generation:
        if model.provider != "groq":
            raise ProviderError(
                ProviderFailure(model=model, category="invalid_request", latency_ms=0)
            )
        payload = {
            "model": model.model_id,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_completion_tokens": request.max_tokens,
            "stream": False,
        }
        if model.model_id.startswith("openai/gpt-oss-"):
            payload["include_reasoning"] = False

        response, latency_ms = await post_chat(
            self.client,
            endpoint=self.endpoint,
            api_key=self._key,
            model=model,
            payload=payload,
            timeout_s=timeout_s,
        )
        return _normalize(response, model, request_id or uuid4().hex, latency_ms)
