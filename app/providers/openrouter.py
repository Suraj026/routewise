import re
from uuid import uuid4

import httpx

from app.providers.http_chat import chat_credentials, normalize_chat, post_chat
from app.schemas import (
    ChatRequest,
    Generation,
    ModelRef,
    ProviderError,
    ProviderFailure,
)

DEFAULT_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterProvider:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        upstream: str,
        endpoint: str = DEFAULT_ENDPOINT,
    ) -> None:
        if not re.fullmatch(
            r"[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)*", upstream
        ):
            raise ValueError("Expected a single OpenRouter provider slug")
        self.endpoint, self._key = chat_credentials(endpoint, api_key)
        self.client = client
        self.upstream = upstream

    async def complete(
        self,
        request: ChatRequest,
        model: ModelRef,
        timeout_s: float,
        *,
        request_id: str | None = None,
    ) -> Generation:
        if model.provider != "openrouter" or model.model_id in {
            "openrouter/auto",
            "openrouter/free",
        }:
            raise ProviderError(
                ProviderFailure(model=model, category="invalid_request", latency_ms=0)
            )

        payload = {
            "model": model.model_id,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": False,
            "reasoning": {"exclude": True},
            "provider": {
                "only": [self.upstream],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        }

        response, latency_ms = await post_chat(
            self.client,
            endpoint=self.endpoint,
            api_key=self._key,
            model=model,
            payload=payload,
            timeout_s=timeout_s,
        )
        return normalize_chat(response, model, request_id or uuid4().hex, latency_ms)
