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

DEFAULT_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        endpoint: str = DEFAULT_ENDPOINT,
    ) -> None:
        self.endpoint, self._key = chat_credentials(endpoint, api_key)
        self.client = client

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
        return normalize_chat(response, model, request_id or uuid4().hex, latency_ms)
