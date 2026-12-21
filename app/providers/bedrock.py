import asyncio
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from time import perf_counter
from uuid import uuid4

import boto3
from botocore import exceptions as aws
from botocore.client import BaseClient
from botocore.config import Config

from app.schemas import (
    ChatRequest,
    Generation,
    ModelRef,
    ProviderError,
    ProviderFailure,
    Usage,
)

_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
}


def create_client(
    region: str, *, timeout_s: float, endpoint_url: str | None = None
) -> BaseClient:
    """Construct once during explicit live setup, never at module import."""
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Expected a finite positive timeout")
    return boto3.client(
        "bedrock-runtime",
        region_name=region,
        endpoint_url=endpoint_url,
        config=Config(
            connect_timeout=min(3.0, timeout_s),
            read_timeout=timeout_s,
            retries={"mode": "standard", "total_max_attempts": 1},
        ),
    )


def _payload(request: ChatRequest, model: ModelRef) -> dict:
    body = {
        "modelId": model.model_id,
        "messages": [
            {"role": m.role, "content": [{"text": m.content}]}
            for m in request.messages
            if m.role != "system"
        ],
        "inferenceConfig": {
            "maxTokens": request.max_tokens,
            "temperature": request.temperature,
        },
    }
    if request.messages[0].role == "system":
        body["system"] = [{"text": request.messages[0].content}]
    return body


def _retry_after(value: str | None) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    try:
        if value.isdecimal():
            seconds = float(value)
            return seconds if isfinite(seconds) else None
        wait = parsedate_to_datetime(value) - datetime.now(UTC)
        return max(0.0, wait.total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _category(code: str, status: int | None) -> str:
    if code == "ServiceQuotaExceededException":
        return "quota"
    if code == "ModelNotReadyException":
        return "temporary"
    if status == 429 or code == "ThrottlingException":
        return "rate_limit"
    if status == 408 or code == "ModelTimeoutException":
        return "timeout"
    if status in (401, 403) or code in (
        "ExpiredTokenException",
        "InvalidSignatureException",
    ):
        return "auth"
    if status in (500, 502, 503, 504):
        return "temporary"
    return "invalid_request"


def _final_text(message: dict) -> str:
    blocks = message["content"]
    if message["role"] != "assistant" or not isinstance(blocks, list):
        raise ValueError("Invalid assistant message")
    parts = []
    for block in blocks:
        if not isinstance(block, dict) or len(block) != 1:
            raise ValueError("Malformed content block")
        if "reasoningContent" in block:
            continue
        if not isinstance(block.get("text"), str):
            raise TypeError("Expected a text block")
        parts.append(block["text"])
    return "".join(parts)


def _normalize(
    raw: dict, model: ModelRef, request_id: str, latency_ms: float
) -> Generation:
    usage = Usage()
    meta = raw.get("ResponseMetadata") if isinstance(raw, dict) else None
    upstream = meta.get("RequestId") if isinstance(meta, dict) else None
    status = meta.get("HTTPStatusCode") if isinstance(meta, dict) else None
    if not isinstance(upstream, str):
        upstream = None
    if type(status) is not int or not 100 <= status <= 599:
        status = None
    category = "invalid_response"
    try:
        counts = raw.get("usage")
        if counts is None:
            counts = {}
        usage = Usage(
            input_tokens=counts.get("inputTokens"),
            output_tokens=counts.get("outputTokens"),
        )
        reason = raw["stopReason"]
        if reason in ("guardrail_intervened", "content_filtered"):
            category = "policy"
        else:
            return Generation(
                model=model,
                request_id=request_id,
                upstream_request_id=upstream,
                text=_final_text(raw["output"]["message"]),
                finish_reason=_FINISH[reason],
                usage=usage,
                latency_ms=latency_ms,
            )
    except (KeyError, TypeError, ValueError, AttributeError):
        # Only sanitized fields may leave the adapter.
        pass
    raise ProviderError(
        ProviderFailure(
            model=model,
            category=category,
            latency_ms=latency_ms,
            status_code=status,
            upstream_request_id=upstream,
            usage=usage,
        )
    )


class BedrockProvider:
    def __init__(self, client: BaseClient) -> None:
        self.client = client

    async def count_tokens(self, request: ChatRequest, model: ModelRef) -> int:
        """Count the same messages used by Converse before reserving spend."""
        if model.provider != "bedrock":
            raise ValueError("Expected a Bedrock model")
        body = _payload(request, model)
        model_id = body.pop("modelId")
        body.pop("inferenceConfig")
        try:
            response = await asyncio.to_thread(
                self.client.count_tokens, modelId=model_id, input={"converse": body}
            )
            return response["inputTokens"]
        except (aws.ClientError, aws.BotoCoreError, KeyError, TypeError):
            raise RuntimeError("Bedrock input token count unavailable") from None

    async def complete(
        self,
        request: ChatRequest,
        model: ModelRef,
        timeout_s: float,
        *,
        request_id: str | None = None,
    ) -> Generation:
        """Dispatch once. The caller owns retries, pricing and fallback."""
        started = perf_counter()
        request_id = request_id or uuid4().hex
        if model.provider != "bedrock":
            raise ProviderError(
                ProviderFailure(model=model, category="invalid_request", latency_ms=0)
            )
        if not isfinite(timeout_s) or timeout_s <= 0:
            raise ProviderError(
                ProviderFailure(model=model, category="timeout", latency_ms=0)
            )

        metadata = {}
        try:
            async with asyncio.timeout(timeout_s):
                raw = await asyncio.to_thread(
                    self.client.converse, **_payload(request, model)
                )
        except aws.ClientError as exc:
            metadata = exc.response.get("ResponseMetadata", {})
            code = exc.response.get("Error", {}).get("Code", "")
            category = _category(code, metadata.get("HTTPStatusCode"))
        except (TimeoutError, aws.ConnectTimeoutError, aws.ReadTimeoutError):
            category = "timeout"
        except (
            aws.NoCredentialsError,
            aws.PartialCredentialsError,
            aws.CredentialRetrievalError,
            aws.TokenRetrievalError,
        ):
            category = "auth"
        except (aws.ConnectionError, aws.HTTPClientError):
            category = "connection"
        except aws.BotoCoreError:
            category = "invalid_request"
        else:
            return _normalize(raw, model, request_id, (perf_counter() - started) * 1000)

        headers = metadata.get("HTTPHeaders", {})
        raise ProviderError(
            ProviderFailure(
                model=model,
                category=category,
                latency_ms=(perf_counter() - started) * 1000,
                status_code=metadata.get("HTTPStatusCode"),
                upstream_request_id=metadata.get("RequestId"),
                retry_after_s=_retry_after(headers.get("retry-after")),
            )
        )
