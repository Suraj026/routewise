import asyncio
import json
from contextlib import closing
from functools import lru_cache
from secrets import token_hex

import httpx

from app.config import Settings
from app.observability.events import ExportStatus, TraceEvent
from app.observability.tracing import record
from app.providers.runtime import aws_client, secure_parameter

_METADATA = {
    "request_id",
    "mode",
    "split",
    "endpoint",
    "status_code",
    "strategy",
    "selected_role",
    "confidence",
    "threshold",
    "cache_status",
    "attempt",
    "provider",
    "model_id",
    "failure",
    "fallback_used",
    "estimated_cost_usd",
    "cost_complete",
}


def _attributes(fields: dict) -> list[dict]:
    return [
        {"key": key, "value": {"stringValue": str(value)}}
        for key, value in fields.items()
    ]


def _span(event: TraceEvent, parent: str | None = None) -> dict:
    """Timing fields in OTLP JSON are nanoseconds encoded as decimal strings."""
    end = int(event.timestamp.timestamp() * 1_000_000) * 1000
    start = end - round((event.duration_ms or 0) * 1_000_000)
    name = event.endpoint or event.attempt or event.event
    kind = {"attempt": "generation", "replay": "evaluator"}.get(event.event, "span")
    fields = {"langfuse.observation.type": kind, "langfuse.environment": event.mode}
    for key, value in event.model_dump(
        mode="json",
        exclude_none=True,
        include=_METADATA,
    ).items():
        fields[f"langfuse.observation.metadata.{key}"] = value
    if kind == "generation":
        fields["langfuse.observation.model.name"] = event.model_id
        usage = {"input": event.input_tokens, "output": event.output_tokens}
        usage = {key: count for key, count in usage.items() if count is not None}
        if usage:
            fields["langfuse.observation.usage_details"] = json.dumps(usage)
        if event.estimated_cost_usd is not None:
            fields["langfuse.observation.cost_details"] = json.dumps(
                {"total": float(event.estimated_cost_usd)}
            )
    span = {
        "traceId": event.request_id,
        "spanId": event.request_id[:16] if event.event == "replay" else token_hex(8),
        "name": f"routewise.{name}",
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(end),
        "attributes": _attributes(fields),
    }
    if parent:
        span["parentSpanId"] = parent
    if event.failure or (event.status_code or 0) >= 400:
        span["status"] = {"code": 2}
    return span


def _payload(spans: list[dict]) -> dict:
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": _attributes({"service.name": "routewise"})},
                "scopeSpans": [{"scope": {"name": "routewise"}, "spans": spans}],
            }
        ]
    }


def langfuse_client(settings: Settings) -> httpx.AsyncClient | None:
    if not (
        settings.langfuse_enabled
        and settings.langfuse_base_url
        and settings.langfuse_project_id
        and settings.langfuse_secret_key
    ):
        return None
    url = httpx.URL(settings.langfuse_base_url)
    if (
        url.scheme != "https"
        or not url.host
        or url.userinfo
        or url.query
        or url.fragment
        or url.path != "/"
    ):
        return None
    return httpx.AsyncClient(
        base_url=url,
        trust_env=False,
        follow_redirects=False,
        timeout=settings.langfuse_timeout_s,
        headers={
            "Authorization": "Bearer "
            + settings.langfuse_secret_key.get_secret_value(),
            "langfuse-project-id": settings.langfuse_project_id,
            "x-langfuse-ingestion-version": "4",
        },
    )


async def _send(client: httpx.AsyncClient, spans: list[dict]) -> bool:
    response = await client.post("/api/public/otel/v1/traces", json=_payload(spans))
    response.raise_for_status()
    result = response.json() if response.content else {}
    return not int(result.get("partialSuccess", {}).get("rejectedSpans", 0))


@lru_cache(maxsize=1)
def _trace_key(region: str, name: str):
    """Cache successful reads for the lifetime of this Lambda instance."""
    with closing(aws_client("ssm", region)) as ssm:
        return secure_parameter(ssm, name)


async def export_trace(
    settings: Settings, events: list[TraceEvent], deadline: float
) -> bool:
    """One batch per request, no retries and no waiting beyond its remaining budget."""
    loop = asyncio.get_running_loop()
    limit = min(deadline, loop.time() + settings.langfuse_timeout_s)
    if not events or events[-1].event != "completion" or not settings.langfuse_enabled:
        return False

    def finish(status: ExportStatus, **fields) -> bool:
        record(
            settings,
            events[-1].request_id,
            "langfuse_export",
            export_status=status,
            **fields,
        )
        return status == "accepted"

    if limit <= loop.time():
        return finish("timeout")
    try:
        async with asyncio.timeout_at(limit):
            # Keep optional SSM access inside the export deadline, after inference.
            parameter = settings.langfuse_secret_key_parameter
            if settings.mode == "aws" and settings.live_enabled and parameter:
                key = await asyncio.to_thread(
                    _trace_key, settings.aws_region, parameter
                )
                settings = settings.model_copy(update={"langfuse_secret_key": key})
            client = langfuse_client(settings)
            if client is None:
                return finish("invalid_config")
            async with client:
                root = _span(events[-1])
                children = [
                    _span(event, root["spanId"])
                    for event in events
                    if event.event in {"routing", "cache", "attempt"}
                    and event.request_id == root["traceId"]
                ]
                accepted = await _send(client, [root, *children])
            return finish("accepted" if accepted else "rejected")
    except httpx.HTTPStatusError as exc:
        return finish("http_error", status_code=exc.response.status_code)
    except (TimeoutError, httpx.TimeoutException):
        return finish("timeout")
    except httpx.TransportError:
        return finish("connection_error")
    except (httpx.InvalidURL, UnicodeError):
        return finish("invalid_config")
    except Exception:  # noqa: BLE001 - isolate exporter failures from gateway requests
        return finish("export_error")


async def export_scores(
    settings: Settings, scores: list[tuple[TraceEvent, bool]]
) -> int:
    """Attach a stable correctness score to each replay row, without new generations."""
    sent = 0
    try:
        client = langfuse_client(settings)
        if client is None:
            return 0
        async with client:
            for event, correct in scores:
                async with asyncio.timeout(settings.langfuse_timeout_s):
                    if not await _send(client, [_span(event)]):
                        break
                    response = await client.post(
                        "/api/public/scores",
                        json={
                            "id": f"correct-{event.request_id}",
                            "traceId": event.request_id,
                            "name": "routewise.ml.correct",
                            "dataType": "BOOLEAN",
                            "value": float(correct),
                        },
                    )
                    if not response.is_success:
                        break
                    sent += 1
    except Exception:  # noqa: BLE001 - isolate exporter failures from gateway requests
        return sent
    return sent
