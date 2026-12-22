from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas import CacheStatus, FailureCategory, ProviderName

EventName = Literal[
    "request", "routing", "cache", "attempt", "completion", "replay", "langfuse_export"
]
ExportStatus = Literal[
    "accepted",
    "invalid_config",
    "timeout",
    "connection_error",
    "http_error",
    "rejected",
    "export_error",
]


class TraceEvent(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    event: EventName
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    level: Literal["INFO", "WARNING", "ERROR"] = "INFO"
    mode: Literal["fixture", "local", "aws"] = "fixture"
    split: Literal["validation", "test"] | None = None
    endpoint: Literal["health", "models", "chat", "other"] | None = None
    status_code: int | None = Field(default=None, ge=100, le=599)
    export_status: ExportStatus | None = None
    duration_ms: float | None = Field(default=None, ge=0)
    strategy: Literal["small", "strong", "random", "rule", "intelligent"] | None = None
    selected_role: Literal["small", "strong"] | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    threshold: float | None = Field(default=None, ge=0, le=1)
    cache_status: CacheStatus | None = None
    attempt: Literal["primary", "fallback"] | None = None
    provider: ProviderName | None = None
    model_id: str | None = Field(
        default=None, max_length=256, pattern=r"^[a-zA-Z0-9._:/-]+$"
    )
    failure: FailureCategory | Literal["cancelled"] | None = None
    fallback_used: bool | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: Decimal | None = Field(default=None, ge=0)
    cost_complete: bool | None = None
