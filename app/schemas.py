from decimal import Decimal
from time import time
from typing import Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    computed_field,
    field_validator,
    model_validator,
)

ProviderName = Literal["bedrock", "groq", "openrouter", "fixture"]


class ModelRef(BaseModel):
    """
    Identify a model by its provider and model ID.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    provider: ProviderName = Field(
        description="The provider to use for the application.",
    )
    model_id: str = Field(
        min_length=1,
        description="The model ID to use for the application.",
    )


class Usage(BaseModel):
    """Token counts reported by the provider. None means unknown."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )
    input_tokens: int | None = Field(
        default=None,
        ge=0,
        description="The number of input tokens consumed.",
    )
    output_tokens: int | None = Field(
        default=None,
        ge=0,
        description="The number of output tokens generated.",
    )

    @computed_field
    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens


class Price(BaseModel):
    """A reference price for one model, region and service tier."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    price_id: str = Field(
        min_length=1,
        description="Unique identifier for this pricing record.",
    )
    model: ModelRef = Field(
        description="Provider and model identity.",
    )
    region: str = Field(
        min_length=1,
        description="Region associated with the pricing.",
    )
    service_tier: str = Field(
        min_length=1,
        description="Inference service tier.",
    )
    input_usd_per_million: Decimal = Field(
        ge=0,
        allow_inf_nan=False,
        description="USD cost per million input tokens.",
    )
    output_usd_per_million: Decimal = Field(
        ge=0,
        allow_inf_nan=False,
        description="USD cost per million output tokens.",
    )
    source_url: HttpUrl = Field(
        description="Official pricing reference URL.",
    )
    captured_at: AwareDatetime = Field(
        description="Timestamp when pricing was recorded.",
    )


class Message(BaseModel):
    """A single text message in a chat conversation."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    role: Literal["system", "user", "assistant"]
    content: str = Field(
        min_length=1,
        description="The text content of the message.",
    )

    @field_validator("content")
    @classmethod
    def reject_blank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message content cannot be blank")
        return value


class ChatRequest(BaseModel):
    """OpenAI-compatible non-streaming chat completion request."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    model: Literal[
        "routewise-auto",
        "routewise-small",
        "routewise-strong",
        "routewise-random",
        "routewise-rule",
    ]
    messages: list[Message] = Field(
        min_length=1,
        description="Ordered conversation messages.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Sampling temperature.",
    )
    max_tokens: int = Field(
        default=1024,
        ge=1,
        le=1024,
        description="Maximum number of generated tokens.",
    )
    stream: bool = False
    n: int = Field(
        default=1,
        ge=1,
        le=1,
        description="Number of completions to generate.",
    )

    @field_validator("stream")
    @classmethod
    def reject_streaming(cls, value: bool) -> bool:
        if value:
            raise ValueError("Streaming is not supported")

        return value

    @model_validator(mode="after")
    def validate_conversation(self) -> Self:
        start = 1 if self.messages[0].role == "system" else 0
        expected = "user"
        for message in self.messages[start:]:
            if message.role != expected:
                raise ValueError(f"Expected {expected} in messages")

            expected = "assistant" if expected == "user" else "user"

        if self.messages[-1].role != "user":
            raise ValueError("The last entry in messages must be a user message")

        return self

    @property
    def routing_text(self) -> str:
        return self.messages[-1].content


class Generation(BaseModel):
    """A standardized successful provider response."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )
    request_id: str = Field(min_length=1)
    upstream_request_id: str | None = Field(default=None)
    model: ModelRef
    text: str = Field(min_length=1, repr=False)
    finish_reason: Literal["stop", "length"]
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = Field(ge=0)
    estimated_cost_usd: Decimal | None = Field(default=None, ge=0)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Generation text cannot be blank")
        return value


class ProviderFailure(BaseModel):
    """Sanitized details for a single failed provider attempt."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )
    model: ModelRef
    category: Literal[
        "timeout",
        "rate_limit",
        "quota",
        "connection",
        "temporary",
        "auth",
        "invalid_request",
        "refusal",
        "policy",
        "invalid_response",
    ]
    latency_ms: float = Field(ge=0)
    status_code: int | None = Field(default=None, ge=100, le=599)
    retry_after_s: float | None = Field(default=None, ge=0)
    upstream_request_id: str | None = None
    usage: Usage = Field(default_factory=Usage)

    @property
    def retryable(self) -> bool:
        return self.category in {
            "timeout",
            "rate_limit",
            "connection",
            "temporary",
        }


class ProviderError(Exception):
    """Exception raised by a provider adapter."""

    def __init__(self, failure: ProviderFailure) -> None:
        self.failure = failure
        super().__init__(failure.category)


class Decision(BaseModel):
    """The router's selection before provider execution."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    strategy: Literal["small", "strong", "random", "rule", "intelligent"]
    selected_role: Literal["small", "strong"]
    selected_model: ModelRef
    confidence: float | None = Field(default=None, ge=0, le=1)
    threshold: float | None = Field(default=None, ge=0, le=1)
    router_version: str = Field(min_length=1)
    routing_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_selection(self) -> Self:
        if self.strategy == "intelligent":
            if self.confidence is None or self.threshold is None:
                raise ValueError(
                    "Intelligent routing requires confidence and threshold"
                )

            expected = "small" if self.confidence >= self.threshold else "strong"

            if self.selected_role != expected:
                raise ValueError("Selected role conflicts with the threshold")

        elif self.confidence is not None or self.threshold is not None:
            raise ValueError("Only intelligent routing uses a probability threshold")

        if self.strategy in {"small", "strong"} and self.selected_role != self.strategy:
            raise ValueError("Fixed strategy and selected role must match")

        return self


class AssistantMessage(Message):
    role: Literal["assistant"] = "assistant"
    content: str = Field(min_length=1, repr=False)


class ChatChoice(BaseModel, extra="forbid", strict=True):
    index: Literal[0] = 0
    message: AssistantMessage
    finish_reason: Literal["stop", "length"]


class ChatUsage(BaseModel, extra="forbid", strict=True):
    prompt_tokens: int | None = Field(ge=0)
    completion_tokens: int | None = Field(ge=0)
    total_tokens: int | None = Field(ge=0)

    @classmethod
    def from_usage(cls, usage: Usage) -> Self:
        return cls(
            prompt_tokens=usage.input_tokens,
            completion_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
        )

    @model_validator(mode="after")
    def check_total(self) -> Self:
        counts = Usage(
            input_tokens=self.prompt_tokens, output_tokens=self.completion_tokens
        )
        if self.total_tokens != counts.total_tokens:
            raise ValueError("Incorrect total_tokens")
        return self


CacheStatus = Literal["hit", "miss", "bypass"]


class RoutingInfo(Decision):
    """The original decision plus the outcome of this request."""

    request_id: str = Field(min_length=1)
    served_provider: ProviderName
    served_model: str = Field(min_length=1)
    synthetic: bool = False
    fallback_used: bool
    fallback_reason: (
        Literal["timeout", "rate_limit", "connection", "temporary"] | None
    ) = None
    failed_primary_usage: ChatUsage | None = None
    cache_status: CacheStatus
    usage_historical: bool
    estimated_cost_usd: Decimal | None = Field(ge=0)
    cost_complete: bool

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        selected = (self.selected_model.provider, self.selected_model.model_id)
        changed = selected != (self.served_provider, self.served_model)
        if changed != self.fallback_used:
            raise ValueError("Served model conflicts with fallback status")
        if not self.fallback_used and (
            self.fallback_reason is not None or self.failed_primary_usage is not None
        ):
            raise ValueError("Primary failure details require fallback")
        hit = self.cache_status == "hit"
        if hit and self.fallback_used:
            raise ValueError("A fallback cannot be a cache hit")
        if self.usage_historical != hit:
            raise ValueError("Only cache hits replay historical usage")
        if hit and (self.estimated_cost_usd != 0 or not self.cost_complete):
            raise ValueError("A cache hit must have zero incremental cost")
        if self.cost_complete and self.estimated_cost_usd is None:
            raise ValueError("Complete cost requires an estimate")
        return self


class ChatResponse(BaseModel, extra="forbid", strict=True):
    """One non-streaming completion, including RouteWise routing metadata."""

    id: str = Field(min_length=1)
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time()), ge=0)
    model: str = Field(min_length=1)
    choices: list[ChatChoice] = Field(min_length=1, max_length=1)
    usage: ChatUsage
    routing: RoutingInfo

    @model_validator(mode="after")
    def check_completion(self) -> Self:
        if self.id != f"chatcmpl-{self.routing.request_id}":
            raise ValueError("Completion ID must match this request")
        if self.model != self.routing.served_model:
            raise ValueError("Response model must be the served model")
        if (
            self.routing.cache_status == "hit"
            and self.choices[0].finish_reason != "stop"
        ):
            raise ValueError("Truncated answers cannot be cache hits")
        return self

    @classmethod
    def from_generation(
        cls,
        decision: Decision,
        answer: Generation,
        *,
        request_id: str,
        cache_status: CacheStatus,
        fallback_used: bool = False,
        failed_primary: ProviderFailure | None = None,
        failed_primary_cost: Decimal | None = None,
    ) -> Self:
        """Build a fresh public response without passing through provider IDs."""
        hit = cache_status == "hit"
        cost = Decimal(0) if hit else answer.estimated_cost_usd
        complete = cost is not None and (
            not fallback_used or failed_primary_cost is not None
        )
        if fallback_used and failed_primary_cost is not None:
            cost = failed_primary_cost + (cost or Decimal(0))
        return cls(
            id=f"chatcmpl-{request_id}",
            model=answer.model.model_id,
            choices=[
                ChatChoice(
                    message=AssistantMessage(content=answer.text),
                    finish_reason=answer.finish_reason,
                )
            ],
            usage=ChatUsage.from_usage(answer.usage),
            routing=RoutingInfo(
                **decision.model_dump(),
                request_id=request_id,
                served_provider=answer.model.provider,
                served_model=answer.model.model_id,
                synthetic=answer.model.provider == "fixture",
                fallback_used=fallback_used,
                fallback_reason=failed_primary.category if failed_primary else None,
                failed_primary_usage=ChatUsage.from_usage(failed_primary.usage)
                if failed_primary
                else None,
                cache_status=cache_status,
                usage_historical=hit,
                estimated_cost_usd=cost,
                cost_complete=complete,
            ),
        )


_PUBLIC_ERRORS = {
    400: ("invalid_request", "invalid_request_error", "Invalid request."),
    401: ("unauthorized", "authentication_error", "Authentication required."),
    413: ("request_too_large", "invalid_request_error", "Request is too large."),
    429: ("rate_limit", "rate_limit_error", "Too many requests."),
    500: ("internal_error", "server_error", "Internal server error."),
    502: ("upstream_error", "server_error", "Invalid provider response."),
    503: ("unavailable", "server_error", "Service unavailable."),
    504: ("timeout", "server_error", "Request deadline exceeded."),
}


class ErrorDetail(BaseModel, extra="forbid", strict=True):
    code: str
    type: str
    message: str
    request_id: str = Field(min_length=1)


class ErrorResponse(BaseModel, extra="forbid", strict=True):
    error: ErrorDetail

    @classmethod
    def for_status(cls, status: int, *, request_id: str) -> Self:
        """Use fixed public messages so provider errors and prompts stay private."""
        code, kind, message = _PUBLIC_ERRORS.get(status, _PUBLIC_ERRORS[500])
        return cls(
            error=ErrorDetail(
                code=code, type=kind, message=message, request_id=request_id
            )
        )
