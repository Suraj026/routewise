from decimal import Decimal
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


class ModelRef(BaseModel):
    """
    Identify a model by its provider and model ID.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    provider: Literal["bedrock", "groq", "openrouter", "fixture"] = Field(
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
