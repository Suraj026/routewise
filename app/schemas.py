from decimal import Decimal
from typing import Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    computed_field,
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
