from pathlib import Path
from typing import Literal, Self

from pydantic import Field, FiniteFloat, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .providers.groq import DEFAULT_ENDPOINT as GROQ_ENDPOINT
from .providers.openrouter import DEFAULT_ENDPOINT as OPENROUTER_ENDPOINT
from .providers.pricing import PriceCatalog, load_prices, validate_price_coverage
from .routing.artifacts import POLICY_DIGEST
from .schemas import ModelRef


def default_pilot_models() -> list[ModelRef]:
    return [
        ModelRef(provider="bedrock", model_id="openai.gpt-oss-20b-1:0"),
        ModelRef(provider="bedrock", model_id="openai.gpt-oss-120b-1:0"),
        ModelRef(provider="bedrock", model_id="qwen.qwen3-235b-a22b-2507-v1:0"),
    ]


class Settings(BaseSettings):
    """
    Application settings.
    """

    mode: Literal["fixture", "local", "aws"] = Field(
        default="fixture",
        description="The mode of operation for the application.",
    )
    gateway_token: SecretStr | None = Field(
        default=None,
        repr=False,
        exclude=True,
        description="Bearer token for the HTTP gateway. Offline commands do not need it.",
    )
    live_enabled: bool = False
    langfuse_enabled: bool = False
    langfuse_base_url: str | None = None
    langfuse_project_id: str | None = None
    langfuse_secret_key: SecretStr | None = Field(
        default=None, repr=False, exclude=True
    )
    langfuse_timeout_s: FiniteFloat = Field(default=1.0, gt=0, le=5)
    groq_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    openrouter_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    groq_endpoint: str = GROQ_ENDPOINT
    openrouter_endpoint: str = OPENROUTER_ENDPOINT
    openrouter_upstream: str | None = None
    bedrock_endpoint: str | None = None
    cache_table: str | None = None
    gateway_token_parameter: str | None = None
    langfuse_secret_key_parameter: str | None = None
    groq_api_key_parameter: str | None = None
    openrouter_api_key_parameter: str | None = None
    router_path: Path = Path("artifacts/study-oregon-v2/router.joblib")
    policy_dir: Path = Path("results/validation")
    policy_digest: str = Field(default=POLICY_DIGEST, pattern=r"^[0-9a-f]{64}$")
    random_small_rate: float = Field(default=0.5, ge=0, le=1)
    routing_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Legacy threshold. Frozen policies supply their own threshold.",
    )
    aws_region: str = Field(
        default="us-east-1",
        min_length=1,
        description="The AWS region to use for AWS services.",
    )
    request_timeout_s: FiniteFloat = Field(
        default=24.0,
        gt=0,
        description="The timeout for requests in seconds.",
    )
    primary_timeout_s: FiniteFloat = Field(
        default=14.0,
        gt=0,
        description="The primary timeout for requests in seconds.",
    )
    fallback_timeout_s: FiniteFloat = Field(
        default=8.0,
        gt=0,
        description="The fallback timeout for requests in seconds.",
    )
    max_retries: int = Field(
        default=0,
        ge=0,
        le=2,
        description="The maximum number of retries for requests.",
    )
    cache_enabled: bool = Field(
        default=True,
        description="Whether caching is enabled for requests.",
    )
    cache_ttl_s: int = Field(
        default=900,
        gt=0,
        description="The time-to-live for cache entries in seconds.",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="The logging level for the application.",
    )

    @model_validator(mode="after")
    def validate_timeouts(self) -> Self:
        if self.primary_timeout_s + self.fallback_timeout_s >= self.request_timeout_s:
            raise ValueError(
                "The sum of primary_timeout_s and fallback_timeout_s must be strictly less than request_timeout_s."
            )
        return self

    pilot_models: list[ModelRef] = Field(
        default_factory=default_pilot_models,
        min_length=2,
        description="Candidate models for the pilot benchmark.",
    )
    small_model: ModelRef | None = Field(
        default=None,
        description="The selected lower-cost model.",
    )
    strong_model: ModelRef | None = Field(
        default=None,
        description="The selected stronger model.",
    )
    fallback_model: ModelRef | None = Field(
        default=None,
        description="Alternative model for provider failures.",
    )
    fallback_enabled: bool = Field(
        default=False,
        description="Enable automatic provider fallback.",
    )

    @model_validator(mode="after")
    def validate_models(self) -> Self:
        identities = {(model.provider, model.model_id) for model in self.pilot_models}
        if len(identities) != len(self.pilot_models):
            raise ValueError("Duplicate model identities found in pilot_models.")
        if (self.small_model is None) != (self.strong_model is None):
            raise ValueError("Set small_model and strong_model together.")
        if self.small_model is not None and self.strong_model == self.small_model:
            raise ValueError("small_model and strong_model must be different.")
        if self.fallback_enabled and self.fallback_model is None:
            raise ValueError("Enabling fallback requires fallback_model")
        return self

    pricing_file: Path | None = Field(
        default=None,
        description="Path to a JSON file containing pricing data.",
    )
    service_tier: str = Field(
        default="standard",
        min_length=1,
        description="The service tier to use for pricing and routing decisions.",
    )

    def prices_for(self, models: list[ModelRef]) -> PriceCatalog:
        """Load and check prices once before starting an operation."""
        if self.pricing_file is None:
            if self.mode == "fixture":
                return {}
            raise ValueError("Live inference requires pricing_file")
        prices = load_prices(self.pricing_file)
        validate_price_coverage(prices, models, self.aws_region, self.service_tier)
        return prices

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ROUTEWISE_",
        extra="ignore",
        case_sensitive=False,
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )


def load_settings() -> Settings:
    """
    Load the application settings from environment variables and .env file.

    Returns:
        Settings: An instance of the Settings class populated with values from environment variables and .env file.
    """
    return Settings()
