from typing import Literal, Self

from pydantic import Field, FiniteFloat, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings.
    """

    mode: Literal["fixture", "local", "aws"] = Field(
        default="fixture",
        description="The mode of operation for the application.",
    )
    routing_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="The threshold for routing decisions, must be between 0.0 and 1.0.",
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

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ROUTEWISE_",
        extra="ignore",
        case_sensitive=False,
        str_strip_whitespace=True,
    )


def load_settings() -> Settings:
    """
    Load the application settings from environment variables and .env file.

    Returns:
        Settings: An instance of the Settings class populated with values from environment variables and .env file.
    """
    return Settings()
