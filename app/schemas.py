from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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
