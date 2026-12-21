from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from app.schemas import ModelRef
from evals.scoring import gsm8k_reference

Dataset = Literal["mmlu", "gsm8k"]
Split = Literal["train", "validation", "test", "pilot"]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Text = Annotated[str, Field(pattern=r"\S")]
TokenLimit = Annotated[int, Field(ge=1, le=1024)]


class Question(BaseModel):
    """A benchmark question with reproducible source information."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
    )

    dataset: Dataset
    source_config: Identifier
    source_revision: Identifier
    source_split: Literal["train", "validation", "test"]
    source_index: int = Field(ge=0)
    split: Split
    subject: Text | None = None
    question: Text = Field(repr=False)
    choices: tuple[Text, Text, Text, Text] | None = Field(default=None, repr=False)
    ground_truth: Text = Field(repr=False)
    content_digest: Digest
    rendered_prompt_digest: Digest

    @computed_field
    @property
    def question_id(self) -> str:
        repo = "cais/mmlu" if self.dataset == "mmlu" else "openai/gsm8k"
        return f"{repo}/{self.source_config}/{self.source_revision}/{self.source_split}/{self.source_index}"

    @model_validator(mode="after")
    def validate_question(self) -> Self:
        pool = "validation" if self.dataset == "mmlu" else "train"
        expected = "test" if self.split == "test" else pool

        if self.source_split != expected:
            raise ValueError("Source split conflicts with project split")

        if self.dataset == "mmlu":
            if self.choices is None or self.ground_truth not in {"A", "B", "C", "D"}:
                raise ValueError("MMLU requires four choices and an A-D label")
        else:
            if self.choices is not None:
                raise ValueError("GSM8K cannot have choices")
            if gsm8k_reference("####" + self.ground_truth) != self.ground_truth:
                raise ValueError("GSM8K label must be normalized")
        return self


class Experiment(BaseModel):
    """Configuration and provenance for a reproducible benchmark run."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    run_id: Identifier
    schema_version: Literal["v1"] = "v1"
    seed: int = Field(default=42, ge=0)
    source_revisions: dict[Dataset, Identifier]
    manifest_digest: Digest
    models: tuple[ModelRef, ...] = Field(min_length=2)
    endpoint_ids: dict[Identifier, Identifier]
    region: Identifier
    service_tier: Identifier
    temperature: float = Field(ge=0, le=1)
    max_tokens: dict[Dataset, TokenLimit]
    template_version: Identifier
    extractor_version: Identifier
    price_snapshot_id: Identifier
    software_revision: Identifier
    synthetic: bool

    @model_validator(mode="after")
    def validate_run(self) -> Self:
        datasets = {"mmlu", "gsm8k"}

        if (
            self.source_revisions.keys() != datasets
            or self.max_tokens.keys() != datasets
        ):
            raise ValueError("Both datasets require revisions and token limits")

        identities = {(m.provider, m.model_id) for m in self.models}

        if len(identities) != len(self.models):
            raise ValueError("Duplicate model identity")

        providers = {m.provider for m in self.models}

        if self.endpoint_ids.keys() != providers:
            raise ValueError("Provide one endpoint ID per provider")

        if "fixture" in providers and not self.synthetic:
            raise ValueError("Fixture runs must be synthetic")

        return self
