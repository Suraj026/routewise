from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from app.providers.pricing import estimate
from app.schemas import Generation, ModelRef, Price, ProviderFailure
from evals.scoring import extract, gsm8k_reference

Dataset = Literal["mmlu", "gsm8k"]
Split = Literal["train", "validation", "test", "pilot"]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Text = Annotated[str, Field(pattern=r"\S")]
TokenLimit = Annotated[int, Field(ge=1, le=2048)]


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
    pilot_report_digest: Digest | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    policy_digest: Digest | None = Field(default=None, exclude_if=lambda v: v is None)
    models: tuple[ModelRef, ...] = Field(min_length=2)
    endpoint_ids: dict[Identifier, Identifier]
    region: Identifier
    service_tier: Identifier
    temperature: float = Field(ge=0, le=1)
    max_tokens: dict[Dataset, TokenLimit]
    # For models without CountTokens. Never use this as reported usage.
    input_reservation_tokens: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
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


class Attempt(BaseModel):
    """One dispatch, including an unresolved dispatch after a crash."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    run_id: Identifier
    question_id: Text
    model: ModelRef
    attempt_number: int = Field(ge=1)
    request_id: Identifier
    started_at: AwareDatetime
    price: Price | None = None
    result: Generation | ProviderFailure | None = None
    interrupted: bool = False

    @field_validator("started_at")
    @classmethod
    def to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_attempt(self) -> Self:
        if self.price and self.price.model != self.model:
            raise ValueError("Price belongs to another model")

        if self.result is None:
            return self

        if self.interrupted:
            raise ValueError("Interrupted attempts cannot have a result")

        if self.result.model != self.model:
            raise ValueError("Result belongs to another model")

        if isinstance(self.result, Generation):
            if self.result.request_id != self.request_id:
                raise ValueError("Request ID mismatch")

            cost = self.result.estimated_cost_usd

            if cost is not None and cost != self.estimated_cost:
                raise ValueError("Cost conflicts with usage or price")

        return self

    @property
    def request_status(self) -> str:
        if self.result is None:
            return "unknown" if self.interrupted else "in_flight"

        return "success" if isinstance(self.result, Generation) else "failed"

    @property
    def estimated_cost(self) -> Decimal | None:
        if self.price is None or self.result is None:
            return None

        return estimate(self.result.usage, self.price)


class ResponseRow(BaseModel):
    """Join a question and its terminal attempt for offline evaluation."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    question: Question
    attempt: Attempt

    @model_validator(mode="after")
    def validate_row(self) -> Self:
        if self.question.question_id != self.attempt.question_id:
            raise ValueError("Question ID mismatch")

        if self.attempt.result is None:
            raise ValueError("An unresolved attempt cannot be scored")

        return self

    def to_record(self) -> dict[str, object]:
        q, a = self.question, self.attempt
        result = a.result

        assert result is not None

        answer = None
        correct = None
        status = "not_scored"

        generation = result if isinstance(result, Generation) else None
        error = result.category if isinstance(result, ProviderFailure) else None

        if generation:
            if generation.finish_reason == "length":
                status = "truncated"

            else:
                answer = extract(q.dataset, generation.text)
                status = "parsed" if answer is not None else "malformed"

            correct = answer == q.ground_truth

        return {
            "run_id": a.run_id,
            "question_id": q.question_id,
            "dataset": q.dataset,
            "split": q.split,
            "question": q.question,
            "ground_truth": q.ground_truth,
            "provider": a.model.provider,
            "model_id": a.model.model_id,
            "model_response": generation.text if generation else None,
            "extracted_answer": answer,
            "is_correct": correct,
            "input_tokens": result.usage.input_tokens,
            "output_tokens": result.usage.output_tokens,
            "estimated_cost": a.estimated_cost,
            "latency_ms": result.latency_ms,
            "request_status": a.request_status,
            "error_category": error,
            "parse_status": status,
            "finish_reason": generation.finish_reason if generation else None,
            "price_id": a.price.price_id if a.price else None,
            "attempt_count": a.attempt_number,
        }
