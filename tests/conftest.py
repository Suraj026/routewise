from datetime import UTC, datetime
from decimal import Decimal

import pytest

from app.schemas import Decision, Generation, ModelRef, Price, Usage
from evals.contracts import Attempt, Question, ResponseRow
from evals.prompts import prompt_digest, render_prompt

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def chat_result():
    primary = ModelRef(provider="fixture", model_id="small")
    decision = Decision(
        strategy="intelligent",
        selected_role="small",
        selected_model=primary,
        confidence=0.75,
        threshold=0.75,
        router_version="v2",
        routing_ms=1.5,
    )
    answer = Generation(
        request_id="req-1",
        upstream_request_id="private-id",
        model=primary,
        text="  Four.\n",
        finish_reason="stop",
        usage=Usage(input_tokens=8, output_tokens=2),
        latency_ms=12,
        estimated_cost_usd=Decimal("0.0001"),
    )
    return decision, answer


@pytest.fixture
def make_row():
    def factory(
        index: int,
        correct: bool,
        *,
        model_id: str = "small",
        split: str = "train",
        rate: int = 1,
    ) -> ResponseRow:
        model = ModelRef(
            provider="fixture",
            model_id=model_id,
        )

        stem = f"What is {index} plus 2?"
        answer = str(index + 2)

        question = Question(
            dataset="gsm8k",
            source_config="main",
            source_revision="fixture-v1",
            source_split="test" if split == "test" else "train",
            source_index=index,
            split=split,
            question=stem,
            ground_truth=answer,
            content_digest=prompt_digest(stem),
            rendered_prompt_digest=prompt_digest(
                render_prompt(stem, None, version="v2")
            ),
        )

        price = Price(
            price_id=f"price-{model_id}",
            model=model,
            region="us-west-2",
            service_tier="standard",
            input_usd_per_million=Decimal(rate),
            output_usd_per_million=Decimal(rate),
            source_url="https://example.com/pricing",
            captured_at=NOW,
        )

        request_id = f"{model_id}-{index}"

        generation = Generation(
            model=model,
            request_id=request_id,
            text=f"#### {answer}" if correct else "#### -1",
            finish_reason="stop",
            usage=Usage(
                input_tokens=80,
                output_tokens=20,
            ),
            latency_ms=100,
        )

        attempt = Attempt(
            run_id="fixture-run",
            question_id=question.question_id,
            model=model,
            attempt_number=1,
            request_id=request_id,
            started_at=NOW,
            price=price,
            result=generation,
        )

        return ResponseRow(
            question=question,
            attempt=attempt,
        )

    return factory


@pytest.fixture
def training_rows(make_row):
    return [make_row(i, correct=i % 2 == 0) for i in range(20)]
