import json
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from unittest.mock import Mock

import httpx
import pytest
from botocore.exceptions import ClientError

from app.config import default_pilot_models
from app.providers.bedrock import BedrockProvider
from app.providers.groq import GroqProvider
from app.providers.openrouter import OpenRouterProvider
from app.schemas import ModelRef, Price, ProviderError
from evals.contracts import Attempt, Experiment, Question, ResponseRow
from evals.prompts import build_request, prompt_digest, render_prompt

MODELS = [
    *default_pilot_models(),
    ModelRef(provider="groq", model_id="openai/gpt-oss-20b"),
    ModelRef(provider="openrouter", model_id="example/math-1"),
]

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def experiment():
    return Experiment(
        run_id="offline-01",
        source_revisions={"mmlu": "demo1", "gsm8k": "demo2"},
        manifest_digest="a" * 64,
        models=tuple(MODELS),
        endpoint_ids={m.provider: "mock" for m in MODELS},
        region="us-east-1",
        service_tier="standard",
        temperature=0.0,
        max_tokens={"mmlu": 128, "gsm8k": 512},
        template_version="v1",
        extractor_version="v1",
        price_snapshot_id="synthetic-v1",
        software_revision="demo",
        synthetic=True,
    )


def sample(dataset):
    mmlu = dataset == "mmlu"

    stem = "  What is 2 + 2?  " if mmlu else "What is 1,000 plus 20?"
    choices = ("3", "4", "5", "6") if mmlu else None

    return Question(
        dataset=dataset,
        source_config="all" if mmlu else "main",
        source_revision="demo1" if mmlu else "demo2",
        source_split="validation" if mmlu else "train",
        source_index=1,
        split="pilot",
        question=stem,
        choices=choices,
        ground_truth="B" if mmlu else "1020",
        content_digest=sha256(stem.strip().lower().encode()).hexdigest(),
        rendered_prompt_digest=prompt_digest(render_prompt(stem, choices)),
    )


@pytest.mark.parametrize("dataset", ["mmlu", "gsm8k"])
def test_labels_and_metadata_never_change_prompt(experiment, dataset):
    q = sample(dataset)

    other = Question(
        **(
            q.model_dump(round_trip=True)
            | {
                "ground_truth": "C" if dataset == "mmlu" else "999",
                "source_index": 42,
                "split": "train",
            }
        )
    )

    request = build_request(q, experiment)

    assert build_request(other, experiment) == request
    assert request.temperature == experiment.temperature
    assert request.max_tokens == experiment.max_tokens[dataset]
    assert request.routing_text.startswith(q.question)

    if dataset == "mmlu":
        assert "A. 3\nB. 4\nC. 5\nD. 6" in request.routing_text
    else:
        assert "####" in request.routing_text
        assert "1020" not in request.routing_text


@pytest.mark.parametrize(
    "field", ["template_version", "source_revision", "rendered_prompt_digest"]
)
def test_stale_inputs_rejected(experiment, field):
    q = sample("mmlu")

    if field == "template_version":
        experiment.template_version = "v2"
    else:
        q = Question(**(q.model_dump(round_trip=True) | {field: "b" * 64}))

    with pytest.raises(ValueError, match="mismatch"):
        build_request(q, experiment)


def bedrock_stub(text, scenario, prompt):
    client = Mock()

    def converse(**body):
        assert body["messages"] == [{"role": "user", "content": [{"text": prompt}]}]

        if scenario == "throttled":
            raise ClientError(
                {
                    "Error": {
                        "Code": "ThrottlingException",
                        "Message": "private",
                    },
                    "ResponseMetadata": {"HTTPStatusCode": 429},
                },
                "Converse",
            )

        raw = {
            "stopReason": "max_tokens" if scenario == "truncated" else "end_turn",
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"reasoningContent": {"reasoningText": {"text": "private"}}},
                        {"text": text},
                    ],
                }
            },
        }

        if scenario != "unpriced":
            raw["usage"] = {
                "inputTokens": 30,
                "outputTokens": 20,
                "totalTokens": 50,
            }

        return raw

    client.converse.side_effect = converse

    return client


def http_stub(model, text, scenario, prompt):
    def handler(request):
        body = json.loads(request.content)

        assert body["messages"] == [{"role": "user", "content": prompt}]
        assert body["model"] == model.model_id

        if scenario == "throttled":
            return httpx.Response(429, text="private")

        raw = {
            "model": model.model_id,
            "choices": [
                {
                    "finish_reason": "length" if scenario == "truncated" else "stop",
                    "message": {
                        "role": "assistant",
                        "content": text,
                        "reasoning": "private",
                    },
                }
            ],
        }

        if scenario != "unpriced":
            raw["usage"] = {
                "prompt_tokens": 30,
                "completion_tokens": 20,
            }

        return httpx.Response(200, json=raw)

    return Mock(side_effect=handler)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS, ids=lambda m: f"{m.provider}-{m.model_id}")
@pytest.mark.parametrize(
    ("dataset", "scenario", "text", "parse", "answer", "correct"),
    [
        ("mmlu", "success", "Answer: B", "parsed", "B", True),
        ("gsm8k", "success", "#### 1,020.00", "parsed", "1020", True),
        ("mmlu", "wrong", "Answer: A", "parsed", "A", False),
        ("mmlu", "malformed", "A or B", "malformed", None, False),
        ("gsm8k", "truncated", "#### 1020", "truncated", None, False),
        ("mmlu", "throttled", None, "not_scored", None, None),
        ("gsm8k", "unpriced", "#### 1020", "parsed", "1020", True),
    ],
)
async def test_provider_to_matrix(
    experiment, model, dataset, scenario, text, parse, answer, correct
):
    q = sample(dataset)
    request = build_request(q, experiment)

    price = Price(
        price_id="synthetic-v1",
        model=model,
        region=experiment.region,
        service_tier=experiment.service_tier,
        input_usd_per_million=Decimal(1),
        output_usd_per_million=Decimal(2),
        source_url="https://example.invalid/pricing",
        captured_at=NOW,
    )

    pending = Attempt(
        run_id=experiment.run_id,
        question_id=q.question_id,
        model=model,
        attempt_number=1,
        request_id="local-1",
        started_at=NOW,
        price=price,
    )

    bedrock = bedrock_stub(text, scenario, request.routing_text)
    http = http_stub(model, text, scenario, request.routing_text)

    async with httpx.AsyncClient(transport=httpx.MockTransport(http)) as client:
        if model.provider == "bedrock":
            adapter = BedrockProvider(bedrock)

        elif model.provider == "groq":
            adapter = GroqProvider(client, api_key="test-key")

        else:
            adapter = OpenRouterProvider(
                client,
                api_key="test-key",
                upstream="mock",
            )

        try:
            result = await adapter.complete(
                request,
                model,
                2,
                request_id=pending.request_id,
            )

        except ProviderError as exc:
            result = exc.failure

    assert bedrock.converse.call_count + http.call_count == 1

    attempt = Attempt(**(pending.model_dump(round_trip=True) | {"result": result}))

    response = ResponseRow(question=q, attempt=attempt)

    saved = response.model_dump_json(round_trip=True)

    assert "private" not in saved
    assert "test-key" not in saved

    record = ResponseRow.model_validate_json(saved).to_record()

    assert record == response.to_record()
    assert record["question_id"] == q.question_id
    assert record["run_id"] == experiment.run_id
    assert record["provider"] == model.provider
    assert record["model_id"] == model.model_id
    assert record["model_response"] == text
    assert record["parse_status"] == parse
    assert record["extracted_answer"] == answer
    assert record["is_correct"] is correct

    failed = scenario == "throttled"

    assert record["request_status"] == ("failed" if failed else "success")
    assert record["error_category"] == ("rate_limit" if failed else None)

    if failed or scenario == "unpriced":
        assert record["estimated_cost"] is None

    else:
        assert record["input_tokens"] == 30
        assert record["output_tokens"] == 20
        assert record["estimated_cost"] == Decimal("0.00007")
