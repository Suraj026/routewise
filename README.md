# RouteWise

RouteWise is an LLM gateway project that asks when a smaller model can answer a question well enough to skip a more expensive model. The experiment will compare routing policies on the same questions, then test latency and reliability separately through a live API.

**Research target** — Retain at least 95% of the stronger model's accuracy while reducing estimated inference cost by 20–40% relative to always using that model.

**Current status** — Phase 1 is complete. Phase 2 has reached the question and experiment contracts. You can run the offline tests, parse benchmark answers and estimate costs from synthetic prices. The provider adapters, benchmark runner, trained router, HTTP service and AWS deployment are still planned. There are no live benchmark results or selected serving models yet.

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root, install the locked dependencies and run the checks used by [GitHub Actions](.github/workflows/ci.yml).

```bash
uv python install 3.12
uv sync --locked --all-groups
uv run --no-sync ruff check app evals tests
uv run --no-sync ruff format --check app evals tests
uv run --no-sync python -m pytest -q --cov=app --cov=evals --cov-report=term-missing
```

The initial install may download dependencies. The tests run without AWS credentials, paid inference or dataset downloads. At the Phase 2.4A checkpoint, all 242 tests passed locally with 100% statement coverage across `app` and `evals`. These checks measure software behavior. Model quality and savings remain unmeasured.

### Try the scoring and pricing functions

This example uses the synthetic rates in [config/pricing.example.json](config/pricing.example.json). It makes no network calls.

```bash
uv run --no-sync python - <<'PY'
from pathlib import Path

from app.providers.pricing import estimate, get_price, load_prices
from app.schemas import ModelRef, Usage
from evals.scoring import extract

prices = load_prices(Path("config/pricing.example.json"))
model = ModelRef(provider="fixture", model_id="small")
price = get_price(prices, model, "us-east-1", "standard")

print(extract("mmlu", "Answer: (b)."))       # B
print(extract("gsm8k", "#### 1,020.00"))     # 1020
print(extract("mmlu", "A or B"))             # None
print(estimate(Usage(input_tokens=300, output_tokens=200), price))  # 0.0007 USD
print(estimate(Usage(input_tokens=300), price))                     # None
PY
```

### Configuration

The default mode is `fixture`. An optional local `.env` can be created with `cp -n .env.example .env`. Environment variables override file values. Keep credentials, raw responses, learned artifacts and infrastructure state out of Git.

| Setting in [.env.example](.env.example) | Default or behavior |
| --- | --- |
| `ROUTEWISE_MODE` | `fixture`. The settings schema also accepts `local` and `aws`. Changing the mode does not deploy resources. |
| `ROUTEWISE_AWS_REGION`, `ROUTEWISE_SERVICE_TIER` | `us-east-1`, `standard`. Price lookup requires an exact provider, model, region and tier match. |
| `ROUTEWISE_PILOT_MODELS` | JSON array of candidate model references. The serving pair is configured separately. |
| `ROUTEWISE_SMALL_MODEL`, `ROUTEWISE_STRONG_MODEL` | Both unset until a pair is chosen. Set the two JSON model references together. |
| `ROUTEWISE_PRICING_FILE` | Optional in fixture mode. Live pricing requires a verified snapshot. Never use the synthetic file for live estimates. |
| `ROUTEWISE_ROUTING_THRESHOLD` | `0.5` is a configuration default. Validation will determine the operating threshold. |
| `ROUTEWISE_FALLBACK_ENABLED`, `ROUTEWISE_CACHE_TTL_S` | Fallback defaults to off. The configured cache lifetime is 900 seconds. Both mechanisms are planned for serving only. |

## Implementation progress

| Milestone | Implemented and tested |
| --- | --- |
| Phase 1 · Local setup | Python 3.12, uv lockfile, isolated settings, fixture defaults, pytest, Ruff and GitHub Actions |
| Phase 1 · Application contracts | [Pydantic schemas](app/schemas.py) for models, usage, prices, non-streaming chat, provider responses, errors and routing decisions |
| Phase 2.1 · Pricing | [Price catalog and estimator](app/providers/pricing.py) with decimal USD rates per million tokens. Missing input or output usage yields unknown cost. |
| Phase 2.2–2.3 · Scoring | [Answer extraction](evals/scoring.py) from the final nonblank line. MMLU accepts one A–D choice. GSM8K requires `####` and a normalized decimal value. No LLM judge. |
| Phase 2.4A · Experiment inputs | [Question and Experiment](evals/contracts.py) track source identities, valid source splits, labels, digest formats, model identities, versions and synthetic runs. |

**Next** — Record individual inference attempts and one terminal result per question and model. Then implement provider adapters, a resumable SQLite runner and the pilot. The runner will check cross-split duplicates and verify manifest digests before dispatch.

## Planned architecture

```mermaid
flowchart TD
    D["MMLU and GSM8K"] --> M["Seeded manifest"]
    M --> B["Local benchmark runner"]
    B --> P["Provider adapters"]
    B --> S[("SQLite attempts and responses")]
    S --> T["Select pair, train and validate"]
    T --> R["Frozen router"]
    R --> E["Held-out policy comparison"]
    S --> E
    L["Local Uvicorn"] --> A["FastAPI"]
    G["API Gateway"] --> F["Lambda and Mangum"]
    F --> A
    A --> R
    R --> C{"Exact cache hit?"}
    C -->|Yes| O["Chat response"]
    C -->|No| H["Primary call and bounded fallback"]
    H --> P
    H --> O
```

The benchmark will bypass caching and fallback so every label belongs to the requested model. The gateway will use the frozen router, an in-memory cache locally and DynamoDB on AWS. Groq is the optional fallback provider and OpenRouter is an alternative. Langfuse traces and CloudWatch metrics will use correlation IDs with prompt logging off by default.

The planned authenticated endpoints are `POST /v1/chat/completions`, `GET /health` and `GET /models`. Terraform deployment and teardown will follow local validation and explicit approval. No provisioning is part of local setup.

## Evaluation protocol

### Select a pair

The planned Amazon Bedrock pilot runs the same 25 [MMLU](https://huggingface.co/datasets/cais/mmlu) and 25 [GSM8K](https://huggingface.co/datasets/openai/gsm8k) questions against three candidates. That is 150 planned calls before retries. The candidate IDs live in [app/config.py](app/config.py).

| Candidate | Configured Bedrock model ID |
| --- | --- |
| GPT-OSS 20B | `openai.gpt-oss-20b-1:0` |
| GPT-OSS 120B | `openai.gpt-oss-120b-1:0` |
| Qwen3 235B A22B | `qwen.qwen3-235b-a22b-2507-v1:0` |

Before any live run, verify regional access, quotas, prices, remaining account time and an explicit spending limit. Compare all candidates on at least 45 common scored and priced questions. A pair needs at least 95% valid final formats per model among successful completions, a cheaper small model and a strong-model accuracy advantage of at least 10 percentage points. Record a failed selection if no pair qualifies.

### Keep evaluation separate from training

Use seed 42, pinned dataset revisions and disjoint question IDs and normalized question stems. Draw development questions from MMLU validation and GSM8K train. Reserve the official test pools for the frozen policy.

| Project split | Full plan | Reduced plan if quota is limited | Purpose |
| --- | ---: | ---: | --- |
| Pilot | 50 | 50 | Select two candidates |
| Train | 250 | 140 | Fit the classifier and feature extraction |
| Validation | 80 | 50 | Choose thresholds and plot the cost–quality curve |
| Test | 120 | 60 | Evaluate the locked policy once |
| **Total** | **500** | **300** | **Distinct questions** |

Train logistic regression on TF-IDF, character count and word count to predict whether the small model will be correct. Route to small when its probability reaches the threshold. On validation, choose the lowest estimated cost that retains at least 95% of strong-model accuracy. Report any missed target.

Compare small-only, strong-only, random routing matched to the learned small-model usage rate, a word-count rule, the learned router and an offline oracle. Replay all policies on common eligible questions. Count malformed or truncated completions as incorrect. Track provider failures, structured refusals and policy blocks separately with unknown correctness.

### Report outcomes

| Metric | Definition on the same eligible questions |
| --- | --- |
| Accuracy | Correct answers / scored questions |
| Quality retention | Router accuracy / strong-model accuracy |
| Estimated cost reduction | 1 − router cost / strong-model cost |
| Cost per correct answer | Total estimated cost / correct answers |

Report coverage, missing usage, retries and undefined denominators. Reference prices estimate inference cost independently of credits and out-of-pocket charges. Separate total collection cost from the simulated cost of serving one answer per question. The final report will include per-dataset results, a cost–quality curve, routing distribution and mean/P95 latency. Separate live probes will measure end-to-end latency, cache hits and recovery from provider failures.
