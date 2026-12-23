# RouteWise

RouteWise is a FastAPI gateway that predicts whether Qwen3 235B can answer a prompt correctly. It sends the request to Qwen when confidence reaches the validation threshold of 0.75 and to GPT-OSS 120B otherwise. The classifier uses logistic regression with TF-IDF features, character count and word count.

[Benchmark report](results/final/report.md) · [Results CSV](results/final/comparison.csv) · [Local demo](#run-locally) · [Runbook](RUNBOOK.md)

## Held-out results

**The router reduced estimated inference cost by 44.89% and retained 93.69% of GPT-OSS accuracy.** It answered 104 of 120 questions correctly. The 95% retention target required 106.

Both models answered the same 60 MMLU and 60 GSM8K questions. Each strategy picks one recorded answer per question. Retention and cost reduction use GPT-OSS as the baseline.

| Strategy | Accuracy | Retention | Estimated cost (USD) | Cost reduction |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 235B | 70.00% | 75.68% | 0.003956 | 74.56% |
| GPT-OSS 120B | 92.50% | 100.00% | 0.015551 | 0.00% |
| Matched random | 79.17% | 85.59% | 0.008687 | 44.14% |
| Word count | 75.00% | 81.08% | 0.008499 | 45.35% |
| **Learned router** | **86.67%** | **93.69%** | **0.008571** | **44.89%** |
| Offline oracle | 95.83% | 103.60% | 0.007312 | 52.98% |

The router answered nine more questions correctly than random routing averaged across 100 seeds, with both sending 71 requests to Qwen. The oracle uses known outcomes to show the upper bound. Costs use reported token counts and [Oregon reference prices](config/pricing.oregon.json), independent of AWS credits.

![Validation cost and quality curves with the single frozen test result](results/final/cost-quality.png)

Qwen cost less on this workload because it produced shorter answers. The router chose it for every MMLU question and only 11 GSM8K questions. Five of the seven net lost answers came from GSM8K.

![Held-out routing distribution by dataset](results/final/routing.png)

## Live gateway results

The AWS gateway served **60/60 requests**. On 20 matched, uncached prompts, routing lowered mean latency by **8.37%** and increased estimated inference cost by **1.28%**. All 10 repeated requests hit DynamoDB and skipped inference.

The local Bedrock run served 58/60 requests. Two strong-only requests returned HTTP 502, leaving 18 matched pairs. Langfuse verified all 60 traces. Both live runs used a separate workload with fallback disabled.

![Mean and P95 client latency for successful matched requests](results/final/latency.png)

[Langfuse verification and timings](results/evidence/local.json) · [AWS measurements](results/aws-oregon-v1/summary.json) · [CloudWatch dashboard](results/images/image.png) · [Verified teardown](results/aws-oregon-v1/cleanup.json)

## Architecture

```mermaid
flowchart LR
    L[Local client] --> U[Uvicorn]
    G[API Gateway] --> F[Lambda + Mangum]
    U --> A[FastAPI + bearer auth]
    F --> A
    A --> R[Router]
    R --> C{Exact cache hit?}
    C -->|Yes| O[Response]
    C -->|No| P[Provider + optional fallback]
    P --> O
    A -.-> T[Langfuse]
    F -.-> W[CloudWatch]
```

Local mode uses an in-memory cache. The AWS demo used DynamoDB and a compact JSON scorer verified against the trained model. Terraform removed all 20 resources after the demo. The gateway also supports Groq and OpenRouter.

## Configuration and .env setup

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root, install dependencies and create a private configuration file. The copy command preserves an existing `.env`.

```bash
uv python install 3.12
uv sync --locked --all-groups
cp -n .env.example .env
```

RouteWise reads `.env` at startup. Shell variables take precedence. Keep secrets out of Git and restart the server after changes.

| Setting | Purpose |
| --- | --- |
| `ROUTEWISE_MODE`, `ROUTEWISE_LIVE_ENABLED` | Defaults of `fixture` and `false` return synthetic answers without provider calls. |
| `ROUTEWISE_GATEWAY_TOKEN` | Bearer token required for every HTTP endpoint. The demo generates a temporary one. |
| `ROUTEWISE_CACHE_ENABLED`, `ROUTEWISE_CACHE_TTL_S` | Exact-match caching is enabled for 900 seconds by default. |
| `ROUTEWISE_FALLBACK_ENABLED`, `ROUTEWISE_FALLBACK_MODEL` | Optionally try one distinct backup within the request deadline. |
| `ROUTEWISE_LANGFUSE_ENABLED` | Optional trace export requires the base URL, project ID and secret key. |

See [.env.example](.env.example) for all settings and the [runbook](RUNBOOK.md#live-gateway-configuration) for live credentials, models, pricing and timeouts. Live calls can incur charges.

## Run locally

Run the following in one Bash session. The fixture demo needs no AWS account, provider keys or trained model.

```bash
export ROUTEWISE_MODE=fixture ROUTEWISE_LIVE_ENABLED=false ROUTEWISE_LANGFUSE_ENABLED=false
export ROUTEWISE_GATEWAY_TOKEN="$(uv run --no-sync python -c 'import secrets; print(secrets.token_hex(32))')"
uv run --no-sync uvicorn app.main:app --host 127.0.0.1 --port 8000 &
gateway_pid=$!

curl --retry 5 --retry-connrefused -fsS -H @- http://127.0.0.1:8000/health \
  <<< "Authorization: Bearer $ROUTEWISE_GATEWAY_TOKEN"

curl -fsS -H @- -H 'Content-Type: application/json' \
  -d '{"model":"routewise-rule","messages":[{"role":"user","content":"What is 2 + 2?"}]}' \
  http://127.0.0.1:8000/v1/chat/completions <<< "Authorization: Bearer $ROUTEWISE_GATEWAY_TOKEN"
```

Use `GET /models` to list available routes. The API supports non-streaming chat completions. `routewise-auto` requires the verified [trained router](RUNBOOK.md#train-and-freeze-the-router-offline). Stop the demo with `kill "$gateway_pid"`.

## Reproduce the final report

After installing dependencies, regenerate the tables, 2,000 paired bootstrap samples and figures from the [saved measurements](results/evidence/). No AWS access or private model files are required.

```bash
uv run --offline --no-sync python -m evals.report
uv run --offline --no-sync python -m pytest -q
```

The [full report](results/final/report.md) includes uncertainty intervals and limitations. The [runbook](RUNBOOK.md) covers dataset collection, training, live benchmarking, Terraform deployment and cleanup.

## Engineering highlights

- Built a TF-IDF and logistic regression router that reduced estimated inference cost by **44.89%** while retaining **93.69%** of GPT-OSS accuracy across 120 held-out MMLU and GSM8K questions.
- Deployed a FastAPI gateway on AWS Lambda and API Gateway using Terraform. It served **60/60 benchmark requests**, with **8.37% lower mean latency** than GPT-OSS alone across 20 matched, uncached prompts.
- Implemented exact-match caching in DynamoDB, reducing mean latency from **1,244 ms to 300 ms** on 10 repeated requests. CloudWatch logs confirmed that all 10 cache hits avoided model calls.
