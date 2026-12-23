# RouteWise

RouteWise is an LLM gateway project that asks when a lower-cost model can answer a question well enough to skip a more expensive model. The offline benchmark compares six routing strategies on the same questions. A [live Bedrock benchmark](#live-gateway-results) measures end-to-end latency, request success and caching through the local gateway.

**Research target** — Retain at least 95% of the stronger model's accuracy while reducing estimated inference cost by 20–40% relative to always using that model.

**[Held-out result](#held-out-results)** — The learned router reduced estimated inference cost by **44.89%** and retained **93.69%** of GPT-OSS 120B's accuracy. It missed the quality target by two correct answers on this test set.

## Project overview

| Phase | Goal | Status |
| --- | --- | --- |
| 1 · Local setup | Make development and testing reproducible with validated configuration, locked dependencies and CI. | Complete |
| 2 · Providers and pilot | Compare candidate models on the same benchmark questions and select a pair based on accuracy and cost. | Complete |
| 3 · Router training and evaluation | Train the router and measure its cost and accuracy against baselines on held-out questions. | Complete |
| 4 · Gateway and reliability | Serve authenticated chat requests through FastAPI with caching and automatic fallback. | Complete |
| 5 · Observability | Track routing decisions, latency, cost and failures with structured logs, Langfuse traces and live probes. | Complete |
| 6 · AWS deployment | Deploy, verify and remove the temporary serverless gateway and CloudWatch dashboard. | Complete |
| 7 · Reporting and cleanup | Publish reproducible benchmark results and confirm that all temporary AWS resources have been removed. | Planned |

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root, install the locked dependencies and run the checks used by [GitHub Actions](.github/workflows/ci.yml).

```bash
uv python install 3.12
uv sync --locked --all-groups
uv run --no-sync ruff check app evals training infrastructure tests
uv run --no-sync ruff format --check app evals training infrastructure tests
uv run --no-sync python -m pytest -q --cov=app --cov=evals --cov=training --cov=infrastructure --cov-report=term-missing
```

The initial install may download dependencies. Tests use synthetic questions and mocked providers, so they run without AWS credentials, paid inference or dataset downloads.

### Reproduce the question manifests

Download the four pinned Parquet files from [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe/all) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) once, from the repository root.

```bash
uv run --no-sync hf download cais/mmlu \
  all/validation-00000-of-00001.parquet all/test-00000-of-00001.parquet \
  --repo-type dataset --revision c30699e8356da336a370243923dbaf21066bb9fe \
  --local-dir data/sources/mmlu
uv run --no-sync hf download openai/gsm8k \
  main/train-00000-of-00001.parquet main/test-00000-of-00001.parquet \
  --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866 \
  --local-dir data/sources/gsm8k
```

Build the full and reduced samples locally. These commands verify the files before sampling and make no model calls.

```bash
uv run --no-sync python -m evals.manifest --run-id benchmark-500-v1 --size 500 --seed 42
uv run --no-sync python -m evals.manifest --run-id benchmark-300-v1 --size 300 --seed 42
```

Each run writes `manifest.json`, `pilot.jsonl`, `train.jsonl` and `validation.jsonl` under `data/manifests/<run-id>/`. The reduced run keeps the same pilot and takes the first questions from each remaining split. Only the ordered IDs and checksum of the held-out split appear in the manifest. Keep the original Parquet files for reconstruction after the routing policy is frozen.

Record the printed digest with the experiment. Pass it as `expected_digest` to `evals.manifest.load_split` when loading a development split. Existing run directories are protected against overwrites. To check reproducibility, choose another run ID and compare the digests. The run name and creation time do not affect the digest.

### Check the benchmark workflow offline

Run the [40 integration tests](tests/test_provider_integration.py) to exercise the path from a benchmark question to a scored record.

```bash
uv run --no-sync python -m pytest tests/test_provider_integration.py -q
```

The tests verify that changing the answer key leaves the prompt unchanged and that a mismatched dataset revision, template version or prompt digest stops the request. They also check how each adapter handles correct, wrong, malformed and truncated answers, rate limits and missing token counts.

For example, a rate-limited request has unknown correctness. A completed response with a malformed answer counts as incorrect. If a provider returns a valid answer without token counts, the answer can still be scored while its estimated cost stays unknown.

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
| `ROUTEWISE_MODE`, `ROUTEWISE_LIVE_ENABLED` | Defaults are `fixture` and `false`. Live gateway requests require both a non-fixture mode and an explicit opt-in. These settings do not deploy resources. |
| `ROUTEWISE_GATEWAY_TOKEN` | Required to serve HTTP requests in every mode. Use a random bearer token of at least 32 characters. Offline experiments do not need it. |
| `ROUTEWISE_AWS_REGION`, `ROUTEWISE_SERVICE_TIER` | `us-east-1`, `standard`. Price lookup requires an exact provider, model, region and tier match. |
| `ROUTEWISE_PILOT_MODELS` | JSON array of candidate model references. The serving pair is configured separately. |
| `ROUTEWISE_SMALL_MODEL`, `ROUTEWISE_STRONG_MODEL` | Both unset until a pair is chosen. Set the two JSON model references together. |
| `ROUTEWISE_PRICING_FILE` | Optional in fixture mode. Live pricing requires a verified snapshot. Never use the synthetic file for live estimates. |
| `ROUTEWISE_ROUTER_PATH`, `ROUTEWISE_POLICY_DIR` | Default to `artifacts/study-oregon-v2/router.joblib` and `results/validation`. The frozen policy sets the automatic threshold at `0.75`. The legacy `ROUTEWISE_ROUTING_THRESHOLD` setting does not override it. |
| `ROUTEWISE_RANDOM_SMALL_RATE` | Probability of selecting the lower-cost model for a random request. Defaults to `0.5`. |
| `ROUTEWISE_CACHE_ENABLED`, `ROUTEWISE_CACHE_TTL_S` | Local caching defaults to on with a fixed lifetime of 900 seconds. Set `ROUTEWISE_CACHE_ENABLED=false` to bypass it. |
| `ROUTEWISE_FALLBACK_ENABLED`, `ROUTEWISE_FALLBACK_MODEL` | Off by default. Enabling recovery requires a configured backup. Fixture mode only uses fixture backups. |
| `ROUTEWISE_REQUEST_TIMEOUT_S`, `ROUTEWISE_PRIMARY_TIMEOUT_S`, `ROUTEWISE_FALLBACK_TIMEOUT_S` | The default request budget is 24 seconds. The primary can use up to 14 seconds and the backup up to 8 seconds within that budget. |

### Try routing locally

Run the automated gateway checks without credentials or provider calls.

```bash
uv run --no-sync python -m pytest -q -rs tests/test_live_gateway.py -k 'fixture_smoke or recovery_and_expiry'
```

Expect three passes. The first two checks send identical requests through FastAPI in memory and through Uvicorn on a temporary local port. Both verify authentication, a cache miss followed by a hit, and distinct request IDs. If the environment blocks local sockets, pytest skips the Uvicorn check. The third check simulates a Bedrock timeout, recovery and DynamoDB cache expiry.

To inspect the responses yourself, run these commands in one Bash session. They generate a temporary token, start the local API and check access without making any provider calls.

```bash
export ROUTEWISE_MODE=fixture
export ROUTEWISE_LIVE_ENABLED=false
export ROUTEWISE_CACHE_ENABLED=true
export ROUTEWISE_GATEWAY_TOKEN="$(uv run --no-sync python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run --no-sync uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log &
gateway_pid=$!

# Expect 401 without a token, then 200 with the token.
curl --retry 5 --retry-connrefused -i http://127.0.0.1:8000/health
curl -i -H @- http://127.0.0.1:8000/health <<< "Authorization: Bearer $ROUTEWISE_GATEWAY_TOKEN"
curl -sS -H @- http://127.0.0.1:8000/models <<< "Authorization: Bearer $ROUTEWISE_GATEWAY_TOKEN"

# Expect a miss followed by a hit, each with a different request ID.
# Use routewise-auto to try the learned router if the local artifact is available.
for attempt in 1 2; do
  curl -sS -H @- -H 'Content-Type: application/json' \
    -d '{"model":"routewise-rule","messages":[{"role":"user","content":"What is 2 + 2?"}]}' \
    http://127.0.0.1:8000/v1/chat/completions <<< "Authorization: Bearer $ROUTEWISE_GATEWAY_TOKEN" |
    uv run --no-sync python -c 'import json,sys; r=json.load(sys.stdin)["routing"]; print(r["cache_status"],r["request_id"])'
done

kill "$gateway_pid"
unset ROUTEWISE_GATEWAY_TOKEN ROUTEWISE_CACHE_ENABLED ROUTEWISE_LIVE_ENABLED
```

The gateway checks the [bearer header](https://www.rfc-editor.org/rfc/rfc6750.html#section-2.1) before parsing a request and returns a fresh `X-Request-ID`. Use HTTPS outside loopback. A missing or invalid server token returns `503`. With a valid configuration, missing, incorrect or duplicate credentials return `401`.

At the default `ROUTEWISE_LOG_LEVEL=INFO`, the gateway writes JSON events to standard output. Match `request_id` to the response header to follow a request through routing, cache lookup, provider attempts and completion. Cache hits have no provider attempt. Count costs once using the completion event and check `cost_complete` before treating the amount as a total. Missing token counts mean usage is unknown.

The events exclude prompts, answers, reasoning, headers, query strings and raw errors. The command above also disables Uvicorn's separate access log. A background writer can drop events if its 512-event queue fills, the output stream fails or the process exits.

Fixture mode runs the routing decision locally. Each answer is synthetic, has `routing.synthetic=true`, uses the `fixture` provider and incurs zero inference cost. The model ID identifies the simulated route. The gateway rejects chat bodies over 32 KiB with `413`.

The gateway selects a model before checking the cache. A hit requires the same ordered messages, including whitespace, generation settings, selected model and routing configuration. Only complete primary answers are eligible. A hit skips generation, marks token usage as historical and reports zero incremental inference cost. A cache failure returns `routing.cache_status="bypass"` and lets the request continue.

In fixture and local modes, each gateway process keeps up to 1,024 entries in memory and evicts the least recently used entry when full. Reads never extend the expiry time. Restarting the process clears its cache.

| Chat alias | How the gateway selects a model |
| --- | --- |
| `routewise-small` | Always choose the lower-cost model. |
| `routewise-strong` | Always choose the stronger model. |
| `routewise-random` | Draw once per request using the configured probability. |
| `routewise-rule` | Choose the lower-cost model for at most 94 words with the current policy. |
| `routewise-auto` | Run the trained classifier on the exact final user message. Choose the lower-cost model at a predicted probability of at least 0.75. |

At startup the gateway checks the trusted policy digest, model checksum, package versions and configured model pair. With the verified study bundle the two model IDs correspond to Qwen3 235B and GPT-OSS 120B. The local Joblib file is excluded from Git. If it is missing or incompatible, `GET /health` returns `router_available: false`, `GET /models` lists the four baselines and `routewise-auto` returns `503`. Invalid chat requests, including streaming, return `400`.

### Optional Langfuse tracing

Export is off by default. Test the integration with a mock Langfuse receiver, without credentials or network access.

```bash
uv run --no-sync python -m pytest -q tests/test_observability.py tests/test_langfuse.py
```

Run from the repository root. RouteWise reads `.env` at startup. Set `ROUTEWISE_LANGFUSE_BASE_URL` to your project's [regional HTTPS origin](https://langfuse.com/docs/api-and-data-platform/features/public-api), add `ROUTEWISE_LANGFUSE_PROJECT_ID` and `ROUTEWISE_LANGFUSE_SECRET_KEY` privately, then set `ROUTEWISE_LANGFUSE_ENABLED=true`. Exported variables override the file. Restart any running gateway after changes. New authenticated requests automatically send metadata, including in fixture mode. Earlier requests cannot be backfilled.

To check tracing without starting a server or using AWS, run the following command. It sends one synthetic chat trace to Langfuse and checks that the routing, cache and generation observations appear under the same trace ID. The project key needs trace write and read access.

```bash
uv run --no-sync python -m evals.live trace
```

Look for `"verified": true` and search the returned trace ID in the `fixture` environment. The `langfuse_export` log records the upload outcome. An `accepted` upload can take time to appear. The command retries reads only. For `http_error` with 401 or 403, check the region, project ID, key and permissions. For `timeout`, try `ROUTEWISE_LANGFUSE_TIMEOUT_S=5`. The separate `estimate` and `check` commands create no traces.

Run the local chat example twice. Look up each response's `X-Request-ID` as the trace ID in Langfuse. Each [OpenTelemetry trace](https://langfuse.com/integrations/native/opentelemetry) shows the route and cache lookup. Only actual attempts create generation spans. A fallback adds a second generation. Usage and estimated cost are included when available. The gateway sends one batch after the response body, within the remaining request budget and `ROUTEWISE_LANGFUSE_TIMEOUT_S` (default 1 second). Failed or late exports are dropped without retrying. The console log level does not filter traces.

Training, replay and report commands stay offline. For a separate [score export](https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-sdk), call `await evals.replay.export_replay_scores(rows, policy, settings, split="validation")` with a single split and the frozen policy. This sends one evaluator trace and one boolean correctness score per eligible ML decision. It skips incomplete, failed or unpriced pairs and returns the number accepted before the first export failure. Stable IDs link scores to replay rows without sending questions, answers or raw row IDs.

### Measure gateway latency and caching

With the frozen router installed, run this command in the same shell as the local fixture example, before stopping Uvicorn or unsetting the token. Use the same token for the server and client. Leave Langfuse disabled for an entirely local run.

```bash
uv run --no-sync python -m evals.probes --base-url http://127.0.0.1:8000 --seed 42
```

The runner checks the authenticated gateway mode, learned router and cache first. The 60 chat requests use separate prompts from [the probe workload](evals/probes.py). The health check is outside the timed sample.

| Requests | What they measure |
| --- | --- |
| 40 | The same 20 prompts go to strong-only and intelligent routing in seeded random order. Each request uses temperature 0, a 256-token output limit and `Cache-Control: no-store` to skip cache reads and writes. |
| 10 | Ten new ticket IDs test initial cache misses. A unique run ID keeps earlier entries out of this sample. |
| 10 | The same tickets test repeat hits. A hit has no generation attempt and zero incremental cost. |

Each run creates a new directory under `data/probes/` with a running `ledger.jsonl` and a final `summary.json`. Use `--output` for a different new directory. The ledger records the reservation before each dispatch and omits prompts, answers and credentials. A dispatch without an outcome may have reached the provider. Check it before starting another run.

Mean and nearest-rank P95 client times use only pairs where both strategies succeeded. Treat P95 as descriptive with only 20 pairs. The report also gives mean routing time, request success, fallback recovery and cache hits. Ten hits across 20 eligible lookups means a 50% hit rate even when all repeats hit. Unknown attempts are counted separately. Trace IDs are correlation keys and require separate verification in Langfuse. Fixture results check behavior only. The client cannot identify Lambda cold starts.

**Live requests can spend credits.** Only use an authorized gateway and an approved spending limit. A live run requires both `--live` and `--budget-usd` on the client. The server must already have live inference enabled. The runner reserves all 60 requests at the higher reference cost of the two possible routes, including one distinct backup when configured. Each attempt allows 4,096 input and 256 output tokens for estimation. This is an estimate, and actual charges may differ. Missing prices or insufficient budget stop the run before chat. There are no automatic client retries.

### Live gateway results

On December 22, 2026, the local FastAPI gateway sent requests to Bedrock in Oregon. The seed-42 run recorded **58 successful requests out of 60**. Langfuse verified all 60 traces, including the two failures.

| Strategy | Uncached successes | Mean latency | P95 latency | Mean routing time | Estimated cost for 18 pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strong-only | 18/20 | 2,123 ms | 5,328 ms | 0.003 ms | $0.00195165 |
| Intelligent | 20/20 | 2,085 ms | 4,848 ms | 2.458 ms | $0.00200461 |

Timing and cost comparisons use the 18 prompts where both strategies succeeded. Intelligent routing was faster on 10 of 18 prompts, with 1.78% lower mean latency and 2.71% higher estimated cost on this sample. At this size, nearest-rank P95 is the slowest observation in each group. These prompts were separate from the held-out accuracy benchmark.

Intelligent routing selected Qwen on 5 of 20 prompts and GPT-OSS on 15. Strong-only requests for prompt IDs 11 and 13 returned HTTP 502 with `invalid_response`. Their costs are unknown, so the $0.00514271 estimate across all priced requests is incomplete. Fallback was disabled. The cache recorded 10 initial misses and 10 repeat hits, each of which avoided a model call.

### Run the Oregon benchmark with Langfuse

Use the frozen router and the existing AWS credentials from the study. The launcher selects the verified Bedrock pair and regional pricing snapshot, creates a temporary token, starts Uvicorn on a free loopback port and closes it after the run. There is no need to start a separate server, change the gateway token or edit `.env`.

First check the estimated reservation offline. With the frozen prices and fallback disabled, the 60-request reservation is $0.067584. The amount changes if you configure a backup. This launcher supports backups priced in the Oregon Bedrock snapshot.

```bash
uv run --no-sync python -m evals.live estimate
```

If you configured [Langfuse in `.env`](#optional-langfuse-tracing), skip the Bash prompts below and run just the `check` command. Otherwise, enter the HTTPS origin for your [Langfuse region](https://langfuse.com/docs/api-and-data-platform/features/public-api), project ID and secret key. Use a project key with trace read and write access. The secret prompt hides your input. The `check` command reads Langfuse observations and verifies AWS plan status, remaining credits, model access, prices and quotas. It makes no model calls. Check credit eligibility separately.

```bash
read -rp "Langfuse HTTPS origin without /api (e.g. https://us.cloud.langfuse.com) > " ROUTEWISE_LANGFUSE_BASE_URL
read -rp "Langfuse project ID > " ROUTEWISE_LANGFUSE_PROJECT_ID
read -rsp "Langfuse secret key > " ROUTEWISE_LANGFUSE_SECRET_KEY
echo
export ROUTEWISE_LANGFUSE_BASE_URL ROUTEWISE_LANGFUSE_PROJECT_ID ROUTEWISE_LANGFUSE_SECRET_KEY
export ROUTEWISE_LANGFUSE_ENABLED=true
uv run --no-sync python -m evals.live check
```

**The following command spends credits and sends redacted telemetry to Langfuse.** Run it only after choosing a spending limit. It repeats the readiness checks and spaces requests according to the applied quotas. Waiting between requests is excluded from the client timings. The output directory must be new.

```bash
read -rp "Approved estimated budget in USD > " budget
uv run --no-sync python -m evals.live run --live --budget-usd "$budget" --output data/probes/oregon-v1
```

After the run, verify the recorded requests against the [Langfuse observations API](https://langfuse.com/docs/api-and-data-platform/features/public-api). This reads span names, types and relationships without requesting prompt or answer fields. If traces are still arriving, repeat only `verify`. It refreshes `traces.json` without calling Bedrock or changing the original ledger and summary.

```bash
uv run --no-sync python -m evals.live verify --output data/probes/oregon-v1
cat data/probes/oregon-v1/summary.json
unset ROUTEWISE_LANGFUSE_SECRET_KEY ROUTEWISE_LANGFUSE_ENABLED
```

Check `complete` in `traces.json` separately from `success_rate` in `summary.json`. A fully traced outage is still a failed request. A missing trace alone does not establish a model failure.

### Live gateway configuration

**Live chat requests can incur charges.** Keep `ROUTEWISE_LIVE_ENABLED=false` for offline use. The benchmark CLIs retain their separate live flags and budgets. The gateway's price estimates do not cap spending.

| Mode | Required configuration when live serving is enabled |
| --- | --- |
| `local` | Set the gateway token, both model references, pricing file, region and tier. Groq needs `ROUTEWISE_GROQ_API_KEY`. OpenRouter needs `ROUTEWISE_OPENROUTER_API_KEY` and a single `ROUTEWISE_OPENROUTER_UPSTREAM`. Explicit Bedrock models use the AWS SDK credential chain. A Groq or OpenRouter pair works without AWS. |
| `aws` | Use a Bedrock pair, either from the verified policy or explicitly configured. Supply the gateway token through `ROUTEWISE_GATEWAY_TOKEN_PARAMETER`. Configure `ROUTEWISE_CACHE_TABLE` to use an existing DynamoDB table. Without a table the cache is bypassed. |

Use `ROUTEWISE_PRICING_FILE=config/pricing.oregon.json` and `ROUTEWISE_AWS_REGION=us-west-2` for the frozen Bedrock pair. The file contains study reference prices. Verify rates before live use. Every active model, including a configured fallback, must have a matching provider, model ID, region and tier. Missing required configuration returns `503`. A different model pair disables `routewise-auto` until a matching trained policy is available.

The Lambda entry point is `app.main.handler`. It uses [Mangum](https://mangum.fastapiexpert.com/adapter/) for API Gateway HTTP API v2 events. In AWS mode the gateway reads configured [SecureString parameters](https://docs.aws.amazon.com/systems-manager/latest/APIReference/API_GetParameter.html) once per application instance. For an external backup, supply its parameter name using the corresponding `ROUTEWISE_*_API_KEY_PARAMETER` setting in [.env.example](.env.example). Enable external fallback only for prompts that may be shared with that provider.

The DynamoDB cache uses a string partition key named `cache_key` and a numeric [TTL attribute](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/TTL.html) named `expires_at`. Reads check expiry immediately. Writes include answer text, model, finish reason and source usage, so use a table suitable for that data. Entries approaching the [item size limit](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Constraints.html) are skipped.

### Verify provider integration and fallback offline

The gateway can try one distinct backup after a timeout, connection failure, rate limit or temporary provider error. Authentication errors, invalid requests, exhausted quotas, policy blocks and refusals stop immediately. A second failure ends the request. When both models share a provider, the gateway honors its retry delay and skips the backup if the delay would consume the remaining budget.

The deadline starts before the gateway reads the request body. Routing, cache lookup, waiting and both attempts share that deadline. A successful recovery reports the original selection, actual serving model, `fallback_reason` and any reported `failed_primary_usage`. The serving model's usage stays in `usage`. The estimate adds known costs from both attempts. Missing usage sets `cost_complete=false`, and a timed-out call may still incur charges. The gateway never caches backup answers.

Run the tests below to simulate provider calls, fallback, DynamoDB cache operations and Lambda events. All external services are mocked.

```bash
uv run --no-sync python -m pytest tests/test_{api,cache,fallback,dynamodb,live_gateway}.py -q
```

### Build the Lambda package locally

Use Linux x86-64 with Python 3.12 and run from the repository root. After `uv sync --locked --all-groups`, the package tests use cached wheels and a synthetic router. The study build also needs the original `artifacts/study-oregon-v2/router.joblib` and the `benchmark-500-v2` training and validation manifests. These commands make no AWS calls.

```bash
uv run --no-sync python -m pytest tests/test_package.py -q
uv run --no-sync python -m infrastructure.package
sha256sum build/routewise.zip build/routewise.json
```

The [builder](infrastructure/package.py) targets [Lambda-compatible wheels](https://docs.aws.amazon.com/lambda/latest/dg/python-package.html) and checks the [direct upload limits](https://docs.aws.amazon.com/lambda/latest/dg/gettingstarted-limits.html) of 50 MiB zipped and 250 MiB expanded. The dependencies with scikit-learn alone measured 79.86 MiB zipped. The compact package measured 21.32 MiB zipped and 35.08 MiB expanded.

The [compact scorer](app/routing/compact.py) uses the original vocabulary, TF-IDF weights, standardized lengths and logistic regression coefficients. The build stops if any of 250 training prompts, 80 validation prompts or five edge cases changes route or differs in probability by more than `1e-6`. The original training artifact and held-out data remain untouched.

Keep both build outputs together. `build/routewise.zip` contains the gateway, runtime dependencies, compact model, policy and reference prices. `build/routewise.json` provides the matching file paths, policy checksum and region for the Lambda environment. Both are ignored by Git. Deployment still requires explicit approval.

### Validate Terraform locally

Build the Lambda ZIP first. The [Terraform module](infrastructure/terraform/) reads the matching settings, the frozen model pair and the Oregon price catalog. From the repository root, use [Terraform 1.13.5](https://releases.hashicorp.com/terraform/1.13.5/) or a compatible release. The first line also supports a project-local Terraform binary.

```bash
export PATH="$PWD/build/tools:$PATH"
terraform -chdir=infrastructure/terraform fmt -check -recursive
terraform -chdir=infrastructure/terraform init -backend=false -lockfile=readonly
terraform -chdir=infrastructure/terraform validate
terraform -chdir=infrastructure/terraform test
```

Initialization downloads the locked provider. [Mock-provider tests](https://developer.hashicorp.com/terraform/language/tests/mocking) check the default resources, optional backup and tracing, and rejection of wildcard parameter paths. They need no AWS credentials. CI uses disposable package inputs for these tests and separately exercises the Lambda build with a fitted fixture.

### AWS demo and cleanup

**Deployment requires explicit approval.** The module targets Oregon. It exposes three HTTP routes and FastAPI checks the bearer token on each one. Invalid requests can still invoke Lambda. The default [HTTP throttle](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-throttling.html) is two requests per second with a burst of four. It is best effort. The application, Lambda and HTTP integration have 24, 28 and 30 second timeouts respectively.

The function role can invoke the selected [Bedrock models and default project](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html), read the configured SSM parameters, read and write individual cache entries, and write its own log streams. The [dashboard](infrastructure/terraform/monitoring.tf) tracks HTTP counts and errors, Lambda invocations and failures, P95 latency and duration, and application, provider and fallback counters. Both log groups retain three days. Review charges for inference, logs, custom metrics, the dashboard and API traffic before applying.

Supply an existing [SSM SecureString](https://docs.aws.amazon.com/systems-manager/latest/userguide/secure-string-parameter-kms-encryption.html) named `/routewise/demo/gateway-token` in `us-west-2` or set `gateway_token_parameter` to another path. Use the default SSM encryption key and a random 64-character hex token. Keep secret values outside Terraform. The module does not read the local `.env`. Successful secret reads are cached per Lambda instance, so refresh the function after rotating keys.

Fallback and Langfuse are off by default. To opt in, use the relevant settings in a private `infrastructure/terraform/terraform.tfvars`. Confirm model access and price coverage before enabling a backup. The example uses the third model in the study catalog. Replace the Langfuse origin and project ID with those of the intended project. Supply a separate SecureString for the trace key.

```hcl
fallback_model_id = "openai.gpt-oss-20b-1:0"
langfuse = {
  base_url         = "https://us.cloud.langfuse.com"
  project_id       = "your-project-id"
  secret_parameter = "/routewise/demo/langfuse"
}
```

### Review the first deployment

Use the same AWS profile for planning, review and cleanup. If you use a named profile, set `AWS_PROFILE` in your shell first. The default configuration requires no Terraform variables. Keep the local state, [saved plan](https://developer.hashicorp.com/terraform/cli/commands/plan), variable file and both build outputs private and available until cleanup.

From the repository root, run the following commands once to generate a plan. These commands do not provision resources or require an existing token. If the plan already exists, skip to the review command.

```bash
export PATH="$PWD/build/tools:$PATH"
umask 077
aws sts get-caller-identity --region us-west-2
terraform -chdir=infrastructure/terraform init -input=false -lockfile=readonly
terraform -chdir=infrastructure/terraform plan -input=false -out=demo.tfplan
```

Run the [read-only review](infrastructure/review.py) against the saved plan. It keeps the [Terraform JSON](https://developer.hashicorp.com/terraform/cli/commands/show) in memory. It uses STS, [Free Tier plan status](https://docs.aws.amazon.com/aws-cost-management/latest/APIReference/API_freetier_GetAccountPlanState.html) and [SSM parameter metadata](https://docs.aws.amazon.com/systems-manager/latest/APIReference/API_DescribeParameters.html). It never retrieves parameter values or calls a model.

```bash
uv run --no-sync python -m infrastructure.review
```

The check expects the initial 20 resource creations, with zero changes or deletions. It compares the account, ZIP checksum, region, router policy and model pair. Review the actual IAM statements, throttles, deployment names and any values marked known after apply with `terraform -chdir=infrastructure/terraform show demo.tfplan` locally. Keep the full output private.

- If `time_remaining` or `credits_remaining` is false, stop. Reserve the final 24 hours before expiry for cleanup. Verify credit eligibility separately.
- A `missing` parameter must be created separately after approval. A pre-existing parameter requires an ownership check. Never overwrite or delete a shared parameter. Resolve `wrong_type` or `verify_kms_key` before deploying.
- The default 60-request probe reserves $0.067584 at the frozen Bedrock prices. As an illustrative scenario, 61 HTTP requests including health at 512 MiB and 28 seconds per invocation would add about $0.0143 at the published [Lambda](https://aws.amazon.com/lambda/pricing/) and [HTTP API](https://aws.amazon.com/api-gateway/pricing/) example rates. Actual charges depend on region, runtime, traffic and credits. Allow separately for DynamoDB, logs, [CloudWatch metrics and dashboard](https://aws.amazon.com/cloudwatch/pricing/), data transfer and any third-party usage. Neither the estimate nor throttling caps spending.

### Deploy only after approval

For a missing default token, use this command **only after approval to create the demo parameter**. It generates the value inside the process and refuses to replace an existing parameter. Record the name for cleanup. The AWS profile must match the reviewed account. Skip this step for a verified existing token.

```bash
uv run --no-sync python - <<'PY'
import secrets
import boto3

boto3.client("ssm", region_name="us-west-2").put_parameter(
    Name="/routewise/demo/gateway-token",
    Value=secrets.token_hex(32),
    Type="SecureString",
    Tier="Standard",
    Overwrite=False,
    Tags=[{"Key": "Project", "Value": "RouteWise"}],
)
PY
```

Repeat the review after secret setup. Compare the plan and ZIP checksums with the approved versions. Regenerate and review the plan if the configuration changes. Only deploy after explicit approval of that exact plan.

```bash
terraform -chdir=infrastructure/terraform apply demo.tfplan
terraform -chdir=infrastructure/terraform output
```

After the demo, review the destruction plan, confirm removal and verify an empty state. Check the AWS inventory separately. Terraform deletes the cache and log groups. It leaves external SSM parameters in place. Remove only approved demo-owned parameters and preserve shared ones.

```bash
terraform -chdir=infrastructure/terraform plan -destroy
terraform -chdir=infrastructure/terraform destroy
terraform -chdir=infrastructure/terraform state list
```

### Deployed gateway benchmark

The [Oregon run on December 23, 2026](results/aws-oregon-v1/summary.json) completed 60 of 60 requests through API Gateway and Lambda. The first 40 requests compared the same 20 prompts in shuffled order with caching bypassed. The timings include client network latency.

| Strategy | Mean | P95 | Mean routing time | Estimated inference cost for 20 requests |
| --- | ---: | ---: | ---: | ---: |
| Strong only | 1,760.67 ms | 2,760.53 ms | 0.005 ms | $0.00229725 |
| Intelligent | 1,613.36 ms | 2,611.67 ms | 0.071 ms | $0.00232670 |

Intelligent routing selected Qwen for 5 of 20 prompts. Mean latency was 8.37% lower and estimated inference cost was 1.28% higher on this small sample. The held-out benchmark measures accuracy and policy costs separately.

All 10 fresh cache requests missed and all 10 repeats hit DynamoDB. Mean latency fell from 1,244.05 ms on misses to 300.15 ms on hits. The 50 generations across the run cost an estimated $0.00549155 at reference prices, excluding infrastructure charges and credits. Fallback and Langfuse were disabled for this deployment.

[CloudWatch evidence](results/aws-oregon-v1/cloudwatch.json) matched all 60 chat request IDs and confirmed that the 10 cache hits made no provider calls. The monitoring window included one health check, bringing the total to 61 API requests and 61 Lambda invocations. No API errors, Lambda errors or throttles were recorded.

The demo ended on December 23, 2026 at 07:37 UTC. Terraform destroyed all 20 managed resources. The [cleanup checks](results/aws-oregon-v1/cleanup.json) confirmed an empty Terraform state and removal of the separately managed gateway token.

## Architecture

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

The benchmark bypasses caching and fallback so every label belongs to the requested model. The local gateway uses the frozen router and an in-memory cache. The AWS module configures DynamoDB and a CloudWatch dashboard. It supports an optional priced Bedrock backup. The local gateway also supports Groq and OpenRouter. Langfuse traces and JSON logs share a request ID.

Terraform deployment and teardown will follow local validation and explicit approval. No provisioning is part of local setup.

## Evaluation protocol

### Select a pair

The Amazon Bedrock pilot runs the same 25 [MMLU](https://huggingface.co/datasets/cais/mmlu) and 25 [GSM8K](https://huggingface.co/datasets/openai/gsm8k) questions against three candidates. That is 150 planned calls before retries. The candidate IDs live in [app/config.py](app/config.py).

| Candidate | Configured Bedrock model ID |
| --- | --- |
| GPT-OSS 20B | `openai.gpt-oss-20b-1:0` |
| GPT-OSS 120B | `openai.gpt-oss-120b-1:0` |
| Qwen3 235B A22B | `qwen.qwen3-235b-a22b-2507-v1:0` |

Before any live run, verify regional access, quotas, prices, remaining account time and an explicit spending limit. Compare all candidates on at least 45 common scored and priced questions. A pair needs at least 95% valid final formats per model among successful completions, a cheaper small model and a strong-model accuracy advantage of at least 10 percentage points. Record a failed selection if no pair qualifies.

### Run and verify the revised Bedrock pilot

The revised pilot selected **Qwen3 235B** for the lower-cost route and **GPT-OSS 120B** for the strong route. Both completed all 50 requests. Two invalid GPT-OSS 20B responses left 48 common questions for screening. Qwen answered 38 correctly at an estimated $0.00178948 total on those questions. GPT-OSS 120B answered all 48 correctly at an estimated $0.00614595. The `small` alias reflects estimated cost on this workload. Qwen used just 237 output tokens across the 48 questions.

The first pilot found no eligible pair on 45 common questions. All five invalid GPT-OSS 20B responses used the full 1,024 output tokens. GPT-OSS 20B and Qwen missed the format requirement. The revised pilot repeats all 150 requests with the same question IDs, scoring rules and selection thresholds. It asks for one line containing only `Answer: <letter>` or `#### <number>`. Preserve the original `results/pilot.json` and `data/runs/pilot-oregon-v1.sqlite3` for comparison.

The pilot uses Oregon (`us-west-2`) for all three models. The [Qwen3 model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-qwen-qwen3-235b-a22b-2507.html) lists in-region Bedrock Runtime support in Oregon. The same card and the [20B](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-20b.html) and [120B](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-120b.html) cards list CountTokens as unsupported. The experiment reserves 4,096 input tokens per request and sets a 2,048-token output ceiling. It stops on an observed input overrun. Only provider-reported usage counts toward measured cost estimates. Unknown usage retains the reservation. This local estimate cannot guarantee an AWS billing cap.

From the repository root, create the revised manifest once from the pinned local files. Skip this step if `data/manifests/benchmark-500-v2` already exists.

```bash
uv run --no-sync python -m evals.manifest --run-id benchmark-500-v2 --size 500 --seed 42 --template-version v2
```

Check the estimate and local state. Before the first call, expect `pilot-oregon-v2` and `not_started`.

```bash
uv run --no-sync python -m evals.bedrock_pilot estimate
uv run --no-sync python -m evals.bedrock_pilot status
```

Use the AWS SDK credential chain, for example a temporary session selected with `AWS_PROFILE`. Keep credentials outside the project. Check that the account's credits cover the intended usage. Review the [regional prices](https://aws.amazon.com/bedrock/pricing/) against [the reference snapshot](config/pricing.oregon.json). The read-only preflight checks the public regional AWS price list, [Free plan state](https://docs.aws.amazon.com/aws-cost-management/latest/APIReference/API_freetier_GetAccountPlanState.html), available credits, model access and applied request and token quotas. It won't invoke a model or prove that runtime invocation is authorized.

```bash
uv run --no-sync python -m evals.bedrock_pilot preflight
```

Preflight uses `freetier:GetAccountPlanState`, `bedrock:GetFoundationModelAvailability`, `bedrock:GetFoundationModel` and `servicequotas:ListServiceQuotas`. Live inference requires `bedrock:InvokeModel` for the three candidate models in Oregon. The verification command uses `cloudwatch:GetMetricStatistics`. No command creates AWS infrastructure, changes a subscription or requests a quota increase.

**Only the following command starts billable inference.** Choose the run budget in USD after reviewing the estimate. This command repeats preflight. It runs 150 planned calls with up to three attempts per question and model. A budget below the projected amount can leave the run incomplete. Use one collector and keep the same budget, files and configuration on restart.

```bash
read -r -p "Approved pilot budget in USD: " PILOT_BUDGET
uv run --no-sync python -m evals.bedrock_pilot run --live --budget-usd "$PILOT_BUDGET"
```

Check progress in a second terminal. Local status reads `data/runs/pilot-oregon-v2.sqlite3` and shows attempts, outcomes, unique upstream IDs, reserved costs and terminal rows. A terminal row can be a failure. A pending request during collection may still be running. After an interruption, reconcile pending requests before replay because AWS may already have processed them.

```bash
uv run --no-sync python -m evals.bedrock_pilot status
uv run --no-sync python -m evals.bedrock_pilot verify
uv run --no-sync python -m evals.bedrock_pilot report
```

Only `verify` in this block queries AWS. It reads [CloudWatch Invocations](https://docs.aws.amazon.com/bedrock/latest/userguide/monitoring-runtime-metrics.html) for each model during the local run window. Metrics can lag, include unrelated traffic and omit throttled requests. A null value means no datapoints were returned. The live command writes `results/pilot-v2.json` after all 150 terminal rows exist. The offline `report` command can regenerate it from the same ledger. Review the common count, format failures, truncation, cost, latency, pair disagreements and selected pair or stop reason before bulk collection. Keep the database and raw responses local.

### Collect training and validation responses

From the repository root, use the full `benchmark-500-v2` manifest and the committed `results/pilot-v2.json`. The study checks both splits and the pilot's reference prices before dispatch. Only Qwen3 235B and GPT-OSS 120B participate. The 250 training questions require 500 planned calls and the 80 validation questions require 160. The held-out split stays sealed.

The first two commands are offline. Preflight checks AWS access, account status, regional pricing and quotas without inference.

```bash
uv run --no-sync python -m evals.bedrock_study estimate
uv run --no-sync python -m evals.bedrock_study status
uv run --no-sync python -m evals.bedrock_study preflight
```

**The live command starts billable inference.** Choose one USD budget for both splits. The estimate reserves 4,096 input and 2,048 output tokens per attempt. At the pinned rates the reservation is $1.5003648 for 660 attempts or $4.5010944 if all requests take three attempts. The runner charges reported usage against the local limit and holds reservations for unknown costs. This cannot guarantee an AWS billing cap.

```bash
read -r -p "Combined study budget in USD: " STUDY_BUDGET
uv run --no-sync python -m evals.bedrock_study run --live --budget-usd "$STUDY_BUDGET"
```

Use one collector. Monitor with `status` from a second terminal. Restart a stopped run with the same command, budget, source files and configuration. The runner skips terminal responses, including recorded failures. If a pending request remains after a crash, reconcile it before restarting to avoid paying twice. An exhausted budget stops collection. The existing run locks its original limit.

```bash
uv run --no-sync python -m evals.bedrock_study status
uv run --no-sync python -m evals.bedrock_study report
uv run --no-sync python -m evals.bedrock_study verify
```

The local report checks the 660 terminal rows and prints per-split coverage, errors and priced pairs. A complete run may contain failures. Only `verify` queries CloudWatch in this block. Keep the raw responses in the ignored `data/runs/study-oregon-v2.sqlite3` database. Collection ends before training or threshold selection.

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

### Train and freeze the router offline

Run this from the repository root with the completed study database and the matching v2 manifest. The command checks the study, fits on Qwen's 250 training outcomes, tunes on 80 validation questions and verifies the reloaded model against the original predictions. It makes no API calls.

```bash
uv run --no-sync python -m training.freeze
```

The local model lives in `artifacts/study-oregon-v2/router.joblib`. The [policy metadata](results/validation/policy.json) records the model checksum, selected parameters and experiment settings. The [validation report](results/validation/report.json) records the policy digest, sweeps and random-routing spread. An identical rerun preserves saved files. The command refuses to overwrite conflicting results.

**Validation results** — Both tuned strategies answered 72 of 80 questions correctly. The learned router sent 46 questions to Qwen at a 0.75 probability threshold. The word-count rule sent 51 at a cutoff of 94 words, including prompt instructions, and had slightly lower estimated cost. Both cutoffs were frozen before test collection.

| Strategy | Accuracy | Retention | Estimated cost reduction | Mean provider latency |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 235B | 81.25% | 86.67% | 71.27% | 626 ms |
| GPT-OSS 120B | 93.75% | 100.00% | 0.00% | 1,494 ms |
| Random, 100 seeds | 86.53% | 92.29% | 40.98% | 1,000 ms |
| Word count | 90.00% | 96.00% | 40.73% | 968 ms |
| Logistic regression | 90.00% | 96.00% | 39.95% | 1,013 ms |
| Offline oracle | 95.00% | 101.33% | 59.38% | 775 ms |

The [comparison CSV](results/validation/comparison.csv) uses fractions and USD. Random routing sends exactly 46 questions to Qwen in each trial. The oracle can exceed 100% retention because it sees both answers and their scores. Latencies come from replaying recorded provider timings and exclude gateway overhead.

![Validation cost reduction and accuracy retention by routing cutoff](results/validation/curve.png)

### Held-out results

Both models answered all 120 questions on the first attempt. All 240 responses parsed successfully and had token usage. The [report](results/heldout/report.json) and [comparison CSV](results/heldout/comparison.csv) cover the same 60 MMLU and 60 GSM8K questions for every strategy.

| Strategy | Accuracy | Retention | Estimated cost reduction | Mean provider latency |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 235B | 70.00% | 75.68% | 74.56% | 556 ms |
| GPT-OSS 120B | 92.50% | 100.00% | 0.00% | 1,915 ms |
| Random, 100 seeds | 79.17% | 85.59% | 44.14% | 1,105 ms |
| Word count | 75.00% | 81.08% | 45.35% | 1,126 ms |
| Logistic regression | 86.67% | 93.69% | 44.89% | 1,103 ms |
| Offline oracle | 95.83% | 103.60% | 52.98% | 901 ms |

GPT-OSS answered 111 questions correctly. Retaining 95% required at least 106 correct. The frozen router scored **104/120**, down from 96.00% retention on validation. It sent 71 questions to Qwen, matching the count in each random trial. At that usage rate the router answered nine more questions correctly than random routing averaged.

| Dataset | Routed to Qwen | Router correct | GPT-OSS correct |
| --- | ---: | ---: | ---: |
| MMLU | 60/60 | 53/60 | 55/60 |
| GSM8K | 11/60 | 51/60 | 56/60 |

Collecting both answers cost an estimated $0.01950625 at the recorded reference prices. Serving one answer per question would have cost $0.00857070 with the learned router and $0.01555065 with GPT-OSS alone. These estimates exclude AWS credits. Latency uses recorded provider timings and excludes gateway overhead.

### Run the held-out evaluation once

Use the verified local router and the original pinned Parquet files. The command checks the frozen policy and model checksums. It keeps the ML threshold at 0.75 and the rule at 94 words. There is no test-time tuning. Run the following from the repository root. The estimate and status are offline. Preflight checks AWS access, prices and quotas without inference.

```bash
uv run --no-sync python -m evals.heldout estimate
uv run --no-sync python -m evals.heldout status
uv run --no-sync python -m evals.heldout preflight
```

**The live command starts billable inference.** Choose a separate USD budget. It reconstructs the original 60 MMLU and 60 GSM8K test questions in memory, checks their ordered IDs and checksum, then calls both models. The local reservation estimate is $0.5455872 for 240 requests or $1.6367616 if every request needs three attempts. This is not a hard AWS billing cap.

```bash
read -r -p "Held-out budget in USD: " TEST_BUDGET
uv run --no-sync python -m evals.heldout run --live --budget-usd "$TEST_BUDGET"
```

Use one collector. The ledger at `data/runs/heldout-oregon-v2.sqlite3` is separate from the training and validation run. Resume with the original code and budget. If a request is still pending after a crash, reconcile it first. Preserve the ledger even after publishing results.

```bash
uv run --no-sync python -m evals.heldout status
uv run --no-sync python -m evals.heldout report
uv run --no-sync python -m evals.heldout verify
```

The completed run writes `results/heldout/report.json` and, when priced pairs are available, `results/heldout/comparison.csv`. The local report replays the locked strategies and checks for changes. It separates collection spend from simulated routing costs, reports missing or failed pairs, and includes accuracy on all scored pairs if any prices are missing. Only `verify` in this block queries CloudWatch.

### Report outcomes

| Metric | Definition on the same eligible questions |
| --- | --- |
| Accuracy | Correct answers / scored questions |
| Quality retention | Router accuracy / strong-model accuracy |
| Estimated cost reduction | 1 − router cost / strong-model cost |
| Cost per correct answer | Total estimated cost / correct answers |

Report coverage, missing usage, retries and undefined denominators. Reference prices estimate inference cost independently of credits and out-of-pocket charges. Separate total collection cost from the simulated cost of serving one answer per question. The final report will include per-dataset results, a cost–quality curve, routing distribution and mean/P95 latency. Report [live gateway results](#live-gateway-results) separately from fallback tests with simulated failures.
