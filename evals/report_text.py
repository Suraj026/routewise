"""Markdown handoff for the frozen Oregon study."""

from decimal import Decimal
from math import ceil

from evals.report_stats import GROUPS, STRATEGIES

LABELS = {
    "small": "Qwen3 235B",
    "strong": "GPT-OSS 120B",
    "rule": "Word count",
    "random": "Matched random",
    "ml": "Learned router",
    "oracle": "Offline oracle",
}
TITLES = {"pooled": "Overall", "mmlu": "MMLU", "gsm8k": "GSM8K"}


def _table(group):
    rows = [
        "| Policy | Correct | Accuracy | Retention | Cost (USD) | Reduction | USD / correct | Qwen share | Wrong route |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in STRATEGIES:
        r = group["strategies"][name]
        rows.append(
            f"| {LABELS[name]} | {r['correct']:g} | {r['accuracy']:.2%} | {r['quality_retention']:.2%} "
            f"| {r['total_cost']:.8f} | {r['cost_reduction']:.2%} | {r['cost_per_correct']:.8f} "
            f"| {r['small_rate']:.2%} | {r['incorrect_rate']:.2%} |"
        )
    return "\n".join(rows)


def _intervals(groups):
    rows = [
        "| Sample | Retention · 95% interval | Reduction · 95% interval | Undefined draws (retention / reduction) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in GROUPS:
        ci = groups[name]["intervals"]
        a, b = ci["quality_retention"], ci["cost_reduction"]

        def bounds(item):
            if item["low"] is None:
                return "unavailable"
            return f"{item['low']:.2%}–{item['high']:.2%}"

        rows.append(
            f"| {TITLES[name]} | {bounds(a)} | {bounds(b)} | {a['undefined']} / {b['undefined']} |"
        )
    return "\n".join(rows)


def _collection(collections):
    rows = [
        "| Collection | Attempts | Successful | Failed | Retries | Unknown costs | Estimated USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    total = Decimal(0)
    for key in (
        "pilot-oregon-v1",
        "pilot-oregon-v2",
        "study-oregon-v2",
        "heldout-oregon-v2",
    ):
        r = collections[key]
        total += Decimal(r["estimated_usd"])
        rows.append(
            f"| {key} | {r['attempts']} | {r['outcomes']['success']} | {r['outcomes'].get('failed', 0)} "
            f"| {r['attempts'] - r['terminal_rows']} | {r['unknown_cost_attempts']} | {r['estimated_usd']} |"
        )
    rows.append(
        f"\n**Total estimated collection cost was ${total:.8f}.** This includes the initial pilot and excludes gateway probes, infrastructure and credits."
    )
    return "\n".join(rows)


def _live(probes):
    lines = []
    if any(p != "unavailable" and p["matched_pairs"] for p in probes.values()):
        lines.append("![Mean and P95 latency in seconds](latency.png)\n")
    for name, probe in probes.items():
        label = "Local" if name == "local" else "AWS"
        if probe == "unavailable":
            lines.append(f"- **{label}** measurements unavailable.")
            continue
        latency = probe["latency"]
        strong, ml = latency["strong"], latency["intelligent"]
        lines.append(
            f"- **{label}** served {probe['successful']}/{probe['attempted']} requests "
            f"with {probe['timeouts']} timeouts. The cache served {probe['cache_hits']}/{probe['cache_lookups']} lookups "
            f"({probe['repeat_hits']} repeat hits). Known inference cost was ${probe['known_cost_usd']} "
            f"with {probe['incomplete_costs']} incomplete costs."
        )
        if probe["matched_pairs"]:
            lines.append(
                f"  For {probe['matched_pairs']} successful pairs, mean/P95 was {strong['mean_ms']:,.0f}/{strong['p95_ms']:,.0f} ms "
                f"for GPT-OSS and {ml['mean_ms']:,.0f}/{ml['p95_ms']:,.0f} ms for the router. "
                f"Routing took {ml['mean_routing_ms']:.3f} ms on average."
            )
        if name == "local":
            lines.append(
                f"  Langfuse verified {probe['verified_traces']} traces. Two strong-only requests returned HTTP 502 with invalid responses. Their cause and costs are unknown."
            )
        else:
            cost = probe["uncached_inference_usd"]
            change = Decimal(cost["intelligent"]) / Decimal(cost["strong"]) - 1
            lines.append(
                f"  The router cost {change:.2%} more on these uncached prompts. AWS tracing through Langfuse was disabled."
            )
    return "\n".join(lines)


def markdown(data):
    groups = data["groups"]
    pooled = groups["pooled"]
    table = pooled["strategies"]
    ml, strong = table["ml"], table["strong"]
    goal = ceil(0.95 * strong["correct"])
    spread = pooled["random_stddev"]
    run = data["experiment"]
    verified = data["aws_verification"]
    matched = verified["matched_completions"]
    monitoring = (
        f"[CloudWatch matched all {matched} chat completions](../aws-oregon-v1/cloudwatch.json)."
        if matched
        else "CloudWatch verification unavailable."
    )
    cleanup = (
        "The AWS demo was [removed after verification](../aws-oregon-v1/cleanup.json)."
        if verified["cleanup_verified"]
        else "AWS cleanup verification unavailable."
    )
    full_tables = "\n\n".join(
        f"### {TITLES[group]} · {groups[group]['strategies']['ml']['count']} questions\n\n{_table(groups[group])}"
        for group in GROUPS
    )
    return f"""# RouteWise held-out benchmark

**The learned router missed the quality target.** It answered **{ml["correct"]}/{ml["count"]}** questions correctly.
GPT-OSS answered {strong["correct"]} correctly, so retaining 95% of its accuracy required {goal} correct answers.
The router retained **{ml["quality_retention"]:.2%}** while cutting estimated inference cost by **{ml["cost_reduction"]:.2%}**.
The reduction exceeded the 20–40% range, but the experiment did not meet both goals.

[Comparison CSV](comparison.csv) · [Machine-readable report](report.json) · [Reproduction instructions](../../README.md#reproduce-the-final-report)

## Where the difference came from

![Model selections by dataset](routing.png)

All 60 MMLU questions went to Qwen. That saved most of the money while losing two correct answers relative to GPT-OSS.
On GSM8K, only 11 questions went to Qwen, yet this accounted for five of the seven net lost answers.
The router may have learned cues about question format. This experiment cannot separate those cues from reasoning difficulty.

At the same Qwen usage, the learned policy answered {ml["correct"] - table["random"]["correct"]:g} more questions correctly than random routing averaged.
The random baseline shuffled the full test set for each seed from 42 through 141, assigning exactly 71 Qwen calls.
The dataset rows preserve those assignments. Across seeds, pooled accuracy had a standard deviation of {100 * spread["accuracy"]:.2f} percentage points and cost reduction had a standard deviation of {100 * spread["cost_reduction"]:.2f} points.

## Policy comparisons

Each policy selects one of the two recorded completions per question. Retention divides accuracy by GPT-OSS accuracy.
Reduction compares total estimated cost with GPT-OSS on the same sample. A wrong route selects an incorrect answer when the other model was correct.
Random rows average per-seed metrics. The oracle sees correctness and breaks ties by price, so it is an offline upper bound.

{full_tables}

Qwen generated {table["small"]["output_tokens"]:,} output tokens across the test, compared with {strong["output_tokens"]:,} for GPT-OSS.
That difference explains why Qwen cost less here despite higher token prices. The router used {ml["input_tokens"]:,} input and {ml["output_tokens"]:,} output tokens.
The CSV includes token counts and recorded mean/P95 provider time. Provider time excludes gateway overhead.

## Threshold choice and uncertainty

![Validation curves and the single locked test result](cost-quality.png)

The pilot used 50 questions. The pipeline learned TF-IDF and length features on 250 separate training examples.
Validation selected the cheapest cutoff retaining at least 95% on 80 questions. The learned threshold of {data["threshold"]} achieved 72/80 versus 75/80 for GPT-OSS.
The word rule selected Qwen at up to {data["word_limit"]} words. Both settings were frozen before collecting the 120 test pairs.

{_intervals(groups)}

We drew 2,000 paired bootstrap samples with replacement using seed 42. Each sample preserved the dataset counts and kept the two answers to each question together.
The table shows the 2.5th and 97.5th percentiles of defined ratios. These intervals describe sampling variation conditional on the fitted router and the recorded completions.
They exclude training and generation variance. One changed answer shifts pooled accuracy by 0.83 percentage points.

## Cost and coverage

{_collection(data["collections"])}

The first pilot had format and truncation problems. The revised pilot used the same 50 IDs with clearer answer instructions and a 2,048-token output ceiling.
The initial and revised pilots had 45 and 48 complete three-model comparisons, respectively. All 660 development responses were priced.
Three malformed training answers were scored incorrect. All 240 held-out responses were scored and priced, with zero exclusions.
[Collection details](../evidence/collection.json) break down parse outcomes and failures by model, dataset and split.

## Separate gateway workload

{_live(data["probes"])}

The probe design uses 20 unique prompts per policy with cache bypass and 10 fresh prompts repeated once.
These are client timings on a separate workload. The small sample makes P95 sensitive to outliers. Cold starts were not isolated.
The probe configuration disables fallback, so live recovery rate is unavailable. Automated tests cover injected failures.

{monitoring} {cleanup}

## Data and limitations

- Run `{run["run_id"]}` used manifest `benchmark-500-v2`, seed {run["seed"]} and temperature {run["temperature"]}. The [frozen policy](../validation/policy.json) records model settings, dependency versions and checksums.
- [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/{run["source_revisions"]["mmlu"]}) uses exact answer letters. [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/{run["source_revisions"]["gsm8k"]}) uses normalized final numbers. See the [v2 prompts](../../evals/prompts.py) and [scorer](../../evals/scoring.py).
- [Bedrock Oregon reference prices](../../config/pricing.oregon.json) from December 21, 2026 use USD per million input/output tokens. Qwen3 235B used $0.22/$0.88 and GPT-OSS 120B used $0.15/$0.60. [AWS pricing](https://aws.amazon.com/bedrock/pricing/) can change. These are estimates, independent of credits or actual billing.
- Qwen is the lower-cost role on these answers despite its larger parameter count. The results concern one model pair, one prompt format and two short-answer datasets. They do not establish performance on open-ended chat.
"""
