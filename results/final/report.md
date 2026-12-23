# RouteWise held-out benchmark

**The learned router missed the quality target.** It answered **104/120** questions correctly.
GPT-OSS answered 111 correctly, so retaining 95% of its accuracy required 106 correct answers.
The router retained **93.69%** while cutting estimated inference cost by **44.89%**.
The reduction exceeded the 20–40% range, but the experiment did not meet both goals.

[Comparison CSV](comparison.csv) · [Machine-readable report](report.json) · [Reproduction instructions](../../README.md#reproduce-the-final-report)

## Where the difference came from

![Model selections by dataset](routing.png)

All 60 MMLU questions went to Qwen. That saved most of the money while losing two correct answers relative to GPT-OSS.
On GSM8K, only 11 questions went to Qwen, yet this accounted for five of the seven net lost answers.
The router may have learned cues about question format. This experiment cannot separate those cues from reasoning difficulty.

At the same Qwen usage, the learned policy answered 9 more questions correctly than random routing averaged.
The random baseline shuffled the full test set for each seed from 42 through 141, assigning exactly 71 Qwen calls.
The dataset rows preserve those assignments. Across seeds, pooled accuracy had a standard deviation of 2.49 percentage points and cost reduction had a standard deviation of 2.92 points.

## Policy comparisons

Each policy selects one of the two recorded completions per question. Retention divides accuracy by GPT-OSS accuracy.
Reduction compares total estimated cost with GPT-OSS on the same sample. A wrong route selects an incorrect answer when the other model was correct.
Random rows average per-seed metrics. The oracle sees correctness and breaks ties by price, so it is an offline upper bound.

### Overall · 120 questions

| Policy | Correct | Accuracy | Retention | Cost (USD) | Reduction | USD / correct | Qwen share | Wrong route |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 235B | 84 | 70.00% | 75.68% | 0.00395560 | 74.56% | 0.00004709 | 100.00% | 25.83% |
| GPT-OSS 120B | 111 | 92.50% | 100.00% | 0.01555065 | 0.00% | 0.00014010 | 0.00% | 3.33% |
| Matched random | 95 | 79.17% | 85.59% | 0.00868733 | 44.14% | 0.00009155 | 59.17% | 16.67% |
| Word count | 90 | 75.00% | 81.08% | 0.00849869 | 45.35% | 0.00009443 | 67.50% | 20.83% |
| Learned router | 104 | 86.67% | 93.69% | 0.00857070 | 44.89% | 0.00008241 | 59.17% | 9.17% |
| Offline oracle | 115 | 95.83% | 103.60% | 0.00731197 | 52.98% | 0.00006358 | 74.17% | 0.00% |

### MMLU · 60 questions

| Policy | Correct | Accuracy | Retention | Cost (USD) | Reduction | USD / correct | Qwen share | Wrong route |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 235B | 53 | 88.33% | 96.36% | 0.00208296 | 74.65% | 0.00003930 | 100.00% | 10.00% |
| GPT-OSS 120B | 55 | 91.67% | 100.00% | 0.00821790 | 0.00% | 0.00014942 | 0.00% | 6.67% |
| Matched random | 53.97 | 89.95% | 98.13% | 0.00463346 | 43.62% | 0.00008594 | 58.65% | 8.38% |
| Word count | 53 | 88.33% | 96.36% | 0.00421906 | 48.66% | 0.00007960 | 66.67% | 10.00% |
| Learned router | 53 | 88.33% | 96.36% | 0.00208296 | 74.65% | 0.00003930 | 100.00% | 10.00% |
| Offline oracle | 59 | 98.33% | 107.27% | 0.00305328 | 62.85% | 0.00005175 | 90.00% | 0.00% |

### GSM8K · 60 questions

| Policy | Correct | Accuracy | Retention | Cost (USD) | Reduction | USD / correct | Qwen share | Wrong route |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 235B | 31 | 51.67% | 55.36% | 0.00187264 | 74.46% | 0.00006041 | 100.00% | 41.67% |
| GPT-OSS 120B | 56 | 93.33% | 100.00% | 0.00733275 | 0.00% | 0.00013094 | 0.00% | 0.00% |
| Matched random | 41.03 | 68.38% | 73.27% | 0.00405387 | 44.72% | 0.00009898 | 59.68% | 24.95% |
| Word count | 37 | 61.67% | 66.07% | 0.00427963 | 41.64% | 0.00011567 | 68.33% | 31.67% |
| Learned router | 51 | 85.00% | 91.07% | 0.00648774 | 11.52% | 0.00012721 | 18.33% | 8.33% |
| Offline oracle | 56 | 93.33% | 100.00% | 0.00425869 | 41.92% | 0.00007605 | 58.33% | 0.00% |

Qwen generated 598 output tokens across the test, compared with 20,322 for GPT-OSS.
That difference explains why Qwen cost less here despite higher token prices. The router used 18,329 input and 8,416 output tokens.
The CSV includes token counts and recorded mean/P95 provider time. Provider time excludes gateway overhead.

## Threshold choice and uncertainty

![Validation curves and the single locked test result](cost-quality.png)

The pilot used 50 questions. The pipeline learned TF-IDF and length features on 250 separate training examples.
Validation selected the cheapest cutoff retaining at least 95% on 80 questions. The learned threshold of 0.75 achieved 72/80 versus 75/80 for GPT-OSS.
The word rule selected Qwen at up to 94 words. Both settings were frozen before collecting the 120 test pairs.

| Sample | Retention · 95% interval | Reduction · 95% interval | Undefined draws (retention / reduction) |
| --- | ---: | ---: | ---: |
| Overall | 86.96%–100.00% | 38.01%–51.52% | 0 / 0 |
| MMLU | 85.71%–107.84% | 69.73%–79.13% | 0 / 0 |
| GSM8K | 82.69%–98.21% | 5.09%–19.79% | 0 / 0 |

We drew 2,000 paired bootstrap samples with replacement using seed 42. Each sample preserved the dataset counts and kept the two answers to each question together.
The table shows the 2.5th and 97.5th percentiles of defined ratios. These intervals describe sampling variation conditional on the fitted router and the recorded completions.
They exclude training and generation variance. One changed answer shifts pooled accuracy by 0.83 percentage points.

## Cost and coverage

| Collection | Attempts | Successful | Failed | Retries | Unknown costs | Estimated USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot-oregon-v1 | 150 | 145 | 5 | 0 | 0 | 0.01839510 |
| pilot-oregon-v2 | 150 | 148 | 2 | 0 | 0 | 0.01336802 |
| study-oregon-v2 | 660 | 660 | 0 | 0 | 0 | 0.05254480 |
| heldout-oregon-v2 | 240 | 240 | 0 | 0 | 0 | 0.01950625 |

**Total estimated collection cost was $0.10381417.** This includes the initial pilot and excludes gateway probes, infrastructure and credits.

The first pilot had format and truncation problems. The revised pilot used the same 50 IDs with clearer answer instructions and a 2,048-token output ceiling.
The initial and revised pilots had 45 and 48 complete three-model comparisons, respectively. All 660 development responses were priced.
Three malformed training answers were scored incorrect. All 240 held-out responses were scored and priced, with zero exclusions.
[Collection details](../evidence/collection.json) break down parse outcomes and failures by model, dataset and split.

## Separate gateway workload

![Mean and P95 latency in seconds](latency.png)

- **Local** served 58/60 requests with 0 timeouts. The cache served 10/20 lookups (10 repeat hits). Known inference cost was $0.00514271 with 2 incomplete costs.
  For 18 successful pairs, mean/P95 was 2,123/5,328 ms for GPT-OSS and 2,085/4,848 ms for the router. Routing took 2.458 ms on average.
  Langfuse verified 60 traces. Two strong-only requests returned HTTP 502 with invalid responses. Their cause and costs are unknown.
- **AWS** served 60/60 requests with 0 timeouts. The cache served 10/20 lookups (10 repeat hits). Known inference cost was $0.00549155 with 0 incomplete costs.
  For 20 successful pairs, mean/P95 was 1,761/2,761 ms for GPT-OSS and 1,613/2,612 ms for the router. Routing took 0.071 ms on average.
  The router cost 1.28% more on these uncached prompts. AWS tracing through Langfuse was disabled.

The probe design uses 20 unique prompts per policy with cache bypass and 10 fresh prompts repeated once.
These are client timings on a separate workload. The small sample makes P95 sensitive to outliers. Cold starts were not isolated.
The probe configuration disables fallback, so live recovery rate is unavailable. Automated tests cover injected failures.

[CloudWatch matched all 60 chat completions](../aws-oregon-v1/cloudwatch.json). The AWS demo was [removed after verification](../aws-oregon-v1/cleanup.json).

## Data and limitations

- Run `heldout-oregon-v2` used manifest `benchmark-500-v2`, seed 42 and temperature 0.0. The [frozen policy](../validation/policy.json) records model settings, dependency versions and checksums.
- [MMLU](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) uses exact answer letters. [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) uses normalized final numbers. See the [v2 prompts](../../evals/prompts.py) and [scorer](../../evals/scoring.py).
- [Bedrock Oregon reference prices](../../config/pricing.oregon.json) from December 21, 2026 use USD per million input/output tokens. Qwen3 235B used $0.22/$0.88 and GPT-OSS 120B used $0.15/$0.60. [AWS pricing](https://aws.amazon.com/bedrock/pricing/) can change. These are estimates, independent of credits or actual billing.
- Qwen is the lower-cost role on these answers despite its larger parameter count. The results concern one model pair, one prompt format and two short-answer datasets. They do not establish performance on open-ended chat.
