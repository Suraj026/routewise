import numpy as np
import pytest

from evals.report_stats import bootstrap, tables


def sample():
    rows = []
    for i in range(4):
        rows.append(
            {
                "question_id": str(i),
                "dataset": "mmlu" if i < 2 else "gsm8k",
                "ml": i < 2,
                "rule": i % 2 == 0,
                "small": {
                    "correct": i == 0,
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "latency_ms": 90,
                },
                "strong": {
                    "correct": i != 0,
                    "input_tokens": 20,
                    "output_tokens": 10,
                    "latency_ms": 180,
                },
            }
        )
    return rows


def test_six_policies_use_the_same_pairs_and_global_random_draws():
    rates = {"small": (1, 2), "strong": (2, 4)}
    result = tables(sample(), rates, [42])
    pooled = result["pooled"]["strategies"]
    assert set(pooled) == {"small", "strong", "random", "rule", "ml", "oracle"}
    assert pooled["ml"]["accuracy"] == 0.75
    assert pooled["ml"]["cost_reduction"] == pytest.approx(0.375)
    assert pooled["ml"]["cost_per_correct"] == pytest.approx(0.0002 / 3)
    assert pooled["ml"]["incorrect_rate"] == 0.25
    assert pooled["ml"]["input_tokens"] == 60
    assert pooled["ml"]["output_tokens"] == 30
    assert pooled["oracle"]["accuracy"] == 1
    assert result["mmlu"]["strategies"]["ml"]["small_rate"] == 1
    assert result["gsm8k"]["strategies"]["ml"]["small_rate"] == 0
    # Seed 42 chooses IDs 2 and 1 globally. Shuffling each dataset would choose 1 and 3.
    assert result["mmlu"]["strategies"]["random"]["accuracy"] == 0
    assert result["gsm8k"]["strategies"]["random"]["accuracy"] == 0.5
    assert pooled["random"]["small_rate"] == 0.5
    assert tables(list(reversed(sample())), rates, [42]) == result


def test_bootstrap_preserves_strata_pairs_and_seed():
    # Different strata have different relative costs, constant within each stratum.
    strata = ["a", "a", "b", "b"]
    hits = np.array([1, 0, 1, 1])
    result = bootstrap(strata, hits, hits, [1, 1, 2, 2], [4, 4, 4, 4], seed=42)
    assert result["samples"] == 2000
    assert result["quality_retention"] == {"low": 1, "high": 1, "undefined": 0}
    assert result["cost_reduction"] == {"low": 0.625, "high": 0.625, "undefined": 0}
    assert result == bootstrap(strata, hits, hits, [1, 1, 2, 2], [4, 4, 4, 4], seed=42)


def test_zero_reference_is_not_imputed():
    result = bootstrap(["a"], [1], [0], [2], [0], seed=42)
    for metric in ("quality_retention", "cost_reduction"):
        assert result[metric] == {"low": None, "high": None, "undefined": 2000}


def test_duplicate_ids_rejected():
    rows = sample()
    with pytest.raises(ValueError, match="uplicate"):
        tables(rows + rows[:1], {"small": (1, 2), "strong": (2, 4)}, [42])


def test_export_drops_text_and_rejects_missing_usage(make_row):
    from evals.report_evidence import observation

    row = make_row(12, True, split="test")
    assert observation(row) == {
        "correct": True,
        "input_tokens": 80,
        "output_tokens": 20,
        "latency_ms": 100,
    }
    no_usage = row.attempt.result.model_copy(update={"usage": None})
    missing = row.model_copy(
        update={"attempt": row.attempt.model_copy(update={"result": no_usage})}
    )
    with pytest.raises(ValueError, match="usage"):
        observation(missing)


def test_export_rejects_rows_without_common_pricing(make_row):
    from evals.report_evidence import observation

    row = make_row(12, True, split="test")
    missing = row.model_copy(
        update={"attempt": row.attempt.model_copy(update={"price": None})}
    )
    with pytest.raises(ValueError, match="pricing"):
        observation(missing)
