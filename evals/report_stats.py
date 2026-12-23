"""Recompute policy statistics from paired, content-free held-out observations."""

from statistics import fmean, pstdev

import numpy as np

from evals.replay import random_routes

STRATEGIES = ("small", "strong", "random", "rule", "ml", "oracle")
GROUPS = ("pooled", "mmlu", "gsm8k")


def bootstrap(strata, selected_hits, strong_hits, selected_cost, strong_cost, *, seed):
    """Resample questions within each dataset, keeping the two outcomes paired."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    draws = []
    for dataset in np.unique(strata):
        ids = np.flatnonzero(strata == dataset)
        draws.append(rng.choice(ids, size=(2000, len(ids)), replace=True))
    indices = np.concatenate(draws, axis=1)

    def interval(numerator, denominator, *, reduction=False):
        base = np.asarray(denominator)[indices].sum(axis=1)
        total = np.asarray(numerator)[indices].sum(axis=1)
        valid = base > 0
        values = total[valid] / base[valid]
        if reduction:
            values = 1 - values
        low, high = (
            np.quantile(values, [0.025, 0.975]).tolist()
            if len(values)
            else (None, None)
        )
        return {"low": low, "high": high, "undefined": int((~valid).sum())}

    return {
        "seed": seed,
        "samples": len(indices),
        "quality_retention": interval(selected_hits, strong_hits),
        "cost_reduction": interval(selected_cost, strong_cost, reduction=True),
    }


def _metrics(selected, small, strong):
    hits, cost, inputs, outputs, latency = np.where(selected, small, strong)
    correct, total = hits.sum(), cost.sum()
    baseline_hits, baseline_cost = strong[0].sum(), strong[1].sum()
    return {
        "count": len(hits),
        "correct": int(correct),
        "accuracy": float(hits.mean()),
        "quality_retention": float(correct / baseline_hits) if baseline_hits else None,
        "total_cost": float(total),
        "cost_reduction": float(1 - total / baseline_cost) if baseline_cost else None,
        "cost_per_correct": float(total / correct) if correct else None,
        "small_rate": float(selected.mean()),
        "incorrect_rate": float((hits < np.maximum(small[0], strong[0])).mean()),
        "input_tokens": int(inputs.sum()),
        "output_tokens": int(outputs.sum()),
        "mean_ms": float(latency.mean()),
        "p95_ms": float(np.quantile(latency, 0.95, method="inverted_cdf")),
    }


def tables(rows, rates, seeds):
    """Draw matched random policies once, then slice every policy by dataset."""
    rows = sorted(rows, key=lambda r: r["question_id"])
    ids = [r["question_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate test question")
    datasets = np.array([r["dataset"] for r in rows])
    if set(datasets) != {"mmlu", "gsm8k"} or not seeds:
        raise ValueError("Expected both datasets and random seeds")

    def observations(role):
        inbound, outbound = rates[role]
        columns = []
        for row in rows:
            item = row[role]
            inputs, outputs = item["input_tokens"], item["output_tokens"]
            cost = round((inputs * inbound + outputs * outbound) / 1_000_000, 12)
            columns.append((item["correct"], cost, inputs, outputs, item["latency_ms"]))
        return np.asarray(columns, dtype=float).T

    small, strong = observations("small"), observations("strong")
    ml = np.array([r["ml"] for r in rows], dtype=bool)
    routes = {
        "small": np.ones(len(rows), dtype=bool),
        "strong": np.zeros(len(rows), dtype=bool),
        "rule": np.array([r["rule"] for r in rows], dtype=bool),
        "ml": ml,
        "oracle": np.where(
            small[0] == strong[0], small[1] <= strong[1], small[0] > strong[0]
        ),
    }
    random_masks = []
    for seed in seeds:
        chosen = random_routes(ids, int(ml.sum()), seed)
        random_masks.append(np.array([q in chosen for q in ids]))

    results = {}
    for group in GROUPS:
        mask = (
            np.ones(len(rows), dtype=bool) if group == "pooled" else datasets == group
        )
        a, b = small[:, mask], strong[:, mask]
        table = {name: _metrics(route[mask], a, b) for name, route in routes.items()}
        trials = [_metrics(route[mask], a, b) for route in random_masks]
        mean, spread = {}, {}
        for field in trials[0]:
            values = [t[field] for t in trials]
            mean[field] = fmean(values) if None not in values else None
            spread[field] = pstdev(values) if None not in values else None
        table["random"] = mean
        chosen = np.where(ml[mask], a, b)
        intervals = bootstrap(datasets[mask], chosen[0], b[0], chosen[1], b[1], seed=42)
        results[group] = {
            "strategies": table,
            "intervals": intervals,
            "random_stddev": spread,
        }
    return results
