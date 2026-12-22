from random import Random

from evals.contracts import ResponseRow
from evals.metrics import outcome


def random_routes(
    ids: list[str],
    small_count: int,
    seed: int,
) -> set[str]:
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate question IDs")

    if not 0 <= small_count <= len(ids):
        raise ValueError("Invalid small route count")

    ordered = sorted(ids)

    Random(seed).shuffle(ordered)

    return set(ordered[:small_count])


def oracle_small(
    small: ResponseRow,
    strong: ResponseRow,
) -> bool:
    if (
        small.question != strong.question
        or small.attempt.run_id != strong.attempt.run_id
    ):
        raise ValueError("Expected the same question and run")

    if small.attempt.model == strong.attempt.model:
        raise ValueError("Expected two distinct models")

    small_ok, small_cost = outcome(small)
    strong_ok, strong_cost = outcome(strong)

    if small_cost is None or strong_cost is None:
        raise ValueError("Oracle comparison requires priced responses")

    if small_ok != strong_ok:
        return small_ok

    return small_cost <= strong_cost
