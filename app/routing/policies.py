from math import isfinite


def choose_small(probability: float, threshold: float) -> bool:
    for value in (probability, threshold):
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Probability and threshold must be between 0 and 1")

    return bool(probability >= threshold)
