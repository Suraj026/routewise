import math
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, PositiveFloat


class CompactRouter(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    token_pattern: Literal[r"(?u)\b\w\w+\b"]
    lowercase: Literal[True]
    terms: dict[str, tuple[PositiveFloat, float]]
    means: tuple[float, float]
    scales: tuple[PositiveFloat, PositiveFloat]
    length_weights: tuple[float, float]
    intercept: float

    def probability(self, text: str) -> float:
        counts = Counter(re.findall(self.token_pattern, text.lower()))
        squared_norm = weighted_sum = 0.0
        for term, count in counts.items():
            if term in self.terms:
                idf, weight = self.terms[term]
                value = count * idf
                squared_norm += value * value
                weighted_sum += value * weight

        score = self.intercept
        if squared_norm:
            score += weighted_sum / math.sqrt(squared_norm)
        for value, mean, scale, weight in zip(
            (len(text), len(text.split())),
            self.means,
            self.scales,
            self.length_weights,
            strict=True,
        ):
            score += (value - mean) / scale * weight
        exp = math.exp(-abs(score))
        return 1 / (1 + exp) if score >= 0 else exp / (1 + exp)
