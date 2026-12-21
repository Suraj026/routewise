import re

_MMLU_ANSWER = re.compile(
    r"(?:answer\s*:\s*)?([A-D]|\(\s*[A-D]\s*\))\.?", re.IGNORECASE
)


def extract(dataset: str, text: str) -> str | None:
    """Extract a benchmark answer from the last nonblank line."""
    if dataset != "mmlu":
        raise ValueError(f"Unsupported dataset: {dataset}")

    lines = text.rstrip().splitlines()
    if not lines:
        return None

    match = _MMLU_ANSWER.fullmatch(lines[-1].strip())
    if match is None:
        return None

    return match[1].strip("()").strip().upper()
