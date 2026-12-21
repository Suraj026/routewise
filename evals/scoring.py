import re
from decimal import Decimal

_MMLU_ANSWER = re.compile(
    r"(?:answer\s*:\s*)?([A-D]|\(\s*[A-D]\s*\))\.?", re.IGNORECASE
)
_GSM8K_NUMBER = re.compile(
    r"(?:([+-])\s*[$£€¥₹]?|[$£€¥₹]\s*([+-])?)?\s*"
    r"((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)",
    re.ASCII,
)


def _normalize_number(text: str) -> str | None:
    """Validate and normalize a single decimal number."""
    match = _GSM8K_NUMBER.fullmatch(text.strip())
    if match is None:
        return None

    before, after, digits = match.groups()
    sign = before or after or ""
    value = Decimal(sign + digits.replace(",", ""))

    if value.is_zero():
        return "0"

    result = format(value, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result


def gsm8k_reference(text: str) -> str:
    """Read the ground truth after the last delimiter in a dataset answer."""
    _, delimiter, answer = text.rpartition("####")
    value = _normalize_number(answer) if delimiter else None

    if value is None:
        raise ValueError(f"Invalid GSM8K reference")

    return value


def extract(dataset: str, text: str) -> str | None:
    """Extract a benchmark answer from the last nonblank line."""
    if dataset not in {"mmlu", "gsm8k"}:
        raise ValueError(f"Unsupported dataset: {dataset}")

    lines = text.rstrip().splitlines()
    if not lines:
        return None

    line = lines[-1].strip()

    if dataset == "gsm8k":
        if not line.startswith("####"):
            return None
        return _normalize_number(line[4:])

    match = _MMLU_ANSWER.fullmatch(line)
    if match is None:
        return None

    return match[1].strip("()").strip().upper()
