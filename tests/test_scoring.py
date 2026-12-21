import pytest

from evals.scoring import extract, gsm8k_reference


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Answer: B", "B"),
        ("a", "A"),
        ("(C)", "C"),
        ("  ANSWER: (d).  ", "D"),
        ("Answer : b.", "B"),
        ("I ruled out A.\r\nAnswer: B\n \n", "B"),
        ("Answer: C\nI am unsure.", None),
        ("A or B", None),
        ("Answer: A, C", None),
        ("Answer: E", None),
        ("Answer: (B", None),
        ("Answer: B)", None),
        ("I can't answer.", None),
        ("", None),
        (" \n\t", None),
    ],
)
def test_extract_mmlu(text, expected):
    assert extract("mmlu", text) == expected


def test_unknown_dataset():
    with pytest.raises(ValueError, match="Unsupported dataset"):
        extract("unknown", "Answer: B")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("#### 1,020.00", "1020"),
        ("#### 1000", "1000"),
        ("#### -0.000", "0"),
        ("#### +0042.500", "42.5"),
        ("#### .75", "0.75"),
        ("#### $1,234,567.80", "1234567.8"),
        ("#### -£12.50", "-12.5"),
        ("#### $-12.50", "-12.5"),
        ("First I got 5.\n  #### 42 \n\n", "42"),
        ("#### 42\nMore text", None),
        ("42", None),
        ("####", None),
        ("#### 12,34", None),
        ("#### 2 + 3", None),
        ("#### 42 kg", None),
        ("#### 50%", None),
        ("#### 4 5", None),
        ("#### 1e3", None),
        ("#### NaN", None),
        ("#### Infinity", None),
        ("#### -$-5", None),
        ("", None),
    ],
)
def test_extract_gsm8k(text, expected):
    assert extract("gsm8k", text) == expected


def test_gsm8k_reference_uses_last_delimiter():
    assert gsm8k_reference("Draft #### 5\nFinal #### 1,020.00") == "1020"


@pytest.mark.parametrize("text", ["42", "#### 12,34", "#### 42\n####"])
def test_invalid_gsm8k_reference(text):
    with pytest.raises(ValueError, match="Invalid GSM8K reference") as exc:
        gsm8k_reference(text)
    assert str(exc.value) == "Invalid GSM8K reference"
