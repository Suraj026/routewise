import pytest

from evals.scoring import extract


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
