import pytest
from pydantic import ValidationError

from app.schemas import ChatRequest, Message


def test_chat_request_defaults():
    request = ChatRequest(
        model="routewise-auto", messages=[{"role": "user", "content": "Hello"}]
    )

    assert request.temperature == 0.0
    assert request.max_tokens == 1024
    assert request.stream is False
    assert request.n == 1


@pytest.mark.parametrize(
    "model",
    [
        "routewise-auto",
        "routewise-small",
        "routewise-strong",
        "routewise-random",
        "routewise-rule",
    ],
)
def test_routing_text_preserves_whitespace(model):
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "  Explain why.\n"},
    ]
    request = ChatRequest(model=model, messages=messages)

    assert request.routing_text == "  Explain why.\n"
    assert request.model_dump()["messages"] == messages


@pytest.mark.parametrize("content", ["", "   ", "\n\t", None, ["image"]])
def test_invalid_content(content):
    with pytest.raises(ValidationError, match="content"):
        Message(role="user", content=content)


@pytest.mark.parametrize(
    "roles",
    [
        [],
        ["system"],
        ["assistant", "user"],
        ["user", "user"],
        ["user", "assistant"],
        ["user", "system", "user"],
        ["system", "system", "user"],
        ["tool"],
    ],
)
def test_invalid_conversation(roles):
    messages = [{"role": role, "content": "text"} for role in roles]

    with pytest.raises(ValidationError, match="messages"):
        ChatRequest(model="routewise-auto", messages=messages)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "routewise-oracle"),
        ("temperature", -0.1),
        ("temperature", 1.1),
        ("max_tokens", 0),
        ("max_tokens", 1025),
        ("stream", True),
        ("stream", 0),
        ("n", 2),
        ("n", True),
        ("tools", []),
    ],
)
def test_invalid_chat_options(field, value):
    payload = {
        "model": "routewise-auto",
        "messages": [{"role": "user", "content": "Hello"}],
        field: value,
    }

    with pytest.raises(ValidationError, match=field):
        ChatRequest(**payload)


def test_explicit_non_streaming_request():
    request = ChatRequest(
        model="routewise-small",
        messages=[
            {
                "role": "user",
                "content": "Hello",
            }
        ],
        stream=False,
    )

    assert request.stream is False
