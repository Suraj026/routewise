from hashlib import sha256

from app.schemas import ChatRequest, Message
from evals.contracts import Experiment, Question

TEMPLATE_VERSION = "v1"


def render_prompt(stem: str, choices: tuple[str, str, str, str] | None) -> str:
    """Render the original question and choices without consulting the answer."""
    if choices is None:
        return (
            f"{stem}\n\n"
            "Write the final answer on its own line as #### <number>. "
            "Use a single decimal number without units."
        )

    options = "\n".join(
        f"{label}. {choice}" for label, choice in zip("ABCD", choices, strict=True)
    )

    return (
        f"{stem}\n\n{options}\n\n"
        "Write the final answer on its own line as Answer: <letter>. "
        "Choose exactly one of A, B, C or D."
    )


def prompt_digest(prompt: str) -> str:
    """Hash the exact UTF-8 user message, preserving whitespace."""
    return sha256(prompt.encode("utf-8")).hexdigest()


def build_request(question: Question, experiment: Experiment) -> ChatRequest:
    """Validate the frozen inputs before any provider call."""
    if experiment.template_version != TEMPLATE_VERSION:
        raise ValueError("Prompt template version mismatch")

    if experiment.source_revisions[question.dataset] != question.source_revision:
        raise ValueError("Dataset revision mismatch")

    prompt = render_prompt(question.question, question.choices)

    if prompt_digest(prompt) != question.rendered_prompt_digest:
        raise ValueError("Rendered prompt digest mismatch")

    return ChatRequest(
        model="routewise-auto",
        messages=[Message(role="user", content=prompt)],
        temperature=experiment.temperature,
        max_tokens=experiment.max_tokens[question.dataset],
    )
