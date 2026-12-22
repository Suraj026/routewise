from hashlib import sha256

from app.schemas import ChatRequest, Message
from evals.contracts import Experiment, Question, TokenLimit

TEMPLATE_VERSION = "v1"


class BenchmarkRequest(ChatRequest):
    max_tokens: TokenLimit


def render_prompt(
    stem: str,
    choices: tuple[str, str, str, str] | None,
    *,
    version: str = TEMPLATE_VERSION,
) -> str:
    """Render the original question and choices without consulting the answer."""
    if version not in ("v1", "v2"):
        raise ValueError("Unknown prompt template version")
    if choices is None:
        if version == "v2":
            return (
                f"{stem}\n\n"
                "Reply with exactly one line in the format #### <number>. "
                "Start with four hash marks and a space, then write only the final "
                "numeric answer in decimal notation. Keep the #### prefix. "
                "Do not include units, calculations, explanations or extra punctuation."
            )
        return (
            f"{stem}\n\n"
            "Write the final answer on its own line as #### <number>. "
            "Use a single decimal number without units."
        )

    options = "\n".join(
        f"{label}. {choice}" for label, choice in zip("ABCD", choices, strict=True)
    )

    if version == "v2":
        return (
            f"{stem}\n\n{options}\n\n"
            "Reply with exactly one line. Choose the correct line from these four formats:\n"
            "Answer: A\nAnswer: B\nAnswer: C\nAnswer: D\n"
            "Stop immediately after the letter. Do not include option text, "
            "punctuation after the letter or an explanation."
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
    if experiment.source_revisions[question.dataset] != question.source_revision:
        raise ValueError("Dataset revision mismatch")

    prompt = render_prompt(
        question.question, question.choices, version=experiment.template_version
    )

    if prompt_digest(prompt) != question.rendered_prompt_digest:
        raise ValueError("Rendered prompt digest mismatch")

    return BenchmarkRequest(
        model="routewise-auto",
        messages=[Message(role="user", content=prompt)],
        temperature=experiment.temperature,
        max_tokens=experiment.max_tokens[question.dataset],
    )
