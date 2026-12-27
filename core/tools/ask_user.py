"""ask_user_question tool (DFX-78): the assistant asks the user to choose
instead of guessing.

The tool never runs as a function: the chat graph sees the call, pauses with
LangGraph's interrupt() (like the approval card) and resumes with the user's
answers, which become the tool's result. This module holds the schema the
model sees, the checks on what the model and the user send, and the text the
model gets back.

No side effects at import.
"""
from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, field_validator

TOOL_NAME = "ask_user_question"
MAX_QUESTIONS = 4
MIN_OPTIONS, MAX_OPTIONS = 2, 4
MAX_HEADER_CHARS = 24
MAX_QUESTION_CHARS = 300
MAX_LABEL_CHARS = 60
MAX_DESCRIPTION_CHARS = 160
MAX_OTHER_CHARS = 500


class Option(BaseModel):
    label: str = Field(description="The choice, 1–5 words.", min_length=1, max_length=MAX_LABEL_CHARS)
    description: str = Field(default="", description="What picking it means, one short sentence.",
                             max_length=MAX_DESCRIPTION_CHARS)


class Question(BaseModel):
    header: str = Field(description="A very short label for the question, e.g. 'Format'.",
                        min_length=1, max_length=MAX_HEADER_CHARS)
    question: str = Field(description="The question, ending with a question mark.",
                          min_length=1, max_length=MAX_QUESTION_CHARS)
    options: list[Option] = Field(description="2 to 4 distinct choices. The user can always type their own answer.",
                                  min_length=MIN_OPTIONS, max_length=MAX_OPTIONS)
    multi_select: bool = Field(default=False, description="True if more than one choice may be picked.")

    @field_validator("options")
    @classmethod
    def _distinct(cls, options):
        labels = [o.label.strip().lower() for o in options]
        if len(set(labels)) != len(labels):
            raise ValueError("option labels must be different")
        return options


class AskUserInput(BaseModel):
    questions: list[Question] = Field(description="1 to 4 questions, asked together on one card.",
                                      min_length=1, max_length=MAX_QUESTIONS)


@tool(TOOL_NAME, args_schema=AskUserInput)
def ask_user_question(questions: list) -> str:
    """Ask the user 1–4 multiple-choice questions on a card and wait for the
    answers. Use it only to choose between real alternatives for substantial
    work, when the decision is genuinely the user's and a wrong guess would
    waste it (e.g. a document or slides for a meeting report). Never to ask
    for missing facts: for short writing use placeholders like [product name].
    For anything you can reasonably decide, decide and state your assumption
    instead. Call it on its own, not together with other tools."""
    # The chat graph answers this call itself (ask_user node); reaching here
    # means it was called somewhere that can't pause, such as a skill.
    raise RuntimeError("ask_user_question can only be used in a chat, where the user can answer.")


def parse_questions(args: dict) -> list[dict]:
    """The model's questions, checked; ValueError with a short reason."""
    try:
        parsed = AskUserInput.model_validate(args or {})
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ()))
        raise ValueError(f"{where}: {first.get('msg')}") from None
    return [q.model_dump() for q in parsed.questions]


def normalize_answers(questions: list[dict], answers: Optional[list], skipped: bool = False) -> dict:
    """The user's answers, checked against the pending questions:
    {"skipped": True} or {"answers": [{"selected": [...], "other": str|None}]}.
    ValueError when they don't fit (unknown option, several for a
    single-choice question, nothing answered, too long)."""
    if skipped:
        return {"skipped": True}
    if not isinstance(answers, list) or len(answers) != len(questions):
        raise ValueError("Answer every question (or skip).")
    out = []
    for i, (q, a) in enumerate(zip(questions, answers), 1):
        a = a or {}
        labels = {o["label"] for o in q["options"]}
        selected = [s for s in (a.get("selected") or []) if isinstance(s, str)]
        unknown = [s for s in selected if s not in labels]
        if unknown:
            raise ValueError(f"Question {i}: {unknown[0]!r} isn't one of the choices.")
        if len(selected) != len(set(selected)):
            raise ValueError(f"Question {i}: a choice was picked twice.")
        if not q.get("multi_select") and len(selected) > 1:
            raise ValueError(f"Question {i}: pick one choice.")
        other = a.get("other")
        other = other.strip() if isinstance(other, str) else ""
        if len(other) > MAX_OTHER_CHARS:
            raise ValueError(f"Question {i}: your answer is longer than {MAX_OTHER_CHARS} characters.")
        if not selected and not other:
            raise ValueError(f"Question {i}: pick a choice or type an answer.")
        out.append({"selected": selected, "other": other or None})
    return {"answers": out}


def answer_text(questions: list[dict], result: dict) -> str:
    """What the model gets back as the tool's result."""
    if result.get("skipped"):
        return ("The user skipped your question. Decide yourself, carry on, and state the assumption you made "
                "in your answer.")
    lines = ["The user answered:"]
    for q, a in zip(questions, result["answers"]):
        parts = list(a["selected"])
        if a.get("other"):
            parts.append(f'their own answer: "{a["other"]}"')
        lines.append(f"- {q['header']} ({q['question']}): {'; '.join(parts)}")
    lines.append("Carry on with the task using these answers.")
    return "\n".join(lines)


def answer_summary(questions: list[dict], result: dict) -> str:
    """The user's side of the exchange, as shown in the chat."""
    if result.get("skipped"):
        return "Skipped the question"
    parts = []
    for q, a in zip(questions, result["answers"]):
        value = ", ".join([*a["selected"], *([a["other"]] if a.get("other") else [])])
        parts.append(value if len(questions) == 1 else f"{q['header']}: {value}")
    return " · ".join(parts)


def question_markdown(questions: list[dict]) -> str:
    """The assistant's side of the exchange, as shown in the chat history."""
    return "\n\n".join(f"**{q['header']}** — {q['question']}" for q in questions)
