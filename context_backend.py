"""
Context-window budgeting for the chat model (DFX-10).

The old `trim_messages(max_tokens=4000)` kept only ~4k tokens, so a single
retrieve_documents / web_search result could push the user's question out of
the model input and the model answered with nothing. This module replaces it:

  * the history budget is model-aware (MODEL_CONTEXT_BUDGETS) and can be
    overridden with CONTEXT_HISTORY_MAX_TOKENS in .env;
  * every tool result is capped (CONTEXT_TOOL_RESULT_MAX_TOKENS, default 6000)
    and cut with a visible "[truncated …]" marker, instead of trimming the
    conversation around it;
  * the latest HumanMessage and everything after it (the current turn, with
    its tool calls and tool results) are always kept, and an AIMessage that
    made tool calls is never separated from its ToolMessages.

Token counts use langchain's count_tokens_approximately (~4 chars per token),
the same counter the previous trimmer used.
"""
import os
from typing import Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

# History budget (tokens) per chat model. It is well under each model's
# context window so the system prompt and the reply always fit.
MODEL_CONTEXT_BUDGETS: dict[str, int] = {
    "gpt-6-luna": 64_000,
}
DEFAULT_HISTORY_MAX_TOKENS = 32_000
DEFAULT_TOOL_RESULT_MAX_TOKENS = 6_000

CHARS_PER_TOKEN = 4  # matches count_tokens_approximately's default
TRUNCATION_MARKER = "[truncated: about {omitted} more tokens of this tool result were omitted]"


def _env_int(name: str) -> Optional[int]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def history_max_tokens(model: Optional[str] = None) -> int:
    """Token budget for the conversation history sent to `model`."""
    override = _env_int("CONTEXT_HISTORY_MAX_TOKENS")
    if override:
        return override
    return MODEL_CONTEXT_BUDGETS.get(model or "", DEFAULT_HISTORY_MAX_TOKENS)


def tool_result_max_tokens() -> int:
    """Largest a single tool result may be in the model input."""
    return _env_int("CONTEXT_TOOL_RESULT_MAX_TOKENS") or DEFAULT_TOOL_RESULT_MAX_TOKENS


def count_tokens(messages: list[BaseMessage]) -> int:
    return count_tokens_approximately(messages) if messages else 0


# ---------- tool-result capping ----------

def truncate_text(text: str, max_tokens: int) -> str:
    """Cut `text` to about `max_tokens` tokens, ending on a line or word
    boundary, and append a visible truncation marker."""
    max_chars = max_tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    boundary = max(cut.rfind("\n"), cut.rfind(" "))
    if boundary > max_chars * 0.8:
        cut = cut[:boundary]
    omitted = max(1, (len(text) - len(cut)) // CHARS_PER_TOKEN)
    return cut.rstrip() + "\n\n" + TRUNCATION_MARKER.format(omitted=omitted)


def cap_tool_message(message: ToolMessage, max_tokens: Optional[int] = None) -> ToolMessage:
    """Return `message` with its content capped; unchanged if already small."""
    limit = max_tokens or tool_result_max_tokens()
    content = message.content
    if isinstance(content, str):
        capped = truncate_text(content, limit)
        if capped is content:
            return message
        return message.model_copy(update={"content": capped})
    # Content blocks (rare for our tools): flatten the text parts and cap that.
    text = "\n".join(
        b if isinstance(b, str) else str(b.get("text", "")) for b in content
    )
    if len(text) <= limit * CHARS_PER_TOKEN:
        return message
    return message.model_copy(update={"content": truncate_text(text, limit)})


def cap_tool_results(messages: list[BaseMessage], max_tokens: Optional[int] = None) -> list[BaseMessage]:
    return [cap_tool_message(m, max_tokens) if isinstance(m, ToolMessage) else m for m in messages]


# ---------- history trimming ----------

def _group_units(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """Split history into units that must be kept or dropped together: an
    AIMessage with tool calls plus the ToolMessages that answer it, or any
    other single message. ToolMessages with no preceding tool call are
    dropped (the API rejects them)."""
    units: list[list[BaseMessage]] = []
    for m in messages:
        if isinstance(m, ToolMessage):
            prev = units[-1] if units else None
            if prev and isinstance(prev[0], AIMessage) and prev[0].tool_calls:
                prev.append(m)
            continue
        units.append([m])
    return units


def _latest_human_index(messages: list[BaseMessage]) -> Optional[int]:
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return i
    return None


def build_model_input(
    messages: list[BaseMessage],
    max_tokens: Optional[int] = None,
    reserved_tokens: int = 0,
    tool_result_tokens: Optional[int] = None,
) -> list[BaseMessage]:
    """Choose which history messages go to the model.

    `reserved_tokens` is room already taken (e.g. by the system prompt).
    The current turn — the latest HumanMessage onward — is always included,
    even if it alone is over budget (its tool results are already capped).
    Older units are then added newest-first while they fit, and the kept
    history always starts on a HumanMessage.
    """
    budget = (max_tokens or history_max_tokens()) - reserved_tokens
    capped = cap_tool_results(messages, tool_result_tokens)

    split = _latest_human_index(capped)
    if split is None:
        return [m for unit in _group_units(capped) for m in unit]

    current = [m for unit in _group_units(capped[split:]) for m in unit]
    used = count_tokens(current)

    kept: list[list[BaseMessage]] = []
    for unit in reversed(_group_units(capped[:split])):
        cost = count_tokens(unit)
        if used + cost > budget:
            break
        kept.append(unit)
        used += cost
    kept.reverse()

    # Don't open the history mid-exchange (on an assistant reply).
    while kept and not isinstance(kept[0][0], HumanMessage):
        kept.pop(0)

    return [m for unit in kept for m in unit] + current
