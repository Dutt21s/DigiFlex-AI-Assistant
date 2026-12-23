"""
Files attached to a chat message (DFX-99).

A message's attachments are stored on its HumanMessage as
`additional_kwargs["attachments"] = [{"file_id": ..., "filename": ...}]`, so
they persist in the checkpoint and come back with the thread history.

Before each model call, every attached message is expanded for the model
only (the stored message is unchanged):

* a small file's extracted text is inlined under an "Attached file: …"
  header, within INLINE_MAX_TOKENS per message;
* a larger file, or one past that budget, is named in a note telling the
  model to use retrieve_documents, which in a thread with attachments
  searches only the attached files (see scope_config).

Files are identified by file_id, never by name (DFX-118): if the attached
file was deleted and another file with the same name uploaded, the chat says
the file is no longer in Space instead of using the new one. Messages from
before DFX-99 carry only a name and are looked up by it.

This module only needs langchain_core; the text loader is passed in, so it
can be tested without the embeddings model or the Space registry.
"""
import os
from typing import Callable, Iterable, Optional

from langchain_core.messages import BaseMessage, HumanMessage

INLINE_MAX_TOKENS = int(os.getenv("ATTACHMENT_INLINE_MAX_TOKENS", "15000") or 15000)
CHARS_PER_TOKEN = 4  # same approximation as context_backend
MAX_ATTACHMENTS_PER_MESSAGE = 10
SCOPE_KEY = "attached_files"

# Given an attachment ({"file_id", "filename"}), its text, or None if it is
# no longer in Space.
TextLoader = Callable[[dict], Optional[str]]


def attachments_of(message: BaseMessage) -> list[dict]:
    """The attachments stored on a message (empty for anything else)."""
    if not isinstance(message, HumanMessage):
        return []
    raw = (message.additional_kwargs or {}).get("attachments") or []
    return [a for a in raw if isinstance(a, dict) and a.get("filename")]


def thread_attachments(messages: Iterable[BaseMessage]) -> list[dict]:
    """Every file attached anywhere in the thread, first attachment first,
    without repeats. Follow-up questions keep using them."""
    seen, out = set(), []
    for m in messages:
        for a in attachments_of(m):
            key = a.get("file_id") or a["filename"]
            if key not in seen:
                seen.add(key)
                out.append(a)
    return out


def scope_entry(a: dict) -> dict:
    """What retrieve_documents is limited to for one file: its file_id
    (None for a pre-DFX-99 message, matched by name) and its name."""
    return {"file_id": a.get("file_id") or None, "filename": a["filename"]}


def citation_tag(filename: str) -> str:
    return f"(📄 {filename})"


def _approx_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def _file_block(filename: str, text: str) -> str:
    tag = citation_tag(filename)
    return (
        f"--- Attached file: {filename} ---\n{text.strip()}\n--- End of attached file: {filename} ---\n"
        f"[Citation tag for this file — copy it exactly after each sentence that uses it: {tag}]"
    )


def expand_message(message: HumanMessage, load_text: TextLoader, max_tokens: int = INLINE_MAX_TOKENS) -> HumanMessage:
    """The model-facing copy of a message with attachments."""
    files = attachments_of(message)
    if not files:
        return message
    blocks, too_large, unreadable = [], [], []
    budget = max_tokens
    for a in files:
        name = a["filename"]
        try:
            text = load_text(a)
        except Exception:
            text = None
        if text is None or not text.strip():
            unreadable.append(name)
            continue
        cost = _approx_tokens(text)
        if cost <= budget:
            blocks.append(_file_block(name, text))
            budget -= cost
        else:
            too_large.append(name)

    notes = []
    if too_large:
        notes.append(
            "These attached files are too large to include in full: "
            + ", ".join(too_large)
            + ". Use retrieve_documents to search them; in this conversation it searches only the attached files."
        )
    if unreadable:
        notes.append(
            "These attached files are no longer available or contain no readable text: "
            + ", ".join(unreadable)
            + ". Tell the user if the question depends on them."
        )
    text = message.content if isinstance(message.content, str) else ""
    parts = [text.strip() or "(The user sent the attached files without a message.)"] + blocks + notes
    return message.model_copy(update={"content": "\n\n".join(parts)})


def expand_messages(messages: list[BaseMessage], load_text: TextLoader, max_tokens: int = INLINE_MAX_TOKENS) -> list[BaseMessage]:
    return [expand_message(m, load_text, max_tokens) if attachments_of(m) else m for m in messages]


def system_prompt_section(files: list[dict]) -> str:
    """Instructions added to the system prompt when the thread has attachments."""
    if not files:
        return ""
    names = ", ".join(f['filename'] for f in files)
    return (
        f"ATTACHED FILES — the user attached these files to this conversation: {names}. "
        "When the user asks about 'the file', 'this document' or similar, they mean "
        "these files. Answer from the attached files: their text is included in the "
        "user's message where it fits; otherwise use retrieve_documents, which in this "
        "conversation searches only the attached files. Cite them with the tag given "
        "for each file. If the answer is not in the attached files, say so plainly — "
        "never answer from other files in the user's Space instead.\n\n"
    )


def scope_config(config: dict, messages: Iterable[BaseMessage]) -> dict:
    """The run config with retrieve_documents scoped to the thread's
    attachments; unchanged when the thread has none."""
    files = thread_attachments(messages)
    if not files:
        return config
    configurable = {**(config.get("configurable") or {}), SCOPE_KEY: [scope_entry(f) for f in files]}
    return {**config, "configurable": configurable}


def scoped_files(config: Optional[dict]) -> Optional[list[dict]]:
    """The files retrieve_documents is limited to, as {"file_id", "filename"}
    (file_id None: look the name up), or None for all of Space."""
    files = ((config or {}).get("configurable") or {}).get(SCOPE_KEY)
    if not files:
        return None
    return [f if isinstance(f, dict) else {"file_id": None, "filename": f} for f in files]
