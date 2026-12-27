"""
Choosing a skill for a turn by what the user wants (DFX-41).

    message ──► #slug? ──yes──► that skill
                  │no
                  ▼
    1. search      hybrid keyword (FTS5/BM25) + semantic (embeddings) over
                   the user's published skills, on the latest message plus
                   the user's previous message; fused by reciprocal rank
                   → top 5 candidates (skills_backend.hybrid_search, ~40 ms)
                  │
    2. one call    the routing model reads the recent turns and the 5
                   candidates and returns: the intent in one line, whether
                   it continues the previous skill's work, whether it is
                   small talk, and the skill to use (or none) with a reason

One call, not two (intent, then a decision): each call is a ~1 s round
trip, and two in a row missed the 1.5 s routing budget (measured
2.1–2.9 s), with the same accuracy. A follow-up stays with the previous
skill. Attached files are named to the model and in the search, and the
chosen skill reads them like chat does (DFX-105).

If the routing model fails (no key, timeout, bad output) the turn falls
back to the pre-DFX-41 rule (closest embedding ≥ 0.45), so chat never
breaks. Every turn's intent, candidates, choice and reason are logged in
skill_routing_log.
"""
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import attachments
import db
import request_context
import skills_backend
import shared_backend

log = logging.getLogger(__name__)

TOP_K = 5
RECENT_TURNS = 6            # messages the intent step sees
MAX_MESSAGE_CHARS = 1500    # of each message shown to the routing model


# ---- what the model returns ----

class Choice(BaseModel):
    intent: str = Field(description="The user's latest request, self-contained, at most 12 words.")
    follow_up: bool = Field(description="True only if the latest message continues or refines what the previous skill produced.")
    small_talk: bool = Field(description="True for greetings, thanks, chit-chat or questions about the assistant itself.")
    skill_id: str = Field(description="The id of the one candidate skill that should handle the request, or 'none'.")
    needs_choice: bool = Field(default=False, description=(
        "Rare. True only if the latest message is vague about WHAT kind of deliverable to make and gives almost "
        "nothing to go on, e.g. 'write a report for the meeting' or 'make a presentation for my team' with no "
        "details. False whenever it names the kind of content (post, article, email, cover letter, analysis, "
        "research, strategy advice, a PDF on a topic) or includes the details to work from."))
    wants_file: bool = Field(default=False, description=(
        "True if the latest message asks for a downloadable file (PDF, Word, Excel, slides, CSV…) "
        "to be created, e.g. 'make a pdf on…', 'export this as Excel', 'turn it into slides'."))
    reason: str = Field(description="Why this skill, or why none fits; at most 12 words.")


@dataclass
class Route:
    skill_id: Optional[str]
    trigger: str                 # explicit | follow_up | intent | fallback | none
    confidence: Optional[float]  # fused score of the choice (1.0 for #slug)
    intent: str = ""
    follow_up: bool = False
    reason: str = ""
    candidates: list = field(default_factory=list)
    latency_ms: int = 0


# ---- the prompt ----

ROUTING_PROMPT = """You route messages in a chat assistant that has optional "skills" (specialised workflows).
Look ONLY at the user's latest message, using the earlier turns to understand it.

Pick a skill only if the latest request clearly asks for what that skill does. For a general
question, a quick fact, a calculation, coding help, casual chat or anything that fits none of
them well, answer "none": the regular assistant handles it and can search the web or files itself.
{previous}

Candidate skills (best search matches first):
{candidates}

Reply with:
- intent: the latest request, self-contained, at most 12 words
- follow_up: true only if the latest message asks to change, continue or redo what the previous
  skill produced (thanks or praise is not a follow-up)
- small_talk: true for greetings, thanks, chit-chat or questions about the assistant itself
- skill_id: one of {ids}, or none
- needs_choice: rare; true only if the latest message is vague about WHAT kind of deliverable to make and
  gives almost nothing to go on ("write a report for the meeting", "make a presentation for my team").
  False when it names the content (a LinkedIn post, a blog article, an analysis of a file, research on a
  topic, strategy advice, a PDF on a subject) or includes the details to work from.
  needs_choice and wants_file are separate flags: they never change which skill fits. Pick skill_id exactly as
  you would without them (the best-fitting skill id, or none); never put a flag name in skill_id
- wants_file: true if the latest message asks for a downloadable file (PDF, Word, Excel, slides, CSV…)
- reason: at most 12 words"""


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return ""


def _transcript(messages: list[BaseMessage]) -> str:
    lines = []
    for m in messages[-RECENT_TURNS:]:
        who = "User" if isinstance(m, HumanMessage) else "Assistant" if isinstance(m, AIMessage) else None
        text = _text(m.content).strip()
        files = [f["filename"] for f in attachments.attachments_of(m)]
        if files:  # the model routes on what was attached, e.g. a .csv (DFX-105)
            text = f"{text} [attached: {', '.join(files)}]".strip()
        if who and text:
            lines.append(f"{who}: {text[:MAX_MESSAGE_CHARS]}")
    return "\n".join(lines)


def search_query(messages: list[BaseMessage]) -> str:
    """The latest user message, plus the one before it for context
    ("do the same for Germany"), with the names of attached files (a .csv
    or "transcript.txt" says a lot about the task)."""
    humans = []
    for m in messages:
        if isinstance(m, HumanMessage):
            files = " ".join(f["filename"].replace("_", " ").replace(".", " ") for f in attachments.attachments_of(m))
            humans.append(f"{_text(m.content).strip()} {files}".strip())
    return "\n".join(h[:MAX_MESSAGE_CHARS] for h in humans[-2:] if h)


def choose(messages: list[BaseMessage], candidates: list[dict], previous_skill_name: Optional[str]) -> Choice:
    """The one routing call: intent, follow-up, small talk, and the choice."""
    previous = (f'The previous assistant turn was produced by the skill "{previous_skill_name}".'
                if previous_skill_name else "No skill was used in the previous turn.")
    # Short on purpose: each extra line of prompt or answer adds latency.
    listing = "\n".join(
        f"- {c['skill_id']}: {c['description'][:200]}"
        + (f" Needs: {c['input_requirements'][:120]}" if c["input_requirements"] else "")
        for c in candidates
    ) or "(none)"
    system = ROUTING_PROMPT.format(previous=previous, candidates=listing,
                                   ids=", ".join(c["skill_id"] for c in candidates) or "none")
    model = shared_backend.router_llm.with_structured_output(Choice, method="json_schema")
    return model.invoke([SystemMessage(content=system), HumanMessage(content=_transcript(messages))])


def _summary(candidates: list[dict]) -> list[dict]:
    keep = ("skill_id", "keyword_score", "keyword_rank", "semantic_score", "semantic_rank", "fused")
    return [{k: c[k] for k in keep} for c in candidates]


# ---- the router ----

def route(messages: list[BaseMessage], previous_skill_id: Optional[str] = None,
          thread_id: str = "") -> Route:
    """The skill (or none) for the latest human message in `messages`."""
    started = time.perf_counter()
    latest = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    text = _text(latest.content).strip() if latest else ""
    if latest is not None and not text and attachments.attachments_of(latest):
        # Files sent without a message: route on their names.
        text = "(attached: " + ", ".join(f["filename"] for f in attachments.attachments_of(latest)) + ")"
    result = _route(messages, text, previous_skill_id)
    result.latency_ms = int((time.perf_counter() - started) * 1000)
    if text:
        _log(thread_id, text, result)
    return result


def _route(messages, text, previous_skill_id) -> Route:
    if not text:
        return Route(None, "none", None, reason="empty message")

    slug = skills_backend.explicit_skill(text)
    if slug:
        return Route(slug, "explicit", 1.0, reason=f"#{slug} in the message")
    docs = skills_backend._visible_docs()
    if not docs:
        return Route(None, "none", None, reason="no published skills")

    previous = previous_skill_id if skills_backend.is_runnable(previous_skill_id) else None
    previous_name = next((d.name for d in docs if d.skill_id == previous), None)
    candidates = skills_backend.hybrid_search(search_query(messages), TOP_K)
    summary = _summary(candidates)

    try:
        choice = choose(messages, candidates, previous_name)
        if not isinstance(choice, Choice):
            raise ValueError(f"no structured answer ({type(choice).__name__})")
    except Exception as e:  # no key, timeout, malformed or empty output: keep chatting
        log.warning("Skill routing call failed (%s); using the similarity fallback", e)
        fb = _fallback(text, f"routing model unavailable: {type(e).__name__}")
        fb.candidates = summary
        return fb

    # The model sometimes writes a flag's name in skill_id ("needs_choice"):
    # read it as that flag set and no skill chosen (DFX-78).
    flag = (choice.skill_id or "").strip().lower()
    if flag in ("needs_choice", "wants_file"):
        choice = choice.model_copy(update={"skill_id": "none", flag: True})
    base = dict(intent=choice.intent, follow_up=choice.follow_up, candidates=summary)
    # Small talk first: "thanks" after a skill's answer can look like a
    # follow-up to the model, but chat should answer it.
    if choice.small_talk:
        return Route(None, "none", None, reason=choice.reason or "small talk", **base)
    if choice.follow_up and previous:
        if choice.wants_file and not skills_backend.can_create_files(previous):
            return Route(None, "none", None, reason=_FILE_REASON, **base)
        if choice.needs_choice and chat_can_ask():
            return Route(None, "none", None, reason=_CHOICE_REASON, **base)
        return Route(previous, "follow_up", None, reason="continues the previous skill's work", **base)
    chosen = next((c for c in candidates if c["skill_id"] == choice.skill_id), None)
    if chosen is None:
        why = choice.reason if choice.skill_id.lower() == "none" else f"model chose unknown skill {choice.skill_id!r}"
        if choice.needs_choice and chat_can_ask():
            why = _CHOICE_REASON
        return Route(None, "none", None, reason=why, **base)
    if choice.needs_choice and chat_can_ask():
        # Skills can't pause for a question card yet (DFX-147); chat can ask
        # the user to choose instead of the skill guessing (DFX-78).
        return Route(None, "none", None, reason=_CHOICE_REASON, **base)
    if choice.wants_file and not skills_backend.can_create_files(chosen["skill_id"]):
        # The skill would answer with text; chat can create the file or ask
        # for approval first (DFX-145).
        return Route(None, "none", None, reason=_FILE_REASON, **base)
    return Route(chosen["skill_id"], "intent", chosen["fused"], reason=choice.reason, **base)


_FILE_REASON = "file requested; the skill can't create files here, so chat answers"
_CHOICE_REASON = "needs the user's choice; skills can't ask, so chat answers and can show a question card"


def chat_can_ask() -> bool:
    """Whether chat may show a question card now (DFX-78): the registry offers
    ask_user_question in chat and the user hasn't switched it off."""
    import tool_policy_backend
    from core.tools import registry

    offered = registry.active_specs(registry.ToolContext(source="chat"), tool_policy_backend.get_policies())
    return any(s.name == "ask_user_question" for s in offered)


# Without the routing model (fallback only): a plain check for "make/export
# … as a PDF/Word/Excel/slides/CSV" (DFX-145).
_FILE_REQUEST = re.compile(
    r"(?i)\b(make|create|generate|export|give|turn|convert|save|produce|write|prepare|build|draft)\b"
    r".{0,80}\b(pdf|docx?|word (?:doc|document|file)|excel|xlsx|spreadsheet|pptx|powerpoint|slides?|"
    r"slide deck|csv)\b")


def _fallback(text: str, why: str) -> Route:
    match = skills_backend.match_skill(text)
    if match and _FILE_REQUEST.search(text) and not skills_backend.can_create_files(match[0]):
        return Route(None, "none", None, reason=f"{why}; {_FILE_REASON}")
    if match:
        return Route(match[0], "fallback", match[1], reason=f"{why}; closest skill by similarity")
    return Route(None, "none", None, reason=f"{why}; no close skill")


def conversation_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The earlier turns a skill run sees (not the latest message): user
    messages with their attachments and the assistant's answers, without
    tool calls or tool results. execute_skill trims them to the model's
    budget like chat (DFX-26; follow-ups only before, DFX-41)."""
    earlier = messages[:-1] if messages and isinstance(messages[-1], HumanMessage) else messages
    out = []
    for m in earlier:
        text = _text(m.content).strip()
        files = attachments.attachments_of(m)
        if isinstance(m, HumanMessage) and (text or files):
            out.append(HumanMessage(content=text, additional_kwargs={"attachments": files} if files else {}))
        elif isinstance(m, AIMessage) and text and not getattr(m, "tool_calls", None):
            out.append(AIMessage(content=text))
    return out


# ---- telemetry ----

def _log(thread_id: str, message: str, r: Route) -> None:
    ctx = request_context.current()
    try:
        conn = db.connect()
        conn.execute(
            "INSERT INTO skill_routing_log (workspace_id, user_id, thread_id, message, intent, follow_up, "
            "candidates, chosen_skill_id, trigger_type, reason, latency_ms, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ctx.workspace_id, ctx.user_id, thread_id, message[:500], r.intent, int(r.follow_up),
             json.dumps(r.candidates), r.skill_id, r.trigger, r.reason, r.latency_ms,
             datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        conn.close()
    except Exception:
        log.exception("Could not log the skill routing decision")


def recent_decisions(limit: int = 50) -> list[dict]:
    """The current user's latest routing decisions, newest first."""
    ctx = request_context.current()
    conn = db.connect()
    rows = conn.execute(
        "SELECT thread_id, message, intent, follow_up, candidates, chosen_skill_id, trigger_type, reason, "
        "latency_ms, created_at FROM skill_routing_log WHERE workspace_id = ? AND user_id = ? "
        "ORDER BY id DESC LIMIT ?",
        (ctx.workspace_id, ctx.user_id, max(1, min(limit, 500))),
    ).fetchall()
    conn.close()
    cols = ["thread_id", "message", "intent", "follow_up", "candidates", "chosen_skill_id", "trigger",
            "reason", "latency_ms", "created_at"]
    out = []
    for r in rows:
        d = dict(zip(cols, r))
        d["follow_up"] = bool(d["follow_up"])
        d["candidates"] = json.loads(d["candidates"] or "[]")
        out.append(d)
    return out
