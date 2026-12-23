from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from typing import TypedDict, Annotated, Optional, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from datetime import datetime
import logging
import re
import sqlite3
import threading

from shared_backend import llm, title_llm, search_tool, retrieve_documents, load_attachment_text, space_file_names
from file_gen_backend import generate_file
import skills_backend
import skill_routing
import tool_policy_backend
import context_backend
import threads_backend
import db
import attachments

tools = [search_tool, retrieve_documents, generate_file]
tools_by_name = {t.name: t for t in tools}

# How each tool is described to the model. Only tools whose policy isn't
# `never` are bound AND described, so a disabled tool is invisible to the
# model (DFX-45).
TOOL_PROMPTS = {
    "web_search": (
        "web_search — for current events, facts, or anything you're not "
        "confident about from your own knowledge."
    ),
    "retrieve_documents": (
        "retrieve_documents — for anything that could be found in files "
        "the user has uploaded (PDFs, Word docs, spreadsheets, slides, "
        "images)."
    ),
    "generate_file": (
        "generate_file — create a downloadable file (PDF, DOCX, XLSX, "
        "PPTX, HTML, CSV, TXT, or ZIP) whenever the user asks to create, "
        "export, save, or download any document. Always call this tool "
        "when the user wants a file — never say you can't create files. "
        "The tool returns a markdown download link; include it verbatim "
        "in your reply so the user can click it."
    ),
}


def active_tools() -> list:
    """Tools the model may see this turn: everything not set to `never`."""
    return tool_policy_backend.allowed_tools(tools)


def build_system_prompt(enabled_tools=None, attached_files=None, mentioned_files=()) -> SystemMessage:
    today = datetime.now().strftime("%A, %B %d, %Y")
    enabled = enabled_tools if enabled_tools is not None else active_tools()
    names = [t.name for t in enabled]
    disabled = [t.name for t in tools if t.name not in names]

    if names:
        lines = "\n".join(f"{i}. {TOOL_PROMPTS[n]}" for i, n in enumerate(names, 1))
        tools_section = f"You have {len(names)} tool(s) available:\n{lines}\n\n"
    else:
        tools_section = "You have no tools available this turn; answer from your own knowledge.\n\n"
    if disabled:
        tools_section += (
            "The user has turned off these capabilities in their tool "
            f"settings: {', '.join(disabled)}. If a request needs one of "
            "them, say it's disabled and that it can be re-enabled under "
            "Tools & permissions.\n\n"
        )

    return SystemMessage(content=(
        f"You are a helpful assistant. Today's date is {today}. "
        "Your training data has a knowledge cutoff in the past, so for "
        "anything time-sensitive — current events, recent releases, prices, "
        "'latest' anything — trust this date over any year you might "
        "otherwise assume, and build search queries using the actual "
        "current year above, never an older one from training.\n\n"
        + tools_section +
        "CITATIONS — web_search and retrieve_documents each give you a "
        "ready-made citation tag alongside every piece of content they "
        "return. Your only job is to copy that exact tag, unchanged, "
        "immediately after the specific sentence in your answer that used "
        "it — never bunch citations together at the end, and never invent "
        "your own numbering or link format. If you use the same source "
        "again later in the answer, copy its tag again at that point too. "
        "Do not add a separate 'Sources' section — the inline copied tags "
        "are the only citations needed.\n\n"
        + attachments.system_prompt_section(attached_files or [], mentioned_files) +
        "Beyond citations: reason first about whether a tool is actually "
        "needed — use one only when it would meaningfully improve "
        "accuracy, otherwise answer directly."
    ))


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    thread_title: Optional[str]
    # Agent Skills routing — set by skill_router_node, consumed (and reset)
    # by skill_execution_node. Plain (non-Annotated) fields are last-write-
    # wins in LangGraph, so returning None here each turn clears it cleanly.
    active_skill_id: Optional[str]
    active_skill_confidence: Optional[float]
    active_skill_trigger: Optional[str]
    # The skill that answered the previous turn (None after a chat turn), so
    # a follow-up like "make it shorter" can stay with it (DFX-41).
    last_skill_id: Optional[str]


# ========== Agent Skills: router + execution node ==========
#
# Entry point for every turn: skill_routing.route works out what the user
# wants, searches the skill library (keyword + semantic, top 5) and lets the
# model pick one skill or none (DFX-41). #slug always wins; follow-ups stay
# with the previous skill; attached files reach the skill too (DFX-105). No
# skill routes to the unchanged chat_node.

_NO_SKILL = {"active_skill_id": None, "active_skill_confidence": None, "active_skill_trigger": None}


def skill_router_node(state: ChatState, config=None):
    messages = state["messages"]
    last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    if last_human is None or not (last_human.content or attachments.attachments_of(last_human)):
        return {**_NO_SKILL, "last_skill_id": None}
    thread_id = (config or {}).get("configurable", {}).get("thread_id", "")
    try:
        route = skill_routing.route(
            messages,
            previous_skill_id=state.get("last_skill_id"),
            thread_id=thread_id,
        )
    except Exception:  # routing must never break a reply: chat answers instead
        logging.getLogger(__name__).exception("Skill routing failed; answering with chat")
        return {**_NO_SKILL, "last_skill_id": None}
    if route.skill_id is None:
        return {**_NO_SKILL, "last_skill_id": None}
    return {"active_skill_id": route.skill_id, "active_skill_confidence": route.confidence,
            "active_skill_trigger": route.trigger, "last_skill_id": route.skill_id}


def route_after_skill_router(state: ChatState):
    return "skill_execution" if state.get("active_skill_id") else "chat_node"


def skill_execution_node(state: ChatState, config):
    last_human = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
    skill_id = state["active_skill_id"]
    thread_id = config.get("configurable", {}).get("thread_id", "")

    # Every skill run sees the conversation so far (DFX-26).
    history = skill_routing.conversation_history(state["messages"])
    # Skills read attached files like chat does (DFX-105). Each tool call the
    # skill makes goes out on the custom stream as a reasoning step (DFX-115);
    # it is not stored, so the activity panel stays chat-turn tools only.
    result = skills_backend.execute_skill(
        skill_id, last_human.content if last_human else "", thread_id, history=history,
        attached_files=attachments.thread_attachments(state["messages"]),
        message_attachments=attachments.attachments_of(last_human) if last_human else [],
        on_step=_skill_step_writer(),
    )

    ai_msg = AIMessage(
        content=result["content"],
        additional_kwargs={
            "skill_id": skill_id,
            "skill_name": result["skill_name"],
            "confidence": state.get("active_skill_confidence"),
            "trigger": state.get("active_skill_trigger"),
        },
    )
    # Reset routing state so the next turn starts from a clean slate.
    return {"messages": [ai_msg], "active_skill_id": None, "active_skill_confidence": None, "active_skill_trigger": None}


SKILL_STEP_KIND = "skill_step"


def _skill_step_writer():
    """Sends a skill's tool steps on LangGraph's custom stream (DFX-115);
    None outside a graph run."""
    try:
        from langgraph.config import get_stream_writer
        writer = get_stream_writer()
    except Exception:
        return None
    return lambda step: writer({"kind": SKILL_STEP_KIND, **step})


def prepare_model_input(messages, enabled_tools) -> list[BaseMessage]:
    """System prompt + the history that fits the model's budget (DFX-10):
    tool results capped with a [truncated] marker, the latest human message
    and its tool-call/tool-result pairs always kept. Files attached to a
    message are inlined or named for the model (DFX-99)."""
    attached = attachments.thread_attachments(messages)
    mentioned = []
    if attached:
        # A Space file the user names but didn't attach: say so, so the model
        # searches all of Space for it (DFX-120).
        last = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        text = last.content if last is not None and isinstance(last.content, str) else ""
        try:
            mentioned = attachments.mentioned_space_files(text, attached, space_file_names())
        except Exception:
            logging.getLogger(__name__).warning("Could not list Space files for this turn", exc_info=True)
    system = build_system_prompt(enabled_tools, attached, mentioned)
    history = context_backend.build_model_input(
        attachments.expand_messages(messages, load_attachment_text),
        max_tokens=context_backend.history_max_tokens(getattr(llm, "model_name", None)),
        reserved_tokens=context_backend.count_tokens([system]),
    )
    return [system] + history


def chat_node(state: ChatState):
    enabled = active_tools()
    model = llm.bind_tools(enabled) if enabled else llm
    response = model.invoke(prepare_model_input(state['messages'], enabled))
    return {"messages": [response]}


def route_after_chat(state: ChatState):
    # Every tool-calling message goes through human_review. It interrupts
    # only when at least one call's policy is `ask`; auto-approved calls
    # pass straight through to `tools` without a pause (DFX-9 / DFX-45).
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "human_review"
    return END


SKIPPED_TEXT = (
    "The user chose not to run this tool. Answer using your own "
    "knowledge instead, and briefly mention you didn't run {tool} for "
    "this answer."
)
BLOCKED_TEXT = (
    "The {tool} tool is disabled in the user's tool settings, so it was "
    "not run. Answer without it, and tell the user they can enable it "
    "under Tools & permissions if they want this."
)


def _skip_message(tool_call: dict, text: str, reason: str) -> ToolMessage:
    return ToolMessage(
        content=text.format(tool=tool_call["name"]),
        tool_call_id=tool_call["id"],
        name=tool_call["name"],
        additional_kwargs={"skipped": True, "skip_reason": reason},
    )


def _normalize_decisions(resume_value, ask_calls: list[dict]) -> dict[str, dict]:
    """Accepts either the per-call shape
        {"decisions": {tool_call_id: {"action", "args"?, "always"?}}}
    or the legacy single shape {"action", "args"?, "always"?}, which is
    applied to every pending call (args only when there's exactly one)."""
    resume_value = resume_value or {}
    if isinstance(resume_value.get("decisions"), dict):
        return resume_value["decisions"]
    action = resume_value.get("action", "skip")
    out = {}
    for tc in ask_calls:
        d = {"action": action, "always": bool(resume_value.get("always"))}
        if action == "edit" and len(ask_calls) == 1:
            d["args"] = resume_value.get("args", tc["args"])
        out[tc["id"]] = d
    return out


def human_review_node(state: ChatState, config) -> Command[Literal["tools", "chat_node"]]:
    last_message = state["messages"][-1]
    thread_id = config.get("configurable", {}).get("thread_id", "")
    policies = tool_policy_backend.get_policies()

    auto_calls, ask_calls, blocked_calls = [], [], []
    for tc in last_message.tool_calls:
        policy = policies.get(tc["name"], tool_policy_backend.default_policy(tc["name"]))
        if tc["name"] not in tools_by_name or policy == "never":
            blocked_calls.append(tc)
        elif policy == "ask":
            ask_calls.append(tc)
        else:
            auto_calls.append(tc)

    # interrupt() re-runs this node from the top on resume, so nothing with
    # side effects (decision logging, policy writes) happens before it.
    decisions: dict[str, dict] = {}
    if ask_calls:
        pending = [
            {
                "tool_call_id": tc["id"],
                "tool_name": tc["name"],
                "tool_args": tc["args"],
                "risk": tool_policy_backend.risk_of(tc["name"]),
            }
            for tc in ask_calls
        ]
        resume_value = interrupt({
            "tool_calls": pending,
            # Kept for older clients that only read a single call.
            "tool_name": pending[0]["tool_name"],
            "tool_args": pending[0]["tool_args"],
        })
        decisions = _normalize_decisions(resume_value, ask_calls)

    record = tool_policy_backend.record_decision
    new_messages: list = []
    edited_args: dict[str, dict] = {}
    run_count = 0

    for tc in blocked_calls:
        record(tc["name"], "blocked", policies.get(tc["name"], "never"),
               thread_id=thread_id, tool_call_id=tc["id"], args=tc["args"])
        new_messages.append(_skip_message(tc, BLOCKED_TEXT, "blocked"))

    for tc in auto_calls:
        record(tc["name"], "auto", "auto", thread_id=thread_id, tool_call_id=tc["id"], args=tc["args"])
        run_count += 1

    for tc in ask_calls:
        d = decisions.get(tc["id"]) or {"action": "skip"}
        action = d.get("action", "skip")
        if action in ("approve", "edit"):
            args = d.get("args", tc["args"]) if action == "edit" else tc["args"]
            if action == "edit":
                edited_args[tc["id"]] = args
            if d.get("always"):
                tool_policy_backend.set_policy(tc["name"], "auto")
            label = "approve_always" if d.get("always") else action
            record(tc["name"], label, "ask", thread_id=thread_id, tool_call_id=tc["id"], args=args)
            run_count += 1
        else:
            record(tc["name"], "skip", "ask", thread_id=thread_id, tool_call_id=tc["id"], args=tc["args"])
            new_messages.append(_skip_message(tc, SKIPPED_TEXT, "user"))

    if edited_args:
        # Same message id → add_messages replaces the original AIMessage, so
        # the model's history shows the args that actually ran.
        updated_calls = [
            {**tc, "args": edited_args.get(tc["id"], tc["args"])} for tc in last_message.tool_calls
        ]
        new_messages.insert(0, last_message.model_copy(update={"tool_calls": updated_calls}))

    return Command(goto="tools" if run_count else "chat_node", update={"messages": new_messages})


def _last_ai_index(messages) -> int:
    return next(i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], AIMessage))


def tools_node(state: ChatState, config):
    """Runs every tool call on the latest AIMessage that doesn't already have
    a ToolMessage (i.e. wasn't skipped or blocked in human_review). Errors
    become error ToolMessages so every tool_call_id always gets an answer."""
    messages = state["messages"]
    ai_idx = _last_ai_index(messages)
    answered = {m.tool_call_id for m in messages[ai_idx + 1:] if isinstance(m, ToolMessage)}

    # In a thread with attached files, retrieve_documents searches only them.
    config = attachments.scope_config(config, messages)
    results = []
    for tc in messages[ai_idx].tool_calls:
        if tc["id"] in answered:
            continue
        tool = tools_by_name[tc["name"]]
        try:
            results.append(tool.invoke({**tc, "type": "tool_call"}, config))
        except Exception as e:
            results.append(ToolMessage(
                content=f"Error running {tc['name']}: {e}",
                tool_call_id=tc["id"],
                name=tc["name"],
                status="error",
            ))
    return {"messages": results}




# The checkpointer keeps its own long-lived connection, configured like the
# rest (WAL, busy timeout) and opened after the schema is migrated (DFX-15).
conn = db.raw_connection()
# DFX-66: the Tasks feature was retired and its saved templates are not kept.
conn.execute("DROP TABLE IF EXISTS tasks")
conn.commit()
checkpointer = SqliteSaver(conn)

graph = StateGraph(ChatState)
graph.add_node("skill_router", skill_router_node)
graph.add_node("skill_execution", skill_execution_node)
graph.add_node("chat_node", chat_node)
graph.add_node("human_review", human_review_node)
graph.add_node("tools", tools_node)

# Every turn enters through the Skill Router first. A confident match
# (explicit #slug or semantic) short-circuits straight to skill_execution
# and END; no match falls into chat_node exactly as before this feature
# existed — the default conversational path is unchanged.
graph.add_edge(START, "skill_router")
graph.add_conditional_edges("skill_router", route_after_skill_router)
graph.add_edge("skill_execution", END)

graph.add_conditional_edges("chat_node", route_after_chat)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


# ========== Title generation ==========

def _fallback_title(messages) -> Optional[str]:
    for m in messages:
        if isinstance(m, HumanMessage) and m.content:
            text = m.content.strip()
            return (text[:40] + "…") if len(text) > 40 else text
    return None


def _generate_title_via_llm(human_messages) -> str:
    combined = " | ".join(m.content for m in human_messages[:3] if m.content)
    prompt = [
        SystemMessage(content=(
            "Summarize the topic of this conversation as a short title, "
            "3 to 6 words, no punctuation, no quotes. Reply with only the title."
        )),
        HumanMessage(content=combined),
    ]
    result = title_llm.invoke(prompt)
    title = result.content.strip().strip('"').strip("'")
    return title[:60] if title else _fallback_title(human_messages)


def maybe_generate_title(thread_id: str, force: bool = False) -> Optional[str]:
    config = {'configurable': {'thread_id': thread_id}}
    state = chatbot.get_state(config)
    values = state.values
    if not values:
        return None

    if values.get('thread_title'):
        return values['thread_title']

    messages = values.get('messages', [])
    human_messages = [m for m in messages if isinstance(m, HumanMessage)]
    if not human_messages:
        return None

    if len(human_messages) < 2 and not force:
        return None

    try:
        title = _generate_title_via_llm(human_messages)
    except Exception:
        title = _fallback_title(messages)

    if title:
        chatbot.update_state(config, {"thread_title": title})
        threads_backend.set_title(thread_id, title)
    return title


def _backfill_threads() -> None:
    """Copy chats that predate the threads table into it, once (DFX-13).
    This is the only place that still reads every checkpoint."""
    latest = {}
    for cp in checkpointer.list(None):
        tid = cp.config['configurable']['thread_id']
        ts = cp.checkpoint.get('ts') or ""
        if tid not in latest or ts > latest[tid][1]:
            values = cp.checkpoint.get('channel_values', {})
            title = values.get('thread_title') or _fallback_title(values.get('messages', []))
            latest[tid] = (title, ts)
    threads_backend.backfill((tid, title, ts) for tid, (title, ts) in latest.items())


def ensure_threads_backfilled() -> None:
    if not threads_backend.is_backfilled():
        _backfill_threads()


def _message_text(content) -> str:
    """Text of a message's content: a string, or the text parts of a list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return ""


def thread_search_text(thread_id: str) -> str:
    """What Search chats matches a chat's messages against (DFX-109): the
    user's messages and the assistant's answers, without thinking blocks,
    tool calls or tool output."""
    state = chatbot.get_state({'configurable': {'thread_id': thread_id}})
    messages = state.values.get('messages', []) if state.values else []
    parts = []
    for m in messages:
        if isinstance(m, (HumanMessage, AIMessage)):
            text = re.sub(r"<think>.*?</think>", "", _message_text(m.content), flags=re.DOTALL).strip()
            if text:
                parts.append(text)
    return "\n\n".join(parts)


def index_thread_for_search(thread_id: str) -> None:
    """Refresh a chat's row in the search index, after a turn."""
    threads_backend.index_text(thread_id, thread_search_text(thread_id))


_search_backfill_lock = threading.Lock()


def ensure_search_indexed() -> None:
    """Index, once, the chats that had no turn since the index was added."""
    if not threads_backend.needs_search_backfill():
        return
    with _search_backfill_lock:
        if not threads_backend.needs_search_backfill():
            return
        for thread_id in threads_backend.unindexed_threads():
            try:
                index_thread_for_search(thread_id)
            except Exception:  # one unreadable checkpoint must not block search
                logging.getLogger(__name__).exception("Could not index chat %s for search", thread_id)
        threads_backend.mark_search_backfilled()


def retrieve_all_threads():
    """The current user's chats, most recent activity first (DFX-13, DFX-15)."""
    ensure_threads_backfilled()
    return [{"thread_id": t["thread_id"], "title": t["title"]} for t in threads_backend.list_threads()]


def delete_thread(thread_id: str):
    checkpointer.delete_thread(thread_id)
    threads_backend.delete(thread_id)