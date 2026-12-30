from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from typing import TypedDict, Annotated, Optional, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from datetime import datetime
from zoneinfo import ZoneInfo
import logging
import re
import sqlite3
import threading

from shared_backend import llm, title_llm, load_attachment_text, space_file_names
import skills_backend
import skill_routing
import tool_policy_backend
import context_backend
import threads_backend
import db
import attachments
from core.tools import ask_user, registry, runner, todo, web_fetch
from core.settings import get_settings
from core import model_text, titles
from core.tools.registry import ToolContext

# Chat's tools come from the tool registry (core/tools/specs.py, DFX-75).
# They are loaded here because this module already imports their modules;
# tools_by_name stays a plain dict (tests swap entries in it).
tools = [s.load() for s in registry.all_specs() if "chat" in s.surfaces]
tools_by_name = {t.name: t for t in tools}

# How each tool is described to the model, from its spec. Only tools that
# are offered this turn are bound AND described, so a disabled tool is
# invisible to the model (DFX-45).
TOOL_PROMPTS = {s.name: s.prompt for s in registry.all_specs(include_dev=True) if s.prompt}


def _tool(name: str):
    """The tool object for a name (tools_by_name first, so tests can swap it)."""
    if name in tools_by_name:
        return tools_by_name[name]
    spec = registry.get(name)
    return spec.load() if spec else None


def _file_type(name: str) -> str:
    return name.rsplit(".", 1)[1].lower() if "." in (name or "") else ""


def thread_file_types(state) -> frozenset:
    """File types read in this chat so far: reported by tools (graph state)
    and attached to its messages (DFX-75 dynamic activation)."""
    types = set((state or {}).get("activated_file_types") or [])
    for a in attachments.thread_attachments((state or {}).get("messages") or []):
        if _file_type(a.get("filename", "")):
            types.add(_file_type(a["filename"]))
    return frozenset(types)


def active_tools(ctx: ToolContext = None) -> list:
    """Tools the model may see this turn (registry.decide: available, used
    in chat, policy not `never`, and activated when they are dynamic)."""
    ctx = ctx or ToolContext(source="chat")
    specs = registry.active_specs(ctx, tool_policy_backend.get_policies())
    return [t for t in (_tool(s.name) for s in specs) if t is not None]


def _prompt_for(tool) -> str:
    spec = registry.get(tool.name)
    return (spec.prompt if spec and spec.prompt else None) or f"{tool.name} — {tool.description}"


def build_system_prompt(enabled_tools=None, attached_files=None, mentioned_files=()) -> SystemMessage:
    # The date in the user's time zone, as current_time reports it (DFX-79).
    today = datetime.now(ZoneInfo(get_settings().timezone)).strftime("%A, %B %d, %Y")
    enabled = enabled_tools if enabled_tools is not None else active_tools()
    names = [t.name for t in enabled]
    # Only tools the user turned off are named as off; a tool that appears
    # later (dynamic) or isn't used in chat is simply not mentioned.
    policies = tool_policy_backend.get_policies()
    disabled = [s.name for s in registry.all_specs() if "chat" in s.surfaces and s.name not in names
                and policies.get(s.name, registry.default_policy(s)) == "never"]

    if names:
        lines = "\n".join(f"{i}. {_prompt_for(t)}" for i, t in enumerate(enabled, 1))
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
        "are the only citations needed. " + model_text.PROMPT_RULE + "\n\n"
        + attachments.system_prompt_section(attached_files or [], mentioned_files) +
        # DFX-78: a "meeting recap" deck was once built from an unrelated
        # uploaded file found by a loose search, instead of asking for the notes.
        "SOURCE MATERIAL — Never build a report, deck, summary or document "
        "about a specific thing the user hasn't given you (a particular "
        "meeting, call, event, file or dataset). Use it only if it is in the "
        "conversation, in an attached file, or in a search result that is "
        "clearly about that same thing. If you don't have it, don't create "
        "anything yet: ask the user, in plain words, to paste or attach it. "
        "Never stand in loosely related search results for the material "
        "they meant, and if a search returns something that doesn't match, "
        "say so instead of using it.\n\n"
        "Beyond citations: reason first about whether a tool is actually "
        "needed — use one only when it would meaningfully improve "
        "accuracy, otherwise answer directly."
    ))


def _merge_file_types(old, new):
    """Union, in first-seen order (activation lasts the rest of the thread)."""
    out = list(old or [])
    for t in new or []:
        if t not in out:
            out.append(t)
    return out


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    # File types read in this thread, for tools that appear after a file of
    # that type is read (DFX-75). Missing in older checkpoints: empty.
    activated_file_types: Annotated[list[str], _merge_file_types]
    # Approval outcome per pending tool call ({id: {"decision", "policy"}}),
    # from human_review to tools for the audit event (DFX-75).
    tool_decisions: Optional[dict]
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
    # The assistant's checklist for multi-step work (DFX-77), shown in the
    # activity panel. Kept across turns until replaced.
    todos: Optional[list]
    # Per turn (reset by the router): the checklist was written or updated
    # this turn; reminders sent for open items; a reminder is due on the next
    # model call (never stored as a message).
    todos_touched: Optional[bool]
    todo_nudges: Optional[int]
    todo_reminder: Optional[bool]


# ========== Agent Skills: router + execution node ==========
#
# Entry point for every turn: skill_routing.route works out what the user
# wants, searches the skill library (keyword + semantic, top 5) and lets the
# model pick one skill or none (DFX-41). #slug always wins; follow-ups stay
# with the previous skill; attached files reach the skill too (DFX-105). No
# skill routes to the unchanged chat_node.

_NO_SKILL = {"active_skill_id": None, "active_skill_confidence": None, "active_skill_trigger": None}
# Every turn starts with a clean finish guard (DFX-77).
_TURN_RESET = {"todos_touched": False, "todo_nudges": 0, "todo_reminder": False}


def skill_router_node(state: ChatState, config=None):
    messages = state["messages"]
    last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    if last_human is None or not (last_human.content or attachments.attachments_of(last_human)):
        return {**_NO_SKILL, "last_skill_id": None, **_TURN_RESET}
    thread_id = (config or {}).get("configurable", {}).get("thread_id", "")
    try:
        route = skill_routing.route(
            messages,
            previous_skill_id=state.get("last_skill_id"),
            thread_id=thread_id,
        )
    except Exception:  # routing must never break a reply: chat answers instead
        logging.getLogger(__name__).exception("Skill routing failed; answering with chat")
        return {**_NO_SKILL, "last_skill_id": None, **_TURN_RESET}
    if route.skill_id is None:
        return {**_NO_SKILL, "last_skill_id": None, **_TURN_RESET}
    return {"active_skill_id": route.skill_id, "active_skill_confidence": route.confidence,
            "active_skill_trigger": route.trigger, "last_skill_id": route.skill_id, **_TURN_RESET}


def route_after_skill_router(state: ChatState):
    return "skill_execution" if state.get("active_skill_id") else "chat_node"


def skill_execution_node(state: ChatState, config):
    last_human = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
    skill_id = state["active_skill_id"]
    thread_id = config.get("configurable", {}).get("thread_id", "")

    # Every skill run sees the conversation so far (DFX-26).
    history = skill_routing.conversation_history(state["messages"])
    # Skills read attached files like chat does (DFX-105). Each tool call the
    # skill makes goes out on the custom stream as a reasoning step (DFX-115),
    # and its final status is kept on the answer, so a reopened chat still
    # shows "Used N tools" (DFX-135). The activity panel stays chat-turn tools only.
    steps: list[dict] = []
    writer = _skill_step_writer()

    def on_step(step: dict):
        record_skill_step(steps, step)
        if writer is not None:
            writer(step)

    result = skills_backend.execute_skill(
        skill_id, last_human.content if last_human else "", thread_id, history=history,
        attached_files=attachments.thread_attachments(state["messages"]),
        message_attachments=attachments.attachments_of(last_human) if last_human else [],
        on_step=on_step,
        todos=state.get("todos"), on_todos=_send_todos,   # the checklist works in skills too (DFX-77)
        on_retract=_send_retract,
    )

    ai_msg = AIMessage(
        content=result["content"],
        additional_kwargs={
            "skill_id": skill_id,
            "skill_name": result["skill_name"],
            "confidence": state.get("active_skill_confidence"),
            "trigger": state.get("active_skill_trigger"),
            **({"skill_steps": stored_skill_steps(steps)} if steps else {}),
        },
    )
    # Reset routing state so the next turn starts from a clean slate.
    update = {"messages": [ai_msg], "active_skill_id": None, "active_skill_confidence": None,
              "active_skill_trigger": None}
    if result.get("todos") is not None:
        update.update(todos=result["todos"], todos_touched=True)
    return update


SKILL_STEP_KIND = "skill_step"
_STEP_FIELDS = ("tool_call_id", "index", "tool", "summary", "status")


def record_skill_step(steps: list[dict], step: dict) -> None:
    """Keeps one entry per tool call, updated to its latest status (DFX-135).
    Keyed like the frontend's upsertStep: tool_call_id, else the index."""
    entry = {k: step.get(k) for k in _STEP_FIELDS}
    key = entry["tool_call_id"] or str(entry["index"])
    for i, old in enumerate(steps):
        if (old["tool_call_id"] or str(old["index"])) == key:
            steps[i] = {**old, **entry}
            return
    steps.append(entry)


def stored_skill_steps(steps: list[dict]) -> list[dict]:
    """The steps as saved on the answer: in call order, and a step that never
    finished (the skill stopped mid-call) is saved as failed, not running."""
    out = [dict(s, status="error") if s.get("status") == "running" else dict(s) for s in steps]
    return sorted(out, key=lambda s: s.get("index") or 0)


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


def chat_node(state: ChatState, config=None):
    enabled = active_tools(_chat_context(state, config))
    model = llm.bind_tools(enabled) if enabled else llm
    model_input = prepare_model_input(state['messages'], enabled)
    if state.get("todo_reminder"):
        # The model tried to finish with checklist items open (DFX-77): this
        # call alone gets a reminder; it's never stored in the conversation.
        model_input = [*model_input, HumanMessage(content=todo.reminder(state.get("todos") or []))]
    response = model.invoke(model_input)
    # The model's own citation markup is never stored (DFX-143).
    response.content = model_text.strip_content(response.content)
    return {"messages": [response], "todo_reminder": False}


def route_after_chat(state: ChatState):
    # Every tool-calling message goes through human_review. It interrupts
    # only when at least one call's policy is `ask`; auto-approved calls
    # pass straight through to `tools` without a pause (DFX-9 / DFX-45).
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        # A question for the user pauses on its own card (DFX-78).
        if any(tc["name"] == ask_user.TOOL_NAME for tc in last_message.tool_calls):
            return "ask_user"
        return "human_review"
    # Finishing with checklist items still open (written or updated this
    # turn): remind the model, at most twice per turn (DFX-77).
    if (state.get("todos_touched") and todo.open_items(state.get("todos"))
            and (state.get("todo_nudges") or 0) < MAX_TODO_REMINDERS
            and not _user_declined_this_turn(state["messages"])):
        return "todo_nudge"
    return END


def _user_declined_this_turn(messages) -> bool:
    """The user skipped a tool, or a tool they switched off was refused, since
    their last message: no reminder then, or it would push the model to ask
    again or work around them (DFX-77 review)."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return False
        if isinstance(m, ToolMessage) and (m.additional_kwargs or {}).get("skip_reason") in ("user", "blocked"):
            return True
    return False


MAX_TODO_REMINDERS = 2


def todo_nudge_node(state: ChatState):
    """Sends the model back with a reminder about open checklist items
    (DFX-77). The reminder goes into the next model call only. The early
    answer is withdrawn (from the chat and from the screen), so the turn ends
    with one answer, not two."""
    early = state["messages"][-1]
    _send_retract()
    update = {"todo_nudges": (state.get("todo_nudges") or 0) + 1, "todo_reminder": True}
    if isinstance(early, AIMessage) and not early.tool_calls and early.id:
        update["messages"] = [RemoveMessage(id=early.id)]
    return update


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
NOT_OFFERED_TEXT = (
    "The {tool} tool is not available in this conversation right now, so it "
    "was not run. Answer with the tools you were given, or without tools."
)


ASK_FIRST_TEXT = (
    "Not run: you asked the user a question in the same step. Wait for the answer, then call "
    "{tool} again if it's still needed."
)
ONE_QUESTION_CARD_TEXT = "Not shown: ask all your questions in one ask_user_question call (up to 4 questions)."
NOT_RUN_WITH_QUESTION_TEXT = (
    "Not run in this step (it came with an ask_user_question call that couldn't be shown). Call {tool} again "
    "if it's still needed."
)


def ask_user_node(state: ChatState, config) -> Command[Literal["chat_node"]]:
    """Shows the model's questions as a card and pauses (DFX-78). The answers,
    or a skip, come back as the tool's result and the model carries on.

    interrupt() re-runs this node from the top on resume, so nothing with
    side effects happens before it. Other tool calls in the same message
    don't run (the model is told to wait for the answer); only the first
    question call is shown."""
    last_message = state["messages"][-1]
    thread_id = config.get("configurable", {}).get("thread_id", "")
    calls = last_message.tool_calls
    ask_calls = [tc for tc in calls if tc["name"] == ask_user.TOOL_NAME]
    first = ask_calls[0]
    spec = registry.get(ask_user.TOOL_NAME) or registry.fallback_spec(ask_user.TOOL_NAME)

    def note(tc, text, reason):
        return _skip_message(tc, text, reason)

    policies = tool_policy_backend.get_policies()
    # Checklist calls beside the question are applied (pure state), so the plan
    # shows while the card waits (DFX-77); the other calls wait for the answer.
    checklist_calls = [tc for tc in calls if tc["name"] in todo.TOOL_NAMES]
    other_calls = [tc for tc in calls if tc["name"] != ask_user.TOOL_NAME and tc["name"] not in todo.TOOL_NAMES]
    plan, plan_changed, plan_results = list(state.get("todos") or []), False, []
    for tc in checklist_calls:
        plan, changed, res = _apply_checklist_call(plan, tc)
        plan_changed = plan_changed or changed
        plan_results.append((tc, res))
    plan_messages = [ToolMessage(content=r.content, tool_call_id=tc["id"], name=tc["name"],
                                 status="success" if r.status == "ok" else "error") for tc, r in plan_results]
    plan_update = {"todos": plan, "todos_touched": True} if plan_changed else {}
    if plan_changed:
        _send_todos(plan)

    def audit_plan():
        for tc, r in plan_results:
            runner.record_run(registry.get(tc["name"]) or registry.fallback_spec(tc["name"]), r, source="chat",
                              decision="auto", policy="auto", thread_id=thread_id, tool_call_id=tc["id"],
                              args=tc["args"])

    def others_note(shown: bool) -> list:
        """Notes for the other calls in this step: none of them runs now. A
        tool the user switched off says so; the rest are told to wait for
        the answer (card shown) or to call again (card not shown)."""
        out = []
        for tc in other_calls:
            policy = policies.get(tc["name"], tool_policy_backend.default_policy(tc["name"]))
            if policy == "never":
                out.append(note(tc, BLOCKED_TEXT, "blocked"))
            else:
                out.append(note(tc, ASK_FIRST_TEXT if shown else NOT_RUN_WITH_QUESTION_TEXT, "ask_first"))
        return out + [note(tc, ONE_QUESTION_CARD_TEXT, "one_card") for tc in ask_calls[1:]]

    def audit_others():
        # After interrupt() (or on a branch that doesn't pause): one decision
        # row and one audit event per call that didn't run.
        for tc in other_calls:
            policy = policies.get(tc["name"], tool_policy_backend.default_policy(tc["name"]))
            tool_policy_backend.record_decision(tc["name"], "blocked", policy, thread_id=thread_id,
                                                tool_call_id=tc["id"], args=tc["args"])
            other_spec = registry.get(tc["name"]) or registry.fallback_spec(tc["name"])
            runner.record_run(other_spec, None, source="chat", decision="blocked", policy=policy,
                              thread_id=thread_id, tool_call_id=tc["id"], args=tc["args"])

    if ask_user.TOOL_NAME not in _offered_names(state, config):
        runner.record_run(spec, None, source="chat", decision="blocked", policy="", thread_id=thread_id,
                          tool_call_id=first["id"], args=first["args"])
        audit_others()
        audit_plan()
        return Command(goto="chat_node", update={
            "messages": [note(first, NOT_OFFERED_TEXT, "not_offered"), *others_note(False), *plan_messages],
            **plan_update})
    try:
        questions = ask_user.parse_questions(first["args"])
    except ValueError as e:
        msg = ToolMessage(content=f"Error running {ask_user.TOOL_NAME}: invalid questions ({e}). Fix them and "
                                  "ask again, or decide yourself.",
                          tool_call_id=first["id"], name=ask_user.TOOL_NAME, status="error")
        runner.record_run(spec, runner.ToolResult(content=msg.content, status="error", error=str(e)),
                          source="chat", decision="auto", policy="auto", thread_id=thread_id,
                          tool_call_id=first["id"], args=first["args"])
        audit_others()
        audit_plan()
        return Command(goto="chat_node", update={"messages": [msg, *others_note(False), *plan_messages],
                                                 **plan_update})

    resume_value = interrupt({"kind": "question", "tool_call_id": first["id"], "questions": questions})

    result = resume_value if isinstance(resume_value, dict) and (
        resume_value.get("skipped") or isinstance(resume_value.get("answers"), list)) else {"skipped": True}
    text = ask_user.answer_text(questions, result)
    answer = ToolMessage(content=text, tool_call_id=first["id"], name=ask_user.TOOL_NAME,
                         artifact={"questions": questions, "result": result})
    runner.record_run(spec, runner.ToolResult(content=text, status="ok", output_chars=len(text)), source="chat",
                      decision="skipped" if result.get("skipped") else "auto", policy="auto",
                      thread_id=thread_id, tool_call_id=first["id"], args=first["args"])
    audit_others()
    audit_plan()
    return Command(goto="chat_node", update={"messages": [answer, *others_note(True), *plan_messages],
                                             **plan_update})


def _chat_context(state, config) -> ToolContext:
    thread_id = (config or {}).get("configurable", {}).get("thread_id", "")
    return ToolContext(source="chat", thread_id=thread_id, activated_file_types=thread_file_types(state))


def _offered_names(state, config, policies=None) -> set[str]:
    """Names of the tools offered to the model for this state (the same
    decision chat_node binds from, DFX-75)."""
    policies = policies if policies is not None else tool_policy_backend.get_policies()
    return {s.name for s in registry.active_specs(_chat_context(state, config), policies)}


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

    # Only tools the model was offered this turn may run: the same decision
    # chat_node bound from (availability, dev-only, activation, policy).
    offered = _offered_names(state, config, policies)
    auto_calls, ask_calls, blocked_calls, not_offered = [], [], [], []
    for tc in last_message.tool_calls:
        policy = policies.get(tc["name"], tool_policy_backend.default_policy(tc["name"]))
        if policy == "never":
            blocked_calls.append(tc)
        elif tc["name"] not in offered:
            not_offered.append(tc)
        elif policy == "ask" and tc["name"] not in todo.TOOL_NAMES:  # the checklist never waits (DFX-77)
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
    # For the audit event: calls that run carry their decision to `tools`;
    # calls that don't run get their event here (DFX-75).
    tool_decisions: dict[str, dict] = {}

    def audit_not_run(tc, decision, policy):
        spec = registry.get(tc["name"]) or registry.fallback_spec(tc["name"])
        runner.record_run(spec, None, source="chat", decision=decision, policy=policy, thread_id=thread_id,
                          tool_call_id=tc["id"], args=tc["args"])

    for tc in blocked_calls:
        record(tc["name"], "blocked", policies.get(tc["name"], "never"),
               thread_id=thread_id, tool_call_id=tc["id"], args=tc["args"])
        audit_not_run(tc, "blocked", policies.get(tc["name"], "never"))
        new_messages.append(_skip_message(tc, BLOCKED_TEXT, "blocked"))

    for tc in not_offered:
        policy = policies.get(tc["name"], tool_policy_backend.default_policy(tc["name"]))
        record(tc["name"], "blocked", policy, thread_id=thread_id, tool_call_id=tc["id"], args=tc["args"])
        audit_not_run(tc, "blocked", policy)
        new_messages.append(_skip_message(tc, NOT_OFFERED_TEXT, "not_offered"))

    for tc in auto_calls:
        record(tc["name"], "auto", "auto", thread_id=thread_id, tool_call_id=tc["id"], args=tc["args"])
        tool_decisions[tc["id"]] = {"decision": "auto", "policy": "auto"}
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
            tool_decisions[tc["id"]] = {"decision": "edited" if action == "edit" else "approved", "policy": "ask"}
            run_count += 1
        else:
            record(tc["name"], "skip", "ask", thread_id=thread_id, tool_call_id=tc["id"], args=tc["args"])
            audit_not_run(tc, "skipped", "ask")
            new_messages.append(_skip_message(tc, SKIPPED_TEXT, "user"))

    if edited_args:
        # Same message id → add_messages replaces the original AIMessage, so
        # the model's history shows the args that actually ran.
        updated_calls = [
            {**tc, "args": edited_args.get(tc["id"], tc["args"])} for tc in last_message.tool_calls
        ]
        new_messages.insert(0, last_message.model_copy(update={"tool_calls": updated_calls}))

    return Command(goto="tools" if run_count else "chat_node",
                   update={"messages": new_messages, "tool_decisions": tool_decisions})


def _last_ai_index(messages) -> int:
    return next(i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], AIMessage))


def _apply_checklist_call(todos: list, tc: dict):
    """(new list, changed, ToolResult) for one checklist call (DFX-77)."""
    try:
        changed = False
        if tc["name"] == todo.WRITE:
            todos, changed = todo.apply_write(tc["args"]), True
        elif tc["name"] == todo.UPDATE:
            todos, changed = todo.apply_update(todos, tc["args"]), True
        text = todo.render(todos)
        return todos, changed, runner.ToolResult(content=text, status="ok", output_chars=len(text))
    except ValueError as e:
        return todos, False, runner.ToolResult(content=f"Error running {tc['name']}: {e}", status="error",
                                               error=str(e))


def tools_node(state: ChatState, config):
    """Runs every tool call on the latest AIMessage that doesn't already have
    a ToolMessage (i.e. wasn't skipped or blocked in human_review), through
    the registry's runner (DFX-75): time limit, output truncation, errors as
    error ToolMessages (so every tool_call_id always gets an answer), and one
    audit event each. File types a call read switch on tools that appear
    after such a file (dynamic activation)."""
    messages = state["messages"]
    ai_idx = _last_ai_index(messages)
    answered = {m.tool_call_id for m in messages[ai_idx + 1:] if isinstance(m, ToolMessage)}
    decisions = state.get("tool_decisions") or {}
    thread_id = config.get("configurable", {}).get("thread_id", "")
    offered = _offered_names(state, config)  # second check: never run a tool that wasn't offered

    # In a thread with attached files, retrieve_documents searches only them.
    config = attachments.scope_config(config, messages)
    # web_fetch opens only links from this conversation (DFX-76).
    config = web_fetch.config_with_urls(config, messages)
    results, read_types = [], set()
    todos, todos_changed = list(state.get("todos") or []), False
    for tc in messages[ai_idx].tool_calls:
        if tc["id"] in answered:
            continue
        spec = registry.get(tc["name"]) or registry.fallback_spec(tc["name"])
        tool = _tool(tc["name"]) if tc["name"] in offered else None
        d = decisions.get(tc["id"]) or {"decision": "auto", "policy": "auto"}
        if tool is not None and tc["name"] in todo.TOOL_NAMES:
            # The checklist (DFX-77) is graph state: applied here, not run.
            todos, changed, result = _apply_checklist_call(todos, tc)
            todos_changed = todos_changed or changed
        elif tool is None:
            result = runner.ToolResult(content=f"Error running {tc['name']}: not available in this conversation",
                                       status="error", error="not offered")
        else:
            result = runner.run(spec, tool, tc["args"], config, on_late=runner.late_recorder(
                spec, source="chat", decision=d["decision"], policy=d["policy"], thread_id=thread_id,
                tool_call_id=tc["id"], args=tc["args"]))
        runner.record_run(spec, result, source="chat", decision=d["decision"], policy=d["policy"],
                          thread_id=thread_id, tool_call_id=tc["id"], args=tc["args"])
        if result.status == "ok":
            read_types |= registry.file_types_read(spec, tc["args"], result.content)
        results.append(ToolMessage(content=result.content, tool_call_id=tc["id"], name=tc["name"],
                                   status="success" if result.status == "ok" else "error"))
    update = {"messages": results, "activated_file_types": sorted(read_types), "tool_decisions": {}}
    if todos_changed:
        update.update(todos=todos, todos_touched=True)
        _send_todos(todos)
    return update


TODO_EVENT_KIND = "todo"
RETRACT_EVENT_KIND = "retract"


def _send_retract() -> None:
    """Tells the page to drop the answer text streamed so far this turn: the
    model was sent back to finish its checklist (DFX-77)."""
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()({"kind": RETRACT_EVENT_KIND})
    except Exception:
        pass


def _send_todos(todos: list) -> None:
    """The checklist on LangGraph's custom stream, for the live panel (DFX-77)."""
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()({"kind": TODO_EVENT_KIND, "todos": todos})
    except Exception:  # outside a streamed run (tests, invoke): nothing to send
        pass


def tool_status_for_thread(thread_id: str) -> ToolContext:
    """The tool context of a chat, for GET /api/tools?thread_id= (DFX-75)."""
    state = chatbot.get_state({"configurable": {"thread_id": thread_id}})
    return ToolContext(source="chat", thread_id=thread_id, activated_file_types=thread_file_types(state.values))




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
graph.add_node("ask_user", ask_user_node)
graph.add_node("todo_nudge", todo_nudge_node)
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
graph.add_edge("todo_nudge", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


# ========== Title generation ==========
# DFX-140: a specific title right after the first answer, written by a small
# model from the first message and the answer (core/titles.py). Failures are
# logged and fall back to a tidy title made from the first message.

def _text_of(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        content = " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return (content or "").strip()


def _first_user_text(message) -> str:
    """The first message's text, or its attached file names when it has no text."""
    text = _text_of(message)
    if text:
        return text
    names = [a.get("filename", "") for a in attachments.attachments_of(message)]
    return ("Attached: " + ", ".join(n for n in names if n)) if any(names) else ""


def _first_turn(messages) -> tuple:
    """(first user message, first answer to it) — the answer is the first
    AIMessage with text after it; None when there is none yet."""
    for i, m in enumerate(messages):
        if isinstance(m, HumanMessage):
            answer = next((_text_of(a) for a in messages[i + 1:] if isinstance(a, AIMessage) and _text_of(a)), None)
            return m, answer
    return None, None


def _fallback_title(messages) -> Optional[str]:
    first, _answer = _first_turn(messages)
    return titles.fallback_title(_first_user_text(first)) if first is not None else None


def _generate_title_via_llm(first_user: str, first_answer: str) -> Optional[str]:
    """The model's title, or None (logged) when the call fails or the reply
    isn't usable."""
    log = logging.getLogger(__name__)
    try:
        result = title_llm.invoke(titles.title_messages(first_user, first_answer))
    except Exception as e:
        log.warning("Title model failed (%s: %s); using a title from the first message.",
                    type(e).__name__, str(e)[:200])
        return None
    title = titles.clean_title(_text_of(result))
    if title is None:
        log.warning("Title model returned an unusable title %r; using a title from the first message.",
                    _text_of(result)[:80])
    return title


def thread_title(thread_id: str) -> Optional[str]:
    """The chat's model-written title, if it has one (never calls a model)."""
    return threads_backend.model_title(thread_id)


_title_locks: dict = {}
_title_locks_guard = threading.Lock()
TITLE_WAIT_S = 30.0


def _title_lock(thread_id: str) -> threading.Lock:
    with _title_locks_guard:
        return _title_locks.setdefault(thread_id, threading.Lock())


def maybe_generate_title(thread_id: str, force: bool = False) -> Optional[str]:
    """The chat's title, written once: after the first answer (or, with
    `force`, from the first message alone). None while there is nothing to
    name yet.

    The title is kept only in the threads table, never in the graph state:
    a later turn may be running or paused on an approval by the time the
    title model answers, and writing to its checkpoint would wipe that
    pause or lose the title (DFX-140). One title call per chat at a time:
    a second caller waits and gets the first one's title."""
    existing = threads_backend.model_title(thread_id)
    if existing:
        return existing
    values = chatbot.get_state({'configurable': {'thread_id': thread_id}}).values
    if not values:
        return None
    first, answer = _first_turn(values.get('messages', []))
    if first is None:
        return None
    if answer is None and not force:
        return None

    lock = _title_lock(thread_id)
    if not lock.acquire(timeout=TITLE_WAIT_S):
        return threads_backend.model_title(thread_id)
    try:
        existing = threads_backend.model_title(thread_id)  # written while we waited
        if existing:
            return existing
        first_text = _first_user_text(first)
        title = _generate_title_via_llm(first_text, answer or "") or titles.fallback_title(first_text)
        if title:
            threads_backend.set_title(thread_id, title, source="model")
        return title
    finally:
        lock.release()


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