from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, Command
from typing import TypedDict, Annotated, Optional, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from datetime import datetime
import sqlite3

from shared_backend import llm, title_llm, search_tool, retrieve_documents
from file_gen_backend import generate_file
from tasks_backend import run_task, tasks_summary_for_prompt
import skills_backend

tools = [search_tool, retrieve_documents, run_task, generate_file]
llm_with_tools = llm.bind_tools(tools)


def build_system_prompt() -> SystemMessage:
    today = datetime.now().strftime("%A, %B %d, %Y")
    tasks_list = tasks_summary_for_prompt()
    return SystemMessage(content=(
        f"You are a helpful assistant. Today's date is {today}. "
        "Your training data has a knowledge cutoff in the past, so for "
        "anything time-sensitive — current events, recent releases, prices, "
        "'latest' anything — trust this date over any year you might "
        "otherwise assume, and build search queries using the actual "
        "current year above, never an older one from training.\n\n"
        "You have four tools available:\n"
        "1. web_search — for current events, facts, or anything you're not "
        "confident about from your own knowledge.\n"
        "2. retrieve_documents — for anything that could be found in files "
        "the user has uploaded (PDFs, Word docs, spreadsheets, slides, "
        "images).\n"
        "3. run_task — run a saved, reusable task template by name. Use "
        "this when the user's request matches one of the saved tasks "
        "below, or when their message contains an explicit #task-name "
        "reference (treat that as a direct instruction to run that exact "
        "task, calling run_task with that name).\n"
        "4. generate_file — create a downloadable file (PDF, DOCX, XLSX, "
        "PPTX, HTML, CSV, TXT, or ZIP) whenever the user asks to create, "
        "export, save, or download any document. Always call this tool "
        "when the user wants a file — never say you can't create files. "
        "The tool returns a markdown download link; include it verbatim "
        "in your reply so the user can click it.\n\n"
        f"Saved tasks currently available:\n{tasks_list}\n\n"
        "CITATIONS — web_search and retrieve_documents each give you a "
        "ready-made citation tag alongside every piece of content they "
        "return. Your only job is to copy that exact tag, unchanged, "
        "immediately after the specific sentence in your answer that used "
        "it — never bunch citations together at the end, and never invent "
        "your own numbering or link format. If you use the same source "
        "again later in the answer, copy its tag again at that point too. "
        "Do not add a separate 'Sources' section — the inline copied tags "
        "are the only citations needed.\n\n"
        "Beyond citations: reason first about whether a tool is actually "
        "needed — use one only when it would meaningfully improve "
        "accuracy, otherwise answer directly."
    ))


trimmer = trim_messages(
    max_tokens=4000,
    strategy="last",
    token_counter=count_tokens_approximately,
    include_system=True,
    start_on="human",
)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    thread_title: Optional[str]
    # Agent Skills routing — set by skill_router_node, consumed (and reset)
    # by skill_execution_node. Plain (non-Annotated) fields are last-write-
    # wins in LangGraph, so returning None here each turn clears it cleanly.
    active_skill_id: Optional[str]
    active_skill_confidence: Optional[float]
    active_skill_trigger: Optional[str]


# ========== Agent Skills: router + execution node ==========
#
# Entry point for every turn. Runs BEFORE the main chat_node, as a
# deterministic (non-LLM-judgment) pre-step: explicit "#skill-slug" mention
# first, then semantic similarity against published skills. No match routes
# straight into the existing, completely unmodified chat_node — ordinary
# chat behavior is unaffected whenever no skill applies.

def skill_router_node(state: ChatState):
    last_human = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
    if last_human is None or not last_human.content:
        return {"active_skill_id": None, "active_skill_confidence": None, "active_skill_trigger": None}

    match = skills_backend.match_skill(last_human.content)
    if match is None:
        return {"active_skill_id": None, "active_skill_confidence": None, "active_skill_trigger": None}

    skill_id, confidence, trigger = match
    return {"active_skill_id": skill_id, "active_skill_confidence": confidence, "active_skill_trigger": trigger}


def route_after_skill_router(state: ChatState):
    return "skill_execution" if state.get("active_skill_id") else "chat_node"


def skill_execution_node(state: ChatState, config):
    last_human = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
    skill_id = state["active_skill_id"]
    thread_id = config.get("configurable", {}).get("thread_id", "")

    result = skills_backend.execute_skill(skill_id, last_human.content if last_human else "", thread_id)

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


def chat_node(state: ChatState):
    trimmed_messages = trimmer.invoke(state['messages'])
    response = llm_with_tools.invoke([build_system_prompt()] + trimmed_messages)
    return {"messages": [response]}


def route_after_chat(state: ChatState):
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END


def human_review_node(state: ChatState) -> Command[Literal["tools", "chat_node"]]:
    last_message = state["messages"][-1]
    tool_call = last_message.tool_calls[0]

    decision = interrupt({
        "tool_name": tool_call["name"],
        "tool_args": tool_call["args"],
        "tool_call_id": tool_call["id"],
    })

    action = decision.get("action")

    if action == "approve":
        return Command(goto="tools")

    if action == "edit":
        updated_args = decision.get("args", tool_call["args"])
        updated_message = {
            "role": "ai",
            "content": last_message.content,
            "tool_calls": [
                {"id": tool_call["id"], "name": tool_call["name"], "args": updated_args}
            ],
            "id": last_message.id,
        }
        return Command(goto="tools", update={"messages": [updated_message]})

    tool_message = {
        "role": "tool",
        "content": (
            "The user chose not to run this tool. Answer using your own "
            "knowledge instead, and briefly mention you didn't search or "
            "retrieve additional information for this answer."
        ),
        "tool_call_id": tool_call["id"],
    }
    return Command(goto="chat_node", update={"messages": [tool_message]})


def route_after_tools(state: ChatState):
    last_message = state["messages"][-1]
    if isinstance(last_message, ToolMessage) and last_message.name == "run_task":
        return "task_passthrough"
    return "chat_node"


def task_passthrough_node(state: ChatState):
    last_message = state["messages"][-1]
    return {"messages": [AIMessage(content=last_message.content)]}


tool_node = ToolNode(tools)

conn = sqlite3.connect("chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

graph = StateGraph(ChatState)
graph.add_node("skill_router", skill_router_node)
graph.add_node("skill_execution", skill_execution_node)
graph.add_node("chat_node", chat_node)
graph.add_node("human_review", human_review_node)
graph.add_node("tools", tool_node)
graph.add_node("task_passthrough", task_passthrough_node)

# Every turn enters through the Skill Router first. A confident match
# (explicit #slug or semantic) short-circuits straight to skill_execution
# and END; no match falls into chat_node exactly as before this feature
# existed — the default conversational path is unchanged.
graph.add_edge(START, "skill_router")
graph.add_conditional_edges("skill_router", route_after_skill_router)
graph.add_edge("skill_execution", END)

graph.add_conditional_edges("chat_node", route_after_chat)
graph.add_conditional_edges("tools", route_after_tools)
graph.add_edge("task_passthrough", END)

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
    return title


def retrieve_all_threads():
    seen = set()
    threads = []
    for cp in checkpointer.list(None):
        tid = cp.config['configurable']['thread_id']
        if tid in seen:
            continue
        seen.add(tid)
        values = cp.checkpoint.get('channel_values', {})
        title = (
            values.get('thread_title')
            or _fallback_title(values.get('messages', []))
            or "New conversation"
        )
        threads.append({"thread_id": tid, "title": title})
    return threads


def delete_thread(thread_id: str):
    checkpointer.delete_thread(thread_id)