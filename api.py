"""
FastAPI layer over the LangGraph backend modules.

Drop this file into the SAME folder as shared_backend.py, langgraph_backend.py,
documents_backend.py, kg_backend.py, skills_backend.py
(your existing project root) — it imports them directly and changes none of
their logic. Run with:

    uvicorn api:app --reload --port 8000

The React frontend (Vite dev server on :5173) talks to this over CORS.
"""
import json
import logging
import os
import queue
import re
import threading
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, ValidationError

# Settings come from the environment; load .env once, before any project
# module reads a setting (DFX-133). Variables already set win.
from core.settings import load_env_file

load_env_file()

from langgraph_backend import (chatbot, delete_thread, ensure_search_indexed, ensure_threads_backfilled,
                               index_thread_for_search, maybe_generate_title, retrieve_all_threads, thread_title,
                               SKILL_STEP_KIND, TODO_EVENT_KIND, RETRACT_EVENT_KIND, tool_status_for_thread)
from core.tools.todo import TOOL_NAMES as CHECKLIST_TOOLS
from core.tools import ask_user
from core.tools import audit as tool_audit
from core import titles
from documents_backend import (
    audit_stored_paths,
    clear_all_documents,
    document_status,
    find_document,
    get_document_path,
    remove_document,
    list_documents,
    register_upload,
    set_source_thread,
    space_maintenance,
    store_upload,
)
from attachments import MAX_ATTACHMENTS_PER_MESSAGE, attachments_of
from safe_paths import UploadTooLarge, max_upload_bytes, resolve_inside
from kg_backend import (
    build_knowledge_graph_for_file,
    delete_kg_for_file,
    get_kg_for_file,
    is_neo4j_configured,
    list_kg_filenames,
)
import skills_backend
import skill_routing
import extract_backend
import threads_backend
import request_context
import file_preview_backend as file_preview
import tool_policy_backend
import storage

log = logging.getLogger(__name__)

app = FastAPI(title="DigiFlex-AI Assistant API")


class RequestContextMiddleware:
    """Runs each request as its user in a workspace (DFX-15): the default
    user until sign-in exists. With DFX_TRUST_CONTEXT_HEADERS=1 (tests),
    X-User-Id / X-Workspace-Id pick the user. A pure ASGI middleware, so
    the context also covers streamed responses."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        ctx = request_context.DEFAULT
        if request_context.headers_allowed():
            headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
            user, workspace = headers.get("x-user-id"), headers.get("x-workspace-id")
            if user or workspace:
                try:
                    ctx = request_context.RequestContext(
                        user_id=user or request_context.DEFAULT_USER_ID,
                        workspace_id=workspace or request_context.DEFAULT_WORKSPACE_ID)
                except ValueError as e:
                    return await JSONResponse({"detail": str(e)}, status_code=400)(scope, receive, send)
        token = request_context.set_current(ctx)
        try:
            await self.app(scope, receive, send)
        finally:
            request_context.reset(token)


app.add_middleware(RequestContextMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

THINK_START = "<think>"
THINK_END = "</think>"


def _split_on_tag(buffer: str, tag: str):
    idx = buffer.find(tag)
    if idx != -1:
        return buffer[:idx], buffer[idx + len(tag):], True
    max_hold = min(len(tag) - 1, len(buffer))
    for i in range(max_hold, 0, -1):
        if buffer.endswith(tag[:i]):
            return buffer[:-i], buffer[-i:], False
    return buffer, "", False


def _sse(event_type: str, **data: Any) -> str:
    return f"data: {json.dumps({'type': event_type, **data})}\n\n"


def _pending_approval(thread_id: str) -> Optional[dict]:
    """What the chat is paused on, if anything: a tool approval
    {kind: "approval", tool_calls: [{tool_call_id, tool_name, tool_args, risk}], tool_name, tool_args}
    or a question for the user (DFX-78) {kind: "question", tool_call_id, questions}."""
    state = chatbot.get_state({"configurable": {"thread_id": thread_id}})
    for task in state.tasks or []:
        if task.interrupts:
            payload = task.interrupts[0].value or {}
            if payload.get("kind") == "question":
                return {"kind": "question", "tool_call_id": payload.get("tool_call_id", ""),
                        "questions": payload.get("questions") or []}
            calls = payload.get("tool_calls") or [{
                "tool_call_id": "",
                "tool_name": payload.get("tool_name"),
                "tool_args": payload.get("tool_args", {}),
                "risk": tool_policy_backend.risk_of(payload.get("tool_name") or ""),
            }]
            return {
                "kind": "approval",
                "tool_calls": calls,
                "tool_name": calls[0]["tool_name"],
                "tool_args": calls[0]["tool_args"],
            }
    return None


def _stream_graph_events(graph_input, thread_id: str):
    """Shared by /api/chat/stream (new message) and /api/chat/approve
    (HITL resume) — both drive the same chatbot.stream() call, just with a
    different input shape (a messages dict vs. a Command(resume=...))."""
    config = {"configurable": {"thread_id": thread_id}}
    in_think = False
    buffer = ""
    accumulated = ""
    got_text = False
    skill_event_sent = False
    skill_streamed = False  # the skill's own model call already streamed its text

    try:
        for mode, payload in chatbot.stream(graph_input, config=config, stream_mode=["messages", "custom"]):
            if mode == "custom":
                # A skill's tool call, as a reasoning step (DFX-115). Not a
                # tool_call event: those are chat-turn tools only.
                if isinstance(payload, dict) and payload.get("kind") == SKILL_STEP_KIND:
                    yield _sse("reasoning_step", **{k: v for k, v in payload.items() if k != "kind"})
                elif isinstance(payload, dict) and payload.get("kind") == TODO_EVENT_KIND:
                    yield _sse("todo_updated", todos=payload.get("todos") or [])  # DFX-77
                elif isinstance(payload, dict) and payload.get("kind") == RETRACT_EVENT_KIND:
                    # The model was sent back to finish its checklist: drop the
                    # early answer text (DFX-77).
                    accumulated, buffer, in_think, got_text = "", "", False, False
                    yield _sse("retract")
                    yield _sse("status", text="Finishing the remaining steps…")
                continue
            chunk, metadata = payload
            node = metadata.get("langgraph_node")

            if node == "tools":
                tool_name = getattr(chunk, "name", None) or ""
                if tool_name in CHECKLIST_TOOLS:
                    continue  # shown as the Plan, not as tool use (DFX-77)
                yield _sse("tool_call", tool_name=tool_name)
                yield _sse("status", text=f"Using {tool_name or 'tool'}…")
                continue

            # Emit tool_call events from AIMessage tool_calls before execution
            if node == "chat_node":
                for tc in getattr(chunk, "tool_calls", None) or []:
                    if tc.get("name") in CHECKLIST_TOOLS:
                        continue
                    yield _sse("tool_call", tool_name=tc.get("name", ""), tool_args=tc.get("args", {}))

            # Agent Skills: the skill_execution node's single final message
            # carries which skill ran in additional_kwargs (set in
            # langgraph_backend.skill_execution_node) — surface it once as
            # its own event before the token text, so the frontend can show
            # a "Using: <Skill Name>" indicator.
            if node == "skill_execution":
                meta = getattr(chunk, "additional_kwargs", None) or {}
                if meta.get("skill_id"):
                    # The node's finished message (it carries the skill's id).
                    if not skill_event_sent:
                        yield _sse(
                            "skill_selected",
                            skill_id=meta.get("skill_id"),
                            skill_name=meta.get("skill_name"),
                            confidence=meta.get("confidence"),
                            trigger=meta.get("trigger"),
                        )
                        skill_event_sent = True
                    # Its text already arrived token by token from the skill's
                    # own model call; sending it again doubled the answer (DFX-113).
                    if skill_streamed:
                        continue
                elif chunk.content:
                    skill_streamed = True

            if node not in ("chat_node", "skill_execution"):
                continue

            token = chunk.content or ""
            if not token:
                continue
            buffer += token

            while True:
                if in_think:
                    _, buffer, found = _split_on_tag(buffer, THINK_END)
                    if not found:
                        break
                    in_think = False
                    continue
                else:
                    pre, buffer, found = _split_on_tag(buffer, THINK_START)
                    if pre:
                        got_text = True
                        accumulated += pre
                        yield _sse("token", text=pre)
                    if found:
                        in_think = True
                        yield _sse("status", text="Thinking...")
                        continue
                    break

        pending = _pending_approval(thread_id)
        if pending:
            yield _sse("interrupt", **pending)
            return

        if not got_text or not accumulated.strip():
            fallback = "⚠️ The model didn't produce an answer. Try again."
            yield _sse("token", text=fallback)
            accumulated = fallback

        # The answer is complete: say so at once. A new chat's title (DFX-140)
        # takes a model call, so it follows as its own event; the sidebar
        # refreshes on "done" and again on "title" (DFX-139).
        existing = thread_title(thread_id)
        yield _sse("done", full_text=accumulated, title=existing)
        if not existing:
            # After "done" nothing may turn into an error message under a
            # finished answer: a failed title is logged and the chat keeps its
            # first-message title (DFX-140).
            try:
                title = maybe_generate_title(thread_id)
            except Exception:
                logging.getLogger(__name__).exception("Could not title chat %s", thread_id)
                title = None
            if title:
                yield _sse("title", title=title)

    except Exception as e:
        yield _sse("error", message=str(e))
    finally:
        # Keep Search chats current (DFX-109), also after an error, an
        # approval pause or a client disconnect: whatever was saved is found.
        try:
            index_thread_for_search(thread_id)
        except Exception:
            log.exception("Could not update the search index for chat %s", thread_id)


# ========== Chat ==========

class AttachmentIn(BaseModel):
    file_id: Optional[str] = None
    filename: Optional[str] = None


class ChatMessageIn(BaseModel):
    thread_id: str
    message: str = ""
    attachments: list[AttachmentIn] = []


def _resolve_attachments(items: list[AttachmentIn]) -> list[dict]:
    """Check each attachment is a document in Space and return it as
    stored on the message: {file_id, filename} with the current name."""
    if len(items) > MAX_ATTACHMENTS_PER_MESSAGE:
        raise HTTPException(400, f"Attach at most {MAX_ATTACHMENTS_PER_MESSAGE} files to one message.")
    resolved, seen = [], set()
    for item in items:
        doc = find_document(file_id=item.file_id, filename=item.filename)
        if doc is None:
            name = item.filename or item.file_id or "This file"
            raise HTTPException(400, f"'{name}' is no longer in Space. Remove it and attach it again.")
        if doc["file_id"] not in seen:
            seen.add(doc["file_id"])
            resolved.append({"file_id": doc["file_id"], "filename": doc["filename"]})
    return resolved


@app.post("/api/chat/stream")
def chat_stream(body: ChatMessageIn):
    files = _resolve_attachments(body.attachments)
    if not body.message.strip() and not files:
        raise HTTPException(400, "The message is empty.")
    kwargs = {"attachments": files} if files else {}
    # The chat list is a table now (DFX-13): new chats appear, active ones rise.
    # A chat id another user already has is refused (DFX-15).
    ensure_threads_backfilled()
    # A chat paused on an approval or a question must be answered first: a new
    # message would leave the paused tool call without a result, and every
    # later model call in the chat would fail (DFX-78 review).
    if body.thread_id and threads_backend.owns(body.thread_id) and _pending_approval(body.thread_id):
        raise HTTPException(409, "This conversation is waiting for your answer on the card above.")
    hint = body.message.strip() or (files[0]["filename"] if files else "")
    # Until the model's title arrives (DFX-140), a tidy one from the first message.
    if not threads_backend.touch(body.thread_id, titles.fallback_title(hint)):
        raise HTTPException(404, "Conversation not found.")
    set_source_thread([f["filename"] for f in files], body.thread_id)
    graph_input = {"messages": [HumanMessage(content=body.message, additional_kwargs=kwargs)]}
    return StreamingResponse(
        _stream_graph_events(graph_input, body.thread_id), media_type="text/event-stream"
    )


class ToolDecisionIn(BaseModel):
    action: str  # "approve" | "edit" | "skip"
    args: Optional[dict] = None
    always: bool = False  # "Always allow for this tool" → policy becomes auto


class ApproveIn(BaseModel):
    thread_id: str
    # Per-call decisions keyed by tool_call_id (preferred) …
    decisions: Optional[dict[str, ToolDecisionIn]] = None
    # … or one decision applied to every pending call (legacy single-call shape).
    action: Optional[str] = None
    args: Optional[dict] = None
    always: bool = False


def _clean_decision(action: Optional[str], args: Optional[dict], always: bool) -> dict:
    if action in ("approve", "edit"):
        d = {"action": action, "always": always}
        if action == "edit":
            d["args"] = args or {}
        return d
    return {"action": "skip"}


@app.post("/api/chat/approve")
def chat_approve(body: ApproveIn):
    _require_thread(body.thread_id)
    pending = _pending_approval(body.thread_id)
    if pending is None or pending.get("kind") != "approval":
        raise HTTPException(409, "This conversation has no tool call waiting for approval.")
    if body.decisions is not None:
        decision = {"decisions": {
            call_id: _clean_decision(d.action, d.args, d.always) for call_id, d in body.decisions.items()
        }}
    else:
        decision = _clean_decision(body.action, body.args, body.always)
    threads_backend.touch(body.thread_id)
    return StreamingResponse(
        _stream_graph_events(Command(resume=decision), body.thread_id),
        media_type="text/event-stream",
    )


# ========== Threads ==========

def _require_thread(thread_id: str) -> None:
    """404 unless the chat belongs to the current user (DFX-15). LangGraph's
    own tables are keyed by thread id only, so this is where they are scoped."""
    ensure_threads_backfilled()
    if not threads_backend.owns(thread_id):
        raise HTTPException(404, "Conversation not found.")


@app.get("/api/threads")
def threads_list():
    return retrieve_all_threads()


@app.get("/api/threads/search")
def threads_search(q: str = Query("", max_length=200), offset: int = Query(0, ge=0, le=100_000)):
    """Search chats (DFX-109): the current user's chats whose title or
    messages contain the words in `q`, 50 a page."""
    ensure_threads_backfilled()
    ensure_search_indexed()
    return threads_backend.search(q, offset)


@app.delete("/api/threads/{thread_id}")
def threads_delete(thread_id: str):
    _require_thread(thread_id)
    delete_thread(thread_id)
    return {"ok": True}


class AnswerItemIn(BaseModel):
    selected: list[str] = []
    other: Optional[str] = None


class AnswerIn(BaseModel):
    thread_id: str
    answers: Optional[list[AnswerItemIn]] = None
    skipped: bool = False


@app.post("/api/chat/answer")
def chat_answer(body: AnswerIn):
    """Answer the question card the chat is paused on (DFX-78), then carry on
    streaming like /api/chat/approve."""
    _require_thread(body.thread_id)
    pending = _pending_approval(body.thread_id)
    if pending is None or pending.get("kind") != "question":
        raise HTTPException(409, "This conversation has no question waiting for an answer.")
    try:
        result = ask_user.normalize_answers(
            pending["questions"], [a.model_dump() for a in body.answers] if body.answers is not None else None,
            skipped=body.skipped)
    except ValueError as e:
        raise HTTPException(400, str(e))
    threads_backend.touch(body.thread_id)
    return StreamingResponse(_stream_graph_events(Command(resume=result), body.thread_id),
                             media_type="text/event-stream")


@app.get("/api/threads/{thread_id}/messages")
def threads_messages(thread_id: str):
    _require_thread(thread_id)
    config = {"configurable": {"thread_id": thread_id}}
    state = chatbot.get_state(config)
    messages = state.values.get("messages", []) if state.values else []
    result = []
    for m in messages:
        if isinstance(m, HumanMessage):
            item = {"role": "user", "content": m.content or ""}
            files = attachments_of(m)
            if files:
                item["attachments"] = [{"file_id": f.get("file_id"), "filename": f["filename"]} for f in files]
            result.append(item)
        elif isinstance(m, ToolMessage) and m.name == ask_user.TOOL_NAME and isinstance(m.artifact, dict):
            # A question card that was answered (DFX-78): the question, then the answer.
            questions, answer = m.artifact.get("questions") or [], m.artifact.get("result") or {}
            if questions:
                result.append({"role": "assistant", "content": ask_user.question_markdown(questions)})
                result.append({"role": "user", "content": ask_user.answer_summary(questions, answer)})
        elif isinstance(m, AIMessage):
            content = m.content or ""
            if not content:
                continue
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            if content:
                item = {"role": "assistant", "content": content}
                # A skill's tool steps, saved on its answer (DFX-135). Chats saved
                # before that have none, and their answers simply show no steps.
                steps = (m.additional_kwargs or {}).get("skill_steps")
                if isinstance(steps, list) and steps:
                    item["steps"] = [s for s in steps if isinstance(s, dict)]
                result.append(item)
    return result


@app.get("/api/threads/{thread_id}/approval")
def threads_approval(thread_id: str):
    """Pending tool approval for a thread (so reopening a paused chat shows the card)."""
    _require_thread(thread_id)
    return _pending_approval(thread_id)


@app.post("/api/threads/{thread_id}/finalize-title")
def threads_finalize_title(thread_id: str):
    _require_thread(thread_id)
    title = maybe_generate_title(thread_id, force=True)
    return {"title": title}


# A markdown link to a generated file. The model sometimes wraps the URL in
# angle brackets — [text](</api/generated/x.docx>) — so allow those too.
_GENERATED_LINK_RE = re.compile(r"\[[^\]]+\]\(\s*<?(/api/generated/([^\s)>]+))>?\s*\)")


def _collect_generated_links(content, seen: set, out: list) -> None:
    for match in _GENERATED_LINK_RE.finditer(content if isinstance(content, str) else ""):
        url, fname = match.group(1), match.group(2)
        if url not in seen:
            seen.add(url)
            out.append({"filename": fname, "url": url})


@app.get("/api/threads/{thread_id}/activity")
def threads_activity(thread_id: str):
    """Derive activity (skills, tools, input/output files) from stored messages."""
    _require_thread(thread_id)
    config = {"configurable": {"thread_id": thread_id}}
    state = chatbot.get_state(config)
    messages = state.values.get("messages", []) if state.values else []

    skills, tools, input_files, output_files = [], [], [], []
    seen_skills, seen_tools, seen_in, seen_out = set(), set(), set(), set()

    for m in messages:
        if isinstance(m, HumanMessage):
            # Attached files (DFX-99), and [File: x] mentions in older messages
            mentioned = [a["filename"] for a in attachments_of(m)]
            mentioned += [x.strip() for x in re.findall(r"\[File:\s*([^\]]+)\]", m.content or "")]
            for fname in mentioned:
                if fname not in seen_in:
                    seen_in.add(fname)
                    input_files.append(fname)
            # Notes from the retired note-file endpoint (removed in DFX-13):
            # "📎 Uploaded 'x' to this conversation." in older chats.
            note_match = re.match(r"📎 Uploaded '(.+)' to this conversation\.", m.content or "")
            if note_match:
                fname = note_match.group(1)
                if fname not in seen_in:
                    seen_in.add(fname)
                    input_files.append(fname)
        elif isinstance(m, AIMessage):
            meta = getattr(m, "additional_kwargs", {}) or {}
            if meta.get("skill_name") and meta["skill_name"] not in seen_skills:
                seen_skills.add(meta["skill_name"])
                skills.append({"name": meta["skill_name"]})
            _collect_generated_links(m.content, seen_out, output_files)
        elif isinstance(m, ToolMessage):
            name = getattr(m, "name", "") or ""
            skipped = bool((m.additional_kwargs or {}).get("skipped"))
            # The generate_file result is the source of truth for what was
            # created — the model's reply may reformat or omit the link.
            if name == "generate_file" and not skipped:
                _collect_generated_links(m.content, seen_out, output_files)
            if name and name not in seen_tools:
                seen_tools.add(name)
                tools.append({"id": name, "name": name, "detail": "", "status": "skipped" if skipped else "used"})
            elif name and not skipped:
                # Ran at least once in this thread → show it as used.
                for t in tools:
                    if t["id"] == name:
                        t["status"] = "used"

    pending = _pending_approval(thread_id)
    for call in (pending or {}).get("tool_calls", []):
        name = call.get("tool_name") or ""
        if name and name not in seen_tools:
            seen_tools.add(name)
            tools.append({"id": name, "name": name, "detail": "", "status": "waiting"})

    return {
        "skills": skills,
        "tools": tools,
        "input_files": input_files,
        "output_files": output_files,
        # The assistant's checklist (DFX-77), so it survives reloads and chat switches.
        "todos": (state.values.get("todos") if state.values else None) or [],
    }



# ========== Tools & permissions (DFX-45) ==========

@app.get("/api/tools")
def tools_list(thread_id: Optional[str] = None):
    """Every tool with its policy (the Tools & permissions page), plus its
    category, where it runs, when it appears and whether it is available
    (DFX-75). With ?thread_id=, also whether each tool is active in that
    chat and why — a debug view."""
    if thread_id:
        _require_thread(thread_id)
        return tool_policy_backend.list_tools(tool_status_for_thread(thread_id))
    return tool_policy_backend.list_tools()


@app.get("/api/tools/events")
def tools_events(thread_id: Optional[str] = None, limit: int = 100):
    """The tool audit log (tool_events, DFX-75), newest first."""
    if thread_id:
        _require_thread(thread_id)
    return tool_audit.list_events(thread_id=thread_id, limit=limit)


class ToolPolicyIn(BaseModel):
    policy: str  # "auto" | "ask" | "never"


@app.put("/api/tools/{tool_name}/policy")
def tools_set_policy(tool_name: str, body: ToolPolicyIn):
    try:
        tool_policy_backend.set_policy(tool_name, body.policy)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return next(t for t in tool_policy_backend.list_tools() if t["name"] == tool_name)


@app.delete("/api/tools/{tool_name}/policy")
def tools_reset_policy(tool_name: str):
    if tool_name not in tool_policy_backend.TOOL_CATALOG:
        raise HTTPException(404, "Unknown tool")
    tool_policy_backend.reset_policy(tool_name)
    return next(t for t in tool_policy_backend.list_tools() if t["name"] == tool_name)


@app.get("/api/tools/decisions")
def tools_decisions(limit: int = 50, thread_id: Optional[str] = None):
    return tool_policy_backend.list_decisions(limit=min(max(limit, 1), 500), thread_id=thread_id)


# ========== Documents (Space) ==========

@app.get("/api/documents")
def documents_list():
    return list_documents()


# Multipart framing adds a little to the body beyond the file itself.
_MULTIPART_SLACK = 64 * 1024


def _too_large_detail() -> str:
    return f"The file is larger than the {max_upload_bytes() // (1024 * 1024)} MB upload limit."


@app.get("/api/limits")
def limits():
    """Upload limit, so the app can refuse a too-large file before sending it
    (DFX-104): the server's early 413 closes the connection mid-upload, which
    a proxy can turn into a bare 500."""
    return {"max_upload_bytes": max_upload_bytes(), "too_large_message": _too_large_detail()}


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    """Reject an oversized upload from its Content-Length before the body is
    read (DFX-11). documents_upload also counts bytes as it saves, for
    bodies sent without a Content-Length."""
    if request.method == "POST" and request.url.path == "/api/documents":
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > max_upload_bytes() + _MULTIPART_SLACK:
            return JSONResponse({"detail": _too_large_detail()}, status_code=413)
    return await call_next(request)


# Log any registry row a pre-DFX-11 traversal upload may have left behind.
audit_stored_paths()
# Index files that gave no text before Markdown/OCR conversion (DFX-106),
# in the background: OCR can take a few seconds per page.
threading.Thread(target=space_maintenance, daemon=True, name="space-maintenance").start()


@app.post("/api/documents")
def documents_upload(file: UploadFile = File(...)):
    # The client's file name is only a display name: it is sanitised and
    # type-checked before anything is written, and the file is stored under
    # a generated name inside UPLOAD_DIR (DFX-11).
    try:
        display_name, path = store_upload(file.filename or "", file.file)
    except UploadTooLarge:
        raise HTTPException(413, _too_large_detail())
    except ValueError as e:
        raise HTTPException(400, str(e))
    # Returns once the file is stored; reading and indexing it (OCR can take
    # minutes) runs in the background while the entry's status is
    # "indexing" — poll GET /api/files/{file_id}/status (DFX-117).
    try:
        doc = register_upload(display_name, path, background=True)
    except Exception as e:
        raise HTTPException(400, f"Couldn't read '{display_name}': {e}")
    # A file already in Space (same content) comes back as that entry (DFX-102).
    return _with_readable(doc)


def _with_readable(doc: dict) -> dict:
    """`readable` is known once indexing is done: false when no text was found."""
    if doc.get("status") in ("ready", "no_text"):
        return {**doc, "readable": doc["status"] == "ready"}
    return doc


@app.get("/api/files/{file_id}/status")
def files_status(file_id: str):
    """A Space file's status while it is being read: "indexing", then
    "ready" / "no_text", or "failed" with an error if it could not be read
    (it is then no longer in Space)."""
    doc = document_status(file_id)
    if doc is None:
        raise HTTPException(404, "This file is no longer in Space.")
    return _with_readable(doc)


@app.get("/api/documents/{filename}/download")
def documents_download(filename: str):
    path = get_document_path(filename)
    if path is None:
        raise HTTPException(404, "File not found")
    return FileResponse(path, filename=filename, headers=_NOSNIFF)


_NOSNIFF = {"X-Content-Type-Options": "nosniff"}

# Generated HTML may run its own scripts (charts etc.), but the `sandbox`
# directive gives it an opaque origin and connect-src/form-action 'none' cut
# it off from the network and the API, also when opened directly (DFX-12).
# frontend/e2e/fixtures/generated-html-csp.txt must match (tests check it).
GENERATED_HTML_CSP = (
    "sandbox allow-scripts; default-src 'none'; "
    "script-src 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://unpkg.com; "
    "style-src 'unsafe-inline' https:; img-src data: blob: https:; font-src data: https:; "
    "connect-src 'none'; form-action 'none'; base-uri 'none'"
)

# Types the file viewer may load inline (?inline=1), with the headers each is
# served under (DFX-72). Everything else is always an attachment.
_INLINE_TYPES = {
    ".pdf": ("application/pdf", {}),
    ".txt": ("text/plain; charset=utf-8", {"Content-Security-Policy": "sandbox; default-src 'none'"}),
    ".html": ("text/html; charset=utf-8", {"Content-Security-Policy": GENERATED_HTML_CSP}),
}


@app.get("/api/generated/{filename}")
def generated_download(filename: str, inline: bool = False):
    try:
        path = resolve_inside(storage.generated_dir(), filename)
    except FileNotFoundError:
        raise HTTPException(404, "Generated file not found")
    if not path.is_file():
        raise HTTPException(404, "Generated file not found")
    inline_type = _INLINE_TYPES.get(path.suffix.lower()) if inline else None
    if inline_type:
        media_type, extra = inline_type
        return FileResponse(path, filename=path.name, media_type=media_type, content_disposition_type="inline",
                            headers={**_NOSNIFF, **extra})
    # Downloads: HTML still carries its sandbox CSP in case a browser shows it.
    extra = {"Content-Security-Policy": GENERATED_HTML_CSP} if path.suffix.lower() == ".html" else {}
    return FileResponse(path, filename=path.name, headers={**_NOSNIFF, **extra})


# Pinned vis-network for knowledge-graph pages (DFX-12): served by the app,
# not an unpinned CDN. Static, so it can be cached for good.
_VIS_NETWORK_JS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib", "vis-9.1.2", "vis-network.min.js")


@app.get("/api/vendor/vis-network-9.1.2.min.js")
def vendor_vis_network():
    return FileResponse(_VIS_NETWORK_JS, media_type="application/javascript",
                        headers={**_NOSNIFF, "Cache-Control": "public, max-age=31536000, immutable"})


@app.get("/api/generated/{filename}/preview")
def generated_preview(filename: str):
    """Self-contained HTML preview of a generated DOCX/XLSX/PPTX/ZIP (DFX-68)."""
    try:
        path = resolve_inside(storage.generated_dir(), filename)
    except FileNotFoundError:
        raise HTTPException(404, "Generated file not found")
    if not path.is_file():
        raise HTTPException(404, "Generated file not found")
    if path.suffix.lower() not in file_preview.PREVIEWABLE:
        raise HTTPException(415, "No preview for this file type")
    headers = {"Content-Security-Policy": file_preview.PREVIEW_CSP, "X-Content-Type-Options": "nosniff"}
    try:
        body, status = file_preview.render_preview(path), 200
    except file_preview.PreviewError as e:
        body, status = file_preview.error_page(path.name, str(e)), 422
    return HTMLResponse(body, status_code=status, headers=headers)


# ---------- Viewing Space files (DFX-107) ----------

_TEXT_CSP = {"Content-Security-Policy": "sandbox; default-src 'none'"}
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
                ".gif": "image/gif", ".bmp": "image/bmp"}
# Uploaded types the viewer may load inline, with their headers. Everything
# else is served as an attachment. No HTML or SVG: neither can be uploaded.
_UPLOAD_INLINE_TYPES = {
    ".pdf": ("application/pdf", {}),
    **{ext: ("text/plain; charset=utf-8", _TEXT_CSP) for ext in (".txt", ".md", ".json", ".csv", ".tsv")},
    **{ext: (media, _TEXT_CSP) for ext, media in _IMAGE_TYPES.items()},
}


def _space_file(file_id: str):
    """(display name, stored path) of a Space document, or 404."""
    doc = find_document(file_id=file_id) if file_id else None
    path = get_document_path(doc["filename"]) if doc else None
    if path is None:
        raise HTTPException(404, "This file is no longer in Space.")
    return doc["filename"], path


@app.get("/api/files/{file_id}")
def files_get(file_id: str, inline: bool = False):
    """A Space file by its file_id: inline for the viewer (?inline=1) when
    its type is safe to show, otherwise as a download."""
    name, path = _space_file(file_id)
    inline_type = _UPLOAD_INLINE_TYPES.get(os.path.splitext(path)[1].lower()) if inline else None
    if inline_type:
        media_type, extra = inline_type
        return FileResponse(path, filename=name, media_type=media_type, content_disposition_type="inline",
                            headers={**_NOSNIFF, **extra})
    return FileResponse(path, filename=name, headers=_NOSNIFF)


@app.get("/api/files/{file_id}/preview")
def files_preview(file_id: str):
    """Script-free HTML preview of a DOCX/XLSX/PPTX in Space (as for generated files)."""
    name, path = _space_file(file_id)
    path = Path(path)
    if path.suffix.lower() not in file_preview.PREVIEWABLE:
        raise HTTPException(415, "No preview for this file type")
    headers = {"Content-Security-Policy": file_preview.PREVIEW_CSP, "X-Content-Type-Options": "nosniff"}
    try:
        body, status = file_preview.render_preview(path), 200
    except file_preview.PreviewError as e:
        body, status = file_preview.error_page(name, str(e)), 422
    return HTMLResponse(body, status_code=status, headers=headers)


@app.get("/api/files/{file_id}/text")
def files_text(file_id: str):
    """The file's extracted Markdown (DFX-106), for types the browser can't show."""
    _, path = _space_file(file_id)
    try:
        text = extract_backend.markdown_for(path)
    except Exception as e:
        raise HTTPException(422, f"Couldn't read this file: {e}")
    return Response(text or "(No text could be read from this file.)", media_type="text/plain; charset=utf-8",
                    headers={"X-Content-Type-Options": "nosniff", **_TEXT_CSP})


@app.delete("/api/documents/{filename}")
def documents_delete(filename: str):
    remove_document(filename)
    return {"ok": True}


@app.delete("/api/documents")
def documents_clear():
    clear_all_documents()
    return {"ok": True}


# ========== Knowledge Graph ==========

@app.get("/api/kg-config")
def kg_config():
    return {"configured": is_neo4j_configured()}


@app.get("/api/kg")
def kg_list():
    return {"filenames": sorted(list_kg_filenames())}


@app.get("/api/kg/{filename}")
def kg_get(filename: str):
    result = get_kg_for_file(filename)
    if result is None:
        raise HTTPException(404, "No graph found for this file")
    return result


@app.delete("/api/kg/{filename}")
def kg_delete(filename: str):
    delete_kg_for_file(filename)
    return {"ok": True}


@app.post("/api/kg/{filename}/build")
def kg_build(filename: str):
    """Runs the (blocking, potentially slow — many chunks, one LLM call
    each) build in a background thread and streams progress over SSE."""
    if get_document_path(filename) is None:
        raise HTTPException(404, "File not found in Space")
    q: "queue.Queue" = queue.Queue()

    def worker():
        def progress_cb(done, total):
            q.put({"type": "progress", "done": done, "total": total})

        try:
            stats = build_knowledge_graph_for_file(filename, progress_callback=progress_cb)
            # html can be large and the frontend re-fetches it via GET
            # /api/kg/{filename} when it actually opens the viewer.
            stats_light = {k: v for k, v in stats.items() if k != "html"}
            q.put({"type": "done", "stats": stats_light})
        except Exception as e:
            q.put({"type": "error", "message": str(e)})
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen():
        while True:
            item = q.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


# ========== Agent Skills ==========
#
# Skills are routed inside the LangGraph graph (skill_router_node, which
# calls skill_routing.route: intent → hybrid search → decision, DFX-41), not
# from here. This section is the Skill Library / Builder / Testing
# Playground surface, plus the routing log.

@app.get("/api/skills/routing-log")
def skills_routing_log(limit: int = Query(50, ge=1, le=500)):
    """The current user's latest skill routing decisions: intent, top
    candidates with keyword/semantic/fused scores, choice and reason."""
    return skill_routing.recent_decisions(limit)


@app.get("/api/skills")
def skills_list(category: Optional[str] = None, status: Optional[str] = None, source: Optional[str] = None):
    return skills_backend.list_skills(category=category, status=status, source=source)


class SkillCreateIn(BaseModel):
    name: str
    description: str
    category: str
    instructions: str
    tools: list[str] = []
    knowledge_sources: list[str] = []
    example_prompts: list[str] = []
    input_requirements: str = ""
    output_format: str = ""


@app.post("/api/skills")
def skills_create(body: SkillCreateIn):
    try:
        return skills_backend.create_skill(**body.model_dump())
    except (ValueError, ValidationError) as e:
        raise HTTPException(400, str(e))


@app.get("/api/skills/{skill_id}")
def skills_get(skill_id: str):
    skill = skills_backend.get_skill(skill_id)
    if skill is None:
        raise HTTPException(404, "Skill not found")
    return skill


class SkillContentIn(BaseModel):
    content: str  # full raw SKILL.md text, as edited in the Skill Editor


@app.put("/api/skills/{skill_id}")
def skills_update(skill_id: str, body: SkillContentIn):
    try:
        return skills_backend.update_skill_content(skill_id, body.content)
    except (ValueError, ValidationError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/skills/{skill_id}/publish")
def skills_publish(skill_id: str):
    try:
        return skills_backend.publish_skill(skill_id)
    except (ValueError, ValidationError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/skills/{skill_id}/disable")
def skills_disable(skill_id: str):
    try:
        return skills_backend.disable_skill(skill_id)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/skills/{skill_id}/enable")
def skills_enable(skill_id: str):
    try:
        return skills_backend.enable_skill(skill_id)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/skills/{skill_id}/rollback/{version_number}")
def skills_rollback(skill_id: str, version_number: int):
    try:
        return skills_backend.rollback_skill(skill_id, version_number)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/skills/{skill_id}")
def skills_delete(skill_id: str):
    try:
        skills_backend.delete_skill(skill_id)
        return {"ok": True}
    except PermissionError as e:
        raise HTTPException(403, str(e))


class SkillTestIn(BaseModel):
    message: str


@app.post("/api/skills/{skill_id}/test")
def skills_test(skill_id: str, body: SkillTestIn):
    """Sandboxed execution for the Skill Builder's Testing Playground — runs
    the skill in isolation (its own thread_id namespace) without touching
    chatbot.db's real conversation state."""
    def gen():
        result = skills_backend.execute_skill(skill_id, body.message, thread_id=f"skill-test-{skill_id}")
        yield _sse("token", text=result["content"])
        yield _sse("done", full_text=result["content"], title=None, success=result["success"], error=result["error"])

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/skills/{skill_id}/executions")
def skills_executions(skill_id: str, limit: int = 20):
    return skills_backend.get_skill_executions(skill_id, limit=limit)


@app.get("/api/health")
def health():
    return {"ok": True}


# ========== Serve the built React frontend (single-origin mode) ==========
#
# Only mounts if frontend/dist exists (i.e. you ran `npm run build`). Lets
# both the app and the API be reachable through ONE port — the setup this
# needs for an ngrok/Cloudflare Tunnel, or any single-service deployment.
# During `npm run dev` (Vite on :5173 with its own proxy) this block simply
# does nothing — it's harmless to leave in for local dev too.
_frontend_dist = os.path.join(os.path.dirname(__file__), "frontend", "dist")
if os.path.isdir(_frontend_dist):
    app.mount("/", StaticFiles(directory=_frontend_dist, html=True), name="frontend")