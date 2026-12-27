"""To-do list tools (DFX-77): the assistant plans multi-step work as a
checklist and ticks it off, so the user sees what's done and what's left.

The list lives in the chat's graph state (`todos`). The chat graph's tool
step applies these calls itself (they change state, so they never run as
plain functions); this module holds the schemas the model sees, the rules
for a valid list, and the text the model gets back.

No side effects at import.
"""
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError

WRITE, UPDATE, READ = "todo_write", "todo_update", "todo_read"
TOOL_NAMES = (WRITE, UPDATE, READ)
STATUSES = ("pending", "in_progress", "done", "blocked")
OPEN = ("pending", "in_progress")
MAX_ITEMS = 20
MAX_TITLE_CHARS = 120
MAX_NOTE_CHARS = 300

Status = Literal["pending", "in_progress", "done", "blocked"]


class Item(BaseModel):
    id: str = Field(description="A short id, e.g. '1', '2'.", min_length=1, max_length=12)
    title: str = Field(description="The step, a few words.", min_length=1, max_length=MAX_TITLE_CHARS)
    status: Status = Field(default="pending")
    note: str = Field(default="", description="Why it's blocked, or a short result.", max_length=MAX_NOTE_CHARS)


class WriteInput(BaseModel):
    items: list[Item] = Field(description="The whole plan, in order (replaces the current list).",
                              min_length=1, max_length=MAX_ITEMS)


class UpdateInput(BaseModel):
    id: str = Field(description="The id of the item to change.")
    status: Status = Field(description="The item's new status.")
    note: Optional[str] = Field(default=None, description="Required when blocked: why.", max_length=MAX_NOTE_CHARS)


def _graph_only(name: str):
    raise RuntimeError(f"{name} can only be used in a chat.")


@tool(WRITE, args_schema=WriteInput)
def todo_write(items: list) -> str:
    """Write your plan for a multi-step task as a checklist the user can see
    (replaces the current list). Use it for tasks with 3 or more distinct
    steps, before you start; not for simple questions. Mark one item
    in_progress at a time."""
    _graph_only(WRITE)


@tool(UPDATE, args_schema=UpdateInput)
def todo_update(id: str, status: str, note: Optional[str] = None) -> str:
    """Change one checklist item's status as you work: in_progress when you
    start it, done when it's finished, blocked (with a note saying why) if it
    can't be done."""
    _graph_only(UPDATE)


@tool(READ)
def todo_read() -> str:
    """Read the current checklist."""
    _graph_only(READ)


def _first_error(e: ValidationError) -> str:
    first = e.errors()[0]
    where = ".".join(str(p) for p in first.get("loc", ()))
    return f"{where}: {first.get('msg')}"


def apply_write(args: dict) -> list[dict]:
    """The new list from a todo_write call; ValueError with a reason."""
    try:
        parsed = WriteInput.model_validate(args or {})
    except ValidationError as e:
        raise ValueError(_first_error(e)) from None
    items = [i.model_dump() for i in parsed.items]
    ids = [i["id"] for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("item ids must be different")
    if sum(i["status"] == "in_progress" for i in items) > 1:
        raise ValueError("only one item can be in_progress at a time")
    _check_blocked_notes(items)
    return items


def apply_update(todos: list[dict], args: dict) -> list[dict]:
    """The list after a todo_update call; ValueError with a reason."""
    try:
        parsed = UpdateInput.model_validate(args or {})
    except ValidationError as e:
        raise ValueError(_first_error(e)) from None
    if not todos:
        raise ValueError("there is no checklist yet; write one with todo_write first")
    if parsed.id not in {t["id"] for t in todos}:
        raise ValueError(f"no item with id {parsed.id!r}")
    out = []
    for t in todos:
        t = dict(t)
        if t["id"] == parsed.id:
            t["status"] = parsed.status
            if parsed.note is not None:
                t["note"] = parsed.note.strip()
        elif parsed.status == "in_progress" and t["status"] == "in_progress":
            t["status"] = "pending"  # one at a time: the previous one goes back to pending
        out.append(t)
    _check_blocked_notes(out)
    return out


def _check_blocked_notes(items: list[dict]) -> None:
    for i in items:
        if i["status"] == "blocked" and not i.get("note", "").strip():
            raise ValueError(f"item {i['id']!r} is blocked: add a note saying why")


def open_items(todos: Optional[list[dict]]) -> list[dict]:
    return [t for t in (todos or []) if t.get("status") in OPEN]


def render(todos: Optional[list[dict]]) -> str:
    """The checklist as the model reads it back."""
    if not todos:
        return "The checklist is empty."
    marks = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]", "blocked": "[!]"}
    lines = [f"{marks.get(t['status'], '[ ]')} {t['id']}. {t['title']}"
             + (f" — {t['note']}" if t.get("note") else "") for t in todos]
    left = len(open_items(todos))
    lines.append(f"{left} item(s) still open." if left else "Every item is done or blocked.")
    return "\n".join(lines)


def reminder(todos: list[dict]) -> str:
    """Sent with the next model call when it tried to finish with open items."""
    items = "; ".join(f"{t['id']}. {t['title']}" for t in open_items(todos))
    return ("Your checklist still has open items: " + items + ". Carry on and finish them, updating each with "
            "todo_update as you go. If an item can't be done, or needs something from the user (missing "
            "material, a decision, a step they declined), don't work around it: mark it blocked with a note "
            "saying what's needed. Don't give your final answer until every item is done or blocked.")
