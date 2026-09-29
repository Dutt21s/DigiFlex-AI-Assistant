import sqlite3
import json
import uuid
from datetime import datetime, timezone
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, create_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool

from shared_backend import llm, title_llm, search_tool, retrieve_documents

TASKS_DB_PATH = "chatbot.db"


def _get_conn():
    conn = sqlite3.connect(TASKS_DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            name TEXT PRIMARY KEY,
            summary TEXT NOT NULL,
            instructions TEXT NOT NULL,
            schema_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    return conn


# ========== Step 1: distill a conversation into reusable instructions ==========

def distill_task_instructions(transcript: str) -> str:
    prompt = [
        SystemMessage(content=(
            "You are helping turn a finished conversation into a reusable task "
            "template for an AI assistant. Read the conversation below and write "
            "clear, general instructions describing WHAT the assistant should do "
            "and HOW (what steps, tools, or output format to use), based on the "
            "pattern in this conversation.\n\n"
            "Critical: identify every specific, one-off detail from THIS "
            "conversation — team or entity names, dates or date ranges, "
            "quarters, locations, numbers, or any other concrete value the "
            "user supplied — and do NOT bake those into the instructions. "
            "Future runs will supply different values for exactly these kinds "
            "of details via new user input, so phrase the instructions "
            "generically around them (e.g. 'find the schedule for the team "
            "and time period the user specifies', not 'find India's schedule "
            "for October to December 2026'). If the user gave a relative "
            "timeframe like 'this year' or 'next quarter', treat that as "
            "something to re-derive fresh each run from the current date, "
            "not a fixed value either.\n\n"
            "Write it as a direct instruction to the assistant, 3 to 8 "
            "sentences."
        )),
        HumanMessage(content=transcript),
    ]
    result = llm.invoke(prompt)
    return result.content.strip()


def generate_task_summary(instructions: str) -> str:
    prompt = [
        SystemMessage(content=(
            "Summarize this task's purpose in one short sentence (under 12 "
            "words), for a task picker menu. Reply with only the sentence."
        )),
        HumanMessage(content=instructions),
    ]
    result = title_llm.invoke(prompt)
    return result.content.strip().strip('"').strip("'")


# ========== Step 2: infer a schema from the final accepted message ==========

class InferredField(BaseModel):
    name: str = Field(description="Field name, snake_case, no spaces")
    type: Literal["string", "integer", "number", "boolean"]
    description: str = Field(description="What this field represents")


class InferredSchema(BaseModel):
    is_list: bool = Field(description=(
        "True if the output is naturally a list of repeated records (e.g. a "
        "table of rows). False if it's a single set of fields."
    ))
    fields: List[InferredField] = Field(description=(
        "The per-record fields — the table's columns if is_list is true, or "
        "the single record's fields if is_list is false."
    ))
    extra_fields: List[InferredField] = Field(default_factory=list, description=(
        "Additional fields that describe the response as a WHOLE, not any "
        "one record — e.g. a summary, key takeaways, or next-step "
        "suggestions that appear once, separate from a table of rows. Leave "
        "empty if the response is purely one table or one flat record with "
        "nothing extra."
    ))


def _default_schema() -> dict:
    return {
        "is_list": False,
        "fields": [
            {"_id": str(uuid.uuid4())[:8], "name": "answer", "type": "string", "description": "The full answer"}
        ],
        "extra_fields": [],
    }


def infer_schema_from_message(content: str) -> dict:
    prompt_text = (
        "Analyze this AI response and infer a structured schema that captures "
        "its key data fields. Return actual field definitions that describe "
        "THIS response's content — do not return a JSON Schema description of "
        "your own output format. If the response has both a repeated table "
        "and separate narrative content (like a summary or next steps), put "
        "the table's columns in 'fields' and the narrative parts in "
        f"'extra_fields'.\n\nResponse to analyze:\n\n{content}"
    )

    for method in ("json_schema", "function_calling"):
        try:
            structured_llm = title_llm.with_structured_output(InferredSchema, method=method)
            result = structured_llm.invoke(prompt_text)
            schema_def = result.model_dump()
            if not schema_def.get("fields"):
                continue
            for f in schema_def["fields"]:
                f["_id"] = str(uuid.uuid4())[:8]
            for f in schema_def.get("extra_fields", []):
                f["_id"] = str(uuid.uuid4())[:8]
            return schema_def
        except Exception:
            continue

    return _default_schema()


# ========== Task storage ==========

def save_task(name: str, summary: str, instructions: str, schema_def: dict):
    conn = _get_conn()
    conn.execute(
        "INSERT OR REPLACE INTO tasks (name, summary, instructions, schema_json, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (name, summary, instructions, json.dumps(schema_def), datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    conn.close()


def update_task(original_name: str, new_name: str, summary: str, instructions: str, schema_def: dict):
    existing = get_task(original_name)
    created_at = existing['created_at'] if existing else datetime.now(timezone.utc).isoformat()

    conn = _get_conn()
    if new_name != original_name:
        conn.execute("DELETE FROM tasks WHERE name = ?", (original_name,))
    conn.execute(
        "INSERT OR REPLACE INTO tasks (name, summary, instructions, schema_json, created_at) VALUES (?, ?, ?, ?, ?)",
        (new_name, summary, instructions, json.dumps(schema_def), created_at),
    )
    conn.commit()
    conn.close()


def list_tasks() -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT name, summary, instructions, schema_json, created_at FROM tasks ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [
        {"name": r[0], "summary": r[1], "instructions": r[2], "schema": json.loads(r[3]), "created_at": r[4]}
        for r in rows
    ]


def get_task(name: str) -> Optional[dict]:
    conn = _get_conn()
    row = conn.execute(
        "SELECT name, summary, instructions, schema_json, created_at FROM tasks WHERE name = ?", (name,)
    ).fetchone()
    conn.close()
    if not row:
        return None
    schema = json.loads(row[3])
    schema.setdefault("extra_fields", [])  # backward compatibility with tasks saved before this field existed
    return {"name": row[0], "summary": row[1], "instructions": row[2], "schema": schema, "created_at": row[4]}


def delete_task(name: str):
    conn = _get_conn()
    conn.execute("DELETE FROM tasks WHERE name = ?", (name,))
    conn.commit()
    conn.close()


def tasks_summary_for_prompt() -> str:
    tasks = list_tasks()
    if not tasks:
        return "No saved tasks yet."
    return "\n".join(f"- {t['name']}: {t['summary']}" for t in tasks)


# ========== Dynamic schema -> Pydantic model, and rendering ==========

_TYPE_MAP = {"string": str, "integer": int, "number": float, "boolean": bool}


def _build_pydantic_model(schema_def: dict):
    record_field_defs = {}
    for f in schema_def["fields"]:
        py_type = _TYPE_MAP.get(f["type"], str)
        record_field_defs[f["name"]] = (py_type, Field(description=f.get("description", "")))

    extra_field_defs = {}
    for f in schema_def.get("extra_fields", []):
        py_type = _TYPE_MAP.get(f["type"], str)
        extra_field_defs[f["name"]] = (py_type, Field(description=f.get("description", "")))

    if schema_def.get("is_list"):
        RecordModel = create_model("TaskRecord", **record_field_defs)
        top_defs = {"items": (List[RecordModel], Field(description="List of result records"))}
        top_defs.update(extra_field_defs)
        return create_model("TaskResult", **top_defs)
    else:
        record_field_defs.update(extra_field_defs)
        return create_model("TaskRecord", **record_field_defs)


def _render_structured_as_markdown(result, schema_def) -> str:
    field_names = [f["name"] for f in schema_def["fields"]]
    extra_fields = schema_def.get("extra_fields", [])
    parts = []

    if schema_def.get("is_list"):
        items = result.items
        if not items:
            parts.append("_No results._")
        else:
            header = "| " + " | ".join(field_names) + " |"
            separator = "| " + " | ".join(["---"] * len(field_names)) + " |"
            rows = ["| " + " | ".join(str(getattr(item, fn, "")) for fn in field_names) + " |" for item in items]
            parts.append("\n".join([header, separator] + rows))
    else:
        lines = [f"**{fn}**: {getattr(result, fn, '')}" for fn in field_names]
        parts.append("\n\n".join(lines))

    for f in extra_fields:
        fn = f["name"]
        value = getattr(result, fn, None)
        if value:
            label = fn.replace("_", " ").title()
            parts.append(f"**{label}**\n\n{value}")

    return "\n\n".join(parts)


# ========== Task execution: a private, auto-approved mini tool-loop ==========

_TASK_TOOLS = [search_tool, retrieve_documents]
_TASK_TOOL_MAP = {t.name: t for t in _TASK_TOOLS}
_task_llm_with_tools = llm.bind_tools(_TASK_TOOLS)

MAX_TASK_STEPS = 6


def _structure_final_text(final_text: str, task_schema: dict) -> str:
    schema_model = _build_pydantic_model(task_schema)
    for method in ("json_schema", "function_calling"):
        try:
            structured_llm = llm.with_structured_output(schema_model, method=method)
            structured_result = structured_llm.invoke(
                f"Format the following information according to the schema:\n\n{final_text}"
            )
            return _render_structured_as_markdown(structured_result, task_schema)
        except Exception:
            continue
    return final_text


def execute_task(task_name: str, user_input: str) -> str:
    task = get_task(task_name)
    if task is None:
        available = ", ".join(t["name"] for t in list_tasks()) or "none"
        return f"No saved task named '{task_name}' found. Available tasks: {available}."

    messages = [
        SystemMessage(content=task["instructions"]),
        HumanMessage(content=user_input),
    ]

    for _ in range(MAX_TASK_STEPS):
        response = _task_llm_with_tools.invoke(messages)
        messages.append(response)
        if not getattr(response, "tool_calls", None):
            break
        for tool_call in response.tool_calls:
            tool_fn = _TASK_TOOL_MAP.get(tool_call["name"])
            if tool_fn is None:
                result_text = f"Unknown tool requested: {tool_call['name']}"
            else:
                try:
                    result_text = str(tool_fn.invoke(tool_call["args"]))
                except Exception as e:
                    result_text = f"Tool error: {e}"
            messages.append(ToolMessage(content=result_text, tool_call_id=tool_call["id"]))

    final_message = messages[-1]
    final_text = final_message.content if isinstance(final_message, AIMessage) else ""
    if not final_text:
        return "The task didn't produce a final answer — it may need more steps than allowed, or clearer input."

    return _structure_final_text(final_text, task["schema"])


@tool
def run_task(task_name: str, user_input: str) -> str:
    """Run a previously saved task template by its exact name, passing new
    input for it to act on. Use this when the user's request matches one of
    the saved tasks listed in the system prompt, or when their message
    explicitly references a task as #task-name — treat that as a direct
    instruction to run that exact task."""
    return execute_task(task_name, user_input)