"""
Per-tool approval policies (DFX-45) and the approval decision log.

Every tool the assistant can call has a policy for the current user:

    auto   — runs without asking
    ask    — the graph pauses in human_review and the user approves / edits / skips
    never  — the tool is not offered to the model at all

When a user has not chosen a policy, the default comes from the tool's risk
class: read-only tools are `auto`; write and destructive tools are `ask`.

Policies are stored per user in a workspace: the request context (DFX-15),
which is one default user until sign-in exists.

Every decision (auto-run, approve, edit, skip, blocked) is written to
tool_approval_decisions so the Phase 7 audit log has history to show.
"""
import json
import sqlite3
from datetime import datetime, timezone
from typing import Optional

import db
import request_context


POLICIES = ("auto", "ask", "never")
RISK_CLASSES = ("read", "write", "destructive")
DEFAULT_POLICY_BY_RISK = {"read": "auto", "write": "ask", "destructive": "ask"}

# Catalog of every tool the platform exposes, with its risk class. A tool not
# listed here is treated as destructive (so it defaults to `ask`) — new tools
# are safe-by-default until someone classifies them.
TOOL_CATALOG: dict[str, dict] = {
    "web_search": {
        "label": "Web search",
        "description": "Searches the web for current information.",
        "risk": "read",
    },
    "retrieve_documents": {
        "label": "Search your files",
        "description": "Looks up passages in documents you've uploaded to Space.",
        "risk": "read",
    },
    "analyze_data": {
        "label": "Analyze data",
        "description": "Runs read-only analysis over uploaded spreadsheets (used by skills).",
        "risk": "read",
    },
    "generate_file": {
        "label": "Create files",
        "description": "Creates a downloadable file (PDF, DOCX, XLSX, PPTX, …) on the server.",
        "risk": "write",
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_conn():
    return db.connect()


def risk_of(tool_name: str) -> str:
    return TOOL_CATALOG.get(tool_name, {}).get("risk", "destructive")


def default_policy(tool_name: str) -> str:
    return DEFAULT_POLICY_BY_RISK[risk_of(tool_name)]


def _owner() -> tuple[str, str]:
    ctx = request_context.current()
    return ctx.workspace_id, ctx.user_id


OWNER = "workspace_id = ? AND user_id = ?"


def get_policy(tool_name: str) -> str:
    conn = _get_conn()
    row = conn.execute(
        f"SELECT policy FROM tool_policies WHERE {OWNER} AND tool_name = ?", (*_owner(), tool_name)
    ).fetchone()
    conn.close()
    return row[0] if row else default_policy(tool_name)


def get_policies() -> dict[str, str]:
    """Effective policy for every catalog tool (stored choice or risk default)."""
    conn = _get_conn()
    stored = dict(conn.execute(f"SELECT tool_name, policy FROM tool_policies WHERE {OWNER}", _owner()).fetchall())
    conn.close()
    names = set(TOOL_CATALOG) | set(stored)
    return {name: stored.get(name, default_policy(name)) for name in names}


def set_policy(tool_name: str, policy: str) -> str:
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy '{policy}'. Use one of: {', '.join(POLICIES)}.")
    if tool_name not in TOOL_CATALOG:
        raise ValueError(f"Unknown tool '{tool_name}'.")
    conn = _get_conn()
    conn.execute(
        "INSERT INTO tool_policies (workspace_id, user_id, tool_name, policy, updated_at) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(workspace_id, user_id, tool_name) DO UPDATE SET policy = excluded.policy, updated_at = excluded.updated_at",
        (*_owner(), tool_name, policy, _now()),
    )
    conn.commit()
    conn.close()
    return policy


def reset_policy(tool_name: str) -> str:
    conn = _get_conn()
    conn.execute(f"DELETE FROM tool_policies WHERE {OWNER} AND tool_name = ?", (*_owner(), tool_name))
    conn.commit()
    conn.close()
    return default_policy(tool_name)


def list_tools() -> list[dict]:
    """Catalog + effective policy, for the Tools & permissions page."""
    policies = get_policies()
    out = []
    for name, meta in TOOL_CATALOG.items():
        policy = policies[name]
        out.append({
            "name": name,
            "label": meta["label"],
            "description": meta["description"],
            "risk": meta["risk"],
            "policy": policy,
            "default_policy": default_policy(name),
            "is_default": policy == default_policy(name),
        })
    return out


def allowed_tools(tools: list) -> list:
    """Drops `never` tools so they are never bound to the model."""
    policies = get_policies()
    return [t for t in tools if policies.get(t.name, default_policy(t.name)) != "never"]


def auto_tools(tools: list) -> tuple[list, list]:
    """(tools that may run without asking, the names of the rest). For runs
    that can't pause for approval, such as a skill's tool loop (DFX-26):
    `ask` tools would otherwise run unapproved there."""
    policies = get_policies()
    ok, held = [], []
    for t in tools:
        (ok if policies.get(t.name, default_policy(t.name)) == "auto" else held).append(t)
    return ok, [t.name for t in held]


def record_decision(
    tool_name: str,
    decision: str,
    policy: str,
    *,
    thread_id: str = "",
    tool_call_id: str = "",
    args: Optional[dict] = None,
) -> None:
    """decision ∈ auto | approve | approve_always | edit | skip | blocked."""
    conn = _get_conn()
    conn.execute(
        "INSERT INTO tool_approval_decisions "
        "(workspace_id, user_id, thread_id, tool_name, tool_call_id, decision, policy, args_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (*_owner(), thread_id, tool_name, tool_call_id, decision, policy,
         json.dumps(args or {}, default=str), _now()),
    )
    conn.commit()
    conn.close()


def list_decisions(limit: int = 50, thread_id: Optional[str] = None) -> list[dict]:
    conn = _get_conn()
    conn.row_factory = sqlite3.Row
    if thread_id:
        rows = conn.execute(
            f"SELECT * FROM tool_approval_decisions WHERE {OWNER} AND thread_id = ? ORDER BY id DESC LIMIT ?",
            (*_owner(), thread_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            f"SELECT * FROM tool_approval_decisions WHERE {OWNER} ORDER BY id DESC LIMIT ?",
            (*_owner(), limit),
        ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["args"] = json.loads(d.pop("args_json") or "{}")
        out.append(d)
    return out
