"""
Per-tool approval policies (DFX-45) and the approval decision log.

Every tool the assistant can call has a policy for the current user:

    auto   — runs without asking
    ask    — the graph pauses in human_review and the user approves / edits / skips
    never  — the tool is not offered to the model at all

When a user has not chosen a policy, the default comes from the tool's risk
class: read-only tools are `auto`; write and destructive tools are `ask`.

Policies are stored per user. There is no auth yet, so everything runs as
DEFAULT_USER_ID; the `user_id` column (and the `workspace_id` reserved below)
is where per-user / per-workspace scoping plugs in later.

Every decision (auto-run, approve, edit, skip, blocked) is written to
tool_approval_decisions so the Phase 7 audit log has history to show.
"""
import json
import sqlite3
from datetime import datetime, timezone
from typing import Optional

TOOL_POLICY_DB_PATH = "chatbot.db"
DEFAULT_USER_ID = "local-user"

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
    "run_task": {
        "label": "Run saved task",
        "description": "Runs one of your saved task templates.",
        "risk": "write",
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
    conn = sqlite3.connect(TOOL_POLICY_DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tool_policies (
            user_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            policy TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, tool_name)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tool_approval_decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            thread_id TEXT,
            tool_name TEXT NOT NULL,
            tool_call_id TEXT,
            decision TEXT NOT NULL,
            policy TEXT NOT NULL,
            args_json TEXT,
            created_at TEXT NOT NULL
        )
    """)
    return conn


def risk_of(tool_name: str) -> str:
    return TOOL_CATALOG.get(tool_name, {}).get("risk", "destructive")


def default_policy(tool_name: str) -> str:
    return DEFAULT_POLICY_BY_RISK[risk_of(tool_name)]


def get_policy(tool_name: str, user_id: str = DEFAULT_USER_ID) -> str:
    conn = _get_conn()
    row = conn.execute(
        "SELECT policy FROM tool_policies WHERE user_id = ? AND tool_name = ?",
        (user_id, tool_name),
    ).fetchone()
    conn.close()
    return row[0] if row else default_policy(tool_name)


def get_policies(user_id: str = DEFAULT_USER_ID) -> dict[str, str]:
    """Effective policy for every catalog tool (stored choice or risk default)."""
    conn = _get_conn()
    stored = dict(conn.execute(
        "SELECT tool_name, policy FROM tool_policies WHERE user_id = ?", (user_id,)
    ).fetchall())
    conn.close()
    names = set(TOOL_CATALOG) | set(stored)
    return {name: stored.get(name, default_policy(name)) for name in names}


def set_policy(tool_name: str, policy: str, user_id: str = DEFAULT_USER_ID) -> str:
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy '{policy}'. Use one of: {', '.join(POLICIES)}.")
    if tool_name not in TOOL_CATALOG:
        raise ValueError(f"Unknown tool '{tool_name}'.")
    conn = _get_conn()
    conn.execute(
        "INSERT INTO tool_policies (user_id, tool_name, policy, updated_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(user_id, tool_name) DO UPDATE SET policy = excluded.policy, updated_at = excluded.updated_at",
        (user_id, tool_name, policy, _now()),
    )
    conn.commit()
    conn.close()
    return policy


def reset_policy(tool_name: str, user_id: str = DEFAULT_USER_ID) -> str:
    conn = _get_conn()
    conn.execute("DELETE FROM tool_policies WHERE user_id = ? AND tool_name = ?", (user_id, tool_name))
    conn.commit()
    conn.close()
    return default_policy(tool_name)


def list_tools(user_id: str = DEFAULT_USER_ID) -> list[dict]:
    """Catalog + effective policy, for the Tools & permissions page."""
    policies = get_policies(user_id)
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


def allowed_tools(tools: list, user_id: str = DEFAULT_USER_ID) -> list:
    """Drops `never` tools so they are never bound to the model."""
    policies = get_policies(user_id)
    return [t for t in tools if policies.get(t.name, default_policy(t.name)) != "never"]


def record_decision(
    tool_name: str,
    decision: str,
    policy: str,
    *,
    thread_id: str = "",
    tool_call_id: str = "",
    args: Optional[dict] = None,
    user_id: str = DEFAULT_USER_ID,
) -> None:
    """decision ∈ auto | approve | approve_always | edit | skip | blocked."""
    conn = _get_conn()
    conn.execute(
        "INSERT INTO tool_approval_decisions "
        "(user_id, thread_id, tool_name, tool_call_id, decision, policy, args_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (user_id, thread_id, tool_name, tool_call_id, decision, policy,
         json.dumps(args or {}, default=str), _now()),
    )
    conn.commit()
    conn.close()


def list_decisions(limit: int = 50, user_id: str = DEFAULT_USER_ID, thread_id: Optional[str] = None) -> list[dict]:
    conn = _get_conn()
    conn.row_factory = sqlite3.Row
    if thread_id:
        rows = conn.execute(
            "SELECT * FROM tool_approval_decisions WHERE user_id = ? AND thread_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, thread_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM tool_approval_decisions WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["args"] = json.loads(d.pop("args_json") or "{}")
        out.append(d)
    return out
