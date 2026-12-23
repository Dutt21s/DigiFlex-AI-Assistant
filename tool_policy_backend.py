"""
Per-tool approval policies (DFX-45) and the approval decision log.

Every tool the assistant can call has a policy for the current user:

    auto   — runs without asking
    ask    — the graph pauses in human_review and the user approves / edits / skips
    never  — the tool is not offered to the model at all

When a user has not chosen a policy, the default comes from the tool's risk
class: read-only and internal tools are `auto`; write and destructive tools
are `ask`.

The tools themselves are defined once, in the tool registry
(core/tools/specs.py, DFX-75); TOOL_CATALOG is built from it.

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
from core.tools import registry


POLICIES = ("auto", "ask", "never")
RISK_CLASSES = registry.RISKS
DEFAULT_POLICY_BY_RISK = {"read": "auto", "internal": "auto", "write": "ask", "destructive": "ask"}


def catalog() -> dict[str, dict]:
    """Every tool offered now (dev-only tools need ENV=dev), from the
    registry. A tool not in it is treated as destructive (so it defaults to
    `ask`): new tools are safe by default until someone classifies them."""
    return {s.name: {"label": s.label, "description": s.description, "risk": s.risk, "spec": s}
            for s in registry.all_specs()}


def __getattr__(name):
    # TOOL_CATALOG stays importable; it is computed so ENV and newly
    # registered tools are always reflected.
    if name == "TOOL_CATALOG":
        return catalog()
    raise AttributeError(name)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_conn():
    return db.connect()


def risk_of(tool_name: str) -> str:
    spec = registry.get(tool_name)
    return spec.risk if spec else "destructive"


def default_policy(tool_name: str) -> str:
    spec = registry.get(tool_name)
    return registry.default_policy(spec) if spec else DEFAULT_POLICY_BY_RISK["destructive"]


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
    names = {s.name for s in registry.all_specs(include_dev=True)} | set(stored)
    return {name: stored.get(name, default_policy(name)) for name in names}


def set_policy(tool_name: str, policy: str) -> str:
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy '{policy}'. Use one of: {', '.join(POLICIES)}.")
    if tool_name not in catalog():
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


def list_tools(ctx: Optional[registry.ToolContext] = None) -> list[dict]:
    """Catalog + effective policy, for the Tools & permissions page. The
    original fields are unchanged; DFX-75 adds category, runs_in,
    activation, available and unavailable_reason, and, given a chat's
    context (`ctx`), whether each tool is active there and why."""
    policies = get_policies()
    decisions = {d.spec.name: d for d in registry.decide(ctx, policies)} if ctx is not None else {}
    out = []
    for spec in registry.all_specs():
        policy = policies[spec.name]
        unavailable = spec.unavailable_reason(ctx)
        row = {
            "name": spec.name,
            "label": spec.label,
            "description": spec.description,
            "risk": spec.risk,
            "policy": policy,
            "default_policy": default_policy(spec.name),
            "is_default": policy == default_policy(spec.name),
            "category": spec.category,
            "runs_in": spec.runs_in,
            "activation": spec.activation,
            "available": unavailable is None,
            "unavailable_reason": unavailable,
        }
        if ctx is not None:
            d = decisions.get(spec.name)
            row["active"] = bool(d and d.active)
            row["reason"] = d.reason if d else "Not offered."
        out.append(row)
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
