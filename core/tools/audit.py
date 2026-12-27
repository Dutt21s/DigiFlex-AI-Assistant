"""
One audit event per tool call (DFX-75), in the `tool_events` table.

Writes are best-effort: a failed write is logged and never fails the tool
call. `tool_approval_decisions` (the Tools page's log) is kept as it is; the
two tables join on tool_call_id and are merged in DFX-64. Rows older than
RETENTION_DAYS are deleted by documents_backend.space_maintenance.

`summarize_args` keeps about ARGS_SUMMARY_CHARS characters of the arguments
and replaces anything that looks like a secret.
"""
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

log = logging.getLogger(__name__)

DECISIONS = ("auto", "approved", "edited", "skipped", "blocked")
STATUSES = ("ok", "error", "timeout")
ARGS_SUMMARY_CHARS = 500
RETENTION_DAYS = 90

# Key names: matched on their words (api_key, X-Auth-Token, clientSecret …),
# so harmless keys such as max_tokens are kept.
_SECRET_WORDS = {"password", "passwd", "passphrase", "secret", "token", "authorization", "auth", "cookie",
                 "credential", "credentials", "apikey", "pwd"}
_SECRET_PAIRS = ({"api", "key"}, {"private", "key"}, {"access", "key"}, {"client", "secret"}, {"session", "id"})
# Values: well-known token formats, `key=value` / `key: value` pairs and
# "password is …" inside free text.
_SECRET_VALUE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{12,}|sk_(?:live|test)_[A-Za-z0-9]{10,}|rk_(?:live|test)_[A-Za-z0-9]{10,}"
    r"|gsk_[A-Za-z0-9]{12,}|tvly-[A-Za-z0-9_\-]{10,}|AIza[0-9A-Za-z_\-]{30,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[abpr]-[A-Za-z0-9\-]{10,}"
    r"|AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"
    r"|(?i:bearer)\s+[A-Za-z0-9._\-]{10,})")
_SECRET_PAIR_TEXT = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|auth|client[_-]?secret"
    # Signed-URL and OAuth parameters (DFX-76: web_fetch logs the links it opened).
    r"|x-amz-signature|x-amz-credential|x-amz-security-token|x-goog-signature|x-goog-credential|signature|sig"
    r"|access[_-]?token|id[_-]?token|refresh[_-]?token|session[_-]?id|code|key)(\s*[:=]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;&\"']+)")
_PASSWORD_IS = re.compile(r"(?i)\b(password|passcode|pin)(\s+(?:is|was)\s+)(\S+)")
REDACTED = "[redacted]"


def _secret_key(key) -> bool:
    words = set(re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", str(key)).lower()))
    return bool(words & _SECRET_WORDS) or any(pair <= words for pair in _SECRET_PAIRS)


def redact_text(text: str) -> str:
    """Secrets in free text replaced (token formats, key=value, "password is …")."""
    text = _SECRET_VALUE.sub(REDACTED, text)
    text = _SECRET_PAIR_TEXT.sub(lambda m: m.group(1) + m.group(2) + REDACTED, text)
    return _PASSWORD_IS.sub(lambda m: m.group(1) + m.group(2) + REDACTED, text)

# Old approval-log labels → audit decisions.
_DECISION_ALIASES = {"approve": "approved", "approve_always": "approved", "edit": "edited", "skip": "skipped"}


def _redact(value, depth: int = 0):
    if depth > 6:
        return REDACTED
    if isinstance(value, dict):
        return {k: (REDACTED if _secret_key(k) else _redact(v, depth + 1)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(v, depth + 1) for v in value]
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in "{[":
            # A JSON document passed as a string: redact its keys too.
            try:
                return json.dumps(_redact(json.loads(stripped), depth + 1), ensure_ascii=False)
            except ValueError:
                pass
        return redact_text(value)
    return value


def summarize_args(args) -> str:
    """The arguments as short JSON, secrets replaced, cut to ~500 chars."""
    try:
        text = json.dumps(_redact(args if args is not None else {}), ensure_ascii=False, default=str)
    except Exception:
        text = redact_text(str(args))
    return text if len(text) <= ARGS_SUMMARY_CHARS else text[:ARGS_SUMMARY_CHARS - 1] + "…"


def normalize_decision(decision: str) -> str:
    decision = _DECISION_ALIASES.get(decision, decision)
    return decision if decision in DECISIONS else "auto"


def record(*, tool_name: str, source: str, decision: str, policy: str, risk: str = "", runs_in: str = "",
           thread_id: str = "", tool_call_id: str = "", args=None, status: Optional[str] = None,
           error: Optional[str] = None, duration_ms: Optional[int] = None, output_chars: Optional[int] = None,
           truncated: bool = False) -> bool:
    """Write one event. Returns False (and logs) if it could not be written."""
    try:
        import db
        import request_context

        ctx = request_context.current()
        conn = db.connect()
        try:
            conn.execute(
                "INSERT INTO tool_events (created_at, workspace_id, user_id, thread_id, tool_call_id, tool_name, "
                "source, risk, runs_in, policy, decision, args_summary, status, error, duration_ms, output_chars, "
                "truncated) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), ctx.workspace_id, ctx.user_id, thread_id or "",
                 tool_call_id or "", tool_name, source, risk, runs_in, policy, normalize_decision(decision),
                 summarize_args(args), status, redact_text(error or "")[:1000] or None, duration_ms, output_chars,
                 1 if truncated else 0),
            )
            conn.commit()
        finally:
            conn.close()
        return True
    except Exception:
        log.warning("Could not write the audit event for %s", tool_name, exc_info=True)
        return False


def list_events(thread_id: Optional[str] = None, limit: int = 100) -> list[dict]:
    """The current user's events, newest first (optionally one chat)."""
    import db
    import request_context

    ctx = request_context.current()
    limit = min(max(int(limit), 1), 500)
    conn = db.connect()
    try:
        conn.row_factory = __import__("sqlite3").Row
        if thread_id:
            rows = conn.execute(
                "SELECT * FROM tool_events WHERE workspace_id = ? AND user_id = ? AND thread_id = ? "
                "ORDER BY id DESC LIMIT ?", (ctx.workspace_id, ctx.user_id, thread_id, limit)).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tool_events WHERE workspace_id = ? AND user_id = ? ORDER BY id DESC LIMIT ?",
                (ctx.workspace_id, ctx.user_id, limit)).fetchall()
    finally:
        conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["truncated"] = bool(d["truncated"])
        out.append(d)
    return out


def purge_older_than(days: int = RETENTION_DAYS) -> int:
    """Delete events older than `days` (all users). Returns rows deleted."""
    import db

    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    conn = db.connect()
    try:
        cur = conn.execute("DELETE FROM tool_events WHERE created_at < ?", (cutoff,))
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()
