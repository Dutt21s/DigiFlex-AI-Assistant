"""
The list of chats (DFX-13), per user (DFX-15).

The sidebar used to rebuild the chat list by reading every checkpoint of
every thread, which grows with history. Chats are now rows in a `threads`
table, kept up to date on each turn (a message, a resumed tool approval, a
new title), and listed newest activity first.

Each chat belongs to a user in a workspace: the list is the current user's,
and owns() lets the API refuse another user's chat. LangGraph's own tables
(checkpoints, writes) are keyed by thread id only, so this table is what
scopes them.

Chats that existed before this table are copied in once, from the
checkpoints, as the default user's; a flag in `threads_meta` stops that
scan from running again.
"""
import threading
from datetime import datetime, timezone
from typing import Iterable, Optional

import db
import request_context

DEFAULT_TITLE = "New conversation"
_lock = threading.Lock()
OWNER = "workspace_id = ? AND user_id = ?"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _owner() -> tuple[str, str]:
    ctx = request_context.current()
    return ctx.workspace_id, ctx.user_id


def owner_of(thread_id: str) -> Optional[tuple[str, str]]:
    """(workspace_id, user_id) of a chat, or None if it isn't in the table."""
    conn = db.connect()
    row = conn.execute("SELECT workspace_id, user_id FROM threads WHERE thread_id = ?", (thread_id,)).fetchone()
    conn.close()
    return tuple(row) if row else None


def owns(thread_id: str) -> bool:
    """True when the chat belongs to the current user."""
    return owner_of(thread_id) == _owner()


def touch(thread_id: str, title_hint: Optional[str] = None, when: Optional[str] = None) -> bool:
    """Record activity in the current user's chat: add it if new (titled from
    `title_hint`), otherwise move it to the top. An existing title is never
    replaced here. Returns False, changing nothing, if another user owns
    the chat."""
    if not thread_id:
        return False
    when = when or _now()
    with _lock:
        owner = owner_of(thread_id)
        if owner is not None and owner != _owner():
            return False
        conn = db.connect()
        conn.execute(
            "INSERT INTO threads (thread_id, workspace_id, user_id, title, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET updated_at = excluded.updated_at, "
            "title = COALESCE(threads.title, excluded.title)",
            (thread_id, *_owner(), title_hint or None, when, when),
        )
        conn.commit()
        conn.close()
    return True


def set_title(thread_id: str, title: str) -> None:
    if not thread_id or not title:
        return
    with _lock:
        conn = db.connect()
        conn.execute(f"UPDATE threads SET title = ? WHERE thread_id = ? AND {OWNER}", (title, thread_id, *_owner()))
        conn.commit()
        conn.close()


def delete(thread_id: str) -> None:
    with _lock:
        conn = db.connect()
        conn.execute(f"DELETE FROM threads WHERE thread_id = ? AND {OWNER}", (thread_id, *_owner()))
        conn.commit()
        conn.close()


def list_threads() -> list[dict]:
    """The current user's chats: pinned first, then most recent activity."""
    conn = db.connect()
    rows = conn.execute(
        f"SELECT thread_id, title, updated_at, pinned FROM threads WHERE {OWNER} "
        "ORDER BY pinned DESC, updated_at DESC", _owner()
    ).fetchall()
    conn.close()
    return [{"thread_id": r[0], "title": r[1] or DEFAULT_TITLE, "updated_at": r[2], "pinned": bool(r[3])} for r in rows]


def is_backfilled() -> bool:
    conn = db.connect()
    row = conn.execute("SELECT value FROM threads_meta WHERE key = 'backfilled'").fetchone()
    conn.close()
    return bool(row)


def backfill(entries: Iterable[tuple[str, Optional[str], str]]) -> int:
    """Add chats that predate the table, as the default user's: (thread_id,
    title, last activity). Chats already in the table are left alone.
    Marks the backfill done."""
    added = 0
    with _lock:
        conn = db.connect()
        for thread_id, title, when in entries:
            cur = conn.execute(
                "INSERT OR IGNORE INTO threads (thread_id, workspace_id, user_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (thread_id, request_context.DEFAULT_WORKSPACE_ID, request_context.DEFAULT_USER_ID, title or None, when, when),
            )
            added += cur.rowcount
        conn.execute("INSERT OR REPLACE INTO threads_meta (key, value) VALUES ('backfilled', ?)", (_now(),))
        conn.commit()
        conn.close()
    return added
