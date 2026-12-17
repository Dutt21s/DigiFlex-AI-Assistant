"""
The list of chats (DFX-13).

The sidebar used to rebuild the chat list by reading every checkpoint of
every thread, which grows with history. Chats are now rows in a `threads`
table, kept up to date on each turn (a message, a resumed tool approval, a
new title), and listed newest activity first.

Chats that existed before this table are copied in once, from the
checkpoints; a flag in `threads_meta` stops that scan from running again.
"""
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Iterable, Optional

THREADS_DB_PATH = "chatbot.db"
DEFAULT_TITLE = "New conversation"
_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(THREADS_DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS threads (
            thread_id TEXT PRIMARY KEY,
            title TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            pinned INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS threads_by_activity ON threads (pinned DESC, updated_at DESC)")
    conn.execute("CREATE TABLE IF NOT EXISTS threads_meta (key TEXT PRIMARY KEY, value TEXT)")
    return conn


def touch(thread_id: str, title_hint: Optional[str] = None, when: Optional[str] = None) -> None:
    """Record activity in a chat: add it if new (titled from `title_hint`),
    otherwise move it to the top. An existing title is never replaced here."""
    if not thread_id:
        return
    when = when or _now()
    with _lock:
        conn = _conn()
        conn.execute(
            "INSERT INTO threads (thread_id, title, created_at, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET updated_at = excluded.updated_at, "
            "title = COALESCE(threads.title, excluded.title)",
            (thread_id, title_hint or None, when, when),
        )
        conn.commit()
        conn.close()


def set_title(thread_id: str, title: str) -> None:
    if not thread_id or not title:
        return
    with _lock:
        conn = _conn()
        conn.execute(
            "INSERT INTO threads (thread_id, title, created_at, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title",
            (thread_id, title, _now(), _now()),
        )
        conn.commit()
        conn.close()


def delete(thread_id: str) -> None:
    with _lock:
        conn = _conn()
        conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))
        conn.commit()
        conn.close()


def list_threads() -> list[dict]:
    """Chats for the sidebar: pinned first, then most recent activity."""
    conn = _conn()
    rows = conn.execute(
        "SELECT thread_id, title, updated_at, pinned FROM threads ORDER BY pinned DESC, updated_at DESC"
    ).fetchall()
    conn.close()
    return [{"thread_id": r[0], "title": r[1] or DEFAULT_TITLE, "updated_at": r[2], "pinned": bool(r[3])} for r in rows]


def is_backfilled() -> bool:
    conn = _conn()
    row = conn.execute("SELECT value FROM threads_meta WHERE key = 'backfilled'").fetchone()
    conn.close()
    return bool(row)


def backfill(entries: Iterable[tuple[str, Optional[str], str]]) -> int:
    """Add chats that predate the table: (thread_id, title, last activity).
    Chats already in the table are left alone. Marks the backfill done."""
    added = 0
    with _lock:
        conn = _conn()
        for thread_id, title, when in entries:
            cur = conn.execute(
                "INSERT OR IGNORE INTO threads (thread_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (thread_id, title or None, when, when),
            )
            added += cur.rowcount
        conn.execute("INSERT OR REPLACE INTO threads_meta (key, value) VALUES ('backfilled', ?)", (_now(),))
        conn.commit()
        conn.close()
    return added
