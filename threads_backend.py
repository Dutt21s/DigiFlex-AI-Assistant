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
import re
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


def set_title(thread_id: str, title: str, source: Optional[str] = "model") -> None:
    """Set the current user's chat title; `source` 'model' marks it as the
    model-written title (DFX-140), which is then never replaced."""
    if not thread_id or not title:
        return
    with _lock:
        conn = db.connect()
        conn.execute(f"UPDATE threads SET title = ?, title_source = ? WHERE thread_id = ? AND {OWNER}",
                     (title, source, thread_id, *_owner()))
        conn.commit()
        conn.close()


def model_title(thread_id: str) -> Optional[str]:
    """The current user's chat title if the title model wrote it (DFX-140),
    else None."""
    if not thread_id:
        return None
    conn = db.connect()
    try:
        row = conn.execute(f"SELECT title FROM threads WHERE thread_id = ? AND title_source = 'model' AND {OWNER}",
                           (thread_id, *_owner())).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def delete(thread_id: str) -> None:
    with _lock:
        conn = db.connect()
        cur = conn.execute(f"DELETE FROM threads WHERE thread_id = ? AND {OWNER}", (thread_id, *_owner()))
        if cur.rowcount:
            conn.execute("DELETE FROM thread_search WHERE thread_id = ?", (thread_id,))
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


# ---- Search chats (DFX-109) ----
#
# Titles are in `threads`; message text is in `thread_search`, an FTS5 index
# with one row per chat, rewritten after each turn (index_text). Chats that
# had no turn since the index was added are filled in once, on the first
# search (needs_search_backfill / mark_search_backfilled).

SEARCH_PAGE = 50
_TOKEN = re.compile(r"\w+", re.UNICODE)


def index_text(thread_id: str, body: str) -> None:
    """Replace a chat's message text in the search index."""
    if not thread_id:
        return
    with _lock:
        conn = db.connect()
        conn.execute("DELETE FROM thread_search WHERE thread_id = ?", (thread_id,))
        if body.strip():
            conn.execute("INSERT INTO thread_search (thread_id, body) VALUES (?, ?)", (thread_id, body))
        conn.commit()
        conn.close()


def needs_search_backfill() -> bool:
    conn = db.connect()
    row = conn.execute("SELECT value FROM threads_meta WHERE key = 'search_backfilled'").fetchone()
    conn.close()
    return not row


def unindexed_threads() -> list[str]:
    """Every chat (all users) that has no row in the search index."""
    conn = db.connect()
    rows = conn.execute(
        "SELECT thread_id FROM threads WHERE thread_id NOT IN (SELECT thread_id FROM thread_search)"
    ).fetchall()
    conn.close()
    return [r[0] for r in rows]


def mark_search_backfilled() -> None:
    with _lock:
        conn = db.connect()
        conn.execute("INSERT OR REPLACE INTO threads_meta (key, value) VALUES ('search_backfilled', ?)", (_now(),))
        conn.commit()
        conn.close()


def _fts_query(text: str) -> Optional[str]:
    """Each word as a quoted FTS5 term, all required; the last one also
    matches as a prefix ("deploy" finds "deployment"). None if no words."""
    words = _TOKEN.findall(text)[:20]
    if not words:
        return None
    terms = ['"' + w.replace('"', '""') + '"' for w in words]
    terms[-1] += "*"
    return " AND ".join(terms)


def _like_pattern(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def search(text: str, offset: int = 0, limit: int = SEARCH_PAGE) -> dict:
    """The current user's chats whose title or messages contain `text`.
    Title matches come first, then message matches; each group newest first.
    Returns {"results": [{thread_id, title, snippet, match_type}], "hasMore"}."""
    text = text.strip()
    if not text:
        return {"results": [], "hasMore": False}
    offset = max(0, offset)
    fts = _fts_query(text) or '""'  # '""' matches nothing
    like = _like_pattern(text)
    conn = db.connect()
    # The FTS hits are found once (materialised), then scoped to the user by
    # the join to threads. Only ids are carried until the page is known.
    rows = conn.execute(
        f"""
        WITH hits AS MATERIALIZED (SELECT thread_id FROM thread_search WHERE thread_search MATCH ?)
        SELECT t.thread_id, t.title, t.title LIKE ? ESCAPE '\\' AS title_hit
        FROM threads t
        WHERE t.workspace_id = ? AND t.user_id = ?
          AND (t.title LIKE ? ESCAPE '\\' OR t.thread_id IN (SELECT thread_id FROM hits))
        ORDER BY title_hit DESC, t.updated_at DESC
        LIMIT ? OFFSET ?
        """,
        (fts, like, *_owner(), like, limit + 1, offset),
    ).fetchall()
    page = rows[:limit]
    snippets = {}
    if page:
        marks = ",".join("?" * len(page))
        snippets = dict(conn.execute(
            f"SELECT thread_id, snippet(thread_search, 1, '', '', '…', 24) FROM thread_search "
            f"WHERE thread_search MATCH ? AND thread_id IN ({marks})",
            (fts, *(r[0] for r in page)),
        ).fetchall())
    conn.close()
    results = []
    for thread_id, title, title_hit in page:
        title = title or DEFAULT_TITLE
        snippet = " ".join((snippets.get(thread_id) or "").split())
        results.append({
            "thread_id": thread_id,
            "title": title,
            "snippet": snippet or title,
            "match_type": "title" if title_hit else "message",
        })
    return {"results": results, "hasMore": len(rows) > limit}
