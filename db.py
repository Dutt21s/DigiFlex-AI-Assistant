"""
One way into the database (DFX-15).

* connect() hands out one connection per thread and database file, reused
  across calls (a small pool); `close()` on it just ends the caller's turn:
  an unfinished transaction is rolled back and the row factory reset.
* Every connection runs in WAL mode with a busy timeout, so a writer waits
  for another instead of failing with "database is locked".
* migrate() brings a database to the current schema with numbered steps
  recorded in schema_migrations. It runs by itself the first time a process
  connects to a file, so startup needs no separate step.

LangGraph's checkpointer keeps its own connection (configured with the same
pragmas) and its own tables (checkpoints, writes); those are scoped through
the threads table, which records each chat's owner.
"""
import logging
import os
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Callable

log = logging.getLogger(__name__)

DB_PATH = "chatbot.db"
BUSY_TIMEOUT_MS = 15_000
DEFAULT_ID = "default"

_local = threading.local()
_migrated: set[str] = set()
_migrate_lock = threading.Lock()


class PooledConnection(sqlite3.Connection):
    """A connection kept for its thread. close() hands it back instead."""

    def close(self):  # noqa: D401 - matches sqlite3 API
        if self.in_transaction:
            self.rollback()
        self.row_factory = None

    def really_close(self):
        super().close()


def configure(conn: sqlite3.Connection) -> sqlite3.Connection:
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _resolve(path: str | None) -> str:
    return os.path.abspath(path or DB_PATH)


def connect(path: str | None = None) -> sqlite3.Connection:
    """This thread's connection to the database (migrated on first use)."""
    db_file = _resolve(path)
    if db_file not in _migrated:
        migrate(db_file)
    conns = getattr(_local, "conns", None)
    if conns is None:
        conns = _local.conns = {}
    conn = conns.get(db_file)
    if conn is None:
        conn = sqlite3.connect(db_file, timeout=BUSY_TIMEOUT_MS / 1000, check_same_thread=False,
                               factory=PooledConnection)
        configure(conn)
        conns[db_file] = conn
    return conn


def raw_connection(path: str | None = None) -> sqlite3.Connection:
    """A separate, configured connection for long-lived owners (the LangGraph
    checkpointer). The schema is migrated first."""
    db_file = _resolve(path)
    if db_file not in _migrated:
        migrate(db_file)
    return configure(sqlite3.connect(db_file, timeout=BUSY_TIMEOUT_MS / 1000, check_same_thread=False))


# ---------- migrations ----------

def _columns(conn, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def _tables(conn) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _run(conn, script: str) -> None:
    """Run statements one by one. (executescript would commit the open
    transaction first, breaking a migration's all-or-nothing.)"""
    for statement in script.split(";"):
        if statement.strip():
            conn.execute(statement)


def _add_column(conn, table: str, column: str, decl: str) -> None:
    if column not in _columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


def _m1_base_tables(conn) -> None:
    """The tables as they were before DFX-15 (adopts existing databases)."""
    _run(conn, """
        CREATE TABLE IF NOT EXISTS documents (
            filename TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            rag_chunks INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS threads (
            thread_id TEXT PRIMARY KEY,
            title TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            pinned INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS threads_meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS tool_policies (
            user_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            policy TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (user_id, tool_name)
        );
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
        );
        CREATE TABLE IF NOT EXISTS skills (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            category TEXT NOT NULL,
            status TEXT NOT NULL,
            source TEXT NOT NULL,
            owner TEXT NOT NULL,
            visibility TEXT NOT NULL,
            file_path TEXT NOT NULL,
            current_version INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS skill_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            skill_id TEXT NOT NULL,
            version_number INTEGER NOT NULL,
            content TEXT NOT NULL,
            published_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS skill_tool_permissions (
            skill_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            PRIMARY KEY (skill_id, tool_name)
        );
        CREATE TABLE IF NOT EXISTS skill_knowledge_sources (
            skill_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            PRIMARY KEY (skill_id, filename)
        );
        CREATE TABLE IF NOT EXISTS skill_executions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            skill_id TEXT NOT NULL,
            skill_version INTEGER,
            thread_id TEXT,
            matched_confidence REAL,
            trigger_type TEXT,
            status TEXT NOT NULL,
            error_message TEXT,
            started_at TEXT NOT NULL,
            finished_at TEXT
        );
    """)
    # Space columns added in DFX-102 (older databases lack them).
    for column, decl in (("size", "INTEGER"), ("content_hash", "TEXT"), ("source_thread_id", "TEXT")):
        _add_column(conn, "documents", column, decl)


_OWNER_COLUMNS = (
    "workspace_id TEXT NOT NULL DEFAULT 'default'",
    "user_id TEXT NOT NULL DEFAULT 'default'",
)


def _m2_scope_by_user_and_workspace(conn) -> None:
    """Every table gets user_id and workspace_id (existing rows: the default
    user); keys that were unique per app become unique per user."""
    # documents: the file name was the key; it becomes unique per user.
    _run(conn, f"""
        CREATE TABLE documents_v2 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            {_OWNER_COLUMNS[0]},
            {_OWNER_COLUMNS[1]},
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            rag_chunks INTEGER DEFAULT 0,
            size INTEGER,
            content_hash TEXT,
            source_thread_id TEXT,
            UNIQUE (workspace_id, user_id, filename)
        );
        INSERT INTO documents_v2 (filename, file_path, uploaded_at, rag_chunks, size, content_hash, source_thread_id)
            SELECT filename, file_path, uploaded_at, rag_chunks, size, content_hash, source_thread_id FROM documents;
        DROP TABLE documents;
        ALTER TABLE documents_v2 RENAME TO documents;
        CREATE INDEX documents_by_owner ON documents (workspace_id, user_id, uploaded_at);
        CREATE INDEX documents_by_hash ON documents (workspace_id, user_id, content_hash);
    """)
    # tool_policies: one policy per tool per user, now per workspace too.
    _run(conn, f"""
        CREATE TABLE tool_policies_v2 (
            {_OWNER_COLUMNS[0]},
            {_OWNER_COLUMNS[1]},
            tool_name TEXT NOT NULL,
            policy TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (workspace_id, user_id, tool_name)
        );
        INSERT INTO tool_policies_v2 (user_id, tool_name, policy, updated_at)
            SELECT CASE user_id WHEN 'local-user' THEN 'default' ELSE user_id END,
                   tool_name, policy, updated_at FROM tool_policies;
        DROP TABLE tool_policies;
        ALTER TABLE tool_policies_v2 RENAME TO tool_policies;
    """)
    # Tool decisions used the id "local-user" for the one implicit user.
    conn.execute("UPDATE tool_approval_decisions SET user_id = 'default' WHERE user_id = 'local-user'")
    # The rest keep their keys and gain the owner columns.
    for table in ("threads", "threads_meta", "tool_approval_decisions", "skills", "skill_versions",
                  "skill_tool_permissions", "skill_knowledge_sources", "skill_executions"):
        _add_column(conn, table, "workspace_id", "TEXT NOT NULL DEFAULT 'default'")
        _add_column(conn, table, "user_id", "TEXT NOT NULL DEFAULT 'default'")
        conn.execute(f"CREATE INDEX IF NOT EXISTS {table}_by_owner ON {table} (workspace_id, user_id)")
    # DFX-13's index (pinned, updated_at) is replaced by one that starts
    # with the owner, which is how the chat list is queried now.
    conn.execute("DROP INDEX IF EXISTS threads_by_activity")
    conn.execute("CREATE INDEX threads_by_activity ON threads (workspace_id, user_id, pinned DESC, updated_at DESC)")


def _copy_tree(src: str, dst: str) -> int:
    """Copy the files directly in `src` to `dst` (existing files are kept)."""
    if not os.path.isdir(src):
        return 0
    os.makedirs(dst, exist_ok=True)
    copied = 0
    for name in os.listdir(src):
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if os.path.isfile(s) and not os.path.exists(d) and not name.endswith(".part"):
            shutil.copy2(s, d)
            copied += 1
    return copied


def _m3_files_under_data(conn) -> None:
    """Files move under data/{workspace}/{user}/ (DFX-15). They are copied,
    not moved: the old folders stay until the new ones are checked, and the
    database rows point at the copies."""
    base = os.path.join("data", DEFAULT_ID, DEFAULT_ID)
    uploads = os.path.join(base, "uploads")
    os.makedirs(uploads, exist_ok=True)
    moved = 0
    for row_id, file_path in conn.execute("SELECT id, file_path FROM documents").fetchall():
        if not file_path or os.path.dirname(os.path.normpath(file_path)) != "uploaded_docs":
            continue
        new_path = os.path.join(uploads, os.path.basename(file_path))
        if os.path.isfile(file_path) and not os.path.exists(new_path):
            shutil.copy2(file_path, new_path)
        if os.path.isfile(new_path):
            conn.execute("UPDATE documents SET file_path = ? WHERE id = ?", (new_path, row_id))
            moved += 1
    copied_md = _copy_tree("extracted_md", os.path.join(base, "extracted"))
    copied_gen = _copy_tree("generated_files", os.path.join(base, "generated"))
    if moved or copied_md or copied_gen:
        log.info("Copied %d uploads, %d Markdown copies and %d generated files under %s",
                 moved, copied_md, copied_gen, base)


def _m4_chat_search_index(conn) -> None:
    """A full-text index of each chat's messages, for Search chats (DFX-109).
    One row per chat, joined to `threads` on thread_id so matches are scoped
    to their owner. The index starts empty: a chat is added after its next
    turn, and older chats on the first search (see threads_backend)."""
    _run(conn, """
        CREATE VIRTUAL TABLE IF NOT EXISTS thread_search
            USING fts5(thread_id UNINDEXED, body, tokenize = 'unicode61 remove_diacritics 2');
    """)


def _m5_skill_routing(conn) -> None:
    """Skill routing by intent (DFX-41).

    * skill_search: a keyword (FTS5/BM25) index of each published skill,
      rebuilt from the skills table by skills_backend.rebuild_skills_index;
      visibility comes from a join to `skills`, like chat search.
    * skill_routing_log: one row per routed turn: the intent, the top
      candidates with their scores, the choice and why."""
    _run(conn, """
        CREATE VIRTUAL TABLE IF NOT EXISTS skill_search
            USING fts5(skill_id UNINDEXED, name, description, prompts, body,
                       tokenize = 'porter unicode61 remove_diacritics 2');
        CREATE TABLE IF NOT EXISTS skill_routing_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            workspace_id TEXT NOT NULL DEFAULT 'default',
            user_id TEXT NOT NULL DEFAULT 'default',
            thread_id TEXT NOT NULL DEFAULT '',
            message TEXT NOT NULL DEFAULT '',
            intent TEXT NOT NULL DEFAULT '',
            follow_up INTEGER NOT NULL DEFAULT 0,
            candidates TEXT NOT NULL DEFAULT '[]',
            chosen_skill_id TEXT,
            trigger_type TEXT NOT NULL DEFAULT '',
            reason TEXT NOT NULL DEFAULT '',
            latency_ms INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS skill_routing_log_by_owner
            ON skill_routing_log (workspace_id, user_id, created_at);
    """)


def _m6_document_index_status(conn) -> None:
    """Uploads are indexed in the background (DFX-117). index_status is
    'indexing' while a file is converted and indexed; NULL means done (then
    rag_chunks says whether any text was found), as for every older row."""
    _add_column(conn, "documents", "index_status", "TEXT")


def _m7_tool_events(conn) -> None:
    """One audit event per tool call (DFX-75), written by core.tools.audit.
    tool_approval_decisions stays as the Tools page's log; the two join on
    tool_call_id (merged in DFX-64). Kept 90 days (space_maintenance)."""
    _run(conn, """
        CREATE TABLE IF NOT EXISTS tool_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            workspace_id TEXT NOT NULL DEFAULT 'default',
            user_id TEXT NOT NULL DEFAULT 'default',
            thread_id TEXT NOT NULL DEFAULT '',
            tool_call_id TEXT NOT NULL DEFAULT '',
            tool_name TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'chat',
            risk TEXT NOT NULL DEFAULT '',
            runs_in TEXT NOT NULL DEFAULT '',
            policy TEXT NOT NULL DEFAULT '',
            decision TEXT NOT NULL,
            args_summary TEXT NOT NULL DEFAULT '',
            status TEXT,
            error TEXT,
            duration_ms INTEGER,
            output_chars INTEGER,
            truncated INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS tool_events_by_owner
            ON tool_events (workspace_id, user_id, thread_id, created_at);
        CREATE INDEX IF NOT EXISTS tool_events_by_call ON tool_events (tool_call_id);
        CREATE INDEX IF NOT EXISTS tool_events_by_time ON tool_events (created_at);
    """)


def _m8_thread_title_source(conn) -> None:
    """Who wrote a chat's title (DFX-140): 'model' once the title model has
    named it; NULL for the first-message title set when the chat starts.
    Titles live only here, never in the graph state, so writing one can't
    disturb a turn that is running or paused on an approval. Existing chats
    start as NULL and get a model title after their next answer."""
    _add_column(conn, "threads", "title_source", "TEXT")


MIGRATIONS: list[tuple[int, str, Callable]] = [
    (1, "base tables", _m1_base_tables),
    (2, "scope by user and workspace", _m2_scope_by_user_and_workspace),
    (3, "files under data/{workspace}/{user}", _m3_files_under_data),
    (4, "chat search index", _m4_chat_search_index),
    (5, "skill search index and routing log", _m5_skill_routing),
    (6, "document index status", _m6_document_index_status),
    (7, "tool audit events", _m7_tool_events),
    (8, "thread title source", _m8_thread_title_source),
]


def _backup(db_file: str, version: int) -> str | None:
    """A copy of a database that already holds data, before a migration."""
    if not os.path.exists(db_file) or os.path.getsize(db_file) == 0:
        return None
    folder = os.path.join(os.path.dirname(db_file), "data", "backups")
    os.makedirs(folder, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = os.path.join(folder, f"{os.path.basename(db_file)}.{stamp}.before-v{version}")
    src = sqlite3.connect(db_file)
    dst = sqlite3.connect(target)
    with dst:
        src.backup(dst)
    src.close()
    dst.close()
    return target


def migrate(path: str | None = None) -> list[int]:
    """Apply the pending migrations to a database; returns the versions run."""
    db_file = _resolve(path)
    with _migrate_lock:
        if db_file in _migrated:
            return []
        os.makedirs(os.path.dirname(db_file) or ".", exist_ok=True)
        # isolation_level=None: transactions are begun and ended explicitly.
        conn = configure(sqlite3.connect(db_file, timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None))
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations "
                         "(version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)")
            done = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
            pending = [m for m in MIGRATIONS if m[0] not in done]
            had_data = bool(_tables(conn) - {"schema_migrations"})
            applied = []
            for version, name, step in pending:
                if had_data and version > 1:
                    backup = _backup(db_file, version)
                    if backup:
                        log.info("Backed up %s to %s before migration %d", db_file, backup, version)
                conn.execute("BEGIN IMMEDIATE")
                try:
                    step(conn)
                    conn.execute("INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                                 (version, name, datetime.now(timezone.utc).isoformat()))
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
                applied.append(version)
                log.info("Applied migration %d (%s) to %s", version, name, db_file)
            _migrated.add(db_file)
            return applied
        finally:
            conn.close()
