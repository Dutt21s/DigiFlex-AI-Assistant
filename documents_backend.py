"""
Space: the registry of uploaded documents.

Since DFX-11, uploaded files are stored under a generated name and the name
the user sees lives only in the `documents.filename` column. Nothing builds
a path from a client-supplied name: callers look the stored path up with
get_document_path(), which refuses any stored path outside the user's
uploads folder.

Since DFX-15 every row belongs to a user in a workspace (the request
context) and files live in data/{workspace}/{user}/uploads/. Every query
here is scoped to the current context; the start-up clean-up walks all
users, each under its own context.

Since DFX-117 an upload from the app returns as soon as the file is stored;
converting and indexing it (OCR can take minutes) runs on a few background
workers. Its Space entry has status "indexing" until then. A file that can't
be read is removed again, and the reason is kept for document_status().
"""
import hashlib
import logging
import os
import queue
import threading
import uuid
from datetime import datetime, timezone
from typing import BinaryIO, Optional, Union

from shared_backend import ingest_file as _ingest_file_rag
import shared_backend
import extract_backend
import db
import request_context
import storage
from safe_paths import UploadTooLarge, check_extension, clean_display_name, max_upload_bytes, stored_path_inside

CHUNK_SIZE = 1024 * 1024
log = logging.getLogger(__name__)


def _get_conn():
    return db.connect()


def _owner(ctx=None) -> tuple[str, str]:
    ctx = ctx or request_context.current()
    return ctx.workspace_id, ctx.user_id


OWNER = "workspace_id = ? AND user_id = ?"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def _discard(*paths: Optional[str]):
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                log.warning("Could not remove %s", p)


# ---------- saving ----------

def store_upload(raw_name: str, data: Union[bytes, BinaryIO], max_bytes: Optional[int] = None) -> tuple[str, str]:
    """Validate the name and type, then write the content to
    the user's uploads folder as <uuid><ext>. Returns (display_name, stored_path).

    Raises ValueError for a bad name or type (nothing is written) and
    UploadTooLarge past the size limit (the partial file is removed).
    """
    display_name = clean_display_name(raw_name)
    ext = check_extension(display_name)
    limit = max_bytes if max_bytes is not None else max_upload_bytes()

    stored_path = os.path.join(storage.uploads_dir(), f"{uuid.uuid4().hex}{ext}")
    part_path = stored_path + ".part"
    try:
        written = 0
        with open(part_path, "xb") as out:
            if isinstance(data, (bytes, bytearray)):
                if len(data) > limit:
                    raise UploadTooLarge()
                out.write(data)
            else:
                while chunk := data.read(CHUNK_SIZE):
                    written += len(chunk)
                    if written > limit:
                        raise UploadTooLarge()
                    out.write(chunk)
        os.replace(part_path, stored_path)
    except BaseException:
        _discard(part_path, stored_path)
        raise
    return display_name, stored_path


def _unique_name(conn, name: str) -> str:
    existing = {r[0] for r in conn.execute(f"SELECT filename FROM documents WHERE {OWNER}", _owner())}
    if name not in existing:
        return name
    stem, ext = os.path.splitext(name)
    n = 2
    while f"{stem} ({n}){ext}" in existing:
        n += 1
    return f"{stem} ({n}){ext}"


# ---------- background indexing (DFX-117) ----------

INDEX_WORKERS = 2
_jobs: "queue.Queue" = queue.Queue()
_workers: list[threading.Thread] = []
_workers_lock = threading.Lock()
_in_flight: set[str] = set()  # stored paths queued or being indexed
_in_flight_lock = threading.Lock()
# file_id → why it could not be read, for files removed after a failed
# background index (in memory; the chip asks within seconds).
_failed: dict[str, str] = {}
_FAILED_KEEP = 500


def _worker() -> None:
    while True:
        job = _jobs.get()
        try:
            job()
        except Exception:
            log.exception("Background indexing job failed")
        finally:
            _jobs.task_done()


def _start_workers() -> None:
    # Daemon threads, so a reload or shutdown never waits for a long OCR;
    # a file cut off that way is still "indexing" and resumes at start-up.
    with _workers_lock:
        while len(_workers) < INDEX_WORKERS:
            t = threading.Thread(target=_worker, daemon=True, name=f"space-index-{len(_workers) + 1}")
            t.start()
            _workers.append(t)


def _queue_index(name: str, file_path: str) -> None:
    with _in_flight_lock:
        if file_path in _in_flight:
            return
        _in_flight.add(file_path)
    ctx = request_context.current()

    def job():
        try:
            with request_context.use(ctx):
                _index_in_background(name, file_path)
        finally:
            with _in_flight_lock:
                _in_flight.discard(file_path)

    _start_workers()
    _jobs.put(job)


def wait_for_indexing() -> None:
    """Block until every queued file is indexed (tests, scripts)."""
    _jobs.join()


def _set_indexed(conn, file_path: str, chunks: int) -> bool:
    """Mark a file done; False if its row is gone (deleted meanwhile)."""
    cur = conn.execute(f"UPDATE documents SET rag_chunks = ?, index_status = NULL WHERE {OWNER} AND file_path = ?",
                       (chunks, *_owner(), file_path))
    conn.commit()
    return cur.rowcount > 0


def _remove_failed(file_path: str) -> None:
    conn = _get_conn()
    conn.execute(f"DELETE FROM documents WHERE {OWNER} AND file_path = ?", (*_owner(), file_path))
    conn.commit()
    conn.close()
    _discard(file_path, extract_backend.sidecar_path(file_path))


def _row_exists(file_path: str) -> bool:
    conn = _get_conn()
    row = conn.execute(f"SELECT 1 FROM documents WHERE {OWNER} AND file_path = ?", (*_owner(), file_path)).fetchone()
    conn.close()
    return row is not None


def _index_in_background(name: str, file_path: str) -> None:
    if not _row_exists(file_path):
        return  # deleted before its turn came
    try:
        chunks = _ingest_file_rag(file_path, source_name=name)
    except Exception as e:
        if not _row_exists(file_path):
            return  # deleted while it was being read: not a failure
        log.warning("Could not read %r: %s", name, e)
        _remove_failed(file_path)
        if len(_failed) >= _FAILED_KEEP:
            _failed.pop(next(iter(_failed)))
        _failed[file_id_for(file_path)] = f"Couldn't read '{name}': {e}"
        return
    conn = _get_conn()
    try:
        still_there = _set_indexed(conn, file_path, chunks)
    finally:
        conn.close()
    if not still_there:
        # Deleted while it was being indexed: take its chunks back out
        # (by file_id, so another file with this name keeps its own).
        shared_backend.remove_from_index(name, file_id=file_id_for(file_path))


def resume_indexing() -> list[str]:
    """Queue the current user's files still marked "indexing", e.g. cut off
    by a restart. Returns their names."""
    conn = _get_conn()
    rows = conn.execute(f"SELECT filename, file_path FROM documents WHERE {OWNER} AND index_status = 'indexing'",
                        _owner()).fetchall()
    conn.close()
    names = []
    for name, _ in rows:
        path = get_document_path(name)
        if path is None:
            continue
        _queue_index(name, path)
        names.append(name)
    if names:
        log.info("Resumed indexing of %s", ", ".join(names))
    return names


def document_status(file_id: str) -> Optional[dict]:
    """A file's Space entry by file_id, or {"status": "failed", "error"}
    when it could not be read and was removed; None if unknown."""
    doc = find_document(file_id=file_id)
    if doc is not None:
        return doc
    if file_id in _failed:
        return {"file_id": file_id, "status": "failed", "error": _failed[file_id]}
    return None


# ---------- registering ----------

def register_upload(display_name: str, file_path: str, background: bool = False) -> dict:
    """Register an already-stored file (see store_upload), index it for RAG
    and return its Space entry (see list_documents) plus "duplicate".

    With background=True (the app's uploads, DFX-117) it returns at once with
    status "indexing", and the file is converted and indexed on a background
    worker; a file that can't be read is then removed. Otherwise it indexes
    now, and on failure removes the stored file and its row and raises.

    A file whose content is already in Space reuses that entry: the new copy
    is discarded and nothing is indexed twice (DFX-102). A different file
    with a name already in Space gets a " (2)" suffix — no upload ever
    replaces another."""
    digest = file_sha256(file_path)
    conn = _get_conn()
    try:
        for (existing,) in conn.execute(
                f"SELECT filename FROM documents WHERE {OWNER} AND content_hash = ?", (*_owner(), digest)).fetchall():
            if get_document_path(existing) is not None:
                _discard(file_path)
                return {**find_document(filename=existing), "duplicate": True}
        name = _unique_name(conn, display_name)
        conn.execute(
            "INSERT INTO documents (workspace_id, user_id, filename, file_path, uploaded_at, rag_chunks, size, "
            "content_hash, index_status) VALUES (?, ?, ?, ?, ?, 0, ?, ?, 'indexing')",
            (*_owner(), name, file_path, datetime.now(timezone.utc).isoformat(), os.path.getsize(file_path), digest),
        )
        conn.commit()
        if background:
            _queue_index(name, file_path)
        else:
            try:
                num_chunks = _ingest_file_rag(file_path, source_name=name)
            except BaseException:
                conn.execute(f"DELETE FROM documents WHERE {OWNER} AND filename = ?", (*_owner(), name))
                conn.commit()
                _discard(file_path, extract_backend.sidecar_path(file_path))
                raise
            _set_indexed(conn, file_path, num_chunks)
    finally:
        conn.close()
    return {**find_document(filename=name), "duplicate": False}


def upload_and_register(display_name: str, file_path: str) -> tuple[str, int]:
    """register_upload, returning (display_name, rag_chunks)."""
    doc = register_upload(display_name, file_path)
    return doc["filename"], doc["rag_chunks"]


def save_and_register(raw_name: str, data: Union[bytes, BinaryIO]) -> tuple[str, int]:
    """store_upload + upload_and_register, for callers holding the bytes."""
    display_name, path = store_upload(raw_name, data)
    return upload_and_register(display_name, path)


# ---------- lookups ----------

def file_id_for(stored_path: str) -> str:
    """A document's stable id: its generated stored name without the
    extension (DFX-99). Unlike the display name, it never changes."""
    return shared_backend.file_id_of(stored_path)


def _size_of(path: str, stored: Optional[int]) -> Optional[int]:
    if stored is not None:
        return stored
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def _status(index_status: Optional[str], chunks: int) -> str:
    if index_status == "indexing":
        return "indexing"
    return "ready" if chunks else "no_text"


def list_documents() -> list[dict]:
    """The current user's Space, newest first. `status` is "indexing" while
    the file is being read (DFX-117), then "ready" when text was indexed, or
    "no_text" when none could be read (DFX-102)."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT filename, file_path, uploaded_at, rag_chunks, size, source_thread_id, index_status "
        f"FROM documents WHERE {OWNER} ORDER BY uploaded_at DESC", _owner()
    ).fetchall()
    conn.close()
    return [
        {
            "filename": r[0],
            "file_id": file_id_for(r[1]),
            "file_path": r[1],
            "uploaded_at": r[2],
            "rag_chunks": r[3],
            "type": os.path.splitext(r[0])[1].lstrip(".").lower(),
            "size": _size_of(r[1], r[4]),
            "source_thread_id": r[5],
            "status": _status(r[6], r[3]),
        }
        for r in rows
    ]


def set_source_thread(filenames: list[str], thread_id: str) -> None:
    """Remember the chat a file was first sent in ("Open chat" in Space)."""
    if not filenames or not thread_id:
        return
    conn = _get_conn()
    conn.executemany(
        f"UPDATE documents SET source_thread_id = ? WHERE {OWNER} AND filename = ? AND source_thread_id IS NULL",
        [(thread_id, *_owner(), name) for name in filenames],
    )
    conn.commit()
    conn.close()


def find_document(file_id: Optional[str] = None, filename: Optional[str] = None) -> Optional[dict]:
    """The Space document with this file_id (preferred) or display name."""
    for d in list_documents():
        if (file_id and d["file_id"] == file_id) or (not file_id and filename and d["filename"] == filename):
            return d
    return None


def get_document_path(display_name: str) -> Optional[str]:
    """The stored path for a document in the user's Space, or None if there
    is no such document, its file is gone, or its stored path points outside
    the user's uploads folder."""
    conn = _get_conn()
    row = conn.execute(f"SELECT file_path FROM documents WHERE {OWNER} AND filename = ?",
                       (*_owner(), display_name)).fetchone()
    conn.close()
    if not row:
        return None
    return _checked_path(display_name, row[0])


def get_document_path_by_id(file_id: str) -> Optional[str]:
    """As get_document_path, for the document with this file_id (DFX-118)."""
    doc = find_document(file_id=file_id) if file_id else None
    if doc is None:
        return None
    return _checked_path(doc["filename"], doc["file_path"])


def _checked_path(display_name: str, path: str) -> Optional[str]:
    folder = storage.uploads_dir(create=False)
    if not stored_path_inside(folder, path):
        log.warning("Refusing document %r: stored path %r is outside %s", display_name, path, folder)
        return None
    return path if os.path.isfile(path) else None


def remove_document(filename: str):
    """Removes a file from the user's Space, its chunks from search, and the
    file from disk — but only if its stored path is inside the user's
    uploads folder."""
    conn = _get_conn()
    row = conn.execute(f"SELECT file_path FROM documents WHERE {OWNER} AND filename = ?", (*_owner(), filename)).fetchone()
    conn.execute(f"DELETE FROM documents WHERE {OWNER} AND filename = ?", (*_owner(), filename))
    conn.commit()
    conn.close()
    if not row:
        return
    # Its chunks leave the search index, so no answer can use it (DFX-102).
    shared_backend.remove_from_index(filename, file_id=file_id_for(row[0]))
    folder = storage.uploads_dir(create=False)
    if not stored_path_inside(folder, row[0]):
        log.warning("Not deleting %r: stored path is outside %s", row[0], folder)
        return
    if os.path.isfile(row[0]):
        os.remove(row[0])
    extract_backend.remove_sidecar(row[0])


def clear_all_documents():
    """Empty the current user's Space (other users are untouched)."""
    shared_backend.clear_owner_chunks()
    conn = _get_conn()
    conn.execute(f"DELETE FROM documents WHERE {OWNER}", _owner())
    conn.commit()
    conn.close()


def owners() -> list[request_context.RequestContext]:
    """Every user with files in Space (for start-up maintenance)."""
    conn = _get_conn()
    rows = conn.execute("SELECT DISTINCT workspace_id, user_id FROM documents").fetchall()
    conn.close()
    return [request_context.RequestContext(user_id=u, workspace_id=w) for w, u in rows]


def audit_stored_paths() -> list[dict]:
    """Log (and return) registry rows whose stored path resolves outside the
    owner's uploads folder — e.g. written by a traversal upload before DFX-11."""
    bad = []
    for ctx in owners():
        with request_context.use(ctx):
            folder = storage.uploads_dir(create=False)
            for d in list_documents():
                if not stored_path_inside(folder, d["file_path"]):
                    log.warning("Document %r of %s/%s has a stored path outside %s: %r",
                                d["filename"], ctx.workspace_id, ctx.user_id, folder, d["file_path"])
                    bad.append(d)
    return bad


def reindex_missing() -> list[str]:
    """Index every Space file that has no chunks in the search index: files
    that produced no text before Markdown/OCR conversion (DFX-106), and files
    whose chunks were labelled with an older name and so were removed as
    leftovers (DFX-102). Returns the names now indexed."""
    indexed = shared_backend.indexed_file_ids()
    fixed = []
    for d in list_documents():
        if d["file_id"] in indexed or d["status"] == "indexing":
            continue  # an "indexing" file is resume_indexing's
        path = get_document_path(d["filename"])
        if path is None:
            continue
        try:
            chunks = _ingest_file_rag(path, source_name=d["filename"])
        except Exception as e:
            log.warning("Could not re-index %r: %s", d["filename"], e)
            continue
        conn = _get_conn()
        _set_indexed(conn, path, chunks)
        conn.close()
        if chunks:
            fixed.append(d["filename"])
    if fixed:
        log.info("Indexed Space files that were missing from search: %s", ", ".join(fixed))
    return fixed


def backfill_metadata() -> int:
    """Fill in size and content hash for files uploaded before DFX-102."""
    conn = _get_conn()
    rows = conn.execute(f"SELECT filename FROM documents WHERE {OWNER} AND (content_hash IS NULL OR size IS NULL)",
                        _owner()).fetchall()
    filled = 0
    for (name,) in rows:
        path = get_document_path(name)
        if path is None:
            continue
        conn.execute(f"UPDATE documents SET size = ?, content_hash = ? WHERE {OWNER} AND filename = ?",
                     (os.path.getsize(path), file_sha256(path), *_owner(), name))
        filled += 1
    conn.commit()
    conn.close()
    return filled


def space_maintenance() -> None:
    """Startup clean-up, run in the background for every user: drop index
    chunks of files no longer in Space, fill in metadata, resume files whose
    indexing was cut off (DFX-117), and index every Space file that is
    missing from search (DFX-102, DFX-106)."""
    try:
        valid = set()
        for ctx in owners():
            with request_context.use(ctx):
                valid |= {(ctx.workspace_id, ctx.user_id, d["file_id"], d["filename"]) for d in list_documents()}
        removed = shared_backend.purge_orphan_chunks(valid)
        if removed:
            log.info("Removed %d search chunks of files no longer in Space", removed)
        # Chunks from before DFX-118 get their file's file_id.
        filled = shared_backend.backfill_chunk_file_ids({(w, u, n): f for w, u, f, n in valid})
        if filled:
            log.info("Added file_id to %d search chunks", filled)
    except Exception:
        log.exception("Space clean-up failed")
    for ctx in owners():
        with request_context.use(ctx):
            try:
                backfill_metadata()
            except Exception:
                log.exception("Space metadata backfill failed for %s/%s", ctx.workspace_id, ctx.user_id)
            resume_indexing()
            reindex_missing()
    try:
        # Tool audit events are kept 90 days (DFX-75).
        from core.tools import audit
        removed = audit.purge_older_than(audit.RETENTION_DAYS)
        if removed:
            log.info("Removed %d tool audit events older than %d days", removed, audit.RETENTION_DAYS)
    except Exception:
        log.exception("Tool audit clean-up failed")
