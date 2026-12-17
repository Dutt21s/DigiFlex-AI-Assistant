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
"""
import hashlib
import logging
import os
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


def register_upload(display_name: str, file_path: str) -> dict:
    """Register an already-stored file (see store_upload), index it for RAG
    and return its Space entry (see list_documents) plus "duplicate".

    A file whose content is already in Space reuses that entry: the new copy
    is discarded and nothing is indexed twice (DFX-102). A different file
    with a name already in Space gets a " (2)" suffix — no upload ever
    replaces another. On failure the stored file and its row are removed."""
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
            "INSERT INTO documents (workspace_id, user_id, filename, file_path, uploaded_at, rag_chunks, size, content_hash) "
            "VALUES (?, ?, ?, ?, ?, 0, ?, ?)",
            (*_owner(), name, file_path, datetime.now(timezone.utc).isoformat(), os.path.getsize(file_path), digest),
        )
        conn.commit()
        try:
            num_chunks = _ingest_file_rag(file_path, source_name=name)
        except BaseException:
            conn.execute(f"DELETE FROM documents WHERE {OWNER} AND filename = ?", (*_owner(), name))
            conn.commit()
            _discard(file_path, extract_backend.sidecar_path(file_path))
            raise
        conn.execute(f"UPDATE documents SET rag_chunks = ? WHERE {OWNER} AND filename = ?", (num_chunks, *_owner(), name))
        conn.commit()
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
    return os.path.splitext(os.path.basename(stored_path))[0]


def _size_of(path: str, stored: Optional[int]) -> Optional[int]:
    if stored is not None:
        return stored
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def list_documents() -> list[dict]:
    """The current user's Space, newest first. `status` is "ready" when text
    was indexed, or "no_text" when none could be read (DFX-102)."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT filename, file_path, uploaded_at, rag_chunks, size, source_thread_id "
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
            "status": "ready" if r[3] else "no_text",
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
    path = row[0]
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
    shared_backend.remove_from_index(filename)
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
    indexed = shared_backend.indexed_sources()
    fixed = []
    for d in list_documents():
        if d["filename"] in indexed:
            continue
        path = get_document_path(d["filename"])
        if path is None:
            continue
        try:
            chunks = _ingest_file_rag(path, source_name=d["filename"])
        except Exception as e:
            log.warning("Could not re-index %r: %s", d["filename"], e)
            continue
        conn = _get_conn()
        conn.execute(f"UPDATE documents SET rag_chunks = ? WHERE {OWNER} AND filename = ?", (chunks, *_owner(), d["filename"]))
        conn.commit()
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
    chunks of files no longer in Space, fill in metadata, and index every
    Space file that is missing from search (DFX-102, DFX-106)."""
    try:
        valid = set()
        for ctx in owners():
            with request_context.use(ctx):
                valid |= {(ctx.workspace_id, ctx.user_id, d["filename"]) for d in list_documents()}
        removed = shared_backend.purge_orphan_chunks(valid)
        if removed:
            log.info("Removed %d search chunks of files no longer in Space", removed)
    except Exception:
        log.exception("Space clean-up failed")
    for ctx in owners():
        with request_context.use(ctx):
            try:
                backfill_metadata()
            except Exception:
                log.exception("Space metadata backfill failed for %s/%s", ctx.workspace_id, ctx.user_id)
            reindex_missing()
