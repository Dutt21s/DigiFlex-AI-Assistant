"""
Space: the registry of uploaded documents.

Since DFX-11, uploaded files are stored under a generated name
(`uploaded_docs/<uuid><ext>`) and the name the user sees lives only in the
`documents.filename` column. Nothing builds a path from a client-supplied
name any more: callers look the stored path up with get_document_path(),
which also refuses any stored path that resolves outside UPLOAD_DIR.
"""
import logging
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import BinaryIO, Optional, Union

from shared_backend import ingest_file as _ingest_file_rag, clear_documents as _clear_vectorstore, UPLOAD_DIR
import extract_backend
from safe_paths import UploadTooLarge, check_extension, clean_display_name, max_upload_bytes, stored_path_inside

DOCS_DB_PATH = "chatbot.db"
CHUNK_SIZE = 1024 * 1024
log = logging.getLogger(__name__)


def _get_conn():
    conn = sqlite3.connect(DOCS_DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            filename TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            rag_chunks INTEGER DEFAULT 0
        )
    """)
    return conn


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
    UPLOAD_DIR/<uuid><ext>. Returns (display_name, stored_path).

    Raises ValueError for a bad name or type (nothing is written) and
    UploadTooLarge past the size limit (the partial file is removed).
    """
    display_name = clean_display_name(raw_name)
    ext = check_extension(display_name)
    limit = max_bytes if max_bytes is not None else max_upload_bytes()

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    stored_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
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
    existing = {r[0] for r in conn.execute("SELECT filename FROM documents")}
    if name not in existing:
        return name
    stem, ext = os.path.splitext(name)
    n = 2
    while f"{stem} ({n}){ext}" in existing:
        n += 1
    return f"{stem} ({n}){ext}"


def upload_and_register(display_name: str, file_path: str) -> tuple[str, int]:
    """Register an already-stored file (see store_upload), index it for RAG
    and return (final_display_name, rag_chunks). A name already in Space
    gets a " (2)" suffix — no upload ever replaces another. On failure the
    stored file and its registry row are removed."""
    conn = _get_conn()
    try:
        name = _unique_name(conn, display_name)
        conn.execute(
            "INSERT INTO documents (filename, file_path, uploaded_at, rag_chunks) VALUES (?, ?, ?, 0)",
            (name, file_path, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        try:
            num_chunks = _ingest_file_rag(file_path, source_name=name)
        except BaseException:
            conn.execute("DELETE FROM documents WHERE filename = ?", (name,))
            conn.commit()
            _discard(file_path, extract_backend.sidecar_path(file_path))
            raise
        conn.execute("UPDATE documents SET rag_chunks = ? WHERE filename = ?", (num_chunks, name))
        conn.commit()
        return name, num_chunks
    finally:
        conn.close()


def save_and_register(raw_name: str, data: Union[bytes, BinaryIO]) -> tuple[str, int]:
    """store_upload + upload_and_register, for callers holding the bytes."""
    display_name, path = store_upload(raw_name, data)
    return upload_and_register(display_name, path)


# ---------- lookups ----------

def file_id_for(stored_path: str) -> str:
    """A document's stable id: its generated stored name without the
    extension (DFX-99). Unlike the display name, it never changes."""
    return os.path.splitext(os.path.basename(stored_path))[0]


def list_documents() -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT filename, file_path, uploaded_at, rag_chunks FROM documents ORDER BY uploaded_at DESC"
    ).fetchall()
    conn.close()
    return [
        {"filename": r[0], "file_id": file_id_for(r[1]), "file_path": r[1], "uploaded_at": r[2], "rag_chunks": r[3]}
        for r in rows
    ]


def find_document(file_id: Optional[str] = None, filename: Optional[str] = None) -> Optional[dict]:
    """The Space document with this file_id (preferred) or display name."""
    for d in list_documents():
        if (file_id and d["file_id"] == file_id) or (not file_id and filename and d["filename"] == filename):
            return d
    return None


def get_document_path(display_name: str) -> Optional[str]:
    """The stored path for a document in Space, or None if there is no such
    document, its file is gone, or its stored path points outside UPLOAD_DIR."""
    conn = _get_conn()
    row = conn.execute("SELECT file_path FROM documents WHERE filename = ?", (display_name,)).fetchone()
    conn.close()
    if not row:
        return None
    path = row[0]
    if not stored_path_inside(UPLOAD_DIR, path):
        log.warning("Refusing document %r: stored path %r is outside %s", display_name, path, UPLOAD_DIR)
        return None
    return path if os.path.isfile(path) else None


def remove_document(filename: str):
    """Removes a file from Space and deletes it from disk — but only if its
    stored path is inside UPLOAD_DIR. Its already-embedded RAG chunks remain
    in the shared FAISS index (FAISS has no targeted delete here; use
    clear_all_documents() for a full reset)."""
    conn = _get_conn()
    row = conn.execute("SELECT file_path FROM documents WHERE filename = ?", (filename,)).fetchone()
    conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))
    conn.commit()
    conn.close()
    if not row:
        return
    if not stored_path_inside(UPLOAD_DIR, row[0]):
        log.warning("Not deleting %r: stored path is outside %s", row[0], UPLOAD_DIR)
        return
    if os.path.isfile(row[0]):
        os.remove(row[0])
    extract_backend.remove_sidecar(row[0])


def clear_all_documents():
    _clear_vectorstore()
    conn = _get_conn()
    conn.execute("DELETE FROM documents")
    conn.commit()
    conn.close()


def audit_stored_paths() -> list[dict]:
    """Log (and return) registry rows whose stored path resolves outside
    UPLOAD_DIR — e.g. written by a traversal upload before DFX-11."""
    bad = [d for d in list_documents() if not stored_path_inside(UPLOAD_DIR, d["file_path"])]
    for d in bad:
        log.warning("Document %r has a stored path outside %s: %r", d["filename"], UPLOAD_DIR, d["file_path"])
    return bad


def reindex_unreadable() -> list[str]:
    """Index documents that produced no text when uploaded, e.g. scanned
    PDFs before OCR was added (DFX-106). Returns the names now indexed."""
    fixed = []
    for d in list_documents():
        if d["rag_chunks"]:
            continue
        path = get_document_path(d["filename"])
        if path is None:
            continue
        try:
            chunks = _ingest_file_rag(path, source_name=d["filename"])
        except Exception as e:
            log.warning("Could not re-index %r: %s", d["filename"], e)
            continue
        if chunks:
            conn = _get_conn()
            conn.execute("UPDATE documents SET rag_chunks = ? WHERE filename = ?", (chunks, d["filename"]))
            conn.commit()
            conn.close()
            fixed.append(d["filename"])
    if fixed:
        log.info("Re-indexed documents that had no text before: %s", ", ".join(fixed))
    return fixed
