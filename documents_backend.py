import sqlite3
import os
from datetime import datetime, timezone
from shared_backend import ingest_file as _ingest_file_rag, clear_documents as _clear_vectorstore, UPLOAD_DIR

DOCS_DB_PATH = "chatbot.db"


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


def upload_and_register(filename: str, file_bytes) -> int:
    """Saves a file into Space, indexes it for RAG, and records it in the
    registry. Returns the number of RAG chunks indexed."""
    file_path = os.path.join(UPLOAD_DIR, filename)
    with open(file_path, "wb") as f:
        f.write(file_bytes)

    num_chunks = _ingest_file_rag(file_path)

    conn = _get_conn()
    conn.execute(
        "INSERT OR REPLACE INTO documents (filename, file_path, uploaded_at, rag_chunks) VALUES (?, ?, ?, ?)",
        (filename, file_path, datetime.now(timezone.utc).isoformat(), num_chunks),
    )
    conn.commit()
    conn.close()
    return num_chunks


def list_documents() -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT filename, file_path, uploaded_at, rag_chunks FROM documents ORDER BY uploaded_at DESC"
    ).fetchall()
    conn.close()
    return [{"filename": r[0], "file_path": r[1], "uploaded_at": r[2], "rag_chunks": r[3]} for r in rows]


def remove_document(filename: str):
    """Removes a file from Space and deletes it from disk. Its already-
    embedded RAG chunks remain in the shared FAISS index — FAISS has no
    targeted-delete here; use clear_all_documents() for a full reset."""
    conn = _get_conn()
    row = conn.execute("SELECT file_path FROM documents WHERE filename = ?", (filename,)).fetchone()
    conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))
    conn.commit()
    conn.close()
    if row and os.path.exists(row[0]):
        os.remove(row[0])


def clear_all_documents():
    _clear_vectorstore()
    conn = _get_conn()
    conn.execute("DELETE FROM documents")
    conn.commit()
    conn.close()