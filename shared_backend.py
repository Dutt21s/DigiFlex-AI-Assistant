from typing import Literal
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
import attachments
import request_context
import extract_backend
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from ddgs import DDGS
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from core.settings import get_settings
from pathlib import Path
import pandas as pd
import re
import shutil
import threading
import os

load_dotenv()

# Chat now runs on OpenAI's GPT-6 Luna (API id "gpt-6-luna") instead of the
# Groq-hosted open-weight model — requires OPENAI_API_KEY in .env. KG_MODEL
# is unrelated to chat: it's the Groq model kg_backend.py falls back to for
# entity extraction when OPENAI_API_KEY isn't set, so it's left as-is.
CHAT_MODEL = "gpt-6-luna"
KG_MODEL = "qwen/qwen3.8-27b"

llm = ChatOpenAI(
    model=CHAT_MODEL,
    streaming=True,
    max_tokens=4000,
    reasoning_effort="none",
)

# Skill routing (DFX-41): one short structured call per turn (intent and the
# choice among the top 5 skills). A small, fast model: on the labelled cases
# gpt-4.1-mini routed 26/26 in ~1.0 s per call (gpt-6-luna ~1.3 s).
# DFX_ROUTER_MODEL overrides it.
ROUTER_MODEL = get_settings().router_model
router_llm = ChatOpenAI(
    model=ROUTER_MODEL,
    max_tokens=300,
    temperature=0,
    timeout=8,
    max_retries=1,
    # Only reasoning models take reasoning_effort (gpt-4.1-mini rejects it).
    **({"reasoning_effort": "none"} if ROUTER_MODEL.startswith(("gpt-5", "gpt-6", "o")) else {}),
)

# Chat titles (DFX-140): a small, fast non-reasoning model by default
# (DFX_TITLE_MODEL, else the router model). The old setup (gpt-6-luna with
# temperature=0.3) was refused by the API on every call ("temperature does not
# support 0.3"), so every chat kept its fallback title.
from core.titles import title_llm_kwargs  # noqa: E402

TITLE_MODEL = get_settings().title_model
title_llm = ChatOpenAI(**title_llm_kwargs(TITLE_MODEL))


# ========== RAG: document ingestion + retrieval ==========

FAISS_INDEX_DIR = "faiss_index"
# Uploads live per user under data/{workspace}/{user}/uploads (storage.py,
# DFX-15). The search index stays one file for now (moving to pgvector in
# DFX-62); every chunk carries its owner and searches filter on it.

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Markdown-aware: splits at headings (pages, slides, sheets, sections) first.
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=1000,
    chunk_overlap=200,
    separators=RecursiveCharacterTextSplitter.get_separators_for_language(Language.MARKDOWN),
)

vectorstore = None
if os.path.exists(FAISS_INDEX_DIR):
    try:
        vectorstore = FAISS.load_local(
            FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )
    except Exception:
        vectorstore = None


def _load_markdown(path: str) -> list[Document]:
    """A stored file as one Markdown Document (see extract_backend)."""
    text = extract_backend.markdown_for(path)
    return [Document(page_content=text, metadata={"source": os.path.basename(path)})] if text.strip() else []


# Supported upload types (safe_paths allows exactly these) → loader. Every
# type goes through the same Markdown conversion (DFX-106).
LOADER_MAP = {ext: _load_markdown for ext in extract_backend.CONVERTERS}


# Uploads, deletes and the startup clean-up all change the index; one at a time.
_index_lock = threading.RLock()


def file_id_of(stored_path: str) -> str:
    """A stored file's stable id: its generated name without the extension
    (DFX-99). Unlike the display name it never changes or repeats."""
    return os.path.splitext(os.path.basename(stored_path))[0]


def ingest_file(file_path: str, source_name: str | None = None) -> int:
    """Convert a stored file to Markdown and index it for RAG. `source_name`
    is the name citations show (files are stored under generated names
    since DFX-11); each chunk also carries the file's file_id, which is what
    scoping and deletes go by (DFX-118)."""
    global vectorstore
    ext = Path(file_path).suffix.lower()
    loader_fn = LOADER_MAP.get(ext)
    if loader_fn is None:
        raise ValueError(f"Unsupported file type: {ext}")

    raw_docs = loader_fn(file_path)
    if not raw_docs:
        return 0
    source = source_name or os.path.basename(file_path)
    ctx = request_context.current()
    for d in raw_docs:
        d.metadata["source"] = source
        d.metadata["file_id"] = file_id_of(file_path)
        d.metadata["workspace_id"] = ctx.workspace_id
        d.metadata["user_id"] = ctx.user_id

    chunks = text_splitter.split_documents(raw_docs)
    if not chunks:
        return 0

    with _index_lock:
        if vectorstore is None:
            vectorstore = FAISS.from_documents(chunks, embeddings)
        else:
            vectorstore.add_documents(chunks)
        vectorstore.save_local(FAISS_INDEX_DIR)
    return len(chunks)


def _owner_of(md: dict) -> tuple[str, str]:
    """A chunk's (workspace, user); chunks from before DFX-15 are the default user's."""
    return (md.get("workspace_id") or request_context.DEFAULT_WORKSPACE_ID,
            md.get("user_id") or request_context.DEFAULT_USER_ID)


def _is_mine(md: dict) -> bool:
    ctx = request_context.current()
    return _owner_of(md) == (ctx.workspace_id, ctx.user_id)


def _remove_chunks(keep) -> int:
    """Delete every indexed chunk whose metadata `keep(md)` rejects; save
    the index (or drop it when empty). Returns the number removed."""
    global vectorstore
    with _index_lock:
        if vectorstore is None:
            return 0
        ids = [i for i, d in vectorstore.docstore._dict.items() if not keep(d.metadata)]
        if not ids:
            return 0
        if len(ids) == vectorstore.index.ntotal:
            clear_documents()
        else:
            vectorstore.delete(ids)
            vectorstore.save_local(FAISS_INDEX_DIR)
        return len(ids)


def indexed_sources() -> set:
    """Names of the current user's files that have chunks in the search index."""
    with _index_lock:
        if vectorstore is None:
            return set()
        return {d.metadata.get("source") for d in vectorstore.docstore._dict.values() if _is_mine(d.metadata)}


def indexed_file_ids() -> set:
    """file_ids of the current user's files that have chunks in the index."""
    with _index_lock:
        if vectorstore is None:
            return set()
        return {d.metadata.get("file_id") for d in vectorstore.docstore._dict.values()
                if _is_mine(d.metadata) and d.metadata.get("file_id")}


def remove_from_index(source_name: str, file_id: str | None = None) -> int:
    """Remove a deleted Space file's chunks, so answers can't use it (DFX-102).
    With a file_id, only that file's chunks (and older chunks without a
    file_id under that name) go; another file with the same name stays."""
    def doomed(md):
        if not _is_mine(md):
            return False
        if file_id is None:
            return md.get("source") == source_name
        return md.get("file_id") == file_id or (not md.get("file_id") and md.get("source") == source_name)

    return _remove_chunks(lambda md: not doomed(md))


def clear_owner_chunks() -> int:
    """Remove all of the current user's chunks (their Space was cleared)."""
    return _remove_chunks(lambda md: not _is_mine(md))


def purge_orphan_chunks(valid) -> int:
    """Remove chunks of files no longer in Space (deleted before DFX-102),
    and chunks labelled with a name the file no longer has (they are
    rebuilt under the current one). `valid` holds (workspace_id, user_id,
    file_id, filename) for every Space file; chunks from before DFX-118
    have no file_id and are matched by name."""
    valid = set(valid)
    names = {(w, u, n) for w, u, _, n in valid}

    def keep(md):
        if md.get("file_id"):
            return (*_owner_of(md), md["file_id"], md.get("source")) in valid
        return (*_owner_of(md), md.get("source")) in names

    return _remove_chunks(keep)


def backfill_chunk_file_ids(file_ids) -> int:
    """Give chunks indexed before DFX-118 their file's file_id. `file_ids`
    maps (workspace_id, user_id, filename) → file_id for every Space file.
    Only metadata changes; nothing is re-embedded. Returns chunks updated."""
    global vectorstore
    with _index_lock:
        if vectorstore is None:
            return 0
        n = 0
        for d in vectorstore.docstore._dict.values():
            md = d.metadata
            if md.get("file_id"):
                continue
            fid = file_ids.get((*_owner_of(md), md.get("source")))
            if fid:
                md["file_id"] = fid
                n += 1
        if n:
            vectorstore.save_local(FAISS_INDEX_DIR)
        return n


def load_attachment_text(attachment) -> str | None:
    """The Markdown of an attached Space document, or None if it is no
    longer in Space. Found by file_id (DFX-118), or by name for a message
    from before DFX-99 (or when given just a name). Read from the copy saved
    at upload, so OCR and parsing don't run again on every turn."""
    # documents_backend imports this module.
    from documents_backend import get_document_path, get_document_path_by_id

    if isinstance(attachment, str):
        path = get_document_path(attachment)
    elif attachment.get("file_id"):
        path = get_document_path_by_id(attachment["file_id"])
    else:
        path = get_document_path(attachment.get("filename") or "")
    if path is None:
        return None
    return extract_backend.markdown_for(path)


def space_file_names() -> list[str]:
    """Names of the current user's Space files (DFX-120)."""
    from documents_backend import list_documents  # documents_backend imports this module

    return [d["filename"] for d in list_documents()]


def clear_documents():
    global vectorstore
    with _index_lock:
        vectorstore = None
        if os.path.exists(FAISS_INDEX_DIR):
            shutil.rmtree(FAISS_INDEX_DIR)


def search_documents(query: str, file_ids: list[str] | None = None, k: int = 4) -> list[Document]:
    """Similarity search over Space; limited to these files (by file_id,
    DFX-118) when given. A filtered search scans the whole index, so other
    documents can't crowd the attached ones out of the results (DFX-99)."""
    if vectorstore is None:
        return []
    # Only the current user's chunks (DFX-15), and only the attached files
    # when there are any (DFX-99). A filtered search scans the whole index.
    allowed = set(file_ids) if file_ids is not None else None
    return vectorstore.similarity_search(
        query,
        k=k,
        filter=lambda md: _is_mine(md) and (allowed is None or md.get("file_id") in allowed),
        fetch_k=max(vectorstore.index.ntotal, k),
    )


def _resolve_scope(entries: list[dict]) -> tuple[list[str], list[str]]:
    """(file_ids still in Space, names of those that are not). An entry
    without a file_id (pre-DFX-99 message, a skill's knowledge file) is
    looked up by its name."""
    from documents_backend import find_document  # documents_backend imports this module

    ids, gone = [], []
    for e in entries:
        doc = find_document(file_id=e["file_id"]) if e.get("file_id") else find_document(filename=e.get("filename"))
        if doc is None:
            gone.append(e.get("filename") or "a file")
        elif doc["file_id"] not in ids:
            ids.append(doc["file_id"])
    return ids, gone


@tool
def retrieve_documents(query: str, config: RunnableConfig,
                       scope: Literal["attached", "space"] = "attached") -> str:
    """Search the user's uploaded documents (PDF, Word, Excel, PowerPoint,
    images, text files, etc.) for information relevant to the query. Use
    this whenever the question could relate to something the user uploaded.
    In a conversation with attached files it searches only those files;
    pass scope="space" to search all of the user's Space instead, but only
    when the user explicitly asks for that or names a file that is not
    attached."""
    attached = attachments.scoped_files(config)
    # Attached files first; all of Space only on the user's request (DFX-120).
    whole_space = bool(attached) and scope == "space"
    scope = None if whole_space else attached
    gone_note = ""
    file_ids = None
    if scope:
        file_ids, gone = _resolve_scope(scope)
        if gone:
            gone_note = ("\n\nThese attached files are no longer in Space: " + ", ".join(gone)
                         + ". Tell the user if the question depends on them.")
        if not file_ids:
            return ("The attached files are no longer in Space: " + ", ".join(gone)
                    + ". Tell the user; do not answer from other files.")
    if vectorstore is None:
        return "No documents have been uploaded yet."

    results = search_documents(query, file_ids)
    if not results:
        if scope:
            return ("Nothing relevant was found in the attached files ("
                    + ", ".join(e["filename"] for e in scope) + "). Tell the user the attached files don't cover "
                    "this; do not answer from other files. Only if the user asked about their Space or "
                    "named a file that is not attached, search again with scope=\"space\"." + gone_note)
        return "No relevant information found in the uploaded documents."

    formatted = []
    if whole_space:
        names = {e["filename"] for e in attached}
        others = sorted({d.metadata.get("source", "unknown") for d in results} - names)
        formatted.append(
            "Searched all of the user's Space, as they asked. "
            + (f"Files that are not attached to this conversation: {', '.join(others)}. "
               "Say in the answer that these came from their Space." if others
               else "Only the attached files matched.")
        )
    for doc in results:
        source = doc.metadata.get("source", "unknown")
        citation_tag = f"(📄 {source})"
        formatted.append(
            f"{citation_tag}\n{doc.page_content}\n"
            f"[Citation tag for this content — copy it exactly, right after the "
            f"sentence that uses it: {citation_tag}]"
        )
    return "\n\n---\n\n".join(formatted) + gone_note


@tool
def web_search(query: str) -> str:
    """Search the web for current information. Each result comes with a
    ready-to-use citation tag — copy it exactly, immediately after whichever
    sentence in your answer uses that result."""
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as e:
        return f"Web search failed: {e}"

    if not results:
        return "No results found."

    formatted = []
    for r in results:
        # Titles and snippets come from the pages themselves: collapse their
        # whitespace so a snippet can't fake another result (with its own
        # link) by containing the separator (DFX-76).
        title = re.sub(r"\s+", " ", str(r.get("title") or "Untitled")).replace("](", "] (").strip()
        href = re.sub(r"\s+", "", str(r.get("href") or ""))
        body = re.sub(r"\s+", " ", str(r.get("body") or "")).strip()
        citation_tag = f"[{title}]({href})"
        formatted.append(
            f"{citation_tag}\n{body}\n"
            f"[Citation tag for this content — copy it exactly, right after the "
            f"sentence that uses it: {citation_tag}]"
        )
    return "\n\n---\n\n".join(formatted)


# Kept as `search_tool` so langgraph_backend.py doesn't
# need to change its import.
search_tool = web_search


# ========== Data Analysis tool (for the Data Analysis skill) ==========
#
# Deliberately a fixed allowlist of pandas operations, never arbitrary code
# execution — "analyze_data" never evals or execs a string the LLM wrote.

_DATA_ANALYSIS_EXTS = {".csv", ".xlsx", ".xls"}


# UTF-8 (a BOM is skipped), then Excel's Windows encoding, then Latin-1,
# which accepts any byte, so a CSV always loads (DFX-114). Numbers are
# ASCII in all of them; only accented text can differ.
CSV_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def read_csv_any_encoding(path) -> pd.DataFrame:
    for encoding in CSV_ENCODINGS[:-1]:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding=CSV_ENCODINGS[-1])


def _read_dataframe(filename: str) -> pd.DataFrame:
    # Look the stored path up in the Space registry — never join a
    # model-chosen name onto UPLOAD_DIR (DFX-11: prompt injection could
    # otherwise read any CSV/Excel file on disk).
    from documents_backend import get_document_path
    path = get_document_path(filename)
    if path is None:
        raise FileNotFoundError(f"'{filename}' was not found in Space.")
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        return read_csv_any_encoding(path)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"'{filename}' isn't a CSV or Excel file (analyze_data only supports those).")


@tool
def analyze_data(filename: str, operation: str, column: str = "", group_by: str = "") -> str:
    """Run a bounded, safe analysis on an uploaded CSV or Excel file from
    Space — never arbitrary code, only a fixed set of operations. filename
    must exactly match a file already uploaded to Space. operation must be
    one of: 'summary' (shape, column names/types, first rows), 'describe'
    (numeric summary statistics for all columns, or just `column` if given),
    'value_counts' (requires `column` — counts of each distinct value),
    'correlation' (numeric correlation matrix across all columns),
    'groupby_mean' or 'groupby_sum' (requires `column` and `group_by` —
    aggregates `column` grouped by `group_by`)."""
    try:
        df = _read_dataframe(filename)
    except Exception as e:
        return str(e)

    try:
        if operation == "summary":
            buf = (
                f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n\n"
                f"Columns and types:\n{df.dtypes.to_string()}\n\n"
                f"First rows:\n{df.head(5).to_string(index=False)}"
            )
            return buf

        if operation == "describe":
            target = df[[column]] if column and column in df.columns else df
            return target.describe(include="all").to_string()

        if operation == "value_counts":
            if not column or column not in df.columns:
                return f"'{column}' is not a column in this file. Columns: {', '.join(df.columns)}"
            return df[column].value_counts().to_string()

        if operation == "correlation":
            numeric = df.select_dtypes(include="number")
            if numeric.empty:
                return "No numeric columns to correlate."
            return numeric.corr().to_string()

        if operation in ("groupby_mean", "groupby_sum"):
            if not column or not group_by or column not in df.columns or group_by not in df.columns:
                return (
                    f"'{operation}' needs a valid `column` and `group_by`. "
                    f"Columns available: {', '.join(df.columns)}"
                )
            grouped = df.groupby(group_by)[column]
            result = grouped.mean() if operation == "groupby_mean" else grouped.sum()
            return result.to_string()

        return (
            f"Unknown operation '{operation}'. Use one of: summary, describe, "
            f"value_counts, correlation, groupby_mean, groupby_sum."
        )
    except Exception as e:
        return f"Analysis failed: {e}"