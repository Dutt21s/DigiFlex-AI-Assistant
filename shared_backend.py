from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from functools import lru_cache
import attachments
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from ddgs import DDGS
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from pathlib import Path
from pptx import Presentation
from PIL import Image
import pytesseract
import pandas as pd
import shutil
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

title_llm = ChatOpenAI(
    model=CHAT_MODEL,
    max_tokens=100,
    reasoning_effort="low",
    temperature=0.3,
)


# ========== RAG: document ingestion + retrieval ==========

FAISS_INDEX_DIR = "faiss_index"
UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=1000,
    chunk_overlap=200,
)

vectorstore = None
if os.path.exists(FAISS_INDEX_DIR):
    try:
        vectorstore = FAISS.load_local(
            FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )
    except Exception:
        vectorstore = None


def _load_pdf(path: str) -> list[Document]:
    return PyPDFLoader(path).load()


def _load_docx(path: str) -> list[Document]:
    return Docx2txtLoader(path).load()


def _load_txt(path: str) -> list[Document]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [Document(page_content=f.read(), metadata={"source": os.path.basename(path)})]


def _load_excel(path: str) -> list[Document]:
    docs = []
    sheets = pd.read_excel(path, sheet_name=None)
    for sheet_name, df in sheets.items():
        docs.append(Document(
            page_content=df.to_string(index=False),
            metadata={"source": os.path.basename(path), "sheet": sheet_name},
        ))
    return docs


def _load_csv(path: str) -> list[Document]:
    df = pd.read_csv(path)
    return [Document(page_content=df.to_string(index=False), metadata={"source": os.path.basename(path)})]


def _load_pptx(path: str) -> list[Document]:
    prs = Presentation(path)
    docs = []
    for i, slide in enumerate(prs.slides, start=1):
        text_runs = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    for run in para.runs:
                        text_runs.append(run.text)
        slide_text = "\n".join(text_runs).strip()
        if slide_text:
            docs.append(Document(page_content=slide_text, metadata={"source": os.path.basename(path), "slide": i}))
    return docs


def _load_image(path: str) -> list[Document]:
    text = pytesseract.image_to_string(Image.open(path))
    return [Document(page_content=text, metadata={"source": os.path.basename(path)})] if text.strip() else []


LOADER_MAP = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".doc": _load_docx,
    ".txt": _load_txt,
    ".md": _load_txt,
    ".xlsx": _load_excel,
    ".xls": _load_excel,
    ".csv": _load_csv,
    ".pptx": _load_pptx,
    ".png": _load_image,
    ".jpg": _load_image,
    ".jpeg": _load_image,
}


def ingest_file(file_path: str, source_name: str | None = None) -> int:
    """Index a stored file for RAG. `source_name` is the name citations show
    (files are stored under generated names since DFX-11)."""
    global vectorstore
    ext = Path(file_path).suffix.lower()
    loader_fn = LOADER_MAP.get(ext)
    if loader_fn is None:
        raise ValueError(f"Unsupported file type: {ext}")

    raw_docs = loader_fn(file_path)
    if not raw_docs:
        return 0
    source = source_name or os.path.basename(file_path)
    for d in raw_docs:
        d.metadata["source"] = source

    chunks = text_splitter.split_documents(raw_docs)
    if not chunks:
        return 0

    if vectorstore is None:
        vectorstore = FAISS.from_documents(chunks, embeddings)
    else:
        vectorstore.add_documents(chunks)

    vectorstore.save_local(FAISS_INDEX_DIR)
    return len(chunks)


@lru_cache(maxsize=32)
def _extract_text(path: str, mtime: float) -> str:
    loader_fn = LOADER_MAP.get(Path(path).suffix.lower())
    if loader_fn is None:
        return ""
    docs = loader_fn(path)
    parts = []
    for d in docs:
        label = d.metadata.get("sheet") or (f"Slide {d.metadata['slide']}" if "slide" in d.metadata else None)
        parts.append(f"[{label}]\n{d.page_content}" if label and len(docs) > 1 else d.page_content)
    return "\n\n".join(p for p in parts if p and p.strip())


def load_attachment_text(filename: str) -> str | None:
    """Extracted text of a Space document by its display name, or None if it
    is no longer in Space. Cached per file version (OCR and PDF parsing
    would otherwise run again on every turn)."""
    from documents_backend import get_document_path  # documents_backend imports this module

    path = get_document_path(filename)
    if path is None:
        return None
    return _extract_text(path, os.path.getmtime(path))


def clear_documents():
    global vectorstore
    vectorstore = None
    if os.path.exists(FAISS_INDEX_DIR):
        shutil.rmtree(FAISS_INDEX_DIR)


def search_documents(query: str, files: list[str] | None = None, k: int = 4) -> list[Document]:
    """Similarity search over Space; limited to `files` (display names)
    when given. A filtered search scans the whole index, so other documents
    can't crowd the attached ones out of the results (DFX-99)."""
    if vectorstore is None:
        return []
    if not files:
        return vectorstore.similarity_search(query, k=k)
    allowed = set(files)
    return vectorstore.similarity_search(
        query,
        k=k,
        filter=lambda md: md.get("source") in allowed,
        fetch_k=max(vectorstore.index.ntotal, k),
    )


@tool
def retrieve_documents(query: str, config: RunnableConfig) -> str:
    """Search the user's uploaded documents (PDF, Word, Excel, PowerPoint,
    images, text files, etc.) for information relevant to the query. Use
    this whenever the question could relate to something the user uploaded.
    In a conversation with attached files it searches only those files."""
    files = attachments.scoped_files(config)
    if vectorstore is None:
        return "No documents have been uploaded yet."

    results = search_documents(query, files)
    if not results:
        if files:
            return ("Nothing relevant was found in the attached files ("
                    + ", ".join(files) + "). Tell the user the attached files don't cover this; "
                    "do not answer from other files.")
        return "No relevant information found in the uploaded documents."

    formatted = []
    for doc in results:
        source = doc.metadata.get("source", "unknown")
        citation_tag = f"(📄 {source})"
        formatted.append(
            f"{citation_tag}\n{doc.page_content}\n"
            f"[Citation tag for this content — copy it exactly, right after the "
            f"sentence that uses it: {citation_tag}]"
        )
    return "\n\n---\n\n".join(formatted)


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
        title = r.get("title", "Untitled")
        href = r.get("href", "")
        body = r.get("body", "")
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
        return pd.read_csv(path)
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