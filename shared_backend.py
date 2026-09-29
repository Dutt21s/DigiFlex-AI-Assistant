from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_groq import ChatGroq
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

CHAT_MODEL = "openai/gpt-oss-20b"
KG_MODEL = "qwen/qwen3.8-27b"

llm = ChatGroq(
    model=CHAT_MODEL,
    streaming=True,
    max_tokens=4000,
    reasoning_effort="low",
)

title_llm = ChatGroq(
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
    ".pptx": _load_pptx,
    ".png": _load_image,
    ".jpg": _load_image,
    ".jpeg": _load_image,
}


def ingest_file(file_path: str) -> int:
    global vectorstore
    ext = Path(file_path).suffix.lower()
    loader_fn = LOADER_MAP.get(ext)
    if loader_fn is None:
        raise ValueError(f"Unsupported file type: {ext}")

    raw_docs = loader_fn(file_path)
    if not raw_docs:
        return 0

    chunks = text_splitter.split_documents(raw_docs)
    if not chunks:
        return 0

    if vectorstore is None:
        vectorstore = FAISS.from_documents(chunks, embeddings)
    else:
        vectorstore.add_documents(chunks)

    vectorstore.save_local(FAISS_INDEX_DIR)
    return len(chunks)


def clear_documents():
    global vectorstore
    vectorstore = None
    if os.path.exists(FAISS_INDEX_DIR):
        shutil.rmtree(FAISS_INDEX_DIR)


@tool
def retrieve_documents(query: str) -> str:
    """Search the user's uploaded documents (PDF, Word, Excel, PowerPoint,
    images, text files, etc.) for information relevant to the query. Use
    this whenever the question could relate to something the user uploaded."""
    if vectorstore is None:
        return "No documents have been uploaded yet."

    results = vectorstore.similarity_search(query, k=4)
    if not results:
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


# Kept as `search_tool` so tasks_backend.py and langgraph_backend.py don't
# need to change their imports.
search_tool = web_search