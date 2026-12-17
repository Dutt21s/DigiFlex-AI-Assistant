"""
File → Markdown conversion (DFX-106).

Every uploaded file is converted to Markdown once, when it is uploaded, and
the result is saved as `extracted_md/<stored name>.md` (outside
uploaded_docs/, which holds only uploads). Search
indexing, attached-file answers and the knowledge graph all read that one
copy, so slow steps such as OCR run once per file, and the model always gets
the document's structure: headings, lists, tables as Markdown tables, and one
section per page, slide or sheet.

Scanned PDFs (pages that are only an image) are read with OCR (Tesseract).
Audio and video are not supported.
"""
import json
import logging
import os
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

# Pages with less text than this are treated as scanned and OCR'd.
MIN_PAGE_TEXT_CHARS = 25
EXTRACT_DIR = "extracted_md"


# ---------- helpers ----------

def _cell(value) -> str:
    text = "" if value is None else str(value)
    if text.lower() == "nan":
        return ""
    return " ".join(text.split()).replace("|", "\\|")


def markdown_table(rows: list[list]) -> str:
    """Rows (first row = header) as a Markdown table."""
    rows = [[_cell(v) for v in r] for r in rows if any(_cell(v) for v in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(h or " " for h in header) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def _ocr(image) -> str:
    import pytesseract

    try:
        return pytesseract.image_to_string(image).strip()
    except Exception as e:  # missing tesseract binary, unreadable image
        log.warning("OCR failed: %s", e)
        return ""


def _sections(parts: list[tuple[str, str]]) -> str:
    """Join (heading, body) parts; headings only when there is more than one."""
    parts = [(h, b.strip()) for h, b in parts if b and b.strip()]
    if len(parts) == 1:
        return parts[0][1]
    return "\n\n".join(f"## {h}\n\n{b}" for h, b in parts)


# ---------- converters ----------

def pdf_to_markdown(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    parts = []
    for n, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            log.warning("Text extraction failed on page %d of %s: %s", n, path, e)
            text = ""
        if len(text.strip()) < MIN_PAGE_TEXT_CHARS:
            # A scanned page: read the text from its images.
            ocr = []
            try:
                images = list(page.images)
            except Exception as e:
                log.warning("Could not read images on page %d of %s: %s", n, path, e)
                images = []
            for img in images:
                try:
                    ocr.append(_ocr(img.image))
                except Exception as e:
                    log.warning("Could not decode an image on page %d of %s: %s", n, path, e)
            ocr_text = "\n\n".join(t for t in ocr if t)
            if len(ocr_text.strip()) > len(text.strip()):
                text = ocr_text
        parts.append((f"Page {n}", text))
    return _sections(parts)


def docx_to_markdown(path: str) -> str:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(path)
    out = []
    for block in doc.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(block, doc)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            if style == "Title":
                out.append(f"# {text}")
            elif style.startswith("Heading"):
                level = "".join(ch for ch in style if ch.isdigit())
                out.append("#" * min(int(level or 1) + 1, 6) + f" {text}")
            elif "List Number" in style:
                out.append(f"1. {text}")
            elif "List" in style:
                out.append(f"- {text}")
            else:
                out.append(text)
        elif tag == "tbl":
            table = Table(block, doc)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            md = markdown_table(rows)
            if md:
                out.append(md)
    return "\n\n".join(out)


def pptx_to_markdown(path: str) -> str:
    from pptx import Presentation

    prs = Presentation(path)
    parts = []
    for n, slide in enumerate(prs.slides, 1):
        lines = []
        title_shape = slide.shapes.title
        title = title_shape.text.strip() if title_shape is not None and title_shape.has_text_frame else ""
        if title:
            lines.append(f"### {title}")
        for shape in slide.shapes:
            if shape is title_shape:
                continue
            if getattr(shape, "has_table", False) and shape.has_table:
                rows = [[c.text for c in r.cells] for r in shape.table.rows]
                lines.append(markdown_table(rows))
            elif shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = "".join(r.text for r in para.runs).strip()
                    if text:
                        lines.append(("  " * para.level) + f"- {text}" if para.level else text)
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"Speaker notes: {notes}")
        parts.append((f"Slide {n}", "\n\n".join(l for l in lines if l)))
    return "\n\n".join(f"## {h}\n\n{b}" for h, b in parts if b.strip())


def _frame_to_markdown(df) -> str:
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty:
        return ""
    return markdown_table([list(map(str, df.columns))] + df.astype(object).values.tolist())


def xlsx_to_markdown(path: str) -> str:
    import pandas as pd

    sheets = pd.read_excel(path, sheet_name=None)
    return "\n\n".join(
        f"## Sheet: {name}\n\n{md}" for name, df in sheets.items() if (md := _frame_to_markdown(df))
    )


def csv_to_markdown(path: str, sep: str = ",") -> str:
    import pandas as pd

    return _frame_to_markdown(pd.read_csv(path, sep=sep, encoding_errors="replace"))


def tsv_to_markdown(path: str) -> str:
    return csv_to_markdown(path, sep="\t")


def text_to_markdown(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def json_to_markdown(path: str) -> str:
    raw = text_to_markdown(path)
    try:
        raw = json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
    except ValueError:
        pass
    return f"```json\n{raw}\n```"


def image_to_markdown(path: str) -> str:
    from PIL import Image

    with Image.open(path) as img:
        img.load()
        return _ocr(img.convert("RGB") if img.mode not in ("RGB", "L") else img)


CONVERTERS: dict[str, Callable[[str], str]] = {
    ".pdf": pdf_to_markdown,
    ".docx": docx_to_markdown,
    ".pptx": pptx_to_markdown,
    ".xlsx": xlsx_to_markdown,
    ".csv": csv_to_markdown,
    ".tsv": tsv_to_markdown,
    ".txt": text_to_markdown,
    ".md": text_to_markdown,
    ".json": json_to_markdown,
    ".png": image_to_markdown,
    ".jpg": image_to_markdown,
    ".jpeg": image_to_markdown,
    ".webp": image_to_markdown,
    ".gif": image_to_markdown,
    ".bmp": image_to_markdown,
    ".tif": image_to_markdown,
    ".tiff": image_to_markdown,
}


# ---------- the stored Markdown copy ----------

def to_markdown(path: str) -> str:
    """Convert a file to Markdown (no caching). Raises ValueError for an
    unsupported type; other errors mean the file could not be read."""
    convert = CONVERTERS.get(Path(path).suffix.lower())
    if convert is None:
        raise ValueError(f"Unsupported file type: {Path(path).suffix.lower()}")
    return convert(path).strip()


def sidecar_path(path: str) -> str:
    """Where a stored upload's Markdown is kept. Built from the generated
    stored name only, never from a user-supplied name. A file in a user's
    data/{workspace}/{user}/uploads/ gets its copy in the sibling extracted/
    folder (DFX-15); anything else uses EXTRACT_DIR."""
    folder = os.path.dirname(os.path.normpath(path))
    if os.path.basename(folder) == "uploads":
        return os.path.join(os.path.dirname(folder), "extracted", os.path.basename(path) + ".md")
    return os.path.join(EXTRACT_DIR, os.path.basename(path) + ".md")


def markdown_for(path: str) -> str:
    """The file's Markdown, from its saved copy when that is up to date,
    otherwise converted now and saved for next time."""
    sidecar = sidecar_path(path)
    try:
        if os.path.getmtime(sidecar) >= os.path.getmtime(path):
            with open(sidecar, "r", encoding="utf-8") as f:
                return f.read()
    except OSError:
        pass
    text = to_markdown(path)
    os.makedirs(os.path.dirname(sidecar), exist_ok=True)
    tmp = sidecar + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, sidecar)
    return text


def remove_sidecar(path: str) -> None:
    try:
        os.remove(sidecar_path(path))
    except FileNotFoundError:
        pass
