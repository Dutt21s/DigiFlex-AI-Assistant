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
OCR has limits (DFX-117): at most MAX_OCR_PAGES scanned pages per file (the
Markdown says which pages were not read), OCR_TIMEOUT_S per page, and no
image larger than MAX_IMAGE_PIXELS is decoded. Audio and video are not
supported.
"""
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

# Pages with less text than this are treated as scanned and OCR'd.
MIN_PAGE_TEXT_CHARS = 25
EXTRACT_DIR = "extracted_md"


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def max_ocr_pages() -> int:
    """Scanned pages OCR'd per file; later ones are noted as not read."""
    return _env_int("MAX_OCR_PAGES", 50)


def ocr_timeout_s() -> int:
    """Seconds of OCR allowed per page."""
    return _env_int("OCR_TIMEOUT_S", 30)


# No image above this many pixels is decoded (about 12,000 × 7,500, far
# beyond a 600-dpi A4 scan); bigger ones are treated as unreadable.
MAX_IMAGE_PIXELS = 90_000_000


class ImageTooLarge(ValueError):
    pass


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


def _limit_pillow() -> None:
    """Make Pillow refuse oversized images too: it raises
    DecompressionBombError above twice this, and only warns below."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def _ocr(image, timeout: float = 0) -> str:
    import pytesseract

    try:
        return pytesseract.image_to_string(image, timeout=timeout).strip()
    except Exception as e:  # missing tesseract binary, timeout, unreadable image
        log.warning("OCR failed: %s", e)
        return ""


def _pdf_image_pixels(page) -> int:
    """The largest image on a PDF page, in pixels, read from the image
    dictionaries without decoding anything (pypdf decodes in full)."""
    largest = 0
    seen = set()

    def walk(resources, depth=0):
        nonlocal largest
        if depth > 5 or resources is None:
            return
        xobjects = resources.get_object().get("/XObject")
        if xobjects is None:
            return
        for ref in xobjects.get_object().values():
            obj = ref.get_object()
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            subtype = obj.get("/Subtype")
            if subtype == "/Image":
                try:
                    largest = max(largest, int(obj.get("/Width", 0)) * int(obj.get("/Height", 0)))
                except (TypeError, ValueError):
                    pass
            elif subtype == "/Form":
                walk(obj.get("/Resources"), depth + 1)

    try:
        walk(page.get("/Resources"))
    except Exception as e:
        log.warning("Could not read image sizes on a PDF page: %s", e)
    return largest


def _page_ranges(pages: list[int]) -> str:
    """[51, 52, 53, 60] → "51–53, 60"."""
    out, start = [], None
    for i, n in enumerate(pages):
        if start is None:
            start = n
        if i + 1 == len(pages) or pages[i + 1] != n + 1:
            out.append(str(start) if start == n else f"{start}–{n}")
            start = None
    return ", ".join(out)


def _sections(parts: list[tuple[str, str]]) -> str:
    """Join (heading, body) parts; headings only when there is more than one."""
    parts = [(h, b.strip()) for h, b in parts if b and b.strip()]
    if len(parts) == 1:
        return parts[0][1]
    return "\n\n".join(f"## {h}\n\n{b}" for h, b in parts)


# ---------- converters ----------

def _ocr_pdf_page(page, n: int, path: str) -> str:
    """OCR a scanned page's images within the per-page time limit."""
    if _pdf_image_pixels(page) > MAX_IMAGE_PIXELS:
        log.warning("Skipping OCR on page %d of %s: an image is larger than %d pixels", n, path, MAX_IMAGE_PIXELS)
        return ""
    _limit_pillow()
    deadline = time.monotonic() + ocr_timeout_s()
    ocr = []
    try:
        images = list(page.images)
    except Exception as e:  # includes Pillow's DecompressionBombError
        log.warning("Could not read images on page %d of %s: %s", n, path, e)
        images = []
    for img in images:
        left = deadline - time.monotonic()
        if left <= 0:
            log.warning("OCR time limit reached on page %d of %s", n, path)
            break
        try:
            ocr.append(_ocr(img.image, timeout=left))
        except Exception as e:
            log.warning("Could not decode an image on page %d of %s: %s", n, path, e)
    return "\n\n".join(t for t in ocr if t)


def pdf_to_markdown(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    parts, not_read = [], []
    ocr_budget = max_ocr_pages()
    for n, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            log.warning("Text extraction failed on page %d of %s: %s", n, path, e)
            text = ""
        if len(text.strip()) < MIN_PAGE_TEXT_CHARS:
            # A scanned page: read the text from its images, while the
            # file's OCR allowance lasts.
            if ocr_budget <= 0:
                not_read.append(n)
            else:
                ocr_budget -= 1
                ocr_text = _ocr_pdf_page(page, n, path)
                if len(ocr_text.strip()) > len(text.strip()):
                    text = ocr_text
        parts.append((f"Page {n}", text))
    md = _sections(parts)
    if not_read:
        label = "Page" if len(not_read) == 1 else "Pages"
        note = (f"> Note: {label} {_page_ranges(not_read)} of {len(reader.pages)} were not read: they are scanned "
                f"images, and only the first {max_ocr_pages()} scanned pages of a file are read with OCR.")
        md = f"{note}\n\n{md}" if md else note
    return md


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

    _limit_pillow()
    # Image.open reads only the header, so the size is checked before any
    # pixels are decoded (a decompression bomb, DFX-117).
    with Image.open(path) as img:
        width, height = img.size
        if width * height > MAX_IMAGE_PIXELS:
            raise ImageTooLarge(f"The image is too large to read ({width} × {height} pixels).")
        img.load()
        return _ocr(img.convert("RGB") if img.mode not in ("RGB", "L") else img, timeout=ocr_timeout_s())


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


# One lock per file, so a file asked for while it is being converted (e.g.
# indexed in the background and opened at once) is converted once and the
# second caller waits for that copy (DFX-117).
_convert_locks: dict[str, threading.Lock] = {}
_convert_locks_guard = threading.Lock()


def _convert_lock(path: str) -> threading.Lock:
    key = os.path.abspath(path)
    with _convert_locks_guard:
        return _convert_locks.setdefault(key, threading.Lock())


def _fresh_sidecar(path: str, sidecar: str):
    try:
        if os.path.getmtime(sidecar) >= os.path.getmtime(path):
            with open(sidecar, "r", encoding="utf-8") as f:
                return f.read()
    except OSError:
        pass
    return None


def markdown_for(path: str) -> str:
    """The file's Markdown, from its saved copy when that is up to date,
    otherwise converted now and saved for next time."""
    sidecar = sidecar_path(path)
    text = _fresh_sidecar(path, sidecar)
    if text is not None:
        return text
    with _convert_lock(path):
        text = _fresh_sidecar(path, sidecar)
        if text is not None:
            return text
        return _convert_and_save(path, sidecar)


def _convert_and_save(path: str, sidecar: str) -> str:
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
