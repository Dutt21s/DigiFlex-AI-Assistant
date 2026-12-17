"""
file_preview_backend.py — HTML previews of generated files (DFX-68).

The file viewer can show PDF, HTML, TXT and CSV natively. For the Office
formats and ZIP archives that generate_file also produces, this module
renders a readable, self-contained HTML preview server-side, using the
same libraries that create those files (python-docx, openpyxl,
python-pptx, zipfile). It is a content preview, not a pixel-perfect
render: fonts, images and exact layout are not reproduced.

Every piece of file content is HTML-escaped, and the page contains no
scripts; the API also serves it with a CSP that forbids them and the
viewer loads it in a fully sandboxed iframe.
"""

import html
import zipfile
from pathlib import Path

PREVIEWABLE = {".docx", ".xlsx", ".pptx", ".zip"}

MAX_SHEET_ROWS = 500
MAX_SHEET_COLS = 50
MAX_ZIP_ENTRIES = 1000

# Served alongside every preview: no scripts, no network, inline styles only.
PREVIEW_CSP = "default-src 'none'; style-src 'unsafe-inline'"


class PreviewError(Exception):
    """The file exists but could not be read as its type (corrupt, etc.)."""


def _e(value) -> str:
    return html.escape("" if value is None else str(value))


_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; padding: 28px 32px 48px; font: 14px/1.65 -apple-system, "Segoe UI", Roboto, sans-serif;
       color: #2b2b2b; background: #fff; }
h1, h2, h3, h4 { line-height: 1.3; margin: 1.2em 0 .5em; }
h1 { font-size: 22px; } h2 { font-size: 18px; } h3 { font-size: 16px; } h4 { font-size: 14px; }
p { margin: 0 0 .8em; }
ul, ol { margin: 0 0 .8em; padding-left: 24px; }
table { border-collapse: collapse; margin: 0 0 1em; font-size: 13px; }
th, td { border: 1px solid #ddd; padding: 5px 8px; text-align: left; vertical-align: top; }
th { background: #f4f4f2; font-weight: 600; }
.meta { color: #777; font-size: 12px; margin-bottom: 18px; }
.note { color: #777; font-size: 12px; font-style: italic; }
.sheet-nav { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
.sheet-nav a { border: 1px solid #ddd; border-radius: 6px; padding: 3px 10px; color: #333;
               text-decoration: none; font-size: 12px; }
.sheet { overflow-x: auto; margin-bottom: 24px; }
.sheet td.num { text-align: right; font-variant-numeric: tabular-nums; }
.rowhead { background: #f8f8f6; color: #999; text-align: right; font-size: 11px; }
.slide { border: 1px solid #e2e2de; border-radius: 10px; padding: 18px 22px; margin-bottom: 18px;
         box-shadow: 0 1px 4px rgba(0,0,0,.04); }
.slide-no { color: #999; font-size: 11px; letter-spacing: .05em; text-transform: uppercase; }
.slide h2 { margin-top: .3em; }
.error { margin-top: 40px; text-align: center; color: #555; }
"""


def _page(title: str, body: str, meta: str = "") -> str:
    meta_html = f'<div class="meta">{_e(meta)}</div>' if meta else ""
    return (
        "<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
        f"<title>{_e(title)}</title><style>{_CSS}</style></head>"
        f"<body>{meta_html}{body}</body></html>"
    )


def error_page(filename: str, message: str) -> str:
    return _page(filename, f'<div class="error"><p>{_e(message)}</p>'
                           '<p class="note">You can still download the file from the button above.</p></div>')


# ── DOCX ─────────────────────────────────────────────────────────────────────

def _runs_html(paragraph) -> str:
    parts = []
    for run in paragraph.runs:
        text = _e(run.text)
        if not text:
            continue
        if run.bold:
            text = f"<strong>{text}</strong>"
        if run.italic:
            text = f"<em>{text}</em>"
        if run.underline:
            text = f"<u>{text}</u>"
        parts.append(text)
    return "".join(parts) if parts else _e(paragraph.text)


def _list_kind(paragraph):
    """'ul', 'ol' or None, from the style name or Word numbering."""
    style = (paragraph.style.name or "").lower() if paragraph.style is not None else ""
    if "list number" in style:
        return "ol"
    if "list" in style and ("bullet" in style or "paragraph" in style):
        return "ul"
    ppr = paragraph._p.pPr
    if ppr is not None and ppr.numPr is not None:
        return "ul"
    return None


def _table_html(rows) -> str:
    """rows: list of lists of already-escaped cell HTML; first row is the header."""
    if not rows:
        return ""
    head, *body = rows
    out = ["<table><thead><tr>", "".join(f"<th>{c}</th>" for c in head), "</tr></thead><tbody>"]
    for r in body:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def render_docx(path: Path) -> str:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = Document(str(path))
    except Exception as e:  # python-docx raises a variety of errors on bad files
        raise PreviewError("This Word document could not be read.") from e

    out, open_list = [], None

    def close_list():
        nonlocal open_list
        if open_list:
            out.append(f"</{open_list}>")
            open_list = None

    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, doc)
            content = _runs_html(p)
            kind = _list_kind(p)
            if kind:
                if open_list != kind:
                    close_list()
                    out.append(f"<{kind}>")
                    open_list = kind
                out.append(f"<li>{content}</li>")
                continue
            close_list()
            if not content.strip():
                continue
            style = (p.style.name or "") if p.style is not None else ""
            if style == "Title":
                out.append(f"<h1>{content}</h1>")
            elif style.startswith("Heading"):
                level = style.replace("Heading", "").strip()
                level = min(int(level), 4) if level.isdigit() else 2
                out.append(f"<h{level}>{content}</h{level}>")
            else:
                out.append(f"<p>{content}</p>")
        elif tag == "tbl":
            close_list()
            table = Table(child, doc)
            out.append(_table_html([[_e(c.text) for c in row.cells] for row in table.rows]))
    close_list()

    body = "".join(out) or '<p class="note">This document is empty.</p>'
    return _page(path.name, body)


# ── XLSX ─────────────────────────────────────────────────────────────────────

def _cell_html(value) -> str:
    cls = ' class="num"' if isinstance(value, (int, float)) and not isinstance(value, bool) else ""
    return f"<td{cls}>{_e(value)}</td>"


def render_xlsx(path: Path) -> str:
    import openpyxl

    try:
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    except Exception as e:
        raise PreviewError("This spreadsheet could not be read.") from e

    try:
        sheets = wb.worksheets
        out = []
        if len(sheets) > 1:
            out.append('<nav class="sheet-nav">' + "".join(
                f'<a href="#sheet-{i}">{_e(ws.title)}</a>' for i, ws in enumerate(sheets)) + "</nav>")
        for i, ws in enumerate(sheets):
            out.append(f'<h2 id="sheet-{i}">{_e(ws.title)}</h2>')
            rows = list(ws.iter_rows(max_row=MAX_SHEET_ROWS + 1, max_col=MAX_SHEET_COLS, values_only=True))
            truncated = len(rows) > MAX_SHEET_ROWS
            rows = rows[:MAX_SHEET_ROWS]
            # Drop fully empty trailing columns / rows.
            rows = [r for r in rows if any(v not in (None, "") for v in r)]
            if not rows:
                out.append('<p class="note">This sheet is empty.</p>')
                continue
            width = max(max((j + 1 for j, v in enumerate(r) if v not in (None, "")), default=0) for r in rows)
            rows = [list(r[:width]) + [None] * (width - len(r[:width])) for r in rows]
            head, *body = rows
            html_rows = ['<div class="sheet"><table><thead><tr><th class="rowhead"></th>'
                         + "".join(f"<th>{_e(v)}</th>" for v in head) + "</tr></thead><tbody>"]
            for n, r in enumerate(body, start=2):
                html_rows.append(f'<tr><td class="rowhead">{n}</td>' + "".join(_cell_html(v) for v in r) + "</tr>")
            html_rows.append("</tbody></table></div>")
            out.append("".join(html_rows))
            if truncated:
                out.append(f'<p class="note">Showing the first {MAX_SHEET_ROWS} rows. Download the file to see all of it.</p>')
    finally:
        wb.close()

    meta = f"{len(sheets)} sheet{'s' if len(sheets) != 1 else ''}"
    return _page(path.name, "".join(out), meta)


# ── PPTX ─────────────────────────────────────────────────────────────────────

def _iter_shapes(shapes):
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(shape.shapes)
        else:
            yield shape


def _text_frame_html(tf) -> str:
    items = []
    for para in tf.paragraphs:
        text = _e("".join(r.text for r in para.runs) or para.text)
        if text.strip():
            items.append((para.level, text))
    if not items:
        return ""
    if len(items) == 1 and items[0][0] == 0:
        return f"<p>{items[0][1]}</p>"
    return "<ul>" + "".join(
        f'<li style="margin-left:{lvl * 18}px">{t}</li>' for lvl, t in items) + "</ul>"


def render_pptx(path: Path) -> str:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    try:
        prs = Presentation(str(path))
    except Exception as e:
        raise PreviewError("This presentation could not be read.") from e

    out = []
    slides = list(prs.slides)
    for n, slide in enumerate(slides, start=1):
        title_shape = slide.shapes.title
        parts = [f'<div class="slide-no">Slide {n}</div>']
        if title_shape is not None and title_shape.has_text_frame and title_shape.text_frame.text.strip():
            parts.append(f"<h2>{_e(title_shape.text_frame.text)}</h2>")
        images = 0
        for shape in _iter_shapes(slide.shapes):
            if title_shape is not None and shape.shape_id == title_shape.shape_id:
                continue
            if getattr(shape, "has_table", False) and shape.has_table:
                parts.append(_table_html([[_e(c.text) for c in row.cells] for row in shape.table.rows]))
            elif shape.has_text_frame:
                parts.append(_text_frame_html(shape.text_frame))
            elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                images += 1
        if images:
            parts.append(f'<p class="note">{images} image{"s" if images > 1 else ""} not shown in preview.</p>')
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append(f'<p class="note">Notes: {_e(slide.notes_slide.notes_text_frame.text)}</p>')
        out.append(f'<section class="slide">{"".join(parts)}</section>')

    body = "".join(out) or '<p class="note">This presentation has no slides.</p>'
    meta = f"{len(slides)} slide{'s' if len(slides) != 1 else ''}"
    return _page(path.name, body, meta)


# ── ZIP ──────────────────────────────────────────────────────────────────────

def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def render_zip(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as zf:
            entries = [i for i in zf.infolist() if not i.is_dir()]
    except (zipfile.BadZipFile, OSError) as e:
        raise PreviewError("This archive could not be read.") from e

    shown = entries[:MAX_ZIP_ENTRIES]
    rows = [["File", "Size"]] + [[_e(i.filename), _e(_size(i.file_size))] for i in shown]
    body = _table_html(rows) if shown else '<p class="note">This archive is empty.</p>'
    if len(entries) > MAX_ZIP_ENTRIES:
        body += f'<p class="note">Showing the first {MAX_ZIP_ENTRIES} of {len(entries)} files.</p>'
    total = sum(i.file_size for i in entries)
    meta = f"{len(entries)} file{'s' if len(entries) != 1 else ''} · {_size(total)} uncompressed"
    return _page(path.name, body, meta)


_RENDERERS = {".docx": render_docx, ".xlsx": render_xlsx, ".pptx": render_pptx, ".zip": render_zip}


def render_preview(path: Path) -> str:
    """HTML preview for a previewable file. Raises PreviewError if the file
    can't be read, ValueError if its type has no preview."""
    renderer = _RENDERERS.get(path.suffix.lower())
    if renderer is None:
        raise ValueError(f"No preview for {path.suffix or 'this file type'}")
    return renderer(path)
