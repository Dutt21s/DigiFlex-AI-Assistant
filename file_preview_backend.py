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
import re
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
.slide { border: 1px solid #e2e2de; border-radius: 10px; padding: 18px 22px; margin-bottom: 18px;
         box-shadow: 0 1px 4px rgba(0,0,0,.04); }
.slide-no { color: #999; font-size: 11px; letter-spacing: .05em; text-transform: uppercase; }
.slide h2 { margin-top: .3em; }
.error { margin-top: 40px; text-align: center; color: #555; }
"""


def _page(title: str, body: str, meta: str = "", extra_css: str = "") -> str:
    meta_html = f'<div class="meta">{_e(meta)}</div>' if meta else ""
    return (
        "<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
        f"<title>{_e(title)}</title><style>{_CSS}{extra_css}</style></head>"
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
# Rendered Excel-like (DFX-70): column letters and row numbers, cell fonts,
# fills, alignment, merged cells, column widths and common number formats.
# Sheet tabs switch with CSS :target only — the page stays script-free.

MAX_STYLED_BYTES = 15 * 1024 * 1024  # bigger workbooks use the fast, unstyled read

_XLSX_CSS = """
body { padding: 0 0 44px; }
.meta { padding: 14px 16px 0; }
.sheet-panel { display: none; padding: 12px 16px; overflow: auto; }
.sheet-panel:target, .sheets:not(:has(.sheet-panel:target)) .sheet-panel:first-child { display: block; }
table.xl { border-collapse: collapse; table-layout: fixed; width: max-content; font: 13px/1.35 Calibri, Carlito, "Segoe UI", sans-serif; }
table.xl td, table.xl th { border: 1px solid #e1e1e1; padding: 2px 6px; overflow: hidden; text-overflow: ellipsis;
                           white-space: nowrap; height: 21px; }
table.xl th { background: #f3f3f1; color: #777; font-weight: 400; font-size: 11px; text-align: center; position: sticky; top: 0; }
table.xl th.corner { left: 0; z-index: 2; }
table.xl td.rowhead { background: #f3f3f1; color: #777; font-size: 11px; text-align: center; position: sticky; left: 0; }
table.xl td.wrap { white-space: normal; }
.tabs { position: fixed; left: 0; right: 0; bottom: 0; display: flex; gap: 2px; padding: 6px 10px 0;
        background: #f3f3f1; border-top: 1px solid #ddd; overflow-x: auto; }
.tabs a { padding: 6px 14px; font-size: 12px; color: #333; text-decoration: none; border-radius: 6px 6px 0 0;
          background: #e7e7e4; white-space: nowrap; }
.tabs a:hover { background: #fff; }
"""


def _rgb(color):
    """'#RRGGBB' for an explicit ARGB colour, else None (theme/indexed colours are skipped)."""
    try:
        if color is not None and color.type == "rgb" and isinstance(color.rgb, str) and len(color.rgb) == 8:
            if color.rgb[:2] == "00" and color.rgb[2:] == "000000":
                return None  # openpyxl's "unset" default
            return "#" + color.rgb[2:]
    except AttributeError:
        pass
    return None


def _format_value(value, fmt: str) -> str:
    """A readable rendering of the common Excel number formats."""
    import datetime as _dt
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, _dt.datetime):
        return value.strftime("%Y-%m-%d %H:%M") if (value.hour or value.minute) else value.strftime("%Y-%m-%d")
    if isinstance(value, (_dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, (int, float)):
        f = (fmt or "General").split(";")[0]
        # Locale currency like [$€-x-euro2]: take the symbol, then drop all [...] codes.
        locale_ccy = re.search(r"\[\$([^\-\]]+)", f)
        f = re.sub(r"\[[^\]]*\]", "", f).strip()
        decimals = min(sum(1 for ch in f.split(".")[1] if ch in "0#"), 10) if "." in f else 0
        if "%" in f:
            return f"{value * 100:,.{decimals}f}%" if "," in f else f"{value * 100:.{decimals}f}%"
        currency = locale_ccy.group(1) if locale_ccy else next(
            (c for c in ("$", "€", "£", "₹", "¥") if c in f), "")
        f = f or "General"
        if f == "General":
            text = f"{value:,}" if isinstance(value, int) and abs(value) >= 10000 else (
                str(value) if isinstance(value, int) else f"{value:.10g}")
        elif "," in f or currency:
            text = f"{value:,.{decimals}f}"
        else:
            text = f"{value:.{decimals}f}"
        return f"{currency}{text}" if currency else text
    return str(value)


def _cell_style(cell) -> str:
    css = []
    font, fill, align = cell.font, cell.fill, cell.alignment
    if font is not None:
        if font.b: css.append("font-weight:700")
        if font.i: css.append("font-style:italic")
        if font.u: css.append("text-decoration:underline")
        if font.strike: css.append("text-decoration:line-through")
        if font.sz and float(font.sz) != 11: css.append(f"font-size:{float(font.sz) * 1.2:.0f}px")
        c = _rgb(font.color)
        if c: css.append(f"color:{c}")
    if fill is not None and fill.fill_type == "solid":
        c = _rgb(fill.fgColor)
        if c: css.append(f"background:{c}")
    h = getattr(align, "horizontal", None) if align is not None else None
    if h in ("center", "right", "left", "justify"):
        css.append(f"text-align:{h}")
    elif h in (None, "general") and isinstance(cell.value, (int, float)) and not isinstance(cell.value, bool):
        css.append("text-align:right")
    v = getattr(align, "vertical", None) if align is not None else None
    if v in ("top", "center", "bottom"):
        css.append(f"vertical-align:{'middle' if v == 'center' else v}")
    return ";".join(css)


def _render_sheet_styled(ws) -> tuple[str, bool]:
    from openpyxl.utils import get_column_letter
    max_row = min(ws.max_row or 0, MAX_SHEET_ROWS)
    max_col = min(ws.max_column or 0, MAX_SHEET_COLS)
    if max_row == 0 or max_col == 0 or (max_row == 1 and max_col == 1 and ws.cell(1, 1).value is None):
        return '<p class="note">This sheet is empty.</p>', False

    spans, covered = {}, set()
    for rng in ws.merged_cells.ranges:
        if rng.min_row > max_row or rng.min_col > max_col:
            continue
        spans[(rng.min_row, rng.min_col)] = (min(rng.max_row, max_row) - rng.min_row + 1,
                                             min(rng.max_col, max_col) - rng.min_col + 1)
        for r in range(rng.min_row, min(rng.max_row, max_row) + 1):
            for c in range(rng.min_col, min(rng.max_col, max_col) + 1):
                if (r, c) != (rng.min_row, rng.min_col):
                    covered.add((r, c))

    cols = ['<col style="width:42px">']
    head = ['<th class="corner"></th>']
    for c in range(1, max_col + 1):
        letter = get_column_letter(c)
        width = ws.column_dimensions[letter].width if letter in ws.column_dimensions else None
        px = int((width or 8.43) * 7 + 10)
        cols.append(f'<col style="width:{min(px, 600)}px">')
        head.append(f"<th>{letter}</th>")

    rows = []
    for r in range(1, max_row + 1):
        height = ws.row_dimensions[r].height if r in ws.row_dimensions else None
        tr_style = f' style="height:{int(height * 1.33)}px"' if height else ""
        cells = [f'<td class="rowhead">{r}</td>']
        for c in range(1, max_col + 1):
            if (r, c) in covered:
                continue
            cell = ws.cell(r, c)
            attrs = ""
            if (r, c) in spans:
                rs, cs = spans[(r, c)]
                attrs += (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
            wrap = cell.alignment is not None and cell.alignment.wrap_text
            if wrap:
                attrs += ' class="wrap"'
            style = _cell_style(cell)
            if style:
                attrs += f' style="{_e(style)}"'
            cells.append(f"<td{attrs}>{_e(_format_value(cell.value, cell.number_format))}</td>")
        rows.append(f"<tr{tr_style}>{''.join(cells)}</tr>")

    table = (f'<table class="xl"><colgroup>{"".join(cols)}</colgroup>'
             f'<thead><tr>{"".join(head)}</tr></thead><tbody>{"".join(rows)}</tbody></table>')
    return table, (ws.max_row or 0) > MAX_SHEET_ROWS


def _render_sheet_plain(ws) -> tuple[str, bool]:
    """Fast path for very large workbooks (read-only mode has no styles)."""
    rows = list(ws.iter_rows(max_row=MAX_SHEET_ROWS + 1, max_col=MAX_SHEET_COLS, values_only=True))
    truncated = len(rows) > MAX_SHEET_ROWS
    rows = [r for r in rows[:MAX_SHEET_ROWS] if any(v not in (None, "") for v in r)]
    if not rows:
        return '<p class="note">This sheet is empty.</p>', False
    body = "".join("<tr>" + "".join(f"<td>{_e(_format_value(v, 'General'))}</td>" for v in r) + "</tr>" for r in rows)
    return f'<table class="xl"><tbody>{body}</tbody></table>', truncated


def render_xlsx(path: Path) -> str:
    import openpyxl

    styled = path.stat().st_size <= MAX_STYLED_BYTES
    try:
        wb = openpyxl.load_workbook(str(path), read_only=not styled, data_only=True)
    except Exception as e:
        raise PreviewError("This spreadsheet could not be read.") from e

    try:
        sheets = wb.worksheets
        panels, tabs = [], []
        for i, ws in enumerate(sheets):
            table, truncated = (_render_sheet_styled if styled else _render_sheet_plain)(ws)
            note = (f'<p class="note">Showing the first {MAX_SHEET_ROWS} rows. Download the file to see all of it.</p>'
                    if truncated else "")
            panels.append(f'<section class="sheet-panel" id="sheet-{i}">{table}{note}</section>')
            tabs.append(f'<a href="#sheet-{i}">{_e(ws.title)}</a>')
    finally:
        wb.close()

    meta = f"{len(sheets)} sheet{'s' if len(sheets) != 1 else ''}"
    if not styled:
        meta += " · large file, shown without formatting"
    body = f'<div class="sheets">{"".join(panels)}</div><nav class="tabs">{"".join(tabs)}</nav>'
    return _page(path.name, body, meta, extra_css=_XLSX_CSS)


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
