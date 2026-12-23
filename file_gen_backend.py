"""
file_gen_backend.py — generate_file tool

Produces downloadable files (PDF, DOCX, XLSX, PPTX, HTML, CSV, TXT, ZIP)
from structured content the LLM provides. Files are saved to generated_files/
and served via GET /api/generated/<filename>.
"""

import csv
import io
import json
import logging
import os
import re
import textwrap
import threading
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

from doc_markdown import parse_markdown

import storage

log = logging.getLogger(__name__)


def generated_dir() -> str:
    """The current user's folder for generated files:
    data/{workspace}/{user}/generated/ (DFX-15)."""
    return storage.generated_dir()


def _safe_name(name: str, ext: str) -> str:
    """Sanitise a suggested filename and ensure it has the right extension."""
    stem = re.sub(r"[^\w\-. ]", "_", name).strip().replace(" ", "_")
    stem = stem or "file"
    if not stem.lower().endswith(ext.lower()):
        stem = f"{stem}{ext}"
    # Avoid collisions
    candidate = os.path.join(generated_dir(), stem)
    if os.path.exists(candidate):
        base = Path(stem).stem
        stem = f"{base}_{uuid.uuid4().hex[:6]}{ext}"
    return stem


def _url(filename: str) -> str:
    return f"/api/generated/{filename}"


# ── PDF ──────────────────────────────────────────────────────────────────────
#
# ReportLab's built-in Helvetica/Courier cover Latin-1 only, so ₹ and Indian
# scripts came out as black boxes (DFX-116). PDFs use the bundled Noto fonts
# (assets/fonts, OFL): Noto Sans for text, Noto Sans Mono for code, and one
# Noto Sans font per Indian script, chosen per run of text. Indian scripts
# are shaped with HarfBuzz so vowel signs and conjuncts sit correctly.

FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
SANS, MONO = "DFXSans", "DFXMono"
# Fallback families, tried in order for characters the main font lacks.
SCRIPT_FONTS = ["Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya", "Tamil", "Telugu", "Kannada", "Malayalam"]

_fonts_lock = threading.Lock()
_fonts: dict | None = None  # family → set of code points it covers; {} if the fonts could not load


def _register_family(family: str, files: dict) -> set:
    """Register one family's faces (missing italics reuse the upright ones)."""
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    names = {}
    for style, fname in files.items():
        name = f"{family}-{style}" if style != "Regular" else family
        pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / fname)))
        names[style] = name
    regular = names["Regular"]
    bold = names.get("Bold", regular)
    italic = names.get("Italic", regular)
    bold_italic = names.get("BoldItalic", bold)
    for b, i, name in ((0, 0, regular), (1, 0, bold), (0, 1, italic), (1, 1, bold_italic)):
        addMapping(family, b, i, name)
        for alias in names.values():  # e.g. <i> inside a bold heading
            addMapping(alias, b, i, name)
    return set(pdfmetrics.getFont(regular).face.charToGlyph)


def pdf_fonts() -> dict:
    """Register the bundled fonts once. Returns {family: covered code points};
    empty if they could not be loaded (PDFs then use Helvetica, as before)."""
    global _fonts
    with _fonts_lock:
        if _fonts is None:
            try:
                fonts = {
                    SANS: _register_family(SANS, {s: f"NotoSans-{s}.ttf" for s in
                                                  ("Regular", "Bold", "Italic", "BoldItalic")}),
                    MONO: _register_family(MONO, {s: f"NotoSansMono-{s}.ttf" for s in ("Regular", "Bold")}),
                }
                for script in SCRIPT_FONTS:
                    fonts[f"DFX{script}"] = _register_family(
                        f"DFX{script}", {s: f"NotoSans{script}-{s}.ttf" for s in ("Regular", "Bold")})
                _fonts = fonts
            except Exception:
                log.exception("Could not load the PDF fonts in %s; PDFs fall back to Helvetica", FONT_DIR)
                _fonts = {}
        return _fonts


_SPACE_RUN = re.compile(r"(\s+)")


def _font_runs(text: str, base: str, fonts: dict) -> list[tuple[str, str]]:
    """Split text into (family, text) runs, one font per word.

    ReportLab shapes each whitespace-separated word with the font of its
    first character, so a word must not mix fonts. A word the base family
    can draw uses it; otherwise the first script family that has every
    character of the word (the bundled script fonts include Latin digits
    and punctuation, so "हिन्दी:" or "₹४२" stays whole). A word no single
    font covers is split per character as a last resort."""
    runs: list[list] = []
    fallbacks = [f for f in fonts if f not in (SANS, MONO)]

    def add(family: str, chunk: str):
        if runs and runs[-1][0] == family:
            runs[-1][1] += chunk
        else:
            runs.append([family, chunk])

    for part in _SPACE_RUN.split(text):
        if not part:
            continue
        cps = {ord(ch) for ch in part}
        if part.isspace() or cps <= fonts[base]:
            add(runs[-1][0] if runs and part.isspace() else base, part)
            continue
        family = next((f for f in fallbacks if cps <= fonts[f]), None)
        if family:
            add(family, part)
            continue
        for ch in part:  # mixed scripts in one word: best effort
            cp = ord(ch)
            add(base if cp in fonts[base] else next((f for f in fallbacks if cp in fonts[f]), base), ch)
    return [(f, t) for f, t in runs]


def _pdf_inline(spans, bold: bool = False) -> str:
    """ReportLab paragraph markup for formatted spans (text is XML-escaped).
    `bold`: the paragraph's own font is bold (headings, table headers)."""
    from xml.sax.saxutils import escape, quoteattr
    fonts = pdf_fonts()
    out = []
    for sp in spans:
        if fonts:
            base = MONO if sp.code else SANS
            # A script font is named with its weight: <font face> would
            # otherwise reset the bold of <b> or of a heading.
            weight = "-Bold" if (bold or sp.bold) else ""
            t = "".join(escape(run) if family == base else f'<font face="{family}{weight}">{escape(run)}</font>'
                        for family, run in _font_runs(sp.text, base, fonts))
        else:
            t = escape(sp.text)
        if sp.code:
            t = f'<font face="{MONO if fonts else "Courier"}">{t}</font>'
        if sp.bold:
            t = f"<b>{t}</b>"
        if sp.italic:
            t = f"<i>{t}</i>"
        if sp.link and re.match(r"^(https?:|mailto:)", sp.link):
            t = f'<a href={quoteattr(sp.link)} color="#1a56db"><u>{t}</u></a>'
        out.append(t)
    return "".join(out)


def _make_pdf(content: str, filename: str) -> str:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    fname = _safe_name(filename, ".pdf")
    path = os.path.join(generated_dir(), fname)

    doc = SimpleDocTemplate(
        path, pagesize=A4,
        leftMargin=2.5 * cm, rightMargin=2.5 * cm,
        topMargin=2.5 * cm, bottomMargin=2.5 * cm,
    )
    styles = getSampleStyleSheet()
    # The bundled Unicode fonts, shaped (DFX-116); Helvetica if they failed to load.
    fonts = pdf_fonts()
    regular, bold = (SANS, f"{SANS}-Bold") if fonts else ("Helvetica", "Helvetica-Bold")
    font = {"fontName": regular, "bulletFontName": regular, "shaping": 1 if fonts else 0}
    heading_font = {**font, "fontName": bold}
    headings = {
        1: ParagraphStyle("H1", parent=styles["Heading1"], fontSize=18, spaceBefore=6, spaceAfter=10, **heading_font),
        2: ParagraphStyle("H2", parent=styles["Heading2"], fontSize=14, spaceBefore=10, spaceAfter=6, **heading_font),
        3: ParagraphStyle("H3", parent=styles["Heading3"], fontSize=12, spaceBefore=8, spaceAfter=4, **heading_font),
        4: ParagraphStyle("H4", parent=styles["Heading4"], fontSize=11, spaceBefore=6, spaceAfter=4, **heading_font),
    }
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=11, leading=16, spaceAfter=8, **font)
    cell = ParagraphStyle("Cell", parent=body, fontSize=10, leading=13, spaceAfter=0)

    def list_style(level: int) -> ParagraphStyle:
        indent = 14 + level * 16
        return ParagraphStyle(f"List{level}", parent=body, leftIndent=indent, bulletIndent=indent - 11, spaceAfter=3)

    story, counters = [], {}
    for block in parse_markdown(content):
        if block.kind == "heading":
            story.append(Paragraph(_pdf_inline(block.spans, bold=True), headings[block.level]))
        elif block.kind == "paragraph":
            story.append(Paragraph(_pdf_inline(block.spans), body))
        elif block.kind == "bullet":
            story.append(Paragraph(_pdf_inline(block.spans), list_style(block.level),
                                   bulletText="•" if block.level % 2 == 0 else "–"))
        elif block.kind == "number":
            key = (block.list_id, block.level)
            # A new parent item restarts the numbering of its sub-list.
            for k in [k for k in counters if k[0] == block.list_id and k[1] > block.level]:
                del counters[k]
            counters[key] = counters.get(key, 0) + 1
            story.append(Paragraph(_pdf_inline(block.spans), list_style(block.level),
                                   bulletText=f"{counters[key]}."))
        elif block.kind == "table":
            data = [[Paragraph(f"<b>{_pdf_inline(c, bold=True)}</b>" if r == 0 else _pdf_inline(c), cell) for c in row]
                    for r, row in enumerate(block.rows)]
            ncols = len(block.rows[0])
            table = Table(data, colWidths=[doc.width / ncols] * ncols, repeatRows=1)
            table.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bfbfbf")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f0ee")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story += [table, Spacer(1, 8)]
        elif block.kind == "rule":
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cccccc"),
                                    spaceBefore=6, spaceAfter=10))

    if not story:
        story.append(Spacer(1, 6))
    doc.build(story)
    return fname


# ── DOCX ─────────────────────────────────────────────────────────────────────

def _docx_add_runs(paragraph, spans):
    from docx.shared import RGBColor
    for sp in spans:
        run = paragraph.add_run(sp.text)
        run.bold = sp.bold or None
        run.italic = sp.italic or None
        if sp.code:
            run.font.name = "Courier New"
        if sp.link:
            run.underline = True
            run.font.color.rgb = RGBColor(0x1A, 0x56, 0xDB)


def _docx_restarted_num(doc, style_name: str) -> int:
    """A fresh numbering instance of a list style, so each separate numbered
    list in the document starts again at 1."""
    numbering = doc.part.numbering_part.element
    style_num_id = doc.styles[style_name].element.pPr.numPr.numId.val
    abstract_id = numbering.num_having_numId(style_num_id).abstractNumId.val
    num = numbering.add_num(abstract_id)
    num.add_lvlOverride(ilvl=0).add_startOverride(1)
    return num.numId


def _make_docx(content: str, filename: str) -> str:
    from docx import Document
    from docx.shared import Pt

    fname = _safe_name(filename, ".docx")
    path = os.path.join(generated_dir(), fname)

    doc = Document()
    # Paragraph spacing comes from the style, not from empty paragraphs.
    doc.styles["Normal"].paragraph_format.space_after = Pt(8)

    list_nums = {}  # (list_id, level) -> numId
    for block in parse_markdown(content):
        if block.kind == "heading":
            p = doc.add_heading(level=block.level)
            _docx_add_runs(p, block.spans)
        elif block.kind == "paragraph":
            _docx_add_runs(doc.add_paragraph(), block.spans)
        elif block.kind == "bullet":
            style = "List Bullet" if block.level == 0 else f"List Bullet {min(block.level + 1, 3)}"
            _docx_add_runs(doc.add_paragraph(style=style), block.spans)
        elif block.kind == "number":
            style = "List Number" if block.level == 0 else f"List Number {min(block.level + 1, 3)}"
            p = doc.add_paragraph(style=style)
            key = (block.list_id, block.level)
            if key not in list_nums:
                list_nums[key] = _docx_restarted_num(doc, style)
            # A new parent item restarts its sub-list.
            for k in [k for k in list_nums if k[0] == block.list_id and k[1] > block.level]:
                del list_nums[k]
            p._p.get_or_add_pPr().get_or_add_numPr().get_or_add_numId().val = list_nums[key]
            _docx_add_runs(p, block.spans)
        elif block.kind == "table":
            rows, ncols = block.rows, len(block.rows[0])
            table = doc.add_table(rows=len(rows), cols=ncols)
            table.style = "Table Grid"
            for r, row in enumerate(rows):
                for c, spans in enumerate(row):
                    cell_p = table.cell(r, c).paragraphs[0]
                    if r == 0:
                        spans = [type(sp)(sp.text, True, sp.italic, sp.code, sp.link) for sp in spans]
                    _docx_add_runs(cell_p, spans)
            doc.add_paragraph()
        elif block.kind == "rule":
            # A real horizontal rule: a bottom border on an empty paragraph.
            from docx.oxml import OxmlElement
            from docx.oxml.ns import qn
            p = doc.add_paragraph()
            border = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "1"), ("w:color", "BFBFBF")):
                bottom.set(qn(k), v)
            border.append(bottom)
            p._p.get_or_add_pPr().append(border)

    doc.save(path)
    return fname


# ── XLSX ─────────────────────────────────────────────────────────────────────

def _make_xlsx(content: str, filename: str) -> str:
    """
    content should be JSON: either
      - a list of dicts (rows with headers from keys), or
      - {"sheets": {"Sheet1": [...], "Sheet2": [...]}}
    Falls back to treating each line as a tab-separated row.
    """
    import openpyxl
    from openpyxl.styles import Font

    fname = _safe_name(filename, ".xlsx")
    path = os.path.join(generated_dir(), fname)

    wb = openpyxl.Workbook()

    try:
        data = json.loads(content)
    except (json.JSONDecodeError, ValueError):
        # Plain text fallback: tab-separated lines
        ws = wb.active
        ws.title = "Sheet1"
        for line in content.splitlines():
            if line.strip():
                ws.append(line.split("\t") if "\t" in line else [line])
        wb.save(path)
        return fname

    if isinstance(data, list):
        sheets = {"Sheet1": data}
    elif isinstance(data, dict) and "sheets" in data:
        sheets = data["sheets"]
    else:
        sheets = {"Sheet1": [data]}

    wb.remove(wb.active)
    for sheet_name, rows in sheets.items():
        ws = wb.create_sheet(title=str(sheet_name)[:31])
        if not rows:
            continue
        if isinstance(rows[0], dict):
            headers = list(rows[0].keys())
            ws.append(headers)
            for cell in ws[1]:
                cell.font = Font(bold=True)
            for row in rows:
                ws.append([row.get(h, "") for h in headers])
        else:
            for row in rows:
                ws.append(row if isinstance(row, list) else [row])

    wb.save(path)
    return fname


# ── PPTX ─────────────────────────────────────────────────────────────────────

def _make_pptx(content: str, filename: str) -> str:
    """
    content: JSON list of slide objects:
      [{"title": "...", "body": "bullet1\nbullet2"}, ...]
    Falls back to splitting on '---' slide separators.
    """
    from pptx import Presentation
    from pptx.util import Inches, Pt

    fname = _safe_name(filename, ".pptx")
    path = os.path.join(generated_dir(), fname)

    prs = Presentation()
    blank_layout = prs.slide_layouts[1]  # Title and Content

    try:
        slides_data = json.loads(content)
        if not isinstance(slides_data, list):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        # Fallback: split on '---'
        slides_data = []
        for block in content.split("---"):
            lines = [l.strip() for l in block.strip().splitlines() if l.strip()]
            if lines:
                slides_data.append({"title": lines[0], "body": "\n".join(lines[1:])})

    for slide_info in slides_data:
        slide = prs.slides.add_slide(blank_layout)
        title_ph = slide.shapes.title
        body_ph = slide.placeholders[1]

        if title_ph:
            title_ph.text = slide_info.get("title", "")
        tf = body_ph.text_frame
        tf.clear()
        body_text = slide_info.get("body", "")
        for i, bullet in enumerate(body_text.splitlines()):
            if bullet.strip():
                if i == 0:
                    tf.paragraphs[0].text = bullet.strip()
                else:
                    tf.add_paragraph().text = bullet.strip()

    prs.save(path)
    return fname


# ── HTML ─────────────────────────────────────────────────────────────────────

def _make_html(content: str, filename: str) -> str:
    fname = _safe_name(filename, ".html")
    path = os.path.join(generated_dir(), fname)
    # If content is already a full HTML doc, write as-is; otherwise wrap it.
    if content.strip().lower().startswith("<!doctype") or content.strip().lower().startswith("<html"):
        html = content
    else:
        # Convert basic markdown to HTML
        import re as _re
        lines = []
        for line in content.splitlines():
            s = line.strip()
            if s.startswith("# "):
                lines.append(f"<h1>{s[2:]}</h1>")
            elif s.startswith("## "):
                lines.append(f"<h2>{s[3:]}</h2>")
            elif s.startswith("### "):
                lines.append(f"<h3>{s[4:]}</h3>")
            elif s.startswith("- ") or s.startswith("* "):
                lines.append(f"<li>{s[2:]}</li>")
            elif s:
                lines.append(f"<p>{s}</p>")
            else:
                lines.append("")
        body = "\n".join(lines)
        html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{font-family:system-ui,sans-serif;max-width:800px;margin:40px auto;padding:0 20px;line-height:1.6;color:#222}}h1,h2,h3{{color:#111}}li{{margin:4px 0}}</style>
</head>
<body>{body}</body>
</html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return fname


# ── CSV ──────────────────────────────────────────────────────────────────────

def _make_csv(content: str, filename: str) -> str:
    fname = _safe_name(filename, ".csv")
    path = os.path.join(generated_dir(), fname)

    try:
        rows_data = json.loads(content)
        if isinstance(rows_data, list) and rows_data and isinstance(rows_data[0], dict):
            headers = list(rows_data[0].keys())
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=headers)
                w.writeheader()
                w.writerows(rows_data)
            return fname
    except (json.JSONDecodeError, ValueError):
        pass

    # Plain text: write as-is
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return fname


# ── TXT ──────────────────────────────────────────────────────────────────────

def _make_txt(content: str, filename: str) -> str:
    fname = _safe_name(filename, ".txt")
    path = os.path.join(generated_dir(), fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return fname


# ── ZIP ──────────────────────────────────────────────────────────────────────

def _make_zip(content: str, filename: str) -> str:
    """
    content: JSON list of {"filename": "...", "content": "..."}
    Each entry becomes a file inside the zip.
    """
    fname = _safe_name(filename, ".zip")
    path = os.path.join(generated_dir(), fname)

    try:
        files = json.loads(content)
        if not isinstance(files, list):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        files = [{"filename": "content.txt", "content": content}]

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for entry in files:
            zf.writestr(entry.get("filename", "file.txt"), entry.get("content", ""))

    return fname


# ── Dispatch ─────────────────────────────────────────────────────────────────

_MAKERS = {
    "pdf":  _make_pdf,
    "docx": _make_docx,
    "xlsx": _make_xlsx,
    "pptx": _make_pptx,
    "html": _make_html,
    "csv":  _make_csv,
    "txt":  _make_txt,
    "zip":  _make_zip,
}


@tool
def generate_file(file_type: str, filename: str, content: str) -> str:
    """Generate a downloadable file and return a markdown download link.

    Use this whenever the user asks to create, export, save, or download
    any document or file — resumes, reports, spreadsheets, presentations,
    data exports, code archives, etc.

    Args:
        file_type: One of: pdf, docx, xlsx, pptx, html, csv, txt, zip
        filename:  Suggested filename WITHOUT extension (e.g. "resume", "report_q1")
        content:   The file's content.
                   • pdf / docx: markdown — # to #### headings, **bold**,
                     *italic*, `code`, [links](https://…), - bullets and
                     1. numbered lists (indent 2 spaces to nest), | pipe |
                     tables with a |---| header separator, and --- rules.
                     These become real Word/PDF formatting.
                   • html / txt: plain text or basic markdown
                     (use # for H1, ## for H2, - for bullets)
                   • xlsx: JSON list of dicts (rows) or
                     {"sheets": {"Sheet1": [...]}} for multi-sheet
                   • pptx: JSON list of {"title": "...", "body": "bullet\\nbullet"}
                   • csv:  JSON list of dicts, or raw CSV text
                   • zip:  JSON list of {"filename": "...", "content": "..."}

    Returns a markdown link the user can click to download the file.
    Always include this link verbatim in your reply.
    """
    ft = file_type.lower().lstrip(".")
    if ft not in _MAKERS:
        return (
            f"Unsupported file_type '{file_type}'. "
            f"Supported: {', '.join(_MAKERS)}."
        )
    try:
        fname = _MAKERS[ft](content, filename)
        url = _url(fname)
        return (
            f"✅ File ready: [{fname}]({url})\n\n"
            f"[⬇ Download {fname}]({url})"
        )
    except Exception as e:
        return f"File generation failed: {e}"
