"""
file_gen_backend.py — generate_file tool

Produces downloadable files (PDF, DOCX, XLSX, PPTX, HTML, CSV, TXT, ZIP)
from structured content the LLM provides. Files are saved to generated_files/
and served via GET /api/generated/<filename>.
"""

import csv
import io
import json
import os
import re
import textwrap
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

GENERATED_DIR = "generated_files"
os.makedirs(GENERATED_DIR, exist_ok=True)


def _safe_name(name: str, ext: str) -> str:
    """Sanitise a suggested filename and ensure it has the right extension."""
    stem = re.sub(r"[^\w\-. ]", "_", name).strip().replace(" ", "_")
    stem = stem or "file"
    if not stem.lower().endswith(ext.lower()):
        stem = f"{stem}{ext}"
    # Avoid collisions
    candidate = os.path.join(GENERATED_DIR, stem)
    if os.path.exists(candidate):
        base = Path(stem).stem
        stem = f"{base}_{uuid.uuid4().hex[:6]}{ext}"
    return stem


def _url(filename: str) -> str:
    return f"/api/generated/{filename}"


# ── PDF ──────────────────────────────────────────────────────────────────────

def _make_pdf(content: str, filename: str) -> str:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    fname = _safe_name(filename, ".pdf")
    path = os.path.join(GENERATED_DIR, fname)

    doc = SimpleDocTemplate(
        path, pagesize=A4,
        leftMargin=2.5 * cm, rightMargin=2.5 * cm,
        topMargin=2.5 * cm, bottomMargin=2.5 * cm,
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, spaceAfter=10)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=11, leading=16, spaceAfter=6)

    story = []
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 6))
        elif stripped.startswith("## "):
            story.append(Paragraph(stripped[3:], h2))
        elif stripped.startswith("# "):
            story.append(Paragraph(stripped[2:], h1))
        else:
            # Escape XML special chars for ReportLab
            safe = stripped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            story.append(Paragraph(safe, body))

    doc.build(story)
    return fname


# ── DOCX ─────────────────────────────────────────────────────────────────────

def _make_docx(content: str, filename: str) -> str:
    from docx import Document
    from docx.shared import Pt

    fname = _safe_name(filename, ".docx")
    path = os.path.join(GENERATED_DIR, fname)

    doc = Document()
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            doc.add_paragraph("")
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:], level=2)
        elif stripped.startswith("# "):
            doc.add_heading(stripped[2:], level=1)
        elif stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph(stripped[2:], style="List Bullet")
        else:
            doc.add_paragraph(stripped)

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
    path = os.path.join(GENERATED_DIR, fname)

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
    path = os.path.join(GENERATED_DIR, fname)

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
    path = os.path.join(GENERATED_DIR, fname)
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
    path = os.path.join(GENERATED_DIR, fname)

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
    path = os.path.join(GENERATED_DIR, fname)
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
    path = os.path.join(GENERATED_DIR, fname)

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
                   • pdf / docx / html / txt: plain text or markdown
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
