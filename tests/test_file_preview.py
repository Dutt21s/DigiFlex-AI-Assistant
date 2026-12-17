"""
HTML previews of generated files (DFX-68).

    .venv/bin/python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import file_preview_backend as fp  # noqa: E402

EVIL = '<script>alert(1)</script><img src=x onerror=alert(2)>'


class PreviewRenderTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="preview-test-"))

    def assert_safe(self, html: str):
        self.assertNotIn("<script", html.lower())
        self.assertNotIn("<img", html.lower())
        self.assertIn("&lt;script&gt;", html)

    def test_docx(self):
        from docx import Document
        d = Document()
        d.add_heading("Quarterly Report", level=1)
        p = d.add_paragraph("Revenue grew ")
        p.add_run("strongly").bold = True
        d.add_paragraph("First point", style="List Bullet")
        d.add_paragraph("Second point", style="List Bullet")
        d.add_paragraph("Step one", style="List Number")
        t = d.add_table(rows=2, cols=2)
        t.cell(0, 0).text, t.cell(0, 1).text = "Region", "Sales"
        t.cell(1, 0).text, t.cell(1, 1).text = "EU", "42"
        d.add_paragraph(EVIL)
        path = self.dir / "report.docx"
        d.save(path)

        html = fp.render_preview(path)
        self.assertIn("<h1>Quarterly Report</h1>", html)
        self.assertIn("<strong>strongly</strong>", html)
        self.assertIn("<ul><li>First point</li><li>Second point</li></ul>", html)
        self.assertIn("<ol><li>Step one</li></ol>", html)
        self.assertIn("<th>Region</th>", html)
        self.assertIn("<td>42</td>", html)
        # Body order is kept: heading before the table.
        self.assertLess(html.index("Quarterly Report"), html.index("Region"))
        self.assert_safe(html)

    def test_xlsx_multiple_sheets_and_row_cap(self):
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Scores"
        ws.append(["Name", "Score"])
        ws.append(["Alice", 95])
        ws.append([EVIL, 1])
        big = wb.create_sheet("Big")
        for i in range(fp.MAX_SHEET_ROWS + 20):
            big.append([i])
        path = self.dir / "data.xlsx"
        wb.save(path)

        html = fp.render_preview(path)
        self.assertIn("2 sheets", html)
        self.assertIn('<a href="#sheet-0">Scores</a>', html)
        self.assertIn('<a href="#sheet-1">Big</a>', html)
        self.assertIn("<th>A</th><th>B</th>", html)            # Excel-style column letters
        self.assertIn('<td class="rowhead">2</td><td>Alice</td>', html)
        self.assertIn('<td style="text-align:right">95</td>', html)  # numbers align right
        self.assertIn(f"Showing the first {fp.MAX_SHEET_ROWS} rows", html)
        self.assert_safe(html)

    def test_xlsx_formatting(self):
        import datetime
        import openpyxl
        from openpyxl.styles import Alignment, Font, PatternFill
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.merge_cells("A1:C1")
        ws["A1"] = "Report"
        ws["A1"].font = Font(bold=True, color="FF1F4E79")
        ws["A1"].alignment = Alignment(horizontal="center")
        ws["A2"] = "Header"
        ws["A2"].fill = PatternFill("solid", fgColor="FF4472C4")
        ws["A3"], ws["B3"], ws["C3"] = 1234567.5, 0.125, datetime.date(2026, 12, 1)
        ws["A3"].number_format = '"$"#,##0.00'
        ws["B3"].number_format = "0.0%"
        ws.column_dimensions["A"].width = 20
        path = self.dir / "styled.xlsx"
        wb.save(path)

        html = fp.render_preview(path)
        self.assertIn('colspan="3" style="font-weight:700;color:#1F4E79;text-align:center">Report<', html)
        self.assertNotIn("<td></td><td></td></tr><tr><td class=\"rowhead\">2", html)  # merged cells not repeated
        self.assertIn("background:#4472C4", html)
        self.assertIn("$1,234,567.50", html)
        self.assertIn("12.5%", html)
        self.assertIn("2026-12-01", html)
        self.assertIn('<col style="width:150px">', html)       # 20 chars * 7 + 10

    def test_format_value(self):
        f = fp._format_value
        self.assertEqual(f(0.5, "0%"), "50%")
        self.assertEqual(f(1234.5, "#,##0.00"), "1,234.50")
        self.assertEqual(f(3.14159, "0.00"), "3.14")
        self.assertEqual(f(99.9, "[$€-x-euro2] #,##0.00"), "€99.90")
        self.assertEqual(f(True, "General"), "TRUE")
        self.assertEqual(f(None, "General"), "")
        self.assertEqual(f(0.1 + 0.2, "General"), "0.3")

    def test_pptx(self):
        from pptx import Presentation
        from pptx.util import Inches
        prs = Presentation()
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = "Roadmap"
        body = s.placeholders[1].text_frame
        body.text = "Ship previews"
        body.add_paragraph().text = EVIL
        s2 = prs.slides.add_slide(prs.slide_layouts[5])
        s2.shapes.title.text = "Numbers"
        tbl = s2.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
        tbl.cell(0, 0).text, tbl.cell(0, 1).text = "KPI", "Value"
        tbl.cell(1, 0).text, tbl.cell(1, 1).text = "NPS", "61"
        path = self.dir / "deck.pptx"
        prs.save(path)

        html = fp.render_preview(path)
        self.assertIn("2 slides", html)
        self.assertIn("<h2>Roadmap</h2>", html)
        self.assertIn("Ship previews", html)
        self.assertIn("<th>KPI</th>", html)
        self.assertIn("<td>61</td>", html)
        self.assertEqual(html.count("<h2>Roadmap</h2>"), 1)  # title not repeated as body text
        self.assert_safe(html)

    def test_zip(self):
        path = self.dir / "bundle.zip"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("readme.txt", "hello")
            zf.writestr("src/", "")
            zf.writestr(EVIL + ".txt", "x")
        html = fp.render_preview(path)
        self.assertIn("2 files", html)
        self.assertIn("readme.txt", html)
        self.assertNotIn("<td>src/</td>", html)  # directories are skipped
        self.assert_safe(html)

    def test_corrupt_files_raise_preview_error(self):
        for ext in (".docx", ".xlsx", ".pptx", ".zip"):
            path = self.dir / f"broken{ext}"
            path.write_bytes(b"this is not a real file")
            with self.assertRaises(fp.PreviewError, msg=ext):
                fp.render_preview(path)

    def test_unsupported_type(self):
        path = self.dir / "notes.pdf"
        path.write_bytes(b"%PDF-1.4")
        with self.assertRaises(ValueError):
            fp.render_preview(path)

    def test_error_page_escapes(self):
        html = fp.error_page(EVIL + ".docx", "Could not read")
        self.assert_safe(html)


if __name__ == "__main__":
    unittest.main()
