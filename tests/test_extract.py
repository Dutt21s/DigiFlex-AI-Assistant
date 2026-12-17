"""
File → Markdown conversion (DFX-106).

Builds a small file of every supported type in a temp folder and checks the
Markdown: text, headings, tables, page/slide/sheet sections, and OCR for
images and scanned (image-only) PDFs. OCR tests need the tesseract binary.

    .venv/bin/python -m unittest tests.test_extract -v
"""
import os
import shutil
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import extract_backend as ex  # noqa: E402

HAS_TESSERACT = shutil.which("tesseract") is not None


def _text_image(lines, size=(1400, 500)):
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = None
    for candidate in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(candidate):
            font = ImageFont.truetype(candidate, 48)
            break
    font = font or ImageFont.load_default(size=48)
    for i, line in enumerate(lines):
        draw.text((40, 40 + i * 80), line, fill="black", font=font)
    return img


class ConvertTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="extract-test-")
        self.cwd = os.getcwd()
        os.chdir(self.dir)  # extracted_md/ is a relative folder

    def tearDown(self):
        os.chdir(self.cwd)

    def path(self, name):
        return os.path.join(self.dir, name)

    # ---- documents ----

    def test_pdf_with_text_layer_has_page_sections(self):
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas

        p = self.path("report.pdf")
        c = canvas.Canvas(p, pagesize=A4)
        c.drawString(72, 750, "Quarterly report: revenue grew 12 percent in Q3.")
        c.showPage()
        c.drawString(72, 750, "Second page: hiring plan for the platform team.")
        c.save()
        md = ex.to_markdown(p)
        self.assertIn("## Page 1", md)
        self.assertIn("revenue grew 12 percent", md)
        self.assertIn("## Page 2", md)
        self.assertIn("hiring plan", md)

    @unittest.skipUnless(HAS_TESSERACT, "tesseract not installed")
    def test_scanned_pdf_is_read_with_ocr(self):
        p = self.path("scan.pdf")
        _text_image(["Registration Number MH02 4471", "Owner JANE DOE"]).save(p, "PDF", resolution=150)
        from pypdf import PdfReader
        self.assertEqual((PdfReader(p).pages[0].extract_text() or "").strip(), "")  # no text layer
        md = ex.to_markdown(p)
        self.assertIn("Registration", md)
        self.assertIn("JANE DOE", md)

    def test_docx_keeps_headings_lists_and_tables(self):
        from docx import Document

        d = Document()
        d.add_heading("Claim summary", level=1)
        d.add_paragraph("The vehicle was hit from behind.")
        d.add_paragraph("Rear bumper", style="List Bullet")
        table = d.add_table(rows=2, cols=2)
        table.cell(0, 0).text, table.cell(0, 1).text = "Item", "Cost"
        table.cell(1, 0).text, table.cell(1, 1).text = "Bumper | rear", "48,500"
        p = self.path("claim.docx")
        d.save(p)
        md = ex.to_markdown(p)
        self.assertIn("## Claim summary", md)
        self.assertIn("- Rear bumper", md)
        self.assertIn("| Item | Cost |", md)
        self.assertIn("| Bumper \\| rear | 48,500 |", md)
        # Order is kept: heading, paragraph, list, table.
        self.assertLess(md.index("Claim summary"), md.index("hit from behind"))
        self.assertLess(md.index("Rear bumper"), md.index("| Item"))

    def test_pptx_has_slide_sections_tables_and_notes(self):
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        s1 = prs.slides.add_slide(prs.slide_layouts[1])
        s1.shapes.title.text = "Roadmap"
        s1.placeholders[1].text = "Launch in March"
        s1.notes_slide.notes_text_frame.text = "Mention the budget."
        s2 = prs.slides.add_slide(prs.slide_layouts[5])
        s2.shapes.title.text = "Numbers"
        tbl = s2.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
        tbl.cell(0, 0).text, tbl.cell(0, 1).text = "Quarter", "Sales"
        tbl.cell(1, 0).text, tbl.cell(1, 1).text = "Q1", "120"
        p = self.path("deck.pptx")
        prs.save(p)
        md = ex.to_markdown(p)
        self.assertIn("## Slide 1", md)
        self.assertIn("### Roadmap", md)
        self.assertIn("Launch in March", md)
        self.assertIn("Speaker notes: Mention the budget.", md)
        self.assertIn("## Slide 2", md)
        self.assertIn("| Quarter | Sales |", md)

    def test_xlsx_sheets_become_tables(self):
        import pandas as pd

        p = self.path("budget.xlsx")
        with pd.ExcelWriter(p) as w:
            pd.DataFrame({"Item": ["Rent", "Food"], "Amount": [1200, 300]}).to_excel(w, sheet_name="Jan", index=False)
            pd.DataFrame({"Item": ["Rent"], "Amount": [1250]}).to_excel(w, sheet_name="Feb", index=False)
        md = ex.to_markdown(p)
        self.assertIn("## Sheet: Jan", md)
        self.assertIn("| Item | Amount |", md)
        self.assertIn("| Rent | 1200 |", md)
        self.assertIn("## Sheet: Feb", md)

    def test_csv_tsv_json_txt(self):
        with open(self.path("s.csv"), "w") as f:
            f.write("region,sales\nNorth,10\nSouth,\n")
        self.assertEqual(ex.to_markdown(self.path("s.csv")), "| region | sales |\n|---|---|\n| North | 10.0 |\n| South |  |")
        with open(self.path("s.tsv"), "w") as f:
            f.write("a\tb\n1\t2\n")
        self.assertIn("| a | b |", ex.to_markdown(self.path("s.tsv")))
        with open(self.path("d.json"), "w") as f:
            f.write('{"name":"Jane","tags":["a","b"]}')
        md = ex.to_markdown(self.path("d.json"))
        self.assertTrue(md.startswith("```json\n{\n  \"name\": \"Jane\""))
        with open(self.path("n.txt"), "wb") as f:
            f.write("Café notes \xff".encode("latin-1"))
        self.assertIn("Caf", ex.to_markdown(self.path("n.txt")))

    @unittest.skipUnless(HAS_TESSERACT, "tesseract not installed")
    def test_images_are_read_with_ocr(self):
        img = _text_image(["Invoice Total 4471"])
        for ext, fmt in ((".png", "PNG"), (".jpg", "JPEG"), (".webp", "WEBP")):
            p = self.path("scan" + ext)
            img.save(p, fmt)
            self.assertIn("4471", ex.to_markdown(p), ext)

    def test_unsupported_type(self):
        with open(self.path("a.mp3"), "wb") as f:
            f.write(b"ID3")
        with self.assertRaises(ValueError):
            ex.to_markdown(self.path("a.mp3"))

    # ---- the saved copy ----

    def test_markdown_is_saved_once_and_refreshed_when_the_file_changes(self):
        p = self.path("n.txt")
        with open(p, "w") as f:
            f.write("first")
        self.assertEqual(ex.markdown_for(p), "first")
        sidecar = ex.sidecar_path(p)
        self.assertEqual(sidecar, os.path.join("extracted_md", "n.txt.md"))
        self.assertTrue(os.path.exists(sidecar))
        calls = []
        orig = ex.CONVERTERS[".txt"]
        ex.CONVERTERS[".txt"] = lambda path: calls.append(path) or orig(path)
        try:
            self.assertEqual(ex.markdown_for(p), "first")
            self.assertEqual(calls, [])  # read from the saved copy
            time.sleep(0.01)
            with open(p, "w") as f:
                f.write("second")
            os.utime(p, (time.time() + 5, time.time() + 5))
            self.assertEqual(ex.markdown_for(p), "second")
            self.assertEqual(len(calls), 1)
        finally:
            ex.CONVERTERS[".txt"] = orig
        ex.remove_sidecar(p)
        self.assertFalse(os.path.exists(sidecar))
        ex.remove_sidecar(p)  # already gone: no error

    def test_markdown_table_helper(self):
        self.assertEqual(ex.markdown_table([]), "")
        self.assertEqual(ex.markdown_table([["a", "b"], ["1"]]), "| a | b |\n|---|---|\n| 1 |  |")
        self.assertEqual(ex.markdown_table([["x"], ["line\nbreak"]]), "| x |\n|---|\n| line break |")


class FrontendTypesTest(unittest.TestCase):
    def test_file_picker_accepts_exactly_the_supported_types(self):
        import re
        src = open(os.path.join(ROOT, "frontend", "src", "components", "AttachmentChips.tsx")).read()
        block = re.search(r"SUPPORTED_EXTENSIONS = \[(.*?)\];", src, re.S).group(1)
        self.assertEqual(sorted(re.findall(r'"(\.[a-z]+)"', block)), sorted(ex.CONVERTERS))


if __name__ == "__main__":
    unittest.main()
