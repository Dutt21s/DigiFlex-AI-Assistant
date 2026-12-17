"""
Markdown → DOCX / PDF for generated files (DFX-69).

    .venv/bin/python -m unittest discover -s tests -v
"""
import importlib.util
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from doc_markdown import parse_inline, parse_markdown, plain_text  # noqa: E402

# test_tool_approval swaps a stub file_gen_backend into sys.modules, so load
# the real module from its file under a private name.
_spec = importlib.util.spec_from_file_location("_real_file_gen_backend", os.path.join(ROOT, "file_gen_backend.py"))
fg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fg)

SAMPLE = """# Quarterly Report
Intro with **bold**, *italic*, ***both***, `code`, snake_case_name and a [link](https://example.com).

## Highlights
- **Analytics & Reporting:** Power BI, SQL
- Second point
  - nested *point*

### Steps
1. First
2. Second
   1. Sub a
3. Third

Another list:
1. Restarts at one

| Region | Sales |
|---|---|
| EU | **42** |

---
##### Deep heading
Escaped \\*not italic\\* <script> & ok
"""


def fmt(spans):
    return [(s.text, s.bold, s.italic, s.code, s.link) for s in spans]


class InlineTest(unittest.TestCase):
    def test_emphasis(self):
        self.assertEqual(fmt(parse_inline("a **b** c")), [("a ", False, False, False, None), ("b", True, False, False, None),
                                                          (" c", False, False, False, None)])
        self.assertEqual(fmt(parse_inline("*i*")), [("i", False, True, False, None)])
        self.assertEqual(fmt(parse_inline("***x***")), [("x", True, True, False, None)])
        self.assertEqual(fmt(parse_inline("__b__ _i_")), [("b", True, False, False, None), (" ", False, False, False, None),
                                                         ("i", False, True, False, None)])
        self.assertEqual(fmt(parse_inline("**bold with *italic* inside**"))[1], ("italic", True, True, False, None))

    def test_things_that_are_not_emphasis(self):
        for text in ("snake_case_name", "2 * 3 * 4", "a*b", "file_name_v2.txt", "price: $5 * qty"):
            self.assertEqual(plain_text(parse_inline(text)), text, text)
            self.assertFalse(any(s.bold or s.italic for s in parse_inline(text)), text)

    def test_code_link_and_escapes(self):
        self.assertEqual(fmt(parse_inline("`**raw**`")), [("**raw**", False, False, True, None)])
        self.assertEqual(fmt(parse_inline("[docs](https://x.io)")), [("docs", False, False, False, "https://x.io")])
        self.assertEqual(plain_text(parse_inline(r"\*not\* \_this\_")), "*not* _this_")
        self.assertEqual(fmt(parse_inline("[**b**](u)")), [("b", True, False, False, "u")])


class BlockTest(unittest.TestCase):
    def test_structure(self):
        blocks = parse_markdown(SAMPLE)
        kinds = [(b.kind, b.level) for b in blocks]
        self.assertEqual(kinds[0], ("heading", 1))
        self.assertIn(("heading", 4), kinds)        # ##### is capped at level 4
        self.assertIn(("bullet", 1), kinds)          # nested bullet
        self.assertIn(("number", 1), kinds)          # nested number
        self.assertIn(("table", 0), kinds)
        self.assertIn(("rule", 0), kinds)
        numbers = [b for b in blocks if b.kind == "number" and b.level == 0]
        self.assertEqual([plain_text(b.spans) for b in numbers], ["First", "Second", "Third", "Restarts at one"])
        self.assertEqual(len({b.list_id for b in numbers[:3]}), 1)
        self.assertNotEqual(numbers[0].list_id, numbers[3].list_id)  # a separate list restarts
        table = next(b for b in blocks if b.kind == "table")
        self.assertEqual([[plain_text(c) for c in r] for r in table.rows], [["Region", "Sales"], ["EU", "42"]])

    def test_paragraph_lines_join_and_blank_lines_vanish(self):
        blocks = parse_markdown("line one\nline two\n\n\n\nnext para")
        self.assertEqual([(b.kind, plain_text(b.spans)) for b in blocks],
                         [("paragraph", "line one line two"), ("paragraph", "next para")])

    def test_numbered_list_survives_blank_lines_between_items(self):
        blocks = parse_markdown("1. a\n\n2. b\n\n3. c")
        self.assertEqual(len({b.list_id for b in blocks}), 1)

    def test_pipe_text_without_separator_is_a_paragraph(self):
        self.assertEqual(parse_markdown("a | b")[0].kind, "paragraph")


class RenderTest(unittest.TestCase):
    def setUp(self):
        self._orig = fg.generated_dir
        self._dir = tempfile.mkdtemp(prefix="docgen-test-")
        fg.generated_dir = lambda: self._dir

    def tearDown(self):
        fg.generated_dir = self._orig

    def test_docx(self):
        from docx import Document
        doc = Document(os.path.join(self._dir, fg._make_docx(SAMPLE, "report")))
        paras = doc.paragraphs
        all_text = "\n".join(p.text for p in paras)
        self.assertNotIn("**", all_text)
        self.assertNotIn("#", all_text)
        self.assertIn("*not italic*", all_text)
        self.assertIn("<script>", all_text)       # literal text, not markup
        styles = [p.style.name for p in paras]
        for name in ("Heading 1", "Heading 2", "Heading 3", "Heading 4", "List Bullet", "List Bullet 2",
                     "List Number", "List Number 2"):
            self.assertIn(name, styles)
        intro = paras[1]
        runs = {r.text: r for r in intro.runs}
        self.assertTrue(runs["bold"].bold)
        self.assertTrue(runs["italic"].italic)
        self.assertTrue(runs["both"].bold and runs["both"].italic)
        self.assertEqual(runs["code"].font.name, "Courier New")
        self.assertTrue(runs["link"].underline)
        bullet = next(p for p in paras if p.style.name == "List Bullet")
        self.assertEqual([(r.text, bool(r.bold)) for r in bullet.runs],
                         [("Analytics & Reporting:", True), (" Power BI, SQL", False)])
        # Two separate numbered lists use different numbering instances.
        num_ids = [p._p.pPr.numPr.numId.val for p in paras if p.style.name == "List Number"]
        self.assertEqual(len(num_ids), 4)
        self.assertEqual(len(set(num_ids[:3])), 1)
        self.assertNotEqual(num_ids[0], num_ids[3])
        self.assertEqual(len(doc.tables), 1)
        self.assertEqual(doc.tables[0].cell(1, 1).text, "42")
        self.assertTrue(doc.tables[0].cell(0, 0).paragraphs[0].runs[0].bold)
        # No empty spacer paragraphs from blank lines (only the one after the table and the rule).
        self.assertLessEqual(sum(1 for p in paras if not p.text.strip()), 2)

    def test_pdf(self):
        path = os.path.join(self._dir, fg._make_pdf(SAMPLE, "report"))
        with open(path, "rb") as f:
            data = f.read()
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertGreater(len(data), 1500)

    def test_pdf_escapes_markup(self):
        self.assertEqual(fg._pdf_inline(parse_inline("<b>x</b> & **y**")), "&lt;b&gt;x&lt;/b&gt; &amp; <b>y</b>")
        self.assertNotIn("<a", fg._pdf_inline(parse_inline("[x](javascript:alert(1))")))

    def test_empty_content(self):
        self.assertTrue(fg._make_docx("", "empty").endswith(".docx"))
        self.assertTrue(fg._make_pdf("", "empty").endswith(".pdf"))


if __name__ == "__main__":
    unittest.main()
