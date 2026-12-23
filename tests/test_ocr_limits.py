"""
OCR limits (DFX-117): a page cap with a note naming the pages not read, a
time limit per page, and no oversized image decoded (decompression bombs).

OCR itself is replaced by a stub here, so these tests don't need tesseract.

    .venv/bin/python -m unittest tests.test_ocr_limits -v
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import extract_backend as ex  # noqa: E402


def _scanned_pdf(path: str, pages: int, size=(200, 100)) -> None:
    """An image-only PDF (no text layer) with this many pages."""
    from PIL import Image

    imgs = [Image.new("RGB", size, (255, 255 - i, 255)) for i in range(pages)]
    imgs[0].save(path, "PDF", save_all=True, append_images=imgs[1:], resolution=72)


class OcrLimitTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="ocr-limits-")
        self.calls = []

        def fake_ocr(image, timeout=0):
            self.calls.append(timeout)
            return f"Scanned text number {len(self.calls)}"

        patcher = mock.patch.object(ex, "_ocr", fake_ocr)
        patcher.start()
        self.addCleanup(patcher.stop)

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_only_the_first_scanned_pages_are_read_and_the_rest_are_named(self):
        p = self.path("scan.pdf")
        _scanned_pdf(p, 5)
        with mock.patch.dict(os.environ, {"MAX_OCR_PAGES": "2"}):
            md = ex.to_markdown(p)
        self.assertEqual(len(self.calls), 2)
        self.assertIn("Scanned text number 1", md)
        self.assertIn("Scanned text number 2", md)
        self.assertTrue(md.startswith("> Note: Pages 3–5 of 5 were not read"), md[:200])
        self.assertIn("only the first 2 scanned pages", md)

    def test_default_cap_is_50_pages(self):
        p = self.path("long.pdf")
        _scanned_pdf(p, 53, size=(20, 10))
        with mock.patch.dict(os.environ, {"MAX_OCR_PAGES": ""}):
            md = ex.to_markdown(p)
        self.assertEqual(len(self.calls), 50)
        self.assertIn("Pages 51–53 of 53 were not read", md)

    def test_a_short_scan_has_no_note(self):
        p = self.path("short.pdf")
        _scanned_pdf(p, 2)
        md = ex.to_markdown(p)
        self.assertEqual(len(self.calls), 2)
        self.assertNotIn("were not read", md)

    def test_each_page_gets_the_time_limit(self):
        p = self.path("scan.pdf")
        _scanned_pdf(p, 2)
        with mock.patch.dict(os.environ, {"OCR_TIMEOUT_S": "7"}):
            ex.to_markdown(p)
        self.assertEqual(len(self.calls), 2)
        for timeout in self.calls:
            self.assertTrue(0 < timeout <= 7, timeout)

    def test_page_ranges(self):
        self.assertEqual(ex._page_ranges([51, 52, 53, 60]), "51–53, 60")
        self.assertEqual(ex._page_ranges([4]), "4")

    def test_bad_env_values_fall_back_to_defaults(self):
        with mock.patch.dict(os.environ, {"MAX_OCR_PAGES": "lots", "OCR_TIMEOUT_S": "-3"}):
            self.assertEqual((ex.max_ocr_pages(), ex.ocr_timeout_s()), (50, 30))


class DecompressionBombTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="ocr-bomb-")
        self.ocr = mock.patch.object(ex, "_ocr", side_effect=AssertionError("OCR must not run"))
        self.ocr.start()
        self.addCleanup(self.ocr.stop)

    def test_oversized_image_upload_is_refused_before_decoding(self):
        from PIL import Image

        # 10,000 × 10,000 1-bit pixels: a few KB as PNG, 100 M pixels decoded.
        p = os.path.join(self.dir, "bomb.png")
        Image.new("1", (10_000, 10_000)).save(p, "PNG")
        self.assertLess(os.path.getsize(p), 200_000)
        with mock.patch("PIL.ImageFile.ImageFile.load", side_effect=AssertionError("pixels were decoded")):
            with self.assertRaises(ex.ImageTooLarge):
                ex.to_markdown(p)

    def test_pillow_limit_is_set_so_other_decoders_refuse_bombs_too(self):
        from PIL import Image

        p = os.path.join(self.dir, "small.png")
        Image.new("RGB", (10, 10), "white").save(p, "PNG")
        self.ocr.stop()
        with mock.patch.object(ex, "_ocr", return_value=""):
            ex.to_markdown(p)
        self.assertEqual(Image.MAX_IMAGE_PIXELS, ex.MAX_IMAGE_PIXELS)
        self.ocr.start()

    def test_pdf_page_with_an_oversized_image_is_skipped_without_decoding(self):
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import NameObject, NumberObject

        src = os.path.join(self.dir, "scan.pdf")
        _scanned_pdf(src, 1)
        reader = PdfReader(src)
        writer = PdfWriter(clone_from=reader)
        page = writer.pages[0]
        for ref in page["/Resources"]["/XObject"].values():
            img = ref.get_object()
            # Claim 20,000 × 20,000 pixels (400 M): decoding would need GBs.
            img[NameObject("/Width")] = NumberObject(20_000)
            img[NameObject("/Height")] = NumberObject(20_000)
        bomb = os.path.join(self.dir, "bomb.pdf")
        with open(bomb, "wb") as f:
            writer.write(f)
        with mock.patch("pypdf._page.PageObject.images", new_callable=mock.PropertyMock,
                        side_effect=AssertionError("images were decoded")):
            md = ex.to_markdown(bomb)
        self.assertEqual(md, "")


class ConvertOnceTest(unittest.TestCase):
    def test_a_file_asked_for_twice_at_once_is_converted_once(self):
        import threading

        d = tempfile.mkdtemp(prefix="ocr-once-")
        cwd = os.getcwd()
        os.chdir(d)
        self.addCleanup(os.chdir, cwd)
        p = os.path.join(d, "notes.txt")
        with open(p, "w") as f:
            f.write("hello")
        started, release, runs = threading.Event(), threading.Event(), []

        def slow(path):
            runs.append(path)
            started.set()
            release.wait(5)
            return "converted"

        with mock.patch.dict(ex.CONVERTERS, {".txt": slow}):
            results = []
            first = threading.Thread(target=lambda: results.append(ex.markdown_for(p)))
            first.start()
            started.wait(5)
            second = threading.Thread(target=lambda: results.append(ex.markdown_for(p)))
            second.start()
            release.set()
            first.join(5)
            second.join(5)
        self.assertEqual(runs, [p])
        self.assertEqual(results, ["converted", "converted"])


if __name__ == "__main__":
    unittest.main()
