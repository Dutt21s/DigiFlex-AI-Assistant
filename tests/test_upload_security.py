"""
Upload / download path safety (DFX-11).

Drives the real FastAPI app with TestClient inside a temporary working
folder: uploaded_docs/, generated_files/, chatbot.db and faiss_index/ are
all relative paths, so nothing here touches the project's real files. The
real embeddings model is used for indexing (cached locally, no network).

    .venv/bin/python -m unittest discover -s tests -v
"""
import hashlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# No LangSmith tracing from tests (load_dotenv won't override these).
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

# test_tool_approval swaps stub modules into sys.modules. Import the real
# app with those set aside, then take the real copies back out so the stub
# harness still gets its stubs whichever test file is imported first.
_STUBBED = ["shared_backend", "file_gen_backend", "skills_backend", "langgraph_backend"]
_saved = {name: sys.modules.pop(name) for name in _STUBBED if name in sys.modules}
_TMP = tempfile.mkdtemp(prefix="upload-security-test-")
_CWD = os.getcwd()
os.chdir(_TMP)
try:
    import shared_backend as shared  # noqa: E402
    import safe_paths  # noqa: E402
    import documents_backend as docs  # noqa: E402
    import file_gen_backend  # noqa: E402
    import api  # noqa: E402
    from fastapi.testclient import TestClient  # noqa: E402
finally:
    os.chdir(_CWD)
    for name in _STUBBED:
        sys.modules.pop(name, None)
    sys.modules.update(_saved)

UPLOAD_DIR = shared.UPLOAD_DIR
GENERATED_DIR = file_gen_backend.GENERATED_DIR
MB = 1024 * 1024


def tree_checksums(root: str, skip=("uploaded_docs", "faiss_index", "extracted_md")) -> dict:
    sums = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if os.path.relpath(os.path.join(dirpath, d), root) not in skip]
        for f in filenames:
            if f.startswith("chatbot.db"):
                continue  # the registry may legitimately change
            p = os.path.join(dirpath, f)
            with open(p, "rb") as fh:
                sums[os.path.relpath(p, root)] = hashlib.sha256(fh.read()).hexdigest()
    return sums


class NameHelperTest(unittest.TestCase):
    def test_clean_display_name(self):
        c = safe_paths.clean_display_name
        self.assertEqual(c("report.pdf"), "report.pdf")
        self.assertEqual(c("../../evil.py"), "evil.py")
        self.assertEqual(c("../../notes.txt"), "notes.txt")
        self.assertEqual(c("/etc/passwd"), "passwd")
        self.assertEqual(c("..\\..\\api.py"), "api.py")
        self.assertEqual(c("C:\\Users\\me\\doc.docx"), "doc.docx")
        self.assertEqual(c("a\x00b.pdf"), "ab.pdf")
        self.assertEqual(c("bad\r\nname\t.txt"), "badname.txt")
        self.assertEqual(c(".env"), "env")
        self.assertEqual(len(c("x" * 400 + ".pdf")), 255)
        self.assertTrue(c("x" * 400 + ".pdf").endswith(".pdf"))
        for bad in ("", ".", "..", "/", "../", "  ", "\x00"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                c(bad)

    def test_check_extension(self):
        ok = safe_paths.check_extension
        self.assertEqual(ok("report.PDF"), ".pdf")
        self.assertEqual(ok("data.csv"), ".csv")
        for bad in ("evil.py", "passwd", "env", "api.py", "x.pdf.exe", "page.html"):
            with self.assertRaises(ValueError, msg=bad) as cm:
                ok(bad)
            self.assertIn("Allowed types", str(cm.exception))
            self.assertIn("PDF", str(cm.exception))

    def test_resolve_inside(self):
        base = tempfile.mkdtemp()
        inside = safe_paths.resolve_inside(base, "a.txt")
        self.assertEqual(str(inside), os.path.join(os.path.realpath(base), "a.txt"))
        for bad in ("..", "../x", "../../etc/passwd", "/etc/passwd", "a/../../x", "", ".", "a\x00b"):
            with self.assertRaises(FileNotFoundError, msg=repr(bad)):
                safe_paths.resolve_inside(base, bad)

    def test_symlink_escape_refused(self):
        base, outside = tempfile.mkdtemp(), tempfile.mkdtemp()
        os.symlink(outside, os.path.join(base, "link"))
        with self.assertRaises(FileNotFoundError):
            safe_paths.resolve_inside(base, "link/secret.txt")

    def test_max_upload_bytes_from_env(self):
        with mock.patch.dict(os.environ, {"MAX_UPLOAD_MB": ""}):
            self.assertEqual(safe_paths.max_upload_bytes(), 50 * MB)
        with mock.patch.dict(os.environ, {"MAX_UPLOAD_MB": "1"}):
            self.assertEqual(safe_paths.max_upload_bytes(), MB)
        with mock.patch.dict(os.environ, {"MAX_UPLOAD_MB": "nope"}):
            self.assertEqual(safe_paths.max_upload_bytes(), 50 * MB)


class ApiTestBase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="case-", dir=_TMP)
        os.chdir(self.root)
        os.makedirs(UPLOAD_DIR)
        os.makedirs(GENERATED_DIR)
        shared.vectorstore = None
        self.env = mock.patch.dict(os.environ, {"MAX_UPLOAD_MB": ""})
        self.env.start()
        # Files an attacker would like to overwrite or read.
        for name, body in {"api.py": b"print('real app')\n", "chatbot.db.bak": b"db", "secret.csv": b"k,v\nkey,hunter2\n",
                           "secret.txt": b"top secret"}.items():
            with open(name, "wb") as f:
                f.write(body)
        self.client = TestClient(api.app)

    def tearDown(self):
        self.env.stop()
        os.chdir(_CWD)

    def upload(self, name, body=b"hello world, this is a test document.", ctype="text/plain"):
        return self.client.post("/api/documents", files={"file": (name, body, ctype)})

    def stored_files(self):
        return sorted(os.listdir(UPLOAD_DIR))

    def rows(self):
        conn = docs._get_conn()
        try:
            return conn.execute("SELECT filename, file_path FROM documents ORDER BY uploaded_at").fetchall()
        finally:
            conn.close()


class UploadTest(ApiTestBase):
    def test_traversal_upload_of_code_or_db_is_rejected_and_writes_nothing(self):
        before = tree_checksums(self.root)
        for name in ("../api.py", "../chatbot.db", "../../evil.py", "/etc/passwd", "..\\..\\api.py", ".env"):
            r = self.upload(name)
            self.assertEqual(r.status_code, 400, name)
            self.assertIn("Allowed types", r.json()["detail"])
        self.assertEqual(tree_checksums(self.root), before)
        self.assertEqual(self.stored_files(), [])
        self.assertEqual(self.rows(), [])

    def test_traversal_name_with_allowed_type_is_stored_safely_inside(self):
        before = tree_checksums(self.root)
        r = self.upload("../../ok.txt")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["filename"], "ok.txt")
        self.assertEqual(tree_checksums(self.root), before)  # nothing outside changed
        files = self.stored_files()
        self.assertEqual(len(files), 1)
        self.assertRegex(files[0], r"^[0-9a-f]{32}\.txt$")
        (name, path), = self.rows()
        self.assertEqual(name, "ok.txt")
        self.assertTrue(safe_paths.stored_path_inside(UPLOAD_DIR, path))
        # Citations show the display name, not the generated ID.
        sources = {d.metadata["source"] for d in shared.vectorstore.docstore._dict.values()}
        self.assertEqual(sources, {"ok.txt"})

    def test_encoded_separators_and_absolute_names_stay_inside(self):
        for name in ("..%2F..%2Fenc.txt", "%2e%2e%2fenc2.txt", "/tmp/abs.txt", "C:\\Windows\\win.txt"):
            r = self.upload(name)
            self.assertEqual(r.status_code, 200, f"{name}: {r.text}")
            self.assertNotIn("/", r.json()["filename"])
        for _, path in self.rows():
            self.assertTrue(safe_paths.stored_path_inside(UPLOAD_DIR, path), path)
        self.assertFalse(os.path.exists(os.path.join(self.root, "enc.txt")))

    def test_disallowed_extension_400_lists_allowed_types(self):
        r = self.upload("script.sh", b"rm -rf /")
        self.assertEqual(r.status_code, 400)
        self.assertIn(".sh files can't be uploaded", r.json()["detail"])
        self.assertIn("PDF", r.json()["detail"])
        self.assertEqual(self.stored_files(), [])

    def test_repeat_name_never_overwrites(self):
        self.assertEqual(self.upload("ok.txt", b"first version of the file").json()["filename"], "ok.txt")
        self.assertEqual(self.upload("ok.txt", b"second version of the file").json()["filename"], "ok (2).txt")
        self.assertEqual(self.upload("../ok.txt", b"third version of the file").json()["filename"], "ok (3).txt")
        self.assertEqual(len(self.stored_files()), 3)
        r = self.client.get("/api/documents/ok.txt/download")
        self.assertEqual(r.content, b"first version of the file")
        r = self.client.get("/api/documents/ok (2).txt/download")
        self.assertEqual(r.content, b"second version of the file")

    def test_unreadable_file_leaves_nothing_behind(self):
        r = self.upload("broken.pdf", b"not really a pdf", "application/pdf")
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.stored_files(), [])
        self.assertEqual(self.rows(), [])

    def test_over_default_limit_returns_413_and_leaves_no_file(self):
        r = self.upload("big.txt", b"a" * (51 * MB))
        self.assertEqual(r.status_code, 413)
        self.assertIn("50 MB", r.json()["detail"])
        self.assertEqual(self.stored_files(), [])

    def test_limits_endpoint_matches_the_server_check(self):
        with mock.patch.dict(os.environ, {"MAX_UPLOAD_MB": "3"}):
            body = self.client.get("/api/limits").json()
        self.assertEqual(body["max_upload_bytes"], 3 * MB)
        self.assertEqual(body["too_large_message"], "The file is larger than the 3 MB upload limit.")

    def test_limit_from_env(self):
        with mock.patch.dict(os.environ, {"MAX_UPLOAD_MB": "1"}):
            r = self.upload("two.txt", b"a" * (2 * MB))
            self.assertEqual(r.status_code, 413)
            self.assertEqual(self.upload("small.txt", b"small file").status_code, 200)
        self.assertEqual(len(self.stored_files()), 1)

    def test_streamed_body_counted_without_content_length(self):
        # Bodies with no Content-Length skip the middleware; the byte count in
        # store_upload must still stop them and remove the partial file.
        with self.assertRaises(safe_paths.UploadTooLarge):
            docs.store_upload("big.txt", io.BytesIO(b"a" * (3 * MB)), max_bytes=2 * MB)
        self.assertEqual(self.stored_files(), [])


class DownloadTest(ApiTestBase):
    def test_document_download_by_display_name(self):
        self.upload("notes.txt", b"my notes")
        r = self.client.get("/api/documents/notes.txt/download")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, b"my notes")

    def test_document_download_refuses_traversal_and_unknown(self):
        self.upload("notes.txt", b"my notes")
        for name in ("..%2Fapi.py", "..%5Capi.py", "%2e%2e", "..", "secret.txt", "api.py", "%2Fetc%2Fpasswd"):
            r = self.client.get(f"/api/documents/{name}/download")
            self.assertEqual(r.status_code, 404, name)
            self.assertNotIn(b"real app", r.content)

    def test_document_download_refuses_tampered_row(self):
        conn = docs._get_conn()
        conn.execute("INSERT INTO documents (filename, file_path, uploaded_at, rag_chunks) VALUES ('x.txt', ?, '2026-01-01', 0)", (os.path.join(self.root, "secret.txt"),))
        conn.execute("INSERT INTO documents (filename, file_path, uploaded_at, rag_chunks) VALUES ('y.txt', 'uploaded_docs/../secret.txt', '2026-01-01', 0)")
        conn.commit()
        conn.close()
        for name in ("x.txt", "y.txt"):
            r = self.client.get(f"/api/documents/{name}/download")
            self.assertEqual(r.status_code, 404, name)
            self.assertNotIn(b"top secret", r.content)
        self.assertEqual([d["filename"] for d in docs.audit_stored_paths()], ["x.txt", "y.txt"])

    def test_generated_download(self):
        with open(os.path.join(GENERATED_DIR, "out.txt"), "wb") as f:
            f.write(b"generated")
        r = self.client.get("/api/generated/out.txt")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, b"generated")

    def test_generated_download_refuses_anything_outside(self):
        os.makedirs(os.path.join(GENERATED_DIR, "sub"))
        for name in ("..%5Capi.py", "..%2Fapi.py", "%2e%2e", "..", "%2e%2e%2fapi.py", "%2Fetc%2Fpasswd",
                     "%2F" + os.path.join(self.root, "api.py").lstrip("/").replace("/", "%2F"), "sub", "missing.txt"):
            r = self.client.get(f"/api/generated/{name}")
            self.assertEqual(r.status_code, 404, name)
            self.assertNotIn(b"real app", r.content)
        # Backslash names reach the handler on any OS; resolve_inside keeps them inside.
        with self.assertRaises(FileNotFoundError):
            safe_paths.resolve_inside(GENERATED_DIR, os.path.join("..", "api.py"))

    # ---------- DFX-72: inline view for the file viewer ----------

    def test_generated_inline_view(self):
        for name, body in (("doc.pdf", b"%PDF-1.4"), ("page.html", b"<script>x</script>"), ("notes.txt", b"hi"),
                           ("deck.pptx", b"PK")):
            with open(os.path.join(GENERATED_DIR, name), "wb") as f:
                f.write(body)
        # Download stays an attachment for every type.
        for name in ("doc.pdf", "page.html", "notes.txt", "deck.pptx"):
            r = self.client.get(f"/api/generated/{name}")
            self.assertTrue(r.headers["content-disposition"].startswith("attachment"), name)
        pdf = self.client.get("/api/generated/doc.pdf?inline=1")
        self.assertTrue(pdf.headers["content-disposition"].startswith("inline"))
        self.assertEqual(pdf.headers["content-type"], "application/pdf")
        html = self.client.get("/api/generated/page.html?inline=1")
        self.assertTrue(html.headers["content-disposition"].startswith("inline"))
        csp = html.headers["content-security-policy"]
        self.assertTrue(csp.startswith("sandbox allow-scripts;"))
        self.assertIn("connect-src 'none'", csp)
        self.assertIn("form-action 'none'", csp)
        self.assertEqual(html.headers["x-content-type-options"], "nosniff")
        txt = self.client.get("/api/generated/notes.txt?inline=1")
        self.assertTrue(txt.headers["content-type"].startswith("text/plain"))
        self.assertIn("sandbox", txt.headers["content-security-policy"])
        # Types without an inline view ignore the flag.
        self.assertTrue(self.client.get("/api/generated/deck.pptx?inline=1")
                        .headers["content-disposition"].startswith("attachment"))
        # The traversal guard still applies.
        self.assertEqual(self.client.get("/api/generated/..%2Fapi.py?inline=1").status_code, 404)

    # ---------- DFX-68: previews ----------

    def test_generated_preview(self):
        import zipfile
        with zipfile.ZipFile(os.path.join(GENERATED_DIR, "bundle.zip"), "w") as zf:
            zf.writestr("readme.txt", "hello")
        r = self.client.get("/api/generated/bundle.zip/preview")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["content-type"].startswith("text/html"))
        self.assertIn("default-src 'none'", r.headers["content-security-policy"])
        self.assertIn(b"readme.txt", r.content)

    def test_generated_preview_corrupt_and_unsupported(self):
        with open(os.path.join(GENERATED_DIR, "broken.docx"), "wb") as f:
            f.write(b"not a docx")
        r = self.client.get("/api/generated/broken.docx/preview")
        self.assertEqual(r.status_code, 422)
        self.assertIn(b"could not be read", r.content)
        with open(os.path.join(GENERATED_DIR, "out.pdf"), "wb") as f:
            f.write(b"%PDF-1.4")
        self.assertEqual(self.client.get("/api/generated/out.pdf/preview").status_code, 415)

    def test_generated_preview_refuses_anything_outside(self):
        for name in ("..%5Capi.py", "..%2Fapi.py", "%2e%2e", "%2e%2e%2fapi.py", "%2Fetc%2Fpasswd", "missing.docx"):
            r = self.client.get(f"/api/generated/{name}/preview")
            self.assertEqual(r.status_code, 404, name)
            self.assertNotIn(b"real app", r.content)


class LookupTest(ApiTestBase):
    def test_delete_tampered_row_keeps_outside_file(self):
        conn = docs._get_conn()
        conn.execute("INSERT INTO documents (filename, file_path, uploaded_at, rag_chunks) VALUES ('x.txt', ?, '2026-01-01', 0)", (os.path.join(self.root, "api.py"),))
        conn.commit()
        conn.close()
        self.assertEqual(self.client.delete("/api/documents/x.txt").status_code, 200)
        self.assertTrue(os.path.exists(os.path.join(self.root, "api.py")))
        self.assertEqual(self.rows(), [])

    def test_delete_removes_stored_file(self):
        self.upload("notes.txt", b"my notes")
        self.assertEqual(len(self.stored_files()), 1)
        self.client.delete("/api/documents/notes.txt")
        self.assertEqual(self.stored_files(), [])

    def test_analyze_data_cannot_read_outside_space(self):
        with mock.patch("pandas.read_csv") as read_csv:
            for name in ("../../secret.csv", "../secret.csv", os.path.join(self.root, "secret.csv"), "secret.csv"):
                out = shared.analyze_data.invoke({"filename": name, "operation": "summary"})
                self.assertIn("not found", out.lower(), name)
            read_csv.assert_not_called()

    def test_analyze_data_reads_uploaded_csv(self):
        self.assertEqual(self.upload("sales.csv", b"region,amount\nnorth,10\nsouth,20\n", "text/csv").status_code, 200)
        out = shared.analyze_data.invoke({"filename": "sales.csv", "operation": "summary"})
        self.assertIn("region", out)
        self.assertNotIn("not found", out.lower())

    def test_kg_build_unknown_file_404_and_no_loader_runs(self):
        with mock.patch.object(api, "build_knowledge_graph_for_file") as build:
            for name in ("missing.pdf", "..%5Capi.py", "secret.txt", "api.py"):
                r = self.client.post(f"/api/kg/{name}/build")
                self.assertEqual(r.status_code, 404, name)
            # An encoded "/" decodes into a different route, which never matches.
            self.assertGreaterEqual(self.client.post("/api/kg/..%2Fapi.py/build").status_code, 400)
            build.assert_not_called()

    def test_kg_backend_looks_path_up(self):
        import kg_backend
        loader = mock.Mock(return_value=[])
        with mock.patch.dict(kg_backend.LOADER_MAP, {".txt": loader}):
            with self.assertRaises(FileNotFoundError):
                kg_backend.build_knowledge_graph_for_file("../secret.txt")
        loader.assert_not_called()



class AttachmentApiTest(ApiTestBase):
    """DFX-99: structured attachments on chat messages."""

    def test_upload_and_list_return_a_stable_file_id(self):
        r = self.upload("notes.txt")
        file_id = r.json()["file_id"]
        self.assertRegex(file_id, r"^[0-9a-f]{32}$")
        self.assertEqual(self.stored_files(), [file_id + ".txt"])
        listed = self.client.get("/api/documents").json()
        self.assertEqual([(d["filename"], d["file_id"]) for d in listed], [("notes.txt", file_id)])

    def test_attachments_resolve_by_id_to_the_current_name(self):
        self.upload("notes.txt")
        second = self.upload("notes.txt", body=b"different notes").json()  # saved as "notes (2).txt"
        resolved = api._resolve_attachments([api.AttachmentIn(file_id=second["file_id"], filename="notes.txt")])
        self.assertEqual(resolved, [{"file_id": second["file_id"], "filename": "notes (2).txt"}])
        by_name = api._resolve_attachments([api.AttachmentIn(filename="notes.txt")])
        self.assertEqual(by_name[0]["filename"], "notes.txt")
        dup = api._resolve_attachments([api.AttachmentIn(file_id=second["file_id"])] * 2)
        self.assertEqual(len(dup), 1)

    def test_chat_rejects_unknown_attachment_and_empty_message(self):
        r = self.client.post("/api/chat/stream", json={
            "thread_id": "t1", "message": "analyse", "attachments": [{"file_id": "f" * 32, "filename": "gone.docx"}]})
        self.assertEqual(r.status_code, 400)
        self.assertIn("'gone.docx' is no longer in Space", r.json()["detail"])
        r = self.client.post("/api/chat/stream", json={"thread_id": "t1", "message": "  "})
        self.assertEqual(r.status_code, 400)
        too_many = [{"filename": f"f{i}.txt"} for i in range(api.MAX_ATTACHMENTS_PER_MESSAGE + 1)]
        r = self.client.post("/api/chat/stream", json={"thread_id": "t1", "message": "x", "attachments": too_many})
        self.assertEqual(r.status_code, 400)

    def test_history_and_activity_show_attachments(self):
        from langchain_core.messages import AIMessage, HumanMessage
        files = [{"file_id": "a" * 32, "filename": "report.docx"}]
        state = mock.Mock(values={"messages": [
            HumanMessage(content="analyse the file", additional_kwargs={"attachments": files}),
            AIMessage(content="It is a report."),
            HumanMessage(content="old style [File: legacy.pdf]"),
        ]}, tasks=[])
        with mock.patch.object(api.chatbot, "get_state", return_value=state):
            msgs = self.client.get("/api/threads/t1/messages").json()
            activity = self.client.get("/api/threads/t1/activity").json()
        self.assertEqual(msgs[0], {"role": "user", "content": "analyse the file", "attachments": files})
        self.assertNotIn("attachments", msgs[2])
        self.assertEqual(activity["input_files"], ["report.docx", "legacy.pdf"])

    def test_attachment_text_is_extracted_from_space(self):
        self.upload("notes.txt", body=b"Policy number DX-4471.")
        self.assertEqual(shared.load_attachment_text("notes.txt"), "Policy number DX-4471.")
        self.assertIsNone(shared.load_attachment_text("missing.txt"))



class ViewFileApiTest(ApiTestBase):
    """DFX-107: viewing Space files by file_id."""

    def _docx_bytes(self):
        from docx import Document
        d = Document()
        d.add_heading("Claim summary", level=1)
        d.add_paragraph("Policy DX-4471.")
        buf = io.BytesIO()
        d.save(buf)
        return buf.getvalue()

    def _png_bytes(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (4, 4), "white").save(buf, "PNG")
        return buf.getvalue()

    def test_text_is_served_inline_sandboxed(self):
        fid = self.upload("notes.txt", body=b"hello <script>alert(1)</script>").json()["file_id"]
        r = self.client.get(f"/api/files/{fid}?inline=1")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["content-type"].startswith("text/plain"))
        self.assertTrue(r.headers["content-disposition"].startswith("inline"))
        self.assertIn("notes.txt", r.headers["content-disposition"])
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")
        self.assertIn("sandbox", r.headers["content-security-policy"])

    def test_without_inline_it_is_a_download(self):
        fid = self.upload("notes.txt").json()["file_id"]
        r = self.client.get(f"/api/files/{fid}")
        self.assertTrue(r.headers["content-disposition"].startswith("attachment"))

    def test_images_inline_with_their_type(self):
        fid = self.upload("photo.png", body=self._png_bytes(), ctype="image/png").json()["file_id"]
        r = self.client.get(f"/api/files/{fid}?inline=1")
        self.assertEqual(r.headers["content-type"], "image/png")
        self.assertTrue(r.headers["content-disposition"].startswith("inline"))
        self.assertIn("sandbox", r.headers["content-security-policy"])

    def test_docx_is_never_inline_but_has_preview_and_text(self):
        fid = self.upload("claim.docx", body=self._docx_bytes(),
                          ctype="application/vnd.openxmlformats-officedocument.wordprocessingml.document").json()["file_id"]
        r = self.client.get(f"/api/files/{fid}?inline=1")
        self.assertTrue(r.headers["content-disposition"].startswith("attachment"))
        p = self.client.get(f"/api/files/{fid}/preview")
        self.assertEqual(p.status_code, 200)
        self.assertIn("Claim summary", p.text)
        self.assertIn("default-src 'none'", p.headers["content-security-policy"])
        t = self.client.get(f"/api/files/{fid}/text")
        self.assertEqual(t.status_code, 200)
        self.assertIn("## Claim summary", t.text)
        self.assertIn("sandbox", t.headers["content-security-policy"])

    def test_preview_refuses_types_without_one(self):
        fid = self.upload("notes.txt").json()["file_id"]
        self.assertEqual(self.client.get(f"/api/files/{fid}/preview").status_code, 415)

    def test_unknown_traversal_and_deleted_ids_are_404(self):
        for bad in ("f" * 32, "..%2F..%2Fapi.py", "api.py", "%00"):
            self.assertEqual(self.client.get(f"/api/files/{bad}?inline=1").status_code, 404, bad)
            self.assertEqual(self.client.get(f"/api/files/{bad}/text").status_code, 404, bad)
        fid = self.upload("notes.txt").json()["file_id"]
        self.client.delete("/api/documents/notes.txt")
        self.assertEqual(self.client.get(f"/api/files/{fid}?inline=1").status_code, 404)

    def test_tampered_row_outside_space_is_not_served(self):
        conn = docs._get_conn()
        conn.execute("INSERT INTO documents (filename, file_path, uploaded_at, rag_chunks) VALUES ('x.txt', ?, '2026-01-01', 0)", (os.path.join(self.root, "secret.txt"),))
        conn.commit()
        conn.close()
        for url in ("/api/files/secret?inline=1", "/api/files/secret/text", "/api/files/secret"):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 404, url)
            self.assertNotIn("top secret", r.text)



class SpaceRegistryTest(ApiTestBase):
    """DFX-102: Space metadata, duplicates, source chat, deletes leave search."""

    def indexed_sources(self):
        vs = shared.vectorstore
        return set() if vs is None else {d.metadata["source"] for d in vs.docstore._dict.values()}

    def test_list_has_type_size_status_and_source(self):
        self.upload("notes.txt", body=b"Policy DX-4471 covers the scooter.")
        (d,) = self.client.get("/api/documents").json()
        self.assertEqual((d["type"], d["size"], d["status"], d["source_thread_id"]), ("txt", 34, "ready", None))
        self.assertEqual(len(docs.list_documents()[0]["file_id"]), 32)

    def test_same_content_twice_is_one_entry(self):
        first = self.upload("notes.txt", body=b"same bytes here").json()
        again = self.upload("copy of notes.txt", body=b"same bytes here").json()
        self.assertFalse(first["duplicate"])
        self.assertTrue(again["duplicate"])
        self.assertEqual((again["file_id"], again["filename"]), (first["file_id"], "notes.txt"))
        self.assertEqual(len(self.client.get("/api/documents").json()), 1)
        self.assertEqual(self.stored_files(), [first["file_id"] + ".txt"])  # the copy was discarded

    def test_different_content_same_name_is_kept_apart(self):
        self.upload("notes.txt", body=b"version one")
        second = self.upload("notes.txt", body=b"version two").json()
        self.assertEqual(second["filename"], "notes (2).txt")
        self.assertEqual(len(self.client.get("/api/documents").json()), 2)

    def test_first_chat_a_file_is_sent_in_becomes_its_source(self):
        fid = self.upload("notes.txt").json()["file_id"]
        with mock.patch.object(api, "_stream_graph_events", lambda graph_input, thread_id: iter(())):
            for thread in ("thread-a", "thread-b"):
                r = self.client.post("/api/chat/stream", json={
                    "thread_id": thread, "message": "summarise", "attachments": [{"file_id": fid}]})
                self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.get("/api/documents").json()[0]["source_thread_id"], "thread-a")

    def test_deleting_a_file_removes_it_from_search(self):
        self.upload("keep.txt", body=b"The garden has roses and tulips.")
        self.upload("gone.txt", body=b"The scooter registration number is MH02 4471.")
        self.assertEqual(self.indexed_sources(), {"keep.txt", "gone.txt"})
        self.client.delete("/api/documents/gone.txt")
        self.assertEqual(self.indexed_sources(), {"keep.txt"})
        found = shared.search_documents("scooter registration number", k=4)
        self.assertNotIn("gone.txt", {d.metadata["source"] for d in found})
        # The saved index on disk agrees.
        from langchain_community.vectorstores import FAISS
        reloaded = FAISS.load_local(shared.FAISS_INDEX_DIR, shared.embeddings, allow_dangerous_deserialization=True)
        self.assertEqual({d.metadata["source"] for d in reloaded.docstore._dict.values()}, {"keep.txt"})

    def test_deleting_the_last_file_empties_the_index(self):
        self.upload("only.txt", body=b"Just one file.")
        self.client.delete("/api/documents/only.txt")
        self.assertIsNone(shared.vectorstore)

    def test_startup_purges_chunks_of_files_deleted_before(self):
        self.upload("keep.txt", body=b"The garden has roses.")
        ghost = os.path.join(self.root, "ghost.txt")
        with open(ghost, "w") as f:
            f.write("Old deleted file about invoices.")
        shared.ingest_file(ghost, source_name="ghost.txt")  # chunks with no Space entry
        self.assertIn("ghost.txt", self.indexed_sources())
        docs.space_maintenance()
        self.assertEqual(self.indexed_sources(), {"keep.txt"})

    def test_chunks_under_an_old_name_are_rebuilt_under_the_current_one(self):
        r = self.upload("Resume.pdf.txt", body=b"Jane Doe, product manager, ten years.").json()
        path = docs.get_document_path(r["filename"])
        # Simulate chunks indexed under an older label (e.g. before DFX-11).
        docs.shared_backend.remove_from_index(r["filename"])
        shared.ingest_file(path, source_name="uploaded_docs/old-label.txt")
        docs.space_maintenance()
        self.assertEqual(self.indexed_sources(), {r["filename"]})
        found = shared.search_documents("product manager", k=1)
        self.assertEqual(found[0].metadata["source"], r["filename"])

    def test_backfill_and_migration_of_old_rows(self):
        conn = sqlite3.connect(docs.DOCS_DB_PATH)
        conn.execute("DROP TABLE IF EXISTS documents")
        conn.execute("CREATE TABLE documents (filename TEXT PRIMARY KEY, file_path TEXT NOT NULL, "
                     "uploaded_at TEXT NOT NULL, rag_chunks INTEGER DEFAULT 0)")
        path = os.path.join(UPLOAD_DIR, "a" * 32 + ".txt")
        with open(path, "wb") as f:
            f.write(b"legacy")
        conn.execute("INSERT INTO documents VALUES ('legacy.txt', ?, '2025-01-01', 1)", (path,))
        conn.commit()
        conn.close()
        (d,) = docs.list_documents()  # columns added on open
        self.assertEqual((d["size"], d["source_thread_id"]), (6, None))
        self.assertEqual(docs.backfill_metadata(), 1)
        again = self.upload("legacy copy.txt", body=b"legacy").json()
        self.assertTrue(again["duplicate"])
        self.assertEqual(again["filename"], "legacy.txt")



class HtmlSandboxTest(ApiTestBase):
    """DFX-12: generated HTML and knowledge-graph pages can't act as the app."""

    HOSTILE_NAME = "</script><script>document.title='pwned'</script>"
    HOSTILE_TYPE = "<img src=x onerror=alert(1)>"

    def _graph_html(self):
        from types import SimpleNamespace as NS
        import kg_backend
        a = NS(id=self.HOSTILE_NAME, type=self.HOSTILE_TYPE)
        b = NS(id="Safe <b>name</b> & co", type="Person")
        gd = NS(nodes=[a, b], relationships=[NS(source=a, target=b, type="KNOWS </script>")])
        return kg_backend._graph_documents_to_html([gd])

    def test_graph_html_escapes_names_and_types(self):
        html = self._graph_html()
        # Exactly the template's own script blocks close; data can't end them.
        self.assertEqual(html.count("</script>"), html.count("<script"))
        self.assertNotIn("<script>document.title", html)
        self.assertNotIn("<img src=x", html)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html)  # legend shows it as text
        self.assertIn("\\u003c/script\\u003e", html)  # JSON keeps the name, escaped
        # Pinned, self-hosted vis-network; no CDN.
        self.assertIn('<script src="/api/vendor/vis-network-9.1.2.min.js"></script>', html)
        self.assertNotIn("unpkg.com", html)

    def test_graph_json_still_round_trips(self):
        import json, re
        html = self._graph_html()
        nodes = json.loads(re.search(r"new vis\.DataSet\((\[.*?\])\);", html, re.S).group(1))
        self.assertIn(self.HOSTILE_NAME, {n["id"] for n in nodes})

    def test_stored_graphs_get_the_pinned_script(self):
        import kg_backend
        old = '<html>' + kg_backend._OLD_VIS_TAG + '</html>'
        fake = mock.Mock()
        fake.query.return_value = [{"html": old, "node_count": 1, "rel_count": 0, "built_at": "x"}]
        with mock.patch.object(kg_backend, "_get_graph", return_value=fake), \
                mock.patch.object(kg_backend, "_verify_graph_reachable"):
            row = kg_backend.get_kg_for_file("a.txt")
        self.assertEqual(row["html"], '<html><script src="/api/vendor/vis-network-9.1.2.min.js"></script></html>')

    def test_browser_graph_fixture_is_current(self):
        from types import SimpleNamespace as NS
        import kg_backend
        a = NS(id="</script><script>parent.document.title='pwned'</script>", type="<img src=x onerror=alert(1)>")
        b = NS(id="Jane Doe", type="Person")
        html = kg_backend._graph_documents_to_html([NS(nodes=[a, b], relationships=[NS(source=a, target=b, type="KNOWS")])])
        with open(os.path.join(ROOT, "frontend", "e2e", "fixtures", "graph.html")) as f:
            self.assertEqual(f.read(), html, "regenerate frontend/e2e/fixtures/graph.html")

    def test_vendor_script_is_served_pinned(self):
        r = self.client.get("/api/vendor/vis-network-9.1.2.min.js")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["content-type"].startswith("application/javascript"))
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")
        self.assertIn("@version 9.1.2", r.text[:400])

    def _generated(self, name, body):
        with open(os.path.join(GENERATED_DIR, name), "w") as f:
            f.write(body)

    def test_generated_html_is_sandboxed_inline_and_as_download(self):
        self._generated("x.html", "<script>fetch('/api/threads')</script>")
        for url in ("/api/generated/x.html?inline=1", "/api/generated/x.html"):
            r = self.client.get(url)
            csp = r.headers["content-security-policy"]
            self.assertTrue(csp.startswith("sandbox allow-scripts;"), url)
            self.assertNotIn("allow-same-origin", csp)
            for directive in ("connect-src 'none'", "form-action 'none'", "base-uri 'none'", "default-src 'none'"):
                self.assertIn(directive, csp, url)
            self.assertEqual(r.headers["x-content-type-options"], "nosniff", url)

    def test_browser_test_fixture_matches_the_real_policy(self):
        fixture = os.path.join(ROOT, "frontend", "e2e", "fixtures", "generated-html-csp.txt")
        with open(fixture) as f:
            self.assertEqual(f.read().strip(), api.GENERATED_HTML_CSP)

    def test_every_download_is_nosniff(self):
        self._generated("report.txt", "hello")
        fid = self.upload("notes.txt").json()["file_id"]
        for url in ("/api/generated/report.txt", "/api/generated/report.txt?inline=1",
                    f"/api/files/{fid}", f"/api/files/{fid}?inline=1", "/api/documents/notes.txt/download"):
            self.assertEqual(self.client.get(url).headers.get("x-content-type-options"), "nosniff", url)

    def test_cors_only_trusts_the_app(self):
        for origin in ("null", "https://evil.example"):
            r = self.client.get("/api/threads", headers={"Origin": origin})
            self.assertNotIn("access-control-allow-origin", r.headers, origin)
            pre = self.client.options("/api/documents", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
            self.assertNotIn("access-control-allow-origin", pre.headers, origin)
        ok = self.client.get("/api/threads", headers={"Origin": "http://127.0.0.1:5173"})
        self.assertEqual(ok.headers.get("access-control-allow-origin"), "http://127.0.0.1:5173")



class ThreadsListTest(ApiTestBase):
    """DFX-13: the chat list is a table kept up to date on each turn."""

    def setUp(self):
        super().setUp()
        import threads_backend
        self.tb = threads_backend
        # This test's own database (another test file may have pointed the
        # module elsewhere); restored afterwards.
        self._saved_path = threads_backend.THREADS_DB_PATH
        threads_backend.THREADS_DB_PATH = os.path.join(self.root, "chatbot.db")
        self.tb.backfill([])  # a fresh database: nothing to copy in

    def tearDown(self):
        self.tb.THREADS_DB_PATH = self._saved_path
        super().tearDown()

    def send(self, thread_id, message="", attachments=()):
        with mock.patch.object(api, "_stream_graph_events", lambda graph_input, tid: iter(())):
            r = self.client.post("/api/chat/stream", json={
                "thread_id": thread_id, "message": message, "attachments": list(attachments)})
        self.assertEqual(r.status_code, 200, r.text)

    def titles(self):
        return [t["title"] for t in self.client.get("/api/threads").json()]

    def test_new_chats_appear_and_active_ones_rise(self):
        self.send("t1", "first chat about budgets")
        self.send("t2", "second chat")
        self.assertEqual(self.titles(), ["second chat", "first chat about budgets"])
        self.send("t1", "a follow-up")  # activity moves it up; its title stays
        self.assertEqual(self.titles(), ["first chat about budgets", "second chat"])

    def test_long_messages_and_file_only_messages_get_short_titles(self):
        self.send("t1", "x" * 80)
        fid = self.upload("claim.txt").json()["file_id"]
        self.send("t2", "", [{"file_id": fid}])
        self.assertEqual(self.titles(), ["claim.txt", "x" * 40 + "…"])

    def test_generated_title_replaces_the_first_message(self):
        self.send("t1", "hello there")
        self.tb.set_title("t1", "Budget planning")
        self.assertEqual(self.titles(), ["Budget planning"])
        self.send("t1", "more")  # later activity keeps the generated title
        self.assertEqual(self.titles(), ["Budget planning"])

    def test_delete_removes_the_chat(self):
        self.send("t1", "keep")
        self.send("t2", "remove me")
        self.assertEqual(self.client.delete("/api/threads/t2").status_code, 200)
        self.assertEqual(self.titles(), ["keep"])

    def test_order_and_titles_survive_a_restart(self):
        self.send("t1", "older")
        self.send("t2", "newer")
        # A fresh copy of the module, as after a restart, reads the same table.
        import importlib.util
        spec = importlib.util.spec_from_file_location("threads_backend_restarted", os.path.join(ROOT, "threads_backend.py"))
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
        fresh.THREADS_DB_PATH = self.tb.THREADS_DB_PATH
        self.assertEqual([t["title"] for t in fresh.list_threads()], ["newer", "older"])

    def test_chats_from_before_the_table_are_copied_in_once(self):
        import sqlite3
        conn = sqlite3.connect(self.tb.THREADS_DB_PATH)
        conn.execute("DELETE FROM threads_meta")
        conn.commit()
        conn.close()
        from langchain_core.messages import HumanMessage
        cfg = {"configurable": {"thread_id": "old-thread"}}
        api.chatbot.update_state(cfg, {"messages": [HumanMessage(content="an old question from last week")]})
        with mock.patch.object(api, "retrieve_all_threads", wraps=api.retrieve_all_threads):
            self.assertIn("an old question from last week", self.titles())
        self.assertTrue(self.tb.is_backfilled())
        import langgraph_backend
        with mock.patch.object(langgraph_backend.checkpointer, "list", side_effect=AssertionError("scanned again")):
            self.assertIn("an old question from last week", self.titles())  # no second scan

    def test_list_is_fast_with_1000_chats(self):
        import time
        self.tb.backfill((f"t{i}", f"Chat {i}", f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}+00:00") for i in range(1000))
        self.client.get("/api/threads")  # warm up
        start = time.perf_counter()
        r = self.client.get("/api/threads")
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.assertEqual(len(r.json()), 1000)
        self.assertEqual(r.json()[0]["title"], "Chat 999")  # newest activity first
        self.assertLess(elapsed_ms, 100, f"/api/threads took {elapsed_ms:.1f} ms")

    def test_note_file_endpoint_is_gone(self):
        r = self.client.post("/api/threads/t1/note-file", json={"filename": "a.txt"})
        self.assertIn(r.status_code, (404, 405))


if __name__ == "__main__":
    unittest.main()
