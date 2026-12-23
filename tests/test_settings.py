"""
core/ package and central settings (DFX-133).

    .venv/bin/python -m unittest tests.test_settings -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# Some modules tested below still build model clients on import (DFX-17
# removes that); a placeholder key lets them load. Nothing calls the API.
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

from core import settings as cs  # noqa: E402

VARS = ["OPENAI_API_KEY", "GROQ_API_KEY", "DFX_ROUTER_MODEL", "NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD",
        "NEO4J_DATABASE", "MAX_UPLOAD_MB", "MAX_OCR_PAGES", "OCR_TIMEOUT_S", "ATTACHMENT_INLINE_MAX_TOKENS",
        "CONTEXT_HISTORY_MAX_TOKENS", "CONTEXT_TOOL_RESULT_MAX_TOKENS", "DFX_TRUST_CONTEXT_HEADERS", "ENV"]


class SettingsTest(unittest.TestCase):
    def test_defaults_match_the_old_behaviour(self):
        s = cs.get_settings({})
        self.assertEqual(
            (s.router_model, s.neo4j_database, s.max_upload_mb, s.max_upload_bytes, s.max_ocr_pages, s.ocr_timeout_s,
             s.attachment_inline_max_tokens, s.context_history_max_tokens, s.context_tool_result_max_tokens,
             s.trust_context_headers, s.openai_api_key, s.neo4j_configured),
            ("gpt-4.1-mini", "neo4j", 50.0, 50 * 1024 * 1024, 50, 30, 15000, None, None, False, None, False))

    def test_every_variable_is_read(self):
        env = {"OPENAI_API_KEY": "sk-a", "GROQ_API_KEY": "gq", "DFX_ROUTER_MODEL": "m", "NEO4J_URI": "neo4j://x",
               "NEO4J_USERNAME": "u", "NEO4J_PASSWORD": "p", "NEO4J_DATABASE": "db", "MAX_UPLOAD_MB": "0.5",
               "MAX_OCR_PAGES": "7", "OCR_TIMEOUT_S": "9", "ATTACHMENT_INLINE_MAX_TOKENS": "1000",
               "CONTEXT_HISTORY_MAX_TOKENS": "64000", "CONTEXT_TOOL_RESULT_MAX_TOKENS": "500",
               "DFX_TRUST_CONTEXT_HEADERS": "1", "ENV": "dev"}
        self.assertEqual(set(env), set(VARS))  # the docstring table and this list stay complete
        s = cs.get_settings(env)
        self.assertEqual(
            (s.openai_api_key, s.groq_api_key, s.router_model, s.neo4j_uri, s.neo4j_username, s.neo4j_password,
             s.neo4j_database, s.max_upload_bytes, s.max_ocr_pages, s.ocr_timeout_s, s.attachment_inline_max_tokens,
             s.context_history_max_tokens, s.context_tool_result_max_tokens, s.trust_context_headers,
             s.neo4j_configured),
            ("sk-a", "gq", "m", "neo4j://x", "u", "p", "db", 512 * 1024, 7, 9, 1000, 64000, 500, True, True))
        self.assertEqual((s.env, s.dev_tools_enabled), ("dev", True))
        self.assertFalse(cs.get_settings({"ENV": "production"}).dev_tools_enabled)
        self.assertFalse(cs.get_settings({}).dev_tools_enabled)

    def test_bad_values_fall_back_to_defaults(self):
        for bad in ("", "  ", "lots", "-3", "0"):
            s = cs.get_settings({"MAX_UPLOAD_MB": bad, "MAX_OCR_PAGES": bad, "OCR_TIMEOUT_S": bad,
                                 "ATTACHMENT_INLINE_MAX_TOKENS": bad, "CONTEXT_HISTORY_MAX_TOKENS": bad,
                                 "CONTEXT_TOOL_RESULT_MAX_TOKENS": bad, "DFX_TRUST_CONTEXT_HEADERS": bad,
                                 "DFX_ROUTER_MODEL": "", "NEO4J_DATABASE": ""})
            self.assertEqual(s, cs.Settings(), bad)

    def test_only_1_trusts_context_headers(self):
        for value, expected in (("1", True), (" 1 ", True), ("true", False), ("yes", False)):
            self.assertIs(cs.get_settings({"DFX_TRUST_CONTEXT_HEADERS": value}).trust_context_headers, expected)

    def test_settings_are_read_when_asked_for(self):
        with mock.patch.dict(os.environ, {"MAX_OCR_PAGES": "3"}):
            self.assertEqual(cs.get_settings().max_ocr_pages, 3)
        with mock.patch.dict(os.environ, {"MAX_OCR_PAGES": "4"}):
            self.assertEqual(cs.get_settings().max_ocr_pages, 4)

    def test_settings_are_read_only(self):
        with self.assertRaises(Exception):
            cs.get_settings({}).max_ocr_pages = 1

    def test_load_env_file_never_overrides(self):
        d = tempfile.mkdtemp(prefix="settings-env-")
        path = os.path.join(d, ".env")
        with open(path, "w") as f:
            f.write("DFX_TEST_ONLY_A=from-file\nDFX_TEST_ONLY_B=from-file\n")
        with mock.patch.dict(os.environ, {"DFX_TEST_ONLY_A": "already-set"}):
            os.environ.pop("DFX_TEST_ONLY_B", None)
            self.assertTrue(cs.load_env_file(path))
            self.assertEqual((os.environ["DFX_TEST_ONLY_A"], os.environ["DFX_TEST_ONLY_B"]), ("already-set", "from-file"))


class ModulesUseSettingsTest(unittest.TestCase):
    """The modules that read env vars before now go through core.settings."""

    def test_upload_limit_ocr_limits_context_and_headers(self):
        import context_backend
        import extract_backend
        import request_context
        import safe_paths
        env = {"MAX_UPLOAD_MB": "2", "MAX_OCR_PAGES": "5", "OCR_TIMEOUT_S": "6", "CONTEXT_HISTORY_MAX_TOKENS": "777",
               "CONTEXT_TOOL_RESULT_MAX_TOKENS": "88", "DFX_TRUST_CONTEXT_HEADERS": "1"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(safe_paths.max_upload_bytes(), 2 * 1024 * 1024)
            self.assertEqual((extract_backend.max_ocr_pages(), extract_backend.ocr_timeout_s()), (5, 6))
            self.assertEqual(context_backend.history_max_tokens("any-model"), 777)
            self.assertEqual(context_backend.tool_result_max_tokens(), 88)
            self.assertTrue(request_context.headers_allowed())
        with mock.patch.dict(os.environ, {k: "" for k in env}):
            self.assertEqual(safe_paths.max_upload_bytes(), 50 * 1024 * 1024)
            self.assertEqual(context_backend.tool_result_max_tokens(), context_backend.DEFAULT_TOOL_RESULT_MAX_TOKENS)
            self.assertFalse(request_context.headers_allowed())

    def test_no_module_outside_core_settings_reads_the_environment(self):
        """Only files tracked in git: local folders (a stray venv, data/)
        are not the app's code."""
        import re
        tracked = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True,
                                 check=True).stdout.split()
        self.assertIn("api.py", tracked)
        offenders = []
        for rel in tracked:
            if rel == "core/settings.py" or rel.split("/")[0] in ("tests", "evals"):
                continue
            with open(os.path.join(ROOT, rel)) as f:
                if re.search(r"os\.getenv\(|os\.environ(\.get\(|\[)", f.read()):
                    offenders.append(rel)
        self.assertEqual(offenders, [])


class CorePackageTest(unittest.TestCase):
    def test_importing_core_opens_nothing_and_reads_no_env_file(self):
        """Import core, core.tools and core.settings in a fresh interpreter
        where network and database connections raise: nothing is opened,
        no heavy module is loaded, and .env is not read."""
        code = r'''
import json, os, socket, sqlite3, sys
sys.path.insert(0, sys.argv[1])
def refuse(*a, **k):
    raise AssertionError("connection opened on import")
socket.socket.connect = refuse
socket.create_connection = refuse
sqlite3.connect = refuse
before = dict(os.environ)
import core, core.tools, core.settings
core.settings.get_settings()
heavy = [m for m in ("db", "shared_backend", "langchain_openai", "openai", "httpx", "faiss", "torch", "dotenv")
         if m in sys.modules]
print(json.dumps({"heavy": heavy, "env_changed": dict(os.environ) != before}))
'''
        env = {k: v for k, v in os.environ.items() if k not in VARS}
        out = subprocess.run([sys.executable, "-I", "-c", code, ROOT], capture_output=True, text=True, env=env,
                             cwd=tempfile.mkdtemp(), timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout.strip().splitlines()[-1]), {"heavy": [], "env_changed": False})


class StreamlitRetiredTest(unittest.TestCase):
    def test_streamlit_is_gone(self):
        self.assertFalse(os.path.exists(os.path.join(ROOT, "streamlit_frontend.py")))
        for name in ("pyproject.toml", "uv.lock", "requirements.txt"):
            with open(os.path.join(ROOT, name)) as f:
                self.assertNotIn("streamlit", f.read().lower(), name)

    def test_the_kg_viewer_script_is_kept(self):
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "lib", "vis-9.1.2", "vis-network.min.js")))


if __name__ == "__main__":
    unittest.main()
