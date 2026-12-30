"""
Setup files (DFX-122): .env.example documents every variable the code reads,
images never contain secrets or local data, and docker compose describes an
api, a frontend and an optional Neo4j. Docker itself isn't needed: these read
the files.

    .venv/bin/python -m unittest tests.test_setup_files -v
"""
import fnmatch
import os
import re
import subprocess
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def example_names():
    names = set()
    for line in read(".env.example").splitlines():
        m = re.match(r"\s*([A-Z][A-Z0-9_]*)=", line)
        if m:
            names.add(m.group(1))
    return names


class EnvExampleTest(unittest.TestCase):
    def test_every_setting_the_code_reads_is_documented(self):
        source = read("core", "settings.py")
        read_by_settings = set(re.findall(r'env(?:\.get\(|, )"([A-Z][A-Z0-9_]*)"', source))
        self.assertGreaterEqual(len(read_by_settings), 19)        # the parser finds them all
        self.assertEqual(read_by_settings - example_names(), set())

    def test_no_other_module_reads_the_environment_directly(self):
        # Settings come only from core/settings.py (DFX-133), so the check above is complete.
        out = subprocess.run(["git", "grep", "-nE", r"os\.(getenv|environ\.get|environ\[)", "--", "*.py",
                              ":!tests", ":!evals", ":!core/settings.py"],
                             cwd=ROOT, capture_output=True, text=True).stdout
        self.assertEqual(out.strip(), "")

    def test_tracing_is_documented_off_with_langsmiths_real_endpoint(self):
        text = read(".env.example")
        self.assertIn("LANGSMITH_TRACING=false", text)
        self.assertIn("LANGSMITH_ENDPOINT=https://api.smith.langchain.com", text)
        self.assertNotRegex(text, r"(?m)^LANG\w*_ENDPOINT=https://langchain\.com")

    def test_it_holds_no_values_that_look_like_secrets(self):
        for line in read(".env.example").splitlines():
            m = re.match(r"\s*([A-Z0-9_]*(KEY|PASSWORD|TOKEN|SECRET)[A-Z0-9_]*)=(.*)", line)
            if m:
                self.assertEqual(m.group(3).strip(), "", m.group(1))


class DockerIgnoreTest(unittest.TestCase):
    def patterns(self):
        return [p.strip() for p in read(".dockerignore").splitlines() if p.strip() and not p.startswith("#")]

    def ignored(self, path):
        verdict = False
        for p in self.patterns():
            neg = p.startswith("!")
            pat = p[1:] if neg else p
            pat = pat.rstrip("/")
            hit = fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(path, pat + "/*") or path.startswith(pat + "/")
            if hit:
                verdict = not neg
        return verdict

    def test_secrets_and_local_data_never_reach_an_image(self):
        for path in (".env", ".env.local", "chatbot.db", "chatbot.db-wal", "chatbot.db-x-checkpoints-5-checkpoint.bin",
                     "data/default/default/uploads/x.pdf", "faiss_index/index.faiss", ".venv/bin/python",
                     "frontend/node_modules/vite/index.js", "skills/users/mine/SKILL.md", ".git/config"):
            self.assertTrue(self.ignored(path), path)

    def test_what_the_build_needs_is_kept(self):
        for path in (".env.example", "pyproject.toml", "uv.lock", "api.py", "core/settings.py",
                     "assets/fonts/NotoSans-Regular.ttf", "skills/platform/web-research/SKILL.md",
                     "frontend/package.json", "frontend/src/App.tsx", "docker/nginx.conf"):
            self.assertFalse(self.ignored(path), path)


class ComposeTest(unittest.TestCase):
    def setUp(self):
        self.compose = yaml.safe_load(read("docker-compose.yml"))
        self.services = self.compose["services"]

    def test_api_frontend_and_an_optional_neo4j(self):
        self.assertEqual(set(self.services), {"api", "frontend", "neo4j"})
        self.assertEqual(self.services["neo4j"]["profiles"], ["kg"])     # off unless asked for
        self.assertNotIn("profiles", self.services["api"])
        self.assertNotIn("profiles", self.services["frontend"])

    def test_only_the_frontend_is_published_and_data_is_in_a_volume(self):
        self.assertEqual(self.services["frontend"]["ports"], ["8080:80"])
        self.assertNotIn("ports", self.services["api"])
        self.assertNotIn("ports", self.services["neo4j"])
        self.assertIn("dfx-data:/data", self.services["api"]["volumes"])
        self.assertEqual(self.services["api"]["env_file"], [{"path": ".env", "required": False}])
        self.assertEqual(self.services["frontend"]["depends_on"]["api"]["condition"], "service_healthy")

    def test_the_files_it_builds_from_exist(self):
        for name in ("api", "frontend"):
            build = self.services[name]["build"]
            self.assertEqual(build["context"], ".")
            self.assertTrue(os.path.isfile(os.path.join(ROOT, build["dockerfile"])), build["dockerfile"])

    def test_the_api_image_installs_the_lock_and_tesseract_and_runs_from_the_volume(self):
        text = read("docker", "api.Dockerfile")
        self.assertIn("uv sync --frozen --no-dev", text)
        self.assertIn("tesseract-ocr", text)
        self.assertIn("USER app", text)
        self.assertRegex(text, r"(?m)^WORKDIR /data$")
        self.assertIn("/api/health", text)

    def test_nginx_streams_chat_answers_and_drops_identity_headers(self):
        text = read("docker", "nginx.conf")
        self.assertIn("proxy_pass http://api:8000;", text)
        self.assertIn("proxy_buffering off;", text)
        self.assertIn('proxy_set_header X-User-Id "";', text)
        self.assertIn('proxy_set_header X-Workspace-Id "";', text)


class CpuTorchTest(unittest.TestCase):
    """DFX-150: Linux installs PyTorch's CPU build, never PyPI's CUDA build."""

    def test_the_lock_has_no_cuda_packages_and_a_cpu_torch_for_linux(self):
        import tomllib
        with open(os.path.join(ROOT, "uv.lock"), "rb") as f:
            packages = tomllib.load(f)["package"]
        names = {p["name"] for p in packages}
        self.assertEqual({n for n in names if n.startswith(("nvidia-", "cuda-")) or n == "triton"}, set())
        cpu = [p for p in packages if p["name"] == "torch"
               and p["source"].get("registry") == "https://download.pytorch.org/whl/cpu"]
        self.assertEqual(len(cpu), 1)
        self.assertTrue(cpu[0]["version"].endswith("+cpu"))
        wheels = " ".join(w["url"] for w in cpu[0]["wheels"])
        for arch in ("manylinux_2_28_aarch64", "manylinux_2_28_x86_64"):   # Apple Silicon and Intel Docker
            self.assertIn(f"cp314-cp314-{arch}", wheels)

    def test_requirements_txt_can_find_the_cpu_build(self):
        # Without the extra index, pip on Linux can't find torch==…+cpu.
        text = read("requirements.txt")
        self.assertIn("--extra-index-url https://download.pytorch.org/whl/cpu", text)
        self.assertRegex(text, r"(?m)^torch==[\d.]+\+cpu ; sys_platform == 'linux'$")
        self.assertNotRegex(text, r"(?m)^(nvidia-|cuda-|triton)")
        self.assertIn("--emit-index-url", text.splitlines()[1])           # the documented command

    def test_the_cpu_index_is_used_for_torch_only(self):
        import tomllib
        with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
            uv = tomllib.load(f)["tool"]["uv"]
        index = next(i for i in uv["index"] if i["name"] == "pytorch-cpu")
        self.assertTrue(index["explicit"])                                # nothing else is looked up there
        self.assertEqual(list(uv["sources"]), ["torch"])
        self.assertEqual(uv["sources"]["torch"], [{"index": "pytorch-cpu", "marker": "sys_platform == 'linux'"}])


class RepoFilesTest(unittest.TestCase):
    def test_no_database_or_checkpoint_file_is_tracked(self):
        tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
        self.assertEqual([f for f in tracked if f.startswith("chatbot.db")], [])

    def test_the_readme_explains_the_docker_setup(self):
        text = read("README.md")
        self.assertIn("### Quick start with Docker", text)
        self.assertIn("docker compose up --build", text)
        self.assertIn("cp -n .env.example .env", text)

    def test_no_setup_instruction_can_overwrite_an_existing_env(self):
        # A plain "cp .env.example .env" replaced a real .env (with keys) by the
        # empty template during DFX-122 testing; every instruction uses -n.
        for name in ("README.md", "docker-compose.yml", ".env.example"):
            for line in read(name).splitlines():
                if re.search(r"\bcp\b.*\.env\.example\s+\.env\b", line):
                    self.assertRegex(line, r"\bcp\s+-n\b", f"{name}: {line.strip()}")


if __name__ == "__main__":
    unittest.main()
