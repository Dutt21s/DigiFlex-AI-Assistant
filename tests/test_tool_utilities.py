"""
Utility tools (DFX-79): current_time and the dev-only echo.

The graph test uses the scripted fake model of test_tool_approval; nothing
calls OpenAI.

    .venv/bin/python -m unittest tests.test_tool_utilities -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from unittest import mock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_tool_approval as harness  # noqa: E402  (stubs + langgraph_backend on a temp DB)
from core.settings import DEFAULT_TIMEZONE, Settings, get_settings  # noqa: E402
from core.tools import registry, runner, utilities  # noqa: E402
from core import dates  # noqa: E402  (the prompt date comes from here, DFX-148)
from core.tools.registry import ToolContext  # noqa: E402

WINTER = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
SUMMER = datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc)


def at(moment):
    return mock.patch.object(utilities, "_now", return_value=moment)


class CurrentTimeTest(unittest.TestCase):
    def test_london_in_winter_is_gmt(self):
        with at(WINTER):
            out = utilities.current_time.invoke({"timezone": "Europe/London"})
        self.assertTrue(out.startswith("2026-12-27T12:00:00+00:00\n"), out)
        self.assertIn("Time zone: Europe/London (UTC+00:00, GMT)", out)
        self.assertIn("Local time: Sunday, 27 December 2026, 12:00", out)

    def test_london_in_summer_is_bst(self):
        with at(SUMMER):
            out = utilities.current_time.invoke({"timezone": "Europe/London"})
        self.assertTrue(out.startswith("2026-07-01T13:00:00+01:00\n"), out)
        self.assertIn("(UTC+01:00, BST)", out)

    def test_half_hour_and_negative_offsets(self):
        with at(WINTER):
            nepal = utilities.current_time.invoke({"timezone": "Asia/Kathmandu"})
            newfoundland = utilities.current_time.invoke({"timezone": "America/St_Johns"})
        self.assertIn("2026-12-27T17:45:00+05:45", nepal)
        self.assertIn("UTC+05:45", nepal)
        self.assertIn("2026-12-27T08:30:00-03:30", newfoundland)
        self.assertIn("UTC-03:30", newfoundland)

    def test_no_zone_uses_the_configured_default(self):
        with at(WINTER), mock.patch.dict(os.environ, {"DFX_TIMEZONE": ""}):
            out = utilities.current_time.invoke({})
        self.assertIn("2026-12-27T17:30:00+05:30", out)
        self.assertIn("Time zone: Asia/Kolkata (UTC+05:30, IST)", out)
        with at(WINTER), mock.patch.dict(os.environ, {"DFX_TIMEZONE": "America/New_York"}):
            out = utilities.current_time.invoke({"timezone": "  "})
        self.assertIn("2026-12-27T07:00:00-05:00", out)

    def test_bad_zones_raise_a_message_the_model_can_act_on(self):
        for bad in ("Mars/Olympus", "../../etc/passwd", "/etc/localtime", "x" * 65, "Europe/London\x00",
                    "EUROPE/LONDON", "europe/london", "Europe", "zone.tab", "Etc/../UTC"):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as cm:
                utilities.current_time.invoke({"timezone": bad})
            self.assertIn("IANA", str(cm.exception))


    def test_name_length_limit(self):
        self.assertEqual(utilities.MAX_TIMEZONE_CHARS, 64)
        with self.assertRaises(ValueError) as cm:
            utilities.current_time.invoke({"timezone": "x" * 65})
        self.assertIn("Give an IANA", str(cm.exception))          # refused before any lookup
        with self.assertRaises(ValueError) as cm:
            utilities.current_time.invoke({"timezone": "x" * 64})
        self.assertIn("Unknown time zone", str(cm.exception))     # 64 is allowed to be looked up

    def test_utc_and_exact_spelling(self):
        with at(WINTER):
            self.assertIn("Time zone: UTC (UTC+00:00", utilities.current_time.invoke({"timezone": "UTC"}))


class EchoTest(unittest.TestCase):
    def test_returns_input_unchanged(self):
        for text in ("hello", "", "  spaces  \n", "ünïcode ✓ (📄 a.csv)"):
            self.assertEqual(utilities.echo.invoke({"text": text}), text)


class SettingsTest(unittest.TestCase):
    def test_timezone_setting_and_bad_values(self):
        self.assertEqual(DEFAULT_TIMEZONE, "Asia/Kolkata")
        self.assertEqual(get_settings({}).timezone, "Asia/Kolkata")
        self.assertEqual(get_settings({"DFX_TIMEZONE": " Europe/London "}).timezone, "Europe/London")
        for bad in ("", "Nowhere/Land", "../etc/passwd", "europe/london", "Europe", "zone.tab"):
            self.assertEqual(get_settings({"DFX_TIMEZONE": bad}).timezone, "Asia/Kolkata", bad)

    def test_system_prompt_date_uses_the_configured_zone(self):
        # 20:00 UTC on the 27th is already the 28th in Kolkata.
        late = datetime(2026, 12, 27, 20, 0, tzinfo=timezone.utc)

        class FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return late.astimezone(tz) if tz else late.replace(tzinfo=None)

        with mock.patch.object(dates, "datetime", FrozenDatetime), \
                mock.patch.dict(os.environ, {"DFX_TIMEZONE": ""}):
            self.assertIn("Monday, December 28, 2026", harness.lb.build_system_prompt([]).content)
        with mock.patch.object(dates, "datetime", FrozenDatetime), \
                mock.patch.dict(os.environ, {"DFX_TIMEZONE": "Europe/London"}):
            self.assertIn("Sunday, December 27, 2026", harness.lb.build_system_prompt([]).content)


class SpecsTest(unittest.TestCase):
    def test_current_time_spec(self):
        spec = registry.get("current_time")
        self.assertEqual((spec.risk, sorted(spec.surfaces), spec.activation, spec.dev_only),
                         ("read", ["chat", "skill"], "always", False))
        self.assertEqual(registry.default_policy(spec), "auto")
        self.assertIs(spec.load(), utilities.current_time)
        self.assertIn("timezone", spec.json_schema()["properties"])
        self.assertIn("current_time", spec.prompt)

    def test_echo_spec_is_dev_only(self):
        spec = registry.get("echo")
        self.assertEqual((spec.risk, sorted(spec.surfaces), spec.dev_only), ("internal", ["chat"], True))
        self.assertIs(spec.load(), utilities.echo)

    def test_decide_offers_current_time_and_hides_echo_in_production(self):
        prod = {d.spec.name: d for d in registry.decide(ToolContext(source="chat", settings=Settings()), {})}
        self.assertTrue(prod["current_time"].active)
        self.assertNotIn("echo", prod)
        dev = {d.spec.name: d for d in registry.decide(ToolContext(source="chat", settings=Settings(env="dev")), {})}
        self.assertTrue(dev["echo"].active)
        skill = {d.spec.name: d for d in registry.decide(ToolContext(source="skill", settings=Settings()), {})}
        self.assertTrue(skill["current_time"].active)

    def test_echo_absent_from_production_tool_lists(self):
        """A fresh process with ENV unset, production or test: the registry
        and chat's tool list never include echo."""
        code = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import core.tools.registry as r
chat = [s.name for s in r.all_specs() if "chat" in s.surfaces]  # what langgraph_backend binds
print(json.dumps({"all": [s.name for s in r.all_specs()], "chat": chat}))
'''
        for env_value in (None, "production", "test"):
            env = {k: v for k, v in os.environ.items() if k != "ENV"}
            if env_value:
                env["ENV"] = env_value
            out = subprocess.run([sys.executable, "-I", "-c", code, ROOT], capture_output=True, text=True,
                                 env=env, cwd=tempfile.mkdtemp(), timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            lists = json.loads(out.stdout.strip().splitlines()[-1])
            for names in lists.values():
                self.assertIn("current_time", names, env_value)
                self.assertNotIn("echo", names, env_value)
        self.assertNotIn("echo", harness.policy.TOOL_CATALOG)
        if not get_settings().dev_tools_enabled:
            self.assertNotIn("echo", [t.name for t in harness.lb.tools])

    def test_skills_get_current_time_but_never_echo(self):
        # skills_backend builds its list with include_dev=True; echo is chat-only.
        names = {s.name for s in registry.all_specs(include_dev=True) if "skill" in s.surfaces}
        self.assertIn("current_time", names)
        self.assertNotIn("echo", names)

    def test_runner_runs_both(self):
        with at(WINTER):
            result = runner.run(registry.get("current_time"), utilities.current_time, {"timezone": "Europe/London"})
        self.assertEqual(result.status, "ok")
        self.assertIn("2026-12-27T12:00:00+00:00", result.content)
        bad = runner.run(registry.get("current_time"), utilities.current_time, {"timezone": "Mars/Olympus"})
        self.assertEqual(bad.status, "error")
        self.assertIn("Unknown time zone", bad.content)
        echoed = runner.run(registry.get("echo"), utilities.echo, {"text": "ping"})
        self.assertEqual((echoed.status, echoed.content), ("ok", "ping"))


class GraphTest(unittest.TestCase):
    """'What time is it in London?' through the real graph and fake model."""

    def setUp(self):
        harness.reset_policy_tables()
        harness.FAKE_LLM.script.clear()
        harness.FAKE_LLM.bound_history.clear()
        self.thread = f"time-{uuid.uuid4()}"

    def test_current_time_runs_without_approval_and_the_answer_sees_it(self):
        call = harness.call("current_time", {"timezone": "Europe/London"})
        harness.FAKE_LLM.script.extend([AIMessage(content="", tool_calls=[call]),
                                        AIMessage(content="It's 12:00 in London.")])
        config = {"configurable": {"thread_id": self.thread}}
        with at(WINTER):
            state = harness.lb.chatbot.invoke({"messages": [HumanMessage(content="What time is it in London?")]},
                                              config)
        self.assertIn("current_time", harness.FAKE_LLM.bound_history[0])
        self.assertFalse(harness.lb.chatbot.get_state(config).next)  # no approval card: read tool, auto
        results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(len(results), 1)
        self.assertIn("2026-12-27T12:00:00+00:00", results[0].content)
        self.assertIn("Europe/London", results[0].content)
        self.assertEqual(state["messages"][-1].content, "It's 12:00 in London.")


if __name__ == "__main__":
    unittest.main()
