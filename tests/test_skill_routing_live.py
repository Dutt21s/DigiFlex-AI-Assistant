"""
Skill routing against the real routing model (DFX-41). Opt-in: it calls
OpenAI (one short call per case) with the key in the project's .env.

    DFX_LIVE_ROUTING=1 .venv/bin/python -m unittest tests.test_skill_routing_live -v

(DFX_ENV_FILE=/path/to/.env reads the key from another .env, e.g. in a worktree.)

Runs every labelled case in skill_routing_cases.py through
skill_routing.route in a fresh temporary database with the platform
skills, then checks: ≥ 90% routed correctly (including "no skill"),
routing p50 < 1.5 s and p95 < 2.5 s. Prints every miss and the slowest.

Latency is one call to the routing model (gpt-4.1-mini) plus ~50 ms of
search. Measured 2026-12-18: 26/26 correct, p50 ~1.3 s, p95 1.6–2.3 s; the
p95 swings with the API's response time, so 1.5 s at p95 can't be held.
"""
import os
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = os.environ.get("DFX_LIVE_ROUTING") == "1"


@unittest.skipUnless(LIVE, "set DFX_LIVE_ROUTING=1 to call the real routing model")
class LiveSkillRoutingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dotenv import load_dotenv
        load_dotenv(os.environ.get("DFX_ENV_FILE") or os.path.join(ROOT, ".env"))
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.chdir(tempfile.mkdtemp(prefix="routing-live-"))
        sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
        for name in ("shared_backend", "skills_backend", "skill_routing"):
            sys.modules.pop(name, None)  # never another test file's stubs
        import db
        db.DB_PATH = os.path.join(os.getcwd(), "chatbot.db")
        import skill_routing
        cls.router = skill_routing
        # The app keeps one HTTP connection open; warm it up like a running
        # server would be, so connection setup isn't counted as routing time.
        from langchain_core.messages import HumanMessage
        skill_routing.route([HumanMessage(content="warm up")], thread_id="warm-up")

    def test_labelled_cases(self):
        from langchain_core.messages import HumanMessage
        from skill_routing_cases import ATTACHMENT_CASES, CASES
        results = []
        for message, expected in CASES:
            r = self.router.route([HumanMessage(content=message)], thread_id="live")
            results.append((message, expected, r))
        for message, files, expected in ATTACHMENT_CASES:  # DFX-105
            msg = HumanMessage(content=message, additional_kwargs={
                "attachments": [{"file_id": f"f{i}", "filename": f} for i, f in enumerate(files)]})
            r = self.router.route([msg], thread_id="live")
            results.append((f"{message} [attached: {', '.join(files)}]", expected, r))
        correct = [x for x in results if x[2].skill_id == x[1]]
        latencies = sorted(r.latency_ms for _, _, r in results)
        p95 = latencies[min(len(latencies) - 1, int(round(0.95 * len(latencies))) - 1)]
        print(f"\nrouted correctly: {len(correct)}/{len(results)}; latency p50 {latencies[len(latencies) // 2]} ms, p95 {p95} ms")
        for message, expected, r in sorted(results, key=lambda x: -x[2].latency_ms)[:3]:
            print(f"  slowest {r.latency_ms} ms: {message[:50]!r}")
        for message, expected, r in results:
            if r.skill_id != expected:
                print(f"  MISS {message[:60]!r}: expected {expected}, got {r.skill_id} ({r.trigger}: {r.reason})")
        self.assertGreaterEqual(len(correct) / len(results), 0.9)
        self.assertLess(latencies[len(latencies) // 2], 1500)
        self.assertLess(p95, 2500)

    def test_requests_needing_the_users_choice_go_to_chat(self):
        """DFX-78: chat can ask with a question card; skills can't yet."""
        from langchain_core.messages import HumanMessage
        from skill_routing_cases import CHOICE_CASES
        routes = {m: self.router.route([HumanMessage(content=m)], thread_id="live-choice") for m in CHOICE_CASES}
        print("\nneeds choice:", {m: (r.skill_id, r.reason) for m, r in routes.items()})
        self.assertEqual({m: r.skill_id for m, r in routes.items()}, {m: None for m in CHOICE_CASES})

    def test_file_requests(self):
        """DFX-145: with "Ask first", file requests go to chat (approval card);
        with "Always allow", to the skill, which can now create the file."""
        import tool_policy_backend
        from langchain_core.messages import HumanMessage
        from skill_routing_cases import FILE_CASES
        misses = []
        for policy in ("ask", "auto"):
            tool_policy_backend.set_policy("generate_file", policy)
            for message, skill in FILE_CASES:
                r = self.router.route([HumanMessage(content=message)], thread_id="live-files")
                expected = None if policy == "ask" else skill
                if r.skill_id != expected:
                    misses.append(f"{policy}: {message[:50]!r} expected {expected}, got {r.skill_id} ({r.reason})")
        tool_policy_backend.set_policy("generate_file", "ask")
        print(f"\nfile requests: {2 * len(FILE_CASES) - len(misses)}/{2 * len(FILE_CASES)} routed as expected")
        for m in misses:
            print("  MISS", m)
        self.assertLessEqual(len(misses), 1)


if __name__ == "__main__":
    unittest.main()
