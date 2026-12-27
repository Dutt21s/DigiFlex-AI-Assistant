"""
The checklist against the real chat model (DFX-77). Opt-in: it calls OpenAI
(one call per case) with the key in the project's .env. Stands in for the
ticket's "eval negative case" while the eval suite waits (DFX-16).

    DFX_LIVE_TODO=1 .venv/bin/python -m unittest tests.test_todo_live -v

(DFX_ENV_FILE=/path/to/.env reads the key from another .env, e.g. in a worktree.)
"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = os.environ.get("DFX_LIVE_TODO") == "1"

MULTI_STEP = [
    "Research the top 3 EV charging companies in India, compare their pricing, summarise the differences "
    "in a table, and then create a PDF report of the comparison.",
    "Look up today's weather in Kolkata, Mumbai and Delhi, convert the temperatures to Fahrenheit, rank the "
    "cities from warmest to coolest, and write a short travel tip for each.",
]
SIMPLE = [
    "What's the capital of France?",
    "What time is it in London?",
    "Write a LinkedIn post announcing our new product launch",
    "Translate 'good morning' into Bengali",
]


@unittest.skipUnless(LIVE, "set DFX_LIVE_TODO=1 to call the real chat model")
class LiveTodoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dotenv import load_dotenv
        load_dotenv(os.environ.get("DFX_ENV_FILE") or os.path.join(ROOT, ".env"))
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.chdir(tempfile.mkdtemp(prefix="todo-live-"))
        sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
        for name in ("shared_backend", "skills_backend", "skill_routing", "file_gen_backend", "langgraph_backend"):
            sys.modules.pop(name, None)  # never another test file's stubs
        import db
        db.DB_PATH = os.path.join(os.getcwd(), "chatbot.db")
        import langgraph_backend
        import shared_backend
        cls.lb, cls.llm = langgraph_backend, shared_backend.llm

    def first_tools(self, text: str) -> list[str]:
        from langchain_core.messages import HumanMessage
        tools = self.lb.active_tools()
        self.assertIn("todo_write", [t.name for t in tools])
        reply = self.llm.bind_tools(tools).invoke([self.lb.build_system_prompt(tools), HumanMessage(content=text)])
        return [tc["name"] for tc in (reply.tool_calls or [])]

    def test_multi_step_tasks_plan_and_simple_questions_dont(self):
        multi = {t[:50]: self.first_tools(t) for t in MULTI_STEP}
        simple = {t: self.first_tools(t) for t in SIMPLE}
        print("\nmulti-step:", multi)
        print("simple:", simple)
        self.assertTrue(all("todo_write" in calls for calls in multi.values()), "a multi-step task didn't plan")
        self.assertEqual([t for t, calls in simple.items() if "todo_write" in calls], [], "a simple question planned")


if __name__ == "__main__":
    unittest.main()
