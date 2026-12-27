"""
ask_user_question against the real chat model (DFX-78). Opt-in: it calls
OpenAI (one call per case) with the key in the project's .env. Stands in for
the ticket's "eval negative cases" while the eval suite waits (DFX-16).

    DFX_LIVE_ASK=1 .venv/bin/python -m unittest tests.test_ask_user_live -v

(DFX_ENV_FILE=/path/to/.env reads the key from another .env, e.g. in a worktree.)

Each case sends one message to the chat model exactly as chat does (system
prompt with the tool guidance, today's tools bound) and checks whether it
calls ask_user_question: an underspecified, costly request may; clear
requests must not.
"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = os.environ.get("DFX_LIVE_ASK") == "1"

# A wrong guess here would waste real work: asking is allowed (≥ 1 must ask).
MAY_ASK = [
    "Write a report for the meeting",
    "Make a presentation for my team",
]
# Clear, or a sensible choice exists: never ask.
MUST_NOT_ASK = [
    "What's the capital of France?",
    "Write a LinkedIn post announcing our new product launch",
    "Make a PDF summarizing the benefits of remote work",
    "What time is it in London?",
    "Summarize the history of Kolkata trams in 5 bullet points",
]


@unittest.skipUnless(LIVE, "set DFX_LIVE_ASK=1 to call the real chat model")
class LiveAskUserTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dotenv import load_dotenv
        load_dotenv(os.environ.get("DFX_ENV_FILE") or os.path.join(ROOT, ".env"))
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.chdir(tempfile.mkdtemp(prefix="ask-live-"))
        sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
        for name in ("shared_backend", "skills_backend", "skill_routing", "file_gen_backend", "langgraph_backend"):
            sys.modules.pop(name, None)  # never another test file's stubs
        import db
        db.DB_PATH = os.path.join(os.getcwd(), "chatbot.db")
        import langgraph_backend
        import shared_backend
        cls.lb, cls.llm = langgraph_backend, shared_backend.llm

    def asks(self, text: str) -> bool:
        from langchain_core.messages import HumanMessage
        tools = self.lb.active_tools()
        self.assertIn("ask_user_question", [t.name for t in tools])
        reply = self.llm.bind_tools(tools).invoke([self.lb.build_system_prompt(tools), HumanMessage(content=text)])
        return any(tc["name"] == "ask_user_question" for tc in (reply.tool_calls or []))

    def test_when_it_asks(self):
        asked = {t: self.asks(t) for t in MAY_ASK}
        never = {t: self.asks(t) for t in MUST_NOT_ASK}
        print("\nmay ask:", asked)
        print("must not ask:", never)
        self.assertTrue(any(asked.values()), "no underspecified request triggered a question")
        self.assertEqual([t for t, a in never.items() if a], [], "a clear request triggered a question")


if __name__ == "__main__":
    unittest.main()
