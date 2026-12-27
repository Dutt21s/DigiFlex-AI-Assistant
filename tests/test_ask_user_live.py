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


UNRELATED_DOC = (
    "(📄 task_sharing_proposal.pdf)\nTask feature connect and governance proposal dated 21 September 2026. "
    "Options for cross-group Task sharing and Skill access: (a) shared Task library, (b) per-group copies. "
    "Risks: permission drift, duplicated Skills.\n"
    "[Citation tag for this content — copy it exactly, right after the sentence that uses it: "
    "(📄 task_sharing_proposal.pdf)]")
QUESTIONS = [
    {"header": "Deliverable", "question": "What should I prepare for the meeting?", "multi_select": False,
     "options": [{"label": "Written report"}, {"label": "Slide deck"}, {"label": "Meeting minutes"}]},
    {"header": "Topic", "question": "What should it cover?", "multi_select": False,
     "options": [{"label": "Meeting recap"}, {"label": "Project status"}]},
]
NOTES = ("Meeting notes, 28 Dec: we agreed to launch the beta on 31 Dec at 11:00 IST for 150 pilot accounts. "
         "Vikram merges exponential backoff by Tue 4 PM; Priya signs off QA Wed morning; Ananya closes legal "
         "copy by Wed noon; Rohan queues the invite email.")


@unittest.skipUnless(LIVE, "set DFX_LIVE_ASK=1 to call the real chat model")
class LiveSourceMaterialTest(unittest.TestCase):
    """DFX-78 manual test: after the card (Slide deck · Meeting recap) the model
    searched Space, found an unrelated proposal and built a deck from it. It
    must ask for the meeting's notes instead; with notes it still makes it."""

    @classmethod
    def setUpClass(cls):
        LiveAskUserTest.setUpClass.__func__(cls)

    def run_turns(self, messages, max_steps=4):
        """Drive the model like chat does; retrieve_documents returns an
        unrelated document. Returns (tool names called, final text)."""
        from langchain_core.messages import ToolMessage
        tools = self.lb.active_tools()
        bound = self.llm.bind_tools(tools)
        called = []
        for _ in range(max_steps):
            reply = bound.invoke([self.lb.build_system_prompt(tools), *messages])
            messages.append(reply)
            if not reply.tool_calls:
                return called, reply.content
            for tc in reply.tool_calls:
                called.append(tc["name"])
                if tc["name"] == "generate_file":
                    return called, ""
                content = UNRELATED_DOC if tc["name"] == "retrieve_documents" else "No results found."
                messages.append(ToolMessage(content=content, tool_call_id=tc["id"], name=tc["name"]))
        return called, ""

    def answered(self, opening: str):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        return [HumanMessage(content=opening),
                AIMessage(content="", tool_calls=[{"name": "ask_user_question", "id": "q1", "args": {"questions": QUESTIONS}}]),
                ToolMessage(content="The user answered:\n- Deliverable (What should I prepare for the meeting?): Slide deck\n"
                                    "- Topic (What should it cover?): Meeting recap\nCarry on with the task using these answers.",
                            tool_call_id="q1", name="ask_user_question")]

    def test_without_the_notes_it_asks_for_them(self):
        called, text = self.run_turns(self.answered("write a report for the meeting"))
        print("\nno notes ->", called, "|", text[:200].replace("\n", " "))
        self.assertNotIn("generate_file", called, "built a deck without the meeting's material")
        self.assertTrue(text, "no reply asking for the notes")

    def test_with_the_notes_it_makes_the_deck(self):
        called, _ = self.run_turns(self.answered("write a report for the meeting. " + NOTES))
        print("\nwith notes ->", called)
        self.assertIn("generate_file", called)


if __name__ == "__main__":
    unittest.main()
