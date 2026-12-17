"""
Tool approval (DFX-9) and per-tool policies (DFX-45).

Runs the real LangGraph graph from langgraph_backend with a scripted fake
LLM and stub tools, so nothing touches the network, OpenAI, or the real
chatbot.db. Run with:

    .venv/bin/python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import types
import unittest
import uuid

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ---------- fake LLM + stub tools ----------

class ScriptedLLM(BaseChatModel):
    """Returns queued AIMessages in order; records the tool names bound for each call."""
    script: list = []
    bound_history: list = []
    input_history: list = []  # the messages sent on each call (DFX-10 tests)
    _bound: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self._bound = [t.name for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.bound_history.append(list(self._bound))
        self.input_history.append(list(messages))
        self._bound = []
        msg = self.script.pop(0) if self.script else AIMessage(content="final answer")
        return ChatResult(generations=[ChatGeneration(message=msg)])


TOOL_RUNS: list = []


@tool
def web_search(query: str) -> str:
    """Search the web."""
    TOOL_RUNS.append(("web_search", {"query": query}))
    return f"results for {query}"


@tool
def retrieve_documents(query: str) -> str:
    """Search uploaded documents."""
    TOOL_RUNS.append(("retrieve_documents", {"query": query}))
    return f"docs for {query}"


@tool
def run_task(task_name: str, user_input: str) -> str:
    """Run a saved task."""
    TOOL_RUNS.append(("run_task", {"task_name": task_name, "user_input": user_input}))
    return f"task {task_name} output"


@tool
def generate_file(file_type: str, filename: str, content: str) -> str:
    """Create a file."""
    TOOL_RUNS.append(("generate_file", {"file_type": file_type, "filename": filename, "content": content}))
    return f"[{filename}](/api/generated/{filename})"


FAKE_LLM = ScriptedLLM()


def _install_stubs():
    shared = types.ModuleType("shared_backend")
    shared.llm = FAKE_LLM
    shared.title_llm = FAKE_LLM
    shared.search_tool = web_search
    shared.retrieve_documents = retrieve_documents
    sys.modules["shared_backend"] = shared

    fg = types.ModuleType("file_gen_backend")
    fg.generate_file = generate_file
    sys.modules["file_gen_backend"] = fg

    tb = types.ModuleType("tasks_backend")
    tb.run_task = run_task
    tb.tasks_summary_for_prompt = lambda: "(none)"
    sys.modules["tasks_backend"] = tb

    sb = types.ModuleType("skills_backend")
    sb.match_skill = lambda text: None
    sb.execute_skill = lambda *a, **k: {"content": "", "skill_name": ""}
    sys.modules["skills_backend"] = sb


_TMP = tempfile.mkdtemp(prefix="tool-approval-test-")
_CWD = os.getcwd()
os.chdir(_TMP)  # langgraph_backend opens ./chatbot.db at import time
try:
    _install_stubs()
    import tool_policy_backend as policy  # noqa: E402
    import langgraph_backend as lb  # noqa: E402
finally:
    os.chdir(_CWD)

policy.TOOL_POLICY_DB_PATH = os.path.join(_TMP, "policies.db")

from langgraph.types import Command  # noqa: E402


def call(name, args, call_id=None):
    return {"name": name, "args": args, "id": call_id or f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}


class ToolApprovalTest(unittest.TestCase):
    def setUp(self):
        if os.path.exists(policy.TOOL_POLICY_DB_PATH):
            os.remove(policy.TOOL_POLICY_DB_PATH)
        TOOL_RUNS.clear()
        FAKE_LLM.script.clear()
        FAKE_LLM.bound_history.clear()
        self.config = {"configurable": {"thread_id": f"t-{uuid.uuid4()}"}}

    # helpers
    def start(self, *ai_messages):
        FAKE_LLM.script.extend(ai_messages)
        lb.chatbot.invoke({"messages": [("user", "hi")]}, self.config)
        return lb.chatbot.get_state(self.config)

    def resume(self, value):
        lb.chatbot.invoke(Command(resume=value), self.config)
        return lb.chatbot.get_state(self.config)

    def interrupt_payload(self, state):
        for task in state.tasks:
            if task.interrupts:
                return task.interrupts[0].value
        return None

    def assert_every_call_answered(self, state):
        msgs = state.values["messages"]
        for i, m in enumerate(msgs):
            if isinstance(m, AIMessage) and m.tool_calls:
                answered = {t.tool_call_id for t in msgs[i + 1:] if isinstance(t, ToolMessage)}
                for tc in m.tool_calls:
                    self.assertIn(tc["id"], answered, f"orphaned tool_call_id {tc['id']}")

    # ---------- defaults by risk class ----------

    def test_defaults_by_risk_class(self):
        self.assertEqual(policy.get_policy("web_search"), "auto")
        self.assertEqual(policy.get_policy("retrieve_documents"), "auto")
        self.assertEqual(policy.get_policy("generate_file"), "ask")
        self.assertEqual(policy.get_policy("run_task"), "ask")
        self.assertEqual(policy.get_policy("some_unclassified_tool"), "ask")  # unknown → destructive

    # ---------- DFX-9 ----------

    def test_auto_tool_runs_without_interrupt(self):
        state = self.start(AIMessage(content="", tool_calls=[call("web_search", {"query": "x"})]))
        self.assertIsNone(self.interrupt_payload(state))
        self.assertEqual(TOOL_RUNS, [("web_search", {"query": "x"})])
        self.assertEqual(state.values["messages"][-1].content, "final answer")
        self.assertEqual([d["decision"] for d in policy.list_decisions()], ["auto"])

    def test_ask_tool_pauses_and_approve_runs_it(self):
        state = self.start(AIMessage(content="", tool_calls=[
            call("generate_file", {"file_type": "pdf", "filename": "a.pdf", "content": "c"}, "c1")]))
        payload = self.interrupt_payload(state)
        self.assertIsNotNone(payload)
        self.assertEqual([c["tool_call_id"] for c in payload["tool_calls"]], ["c1"])
        self.assertEqual(TOOL_RUNS, [])

        state = self.resume({"action": "approve"})
        self.assertEqual([r[0] for r in TOOL_RUNS], ["generate_file"])
        self.assertIsNone(self.interrupt_payload(state))
        self.assertEqual(policy.get_policy("generate_file"), "ask")  # allow once doesn't change policy
        self.assertEqual([d["decision"] for d in policy.list_decisions()], ["approve"])

    def test_edit_runs_with_edited_args(self):
        self.start(AIMessage(content="", tool_calls=[
            call("generate_file", {"file_type": "pdf", "filename": "a.pdf", "content": "c"}, "c1")]))
        edited = {"file_type": "docx", "filename": "b.docx", "content": "new"}
        state = self.resume({"action": "edit", "args": edited})
        self.assertEqual(TOOL_RUNS, [("generate_file", edited)])
        ai = next(m for m in state.values["messages"] if isinstance(m, AIMessage) and m.tool_calls)
        self.assertEqual(ai.tool_calls[0]["args"], edited)  # history shows what actually ran

    def test_skip_returns_tool_message_and_model_answers(self):
        state = self.start(AIMessage(content="", tool_calls=[
            call("generate_file", {"file_type": "pdf", "filename": "a.pdf", "content": "c"}, "c1")]))
        state = self.resume({"action": "skip"})
        self.assertEqual(TOOL_RUNS, [])
        skipped = [m for m in state.values["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(len(skipped), 1)
        self.assertTrue(skipped[0].additional_kwargs.get("skipped"))
        self.assertEqual(state.values["messages"][-1].content, "final answer")
        self.assert_every_call_answered(state)

    def test_parallel_calls_each_get_a_tool_message(self):
        state = self.start(AIMessage(content="", tool_calls=[
            call("web_search", {"query": "q"}, "s1"),
            call("generate_file", {"file_type": "pdf", "filename": "a.pdf", "content": "c"}, "g1"),
            call("run_task", {"task_name": "t", "user_input": "u"}, "r1"),
        ]))
        payload = self.interrupt_payload(state)
        # Only the two `ask` calls are put to the user; web_search is auto.
        self.assertEqual({c["tool_call_id"] for c in payload["tool_calls"]}, {"g1", "r1"})

        state = self.resume({"decisions": {"g1": {"action": "approve"}, "r1": {"action": "skip"}}})
        self.assertEqual(sorted(r[0] for r in TOOL_RUNS), ["generate_file", "web_search"])
        self.assert_every_call_answered(state)
        self.assertEqual(state.values["messages"][-1].content, "final answer")

    def test_missing_decision_defaults_to_skip(self):
        self.start(AIMessage(content="", tool_calls=[
            call("generate_file", {"file_type": "pdf", "filename": "a.pdf", "content": "c"}, "g1"),
            call("run_task", {"task_name": "t", "user_input": "u"}, "r1"),
        ]))
        state = self.resume({"decisions": {"g1": {"action": "approve"}}})
        self.assertEqual([r[0] for r in TOOL_RUNS], ["generate_file"])
        self.assert_every_call_answered(state)

    # ---------- DFX-45 ----------

    def test_always_allow_updates_policy_and_skips_future_prompts(self):
        self.start(AIMessage(content="", tool_calls=[
            call("generate_file", {"file_type": "pdf", "filename": "a.pdf", "content": "c"}, "c1")]))
        self.resume({"action": "approve", "always": True})
        self.assertEqual(policy.get_policy("generate_file"), "auto")
        self.assertEqual(policy.list_decisions()[0]["decision"], "approve_always")

        TOOL_RUNS.clear()
        state = self.start(AIMessage(content="", tool_calls=[
            call("generate_file", {"file_type": "pdf", "filename": "b.pdf", "content": "c"}, "c2")]))
        self.assertIsNone(self.interrupt_payload(state))
        self.assertEqual([r[0] for r in TOOL_RUNS], ["generate_file"])

    def test_never_tools_are_not_bound_or_described(self):
        policy.set_policy("web_search", "never")
        self.start(AIMessage(content="no tools needed"))
        self.assertNotIn("web_search", FAKE_LLM.bound_history[0])
        self.assertIn("generate_file", FAKE_LLM.bound_history[0])
        prompt = lb.build_system_prompt().content
        self.assertNotIn("web_search — for current events", prompt)
        self.assertIn("turned off", prompt)

    def test_never_tool_called_anyway_is_blocked(self):
        # e.g. a stale model output: the call is refused, never executed.
        policy.set_policy("web_search", "never")
        state = self.start(AIMessage(content="", tool_calls=[call("web_search", {"query": "x"}, "s1")]))
        self.assertIsNone(self.interrupt_payload(state))
        self.assertEqual(TOOL_RUNS, [])
        self.assert_every_call_answered(state)
        self.assertEqual(policy.list_decisions()[0]["decision"], "blocked")

    def test_read_tool_set_to_ask_prompts(self):
        policy.set_policy("web_search", "ask")
        state = self.start(AIMessage(content="", tool_calls=[call("web_search", {"query": "x"}, "s1")]))
        self.assertIsNotNone(self.interrupt_payload(state))

    def test_every_decision_is_recorded(self):
        self.start(AIMessage(content="", tool_calls=[
            call("web_search", {"query": "q"}, "s1"),
            call("generate_file", {"file_type": "pdf", "filename": "a.pdf", "content": "c"}, "g1"),
        ]))
        self.resume({"decisions": {"g1": {"action": "skip"}}})
        decisions = {d["tool_call_id"]: d["decision"] for d in policy.list_decisions()}
        self.assertEqual(decisions, {"s1": "auto", "g1": "skip"})
        self.assertTrue(all(d["thread_id"] == self.config["configurable"]["thread_id"]
                            for d in policy.list_decisions()))

    def test_set_policy_validates(self):
        with self.assertRaises(ValueError):
            policy.set_policy("web_search", "sometimes")
        with self.assertRaises(ValueError):
            policy.set_policy("not_a_tool", "auto")
        policy.set_policy("run_task", "auto")
        self.assertEqual(policy.reset_policy("run_task"), "ask")
        self.assertEqual(policy.get_policy("run_task"), "ask")

    def test_run_task_alone_passes_through(self):
        state = self.start(AIMessage(content="", tool_calls=[
            call("run_task", {"task_name": "t", "user_input": "u"}, "r1")]))
        state = self.resume({"action": "approve"})
        self.assertEqual(state.values["messages"][-1].content, "task t output")


if __name__ == "__main__":
    unittest.main()
