"""
Context trimming (DFX-10).

Unit tests for context_backend, plus graph-level tests that run the real
LangGraph graph (scripted fake LLM and stub tools from test_tool_approval,
so nothing touches the network) and check what the model was actually sent.

    .venv/bin/python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
import uuid
from unittest import mock

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_tool_approval as harness  # noqa: E402  (installs stubs, imports langgraph_backend)
import context_backend as cb  # noqa: E402

lb = harness.lb
policy = harness.policy
FAKE_LLM = harness.FAKE_LLM
call = harness.call

BIG = 60_000  # tokens: far beyond the 6k tool-result cap and the old 4k budget


def big_text(tokens: int, word: str = "lorem") -> str:
    unit = word + " "
    return unit * (tokens * cb.CHARS_PER_TOKEN // len(unit))


def tool_pair(text: str, call_id: str, name: str = "retrieve_documents"):
    ai = AIMessage(content="", tool_calls=[{"name": name, "args": {"query": "q"}, "id": call_id, "type": "tool_call"}])
    return [ai, ToolMessage(content=text, tool_call_id=call_id, name=name)]


def assert_pairs_intact(test, messages):
    for i, m in enumerate(messages):
        if isinstance(m, ToolMessage):
            owner = next((p for p in reversed(messages[:i]) if isinstance(p, AIMessage) and p.tool_calls), None)
            test.assertIsNotNone(owner, "ToolMessage without its tool-calling AIMessage")
            test.assertIn(m.tool_call_id, [tc["id"] for tc in owner.tool_calls])
        if isinstance(m, AIMessage) and m.tool_calls:
            answered = {t.tool_call_id for t in messages[i + 1:] if isinstance(t, ToolMessage)}
            for tc in m.tool_calls:
                test.assertIn(tc["id"], answered, "tool call without its ToolMessage")


class SettingsTest(unittest.TestCase):
    def test_model_aware_default_budget(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CONTEXT_HISTORY_MAX_TOKENS", None)
            self.assertEqual(cb.history_max_tokens("gpt-6-luna"), cb.MODEL_CONTEXT_BUDGETS["gpt-6-luna"])
            self.assertEqual(cb.history_max_tokens("some-other-model"), cb.DEFAULT_HISTORY_MAX_TOKENS)
            self.assertGreaterEqual(cb.history_max_tokens("gpt-6-luna"), 32_000)

    def test_budgets_configurable_from_env(self):
        with mock.patch.dict(os.environ, {"CONTEXT_HISTORY_MAX_TOKENS": "48000",
                                          "CONTEXT_TOOL_RESULT_MAX_TOKENS": "2500"}):
            self.assertEqual(cb.history_max_tokens("gpt-6-luna"), 48_000)
            self.assertEqual(cb.tool_result_max_tokens(), 2_500)

    def test_bad_env_values_fall_back_to_defaults(self):
        with mock.patch.dict(os.environ, {"CONTEXT_HISTORY_MAX_TOKENS": "lots",
                                          "CONTEXT_TOOL_RESULT_MAX_TOKENS": "-5"}):
            self.assertEqual(cb.history_max_tokens("gpt-6-luna"), cb.MODEL_CONTEXT_BUDGETS["gpt-6-luna"])
            self.assertEqual(cb.tool_result_max_tokens(), cb.DEFAULT_TOOL_RESULT_MAX_TOKENS)


class TruncationTest(unittest.TestCase):
    def test_small_result_unchanged(self):
        msg = ToolMessage(content="short result", tool_call_id="c1", name="web_search")
        self.assertIs(cb.cap_tool_message(msg, 100), msg)

    def test_large_result_truncated_with_marker(self):
        msg = ToolMessage(content=big_text(BIG), tool_call_id="c1", name="retrieve_documents")
        capped = cb.cap_tool_message(msg, 6_000)
        self.assertIn("[truncated", capped.content)
        self.assertLessEqual(cb.count_tokens([capped]), 6_000 + 50)
        self.assertEqual(capped.tool_call_id, "c1")
        self.assertEqual(capped.name, "retrieve_documents")
        self.assertNotIn("[truncated", msg.content)  # original (checkpointed) message untouched

    def test_cap_uses_settings_value(self):
        msg = ToolMessage(content=big_text(5_000), tool_call_id="c1")
        with mock.patch.dict(os.environ, {"CONTEXT_TOOL_RESULT_MAX_TOKENS": "1000"}):
            capped = cb.cap_tool_message(msg)
        self.assertIn("[truncated", capped.content)
        self.assertLessEqual(cb.count_tokens([capped]), 1_050)


class BuildModelInputTest(unittest.TestCase):
    def test_latest_human_kept_after_huge_tool_result(self):
        """The DFX-10 bug: question + one big RAG result used to lose the question."""
        history = [HumanMessage(content="What does the contract say about termination?"),
                   *tool_pair(big_text(BIG), "c1")]
        out = cb.build_model_input(history, max_tokens=4_000)
        self.assertIs(out[0], history[0])
        self.assertIn("[truncated", out[-1].content)
        assert_pairs_intact(self, out)

    def test_latest_human_always_present_even_with_tiny_budget(self):
        history = []
        for i in range(30):
            history += [HumanMessage(content=f"q{i} " + big_text(500)), AIMessage(content=f"a{i} " + big_text(500))]
        history.append(HumanMessage(content="the latest question"))
        for budget in (10, 1_000, 5_000, 64_000):
            out = cb.build_model_input(history, max_tokens=budget)
            humans = [m for m in out if isinstance(m, HumanMessage)]
            self.assertEqual(humans[-1].content, "the latest question", f"budget={budget}")
            self.assertIsInstance(out[0], HumanMessage)

    def test_old_history_dropped_newest_first_within_budget(self):
        history = []
        for i in range(20):
            history += [HumanMessage(content=f"q{i} " + big_text(1_000)), AIMessage(content=f"a{i} " + big_text(1_000))]
        history.append(HumanMessage(content="now"))
        out = cb.build_model_input(history, max_tokens=10_000)
        self.assertLessEqual(cb.count_tokens(out), 10_000)
        self.assertEqual(out[-1].content, "now")
        self.assertTrue(out[0].content.startswith("q"))
        self.assertNotIn("q0 ", [m.content[:3] for m in out])  # oldest went first

    def test_tool_pairs_never_split(self):
        history = [HumanMessage(content="first")]
        for i in range(10):
            history += tool_pair(big_text(4_000), f"old{i}")
        history.append(AIMessage(content="answer"))
        history.append(HumanMessage(content="second"))
        history += tool_pair(big_text(BIG), "cur1")
        for budget in (3_000, 9_000, 20_000, 64_000):
            out = cb.build_model_input(history, max_tokens=budget)
            assert_pairs_intact(self, out)
            self.assertIn(HumanMessage(content="second"), out)

    def test_current_turn_multi_tool_calls_all_kept(self):
        ai = AIMessage(content="", tool_calls=[
            {"name": "web_search", "args": {"query": "a"}, "id": "w1", "type": "tool_call"},
            {"name": "retrieve_documents", "args": {"query": "b"}, "id": "r1", "type": "tool_call"},
        ])
        history = [HumanMessage(content="compare"), ai,
                   ToolMessage(content=big_text(BIG), tool_call_id="w1", name="web_search"),
                   ToolMessage(content=big_text(BIG), tool_call_id="r1", name="retrieve_documents")]
        out = cb.build_model_input(history, max_tokens=4_000)
        self.assertEqual([type(m) for m in out], [HumanMessage, AIMessage, ToolMessage, ToolMessage])
        self.assertTrue(all("[truncated" in m.content for m in out[2:]))

    def test_orphan_tool_messages_dropped(self):
        history = [ToolMessage(content="stray", tool_call_id="x"), HumanMessage(content="hi")]
        out = cb.build_model_input(history, max_tokens=1_000)
        self.assertEqual(out, [history[1]])

    def test_reserved_tokens_count_against_budget(self):
        history = [HumanMessage(content="old " + big_text(1_000)), AIMessage(content="ok"),
                   HumanMessage(content="new")]
        self.assertEqual(len(cb.build_model_input(history, max_tokens=2_000)), 3)
        self.assertEqual(len(cb.build_model_input(history, max_tokens=2_000, reserved_tokens=1_500)), 1)


# ---------- through the real graph ----------

@tool
def huge_retrieve_documents(query: str) -> str:
    """Search uploaded documents (returns a very large result)."""
    harness.TOOL_RUNS.append(("retrieve_documents", {"query": query}))
    chunks = [f"(📄 report.pdf)\n{big_text(1_000, 'clause')}\n[Citation tag: (📄 report.pdf)]" for _ in range(20)]
    return "\n\n---\n\n".join(chunks)


huge_retrieve_documents.name = "retrieve_documents"


class GraphContextTest(unittest.TestCase):
    def setUp(self):
        if os.path.exists(policy.TOOL_POLICY_DB_PATH):
            os.remove(policy.TOOL_POLICY_DB_PATH)
        harness.TOOL_RUNS.clear()
        FAKE_LLM.script.clear()
        FAKE_LLM.bound_history.clear()
        FAKE_LLM.input_history.clear()
        self.config = {"configurable": {"thread_id": f"ctx-{uuid.uuid4()}"}}
        self._orig = lb.tools_by_name["retrieve_documents"]
        lb.tools_by_name["retrieve_documents"] = huge_retrieve_documents

    def tearDown(self):
        lb.tools_by_name["retrieve_documents"] = self._orig

    def ask(self, question, *script):
        FAKE_LLM.script.extend(script)
        lb.chatbot.invoke({"messages": [("user", question)]}, self.config)
        return lb.chatbot.get_state(self.config)

    def test_large_pdf_question_reaches_model_after_retrieval(self):
        question = "Summarise the termination clause in report.pdf"
        state = self.ask(question,
                         AIMessage(content="", tool_calls=[call("retrieve_documents", {"query": "termination"})]),
                         AIMessage(content="Grounded answer (📄 report.pdf)"))

        self.assertEqual(state.values["messages"][-1].content, "Grounded answer (📄 report.pdf)")
        self.assertEqual(len(FAKE_LLM.input_history), 2)
        second_call = FAKE_LLM.input_history[1]  # the call that writes the answer
        self.assertIsInstance(second_call[0], SystemMessage)
        humans = [m for m in second_call if isinstance(m, HumanMessage)]
        self.assertEqual(humans[-1].content, question)
        tool_msgs = [m for m in second_call if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("[truncated", tool_msgs[0].content)
        self.assertIn("(📄 report.pdf)", tool_msgs[0].content)
        assert_pairs_intact(self, second_call)
        self.assertLessEqual(cb.count_tokens(second_call), cb.history_max_tokens(None))

    def test_long_thread_keeps_latest_question(self):
        for i in range(8):  # several turns, each with a big retrieval
            self.ask(f"question {i}",
                     AIMessage(content="", tool_calls=[call("retrieve_documents", {"query": f"q{i}"})]),
                     AIMessage(content=f"answer {i}"))
        with mock.patch.dict(os.environ, {"CONTEXT_HISTORY_MAX_TOKENS": "12000"}):
            FAKE_LLM.input_history.clear()
            self.ask("the final question", AIMessage(content="final"))
        sent = FAKE_LLM.input_history[0]
        self.assertEqual([m for m in sent if isinstance(m, HumanMessage)][-1].content, "the final question")
        self.assertLessEqual(cb.count_tokens(sent), 12_000)
        assert_pairs_intact(self, sent)
        self.assertNotIn("question 0", [m.content for m in sent])  # oldest turns trimmed


if __name__ == "__main__":
    unittest.main()
