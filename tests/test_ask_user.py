"""
ask_user_question (DFX-78): the assistant asks the user to choose on a card
instead of guessing. The graph pauses with interrupt() and resumes with the
answers, which become the tool's result.

Graph tests use the scripted fake model of test_tool_approval; nothing calls
OpenAI.

    .venv/bin/python -m unittest tests.test_ask_user -v
"""
import os
import sys
import unittest
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_tool_approval as harness  # noqa: E402  (stubs + langgraph_backend on a temp DB)
from core.tools import ask_user, registry  # noqa: E402
from core.tools.registry import ToolContext  # noqa: E402

lb = harness.lb
FAKE_LLM = harness.FAKE_LLM
call = harness.call

FORMAT = {"header": "Format", "question": "Should the meeting report be a document or slides?",
          "options": [{"label": "Document", "description": "A Word file with sections"},
                      {"label": "Slides", "description": "A short deck for presenting"}],
          "multi_select": False}
AUDIENCE = {"header": "Audience", "question": "Who will read it?",
            "options": [{"label": "Board"}, {"label": "Team"}, {"label": "Clients"}], "multi_select": True}


class QuestionsAndAnswersTest(unittest.TestCase):
    def test_valid_questions_pass(self):
        qs = ask_user.parse_questions({"questions": [FORMAT, AUDIENCE]})
        self.assertEqual([q["header"] for q in qs], ["Format", "Audience"])
        self.assertEqual(qs[1]["options"][0]["description"], "")

    def test_bad_questions_are_refused_with_a_reason(self):
        bad = (
            {},                                                                          # no questions
            {"questions": []},
            {"questions": [FORMAT] * 5},                                                 # too many
            {"questions": [{**FORMAT, "options": FORMAT["options"][:1]}]},               # one option
            {"questions": [{**FORMAT, "options": FORMAT["options"] * 3}]},               # too many / repeated
            {"questions": [{**FORMAT, "options": [{"label": "A"}, {"label": "a"}]}]},    # duplicate labels
            {"questions": [{**FORMAT, "header": "x" * 40}]},
            {"questions": [{**FORMAT, "question": ""}]},
        )
        for args in bad:
            with self.subTest(args=str(args)[:60]), self.assertRaises(ValueError):
                ask_user.parse_questions(args)

    def test_answers_are_checked_against_the_questions(self):
        qs = ask_user.parse_questions({"questions": [FORMAT, AUDIENCE]})
        ok = ask_user.normalize_answers(qs, [{"selected": ["Slides"]},
                                             {"selected": ["Board", "Team"], "other": "  investors  "}])
        self.assertEqual(ok["answers"][1], {"selected": ["Board", "Team"], "other": "investors"})
        self.assertEqual(ask_user.normalize_answers(qs, None, skipped=True), {"skipped": True})
        for answers in (None, [{"selected": ["Slides"]}],                               # not every question
                        [{"selected": ["Poster"]}, {"selected": ["Board"]}],            # unknown choice
                        [{"selected": ["Slides", "Document"]}, {"selected": ["Board"]}],  # two for single
                        [{"selected": []}, {"selected": ["Board"]}],                    # nothing answered
                        [{"other": "x" * 600}, {"selected": ["Board"]}],                # too long
                        [{"selected": ["Slides", "Slides"]}, {"selected": ["Board"]}]):
            with self.subTest(answers=str(answers)[:60]), self.assertRaises(ValueError):
                ask_user.normalize_answers(qs, answers)

    def test_what_the_model_and_the_chat_see(self):
        qs = ask_user.parse_questions({"questions": [FORMAT, AUDIENCE]})
        result = {"answers": [{"selected": ["Slides"], "other": None},
                              {"selected": ["Board"], "other": "investors"}]}
        text = ask_user.answer_text(qs, result)
        self.assertIn("- Format (Should the meeting report be a document or slides?): Slides", text)
        self.assertIn('Board; their own answer: "investors"', text)
        self.assertEqual(ask_user.answer_summary(qs, result), "Format: Slides · Audience: Board, investors")
        self.assertEqual(ask_user.answer_summary(qs[:1], {"answers": result["answers"][:1]}), "Slides")
        self.assertIn("Decide yourself", ask_user.answer_text(qs, {"skipped": True}))
        self.assertIn("**Format** — Should the meeting report", ask_user.question_markdown(qs))


class SpecTest(unittest.TestCase):
    def test_chat_only_internal_and_never_runs_as_a_function(self):
        spec = registry.get("ask_user_question")
        self.assertEqual((spec.risk, sorted(spec.surfaces)), ("internal", ["chat"]))
        self.assertEqual(registry.default_policy(spec), "auto")
        self.assertNotIn("ask_user_question",
                         {s.name for s in registry.active_specs(ToolContext(source="skill"), {})})
        self.assertIn("questions", spec.json_schema()["properties"])
        self.assertIn("ONLY to choose between real alternatives", spec.prompt)
        self.assertIn("placeholders", spec.prompt)          # missing facts: no question
        with self.assertRaises(RuntimeError):
            spec.load().invoke({"questions": [FORMAT]})


class SourceMaterialPromptTest(unittest.TestCase):
    """DFX-78 manual test: a recap deck was built from an unrelated uploaded
    file. The chat prompt now tells the model to ask for missing material
    (behaviour checked against the real model in test_ask_user_live)."""

    def test_the_chat_prompt_asks_for_missing_material(self):
        prompt = lb.build_system_prompt([]).content
        self.assertIn("SOURCE MATERIAL", prompt)
        self.assertIn("ask the user, in plain words, to paste or attach it", prompt)
        self.assertIn("Never stand in loosely related search results", prompt)
        self.assertIn("ask for it in plain words", registry.get("ask_user_question").prompt)


class AskUserGraphTest(unittest.TestCase):
    """Through the real chat graph with the scripted fake model."""

    def setUp(self):
        harness.reset_policy_tables()
        harness.TOOL_RUNS.clear()
        FAKE_LLM.script.clear()
        FAKE_LLM.bound_history.clear()
        self.qid = f"q-{uuid.uuid4().hex[:8]}"   # unique: the audit table is shared by every test
        self.config = {"configurable": {"thread_id": f"ask-{uuid.uuid4()}"}}

    def pending(self):
        state = lb.chatbot.get_state(self.config)
        for task in state.tasks:
            if task.interrupts:
                return task.interrupts[0].value
        return None

    def ask(self, *extra_calls, questions=(FORMAT,)):
        c = call("ask_user_question", {"questions": list(questions)}, self.qid)
        FAKE_LLM.script.append(AIMessage(content="", tool_calls=[c, *extra_calls]))
        lb.chatbot.invoke({"messages": [HumanMessage(content="Write a report for the meeting")]}, self.config)

    def resume(self, value, reply="Here are your slides."):
        FAKE_LLM.script.append(AIMessage(content=reply))
        lb.chatbot.invoke(Command(resume=value), self.config)
        return lb.chatbot.get_state(self.config).values["messages"]

    def test_the_run_pauses_on_a_card_and_resumes_with_the_choice(self):
        self.ask()
        payload = self.pending()
        self.assertEqual(payload["kind"], "question")
        self.assertEqual(payload["tool_call_id"], self.qid)
        self.assertEqual(payload["questions"][0]["options"][1]["label"], "Slides")
        messages = self.resume({"answers": [{"selected": ["Slides"], "other": None}]})
        self.assertIsNone(self.pending())
        answer = [m for m in messages if isinstance(m, ToolMessage)][-1]
        self.assertEqual((answer.name, answer.tool_call_id), ("ask_user_question", self.qid))
        self.assertIn("Slides", answer.content)
        self.assertEqual(answer.artifact["result"]["answers"][0]["selected"], ["Slides"])
        self.assertEqual(messages[-1].content, "Here are your slides.")
        # The model's next call saw the answer.
        self.assertIn("Slides", " ".join(str(m.content) for m in FAKE_LLM.input_history[-1]))

    def test_a_typed_answer_reaches_the_model(self):
        self.ask()
        messages = self.resume({"answers": [{"selected": [], "other": "A one-page memo"}]})
        self.assertIn('their own answer: "A one-page memo"', messages[-2].content)

    def test_a_skipped_question_lets_the_model_decide(self):
        self.ask()
        messages = self.resume({"skipped": True}, reply="I went with a document.")
        self.assertIn("Decide yourself", messages[-2].content)
        self.assertEqual(messages[-1].content, "I went with a document.")

    def test_other_tools_in_the_same_step_wait_for_the_answer(self):
        self.ask(call("web_search", {"query": "meeting"}, "w1"))
        self.assertIsNotNone(self.pending())
        self.assertEqual(harness.TOOL_RUNS, [])                       # nothing ran before the answer
        messages = self.resume({"answers": [{"selected": ["Document"], "other": None}]})
        notes = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
        self.assertIn("Wait for the answer", notes["w1"])
        self.assertEqual(harness.TOOL_RUNS, [])

    def test_invalid_questions_come_back_as_an_error_without_a_card(self):
        FAKE_LLM.script.extend([AIMessage(content="", tool_calls=[call("ask_user_question", {"questions": []}, "q1")]),
                                AIMessage(content="I'll go with a document.")])
        lb.chatbot.invoke({"messages": [HumanMessage(content="Write a report")]}, self.config)
        self.assertIsNone(self.pending())
        messages = lb.chatbot.get_state(self.config).values["messages"]
        self.assertIn("invalid questions", messages[-2].content)

    def test_switched_off_in_tools_and_permissions_means_no_card(self):
        harness.policy.set_policy("ask_user_question", "never")
        FAKE_LLM.script.extend([AIMessage(content="", tool_calls=[call("ask_user_question", {"questions": [FORMAT]}, "q1")]),
                                AIMessage(content="A document it is.")])
        lb.chatbot.invoke({"messages": [HumanMessage(content="Write a report")]}, self.config)
        self.assertIsNone(self.pending())
        self.assertNotIn("ask_user_question", FAKE_LLM.bound_history[-1])

    def test_a_write_tool_beside_a_question_never_runs_or_asks_for_approval(self):
        """The security case: generate_file (policy ask) in the same step."""
        self.ask(call("generate_file", {"file_type": "pdf", "filename": "r", "content": "c"}, "g1"))
        self.assertEqual(self.pending()["kind"], "question")          # a question card, not an approval
        messages = self.resume({"answers": [{"selected": ["Document"], "other": None}]})
        notes = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
        self.assertIn("Wait for the answer", notes["g1"])
        self.assertEqual(harness.TOOL_RUNS, [])
        decisions = [(d["tool_name"], d["decision"]) for d in harness.policy.list_decisions()
                     if d.get("tool_call_id") == "g1"]
        self.assertEqual(decisions, [("generate_file", "blocked")])  # on the Tools page's log

    def test_a_switched_off_tool_beside_a_question_says_so(self):
        harness.policy.set_policy("web_search", "never")
        self.ask(call("web_search", {"query": "x"}, "w1"))
        messages = self.resume({"answers": [{"selected": ["Slides"], "other": None}]})
        notes = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
        self.assertIn("disabled in the user's tool settings", notes["w1"])

    def test_only_one_card_for_several_question_calls(self):
        second = call("ask_user_question", {"questions": [AUDIENCE]}, "q2")
        self.ask(second)
        self.assertEqual([q["header"] for q in self.pending()["questions"]], ["Format"])
        messages = self.resume({"answers": [{"selected": ["Slides"], "other": None}]})
        notes = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
        self.assertIn("ask all your questions in one", notes["q2"])

    def test_not_offered_question_and_its_neighbours_get_notes(self):
        harness.policy.set_policy("ask_user_question", "never")
        FAKE_LLM.script.extend([AIMessage(content="", tool_calls=[
            call("ask_user_question", {"questions": [FORMAT]}, self.qid), call("web_search", {"query": "x"}, "w1")]),
            AIMessage(content="ok")])
        lb.chatbot.invoke({"messages": [HumanMessage(content="Write a report")]}, self.config)
        self.assertIsNone(self.pending())
        notes = {m.tool_call_id: m.content for m in lb.chatbot.get_state(self.config).values["messages"]
                 if isinstance(m, ToolMessage)}
        self.assertIn("not available in this conversation", notes[self.qid])
        self.assertIn("couldn't be shown", notes["w1"])
        self.assertEqual(harness.TOOL_RUNS, [])

    def test_a_question_after_a_tool_loop(self):
        FAKE_LLM.script.extend([
            AIMessage(content="", tool_calls=[call("web_search", {"query": "meeting templates"}, "w1")]),
            AIMessage(content="", tool_calls=[call("ask_user_question", {"questions": [FORMAT]}, self.qid)]),
        ])
        lb.chatbot.invoke({"messages": [HumanMessage(content="Write a report for the meeting")]}, self.config)
        self.assertEqual(harness.TOOL_RUNS, [("web_search", {"query": "meeting templates"})])
        self.assertEqual(self.pending()["tool_call_id"], self.qid)
        messages = self.resume({"answers": [{"selected": ["Slides"], "other": None}]})
        self.assertEqual(messages[-1].content, "Here are your slides.")

    def test_answers_are_audited(self):
        self.ask()
        self.resume({"answers": [{"selected": ["Slides"], "other": None}]})
        conn = harness.db.connect()
        try:
            rows = conn.execute("SELECT tool_name, decision, status FROM tool_events WHERE tool_call_id = ?",
                                (self.qid,)).fetchall()
        finally:
            conn.close()
        self.assertEqual(rows, [("ask_user_question", "auto", "ok")])


if __name__ == "__main__":
    unittest.main()
