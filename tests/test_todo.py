"""
To-do list (DFX-77): the assistant plans multi-step work as a checklist in
the chat's graph state, ticks it off, and isn't allowed to finish while
items are open (two reminders at most), unless they're blocked with a note.

Graph tests use the scripted fake model of test_tool_approval; nothing calls
OpenAI.

    .venv/bin/python -m unittest tests.test_todo -v
"""
import os
import sys
import unittest
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_tool_approval as harness  # noqa: E402  (stubs + langgraph_backend on a temp DB)
from core.tools import registry, todo  # noqa: E402
from core.tools.registry import ToolContext  # noqa: E402

lb = harness.lb
FAKE_LLM = harness.FAKE_LLM
call = harness.call

PLAN = [{"id": "1", "title": "Collect the Q3 numbers"}, {"id": "2", "title": "Compare with Q2"},
        {"id": "3", "title": "Draft the summary"}, {"id": "4", "title": "Create the slides"}]


class ListRulesTest(unittest.TestCase):
    def test_write_checks_the_plan(self):
        items = todo.apply_write({"items": PLAN})
        self.assertEqual([i["status"] for i in items], ["pending"] * 4)
        for bad in ({}, {"items": []}, {"items": PLAN * 6},                            # empty, too many
                    {"items": [PLAN[0], PLAN[0]]},                                     # duplicate ids
                    {"items": [{**PLAN[0], "status": "in_progress"}, {**PLAN[1], "status": "in_progress"}]},
                    {"items": [{**PLAN[0], "status": "blocked"}]},                     # blocked without a note
                    {"items": [{**PLAN[0], "status": "finished"}]},                    # unknown status
                    {"items": [{**PLAN[0], "title": "x" * 200}]}):
            with self.subTest(bad=str(bad)[:60]), self.assertRaises(ValueError):
                todo.apply_write(bad)

    def test_update_changes_one_item_and_keeps_one_in_progress(self):
        items = todo.apply_write({"items": PLAN})
        items = todo.apply_update(items, {"id": "1", "status": "in_progress"})
        items = todo.apply_update(items, {"id": "2", "status": "in_progress"})
        self.assertEqual([i["status"] for i in items], ["pending", "in_progress", "pending", "pending"])
        items = todo.apply_update(items, {"id": "2", "status": "blocked", "note": "Q2 data missing"})
        self.assertEqual(items[1]["note"], "Q2 data missing")
        for bad in ({"id": "9", "status": "done"}, {"id": "1", "status": "blocked"}, {"id": "1", "status": "nope"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                todo.apply_update(items, bad)
        with self.assertRaises(ValueError):
            todo.apply_update([], {"id": "1", "status": "done"})

    def test_render_and_reminder(self):
        items = todo.apply_update(todo.apply_write({"items": PLAN}), {"id": "1", "status": "done"})
        text = todo.render(items)
        self.assertIn("[x] 1. Collect the Q3 numbers", text)
        self.assertIn("3 item(s) still open.", text)
        self.assertIn("2. Compare with Q2; 3. Draft the summary; 4. Create the slides", todo.reminder(items))
        self.assertEqual(todo.render([]), "The checklist is empty.")

    def test_specs_are_internal_for_chat_and_skills_and_never_run_directly(self):
        for name in todo.TOOL_NAMES:
            spec = registry.get(name)
            self.assertEqual((spec.risk, sorted(spec.surfaces)), ("internal", ["chat", "skill"]), name)
            with self.assertRaises(RuntimeError):
                spec.load().invoke({"items": PLAN} if name == todo.WRITE else
                                   {"id": "1", "status": "done"} if name == todo.UPDATE else {})
        self.assertIn("3 or more distinct steps", registry.get("todo_write").prompt)


class TodoGraphTest(unittest.TestCase):
    """Through the real chat graph with the scripted fake model."""

    def setUp(self):
        harness.reset_policy_tables()
        FAKE_LLM.script.clear()
        FAKE_LLM.input_history.clear()
        self.config = {"configurable": {"thread_id": f"todo-{uuid.uuid4()}"}}

    def send(self, text, *script):
        FAKE_LLM.script.extend(script)
        lb.chatbot.invoke({"messages": [HumanMessage(content=text)]}, self.config)
        return lb.chatbot.get_state(self.config).values

    @staticmethod
    def step(*calls):
        return AIMessage(content="", tool_calls=list(calls))

    def update(self, i, status, note=None):
        args = {"id": i, "status": status, **({"note": note} if note else {})}
        return call("todo_update", args, f"u-{i}-{status}-{uuid.uuid4().hex[:4]}")

    def test_a_four_step_task_writes_and_ticks_off_the_checklist(self):
        values = self.send(
            "Get the Q3 numbers, compare with Q2, draft a summary and make slides",
            self.step(call("todo_write", {"items": PLAN}, "w1")),
            self.step(self.update("1", "in_progress")), self.step(self.update("1", "done")),
            self.step(self.update("2", "done"), self.update("3", "done"), self.update("4", "done")),
            AIMessage(content="All done: here's the summary and the deck."))
        self.assertEqual([t["status"] for t in values["todos"]], ["done"] * 4)
        self.assertEqual(values["messages"][-1].content, "All done: here's the summary and the deck.")
        self.assertEqual(values["todo_nudges"], 0)
        results = [m for m in values["messages"] if isinstance(m, ToolMessage) and m.name == "todo_write"]
        self.assertIn("4 item(s) still open.", results[0].content)

    def test_finishing_with_open_items_gets_a_reminder_then_finishes_the_work(self):
        values = self.send(
            "Do the four-step task",
            self.step(call("todo_write", {"items": PLAN}, "w1")),
            AIMessage(content="Here's a quick answer."),                       # tries to stop early
            self.step(self.update("1", "done"), self.update("2", "done"), self.update("3", "done"),
                      self.update("4", "done")),
            AIMessage(content="Now everything is finished."))
        self.assertEqual(values["todo_nudges"], 1)
        self.assertEqual(values["messages"][-1].content, "Now everything is finished.")
        reminded = [msgs for msgs in FAKE_LLM.input_history
                    if any("checklist still has open items" in str(m.content) for m in msgs)]
        self.assertEqual(len(reminded), 1)
        # The reminder was only in that model call, never stored in the chat.
        self.assertFalse(any("checklist still has open items" in str(m.content) for m in values["messages"]))
        self.assertFalse(values["todo_reminder"])

    def test_at_most_two_reminders_per_turn(self):
        values = self.send("Do the four-step task", self.step(call("todo_write", {"items": PLAN}, "w1")),
                           AIMessage(content="stop 1"), AIMessage(content="stop 2"), AIMessage(content="stop 3"))
        self.assertEqual(values["todo_nudges"], 2)
        self.assertEqual(values["messages"][-1].content, "stop 3")

    def test_blocked_items_with_a_note_allow_finishing(self):
        values = self.send(
            "Do the four-step task", self.step(call("todo_write", {"items": PLAN}, "w1")),
            self.step(self.update("1", "done"), self.update("2", "blocked", "Q2 numbers aren't available"),
                      self.update("3", "done"), self.update("4", "done")),
            AIMessage(content="Done, except the Q2 comparison (no Q2 data)."))
        self.assertEqual(values["todo_nudges"], 0)
        self.assertEqual(values["todos"][1]["note"], "Q2 numbers aren't available")

    def test_an_old_open_list_doesnt_nag_an_unrelated_question(self):
        self.send("Do the four-step task", self.step(call("todo_write", {"items": PLAN}, "w1")),
                  AIMessage(content="stop 1"), AIMessage(content="stop 2"), AIMessage(content="stop 3"))
        values = self.send("What's the capital of France?", AIMessage(content="Paris."))
        self.assertEqual(values["messages"][-1].content, "Paris.")
        self.assertEqual(values["todo_nudges"], 0)                  # not touched this turn: no reminder
        self.assertEqual(len(values["todos"]), 4)                   # the list stays for the panel

    def test_the_early_answer_is_withdrawn_so_one_answer_remains(self):
        values = self.send(
            "Do the four-step task", self.step(call("todo_write", {"items": PLAN}, "w1")),
            AIMessage(content="Here's a quick answer."),
            self.step(self.update("1", "done"), self.update("2", "done"), self.update("3", "done"),
                      self.update("4", "done")),
            AIMessage(content="Now everything is finished."))
        texts = [m.content for m in values["messages"] if isinstance(m, AIMessage) and m.content]
        self.assertEqual(texts, ["Now everything is finished."])        # the early answer is gone
        values = self.send("Again", self.step(call("todo_write", {"items": PLAN}, "w2")),
                           AIMessage(content="stop 1"), AIMessage(content="stop 2"), AIMessage(content="stop 3"))
        texts = [m.content for m in values["messages"] if isinstance(m, AIMessage) and m.content]
        self.assertNotIn("stop 1", texts)
        self.assertNotIn("stop 2", texts)
        self.assertEqual(texts[-1], "stop 3")

    def test_no_reminder_after_the_user_declined_a_step(self):
        harness.policy.set_policy("generate_file", "ask")
        FAKE_LLM.script.extend([self.step(call("todo_write", {"items": PLAN}, "w1"),
                                          call("generate_file", {"file_type": "pdf", "filename": "r", "content": "c"}, "g1"))])
        lb.chatbot.invoke({"messages": [HumanMessage(content="Do the four-step task")]}, self.config)
        from langgraph.types import Command
        FAKE_LLM.script.append(AIMessage(content="OK, no file. Here's the text instead."))
        lb.chatbot.invoke(Command(resume={"action": "skip"}), self.config)
        values = lb.chatbot.get_state(self.config).values
        self.assertEqual(values["todo_nudges"], 0)                  # the user said no: don't push again
        self.assertEqual(values["messages"][-1].content, "OK, no file. Here's the text instead.")
        self.assertEqual(len(values["todos"]), 4)                   # the plan was still applied

    def test_ask_first_on_checklist_tools_never_shows_an_approval_card(self):
        harness.policy.set_policy("todo_write", "ask")
        values = self.send("Plan it", self.step(call("todo_write", {"items": PLAN[:3]}, "w1")),
                           self.step(*[self.update(str(i), "done") for i in (1, 2, 3)]), AIMessage(content="done"))
        self.assertFalse(lb.chatbot.get_state(self.config).next)    # no pause
        self.assertEqual([t["status"] for t in values["todos"]], ["done"] * 3)

    def test_a_plan_written_beside_a_question_shows_while_the_card_waits(self):
        q = {"header": "Format", "question": "Document or slides?", "multi_select": False,
             "options": [{"label": "Document"}, {"label": "Slides"}]}
        FAKE_LLM.script.append(self.step(call("todo_write", {"items": PLAN}, "w1"),
                                         call("ask_user_question", {"questions": [q]}, "q1")))
        lb.chatbot.invoke({"messages": [HumanMessage(content="Write a report for the meeting")]}, self.config)
        paused = lb.chatbot.get_state(self.config)
        self.assertTrue(any(t.interrupts for t in paused.tasks))
        from langgraph.types import Command
        FAKE_LLM.script.extend([self.step(*[self.update(str(i), "done") for i in (1, 2, 3, 4)]),
                                AIMessage(content="Deck done.")])
        lb.chatbot.invoke(Command(resume={"answers": [{"selected": ["Slides"], "other": None}]}), self.config)
        values = lb.chatbot.get_state(self.config).values
        self.assertEqual(len(values["todos"]), 4)
        notes = {m.tool_call_id: m.content for m in values["messages"] if isinstance(m, ToolMessage)}
        self.assertIn("4 item(s) still open.", notes["w1"])         # applied, not "wait for the answer"

    def test_invalid_calls_come_back_as_errors_and_change_nothing(self):
        values = self.send("Plan it", self.step(call("todo_update", {"id": "1", "status": "done"}, "u1")),
                           AIMessage(content="ok"))
        self.assertFalse(values.get("todos"))
        err = [m for m in values["messages"] if isinstance(m, ToolMessage)][-1]
        self.assertIn("write one with todo_write first", err.content)
        self.assertEqual(err.status, "error")

    def test_switched_off_checklist_tools_dont_change_the_list(self):
        harness.policy.set_policy("todo_write", "never")
        values = self.send("Plan it", self.step(call("todo_write", {"items": PLAN}, "w1")), AIMessage(content="ok"))
        self.assertFalse(values.get("todos"))


if __name__ == "__main__":
    unittest.main()
