"""
The model's own citation markup (DFX-143): private-use characters such as
U+E200 "cite" U+E202 "turn0search0" U+E201 are never stored in an answer,
and the prompts tell the model to cite only with our tags.

    .venv/bin/python -m unittest tests.test_model_text -v
"""
import os
import re
import sys
import unittest
import uuid

from langchain_core.messages import AIMessage, HumanMessage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_tool_approval as harness  # noqa: E402  (stubs + langgraph_backend on a temp DB)
from core import model_text  # noqa: E402

lb = harness.lb
FAKE_LLM = harness.FAKE_LLM

MARKUP = "\ue200cite\ue202turn0search0\ue201"
PRIVATE_USE = re.compile("[\ue200-\ue2ff]")


class StripMarkupTest(unittest.TestCase):
    def test_a_complete_span_is_removed(self):
        self.assertEqual(model_text.strip_markup(f"The concert is on 5 Jan.{MARKUP}"),
                         "The concert is on 5 Jan.")

    def test_several_spans_and_multiple_refs(self):
        text = f"A.\ue200cite\ue202turn0search0\ue202turn0search3\ue201 B.{MARKUP} C."
        self.assertEqual(model_text.strip_markup(text), "A. B. C.")

    def test_an_unclosed_span_at_the_end_is_removed(self):
        self.assertEqual(model_text.strip_markup("Answer.\ue200cite\ue202turn0"), "Answer.")

    def test_an_unclosed_span_in_the_middle_keeps_the_rest_of_the_answer(self):
        out = model_text.strip_markup("First.\ue200cite\nSecond line stays.")
        self.assertIn("Second line stays.", out)
        self.assertIsNone(PRIVATE_USE.search(out))

    def test_stray_characters_are_removed(self):
        self.assertEqual(model_text.strip_markup("a\ue202b\ue2ffc"), "abc")

    def test_normal_text_and_our_citation_tags_are_untouched(self):
        text = "Kolkata hosts it [Gig listing](https://example.com/gigs) (📄 notes.pdf)."
        self.assertIs(model_text.strip_markup(text), text)
        # Other private-use characters (outside the markup's block) are left alone.
        self.assertEqual(model_text.strip_markup("x\ue000y"), "x\ue000y")

    def test_content_blocks(self):
        content = [{"type": "text", "text": f"Hi{MARKUP}"}, {"type": "image_url", "image_url": "u"}, f"x{MARKUP}"]
        self.assertEqual(model_text.strip_content(content),
                         [{"type": "text", "text": "Hi"}, {"type": "image_url", "image_url": "u"}, "x"])
        self.assertIsNone(model_text.strip_content(None))


class ChatStoresCleanTextTest(unittest.TestCase):
    def setUp(self):
        harness.reset_policy_tables()
        FAKE_LLM.script.clear()
        FAKE_LLM.input_history.clear()
        self.config = {"configurable": {"thread_id": f"cite-{uuid.uuid4()}"}}

    def test_the_stored_answer_has_no_private_use_characters(self):
        FAKE_LLM.script.append(AIMessage(
            content=f"The concert is on 5 Jan [Gigs](https://example.com/g).{MARKUP}"))
        lb.chatbot.invoke({"messages": [HumanMessage(content="When is the concert?")]}, self.config)
        last = lb.chatbot.get_state(self.config).values["messages"][-1]
        self.assertEqual(last.content, "The concert is on 5 Jan [Gigs](https://example.com/g).")

    def test_the_system_prompt_says_to_cite_only_with_tool_tags(self):
        prompt = lb.build_system_prompt([], [], []).content
        self.assertIn(model_text.PROMPT_RULE, prompt)


if __name__ == "__main__":
    unittest.main()
