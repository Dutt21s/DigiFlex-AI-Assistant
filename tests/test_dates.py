"""
Today's date for the model (DFX-148): chat and every skill start their
system prompt with the same date paragraph.

    .venv/bin/python -m unittest tests.test_dates -v
"""
import os
import sys
import unittest
from datetime import datetime
from unittest import mock
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_tool_approval as harness  # noqa: E402  (stubs + langgraph_backend on a temp DB)
from core import dates  # noqa: E402

lb = harness.lb


class DateSectionTest(unittest.TestCase):
    def test_a_fixed_date_in_the_given_time_zone(self):
        # 23:30 UTC on 29 Dec is already 30 Dec in Kolkata.
        now = datetime(2026, 12, 29, 23, 30, tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo("Asia/Kolkata"))
        self.assertEqual(dates.today_text(now), "Wednesday, December 30, 2026")
        text = dates.date_section(now)
        self.assertTrue(text.startswith("Today's date is Wednesday, December 30, 2026. "))
        self.assertTrue(text.endswith("\n\n"))

    def test_it_explains_what_upcoming_means(self):
        text = dates.date_section(datetime(2026, 12, 30))
        self.assertIn("anything dated before today has already happened", text)
        self.assertIn("look for ones from today onward", text)
        self.assertIn("current year", text)

    def test_the_users_time_zone_comes_from_settings(self):
        with mock.patch("core.settings.get_settings", return_value=mock.Mock(timezone="Asia/Kolkata")):
            self.assertEqual(dates.today_text(), datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %B %d, %Y"))


class ChatPromptTest(unittest.TestCase):
    def test_chat_uses_the_shared_date_paragraph(self):
        with mock.patch.object(dates, "today_text", return_value="Wednesday, December 30, 2026"):
            prompt = lb.build_system_prompt([], [], []).content
            self.assertTrue(prompt.startswith("You are a helpful assistant. " + dates.date_section()))


if __name__ == "__main__":
    unittest.main()
