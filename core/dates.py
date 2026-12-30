"""Today's date for the model (DFX-148).

Chat and every skill start their system prompt with the same paragraph, so
both know what "today", "upcoming" and "latest" mean. Before DFX-148 only
chat had it, and Web Research called a show from five days earlier
"upcoming". No side effects at import.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo


def today_text(now: Optional[datetime] = None, timezone: Optional[str] = None) -> str:
    """e.g. "Wednesday, December 30, 2026", in the user's time zone (the one
    current_time reports, DFX-79)."""
    if now is None:
        if timezone is None:
            from core.settings import get_settings
            timezone = get_settings().timezone
        now = datetime.now(ZoneInfo(timezone))
    return now.strftime("%A, %B %d, %Y")


def date_section(now: Optional[datetime] = None, timezone: Optional[str] = None) -> str:
    """The date paragraph both prompts start with (ends with a blank line)."""
    today = today_text(now, timezone)
    return (
        f"Today's date is {today}. "
        "Your training data has a knowledge cutoff in the past, so for "
        "anything time-sensitive — current events, recent releases, prices, "
        "'latest' anything — trust this date over any year you might "
        "otherwise assume, and build search queries using the actual "
        "current year above, never an older one from training. "
        "Words like 'upcoming', 'next', 'latest', 'this week' and 'current' "
        "are relative to today: anything dated before today has already "
        "happened, even if a page still lists it. When asked about upcoming "
        "events, say plainly which ones you found are already over (with "
        "their dates) and look for ones from today onward; if you find none, "
        "say so instead of presenting a past event as upcoming.\n\n"
    )
