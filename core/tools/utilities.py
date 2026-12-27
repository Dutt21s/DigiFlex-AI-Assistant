"""Utility tools (DFX-79): current_time, and echo for tests.

No side effects at import: the clock and the time zone database are read
only when a tool runs.
"""
from datetime import datetime, timezone as dt_timezone
from typing import Optional

from langchain_core.tools import tool

MAX_TIMEZONE_CHARS = 64


def _now() -> datetime:
    """The current moment in UTC (tests patch this)."""
    return datetime.now(dt_timezone.utc)


def _zone(name: str):
    """A ZoneInfo for an IANA name, or ValueError with a message the model
    can act on. zoneinfo itself refuses path-like keys ("../x", "/etc/x")."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    from core.settings import known_zones

    cleaned = (name or "").strip()
    if not cleaned or len(cleaned) > MAX_TIMEZONE_CHARS:
        raise ValueError("Give an IANA time zone name like Europe/London or Asia/Kolkata.")
    try:
        # Only exact names from the database: on a case-insensitive disk
        # "EUROPE/LONDON" would load, and fail on Linux.
        if cleaned not in known_zones():
            raise ZoneInfoNotFoundError(cleaned)
        return ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"Unknown time zone '{cleaned}'. Use an IANA name like Europe/London, "
                         "America/New_York or Asia/Kolkata.") from None


def _offset(moment: datetime) -> str:
    total = int(moment.utcoffset().total_seconds() // 60)
    sign = "+" if total >= 0 else "-"
    hours, minutes = divmod(abs(total), 60)
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


@tool
def current_time(timezone: Optional[str] = None) -> str:
    """Get the current date and time. Use it whenever the answer depends on
    the current time or date anywhere ("what time is it in London?", "is it
    the weekend in Tokyo?", "how many days until Friday?"). `timezone` is an
    IANA name such as Europe/London; leave it out for the default time
    zone (DFX_TIMEZONE)."""
    from core.settings import get_settings

    name = timezone if timezone and timezone.strip() else get_settings().timezone
    zone = _zone(name)
    local = _now().astimezone(zone)
    readable = local.strftime("%A, %d %B %Y, %H:%M")
    abbreviation = local.tzname() or ""
    return (f"{local.isoformat(timespec='seconds')}\n"
            f"Time zone: {zone.key} ({_offset(local)}{', ' + abbreviation if abbreviation else ''})\n"
            f"Local time: {readable}")


@tool
def echo(text: str) -> str:
    """Return the text unchanged (development and tests only)."""
    return text
