"""Clean model text before it is stored (DFX-143).

The chat model sometimes writes its own built-in citation markup, e.g.
``U+E200 "cite" U+E202 "turn0search0" U+E201``, in place of (or as well as)
the ``[title](url)`` tags our tools return. Those private-use characters
mean nothing to our renderer and show as boxes plus "citeturn0search0".
The frontend strips the same markup when it renders (frontend/src/citations.ts),
which also covers messages stored before this fix.
"""
from __future__ import annotations

import re
from typing import Any

# A complete span: opener, anything but another opener/closer, closer.
_SPAN_RE = re.compile("\ue200[^\ue200\ue201]*\ue201")
# An opener that is never closed before the end of the text (bounded, one line).
_UNCLOSED_TAIL_RE = re.compile("\ue200[^\ue200\ue201\n]{0,200}$")
# Any stray character from the block the markup uses.
_STRAY_RE = re.compile("[\ue200-\ue2ff]")

PROMPT_RULE = (
    "Cite only with the tags the tools return, copied exactly; never use any "
    "other citation markup or special citation characters."
)


def strip_markup(text: str) -> str:
    """The text without the model's private-use citation markup."""
    if not text or not _STRAY_RE.search(text):
        return text
    text = _SPAN_RE.sub("", text)
    text = _UNCLOSED_TAIL_RE.sub("", text)
    return _STRAY_RE.sub("", text)


def strip_content(content: Any) -> Any:
    """``strip_markup`` for a message's content: a string, or a list of
    content blocks (text blocks are cleaned, others kept as they are)."""
    if isinstance(content, str):
        return strip_markup(content)
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, str):
                out.append(strip_markup(block))
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                out.append({**block, "text": strip_markup(block["text"])})
            else:
                out.append(block)
        return out
    return content
