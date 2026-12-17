"""
doc_markdown.py — a small markdown parser for generated documents (DFX-69).

generate_file receives markdown from the model for PDF and DOCX output. This
turns it into a flat list of blocks with inline formatting spans, which
file_gen_backend renders natively for each format (real Word headings,
lists, tables and bold/italic runs; ReportLab paragraphs and tables), so the
saved files never contain literal markdown such as **bold** or ###.

Supported: ATX headings (# … ######), paragraphs (soft-wrapped lines join),
bullet lists (-, *, +) and numbered lists (1. / 1)) with nesting by indent,
pipe tables, horizontal rules, and inline ***bold italic***, **bold**,
__bold__, *italic*, _italic_, `code`, [link](url) and backslash escapes.
"""

import re
from dataclasses import dataclass, field


@dataclass
class Span:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    link: str | None = None


@dataclass
class Block:
    kind: str                       # heading | paragraph | bullet | number | table | rule
    spans: list = field(default_factory=list)
    level: int = 0                  # heading level (1-4) or list nesting depth (0-based)
    rows: list = field(default_factory=list)  # table: list of rows, each a list of span lists
    list_id: int = 0                # number: which list this item belongs to (restarts numbering)


# ── inline ───────────────────────────────────────────────────────────────────

_ESCAPABLE = set("\\`*_{}[]()#+-.!|>~")
# Order matters: longest delimiters first. Underscore emphasis only at word
# boundaries, so snake_case_names stay intact.
_INLINE_RE = re.compile(
    r"(?P<code>`+)(?P<code_text>.+?)(?P=code)"
    r"|\[(?P<link_text>[^\]]+)\]\((?P<link_url>[^)\s]+)(?:\s+\"[^\"]*\")?\)"
    r"|\*\*\*(?P<bi>(?=\S).+?(?<=\S))\*\*\*"
    r"|\*\*(?P<b>(?=\S).+?(?<=\S))\*\*"
    r"|(?<![\w])__(?P<b2>(?=\S).+?(?<=\S))__(?![\w])"
    r"|(?<![\*\w])\*(?P<i>(?=[^\s*]).*?(?<=[^\s*]))\*(?![\*\w])"
    r"|(?<![\w])_(?P<i2>(?=[^\s_]).*?(?<=[^\s_]))_(?![\w])"
)
_PLACEHOLDER = "\x00{}\x00"


def parse_inline(text: str, bold=False, italic=False) -> list[Span]:
    """Split one line of markdown into formatted spans."""
    # Protect backslash escapes from the inline patterns.
    escaped: list[str] = []

    def _protect(m):
        escaped.append(m.group(1))
        return _PLACEHOLDER.format(len(escaped) - 1)

    text = re.sub(r"\\(.)", lambda m: _protect(m) if m.group(1) in _ESCAPABLE else m.group(0), text)

    def _restore(s: str) -> str:
        return re.sub("\x00(\\d+)\x00", lambda m: escaped[int(m.group(1))], s)

    spans: list[Span] = []

    def emit(s: str, **fmt):
        s = _restore(s)
        if not s:
            return
        span = Span(s, bold=fmt.get("bold", bold), italic=fmt.get("italic", italic),
                    code=fmt.get("code", False), link=fmt.get("link"))
        last = spans[-1] if spans else None
        if last and (last.bold, last.italic, last.code, last.link) == (span.bold, span.italic, span.code, span.link):
            last.text += span.text
        else:
            spans.append(span)

    def walk(s: str, b: bool, i: bool):
        pos = 0
        for m in _INLINE_RE.finditer(s):
            emit(s[pos:m.start()], bold=b, italic=i)
            if m.group("code") is not None:
                emit(m.group("code_text"), bold=b, italic=i, code=True)
            elif m.group("link_text") is not None:
                for sp in parse_inline(_restore(m.group("link_text")), b, i):
                    sp.link = _restore(m.group("link_url"))
                    spans.append(sp)
            elif m.group("bi") is not None:
                walk(m.group("bi"), True, True)
            elif m.group("b") is not None or m.group("b2") is not None:
                walk(m.group("b") or m.group("b2"), True, i)
            else:
                walk(m.group("i") or m.group("i2"), b, True)
            pos = m.end()
        emit(s[pos:], bold=b, italic=i)

    walk(text, bold, italic)
    return spans


def plain_text(spans: list[Span]) -> str:
    return "".join(s.text for s in spans)


# ── blocks ───────────────────────────────────────────────────────────────────

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_NUMBER = re.compile(r"^(\s*)\d{1,9}[.)]\s+(.*)$")
_RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _indent_level(ws: str) -> int:
    width = len(ws.replace("\t", "    "))
    return min(width // 2, 4)


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells = re.split(r"(?<!\\)\|", s)
    return [c.strip().replace("\\|", "|") for c in cells]


def parse_markdown(content: str) -> list[Block]:
    lines = (content or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[Block] = []
    para: list[str] = []
    list_id = 0
    in_number_list = False

    def flush_para():
        if para:
            blocks.append(Block("paragraph", parse_inline(" ".join(para))))
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            flush_para()
            # A blank line inside a numbered list doesn't end it unless the
            # next non-blank line isn't a list item.
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j >= len(lines) or not (_NUMBER.match(lines[j]) or _BULLET.match(lines[j])):
                in_number_list = False
            i += 1
            continue

        # Pipe table: header row followed by a --- separator row.
        if "|" in stripped and i + 1 < len(lines) and _TABLE_SEP.match(lines[i + 1]) and "-" in lines[i + 1]:
            flush_para()
            rows = [_split_row(line)]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_split_row(lines[i]))
                i += 1
            width = max(len(r) for r in rows)
            rows = [r + [""] * (width - len(r)) for r in rows]
            blocks.append(Block("table", rows=[[parse_inline(c) for c in r] for r in rows]))
            in_number_list = False
            continue

        if _RULE.match(line):
            flush_para()
            blocks.append(Block("rule"))
            in_number_list = False
            i += 1
            continue

        m = _HEADING.match(stripped)
        if m:
            flush_para()
            level = min(len(m.group(1)), 4)
            blocks.append(Block("heading", parse_inline(m.group(2)), level=level))
            in_number_list = False
            i += 1
            continue

        m = _NUMBER.match(line)
        if m:
            flush_para()
            level = _indent_level(m.group(1))
            if not in_number_list and level == 0:
                list_id += 1
            in_number_list = True
            blocks.append(Block("number", parse_inline(m.group(2)), level=level, list_id=list_id))
            i += 1
            continue

        m = _BULLET.match(line)
        if m:
            flush_para()
            level = _indent_level(m.group(1))
            if level == 0:
                in_number_list = False
            blocks.append(Block("bullet", parse_inline(m.group(2)), level=level))
            i += 1
            continue

        # Lazy continuation of the previous list item.
        if blocks and blocks[-1].kind in ("bullet", "number") and not para and line[:1].isspace():
            blocks[-1].spans.extend(parse_inline(" " + stripped))
            i += 1
            continue

        in_number_list = False
        para.append(stripped)
        i += 1

    flush_para()
    return blocks
