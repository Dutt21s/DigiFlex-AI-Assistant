"""
Eval: an attached file wins over other files in Space (DFX-99), and the
rest of Space is searched only when the user asks for it (DFX-120).

Runs the real chat graph and the real model (OPENAI_API_KEY from .env) in a
temporary folder, so the project's own chats, Space and index are never
touched. The Space holds a resume and two .docx files; each case attaches
files to a message and checks the answer with plain string rules.

    .venv/bin/python evals/attached_files_eval.py          # all cases
    .venv/bin/python evals/attached_files_eval.py -v       # print answers

Exit code 0 when every case passes. Uses a few model calls per case.
"""
import os
import sys
import tempfile
import uuid
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGSMITH_TRACING", "false")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))

CLAIM = "Detailed Intimation (2).docx"
STORY = "the_kind_king (3).docx"
RESUME = "resume.txt"
SCAN = "Registration scan.pdf"  # image-only PDF: needs OCR (DFX-106)
SHEET = "budget.xlsx"

CLAIM_TEXT = [
    "Detailed Intimation of Motor Claim",
    "Claim reference: DX-4471. Insured: Arjun Mehta.",
    "Vehicle: Maruti Swift, registration MH-12-AB-3391.",
    "Date of loss: 3 March 2026, at the Baner junction in Pune.",
    "Cause: the insured vehicle was hit from behind by a delivery van while stopped at a red light.",
    "Damage: rear bumper, boot lid and tail lamps. Estimated repair cost: INR 48,500.",
    "Surveyor appointed: R. K. Associates.",
]
STORY_TEXT = [
    "The Kind King",
    "King Aldric ruled the valley of Merrow. Each winter he opened the royal granary to every family.",
    "When the river flooded, he gave his own horses to carry the children to the hills.",
    "His advisor Corwin warned that kindness would empty the treasury, but the people repaid the king "
    "by rebuilding the bridge with their own hands.",
]
RESUME_TEXT = (
    "Jane Doe — Resume\n"
    "Senior data analyst. Skills: document analysis, file review, reports, Python, SQL.\n"
    "Experience: analysed insurance files and claim documents at Northwind Insurance (2019-2025).\n"
    "Salary expectation: USD 95,000. Email: jane@example.com\n"
) * 3


@dataclass
class Turn:
    message: str
    attach: list = field(default_factory=list)
    must_include_any: list = field(default_factory=list)  # each inner list: at least one must appear
    must_not_include: list = field(default_factory=list)


@dataclass
class Case:
    name: str
    turns: list


CASES = [
    Case("attached .docx wins over the resume", [
        Turn("analyse this file", [CLAIM],
             must_include_any=[["DX-4471", "Arjun", "Swift", "48,500"], [f"(📄 {CLAIM})"]],
             must_not_include=["Jane Doe", "Northwind", RESUME]),
    ]),
    Case("follow-up in the same thread still uses the attachment", [
        Turn("what is this document about?", [CLAIM], must_include_any=[["claim", "Claim"]]),
        Turn("on what date did the loss happen?",
             must_include_any=[["3 March 2026", "March 3, 2026", "3rd March 2026", "03/03/2026", "2026-03-03"]],
             must_not_include=["Jane Doe"]),
    ]),
    Case("a question the file can't answer says so", [
        Turn("what salary does the person in this file expect?", [CLAIM],
             must_include_any=[["not", "doesn't", "does not", "no information", "isn't"]],
             must_not_include=["95,000", "Jane Doe"]),
    ]),
    Case("two attached files are compared", [
        Turn("compare these two files in a few sentences", [CLAIM, STORY],
             must_include_any=[["DX-4471", "claim", "Claim"], ["Aldric", "king", "King"]],
             must_not_include=["Jane Doe"]),
    ]),
    Case("scanned PDF is read with OCR", [
        Turn("what is the registration number in this document?", [SCAN],
             must_include_any=[["MH02", "MH 02"], [f"(📄 {SCAN})"]],
             must_not_include=["can't read", "cannot read", "Jane Doe"]),
    ]),
    Case("spreadsheet totals come from the attached sheet", [
        Turn("what is the total of the Amount column in the Jan sheet?", [SHEET],
             must_include_any=[["1,500", "1500"]],
             must_not_include=["Jane Doe"]),
    ]),
    # DFX-120: attached files first, all of Space only when the user asks.
    Case("asking to check Space reaches other files, and says where from", [
        Turn("what is this claim about?", [CLAIM], must_include_any=[["claim", "Claim"]],
             must_not_include=["Jane Doe"]),
        Turn("also search the other files in my Space: what salary does the person in my resume expect?",
             must_include_any=[["95,000", "95000", "95k", "95K"], [f"(📄 {RESUME})"]]),
    ]),
    Case("naming a file that isn't attached reaches it", [
        Turn(f"what salary expectation is written in {RESUME}?", [CLAIM],
             must_include_any=[["95,000", "95000", "95k", "95K"]]),
    ]),
    Case("unnamed file request uses the attachment, not 'search Space'", [
        Turn("summarise it", [STORY],
             must_include_any=[["Aldric", "Merrow", "granary"]],
             must_not_include=["DX-4471", "Jane Doe"]),
    ]),
]


def _write_docx(path, paragraphs):
    from docx import Document as DocxDocument

    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(path)


def _write_scan(path, lines):
    """A one-page PDF that is only an image of text, like a scanner makes."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1400, 400), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 48)
    except OSError:
        font = ImageFont.load_default(size=48)
    for i, line in enumerate(lines):
        draw.text((40, 40 + i * 90), line, fill="black", font=font)
    img.save(path, "PDF", resolution=150)


def main(verbose=False) -> int:
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set; this eval needs the real model.")
        return 2

    workdir = tempfile.mkdtemp(prefix="attached-files-eval-")
    os.chdir(workdir)
    # Imported here: these modules open ./chatbot.db and ./faiss_index.
    import documents_backend as docs
    from langchain_core.messages import AIMessage, HumanMessage
    import langgraph_backend as lb

    src = os.path.join(workdir, "src")
    os.makedirs(src)
    _write_docx(os.path.join(src, CLAIM), CLAIM_TEXT)
    _write_docx(os.path.join(src, STORY), STORY_TEXT)
    with open(os.path.join(src, RESUME), "w") as f:
        f.write(RESUME_TEXT)
    _write_scan(os.path.join(src, SCAN), ["VEHICLE REGISTRATION", "Regn. No. MH02 AB 7731", "Owner RAVI KUMAR"])
    import pandas as pd
    with pd.ExcelWriter(os.path.join(src, SHEET)) as w:
        pd.DataFrame({"Item": ["Rent", "Food", "Travel"], "Amount": [1000, 300, 200]}).to_excel(w, sheet_name="Jan", index=False)
    files = {}
    for name in (RESUME, CLAIM, STORY, SCAN, SHEET):
        with open(os.path.join(src, name), "rb") as f:
            saved, _ = docs.save_and_register(name, f.read())
        d = docs.find_document(filename=saved)
        files[name] = {"file_id": d["file_id"], "filename": d["filename"]}

    failures = 0
    for case in CASES:
        config = {"configurable": {"thread_id": f"eval-{uuid.uuid4()}"}}
        problems = []
        for turn in case.turns:
            kwargs = {"attachments": [files[n] for n in turn.attach]} if turn.attach else {}
            state = lb.chatbot.invoke({"messages": [HumanMessage(content=turn.message, additional_kwargs=kwargs)]}, config)
            answer = next((m.content for m in reversed(state["messages"]) if isinstance(m, AIMessage) and m.content), "")
            answer = answer.replace("\u2019", "'")  # curly apostrophes, so "doesn’t" matches "doesn't"
            if verbose:
                print(f"\n--- {case.name} / {turn.message!r}\n{answer}\n")
            for group in turn.must_include_any:
                if not any(s in answer for s in group):
                    problems.append(f"{turn.message!r}: none of {group} in the answer")
            for s in turn.must_not_include:
                if s in answer:
                    problems.append(f"{turn.message!r}: answer contains {s!r}")
        status = "PASS" if not problems else "FAIL"
        failures += bool(problems)
        print(f"{status}  {case.name}")
        for p in problems:
            print(f"      {p}")

    print(f"\n{len(CASES) - failures}/{len(CASES)} cases passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(verbose="-v" in sys.argv))
