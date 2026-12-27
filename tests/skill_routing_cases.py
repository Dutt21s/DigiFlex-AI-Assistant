"""
Labelled skill-routing cases (DFX-41): a message and the platform skill
that should handle it, or None when ordinary chat should answer.

Used by the deterministic search tests (test_upload_security.SkillRoutingTest)
and the opt-in live test against the real routing model
(test_skill_routing_live.py). The eval-suite version waits for DFX-16.
"""

CASES: list[tuple[str, str | None]] = [
    # document-analysis
    ("Summarize the PDF I uploaded to Space", "document-analysis"),
    ("What does my uploaded contract say about termination?", "document-analysis"),
    ("Find the pricing section in my uploaded files", "document-analysis"),
    # web-research
    ("do a research on new AI implementation in market", "web-research"),
    ("Investigate the competitive landscape for EV charging companies and write up the findings", "web-research"),
    ("Look into recent developments in solid-state batteries across the web and give me a report", "web-research"),
    # data-analysis
    ("Analyze my sales CSV and show the trends by region", "data-analysis"),
    ("Which product category grew fastest in the spreadsheet I uploaded?", "data-analysis"),
    ("Compute correlations between the columns in my Excel file", "data-analysis"),
    # content-writing
    ("Write a LinkedIn post announcing our product launch", "content-writing"),
    ("Rewrite this email to sound more professional: hey send me the report asap", "content-writing"),
    ("Draft a blog article about the benefits of remote work", "content-writing"),
    # business-strategy
    ("Should we expand into the European market? Give me recommendations", "business-strategy"),
    ("Our customer churn keeps rising. What strategy should we take?", "business-strategy"),
    ("Help me decide between raising prices or cutting costs for my bakery", "business-strategy"),
    # meeting-summarization
    ("Summarize this meeting transcript: Alice: we ship Friday. Bob: I'll fix the login bug by Thursday.", "meeting-summarization"),
    ("What were the action items from these call notes? Priya owns the budget, Sam sends the deck.", "meeting-summarization"),
    ("Pull out the decisions from today's standup notes: we agreed to drop feature X.", "meeting-summarization"),
    # no skill: chat answers
    ("hi", None),
    ("thanks, that's great!", None),
    ("what is 17 times 23?", None),
    ("What is the capital of France?", None),
    ("who are you?", None),
    ("tell me a joke", None),
    ("convert 5 km to miles", None),
    ("How do I reverse a list in Python?", None),
    # Mentions a PDF or a spreadsheet but asks for no file (DFX-145): must not be diverted to chat.
    ("What does the PDF I uploaded say about the refund policy?", "document-analysis"),
    ("Analyse the Excel file I uploaded and tell me which region sold the most", "data-analysis"),
]


# Messages with attached files (DFX-105): (message, attached file names, expected).
ATTACHMENT_CASES: list[tuple[str, list[str], str | None]] = [
    ("analyse the file", ["q3_sales.csv"], "data-analysis"),
    ("which region grew fastest?", ["regional_revenue.xlsx"], "data-analysis"),
    ("", ["standup_transcript.txt"], "meeting-summarization"),
    ("summarize the decisions and action items", ["board_meeting_notes.docx"], "meeting-summarization"),
    ("what does this contract say about termination?", ["supplier_contract.pdf"], "document-analysis"),
    ("make this email sound more professional", ["draft_email.txt"], "content-writing"),
    ("thanks!", ["q3_sales.csv"], None),
]


# File requests (DFX-145): (message, the skill that should make the file when
# "Create files" may run without asking). With "Ask first" every one of these
# goes to chat (None), which can show the approval card.
FILE_CASES: list[tuple[str, str]] = [
    ("make a pdf on GenAI learning path", "content-writing"),
    ("Write a cover letter for a data analyst role and give it to me as a Word document", "content-writing"),
    ("Create a PDF report on whether we should expand into the European market", "business-strategy"),
    ("Research the EV charging market and give me the findings as a PDF", "web-research"),
]


# Substantial work missing a decision only the user can make (DFX-78): chat
# answers (None), so it can show a question card; skills can't ask yet (DFX-147).
CHOICE_CASES: list[str] = [
    "Write a report for the meeting",
    "Make a presentation for my team",
]
