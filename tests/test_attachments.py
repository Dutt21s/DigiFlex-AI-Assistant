"""
Files attached to a message (DFX-99).

Unit tests for attachments.py, the real graph with the scripted fake LLM
(what the model is sent, and how retrieve_documents is scoped), and the
real FAISS search with a file filter. Nothing calls OpenAI.

    .venv/bin/python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Tests never call OpenAI; a placeholder key lets the client be built
# without the developer's .env (load_dotenv won't override it).
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
# The embeddings model is cached locally; don't ask the Hugging Face Hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_tool_approval as harness  # noqa: E402  (installs stubs, imports langgraph_backend)
import attachments as att  # noqa: E402

lb = harness.lb
policy = harness.policy
FAKE_LLM = harness.FAKE_LLM
call = harness.call

DOCX = {"file_id": "a" * 32, "filename": "Detailed Intimation (2).docx"}
RESUME = {"file_id": "b" * 32, "filename": "resume.pdf"}
DOCX_TEXT = "Intimation of claim. Policy number DX-4471. The insured vehicle was damaged on 3 March 2026."


def by_name(texts: dict):
    """A text loader (it is given the attachment) reading from {filename: text}."""
    return lambda a: texts.get(a["filename"])


def human(text, *files):
    return HumanMessage(content=text, additional_kwargs={"attachments": list(files)} if files else {})


# ---------- attachments.py ----------

class AttachmentHelpersTest(unittest.TestCase):
    def test_attachments_of_reads_only_human_messages(self):
        self.assertEqual(att.attachments_of(human("q", DOCX)), [DOCX])
        self.assertEqual(att.attachments_of(human("q")), [])
        self.assertEqual(att.attachments_of(AIMessage(content="a", additional_kwargs={"attachments": [DOCX]})), [])

    def test_thread_attachments_keeps_order_without_repeats(self):
        msgs = [human("1", DOCX), AIMessage(content="a"), human("2", RESUME, DOCX), human("3")]
        self.assertEqual([a["filename"] for a in att.thread_attachments(msgs)], [DOCX["filename"], "resume.pdf"])

    def test_small_file_is_inlined_with_header_and_citation_tag(self):
        out = att.expand_message(human("analyse the file", DOCX), by_name({DOCX["filename"]: DOCX_TEXT}))
        self.assertTrue(out.content.startswith("analyse the file"))
        self.assertIn(f"--- Attached file: {DOCX['filename']} ---", out.content)
        self.assertIn("Policy number DX-4471", out.content)
        self.assertIn(f"(📄 {DOCX['filename']})", out.content)

    def test_expansion_leaves_the_stored_message_unchanged(self):
        msg = human("analyse the file", DOCX)
        att.expand_message(msg, lambda n: DOCX_TEXT)
        self.assertEqual(msg.content, "analyse the file")

    def test_large_file_is_named_for_retrieval_not_inlined(self):
        big = "word " * 20_000  # ~25k tokens
        out = att.expand_message(human("summarise", DOCX), lambda n: big, max_tokens=15_000)
        self.assertNotIn("--- Attached file:", out.content)
        self.assertIn("too large to include in full: " + DOCX["filename"], out.content)
        self.assertIn("retrieve_documents", out.content)

    def test_inline_budget_is_shared_between_files(self):
        texts = {DOCX["filename"]: "x " * 6_000, "resume.pdf": "y " * 6_000}  # ~3k tokens each
        out = att.expand_message(human("compare", DOCX, RESUME), by_name(texts), max_tokens=4_000)
        self.assertIn(f"--- Attached file: {DOCX['filename']} ---", out.content)
        self.assertNotIn("--- Attached file: resume.pdf ---", out.content)
        self.assertIn("too large to include in full: resume.pdf", out.content)

    def test_missing_or_empty_file_is_reported(self):
        out = att.expand_message(human("q", DOCX, RESUME), by_name({"resume.pdf": "   "}))
        self.assertIn("no longer available or contain no readable text: " + DOCX["filename"] + ", resume.pdf", out.content)

    def test_loader_error_is_treated_as_unreadable(self):
        def boom(name):
            raise OSError("corrupt")
        out = att.expand_message(human("q", DOCX), boom)
        self.assertIn("no readable text", out.content)

    def test_files_without_a_message(self):
        out = att.expand_message(human("", DOCX), lambda n: DOCX_TEXT)
        self.assertTrue(out.content.startswith("(The user sent the attached files without a message.)"))

    def test_system_prompt_section(self):
        self.assertEqual(att.system_prompt_section([]), "")
        section = att.system_prompt_section([DOCX, RESUME])
        self.assertIn(f"{DOCX['filename']}, resume.pdf", section)
        self.assertIn("never answer from other files", section)
        self.assertIn("say so plainly", section)

    def test_mentioned_space_files(self):
        names = [DOCX["filename"], "resume.pdf", "Leave Policy.docx", "a.md"]
        self.assertEqual(att.mentioned_space_files("check RESUME.PDF and leave policy.docx please", [DOCX], names),
                         ["resume.pdf", "Leave Policy.docx"])
        self.assertEqual(att.mentioned_space_files(f"about {DOCX['filename']}", [DOCX], names), [])
        self.assertEqual(att.mentioned_space_files("see a.md", [DOCX], names), [])  # too short to trust

    def test_scope_config(self):
        base = {"configurable": {"thread_id": "t"}}
        self.assertIs(att.scope_config(base, [human("q")]), base)
        self.assertIsNone(att.scoped_files(base))
        scoped = att.scope_config(base, [human("q", DOCX)])
        self.assertEqual(att.scoped_files(scoped), [DOCX])  # by file_id (DFX-118)
        self.assertEqual(scoped["configurable"]["thread_id"], "t")
        self.assertNotIn("attached_files", base["configurable"])  # input not mutated


# ---------- through the real graph ----------

class GraphAttachmentTest(unittest.TestCase):
    def setUp(self):
        harness.reset_policy_tables()
        harness.TOOL_RUNS.clear()
        harness.RETRIEVE_SCOPES.clear()
        harness.RETRIEVE_REQUESTS.clear()
        harness.SPACE_NAMES[:] = [DOCX["filename"], "resume.pdf", "Leave Policy.docx"]
        harness.ATTACHMENT_TEXTS.clear()
        harness.ATTACHMENT_TEXTS[DOCX["filename"]] = DOCX_TEXT
        FAKE_LLM.script.clear()
        FAKE_LLM.input_history.clear()
        self.config = {"configurable": {"thread_id": f"att-{uuid.uuid4()}"}}

    def send(self, message, *script):
        FAKE_LLM.script.extend(script)
        lb.chatbot.invoke({"messages": [message]}, self.config)
        return lb.chatbot.get_state(self.config)

    def sent(self, i=-1):
        return FAKE_LLM.input_history[i]

    def test_attached_file_text_reaches_the_model(self):
        self.send(human("analyse the file", DOCX))
        system, *history = self.sent()
        self.assertIsInstance(system, SystemMessage)
        self.assertIn("ATTACHED FILES", system.content)
        self.assertIn(DOCX["filename"], system.content)
        self.assertIn("Policy number DX-4471", history[-1].content)

    def test_attachments_persist_on_the_stored_message(self):
        state = self.send(human("analyse the file", DOCX))
        stored = state.values["messages"][0]
        self.assertEqual(stored.content, "analyse the file")
        self.assertEqual(stored.additional_kwargs["attachments"], [DOCX])

    def test_retrieval_is_scoped_to_attached_files(self):
        self.send(human("what is the policy number?", DOCX),
                  AIMessage(content="", tool_calls=[call("retrieve_documents", {"query": "policy number"})]))
        self.assertEqual(harness.RETRIEVE_SCOPES, [[DOCX]])

    def test_system_prompt_offers_space_only_on_request(self):
        """DFX-120: attached files first; all of Space only when asked."""
        self.send(human("analyse the file", DOCX))
        system = self.sent()[0].content
        self.assertIn("never answer from other files in the user's Space on your own", system)
        self.assertIn('scope="space"', system)
        self.assertIn("only when the user explicitly asks", system)

    def test_a_normal_question_searches_the_attachments(self):
        self.send(human("when was the damage?", DOCX),
                  AIMessage(content="", tool_calls=[call("retrieve_documents", {"query": "damage date"})]))
        self.assertEqual(harness.RETRIEVE_REQUESTS, ["attached"])
        self.assertEqual(harness.RETRIEVE_SCOPES, [[DOCX]])

    def test_naming_a_space_file_that_is_not_attached_is_pointed_out(self):
        self.send(human("what does resume.pdf say about salary?", DOCX))
        system = self.sent()[0].content
        self.assertIn("latest message names resume.pdf, which is in their Space but not attached", system)

    def test_no_hint_when_only_attached_files_are_named(self):
        self.send(human(f"summarise {DOCX['filename']}", DOCX))
        self.assertNotIn("latest message names", self.sent()[0].content)

    def test_asking_for_space_reaches_the_tool(self):
        self.send(human("analyse the file", DOCX))
        self.send(human("also check my Space for the leave policy"),
                  AIMessage(content="", tool_calls=[call("retrieve_documents",
                                                         {"query": "leave policy", "scope": "space"})]))
        self.assertEqual(harness.RETRIEVE_REQUESTS, ["space"])

    def test_follow_up_keeps_using_the_attachment(self):
        self.send(human("analyse the file", DOCX))
        self.send(human("and when was the damage?"),
                  AIMessage(content="", tool_calls=[call("retrieve_documents", {"query": "damage date"})]))
        system = self.sent()[0]
        self.assertIn(DOCX["filename"], system.content)
        self.assertEqual(harness.RETRIEVE_SCOPES, [[DOCX]])
        # The earlier attached message still carries the file text.
        self.assertTrue(any("Policy number DX-4471" in m.content for m in self.sent()[1:] if isinstance(m, HumanMessage)))

    def test_two_files_are_both_given_for_comparison(self):
        harness.ATTACHMENT_TEXTS["resume.pdf"] = "Jane Doe. Python developer."
        self.send(human("compare these", DOCX, RESUME))
        last = self.sent()[-1].content
        self.assertIn(f"--- Attached file: {DOCX['filename']} ---", last)
        self.assertIn("--- Attached file: resume.pdf ---", last)

    def test_without_attachments_search_covers_all_of_space(self):
        self.send(human("what is in my files?"),
                  AIMessage(content="", tool_calls=[call("retrieve_documents", {"query": "files"})]))
        self.assertEqual(harness.RETRIEVE_SCOPES, [None])
        self.assertNotIn("ATTACHED FILES", self.sent()[0].content)

    def test_attached_message_can_route_to_a_skill(self):
        """DFX-105 lifts the DFX-99 guard: skills read attached files now,
        so a message with attachments routes like any other."""
        from types import SimpleNamespace
        from unittest import mock
        sr = lb.skill_routing
        doc = SimpleNamespace(skill_id="data-analysis", name="Data Analysis")
        cand = {"skill_id": "data-analysis", "name": "Data Analysis", "description": "", "input_requirements": "",
                "example_prompts": "", "keyword_score": 3.0, "keyword_rank": 1, "semantic_score": 0.6,
                "semantic_rank": 1, "fused": 0.03}
        with mock.patch.multiple(lb.skills_backend, _visible_docs=lambda: [doc], hybrid_search=lambda q, k=5: [cand]), \
                mock.patch.object(sr, "choose", return_value=sr.Choice(intent="analyse data", follow_up=False,
                                                                       small_talk=False, skill_id="data-analysis", reason="fits")):
            routed = lb.skill_router_node({"messages": [human("analyse the file", DOCX)]})
        self.assertEqual(routed["active_skill_id"], "data-analysis")


# ---------- real FAISS search with a file filter ----------

class ScopedSearchTest(unittest.TestCase):
    """The bug: an unfiltered top-4 search returned a resume instead of the
    attached .docx. With the filter the attached file wins."""

    @classmethod
    def setUpClass(cls):
        # Import the real module (not the harness stub) inside a temp folder,
        # so it never opens the project's own faiss_index/ or uploaded_docs/.
        import importlib
        import tempfile
        saved = {n: sys.modules.pop(n) for n in ("shared_backend",) if n in sys.modules}
        cwd = os.getcwd()
        os.chdir(tempfile.mkdtemp(prefix="scoped-search-test-"))
        try:
            cls.shared = importlib.import_module("shared_backend")
        finally:
            os.chdir(cwd)
            sys.modules.pop("shared_backend", None)
            sys.modules.update(saved)

    def setUp(self):
        from langchain_community.vectorstores import FAISS
        from langchain_core.documents import Document
        resume = [Document(page_content=f"Resume of Jane Doe. Skills: analysis, files, documents, reports {i}.",
                           metadata={"source": "resume.pdf", "file_id": RESUME["file_id"]}) for i in range(30)]
        docx = [Document(page_content=DOCX_TEXT, metadata={"source": DOCX["filename"], "file_id": DOCX["file_id"]})]
        self.shared.vectorstore = FAISS.from_documents(resume + docx, self.shared.embeddings)

    def tearDown(self):
        self.shared.vectorstore = None

    def test_unscoped_search_is_crowded_out(self):
        found = self.shared.search_documents("analyse the documents and files")
        self.assertEqual({d.metadata["source"] for d in found}, {"resume.pdf"})

    def test_scoped_search_returns_only_the_attached_file(self):
        found = self.shared.search_documents("analyse the documents and files", [DOCX["file_id"]])
        self.assertEqual([d.metadata["source"] for d in found], [DOCX["filename"]])

    def test_a_file_with_the_same_name_is_not_the_attached_one(self):
        """DFX-118: chunks of another file called like the attachment don't count."""
        from langchain_core.documents import Document
        self.shared.vectorstore.add_documents([Document(page_content="New unrelated report about tulips.",
                                                        metadata={"source": DOCX["filename"], "file_id": "c" * 32})])
        found = self.shared.search_documents("tulips report", [DOCX["file_id"]], k=10)
        self.assertEqual({d.metadata["file_id"] for d in found}, {DOCX["file_id"]})

    def _scope(self, ids, gone=()):
        from unittest import mock
        return mock.patch.object(self.shared, "_resolve_scope", return_value=(list(ids), list(gone)))

    def test_tool_uses_the_scope_from_config(self):
        cfg = {"configurable": {"attached_files": [DOCX]}}
        with self._scope([DOCX["file_id"]]):
            out = self.shared.retrieve_documents.invoke({"query": "analyse the documents"}, cfg)
        self.assertIn(f"(📄 {DOCX['filename']})", out)
        self.assertNotIn("resume.pdf", out)

    def test_space_scope_searches_everything_and_names_the_other_files(self):
        """DFX-120: with scope="space" the resume (not attached) is searched
        too, and the result says it is not an attached file."""
        cfg = {"configurable": {"attached_files": [DOCX]}}
        out = self.shared.retrieve_documents.invoke({"query": "Jane Doe resume skills", "scope": "space"}, cfg)
        self.assertIn("(📄 resume.pdf)", out)
        self.assertIn("Searched all of the user's Space, as they asked", out)
        self.assertIn("not attached to this conversation: resume.pdf", out)

    def test_default_scope_stays_on_the_attachments(self):
        cfg = {"configurable": {"attached_files": [DOCX]}}
        with self._scope([DOCX["file_id"]]):
            out = self.shared.retrieve_documents.invoke({"query": "Jane Doe resume skills"}, cfg)
        self.assertNotIn("resume.pdf", out)
        self.assertNotIn("Searched all", out)

    def test_space_scope_without_attachments_is_a_plain_search(self):
        out = self.shared.retrieve_documents.invoke({"query": "Jane Doe resume", "scope": "space"}, {})
        self.assertIn("(📄 resume.pdf)", out)
        self.assertNotIn("Searched all", out)

    def test_tool_says_when_attached_files_have_nothing(self):
        cfg = {"configurable": {"attached_files": [{"file_id": "d" * 32, "filename": "empty.docx"}]}}
        with self._scope(["d" * 32]):
            out = self.shared.retrieve_documents.invoke({"query": "anything"}, cfg)
        self.assertIn("attached files don't cover this", out)

    def test_tool_says_when_the_attached_file_is_gone(self):
        cfg = {"configurable": {"attached_files": [{"file_id": "e" * 32, "filename": "gone.docx"}]}}
        with self._scope([], ["gone.docx"]):
            out = self.shared.retrieve_documents.invoke({"query": "anything"}, cfg)
        self.assertIn("no longer in Space: gone.docx", out)
        self.assertNotIn("resume.pdf", out)


if __name__ == "__main__":
    unittest.main()
