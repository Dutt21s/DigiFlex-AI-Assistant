"""
Backend for the end-to-end browser tests (DFX-104).

Runs the real FastAPI app (uploads, Markdown conversion, Space, attachments,
retrieval, the LangGraph graph) in a fresh temporary folder, with one thing
replaced: the chat model. The fake model answers by quoting and citing each
attached file that reached it, so a test can check which files an answer
used. Nothing calls OpenAI, LangSmith or the web.

    uv run python tests/e2e_server.py --port 8765
"""
import argparse
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Before any project import: load_dotenv never overrides these, so the
# project's .env can't switch on real keys or tracing.
os.environ["OPENAI_API_KEY"] = "test-key-not-used"
os.environ["GROQ_API_KEY"] = "test-key-not-used"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"  # the embeddings model is cached locally
os.environ.setdefault("MAX_UPLOAD_MB", "1")  # small, so the oversize case is quick

WORKDIR = tempfile.mkdtemp(prefix="dfx-e2e-")
os.chdir(WORKDIR)  # chatbot.db, uploaded_docs/, faiss_index/, … all live here
sys.path.insert(0, ROOT)

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402

_FILE_BLOCK = re.compile(r"--- Attached file: (.+?) ---\n(.*?)\n--- End of attached file", re.S)
# A message with this marker makes the fake call a tool no skill has, once:
# a skill reports it as a "blocked" step without running anything (DFX-135).
BLOCKED_TOOL_MARKER = "[e2e:blocked-tool]"


class FakeChatModel(BaseChatModel):
    """Answers from the attached files in the latest user message: one
    sentence per file, quoting its start and copying its citation tag."""

    @property
    def _llm_type(self) -> str:
        return "e2e-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        text = last.content if last and isinstance(last.content, str) else ""
        if BLOCKED_TOOL_MARKER in text:
            after = messages[messages.index(last) + 1:]
            if not any(isinstance(m, ToolMessage) for m in after):
                call = {"name": "e2e_unlisted_tool", "args": {"query": "Kolkata concerts"}, "id": "e2e-step-1"}
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])
        files = _FILE_BLOCK.findall(text)
        if files:
            parts = [f"{name} begins: “{' '.join(body.split())[:60]}” (📄 {name})" for name, body in files]
            reply = "From the attached files: " + " ".join(parts)
        else:
            reply = "No attached files reached the model."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


import shared_backend  # noqa: E402

shared_backend.llm = FakeChatModel()
shared_backend.title_llm = FakeChatModel()
# Skill routing (DFX-41): the fake can't give a structured answer, so the
# router uses its offline similarity fallback; nothing reaches OpenAI.
shared_backend.router_llm = FakeChatModel()

import api  # noqa: E402  (imports langgraph_backend, which picks up the fake model)

if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    print(f"e2e backend in {WORKDIR}", flush=True)
    uvicorn.run(api.app, host="127.0.0.1", port=args.port, log_level="warning")
