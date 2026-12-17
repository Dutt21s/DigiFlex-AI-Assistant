
---

## Setup

### 1. Environment variables (`.env` in the project root)

```bash
GROQ_API_KEY=your_groq_key

# Optional — enables the OpenAI fallback for knowledge-graph extraction,
# which is more reliable for structured output than Groq under load
OPENAI_API_KEY=your_openai_key

# Optional — enables the Knowledge Graph feature. Without these, Space
# still works for RAG; the KG build button just won't appear.
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j

# Optional — context budgets for the chat model (DFX-10). Defaults are
# model-aware (see MODEL_CONTEXT_BUDGETS in context_backend.py: 64k for
# gpt-6-luna, 32k otherwise); each tool result is capped at 6k tokens and
# cut with a visible "[truncated …]" marker.
CONTEXT_HISTORY_MAX_TOKENS=64000
CONTEXT_TOOL_RESULT_MAX_TOKENS=6000

# Optional — largest file Space accepts, in MB (DFX-11). Default 50.
MAX_UPLOAD_MB=50
```

### 2. Python backend

```bash
python -m venv .venv
source .venv/bin/activate        # .venv\Scripts\activate on Windows

pip install -r requirements.txt
pip install fastapi "uvicorn[standard]" python-multipart   # HTTP layer deps
```

Run the API:

```bash
uvicorn api:app --reload --port 8000
```

### 3. React frontend

```bash
cd frontend
npm install
npm run dev
```

Open the printed URL — usually `http://127.0.0.1:5173`. The Vite dev
server proxies `/api/*` to `http://127.0.0.1:8000`, so **both processes
must be running** during development.

### 4. (Optional) Legacy Streamlit UI

Kept as a working fallback. It shares the same `chatbot.db` and
`uploaded_docs/`, so nothing conflicts with the React version running
alongside it.

```bash
streamlit run streamlit_frontend.py
```

---

## How each feature works, briefly

**Chat streaming.** `langgraph_backend.chat_node` streams tokens through
Groq; `api.py` splits `<think>...</think>` reasoning blocks out of the
stream (surfaced to the UI as a "Thinking..." status instead of raw
reasoning text) and forwards clean tokens over Server-Sent Events.

**HITL approval.** When the model requests a tool call, the graph routes
to `human_review_node`, which calls `interrupt()` and pauses. The API
detects the paused state via `chatbot.get_state()` and emits an
`interrupt` SSE event; the frontend shows the approval card. Approve /
Approve-edited / Skip all resume the graph via `Command(resume=...)`.

**Citations.** `web_search` and `retrieve_documents` attach a ready-made
citation tag to every result; the system prompt instructs the model to
copy that tag verbatim right after the sentence that used it — never
inventing its own format or bunching sources at the end. The frontend
(`citations.ts` + `CitationBadge.tsx`) parses those markdown links out of
the streamed text and renders them as small numbered badges, collapsing
adjacent citations for the same claim into one hoverable badge with a
real arrow-cyclable source list.

**Tasks.** Saving a conversation as a task runs it through two LLM calls:
one to distill generic, reusable instructions (explicitly stripping
one-off specifics), one to infer an editable output schema from the final
answer. Running a task later executes a private, auto-approved mini
tool-loop (`tasks_backend.execute_task`, capped at `MAX_TASK_STEPS`) and
formats the result against the saved schema.

**Knowledge Graph.** Documents are chunked, run through an LLM graph
transformer (OpenAI if `OPENAI_API_KEY` is set — more reliable structured
output — else Groq), with recursive split-and-retry on chunk failures.
Before writing to Neo4j, two dedup passes collapse fragmented duplicate
entities: a free deterministic pass (whitespace/casing normalization) and
an LLM-based semantic pass (abbreviations, reworded names) for entity
types with enough distinct names to be worth checking.

---

## Known operational notes

- **Groq model availability changes.** Model IDs get deprecated with
  little notice (this has happened twice during development). If you see
  a `model_not_found` or similar error, check `CHAT_MODEL` /
  `KG_MODEL` in `shared_backend.py` against Groq's current model list.
- **OTPM (output-tokens-per-minute) rate limits** are strict on
  Preview-tier Groq models, especially during Knowledge Graph builds
  (one LLM call per chunk). If builds fail with rate-limit errors, lower
  `MAX_KG_CHUNKS` or increase `CHUNK_DELAY_SECONDS` in `kg_backend.py`,
  or set `OPENAI_API_KEY` to route KG extraction through OpenAI instead.
- **Neo4j "database not found."** Confirm `NEO4J_DATABASE` matches an
  actual database name in your Neo4j instance (Aura Free typically uses
  `neo4j`), and that the instance is running.
- **Context trimming.** `chat_node` sends the model the system prompt plus
  as much history as fits the budget above. The latest user message and
  its tool calls/results are always kept, a tool call is never separated
  from its result, and an oversized tool result is truncated (with a
  marker) rather than pushing the question out. Only the model input is
  truncated; the full result stays in the saved thread.
- **Uploaded files are stored under generated names** (DFX-11):
  `uploaded_docs/<uuid><ext>`, with the original name kept only in the
  `documents` table. Names are reduced to a safe base name, only the RAG
  loader types are accepted, a repeated name is saved as `name (2).ext`,
  and every download/delete/KG/`analyze_data` path is looked up in the
  registry and checked to stay inside its folder.
- **FAISS has no targeted delete.** Removing a single document from Space
  removes it from the registry and disk, but its embedded chunks remain
  searchable until "Clear all documents" rebuilds the index from scratch.

---

## Roadmap / ideas not yet built

- Serve the React `dist/` build from FastAPI itself (`StaticFiles` mount)
  so production is one process instead of two dev servers.
- Auth, if this moves beyond a single-user local prototype.
- Targeted FAISS deletion (swap to a vectorstore with native delete, or
  rebuild only the affected document's chunks).