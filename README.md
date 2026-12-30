
---

## Setup

### Quick start with Docker

Needs [Docker](https://docs.docker.com/get-docker/) with Compose v2.24 or later.

```bash
cp -n .env.example .env           # only if you have no .env yet; then set OPENAI_API_KEY
docker compose up --build         # first start downloads the search model; give it a minute
```

Open http://localhost:8080. The `api` service runs the FastAPI backend (with
Tesseract for OCR) and keeps chats, Space, the search index and skills in the
`dfx-data` volume; `frontend` serves the built React app with nginx and passes
`/api` to the API. `docker compose down` stops it and keeps your data;
`docker compose down -v` deletes the data too.

Knowledge graph with a local Neo4j: set `NEO4J_URI=bolt://neo4j:7687`,
`NEO4J_USERNAME=neo4j` and `NEO4J_PASSWORD` (8+ characters) in `.env`, then
`docker compose --profile kg up --build`. Neo4j Aura works too: put its URI and
credentials in `.env` and skip the profile.

On Linux (and so in the image) PyTorch comes from its CPU-only index, set in
`pyproject.toml` (DFX-150); PyPI's default build brings CUDA libraries the app
never uses and made the image about 21 GB.

For development, run the API and the frontend directly as below.

### 1. Environment variables (`.env` in the project root)

```bash
cp -n .env.example .env   # -n: never overwrites an existing .env
```

`.env.example` lists every variable with its default and what it does. Only
`OPENAI_API_KEY` is required; leave the rest empty to use the defaults.
`core/settings.py` is the one place the code reads them.

### 2. Python backend

Python 3.14 and [uv](https://docs.astral.sh/uv/). Dependencies live in
`pyproject.toml` (the single source of truth) and are pinned in `uv.lock`:

```bash
uv sync                          # creates .venv with everything the API needs
```

Settings are read from environment variables (and `.env`, loaded at API
start-up) in one place, `core/settings.py`, which lists every variable with
its default.

OCR of scanned PDFs and images needs the Tesseract binary
(`brew install tesseract`, or `apt install tesseract-ocr`).

Run the API:

```bash
uv run uvicorn api:app --reload --port 8000
```

Without uv: `python -m venv .venv && .venv/bin/pip install -r requirements.txt`.
`requirements.txt` is generated from the lock — don't edit it by hand.

**Changing dependencies:** `uv add <package>` (or edit `pyproject.toml`
and run `uv lock`), then regenerate `requirements.txt`:

```bash
uv export --frozen --no-hashes --no-dev --no-emit-project --emit-index-url --format requirements-txt -o requirements.txt
```

Commit `pyproject.toml`, `uv.lock` and `requirements.txt` together.

### 3. React frontend

```bash
cd frontend
npm install
npm run dev
```

Open the printed URL — usually `http://127.0.0.1:5173`. The Vite dev
server proxies `/api/*` to `http://127.0.0.1:8000`, so **both processes
must be running** during development.

The old Streamlit UI was retired in DFX-133; the React app above is the
only frontend.

---

## Tests and evals

```bash
uv run python -m unittest discover -s tests         # backend unit tests (no network); pytest works too
cd frontend && npm run test:e2e                      # Playwright: mocked backend, plus the real
                                                     # backend with a fake model (tests/e2e_server.py)
uv run python evals/attached_files_eval.py -v      # real model; needs OPENAI_API_KEY
```

The eval runs in a temporary folder, so it never touches your chats or Space.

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

**Knowledge Graph.** Documents are chunked, run through an LLM graph
transformer (OpenAI if `OPENAI_API_KEY` is set — more reliable structured
output — else Groq), with recursive split-and-retry on chunk failures.
Before writing to Neo4j, two dedup passes collapse fragmented duplicate
entities: a free deterministic pass (whitespace/casing normalization) and
an LLM-based semantic pass (abbreviations, reworded names) for entity
types with enough distinct names to be worth checking.

---

**Users, workspaces and data (DFX-15).** Every record belongs to a user in
a workspace: `user_id` / `workspace_id` on every table, and every query is
scoped to the request's context (`request_context.py`). Until sign-in
exists, every request runs as the user `default` in workspace `default`.
Files live in `data/{workspace}/{user}/` (`uploads/`, `extracted/`,
`generated/`). `db.py` is the only way into SQLite: per-thread connections in
WAL mode with a busy timeout, and numbered migrations that run by themselves
on first use. The database is backed up to `data/backups/` before a
migration changes existing data. Migration 3 copied the old `uploaded_docs/`,
`extracted_md/` and `generated_files/` into `data/default/default/`; the old
folders are no longer used and can be deleted once you've checked the app.
For local multi-user checks, `DFX_TRUST_CONTEXT_HEADERS=1` lets the
`X-User-Id` / `X-Workspace-Id` headers pick the user — never set it on a
shared server.

**File processing (DFX-106).** Every upload is converted to Markdown once,
when it's uploaded (`extract_backend.py`), and saved as
`extracted_md/<stored name>.md`; search indexing, attached-file answers and
the knowledge graph all read that copy. PDFs keep a section per page, and
pages without a text layer (scans) are read with OCR. Word headings, lists
and tables, slides (with tables and speaker notes), spreadsheet sheets and
CSV/TSV come through as Markdown headings and tables; images are OCR'd.
OCR needs the `tesseract` binary (`brew install tesseract`). Audio and video
aren't supported.

**Attached files (DFX-99).** A message's attachments travel as
`attachments: [{file_id, filename}]` and are stored on the HumanMessage.
Small files are inlined into the model input (up to
`ATTACHMENT_INLINE_MAX_TOKENS`, default 15000, per message); larger ones are
searched with `retrieve_documents`, which in a thread with attachments
searches only those files. A message with attachments is not routed to a
skill by similarity, only by an explicit `#skill` mention.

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