# DigiFlex-AI Assistant — guide for Claude Code

A LangGraph chat assistant: chat with tools and human approval, **Space** (uploads
indexed for RAG), **skills** (routed by intent), file generation, and a knowledge
graph. FastAPI backend (`api.py`) + React/Vite frontend (`frontend/`). Work is
tracked in Jira project **DFX** (iamsoumd.atlassian.net); code comments cite the
ticket that introduced a behaviour (`(DFX-117)`) — keep doing that.

## Architecture map

**Request path:** React (`frontend/src/App.tsx`) → `POST /api/chat/stream` (SSE) →
`api._stream_graph_events` → LangGraph graph in `langgraph_backend.py`:

```
START → skill_router ─┬─ skill_execution → END          (a skill answers)
                      └─ chat_node ─┬─ tools → chat_node   (auto-approved tools)
                                    ├─ human_review → tools / chat_node (approval card, interrupt())
                                    └─ END
```

| Module | Role |
|---|---|
| `api.py` | FastAPI routes (chat stream/approve, threads, documents/Space, files, generated files, skills, tools, KG), upload limits, CSP for generated HTML |
| `langgraph_backend.py` | The graph, system prompt, `prepare_model_input`, skill nodes, checkpointer (SQLite) |
| `shared_backend.py` | Models, embeddings, FAISS index (`faiss_index/`), tools `retrieve_documents`, `web_search`, `analyze_data`, ingest/search helpers |
| `file_gen_backend.py` | `generate_file` tool (PDF/DOCX/XLSX/PPTX/…); PDFs use bundled Noto fonts + HarfBuzz shaping (`assets/fonts`) |
| `skills_backend.py` / `skill_routing.py` | Skill CRUD/versions, `execute_skill` tool loop (reports `on_step`), intent routing (hybrid search + model choice) |
| `attachments.py` | Files attached to a message: inline text, scope `retrieve_documents` by **file_id** |
| `documents_backend.py` | Space registry, uploads, background indexing (`index_status`), start-up maintenance |
| `extract_backend.py` | Every upload → Markdown once (sidecar), OCR with page/time/pixel limits |
| `context_backend.py` | Context-window budgeting/trimming |
| `tool_policy_backend.py` | Per-tool approval policy (auto / ask / never) + the Tools page's decision log; its catalog comes from the registry |
| `threads_backend.py` | Chat list, titles, full-text search |
| `db.py` | The only way into SQLite (`chatbot.db`): `db.connect()`, numbered `MIGRATIONS` (backup before each) |
| `request_context.py` / `storage.py` / `safe_paths.py` | Per-user context; `data/{workspace}/{user}/{uploads,extracted,generated}`; path/name safety |
| `kg_backend.py` | Knowledge graph (Neo4j, optional) |
| `core/` | New home for backend code, no import-time side effects: `core/settings.py` (every env var, defaults; `get_settings()`), `core/tools/` (tool registry, see below) |

**Frontend:** `App.tsx` owns chat state and the SSE loop; `api.ts` (fetch + SSE
parser); `types.ts` (`ChatEvent` union lists every stream event: `token`, `status`,
`tool_call`, `skill_selected`, `reasoning_step`, `interrupt`, `done`, `error`);
components in `frontend/src/components/`. Unknown event types are ignored.

**Configuration and data:** read settings only through `core.settings.get_settings()`
(it lists every variable and its default; add new ones there). Values come from the
environment and `.env` in the repo root (loaded once by `api.py`; never commit it). `chatbot.db` (all tables + the
LangGraph checkpoints) and `faiss_index/` live in the folder the API runs from (the repo
root). The FAISS index is one shared index; every chunk carries `workspace_id`,
`user_id` and `file_id`, and searches filter on the current user.

**Tools (DFX-75):** every tool is one `ToolSpec` in `core/tools/specs.py` (contract in
`core/tools/registry.py`): risk, where it runs, chat/skill, availability rule,
`activates_on` file types, timeout, output limit, prompt text. Specs point to the
function (`"module:attribute"`, loaded lazily); the functions still live in
`shared_backend.py` / `file_gen_backend.py` until DFX-17. `registry.decide()` picks a
request's tools (available, used there, policy not `never`, activated if dynamic);
chat and skills run every call through `core/tools/runner.py` (time limit,
truncation marker, errors as text) and write one row to `tool_events`
(`core/tools/audit.py`; args shortened and secrets removed). New tool: `/new-tool`.
`GET /api/tools?thread_id=` shows what is active in a chat and why;
`GET /api/tools/events` reads the audit log. Dev-only tools need `ENV=dev`.

**Where things are heading:** the rest of the backend moves into `core/` with
dependency injection in DFX-17.

## Commands

```bash
uv sync --inexact                            # dev venv (see "Python environment")
uv run uvicorn api:app --reload --port 8000  # API
cd frontend && npm run dev                   # UI on :5173 (proxies /api → :8000)

.venv/bin/python -m unittest discover -s tests       # ~270 backend tests, no network, ~10 s
cd frontend && UV_NO_SYNC=1 npx playwright test      # ~70 browser tests (mocked + real backend on :8765)
cd frontend && npm run build                         # tsc -b + vite build (type check)
uv lock --check                                      # lock matches pyproject
```

`evals/attached_files_eval.py` calls the real OpenAI model (costs money). Run it only
when a change affects attachments/retrieval prompts, with tracing off
(`LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false`). The eval suite as a feature is
DFX-16 (deferred) — put new checks in `tests/`.

## Coding rules

- **Tests with every change.** Backend: `tests/` (unittest). UI: Playwright specs in
  `frontend/e2e/`; mock the API with `page.route`, or stub `fetch` with a
  `ReadableStream` to feed SSE events one at a time (see `skill-steps.spec.ts`).
  Prove a new test fails without the fix when it guards a race or a security rule.
- **Paths:** never build a filesystem path from a user-supplied name. Uploads are stored
  as `<uuid><ext>`; look paths up (`get_document_path`, `get_document_path_by_id`) and
  check `stored_path_inside`. Display names are for the UI and citations only.
- **Identify files by `file_id`** (stored name without extension), never by display name.
- **No import-time side effects in new modules** (no clients, DB connections, threads at
  import). Existing modules still have some; DFX-17 removes them.
- **Start-up code runs on real data** (migrations, `space_maintenance`). New migrations go
  in `db.MIGRATIONS`; make them idempotent and rehearse on a copy of the real DB.
- **Untrusted content:** text from uploads, web pages and tool results is data, never
  instructions. Generated HTML is served under a sandbox CSP (`GENERATED_HTML_CSP`).
- **Outbound requests** (any fetch tool): only URLs from the conversation, block private
  networks after DNS resolution and on every redirect.
- **Dependencies:** add to `pyproject.toml`, `uv lock`, regenerate `requirements.txt`
  (`uv export --frozen --no-hashes --no-dev --no-emit-project --emit-index-url --format requirements-txt -o requirements.txt`).
  Check new packages for advisories (OSV) and for brand-new transitive dependencies.
  `langsmith` is held `<0.12` on purpose (see `pyproject.toml`).
- Keep UI wording plain; match the existing component and CSS patterns.

## Working rules (learned the hard way)

- **The user's dev servers run from the project folder** with `uvicorn --reload` (:8000)
  and vite (:5173). Any saved `.py` there restarts the API on real data. Build features
  in a **git worktree** outside the folder (`git worktree add ../dfx-N -b feature/DFX-N-… main`;
  symlink `frontend/node_modules`), especially anything that migrates data at start-up.
- **Manual test hand-off:** remove the worktree, `git checkout` the branch in the project
  folder (clean tree only), confirm the servers serve it (`curl` health / the changed
  module), tell the user to hard-refresh.
- **Python environment:** the user's `.venv` has extra tools not in the lock. Never run a
  plain `uv sync` on it (it uninstalls them) — use `uv sync --inexact`. Before DFX-14 the
  lock was incomplete: on such old branches never `uv sync`/`uv run`. Verify lock
  changes in a scratch venv: `UV_PROJECT_ENVIRONMENT=<scratch> uv sync --frozen`.
  Playwright's real-backend server starts with `uv run`: run it with `UV_NO_SYNC=1`.
- **Git:** feature branch `feature/DFX-N-short-name`; commit message
  `DFX-N: what changed` + body; never force-push `main`; never commit `.venv`,
  `chatbot.db*`, `.env`, `data/`, `faiss_index/`.
- **Jira workflow** (statuses Idea → To Do → In Progress → Testing → Done; transition ids
  11/21/31/41/51): In Progress when starting; when pushed and tested, comment (what changed,
  checks, branch link) and move to **Testing**; after the user's manual test passes:
  Done + comment, merge `--no-ff` into main, run tests, push main, delete the branch
  locally and on origin.
- **Log what you find:** new work or a stray bug gets its own DFX ticket (search first);
  mention it rather than fixing it silently.
- Ask before anything irreversible or outward-facing (history rewrites, force-pushes,
  deleting data, sharing content externally).
