---
description: Scaffold a new tool for the registry (module, ToolSpec, test)
argument-hint: <tool_name> [what it does]
---

Create a new tool named **$ARGUMENTS** for the tool registry (DFX-75). Read
`CLAUDE.md` and `core/tools/registry.py` (the `ToolSpec` contract) first.

1. **Name:** the first word of the arguments, lower_snake_case. Stop and ask if a
   tool with that name is already registered (`core/tools/specs.py`).
2. **Ask only what you can't infer**, in one short list: what it does and its
   arguments; risk (read / write / destructive / internal); where it runs (server /
   runtime / sandbox); chat, skill or both; always on, or only after a file type is
   read (`activates_on`); dev-only (needs `ENV=dev`)? Sensible defaults: read,
   server, chat only, always on, not dev-only.
3. **Module** `core/tools/<name>.py`:

   ```python
   """<name> tool (DFX-<n>): <one line>."""
   from langchain_core.tools import tool


   @tool
   def <name>(<args with type hints>) -> str:
       """<What it does and when to use it — the model reads this.>"""
       ...  # import heavy libraries inside the function, not at module level
   ```

   Rules: no side effects at import (no clients, files, network, threads); return
   text; raise on failure (the runner turns errors into text and audits them);
   follow CLAUDE.md for paths, outbound requests and untrusted content.
4. **Spec** — append to `core/tools/specs.py`:

   ```python
   register(ToolSpec(
       name="<name>",
       label="<Short label for Tools & permissions>",
       description="<One sentence for the Tools & permissions page.>",
       loader="core.tools.<name>:<name>",
       category="<general|web|files|data|utility>",
       risk="<read|write|destructive|internal>",
       runs_in="server",
       prompt="<name> — <when the model should use it>.",
       surfaces=frozenset({"chat"}),
       # activates_on=("csv",), dev_only=True, timeout_s=30, max_output_tokens=4_000,
   ))
   ```
5. **Test** `tests/test_tool_<name>.py` (unittest; set
   `os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")` before project
   imports):
   - the function's behaviour (`<name>.invoke({...})`), including bad input;
   - the spec: `registry.get("<name>")` has the risk, surfaces and activation chosen,
     and `spec.load()` returns the tool;
   - `registry.decide(ToolContext(source="chat"), {})` offers it (or not: dev-only
     without `ENV=dev`, dynamic before its file type is read);
   - `runner.run(spec, spec.load(), {...})` returns `status == "ok"`.
6. **Run** `.venv/bin/python -m unittest tests.test_tool_<name>` and then the full
   suite; fix until both pass. If the tool should appear in a skill's tool list,
   say so — `skills_backend.AVAILABLE_TOOLS` picks up specs whose surfaces include
   "skill".
7. Report the files created and anything the user still has to decide.
