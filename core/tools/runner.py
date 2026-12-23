"""
Runs one tool call the same way everywhere (DFX-75): a time limit, output
truncation with a visible marker, errors returned as text (never raised into
the graph), and one audit event.

The time limit runs the tool on a daemon thread and stops *waiting* after
`spec.timeout_s`. Python can't kill the thread, so the call may still finish
in the background: the model is told so (a write tool may still create its
file), its late result is dropped, and `on_late` lets the caller write a
follow-up audit row. At most MAX_RUNNING tool threads run at once, so hung
calls can't pile up. The request context and other context variables are
carried into the thread.
"""
import contextvars
import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from core.tools import audit
from core.tools.registry import ToolSpec

log = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4
MAX_RUNNING = 16
_slots = threading.BoundedSemaphore(MAX_RUNNING)


def set_max_running(n: int) -> None:
    """Change the cap (tests)."""
    global _slots
    _slots = threading.BoundedSemaphore(n)


TRUNCATION_MARKER = ("\n\n[truncated: the {tool} result was about {total} tokens; only the first {kept} are shown. "
                     "Ask a narrower question to see more.]")


@dataclass
class ToolResult:
    content: str
    status: str                      # ok / error / timeout
    error: Optional[str] = None
    duration_ms: int = 0
    output_chars: int = 0            # before truncation
    truncated: bool = False


def _as_text(value) -> str:
    content = getattr(value, "content", value)   # a ToolMessage, or plain output
    return content if isinstance(content, str) else str(content)


def truncate(spec: ToolSpec, text: str) -> tuple[str, bool]:
    limit = spec.max_output_tokens * CHARS_PER_TOKEN
    if len(text) <= limit:
        return text, False
    marker = TRUNCATION_MARKER.format(tool=spec.name, total=len(text) // CHARS_PER_TOKEN,
                                      kept=spec.max_output_tokens)
    return text[:limit] + marker, True


def _timeout_text(spec: ToolSpec) -> str:
    text = (f"Stopped waiting for {spec.name} after {spec.timeout_s:g} s. It may still finish in the "
            "background, but its result won't reach this answer.")
    if spec.risk in ("write", "destructive"):
        text += (" It may still make its change (for example create the file), so don't run it again "
                 "without checking with the user first.")
    else:
        text += " Answer without it, or suggest trying again."
    return text


def _result_from(spec: ToolSpec, box: dict, duration_ms: int) -> ToolResult:
    if "error" in box:
        e = box["error"]
        return ToolResult(content=f"Error running {spec.name}: {e}", status="error", error=f"{type(e).__name__}: {e}",
                          duration_ms=duration_ms)
    text = _as_text(box.get("value"))
    shown, cut = truncate(spec, text)
    return ToolResult(content=shown, status="ok", duration_ms=duration_ms, output_chars=len(text), truncated=cut)


def run(spec: ToolSpec, tool, args: dict, config=None,
        on_late: Optional[Callable[[ToolResult], None]] = None) -> ToolResult:
    """Call `tool` with `args` under the spec's limits. Never raises.
    `on_late(result)` is called if the call finishes after the time limit."""
    started = time.monotonic()
    slots = _slots
    if not slots.acquire(timeout=spec.timeout_s):
        message = f"{spec.name} was not run: too many tool calls are still running."
        return ToolResult(content=message + " Try again in a moment.", status="timeout", error=message,
                          duration_ms=int((time.monotonic() - started) * 1000))
    box: dict = {}
    state = {"gave_up": False}
    lock = threading.Lock()
    ctx = contextvars.copy_context()

    def target():
        try:
            box["value"] = ctx.run(tool.invoke, args, config)
        except BaseException as e:  # reported as the call's error
            box["error"] = e
        finally:
            slots.release()
            with lock:
                late = state["gave_up"]
            if late and on_late is not None:
                try:
                    on_late(_result_from(spec, box, int((time.monotonic() - started) * 1000)))
                except Exception:
                    log.warning("Could not report the late result of %s", spec.name, exc_info=True)

    worker = threading.Thread(target=target, daemon=True, name=f"tool-{spec.name}")
    worker.start()
    worker.join(spec.timeout_s)
    duration_ms = int((time.monotonic() - started) * 1000)
    with lock:
        if worker.is_alive():
            state["gave_up"] = True
    if state["gave_up"]:
        text = _timeout_text(spec)
        return ToolResult(content=text, status="timeout",
                          error=f"Stopped waiting after {spec.timeout_s:g} s.", duration_ms=duration_ms)
    return _result_from(spec, box, duration_ms)


def record_run(spec: ToolSpec, result: Optional[ToolResult], *, source: str, decision: str, policy: str,
               thread_id: str = "", tool_call_id: str = "", args=None, late: bool = False) -> bool:
    """The audit event for a call (result None: it did not run). `late`: a
    follow-up row for a call that finished after its time limit."""
    error = result.error if result else None
    if late:
        error = "Finished after the time limit" + (f": {error}" if error else ".")
    return audit.record(
        tool_name=spec.name, source=source, decision=decision, policy=policy, risk=spec.risk,
        runs_in=spec.runs_in, thread_id=thread_id, tool_call_id=tool_call_id, args=args,
        status=result.status if result else None, error=error,
        duration_ms=result.duration_ms if result else None, output_chars=result.output_chars if result else None,
        truncated=result.truncated if result else False)


def late_recorder(spec: ToolSpec, **fields) -> Callable[[ToolResult], None]:
    """An `on_late` callback that writes the follow-up audit row."""
    return lambda result: record_run(spec, result, late=True, **fields)
