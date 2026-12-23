"""
The tool registry (DFX-75): one contract for every tool, and the rules for
which tools a request gets.

Every tool is described by a `ToolSpec` in `core/tools/specs.py`. A spec
points to the tool's function by name ("module:attribute") and loads it only
when asked, so importing the registry has no side effects (no model clients,
no database). Tools are not cached: the function is looked up each time, so
tests that swap modules keep working.

Which tools a request gets (`decide`):

    available (its availability rule passes, dev-only tools need ENV=dev)
    AND used where this request runs (chat / skill)
    AND the user's policy is not `never`             (tool_policy_backend)
    AND not switched off for this session
    AND (always on OR activated in this thread)      (dynamic activation)

Dynamic activation: a spec with `activates_on=("csv",)` is offered from the
model call after a CSV file was read in the thread (a tool reported reading
one, or one is attached), for the rest of that thread. The file types read
so far are kept in the graph state.
"""
import importlib
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

RISKS = ("read", "write", "destructive", "internal")
RUNS_IN = ("server", "runtime", "sandbox")
SOURCES = ("chat", "skill")
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_OUTPUT_TOKENS = 20_000


@dataclass(frozen=True)
class ToolContext:
    """What a tool-list decision depends on, for one request."""
    source: str = "chat"                                   # "chat" or "skill"
    thread_id: str = ""
    activated_file_types: frozenset = frozenset()          # e.g. {"csv"}
    session_disabled: frozenset = frozenset()              # tool names switched off for this session
    settings: Any = None                                   # core.settings.Settings; read when None

    def get_settings(self):
        if self.settings is None:
            from core.settings import get_settings
            return get_settings()
        return self.settings


@dataclass(frozen=True)
class ToolSpec:
    name: str
    label: str                                   # Tools & permissions page
    description: str                             # Tools & permissions page
    loader: str                                  # "module:attribute" of the LangChain tool
    category: str = "general"
    risk: str = "destructive"                    # read / write / destructive / internal
    runs_in: str = "server"                      # server / runtime / sandbox
    default_approval: Optional[str] = None       # auto / ask / never; None: from the risk
    prompt: str = ""                             # how the tool is described in the system prompt
    surfaces: frozenset = frozenset({"chat"})    # where it is offered: chat, skill
    availability: Optional[Callable[[ToolContext], Optional[str]]] = None  # None = available, else why not
    activates_on: tuple = ()                     # file types that switch it on, e.g. ("csv",)
    reports_file_types: Optional[Callable[[dict, str], Iterable[str]]] = None  # file types a call read
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    citation: Optional[str] = None               # e.g. "document", "web"
    dev_only: bool = False                       # offered only with ENV=dev

    def __post_init__(self):
        if self.risk not in RISKS:
            raise ValueError(f"{self.name}: risk must be one of {RISKS}")
        if self.runs_in not in RUNS_IN:
            raise ValueError(f"{self.name}: runs_in must be one of {RUNS_IN}")
        if not set(self.surfaces) <= set(SOURCES):
            raise ValueError(f"{self.name}: surfaces must be within {SOURCES}")
        if ":" not in self.loader:
            raise ValueError(f"{self.name}: loader must look like 'module:attribute'")

    @property
    def activation(self) -> str:
        """"always", or "on_file:csv" (several types: "on_file:csv,xlsx")."""
        return "on_file:" + ",".join(self.activates_on) if self.activates_on else "always"

    def load(self):
        """The LangChain tool, imported now (never at registry import)."""
        module, attr = self.loader.split(":", 1)
        return getattr(importlib.import_module(module), attr)

    def json_schema(self) -> dict:
        """The arguments schema the model sees."""
        return self.load().tool_call_schema.model_json_schema()

    def unavailable_reason(self, ctx: Optional[ToolContext] = None) -> Optional[str]:
        ctx = ctx or ToolContext()
        if self.dev_only and not ctx.get_settings().dev_tools_enabled:
            return "Only offered in development (ENV=dev)."
        if self.availability is not None:
            return self.availability(ctx)
        return None


@dataclass(frozen=True)
class ToolDecision:
    spec: ToolSpec
    active: bool
    reason: str
    policy: str


_lock = threading.RLock()  # re-entrant: loading specs.py registers under the same lock
_specs: dict[str, ToolSpec] = {}
_builtin_loaded = False


def _ensure_builtin() -> None:
    global _builtin_loaded
    if not _builtin_loaded:
        with _lock:
            if not _builtin_loaded:
                _builtin_loaded = True
                importlib.import_module("core.tools.specs")


def register(spec: ToolSpec, *, replace: bool = False) -> ToolSpec:
    with _lock:
        if spec.name in _specs and not replace:
            raise ValueError(f"Tool '{spec.name}' is already registered.")
        _specs[spec.name] = spec
    return spec


def unregister(name: str) -> None:
    """Remove a tool (tests)."""
    with _lock:
        _specs.pop(name, None)


def get(name: str) -> Optional[ToolSpec]:
    _ensure_builtin()
    return _specs.get(name)


def all_specs(*, include_dev: Optional[bool] = None) -> list[ToolSpec]:
    """Every registered tool, in registration order. Dev-only tools are left
    out unless ENV=dev (or include_dev=True)."""
    _ensure_builtin()
    if include_dev is None:
        from core.settings import get_settings
        include_dev = get_settings().dev_tools_enabled
    return [s for s in _specs.values() if include_dev or not s.dev_only]


def default_policy(spec: ToolSpec) -> str:
    if spec.default_approval:
        return spec.default_approval
    return {"read": "auto", "internal": "auto", "write": "ask", "destructive": "ask"}[spec.risk]


def decide(ctx: ToolContext, policies: Optional[dict[str, str]] = None) -> list[ToolDecision]:
    """For every tool: is it offered to this request, and why (or why not)."""
    policies = policies or {}
    out = []
    for spec in all_specs(include_dev=ctx.get_settings().dev_tools_enabled):
        policy = policies.get(spec.name, default_policy(spec))
        unavailable = spec.unavailable_reason(ctx)
        if unavailable:
            out.append(ToolDecision(spec, False, f"Unavailable: {unavailable}", policy))
        elif ctx.source not in spec.surfaces:
            where = " and ".join(sorted(spec.surfaces))
            out.append(ToolDecision(spec, False, f"Not used in {ctx.source} (only in {where}).", policy))
        elif policy == "never":
            out.append(ToolDecision(spec, False, "Turned off in Tools & permissions.", policy))
        elif spec.name in ctx.session_disabled:
            out.append(ToolDecision(spec, False, "Switched off for this conversation.", policy))
        elif spec.activates_on and not (set(spec.activates_on) & set(ctx.activated_file_types)):
            types = ", ".join(spec.activates_on)
            out.append(ToolDecision(spec, False, f"Appears after a {types} file is read in this conversation.",
                                    policy))
        elif spec.activates_on:
            hit = sorted(set(spec.activates_on) & set(ctx.activated_file_types))
            out.append(ToolDecision(spec, True, f"Activated: a {', '.join(hit)} file was read.", policy))
        else:
            out.append(ToolDecision(spec, True, "Always available.", policy))
    return out


def active_specs(ctx: ToolContext, policies: Optional[dict[str, str]] = None) -> list[ToolSpec]:
    return [d.spec for d in decide(ctx, policies) if d.active]


def file_types_read(spec: Optional[ToolSpec], args: dict, output: str) -> set[str]:
    """File types a finished call read, from the spec's reporter (lower-case,
    no dot). A reporter that fails reports nothing."""
    if spec is None or spec.reports_file_types is None:
        return set()
    try:
        return {t.lower().lstrip(".") for t in spec.reports_file_types(args or {}, output or "") if t}
    except Exception:
        return set()


def fallback_spec(name: str) -> ToolSpec:
    """A spec for a tool the registry doesn't know (treated as destructive)."""
    return ToolSpec(name=name, label=name, description="", loader="builtins:None", risk="destructive")
