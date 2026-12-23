"""
Who a request is for (DFX-15).

Every record and file belongs to a user in a workspace. Until sign-in exists
(DFX-58) every request runs as one default user. The API sets the context
for each request; backends read it with current(), so queries and storage
paths are always scoped without threading a parameter through every call.

ContextVars follow a request into FastAPI's thread pool and LangGraph's tool
threads, since both copy the context when they start work.
"""
import re
from contextvars import ContextVar
from dataclasses import dataclass

from core.settings import get_settings

DEFAULT_USER_ID = "default"
DEFAULT_WORKSPACE_ID = "default"
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class RequestContext:
    user_id: str = DEFAULT_USER_ID
    workspace_id: str = DEFAULT_WORKSPACE_ID

    def __post_init__(self):
        # Ids become folder names: letters, digits, "-" and "_" only.
        for value in (self.user_id, self.workspace_id):
            if not _ID_RE.match(value or ""):
                raise ValueError(f"Invalid user or workspace id: {value!r}")


DEFAULT = RequestContext()
_current: ContextVar[RequestContext] = ContextVar("request_context", default=DEFAULT)


def current() -> RequestContext:
    return _current.get()


def set_current(ctx: RequestContext):
    """Set the context; returns a token for reset()."""
    return _current.set(ctx)


def reset(token) -> None:
    _current.reset(token)


class use:
    """`with request_context.use(ctx): …` runs a block as that user."""

    def __init__(self, ctx: RequestContext):
        self.ctx = ctx

    def __enter__(self):
        self.token = _current.set(self.ctx)
        return self.ctx

    def __exit__(self, *exc):
        _current.reset(self.token)


def headers_allowed() -> bool:
    """Tests (and local multi-user checks) may pick the user with the
    X-User-Id / X-Workspace-Id headers. Off by default: until real sign-in
    exists, honouring them would let any caller act as anyone."""
    return get_settings().trust_context_headers
