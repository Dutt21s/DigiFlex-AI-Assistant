"""
Settings: the one place that reads environment variables (DFX-133).

`get_settings()` builds a fresh, read-only `Settings` from the environment
on every call. That is cheap, and it keeps tests that patch `os.environ`
working. Nothing happens on import: `.env` is loaded only when
`load_env_file()` is called (the API does that at start-up), and never
overrides variables already set.

Every variable, its default and how a bad value is treated:

| Variable | Default | Bad / empty value |
|---|---|---|
| OPENAI_API_KEY, GROQ_API_KEY | unset | — |
| DFX_ROUTER_MODEL | gpt-4.1-mini | empty → default |
| DFX_TITLE_MODEL | the router model | empty → default; writes chat titles (DFX-140) |
| NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD | unset | — |
| NEO4J_DATABASE | neo4j | empty → default |
| MAX_UPLOAD_MB (may be fractional) | 50 | non-number or ≤ 0 → default |
| MAX_OCR_PAGES | 50 | non-integer or ≤ 0 → default |
| OCR_TIMEOUT_S | 30 | non-integer or ≤ 0 → default |
| ATTACHMENT_INLINE_MAX_TOKENS | 15000 | non-integer or ≤ 0 → default |
| CONTEXT_HISTORY_MAX_TOKENS | unset (model-aware budget) | non-integer or ≤ 0 → unset |
| CONTEXT_TOOL_RESULT_MAX_TOKENS | unset (6000) | non-integer or ≤ 0 → unset |
| DFX_TRUST_CONTEXT_HEADERS | off | only "1" turns it on |
| WEB_FETCH_ALLOWED_DOMAINS | unset (any public site) | comma list; set → web_fetch opens only these domains and their subdomains (DFX-76) |
| WEB_FETCH_BLOCKED_DOMAINS | unset | comma list; web_fetch never opens these domains or their subdomains (DFX-76) |
| DFX_TIMEZONE | Asia/Kolkata | not an IANA zone name → default (DFX-79) |
| ENV | production | anything but "dev" is production; ENV=dev shows dev-only tools (DFX-75) |
"""
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional

DEFAULT_ROUTER_MODEL = "gpt-4.1-mini"
DEFAULT_NEO4J_DATABASE = "neo4j"
DEFAULT_MAX_UPLOAD_MB = 50.0
DEFAULT_MAX_OCR_PAGES = 50
DEFAULT_OCR_TIMEOUT_S = 30
DEFAULT_ATTACHMENT_INLINE_MAX_TOKENS = 15000
DEFAULT_TIMEZONE = "Asia/Kolkata"

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


@dataclass(frozen=True)
class Settings:
    openai_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    router_model: str = DEFAULT_ROUTER_MODEL
    title_model: str = DEFAULT_ROUTER_MODEL
    neo4j_uri: Optional[str] = None
    neo4j_username: Optional[str] = None
    neo4j_password: Optional[str] = None
    neo4j_database: str = DEFAULT_NEO4J_DATABASE
    max_upload_mb: float = DEFAULT_MAX_UPLOAD_MB
    max_ocr_pages: int = DEFAULT_MAX_OCR_PAGES
    ocr_timeout_s: int = DEFAULT_OCR_TIMEOUT_S
    attachment_inline_max_tokens: int = DEFAULT_ATTACHMENT_INLINE_MAX_TOKENS
    context_history_max_tokens: Optional[int] = None
    context_tool_result_max_tokens: Optional[int] = None
    trust_context_headers: bool = False
    timezone: str = DEFAULT_TIMEZONE
    web_fetch_allowed_domains: tuple = ()
    web_fetch_blocked_domains: tuple = ()
    env: str = "production"

    @property
    def dev_tools_enabled(self) -> bool:
        """Dev-only tools (e.g. echo) are offered only with ENV=dev (DFX-75)."""
        return self.env == "dev"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def neo4j_configured(self) -> bool:
        return bool(self.neo4j_uri and self.neo4j_username and self.neo4j_password)


def _text(env: Mapping[str, str], name: str) -> Optional[str]:
    value = env.get(name)
    return value if value else None


def _positive_int(env: Mapping[str, str], name: str) -> Optional[int]:
    raw = (env.get(name) or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _positive_float(env: Mapping[str, str], name: str) -> Optional[float]:
    raw = (env.get(name) or "").strip()
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _domains(env: Mapping[str, str], name: str) -> tuple:
    """A comma-separated domain list, lower-case, without "*." or dots at
    the ends; empty entries dropped (DFX-76)."""
    out = []
    for part in (env.get(name) or "").split(","):
        d = part.strip().lower()
        if d.startswith("*."):
            d = d[2:]
        d = d.strip(".")
        if d and d not in out:
            out.append(d)
    return tuple(out)


@lru_cache(maxsize=1)
def known_zones() -> frozenset:
    """Every IANA zone name the zone database has, in its own spelling.
    Read on first use, never at import (DFX-79)."""
    from zoneinfo import available_timezones

    return frozenset(available_timezones())


def _timezone(env: Mapping[str, str], name: str) -> Optional[str]:
    """An IANA zone name the zone database knows, spelled exactly (DFX-79),
    else None."""
    raw = (env.get(name) or "").strip()
    return raw if raw in known_zones() else None


def get_settings(env: Optional[Mapping[str, str]] = None) -> Settings:
    """Settings from `env` (default: the process environment, read now)."""
    env = os.environ if env is None else env
    return Settings(
        openai_api_key=_text(env, "OPENAI_API_KEY"),
        groq_api_key=_text(env, "GROQ_API_KEY"),
        router_model=_text(env, "DFX_ROUTER_MODEL") or DEFAULT_ROUTER_MODEL,
        title_model=(_text(env, "DFX_TITLE_MODEL") or _text(env, "DFX_ROUTER_MODEL") or DEFAULT_ROUTER_MODEL),
        neo4j_uri=_text(env, "NEO4J_URI"),
        neo4j_username=_text(env, "NEO4J_USERNAME"),
        neo4j_password=_text(env, "NEO4J_PASSWORD"),
        neo4j_database=_text(env, "NEO4J_DATABASE") or DEFAULT_NEO4J_DATABASE,
        max_upload_mb=_positive_float(env, "MAX_UPLOAD_MB") or DEFAULT_MAX_UPLOAD_MB,
        max_ocr_pages=_positive_int(env, "MAX_OCR_PAGES") or DEFAULT_MAX_OCR_PAGES,
        ocr_timeout_s=_positive_int(env, "OCR_TIMEOUT_S") or DEFAULT_OCR_TIMEOUT_S,
        attachment_inline_max_tokens=(_positive_int(env, "ATTACHMENT_INLINE_MAX_TOKENS")
                                      or DEFAULT_ATTACHMENT_INLINE_MAX_TOKENS),
        context_history_max_tokens=_positive_int(env, "CONTEXT_HISTORY_MAX_TOKENS"),
        context_tool_result_max_tokens=_positive_int(env, "CONTEXT_TOOL_RESULT_MAX_TOKENS"),
        trust_context_headers=(env.get("DFX_TRUST_CONTEXT_HEADERS") or "").strip() == "1",
        timezone=_timezone(env, "DFX_TIMEZONE") or DEFAULT_TIMEZONE,
        web_fetch_allowed_domains=_domains(env, "WEB_FETCH_ALLOWED_DOMAINS"),
        web_fetch_blocked_domains=_domains(env, "WEB_FETCH_BLOCKED_DOMAINS"),
        env=(env.get("ENV") or "").strip().lower() or "production",
    )


def load_env_file(path: Optional[Path] = None) -> bool:
    """Load `.env` from the repo root into the environment, without
    overriding variables that are already set. Returns whether a file was
    loaded. Call it once at start-up, never at import."""
    from dotenv import load_dotenv

    return load_dotenv(path or ENV_FILE, override=False)
