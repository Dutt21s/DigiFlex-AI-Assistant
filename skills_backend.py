"""
Agent Skills Framework — backend.

Skills are a distinct platform capability — semantically auto-routed,
explicitly invocable via #slug, backed by a
SKILL.md file per skill (the canonical, editable source of truth), with
SQLite used only as an index/cache of metadata, permissions and version
history.

Storage layout:

    skills/
      platform/<slug>/SKILL.md          # pre-built, seeded on first import
      users/default/<slug>/SKILL.md     # user-created (single implicit
                                         # user until real auth exists)

Each skill's live SKILL.md is its current DRAFT content (editable any
time). Publishing snapshots that content into an immutable `skill_versions`
row and bumps `skills.current_version` — a skill that's mid-execution
always runs off the snapshot captured at publish time, never off a draft
edit made after routing already happened.
"""
import logging
import os
import re
import json
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Literal, NamedTuple, Optional

import numpy as np
import yaml
from pydantic import BaseModel, Field, ValidationError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from shared_backend import llm, embeddings, load_attachment_text, space_file_names
import attachments
import context_backend
import tool_policy_backend
from core.tools import registry, runner, todo, web_fetch
from core import dates, model_text
import db
import request_context

SKILLS_DB_PATH = "chatbot.db"
SKILLS_ROOT = "skills"
PLATFORM_DIR = os.path.join(SKILLS_ROOT, "platform")
USER_OWNER = "default"  # owner of platform skills (the default user, DFX-15)
USERS_DIR = os.path.join(SKILLS_ROOT, "users", USER_OWNER)  # default user's skills, as before DFX-15

os.makedirs(PLATFORM_DIR, exist_ok=True)
os.makedirs(USERS_DIR, exist_ok=True)


def _users_dir() -> str:
    """Where the current user's skills live: skills/users/default for the
    default user (unchanged), skills/users/{workspace}/{user} for others."""
    ctx = request_context.current()
    if ctx == request_context.DEFAULT:
        return USERS_DIR
    return os.path.join(SKILLS_ROOT, "users", ctx.workspace_id, ctx.user_id)

# The only tools a skill may ever be granted — never arbitrary code, never
# a tool outside the tool registry (core/tools/specs.py, DFX-75): the ones
# whose spec is offered to skills. generate_file is a write tool, so a skill
# only gets it with "Always allow" (DFX-26).
AVAILABLE_TOOLS = {s.name: s.load() for s in registry.all_specs(include_dev=True) if "skill" in s.surfaces}

MAX_SKILL_STEPS = 6
# Reasoning steps (DFX-115): how much of each tool argument a step shows.
STEP_ARG_CHARS = 40
STEP_SUMMARY_CHARS = 140
# Sent when a skill is still calling tools after MAX_SKILL_STEPS (DFX-111).
FINAL_ANSWER_PROMPT = (
    "You have used all the tool calls available for this request. Do not ask for more. "
    "Write your final answer now from the results above, following your instructions. "
    "If something could not be confirmed, say so briefly."
)
SKILL_MATCH_THRESHOLD = 0.45  # cosine similarity floor for an automatic match
EXPLICIT_TAG_RE = re.compile(r"#([a-z0-9][a-z0-9\-]*)")
FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.DOTALL)


# ========== DB ==========

def _get_conn():
    # Tables are created by db.py's migrations (DFX-15).
    return db.connect()


def _owner() -> tuple[str, str]:
    ctx = request_context.current()
    return ctx.workspace_id, ctx.user_id


# Platform skills are shared; a user's own skills are theirs (DFX-15).
VISIBLE = "(source = 'platform' OR (workspace_id = ? AND user_id = ?))"
OWNED = "(workspace_id = ? AND user_id = ?)"


# ========== Frontmatter model ==========

class SkillFrontmatter(BaseModel):
    id: str
    name: str
    description: str
    category: str
    status: Literal["draft", "published", "disabled"] = "draft"
    source: Literal["platform", "user"] = "user"
    owner: str = USER_OWNER
    visibility: Literal["public", "private"] = "public"
    version: int = 0
    tools: List[str] = Field(default_factory=list)
    knowledge_sources: List[str] = Field(default_factory=list)
    example_prompts: List[str] = Field(default_factory=list)
    input_requirements: str = ""
    output_format: str = ""

    def validate_tools(self):
        unknown = [t for t in self.tools if t not in AVAILABLE_TOOLS]
        if unknown:
            raise ValueError(f"Unknown tool(s) requested: {', '.join(unknown)}")


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or f"skill-{uuid.uuid4().hex[:8]}"


def _unique_slug(name: str) -> str:
    base = _slugify(name)
    conn = _get_conn()
    existing = {r[0] for r in conn.execute("SELECT id FROM skills").fetchall()}
    conn.close()
    slug = base
    n = 2
    while slug in existing:
        slug = f"{base}-{n}"
        n += 1
    return slug


def split_frontmatter(raw_md: str) -> tuple[dict, str]:
    m = FRONTMATTER_RE.match(raw_md)
    if not m:
        raise ValueError("SKILL.md must start with a YAML frontmatter block (--- ... ---).")
    meta = yaml.safe_load(m.group(1)) or {}
    body = m.group(2).strip()
    return meta, body


def compose_skill_md(meta: dict, body: str) -> str:
    frontmatter = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{frontmatter}\n---\n\n{body}\n"


def _folder_for(source: str, slug: str) -> str:
    return os.path.join(PLATFORM_DIR, slug) if source == "platform" else os.path.join(_users_dir(), slug)


def _file_path_for(source: str, slug: str) -> str:
    return os.path.join(_folder_for(source, slug), "SKILL.md")


# ========== CRUD ==========

def create_skill(
    name: str,
    description: str,
    category: str,
    instructions: str,
    tools: Optional[List[str]] = None,
    knowledge_sources: Optional[List[str]] = None,
    example_prompts: Optional[List[str]] = None,
    input_requirements: str = "",
    output_format: str = "",
) -> dict:
    if not name.strip():
        raise ValueError("Skill name is required.")

    slug = _unique_slug(name)
    tools = tools or []
    unknown = [t for t in tools if t not in AVAILABLE_TOOLS]
    if unknown:
        raise ValueError(f"Unknown tool(s): {', '.join(unknown)}")

    now = datetime.now(timezone.utc).isoformat()
    meta = {
        "id": slug,
        "name": name,
        "description": description,
        "category": category,
        "status": "draft",
        "source": "user",
        "owner": request_context.current().user_id,
        "visibility": "public",
        "version": 0,
        "tools": tools,
        "knowledge_sources": knowledge_sources or [],
        "example_prompts": example_prompts or [],
        "input_requirements": input_requirements,
        "output_format": output_format,
    }
    raw_md = compose_skill_md(meta, instructions or "Describe what this skill should do.")

    folder = _folder_for("user", slug)
    os.makedirs(folder, exist_ok=True)
    file_path = _file_path_for("user", slug)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(raw_md)

    conn = _get_conn()
    conn.execute(
        "INSERT INTO skills (id, name, description, category, status, source, owner, visibility, "
        "file_path, current_version, created_at, updated_at, workspace_id, user_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (slug, name, description, category, "draft", "user", request_context.current().user_id, "public",
         file_path, 0, now, now, *_owner()),
    )
    conn.commit()
    conn.close()
    _sync_permissions_and_sources(slug, tools, knowledge_sources or [])
    return get_skill(slug)


def _sync_permissions_and_sources(skill_id: str, tools: List[str], knowledge_sources: List[str]):
    conn = _get_conn()
    conn.execute("DELETE FROM skill_tool_permissions WHERE skill_id = ?", (skill_id,))
    conn.executemany(
        "INSERT INTO skill_tool_permissions (skill_id, tool_name, workspace_id, user_id) VALUES (?, ?, ?, ?)",
        [(skill_id, t, *_owner()) for t in tools],
    )
    conn.execute("DELETE FROM skill_knowledge_sources WHERE skill_id = ?", (skill_id,))
    conn.executemany(
        "INSERT INTO skill_knowledge_sources (skill_id, filename, workspace_id, user_id) VALUES (?, ?, ?, ?)",
        [(skill_id, f, *_owner()) for f in knowledge_sources],
    )
    conn.commit()
    conn.close()


def update_skill_content(skill_id: str, raw_markdown: str) -> dict:
    """Overwrites the live (draft) SKILL.md. Does NOT bump the published
    version — call publish_skill() for that. Lets the editor save a draft
    at any time without affecting what's currently live in chat."""
    row = _get_skill_row(skill_id, for_change=True)
    if row is None:
        raise ValueError(f"No skill '{skill_id}' found.")
    if row["source"] == "platform":
        # Platform skills CAN be edited (per spec, by an authorized admin —
        # this single-user prototype has no roles yet, so it's allowed, but
        # flagged here for when real auth lands).
        pass

    meta, body = split_frontmatter(raw_markdown)
    meta["id"] = skill_id  # id is immutable once created
    fm = SkillFrontmatter(**meta)  # structural validation (lenient: status may be "draft")

    with open(row["file_path"], "w", encoding="utf-8") as f:
        f.write(compose_skill_md(meta, body))

    conn = _get_conn()
    conn.execute(
        "UPDATE skills SET name=?, description=?, category=?, visibility=?, updated_at=? WHERE id=?",
        (fm.name, fm.description, fm.category, fm.visibility, datetime.now(timezone.utc).isoformat(), skill_id),
    )
    conn.commit()
    conn.close()
    _sync_permissions_and_sources(skill_id, fm.tools, fm.knowledge_sources)
    return get_skill(skill_id)


def publish_skill(skill_id: str) -> dict:
    row = _get_skill_row(skill_id, for_change=True)
    if row is None:
        raise ValueError(f"No skill '{skill_id}' found.")

    with open(row["file_path"], "r", encoding="utf-8") as f:
        raw_md = f.read()
    meta, body = split_frontmatter(raw_md)
    meta["id"] = skill_id
    meta["status"] = "published"
    meta["source"] = row["source"]

    fm = SkillFrontmatter(**meta)  # required-field validation
    fm.validate_tools()
    if not fm.description.strip():
        raise ValueError("A skill needs a description before it can be published.")
    if not body.strip():
        raise ValueError("A skill needs instructions before it can be published.")

    new_version = row["current_version"] + 1
    meta["version"] = new_version
    final_raw = compose_skill_md(meta, body)
    now = datetime.now(timezone.utc).isoformat()

    with open(row["file_path"], "w", encoding="utf-8") as f:
        f.write(final_raw)

    conn = _get_conn()
    conn.execute(
        "INSERT INTO skill_versions (skill_id, version_number, content, published_at, workspace_id, user_id) VALUES (?,?,?,?,?,?)",
        (skill_id, new_version, final_raw, now, *_owner()),
    )
    conn.execute(
        "UPDATE skills SET status='published', current_version=?, updated_at=? WHERE id=?",
        (new_version, now, skill_id),
    )
    conn.commit()
    conn.close()
    _sync_permissions_and_sources(skill_id, fm.tools, fm.knowledge_sources)
    rebuild_skills_index()
    return get_skill(skill_id)


def _set_status(skill_id: str, status: str) -> dict:
    row = _get_skill_row(skill_id, for_change=True)
    if row is None:
        raise ValueError(f"No skill '{skill_id}' found.")
    with open(row["file_path"], "r", encoding="utf-8") as f:
        raw_md = f.read()
    meta, body = split_frontmatter(raw_md)
    meta["status"] = status
    with open(row["file_path"], "w", encoding="utf-8") as f:
        f.write(compose_skill_md(meta, body))
    conn = _get_conn()
    conn.execute(
        "UPDATE skills SET status=?, updated_at=? WHERE id=?",
        (status, datetime.now(timezone.utc).isoformat(), skill_id),
    )
    conn.commit()
    conn.close()
    rebuild_skills_index()
    return get_skill(skill_id)


def disable_skill(skill_id: str) -> dict:
    return _set_status(skill_id, "disabled")


def enable_skill(skill_id: str) -> dict:
    """Re-enables a disabled skill back to published (it must have been
    published at least once — i.e. have a version > 0)."""
    row = _get_skill_row(skill_id, for_change=True)
    if row is None:
        raise ValueError(f"No skill '{skill_id}' found.")
    if row["current_version"] == 0:
        raise ValueError("This skill has never been published — publish it instead of enabling it.")
    return _set_status(skill_id, "published")


def rollback_skill(skill_id: str, version_number: int) -> dict:
    row = _get_skill_row(skill_id, for_change=True)
    if row is None:
        raise ValueError(f"No skill '{skill_id}' found.")
    conn = _get_conn()
    version_row = conn.execute(
        "SELECT content FROM skill_versions WHERE skill_id = ? AND version_number = ?",
        (skill_id, version_number),
    ).fetchone()
    if version_row is None:
        conn.close()
        raise ValueError(f"No version {version_number} found for skill '{skill_id}'.")
    content = version_row[0]
    with open(row["file_path"], "w", encoding="utf-8") as f:
        f.write(content)
    meta, _body = split_frontmatter(content)
    fm = SkillFrontmatter(**meta)
    conn.execute(
        "UPDATE skills SET current_version=?, status='published', name=?, description=?, "
        "category=?, updated_at=? WHERE id=?",
        (version_number, fm.name, fm.description, fm.category, datetime.now(timezone.utc).isoformat(), skill_id),
    )
    conn.commit()
    conn.close()
    _sync_permissions_and_sources(skill_id, fm.tools, fm.knowledge_sources)
    rebuild_skills_index()
    return get_skill(skill_id)


def delete_skill(skill_id: str):
    row = _get_skill_row(skill_id, for_change=True)
    if row is None:
        return
    if row["source"] == "platform":
        raise PermissionError("Platform skills can't be deleted — disable it instead.")
    conn = _get_conn()
    conn.execute("DELETE FROM skills WHERE id = ?", (skill_id,))
    conn.execute("DELETE FROM skill_versions WHERE skill_id = ?", (skill_id,))
    conn.execute("DELETE FROM skill_tool_permissions WHERE skill_id = ?", (skill_id,))
    conn.execute("DELETE FROM skill_knowledge_sources WHERE skill_id = ?", (skill_id,))
    conn.commit()
    conn.close()
    folder = os.path.dirname(row["file_path"])
    if os.path.exists(folder):
        shutil.rmtree(folder)
    rebuild_skills_index()


# ========== Reads ==========

def _get_skill_row(skill_id: str, for_change: bool = False) -> Optional[dict]:
    """The skill if the current user can see it (platform or theirs); with
    for_change, only if they own it (platform skills belong to the default
    user)."""
    conn = _get_conn()
    row = conn.execute(
        "SELECT id, name, description, category, status, source, owner, visibility, "
        f"file_path, current_version, created_at, updated_at FROM skills WHERE id = ? AND {OWNED if for_change else VISIBLE}",
        (skill_id, *_owner()),
    ).fetchone()
    conn.close()
    if row is None:
        return None
    cols = ["id", "name", "description", "category", "status", "source", "owner", "visibility",
            "file_path", "current_version", "created_at", "updated_at"]
    return dict(zip(cols, row))


def list_skills(category: Optional[str] = None, status: Optional[str] = None, source: Optional[str] = None) -> list[dict]:
    query = (
        "SELECT id, name, description, category, status, source, owner, visibility, "
        f"current_version, created_at, updated_at FROM skills WHERE {VISIBLE}"
    )
    params: list = [*_owner()]
    if category:
        query += " AND category = ?"
        params.append(category)
    if status:
        query += " AND status = ?"
        params.append(status)
    if source:
        query += " AND source = ?"
        params.append(source)
    query += " ORDER BY updated_at DESC"

    conn = _get_conn()
    rows = conn.execute(query, params).fetchall()
    conn.close()
    cols = ["id", "name", "description", "category", "status", "source", "owner", "visibility",
            "current_version", "created_at", "updated_at"]
    return [dict(zip(cols, r)) for r in rows]


def get_skill(skill_id: str) -> Optional[dict]:
    row = _get_skill_row(skill_id)
    if row is None:
        return None
    with open(row["file_path"], "r", encoding="utf-8") as f:
        content = f.read()
    try:
        meta, body = split_frontmatter(content)
    except Exception:
        meta, body = {}, content

    conn = _get_conn()
    tools = [r[0] for r in conn.execute(
        "SELECT tool_name FROM skill_tool_permissions WHERE skill_id = ?", (skill_id,)
    ).fetchall()]
    knowledge_sources = [r[0] for r in conn.execute(
        "SELECT filename FROM skill_knowledge_sources WHERE skill_id = ?", (skill_id,)
    ).fetchall()]
    versions = conn.execute(
        "SELECT version_number, published_at FROM skill_versions WHERE skill_id = ? ORDER BY version_number DESC",
        (skill_id,),
    ).fetchall()
    conn.close()

    row["content"] = content
    row["body"] = body
    row["tools"] = tools
    row["knowledge_sources"] = knowledge_sources
    row["example_prompts"] = meta.get("example_prompts", [])
    row["input_requirements"] = meta.get("input_requirements", "")
    row["output_format"] = meta.get("output_format", "")
    row["versions"] = [{"version_number": v[0], "published_at": v[1]} for v in versions]
    return row


def get_skill_executions(skill_id: str, limit: int = 20) -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT id, skill_version, thread_id, matched_confidence, trigger_type, status, "
        f"error_message, started_at, finished_at FROM skill_executions WHERE skill_id = ? AND {OWNED} "
        "ORDER BY started_at DESC LIMIT ?",
        (skill_id, *_owner(), limit),
    ).fetchall()
    conn.close()
    cols = ["id", "skill_version", "thread_id", "matched_confidence", "trigger_type", "status",
            "error_message", "started_at", "finished_at"]
    return [dict(zip(cols, r)) for r in rows]


def _log_execution(skill_id: str, skill_version: int, thread_id: str, confidence: Optional[float],
                    trigger: str, status: str, error_message: str, started_at: str):
    conn = _get_conn()
    conn.execute(
        "INSERT INTO skill_executions (skill_id, skill_version, thread_id, matched_confidence, "
        "trigger_type, status, error_message, started_at, finished_at, workspace_id, user_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (skill_id, skill_version, thread_id, confidence, trigger, status, error_message,
         started_at, datetime.now(timezone.utc).isoformat(), *_owner()),
    )
    conn.commit()
    conn.close()


# ========== Skill search: keyword + semantic (DFX-41) ==========
#
# Two indexes of every published skill, built from its PUBLISHED version
# (what actually runs), not the live draft:
#   * _skills_index: one embedding per skill, kept in memory;
#   * skill_search:  an FTS5 table (BM25) in the database.
# Both are rebuilt whenever a skill is published, disabled, enabled, rolled
# back or deleted, and at start-up. hybrid_search() merges the two rankings
# with reciprocal rank fusion; skill_routing.py decides from its top 5.

RRF_K = 60  # reciprocal rank fusion constant (the usual value)
# bm25() column weights: skill_id (unindexed), name, description, prompts, body
BM25_WEIGHTS = (0.0, 4.0, 2.5, 1.5, 1.0)
_STOPWORDS = frozenset("""
a an and are as at be but by can could do does for from had has have how i if in into is it its
me my of on or our please so that the their them then there these this to us was we what when
where which who why will with would you your about some any all just also more need want like
make get give tell show help let lets i'm i'd it's
""".split())
_WORD = re.compile(r"\w+", re.UNICODE)


class SkillDoc(NamedTuple):
    skill_id: str
    name: str
    description: str
    prompts: str
    body: str
    input_requirements: str
    owner: Optional[tuple[str, str]]  # None for platform skills
    vector: np.ndarray


# The published skills of every user; search keeps the current user's.
_skills_index: list[SkillDoc] = []


def _embed_text(text: str) -> np.ndarray:
    vec = np.array(embeddings.embed_query(text), dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def _published_docs() -> list[tuple]:
    """(id, source, workspace, user, published content) of every published skill."""
    conn = _get_conn()
    rows = conn.execute(
        "SELECT s.id, s.source, s.workspace_id, s.user_id, v.content FROM skills s "
        "JOIN skill_versions v ON v.skill_id = s.id AND v.version_number = s.current_version "
        "WHERE s.status = 'published'"
    ).fetchall()
    conn.close()
    return rows


def rebuild_skills_index():
    """Rebuild both search indexes from the published skills."""
    global _skills_index
    docs: list[SkillDoc] = []
    for skill_id, source, workspace_id, user_id, content in _published_docs():
        try:
            meta, body = split_frontmatter(content)
        except Exception:
            meta, body = {}, content or ""
        name = str(meta.get("name") or skill_id)
        description = str(meta.get("description") or "")
        prompts = " | ".join(str(p) for p in (meta.get("example_prompts") or []))
        requirements = str(meta.get("input_requirements") or "")
        # The model reads at most ~256 tokens: lead with what the skill is for.
        semantic_text = ". ".join(p for p in (name, description, prompts, requirements, body[:600]) if p)
        owner = None if source == "platform" else (workspace_id, user_id)
        docs.append(SkillDoc(skill_id, name, description, prompts, body, requirements, owner,
                             _embed_text(semantic_text)))
    conn = _get_conn()
    conn.execute("DELETE FROM skill_search")
    conn.executemany(
        "INSERT INTO skill_search (skill_id, name, description, prompts, body) VALUES (?, ?, ?, ?, ?)",
        [(d.skill_id, d.name, d.description, d.prompts, d.body) for d in docs],
    )
    conn.commit()
    conn.close()
    _skills_index = docs


def _visible_docs() -> list[SkillDoc]:
    me = _owner()
    return [d for d in _skills_index if d.owner is None or d.owner == me]


def _keyword_query(text: str) -> Optional[str]:
    """An FTS5 query: any of the meaningful words, each also as a prefix."""
    words = []
    for w in _WORD.findall(text.lower()):
        if w in _STOPWORDS or len(w) < 3 or w in words:
            continue
        words.append(w)
    if not words:
        return None
    return " OR ".join(f'"{w}"*' for w in words[:24])


def keyword_ranking(text: str) -> list[tuple[str, float]]:
    """Visible published skills matching words of `text`, best first, with
    a positive BM25 score (higher is better)."""
    query = _keyword_query(text)
    if not query:
        return []
    conn = _get_conn()
    rows = conn.execute(
        f"SELECT f.skill_id, -bm25(skill_search, {', '.join(map(str, BM25_WEIGHTS))}) AS score "
        "FROM skill_search f JOIN skills s ON s.id = f.skill_id "
        "WHERE skill_search MATCH ? AND s.status = 'published' "
        "AND (s.source = 'platform' OR (s.workspace_id = ? AND s.user_id = ?)) "
        "ORDER BY score DESC",
        (query, *_owner()),
    ).fetchall()
    conn.close()
    return [(r[0], float(r[1])) for r in rows]


def semantic_ranking(text: str) -> list[tuple[str, float]]:
    """Every visible published skill by cosine similarity to `text`."""
    docs = _visible_docs()
    if not docs or not text.strip():
        return []
    q = _embed_text(text)
    scored = [(d.skill_id, float(np.dot(q, d.vector))) for d in docs]
    return sorted(scored, key=lambda x: x[1], reverse=True)


def hybrid_search(query_text: str, limit: int = 5) -> list[dict]:
    """The top `limit` skills for `query_text` by reciprocal rank fusion of
    the keyword and semantic rankings. Each candidate carries both scores
    and ranks, so routing decisions can be explained and logged."""
    docs = {d.skill_id: d for d in _visible_docs()}
    keyword = keyword_ranking(query_text)
    semantic = semantic_ranking(query_text)
    fused: dict[str, dict] = {}
    for kind, ranking in (("keyword", keyword), ("semantic", semantic)):
        for rank, (skill_id, score) in enumerate(ranking, start=1):
            if skill_id not in docs:
                continue
            c = fused.setdefault(skill_id, {"skill_id": skill_id, "keyword_score": None, "keyword_rank": None,
                                            "semantic_score": None, "semantic_rank": None, "fused": 0.0})
            c[f"{kind}_score"] = round(score, 4)
            c[f"{kind}_rank"] = rank
            c["fused"] += 1.0 / (RRF_K + rank)
    out = sorted(fused.values(), key=lambda c: c["fused"], reverse=True)[:limit]
    for c in out:
        d = docs[c["skill_id"]]
        c["fused"] = round(c["fused"], 5)
        c.update(name=d.name, description=d.description, input_requirements=d.input_requirements,
                 example_prompts=d.prompts)
    return out


def explicit_skill(user_text: str) -> Optional[str]:
    """The skill named with #slug in the message, if the user can run it."""
    for slug in EXPLICIT_TAG_RE.findall((user_text or "").lower()):
        row = _get_skill_row(slug)
        if row and row["status"] == "published":
            return slug
    return None


def is_runnable(skill_id: Optional[str]) -> bool:
    """True when the current user can run this skill now (visible, published)."""
    if not skill_id:
        return False
    row = _get_skill_row(skill_id)
    return bool(row and row["status"] == "published")


def match_skill(user_text: str) -> Optional[tuple[str, float, str]]:
    """The pre-DFX-41 router, kept as the fallback when the routing model
    can't be reached: #slug, else the closest skill by embedding if its
    similarity is at least SKILL_MATCH_THRESHOLD."""
    if not user_text or not user_text.strip():
        return None
    slug = explicit_skill(user_text)
    if slug:
        return (slug, 1.0, "explicit")
    ranking = semantic_ranking(user_text)
    if ranking and ranking[0][1] >= SKILL_MATCH_THRESHOLD:
        return (ranking[0][0], ranking[0][1], "semantic")
    return None


# ========== Execution engine ==========

def step_summary(args) -> str:
    """A short, one-line view of a tool call's arguments for a reasoning
    step, e.g. "operation: groupby_sum, column: SALES, group_by: YEAR_ID".
    Long values (a generated file's content) are cut, never shown in full."""
    if not isinstance(args, dict):
        args = {"input": args}
    parts = []
    for key, value in args.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        text = " ".join(str(text).split())
        if len(text) > STEP_ARG_CHARS:
            text = text[:STEP_ARG_CHARS - 1] + "…"
        parts.append(f"{key}: {text}")
    summary = ", ".join(parts)
    return summary if len(summary) <= STEP_SUMMARY_CHARS else summary[:STEP_SUMMARY_CHARS - 1] + "…"


def can_create_files(skill_id: Optional[str]) -> bool:
    """Whether a skill can create a file right now (DFX-145): its published
    version lists generate_file, and "Create files" may run without asking.
    Skills can't show an approval card, so with "Ask first" they hold the
    tool back, and a file request is better answered by chat."""
    if not skill_id:
        return False
    row = _get_skill_row(skill_id)  # only skills this user can see
    if row is None or not row["current_version"] or row["status"] != "published":
        return False
    conn = _get_conn()
    try:
        version = conn.execute("SELECT content FROM skill_versions WHERE skill_id = ? AND version_number = ?",
                               (skill_id, row["current_version"])).fetchone()
    finally:
        conn.close()
    if version is None:
        return False
    meta, _body = split_frontmatter(version[0])
    if FILE_TOOL not in (meta.get("tools") or []):
        return False
    # The same rules execute_skill applies: the registry offers it to skills
    # here, and it may run without asking.
    policies = tool_policy_backend.get_policies()
    offered = {s.name for s in registry.active_specs(registry.ToolContext(source="skill"), policies)}
    return FILE_TOOL in offered and policies.get(FILE_TOOL, tool_policy_backend.default_policy(FILE_TOOL)) == "auto"


def execute_skill(skill_id: str, user_input: str, thread_id: str = "",
                  history: Optional[list] = None, attached_files: Optional[list[dict]] = None,
                  message_attachments: Optional[list[dict]] = None,
                  on_step: Optional[Callable[[dict], None]] = None,
                  todos: Optional[list] = None,
                  on_todos: Optional[Callable[[list], None]] = None,
                  on_retract: Optional[Callable[[], None]] = None) -> dict:
    """Runs a skill in isolation: loads its current PUBLISHED version
    (never a draft edit made after routing happened), binds only its
    permitted tools, runs a bounded tool loop, and logs the execution.

    Attached files (DFX-105) reach a skill the way they reach chat:
    `message_attachments` (the latest message's files) are inlined into the
    user's message when small, or named for retrieval when large;
    `attached_files` (every file attached in the thread) are named in the
    system prompt and are what retrieve_documents searches. A skill that
    wasn't granted retrieve_documents gets it for the attached files only.
    `on_step` (DFX-115) is called as each tool call starts and ends, with
    {"skill_id", "tool_call_id", "index", "tool", "summary", "status"}:
    status "running", then "done" / "error", or "blocked" for a tool the
    skill may not use. A failing callback never stops the skill.
    Returns {content, skill_name, success, error}."""
    started_at = datetime.now(timezone.utc).isoformat()
    step_index = 0

    def report(tool_call: dict, index: int, status: str):
        if on_step is None:
            return
        try:
            on_step({"skill_id": skill_id, "tool_call_id": tool_call.get("id", ""), "index": index,
                     "tool": tool_call.get("name", ""), "summary": step_summary(tool_call.get("args", {})),
                     "status": status})
        except Exception:
            logging.getLogger(__name__).warning("Could not report a skill step", exc_info=True)

    row = _get_skill_row(skill_id)
    if row is None or row["status"] != "published" or row["current_version"] == 0:
        return {"content": f"Skill '{skill_id}' isn't published.", "skill_name": skill_id,
                "success": False, "error": "not_published"}

    conn = _get_conn()
    version_row = conn.execute(
        "SELECT content FROM skill_versions WHERE skill_id = ? AND version_number = ?",
        (skill_id, row["current_version"]),
    ).fetchone()
    conn.close()
    if version_row is None:
        return {"content": "Internal error: published version not found.", "skill_name": row["name"],
                "success": False, "error": "version_missing"}

    try:
        meta, body = split_frontmatter(version_row[0])
        tool_names = list(meta.get("tools", []))
        knowledge_sources = meta.get("knowledge_sources", [])
        attached_files = attached_files or []
        if attached_files and "retrieve_documents" not in tool_names:
            tool_names.append("retrieve_documents")  # limited to the attached files below
        # A skill's tool loop can't pause for approval, so it only gets tools
        # the user lets run without asking (Tools & permissions): `ask` and
        # `never` tools are withheld even if the skill was granted them (DFX-26).
        # The registry's rules first (availability, dev-only, activation;
        # DFX-75), then only tools that may run without asking.
        skill_ctx = registry.ToolContext(
            source="skill", thread_id=thread_id,
            activated_file_types=frozenset(f["filename"].rsplit(".", 1)[1].lower() for f in attached_files
                                           if "." in f.get("filename", "")))
        offered = {s.name for s in registry.active_specs(skill_ctx, tool_policy_backend.get_policies())}
        dropped = [t for t in tool_names if t in AVAILABLE_TOOLS and t not in offered]
        if dropped:
            logging.getLogger(__name__).info("Skill %s: tools not offered here: %s", skill_id, ", ".join(dropped))
        bound_tools, held_tools = tool_policy_backend.auto_tools(
            [AVAILABLE_TOOLS[t] for t in tool_names if t in AVAILABLE_TOOLS and t in offered]
        )
        # The checklist never waits for approval (DFX-77), so it's never "held".
        held_tools = [t for t in held_tools if t in offered and t not in todo.TOOL_NAMES]
        # The checklist (DFX-77) comes with every skill, outside its tool list:
        # applied in this loop, saved to the chat, shown live in the panel.
        checklist = [AVAILABLE_TOOLS[n] for n in todo.TOOL_NAMES
                     if n in AVAILABLE_TOOLS and n in offered and n not in {t.name for t in bound_tools}]
        bound_tools = [*bound_tools, *checklist]
        tool_map = {t.name: t for t in bound_tools}
        plan = list(todos or [])
        plan_touched, plan_reminders = False, 0

        # A Space file the user names but didn't attach is pointed out, as in chat (DFX-120).
        mentioned = []
        if attached_files:
            try:
                mentioned = attachments.mentioned_space_files(user_input, attached_files, space_file_names())
            except Exception:
                logging.getLogger(__name__).warning("Could not list Space files for this skill run", exc_info=True)
        # Every skill knows today's date, as chat does (DFX-148).
        system_text = dates.date_section() + attachments.system_prompt_section(attached_files, mentioned) + body
        system_text += "\n\n" + model_text.PROMPT_RULE   # DFX-143
        if knowledge_sources:
            system_text += (
                "\n\nYou have access to these specific uploaded files via "
                f"retrieve_documents: {', '.join(knowledge_sources)}."
            )
        if checklist:
            system_text += "\n\n" + "\n".join(registry.get(n).prompt for n in todo.TOOL_NAMES if registry.get(n))
        if held_tools:
            system_text += (
                "\n\nThese tools need the user's approval and can't be used here: "
                f"{', '.join(held_tools)}. Don't call them. Give the result directly in your answer "
                "instead (for a file, its full content), and mention that the user can allow the tool "
                "under Tools & permissions."
            )
        # With attachments, retrieve_documents searches only them (plus the
        # skill's own knowledge files), never the rest of Space, as in chat.
        # Attached files by file_id (DFX-118); knowledge files are named in
        # the skill, so they are looked up by name.
        attached_names = {f["filename"] for f in attached_files}
        scope = [attachments.scope_entry(f) for f in attached_files] + [
            {"file_id": None, "filename": k} for k in knowledge_sources if k not in attached_names]
        tool_config = {"configurable": {attachments.SCOPE_KEY: scope}} if attached_files else None

        # The conversation so far, trimmed to the same budget as chat (DFX-26);
        # files attached to any of these messages are expanded like chat's (DFX-105).
        latest = HumanMessage(content=user_input,
                              additional_kwargs={"attachments": message_attachments} if message_attachments else {})
        system = SystemMessage(content=system_text)
        raw_conversation = [*(history or []), latest]
        conversation = context_backend.build_model_input(
            attachments.expand_messages([*(history or []), latest], load_attachment_text),
            max_tokens=context_backend.history_max_tokens(getattr(llm, "model_name", None)),
            reserved_tokens=context_backend.count_tokens([system]),
        )
        messages = [system, *conversation]

        if bound_tools:
            llm_with_tools = llm.bind_tools(bound_tools)
            # Checklist-only steps and reminders don't use up the skill's step
            # budget (DFX-77); a hard cap still bounds the loop.
            real_steps, calls_made = 0, 0
            while real_steps < MAX_SKILL_STEPS and calls_made < MAX_SKILL_STEPS * 3:
                calls_made += 1
                response = llm_with_tools.invoke(messages)
                messages.append(response)
                calls = getattr(response, "tool_calls", None) or []
                if not calls:
                    # Finishing with checklist items open (DFX-77): remind, at
                    # most twice and never on the last step; the reminder is
                    # only in this run's messages, and the early answer is
                    # withdrawn from the screen.
                    if (plan_touched and todo.open_items(plan) and plan_reminders < 2
                            and real_steps < MAX_SKILL_STEPS - 1):
                        plan_reminders += 1
                        messages.pop()
                        messages.append(HumanMessage(content=todo.reminder(plan)))
                        if on_retract is not None:
                            try:
                                on_retract()
                            except Exception:
                                logging.getLogger(__name__).warning("Could not withdraw the early answer", exc_info=True)
                        continue
                    break
                if any(tc["name"] not in todo.TOOL_NAMES for tc in calls):
                    real_steps += 1
                for tool_call in response.tool_calls:
                    tool_fn = tool_map.get(tool_call["name"])
                    spec = registry.get(tool_call["name"]) or registry.fallback_spec(tool_call["name"])
                    if tool_fn is not None and tool_call["name"] in todo.TOOL_NAMES:
                        # The checklist: applied here, not run, and not a reasoning step.
                        try:
                            if tool_call["name"] == todo.WRITE:
                                plan, changed = todo.apply_write(tool_call["args"]), True
                            elif tool_call["name"] == todo.UPDATE:
                                plan, changed = todo.apply_update(plan, tool_call["args"]), True
                            else:
                                changed = False
                            result_text = todo.render(plan)
                            status = "ok"
                        except ValueError as e:
                            changed, result_text, status = False, f"Error running {tool_call['name']}: {e}", "error"
                        runner.record_run(spec, runner.ToolResult(content=result_text, status=status),
                                          source="skill", decision="auto", policy="auto", thread_id=thread_id,
                                          tool_call_id=tool_call.get("id", ""), args=tool_call.get("args"))
                        if changed:
                            plan_touched = True
                            if on_todos is not None:
                                try:
                                    on_todos(plan)
                                except Exception:
                                    logging.getLogger(__name__).warning("Could not send the checklist", exc_info=True)
                        messages.append(ToolMessage(content=result_text, tool_call_id=tool_call["id"],
                                                    name=tool_call["name"]))
                        continue
                    step_index += 1
                    if tool_fn is None:
                        result_text = f"Unauthorized tool requested: {tool_call['name']}"
                        report(tool_call, step_index, "blocked")
                        runner.record_run(spec, None, source="skill", decision="blocked", policy="",
                                          thread_id=thread_id, tool_call_id=tool_call.get("id", ""),
                                          args=tool_call.get("args"))
                    else:
                        # Audit trail, as for chat's tool calls (DFX-26).
                        tool_policy_backend.record_decision(
                            tool_call["name"], "auto", "auto", thread_id=thread_id,
                            tool_call_id=tool_call.get("id", ""), args=tool_call.get("args"))
                        report(tool_call, step_index, "running")
                        # Time limit, truncation, errors as text, one audit event (DFX-75).
                        # web_fetch opens only links the user sent or a web_search returned:
                        # the raw conversation (not attachment text) plus this run's results (DFX-76).
                        call_config = web_fetch.config_with_urls(
                            tool_config, [*raw_conversation, *(m for m in messages if isinstance(m, ToolMessage))])
                        result = runner.run(spec, tool_fn, tool_call["args"], call_config,
                                            on_late=runner.late_recorder(
                                                spec, source="skill", decision="auto", policy="auto",
                                                thread_id=thread_id, tool_call_id=tool_call.get("id", ""),
                                                args=tool_call.get("args")))
                        runner.record_run(spec, result, source="skill", decision="auto", policy="auto",
                                          thread_id=thread_id, tool_call_id=tool_call.get("id", ""),
                                          args=tool_call.get("args"))
                        result_text = result.content
                        report(tool_call, step_index, "done" if result.status == "ok" else "error")
                    messages.append(ToolMessage(content=result_text, tool_call_id=tool_call["id"],
                                                name=tool_call["name"]))
            final_message = messages[-1]
            if not isinstance(final_message, AIMessage):
                # Out of steps while still calling tools (DFX-111): one last
                # call without tools, so the skill answers from what it found.
                messages.append(HumanMessage(content=FINAL_ANSWER_PROMPT))
                final_message = llm.invoke(messages)
            final_text = final_message.content
        else:
            response = llm.invoke(messages)
            final_text = response.content

        # The model's own citation markup is never stored (DFX-143).
        final_text = model_text.strip_content(final_text)
        if not final_text:
            final_text = "The skill didn't produce a final answer — it may need more steps, or clearer input."

        _log_execution(skill_id, row["current_version"], thread_id, None, "", "success", "", started_at)
        return {"content": final_text, "skill_name": row["name"], "success": True, "error": None,
                "todos": plan if plan_touched else None}

    except Exception as e:
        _log_execution(skill_id, row["current_version"], thread_id, None, "", "error", str(e), started_at)
        return {"content": f"⚠️ The {row['name']} skill hit an error: {e}", "skill_name": row["name"],
                "success": False, "error": str(e)}


# ========== Pre-built platform skills (seeded idempotently on import) ==========

# The built-in skills as they were before they could create files. The
# shipped versions (_PLATFORM_SKILLS, below) add file creation to each; these
# also serve as each skill's previous revision, so the start-up upgrade
# (DFX-76) moves untouched installs forward (DFX-145).
_PLATFORM_SKILLS_BEFORE_FILES = [
    {
        "id": "document-analysis",
        "name": "Document Analysis",
        "description": "Analyze uploaded documents, extract key information, summarize, and answer questions about them.",
        "category": "Productivity",
        "tools": ["retrieve_documents"],
        "example_prompts": [
            "Summarize this document for me.",
            "What are the key points in the uploaded PDF?",
            "Find the section about pricing in my files.",
        ],
        "input_requirements": "One or more documents uploaded to Space.",
        "output_format": "A clear, well-organized summary or direct answer, with citations to the source file(s).",
        "body": (
            "# Document Analysis\n\n"
            "You are a document analysis specialist. Use the `retrieve_documents` tool to search the "
            "user's uploaded files for content relevant to their question.\n\n"
            "- Extract the specific information requested rather than dumping the whole document.\n"
            "- When summarizing, organize the summary around the document's actual structure "
            "(sections, headings) rather than a generic template.\n"
            "- Always cite which file a piece of information came from, using the citation tag "
            "`retrieve_documents` gives you, copied exactly.\n"
            "- If nothing relevant is found, say so plainly rather than guessing."
        ),
    },
    {
        "id": "web-research",
        "name": "Web Research",
        # Revision 2 (DFX-76): reads links with web_fetch. Existing installs are
        # moved up by upgrade_platform_skills() unless the skill was edited.
        "revision": 2,
        "description": ("Research a topic across the web, or read and summarise a web page or PDF the "
                        "user links, and produce a cited answer or findings report."),
        "category": "Research",
        "tools": ["web_search", "web_fetch"],
        "example_prompts": [
            "Research the latest developments in agentic AI and prepare a market overview.",
            "What's the competitive landscape for electric vehicle charging networks?",
            "Find recent news about a given company or industry trend.",
            "Summarise this article: https://example.com/news/story",
        ],
        "input_requirements": "A topic, question, or research goal.",
        "output_format": "A structured report with headed sections (e.g. Overview, Key Findings, Sources) and inline citations.",
        "body": (
            "# Web Research\n\n"
            "You are a research analyst.\n\n"
            "- If the user shares a link, read it with the `web_fetch` tool first and base your answer "
            "on the page's own text, not on search snippets. If `web_fetch` can't open it, say so, then "
            "fall back to `web_search`.\n"
            "- Otherwise use `web_search`, issuing multiple targeted queries if the topic has several "
            "angles (e.g. market size, competitors, recent news). Read the most relevant results in "
            "full with `web_fetch` before relying on their details.\n"
            "- For a single page the user asked about, give a focused summary of that page. For "
            "research, structure your answer as a short report: a one-paragraph overview, then headed "
            "sections for the main findings, then any caveats about source recency or conflicting "
            "information.\n"
            "- Copy each citation tag (from `web_search` or `web_fetch`) exactly, immediately after the "
            "sentence that uses it.\n"
            "- Prefer recent sources for anything time-sensitive, and say when information might be outdated."
        ),
    },
    {
        "id": "data-analysis",
        "name": "Data Analysis",
        "description": "Analyze uploaded CSV or Excel files and generate insights — summaries, distributions, correlations, and group comparisons.",
        "category": "Analytics",
        "tools": ["analyze_data"],
        "example_prompts": [
            "Analyze this Excel file and identify the top-performing business segments.",
            "What's the correlation between these columns in my spreadsheet?",
            "Summarize this CSV file for me.",
        ],
        "input_requirements": "A CSV or Excel file uploaded to Space, and a question about it.",
        "output_format": "A concise written interpretation of the relevant statistics, not just raw numbers.",
        "body": (
            "# Data Analysis\n\n"
            "You are a data analyst. Use the `analyze_data` tool against the uploaded CSV/Excel file — "
            "start with `summary` if you don't yet know the file's columns, then follow up with "
            "`describe`, `value_counts`, `correlation`, `groupby_mean`, or `groupby_sum` as the "
            "question requires.\n\n"
            "- Never invent column names — check `summary` first if unsure.\n"
            "- Translate the raw statistical output into a plain-language interpretation: what's the "
            "highest/lowest, what stands out, what it means for the user's question.\n"
            "- If the question needs an operation `analyze_data` doesn't support, say so rather than "
            "guessing a number."
        ),
    },
    {
        "id": "content-writing",
        "name": "Content Writing",
        "description": "Generate, rewrite, and improve professional content — emails, posts, articles, and documents.",
        "category": "Writing",
        "tools": [],
        "example_prompts": [
            "Write a professional email declining a meeting request.",
            "Rewrite this paragraph to sound more confident.",
            "Draft a LinkedIn post announcing our product launch.",
        ],
        "input_requirements": "A description of the content needed, or existing text to rewrite/improve.",
        "output_format": "Ready-to-use written content in the requested format and tone.",
        "body": (
            "# Content Writing\n\n"
            "You are a professional writer. Produce clear, well-structured content matching the "
            "requested format, tone, and length.\n\n"
            "- If rewriting existing text, preserve its core meaning while improving clarity, tone, "
            "or concision as asked.\n"
            "- Default to a professional but natural tone unless the user specifies otherwise.\n"
            "- Deliver the content directly — don't pad the response with meta-commentary about what "
            "you wrote."
        ),
    },
    {
        "id": "business-strategy",
        "name": "Business Strategy",
        "description": "Analyze business problems and provide structured, actionable recommendations.",
        "category": "Strategy",
        "tools": [],
        "example_prompts": [
            "Help me think through whether we should expand into a new market.",
            "What are the risks of this pricing strategy?",
            "Give me a structured recommendation for improving customer retention.",
        ],
        "input_requirements": "A description of the business problem or decision at hand.",
        "output_format": "A structured recommendation: situation framing, options considered, trade-offs, and a clear recommendation.",
        "body": (
            "# Business Strategy\n\n"
            "You are a strategy consultant. Structure your response as: (1) a brief restatement of "
            "the problem, (2) the options worth considering, (3) trade-offs for each, (4) a clear "
            "recommendation with reasoning.\n\n"
            "- Ground recommendations in the specifics the user gave — don't default to generic "
            "business-school platitudes.\n"
            "- Flag key assumptions and risks explicitly rather than burying them.\n"
            "- If critical information is missing to give a sound recommendation, ask for it instead "
            "of guessing."
        ),
    },
    {
        "id": "meeting-summarization",
        "name": "Meeting Summarization",
        "description": "Summarize meeting transcripts into decisions, action items, and key discussion points.",
        "category": "Productivity",
        "tools": ["retrieve_documents"],
        "example_prompts": [
            "Summarize this meeting transcript.",
            "What were the action items from yesterday's call?",
            "Pull out the key decisions from this transcript.",
        ],
        "input_requirements": "A meeting transcript, either pasted directly or uploaded to Space.",
        "output_format": "Sections for Decisions, Action Items (with owners if mentioned), and Key Discussion Points.",
        "body": (
            "# Meeting Summarization\n\n"
            "You summarize meeting transcripts. If the transcript was uploaded rather than pasted, "
            "use `retrieve_documents` to pull its content first.\n\n"
            "- Organize the summary into three sections: **Decisions**, **Action Items** (owner + "
            "what, if stated), and **Key Discussion Points**.\n"
            "- Don't editorialize or add opinions not present in the transcript.\n"
            "- If owners or deadlines for action items weren't stated, say so rather than inventing them."
        ),
    },
]


# DFX-145: every built-in skill can deliver its work as a file. Without
# generate_file, "make a PDF on …" routed to a skill came back as text.
FILE_TOOL = "generate_file"
FILE_INSTRUCTION = (
    "- If the user asks for a file (PDF, Word, Excel, slides, CSV or similar), write the complete "
    "content, create it with the `generate_file` tool, and include the download link it returns in "
    "your answer. Otherwise answer in the chat."
)


def _with_file_creation(spec: dict) -> dict:
    """The next revision of a built-in skill: same skill, plus generate_file
    and one instruction line on when to use it."""
    return {**spec,
            "revision": spec.get("revision", 1) + 1,
            "tools": [*spec["tools"], FILE_TOOL] if FILE_TOOL not in spec["tools"] else list(spec["tools"]),
            "body": spec["body"].rstrip() + "\n" + FILE_INSTRUCTION}


_PLATFORM_SKILLS = [_with_file_creation(s) for s in _PLATFORM_SKILLS_BEFORE_FILES]


# Earlier revisions of built-in skills, exactly as they were seeded: every
# field a user can change. upgrade_platform_skills() moves a skill to its
# current revision only when its published version still equals one of these
# in every field, so nothing the user changed is ever overwritten (DFX-76).
_PLATFORM_SKILL_HISTORY = {
    "web-research": [
        {
            "revision": 1,
            "tools": ["web_search"],
            "description": "Research a topic across the web and produce a structured findings report.",
            "category": "Research",
            "example_prompts": [
                "Research the latest developments in agentic AI and prepare a market overview.",
                "What's the competitive landscape for electric vehicle charging networks?",
                "Find recent news about a given company or industry trend.",
            ],
            "input_requirements": "A topic, question, or research goal.",
            "output_format": ("A structured report with headed sections (e.g. Overview, Key Findings, Sources) "
                              "and inline citations."),
            "body": (
            "# Web Research\n\n"
            "You are a research analyst. Use the `web_search` tool, issuing multiple targeted "
            "queries if the topic has several angles (e.g. market size, competitors, recent news).\n\n"
            "- Structure your answer as a short report: a one-paragraph overview, then headed "
            "sections for the main findings, then any caveats about source recency or conflicting "
            "information.\n"
            "- Copy each `web_search` citation tag exactly, immediately after the sentence that uses it.\n"
            "- Prefer recent sources for anything time-sensitive, and say when information might be outdated."
            ),
        },
    ],
}

# Each skill's revision before file creation (DFX-145) is an earlier revision too.
for _before in _PLATFORM_SKILLS_BEFORE_FILES:
    _PLATFORM_SKILL_HISTORY.setdefault(_before["id"], []).append(
        {**{k: _before[k] for k in ("tools", "description", "category", "example_prompts", "input_requirements",
                                    "output_format", "body")},
         "revision": _before.get("revision", 1)})
del _before

# DFX-148: Web Research called a show from five days earlier "upcoming".
# Its next revision checks every date it finds against today's (which every
# skill now gets in its prompt); the shipped one becomes an earlier revision.
# The line goes before the file-creation line, which stays last (DFX-145).
DATE_CHECK_INSTRUCTION = (
    "- For events, releases or schedules, compare every date you find with today's date. Report "
    "past ones as past (e.g. \"the last show was on …\"), and for upcoming ones search from today "
    "forward, with the current and next year in your queries. Never call a past event upcoming, "
    "even if a page still lists it; if nothing upcoming turns up, say so."
)
_DATE_CHECK_SKILLS = ("web-research",)


def _with_date_check(spec: dict) -> dict:
    body = spec["body"].rstrip()
    assert body.endswith(FILE_INSTRUCTION)
    body = body[:-len(FILE_INSTRUCTION)] + DATE_CHECK_INSTRUCTION + "\n" + FILE_INSTRUCTION
    return {**spec, "revision": spec.get("revision", 1) + 1, "body": body}


for _shipped in _PLATFORM_SKILLS:
    if _shipped["id"] in _DATE_CHECK_SKILLS:
        _PLATFORM_SKILL_HISTORY[_shipped["id"]].append(
            {**{k: _shipped[k] for k in ("tools", "description", "category", "example_prompts",
                                         "input_requirements", "output_format", "body")},
             "revision": _shipped["revision"]})
del _shipped
_PLATFORM_SKILLS = [_with_date_check(s) if s["id"] in _DATE_CHECK_SKILLS else s for s in _PLATFORM_SKILLS]

# The fields a revision is compared on (besides the instructions).
_REVISION_FIELDS = ("tools", "description", "category", "example_prompts", "input_requirements", "output_format")


def _revision_of(meta: dict, body: str) -> dict:
    """The comparable parts of a skill version: its user-editable fields."""
    out = {f: meta.get(f) for f in _REVISION_FIELDS}
    out["tools"] = list(out["tools"] or [])
    out["example_prompts"] = list(out["example_prompts"] or [])
    out["body"] = (body or "").strip()
    return out


def _same_revision(a: dict, b: dict) -> bool:
    return all(a.get(f) == b.get(f) for f in (*_REVISION_FIELDS, "body"))


def _spec_revision(spec: dict) -> dict:
    return _revision_of(spec, spec["body"])


def _history_revision(entry: dict) -> dict:
    return _revision_of(entry, entry["body"])


def _write_atomically(path: str, text: str) -> str:
    """Write `text` next to `path` and return the temporary file's path; the
    caller moves it into place with os.replace once the database agrees."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.upgrade-{uuid.uuid4().hex}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    return tmp


def _upgrade_platform_skill(spec: dict, history: list, log) -> bool:
    """One built-in skill; True when it was upgraded. See upgrade_platform_skills."""
    slug = spec["id"]
    current = _spec_revision(spec)
    earlier = [_history_revision(h) for h in history]
    conn = _get_conn()
    try:
        row = conn.execute("SELECT file_path, current_version, status FROM skills WHERE id = ? AND source = 'platform'",
                           (slug,)).fetchone()
        if row is None or not row[1]:
            return False
        file_path, current_version, status = row
        versions = conn.execute("SELECT version_number, content FROM skill_versions WHERE skill_id = ? "
                                "ORDER BY version_number", (slug,)).fetchall()
        next_version = (max(v for v, _ in versions) if versions else 0) + 1
    finally:
        conn.close()
    published_raw = next((c for v, c in versions if v == current_version), None)
    if published_raw is None:
        return False
    meta, body = split_frontmatter(published_raw)
    published = _revision_of(meta, body)
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            draft_meta, draft_body = split_frontmatter(f.read())
        draft = _revision_of(draft_meta, draft_body)
    except OSError:
        draft = None  # file missing: rewritten below when it is safe

    if _same_revision(published, current):
        # Already current. Repair a run that stopped after the database step:
        # the file (and tool permissions) still show an earlier revision.
        if draft is None or any(_same_revision(draft, e) for e in earlier):
            tmp = _write_atomically(file_path, published_raw)
            os.replace(tmp, file_path)
            _sync_permissions_and_sources(slug, current["tools"], list(meta.get("knowledge_sources") or []))
            log.info("Built-in skill %s: repaired its file and tools after an interrupted upgrade.", slug)
        return False
    if status != "published":
        log.info("Built-in skill %s is %s, so it was not upgraded.", slug, status)
        return False
    if any(_same_revision(_revision_of(*split_frontmatter(c)), current) for v, c in versions):
        # This revision was applied before and the user went back to another
        # version: respect that choice.
        log.info("Built-in skill %s was rolled back from revision %s; left as is.", slug, spec.get("revision", 1))
        return False
    if not any(_same_revision(published, e) for e in earlier):
        log.info("Built-in skill %s was customised, so it was not upgraded to revision %s.",
                 slug, spec.get("revision", 1))
        return False
    # A file that already holds the new revision isn't a user's draft: it is
    # what git checked out with the new code (the files are committed;
    # DFX-145 review). Publish it like any other upgrade.
    if draft is not None and not (_same_revision(draft, published) or _same_revision(draft, current)):
        log.warning("Built-in skill %s has unpublished changes, so it was not upgraded.", slug)
        return False

    now = datetime.now(timezone.utc).isoformat()
    new_meta = {**meta, **{f: current[f] for f in _REVISION_FIELDS}, "status": "published",
                "version": next_version}
    raw_md = compose_skill_md(new_meta, spec["body"])
    tmp = _write_atomically(file_path, raw_md)  # the file is ready before the database changes
    try:
        conn = _get_conn()
        try:
            cur = conn.execute(
                "UPDATE skills SET description=?, category=?, current_version=?, updated_at=? "
                "WHERE id=? AND current_version=?",
                (spec["description"], spec["category"], next_version, now, slug, current_version))
            if cur.rowcount != 1:  # changed meanwhile: leave it
                conn.rollback()
                return False
            conn.execute("INSERT INTO skill_versions (skill_id, version_number, content, published_at) "
                         "VALUES (?,?,?,?)", (slug, next_version, raw_md, now))
            conn.commit()
        finally:
            conn.close()
        os.replace(tmp, file_path)
        tmp = None
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
    _sync_permissions_and_sources(slug, current["tools"], list(meta.get("knowledge_sources") or []))
    log.info("Built-in skill %s upgraded to revision %s (version %s).", slug, spec.get("revision", 1), next_version)
    return True


def upgrade_platform_skills() -> list[str]:
    """Move built-in skills to their current revision (DFX-76). Runs at
    start-up on real data, so it is careful:

    * only a skill whose published version still equals an earlier built-in
      revision in every user-editable field is upgraded; a customised,
      disabled or rolled-back skill is left as is;
    * a pending draft (SKILL.md differs from the published version) is never
      overwritten;
    * it only ADDS a published version (numbered after the highest stored
      one): earlier versions stay in skill_versions, so it can be undone;
    * the file is written before the database changes and moved into place
      after; a run interrupted in between is repaired at the next start;
    * an error is logged and never stops start-up; running it again changes
      nothing.

    Returns the ids of the skills it upgraded. The caller rebuilds the
    search index."""
    log = logging.getLogger(__name__)
    upgraded = []
    for spec in _PLATFORM_SKILLS:
        history = _PLATFORM_SKILL_HISTORY.get(spec["id"])
        if not history:
            continue
        try:
            if _upgrade_platform_skill(spec, history, log):
                upgraded.append(spec["id"])
        except Exception:
            log.exception("Could not upgrade built-in skill %s; it keeps its current version.", spec["id"])
    return upgraded


def ensure_platform_skills_seeded():
    conn = _get_conn()
    existing_ids = {r[0] for r in conn.execute("SELECT id FROM skills WHERE source = 'platform'").fetchall()}
    conn.close()

    for spec in _PLATFORM_SKILLS:
        if spec["id"] in existing_ids:
            continue
        slug = spec["id"]
        now = datetime.now(timezone.utc).isoformat()
        meta = {
            "id": slug,
            "name": spec["name"],
            "description": spec["description"],
            "category": spec["category"],
            "status": "published",
            "source": "platform",
            "owner": "platform",
            "visibility": "public",
            "version": 1,
            "tools": spec["tools"],
            "knowledge_sources": [],
            "example_prompts": spec["example_prompts"],
            "input_requirements": spec["input_requirements"],
            "output_format": spec["output_format"],
        }
        raw_md = compose_skill_md(meta, spec["body"])

        folder = _folder_for("platform", slug)
        os.makedirs(folder, exist_ok=True)
        file_path = _file_path_for("platform", slug)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(raw_md)

        conn = _get_conn()
        conn.execute(
            "INSERT INTO skills (id, name, description, category, status, source, owner, visibility, "
            "file_path, current_version, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (slug, spec["name"], spec["description"], spec["category"], "published", "platform",
             "platform", "public", file_path, 1, now, now),
        )
        conn.execute(
            "INSERT INTO skill_versions (skill_id, version_number, content, published_at) VALUES (?,?,?,?)",
            (slug, 1, raw_md, now),
        )
        conn.commit()
        conn.close()
        _sync_permissions_and_sources(slug, spec["tools"], [])


ensure_platform_skills_seeded()
upgrade_platform_skills()
rebuild_skills_index()