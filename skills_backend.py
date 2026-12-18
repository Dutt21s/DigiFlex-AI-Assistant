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
import os
import re
import json
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

import numpy as np
import yaml
from pydantic import BaseModel, Field, ValidationError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from shared_backend import llm, embeddings, search_tool, retrieve_documents, analyze_data
import tool_policy_backend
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
# a tool outside this registry.
AVAILABLE_TOOLS = {
    "web_search": search_tool,
    "retrieve_documents": retrieve_documents,
    "analyze_data": analyze_data,
}

MAX_SKILL_STEPS = 6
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


# ========== Semantic routing ==========

# (skill_id, skill_name, normalized vector, owner) for every user's published
# skills; owner is None for platform skills. match_skill keeps the ones the
# current user can see (DFX-15).
_skills_index: list[tuple[str, str, np.ndarray, Optional[tuple[str, str]]]] = []


def _embed_text(text: str) -> np.ndarray:
    vec = np.array(embeddings.embed_query(text), dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def rebuild_skills_index():
    global _skills_index
    conn = _get_conn()
    published = conn.execute(
        "SELECT id, source, workspace_id, user_id FROM skills WHERE status = 'published'"
    ).fetchall()
    conn.close()
    index = []
    for skill_id, source, workspace_id, user_id in published:
        owner = None if source == "platform" else (workspace_id, user_id)
        with request_context.use(request_context.RequestContext(user_id=user_id, workspace_id=workspace_id)):
            detail = get_skill(skill_id)
        if detail is None:
            continue
        text_parts = [detail["name"], detail["description"]] + detail.get("example_prompts", [])
        text = ". ".join(p for p in text_parts if p)
        if not text.strip():
            continue
        index.append((skill_id, detail["name"], _embed_text(text), owner))
    _skills_index = index


def match_skill(user_text: str) -> Optional[tuple[str, float, str]]:
    """Returns (skill_id, confidence, trigger) or None. Checks an explicit
    #skill-slug mention first (confidence 1.0), then falls back to semantic
    similarity against published skills' descriptions/example prompts."""
    if not user_text or not user_text.strip():
        return None

    explicit = EXPLICIT_TAG_RE.search(user_text.lower())
    if explicit:
        slug = explicit.group(1)
        row = _get_skill_row(slug)
        if row and row["status"] == "published":
            return (slug, 1.0, "explicit")

    if not _skills_index:
        return None

    query_vec = _embed_text(user_text)
    best_id, best_name, best_score = None, None, -1.0
    me = _owner()
    for skill_id, skill_name, vec, owner in _skills_index:
        if owner is not None and owner != me:
            continue
        score = float(np.dot(query_vec, vec))
        if score > best_score:
            best_id, best_name, best_score = skill_id, skill_name, score

    if best_id is not None and best_score >= SKILL_MATCH_THRESHOLD:
        return (best_id, best_score, "semantic")
    return None


# ========== Execution engine ==========

def execute_skill(skill_id: str, user_input: str, thread_id: str = "") -> dict:
    """Runs a skill in isolation: loads its current PUBLISHED version
    (never a draft edit made after routing happened), binds only its
    permitted tools, runs a bounded tool loop, and logs the execution.
    Returns {content, skill_name, success, error}."""
    started_at = datetime.now(timezone.utc).isoformat()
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
        tool_names = meta.get("tools", [])
        knowledge_sources = meta.get("knowledge_sources", [])
        # Tools the user set to `never` (Tools & permissions) are withheld
        # from skills too, even if the skill was granted them.
        bound_tools = tool_policy_backend.allowed_tools(
            [AVAILABLE_TOOLS[t] for t in tool_names if t in AVAILABLE_TOOLS]
        )
        tool_map = {t.name: t for t in bound_tools}

        system_text = body
        if knowledge_sources:
            system_text += (
                "\n\nYou have access to these specific uploaded files via "
                f"retrieve_documents: {', '.join(knowledge_sources)}."
            )

        messages = [SystemMessage(content=system_text), HumanMessage(content=user_input)]

        if bound_tools:
            llm_with_tools = llm.bind_tools(bound_tools)
            for _ in range(MAX_SKILL_STEPS):
                response = llm_with_tools.invoke(messages)
                messages.append(response)
                if not getattr(response, "tool_calls", None):
                    break
                for tool_call in response.tool_calls:
                    tool_fn = tool_map.get(tool_call["name"])
                    if tool_fn is None:
                        result_text = f"Unauthorized tool requested: {tool_call['name']}"
                    else:
                        try:
                            result_text = str(tool_fn.invoke(tool_call["args"]))
                        except Exception as e:
                            result_text = f"Tool error: {e}"
                    messages.append(ToolMessage(content=result_text, tool_call_id=tool_call["id"]))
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

        if not final_text:
            final_text = "The skill didn't produce a final answer — it may need more steps, or clearer input."

        _log_execution(skill_id, row["current_version"], thread_id, None, "", "success", "", started_at)
        return {"content": final_text, "skill_name": row["name"], "success": True, "error": None}

    except Exception as e:
        _log_execution(skill_id, row["current_version"], thread_id, None, "", "error", str(e), started_at)
        return {"content": f"⚠️ The {row['name']} skill hit an error: {e}", "skill_name": row["name"],
                "success": False, "error": str(e)}


# ========== Pre-built platform skills (seeded idempotently on import) ==========

_PLATFORM_SKILLS = [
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
        "description": "Research a topic across the web and produce a structured findings report.",
        "category": "Research",
        "tools": ["web_search"],
        "example_prompts": [
            "Research the latest developments in agentic AI and prepare a market overview.",
            "What's the competitive landscape for electric vehicle charging networks?",
            "Find recent news about a given company or industry trend.",
        ],
        "input_requirements": "A topic, question, or research goal.",
        "output_format": "A structured report with headed sections (e.g. Overview, Key Findings, Sources) and inline citations.",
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
rebuild_skills_index()