"""
Where files live (DFX-15): data/{workspace_id}/{user_id}/{kind}/.

Kinds: "uploads" (files in Space), "extracted" (their Markdown, DFX-106) and
"generated" (files the assistant created). Folder names come only from the
request context's validated ids, never from anything a user typed.
"""
import os

import request_context

DATA_ROOT = "data"
KINDS = ("uploads", "extracted", "generated")


def user_dir(kind: str, ctx: request_context.RequestContext | None = None, create: bool = True) -> str:
    if kind not in KINDS:
        raise ValueError(f"Unknown storage kind: {kind}")
    ctx = ctx or request_context.current()
    path = os.path.join(DATA_ROOT, ctx.workspace_id, ctx.user_id, kind)
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def uploads_dir(ctx=None, create: bool = True) -> str:
    return user_dir("uploads", ctx, create)


def extracted_dir(ctx=None, create: bool = True) -> str:
    return user_dir("extracted", ctx, create)


def generated_dir(ctx=None, create: bool = True) -> str:
    return user_dir("generated", ctx, create)
