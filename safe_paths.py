"""
File-name and path safety helpers (DFX-11).

Every place that turns a user- or model-supplied name into a path on disk
goes through these:

  clean_display_name  — reduce a client file name to a safe base name
  check_extension     — enforce the upload allowlist (the RAG loader types)
  resolve_inside      — resolve a path and refuse anything outside its base
  max_upload_bytes    — the upload size limit (MAX_UPLOAD_MB, default 50)
"""
import os
import re
import unicodedata
from pathlib import Path

from shared_backend import LOADER_MAP

DEFAULT_MAX_UPLOAD_MB = 50
_CTRL = re.compile(r"[\x00-\x1f\x7f]")


class UploadTooLarge(Exception):
    """The upload passed the MAX_UPLOAD_MB limit."""


def allowed_extensions() -> set[str]:
    """Uploads are limited to the types the RAG loaders can read."""
    return set(LOADER_MAP)


def clean_display_name(raw: str) -> str:
    """Keep only the last path component of `raw`, with no control
    characters or leading dots. Raises ValueError when nothing is left."""
    name = unicodedata.normalize("NFKC", raw or "").replace("\\", "/")
    name = _CTRL.sub("", name)
    name = Path(name).name if name not in ("", "/") else ""
    name = name.strip().lstrip(".").strip()
    if not name:
        raise ValueError("The file needs a name.")
    if len(name) > 255:
        stem, ext = os.path.splitext(name)
        name = stem[: 255 - len(ext)] + ext
    return name


def check_extension(name: str) -> str:
    """Return the lower-cased extension, or raise ValueError listing the
    types that are allowed."""
    allowed = allowed_extensions()
    ext = Path(name).suffix.lower()
    if ext not in allowed:
        kinds = ", ".join(sorted(e.lstrip(".").upper() for e in allowed))
        what = f"{ext} files" if ext else "Files without an extension"
        raise ValueError(f"{what} can't be uploaded. Allowed types: {kinds}.")
    return ext


def resolve_inside(base, candidate) -> Path:
    """Resolve `candidate` (relative to `base`, or absolute) and return it
    only if it stays inside `base`. Otherwise raise FileNotFoundError, so
    callers answer 404 rather than revealing anything."""
    base_path = Path(base).resolve()
    try:
        target = (base_path / candidate).resolve()
    except (ValueError, OSError):  # e.g. an embedded NUL byte
        raise FileNotFoundError(str(candidate)) from None
    if target == base_path or not target.is_relative_to(base_path):
        raise FileNotFoundError(str(candidate))
    return target


def is_inside(base, candidate) -> bool:
    """True if `candidate` (a name relative to `base`) stays inside it."""
    try:
        resolve_inside(base, candidate)
        return True
    except (FileNotFoundError, ValueError, OSError):
        return False


def stored_path_inside(base, stored_path) -> bool:
    """True if a stored path — relative to the working directory, as the
    registry keeps it, or absolute — resolves to a file under `base`."""
    try:
        base_path = Path(base).resolve()
        target = Path(stored_path).resolve()
    except (ValueError, OSError, TypeError):
        return False
    return target != base_path and target.is_relative_to(base_path)


def max_upload_bytes() -> int:
    raw = os.getenv("MAX_UPLOAD_MB", "").strip()
    try:
        mb = float(raw) if raw else DEFAULT_MAX_UPLOAD_MB
    except ValueError:
        mb = DEFAULT_MAX_UPLOAD_MB
    if mb <= 0:
        mb = DEFAULT_MAX_UPLOAD_MB
    return int(mb * 1024 * 1024)
