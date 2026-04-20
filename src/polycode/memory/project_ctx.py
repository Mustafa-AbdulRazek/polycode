"""
Project context loader.

Reads AGENT.md (or any configured context file) from the current project root
and returns its content to be injected into the system prompt at session start.

Also handles .polycodeignore — a gitignore-style file listing paths the agent
should never touch. Its contents are injected as a constraint into the system prompt.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

_CONTEXT_FILENAMES = ["AGENT.md", "CLAUDE.md", ".polycode/context.md"]
_IGNORE_FILENAME = ".polycodeignore"


def load_project_context(root: Path | None = None) -> str:
    """
    Find and return the project context file contents.

    Searches for AGENT.md / CLAUDE.md in the given root (defaults to cwd).
    Returns an empty string if no context file is found.
    """
    search_root = root or Path.cwd()

    for name in _CONTEXT_FILENAMES:
        candidate = search_root / name
        if candidate.exists() and candidate.is_file():
            try:
                content = candidate.read_text(encoding="utf-8")
                log.info("Loaded project context from %s", candidate)
                return content.strip()
            except OSError as exc:
                log.warning("Could not read %s: %s", candidate, exc)

    return ""


def load_ignore_patterns(root: Path | None = None) -> list[str]:
    """
    Return the list of path patterns from .polycodeignore.

    These are passed to the system prompt so the agent knows what not to touch.
    """
    search_root = root or Path.cwd()
    ignore_file = search_root / _IGNORE_FILENAME

    if not ignore_file.exists():
        return []

    try:
        lines = ignore_file.read_text(encoding="utf-8").splitlines()
        # Strip comments and blank lines
        patterns = [l.strip() for l in lines if l.strip() and not l.startswith("#")]
        return patterns
    except OSError:
        return []


def build_system_context(root: Path | None = None) -> str:
    """
    Combine project context + ignore list into a ready-to-inject string.

    Returns an empty string if there is nothing to inject.
    """
    project_ctx = load_project_context(root)
    ignore_patterns = load_ignore_patterns(root)

    parts: list[str] = []

    if project_ctx:
        parts.append("## Project Context\n\n" + project_ctx)

    if ignore_patterns:
        pattern_list = "\n".join(f"  • {p}" for p in ignore_patterns)
        parts.append(
            "## Off-Limits Paths\n\n"
            "You must NEVER modify or delete files matching these patterns:\n"
            + pattern_list
        )

    return "\n\n".join(parts)
