"""
Search and code-intelligence tools.

  grep_files   — ripgrep (falls back to Python re if rg not installed)
  glob_files   — pathlib glob
  search_symbol — text-based symbol search across the repo map
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

from polycode.tools.registry import tool

# ── grep ──────────────────────────────────────────────────────────────────────

@tool(permission="auto")
def grep_files(
    pattern: str,
    path: str = ".",
    include: str = "",
    case_sensitive: bool = True,
    context_lines: int = 2,
) -> str:
    """Search file contents for a regex pattern using ripgrep (or Python fallback).

    Args:
        pattern: Regular expression to search for.
        path: Directory or file to search (default: current directory).
        include: Glob pattern to filter files, e.g. '*.py' (default: all).
        case_sensitive: Whether the search is case-sensitive (default: true).
        context_lines: Lines of context before/after each match (default: 2).
    """
    root = Path(path).expanduser()

    # Try ripgrep first (much faster)
    try:
        return _rg_search(pattern, root, include, case_sensitive, context_lines)
    except FileNotFoundError:
        pass  # rg not installed, fall back to Python

    return _py_search(pattern, root, include, case_sensitive, context_lines)


def _rg_search(
    pattern: str,
    root: Path,
    include: str,
    case_sensitive: bool,
    context_lines: int,
) -> str:
    cmd = ["rg", "--color=never", f"-C{context_lines}", pattern, str(root)]
    if not case_sensitive:
        cmd.insert(1, "-i")
    if include:
        cmd += ["--glob", include]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    output = result.stdout.strip()
    if not output:
        return f"No matches for '{pattern}' in {root}"
    # Cap output
    if len(output) > 15_000:
        output = output[:15_000] + "\n… (output truncated)"
    return output


def _py_search(
    pattern: str,
    root: Path,
    include: str,
    case_sensitive: bool,
    context_lines: int,
) -> str:
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        return f"[error] Invalid regex: {exc}"

    results: list[str] = []
    char_count = 0
    MAX = 15_000

    glob_pat = include or "**/*"
    search_root = root if root.is_dir() else root.parent
    files = list(search_root.glob(glob_pat)) if root.is_dir() else [root]

    for filepath in sorted(files):
        if not filepath.is_file():
            continue
        try:
            lines = filepath.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue

        for i, line in enumerate(lines):
            if rx.search(line):
                start = max(0, i - context_lines)
                end = min(len(lines), i + context_lines + 1)
                block = [f"{filepath}:{j+1}: {lines[j]}" for j in range(start, end)]
                block_str = "\n".join(block) + "\n---\n"
                results.append(block_str)
                char_count += len(block_str)
                if char_count > MAX:
                    results.append("… (output truncated)")
                    return "\n".join(results)

    return "\n".join(results) if results else f"No matches for '{pattern}' in {root}"


# ── glob ──────────────────────────────────────────────────────────────────────

@tool(permission="auto")
def glob_files(pattern: str, path: str = ".") -> str:
    """Find files matching a glob pattern.

    Args:
        pattern: Glob pattern, e.g. '**/*.py' or 'src/**/*.ts'.
        path: Root directory to search from (default: current directory).
    """
    root = Path(path).expanduser()
    if not root.exists():
        return f"[error] Path not found: {path}"

    matches = sorted(root.glob(pattern))
    # Filter out common noise
    skip = {".git", "__pycache__", "node_modules", ".venv"}
    matches = [m for m in matches if not any(p in skip for p in m.parts)]

    if not matches:
        return f"No files matched '{pattern}' under {path}"

    lines = [str(m.relative_to(root)) for m in matches[:500]]
    suffix = f"\n… and {len(matches) - 500} more" if len(matches) > 500 else ""
    return "\n".join(lines) + suffix


# ── symbol search ─────────────────────────────────────────────────────────────

@tool(permission="auto")
def search_symbol(name: str, path: str = ".") -> str:
    """Search for a class, function, or variable definition by name.

    Uses grep to find def/class/const/type declarations for the given name.
    More precise than plain grep — searches for definition patterns only.

    Args:
        name: Symbol name to search for (exact match).
        path: Root directory to search (default: current directory).
    """
    # Build patterns for common language definition forms
    patterns = [
        rf"^\s*(def|async def|class|function|const|let|var|type|interface|struct|fn)\s+{re.escape(name)}\b",
        rf"^\s*{re.escape(name)}\s*[=:]",          # assignments / type annotations
    ]
    combined = "|".join(patterns)
    return grep_files(combined, path=path, case_sensitive=True, context_lines=1)
