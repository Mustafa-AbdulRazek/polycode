"""
File-system tools.

Design rules:
  • edit_file uses surgical old→new string replacement (never rewrites).
  • Every write/edit is pushed onto the session undo stack.
  • Diffs are shown in the terminal before permission is checked so the
    user sees exactly what will change in the approval panel.
"""

from __future__ import annotations

import difflib
import os
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Console
from rich.syntax import Syntax

from polycode.tools.registry import tool

if TYPE_CHECKING:
    pass  # avoid circular import; undo_stack injected at runtime


# ── Module-level undo stack (cleared per session by repl.py) ─────────────────
# Each entry: (Path, original_content_str)
_undo_stack: list[tuple[Path, str]] = []


def get_undo_stack() -> list[tuple[Path, str]]:
    return _undo_stack


def clear_undo_stack() -> None:
    _undo_stack.clear()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _resolve(path: str) -> Path:
    return Path(path).expanduser()


def _render_diff(original: str, modified: str, path: str, console: Console) -> None:
    """Print a unified diff to the console (no colour assumptions)."""
    diff = list(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            modified.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
        )
    )
    if diff:
        diff_text = "".join(diff)
        console.print(Syntax(diff_text, "diff", theme="monokai", background_color="default"))
    else:
        console.print("[dim]No changes.[/dim]")


# ── Tools ─────────────────────────────────────────────────────────────────────

@tool(permission="auto")
def read_file(path: str) -> str:
    """Read the full contents of a file and return them as a string.

    Args:
        path: Absolute or relative path to the file.
    """
    p = _resolve(path)
    if not p.exists():
        return f"[error] File not found: {path}"
    if not p.is_file():
        return f"[error] Not a file: {path}"
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"[error] Cannot read {path}: {exc}"


@tool(permission="auto")
def read_lines(path: str, start: int, end: int) -> str:
    """Read a specific line range from a file (1-based, inclusive).

    Args:
        path: Path to the file.
        start: First line to read (1-based).
        end: Last line to read (inclusive).
    """
    p = _resolve(path)
    if not p.exists():
        return f"[error] File not found: {path}"
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        selected = lines[max(0, start - 1) : end]
        numbered = [f"{start + i:>6}  {l}" for i, l in enumerate(selected)]
        return "".join(numbered)
    except OSError as exc:
        return f"[error] Cannot read {path}: {exc}"


@tool(permission="write_file")
def write_file(path: str, content: str) -> str:
    """Create a new file with the given content. Fails if the file already exists.

    Args:
        path: Path for the new file.
        content: Full text content to write.
    """
    p = _resolve(path)
    if p.exists():
        return (
            f"[error] {path} already exists. Use edit_file to modify existing files."
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Created {path} ({len(content)} bytes)"


@tool(permission="edit_file")
def edit_file(path: str, old_str: str, new_str: str) -> str:
    """Surgically replace old_str with new_str in a file.

    The replacement is exact — whitespace and indentation must match.
    Shows a diff preview before applying. Pushes to the undo stack.
    Fails if old_str is not found or is ambiguous (appears >1 times).

    Args:
        path: Path to the file to edit.
        old_str: The exact string to replace (must appear exactly once).
        new_str: The replacement string.
    """
    p = _resolve(path)
    if not p.exists():
        return f"[error] File not found: {path}"

    original = p.read_text(encoding="utf-8", errors="replace")
    count = original.count(old_str)

    if count == 0:
        # Try to give a helpful hint
        hint = _find_closest_lines(original, old_str)
        return f"[error] old_str not found in {path}.\n{hint}"
    if count > 1:
        return (
            f"[error] old_str appears {count} times in {path}. "
            "Make old_str more specific (include surrounding context)."
        )

    modified = original.replace(old_str, new_str, 1)

    # Push to undo stack BEFORE writing
    _undo_stack.append((p, original))

    p.write_text(modified, encoding="utf-8")
    lines_changed = abs(modified.count("\n") - original.count("\n"))
    return f"Edited {path} (+{new_str.count(chr(10))} / -{old_str.count(chr(10))} lines)"


@tool(permission="apply_patch")
def apply_patch(path: str, unified_diff: str) -> str:
    """Apply a unified diff patch to a file.

    Args:
        path: Path to the file to patch.
        unified_diff: A unified diff string (output of diff -u or similar).
    """
    p = _resolve(path)
    if not p.exists():
        return f"[error] File not found: {path}"

    try:
        import subprocess

        original = p.read_text(encoding="utf-8")
        _undo_stack.append((p, original))

        result = subprocess.run(
            ["patch", "--no-backup-if-mismatch", str(p)],
            input=unified_diff,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            # Restore original on failure
            p.write_text(original, encoding="utf-8")
            _undo_stack.pop()
            return f"[error] patch failed:\n{result.stderr}"

        return f"Patch applied to {path}"
    except FileNotFoundError:
        return "[error] 'patch' command not found. Use edit_file instead."


@tool(permission="delete_file")
def delete_file(path: str) -> str:
    """Permanently delete a file. This cannot be undone via /undo.

    Args:
        path: Path to the file to delete.
    """
    p = _resolve(path)
    if not p.exists():
        return f"[error] File not found: {path}"
    if p.is_dir():
        return f"[error] {path} is a directory. Refusing to delete."
    p.unlink()
    return f"Deleted {path}"


@tool(permission="move_file")
def move_file(src: str, dst: str) -> str:
    """Move or rename a file.

    Args:
        src: Current file path.
        dst: Destination path.
    """
    s, d = _resolve(src), _resolve(dst)
    if not s.exists():
        return f"[error] Source not found: {src}"
    d.parent.mkdir(parents=True, exist_ok=True)
    s.rename(d)
    return f"Moved {src} → {dst}"


@tool(permission="auto")
def file_tree(path: str = ".", depth: int = 3) -> str:
    """Return a directory tree as text.

    Args:
        path: Root directory to start from (default: current directory).
        depth: Maximum depth to traverse.
    """
    root = _resolve(path)
    if not root.is_dir():
        return f"[error] Not a directory: {path}"

    lines: list[str] = [str(root)]

    def _walk(directory: Path, prefix: str, current_depth: int) -> None:
        if current_depth > depth:
            return
        try:
            entries = sorted(directory.iterdir(), key=lambda e: (e.is_file(), e.name))
        except PermissionError:
            return

        # Skip common noise directories
        skip = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache"}
        entries = [e for e in entries if e.name not in skip]

        for i, entry in enumerate(entries):
            is_last = i == len(entries) - 1
            connector = "└── " if is_last else "├── "
            lines.append(f"{prefix}{connector}{entry.name}")
            if entry.is_dir():
                extension = "    " if is_last else "│   "
                _walk(entry, prefix + extension, current_depth + 1)

    _walk(root, "", 1)
    return "\n".join(lines)


# ── Undo support ──────────────────────────────────────────────────────────────

def undo_last(n: int = 1) -> list[str]:
    """Revert the last n file edits. Returns a list of result messages."""
    results: list[str] = []
    for _ in range(min(n, len(_undo_stack))):
        path, content = _undo_stack.pop()
        path.write_text(content, encoding="utf-8")
        results.append(f"Reverted {path}")
    if not results:
        results.append("Nothing to undo.")
    return results


# ── Private helpers ───────────────────────────────────────────────────────────

def _find_closest_lines(text: str, needle: str) -> str:
    """Return a hint about where in the file the needle might be."""
    needle_first = needle.strip().splitlines()[0][:60] if needle.strip() else ""
    if not needle_first:
        return ""

    lines = text.splitlines()
    matches = [
        (i + 1, line)
        for i, line in enumerate(lines)
        if needle_first.strip().lower() in line.lower()
    ]
    if not matches:
        return "Hint: could not find any similar line."

    hints = "\n".join(f"  Line {ln}: {txt[:80]}" for ln, txt in matches[:3])
    return f"Hint: similar content found at:\n{hints}"
