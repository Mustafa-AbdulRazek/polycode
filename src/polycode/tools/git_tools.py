"""
Git tools — read-heavy operations are auto-approved;
write operations (commit, push, branch) require user approval.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from polycode.tools.registry import tool

# ── Helpers ───────────────────────────────────────────────────────────────────

def _git(*args: str, cwd: str = ".") -> str:
    """Run a git command and return combined stdout + stderr."""
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            cwd=cwd or ".",
            timeout=30,
        )
        output = result.stdout + result.stderr
        return output.strip() or "(no output)"
    except FileNotFoundError:
        return "[error] git is not installed or not in PATH."
    except subprocess.TimeoutExpired:
        return "[error] git command timed out."


# ── Read-only tools ───────────────────────────────────────────────────────────

@tool(permission="auto")
def git_status(cwd: str = ".") -> str:
    """Show the working tree status (modified, staged, untracked files).

    Args:
        cwd: Repository root (default: current directory).
    """
    return _git("status", "--short", "--branch", cwd=cwd)


@tool(permission="auto")
def git_diff(ref1: str = "", ref2: str = "", path: str = "", cwd: str = ".") -> str:
    """Show changes between commits, working tree, or staged files.

    Args:
        ref1: Base commit/branch (default: staged vs working tree).
        ref2: Target commit/branch (default: working tree).
        path: Limit diff to this file or directory.
        cwd: Repository root.
    """
    args = ["diff", "--stat"]
    if ref1:
        args.append(ref1)
    if ref2:
        args.append(ref2)
    if path:
        args += ["--", path]
    stat = _git(*args, cwd=cwd)

    # Follow with full diff (capped)
    full_args = ["diff"]
    if ref1:
        full_args.append(ref1)
    if ref2:
        full_args.append(ref2)
    if path:
        full_args += ["--", path]
    full = _git(*full_args, cwd=cwd)

    combined = stat + "\n\n" + full
    if len(combined) > 12_000:
        combined = combined[:12_000] + "\n… (diff truncated)"
    return combined


@tool(permission="auto")
def git_log(n: int = 20, path: str = "", cwd: str = ".") -> str:
    """Show the last n commit log entries.

    Args:
        n: Number of commits to show (default: 20).
        path: Limit log to commits touching this path.
        cwd: Repository root.
    """
    args = ["log", f"-{n}", "--oneline", "--decorate", "--graph"]
    if path:
        args += ["--", path]
    return _git(*args, cwd=cwd)


@tool(permission="auto")
def git_blame(file: str, cwd: str = ".") -> str:
    """Show who last modified each line of a file.

    Args:
        file: Path to the file to blame.
        cwd: Repository root.
    """
    output = _git("blame", "--line-porcelain", file, cwd=cwd)
    if len(output) > 10_000:
        output = output[:10_000] + "\n… (truncated)"
    return output


@tool(permission="auto")
def git_show(ref: str, cwd: str = ".") -> str:
    """Show the contents and metadata of a commit.

    Args:
        ref: Commit hash, tag, or branch name.
        cwd: Repository root.
    """
    output = _git("show", "--stat", ref, cwd=cwd)
    if len(output) > 10_000:
        output = output[:10_000] + "\n… (truncated)"
    return output


# ── Write tools ───────────────────────────────────────────────────────────────

@tool(permission="git_commit")
def git_commit(message: str, files: list[str] | None = None, cwd: str = ".") -> str:
    """Stage files and create a commit.

    If `files` is empty or omitted, stages all tracked modified files (git add -u).
    Does NOT stage untracked files unless explicitly listed.

    Args:
        message: Commit message.
        files: List of specific files to stage (default: all modified tracked files).
        cwd: Repository root.
    """
    if files:
        stage_result = _git("add", "--", *files, cwd=cwd)
    else:
        stage_result = _git("add", "-u", cwd=cwd)

    commit_result = _git("commit", "-m", message, cwd=cwd)
    return f"Stage: {stage_result}\nCommit: {commit_result}"


@tool(permission="git_branch")
def git_branch(name: str, base: str = "", cwd: str = ".") -> str:
    """Create and switch to a new branch.

    Args:
        name: New branch name.
        base: Base branch or commit (default: current HEAD).
        cwd: Repository root.
    """
    args = ["checkout", "-b", name]
    if base:
        args.append(base)
    return _git(*args, cwd=cwd)


@tool(permission="git_branch")
def git_stash(operation: str = "push", message: str = "", cwd: str = ".") -> str:
    """Stash or restore working tree changes.

    Args:
        operation: 'push' to stash, 'pop' to restore, 'list' to view.
        message: Optional description when pushing (default: auto).
        cwd: Repository root.
    """
    if operation == "push":
        args = ["stash", "push"]
        if message:
            args += ["-m", message]
    elif operation == "pop":
        args = ["stash", "pop"]
    elif operation == "list":
        args = ["stash", "list"]
    else:
        return f"[error] Unknown stash operation: '{operation}'. Use push, pop, or list."
    return _git(*args, cwd=cwd)
