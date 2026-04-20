"""
Tab completion for the polycode REPL.

Completes:
  /command      — all /commands
  /model <tab>  — model names from models.yaml
  @<tab>        — files in the current project
  --<tab>       — CLI flags (when editing a /command that takes flags)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document

if TYPE_CHECKING:
    from polycode.config.settings import Settings

# ── All /commands ─────────────────────────────────────────────────────────────

_COMMANDS: list[tuple[str, str]] = [
    ("/model",       "Switch model (/model <name> or /model auto)"),
    ("/models",      "List all configured models"),
    ("/plan",        "Toggle plan mode"),
    ("/agents",      "List all subagents and their status"),
    ("/agent",       "Manage subagents: spawn | result | kill"),
    ("/summarize",   "Run Summarizer Agent now"),
    ("/resume",      "Resume a past session"),
    ("/save",        "Save session to disk"),
    ("/cost",        "Show token usage and cost"),
    ("/undo",        "Revert last file edit"),
    ("/diff",        "Show all changes this session"),
    ("/context",     "Show context window utilisation"),
    ("/clear",       "Reset conversation history"),
    ("/sandbox",     "Toggle Docker sandbox (on/off)"),
    ("/local",       "Toggle local-only model routing"),
    ("/permissions", "View permission settings"),
    ("/help",        "Show help"),
]

_COMMAND_NAMES = [c for c, _ in _COMMANDS]

# Directories to skip when globbing for @-file completion
_SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env",
    "dist", "build", ".mypy_cache", ".ruff_cache", ".pytest_cache",
}

# Max files to return for @-completion (avoids flooding the menu)
_MAX_AT_COMPLETIONS = 60


class PolycodeCompleter(Completer):
    """
    Context-aware completer for the polycode REPL.

    Injected into prompt_toolkit's PromptSession so completions appear
    as the user types, without any manual Ctrl+Space.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        text = document.text_before_cursor

        # ── @file completion ──────────────────────────────────────────────────
        if "@" in text:
            at_pos = text.rfind("@")
            partial = text[at_pos + 1:]
            yield from self._at_completions(partial)
            return

        # ── /command completion ───────────────────────────────────────────────
        if text.startswith("/"):
            parts = text.split(" ", 1)
            cmd = parts[0]

            # Still typing the command name
            if len(parts) == 1:
                for name, desc in _COMMANDS:
                    if name.startswith(cmd):
                        yield Completion(
                            name[len(cmd):],
                            display=name,
                            display_meta=desc,
                        )
                return

            # Typing argument to a command
            arg_partial = parts[1]

            if cmd == "/model":
                yield from self._model_completions(arg_partial)
                return

            if cmd in ("/resume",):
                yield from self._session_completions(arg_partial)
                return

            if cmd == "/sandbox":
                for val in ("on", "off"):
                    if val.startswith(arg_partial):
                        yield Completion(val[len(arg_partial):], display=val)
                return

            if cmd == "/agent":
                for val, meta in (
                    ("spawn",  "Start a background subagent"),
                    ("result", "Wait for and print subagent output"),
                    ("kill",   "Cancel a running subagent"),
                ):
                    if val.startswith(arg_partial):
                        yield Completion(val[len(arg_partial):], display=val, display_meta=meta)
                return

    # ── Private helpers ───────────────────────────────────────────────────────

    def _at_completions(self, partial: str) -> Iterable[Completion]:
        """Complete @partial to matching file paths."""
        root = Path.cwd()
        count = 0

        try:
            for path in sorted(root.rglob("*")):
                if count >= _MAX_AT_COMPLETIONS:
                    break
                if not path.is_file():
                    continue
                if any(p in _SKIP_DIRS for p in path.parts):
                    continue

                rel = str(path.relative_to(root))
                # Match from the beginning of the relative path
                if rel.lower().startswith(partial.lower()) or partial.lower() in rel.lower():
                    suffix = rel[len(partial):] if rel.lower().startswith(partial.lower()) else rel
                    start_pos = -len(partial)
                    yield Completion(
                        suffix if rel.lower().startswith(partial.lower()) else rel,
                        start_position=start_pos,
                        display=rel,
                        display_meta=_file_meta(path),
                    )
                    count += 1
        except OSError:
            pass

    def _model_completions(self, partial: str) -> Iterable[Completion]:
        """Complete model names from models.yaml."""
        # Always offer "auto"
        if "auto".startswith(partial):
            yield Completion(
                "auto"[len(partial):],
                display="auto",
                display_meta="Router Agent selects automatically",
            )
        for name, model_def in self._settings.models.items():
            if name.startswith(partial):
                meta = f"{model_def.cost_tier} · {', '.join(model_def.strengths[:2])}"
                if model_def.local:
                    meta = "local · " + meta
                yield Completion(
                    name[len(partial):],
                    display=name,
                    display_meta=meta,
                )

    def _session_completions(self, partial: str) -> Iterable[Completion]:
        """Complete session IDs from .polycode/sessions/."""
        sessions_dir = Path(".polycode/sessions")
        if not sessions_dir.exists():
            return
        for p in sessions_dir.glob("*.json"):
            sid = p.stem
            if sid.startswith(partial):
                yield Completion(
                    sid[len(partial):],
                    display=sid,
                    display_meta=_mtime_str(p),
                )


def _file_meta(path: Path) -> str:
    """Short meta string for a file completion."""
    try:
        size = path.stat().st_size
        if size > 1_000_000:
            return f"{size // 1_000_000}MB"
        if size > 1_000:
            return f"{size // 1_000}KB"
        return f"{size}B"
    except OSError:
        return ""


def _mtime_str(path: Path) -> str:
    """Format mtime as YYYY-MM-DD for display."""
    try:
        import datetime
        ts = path.stat().st_mtime
        return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
    except OSError:
        return ""
