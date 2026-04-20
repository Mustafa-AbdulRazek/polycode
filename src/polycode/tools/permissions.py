"""
Permission gate — sits in front of every destructive tool call.

Levels:
  auto        — execute silently, log it
  ask_once    — prompt first time in the session, remember the answer
  always_ask  — prompt every single time, no memory
  deny        — never execute

All decisions are appended to .polycode/audit.log.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

if TYPE_CHECKING:
    from polycode.tools.registry import ToolDef

log = logging.getLogger(__name__)

VALID_LEVELS = {"auto", "ask_once", "always_ask", "deny"}


@dataclass
class PermissionGate:
    """
    Evaluates and enforces tool permissions for a single session.

    Instantiated once per session. Holds per-session grant cache so
    ask_once only prompts once per tool per session.
    """

    permissions: dict[str, str]           # tool_name → level
    path_rules: list[dict[str, str]]      # [{path: pattern, tool: level}, ...]
    console: Console
    audit_log: Path = field(default_factory=lambda: Path(".polycode/audit.log"))

    # Session-scoped grant cache: tool_name → True/False
    _session_grants: dict[str, bool] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────────

    async def check(self, td: ToolDef, args: dict[str, Any]) -> bool:
        """Return True if the tool call is allowed to proceed."""
        level = self._resolve_level(td.name, args)

        if level == "deny":
            self._audit(td.name, args, "denied-policy")
            self.console.print(
                f"[red]✗ Tool [bold]{td.name}[/bold] is blocked by policy.[/red]"
            )
            return False

        if level == "auto":
            self._audit(td.name, args, "auto-approved")
            return True

        if level == "ask_once" and td.name in self._session_grants:
            outcome = "session-approved" if self._session_grants[td.name] else "session-denied"
            self._audit(td.name, args, outcome)
            return self._session_grants[td.name]

        # Need to prompt the user
        approved = await self._prompt(td, args, level)

        if level == "ask_once":
            self._session_grants[td.name] = approved

        self._audit(td.name, args, "approved" if approved else "user-denied")
        return approved

    def grant_session(self, tool_name: str, allowed: bool = True) -> None:
        """Pre-grant or pre-deny a tool for this session (used by /permissions)."""
        self._session_grants[tool_name] = allowed

    def revoke_session(self, tool_name: str) -> None:
        """Remove session-level grant so the next call prompts again."""
        self._session_grants.pop(tool_name, None)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _resolve_level(self, tool_name: str, args: dict[str, Any]) -> str:
        """
        Determine the effective permission level for this call.
        Path-based rules take precedence over category defaults.
        """
        # Check path-based rules first (first match wins)
        path_arg = args.get("path") or args.get("file") or args.get("cwd") or ""
        if path_arg:
            for rule in self.path_rules:
                pattern = rule.get("path", "")
                if pattern and Path(str(path_arg)).match(pattern):
                    if tool_name in rule:
                        return rule[tool_name]

        level = self.permissions.get(tool_name, "ask_once")
        return level if level in VALID_LEVELS else "ask_once"

    async def _prompt(self, td: ToolDef, args: dict[str, Any], level: str) -> bool:
        """Display tool preview and ask the user for approval."""
        import asyncio

        self._show_preview(td, args)

        choices = "[y]es / [n]o / [a]lways (session) / [N]ever (session)"
        if level == "always_ask":
            choices = "[y]es / [n]o"

        self.console.print(
            f"[bold yellow]  Allow {td.name}?[/]  {choices}  ",
            end="",
        )

        raw = await asyncio.to_thread(input, "")
        raw = raw.strip().lower()

        if raw in ("a", "always") and level == "ask_once":
            self._session_grants[td.name] = True
            return True
        if raw in ("n̂", "never", "N") and level == "ask_once":
            self._session_grants[td.name] = False
            return False

        return raw in ("y", "yes", "")

    def _show_preview(self, td: ToolDef, args: dict[str, Any]) -> None:
        """
        Render a preview of the tool call before asking for approval.

        For edit_file / apply_patch — show a colored diff instead of raw JSON.
        For everything else — show the JSON args panel.
        """
        # ── Diff preview for file edits ───────────────────────────────────────
        if td.name == "edit_file":
            path    = args.get("path", "?")
            old_str = args.get("old_str", "")
            new_str = args.get("new_str", "")
            try:
                from polycode.cli.diff_viewer import render_edit_diff
                render_edit_diff(path, old_str, new_str, self.console)
            except Exception:
                pass  # fall through to generic preview on error
            return

        if td.name == "apply_patch":
            path  = args.get("path", "?")
            patch = args.get("unified_diff", "")
            try:
                from polycode.cli.diff_viewer import render_patch_diff
                render_patch_diff(path, patch, self.console)
            except Exception:
                pass
            return

        # ── Generic JSON preview ──────────────────────────────────────────────
        args_text = json.dumps(args, indent=2, default=str)
        if len(args_text) > 600:
            args_text = args_text[:600] + "\n  … (truncated)"

        panel = Panel(
            Syntax(args_text, "json", theme="monokai", background_color="default"),
            title=Text.from_markup(
                f"[yellow]⚡ {td.name}[/yellow]  [dim]{td.description}[/dim]"
            ),
            border_style="yellow",
            padding=(0, 1),
        )
        self.console.print(panel)

    def _audit(self, tool_name: str, args: dict[str, Any], outcome: str) -> None:
        """Append one JSON line to the audit log."""
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "tool": tool_name,
            "outcome": outcome,
            "args": {k: str(v)[:200] for k, v in args.items()},
        }
        try:
            with self.audit_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as exc:
            log.warning("Could not write audit log: %s", exc)
