"""
Diff viewer — renders colored unified diffs in the terminal.

Called by the permission gate when the tool is `edit_file` or `apply_patch`,
so the user sees exactly what will change before approving.

Output uses Rich's Syntax highlighter with a custom "diff" lexer so added
lines are green and removed lines are red, matching familiar git-diff colours.
"""

from __future__ import annotations

import difflib
from pathlib import Path

from rich.console import Console
from rich.padding import Padding
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text


def render_edit_diff(
    path: str,
    old_str: str,
    new_str: str,
    console: Console,
    context_lines: int = 3,
) -> None:
    """
    Render a colored diff of old_str → new_str for the given file.

    Shows:
      - File path header
      - Unified diff with context, red for removed, green for added
      - Line count summary (+N / -N)
    """
    old_lines = old_str.splitlines(keepends=True)
    new_lines = new_str.splitlines(keepends=True)

    diff = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=context_lines,
            lineterm="",
        )
    )

    if not diff:
        console.print(Padding("[dim]No textual change.[/dim]", (0, 2)))
        return

    diff_text = "\n".join(diff)

    # Cap very long diffs so the screen isn't flooded
    MAX_LINES = 80
    diff_lines = diff_text.splitlines()
    truncated = False
    if len(diff_lines) > MAX_LINES:
        diff_text = "\n".join(diff_lines[:MAX_LINES])
        truncated = True

    added   = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---"))

    summary = Text()
    summary.append(f"+{added} ", style="bold green")
    summary.append(f"-{removed}", style="bold red")
    if truncated:
        summary.append(f"  (showing first {MAX_LINES} lines)", style="dim")

    title = Text()
    title.append("diff  ", style="dim")
    title.append(path, style="bold cyan")
    title.append("  ")
    title.append_text(summary)

    console.print(
        Panel(
            Syntax(
                diff_text,
                "diff",
                theme="monokai",
                background_color="default",
                line_numbers=False,
                word_wrap=False,
            ),
            title=title,
            border_style="cyan",
            padding=(0, 1),
        )
    )


def render_patch_diff(path: str, unified_diff: str, console: Console) -> None:
    """
    Render a pre-computed unified diff for `apply_patch`.
    """
    diff_lines = unified_diff.splitlines()
    added   = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---"))

    summary = Text()
    summary.append(f"+{added} ", style="bold green")
    summary.append(f"-{removed}", style="bold red")

    console.print(
        Panel(
            Syntax(
                unified_diff[:4000] + ("\n…" if len(unified_diff) > 4000 else ""),
                "diff",
                theme="monokai",
                background_color="default",
            ),
            title=Text.from_markup(f"[bold cyan]patch {path}[/bold cyan]  ") + summary,
            border_style="cyan",
            padding=(0, 1),
        )
    )


def render_session_diff(session_diff: str, console: Console) -> None:
    """
    Render the cumulative git diff for all changes made this session.
    Used by the /diff command.
    """
    if not session_diff.strip():
        console.print("[dim]No changes recorded this session.[/dim]")
        return

    console.print(
        Panel(
            Syntax(
                session_diff[:8000] + ("\n…" if len(session_diff) > 8000 else ""),
                "diff",
                theme="monokai",
                background_color="default",
            ),
            title="[bold cyan]Session changes[/bold cyan]",
            border_style="cyan",
            padding=(0, 1),
        )
    )
