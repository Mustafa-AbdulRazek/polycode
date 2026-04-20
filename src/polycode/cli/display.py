"""
Display utilities — all terminal rendering lives here.

Never import Rich directly outside this module (except for type annotations).
This keeps the rendering logic in one place and easy to swap.
"""

from __future__ import annotations

import sys

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

# On Windows the default console codepage is often cp1252, which can't encode
# Unicode arrows and box-drawing characters that Rich uses.  Switch stdout to
# UTF-8 so those characters survive the round-trip to the terminal.
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

# ── Shared console ────────────────────────────────────────────────────────────

THEME = Theme(
    {
        "info":     "cyan",
        "warn":     "yellow",
        "error":    "bold red",
        "success":  "bold green",
        "dim":      "dim",
        "model":    "bold magenta",
        "tool":     "bold yellow",
        "cost":     "bold cyan",
        "prompt":   "bold white",
    }
)

console = Console(theme=THEME, highlight=True)


# ── Welcome banner ────────────────────────────────────────────────────────────

def welcome(version: str, model_name: str, local_mode: bool, sandbox: bool) -> None:
    flags: list[str] = []
    if local_mode:
        flags.append("[green]LOCAL[/green]")
    if sandbox:
        flags.append("[yellow]SANDBOX[/yellow]")
    flag_str = "  " + " ".join(flags) if flags else ""

    console.print(
        Panel(
            f"[bold cyan]polycode[/bold cyan] [dim]v{version}[/dim]{flag_str}\n"
            f"Model: [model]{model_name}[/model]   "
            "[dim]Type /help for commands | /model <name> to switch | exit to quit[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )


# ── Turn separators ───────────────────────────────────────────────────────────

def turn_header(model_name: str, task_type: str, strategy: str) -> None:
    label = f" {model_name} · {task_type}"
    if strategy == "plan":
        label += " · PLAN MODE"
    console.print(Rule(label, style="dim cyan"))


def response_separator() -> None:
    console.print()


# ── Streaming live block ──────────────────────────────────────────────────────

class StreamRenderer:
    """
    Context manager that renders streaming LLM tokens with Rich Live.

    Usage:
        async with StreamRenderer(console) as renderer:
            async for token in stream:
                await renderer.feed(token)
    """

    def __init__(self, con: Console | None = None) -> None:
        self._console = con or console
        self._buffer = ""
        self._live: Live | None = None

    def __enter__(self) -> "StreamRenderer":
        self._live = Live(
            Markdown(""),
            console=self._console,
            refresh_per_second=20,
            vertical_overflow="visible",
        )
        self._live.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        if self._live:
            self._live.__exit__(*args)
            self._live = None

    def feed(self, token: str) -> None:
        """Append a token and refresh the display."""
        self._buffer += token
        if self._live:
            self._live.update(Markdown(self._buffer))

    def get_content(self) -> str:
        return self._buffer


# ── Tool call display ─────────────────────────────────────────────────────────

def show_tool_call(name: str, args: dict) -> None:
    import json
    args_str = json.dumps(args, indent=2, default=str)
    if len(args_str) > 400:
        args_str = args_str[:400] + "\n  …"
    console.print(
        f"  [tool]⚡ {name}[/tool]  [dim]{args_str[:80].replace(chr(10), ' ')}[/dim]"
    )


def show_tool_result(name: str, result: str, elapsed_ms: int = 0) -> None:
    time_str = f"  {elapsed_ms}ms" if elapsed_ms else ""
    preview = result.replace("\n", " ")[:120]
    console.print(f"  [dim]↳ {preview}…[/dim]{time_str}")


# ── Status bar items ──────────────────────────────────────────────────────────

def show_cost_summary(summary: str) -> None:
    console.print(f"  [cost]{summary}[/cost]")


def show_routing(model: str, task_type: str, reasoning: str) -> None:
    console.print(
        f"  [dim]Router → [model]{model}[/model]  {task_type}  {reasoning}[/dim]"
    )


# ── Session list ──────────────────────────────────────────────────────────────

def show_session_list(sessions: list) -> None:  # type: ignore[type-arg]
    if not sessions:
        console.print("[dim]No saved sessions found.[/dim]")
        return

    table = Table(show_header=True, header_style="bold cyan", box=None)
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Date", style="dim")
    table.add_column("Branch", style="dim")
    table.add_column("State / Next step", style="white")

    for s in sessions:
        state = ""
        if s.summary:
            state = s.summary.current_state[:60] or (
                s.summary.next_steps[0][:60] if s.summary.next_steps else ""
            )
        table.add_row(
            s.session_id,
            s.updated_at[:16],
            s.git_branch or "–",
            state or "–",
        )

    console.print(table)


# ── Help ──────────────────────────────────────────────────────────────────────

HELP_TEXT = """
[bold cyan]polycode commands[/bold cyan]

  [bold]/model <name>[/bold]     Switch to a specific model (overrides Router Agent)
  [bold]/model auto[/bold]       Return control to the Router Agent
  [bold]/models[/bold]           List all configured models
  [bold]/plan[/bold]             Toggle plan mode (agent shows plan before acting)
  [bold]/agents[/bold]           List running background subagents
  [bold]/summarize[/bold]        Run the Summarizer Agent now
  [bold]/resume[/bold]           Browse and resume a past session
  [bold]/resume <id>[/bold]      Resume a specific session by ID
  [bold]/save[/bold]             Save session summary to disk
  [bold]/cost[/bold]             Show token usage and estimated cost
  [bold]/undo[/bold]             Revert the last file edit
  [bold]/undo <n>[/bold]         Revert the last n file edits
  [bold]/diff[/bold]             Show all file changes made this session
  [bold]/sandbox on|off[/bold]   Toggle Docker sandbox for bash commands
  [bold]/local[/bold]            Switch to local-only model routing
  [bold]/permissions[/bold]      View and edit permission settings
  [bold]/context[/bold]          Show current context window utilisation
  [bold]/clear[/bold]            Reset conversation (keep project context)
  [bold]/help[/bold]             Show this help

  [bold]@<filename>[/bold]       Inject file contents into your message
  [bold]exit / quit[/bold]       Save session and exit
"""


def show_help() -> None:
    console.print(Panel(HELP_TEXT, title="Help", border_style="cyan", padding=(0, 2)))
