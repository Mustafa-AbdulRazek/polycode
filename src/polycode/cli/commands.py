"""
/command handlers for the REPL.

Each handler receives the REPLState and returns True if the command was
handled (even if it failed), False if the input should be treated as a
regular message to the agent.
"""

from __future__ import annotations

import asyncio
import shlex
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from polycode.cli import display
from polycode.tools.files import get_undo_stack, undo_last

if TYPE_CHECKING:
    from polycode.agent.context import ContextManager, TokenUsage
    from polycode.agent.router import RoutingDecision
    from polycode.agent.subagents import SubagentPool
    from polycode.config.settings import Settings
    from polycode.memory.session import Session


@dataclass
class REPLState:
    """All mutable state shared between the REPL loop and command handlers."""

    settings: "Settings"
    session: "Session"
    messages: list[dict[str, Any]]
    usage: "TokenUsage"
    ctx_mgr: "ContextManager"
    current_decision: "RoutingDecision | None" = None
    force_model: str = ""          # "" means use Router Agent
    plan_mode: bool = False
    local_mode: bool = False
    sandbox_mode: bool = False
    # Track files modified this session for /diff
    modified_files: set[str] = field(default_factory=set)
    subagent_pool: "SubagentPool | None" = None


# ── Dispatcher ────────────────────────────────────────────────────────────────

async def handle(raw: str, state: REPLState) -> bool:
    """
    Attempt to handle `raw` as a /command.
    Returns True if handled, False if not a command.
    """
    stripped = raw.strip()
    if not stripped.startswith("/"):
        return False

    parts = shlex.split(stripped[1:]) if stripped[1:] else []
    cmd = parts[0].lower() if parts else ""
    args = parts[1:]

    handlers = {
        "help":        _cmd_help,
        "model":       _cmd_model,
        "models":      _cmd_models,
        "plan":        _cmd_plan,
        "cost":        _cmd_cost,
        "context":     _cmd_context,
        "undo":        _cmd_undo,
        "diff":        _cmd_diff,
        "clear":       _cmd_clear,
        "save":        _cmd_save,
        "resume":      _cmd_resume,
        "summarize":   _cmd_summarize,
        "summarise":   _cmd_summarize,
        "sandbox":     _cmd_sandbox,
        "local":       _cmd_local,
        "permissions": _cmd_permissions,
        "agents":      _cmd_agents,
        "agent":       _cmd_agent,
    }

    handler = handlers.get(cmd)
    if handler is None:
        display.console.print(f"[warn]Unknown command: /{cmd}  (type /help for help)[/warn]")
        return True

    await handler(args, state)
    return True


# ── Individual handlers ───────────────────────────────────────────────────────

async def _cmd_help(_args: list[str], _state: REPLState) -> None:
    display.show_help()


async def _cmd_model(args: list[str], state: REPLState) -> None:
    if not args:
        current = state.force_model or "auto (Router Agent)"
        display.console.print(f"Current model: [model]{current}[/model]")
        return

    name = args[0].lower()
    if name == "auto":
        state.force_model = ""
        display.console.print("[info]Router Agent is now selecting the model.[/info]")
        return

    m = state.settings.get_model(name)
    if m is None:
        available = ", ".join(state.settings.models.keys())
        display.console.print(
            f"[error]Unknown model: '{name}'[/error]\n"
            f"[dim]Available: {available}[/dim]"
        )
        return

    state.force_model = name
    display.console.print(f"[success]Switched to [model]{name}[/model] ({m.model})[/success]")


async def _cmd_models(_args: list[str], state: REPLState) -> None:
    from rich.table import Table

    table = Table(show_header=True, header_style="bold cyan", box=None)
    table.add_column("Name", style="cyan")
    table.add_column("Model ID", style="dim")
    table.add_column("Strengths")
    table.add_column("Cost", style="dim")
    table.add_column("Local", style="dim")

    for name, m in state.settings.models.items():
        local_str = "✓" if m.local else "–"
        table.add_row(
            name,
            m.model,
            ", ".join(m.strengths[:3]),
            m.cost_tier,
            local_str,
        )

    display.console.print(table)


async def _cmd_plan(_args: list[str], state: REPLState) -> None:
    state.plan_mode = not state.plan_mode
    status = "ON" if state.plan_mode else "OFF"
    display.console.print(f"[info]Plan mode: {status}[/info]")


async def _cmd_cost(_args: list[str], state: REPLState) -> None:
    model_id = ""
    if state.current_decision:
        model_id = state.current_decision.model_id
    display.show_cost_summary(state.usage.format_summary(model_id))


async def _cmd_context(_args: list[str], state: REPLState) -> None:
    util = state.ctx_mgr.utilisation(state.messages)
    avail = state.ctx_mgr.available_tokens(state.messages)
    total = state.ctx_mgr.context_window
    used = int(util * total)
    display.console.print(
        f"[info]Context: {used:,} / {total:,} tokens ({util:.1%} used)  "
        f"— {avail:,} available for response[/info]"
    )


async def _cmd_undo(args: list[str], _state: REPLState) -> None:
    n = int(args[0]) if args and args[0].isdigit() else 1
    results = undo_last(n)
    for r in results:
        display.console.print(f"[success]{r}[/success]")


async def _cmd_diff(_args: list[str], _state: REPLState) -> None:
    from pathlib import Path as _Path
    from polycode.cli.diff_viewer import render_edit_diff

    stack = get_undo_stack()
    if not stack:
        display.console.print("[dim]No file changes recorded this session.[/dim]")
        return

    # Show a diff for each unique file (most recent edit vs original)
    seen: dict[str, str] = {}   # path -> original content
    for path, original in stack:
        key = str(path)
        if key not in seen:
            seen[key] = original  # first entry is oldest (original)

    for key, original in seen.items():
        try:
            current = _Path(key).read_text(encoding="utf-8", errors="replace")
            render_edit_diff(key, original, current, display.console)
        except OSError:
            display.console.print(f"  [success]modified[/success]  {key}")


async def _cmd_clear(_args: list[str], state: REPLState) -> None:
    # Keep the system message, clear conversation
    state.messages = [m for m in state.messages if m.get("role") == "system"]
    display.console.print("[dim]Conversation cleared. Project context retained.[/dim]")


async def _cmd_save(_args: list[str], state: REPLState) -> None:
    from polycode.config.settings import get_settings
    from polycode.memory import session as session_mod
    from polycode.memory import summarizer

    display.console.print("[dim]Running Summarizer Agent…[/dim]")
    settings = get_settings()
    try:
        summary = await summarizer.full_summarise(state.session, settings)
        if summary:
            state.session.summary = summary
    except Exception as exc:
        display.console.print(f"[warn]Summarizer failed: {exc}[/warn]")

    state.session.messages = state.messages
    path = session_mod.save(state.session)
    display.console.print(f"[success]Session saved → {path}[/success]")


async def _cmd_resume(args: list[str], state: REPLState) -> None:
    from polycode.memory import session as session_mod

    if not args:
        sessions = session_mod.list_sessions()
        display.show_session_list(sessions)
        if sessions:
            display.console.print(
                "[dim]Use /resume <id> to load a session.[/dim]"
            )
        return

    sid = args[0]
    loaded = session_mod.load(sid)
    if loaded is None:
        display.console.print(f"[error]Session '{sid}' not found.[/error]")
        return

    resume_ctx = loaded.build_resume_context()
    state.session = loaded
    state.messages = loaded.messages.copy() if loaded.messages else []

    # Inject resume context as a system message
    state.messages.insert(
        0,
        {"role": "system", "content": resume_ctx},
    )
    display.console.print(
        f"[success]Resumed session {loaded.session_id} "
        f"(branch: {loaded.git_branch or 'unknown'})[/success]"
    )
    if loaded.summary and loaded.summary.next_steps:
        display.console.print(
            f"[dim]Suggested next step: {loaded.summary.next_steps[0]}[/dim]"
        )


async def _cmd_summarize(_args: list[str], state: REPLState) -> None:
    from polycode.config.settings import get_settings
    from polycode.memory import summarizer

    display.console.print("[dim]Running Summarizer Agent (full)…[/dim]")
    settings = get_settings()
    state.session.messages = state.messages
    summary = await summarizer.full_summarise(state.session, settings)
    if summary:
        state.session.summary = summary
        display.console.print("[success]Summary complete.[/success]")
        if summary.current_state:
            display.console.print(f"[dim]{summary.current_state}[/dim]")
        if summary.next_steps:
            display.console.print(
                "[dim]Next steps: " + " | ".join(summary.next_steps[:3]) + "[/dim]"
            )
    else:
        display.console.print("[warn]Summarizer returned no output.[/warn]")


async def _cmd_sandbox(args: list[str], state: REPLState) -> None:
    if args and args[0] in ("on", "off"):
        state.sandbox_mode = args[0] == "on"
        state.settings.sandbox_mode = state.sandbox_mode
    status = "ON" if state.sandbox_mode else "OFF"
    display.console.print(f"[info]Sandbox mode: {status}[/info]")


async def _cmd_local(_args: list[str], state: REPLState) -> None:
    state.local_mode = not state.local_mode
    state.settings.local_mode = state.local_mode
    local_names = ", ".join(state.settings.local_model_names())
    status = f"ON — using local models only ({local_names})" if state.local_mode else "OFF"
    display.console.print(f"[info]Local mode: {status}[/info]")


async def _cmd_permissions(_args: list[str], _state: REPLState) -> None:
    from rich.table import Table

    table = Table(show_header=True, header_style="bold cyan", box=None)
    table.add_column("Tool")
    table.add_column("Level")

    from polycode.tools.registry import get_registry
    for name, td in sorted(get_registry().items()):
        level_style = {
            "auto": "dim",
            "ask_once": "yellow",
            "always_ask": "red",
            "deny": "bold red",
        }.get(td.permission_level, "white")
        table.add_row(name, f"[{level_style}]{td.permission_level}[/{level_style}]")

    display.console.print(table)


async def _cmd_agents(_args: list[str], state: REPLState) -> None:
    """Show all subagents and their status."""
    from rich.table import Table

    pool = state.subagent_pool
    if pool is None:
        display.console.print("[dim]No subagent pool active.[/dim]")
        return

    tasks = pool.list_all()
    if not tasks:
        display.console.print("[dim]No subagents spawned this session.[/dim]")
        return

    table = Table(show_header=True, header_style="bold cyan", box=None)
    table.add_column("ID", style="cyan")
    table.add_column("Status")
    table.add_column("Model", style="dim")
    table.add_column("Elapsed", justify="right", style="dim")
    table.add_column("In", justify="right", style="dim")
    table.add_column("Out", justify="right", style="dim")
    table.add_column("Task")

    for t in tasks:
        elapsed = f"{t.elapsed_s:.1f}s"
        desc = t.description[:50] + ("…" if len(t.description) > 50 else "")
        table.add_row(
            t.id,
            t.status_display(),
            t.model_name,
            elapsed,
            str(t.input_tokens),
            str(t.output_tokens),
            desc,
        )

    display.console.print(table)
    running = pool.running_count()
    display.console.print(
        f"[dim]{len(tasks)} agent(s) total — {running} running.[/dim]"
    )


async def _cmd_agent(args: list[str], state: REPLState) -> None:
    """
    /agent <subcommand> [args]

    Subcommands:
      spawn <task>       — start a subagent (runs in background)
      result <id>        — wait for and print a subagent's result
      kill <id>          — cancel a running subagent
    """
    if not args:
        display.console.print(
            "[dim]Usage: /agent spawn <task> | /agent result <id> | /agent kill <id>[/dim]"
        )
        return

    sub = args[0].lower()
    rest = args[1:]

    pool = state.subagent_pool
    if pool is None:
        display.console.print("[error]Subagent pool not initialised.[/error]")
        return

    if sub == "spawn":
        if not rest:
            display.console.print("[warn]Usage: /agent spawn <task description>[/warn]")
            return
        task = " ".join(rest)
        agent_id = pool.spawn(description=task)
        display.console.print(
            f"[success]Subagent [cyan]{agent_id}[/cyan] started.[/success]\n"
            f"[dim]{task[:100]}[/dim]\n"
            f"[dim]Use /agent result {agent_id} to collect the result.[/dim]"
        )

    elif sub in ("result", "wait"):
        if not rest:
            display.console.print("[warn]Usage: /agent result <id>[/warn]")
            return
        agent_id = rest[0]
        display.console.print(f"[dim]Waiting for subagent {agent_id}…[/dim]")
        result = await pool.wait(agent_id)
        display.console.print(result)

    elif sub == "kill":
        if not rest:
            display.console.print("[warn]Usage: /agent kill <id>[/warn]")
            return
        agent_id = rest[0]
        killed = pool.kill(agent_id)
        if killed:
            display.console.print(f"[success]Subagent {agent_id} cancelled.[/success]")
        else:
            display.console.print(f"[warn]Subagent {agent_id} not found or already done.[/warn]")

    else:
        display.console.print(
            f"[warn]Unknown subcommand '{sub}'. "
            "Use: spawn | result | kill[/warn]"
        )
