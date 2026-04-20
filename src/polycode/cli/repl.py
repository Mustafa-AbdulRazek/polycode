"""
Main REPL loop.

Flow per turn:
  1. Read user input (with @-file expansion).
  2. Check for /commands — handle and loop if found.
  3. Check if context needs rolling summarisation.
  4. Call Router Agent → get RoutingDecision.
  5. Call Orchestrator → stream response.
  6. Display token usage.
  7. Check if session should be auto-saved.
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style

from polycode.agent.context import ContextManager, TokenUsage
from polycode.agent.orchestrator import Orchestrator
from polycode.agent.router import RoutingDecision, route
from polycode.cli import display
from polycode.cli.commands import REPLState, handle
from polycode.config.settings import Settings
from polycode.memory import session as session_mod
from polycode.memory import summarizer
from polycode.memory.project_ctx import build_system_context
from polycode.memory.session import Session
from polycode.tools.permissions import PermissionGate

# Auto-save every N turns
AUTO_SAVE_EVERY = 10

# ── prompt_toolkit style ──────────────────────────────────────────────────────

_PT_STYLE = Style.from_dict(
    {
        "prompt":        "bold ansicyan",
        "bottom-toolbar":"bg:#1a1a2e #888888",
        "bottom-toolbar.model": "bg:#1a1a2e bold ansimagenta",
        "bottom-toolbar.cost":  "bg:#1a1a2e bold ansicyan",
        "bottom-toolbar.sep":   "bg:#1a1a2e #444444",
    }
)

# ── @-file expansion ──────────────────────────────────────────────────────────

_AT_FILE_RE = re.compile(r"@(\S+)")


def _expand_at_mentions(text: str) -> str:
    """Replace @filename tokens with the file's contents."""
    def _replace(match: re.Match[str]) -> str:
        path = Path(match.group(1))
        if path.exists() and path.is_file():
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
                return f"\n```\n# {path}\n{content}\n```\n"
            except OSError:
                return match.group(0)
        return match.group(0)

    return _AT_FILE_RE.sub(_replace, text)


# ── Input session (created once, re-used every turn) ─────────────────────────

def _make_session(settings: Settings) -> PromptSession:
    """Build a PromptSession with history, completion, and auto-suggest."""
    from polycode.cli.completer import PolycodeCompleter

    history_file = Path(".polycode/history")
    history_file.parent.mkdir(parents=True, exist_ok=True)

    return PromptSession(
        completer=PolycodeCompleter(settings),
        history=FileHistory(str(history_file)),
        auto_suggest=AutoSuggestFromHistory(),
        style=_PT_STYLE,
        complete_while_typing=True,
        enable_history_search=True,   # Ctrl+R
        mouse_support=False,
    )


def _make_toolbar(state_ref: list) -> Any:
    """
    Return a callable for prompt_toolkit's bottom_toolbar.

    state_ref is a 1-element list so we can mutate it from the REPL loop
    without a closure capture issue.
    """
    def _toolbar() -> HTML:
        state: REPLState | None = state_ref[0]
        if state is None:
            return HTML("")

        model = state.force_model or (
            state.current_decision.model_name if state.current_decision else "auto"
        )
        tokens = state.usage.total
        model_id = state.current_decision.model_id if state.current_decision else ""
        cost = state.usage.estimate_cost(model_id)
        util = state.ctx_mgr.utilisation(state.messages)

        # Context bar: fill with blocks proportional to utilisation
        BAR_WIDTH = 10
        filled = int(util * BAR_WIDTH)
        ctx_bar = "#" * filled + "-" * (BAR_WIDTH - filled)
        ctx_color = "ansired" if util > 0.85 else ("ansiyellow" if util > 0.6 else "ansigreen")

        flags = ""
        if state.local_mode:
            flags += "  LOCAL"
        if state.sandbox_mode:
            flags += "  SANDBOX"
        if state.plan_mode:
            flags += "  PLAN"

        # Running agents indicator
        agents_str = ""
        if state.subagent_pool:
            n = state.subagent_pool.running_count()
            if n > 0:
                agents_str = f"  <ansiyellow>agents:{n}</ansiyellow>"

        return HTML(
            f'<bottom-toolbar>'
            f'  <bottom-toolbar.model>{model}</bottom-toolbar.model>'
            f'  <bottom-toolbar.sep> | </bottom-toolbar.sep>'
            f'  <bottom-toolbar.cost>{tokens:,} tok  ${cost:.4f}</bottom-toolbar.cost>'
            f'  <bottom-toolbar.sep> | </bottom-toolbar.sep>'
            f'  ctx <{ctx_color}>[{ctx_bar}]</{ctx_color}> {util:.0%}'
            f'{agents_str}'
            f'{flags}'
            f'</bottom-toolbar>'
        )

    return _toolbar


async def _read_input(pt_session: PromptSession, toolbar_fn: Any) -> str:
    """Read one line of user input via prompt_toolkit. Returns '' on EOF."""
    try:
        return await pt_session.prompt_async(
            HTML("<prompt>> </prompt>"),
            bottom_toolbar=toolbar_fn,
            style=_PT_STYLE,
        )
    except EOFError:
        return "exit"
    except KeyboardInterrupt:
        return ""


# ── REPL ──────────────────────────────────────────────────────────────────────

async def run(
    settings: Settings,
    resume_id: str = "",
    one_shot: str = "",
) -> None:
    """
    Start the interactive REPL.

    Args:
        settings: Loaded application settings.
        resume_id: Session ID to resume (empty = new session).
        one_shot: If set, run this single prompt and exit.
    """
    # ── Tool registration (import triggers @tool decorators) ──────────────────
    import polycode.tools.files       # noqa: F401
    import polycode.tools.bash        # noqa: F401
    import polycode.tools.search      # noqa: F401
    import polycode.tools.git_tools   # noqa: F401
    import polycode.tools.web         # noqa: F401
    import polycode.tools.agent_tools # noqa: F401 — registers spawn_agent, get_agent_result, list_agents
    import polycode.memory.repomap    # noqa: F401 — registers get_repo_map + find_symbol tools

    # ── Session setup ─────────────────────────────────────────────────────────
    if resume_id:
        session = session_mod.load(resume_id)
        if session is None:
            display.console.print(f"[error]Session '{resume_id}' not found.[/error]")
            session = Session(project_root=str(Path.cwd()))
    else:
        session = Session(project_root=str(Path.cwd()))

    session.capture_git_state()
    if not session.git_commit_start:
        session.git_commit_start = session.git_commit_end

    # ── Build repo map (background — don't block startup) ────────────────────
    from polycode.memory import repomap as repomap_mod

    repo_map_text = ""
    try:
        rm = repomap_mod.RepoMap(Path(session.project_root))
        n_files = rm.build()
        repomap_mod.set_instance(rm)
        stats = rm.stats()
        if not one_shot:
            display.console.print(
                f"[dim]Repo map: {stats['files']} files, "
                f"{stats['symbols']} symbols indexed.[/dim]"
            )
        if stats["symbols"] > 0:
            repo_map_text = rm.text(max_chars=15_000)
    except Exception as exc:
        display.console.print(f"[dim]Repo map skipped: {exc}[/dim]")

    # ── Build initial message list ────────────────────────────────────────────
    messages: list[dict[str, Any]] = list(session.messages)  # copy

    # Project context (AGENT.md / .polycodeignore)
    project_ctx = build_system_context(Path(session.project_root))

    system_content = ""
    if project_ctx:
        system_content = project_ctx + "\n\n"

    # Inject repo map — always present so model understands codebase structure
    if repo_map_text:
        system_content += "## Codebase Symbol Map\n\n" + repo_map_text + "\n\n"

    # Inject resume context if resuming
    if resume_id and session.summary:
        resume_ctx = session.build_resume_context()
        system_content += resume_ctx

    if system_content and not messages:
        messages = [{"role": "system", "content": system_content}]

    # ── Infrastructure ────────────────────────────────────────────────────────
    usage = TokenUsage()
    ctx_mgr = ContextManager(
        context_window=200_000,  # updated per model after routing
    )

    gate = PermissionGate(
        permissions=settings.permissions,
        path_rules=settings.permission_path_rules,
        console=display.console,
    )

    # ── Subagent pool ─────────────────────────────────────────────────────────
    from polycode.agent.subagents import SubagentPool, set_pool

    subagent_pool = SubagentPool(
        settings=settings,
        permission_gate=gate,
        parent_usage=usage,
    )
    set_pool(subagent_pool)

    # Streaming callback: feeds tokens to StreamRenderer
    _renderer: display.StreamRenderer | None = None

    async def stream_token(token: str) -> None:
        if _renderer:
            _renderer.feed(token)

    orchestrator = Orchestrator(
        permission_gate=gate,
        context_mgr=ctx_mgr,
        usage=usage,
        token_stream_callback=stream_token,
    )

    # Infer initial model for display — prefer local model name in --local mode
    if settings.local_mode:
        local_names = settings.local_model_names()
        initial_model_name = local_names[0] if local_names else "local"
    else:
        default_model = settings.default_model_def()
        initial_model_name = default_model.name if default_model else "auto"

    state = REPLState(
        settings=settings,
        session=session,
        messages=messages,
        usage=usage,
        ctx_mgr=ctx_mgr,
        local_mode=settings.local_mode,
        sandbox_mode=settings.sandbox_mode,
        subagent_pool=subagent_pool,
    )

    # ── One-shot mode ─────────────────────────────────────────────────────────
    if one_shot:
        await _process_turn(one_shot, state, orchestrator, _renderer, settings)
        await _auto_save(state, settings, force=True)
        return

    # ── prompt_toolkit session (created once, reused every turn) ─────────────
    # Only initialised for interactive mode — prompt_toolkit crashes on
    # non-Windows terminals (e.g. Git Bash / MSYS2) when created unconditionally.
    state_ref: list[REPLState | None] = [state]
    pt_session = _make_session(settings)
    toolbar_fn = _make_toolbar(state_ref)

    # ── Welcome ───────────────────────────────────────────────────────────────
    display.welcome(
        version="0.1.0",
        model_name=initial_model_name,
        local_mode=settings.local_mode,
        sandbox=settings.sandbox_mode,
    )
    if resume_id and session.summary:
        display.console.print(
            f"\n[dim]Resuming session {session.session_id}. "
            "Context loaded.[/dim]\n"
        )

    # ── Interactive loop ──────────────────────────────────────────────────────
    turn_count = 0

    while True:
        # Keep toolbar state_ref in sync
        state_ref[0] = state
        try:
            raw = await _read_input(pt_session, toolbar_fn)
        except KeyboardInterrupt:
            display.console.print("\n[dim]Interrupted. Type 'exit' to quit.[/dim]")
            continue

        raw = raw.strip()
        if not raw:
            continue

        if raw.lower() in ("exit", "quit"):
            display.console.print("[dim]Saving session…[/dim]")
            await _auto_save(state, settings, force=True)
            display.console.print("[dim]Goodbye.[/dim]")
            break

        # /command handling
        handled = await handle(raw, state)
        if handled:
            continue

        # Regular message
        await _process_turn(raw, state, orchestrator, None, settings)

        turn_count += 1
        session.total_turns = turn_count

        # Rolling summarise if context is filling up
        if ctx_mgr.should_summarise(state.messages):
            display.console.print(
                "[dim]Context window reaching limit — running rolling summariser…[/dim]"
            )
            summary_text = await summarizer.rolling_summarise(state.messages, settings)
            if summary_text:
                state.messages = ctx_mgr.inject_summary(state.messages, summary_text)

        # Auto-save
        if turn_count % AUTO_SAVE_EVERY == 0:
            await _auto_save(state, settings, force=False)


# ── Turn processing ───────────────────────────────────────────────────────────

async def _process_turn(
    raw_input: str,
    state: REPLState,
    orchestrator: Orchestrator,
    renderer: display.StreamRenderer | None,
    settings: Settings,
) -> None:
    """Route, execute, and display one user turn."""
    # Expand @-mentions
    user_message = _expand_at_mentions(raw_input)

    # Route
    try:
        decision = await route(
            user_message=user_message,
            settings=settings,
            force_model=state.force_model,
            force_local=state.local_mode,
        )
        state.current_decision = decision
    except Exception as exc:
        display.console.print(f"[error]Router failed: {exc}[/error]")
        return

    # Update context window size for this model
    model_def = settings.get_model(decision.model_name)
    if model_def:
        state.ctx_mgr.context_window = model_def.context_window

    display.show_routing(
        decision.model_name, decision.task_type, decision.reasoning
    )
    display.turn_header(decision.model_name, decision.task_type, decision.strategy)

    # Stream and execute
    with display.StreamRenderer(display.console) as rend:
        # Patch stream callback onto orchestrator for this turn
        async def _cb(token: str) -> None:
            rend.feed(token)

        orchestrator._stream_cb = _cb  # type: ignore[attr-defined]

        try:
            _, state.messages = await orchestrator.run(
                user_message=user_message,
                messages=state.messages,
                decision=decision,
                plan_mode=state.plan_mode,
            )
        except Exception as exc:
            display.console.print(f"[error]Agent error: {exc}[/error]")
            return

    display.response_separator()
    display.show_cost_summary(state.usage.format_summary(decision.model_id))


# ── Auto-save ─────────────────────────────────────────────────────────────────

async def _auto_save(state: REPLState, settings: Settings, force: bool) -> None:
    """Save session (with full summary on forced save, metadata-only otherwise)."""
    state.session.messages = state.messages

    if force:
        try:
            summary = await summarizer.full_summarise(state.session, settings)
            if summary:
                state.session.summary = summary
        except Exception as exc:
            display.console.print(f"[dim]Summarizer skipped: {exc}[/dim]")

    session_mod.save(state.session)
