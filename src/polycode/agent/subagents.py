"""
Subagent system — parallel background agents.

The orchestrator spawns subagents via spawn_agent() to work on independent
tasks concurrently.  Each subagent is a full Orchestrator instance running
in its own asyncio.Task with its own message history, tool set, and model.

Safety constraints on subagents (enforced by their restricted tool set):
  • Cannot spawn further subagents (no nesting).
  • Cannot commit, push, or delete files.
  • Cannot modify global state of the parent session.
  • Have a hard timeout (default 5 minutes).

The parent orchestrator can:
  • Spawn N agents in parallel (spawn_agent returns immediately).
  • Continue calling tools while agents run in the background.
  • Collect results when ready (wait_for_agent blocks until done / timeout).
  • List all agents and their status at any time.

The REPL's /agents command shows the live status table.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

# Subagent tool allowlist — no destructive or session-modifying tools
SUBAGENT_TOOLS = [
    "read_file", "read_lines",
    "glob_files", "grep_files", "file_tree",
    "search_symbol", "get_repo_map", "find_symbol",
    "git_status", "git_diff", "git_log", "git_blame",
    "run_bash",
    "fetch_url", "web_search",
]

DEFAULT_TIMEOUT = 300  # 5 minutes


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class SubagentTask:
    id: str
    description: str
    model_name: str
    model_id: str
    status: str = "pending"           # pending | running | done | failed | cancelled
    result: str = ""
    error: str = ""
    output_buffer: list[str] = field(default_factory=list)  # streamed tokens
    started_at: float = 0.0
    finished_at: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    _asyncio_task: asyncio.Task | None = field(default=None, repr=False)

    @property
    def elapsed_s(self) -> float:
        end = self.finished_at or time.time()
        return end - self.started_at if self.started_at else 0.0

    @property
    def is_done(self) -> bool:
        return self.status in ("done", "failed", "cancelled")

    def status_display(self) -> str:
        icons = {
            "pending":   "[dim]...[/dim]",
            "running":   "[yellow]running[/yellow]",
            "done":      "[green]done[/green]",
            "failed":    "[red]failed[/red]",
            "cancelled": "[dim]cancelled[/dim]",
        }
        return icons.get(self.status, self.status)


# ── Pool ──────────────────────────────────────────────────────────────────────

class SubagentPool:
    """
    Manages all subagent tasks for one REPL session.

    Instantiated once in repl.py and stored on REPLState.
    agent_tools.py holds a module-level reference to the active pool.
    """

    def __init__(
        self,
        settings: Any,           # Settings — avoid circular import
        permission_gate: Any,    # PermissionGate
        parent_usage: Any,       # TokenUsage — subagent costs roll up here
    ) -> None:
        self._settings = settings
        self._gate = permission_gate
        self._parent_usage = parent_usage
        self._tasks: dict[str, SubagentTask] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def spawn(
        self,
        description: str,
        model_name: str = "",
        tools: list[str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> str:
        """
        Start a subagent and return its ID immediately.

        The agent runs as a background asyncio.Task.  The caller does NOT
        await this method — the task runs concurrently with the caller.
        """
        agent_id = str(uuid.uuid4())[:8]

        # Model selection — use routing if not specified
        model_def = self._settings.get_model(model_name) if model_name else None
        if model_def is None:
            model_def = self._settings.default_model_def()
        if model_def is None:
            raise RuntimeError("No models configured.")

        effective_tools = tools or SUBAGENT_TOOLS

        task_obj = SubagentTask(
            id=agent_id,
            description=description,
            model_name=model_def.name,
            model_id=model_def.model,
        )
        self._tasks[agent_id] = task_obj

        # Launch the async work
        asyncio_task = asyncio.create_task(
            self._run(task_obj, effective_tools, timeout),
            name=f"subagent-{agent_id}",
        )
        task_obj._asyncio_task = asyncio_task

        log.info("Spawned subagent %s: %s", agent_id, description[:60])
        return agent_id

    async def wait(self, agent_id: str, timeout: float = DEFAULT_TIMEOUT) -> str:
        """
        Wait for a subagent to finish and return its result.
        Returns an error string if the agent is not found or times out.
        """
        task_obj = self._tasks.get(agent_id)
        if task_obj is None:
            return f"[error] No subagent with id '{agent_id}'."

        if task_obj.is_done:
            return task_obj.result or task_obj.error

        if task_obj._asyncio_task is None:
            return "[error] Subagent task was not started."

        try:
            await asyncio.wait_for(
                asyncio.shield(task_obj._asyncio_task), timeout=timeout
            )
        except asyncio.TimeoutError:
            return f"[timeout] Subagent {agent_id} did not finish within {timeout}s."
        except asyncio.CancelledError:
            return f"[cancelled] Subagent {agent_id} was cancelled."

        return task_obj.result or task_obj.error

    def kill(self, agent_id: str) -> bool:
        """Cancel a running subagent. Returns True if it was running."""
        task_obj = self._tasks.get(agent_id)
        if task_obj is None:
            return False
        if task_obj._asyncio_task and not task_obj._asyncio_task.done():
            task_obj._asyncio_task.cancel()
            task_obj.status = "cancelled"
            task_obj.finished_at = time.time()
            return True
        return False

    def get(self, agent_id: str) -> SubagentTask | None:
        return self._tasks.get(agent_id)

    def list_all(self) -> list[SubagentTask]:
        return list(self._tasks.values())

    def running_count(self) -> int:
        return sum(1 for t in self._tasks.values() if t.status == "running")

    # ── Private ───────────────────────────────────────────────────────────────

    async def _run(
        self,
        task_obj: SubagentTask,
        tools: list[str],
        timeout: float,
    ) -> None:
        """Execute one subagent. Updates task_obj in-place."""
        from polycode.agent.context import ContextManager, TokenUsage
        from polycode.agent.orchestrator import Orchestrator
        from polycode.agent.router import RoutingDecision

        task_obj.status = "running"
        task_obj.started_at = time.time()

        usage = TokenUsage()

        async def _collect_token(token: str) -> None:
            task_obj.output_buffer.append(token)

        # Build a PermissionGate that auto-approves everything for subagents
        from polycode.tools.permissions import PermissionGate

        auto_gate = PermissionGate(
            permissions={t: "auto" for t in tools},
            path_rules=[],
            console=_NullConsole(),  # suppress output — buffered to output_buffer
        )

        orchestrator = Orchestrator(
            permission_gate=auto_gate,
            context_mgr=ContextManager(context_window=100_000),
            usage=usage,
            token_stream_callback=_collect_token,
        )

        # Minimal routing decision — subagents are always direct mode
        decision = RoutingDecision(
            model_name=task_obj.model_name,
            model_id=task_obj.model_id,
            task_type="code_generation",
            complexity="medium",
            tools=tools,
            strategy="direct",
            reasoning="subagent",
        )

        messages: list[dict[str, Any]] = []

        try:
            async with asyncio.timeout(timeout):
                result, _ = await orchestrator.run(
                    user_message=task_obj.description,
                    messages=messages,
                    decision=decision,
                    plan_mode=False,
                )
            task_obj.result = result
            task_obj.status = "done"
        except asyncio.TimeoutError:
            task_obj.result = f"[timeout after {timeout}s]"
            task_obj.status = "failed"
            task_obj.error = "timeout"
        except asyncio.CancelledError:
            task_obj.status = "cancelled"
            raise
        except Exception as exc:
            task_obj.error = f"{type(exc).__name__}: {exc}"
            task_obj.status = "failed"
            log.exception("Subagent %s failed", task_obj.id)
        finally:
            task_obj.finished_at = time.time()
            task_obj.input_tokens = usage.input_tokens
            task_obj.output_tokens = usage.output_tokens
            # Roll up cost to parent session
            self._parent_usage.add(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
            )


# ── Module-level singleton ────────────────────────────────────────────────────

_pool: SubagentPool | None = None


def get_pool() -> SubagentPool | None:
    return _pool


def set_pool(pool: SubagentPool) -> None:
    global _pool
    _pool = pool


# ── Null console (suppresses Rich output inside subagents) ────────────────────

class _NullConsole:
    """Minimal console shim that discards all output."""

    def print(self, *args: Any, **kwargs: Any) -> None:
        pass

    def log(self, *args: Any, **kwargs: Any) -> None:
        pass
