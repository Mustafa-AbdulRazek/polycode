"""
Agent tools — allow the orchestrator to spawn and manage subagents.

These three tools are registered in the main tool registry so the LLM can
call them like any other tool.  They delegate to the SubagentPool singleton
that is created at REPL startup.

spawn_agent   — fire-and-forget: returns an agent ID immediately
get_agent_result — blocks up to wait_seconds for a result
list_agents   — returns a status table string
"""

from __future__ import annotations

from polycode.tools.registry import tool


@tool(
    permission="auto",
    description=(
        "Spawn a background subagent to work on an independent task concurrently. "
        "Returns an agent ID immediately — the agent runs in the background. "
        "Use get_agent_result(agent_id) later to collect its output. "
        "Subagents can read files, search code, run git commands, and browse the web "
        "but cannot write files or commit changes."
    ),
    tags=["agent"],
)
async def spawn_agent(
    task: str,
    model: str = "",
) -> str:
    """
    Start a background subagent.

    Args:
        task:  Full description of what the subagent should do.
        model: Optional model name (short name from models.yaml).
               Leave empty to use the default model.

    Returns:
        Agent ID string (e.g. "a3f2b1c9").
    """
    from polycode.agent.subagents import get_pool

    pool = get_pool()
    if pool is None:
        return "[error] SubagentPool is not initialised. This is a bug."

    agent_id = pool.spawn(description=task, model_name=model)
    return (
        f"Subagent {agent_id} started.\n"
        f"Task: {task[:120]}{'…' if len(task) > 120 else ''}\n"
        f"Call get_agent_result('{agent_id}') to collect the result."
    )


@tool(
    permission="auto",
    description=(
        "Wait for a subagent to finish and return its result. "
        "Blocks until the agent is done or wait_seconds elapses. "
        "If the agent is still running after the timeout the partial "
        "output is returned with a [timeout] prefix."
    ),
    tags=["agent"],
)
async def get_agent_result(
    agent_id: str,
    wait_seconds: int = 120,
) -> str:
    """
    Collect the result of a previously spawned subagent.

    Args:
        agent_id:     The ID returned by spawn_agent.
        wait_seconds: How long to wait before returning a timeout message.

    Returns:
        The subagent's final answer, or an error/timeout message.
    """
    from polycode.agent.subagents import get_pool

    pool = get_pool()
    if pool is None:
        return "[error] SubagentPool is not initialised."

    result = await pool.wait(agent_id, timeout=float(wait_seconds))
    return result


@tool(
    permission="auto",
    description="List all subagents and their current status (pending/running/done/failed/cancelled).",
    tags=["agent"],
)
def list_agents() -> str:
    """
    Return a plain-text status table of all subagents in this session.

    Returns:
        Multi-line string with one row per agent.
    """
    from polycode.agent.subagents import get_pool

    pool = get_pool()
    if pool is None:
        return "No subagent pool active."

    tasks = pool.list_all()
    if not tasks:
        return "No subagents spawned this session."

    lines = [
        f"{'ID':<10} {'STATUS':<12} {'MODEL':<20} {'ELAPSED':>8}  TASK",
        "-" * 80,
    ]
    for t in tasks:
        elapsed = f"{t.elapsed_s:.1f}s"
        desc = t.description[:45] + ("…" if len(t.description) > 45 else "")
        lines.append(
            f"{t.id:<10} {t.status:<12} {t.model_name:<20} {elapsed:>8}  {desc}"
        )

    running = pool.running_count()
    lines.append(f"\n{len(tasks)} agent(s) total, {running} running.")
    return "\n".join(lines)
