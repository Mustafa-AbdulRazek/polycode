# Part 5 — Subagents & The Full Picture

> **The Head First polycode Series — Final Chapter**
>
> Parts 1–4 built your mental model of the foundation, the brain, memory, and the UI.
> This chapter zooms all the way out: parallel subagents, the complete architecture
> end-to-end, how to extend polycode in minutes, and what comes next.

---

## Phase 1: The Problem — Why One Agent Is Never Enough

Imagine you ask polycode:

> *"Refactor the auth module, check every file that imports it, run the test suite,
> and look up whether the new approach has any known CVEs."*

A single agent working sequentially would:

1. Refactor auth.py *(1 minute)*
2. Hunt for every import *(30 seconds)*
3. Run tests *(2 minutes)*
4. Search the web *(30 seconds)*

**Total: ~4 minutes. All blocking. You wait for each step before the next begins.**

This is how Claude Code, Aider, and most other tools work — one brain, one thread,
one task at a time.

polycode does something different. It thinks the way a **senior engineering team** works:

- The tech lead handles the core refactor
- A junior dev scans for every import in parallel
- CI runs tests in the background
- Someone else googles the CVE while everyone else is busy

**Total: ~2 minutes. All overlapping. Results collected at the end.**

This is the subagent system — and it lives in two files:

| File | Role |
|---|---|
| `src/polycode/agent/subagents.py` | The engine: pool, tasks, lifecycle |
| `src/polycode/tools/agent_tools.py` | The interface: what the LLM calls |

---

## Phase 2: The Data Model — What Is a SubagentTask?

Before we look at any running code, let's understand the data structure that represents
one background agent. Open `subagents.py` and find the `SubagentTask` dataclass:

```python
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
```

Think of `SubagentTask` as the **birth certificate + progress report + final transcript**
of one agent, all rolled into one object. Every field tells a story:

| Field | What it tracks |
|---|---|
| `id` | 8-character random UUID — the agent's "name tag" |
| `description` | The task description, verbatim from the LLM's tool call |
| `model_name` / `model_id` | Which model is running this agent |
| `status` | A 5-state state machine (see below) |
| `result` | The agent's final answer, once done |
| `error` | What went wrong, if it failed |
| `output_buffer` | Streamed token-by-token output (not shown in UI, but available) |
| `started_at` / `finished_at` | Unix timestamps for elapsed time calculation |
| `input_tokens` / `output_tokens` | Used for rolling up cost to the parent session |
| `_asyncio_task` | The live `asyncio.Task` — how we await or cancel the agent |

The `_asyncio_task` field has `repr=False` — it won't appear when you print the dataclass.
That's intentional: asyncio tasks can't be serialised, and you don't want them cluttering
your debug output.

### The 5-State Machine

```
           spawn()
              │
              ▼
          [pending]
              │  _run() starts
              ▼
          [running] ──────────────────── kill() ──► [cancelled]
              │
         ┌────┴────┐
    success?    error/timeout?
         │              │
         ▼              ▼
       [done]        [failed]
```

Two computed properties make the status easy to query:

```python
@property
def elapsed_s(self) -> float:
    end = self.finished_at or time.time()   # still running → use now
    return end - self.started_at if self.started_at else 0.0

@property
def is_done(self) -> bool:
    return self.status in ("done", "failed", "cancelled")
```

`elapsed_s` is clever — if `finished_at` is 0 (agent still running), it uses `time.time()`
so you always get a live elapsed time, not 0. Once the agent finishes, `finished_at` is
set permanently and the elapsed time freezes.

---

## Phase 3: The Pool — Managing All Agents at Once

The `SubagentPool` class is the manager — it holds every `SubagentTask` and exposes
the public API that both the REPL and the LLM use.

```python
class SubagentPool:
    def __init__(
        self,
        settings: Any,
        permission_gate: Any,
        parent_usage: Any,      # ← TokenUsage from the parent session
    ) -> None:
        self._settings = settings
        self._gate = permission_gate
        self._parent_usage = parent_usage
        self._tasks: dict[str, SubagentTask] = {}
```

Three things to notice:

1. **`settings`** — needed to resolve model names (e.g. `"qwen-coder-7b"`) to LiteLLM
   model IDs (e.g. `"ollama/qwen2.5-coder:7b"`).

2. **`permission_gate`** — the *parent's* gate, passed in so subagents can inherit
   the same security context. (Though in practice, subagents get their own auto-approving
   gate — more on that in Phase 5.)

3. **`parent_usage`** — the session's `TokenUsage` object. When a subagent finishes,
   its tokens are added *here*, so the cost meter in the bottom toolbar always shows
   the true session total, including background work.

The pool is created once in `repl.py` and stored on `REPLState`:

```python
# repl.py
subagent_pool = SubagentPool(
    settings=settings,
    permission_gate=gate,
    parent_usage=usage,
)
set_pool(subagent_pool)   # makes it globally accessible to agent_tools
```

---

## Phase 4: `spawn()` — Fire and Forget

Here is the most important method — `spawn()`:

```python
def spawn(
    self,
    description: str,
    model_name: str = "",
    tools: list[str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,   # 300s = 5 minutes
) -> str:
    agent_id = str(uuid.uuid4())[:8]    # short random ID

    # Resolve model — fall back to default if not specified
    model_def = self._settings.get_model(model_name) if model_name else None
    if model_def is None:
        model_def = self._settings.default_model_def()

    effective_tools = tools or SUBAGENT_TOOLS

    task_obj = SubagentTask(
        id=agent_id,
        description=description,
        model_name=model_def.name,
        model_id=model_def.model,
    )
    self._tasks[agent_id] = task_obj

    # Launch async task — does NOT block
    asyncio_task = asyncio.create_task(
        self._run(task_obj, effective_tools, timeout),
        name=f"subagent-{agent_id}",
    )
    task_obj._asyncio_task = asyncio_task

    return agent_id   # returns immediately
```

The key line is `asyncio.create_task(...)`. This is the Python asyncio way of saying:
*"start this coroutine running in the background and give me back a handle to it."*

Think of it like starting a new browser tab. The tab opens and starts loading immediately,
but your current tab doesn't wait for it. You keep working. The new tab is running
concurrently.

`spawn()` returns the `agent_id` string — an 8-character ID like `"a3f2b1c9"` — 
**before the agent has done any work at all**. The caller (the LLM, via `spawn_agent` tool)
gets this ID immediately and can continue calling other tools while the agent runs.

### The Subagent Tool Allowlist

Subagents get a restricted set of tools — read-only operations only:

```python
SUBAGENT_TOOLS = [
    "read_file", "read_lines",
    "glob_files", "grep_files", "file_tree",
    "search_symbol", "get_repo_map", "find_symbol",
    "git_status", "git_diff", "git_log", "git_blame",
    "run_bash",
    "fetch_url", "web_search",
]
```

Notice what's missing: `write_file`, `edit_file`, `apply_patch`, `delete_file`,
`git_commit`, `git_push`, `spawn_agent` (no nesting!), and all database/Docker tools.

This is intentional safety design. Subagents are **research workers**, not executors.
They gather information. The parent orchestrator — with the user watching — decides
what to actually *do* with that information.

---

## Phase 5: `_run()` — The Full Lifecycle

When `asyncio.create_task(_run(...))` fires, here is what happens inside that background
coroutine. This is the most complex piece in the file:

```python
async def _run(self, task_obj: SubagentTask, tools: list[str], timeout: float) -> None:
    task_obj.status = "running"
    task_obj.started_at = time.time()

    usage = TokenUsage()     # ← private usage counter, not the parent's

    async def _collect_token(token: str) -> None:
        task_obj.output_buffer.append(token)   # buffer tokens silently

    # Auto-approving permission gate — no prompts inside background agents
    auto_gate = PermissionGate(
        permissions={t: "auto" for t in tools},
        path_rules=[],
        console=_NullConsole(),   # ← discard all output
    )

    orchestrator = Orchestrator(
        permission_gate=auto_gate,
        context_mgr=ContextManager(context_window=100_000),
        usage=usage,
        token_stream_callback=_collect_token,
    )

    # Minimal routing decision — skip the Router Agent
    decision = RoutingDecision(
        model_name=task_obj.model_name,
        model_id=task_obj.model_id,
        task_type="code_generation",
        complexity="medium",
        tools=tools,
        strategy="direct",    # always direct — no plan mode in background agents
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

    except asyncio.CancelledError:
        task_obj.status = "cancelled"
        raise    # ← must re-raise CancelledError for asyncio to work correctly

    except Exception as exc:
        task_obj.error = f"{type(exc).__name__}: {exc}"
        task_obj.status = "failed"

    finally:
        task_obj.finished_at = time.time()
        task_obj.input_tokens = usage.input_tokens
        task_obj.output_tokens = usage.output_tokens
        # ↓ Roll up to the parent session's cost meter
        self._parent_usage.add(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )
```

Let's break down the four clever design decisions here:

### Decision 1: Private TokenUsage, then roll up

Each subagent gets its own `TokenUsage()` — a fresh counter starting at zero. This lets
you see per-agent costs. But in `finally`, those tokens are added to `self._parent_usage`
— the session total. So the toolbar always shows the true cost of everything.

### Decision 2: `_NullConsole` — silence is golden

```python
class _NullConsole:
    def print(self, *args: Any, **kwargs: Any) -> None:
        pass
    def log(self, *args: Any, **kwargs: Any) -> None:
        pass
```

This is a **null object pattern** — a minimal shim that satisfies the `console.print()`
interface without printing anything. Without this, six background agents would be
simultaneously spewing Rich output to your terminal, completely interleaved and unreadable.

Instead, tokens go into `task_obj.output_buffer`. You could build a live monitoring panel
from this if you wanted.

### Decision 3: `auto_gate` — every tool is pre-approved

```python
auto_gate = PermissionGate(
    permissions={t: "auto" for t in tools},  # all tools = "auto"
    ...
)
```

The parent gate asks the user before every destructive action. But a background agent
can't ask — there's no interactive prompt. So it gets a fully auto-approving gate, but
*only for tools in its allowlist*. The allowlist already excludes all destructive tools,
so security is maintained at the tool selection level, not the permission level.

### Decision 4: `asyncio.CancelledError` must be re-raised

```python
except asyncio.CancelledError:
    task_obj.status = "cancelled"
    raise    # ← this line matters
```

In Python's asyncio, `CancelledError` is special — if you catch it and don't re-raise it,
the task looks like it completed normally. asyncio won't know it was cancelled. Always
re-raise `CancelledError` when you catch it in a background task.

---

## Phase 6: `agent_tools.py` — The LLM's Interface

The pool is the engine. But how does the LLM *use* it? Through three tools registered in
the global tool registry. These are the LLM-facing API.

### `spawn_agent` — Start a background task

```python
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
async def spawn_agent(task: str, model: str = "") -> str:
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
```

The `description=` string in `@tool(...)` is exactly what gets injected into the LLM's
system prompt as the tool's documentation. The model reads this and learns: *"returns an
ID immediately, use get_agent_result() later."* This teaches the LLM the fire-and-forget
pattern.

The pool is accessed via `get_pool()` — a module-level singleton getter — rather than
being passed as a parameter. This avoids threading the pool reference through every
layer of the tool call stack.

### `get_agent_result` — Collect when ready

```python
@tool(
    permission="auto",
    description=(
        "Wait for a subagent to finish and return its result. "
        "Blocks until the agent is done or wait_seconds elapses."
    ),
)
async def get_agent_result(agent_id: str, wait_seconds: int = 120) -> str:
    pool = get_pool()
    result = await pool.wait(agent_id, timeout=float(wait_seconds))
    return result
```

This tool is `async` — it actually awaits the subagent's completion. The LLM calls this
after spawning several agents, once it's done firing off all its parallel tasks. While
the LLM is "waiting" on this tool, the event loop is free to run other coroutines —
including the subagents themselves.

Here is `pool.wait()` to complete the picture:

```python
async def wait(self, agent_id: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    task_obj = self._tasks.get(agent_id)
    if task_obj is None:
        return f"[error] No subagent with id '{agent_id}'."

    if task_obj.is_done:
        return task_obj.result or task_obj.error   # already finished — return immediately

    try:
        await asyncio.wait_for(
            asyncio.shield(task_obj._asyncio_task), timeout=timeout
        )
    except asyncio.TimeoutError:
        return f"[timeout] Subagent {agent_id} did not finish within {timeout}s."
    except asyncio.CancelledError:
        return f"[cancelled] Subagent {agent_id} was cancelled."

    return task_obj.result or task_obj.error
```

`asyncio.shield()` is important here. Without it, if the *caller* is cancelled, the
subagent would also be cancelled as a side effect. `shield()` says: *"cancel me if you
want, but don't propagate that cancellation to the task I'm watching."*

### `list_agents` — See what's running

```python
def list_agents() -> str:
    tasks = pool.list_all()
    lines = [
        f"{'ID':<10} {'STATUS':<12} {'MODEL':<20} {'ELAPSED':>8}  TASK",
        "-" * 80,
    ]
    for t in tasks:
        elapsed = f"{t.elapsed_s:.1f}s"
        desc = t.description[:45] + ("…" if len(t.description) > 45 else "")
        lines.append(f"{t.id:<10} {t.status:<12} {t.model_name:<20} {elapsed:>8}  {desc}")

    running = pool.running_count()
    lines.append(f"\n{len(tasks)} agent(s) total, {running} running.")
    return "\n".join(lines)
```

This is a *synchronous* tool — `def` not `async def`. It just reads the in-memory
`_tasks` dict and formats it as a plain-text table. No waiting, no I/O. The same data
is shown in the REPL's `/agent list` command (which uses Rich formatting) and in the
bottom toolbar's `agents:N` counter.

---

## Phase 7: How a Parallel Task Actually Runs

Let's trace a full real-world example from the user's words to the parallel execution.

**User types:**
> *"Check which files import the `config` module, and simultaneously look up if
> there are any recent CVEs for PyYAML."*

**The orchestrator receives this as a user message and enters its ReAct loop:**

**Turn 1 — The LLM reasons:**
> "These two tasks are independent. I'll spawn them in parallel."

**Turn 1 — The LLM calls two tools in the same response:**

```json
[
  {
    "id": "tc_1",
    "function": {
      "name": "spawn_agent",
      "arguments": "{\"task\": \"Find all Python files that import the config module. Use grep_files to search for 'from polycode.config' and 'import config'.\"}"
    }
  },
  {
    "id": "tc_2",
    "function": {
      "name": "spawn_agent",
      "arguments": "{\"task\": \"Search the web for recent CVEs or security vulnerabilities in PyYAML. Focus on versions 5.x and 6.x.\"}"
    }
  }
]
```

**The orchestrator dispatches both tool calls in parallel:**

```python
tool_results = await registry.dispatch_parallel(calls, self.gate)
```

Both `spawn_agent` calls execute simultaneously. Each one calls `pool.spawn()` which
calls `asyncio.create_task()`. Both background agents are now running. Both tool calls
return their agent IDs instantly.

**Turn 2 — Tool results arrive back to the LLM:**

```
tc_1 result: "Subagent a3f2b1c9 started. Call get_agent_result('a3f2b1c9') to collect."
tc_2 result: "Subagent d7e4a201 started. Call get_agent_result('d7e4a201') to collect."
```

**Turn 2 — The LLM calls both `get_agent_result` in parallel:**

```json
[
  { "name": "get_agent_result", "arguments": "{\"agent_id\": \"a3f2b1c9\"}" },
  { "name": "get_agent_result", "arguments": "{\"agent_id\": \"d7e4a201\"}" }
]
```

Both `await pool.wait(agent_id)` run concurrently. While waiting, the agents are
doing their actual work. When both finish, both results arrive back together.

**Turn 3 — The LLM synthesises both results into a final answer.**

The entire parallel execution is invisible to the user — they just see the bottom
toolbar's `agents:2` counter briefly appear, then both results arrive at once.

---

## Phase 8: The Module Singleton Pattern

One design detail worth understanding: how `agent_tools.py` finds the pool without
importing from `repl.py` (which would create a circular import).

**`subagents.py`** owns the singleton:

```python
_pool: SubagentPool | None = None

def get_pool() -> SubagentPool | None:
    return _pool

def set_pool(pool: SubagentPool) -> None:
    global _pool
    _pool = pool
```

**`repl.py`** calls `set_pool()` at startup:

```python
subagent_pool = SubagentPool(settings=settings, ...)
set_pool(subagent_pool)
```

**`agent_tools.py`** calls `get_pool()` at call time (not at import time):

```python
async def spawn_agent(task: str, model: str = "") -> str:
    from polycode.agent.subagents import get_pool   # lazy import inside function
    pool = get_pool()
```

The lazy import inside the function body avoids circular imports and ensures the pool
is always fetched at call time, never cached as `None` from an early import.

This is the same pattern used in Flask for `current_app`, in Django for database
connections — a request-scoped or session-scoped object that can't be imported at
module load time.

---

## Phase 9: The Full Architecture — Everything Connected

We have now built every layer. Here is the complete picture — from your keypress to
the model response:

```
┌─────────────────────────────────────────────────────────────────────┐
│                     YOUR TERMINAL (Part 4)                           │
│                                                                      │
│  prompt_toolkit PromptSession                                        │
│    ├─ PolycodeCompleter: @files, /commands, model names             │
│    ├─ FileHistory: Ctrl+R history search                            │
│    └─ bottom_toolbar: model | tokens | cost | ctx bar | agents:N   │
│                                                                      │
│  /commands → commands.py → REPLState                                │
│  @file → _expand_at_mentions()                                      │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ raw user input
┌──────────────────────────────▼──────────────────────────────────────┐
│                     ROUTER AGENT (Part 2)                            │
│                                                                      │
│  Input: user message                                                 │
│  Uses: fast cheap model (Haiku / qwen-coder-7b in --local mode)    │
│  Output: RoutingDecision {                                           │
│    model_name, model_id,       ← which model to use                │
│    task_type, complexity,      ← what kind of task                  │
│    tools: [...],               ← minimal toolset for this task      │
│    strategy: direct|plan,      ← execution mode                     │
│    fallback_model_id           ← if primary fails                   │
│  }                                                                   │
│                                                                      │
│  Config: models.yaml routing rules (first-match wins)               │
│  Override: /model <name>                                            │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ routing decision
┌──────────────────────────────▼──────────────────────────────────────┐
│                   ORCHESTRATOR AGENT (Part 2)                        │
│                                                                      │
│  ReAct loop (up to 60 iterations):                                  │
│    1. Build messages: system + context + history + user message     │
│    2. litellm.acompletion(stream=True) → token stream              │
│    3. Accumulate content + tool call chunks                         │
│    4. Stream tokens → StreamRenderer → Rich Live panel             │
│    5. If tool calls: dispatch_parallel() → all tools at once       │
│    6. Append tool results → loop back to step 2                    │
│    7. If no tool calls: final answer                                │
│                                                                      │
│  Plan mode: emit plan → pause → await user → continue              │
│  Fallback: if primary model fails, retry with fallback_model_id    │
└────────────────┬──────────────────────────────────┬────────────────┘
                 │                                  │
┌────────────────▼──────────────┐  ┌───────────────▼────────────────┐
│      TOOL REGISTRY (Part 1)   │  │     SUBAGENT POOL (Part 5)     │
│                               │  │                                 │
│  @tool decorator registers:   │  │  SubagentPool._tasks dict      │
│    description → LLM schema  │  │                                 │
│    permission → gate check   │  │  spawn() → asyncio.create_task │
│    async/sync → dispatch      │  │  wait()  → asyncio.wait_for   │
│                               │  │  kill()  → task.cancel()      │
│  Categories:                  │  │                                 │
│    files, bash, git,          │  │  Each subagent is a full       │
│    search, web, agent         │  │  Orchestrator with:            │
│                               │  │    • own messages list         │
│  dispatch_parallel():         │  │    • own TokenUsage            │
│    asyncio.gather(*all_tools) │  │    • auto-approving gate       │
│                               │  │    • _NullConsole              │
│  PermissionGate:              │  │    • restricted tool set       │
│    auto | ask_once |          │  │                                 │
│    always_ask | deny          │  │  Costs roll up to parent usage │
└───────────────────────────────┘  └────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                      MEMORY SYSTEM (Part 3)                          │
│                                                                      │
│  Layer 1 (always): AGENT.md + RepoMap (regex, mtime cache)         │
│  Layer 2 (on resume): session summary + git diff since last session │
│  Layer 3 (on demand): file contents, grep results                   │
│  Layer 4 (rolling): conversation window, summarised at 70% usage   │
│                                                                      │
│  Rolling summariser: oldest 50% → ~200 token summary               │
│  Full summariser (on exit/resume): structured JSON                  │
│  Session files: .polycode/sessions/<id>.json                       │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                      LITELLM UNIFIED API                             │
│                                                                      │
│  One call to litellm.acompletion() works for:                       │
│    Claude:    anthropic/claude-sonnet-4-6                           │
│    OpenAI:    gpt-4o, gpt-4o-mini                                   │
│    Google:    gemini/gemini-2.0-flash                               │
│    DeepSeek:  deepseek/deepseek-r1                                  │
│    Local:     ollama/qwen2.5-coder:7b                               │
│                                                                      │
│  All routing, fallback, and model switching happens above this line │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Phase 10: Extending polycode — The 5-Minute Guide

The architecture was designed so that extending polycode never requires understanding
the whole system. Here are the three most common extension points.

### Adding a New Model (0 code changes)

Open `models.yaml` and add a block under `models:`:

```yaml
models:
  my-llama:
    model: ollama/llama3.2:3b
    provider: ollama
    context_window: 131072
    strengths: [quick_response, explanation]
    cost_tier: free
    local: true
```

That's it. The Router Agent reads this at startup. Add routing rules if you want
this model to be preferred for certain task types:

```yaml
routing:
  rules:
    - match:
        task_type: [quick_response, explanation]
        local: true
      prefer: [my-llama, qwen-coder-7b]
```

No Python changes required. No restarts.

### Adding a New Tool (10 lines)

Create (or open) any file in `src/polycode/tools/` and add:

```python
from polycode.tools.registry import tool

@tool(
    permission="ask_once",
    description="Run mypy type checking on a Python file and return the output."
)
def run_mypy(path: str) -> str:
    import subprocess
    result = subprocess.run(
        ["mypy", path, "--no-error-summary"],
        capture_output=True, text=True
    )
    return result.stdout + result.stderr
```

The decorator does everything:
- Generates the JSON schema from the type hints (`path: str`)
- Registers the tool in the global registry
- Wires the `ask_once` permission gate

The tool is available to all agents on the next startup. The Router Agent will include
it in tool sets where appropriate.

### Adding a Plugin (drop a file)

Create `plugins/my_plugin.py` with the same `@tool` pattern. polycode auto-loads all
`.py` files from `plugins/` at startup. No config changes. No imports to update.
Useful for project-specific tools that shouldn't be in the core library.

### Adding a New `/command` (3 steps)

1. Add a handler function in `src/polycode/cli/commands.py`:

```python
async def _cmd_mycommand(args: str, state: REPLState) -> None:
    state.console.print(f"[cyan]My command with args: {args}[/cyan]")
```

2. Register it in the `_HANDLERS` dict:

```python
_HANDLERS = {
    ...
    "mycommand": _cmd_mycommand,
}
```

3. Add it to `_COMMANDS` in `src/polycode/cli/completer.py` for tab completion:

```python
_COMMANDS = [
    ...
    ("/mycommand", "Description shown in tab completion"),
]
```

---

## Phase 11: The Road Ahead

polycode is currently at the end of Phase 6. Here is what the remaining phases
will add — each one is a layer on top of what already exists.

### Phase 5: Semantic Code Search (ChromaDB)

Right now, `grep_files` and `search_symbol` do exact-text and regex matching. Semantic
search will understand *meaning* — "find code that handles authentication" even if the
words "auth" or "authentication" don't appear.

Implementation: On startup, embed every function and class with a local embedding model
(e.g. `nomic-embed-text`), store in ChromaDB. Add a `semantic_search(query)` tool that
does vector cosine similarity lookup. No internet required.

### Phase 7: LSP Integration

Connect to any running language server (rust-analyzer, pylsp, typescript-language-server)
via the LSP protocol. Adds tools like:
- `get_diagnostics(file)` — live compiler errors, not just syntax
- `go_to_definition(file, line, col)` — precise cross-file navigation
- `find_references(symbol)` — every call site, not regex matches

### Phase 8: Docker Sandbox

Right now, `--sandbox` routes bash commands into a container, but there are no
container lifecycle tools. Phase 8 adds `docker_run`, `docker_build`, `docker_ps`,
and `db_execute` (connects to PostgreSQL, MySQL, SQLite inside containers or remote).
The agent will be able to spin up a database, run migrations, and verify results —
all without touching your local system.

### Phase 9: GitHub / GitLab Integration

`gh_create_pr` — creates a pull request with AI-generated title, description, and
change summary. `gh_post_review` — reviews an existing PR and posts inline comments.
`gh_create_issue` — files a bug report from a stack trace. All gated behind
`always_ask` permissions.

### Phase 10: Plugin System + MCP Client

Drop a `.py` file into `plugins/` — already works. Phase 10 adds the MCP client side:
polycode as an MCP *client* that can connect to any MCP server (Figma, databases,
GitHub Actions, etc.) and expose their tools to the agent automatically.

---

## What You've Built — The Complete Picture

Across five parts, you've traced every layer of a production-grade coding agent:

| Part | What You Learned |
|---|---|
| **Part 1** | How a Python package bootstraps: entry point → settings → tool registry → permissions |
| **Part 2** | The intelligence layer: Router Agent classifies tasks, Orchestrator runs ReAct loops with streaming |
| **Part 3** | The memory layer: repo maps, session persistence, rolling summarisation, resume context |
| **Part 4** | The UI layer: Rich console, StreamRenderer, diff viewer, tab completion, REPL loop |
| **Part 5** | The parallelism layer: SubagentPool, fire-and-forget tasks, cost rollup, the complete architecture |

The architecture decisions that make polycode different from a simple chatbot wrapper:

1. **LiteLLM as the model abstraction** — swap any model without touching agent code
2. **@tool decorator with JSON schema generation** — tools are just Python functions
3. **PermissionGate at the registry level** — security is structural, not ad-hoc
4. **Router Agent before every turn** — intelligence about which model to use costs <$0.001
5. **asyncio.create_task for subagents** — true parallelism within the event loop
6. **Token rollup from subagents to parent** — accurate cost tracking across all agents
7. **_NullConsole + output_buffer** — background agents don't pollute the terminal
8. **Summarizer at 70% context** — sessions never hit the limit wall silently
9. **models.yaml as the single routing config** — no code changes to add/route models
10. **state_ref list trick** — toolbar closure stays in sync with mutable session state

Every one of these was a deliberate choice made to solve a real problem. You now
understand not just *what* polycode does, but *why* it was built this way.

---

*This concludes the Head First polycode series.*
*Parts 1–5 cover the complete codebase as implemented through Phase 6.*
*Future chapters will cover Phases 7–10 as they are built.*
