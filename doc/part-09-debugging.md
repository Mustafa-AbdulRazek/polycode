# Part 9 — Debugging Agent Failures

> **The Head First polycode Series — Part 9**
>
> Something went wrong. The agent called the wrong tool. It looped for 60 iterations
> and gave up. It hallucinated a file that doesn't exist. It edited the wrong function.
> It cost $2 on a task that should have cost $0.01.
>
> Welcome to agent debugging — the skill that separates engineers who ship reliable
> agents from engineers who ship demos that fall apart in production.
>
> This chapter gives you a complete, systematic method for finding out *exactly* what
> went wrong and *exactly* how to fix it.

---

## Phase 1: The Debugging Mindset — Agents Fail Differently

When a regular function fails, you get a stack trace. It points at a line number.
You fix the line. Done.

When an agent fails, you get... a wrong answer. Or silence. Or a $3 bill for a
task that should have been free. The failure is not in your code — it's in the
*reasoning* of a black-box language model, spread across a sequence of API calls
that happened over 45 seconds.

This requires a completely different debugging approach. Here is the mental model:

**Agents have three failure domains:**

```
┌─────────────────────────────────────────────────────────┐
│  Domain 1: ROUTING                                       │
│  "Wrong model or wrong tools were selected"             │
│  Where to look: Router decision, models.yaml rules      │
└─────────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────┐
│  Domain 2: ORCHESTRATION                                 │
│  "Agent made wrong decisions with the right tools"      │
│  Where to look: Message trace, system prompt, tool use  │
└─────────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────┐
│  Domain 3: TOOLS                                         │
│  "Tool returned wrong/unhelpful output"                 │
│  Where to look: Audit log, tool implementation          │
└─────────────────────────────────────────────────────────┘
```

Every agent failure lives in exactly one of these domains. Your debugging process
is: identify which domain → use the right tools to inspect it → fix the root cause.

The analogy: a surgeon doesn't look at the whole body when diagnosing a patient.
They localise the problem first — which organ, which system — then examine closely.
Same principle here.

---

## Phase 2: Your First Debugging Tool — The Audit Log

polycode writes every tool call to `.polycode/audit.log`. This is your black box
flight recorder. Even if the terminal output scrolled past too fast, even if the
session crashed, the audit log has everything.

Look at the `_audit()` method in `permissions.py`:

```python
def _audit(self, tool_name: str, args: dict[str, Any], outcome: str) -> None:
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "tool": tool_name,
        "outcome": outcome,         # auto-approved | user-denied | session-approved | denied-policy
        "args": {k: str(v)[:200] for k, v in args.items()},
    }
    with self.audit_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
```

Every line is JSON. Every call is recorded. Here's what a real audit log looks like
after a debugging session:

```json
{"ts":"2026-04-18T09:12:03.412Z","tool":"read_file","outcome":"auto-approved","args":{"path":"src/auth.py"}}
{"ts":"2026-04-18T09:12:04.891Z","tool":"grep_files","outcome":"auto-approved","args":{"pattern":"def login","path":"src/"}}
{"ts":"2026-04-18T09:12:06.203Z","tool":"edit_file","outcome":"user-denied","args":{"path":"src/auth.py","old_str":"def login(user, password):","new_str":"def login(user, password):\n    if not user..."}}
{"ts":"2026-04-18T09:12:09.117Z","tool":"edit_file","outcome":"auto-approved","args":{"path":"src/auth.py","old_str":"    return user == 'admin'","new_str":"    if not user or not password:\n        return False"}}
{"ts":"2026-04-18T09:12:11.334Z","tool":"run_bash","outcome":"auto-approved","args":{"command":"pytest tests/test_auth.py -v","cwd":"."}}
```

### Reading the Audit Log

```bash
# View the last 20 entries (most recent session)
tail -20 .polycode/audit.log

# View all entries for today
grep "2026-04-18" .polycode/audit.log

# Count how many times each tool was called
cat .polycode/audit.log | python -c "
import sys, json, collections
counts = collections.Counter()
for line in sys.stdin:
    entry = json.loads(line)
    counts[entry['tool']] += 1
for tool, n in counts.most_common():
    print(f'{n:4d}  {tool}')
"

# Find all denied tool calls
grep '"outcome":"user-denied"\|"outcome":"denied-policy"' .polycode/audit.log
```

### What the Audit Log Tells You

| Pattern you see | What it means | Where the problem is |
|---|---|---|
| Same tool called 10+ times with same args | Agent is stuck in a loop | Orchestration — tool returns unhelpful response |
| Tool called with wrong file path | Agent hallucinated the path | Orchestration — agent didn't verify path first |
| `denied-policy` on a tool the agent needed | Permission too restrictive | Settings — change permission level |
| `user-denied` stopping the agent | User blocked needed action | Expected — agent should recover gracefully |
| No `run_bash` for a task that needs it | Wrong tool set | Routing — task classified incorrectly |
| 60 entries for a "quick" task | Agent over-engineered | Orchestration — scope creep, check system prompt |

---

## Phase 3: Your Second Debugging Tool — The Message Trace

The audit log shows you *what tools were called*. The message trace shows you *what
the agent was thinking* between those calls.

Add this to your debugging toolkit — a function that dumps the full message trace
to a readable format:

```python
# debug_utils.py — drop this anywhere in your project
"""
Debugging utilities for polycode. Import and call during development.
"""
import json
from pathlib import Path
from typing import Any


def dump_trace(messages: list[dict[str, Any]], output_file: str = "agent_trace.txt") -> None:
    """
    Write a human-readable trace of the full message history to a file.
    Call this after orchestrator.run() to see exactly what happened.

    Usage:
        answer, messages = await orchestrator.run(...)
        dump_trace(messages)  # writes to agent_trace.txt
        # Then open agent_trace.txt to see the full conversation
    """
    lines = []
    for i, msg in enumerate(messages):
        role = msg.get("role", "?")
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls", [])

        lines.append(f"\n{'='*60}")
        lines.append(f"[{i}] ROLE: {role.upper()}")
        lines.append(f"{'='*60}")

        if role == "system":
            # Truncate long system messages
            lines.append(content[:500] + ("..." if len(content) > 500 else ""))

        elif role == "user":
            lines.append(f"USER: {content}")

        elif role == "assistant":
            if content:
                lines.append(f"REASONING: {content}")
            for tc in tool_calls:
                fn = tc.get("function", {})
                args_str = fn.get("arguments", "{}")
                try:
                    args = json.loads(args_str)
                    args_pretty = json.dumps(args, indent=2)
                except Exception:
                    args_pretty = args_str
                lines.append(f"\nTOOL CALL → {fn.get('name', '?')}")
                lines.append(f"ARGS: {args_pretty}")

        elif role == "tool":
            tool_content = str(content)
            if len(tool_content) > 400:
                tool_content = tool_content[:400] + f"\n... [{len(content)-400} chars truncated]"
            lines.append(f"TOOL RESULT:\n{tool_content}")

    Path(output_file).write_text("\n".join(lines), encoding="utf-8")
    print(f"[debug] Trace written to {output_file}")


def summarise_trace(messages: list[dict[str, Any]]) -> str:
    """
    Print a one-line-per-turn summary of the message trace.
    Faster to scan than the full dump.

    Example output:
      [0] SYSTEM  (1247 chars)
      [1] USER    fix the auth bug
      [2] ASST    → read_file(path=src/auth.py)
      [3] TOOL    def login(user, password): ...
      [4] ASST    → edit_file(path=src/auth.py, ...)
      [5] TOOL    [applied 3-line edit]
      [6] ASST    Fixed the null-check bug on line 8.
    """
    lines = []
    for i, msg in enumerate(messages):
        role = msg.get("role", "?").upper()[:4]
        content = str(msg.get("content") or "")
        tool_calls = msg.get("tool_calls", [])

        if tool_calls:
            calls_str = ", ".join(
                f"→ {tc.get('function',{}).get('name','?')}(...)"
                for tc in tool_calls
            )
            lines.append(f"  [{i}] {role:<4}  {calls_str}")
        else:
            preview = content[:80].replace("\n", " ")
            lines.append(f"  [{i}] {role:<4}  {preview}")

    return "\n".join(lines)
```

Here is what a **healthy** trace summary looks like:

```
  [0] SYST  You are polycode, a professional software engineering assistant...
  [1] USER  fix the null pointer crash in auth.py
  [2] ASST  I need to read the file first to understand the issue. → read_file(path=src/auth.py)
  [3] TOOL  def login(user, password):\n    return db.query(user).password == password
  [4] ASST  Found it. The crash happens when db.query returns None. → edit_file(path=src/auth.py, ...)
  [5] TOOL  [edit applied successfully]
  [6] ASST  → run_bash(command=pytest tests/test_auth.py -v)
  [7] TOOL  4 passed in 0.3s
  [8] ASST  Fixed. Added a None check before accessing .password. Tests pass.
```

And here is what a **broken** trace looks like — the loop stagnation failure mode:

```
  [0] SYST  You are polycode...
  [1] USER  find where authenticate() is defined
  [2] ASST  I'll search for it. → grep_files(pattern=def authenticate, path=src/)
  [3] TOOL  No matches for 'def authenticate' in src/
  [4] ASST  Let me try a different search. → grep_files(pattern=authenticate, path=src/)
  [5] TOOL  src/auth.py:47: result = authenticate(token)
  [6] ASST  Found a call to it. Let me find its definition. → grep_files(pattern=def authenticate, path=.)
  [7] TOOL  No matches for 'def authenticate' in .
  [8] ASST  → grep_files(pattern=def authenticate, path=.)   ← SAME CALL AGAIN
  [9] TOOL  No matches for 'def authenticate' in .
  ...repeats until iteration 60...
```

The trace shows exactly what happened: the function doesn't exist in the project,
and the agent can't accept its absence. Fix: add Rule 7 to the system prompt
("if not found after two searches, state it doesn't exist and ask the user").

---

## Phase 4: Adding Structured Logging to polycode

Python's `logging` module is already imported in every polycode file. Most calls
are just `log.debug(...)` or `log.info(...)`. But by default, nothing is configured
— logs go nowhere.

Add a logging configuration that writes detailed agent activity to a rotating log
file, separate from the audit log:

```python
# src/polycode/logging_config.py
"""
Structured logging setup for polycode.

Writes JSON-formatted log entries to .polycode/debug.log
so you can correlate agent decisions with system events.

Usage in main.py (or repl.py for debugging):
    from polycode.logging_config import setup_logging
    setup_logging(level="DEBUG")   # during debugging
    setup_logging(level="WARNING") # in production (quiet)
"""
from __future__ import annotations

import json
import logging
import logging.handlers
from datetime import datetime, timezone
from pathlib import Path


class JsonFormatter(logging.Formatter):
    """Format log records as JSON lines for easy parsing."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging(level: str = "INFO", log_dir: Path = Path(".polycode")) -> None:
    """
    Configure logging for polycode.

    - Console: WARNING and above only (don't clutter the terminal)
    - File: DEBUG and above, JSON format, rotating (5MB max, 3 backups)

    Args:
        level: The minimum level to write to the log file.
               Use "DEBUG" during active debugging, "INFO" normally.
        log_dir: Directory for the debug log file.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "debug.log"

    # ── Root logger ──────────────────────────────────────────────────────────
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)   # capture everything at root level

    # ── Console handler (quiet) ──────────────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root.addHandler(console_handler)

    # ── File handler (verbose, JSON) ─────────────────────────────────────────
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,   # 5MB per file
        backupCount=3,               # keep 3 rotated files
        encoding="utf-8",
    )
    file_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
    file_handler.setFormatter(JsonFormatter())
    root.addHandler(file_handler)

    # ── Suppress noisy third-party loggers ───────────────────────────────────
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("litellm").setLevel(logging.ERROR)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
```

Now add **strategic log points** to the orchestrator so you can see each ReAct
iteration without reading the full message trace:

```python
# Add to orchestrator.py — inside the for loop:

for iteration in range(MAX_ITERATIONS):
    log.debug(
        "ReAct iteration %d | model=%s | messages=%d | pending_tool_calls=0",
        iteration, decision.model_id, len(messages),
    )

    content, tool_calls_raw, finish_reason, in_tok, out_tok = (
        await self._call_llm(...)
    )

    log.debug(
        "LLM response | iteration=%d | finish=%s | tools=%d | in_tok=%d | out_tok=%d",
        iteration, finish_reason, len(tool_calls_raw), in_tok, out_tok,
    )

    if not tool_calls_raw:
        log.info("Agent completed in %d iterations | total_tools=%d", iteration, total_tool_calls)
        break

    for tc in tool_calls_raw:
        log.debug(
            "Dispatching tool | name=%s | args_preview=%s",
            tc["function"]["name"],
            tc["function"]["arguments"][:100],
        )
```

Now when you run with `DEBUG` logging, `.polycode/debug.log` records every iteration:

```json
{"ts":"2026-04-18T09:12:03Z","level":"DEBUG","logger":"polycode.agent.orchestrator","msg":"ReAct iteration 0 | model=claude-haiku-4-5-20251001 | messages=2 | pending_tool_calls=0"}
{"ts":"2026-04-18T09:12:04Z","level":"DEBUG","logger":"polycode.agent.orchestrator","msg":"LLM response | iteration=0 | finish=tool_calls | tools=1 | in_tok=842 | out_tok=23"}
{"ts":"2026-04-18T09:12:04Z","level":"DEBUG","logger":"polycode.agent.orchestrator","msg":"Dispatching tool | name=read_file | args_preview={\"path\": \"src/auth.py\"}"}
{"ts":"2026-04-18T09:12:04Z","level":"DEBUG","logger":"polycode.agent.orchestrator","msg":"ReAct iteration 1 | model=claude-haiku-4-5-20251001 | messages=5 | pending_tool_calls=0"}
{"ts":"2026-04-18T09:12:05Z","level":"INFO","logger":"polycode.agent.orchestrator","msg":"Agent completed in 1 iterations | total_tools=1"}
```

### Reading the Debug Log

```bash
# Stream the log in real time (while polycode is running)
tail -f .polycode/debug.log | python -c "
import sys, json
for line in sys.stdin:
    try:
        e = json.loads(line.strip())
        print(f\"{e['ts'][11:19]} [{e['level']:<7}] {e['msg']}\")
    except:
        print(line.strip())
"

# Find all iterations that used more than 5 tool calls
grep "Agent completed" .polycode/debug.log | python -c "
import sys, json
for line in sys.stdin:
    e = json.loads(line)
    if 'total_tools' in e['msg']:
        print(e['msg'])
"
```

---

## Phase 5: The Five-Step Diagnosis Protocol

When an agent fails, run through this protocol in order. Stop as soon as you
identify the domain. Don't skip steps — the most obvious guess is often wrong.

### Step 1: Check the Audit Log for the Pattern

```bash
tail -50 .polycode/audit.log | python -c "
import sys, json
entries = [json.loads(l) for l in sys.stdin]
tools_used = [e['tool'] for e in entries]

# Count calls per tool
from collections import Counter
print('Tool usage:')
for tool, count in Counter(tools_used).most_common():
    print(f'  {count:3d}x {tool}')

# Check for loops (same tool + same args called 3+ times)
from collections import defaultdict
call_counts = defaultdict(int)
for e in entries:
    key = e['tool'] + ':' + str(sorted(e['args'].items()))
    call_counts[key] += 1

loops = {k: v for k, v in call_counts.items() if v >= 3}
if loops:
    print('\nPossible loops detected:')
    for call, count in loops.items():
        print(f'  {count}x {call[:100]}')
"
```

**What you're looking for:**
- Any tool called 5+ times → possible loop
- `denied-policy` → permission level too strict
- Zero `run_bash` calls for a task that needed it → wrong routing
- Expected tool missing entirely → routing or tool set issue

### Step 2: Check the Routing Decision

Add temporary routing logging to `repl.py`:

```python
# In _process_turn(), after the route() call:
decision = await route(...)
print(f"\n[DEBUG ROUTING]")
print(f"  task_type  : {decision.task_type}")
print(f"  model      : {decision.model_name} ({decision.model_id})")
print(f"  tools      : {decision.tools}")
print(f"  strategy   : {decision.strategy}")
print(f"  reasoning  : {decision.reasoning}")
```

Or add a `/debug-routing` command to `commands.py`:

```python
async def _cmd_debug_routing(args: str, state: REPLState) -> None:
    """Show the routing decision for the next message."""
    if not args:
        state.console.print("[yellow]Usage: /debug-routing <message>[/yellow]")
        return

    from polycode.agent.router import route
    decision = await route(args, state.settings)

    from rich.table import Table
    table = Table(title="Routing Decision", show_header=False, box=None)
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("task_type",  decision.task_type)
    table.add_row("complexity", decision.complexity)
    table.add_row("model",      f"{decision.model_name} ({decision.model_id})")
    table.add_row("strategy",   decision.strategy)
    table.add_row("reasoning",  decision.reasoning)
    table.add_row("tools",      "\n".join(decision.tools) or "(none)")
    table.add_row("fallback",   decision.fallback_model_id or "(none)")

    state.console.print(table)
```

Register it:
```python
# In commands.py _HANDLERS dict:
"debug-routing": _cmd_debug_routing,
```

Now you can test routing without running a full agent turn:

```
> /debug-routing fix the crash in auth.py
```

```
┌─────────────────────────────────┐
│        Routing Decision         │
├────────────┬────────────────────┤
│ task_type  │ debugging          │
│ complexity │ medium             │
│ model      │ claude-sonnet-4-6  │
│ strategy   │ direct             │
│ reasoning  │ Bug fix request    │
│ tools      │ read_file          │
│            │ grep_files         │
│            │ run_bash           │
│            │ git_blame          │
│ fallback   │ gpt-4o             │
└────────────┴────────────────────┘
```

If the routing decision looks wrong — wrong task type, wrong model, missing tools —
the problem is in Domain 1 (Routing). Fix `_ROUTER_SYSTEM` in `router.py` or the
routing rules in `models.yaml`.

### Step 3: Dump the Full Message Trace

Add this temporarily to `_process_turn()` in `repl.py`:

```python
# At the end of _process_turn(), after orchestrator.run():
_, state.messages = await orchestrator.run(...)

# ADD THIS for debugging:
import os
if os.environ.get("POLYCODE_DEBUG_TRACE"):
    from debug_utils import dump_trace, summarise_trace
    dump_trace(state.messages, f".polycode/trace_{turn_count}.txt")
    print(summarise_trace(state.messages))
```

Activate it:
```bash
POLYCODE_DEBUG_TRACE=1 python -m polycode
```

After each turn, you get both a summary in the terminal and a full trace file.
Reading the trace tells you:

- Did the agent read before it edited? (look for `read_file` before `edit_file`)
- Did the agent think out loud before calling tools? (look for reasoning text in ASST messages)
- Did tool results contain what the agent needed? (look for short/empty TOOL results)
- Did the agent call tools in parallel or in series? (multiple `→ tool(...)` on the same ASST message = parallel)

### Step 4: Inspect a Suspicious Tool Result

Sometimes the tool is called correctly, but its output is the problem. The agent
gets bad information and makes a wrong decision.

Add a tool result inspector:

```python
# debug_utils.py (add to existing file)

def find_empty_tool_results(messages: list[dict]) -> list[tuple[int, str]]:
    """
    Find tool results that are suspiciously short or empty.
    Short results often mean the tool didn't find what the agent needed.

    Returns: list of (message_index, tool_call_id) for suspicious results.
    """
    suspicious = []
    for i, msg in enumerate(messages):
        if msg.get("role") == "tool":
            content = str(msg.get("content") or "")
            # Suspiciously short: under 50 chars, or starts with [error]
            if len(content) < 50 or content.startswith("[error]") or content.startswith("[tool error]"):
                suspicious.append((i, msg.get("tool_call_id", "?"), content[:100]))
    return suspicious


def trace_tool_sequence(messages: list[dict]) -> list[str]:
    """
    Extract just the tool call sequence in order.
    Useful for checking if the agent called tools in the right order.

    Returns: ["read_file(src/auth.py)", "edit_file(src/auth.py)", ...]
    """
    import json
    calls = []
    for msg in messages:
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls", []):
                name = tc.get("function", {}).get("name", "?")
                args_raw = tc.get("function", {}).get("arguments", "{}")
                try:
                    args = json.loads(args_raw)
                    # Show the most important arg
                    key_arg = args.get("path") or args.get("command") or args.get("pattern") or args.get("task") or "..."
                    calls.append(f"{name}({key_arg!r})")
                except Exception:
                    calls.append(f"{name}(?)")
    return calls
```

Usage in a debugging session:

```python
answer, messages = await orchestrator.run(...)

# Check: did the agent edit before reading?
sequence = trace_tool_sequence(messages)
print("Tool sequence:", " → ".join(sequence))
# Output: read_file('src/auth.py') → edit_file('src/auth.py') → run_bash('pytest')
# If it shows: edit_file('src/auth.py') → run_bash('pytest')
# Problem: agent edited without reading first

# Check: did any tools return errors?
bad_results = find_empty_tool_results(messages)
if bad_results:
    print("Suspicious tool results:")
    for idx, call_id, preview in bad_results:
        print(f"  [{idx}] {call_id}: {preview}")
```

### Step 5: Isolate with a Minimal Reproduction

Once you know approximately what went wrong, create the smallest possible test case
that reproduces it. This is the "minimal repro" technique from software debugging
applied to agents.

```python
# minimal_repro.py — run this script standalone to reproduce the failure
"""
Minimal reproduction of: [describe the failure here]
Observed: agent calls edit_file without reading first
Expected: agent calls read_file, then edit_file
"""
import asyncio
from pathlib import Path
from polycode.config.settings import get_settings
from polycode.agent.orchestrator import Orchestrator
from polycode.agent.router import route
from polycode.agent.context import ContextManager, TokenUsage
from polycode.tools.permissions import PermissionGate
from polycode.cli.display import console

# Setup
settings = get_settings()
settings.load_models_yaml(Path("models.yaml"))
settings.export_env_vars()

gate = PermissionGate(
    permissions={k: "auto" for k in ["read_file", "edit_file", "grep_files"]},
    path_rules=[],
    console=console,
)
orchestrator = Orchestrator(
    permission_gate=gate,
    context_mgr=ContextManager(),
    usage=TokenUsage(),
)

async def reproduce():
    # The exact input that caused the failure
    user_input = "Add a None check to the login function in src/auth.py"

    decision = await route(user_input, settings)
    print(f"Routing: {decision.task_type} → {decision.model_name}")
    print(f"Tools: {decision.tools}")

    answer, messages = await orchestrator.run(
        user_message=user_input,
        messages=[],
        decision=decision,
    )

    # Check the tool sequence
    from debug_utils import trace_tool_sequence, summarise_trace
    print("\nTool sequence:")
    print(" → ".join(trace_tool_sequence(messages)))

    print("\nFull trace summary:")
    print(summarise_trace(messages))

    print(f"\nFinal answer:\n{answer}")

asyncio.run(reproduce())
```

Run this in a loop as you make changes to the system prompt or tool descriptions.
When the tool sequence shows `read_file → edit_file` instead of `edit_file` alone,
the bug is fixed.

---

## Phase 6: Diagnosing Specific Failure Modes

Here are the eight most common failure modes, how to confirm them using the tools
above, and how to fix each one.

---

### Failure Mode 1: Loop Stagnation

**Symptoms in the audit log:**
```
grep_files called 8 times in 90 seconds
```

**Symptoms in the trace:**
```
[4] ASST  → grep_files(pattern='def authenticate')
[5] TOOL  No matches for 'def authenticate' in .
[6] ASST  Let me try with different path. → grep_files(pattern='def authenticate')
[7] TOOL  No matches for 'def authenticate' in .
[8] ASST  → grep_files(pattern='def authenticate', path='.')
```

**Confirm:** `trace_tool_sequence(messages)` shows 5+ identical calls.

**Root cause:** The thing being searched doesn't exist, and the agent can't
accept absence. Or: the tool returns an unhelpful error that the model interprets
as "try again."

**Fix 1 — Make the "not found" result conclusive:**
```python
# In search.py grep_files:
if not results:
    return (
        f"No matches for '{pattern}' in {root}. "
        f"The symbol/text does not appear to exist in this location. "
        f"Try search_symbol('{pattern}') or glob_files('**/*.py') to verify the file structure."
    )
```

**Fix 2 — Add an acceptance rule to the system prompt:**
```
Rules:
  7. If a file or symbol is not found after two searches, do not search again.
     State clearly that it was not found and ask the user for clarification.
```

---

### Failure Mode 2: Hallucinated File Paths

**Symptoms in the audit log:**
```
read_file called with path=src/utils/helpers.py
read_file returned: [error] File not found: src/utils/helpers.py
edit_file called with path=src/utils/helpers.py  ← WRONG: editing file that doesn't exist
```

**Symptoms in the trace:**
```
[2] ASST  I'll read the helpers file. → read_file(path='src/utils/helpers.py')
[3] TOOL  [error] File not found: src/utils/helpers.py
[4] ASST  I'll create it with the needed function. → write_file(path='src/utils/helpers.py', ...)
```

**Confirm:** `find_empty_tool_results(messages)` shows a `[error]` result
immediately followed by a write call in the sequence.

**Root cause:** The model assumed a file exists based on common project conventions.
The file doesn't actually exist. Instead of stopping, the model decided to create it.

**Fix 1 — Require path verification in the system prompt:**
```
Rules:
  8. Before editing or creating a file, verify its path exists with glob_files
     or file_tree. Do not assume paths from project conventions.
     If a file doesn't exist, ask the user before creating it.
```

**Fix 2 — Make the error message redirect:**
```python
# In files.py read_file:
if not path.exists():
    return (
        f"[error] File not found: {path}. "
        f"Try glob_files('**/{path.name}') to find the correct path."
    )
```

---

### Failure Mode 3: Wrong Routing — Task Misclassified

**Symptoms:** Agent received wrong tool set. A debugging task got `quick_response`
tools (none), or a greeting triggered `code_generation` tools.

**How to confirm:**
```bash
# In the debug log, look for the routing decision line
grep "routing" .polycode/debug.log | tail -5
```

Or use the `/debug-routing` command:
```
> /debug-routing hello there
```
Expected: `quick_response`, tools: `[]`
If you see: `code_generation`, tools: `[read_file, edit_file, ...]` → routing bug.

**Root cause 1 — Router model unavailable, defaulting to `code_generation`:**
Check `_call_router()` — if the router model is missing from `models.yaml`, it
returns `{}` and `route()` defaults to `code_generation`.

**Fix:**
```python
# In router.py _call_router():
model_def = settings.get_model(router_model_name)
if model_def is None:
    log.warning("Router model '%s' not found — defaulting.", router_model_name)
    return {}  # safe default kicks in
```
Make sure `router_model` in `models.yaml` matches an actual model key.

**Root cause 2 — Router prompt too vague for edge cases:**
The router classified an unusual input as the wrong type.

**Fix:** Add the failing input to the `Examples:` section of `_ROUTER_SYSTEM`:
```python
# Add to examples in _ROUTER_SYSTEM:
# "what's the capital of france?" → {"task_type":"quick_response",...}
# "summarize this code" → {"task_type":"explanation",...}
```

---

### Failure Mode 4: Correct Tool, Wrong Arguments

**Symptoms:** The tool was called, but with arguments that produce empty or
irrelevant results.

```
[4] ASST  → grep_files(pattern='login', path='.')
[5] TOOL  src/auth.py:47: result = login(token)
           src/views.py:12: if login(request.user):
           ...200 more results...
[6] ASST  → grep_files(pattern='login', path='.')   ← same call again
```

The tool returned too many results. The agent got overwhelmed and retried.

**Confirm:** Tool result length > 10,000 chars, immediately followed by another
call to the same tool.

**Root cause:** The search pattern is too broad. `grep_files(pattern="login")` matches
every call to login, not just the definition.

**Fix — Tool result quality, not quantity:**
Add to the system prompt:
```
Rules:
  9. Use search_symbol() to find definitions, not grep_files().
     Use grep_files() only when looking for patterns, not symbol names.
     Always make search patterns as specific as possible.
```

And improve the `search_symbol` description:
```python
@tool(
    description=(
        "Find WHERE a function, class, or variable is DEFINED. "
        "Use this instead of grep_files when you know the name of something "
        "and want to find its definition location. "
        "Much more precise than grep_files for symbol lookups."
    )
)
def search_symbol(name: str, path: str = ".") -> str: ...
```

---

### Failure Mode 5: Permission Blocking the Agent

**Symptoms:** The agent asks to perform an action, you deny it, then the
agent gives up completely instead of trying an alternative.

**Symptoms in the audit log:**
```
{"tool":"run_bash","outcome":"user-denied","args":{"command":"pytest tests/ -v"}}
```

**Symptoms in the trace:**
```
[6] ASST  → run_bash(command='pytest tests/ -v')
[7] TOOL  [permission denied] Tool 'run_bash' was not approved.
[8] ASST  I'm unable to run tests as this was not approved. The fix has been applied.
```

The agent should handle denial gracefully — either try a different approach or
ask what to do, not silently give up.

**Fix — Add denial recovery to the system prompt:**
```
Rules:
  10. If a tool call is denied by the user, do not give up. Either:
      a) Ask the user if there is an alternative approach you should take, or
      b) Explain what you were trying to do and why, and suggest they run it manually.
      Never silently abandon a task because one tool was denied.
```

---

### Failure Mode 6: Context Window Overflow

**Symptoms:** Sudden decline in answer quality in a long session. Agent "forgets"
earlier decisions. Cost per turn increases.

**How to confirm:**
```python
# In the REPL, after a long session:
from polycode.agent.context import ContextManager
ctx = ContextManager(context_window=200_000)
util = ctx.utilisation(state.messages)
print(f"Context utilisation: {util:.0%}")
# If > 85%, you're close to the limit
```

**Root cause 1 — Rolling summariser didn't trigger:**
Check `should_summarise()` threshold (70%). If context hits 85%+ without
triggering, the summariser call may have failed silently.

Add logging to the REPL loop:
```python
# In repl.py, before the should_summarise check:
log.debug("Context utilisation: %.0f%%", ctx_mgr.utilisation(state.messages) * 100)
if ctx_mgr.should_summarise(state.messages):
    log.info("Triggering rolling summariser at %.0f%% context", ...)
```

**Root cause 2 — A tool result is enormous and not being trimmed:**
```python
# In repl.py or orchestrator.py, add a tool output size check:
for msg in messages:
    if msg.get("role") == "tool":
        content = str(msg.get("content", ""))
        if len(content) > 5000:
            log.warning(
                "Large tool result: %d chars from tool_call_id=%s",
                len(content), msg.get("tool_call_id", "?")
            )
```

**Fix:** `ContextManager.trim_tool_output()` exists but may not be called
frequently enough. Call it before every LLM request:
```python
# In orchestrator.py, before the LLM call:
self.ctx.trim_tool_output(messages, max_tool_chars=10_000)
```

---

### Failure Mode 7: Model Fallback Triggered Unexpectedly

**Symptoms:** Task takes much longer than usual and costs more. The quality seems
slightly lower than expected.

**How to confirm:**
```bash
grep "Retrying with fallback model" .polycode/debug.log
```

Or add logging to `_call_llm` in `orchestrator.py`:
```python
async def _call_llm(self, model, messages, tools, fallback_model=""):
    try:
        return await self._stream_completion(model, messages, tools)
    except Exception as exc:
        log.warning("Primary model '%s' failed: %s — trying fallback", model, exc)
        if fallback_model:
            return await self._stream_completion(fallback_model, messages, tools)
        raise
```

**Root cause:** Primary model timed out, rate-limited, or returned an error.

**Fix — Add fallback visibility to the UI:**
```python
# In repl.py _process_turn(), pass a callback to the orchestrator:
async def on_fallback(primary: str, fallback: str, reason: str) -> None:
    display.console.print(
        f"[yellow]⚠ Primary model '{primary}' unavailable ({reason}). "
        f"Using fallback: '{fallback}'[/yellow]"
    )
```

Now the user can see when they're getting a lower-quality response and why.

---

### Failure Mode 8: Subagent Silently Failed

**Symptoms:** Called `get_agent_result()`, got a result, but it's empty or
contains `[timeout]` or `[error]`.

**How to confirm:**
```python
# In commands.py _cmd_agent handler, add status detail:
if task_obj.error:
    console.print(f"[red]Error:[/red] {task_obj.error}")
if task_obj.status == "failed" and task_obj.result:
    console.print(f"[yellow]Partial result:[/yellow] {task_obj.result}")
```

Check the debug log for the subagent's activity:
```bash
grep "subagent" .polycode/debug.log | grep -v "Spawned"
```

**Root cause 1 — Timeout:**
The subagent's task took longer than `DEFAULT_TIMEOUT` (300 seconds).

**Fix:** Pass a longer timeout when the task is expected to be slow:
```python
# In agent_tools.py spawn_agent, or when calling pool.spawn():
pool.spawn(description=task, timeout=600)  # 10 minutes for long tasks
```

**Root cause 2 — Subagent hit an exception:**
```bash
grep "Subagent.*failed" .polycode/debug.log
```

The exception is logged in `subagents.py`:
```python
except Exception as exc:
    task_obj.error = f"{type(exc).__name__}: {exc}"
    log.exception("Subagent %s failed", task_obj.id)  # full stack trace here
```

The full stack trace is in the debug log at `ERROR` level — check there first.

---

## Phase 7: The Replay Technique

The most powerful debugging technique for complex failures: **replay**.

Take a saved session's message history and re-run it through a different model or
a modified prompt. This lets you:

- Compare two models on the same task
- Test whether a prompt change fixes a historical failure
- Understand what the model "would have said" at any point

```python
# replay.py — replay a saved session with modifications
"""
Replay a saved session through a different model or prompt to compare behavior.

Usage:
    python replay.py --session abc123 --model claude-opus-4-6 --stop-at 5
    python replay.py --session abc123 --inject-rule "Always read before editing"
"""
import asyncio
import argparse
import json
from pathlib import Path

from polycode.config.settings import get_settings
from polycode.memory.session import load
from polycode.agent.orchestrator import Orchestrator
from polycode.agent.router import RoutingDecision
from polycode.agent.context import ContextManager, TokenUsage
from polycode.tools.permissions import PermissionGate
from polycode.cli.display import console


async def replay(
    session_id: str,
    model_override: str = "",
    stop_at_turn: int = 999,
    inject_rule: str = "",
) -> None:
    settings = get_settings()
    settings.load_models_yaml(Path("models.yaml"))
    settings.export_env_vars()

    # Load the original session
    session = load(session_id)
    if session is None:
        print(f"Session '{session_id}' not found")
        return

    # Extract the user turns from the original session
    user_turns = [
        m for m in session.messages
        if m.get("role") == "user"
    ][:stop_at_turn]

    print(f"Replaying {len(user_turns)} turns from session {session_id}")
    if model_override:
        print(f"Model override: {model_override}")
    if inject_rule:
        print(f"Injected rule: {inject_rule}")
    print("-" * 60)

    gate = PermissionGate(
        permissions={t: "auto" for t in ["read_file", "edit_file", "grep_files",
                                          "run_bash", "git_status", "git_diff"]},
        path_rules=[],
        console=console,
    )
    orchestrator = Orchestrator(
        permission_gate=gate,
        context_mgr=ContextManager(),
        usage=TokenUsage(),
    )

    # Optionally inject an extra rule into the system prompt
    if inject_rule:
        from polycode.agent import orchestrator as orch_module
        original_prompt = orch_module._SYSTEM_PROMPT
        orch_module._SYSTEM_PROMPT = original_prompt + f"\n  X. {inject_rule}"

    messages = []
    for i, user_msg in enumerate(user_turns):
        user_text = user_msg.get("content", "")
        print(f"\n[Turn {i+1}] USER: {user_text[:80]}")

        from polycode.agent.router import route
        decision = await route(user_text, settings, force_model=model_override)
        print(f"         → {decision.model_name} | {decision.task_type}")

        answer, messages = await orchestrator.run(
            user_message=user_text,
            messages=messages,
            decision=decision,
        )
        print(f"         AGENT: {answer[:120]}")

    print(f"\nTotal tokens: {orchestrator.usage.total:,}")
    print(f"Est. cost:    ${orchestrator.usage.estimate_cost(decision.model_id):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--stop-at", type=int, default=999)
    parser.add_argument("--inject-rule", default="")
    args = parser.parse_args()

    asyncio.run(replay(
        args.session,
        model_override=args.model,
        stop_at_turn=args.stop_at,
        inject_rule=args.inject_rule,
    ))
```

Usage examples:

```bash
# Compare Claude Sonnet vs GPT-4o on the same session
python replay.py --session abc123 --model claude-sonnet-4-6
python replay.py --session abc123 --model gpt-4o

# Test if adding a rule fixes the loop stagnation bug
python replay.py --session abc123 \
  --inject-rule "If not found after two searches, stop searching and ask the user"

# Replay only the first 3 turns (isolate early failure)
python replay.py --session abc123 --stop-at 3
```

---

## Phase 8: The Debugging Decision Tree

When an agent fails, use this tree to find the root cause efficiently:

```
Agent produced wrong output
         │
         ▼
Did it call the right tools?
    │              │
   YES             NO
    │              │
    ▼              ▼
  DOMAIN 2      DOMAIN 1
Orchestration    Routing
    │              │
    │        Check routing with
    │        /debug-routing <input>
    │              │
    │        Wrong task_type?
    │         → Fix _ROUTER_SYSTEM
    │         → Add examples
    │
    ▼
Did tools return correct output?
    │              │
   YES             NO
    │              │
    ▼              ▼
  DOMAIN 2      DOMAIN 3
Orchestration    Tools
    │              │
    │        Check tool result in trace
    │        find_empty_tool_results()
    │              │
    │        Empty/error result?
    │         → Fix tool error message
    │         → Fix tool implementation
    │
    ▼
Did the agent use results correctly?
    │
    ▼
Check message trace for:
- Read before edit? → Add Rule 4 ("never guess, read first")
- Same tool repeated? → Add Rule 7 ("stop after two failed searches")
- Scope creep? → Add Rule 9 ("complete only what was asked")
- Ignored context? → Move injected context earlier in system message
- Over-explained? → Add "act first, explain concisely after"
```

---

## Phase 9: Environment Variables for Debugging

Quick reference of environment variables that activate debugging features:

```bash
# Full debug logging to .polycode/debug.log
POLYCODE_LOG_LEVEL=DEBUG python -m polycode

# Save message trace after each turn
POLYCODE_DEBUG_TRACE=1 python -m polycode

# Skip the router entirely — always use a specific model
python -m polycode --model claude-sonnet-4-6 --no-router

# Use local models only (faster iteration, no cost)
python -m polycode --local

# One-shot mode: single input, full trace, then exit
python -m polycode --prompt "fix the auth bug" 2>&1 | tee debug_run.txt

# Enable litellm verbose logging (shows raw API requests)
LITELLM_LOG=INFO python -m polycode
```

---

## Summary: The Debugging Principles for Agents

| Principle | What It Means |
|---|---|
| **Three domains, not one** | Route → Orchestrate → Tools. Localise the failure before diagnosing |
| **Audit log is your black box** | Every tool call is recorded. Read it before guessing |
| **Trace shows the thinking** | `summarise_trace()` reveals whether the agent reasoned correctly between actions |
| **Minimal repro is essential** | Reproduce the failure in a 20-line script before attempting a fix |
| **Loops always have a root cause** | Same tool called 5+ times means either: no acceptance of absence, or unhelpful error messages |
| **Routing is the first suspect** | If the agent had the wrong tools, the fix is in `models.yaml` or `_ROUTER_SYSTEM`, not the orchestrator |
| **Make errors actionable** | `"[error] File not found: X. Try glob_files('**/*.py') to find it."` beats `"[error] Not found."` |
| **Replay before you edit** | Test your proposed fix on the original failing session before changing production code |
| **Log at the right level** | WARNING in production, INFO normally, DEBUG only when actively debugging |
| **Fallbacks should be visible** | When the primary model fails and the fallback activates, tell the user |

---

*Part 10 continues the reliability theme from a different angle: Security & Safety.
How do you stop a malicious web page from hijacking your agent? How do you prevent
prompt injection? How do you design a tool set that can't be weaponised against the
user even if the model goes wrong?*
