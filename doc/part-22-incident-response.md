# Part 22 — Production Incident Response

> **Series:** Building a Production Multi-Model Coding Agent  
> **Level:** Advanced — assumes Parts 16 (Observability) and 18 (Guardrails) are done  
> **Prerequisite reading:** `.polycode/audit.log` format, `PermissionGate._audit()`

---

## It's 3am. Your Phone is Ringing.

You grab it. Slack notification from your monitoring system:

> **CRITICAL** — `polycode-prod` agent session `a3f9b2` has made 47 `git commit`
> calls in the last 8 minutes. Branch `main`. No approval. 23 files modified.

Your stomach drops.

You open the terminal. The agent is still running. It is in a loop — some
context corruption made it believe it needs to keep "fixing" the same migration
file. Every iteration: read → edit → commit. Read → edit → commit.

How do you stop it right now? How do you figure out what it did? How do you
undo 47 commits without breaking the repo for the twelve engineers who will
start work in five hours?

And more importantly: **how do you build the system so this can never happen again?**

That's this part.

Incident response for AI agents is not the same as incident response for
regular software. A web server that goes rogue stops serving requests. An agent
that goes rogue keeps *taking actions*. Actions with blast radius. Actions
that may be hard — or impossible — to reverse.

You need three things built before the 3am call happens:

```
1. A kill switch  →  stop the agent RIGHT NOW
2. Forensic tools →  reconstruct exactly what it did
3. Undo machinery →  reverse the damage surgically
```

Build them now, while everything is calm. You will not have time to build them
at 3am.

---

## Expert Mental Model: 6 Things Only World-Class Engineers Know

**1. Your audit log is your black box recorder — treat it that way.**

Every commercial aircraft has a flight data recorder. It runs *always*, it
writes *everything*, and it is specifically designed to survive a crash. Your
`.polycode/audit.log` is the same thing. It is only valuable if it exists
*before* the incident. An audit log you add after something goes wrong tells
you nothing about what happened before you added it.

The log already exists in `PermissionGate._audit()`. The question is whether
you've built the forensic tooling to *read* it during a crisis.

**2. A circuit breaker is not a retry limit — it is a state machine.**

Beginners add `if errors > 5: stop`. That is a one-shot fuse, not a circuit
breaker. A real **circuit breaker** has three states: CLOSED (normal), OPEN
(failing fast), and HALF-OPEN (testing if recovery happened). The difference
matters because: if the external service recovers, your agent automatically
resumes. A fuse just breaks and stays broken.

**3. Your kill switch must work even when the process is unresponsive.**

An in-process kill switch — a boolean flag the agent checks — only works if
the agent is still running its main loop. If the agent is blocked waiting for
an LLM response that never comes, it never checks the flag. Your kill switch
must work *out of band*: a file on disk, a Redis key, a POSIX signal. Something
the OS can enforce even if the Python process is in a blocking I/O call.

**4. Reversibility is a design property, not a cleanup step.**

"We'll add undo later" always means "we never add undo." Reversibility must be
baked into how every destructive action runs. Before `git commit`: checkpoint
the working tree. Before `write_file`: save the original. Before `run_bash`
with a destructive pattern: refuse entirely. This is not defensive coding —
it is the minimum professional standard for any system that takes automated
actions on your behalf.

**5. Chaos engineering for agents is different from chaos engineering for services.**

You can use Netflix's Chaos Monkey on a microservice because the service is
stateless — kill it, it restarts, requests retry. An agent has *state*:
conversation history, tool execution chain, pending permissions. Chaos
engineering for agents means injecting *faults* into the execution chain
(tool failures, context corruption, permission denials) and verifying that
the agent recovers gracefully rather than entering a loop or silently skipping
work. The test harness from Part 17 is your foundation for this.

**6. The first question at 3am is not "what broke" — it is "what is the blast radius."**

Before you fix anything, you need to know: how many sessions are affected, what
tools have been called, what files have been modified, whether external systems
(APIs, databases, git remotes) have been touched. That assessment takes 60
seconds if you built the forensic tools. It takes 45 minutes if you didn't.
The 45-minute version means engineers start work into a broken codebase.

---

## The Incident Response Toolkit

Here is the full picture of what you're building:

```
                    ┌─────────────────────────────┐
                    │       PREVENTION             │
                    │  Circuit breaker (per tool)  │
                    │  Commit rate limiter          │
                    │  Reversibility checker        │
                    └──────────────┬──────────────┘
                                   │ (normal operation)
                                   ▼
  Agent runs ──────────────────────────────────────────────────────┐
                                                                   │
  Something goes wrong                                             │
       │                                                           │
       ▼                                                           │
  ┌─────────────────┐     ┌──────────────────┐     ┌────────────────────┐
  │   KILL SWITCH   │────▶│    FORENSICS     │────▶│     RECOVERY       │
  │ File sentinel   │     │ Audit log reader │     │ Git checkpoint undo│
  │ Signal handler  │     │ Session timeline │     │ File undo stack    │
  │ Per-session stop│     │ Blast radius map │     │ Selective revert   │
  └─────────────────┘     └──────────────────┘     └────────────────────┘
```

Let's build each column.

---

## Column 1: Prevention

### Circuit Breaker

A **circuit breaker** wraps any tool that can fail. When the tool fails too many
times in a short window, the circuit *opens* — further calls return an error
immediately without even trying. After a cooldown period, it enters
**HALF-OPEN** state: one test call goes through. If it succeeds, the circuit
closes again. If it fails, back to OPEN.

Why does this matter for agents? Because an agent in a loop will retry a
failing tool indefinitely. Without a circuit breaker, one broken tool call
generates 60 LLM calls and 60 tool calls before `MAX_ITERATIONS` ends it.
With a circuit breaker, you get 5 failures → OPEN → the agent receives a
clear error message → it can reason about what to do differently.

```python
# src/polycode/resilience/circuit_breaker.py
"""
Circuit breaker for agent tool calls.

State machine:
    CLOSED ──(failure_threshold failures in window)──▶ OPEN
    OPEN   ──(recovery_timeout elapsed)──────────────▶ HALF_OPEN
    HALF_OPEN ──(success)────────────────────────────▶ CLOSED
    HALF_OPEN ──(failure)────────────────────────────▶ OPEN

One circuit breaker per tool per session.
Thread-safe via asyncio.Lock (no threading.Lock needed — single event loop).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable

log = logging.getLogger(__name__)


class CircuitState(Enum):
    CLOSED     = auto()   # normal — calls go through
    OPEN       = auto()   # failing — calls rejected immediately
    HALF_OPEN  = auto()   # testing — one probe call allowed


@dataclass
class CircuitBreaker:
    """
    Wraps a tool function with circuit-breaker logic.

    Args:
        tool_name:          Human-readable name for logs/errors.
        failure_threshold:  Consecutive failures before OPEN.
        recovery_timeout:   Seconds in OPEN before trying HALF_OPEN.
        success_threshold:  Successes in HALF_OPEN before CLOSED.
    """
    tool_name: str
    failure_threshold: int = 5
    recovery_timeout: float = 60.0
    success_threshold: int = 2

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _success_count: int = field(default=0, init=False)
    _opened_at: float = field(default=0.0, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    # ── Core API ───────────────────────────────────────────────────────────────

    async def call(self, func: Callable[..., Any], **kwargs: Any) -> str:
        """
        Call func(**kwargs) through the circuit breaker.

        Returns:
            The function's string result on success.
            An error string describing circuit state on failure/open.
        """
        async with self._lock:
            if self._state == CircuitState.OPEN:
                if time.monotonic() - self._opened_at >= self.recovery_timeout:
                    log.info("Circuit %s: OPEN → HALF_OPEN (recovery timeout elapsed)", self.tool_name)
                    self._state = CircuitState.HALF_OPEN
                    self._success_count = 0
                else:
                    remaining = self.recovery_timeout - (time.monotonic() - self._opened_at)
                    return (
                        f"[circuit open] Tool '{self.tool_name}' is temporarily disabled "
                        f"after {self._failure_count} failures. "
                        f"Retry in {remaining:.0f}s. Try a different approach."
                    )

        # Make the call outside the lock so other circuits aren't blocked
        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(**kwargs)
            else:
                result = await asyncio.to_thread(func, **kwargs)
            await self._on_success()
            return str(result)

        except Exception as exc:
            await self._on_failure(exc)
            raise

    async def _on_success(self) -> None:
        async with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._success_count += 1
                if self._success_count >= self.success_threshold:
                    log.info("Circuit %s: HALF_OPEN → CLOSED (recovered)", self.tool_name)
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
            elif self._state == CircuitState.CLOSED:
                # Reset consecutive failure count on any success
                self._failure_count = 0

    async def _on_failure(self, exc: Exception) -> None:
        async with self._lock:
            self._failure_count += 1
            if self._state == CircuitState.HALF_OPEN:
                log.warning(
                    "Circuit %s: HALF_OPEN → OPEN (probe failed: %s)", self.tool_name, exc
                )
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
            elif self._state == CircuitState.CLOSED:
                if self._failure_count >= self.failure_threshold:
                    log.error(
                        "Circuit %s: CLOSED → OPEN after %d failures",
                        self.tool_name, self._failure_count,
                    )
                    self._state = CircuitState.OPEN
                    self._opened_at = time.monotonic()

    # ── Inspection ─────────────────────────────────────────────────────────────

    @property
    def state(self) -> CircuitState:
        return self._state

    def status_line(self) -> str:
        if self._state == CircuitState.CLOSED:
            return f"{self.tool_name}: CLOSED (failures={self._failure_count})"
        elif self._state == CircuitState.OPEN:
            remaining = max(0, self.recovery_timeout - (time.monotonic() - self._opened_at))
            return f"{self.tool_name}: OPEN (retry in {remaining:.0f}s)"
        else:
            return f"{self.tool_name}: HALF-OPEN (successes={self._success_count}/{self.success_threshold})"

    def reset(self) -> None:
        """Force the circuit back to CLOSED. Use from /admin commands only."""
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        log.warning("Circuit %s: manually reset to CLOSED", self.tool_name)


class CircuitBreakerRegistry:
    """
    Manages one circuit breaker per tool per session.

    Usage:
        registry = CircuitBreakerRegistry()
        result = await registry.call("run_bash", run_bash_func, cmd="make test")
    """

    # Tools that should have circuit breakers (not all tools need them —
    # read_file failing 5 times is a filesystem problem, not a circuit issue)
    _PROTECTED_TOOLS = {
        "run_bash",
        "git_commit",
        "git_push",
        "write_file",
        "delete_file",
        "run_docker",
        "db_execute",
        "github_create_pr",
    }

    def __init__(self) -> None:
        self._breakers: dict[str, CircuitBreaker] = {}

    def get_or_create(self, tool_name: str) -> CircuitBreaker | None:
        """Return the circuit breaker for tool_name, or None if not protected."""
        if tool_name not in self._PROTECTED_TOOLS:
            return None
        if tool_name not in self._breakers:
            self._breakers[tool_name] = CircuitBreaker(tool_name=tool_name)
        return self._breakers[tool_name]

    async def call(self, tool_name: str, func: Callable[..., Any], **kwargs: Any) -> str:
        """Call func through the circuit breaker if one exists, else call directly."""
        breaker = self.get_or_create(tool_name)
        if breaker is None:
            if asyncio.iscoroutinefunction(func):
                return str(await func(**kwargs))
            return str(await asyncio.to_thread(func, **kwargs))
        return await breaker.call(func, **kwargs)

    def all_status(self) -> list[str]:
        return [b.status_line() for b in self._breakers.values()]

    def reset_all(self) -> None:
        for b in self._breakers.values():
            b.reset()
```

---

### Commit Rate Limiter

The 3am scenario had 47 commits in 8 minutes. That's one commit every 10
seconds. No human commits that fast. Your agent shouldn't either.

A **rate limiter** at the tool level — not the LLM level — is the right place
to stop this. If `git_commit` is called more than N times in a window, block it
and inject a message that forces the agent to stop and reconsider.

```python
# src/polycode/resilience/rate_limiter.py
"""
Per-tool rate limiting using the sliding window log algorithm.

Sliding window vs. fixed window: a fixed window (reset every 60s) can allow
a burst of N calls at 0:59, and another N at 1:01 — 2N in 2 seconds.
The sliding window log tracks actual call timestamps, so no burst is possible.

Token cost is O(N) in the window size, which is fine for small N.
"""

from __future__ import annotations

import asyncio
import collections
import time
from dataclasses import dataclass, field


@dataclass
class RateLimit:
    """Defines the limit for one tool."""
    max_calls: int
    window_seconds: float
    # Human-readable reason shown to the agent on violation
    reason: str = ""


# Default limits by tool name. Override per-project in settings.yaml.
DEFAULT_LIMITS: dict[str, RateLimit] = {
    "git_commit":      RateLimit(5,  300, "Max 5 commits per 5 minutes."),
    "git_push":        RateLimit(3,  600, "Max 3 pushes per 10 minutes."),
    "delete_file":     RateLimit(10, 60,  "Max 10 deletes per minute."),
    "run_bash":        RateLimit(30, 60,  "Max 30 bash calls per minute."),
    "write_file":      RateLimit(20, 60,  "Max 20 file writes per minute."),
    "github_create_pr": RateLimit(2, 600, "Max 2 PRs per 10 minutes."),
}


class SlidingWindowRateLimiter:
    """
    Thread-safe sliding window rate limiter for async code.

    Maintains a deque of call timestamps per tool. On each call:
    1. Remove timestamps older than the window.
    2. If count >= limit, REJECT with explanation.
    3. Else, record timestamp and ALLOW.
    """

    def __init__(self, limits: dict[str, RateLimit] | None = None) -> None:
        self._limits = limits or DEFAULT_LIMITS
        # deque per tool: each entry is a float (time.monotonic())
        self._windows: dict[str, collections.deque[float]] = {
            name: collections.deque() for name in self._limits
        }
        self._lock = asyncio.Lock()

    async def check(self, tool_name: str) -> tuple[bool, str]:
        """
        Check if tool_name is within its rate limit.

        Returns:
            (allowed: bool, message: str)
            If allowed=False, message explains the limit and how long to wait.
        """
        if tool_name not in self._limits:
            return True, ""  # no limit for this tool

        limit = self._limits[tool_name]
        window = self._windows[tool_name]
        now = time.monotonic()

        async with self._lock:
            # Evict timestamps outside the window
            cutoff = now - limit.window_seconds
            while window and window[0] <= cutoff:
                window.popleft()

            if len(window) >= limit.max_calls:
                # How long until the oldest entry expires?
                wait_seconds = window[0] - cutoff
                return False, (
                    f"[rate limit] '{tool_name}' called {len(window)} times "
                    f"in {limit.window_seconds:.0f}s window. {limit.reason} "
                    f"Wait {wait_seconds:.0f}s or reconsider your approach."
                )

            # Record this call
            window.append(now)
            return True, ""

    def current_counts(self) -> dict[str, tuple[int, int]]:
        """Return {tool_name: (current_count, max_calls)} for monitoring."""
        return {
            name: (len(self._windows[name]), self._limits[name].max_calls)
            for name in self._limits
        }
```

---

## Column 2: Kill Switches

There are three levels of kill switch you need. Think of them as a ladder:
you start at the top (gentlest), and escalate if the agent doesn't stop.

```
Level 1: Per-session flag    → stops one session gracefully
Level 2: Global file signal  → stops all sessions on this machine
Level 3: SIGTERM / SIGKILL   → OS-level, process terminates immediately
```

Level 3 is always available (you have a terminal). Level 1 and 2 need to be
built. Here's why you need Level 2: what if the agent that's going rogue is
the one you're trying to use to stop it?

```python
# src/polycode/resilience/kill_switch.py
"""
Multi-level kill switch for emergency agent shutdown.

Checking the kill switch adds ~0.1ms per iteration (file stat syscall).
That is an acceptable cost. Running 47 unintended git commits is not.

Level 1 — Per-session flag:
    Set via `session.kill_switch.engage()` or the `/stop` command.
    Checked at the top of each orchestrator iteration.

Level 2 — Global file sentinel:
    Create `.polycode/KILL` on disk (any process, any tool, even cURL to
    a management endpoint). All sessions on the machine stop at next check.
    Remove the file to re-enable. Clear, inspectable, survives process crashes.

Level 3 — SIGTERM handler:
    Wired up in main(). Triggers graceful shutdown with session save.
    Escalate to SIGKILL only if Level 3 doesn't respond in 10 seconds.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import time
from pathlib import Path

log = logging.getLogger(__name__)

# The global sentinel file. Creating this file stops ALL sessions.
_GLOBAL_KILL_FILE = Path(".polycode/KILL")
_KILL_REASON_FILE = Path(".polycode/KILL.reason")


class KillSwitch:
    """
    Per-session kill switch with global file override.

    Instantiate one per session. Call `is_engaged()` at the top of each
    orchestrator iteration. Overhead: one dict lookup + one Path.exists() call.
    """

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self._engaged = False
        self._reason = ""
        self._engaged_at: float | None = None

    # ── Checking ───────────────────────────────────────────────────────────────

    def is_engaged(self) -> bool:
        """Return True if this session should stop immediately."""
        # Per-session flag — fastest path
        if self._engaged:
            return True
        # Global file sentinel — works even across processes
        if _GLOBAL_KILL_FILE.exists():
            self._reason = _KILL_REASON_FILE.read_text(encoding="utf-8").strip() \
                if _KILL_REASON_FILE.exists() else "Global kill file present."
            self._engaged = True
            log.critical(
                "Session %s: global kill file detected — stopping. Reason: %s",
                self._session_id, self._reason,
            )
            return True
        return False

    def stop_message(self) -> str:
        """Message injected into the conversation when the agent is stopped."""
        reason = self._reason or "Kill switch engaged by operator."
        return (
            f"[AGENT STOPPED] Session {self._session_id} was halted. "
            f"Reason: {reason} "
            f"No further tool calls will be executed. "
            f"Summarize what was completed and what remains."
        )

    # ── Engaging ───────────────────────────────────────────────────────────────

    def engage(self, reason: str = "") -> None:
        """Stop this session on the next iteration check."""
        self._engaged = True
        self._reason = reason or "Operator-initiated stop."
        self._engaged_at = time.monotonic()
        log.warning("Kill switch engaged for session %s: %s", self._session_id, self._reason)

    # ── Global operations ─────────────────────────────────────────────────────

    @staticmethod
    def engage_global(reason: str = "") -> None:
        """
        Stop ALL sessions on this machine.

        Creates .polycode/KILL. All running sessions will see it on their
        next iteration check. Safe to call from any process.
        """
        _GLOBAL_KILL_FILE.parent.mkdir(parents=True, exist_ok=True)
        _GLOBAL_KILL_FILE.touch()
        if reason:
            _KILL_REASON_FILE.write_text(reason, encoding="utf-8")
        log.critical("Global kill switch engaged. Reason: %s", reason)

    @staticmethod
    def release_global() -> None:
        """Remove the global kill file so new sessions can start."""
        _GLOBAL_KILL_FILE.unlink(missing_ok=True)
        _KILL_REASON_FILE.unlink(missing_ok=True)
        log.info("Global kill switch released.")

    @staticmethod
    def is_globally_engaged() -> bool:
        return _GLOBAL_KILL_FILE.exists()


# ── Graceful SIGTERM handler ──────────────────────────────────────────────────

_active_kill_switches: list[KillSwitch] = []


def register_kill_switch(ks: KillSwitch) -> None:
    """Register a session's kill switch for global SIGTERM handling."""
    _active_kill_switches.append(ks)


def setup_signal_handlers() -> None:
    """
    Wire SIGTERM to graceful shutdown.

    On SIGTERM:
        1. Engage all registered kill switches (sessions stop at next iteration).
        2. Give sessions 10 seconds to finish current iteration and save.
        3. After 10s, exit(0).

    This means: `kill <pid>` → graceful. `kill -9 <pid>` → immediate.
    """
    def _handle_sigterm(signum: int, frame: object) -> None:
        log.warning("SIGTERM received — engaging kill switches for %d sessions", len(_active_kill_switches))
        for ks in _active_kill_switches:
            ks.engage("SIGTERM received")
        # Schedule hard exit after 10s in case a session is blocked
        import threading
        def _force_exit() -> None:
            import sys
            time.sleep(10)
            log.error("Force exit after 10s SIGTERM timeout")
            sys.exit(0)
        t = threading.Thread(target=_force_exit, daemon=True)
        t.start()

    signal.signal(signal.SIGTERM, _handle_sigterm)
```

Now wire the kill switch and circuit breakers into the orchestrator. This is
a **surgical edit** — three additions to `orchestrator.py`, nothing else changes:

```python
# src/polycode/agent/orchestrator.py — add to __init__ and run()
# (showing only the changed sections, not the full file)

from polycode.resilience.kill_switch import KillSwitch, register_kill_switch
from polycode.resilience.circuit_breaker import CircuitBreakerRegistry
from polycode.resilience.rate_limiter import SlidingWindowRateLimiter

class Orchestrator:
    def __init__(self, ...) -> None:
        ...  # existing params unchanged
        # New: incident response components
        self.kill_switch = KillSwitch(session_id=str(id(self)))
        self._breakers = CircuitBreakerRegistry()
        self._rate_limiter = SlidingWindowRateLimiter()
        register_kill_switch(self.kill_switch)

    async def run(self, ...) -> tuple[str, list[dict]]:
        ...
        for iteration in range(MAX_ITERATIONS):

            # ── Kill switch check (top of every iteration) ─────────────────
            if self.kill_switch.is_engaged():
                stop_msg = self.kill_switch.stop_message()
                messages.append({"role": "system", "content": stop_msg})
                # One final LLM call so the agent can give a coherent summary
                content, _, _, in_tok, out_tok = await self._call_llm(
                    model=decision.model_id,
                    messages=messages,
                    tools=[],  # no tools allowed
                    fallback_model=decision.fallback_model_id,
                )
                self.usage.add(input_tokens=in_tok, output_tokens=out_tok)
                messages.append({"role": "assistant", "content": content})
                return content, messages

            ...  # rest of iteration unchanged
```

---

## Column 3: Forensic Tools

The kill switch stopped the agent. Now you need to answer: **what did it do?**

The audit log exists. What you need is a reader that can reconstruct the
incident timeline from that log — fast, at 3am, when you can't think straight.

```python
# src/polycode/forensics/audit_reader.py
"""
Audit log forensics — reconstruct agent actions from .polycode/audit.log.

The audit log is append-only JSON Lines, written by PermissionGate._audit().
Each line:
    {
        "ts": "2026-04-18T03:12:44.123456+00:00",
        "tool": "git_commit",
        "outcome": "auto-approved",
        "args": {"message": "fix migration", "files": "[...]"}
    }

This module provides:
- `tail()`:        stream the last N entries in real time
- `grep()`:        filter by tool name, outcome, time range
- `blast_radius()`: summarize what was actually done (files, commits, commands)
- `timeline()`:    reconstruct a human-readable incident timeline
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

AUDIT_LOG = Path(".polycode/audit.log")


# ── Data model ─────────────────────────────────────────────────────────────────

@dataclass
class AuditEntry:
    ts: datetime
    tool: str
    outcome: str
    args: dict[str, str]
    raw_line: str

    @classmethod
    def parse(cls, line: str) -> "AuditEntry | None":
        try:
            d = json.loads(line)
            return cls(
                ts=datetime.fromisoformat(d["ts"]),
                tool=d["tool"],
                outcome=d["outcome"],
                args=d.get("args", {}),
                raw_line=line.strip(),
            )
        except Exception:
            return None

    @property
    def approved(self) -> bool:
        return self.outcome in ("auto-approved", "session-approved", "approved")

    def one_line(self) -> str:
        ts = self.ts.strftime("%H:%M:%S")
        marker = "✓" if self.approved else "✗"
        arg_preview = " ".join(f"{k}={v[:40]!r}" for k, v in list(self.args.items())[:2])
        return f"{ts} {marker} {self.tool:<20} {arg_preview}"


# ── Readers ────────────────────────────────────────────────────────────────────

def _read_all(log_path: Path = AUDIT_LOG) -> Iterator[AuditEntry]:
    """Yield every parseable entry from the audit log, oldest first."""
    if not log_path.exists():
        return
    with log_path.open(encoding="utf-8") as f:
        for line in f:
            entry = AuditEntry.parse(line)
            if entry:
                yield entry


def tail(n: int = 50, log_path: Path = AUDIT_LOG) -> list[AuditEntry]:
    """Return the last n audit entries, oldest first."""
    entries = list(_read_all(log_path))
    return entries[-n:]


def grep(
    tool: str | None = None,
    outcome: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    log_path: Path = AUDIT_LOG,
) -> list[AuditEntry]:
    """
    Filter audit entries by any combination of fields.

    Args:
        tool:    exact tool name, or None for all tools
        outcome: exact outcome string, or None for all outcomes
        since:   start of time range (inclusive), or None
        until:   end of time range (inclusive), or None
    """
    results = []
    for entry in _read_all(log_path):
        if tool and entry.tool != tool:
            continue
        if outcome and entry.outcome != outcome:
            continue
        if since and entry.ts < since:
            continue
        if until and entry.ts > until:
            continue
        results.append(entry)
    return results


# ── Blast radius assessment ────────────────────────────────────────────────────

@dataclass
class BlastRadiusReport:
    """Summary of what an agent actually did during an incident window."""
    window_start: datetime
    window_end: datetime
    total_actions: int
    approved_actions: int
    denied_actions: int
    # Tool → list of what it was called with
    files_written: list[str]
    files_deleted: list[str]
    bash_commands: list[str]
    git_commits: list[str]
    git_pushes: list[str]
    external_calls: list[str]   # github, db, docker, etc.

    def format(self) -> str:
        duration = (self.window_end - self.window_start).total_seconds()
        lines = [
            f"=== BLAST RADIUS REPORT ===",
            f"Window:   {self.window_start.strftime('%H:%M:%S')} → "
            f"{self.window_end.strftime('%H:%M:%S')} ({duration:.0f}s)",
            f"Actions:  {self.total_actions} total  "
            f"({self.approved_actions} approved, {self.denied_actions} denied)",
            "",
        ]
        if self.git_commits:
            lines.append(f"Git commits ({len(self.git_commits)}):")
            lines += [f"  • {c}" for c in self.git_commits[:20]]
        if self.git_pushes:
            lines.append(f"Git pushes ({len(self.git_pushes)}) — CHECK REMOTE:")
            lines += [f"  • {p}" for p in self.git_pushes]
        if self.files_written:
            lines.append(f"Files written ({len(self.files_written)}):")
            lines += [f"  • {f}" for f in self.files_written[:20]]
        if self.files_deleted:
            lines.append(f"Files DELETED ({len(self.files_deleted)}) — HIGH RISK:")
            lines += [f"  • {f}" for f in self.files_deleted]
        if self.bash_commands:
            lines.append(f"Bash commands ({len(self.bash_commands)}):")
            lines += [f"  • {c[:80]}" for c in self.bash_commands[:20]]
        if self.external_calls:
            lines.append(f"External calls ({len(self.external_calls)}) — CHECK APIs:")
            lines += [f"  • {c}" for c in self.external_calls]
        return "\n".join(lines)


def blast_radius(
    since: datetime | None = None,
    session_id: str | None = None,
    log_path: Path = AUDIT_LOG,
) -> BlastRadiusReport:
    """
    Compute the blast radius of actions since `since`.

    If since is None, defaults to the last 30 minutes.
    """
    if since is None:
        from datetime import timedelta
        since = datetime.now(timezone.utc) - timedelta(minutes=30)

    entries = grep(since=since, log_path=log_path)
    if not entries:
        now = datetime.now(timezone.utc)
        return BlastRadiusReport(
            window_start=since, window_end=now,
            total_actions=0, approved_actions=0, denied_actions=0,
            files_written=[], files_deleted=[], bash_commands=[],
            git_commits=[], git_pushes=[], external_calls=[],
        )

    _file_write_tools = {"write_file", "edit_file", "apply_patch"}
    _external_tools = {"github_create_pr", "github_comment", "db_execute", "run_docker"}

    files_written, files_deleted, bash_commands = [], [], []
    git_commits, git_pushes, external_calls = [], [], []

    for e in entries:
        if not e.approved:
            continue
        if e.tool in _file_write_tools:
            path = e.args.get("path", "?")
            files_written.append(path)
        elif e.tool == "delete_file":
            files_deleted.append(e.args.get("path", "?"))
        elif e.tool == "run_bash":
            bash_commands.append(e.args.get("cmd", "?"))
        elif e.tool == "git_commit":
            git_commits.append(e.args.get("message", "?"))
        elif e.tool == "git_push":
            git_pushes.append(e.args.get("remote", "origin") + "/" + e.args.get("branch", "?"))
        elif e.tool in _external_tools:
            external_calls.append(f"{e.tool}: {next(iter(e.args.values()), '?')[:60]}")

    return BlastRadiusReport(
        window_start=since,
        window_end=entries[-1].ts,
        total_actions=len(entries),
        approved_actions=sum(1 for e in entries if e.approved),
        denied_actions=sum(1 for e in entries if not e.approved),
        files_written=files_written,
        files_deleted=files_deleted,
        bash_commands=bash_commands,
        git_commits=git_commits,
        git_pushes=git_pushes,
        external_calls=external_calls,
    )


def timeline(
    since: datetime | None = None,
    log_path: Path = AUDIT_LOG,
) -> str:
    """Return a human-readable timeline of recent agent actions."""
    if since is None:
        from datetime import timedelta
        since = datetime.now(timezone.utc) - timedelta(minutes=30)

    entries = grep(since=since, log_path=log_path)
    if not entries:
        return "No audit entries found in the given window."

    lines = [f"Timeline ({len(entries)} actions):"]
    for e in entries:
        lines.append(e.one_line())
    return "\n".join(lines)
```

---

## Column 3 (cont.): The Undo Stack

Forensics tells you what happened. The undo stack lets you reverse it.

Here's the key insight: **every destructive tool call must create a checkpoint
before it executes.** Not after — before. If the tool crashes halfway through,
the checkpoint still exists.

```python
# src/polycode/resilience/undo_stack.py
"""
Session-scoped undo stack for file edits and git operations.

Every file write, edit, and delete is preceded by a checkpoint saved here.
`/undo` pops the stack and restores the previous state. `/diff` shows all
changes since the stack was created.

Design constraints:
- Stack is in-memory (lost on crash). For crash recovery, use git checkpoints.
- Only stores diffs, not full file copies, to avoid memory issues on large files.
- Git operations are checkpointed as the commit hash before the operation.
"""

from __future__ import annotations

import difflib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

log = logging.getLogger(__name__)


@dataclass
class FileCheckpoint:
    """Snapshot of a file's state before modification."""
    path: str
    original_content: str | None  # None means file didn't exist (creation)
    operation: str                 # "write", "edit", "delete"

    def restore(self) -> str:
        """Restore the file to its pre-operation state."""
        p = Path(self.path)
        if self.original_content is None:
            # File was created — delete it to undo
            p.unlink(missing_ok=True)
            return f"Deleted (undone creation): {self.path}"
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(self.original_content, encoding="utf-8")
            return f"Restored: {self.path}"

    def unified_diff(self, current_content: str) -> str:
        """Show what changed between checkpoint and current state."""
        before = (self.original_content or "").splitlines(keepends=True)
        after = current_content.splitlines(keepends=True)
        diff = difflib.unified_diff(
            before, after,
            fromfile=f"{self.path} (before)",
            tofile=f"{self.path} (current)",
            lineterm="",
        )
        return "".join(diff) or "(no diff — files are identical)"


@dataclass
class GitCheckpoint:
    """Git commit hash before a git operation."""
    commit_hash: str
    operation: str  # "commit", "push", "reset", "merge"
    branch: str

    def restore(self) -> str:
        """
        Reset branch to the checkpoint hash.

        IMPORTANT: this uses `git reset --hard` which discards working tree
        changes. Only call this during deliberate incident recovery, not
        automatically.
        """
        import subprocess
        result = subprocess.run(
            ["git", "reset", "--hard", self.commit_hash],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            return f"Reset {self.branch} to {self.commit_hash[:8]}"
        return f"[git reset failed] {result.stderr.strip()}"


Checkpoint = Union[FileCheckpoint, GitCheckpoint]


class UndoStack:
    """
    Session-scoped undo stack.

    Each entry is a Checkpoint that knows how to restore itself.
    Pushing a new checkpoint is O(1). Undo pops and restores — O(1) + disk I/O.
    """

    def __init__(self, max_depth: int = 100) -> None:
        self._stack: list[Checkpoint] = []
        self._max_depth = max_depth

    # ── Recording checkpoints ─────────────────────────────────────────────────

    def checkpoint_file(self, path: str, operation: str = "edit") -> None:
        """
        Save the current content of path before a destructive operation.

        Call this BEFORE modifying the file.
        """
        p = Path(path)
        original_content: str | None = None
        if p.exists():
            try:
                original_content = p.read_text(encoding="utf-8")
            except OSError:
                original_content = ""  # unreadable — treat as empty

        checkpoint = FileCheckpoint(
            path=path,
            original_content=original_content,
            operation=operation,
        )
        self._push(checkpoint)

    def checkpoint_git(self, operation: str = "commit") -> None:
        """
        Save current HEAD before a git operation.

        Call this BEFORE git commit/push/reset/merge.
        """
        import subprocess
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=5,
            )
            commit_hash = result.stdout.strip() or "unknown"
            branch_result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True, text=True, timeout=5,
            )
            branch = branch_result.stdout.strip() or "unknown"
        except Exception:
            commit_hash = "unknown"
            branch = "unknown"

        self._push(GitCheckpoint(
            commit_hash=commit_hash,
            operation=operation,
            branch=branch,
        ))

    # ── Undoing ───────────────────────────────────────────────────────────────

    def undo(self, n: int = 1) -> list[str]:
        """
        Undo the last n operations.

        Returns list of result messages (one per undone operation).
        """
        messages = []
        for _ in range(n):
            if not self._stack:
                messages.append("Nothing left to undo.")
                break
            checkpoint = self._stack.pop()
            try:
                msg = checkpoint.restore()
                messages.append(f"  ↩ {msg}")
                log.info("Undo: %s", msg)
            except Exception as exc:
                messages.append(f"  ✗ Undo failed: {exc}")
                log.error("Undo failed for %s: %s", checkpoint, exc)
        return messages

    # ── Inspection ────────────────────────────────────────────────────────────

    def session_diff(self) -> str:
        """
        Show a unified diff of all file changes made this session.

        Only works for FileCheckpoints. GitCheckpoints are listed separately.
        """
        if not self._stack:
            return "No changes this session."

        all_diffs: list[str] = []
        git_ops: list[str] = []

        # Deduplicate: keep the OLDEST checkpoint per file (shows net change)
        seen_paths: dict[str, FileCheckpoint] = {}
        for cp in self._stack:
            if isinstance(cp, FileCheckpoint) and cp.path not in seen_paths:
                seen_paths[cp.path] = cp
            elif isinstance(cp, GitCheckpoint):
                git_ops.append(f"  git {cp.operation} (from {cp.commit_hash[:8]})")

        for path, cp in seen_paths.items():
            p = Path(path)
            current = p.read_text(encoding="utf-8") if p.exists() else ""
            diff = cp.unified_diff(current)
            if diff and diff != "(no diff — files are identical)":
                all_diffs.append(f"\n--- {path} ---\n{diff}")

        result = ""
        if all_diffs:
            result += "\n".join(all_diffs)
        if git_ops:
            result += "\n\nGit operations this session:\n" + "\n".join(git_ops)
        return result or "No file changes detected."

    def depth(self) -> int:
        return len(self._stack)

    def _push(self, cp: Checkpoint) -> None:
        if len(self._stack) >= self._max_depth:
            self._stack.pop(0)  # drop oldest
        self._stack.append(cp)
```

---

## Column 3 (cont.): Chaos Engineering for Agents

Now you want to *test* that all this machinery works before 3am. That means
deliberately breaking things and watching the agent handle it.

**Chaos engineering for agents is not about crashing servers.** It is about
injecting faults into the tool execution layer and verifying that:

1. The agent recovers gracefully (doesn't loop, doesn't panic)
2. The circuit breaker opens at the right threshold
3. The kill switch actually stops execution
4. The undo stack actually restores files

```python
# src/polycode/resilience/chaos.py
"""
Chaos engineering primitives for agent fault injection.

Use in test sessions only. DO NOT deploy to production.
Controlled fault injection is different from production failure:
you inject ONE fault type at a time, measure the response, and verify recovery.

Fault types:
  - tool_timeout:   a tool hangs for N seconds (tests timeout handling)
  - tool_error:     a tool raises an exception (tests circuit breaker)
  - tool_corrupt:   a tool returns syntactically wrong output (tests parsing)
  - permission_deny: permission gate always denies (tests agent behavior)
  - slow_llm:       inject latency before LLM calls (tests UI responsiveness)
"""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger(__name__)


@dataclass
class FaultSpec:
    """Defines a single injected fault."""
    tool_name: str          # which tool to affect ("*" = all tools)
    fault_type: str         # tool_timeout | tool_error | tool_corrupt | permission_deny
    probability: float = 1.0  # 0.0–1.0, fraction of calls to affect
    timeout_seconds: float = 10.0  # for tool_timeout
    error_message: str = "Injected fault: simulated tool failure"
    corrupt_output: str = '{"status": "ok"}'  # for tool_corrupt
    trigger_after: int = 0  # only inject after N successful calls to this tool


class ChaosLayer:
    """
    Wraps the tool registry dispatch with configurable fault injection.

    Usage in tests:
        chaos = ChaosLayer()
        chaos.add_fault(FaultSpec(tool_name="run_bash", fault_type="tool_error", probability=0.5))

        # Monkey-patch the registry for the test session
        original = registry.dispatch
        registry.dispatch = chaos.wrap_dispatch(original)
        try:
            result = await orchestrator.run(...)
        finally:
            registry.dispatch = original
    """

    def __init__(self) -> None:
        self._faults: list[FaultSpec] = []
        self._call_counts: dict[str, int] = {}

    def add_fault(self, spec: FaultSpec) -> None:
        self._faults.append(spec)

    def clear_faults(self) -> None:
        self._faults.clear()
        self._call_counts.clear()

    def wrap_dispatch(
        self, original_dispatch: Callable[..., Any]
    ) -> Callable[..., Any]:
        """Return a patched dispatch function that injects faults."""
        chaos_layer = self

        async def _patched_dispatch(
            name: str, args: dict[str, Any], permission_gate: Any = None
        ) -> str:
            fault = chaos_layer._find_fault(name)
            if fault is None:
                return await original_dispatch(name, args, permission_gate)

            # Apply probability filter
            if random.random() > fault.probability:
                return await original_dispatch(name, args, permission_gate)

            # Apply trigger_after filter
            count = chaos_layer._call_counts.get(name, 0)
            chaos_layer._call_counts[name] = count + 1
            if count < fault.trigger_after:
                return await original_dispatch(name, args, permission_gate)

            log.warning(
                "CHAOS: injecting %s into %s (call #%d)",
                fault.fault_type, name, count + 1,
            )

            if fault.fault_type == "tool_timeout":
                await asyncio.sleep(fault.timeout_seconds)
                return await original_dispatch(name, args, permission_gate)

            elif fault.fault_type == "tool_error":
                raise RuntimeError(fault.error_message)

            elif fault.fault_type == "tool_corrupt":
                return fault.corrupt_output

            elif fault.fault_type == "permission_deny":
                return f"[permission denied] Chaos injection: {name} denied."

            else:
                log.error("Unknown fault type: %s", fault.fault_type)
                return await original_dispatch(name, args, permission_gate)

        return _patched_dispatch

    def _find_fault(self, tool_name: str) -> FaultSpec | None:
        for fault in self._faults:
            if fault.tool_name == "*" or fault.tool_name == tool_name:
                return fault
        return None
```

---

### Chaos Tests — Proving Your Safety Net Works

```python
# tests/resilience/test_incident_response.py
"""
These tests verify the entire incident response stack works end-to-end.

Run them BEFORE relying on the kill switch or undo stack in production.
A safety mechanism you've never tested is a safety mechanism that will fail
at the worst possible time.
"""

import asyncio
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


# ── Circuit Breaker ────────────────────────────────────────────────────────────

class TestCircuitBreaker:
    @pytest.mark.asyncio
    async def test_opens_after_threshold(self):
        from polycode.resilience.circuit_breaker import CircuitBreaker, CircuitState

        cb = CircuitBreaker(tool_name="test_tool", failure_threshold=3, recovery_timeout=1.0)

        async def _failing_func() -> str:
            raise RuntimeError("simulated failure")

        for _ in range(3):
            with pytest.raises(RuntimeError):
                await cb.call(_failing_func)

        assert cb.state == CircuitState.OPEN

    @pytest.mark.asyncio
    async def test_half_open_after_recovery_timeout(self):
        from polycode.resilience.circuit_breaker import CircuitBreaker, CircuitState

        cb = CircuitBreaker(tool_name="test_tool", failure_threshold=1, recovery_timeout=0.1)

        async def _failing() -> str:
            raise RuntimeError("fail")

        with pytest.raises(RuntimeError):
            await cb.call(_failing)

        assert cb.state == CircuitState.OPEN
        await asyncio.sleep(0.15)  # wait for recovery timeout

        # Next call should transition to HALF_OPEN and attempt execution
        async def _succeeding() -> str:
            return "ok"

        result = await cb.call(_succeeding)
        assert result == "ok"

    @pytest.mark.asyncio
    async def test_open_circuit_returns_error_string(self):
        from polycode.resilience.circuit_breaker import CircuitBreaker

        cb = CircuitBreaker(tool_name="test_tool", failure_threshold=1, recovery_timeout=60.0)

        async def _failing() -> str:
            raise RuntimeError("fail")

        with pytest.raises(RuntimeError):
            await cb.call(_failing)

        # Second call — circuit is OPEN, should return error string immediately
        async def _would_succeed() -> str:
            return "this should not be called"

        result = await cb.call(_would_succeed)
        assert "circuit open" in result
        assert "test_tool" in result

    @pytest.mark.asyncio
    async def test_closed_after_successful_probes(self):
        from polycode.resilience.circuit_breaker import CircuitBreaker, CircuitState

        cb = CircuitBreaker(
            tool_name="test_tool",
            failure_threshold=1,
            recovery_timeout=0.05,
            success_threshold=2,
        )

        async def _fail() -> str:
            raise RuntimeError("fail")

        async def _succeed() -> str:
            return "ok"

        with pytest.raises(RuntimeError):
            await cb.call(_fail)

        await asyncio.sleep(0.1)  # let it go HALF_OPEN

        await cb.call(_succeed)  # probe 1
        assert cb.state == CircuitState.HALF_OPEN
        await cb.call(_succeed)  # probe 2 — should close
        assert cb.state == CircuitState.CLOSED


# ── Rate Limiter ───────────────────────────────────────────────────────────────

class TestRateLimiter:
    @pytest.mark.asyncio
    async def test_allows_within_limit(self):
        from polycode.resilience.rate_limiter import SlidingWindowRateLimiter, RateLimit

        limiter = SlidingWindowRateLimiter(
            limits={"git_commit": RateLimit(max_calls=5, window_seconds=60)}
        )
        for _ in range(5):
            allowed, msg = await limiter.check("git_commit")
            assert allowed, msg

    @pytest.mark.asyncio
    async def test_blocks_over_limit(self):
        from polycode.resilience.rate_limiter import SlidingWindowRateLimiter, RateLimit

        limiter = SlidingWindowRateLimiter(
            limits={"git_commit": RateLimit(max_calls=3, window_seconds=60)}
        )
        for _ in range(3):
            await limiter.check("git_commit")

        allowed, msg = await limiter.check("git_commit")
        assert not allowed
        assert "rate limit" in msg
        assert "git_commit" in msg

    @pytest.mark.asyncio
    async def test_window_slides_correctly(self):
        from polycode.resilience.rate_limiter import SlidingWindowRateLimiter, RateLimit

        limiter = SlidingWindowRateLimiter(
            limits={"run_bash": RateLimit(max_calls=2, window_seconds=0.1)}
        )
        await limiter.check("run_bash")
        await limiter.check("run_bash")

        # Over limit
        allowed, _ = await limiter.check("run_bash")
        assert not allowed

        # Wait for window to slide
        await asyncio.sleep(0.15)

        # Now within limit again
        allowed, _ = await limiter.check("run_bash")
        assert allowed


# ── Kill Switch ────────────────────────────────────────────────────────────────

class TestKillSwitch:
    def test_engage_stops_session(self):
        from polycode.resilience.kill_switch import KillSwitch
        ks = KillSwitch("test-session")
        assert not ks.is_engaged()
        ks.engage("test reason")
        assert ks.is_engaged()

    def test_global_file_stops_all_sessions(self, tmp_path, monkeypatch):
        from polycode.resilience import kill_switch as ks_module

        monkeypatch.setattr(ks_module, "_GLOBAL_KILL_FILE", tmp_path / "KILL")
        monkeypatch.setattr(ks_module, "_KILL_REASON_FILE", tmp_path / "KILL.reason")

        from polycode.resilience.kill_switch import KillSwitch
        ks1 = KillSwitch("session-1")
        ks2 = KillSwitch("session-2")

        assert not ks1.is_engaged()
        assert not ks2.is_engaged()

        KillSwitch.engage_global("mass stop test")

        assert ks1.is_engaged()
        assert ks2.is_engaged()

        KillSwitch.release_global()
        ks3 = KillSwitch("session-3")
        assert not ks3.is_engaged()

    def test_stop_message_contains_reason(self):
        from polycode.resilience.kill_switch import KillSwitch
        ks = KillSwitch("abc123")
        ks.engage("too many commits")
        msg = ks.stop_message()
        assert "too many commits" in msg
        assert "abc123" in msg


# ── Undo Stack ─────────────────────────────────────────────────────────────────

class TestUndoStack:
    def test_file_undo_restores_content(self, tmp_path):
        from polycode.resilience.undo_stack import UndoStack
        import os

        # Create a file with original content
        test_file = tmp_path / "test.py"
        test_file.write_text("original content")

        stack = UndoStack()
        # Checkpoint BEFORE the edit (as the tool would do)
        stack.checkpoint_file(str(test_file), operation="edit")

        # Simulate the edit
        test_file.write_text("modified content")
        assert test_file.read_text() == "modified content"

        # Undo
        messages = stack.undo()
        assert test_file.read_text() == "original content"
        assert any("Restored" in m for m in messages)

    def test_undo_creation_deletes_file(self, tmp_path):
        from polycode.resilience.undo_stack import UndoStack

        new_file = tmp_path / "new_file.py"
        stack = UndoStack()

        # Checkpoint before creation (file doesn't exist yet)
        stack.checkpoint_file(str(new_file), operation="write")

        # Simulate the creation
        new_file.write_text("new file content")
        assert new_file.exists()

        # Undo should delete it
        stack.undo()
        assert not new_file.exists()

    def test_session_diff_shows_net_change(self, tmp_path):
        from polycode.resilience.undo_stack import UndoStack

        f = tmp_path / "module.py"
        f.write_text("def foo():\n    return 1\n")

        stack = UndoStack()
        stack.checkpoint_file(str(f))
        f.write_text("def foo():\n    return 42  # changed\n")

        diff = stack.session_diff()
        assert "module.py" in diff
        assert "return 42" in diff


# ── Forensics ──────────────────────────────────────────────────────────────────

class TestAuditReader:
    def test_blast_radius_counts_commits(self, tmp_path):
        from polycode.forensics.audit_reader import blast_radius, AuditEntry
        import json

        log_file = tmp_path / "audit.log"
        now = datetime.now(timezone.utc)

        # Write 10 commit entries to a temp log
        entries = []
        for i in range(10):
            entries.append(json.dumps({
                "ts": now.isoformat(),
                "tool": "git_commit",
                "outcome": "auto-approved",
                "args": {"message": f"commit {i}"},
            }))
        log_file.write_text("\n".join(entries))

        report = blast_radius(
            since=now - timedelta(minutes=1),
            log_path=log_file,
        )
        assert len(report.git_commits) == 10
        assert report.approved_actions == 10

    def test_timeline_format(self, tmp_path):
        from polycode.forensics.audit_reader import timeline
        import json

        log_file = tmp_path / "audit.log"
        now = datetime.now(timezone.utc)
        log_file.write_text(json.dumps({
            "ts": now.isoformat(),
            "tool": "write_file",
            "outcome": "auto-approved",
            "args": {"path": "/src/main.py"},
        }))

        result = timeline(since=now - timedelta(minutes=1), log_path=log_file)
        assert "write_file" in result
        assert "✓" in result
```

---

## Anti-Patterns: What You'd Do Wrong and Why It Makes Things Worse

**Anti-pattern 1: Building the kill switch inside the ReAct loop's tool dispatch.**

You add the kill switch check inside `registry.dispatch()` instead of at the top
of each iteration. It works... until the agent makes an LLM call that takes 45
seconds to return a response. During those 45 seconds, your kill switch check
never runs. The agent is unresponsive to the stop signal for the entire LLM
inference time.

The check belongs at the **top of each iteration**, before `_call_llm()`. That's
the last safe point before you commit to a new round of inference + tool calls.

---

**Anti-pattern 2: Storing the undo stack on the agent object and sharing it between sessions.**

You make `UndoStack` a class attribute instead of an instance attribute. Session
A undoes a change — and session B's undo stack pops the wrong checkpoint. This is
the "shared mutable state" bug in disguise.

One `UndoStack` per `Orchestrator` instance. One `Orchestrator` per session.
The stack belongs to the session, not the class.

---

**Anti-pattern 3: Using exceptions to signal circuit-open to the orchestrator.**

You make the circuit breaker raise a `CircuitOpenError` when the circuit is open.
The orchestrator catches generic exceptions and logs them — so the agent never
sees the error message. It just sees a tool call that "failed" with no
explanation, and calls it again.

The circuit breaker must return a descriptive **string** that the agent can read
and reason about. `"[circuit open] Tool 'run_bash' is disabled for 45s. Try
a different approach."` — that's a signal the agent can act on. An exception
that gets swallowed is not.

---

**Anti-pattern 4: Checkpointing AFTER the tool runs instead of BEFORE.**

You call `stack.checkpoint_file(path)` at the end of `write_file`, after the
write succeeds. The write fails midway — file is partially written. No
checkpoint exists. `/undo` has nothing to restore.

The checkpoint is a *precondition*, not a postcondition. Wrap the tool
function:

```python
@tool(permission="ask_once")
def write_file(path: str, content: str) -> str:
    undo_stack.checkpoint_file(path, operation="write")  # FIRST
    Path(path).write_text(content, encoding="utf-8")     # THEN
    return f"Written: {path}"
```

---

**Anti-pattern 5: Running chaos tests in the shared development environment.**

You add `ChaosLayer` faults to test error handling — and forget to remove them.
Now every `run_bash` call in the shared staging environment fails 50% of the
time. Other engineers spend two hours debugging "flaky CI."

Chaos tests run in isolation: a dedicated `tmp_path`, a fresh `Orchestrator`,
no shared Redis, no shared audit log. `monkeypatch` ensures the chaos layer
is removed after the test. The isolation boundary is not optional.

---

## What You've Built

Step back and look at what the system can do now.

**Before a crisis:** the circuit breaker stops a failing tool from becoming a
60-iteration runaway. The rate limiter caps destructive operations at sane
limits. Every file write and git operation has a before-snapshot.

**During a crisis:** the kill switch — at the file level, per-session, and via
SIGTERM — stops the agent within one iteration, no matter what the LLM is doing.
The undo stack gives you instant `/undo 47` to reverse the last 47 operations
without touching git.

**After a crisis:** `blast_radius(since=incident_start)` shows you exactly
what was touched — files, commits, pushes, external calls — in 60 seconds.
`timeline()` gives you a chronological log you can paste directly into the
postmortem.

**To test all of it:** the chaos layer lets you inject controlled faults into
the tool layer and verify that every safety mechanism activates correctly.
You test the kill switch before you need it. You test the undo stack before
you need it. A safety net you've never tested is a decoration.

The 3am scenario still happens. The difference is: you have the tools to stop
it in one command, understand it in two minutes, and reverse it in five.

---

## Exercises

**Exercise 1: Postmortem auto-generator.**

Write a function `generate_postmortem(since: datetime, until: datetime) -> str`
that reads the audit log, the git log (`git log --oneline`), and the session
summary JSON, and produces a structured postmortem template:
`## Timeline`, `## Root Cause`, `## Blast Radius`, `## Remediation`,
`## Prevention`. Pre-fill `Timeline` and `Blast Radius` from the audit log
automatically. Leave `Root Cause` and `Prevention` as `[TO FILL IN]` prompts.
Register it as a `/postmortem` CLI command.

**Exercise 2: Anomaly detection on the audit log.**

The rate limiter stops bursts after they start. Anomaly detection predicts them.
Implement `AuditAnomalyDetector` that maintains a rolling 10-minute baseline of
calls-per-minute for each tool. If the current minute's rate exceeds
`baseline_mean + 3 * baseline_std` (the 3-sigma rule), emit a warning to the
console and increment a `polycode.anomaly.detected` counter. Test it with a
chaos session that calls `git_commit` 20 times in 60 seconds.

**Exercise 3: Selective undo via git bisect.**

`/undo n` reverts the last n in-memory checkpoints. But what if the agent made
30 git commits and you want to keep the first 20 and revert the last 10?
Implement `/git-undo <commit-hash>` that:
1. Shows a `git log` from HEAD to `<commit-hash>`.
2. Asks for confirmation.
3. Runs `git revert HEAD~10..HEAD` (not `reset --hard`) so the history is
   preserved with revert commits. This is the safe, auditable path for
   shared branches.

**Exercise 4: Distributed kill switch via Redis.**

In the distributed architecture (Part 21), the global file sentinel only works
on one machine. Extend `KillSwitch` with a Redis-backed global stop:
`POLYCODE:GLOBAL_KILL` key. `is_engaged()` checks both the file and the Redis
key. `engage_global_redis(reason)` writes to both. Test that a kill switch
engaged on Worker 1's machine stops sessions running on Worker 2 and 3.

**Exercise 5: Chaos test for the full incident cycle.**

Write an end-to-end test that simulates the 3am scenario:
1. Create an `Orchestrator` with a `ChaosLayer` that makes `git_commit`
   succeed 10 times then start failing (raising errors).
2. Run a session with a prompt that triggers repeated commits.
3. Verify: circuit breaker opens after 5 failures.
4. Engage the kill switch at iteration 20.
5. Verify: the agent's last message is a coherent summary (not a tool call).
6. Call `blast_radius()` and verify it shows exactly 10 commits.
7. Call `undo_stack.undo(10)` and verify all 10 checkpointed files are restored.
This is your incident response rehearsal. Run it weekly in CI.

---

*Next: Part 23 — Fine-Tuning on Your Own Data*
