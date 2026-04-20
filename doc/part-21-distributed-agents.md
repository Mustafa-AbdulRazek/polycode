# Part 21 — Distributed Agent Architecture

> **Series:** Building a Production Multi-Model Coding Agent  
> **Level:** Advanced — assumes you have built and run polycode locally  
> **Prerequisite reading:** Parts 16 (Observability), 20 (Long-Context)

---

## The War Story: Ten Engineers, One Python Process

It is Monday morning. Your team lead has just announced that polycode is ready
for the whole engineering org — eleven people, all starting their work day at
9 a.m. You watch the first seven sessions connect. Then engineer 8's `run_bash`
hangs compiling the backend. Engineers 9, 10, and 11 wait. Their cursors blink.
Their context is loaded in memory but nothing is executing.

You look at your deployment. It is a single `uvicorn` process. The
`Orchestrator` class has an `asyncio` event loop that is — by design — a
cooperative multitasking system. Every `await litellm.acompletion()` yields.
Every `await dispatch_parallel()` yields. But `asyncio.to_thread()` only moves
the blocking work to a thread-pool of size `min(32, cpu_count + 4)` — eight
threads on a four-core machine. When eight of those threads are blocked on I/O
or subprocesses, the ninth tool call waits for a thread to free up. The event
loop itself is fine. The _thread pool_ is the bottleneck.

That's the easy problem. The harder problem: your `PermissionGate` stores the
`ask_once` cache in a Python dict inside the same process. Engineer 1's "yes,
always use edit_file" answer is invisible to engineer 4's session running in a
different worker. The `ContextManager` that tracks rolling token usage is also
in-process. Scale to two processes and you've lost coherence entirely.

This part makes polycode horizontally scalable. Ten engineers, ten concurrent
sessions, each with isolated context, sharing a pool of stateless tool workers,
communicating through a durable message bus.

---

## Expert Mental Model: 5 Truths About Distributed Agents

**1. The problem is not concurrency — it is shared state.**

An asyncio agent handles ten concurrent users effortlessly as long as all state
is isolated per-session. The moment any component holds cross-session state
(permission cache, token counter, conversation history), adding a second process
breaks it. The distribution problem is fundamentally a _state design_ problem.
Solve that first; the concurrency follows automatically.

**2. Message queues decouple at the right boundary.**

The natural split in a ReAct agent is: _decide_ (LLM inference) versus _act_
(tool execution). LLM calls are I/O-bound and cheap to parallelize in one
process. Tool calls can be CPU-bound (compilation, test runs), require elevated
permissions, or need Docker sandboxing on a different host. A message queue lets
you scale tool workers independently of the inference engine — the insight used
by every major AI agent platform (LangGraph Cloud, Modal, Temporal).

**3. Redis Streams are a better fit than a task queue.**

Celery/RQ give you task queues: fire-and-forget with a result backend.
Redis Streams give you an ordered, persistent log with consumer groups. The
difference matters for agents: you need the execution _sequence_ preserved (tool
call 3 must see the result of tool call 2), you need exactly-once delivery with
acknowledgement (`XACK`), and you need the stream to survive a worker crash
without losing the pending item. Streams give you all three. Task queues give
you at-most-once or at-least-once without ordering guarantees.

**4. Session isolation means nothing crosses the session boundary.**

Every session gets its own Redis key namespace: `polycode:session:<id>:stream`,
`polycode:session:<id>:state`, `polycode:session:<id>:permissions`. No sharing.
This sounds wasteful until you realize that the Redis memory cost for a session
is a few hundred KB — negligible next to the LLM inference cost. Isolation
eliminates the entire class of "session A saw session B's answer" bugs that
plague naive deployments.

**5. The REPL process must be stateless by the time work reaches a worker.**

The REPL (the process reading user input and streaming output) does not execute
tools. It serializes the tool call into the stream and waits for the result. This
means the REPL can die and restart without losing work: the stream is durable.
This is the contract that makes rolling deployments, spot instance preemption,
and multi-region failover possible. Any architecture that lets the REPL hold
mutable execution state violates this contract.

---

## The Architecture

```
User REPL (per-engineer)
      │  HTTP/WebSocket
      ▼
┌─────────────────────┐
│  Session Gateway    │  ← one per deployment, handles auth, session routing
│  (FastAPI)          │
└──────┬──────────────┘
       │  Redis Streams
       ▼
┌──────────────────────────────────────────┐
│  Redis                                   │
│  polycode:session:<id>:tasks   (stream)  │
│  polycode:session:<id>:results (stream)  │
│  polycode:session:<id>:state   (hash)    │
│  polycode:session:<id>:perms   (hash)    │
│  polycode:worker:heartbeat     (sorted)  │
└──────┬───────────────────────────────────┘
       │  Consumer group: "workers"
       ▼
┌─────────────────────┐    ┌─────────────────────┐
│  Tool Worker 1      │    │  Tool Worker 2       │
│  (bash, files, git) │    │  (bash, files, git)  │
└─────────────────────┘    └──────────────────────┘
```

The Session Gateway runs the `Orchestrator` ReAct loop. When the loop decides to
call tools, instead of calling `registry.dispatch_parallel()` directly, it
writes tool-call messages to the session's task stream and awaits results on the
result stream. Workers pull from the task stream, execute the tool, and write the
result back.

---

## Implementation

### 1. Message protocol

Everything that crosses the Redis boundary is a typed, serializable message.
Never pass arbitrary Python objects through Redis.

```python
# src/polycode/distributed/protocol.py
"""
Wire protocol for agent ↔ worker communication over Redis Streams.

All messages are dicts serialized to JSON, stored as Redis stream entries.
Every message has: type, session_id, correlation_id, timestamp_ms.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class ToolCallMessage:
    """REPL → Worker: execute this tool."""
    type: Literal["tool_call"] = field(default="tool_call", init=False)
    session_id: str = ""
    correlation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    tool_call_id: str = ""          # OpenAI tool_call_id for the message thread
    permission_level: str = "auto"  # from ToolDef.permission_level

    def to_redis(self) -> dict[str, str]:
        """Flatten to {field: json_string} for XADD."""
        d = asdict(self)
        return {k: json.dumps(v) for k, v in d.items()}

    @classmethod
    def from_redis(cls, fields: dict[bytes, bytes]) -> "ToolCallMessage":
        decoded = {k.decode(): json.loads(v.decode()) for k, v in fields.items()}
        decoded.pop("type", None)
        return cls(**decoded)


@dataclass
class ToolResultMessage:
    """Worker → REPL: tool execution finished."""
    type: Literal["tool_result"] = field(default="tool_result", init=False)
    session_id: str = ""
    correlation_id: str = ""
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    tool_call_id: str = ""
    result: str = ""
    error: str = ""
    worker_id: str = ""

    def to_redis(self) -> dict[str, str]:
        d = asdict(self)
        return {k: json.dumps(v) for k, v in d.items()}

    @classmethod
    def from_redis(cls, fields: dict[bytes, bytes]) -> "ToolResultMessage":
        decoded = {k.decode(): json.loads(v.decode()) for k, v in fields.items()}
        decoded.pop("type", None)
        return cls(**decoded)


@dataclass
class PermissionRequest:
    """Worker → Gateway: need user approval for this tool."""
    type: Literal["permission_request"] = field(default="permission_request", init=False)
    session_id: str = ""
    correlation_id: str = ""
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    permission_level: str = "always_ask"

    def to_redis(self) -> dict[str, str]:
        d = asdict(self)
        return {k: json.dumps(v) for k, v in d.items()}


@dataclass
class PermissionResponse:
    """Gateway → Worker: user's decision on permission request."""
    type: Literal["permission_response"] = field(default="permission_response", init=False)
    session_id: str = ""
    correlation_id: str = ""
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    approved: bool = False
    remember: bool = False          # user clicked "always allow this session"

    def to_redis(self) -> dict[str, str]:
        d = asdict(self)
        return {k: json.dumps(v) for k, v in d.items()}


def stream_key(session_id: str, direction: str) -> str:
    """
    direction: "tasks" | "results" | "permissions" | "permission_responses"
    """
    return f"polycode:session:{session_id}:{direction}"


def state_key(session_id: str) -> str:
    return f"polycode:session:{session_id}:state"


def perms_key(session_id: str) -> str:
    return f"polycode:session:{session_id}:perms"
```

---

### 2. Session state in Redis

The permission cache and token usage that used to live in Python dicts now live
in Redis hashes. Any process can read or write them.

```python
# src/polycode/distributed/session_state.py
"""
Distributed session state backed by Redis.

Replaces the in-process PermissionGate cache and token counters when running
in distributed mode. Uses Redis hash for O(1) key lookups with no locking
(Redis single-threaded command processing guarantees atomicity).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import redis.asyncio as aioredis

from polycode.distributed.protocol import perms_key, state_key

log = logging.getLogger(__name__)

_PERM_TTL = 86_400      # permission cache lives 24 hours
_STATE_TTL = 3_600 * 8  # session state lives 8 hours


class DistributedSessionState:
    """
    Redis-backed replacement for in-process session state.

    Used by both the gateway (to check permissions before showing the user a
    prompt) and the worker (to read cached permission decisions).
    """

    def __init__(self, redis: aioredis.Redis, session_id: str) -> None:
        self._r = redis
        self._sid = session_id
        self._pk = perms_key(session_id)
        self._sk = state_key(session_id)

    # ── Permissions ────────────────────────────────────────────────────────────

    async def get_permission(self, tool_name: str) -> str | None:
        """
        Returns cached decision: "allow" | "deny" | None (not cached).
        """
        raw = await self._r.hget(self._pk, tool_name)
        if raw is None:
            return None
        return raw.decode()

    async def set_permission(self, tool_name: str, decision: str) -> None:
        """Cache an ask_once permission decision for the session lifetime."""
        pipe = self._r.pipeline()
        pipe.hset(self._pk, tool_name, decision)
        pipe.expire(self._pk, _PERM_TTL)
        await pipe.execute()

    async def clear_permission(self, tool_name: str) -> None:
        await self._r.hdel(self._pk, tool_name)

    # ── Token tracking ─────────────────────────────────────────────────────────

    async def add_tokens(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        tool_tokens: int = 0,
    ) -> None:
        """Atomically increment token counters across all workers."""
        pipe = self._r.pipeline()
        if input_tokens:
            pipe.hincrbyfloat(self._sk, "input_tokens", input_tokens)
        if output_tokens:
            pipe.hincrbyfloat(self._sk, "output_tokens", output_tokens)
        if tool_tokens:
            pipe.hincrbyfloat(self._sk, "tool_tokens", tool_tokens)
        pipe.expire(self._sk, _STATE_TTL)
        await pipe.execute()

    async def get_token_totals(self) -> dict[str, int]:
        raw = await self._r.hgetall(self._sk)
        return {
            "input_tokens": int(float(raw.get(b"input_tokens", 0))),
            "output_tokens": int(float(raw.get(b"output_tokens", 0))),
            "tool_tokens": int(float(raw.get(b"tool_tokens", 0))),
        }

    # ── Arbitrary KV for context ───────────────────────────────────────────────

    async def set(self, key: str, value: Any) -> None:
        pipe = self._r.pipeline()
        pipe.hset(self._sk, key, json.dumps(value))
        pipe.expire(self._sk, _STATE_TTL)
        await pipe.execute()

    async def get(self, key: str, default: Any = None) -> Any:
        raw = await self._r.hget(self._sk, key)
        if raw is None:
            return default
        return json.loads(raw.decode())
```

---

### 3. Tool worker

The worker is a standalone process. It knows nothing about the LLM, the
conversation history, or the system prompt. It knows only: read a tool-call
message, execute the tool, write the result.

```python
# src/polycode/distributed/worker.py
"""
Tool execution worker — stateless, horizontally scalable.

Reads from a Redis Stream consumer group. Each worker is identified by a
unique worker_id. The consumer group guarantees exactly-once delivery:
if a worker crashes, its pending messages are re-delivered after a timeout.

Start multiple workers:
    python -m polycode.distributed.worker --workers 4

Or with Docker:
    docker run --env-file .env polycode-worker --workers 8
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import time
import uuid
from typing import Any

import redis.asyncio as aioredis

from polycode.distributed.protocol import (
    PermissionRequest,
    ToolCallMessage,
    ToolResultMessage,
    perms_key,
    stream_key,
)
from polycode.distributed.session_state import DistributedSessionState
from polycode.tools import registry

log = logging.getLogger(__name__)

# Consumer group shared by all workers — Redis ensures each message is
# delivered to exactly one worker in the group.
_CONSUMER_GROUP = "polycode-workers"
_TASK_STREAM_PATTERN = "polycode:session:*:tasks"
_HEARTBEAT_KEY = "polycode:worker:heartbeat"
_IDLE_TIMEOUT_MS = 30_000   # re-claim messages idle longer than 30s
_BATCH_SIZE = 10            # messages per XREADGROUP call


class ToolWorker:
    """
    Stateless tool execution worker.

    Reads ToolCallMessage items from session task streams, executes the tool,
    and writes ToolResultMessage items to the corresponding result streams.

    Permission handling:
    - "auto" tools: execute immediately, no user prompt needed.
    - "ask_once" tools: check DistributedSessionState; if not cached, send a
      PermissionRequest to the session's permission stream and await response.
    - "always_ask" tools: always send a PermissionRequest.
    - "deny" tools: reject immediately.
    """

    def __init__(self, redis: aioredis.Redis, worker_id: str | None = None) -> None:
        self._r = redis
        self._id = worker_id or f"{socket.gethostname()}-{str(uuid.uuid4())[:8]}"
        self._shutdown = asyncio.Event()
        self._active_sessions: set[str] = set()

    async def run(self) -> None:
        """Main loop — runs until shutdown signal received."""
        log.info("Worker %s starting", self._id)
        asyncio.create_task(self._heartbeat_loop())

        while not self._shutdown.is_set():
            try:
                await self._process_one_batch()
            except Exception:
                log.exception("Worker %s: unhandled error in process loop", self._id)
                await asyncio.sleep(1)

        log.info("Worker %s shutdown complete", self._id)

    async def _process_one_batch(self) -> None:
        """
        Read up to _BATCH_SIZE messages from all active session streams.

        We use XREADGROUP with BLOCK 1000ms so the loop is not a busy-spin.
        Redis fan-out: each worker reads from ALL session streams it knows about.
        New sessions are discovered dynamically via SCAN.
        """
        # Discover any new session streams since last scan
        await self._discover_streams()

        if not self._active_sessions:
            await asyncio.sleep(0.5)
            return

        # Build XREADGROUP args for all known sessions
        # Structure: XREADGROUP GROUP <group> <consumer> [COUNT n] [BLOCK ms]
        #            STREAMS key1 key2 ... > > ...
        # Each ">" means "give me only new messages not yet delivered to any consumer"
        streams: list[str] = []
        ids: list[str] = []
        for sid in list(self._active_sessions):
            streams.append(stream_key(sid, "tasks"))
            ids.append(">")

        try:
            results = await self._r.xreadgroup(
                groupname=_CONSUMER_GROUP,
                consumername=self._id,
                streams=dict(zip(streams, ids)),
                count=_BATCH_SIZE,
                block=1000,  # ms
            )
        except aioredis.ResponseError as e:
            # Group might not exist yet for a newly-discovered stream — create it
            if "NOGROUP" in str(e):
                await self._ensure_groups()
                return
            raise

        if not results:
            # Nothing new — check for stuck messages to re-claim
            await self._reclaim_stuck_messages()
            return

        tasks = []
        for stream_name, messages in results:
            for msg_id, fields in messages:
                tasks.append(self._handle_message(stream_name.decode(), msg_id, fields))

        await asyncio.gather(*tasks)

    async def _handle_message(
        self,
        stream_name: str,
        msg_id: bytes,
        fields: dict[bytes, bytes],
    ) -> None:
        """Parse, execute, ack one message."""
        try:
            call = ToolCallMessage.from_redis(fields)
        except Exception as exc:
            log.error("Could not parse message %s: %s", msg_id, exc)
            await self._r.xack(stream_name, _CONSUMER_GROUP, msg_id)
            return

        log.info(
            "Worker %s: session=%s tool=%s cid=%s",
            self._id, call.session_id, call.tool_name, call.correlation_id[:8],
        )

        state = DistributedSessionState(self._r, call.session_id)
        result_str = await self._execute_with_permission(call, state)

        # Write result to the session's result stream
        result_msg = ToolResultMessage(
            session_id=call.session_id,
            correlation_id=call.correlation_id,
            tool_call_id=call.tool_call_id,
            result=result_str,
            worker_id=self._id,
        )
        result_stream = stream_key(call.session_id, "results")
        await self._r.xadd(result_stream, result_msg.to_redis(), maxlen=500)

        # Acknowledge — removes from PEL (Pending Entries List)
        await self._r.xack(stream_name, _CONSUMER_GROUP, msg_id)

    async def _execute_with_permission(
        self, call: ToolCallMessage, state: DistributedSessionState
    ) -> str:
        """Check permission, then execute the tool."""
        level = call.permission_level

        if level == "deny":
            return f"[permission denied] Tool '{call.tool_name}' is not allowed."

        if level == "auto":
            return await self._run_tool(call.tool_name, call.tool_args)

        if level == "ask_once":
            cached = await state.get_permission(call.tool_name)
            if cached == "allow":
                return await self._run_tool(call.tool_name, call.tool_args)
            if cached == "deny":
                return f"[permission denied] Tool '{call.tool_name}' was denied this session."
            # Not cached — request from gateway
            approved, remember = await self._request_permission(call, state)
            if remember:
                await state.set_permission(call.tool_name, "allow" if approved else "deny")
            if not approved:
                return f"[permission denied] Tool '{call.tool_name}' was not approved."
            return await self._run_tool(call.tool_name, call.tool_args)

        if level == "always_ask":
            approved, _ = await self._request_permission(call, state)
            if not approved:
                return f"[permission denied] Tool '{call.tool_name}' was not approved."
            return await self._run_tool(call.tool_name, call.tool_args)

        return f"[tool error] Unknown permission level '{level}'"

    async def _request_permission(
        self, call: ToolCallMessage, state: DistributedSessionState
    ) -> tuple[bool, bool]:
        """
        Send a PermissionRequest to the gateway and wait for PermissionResponse.

        The gateway displays the permission dialog to the user. The user's
        response is written back as a PermissionResponse on the session's
        permission_responses stream.
        """
        req = PermissionRequest(
            session_id=call.session_id,
            correlation_id=call.correlation_id,
            tool_name=call.tool_name,
            tool_args=call.tool_args,
            permission_level=call.permission_level,
        )
        perm_stream = stream_key(call.session_id, "permissions")
        await self._r.xadd(perm_stream, req.to_redis(), maxlen=100)

        # Poll for the response (correlation_id must match)
        resp_stream = stream_key(call.session_id, "permission_responses")
        deadline = time.monotonic() + 120  # user has 2 minutes to respond

        last_id = "0"
        while time.monotonic() < deadline:
            results = await self._r.xread(
                streams={resp_stream: last_id}, count=10, block=2000
            )
            if results:
                for _, messages in results:
                    for msg_id, fields in messages:
                        last_id = msg_id
                        decoded = {
                            k.decode(): __import__("json").loads(v.decode())
                            for k, v in fields.items()
                        }
                        if decoded.get("correlation_id") == call.correlation_id:
                            return decoded.get("approved", False), decoded.get("remember", False)

        log.warning("Permission request timed out for %s:%s", call.session_id, call.tool_name)
        return False, False

    async def _run_tool(self, name: str, args: dict[str, Any]) -> str:
        """Execute the tool via the registry (no permission gate — already checked)."""
        return await registry.dispatch(name, args, permission_gate=None)

    async def _heartbeat_loop(self) -> None:
        """Write worker heartbeat to Redis sorted set every 10s."""
        while not self._shutdown.is_set():
            await self._r.zadd(
                _HEARTBEAT_KEY,
                {self._id: time.time()},
            )
            await asyncio.sleep(10)

    async def _discover_streams(self) -> None:
        """Scan Redis for session task streams this worker doesn't know about yet."""
        cursor = 0
        new_sessions = set()
        while True:
            cursor, keys = await self._r.scan(cursor, match=_TASK_STREAM_PATTERN, count=100)
            for key in keys:
                # Extract session_id from "polycode:session:<id>:tasks"
                parts = key.decode().split(":")
                if len(parts) == 4:
                    new_sessions.add(parts[2])
            if cursor == 0:
                break

        for sid in new_sessions - self._active_sessions:
            log.info("Worker %s: discovered session %s", self._id, sid)
            self._active_sessions.add(sid)
            await self._ensure_group_for_session(sid)

    async def _ensure_groups(self) -> None:
        for sid in self._active_sessions:
            await self._ensure_group_for_session(sid)

    async def _ensure_group_for_session(self, session_id: str) -> None:
        """Create the consumer group if it doesn't exist (idempotent)."""
        key = stream_key(session_id, "tasks")
        try:
            # "$" means "only new messages from now on"
            await self._r.xgroup_create(key, _CONSUMER_GROUP, id="$", mkstream=True)
        except aioredis.ResponseError as e:
            if "BUSYGROUP" not in str(e):  # already exists — fine
                log.error("Failed to create consumer group for %s: %s", session_id, e)

    async def _reclaim_stuck_messages(self) -> None:
        """
        Re-claim PEL entries that have been idle > _IDLE_TIMEOUT_MS.

        This handles the crash-recovery case: if a worker dies mid-execution,
        its pending messages are re-claimed and retried by a healthy worker.
        """
        for sid in list(self._active_sessions):
            key = stream_key(sid, "tasks")
            try:
                # XAUTOCLAIM transfers idle PEL entries to this consumer
                new_owner_msgs = await self._r.xautoclaim(
                    key,
                    _CONSUMER_GROUP,
                    self._id,
                    min_idle_time=_IDLE_TIMEOUT_MS,
                    start_id="0-0",
                    count=5,
                )
                # xautoclaim returns (next_start_id, messages, deleted_ids)
                _, messages, _ = new_owner_msgs
                if messages:
                    log.warning(
                        "Worker %s: re-claimed %d stuck messages for session %s",
                        self._id, len(messages), sid,
                    )
                    tasks = [
                        self._handle_message(key, msg_id, fields)
                        for msg_id, fields in messages
                    ]
                    await asyncio.gather(*tasks)
            except Exception as exc:
                log.debug("xautoclaim failed for %s: %s", sid, exc)

    def shutdown(self) -> None:
        self._shutdown.set()


# ── Entry point ───────────────────────────────────────────────────────────────

async def _run_workers(count: int) -> None:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
    redis = aioredis.from_url(redis_url, decode_responses=False)

    workers = [ToolWorker(redis) for _ in range(count)]

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: [w.shutdown() for w in workers])

    await asyncio.gather(*[w.run() for w in workers])
    await redis.aclose()


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="polycode tool worker")
    parser.add_argument("--workers", type=int, default=4, help="parallel worker coroutines")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    asyncio.run(_run_workers(args.workers))


if __name__ == "__main__":
    main()
```

---

### 4. Distributed orchestrator — the gateway side

The gateway `Orchestrator` replaces `registry.dispatch_parallel()` with a
version that serializes calls to Redis and waits for results from the worker
pool. The LLM inference path is unchanged — only tool dispatch changes.

```python
# src/polycode/distributed/gateway_orchestrator.py
"""
Gateway-side orchestrator for distributed deployments.

Inherits from the standard Orchestrator and overrides only _dispatch_tools()
so all LLM inference, streaming, and ReAct loop logic is reused unchanged.

When to use:
  - POLYCODE_DISTRIBUTED=true in environment
  - Multiple workers are running (python -m polycode.distributed.worker)
  - REDIS_URL is set

Falls back to local dispatch if Redis is unavailable.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

import redis.asyncio as aioredis

from polycode.agent.orchestrator import Orchestrator
from polycode.distributed.protocol import ToolCallMessage, ToolResultMessage, stream_key
from polycode.tools import registry

log = logging.getLogger(__name__)

_RESULT_TIMEOUT = 300  # 5 minutes max for a single tool call
_STREAM_MAXLEN = 1_000  # cap stream length to avoid unbounded growth


class DistributedOrchestrator(Orchestrator):
    """
    Drop-in replacement for Orchestrator in distributed deployments.

    The only behavioral difference: tool calls go through Redis Streams instead
    of being dispatched in-process. Everything else — streaming, plan mode,
    iteration cap, fallback models — is inherited unchanged.
    """

    def __init__(self, *args: Any, redis: aioredis.Redis, session_id: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._r = redis
        self._session_id = session_id
        self._pending: dict[str, asyncio.Future[str]] = {}
        self._listener_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start the background result listener. Call before run()."""
        self._listener_task = asyncio.create_task(self._result_listener())

    async def stop(self) -> None:
        if self._listener_task:
            self._listener_task.cancel()
            try:
                await self._listener_task
            except asyncio.CancelledError:
                pass

    async def _result_listener(self) -> None:
        """
        Background coroutine that reads the session's result stream and
        resolves pending futures as results arrive.
        """
        result_stream = stream_key(self._session_id, "results")
        last_id = "$"  # only messages from now on

        while True:
            try:
                results = await self._r.xread(
                    streams={result_stream: last_id},
                    count=50,
                    block=1000,
                )
                if not results:
                    continue

                for _, messages in results:
                    for msg_id, fields in messages:
                        last_id = msg_id
                        try:
                            msg = ToolResultMessage.from_redis(fields)
                        except Exception:
                            continue

                        future = self._pending.pop(msg.correlation_id, None)
                        if future and not future.done():
                            future.set_result(msg.result or msg.error)

            except asyncio.CancelledError:
                return
            except Exception as exc:
                log.error("Result listener error: %s", exc)
                await asyncio.sleep(1)

    async def _dispatch_tools(
        self,
        calls: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Override the in-process dispatch with Redis-based dispatch.

        Each tool call is published to the task stream. The result_listener
        background coroutine resolves the corresponding Future when the worker
        finishes.
        """
        futures: list[tuple[str, str, asyncio.Future[str]]] = []

        task_stream = stream_key(self._session_id, "tasks")

        for call in calls:
            tool_name = call["name"]
            tool_args = call["args"]
            tool_call_id = call["id"]

            # Look up permission level without executing
            tool_def = registry.get_registry().get(tool_name)
            if tool_def is None:
                # Unknown tool — return error immediately, don't send to worker
                futures.append((tool_call_id, tool_call_id, asyncio.get_event_loop().create_future()))
                futures[-1][2].set_result(f"[tool error] Unknown tool: '{tool_name}'")
                continue

            correlation_id = str(uuid.uuid4())
            future: asyncio.Future[str] = asyncio.get_event_loop().create_future()
            self._pending[correlation_id] = future

            msg = ToolCallMessage(
                session_id=self._session_id,
                correlation_id=correlation_id,
                tool_name=tool_name,
                tool_args=tool_args,
                tool_call_id=tool_call_id,
                permission_level=tool_def.permission_level,
            )
            await self._r.xadd(task_stream, msg.to_redis(), maxlen=_STREAM_MAXLEN)
            futures.append((tool_call_id, correlation_id, future))

        # Wait for all results (with timeout)
        results = []
        for tool_call_id, correlation_id, future in futures:
            try:
                result = await asyncio.wait_for(future, timeout=_RESULT_TIMEOUT)
            except asyncio.TimeoutError:
                self._pending.pop(correlation_id, None)
                result = f"[tool error] Tool timed out after {_RESULT_TIMEOUT}s"
            results.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": result,
            })

        return results

    # We need to patch the parent's run() to call our _dispatch_tools
    # instead of registry.dispatch_parallel(). The cleanest way is to
    # override run() entirely — but that duplicates the ReAct loop logic.
    # Instead, we monkey-patch registry.dispatch_parallel for the duration
    # of this session only.

    async def run(
        self,
        user_message: str,
        messages: list[dict[str, Any]],
        decision: Any,
        plan_mode: bool = False,
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        Run the ReAct loop with distributed tool dispatch.

        Temporarily replaces registry.dispatch_parallel with our distributed
        version for the scope of this call. Thread-safe because each session
        runs in its own asyncio Task context.
        """
        original_dispatch = registry.dispatch_parallel

        async def _patched_dispatch(
            calls: list[dict[str, Any]], _gate: Any = None
        ) -> list[dict[str, Any]]:
            return await self._dispatch_tools(calls)

        registry.dispatch_parallel = _patched_dispatch  # type: ignore[assignment]
        try:
            return await super().run(user_message, messages, decision, plan_mode)
        finally:
            registry.dispatch_parallel = original_dispatch  # type: ignore[assignment]
```

---

### 5. Worker health dashboard

Knowing worker state is critical in production. This tool is callable from
within a polycode session.

```python
# src/polycode/distributed/health.py
"""
Worker health monitoring — inspectable from within a session via /workers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import redis.asyncio as aioredis

from polycode.tools.registry import tool
from polycode.distributed.protocol import _HEARTBEAT_KEY  # noqa: PLC2701


@dataclass
class WorkerStatus:
    worker_id: str
    last_heartbeat: float
    age_seconds: float
    alive: bool  # heartbeat within last 30s


async def get_worker_statuses(redis: aioredis.Redis) -> list[WorkerStatus]:
    """Return status of all known workers."""
    now = time.time()
    raw = await redis.zrangebyscore(
        _HEARTBEAT_KEY,
        min=now - 300,  # seen in last 5 minutes
        max="+inf",
        withscores=True,
    )
    statuses = []
    for worker_id_bytes, score in raw:
        age = now - score
        statuses.append(WorkerStatus(
            worker_id=worker_id_bytes.decode(),
            last_heartbeat=score,
            age_seconds=age,
            alive=age < 30,
        ))
    return sorted(statuses, key=lambda s: s.age_seconds)


async def get_pending_counts(redis: aioredis.Redis, session_ids: list[str]) -> dict[str, int]:
    """Return number of pending (not yet acked) messages per session."""
    counts = {}
    from polycode.distributed.protocol import stream_key, _CONSUMER_GROUP
    for sid in session_ids:
        key = stream_key(sid, "tasks")
        try:
            info = await redis.xpending(key, _CONSUMER_GROUP)
            # xpending returns dict with 'pending' count
            counts[sid] = info.get("pending", 0) if isinstance(info, dict) else 0
        except Exception:
            counts[sid] = 0
    return counts


def _format_worker_table(statuses: list[WorkerStatus]) -> str:
    if not statuses:
        return "No workers registered in the last 5 minutes."

    lines = [
        f"{'Worker ID':<36}  {'Age (s)':>8}  {'Status'}",
        "-" * 58,
    ]
    for s in statuses:
        status = "ALIVE" if s.alive else "DEAD"
        lines.append(f"{s.worker_id:<36}  {s.age_seconds:>8.1f}  {status}")
    alive = sum(1 for s in statuses if s.alive)
    lines.append(f"\n{alive}/{len(statuses)} workers alive")
    return "\n".join(lines)


# Register as a callable tool so the agent can query worker health
@tool(permission="auto", description="Show status of all distributed tool workers")
async def show_worker_health() -> str:
    """Return a formatted table of worker health status."""
    import os
    try:
        redis = aioredis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))
        statuses = await get_worker_statuses(redis)
        result = _format_worker_table(statuses)
        await redis.aclose()
        return result
    except Exception as exc:
        return f"[worker health] Could not connect to Redis: {exc}"
```

---

### 6. Stream cleanup

Sessions accumulate streams. Without cleanup, Redis memory grows unbounded.

```python
# src/polycode/distributed/cleanup.py
"""
Stream lifecycle management.

Runs as a periodic task (every 10 minutes) to expire session streams
belonging to sessions that have been idle for more than SESSION_TTL_HOURS.
Also prunes the worker heartbeat sorted set.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import AsyncIterator

import redis.asyncio as aioredis

log = logging.getLogger(__name__)

SESSION_TTL_SECONDS = 8 * 3600  # 8 hours
WORKER_HEARTBEAT_STALE = 600    # prune workers silent for 10 minutes
CLEANUP_INTERVAL = 600          # run every 10 minutes


async def _scan_session_ids(redis: aioredis.Redis) -> AsyncIterator[str]:
    """Yield unique session IDs by scanning task stream keys."""
    cursor = 0
    seen = set()
    while True:
        cursor, keys = await redis.scan(
            cursor, match="polycode:session:*:tasks", count=200
        )
        for key in keys:
            parts = key.decode().split(":")
            if len(parts) == 4:
                sid = parts[2]
                if sid not in seen:
                    seen.add(sid)
                    yield sid
        if cursor == 0:
            break


async def cleanup_once(redis: aioredis.Redis) -> dict[str, int]:
    """Run one cleanup pass. Returns counts of items deleted."""
    counts = {"sessions_expired": 0, "workers_pruned": 0}

    # Prune stale workers from heartbeat sorted set
    stale_cutoff = time.time() - WORKER_HEARTBEAT_STALE
    pruned = await redis.zremrangebyscore("polycode:worker:heartbeat", "-inf", stale_cutoff)
    counts["workers_pruned"] = pruned

    # Find and expire idle session streams
    now = time.time()
    async for sid in _scan_session_ids(redis):
        state_key = f"polycode:session:{sid}:state"
        # Get last activity from state hash
        last_active_raw = await redis.hget(state_key, "last_active_ts")
        if last_active_raw:
            last_active = float(last_active_raw.decode())
        else:
            # No state — check stream last entry timestamp as fallback
            task_key = f"polycode:session:{sid}:tasks"
            info = await redis.xinfo_stream(task_key)
            last_entry = info.get("last-generated-id", b"0-0")
            ts_ms = int(last_entry.decode().split("-")[0]) if last_entry else 0
            last_active = ts_ms / 1000.0

        if now - last_active > SESSION_TTL_SECONDS:
            log.info("Expiring idle session %s (idle %.0fs)", sid, now - last_active)
            # Delete all streams for this session
            keys_to_delete = [
                f"polycode:session:{sid}:tasks",
                f"polycode:session:{sid}:results",
                f"polycode:session:{sid}:permissions",
                f"polycode:session:{sid}:permission_responses",
                f"polycode:session:{sid}:state",
                f"polycode:session:{sid}:perms",
            ]
            if keys_to_delete:
                await redis.delete(*keys_to_delete)
            counts["sessions_expired"] += 1

    return counts


async def cleanup_loop() -> None:
    """Run cleanup_once every CLEANUP_INTERVAL seconds."""
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
    redis = aioredis.from_url(redis_url)
    log.info("Cleanup loop starting (interval=%ds)", CLEANUP_INTERVAL)

    while True:
        try:
            counts = await cleanup_once(redis)
            log.info("Cleanup complete: %s", counts)
        except Exception:
            log.exception("Cleanup loop error")
        await asyncio.sleep(CLEANUP_INTERVAL)
```

---

### 7. Docker Compose deployment

```yaml
# docker-compose.distributed.yml
#
# Production-realistic distributed deployment.
# Scale workers: docker compose up --scale worker=8
#
# All components share one Redis instance. In production, use Redis Cluster
# or ElastiCache for HA. The gateway and workers are stateless processes —
# safe to scale and restart independently.

version: "3.9"

services:
  redis:
    image: redis:7-alpine
    command: redis-server --maxmemory 2gb --maxmemory-policy allkeys-lru
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 5s
      retries: 5

  gateway:
    build:
      context: .
      target: runtime
    command: python -m polycode.distributed.gateway
    environment:
      REDIS_URL: redis://redis:6379
      POLYCODE_DISTRIBUTED: "true"
      ANTHROPIC_API_KEY: ${ANTHROPIC_API_KEY}
      OPENAI_API_KEY: ${OPENAI_API_KEY}
    ports:
      - "8000:8000"
    depends_on:
      redis:
        condition: service_healthy
    restart: unless-stopped

  worker:
    build:
      context: .
      target: runtime
    command: python -m polycode.distributed.worker --workers 4
    environment:
      REDIS_URL: redis://redis:6379
      ANTHROPIC_API_KEY: ${ANTHROPIC_API_KEY}
    depends_on:
      redis:
        condition: service_healthy
    deploy:
      replicas: 2          # start with 2; scale to 8 under load
      resources:
        limits:
          cpus: "2"
          memory: 1G
    restart: unless-stopped

  cleanup:
    build:
      context: .
      target: runtime
    command: python -m polycode.distributed.cleanup
    environment:
      REDIS_URL: redis://redis:6379
    depends_on:
      redis:
        condition: service_healthy
    restart: unless-stopped

volumes:
  redis_data:
```

---

### 8. Tests

```python
# tests/distributed/test_protocol.py
"""Round-trip serialization tests for the wire protocol."""

import pytest
from polycode.distributed.protocol import ToolCallMessage, ToolResultMessage, PermissionRequest


def test_tool_call_roundtrip():
    original = ToolCallMessage(
        session_id="abc123",
        tool_name="read_file",
        tool_args={"path": "/src/main.py"},
        tool_call_id="call_xyz",
        permission_level="auto",
    )
    wire = original.to_redis()

    # All values must be strings (Redis requirement)
    assert all(isinstance(v, str) for v in wire.values())

    recovered = ToolCallMessage.from_redis({k.encode(): v.encode() for k, v in wire.items()})
    assert recovered.session_id == original.session_id
    assert recovered.tool_name == original.tool_name
    assert recovered.tool_args == original.tool_args
    assert recovered.tool_call_id == original.tool_call_id
    assert recovered.permission_level == original.permission_level


def test_tool_result_roundtrip():
    original = ToolResultMessage(
        session_id="abc123",
        correlation_id="corr-456",
        tool_call_id="call_xyz",
        result="file contents here",
        worker_id="worker-1",
    )
    wire = original.to_redis()
    recovered = ToolResultMessage.from_redis({k.encode(): v.encode() for k, v in wire.items()})
    assert recovered.result == original.result
    assert recovered.worker_id == original.worker_id


def test_stream_keys_unique_per_session():
    from polycode.distributed.protocol import stream_key
    a_tasks = stream_key("session-a", "tasks")
    b_tasks = stream_key("session-b", "tasks")
    a_results = stream_key("session-a", "results")

    assert a_tasks != b_tasks
    assert a_tasks != a_results
    assert "session-a" in a_tasks
    assert "tasks" in a_tasks


# tests/distributed/test_session_state.py
"""Integration tests for DistributedSessionState — require Redis."""

import pytest
import pytest_asyncio

pytest_asyncio_mode = "auto"

try:
    import redis.asyncio as aioredis
    HAS_REDIS = True
except ImportError:
    HAS_REDIS = False


@pytest.mark.skipif(not HAS_REDIS, reason="redis not installed")
@pytest.mark.asyncio
async def test_permission_cache_roundtrip():
    from polycode.distributed.session_state import DistributedSessionState

    redis = aioredis.from_url("redis://localhost:6379")
    state = DistributedSessionState(redis, "test-session-001")

    # Initially no cached decision
    result = await state.get_permission("edit_file")
    assert result is None

    # Cache a decision
    await state.set_permission("edit_file", "allow")
    result = await state.get_permission("edit_file")
    assert result == "allow"

    # Different tool — still uncached
    result = await state.get_permission("run_bash")
    assert result is None

    # Cleanup
    await state.clear_permission("edit_file")
    result = await state.get_permission("edit_file")
    assert result is None

    await redis.aclose()


@pytest.mark.skipif(not HAS_REDIS, reason="redis not installed")
@pytest.mark.asyncio
async def test_token_tracking_atomic():
    from polycode.distributed.session_state import DistributedSessionState

    redis = aioredis.from_url("redis://localhost:6379")
    sid = "test-token-session"
    state = DistributedSessionState(redis, sid)

    # Simulate two workers adding tokens concurrently
    import asyncio
    await asyncio.gather(
        state.add_tokens(input_tokens=1000, output_tokens=200),
        state.add_tokens(input_tokens=500, output_tokens=100),
        state.add_tokens(tool_tokens=300),
    )

    totals = await state.get_token_totals()
    assert totals["input_tokens"] == 1500
    assert totals["output_tokens"] == 300
    assert totals["tool_tokens"] == 300

    # Cleanup
    await redis.delete(f"polycode:session:{sid}:state")
    await redis.aclose()


# tests/distributed/test_worker_integration.py
"""End-to-end worker test using real Redis and mock tool."""

import asyncio
import json
import uuid

import pytest

pytest_asyncio_mode = "auto"


@pytest.mark.skipif(not HAS_REDIS, reason="redis not installed")
@pytest.mark.asyncio
async def test_worker_executes_tool_and_writes_result():
    """Worker should read a ToolCallMessage and produce a ToolResultMessage."""
    from polycode.distributed.protocol import (
        ToolCallMessage, ToolResultMessage, stream_key, _CONSUMER_GROUP,
    )
    from polycode.distributed.worker import ToolWorker
    from polycode.tools.registry import tool

    # Register a test-only tool
    @tool(permission="auto", description="Test tool that echoes its input")
    def echo_tool(message: str) -> str:
        return f"echo: {message}"

    redis = aioredis.from_url("redis://localhost:6379")
    session_id = f"test-{uuid.uuid4().hex[:8]}"
    task_stream = stream_key(session_id, "tasks")
    result_stream = stream_key(session_id, "results")

    # Post a tool call to the task stream
    call = ToolCallMessage(
        session_id=session_id,
        tool_name="echo_tool",
        tool_args={"message": "hello distributed"},
        tool_call_id="call-001",
        permission_level="auto",
    )
    await redis.xgroup_create(task_stream, _CONSUMER_GROUP, id="0", mkstream=True)
    await redis.xadd(task_stream, call.to_redis())

    # Run the worker for a short time
    worker = ToolWorker(redis)
    worker._active_sessions.add(session_id)

    async def _stop_after():
        await asyncio.sleep(3)
        worker.shutdown()

    asyncio.create_task(_stop_after())
    await worker.run()

    # Check the result stream
    results = await redis.xread(streams={result_stream: "0"}, count=10)
    assert results, "Worker produced no result"

    _, messages = results[0]
    assert len(messages) == 1
    _, fields = messages[0]
    result_msg = ToolResultMessage.from_redis(fields)
    assert result_msg.result == "echo: hello distributed"
    assert result_msg.session_id == session_id

    # Cleanup
    await redis.delete(task_stream, result_stream)
    await redis.aclose()
```

---

## Anti-Patterns: What You'd Do Wrong and Why It Makes Things Worse

**Anti-pattern 1: Putting conversation history in Redis.**

When you realize you need shared state, you put everything in Redis — including
the full `messages` list. Now every iteration of the ReAct loop serializes 50KB
of JSON to Redis and deserializes it back. At 10 concurrent sessions with 60
iterations each, that's 600 round-trips of 50KB = 30MB of Redis I/O for
conversation history alone. Worse, you now have to deal with Redis TTLs on
partially-complete conversations.

The rule: only state that must be visible to other processes belongs in Redis.
Conversation history lives in the process that owns the session. On crash and
resume, the `SessionSummary` provides the compact handover — not the raw messages.

---

**Anti-pattern 2: One consumer group per worker instead of one shared group.**

You want each worker to process its own subset of sessions for "fairness." So you
create consumer group `worker-1`, `worker-2`, etc. Now every message is delivered
to every worker (since each group is independent). You've built a pub/sub fan-out,
not a work queue. Tool calls execute multiple times. `run_bash` fires twice. The
user's tests run twice.

One consumer group shared by all workers. Redis delivers each message to exactly
one consumer. This is the entire value of consumer groups.

---

**Anti-pattern 3: Blocking the event loop in the worker with synchronous tool calls.**

The worker uses `asyncio.gather` to process multiple messages concurrently. But
your `run_bash` implementation calls `subprocess.run()` — which blocks the thread.
Since you're in `asyncio.to_thread()`, this blocks one of the thread pool's eight
threads. When eight bash commands run simultaneously, the ninth worker coroutine
deadlocks waiting for a thread.

The fix is already in `registry.dispatch()`:
`await asyncio.to_thread(td.func, **args)` for sync functions. Do not bypass
this by calling `td.func(**args)` directly in async code.

---

**Anti-pattern 4: Not acknowledging before the tool runs (wrong XACK placement).**

You call `XACK` immediately when you receive the message ("optimistic ack") so
the message never appears in the PEL (Pending Entries List). The worker then
starts executing `git push`. The Docker container is killed mid-command. The
message is already acked — it is gone from the PEL. On restart, the push never
completes. The repository is in an inconsistent state.

Always ack after the result is written to the result stream. The `_handle_message`
method in the worker does exactly this: write result → ack. The cost is that a
crash between result write and ack causes the tool to run twice — which is why
your tools must be designed to be idempotent, or at least safe to retry.

---

**Anti-pattern 5: Sharing a single Redis connection across all worker coroutines.**

You create one `redis.asyncio.Redis` instance and pass it to all four worker
coroutines running in `asyncio.gather`. Internally, `redis.asyncio` uses a
connection pool — but you've created the client with `max_connections=10`
(the default). Eight workers, each running `xreadgroup` (blocks for 1s) +
`xadd` (two writes) + `xack` = three Redis commands per message, means 24
concurrent commands at peak. With only 10 connections, coroutines queue for a
connection slot. The throughput ceiling is not your CPU or your workers —
it's the Redis client pool.

Either raise `max_connections` to `max(50, workers * 10)`, or create one
dedicated Redis client per worker. The latter also isolates failure: one
worker's connection error doesn't stall the others.

---

## What You've Built

You've added a durable, fault-tolerant execution layer beneath the orchestrator.
The architecture now has clear ownership boundaries:

- **Gateway process** owns: LLM inference, conversation history, streaming to
  user, session routing. Can be scaled vertically (more RAM for larger contexts).
- **Worker processes** own: tool execution, permission resolution, sandboxed
  bash, Docker containers. Can be scaled horizontally (more workers = more
  concurrency). Workers are stateless: kill them, replace them, scale them
  independently.
- **Redis** owns: the durable state that crosses the boundary — task streams,
  result streams, permission cache, token counters, worker heartbeats.

Ten engineers using polycode simultaneously no longer means ten processes
competing for the same thread pool. Each session has an isolated Redis key
namespace. Tool workers pick up work from any session's stream. One compile job
that takes 90 seconds doesn't block the seven other sessions.

The wire protocol (`ToolCallMessage`, `ToolResultMessage`) is versioned through
the message `type` field and uses flat JSON — forward-compatible with new fields
without breaking old workers. The crash-recovery path (XAUTOCLAIM) ensures that
a worker failure during a long-running tool doesn't silently drop the work.

---

## Exercises

**Exercise 1: Implement back-pressure.**

Currently, the gateway publishes tool calls to Redis regardless of how many
messages are already pending in the task stream. If workers are slow, the PEL
grows without bound. Implement a back-pressure mechanism: before publishing a
tool call, check `XPENDING` count for the session's task stream. If pending
count exceeds a threshold (e.g., 50), wait with exponential backoff before
publishing. Add a metric: `worker.backpressure_waits_total`.

**Exercise 2: Priority streams.**

Some tools are cheap and fast (`read_file`, `glob_files`). Others are expensive
and slow (`run_bash` with compilation). Implement a two-tier stream system:
`polycode:session:<id>:tasks:fast` and `polycode:session:<id>:tasks:slow`. The
router classifies `run_bash` calls with a compile/test pattern as "slow" and
all other tools as "fast." Workers check the fast stream first via `XREADGROUP`
priority ordering. Measure whether this reduces p50 latency for file reads when
a compile job is running.

**Exercise 3: Worker specialization.**

Not all tools should run on all workers. Tools that require Docker sandboxing
need a worker with Docker access. Tools that require database credentials need a
worker in the secure network segment. Implement worker tags: each worker
announces its capabilities in the heartbeat sorted set (e.g., `worker-1:docker`).
The gateway reads capabilities from the heartbeat set and routes tool calls to
streams that only capable workers subscribe to.

**Exercise 4: Distributed rate limiting.**

The current per-session token tracking in `DistributedSessionState` counts
tokens but doesn't enforce limits. Implement a Redis-based rate limiter using
the sliding window log algorithm: `ZADD polycode:ratelimit:<session_id> <ts> <ts>`,
then `ZREMRANGEBYSCORE` to prune old entries, then `ZCARD` to count. Reject
tool calls that would exceed the per-session tokens-per-minute budget. Expose
the current rate as a metric.

**Exercise 5: Multi-region failover.**

Redis Streams are not natively replicated across regions. Design a failover
strategy for the scenario where the primary Redis instance in region A goes
offline while a session has ten pending tool calls. Options to evaluate:
(a) Active-passive with Redis Sentinel — promote replica, workers re-claim
PEL from new primary; (b) Write to two independent streams in two regions,
worker in region B picks up if region A is silent for >30s; (c) Use Redis
Cluster with cross-shard streams. Document the trade-offs: consistency,
latency, operational complexity. Implement option (a) with a failover test.

---

*Next: Part 22 — Production Incident Response*
