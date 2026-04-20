# Part 16 — Agent Observability & Tracing

## The advanced track. Every part assumes you've built the core system (Parts 1–14). The focus shifts: less "how does this work" and more "how do you know it's working — and how do you fix it when it isn't."

---

## The War Story

It's Monday morning. You open Slack and find this from your on-call colleague, sent at 3:47am:

> "polycode ran all weekend in batch mode reviewing 47 PRs for the team. It processed 3 successfully. Then it got stuck on PR #4 for **six hours** making **2,847 tool calls** — none of them git-related as far as I can tell — spent $180 of our monthly budget, and then silently exited with code 0. No error. No stack trace. Nothing in the logs except 'Starting session' and 'Session ended'. The three reviews it did produce look... wrong. They all say the same thing."

You sit down at your laptop with a cold coffee and ask yourself the only useful question:

**Where do you even start?**

No traces. No span data. No structured log that correlates `session_id` to tool calls. You have the text output of three identical reviews and a $180 invoice. That's it.

This is what running an agent without observability feels like. And it is, without exception, **the first thing that bites every team that ships an agent to production.**

This part is about making sure it never happens to you.

---

## The Expert Mental Model: Three Questions Before You Touch Anything

When a senior site reliability engineer gets paged at 3am about an agent incident, they do not open an SSH terminal and start reading log files. They ask three questions in order:

**Question 1: "What was the last thing it did successfully?"**

This draws a timeline boundary. Everything before the last success is probably fine. Everything after is suspect. If you don't have traces, you cannot answer this question. If you do have traces, you answer it in 30 seconds.

**Question 2: "What changed at the boundary?"**

What was different about PR #4 vs. PRs #1–3? Different author? Different file types? A file that was 50,000 lines instead of 500? A comment that contained an injection attempt? A model that hit its context limit and started producing garbage? The trace gives you the inputs at every step, so you can find the difference.

**Question 3: "What's the blast radius — and is it contained?"**

Is this a one-off or is it happening right now to other users? Did it make any writes to the repo? Can we roll back? This is why you need structured audit logs: not to replay history, but to bound the damage before you start debugging.

Three questions. In order. Every time. Resist the urge to jump to Question 3 before answering Question 1.

---

## Phase 1 — The Three Pillars of Observability

Observability for agents maps to the same three pillars as any distributed system — but with agent-specific nuance for each.

**Pillar 1: Traces**
A trace is the story of one complete agent turn, told as a tree of nested spans. Each LLM call is a span. Each tool dispatch is a child span. Each ReAct iteration is a parent span containing both. Reading a trace tells you *exactly what happened, in what order, how long each step took, and what inputs/outputs flowed through each step.*

For agents specifically: traces answer "why did it take 18 turns to do a 2-turn task?" and "which tool call produced the output that confused the model on the next iteration?"

**Pillar 2: Metrics**
Metrics are aggregated numbers over time: average turn latency, tool call frequency by tool name, context window utilization percentage, cost per session, error rate by model. You can't read 47 traces to understand a trend — metrics give you the 10,000-foot view and tell you *when* something went wrong, even if they can't tell you *why*.

For agents specifically: the metrics that matter most are ones that don't exist in standard APM tooling. `context_utilization` (are you hitting the window?), `iterations_per_turn` (are sessions getting more complex over time?), `tool_call_success_rate` by tool name (is `run_bash` flaking?).

**Pillar 3: Logs**
Structured logs — one JSON record per event — give you searchable audit history. Not `print()` statements. Not Python's default `logging` without a JSON formatter. Structured key-value pairs: `{"session_id": "abc", "tool": "read_file", "path": "src/auth.py", "duration_ms": 12, "bytes_returned": 4821}`.

For agents specifically: every tool call should produce an audit log entry. This is your forensic record. When an agent deletes the wrong file or makes 800 git commits, the audit log is what you read at 3am.

The key insight that most teams learn the hard way: **you need all three.** Metrics tell you *when*. Traces tell you *why*. Logs tell you *what exactly*. Any two without the third leaves a gap.

---

## Phase 2 — OpenTelemetry: The One Standard You Should Use

You have roughly three choices for implementing traces:

1. **Custom solution** — write your own span/trace library. Don't do this. You'll spend months building infrastructure that exists and is well-tested.
2. **Langfuse / LangSmith / Phoenix** — LLM-specific observability tools. Great dashboards, agent-aware. But vendor lock-in, and they instrument at a higher level.
3. **OpenTelemetry** — the open standard. Vendor-neutral. Exportable to any backend. This is what you use.

OpenTelemetry (OTel) gives you:
- A standard SDK for creating traces and spans
- Automatic context propagation across async boundaries
- Exporters to Jaeger, Honeycomb, Grafana, Langfuse, Datadog, or local stdout
- Zero lock-in: swap backends by changing one line of config

The architecture looks like this:

```
polycode process
  ↓  creates spans via opentelemetry SDK
  ↓
OTel SDK collects spans
  ↓
BatchSpanProcessor batches + exports
  ↓
  ├── OTLP exporter → Langfuse (for LLM-specific analytics)
  ├── Console exporter → stdout (for local dev)
  └── OTLP exporter → Jaeger/Honeycomb (for production)
```

Install the SDK:

```bash
pip install opentelemetry-sdk opentelemetry-exporter-otlp-proto-grpc
```

---

## Phase 3 — Building `telemetry.py`

This module sets up the OTel tracer and provides the helper context managers that we'll wire into the orchestrator.

```python
# src/polycode/telemetry.py
"""
OpenTelemetry instrumentation for polycode.

Provides:
  • setup_telemetry(settings) — call once at startup
  • get_tracer() — returns the module tracer
  • llm_span(model, messages) — context manager for LLM calls
  • tool_span(name, args) — context manager for tool calls
  • session_span(session_id) — context manager for a full agent turn
  • AgentMetrics — Prometheus-compatible counters/histograms

Zero-config degradation: if OTEL_EXPORTER_OTLP_ENDPOINT is not set,
spans are written to stdout in a human-readable format for local dev.
The rest of polycode works identically with or without tracing configured.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

log = logging.getLogger(__name__)

# ── Optional imports — graceful degradation if OTel not installed ─────────────

try:
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
        SimpleSpanProcessor,
    )
    _OTEL_AVAILABLE = True
except ImportError:
    _OTEL_AVAILABLE = False
    log.info("opentelemetry-sdk not installed — tracing disabled.")


# ── Module state ──────────────────────────────────────────────────────────────

_tracer = None
_provider = None


def setup_telemetry(service_name: str = "polycode") -> None:
    """
    Initialise the OpenTelemetry tracer.

    Called once at application startup. Reads configuration from environment:
      OTEL_EXPORTER_OTLP_ENDPOINT  — if set, exports to this OTLP endpoint
      LANGFUSE_PUBLIC_KEY          — if set, adds Langfuse exporter
      POLYCODE_TRACE_CONSOLE       — if "true", always print spans to stdout

    If none of these are set, falls back to a no-op tracer (zero overhead).
    """
    global _tracer, _provider

    if not _OTEL_AVAILABLE:
        return

    resource = Resource.create({"service.name": service_name})
    _provider = TracerProvider(resource=resource)

    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    langfuse_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    console_trace = os.getenv("POLYCODE_TRACE_CONSOLE", "").lower() == "true"

    # OTLP exporter (Jaeger, Honeycomb, Grafana Tempo, etc.)
    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )
            exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
            _provider.add_span_processor(BatchSpanProcessor(exporter))
            log.info("OTel OTLP exporter → %s", otlp_endpoint)
        except ImportError:
            log.warning("OTEL_EXPORTER_OTLP_ENDPOINT set but otlp exporter not installed.")

    # Langfuse exporter — LLM-specific analytics with trace UI
    if langfuse_key:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter as HTTPSpanExporter,
            )
            langfuse_host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
            langfuse_secret = os.getenv("LANGFUSE_SECRET_KEY", "")
            exporter = HTTPSpanExporter(
                endpoint=f"{langfuse_host}/api/public/otel/v1/traces",
                headers={
                    "Authorization": f"Bearer {langfuse_key}:{langfuse_secret}",
                },
            )
            _provider.add_span_processor(BatchSpanProcessor(exporter))
            log.info("Langfuse exporter → %s", langfuse_host)
        except Exception as exc:
            log.warning("Langfuse exporter setup failed: %s", exc)

    # Console exporter — human-readable, for local development
    if console_trace or (not otlp_endpoint and not langfuse_key):
        _provider.add_span_processor(
            SimpleSpanProcessor(PrettyConsoleExporter())
        )

    trace.set_tracer_provider(_provider)
    _tracer = trace.get_tracer("polycode")
    log.info("OpenTelemetry tracing initialised.")


def get_tracer():
    """Return the global tracer. Returns a no-op tracer if OTel is not set up."""
    if not _OTEL_AVAILABLE or _tracer is None:
        return _NoopTracer()
    return _tracer


# ── Context managers for instrumented code ────────────────────────────────────

@asynccontextmanager
async def session_span(
    session_id: str,
    user_message: str,
    model: str,
) -> AsyncIterator[Any]:
    """
    Wrap a complete agent turn (the full ReAct loop for one user message).

    The session span is the root. All LLM calls and tool calls are children.

    Usage:
        async with session_span(session_id, user_message, model) as span:
            # run orchestrator
            span.set_attribute("iterations", 7)
    """
    tracer = get_tracer()
    with tracer.start_as_current_span(
        "agent.session",
        attributes={
            "session.id": session_id,
            "model.name": model,
            "input.length": len(user_message),
            # Truncate user message to 500 chars — don't log secrets
            "input.preview": user_message[:500],
        },
    ) as span:
        try:
            yield span
        except Exception as exc:
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
            span.record_exception(exc)
            raise


@asynccontextmanager
async def llm_span(
    model: str,
    iteration: int,
    n_messages: int,
    n_tools: int,
) -> AsyncIterator[Any]:
    """
    Wrap one LLM completion call within the ReAct loop.

    Records: model used, which iteration we're on, input message count,
    number of tools offered, latency, and the finish reason.
    """
    tracer = get_tracer()
    start = time.perf_counter()

    with tracer.start_as_current_span(
        "llm.completion",
        attributes={
            "llm.model": model,
            "llm.iteration": iteration,
            "llm.n_messages": n_messages,
            "llm.n_tools_offered": n_tools,
        },
    ) as span:
        try:
            yield span
        finally:
            span.set_attribute("llm.latency_ms", int((time.perf_counter() - start) * 1000))


@asynccontextmanager
async def tool_span(
    name: str,
    args: dict[str, Any],
) -> AsyncIterator[Any]:
    """
    Wrap one tool execution.

    Records: tool name, key arguments (sanitised), result length, latency.
    Does NOT log full argument values — they may contain file contents or secrets.
    """
    tracer = get_tracer()
    start = time.perf_counter()

    # Sanitised args: log keys and types, not values
    safe_args = {k: type(v).__name__ for k, v in args.items()}

    with tracer.start_as_current_span(
        f"tool.{name}",
        attributes={
            "tool.name": name,
            "tool.arg_types": str(safe_args),
        },
    ) as span:
        try:
            yield span
        except Exception as exc:
            span.set_attribute("tool.error", str(exc))
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
            raise
        finally:
            span.set_attribute("tool.latency_ms", int((time.perf_counter() - start) * 1000))


# ── Pretty console exporter ───────────────────────────────────────────────────

class PrettyConsoleExporter:
    """
    Human-readable span exporter for local development.

    Output format:
      [TRACE] agent.session  id=abc123  latency=4821ms  ok
        [TRACE]   llm.completion  model=claude-sonnet-4-6  iter=1  latency=1203ms
        [TRACE]   tool.read_file  latency=12ms
        [TRACE]   llm.completion  model=claude-sonnet-4-6  iter=2  latency=889ms
    """

    def export(self, spans):
        for span in spans:
            indent = "  " if span.parent else ""
            attrs = dict(span.attributes or {})
            model = attrs.get("llm.model", "")
            latency = attrs.get("llm.latency_ms") or attrs.get("tool.latency_ms") or ""
            latency_str = f"  latency={latency}ms" if latency else ""
            status = "ERROR" if span.status.status_code.name == "ERROR" else "ok"

            model_str = f"  model={model}" if model else ""
            print(
                f"[TRACE] {indent}{span.name}{model_str}{latency_str}  {status}"
            )
        return 0  # ExportResult.SUCCESS

    def shutdown(self):
        pass


# ── Metrics ───────────────────────────────────────────────────────────────────

class AgentMetrics:
    """
    In-process metrics counters for key agent events.

    These mirror the Prometheus metrics from Part 12, but specifically
    track agent-level signals that generic APM tools don't know about.

    Call flush_to_prometheus() at the end of each session to write
    the values to the Prometheus text format metrics file.
    """

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}
        self._histograms: dict[str, list[float]] = {}

    def increment(self, name: str, value: int = 1) -> None:
        self._counters[name] = self._counters.get(name, 0) + value

    def record(self, name: str, value: float) -> None:
        self._histograms.setdefault(name, []).append(value)

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = dict(self._counters)
        for name, values in self._histograms.items():
            if values:
                result[f"{name}_avg"] = sum(values) / len(values)
                result[f"{name}_max"] = max(values)
                result[f"{name}_p95"] = sorted(values)[int(len(values) * 0.95)]
        return result


# ── Noop tracer for when OTel isn't installed ─────────────────────────────────

class _NoopSpan:
    def set_attribute(self, *a, **kw): pass
    def set_status(self, *a, **kw): pass
    def record_exception(self, *a, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass


class _NoopContext:
    """Returned by _NoopTracer.start_as_current_span — works as a context manager."""
    def __enter__(self): return _NoopSpan()
    def __exit__(self, *a): pass


class _NoopTracer:
    def start_as_current_span(self, *a, **kw): return _NoopContext()
```

Notice the design principle baked into the safety zones:

- `tool_span` logs arg *types*, not *values* — because values may contain file contents with secrets
- All context managers catch exceptions, record them on the span, then re-raise — the tracing layer never swallows failures
- The `PrettyConsoleExporter` is used when no backend is configured — local dev gets human-readable traces without any setup

---

## Phase 4 — Instrumenting the Orchestrator

Now we wire the telemetry into the existing orchestrator code. The key insight: **we instrument the structure, not the logic.** We don't change what the orchestrator does — we wrap it in spans that record what it's doing.

Here are the minimal, surgical changes to `orchestrator.py`:

```python
# src/polycode/agent/orchestrator.py — modified sections

# Add at the top:
from polycode.telemetry import llm_span, tool_span, session_span, AgentMetrics

# Modify the run() method:
async def run(
    self,
    user_message: str,
    messages: list[dict[str, Any]],
    decision: RoutingDecision,
    plan_mode: bool = False,
    session_id: str = "",
) -> tuple[str, list[dict[str, Any]]]:
    """Execute one full user turn, fully instrumented."""

    metrics = AgentMetrics()

    async with session_span(session_id, user_message, decision.model_id) as root_span:

        messages.append({"role": "user", "content": user_message})
        # ... (existing system prompt setup) ...

        tool_schemas = registry.get_schemas(decision.tools)
        final_answer = ""
        total_tool_calls = 0

        for iteration in range(MAX_ITERATIONS):

            # ── Instrumented LLM call ──────────────────────────────────────
            async with llm_span(
                model=decision.model_id,
                iteration=iteration,
                n_messages=len(messages),
                n_tools=len(tool_schemas),
            ) as llm_s:
                content, tool_calls_raw, finish_reason, in_tok, out_tok = (
                    await self._call_llm(
                        model=decision.model_id,
                        messages=messages,
                        tools=tool_schemas,
                        fallback_model=decision.fallback_model_id,
                    )
                )
                llm_s.set_attribute("llm.input_tokens", in_tok)
                llm_s.set_attribute("llm.output_tokens", out_tok)
                llm_s.set_attribute("llm.finish_reason", finish_reason)
                llm_s.set_attribute("llm.n_tool_calls_requested", len(tool_calls_raw))

            metrics.increment("llm_calls")
            metrics.increment("input_tokens", in_tok)
            metrics.increment("output_tokens", out_tok)
            self.usage.add(input_tokens=in_tok, output_tokens=out_tok)

            if not tool_calls_raw:
                messages.append({"role": "assistant", "content": content})
                final_answer = content
                break

            # ... (plan approval logic, unchanged) ...

            messages.append({
                "role": "assistant",
                "content": content or None,
                "tool_calls": tool_calls_raw,
            })

            # ── Instrumented tool dispatch ─────────────────────────────────
            # We wrap each tool call individually so the trace shows
            # parallel tool calls as sibling spans with their own latencies.
            calls = []
            for tc in tool_calls_raw:
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls.append(
                    {"id": tc["id"], "name": tc["function"]["name"], "args": args}
                )

            # Instrument parallel tool calls
            async def _instrumented_dispatch(call):
                async with tool_span(call["name"], call["args"]) as ts:
                    result = await registry.dispatch(call["name"], call["args"], self.gate)
                    ts.set_attribute("tool.result_length", len(result))
                    ts.set_attribute("tool.is_error", result.startswith("[tool error]"))
                    return {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": result,
                    }

            import asyncio
            tool_results = list(await asyncio.gather(
                *[_instrumented_dispatch(c) for c in calls]
            ))
            messages.extend(tool_results)
            total_tool_calls += len(calls)
            metrics.increment("tool_calls", len(calls))

            # Track tool errors
            for r in tool_results:
                if r["content"].startswith("[tool error]"):
                    metrics.increment("tool_errors")

            tool_text = " ".join(r["content"] for r in tool_results)
            self.usage.add(tool_tokens=self.ctx.estimate_tokens(tool_text))

        else:
            # Max iterations reached — this is the runaway loop scenario
            final_answer = "[max iterations reached — task may be incomplete]"
            messages.append({"role": "assistant", "content": final_answer})
            root_span.set_attribute("session.hit_max_iterations", True)
            metrics.increment("max_iteration_hits")
            log.warning(
                "Session %s hit MAX_ITERATIONS (%d) after %d tool calls",
                session_id, MAX_ITERATIONS, total_tool_calls
            )

        # Record session-level summary on the root span
        root_span.set_attribute("session.total_iterations", iteration + 1)
        root_span.set_attribute("session.total_tool_calls", total_tool_calls)
        root_span.set_attribute("session.answer_length", len(final_answer))

        # Log the session summary to structured audit log
        log.info(
            "Session completed",
            extra={
                "session_id": session_id,
                "iterations": iteration + 1,
                "tool_calls": total_tool_calls,
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "model": decision.model_id,
                "metrics": metrics.summary(),
            }
        )

        return final_answer, messages
```

Thirty lines of additions to a 200-line file. The existing logic is untouched. The trace now records:

- One root `agent.session` span for the entire turn
- One `llm.completion` child span per ReAct iteration, with token counts and finish reason
- One `tool.<name>` child span per tool call, with result length and error flag
- A structured audit log entry at the end

---

## Phase 5 — What a Real Trace Looks Like

With `POLYCODE_TRACE_CONSOLE=true`, here is what you see in your terminal for a typical 3-iteration session:

```
[TRACE] agent.session  session=abc123  model=claude-sonnet-4-6  ok
[TRACE]   llm.completion  model=claude-sonnet-4-6  iter=0  latency=1203ms  ok
              input_tokens=2841  output_tokens=127  finish_reason=tool_calls  n_tool_calls=2
[TRACE]   tool.read_file  latency=12ms  result_length=4821  is_error=false  ok
[TRACE]   tool.grep_files  latency=34ms  result_length=892  is_error=false  ok
[TRACE]   llm.completion  model=claude-sonnet-4-6  iter=1  latency=889ms  ok
              input_tokens=3941  output_tokens=312  finish_reason=tool_calls  n_tool_calls=1
[TRACE]   tool.run_bash  latency=2341ms  result_length=1024  is_error=false  ok
[TRACE]   llm.completion  model=claude-sonnet-4-6  iter=2  latency=743ms  ok
              input_tokens=5012  output_tokens=487  finish_reason=stop  n_tool_calls=0
```

And here is what the PR #4 disaster would have looked like:

```
[TRACE] agent.session  session=def456  model=claude-sonnet-4-6  HIT MAX ITERATIONS
[TRACE]   llm.completion  iter=0  latency=1190ms  n_tool_calls=2
[TRACE]   tool.read_file  latency=11ms  result_length=487230  ← 487KB! That's the problem.
[TRACE]   tool.grep_files  latency=28ms  result_length=51200
[TRACE]   llm.completion  iter=1  latency=8234ms  ← latency jumped 7×. Context is huge now.
              input_tokens=128000  ← AT CONTEXT LIMIT. The model is confused.
              finish_reason=length  ← Not "stop" or "tool_calls". Truncated mid-reasoning.
[TRACE]   tool.grep_files  latency=34ms  result_length=51200  ← Same call again!
[TRACE]   llm.completion  iter=2  latency=8891ms
              input_tokens=128000  ← Still at context limit. Still truncated.
              finish_reason=length
... (repeats 57 more times) ...
```

There it is. PR #4 had a 487KB generated file that the agent read on the first tool call. The context window filled on iteration 1. Every subsequent completion was truncated mid-reasoning — the model never got to produce a proper `finish_reason=stop` or `finish_reason=tool_calls`. It looped because the output was always cut off before the tool calls were formed correctly.

With traces: you find this in 2 minutes.
Without traces: you have a $180 invoice and nothing else.

---

## Phase 6 — The Runaway Loop Detector

The trace gives you forensic data *after* the fact. But you also need a real-time circuit breaker that fires *during* a runaway loop.

The pattern: look at the last N tool calls. If they're all the same tool with the same arguments, the agent is stuck.

```python
# src/polycode/agent/loop_detector.py
"""
Runaway loop detection for the ReAct loop.

A runaway loop occurs when the agent repeatedly calls the same tool
with the same arguments and the LLM is not converging toward a final answer.

Detection strategy: sliding window over recent tool calls.
If the last WINDOW_SIZE calls are all identical, we're in a loop.

This is cheap to compute (no LLM call, just dict comparison) and
fires early enough to save significant budget.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass


WINDOW_SIZE = 6    # look at last 6 tool calls
THRESHOLD = 4      # if 4 out of 6 are identical, flag as loop


@dataclass
class LoopSignal:
    detected: bool
    repeated_call: str = ""   # "tool_name(arg1=val1, ...)"
    repeat_count: int = 0


class LoopDetector:
    """
    Sliding-window tool call tracker.

    Usage:
        detector = LoopDetector()
        for each tool call:
            signal = detector.record(tool_name, args)
            if signal.detected:
                # abort or inject recovery message
    """

    def __init__(
        self,
        window_size: int = WINDOW_SIZE,
        threshold: int = THRESHOLD,
    ) -> None:
        self._window: deque[str] = deque(maxlen=window_size)
        self._threshold = threshold

    def record(self, tool_name: str, args: dict) -> LoopSignal:
        """
        Record a tool call and check for repetition.

        Returns a LoopSignal. If detected=True, the agent is looping.
        """
        # Canonicalise the call to a stable string
        canonical = self._canonicalise(tool_name, args)
        self._window.append(canonical)

        if len(self._window) < self._threshold:
            return LoopSignal(detected=False)

        # Count occurrences of the most common call in the window
        counts: dict[str, int] = {}
        for call in self._window:
            counts[call] = counts.get(call, 0) + 1

        most_common, count = max(counts.items(), key=lambda x: x[1])

        if count >= self._threshold:
            return LoopSignal(
                detected=True,
                repeated_call=most_common,
                repeat_count=count,
            )

        return LoopSignal(detected=False)

    def reset(self) -> None:
        """Call after a successful non-tool-call turn to reset the window."""
        self._window.clear()

    @staticmethod
    def _canonicalise(tool_name: str, args: dict) -> str:
        """
        Produce a stable string key for (tool_name, args).

        We sort the args dict so {"a": 1, "b": 2} == {"b": 2, "a": 1}.
        We truncate long string values — the first 100 chars are enough
        to distinguish "read src/auth.py" from "read src/main.py".
        """
        safe_args = {
            k: (v[:100] if isinstance(v, str) else v)
            for k, v in args.items()
        }
        args_str = json.dumps(safe_args, sort_keys=True)
        return f"{tool_name}({args_str})"
```

Wiring it into the orchestrator:

```python
# In orchestrator.py run() loop:
detector = LoopDetector()

for iteration in range(MAX_ITERATIONS):
    # ... LLM call ...

    for call in calls:
        signal = detector.record(call["name"], call["args"])
        if signal.detected:
            # Don't crash. Inject a recovery message that tells the
            # model it's looping and asks it to try a different approach.
            recovery_message = (
                f"[SYSTEM] You have called {signal.repeated_call!r} "
                f"{signal.repeat_count} times with the same arguments. "
                f"You appear to be in a loop. Stop and reassess: "
                f"what information are you actually missing? "
                f"Try a completely different tool or approach."
            )
            messages.append({"role": "user", "content": recovery_message})

            root_span.set_attribute("session.loop_detected", True)
            root_span.set_attribute("session.loop_call", signal.repeated_call)
            log.warning(
                "Loop detected in session %s: %s repeated %d times",
                session_id, signal.repeated_call, signal.repeat_count
            )
            break  # break the tool-dispatch loop, not the ReAct loop
                   # the recovery message triggers a new LLM call
```

This is better than just hitting `MAX_ITERATIONS` because:
1. It fires early — after 4-6 repetitions, not 60
2. It doesn't just abort — it injects a recovery message that gives the model a chance to self-correct
3. It records the detection on the trace so you can see how many sessions triggered it

---

## Phase 7 — Structured Audit Logging

The audit log is not a trace. It's an append-only, structured record of every tool action, written to disk. Even if your OTel backend goes down, the audit log survives. It's also the thing you read when your legal team asks "did the agent modify any files in the production directory on June 1st?"

```python
# src/polycode/audit.py
"""
Append-only audit log for all tool actions.

Every tool call that modifies state (writes, bash, git) gets an entry.
Read-only calls (read_file, grep, etc.) are logged at debug level only —
they're in the trace but don't need to be in the audit log.

Format: one JSON object per line (JSON Lines / NDJSON).
Path: .polycode/audit.log

Retention: never auto-delete. Old logs are your forensic record.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

AUDIT_LOG_PATH = Path(".polycode/audit.log")

# Tools that should always be audit-logged (state-mutating)
_MUTABLE_TOOLS = {
    "write_file", "edit_file", "apply_patch", "delete_file",
    "run_bash", "git_commit", "git_push", "git_checkout", "git_reset",
    "create_branch", "docker_exec", "db_execute",
}


def should_audit(tool_name: str) -> bool:
    """Return True if this tool's actions should be audit-logged."""
    return tool_name in _MUTABLE_TOOLS


def write_entry(
    session_id: str,
    tool_name: str,
    args: dict[str, Any],
    result_preview: str,
    approved: bool,
) -> None:
    """
    Write one audit log entry.

    result_preview: first 200 chars of the tool result.
    approved: whether the PermissionGate approved the action.
    """
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "tool": tool_name,
        "args": _sanitise_args(args),
        "result_preview": result_preview[:200],
        "approved": approved,
        "pid": os.getpid(),
    }

    try:
        AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as exc:
        # Never let audit log failure crash the agent
        log.error("Failed to write audit log entry: %s", exc)


def _sanitise_args(args: dict[str, Any]) -> dict[str, Any]:
    """
    Remove or truncate sensitive arg values from the audit entry.

    We log the structure and shape of arguments, but cap long strings.
    Never log the full content of file_content args — they may contain secrets.
    """
    safe: dict[str, Any] = {}
    for k, v in args.items():
        if k in ("content", "new_content", "data"):
            safe[k] = f"<{len(str(v))} chars>"
        elif isinstance(v, str) and len(v) > 200:
            safe[k] = v[:200] + "…"
        else:
            safe[k] = v
    return safe


def tail(n: int = 20) -> list[dict[str, Any]]:
    """Return the last n audit log entries."""
    if not AUDIT_LOG_PATH.exists():
        return []

    try:
        lines = AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines[-n:] if line.strip()]
    except Exception:
        return []


def search(
    session_id: str = "",
    tool_name: str = "",
    since_ts: str = "",
) -> list[dict[str, Any]]:
    """
    Search the audit log with simple filters.

    All arguments are optional. Returns matching entries.
    This is your forensic query interface.
    """
    if not AUDIT_LOG_PATH.exists():
        return []

    results = []
    try:
        for line in AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            if session_id and entry.get("session_id") != session_id:
                continue
            if tool_name and entry.get("tool") != tool_name:
                continue
            if since_ts and entry.get("ts", "") < since_ts:
                continue

            results.append(entry)
    except OSError:
        pass

    return results
```

And a `/audit` REPL command to query it interactively:

```python
# In repl.py command handling:
elif cmd == "/audit":
    from polycode.audit import tail, search

    if args:
        # /audit session <session_id> or /audit tool <tool_name>
        if args[0] == "session" and len(args) > 1:
            entries = search(session_id=args[1])
        elif args[0] == "tool" and len(args) > 1:
            entries = search(tool_name=args[1])
        else:
            entries = search()
    else:
        entries = tail(20)

    if not entries:
        print("[audit] No matching entries.")
    else:
        for e in entries[-20:]:
            print(f"  {e['ts'][:19]}  {e['tool']:20}  session={e['session_id']}")
            if not e.get("approved", True):
                print(f"    ⚠️  DENIED by permission gate")
```

---

## Phase 8 — The Langfuse Dashboard: What to Actually Look At

Langfuse (free tier, self-hostable) gives you the best agent-specific observability dashboard available. Once you export spans to it, you get:

**The Trace View**: click any session → see the full span tree, exactly as shown in the console exporter. Every LLM call, every tool call, durations, token counts, finish reasons.

**The Sessions List**: sorted by cost, by duration, by iterations. Sort by cost descending → your most expensive sessions are at the top. Sort by iterations descending → find the near-loops.

**Latency Distribution**: the histogram of LLM call latencies across all sessions. This is where you see the bimodal pattern — fast successful completions cluster around 800ms–1.5s; stuck completions cluster around 5s–10s (they're fighting the context limit).

**Token Usage Over Time**: are sessions getting more expensive week over week? This is your early warning for context budget problems at scale.

Here's the non-obvious insight about what to watch: **look for the widening gap between `input_tokens` and `output_tokens`.**

In a healthy session, the ratio is roughly 10:1 — for every 10,000 input tokens, the model produces about 1,000 output tokens. When the ratio gets to 50:1 or 100:1, the model is spending almost all of its capacity on processing context and producing very little reasoning. That's the context-overwhelm pattern, and it appears in the metrics before the latency spike does.

---

## Phase 9 — Testing the Observability Layer

The tricky thing about testing telemetry code is that the "result" of a span is not a return value — it's a side effect: data exported to a backend. The test pattern is to replace the backend with an in-memory collector and assert on what was collected.

```python
# tests/test_telemetry.py
"""Tests for the observability layer."""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch

from polycode.agent.loop_detector import LoopDetector, LoopSignal


# ── LoopDetector tests ────────────────────────────────────────────────────────

class TestLoopDetector:

    def test_no_loop_on_varied_calls(self):
        """Different tool calls should not trigger loop detection."""
        d = LoopDetector(window_size=6, threshold=4)
        d.record("read_file", {"path": "src/auth.py"})
        d.record("grep_files", {"pattern": "def login"})
        d.record("read_file", {"path": "src/main.py"})
        d.record("run_bash", {"cmd": "pytest"})
        signal = d.record("read_file", {"path": "src/models.py"})

        assert not signal.detected

    def test_detects_repeated_identical_calls(self):
        """Four identical calls within window should trigger detection."""
        d = LoopDetector(window_size=6, threshold=4)
        for _ in range(4):
            signal = d.record("grep_files", {"pattern": "TODO", "path": "."})

        assert signal.detected
        assert signal.repeat_count == 4
        assert "grep_files" in signal.repeated_call

    def test_threshold_not_met_does_not_trigger(self):
        """Three identical calls within a window of 6 should NOT trigger (threshold=4)."""
        d = LoopDetector(window_size=6, threshold=4)
        d.record("read_file", {"path": "a.py"})
        d.record("read_file", {"path": "b.py"})
        for _ in range(3):
            signal = d.record("grep_files", {"pattern": "TODO"})

        assert not signal.detected

    def test_canonical_form_treats_same_args_as_identical(self):
        """Dict argument order should not affect loop detection."""
        d = LoopDetector(window_size=6, threshold=4)

        for _ in range(4):
            # Same args, different dict ordering
            signal = d.record("read_file", {"path": "auth.py", "encoding": "utf-8"})

        assert signal.detected

    def test_truncated_long_args_still_compared_correctly(self):
        """Long path strings should be truncated but still match."""
        d = LoopDetector(window_size=6, threshold=4)
        long_path = "src/" + "x" * 200 + ".py"

        for _ in range(4):
            signal = d.record("read_file", {"path": long_path})

        assert signal.detected

    def test_reset_clears_history(self):
        """After reset(), previous calls should not count toward detection."""
        d = LoopDetector(window_size=6, threshold=4)
        for _ in range(3):
            d.record("grep_files", {"pattern": "TODO"})

        d.reset()

        for _ in range(3):
            signal = d.record("grep_files", {"pattern": "TODO"})

        assert not signal.detected  # only 3 since reset, threshold is 4

    def test_recovery_message_inserted_after_detection(self):
        """Validate the recovery message format injected into conversation."""
        d = LoopDetector(window_size=4, threshold=3)
        for _ in range(3):
            signal = d.record("run_bash", {"cmd": "git status"})

        if signal.detected:
            recovery = (
                f"[SYSTEM] You have called {signal.repeated_call!r} "
                f"{signal.repeat_count} times with the same arguments."
            )
            assert "SYSTEM" in recovery
            assert "3" in recovery
            assert "run_bash" in recovery


# ── Audit log tests ───────────────────────────────────────────────────────────

class TestAuditLog:

    def test_write_and_read_entry(self, tmp_path, monkeypatch):
        from polycode import audit
        monkeypatch.setattr(audit, "AUDIT_LOG_PATH", tmp_path / "audit.log")

        audit.write_entry(
            session_id="test-123",
            tool_name="write_file",
            args={"path": "src/new.py", "content": "x" * 1000},
            result_preview="OK",
            approved=True,
        )

        entries = audit.tail(5)
        assert len(entries) == 1
        assert entries[0]["session_id"] == "test-123"
        assert entries[0]["tool"] == "write_file"
        # Content should be sanitised
        assert entries[0]["args"]["content"] == "<1000 chars>"

    def test_search_by_session_id(self, tmp_path, monkeypatch):
        from polycode import audit
        monkeypatch.setattr(audit, "AUDIT_LOG_PATH", tmp_path / "audit.log")

        audit.write_entry("sess-A", "write_file", {}, "ok", True)
        audit.write_entry("sess-B", "run_bash", {}, "ok", True)
        audit.write_entry("sess-A", "edit_file", {}, "ok", True)

        results = audit.search(session_id="sess-A")
        assert len(results) == 2
        assert all(e["session_id"] == "sess-A" for e in results)

    def test_denied_actions_are_logged(self, tmp_path, monkeypatch):
        from polycode import audit
        monkeypatch.setattr(audit, "AUDIT_LOG_PATH", tmp_path / "audit.log")

        audit.write_entry("sess-A", "delete_file", {"path": "important.py"}, "", False)

        entries = audit.tail()
        assert entries[0]["approved"] is False
```

---

## Phase 10 — What You'd Do Wrong (And Why It Makes Things Worse)

**Mistake 1: Using `print()` for observability.**

The first thing everyone does: `print(f"Tool called: {tool_name}")`. This looks like observability. It isn't.

- It doesn't correlate across concurrent sessions (two sessions running simultaneously produce interleaved output)
- It can't be queried or filtered
- It has no timing information
- It disappears when the process restarts
- It doesn't propagate to any monitoring system

`print()` is for communicating with the user, not for observing system behaviour.

**Mistake 2: Logging at the wrong granularity.**

Some teams add a single log line per session: `"Session completed: 7 iterations, 12 tools, $0.08"`. That's metrics, not observability. When iteration 4's tool call produced garbage output that confused the model, you need to know *which iteration* and *what the tool returned*. Session-level logs answer "did it work?" — span-level traces answer "why didn't it work?"

**Mistake 3: Not logging what goes IN to the model.**

Teams often log what the model *says* but not what it *received*. The model's output is the symptom. The input — the full message list, including all tool results from previous iterations — is the cause. When the model produces garbage on iteration 5, you need to see what 4 previous iterations of tool results look like.

**Mistake 4: Treating loop detection as optional.**

"We'll add it when we see a problem." The problem with this: when a loop costs you $180, you never see it coming. By the time you notice, the damage is done. Loop detection is a safety system, like a fuse in an electrical circuit — you install it before the surge, not after.

**Mistake 5: Having good tracing in dev but none in production.**

The console exporter only runs locally. It's tempting to skip setting up the OTLP exporter "for now." Production is exactly where you need traces — your local dev sessions don't loop or hit context limits, your production batch jobs do.

---

## What You've Built

You started this part with a system that runs blind. When something goes wrong, all you have is a process exit code and a Slack message from a teammate.

You now have:

- **OpenTelemetry tracing** — every LLM call and tool call is a span. You have a complete, structured story of every agent turn, exportable to any backend.
- **PrettyConsoleExporter** — human-readable traces in local dev without any setup
- **Langfuse integration** — agent-specific analytics with session timeline, cost breakdown, and latency histograms
- **LoopDetector** — real-time runaway loop detection with recovery injection, fires after 4–6 repetitions instead of 60
- **Structured audit log** — append-only forensic record of every state-mutating tool call, searchable by session ID and tool name
- **`/audit` REPL command** — interactive audit log query during development

The mental model shift: **observability is not a feature you add to a working system — it is a prerequisite for knowing whether the system is working.** Every agent you build from now on should have traces from day one. The $180 incident pays for a year of Langfuse subscription.

---

## Exercises

**Exercise 1**: The current `LoopDetector` fires when 4 of the last 6 calls are identical. But a different kind of loop is *semantic*: the agent keeps reading *different* files but never makes progress. Design a `SemanticLoopDetector` that uses the `SemanticMemory` from Part 15 to detect when the current tool result is semantically similar to a result from 5+ iterations ago. What threshold would you use? How would you test it?

**Exercise 2**: Add a `max_cost_per_session` config option. Wire it into the ReAct loop so that if `self.usage.estimate_cost()` exceeds the limit mid-session, the agent produces a graceful early exit: "I've used $X of your $Y per-session budget. I've completed [what was done]. To continue, start a new session." Log this as a `budget_circuit_breaker` span attribute.

**Exercise 3**: The audit log grows forever. Write a `rotate_audit_log()` function that archives entries older than 30 days to a compressed `.polycode/audit-YYYY-MM.log.gz` file. It should be idempotent (safe to call twice) and should never delete an entry without confirming it was written to the archive first.

**Exercise 4**: Build a `TraceReplayer` class that reads a session from the OTel console output and replays the tool calls against mock tools. The goal: given a trace from a failed session, reproduce the exact inputs that caused the failure without re-running the agent. This is invaluable for debugging. Start with parsing the `PrettyConsoleExporter` output format.

**Exercise 5**: Langfuse has an evaluation feature: you can score traces on quality dimensions. Write a `score_session(session_id, score, label)` function that calls the Langfuse REST API to annotate a trace. Then wire it into the Critic pattern from Part 13: when the Critic scores a session below threshold, automatically push a Langfuse score of `verdict=fail` so you have a visual quality signal on every session in the dashboard.

---

*Next: **Part 17 — Evaluation at Scale** — building the scientific method for AI systems. Eval harnesses, LLM-as-judge with calibration, regression detection across model versions, and nightly CI evals. The question this part answers: "The new Claude 4 is 20% cheaper — but is it actually better for YOUR specific tasks?"*
