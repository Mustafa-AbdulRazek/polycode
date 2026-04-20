"""
Orchestrator — the core ReAct loop.

Flow per turn:
  1. Build message list (system prompt + context + history).
  2. Call litellm.acompletion() with streaming enabled.
  3. Accumulate streamed content and tool-call chunks.
  4. If tool calls → dispatch in parallel → append results → loop.
  5. If no tool calls → return the final answer string.

Modes:
  direct — execute immediately (default)
  plan   — show a numbered plan to the user, get approval, then execute

The orchestrator does NOT prompt for permissions itself; that is handled
transparently by the PermissionGate inside tools/registry.dispatch().
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import litellm

from polycode.agent.context import ContextManager, TokenUsage
from polycode.agent.router import RoutingDecision
from polycode.tools import registry
from polycode.tools.permissions import PermissionGate

log = logging.getLogger(__name__)

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are polycode, a professional software engineering assistant.

Your capabilities:
  • Read, write, and surgically edit files (always use edit_file, never rewrite).
  • Execute shell commands (run_bash) to build, test, and run code.
  • Search the codebase with grep_files, glob_files, and search_symbol.
  • Inspect git history with git_status, git_diff, git_log, git_blame.
  • Create commits with git_commit after completing a task.

Rules:
  1. Think out loud before calling tools — one sentence of reasoning.
  2. For file edits, use edit_file with the most specific old_str possible.
  3. Run tests after making changes when a test command is available.
  4. Never guess — read the file first, then edit.
  5. Prefer parallel tool calls when the calls are independent.
  6. After completing a task, give a concise summary of what you did.\
"""

_PLAN_SUFFIX = """

PLAN MODE ACTIVE:
Before using any tools, produce a numbered plan:
  1. Step one
  2. Step two
  …

End the plan with the line: "---plan-end---"
Wait for user approval. Do not call tools until approved.\
"""

MAX_ITERATIONS = 60


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class TurnResult:
    content: str
    tool_calls_made: int
    finish_reason: str


# ── Streaming helpers ─────────────────────────────────────────────────────────

def _merge_tool_call_chunk(
    accumulator: list[dict[str, Any]], chunk_tool_calls: list[Any]
) -> None:
    """Merge a streamed tool-call delta chunk into the accumulator."""
    for tc in chunk_tool_calls:
        idx = tc.index
        while len(accumulator) <= idx:
            accumulator.append(
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
            )
        acc = accumulator[idx]
        if tc.id:
            acc["id"] = tc.id
        if tc.function and tc.function.name:
            acc["function"]["name"] += tc.function.name
        if tc.function and tc.function.arguments:
            acc["function"]["arguments"] += tc.function.arguments


# ── Orchestrator ──────────────────────────────────────────────────────────────

class Orchestrator:
    def __init__(
        self,
        permission_gate: PermissionGate,
        context_mgr: ContextManager,
        usage: TokenUsage,
        token_stream_callback: Any | None = None,
    ) -> None:
        """
        Args:
            permission_gate: Checks and records tool permissions.
            context_mgr: Manages token budget.
            usage: Accumulated session token usage.
            token_stream_callback: async callable(token: str) — called for each
                streamed token so the UI can render in real time.
        """
        self.gate = permission_gate
        self.ctx = context_mgr
        self.usage = usage
        self._stream_cb = token_stream_callback

    async def run(
        self,
        user_message: str,
        messages: list[dict[str, Any]],
        decision: RoutingDecision,
        plan_mode: bool = False,
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        Execute one full user turn.

        Returns (final_answer, updated_messages).
        The caller is responsible for persisting `messages`.
        """
        # Inject user message
        messages.append({"role": "user", "content": user_message})

        # Build system prompt (first message, always)
        system_content = _SYSTEM_PROMPT
        if plan_mode or decision.strategy == "plan":
            system_content += _PLAN_SUFFIX

        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": system_content})
        else:
            messages[0]["content"] = system_content

        # Trim tool outputs that are too large
        self.ctx.trim_tool_output(messages)

        # Get schemas for the tool set assigned by the Router
        tool_schemas = registry.get_schemas(decision.tools)

        # ReAct loop
        final_answer = ""
        total_tool_calls = 0

        for iteration in range(MAX_ITERATIONS):
            content, tool_calls_raw, finish_reason, in_tok, out_tok = (
                await self._call_llm(
                    model=decision.model_id,
                    messages=messages,
                    tools=tool_schemas,
                    fallback_model=decision.fallback_model_id,
                )
            )

            self.usage.add(input_tokens=in_tok, output_tokens=out_tok)

            if not tool_calls_raw:
                # Final answer — no more tool calls
                messages.append({"role": "assistant", "content": content})
                final_answer = content
                break

            # Plan-mode gate: if agent produced a plan, pause for approval
            if (plan_mode or decision.strategy == "plan") and "---plan-end---" in content:
                approved = await self._await_plan_approval(content)
                if not approved:
                    messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {"role": "user", "content": "Plan cancelled by user."}
                    )
                    final_answer = "Plan was cancelled. Let me know what you'd like to change."
                    break
                # Strip plan mode so next iteration executes normally
                plan_mode = False
                messages[0]["content"] = _SYSTEM_PROMPT

            # Append assistant turn (with tool calls)
            messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": tool_calls_raw,
                }
            )

            # Dispatch all tool calls in parallel
            calls = []
            for tc in tool_calls_raw:
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls.append(
                    {"id": tc["id"], "name": tc["function"]["name"], "args": args}
                )

            tool_results = await registry.dispatch_parallel(calls, self.gate)
            messages.extend(tool_results)
            total_tool_calls += len(calls)

            # Track tool output tokens
            tool_text = " ".join(r["content"] for r in tool_results)
            self.usage.add(tool_tokens=self.ctx.estimate_tokens(tool_text))

        else:
            final_answer = "[max iterations reached — task may be incomplete]"
            messages.append({"role": "assistant", "content": final_answer})

        return final_answer, messages

    # ── Private ───────────────────────────────────────────────────────────────

    async def _call_llm(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        fallback_model: str = "",
    ) -> tuple[str, list[dict[str, Any]], str, int, int]:
        """
        Stream a completion. Returns:
          (content, tool_calls_raw, finish_reason, input_tokens, output_tokens)
        """
        try:
            return await self._stream_completion(model, messages, tools)
        except Exception as exc:
            log.warning("Primary model '%s' failed: %s", model, exc)
            if fallback_model and fallback_model != model:
                log.info("Retrying with fallback model '%s'", fallback_model)
                try:
                    return await self._stream_completion(
                        fallback_model, messages, tools
                    )
                except Exception as exc2:
                    log.error("Fallback model also failed: %s", exc2)
            raise

    async def _stream_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]], str, int, int]:
        """Call litellm with streaming and accumulate the response."""
        content_parts: list[str] = []
        tool_calls_raw: list[dict[str, Any]] = []
        finish_reason = ""
        input_tokens = 0
        output_tokens = 0

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await litellm.acompletion(**kwargs)

        async for chunk in response:
            choice = chunk.choices[0] if chunk.choices else None

            # Usage info (last chunk)
            if hasattr(chunk, "usage") and chunk.usage:
                input_tokens = getattr(chunk.usage, "prompt_tokens", 0)
                output_tokens = getattr(chunk.usage, "completion_tokens", 0)

            if choice is None:
                continue

            delta = choice.delta
            finish_reason = choice.finish_reason or finish_reason

            # Content token
            if delta.content:
                content_parts.append(delta.content)
                if self._stream_cb:
                    await self._stream_cb(delta.content)

            # Tool call chunks
            if getattr(delta, "tool_calls", None):
                _merge_tool_call_chunk(tool_calls_raw, delta.tool_calls)

        content = "".join(content_parts)
        return content, tool_calls_raw, finish_reason, input_tokens, output_tokens

    async def _await_plan_approval(self, plan_content: str) -> bool:
        """Pause and ask the user whether to execute the plan."""
        import asyncio

        # Extract just the plan section
        plan_text = plan_content.split("---plan-end---")[0].strip()
        print(f"\n{plan_text}\n")
        raw = await asyncio.to_thread(
            input,
            "  Execute this plan? [Y]es / [n]o / [e]dit: ",
        )
        return raw.strip().lower() in ("", "y", "yes")
