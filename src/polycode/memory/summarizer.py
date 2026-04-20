"""
Summarizer Agent — compresses conversation history into structured session summaries.

Two modes:
  rolling   — summarises the oldest 50% of turns when the context window hits
              70% capacity. Replaces those turns with a compact paragraph so
              the session can continue without losing context.

  full      — called at session end (or /summarize). Produces the complete
              structured SessionSummary JSON written to .polycode/sessions/.

The Summarizer uses a dedicated model (configured as routing.summarizer_model
in models.yaml) and runs as a background task so it never blocks the user.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import litellm

from polycode.config.settings import Settings
from polycode.memory.session import (
    CodeRef,
    Decision,
    FileChange,
    Session,
    SessionSummary,
)

log = logging.getLogger(__name__)

# ── Prompts ───────────────────────────────────────────────────────────────────

_ROLLING_SYSTEM = """\
You are a conversation compressor for a coding assistant session.
Summarise the provided conversation turns into a single dense paragraph
(max 200 words) that preserves all technical facts, file names, decisions,
and what was accomplished. Omit pleasantries and filler.
Return ONLY the summary paragraph — no headings, no JSON.\
"""

_FULL_SYSTEM = """\
You are a technical session analyst for a software engineering AI assistant.
Analyse the conversation and produce a structured JSON summary that serves as
a complete handover document for the next session.

Return ONLY valid JSON matching this exact schema (no markdown, no explanation):
{
  "accomplished": ["string — completed task descriptions"],
  "files_changed": [
    {
      "path": "string",
      "change_summary": "string — what changed and why in one sentence",
      "critical_context": "string — non-obvious facts; empty string if none"
    }
  ],
  "decisions": [
    {
      "decision": "string",
      "reason": "string",
      "alternatives_rejected": ["string"]
    }
  ],
  "current_state": "string — one paragraph on where things stand right now",
  "next_steps": ["string — ordered, specific, actionable"],
  "open_issues": ["string — known problems or TODO items"],
  "key_code_refs": [
    {
      "file": "string",
      "lines": "string — e.g. '42-67'",
      "reason": "string — why this is critical to re-read"
    }
  ],
  "narrative": "string — 200-400 word prose summary of the entire session"
}\
"""


# ── Public API ────────────────────────────────────────────────────────────────

async def rolling_summarise(
    messages: list[dict[str, Any]],
    settings: Settings,
) -> str:
    """
    Summarise the oldest half of conversation turns into one paragraph.

    Returns the summary text. The caller (ContextManager.inject_summary)
    replaces the old turns in the message list.
    """
    conv_msgs = [m for m in messages if m["role"] not in ("system",)]
    if len(conv_msgs) < 4:
        return ""

    oldest_half = conv_msgs[: len(conv_msgs) // 2]
    conversation_text = _format_for_summariser(oldest_half)

    return await _call_summariser(
        system=_ROLLING_SYSTEM,
        user_content=conversation_text,
        model_name=settings.routing.summarizer_model,
        settings=settings,
        max_tokens=300,
    )


async def full_summarise(
    session: Session,
    settings: Settings,
) -> SessionSummary | None:
    """
    Produce a complete structured summary of the entire session.

    Returns a SessionSummary dataclass or None on failure.
    """
    conv_msgs = [m for m in session.messages if m["role"] != "system"]
    if not conv_msgs:
        return None

    conversation_text = _format_for_summariser(conv_msgs)

    raw_json = await _call_summariser(
        system=_FULL_SYSTEM,
        user_content=conversation_text,
        model_name=settings.routing.summarizer_model,
        settings=settings,
        max_tokens=2000,
    )

    return _parse_full_summary(raw_json)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_for_summariser(messages: list[dict[str, Any]]) -> str:
    """Convert messages to a compact text transcript."""
    lines: list[str] = []
    for m in messages:
        role = m.get("role", "?")
        content = m.get("content") or ""

        if role == "tool":
            # Truncate large tool outputs
            content = str(content)[:500] + ("…" if len(str(content)) > 500 else "")
            lines.append(f"[tool result] {content}")
        elif role == "assistant" and m.get("tool_calls"):
            for tc in m.get("tool_calls", []):
                name = tc.get("function", {}).get("name", "?")
                args = tc.get("function", {}).get("arguments", "")[:200]
                lines.append(f"[assistant calls {name}({args})]")
            if content:
                lines.append(f"assistant: {content}")
        else:
            lines.append(f"{role}: {content}")

    transcript = "\n".join(lines)
    # Cap at ~20K chars to stay within summariser context
    if len(transcript) > 20_000:
        transcript = transcript[:10_000] + "\n…[middle omitted]…\n" + transcript[-10_000:]
    return transcript


async def _call_summariser(
    system: str,
    user_content: str,
    model_name: str,
    settings: Settings,
    max_tokens: int,
) -> str:
    """Call the summariser model. Returns raw text output."""
    model_def = settings.get_model(model_name)
    if model_def is None:
        log.warning("Summariser model '%s' not found, skipping.", model_name)
        return ""

    try:
        resp = await litellm.acompletion(
            model=model_def.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            max_tokens=max_tokens,
            temperature=0.1,
            timeout=60,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        log.error("Summariser call failed: %s", exc)
        return ""


def _parse_full_summary(raw: str) -> SessionSummary | None:
    """Parse the JSON returned by the full-summarise prompt."""
    if not raw:
        return None

    # Extract JSON even if the model wrapped it in markdown
    json_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not json_match:
        log.warning("Summariser did not return valid JSON.")
        return None

    try:
        data = json.loads(json_match.group())
    except json.JSONDecodeError as exc:
        log.warning("Could not parse summariser JSON: %s", exc)
        return None

    files = [FileChange(**f) for f in data.get("files_changed", [])]
    decisions = [Decision(**d) for d in data.get("decisions", [])]
    refs = [CodeRef(**r) for r in data.get("key_code_refs", [])]

    return SessionSummary(
        accomplished=data.get("accomplished", []),
        files_changed=files,
        decisions=decisions,
        current_state=data.get("current_state", ""),
        next_steps=data.get("next_steps", []),
        open_issues=data.get("open_issues", []),
        key_code_refs=refs,
        narrative=data.get("narrative", ""),
    )
