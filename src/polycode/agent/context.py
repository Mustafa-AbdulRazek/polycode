"""
Context and token budget management.

Responsibilities:
  • Track token usage across the session.
  • Enforce per-category size limits in the message list.
  • Signal when the rolling summarizer should be triggered (>70% capacity).
  • Provide a simple cost estimate from token counts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

# Rough cost per 1M tokens (input / output) in USD for common models.
# Used only for estimates — not billing accuracy.
_COST_TABLE: dict[str, tuple[float, float]] = {
    "claude-opus-4-6":              (15.0, 75.0),
    "claude-sonnet-4-6":             (3.0,  15.0),
    "claude-haiku-4-5-20251001":     (0.25,  1.25),
    "gpt-4o":                        (5.0,  15.0),
    "gpt-4o-mini":                   (0.15,  0.60),
    "deepseek/deepseek-r1":          (0.55,  2.19),
    "gemini/gemini-2.0-flash":       (0.10,  0.40),
    # Local models are free
}


@dataclass
class TokenUsage:
    """Accumulated token counts for one session."""
    input_tokens: int = 0
    output_tokens: int = 0
    tool_tokens: int = 0   # tokens consumed by tool results

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.tool_tokens

    def add(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        tool_tokens: int = 0,
    ) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.tool_tokens += tool_tokens

    def estimate_cost(self, model: str) -> float:
        """Return estimated cost in USD for the accumulated usage."""
        # Local models (Ollama) are free
        if model.startswith("ollama/"):
            return 0.0
        rates = _COST_TABLE.get(model, (3.0, 15.0))  # default to Sonnet rates
        in_cost = (self.input_tokens / 1_000_000) * rates[0]
        out_cost = (self.output_tokens / 1_000_000) * rates[1]
        return in_cost + out_cost

    def format_summary(self, model: str) -> str:
        cost = self.estimate_cost(model)
        return (
            f"Tokens: {self.total:,}  "
            f"(in {self.input_tokens:,} / out {self.output_tokens:,} / "
            f"tool {self.tool_tokens:,})  "
            f"Est. cost: ${cost:.4f}"
        )


@dataclass
class ContextManager:
    """
    Manages the message list to stay within the model's context window.

    Token counting uses a simple heuristic (chars / 4) since we want to
    avoid a heavyweight tokeniser dependency. Accuracy within ~20% is fine
    for the purpose of triggering summarisation.
    """

    context_window: int = 200_000
    # Fraction of the window that triggers rolling summarisation
    summarise_threshold: float = 0.70
    # Fraction reserved for the model's response
    response_budget: float = 0.08

    usage: TokenUsage = field(default_factory=TokenUsage)

    # ── Token estimation ──────────────────────────────────────────────────────

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Heuristic: ~4 characters per token (good enough for budget tracking)."""
        return max(1, len(text) // 4)

    def messages_token_count(self, messages: list[dict]) -> int:
        """Estimate the total token count of a message list."""
        total = 0
        for msg in messages:
            content = msg.get("content") or ""
            if isinstance(content, list):
                # Vision / multi-part messages
                for part in content:
                    if isinstance(part, dict) and "text" in part:
                        total += self.estimate_tokens(part["text"])
            else:
                total += self.estimate_tokens(str(content))
        return total

    # ── Budget checks ─────────────────────────────────────────────────────────

    def utilisation(self, messages: list[dict]) -> float:
        """Return current context utilisation as a fraction (0.0 – 1.0)."""
        used = self.messages_token_count(messages)
        return used / self.context_window

    def should_summarise(self, messages: list[dict]) -> bool:
        """Return True when it is time to trigger the rolling summariser."""
        return self.utilisation(messages) >= self.summarise_threshold

    def available_tokens(self, messages: list[dict]) -> int:
        """Tokens available for the next response."""
        used = self.messages_token_count(messages)
        reserved = int(self.context_window * self.response_budget)
        return max(0, self.context_window - used - reserved)

    # ── Message trimming ──────────────────────────────────────────────────────

    def trim_tool_output(
        self, messages: list[dict], max_tool_chars: int = 20_000
    ) -> list[dict]:
        """
        Truncate oversized tool result messages to prevent context explosion.
        Modifies and returns the message list in-place.
        """
        for msg in messages:
            if msg.get("role") == "tool":
                content = msg.get("content", "")
                if len(content) > max_tool_chars:
                    msg["content"] = (
                        content[:max_tool_chars]
                        + f"\n… [truncated — {len(content) - max_tool_chars} chars omitted]"
                    )
        return messages

    def inject_summary(
        self, messages: list[dict], summary: str, keep_recent: int = 10
    ) -> list[dict]:
        """
        Replace all but the most recent `keep_recent` conversation turns with
        a single summary system message. Called by the rolling summariser.
        """
        # Separate system messages from conversation
        system_msgs = [m for m in messages if m["role"] == "system"]
        conv_msgs = [m for m in messages if m["role"] != "system"]

        recent = conv_msgs[-keep_recent:] if len(conv_msgs) > keep_recent else conv_msgs

        summary_msg = {
            "role": "system",
            "content": (
                "## Previous conversation summary\n\n"
                + summary
                + "\n\n(Older turns were summarised to conserve context.)"
            ),
        }

        return system_msgs + [summary_msg] + recent
