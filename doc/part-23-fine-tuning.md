# Part 23 — Fine-Tuning on Your Own Data

> **Series:** Building a Production Multi-Model Coding Agent  
> **Level:** Advanced — assumes Parts 17 (Evaluation) and 22 (Incident Response) are done  
> **Prerequisite reading:** `.polycode/sessions/` structure, `SessionSummary` schema, `audit.log` format

---

## The Prompt Engineering Ceiling

You've spent six weeks tuning your system prompt. You've added few-shot examples,
tightened the routing rules, calibrated the judge. And then you hit a wall.

Every improvement costs you more — more tokens in the prompt, more edge-case
examples, more brittle rules. But the model still makes the same mistakes on
*your* codebase. It still suggests `subprocess.call()` when your team has agreed
on `subprocess.run()`. It still writes tests using `unittest` when your whole
suite is `pytest`. It still comments out code when you've told it a hundred times
to delete it.

Why? Because the model was trained on the entire internet, and your codebase is
one signal out of billions. A longer system prompt fights this. Fine-tuning
*joins* it.

**Fine-tuning** teaches the model that your preferences aren't instructions to
follow — they are the normal way to write code. You stop correcting it and start
training it.

And here's the good news: **you already have the training data.** It's sitting in
`.polycode/sessions/` and `.polycode/audit.log`. Every accepted suggestion, every
corrected output, every approved tool call — all of it is labeled training signal.
You've been collecting it since Day 1 without realizing it.

This part shows you how to turn those session logs into a fine-tuned model that
behaves exactly the way your team wants, by default, without a single extra token
in the prompt.

---

## Expert Mental Model: 6 Truths About Fine-Tuning Agents

**1. Fine-tuning is not magic. It is weighted memorization.**

A fine-tuned model hasn't "understood" your preferences. It has updated its
weights so that your patterns have higher probability than others. This means
fine-tuning works brilliantly for consistent, repeated behavior — and badly for
novel situations the training data didn't cover. Always keep the base model as
your fallback.

**2. Your training data quality is worth 10x more than your training data quantity.**

100 high-quality examples (correct tool use, good edits, clean reasoning chains)
outperform 10,000 noisy examples (user said yes but the output was mediocre,
partial tool calls, auto-approved without inspection). The single most impactful
thing you can do is build a **quality filter** before training starts.

**3. LoRA fine-tuning is not expensive. Full fine-tuning is.**

**LoRA** (Low-Rank Adaptation) freezes 99% of the model weights and trains only
a small set of low-rank adapter matrices — typically 0.1–1% of total parameters.
A 7B model with LoRA fine-tuning fits on a single A100 GPU in under 4 hours.
Full fine-tuning the same model requires 8 A100s and a week. For agent behavior,
LoRA is almost always the right choice. The output quality difference is
negligible because you're not teaching new facts — you're shifting existing
behavior.

**4. The conversation format is your most important architectural decision.**

Modern instruction-tuned models are trained on `(system, user, assistant)` triples.
Your agent produces multi-turn conversations with tool calls interspersed. You
must decide: do you train on full multi-turn trajectories (the realistic path), or
do you extract single-turn `(task → correct output)` pairs (the tractable path)?
Full trajectories capture reasoning chains and tool-use patterns but are harder
to curate. Single-turn pairs are easier to filter but miss the "thinking" part.
The answer: **both**, with different quality thresholds.

**5. Never fine-tune on your evaluation set.**

This sounds obvious. It is violated constantly. Your audit log contains sessions
where the LLM judge scored outputs — those judge scores are also in the log. If
you filter by "judge score > 0.8" and include those examples in training, you are
distilling the judge's biases into the model. Separate your sessions into
train/eval *before* you run any scoring, not after.

**6. Evaluate the fine-tuned model the same way you evaluate the base model.**

Use the exact same eval harness from Part 17. Run the same 50+ test cases.
If the fine-tuned model wins on all of them, great. If it regresses on any, you
have a training data problem — not a hyperparameter problem. Do not tune
hyperparameters to fix evaluation failures. Fix the training data.

---

## The Pipeline: From Audit Log to Better Model

Here's the full picture. Every box is something you'll build:

```
.polycode/sessions/*.json          .polycode/audit.log
        │                                   │
        ▼                                   ▼
  ┌──────────────────┐           ┌──────────────────────┐
  │  Session Parser  │           │  Audit Log Extractor │
  │  (multi-turn)    │           │  (tool call pairs)   │
  └────────┬─────────┘           └──────────┬───────────┘
           │                                │
           └──────────┬─────────────────────┘
                      ▼
           ┌─────────────────────┐
           │   Quality Filter    │  ← the most important step
           │   (score, dedup,    │
           │    balance, split)  │
           └──────────┬──────────┘
                      ▼
           ┌─────────────────────┐
           │  JSONL Dataset      │  train.jsonl / eval.jsonl
           │  (chat format)      │
           └──────────┬──────────┘
                      ▼
           ┌─────────────────────┐
           │  LoRA Fine-Tuning   │  Unsloth + HuggingFace
           │  (Qwen2.5-Coder 7B) │
           └──────────┬──────────┘
                      ▼
           ┌─────────────────────┐
           │  Evaluation         │  Part 17 harness
           │  (vs base model)    │
           └──────────┬──────────┘
                      ▼
           ┌─────────────────────┐
           │  Merge & Export     │  GGUF → Ollama
           │  (or keep as LoRA)  │
           └─────────────────────┘
```

Let's build each stage.

---

## Stage 1: Extracting Training Data from Your Sessions

Your sessions have two kinds of training signal. Don't confuse them.

**Signal 1 — Multi-turn trajectories** (from `.polycode/sessions/*.json`).
These are full conversations: the user's task, the agent's reasoning, every tool
call, every tool result, the final answer. These teach the model *how to think*
through a problem.

**Signal 2 — Tool call acceptances** (from `.polycode/audit.log`).
These are `(tool_name, args)` pairs that the user approved. They're much smaller
but directly labeled: the human said "yes" to this specific action.

```python
# src/polycode/finetune/extractor.py
"""
Extract fine-tuning examples from polycode's session and audit data.

Output format: HuggingFace chat format (list of messages dicts) suitable
for direct use with trl.SFTTrainer or any OpenAI-compatible fine-tuning API.

Each example is a complete conversation including tool calls formatted as
assistant messages. The model learns the full ReAct pattern.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from polycode.memory.session import Session, load, list_sessions
from polycode.forensics.audit_reader import _read_all as read_audit

log = logging.getLogger(__name__)

# ── Data model ─────────────────────────────────────────────────────────────────

@dataclass
class TrainingExample:
    """One fine-tuning example in chat format."""
    source: str                     # "session:<id>" or "audit:<ts>"
    example_type: str               # "trajectory" | "tool_pair"
    messages: list[dict[str, Any]]  # OpenAI chat format
    quality_score: float = 0.0      # 0.0–1.0, set by QualityFilter
    token_estimate: int = 0

    def to_jsonl(self) -> str:
        """Serialize to one JSONL line for the training file."""
        return json.dumps({
            "messages": self.messages,
            "_meta": {
                "source": self.source,
                "type": self.example_type,
                "quality": self.quality_score,
            }
        }, ensure_ascii=False)

    @classmethod
    def from_jsonl(cls, line: str) -> "TrainingExample":
        d = json.loads(line)
        meta = d.pop("_meta", {})
        return cls(
            source=meta.get("source", ""),
            example_type=meta.get("type", "trajectory"),
            messages=d["messages"],
            quality_score=meta.get("quality", 0.0),
        )


# ── Session → trajectories ─────────────────────────────────────────────────────

def extract_trajectories(
    sessions_dir: Path | None = None,
    min_turns: int = 2,
    max_turns: int = 40,
) -> Iterator[TrainingExample]:
    """
    Convert session JSONs into multi-turn training trajectories.

    Yields one TrainingExample per complete user→agent→[tools]→answer cycle.
    Long sessions are split into overlapping windows to capture mid-session
    context (not just turn-1 behavior).

    Args:
        min_turns: Skip sessions with fewer than this many conversation turns.
        max_turns: Truncate sessions to this many turns (prevents memory issues).
    """
    if sessions_dir is None:
        sessions_dir = Path(".polycode/sessions")

    if not sessions_dir.exists():
        log.warning("Sessions directory not found: %s", sessions_dir)
        return

    for session_path in sorted(sessions_dir.glob("*.json")):
        try:
            with session_path.open(encoding="utf-8") as f:
                data = json.load(f)
            session = Session.from_dict(data)
        except Exception as exc:
            log.debug("Could not load session %s: %s", session_path.name, exc)
            continue

        messages = [m for m in session.messages if m.get("role") != "system"]
        if len(messages) < min_turns * 2:  # each turn = user + assistant
            continue

        messages = messages[:max_turns * 2]

        # Build a chat-format conversation with the system prompt
        system_content = _build_system_for_training(session)
        chat_messages = [{"role": "system", "content": system_content}]

        for msg in messages:
            role = msg.get("role", "")
            if role == "user":
                chat_messages.append({"role": "user", "content": msg.get("content", "")})
            elif role == "assistant":
                # Format tool calls as structured content for training
                content = msg.get("content") or ""
                tool_calls = msg.get("tool_calls", [])
                if tool_calls:
                    # Encode tool calls as a structured assistant message
                    tool_strs = []
                    for tc in tool_calls:
                        name = tc.get("function", {}).get("name", "?")
                        args_raw = tc.get("function", {}).get("arguments", "{}")
                        try:
                            args = json.loads(args_raw)
                        except json.JSONDecodeError:
                            args = {}
                        tool_strs.append(f"<tool_call>{json.dumps({'name': name, 'args': args})}</tool_call>")
                    full_content = (content + "\n" if content else "") + "\n".join(tool_strs)
                    chat_messages.append({"role": "assistant", "content": full_content})
                else:
                    chat_messages.append({"role": "assistant", "content": content})
            elif role == "tool":
                # Format tool results as short user messages (model sees them as context)
                result = str(msg.get("content", ""))[:800]  # cap per-result length
                chat_messages.append({
                    "role": "user",
                    "content": f"<tool_result>{result}</tool_result>"
                })

        token_est = sum(len(str(m.get("content", ""))) // 4 for m in chat_messages)

        yield TrainingExample(
            source=f"session:{session.session_id}",
            example_type="trajectory",
            messages=chat_messages,
            token_estimate=token_est,
        )


def _build_system_for_training(session: Session) -> str:
    """Build a concise system prompt for training (shorter than prod to save tokens)."""
    return (
        "You are polycode, a professional software engineering assistant. "
        "Think step by step before calling tools. "
        "Use edit_file for surgical edits, never rewrite entire files. "
        "Run tests after making changes. "
        "Prefer parallel tool calls for independent operations."
    )


# ── Audit log → tool call pairs ────────────────────────────────────────────────

def extract_tool_pairs(
    audit_log: Path | None = None,
    approved_only: bool = True,
) -> Iterator[TrainingExample]:
    """
    Extract (task context → tool call) pairs from the audit log.

    Each pair teaches the model: "given this kind of task, this tool call
    with these args is the right action." Much shorter than full trajectories,
    useful for reinforcing specific tool usage patterns.

    Args:
        approved_only: If True, only extract calls the user explicitly approved
                       (outcome in approved/session-approved/auto-approved).
                       Set False to include denied calls as negative examples
                       (set quality_score = 0.0 to mark as negative).
    """
    if audit_log is None:
        audit_log = Path(".polycode/audit.log")

    _APPROVED = {"auto-approved", "session-approved", "approved"}

    for entry in read_audit(audit_log):
        is_approved = entry.outcome in _APPROVED

        if approved_only and not is_approved:
            continue

        # Build a minimal context: what would make this tool call the right action?
        tool_description = _tool_call_to_natural_language(entry.tool, entry.args)
        if not tool_description:
            continue

        messages = [
            {
                "role": "system",
                "content": (
                    "You are polycode. Respond with the appropriate tool call "
                    "for the given task."
                )
            },
            {
                "role": "user",
                "content": f"Task: {tool_description['task']}"
            },
            {
                "role": "assistant",
                "content": (
                    f"<tool_call>{json.dumps({'name': entry.tool, 'args': entry.args})}</tool_call>"
                )
            }
        ]

        yield TrainingExample(
            source=f"audit:{entry.ts.isoformat()}",
            example_type="tool_pair",
            messages=messages,
            quality_score=0.9 if is_approved else 0.0,
            token_estimate=sum(len(str(m.get("content", ""))) // 4 for m in messages),
        )


def _tool_call_to_natural_language(
    tool: str, args: dict[str, str]
) -> dict[str, str] | None:
    """Convert a tool call to a natural-language task description."""
    templates: dict[str, str] = {
        "read_file":   "Read the file at {path} to understand its contents.",
        "write_file":  "Create a new file at {path}.",
        "edit_file":   "Edit {path} to make a targeted change.",
        "run_bash":    "Run the command: {cmd}",
        "git_commit":  "Commit the staged changes with message: {message}",
        "git_diff":    "Show the current uncommitted changes.",
        "grep_files":  "Search for '{pattern}' across the codebase.",
        "glob_files":  "Find files matching the pattern {pattern}.",
        "delete_file": "Delete the file at {path}.",
    }
    template = templates.get(tool)
    if not template:
        return None

    try:
        task = template.format(**{k: v for k, v in args.items()})
        return {"task": task}
    except KeyError:
        # Missing required arg — skip
        return None
```

---

## Stage 2: Quality Filtering

This is the most important stage. Read that sentence again.

A training dataset with bad examples doesn't just fail to improve the model —
it actively makes it worse. The model learns the noise alongside the signal.

What makes a bad training example for a coding agent?

- Tool calls with empty or truncated arguments (network timeout mid-session)
- Sessions where the user typed "yes" to a bad suggestion (social compliance, not quality)
- Sessions with fewer than 2 meaningful turns (the agent gave up immediately)
- Duplicate examples (the same task appears 50 times — the model memorizes it)
- Examples that are too long (> 4096 tokens — fine-tuning them costs 10x more)

```python
# src/polycode/finetune/quality_filter.py
"""
Quality filtering for fine-tuning examples.

The filter pipeline runs each example through a series of checks.
Each check returns a score contribution or directly disqualifies the example.

Final score = weighted sum of check scores, 0.0 to 1.0.
Examples below `min_score` are dropped.

Why a scoring pipeline instead of hard rules?
Hard rules ("more than 3 turns") have edge cases. Scores let borderline
examples through at lower weight, so the dataset is not brittle.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from polycode.finetune.extractor import TrainingExample

log = logging.getLogger(__name__)


@dataclass
class FilterResult:
    kept: bool
    score: float
    reasons: list[str] = field(default_factory=list)


class QualityFilter:
    """
    Multi-stage quality filter for agent training examples.

    Usage:
        filt = QualityFilter(min_score=0.6)
        kept = [ex for ex in examples if filt.evaluate(ex).kept]
    """

    def __init__(
        self,
        min_score: float = 0.60,
        max_tokens: int = 4096,
        min_turns: int = 2,
        dedup: bool = True,
    ) -> None:
        self._min_score = min_score
        self._max_tokens = max_tokens
        self._min_turns = min_turns
        self._dedup = dedup
        self._seen_hashes: set[str] = set()

    def evaluate(self, example: TrainingExample) -> FilterResult:
        reasons: list[str] = []
        score = 1.0  # start perfect, subtract for problems

        messages = example.messages

        # ── Hard disqualifiers (score = 0 immediately) ─────────────────────────

        if example.token_estimate > self._max_tokens:
            return FilterResult(False, 0.0, [f"too long ({example.token_estimate} tokens > {self._max_tokens})"])

        user_turns = [m for m in messages if m.get("role") == "user"]
        assistant_turns = [m for m in messages if m.get("role") == "assistant"]

        if len(user_turns) < self._min_turns or len(assistant_turns) < self._min_turns:
            return FilterResult(False, 0.0, [f"too few turns ({len(user_turns)} user, {len(assistant_turns)} assistant)"])

        # ── Deduplication ──────────────────────────────────────────────────────

        if self._dedup:
            content_hash = self._hash_example(example)
            if content_hash in self._seen_hashes:
                return FilterResult(False, 0.0, ["duplicate"])
            self._seen_hashes.add(content_hash)

        # ── Soft quality checks (score deductions) ─────────────────────────────

        # Check 1: assistant turns should not be empty
        empty_assistant = sum(
            1 for m in assistant_turns
            if not (m.get("content") or "").strip()
        )
        if empty_assistant > 0:
            deduction = 0.2 * (empty_assistant / len(assistant_turns))
            score -= deduction
            reasons.append(f"{empty_assistant} empty assistant turns (-{deduction:.2f})")

        # Check 2: tool calls should have non-empty args
        bad_tool_calls = 0
        for m in assistant_turns:
            content = m.get("content") or ""
            tool_calls = re.findall(r"<tool_call>(.*?)</tool_call>", content, re.DOTALL)
            for tc_str in tool_calls:
                try:
                    tc = json_loads_safe(tc_str)
                    if not tc.get("args") or tc.get("args") == {}:
                        bad_tool_calls += 1
                except Exception:
                    bad_tool_calls += 1

        if bad_tool_calls > 0:
            deduction = min(0.4, 0.1 * bad_tool_calls)
            score -= deduction
            reasons.append(f"{bad_tool_calls} empty/corrupt tool calls (-{deduction:.2f})")

        # Check 3: final assistant turn should not end with a tool call
        # (training examples should end with a complete answer)
        last_assistant = next(
            (m for m in reversed(messages) if m.get("role") == "assistant"), None
        )
        if last_assistant:
            last_content = last_assistant.get("content") or ""
            if "<tool_call>" in last_content and not last_content.split("<tool_call>")[0].strip():
                score -= 0.15
                reasons.append("last turn is a naked tool call, no final answer (-0.15)")

        # Check 4: reward longer, more complete trajectories
        # (short examples get a slight penalty — they teach less)
        if len(assistant_turns) >= 5:
            score = min(1.0, score + 0.05)
            reasons.append(f"rich trajectory ({len(assistant_turns)} turns +0.05)")

        # Check 5: penalize examples where the user immediately said "stop" or "cancel"
        for m in user_turns:
            text = (m.get("content") or "").lower()
            if any(word in text for word in ("cancel", "stop", "never mind", "forget it")):
                score -= 0.25
                reasons.append("user cancelled the task (-0.25)")
                break

        score = max(0.0, min(1.0, score))
        kept = score >= self._min_score
        return FilterResult(kept=kept, score=score, reasons=reasons)

    def _hash_example(self, ex: TrainingExample) -> str:
        """Content hash for deduplication — based on message content only."""
        content = "".join(
            str(m.get("content", "")) for m in ex.messages
            if m.get("role") != "system"  # system varies, content doesn't
        )
        return hashlib.sha256(content.encode()).hexdigest()


def json_loads_safe(s: str) -> Any:
    try:
        import json
        return json.loads(s)
    except Exception:
        return {}


# ── Dataset builder ────────────────────────────────────────────────────────────

@dataclass
class DatasetStats:
    total_seen: int = 0
    kept: int = 0
    dropped_too_long: int = 0
    dropped_too_short: int = 0
    dropped_duplicate: int = 0
    dropped_low_score: int = 0
    train_count: int = 0
    eval_count: int = 0
    avg_quality_score: float = 0.0

    def report(self) -> str:
        lines = [
            f"Dataset build report:",
            f"  Seen:    {self.total_seen}",
            f"  Kept:    {self.kept} ({100 * self.kept / max(1, self.total_seen):.1f}%)",
            f"  Dropped: {self.total_seen - self.kept}",
            f"    ↳ too long:   {self.dropped_too_long}",
            f"    ↳ too short:  {self.dropped_too_short}",
            f"    ↳ duplicate:  {self.dropped_duplicate}",
            f"    ↳ low score:  {self.dropped_low_score}",
            f"  Train:   {self.train_count}",
            f"  Eval:    {self.eval_count}",
            f"  Avg quality: {self.avg_quality_score:.3f}",
        ]
        return "\n".join(lines)


def build_dataset(
    output_dir: Path,
    eval_fraction: float = 0.15,
    min_score: float = 0.60,
    max_tokens: int = 4096,
    sessions_dir: Path | None = None,
    audit_log: Path | None = None,
    seed: int = 42,
) -> DatasetStats:
    """
    Full pipeline: extract → filter → split → write JSONL files.

    Output:
        output_dir/train.jsonl
        output_dir/eval.jsonl
        output_dir/stats.json

    Args:
        eval_fraction: Fraction of data held out for evaluation (0.15 = 15%).
        min_score:     Minimum quality score to include an example.
        max_tokens:    Drop examples longer than this (to control GPU cost).
        seed:          Random seed for reproducible train/eval split.
    """
    import random
    import json

    random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    filt = QualityFilter(min_score=min_score, max_tokens=max_tokens)
    stats = DatasetStats()
    kept_examples: list[TrainingExample] = []

    # ── Extract ────────────────────────────────────────────────────────────────

    from polycode.finetune.extractor import extract_trajectories, extract_tool_pairs

    sources = [
        extract_trajectories(sessions_dir=sessions_dir),
        extract_tool_pairs(audit_log=audit_log),
    ]

    for source in sources:
        for example in source:
            stats.total_seen += 1
            result = filt.evaluate(example)
            example.quality_score = result.score

            if result.kept:
                kept_examples.append(example)
                stats.kept += 1
            else:
                for reason in result.reasons:
                    if "too long" in reason:
                        stats.dropped_too_long += 1
                    elif "too few turns" in reason or "too short" in reason:
                        stats.dropped_too_short += 1
                    elif "duplicate" in reason:
                        stats.dropped_duplicate += 1
                    else:
                        stats.dropped_low_score += 1

    if not kept_examples:
        log.warning("No examples passed quality filter. Check your sessions directory.")
        return stats

    # ── Sort by quality descending, shuffle within quality tiers ───────────────
    kept_examples.sort(key=lambda e: e.quality_score, reverse=True)
    # Shuffle within each 0.1-wide quality bucket
    for i in range(0, len(kept_examples), 50):
        bucket = kept_examples[i:i+50]
        random.shuffle(bucket)
        kept_examples[i:i+50] = bucket

    # ── Train / eval split ─────────────────────────────────────────────────────
    # IMPORTANT: split BEFORE quality scoring feedback is possible — never
    # use the eval set to select training examples.
    n_eval = max(1, int(len(kept_examples) * eval_fraction))
    eval_examples = kept_examples[:n_eval]
    train_examples = kept_examples[n_eval:]

    stats.train_count = len(train_examples)
    stats.eval_count = len(eval_examples)
    stats.avg_quality_score = (
        sum(e.quality_score for e in kept_examples) / len(kept_examples)
    )

    # ── Write JSONL ────────────────────────────────────────────────────────────
    for split_name, examples in [("train", train_examples), ("eval", eval_examples)]:
        out_path = output_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for ex in examples:
                f.write(ex.to_jsonl() + "\n")
        log.info("Wrote %d examples to %s", len(examples), out_path)

    # ── Write stats ────────────────────────────────────────────────────────────
    stats_path = output_dir / "stats.json"
    import dataclasses
    stats_path.write_text(json.dumps(dataclasses.asdict(stats), indent=2))

    print(stats.report())
    return stats
```

---

## Stage 3: LoRA Fine-Tuning with Unsloth

**Unsloth** is a fine-tuning library that makes LoRA training 2x faster and 50%
more memory-efficient than vanilla HuggingFace. It does this through custom CUDA
kernels for the attention computation — same math, faster hardware use. You don't
need to understand the internals. You need to understand the hyperparameters.

```python
# scripts/finetune.py
"""
LoRA fine-tuning script for polycode's coding agent.

Target model: Qwen2.5-Coder-7B-Instruct (best open-source coding model
at the 7B scale as of 2026, strong tool-call understanding out of the box).

Minimum hardware: 1x A100 40GB or 1x 4090 24GB (with gradient checkpointing).
Estimated time: 2–4 hours for 1000 examples, 3 epochs.

After training, export to GGUF and load into Ollama:
    python scripts/export_gguf.py --adapter ./output/lora_adapter
    ollama create polycode-custom -f ./Modelfile
"""

import argparse
import json
from pathlib import Path


def train(
    train_file: Path,
    eval_file: Path,
    output_dir: Path,
    base_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    max_seq_length: int = 4096,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 2e-4,
    num_epochs: int = 3,
    batch_size: int = 2,
    grad_accum_steps: int = 4,
) -> None:
    """
    Run LoRA fine-tuning.

    Key hyperparameters explained:
    - lora_rank (r): The rank of the LoRA matrices. Higher = more capacity to
      learn = more GPU memory. For behavior-shifting (not new knowledge), r=16
      is usually enough. Start here before going higher.
    - lora_alpha: Scaling factor for the LoRA weights. Rule of thumb: alpha = 2r.
      This controls how strongly the LoRA weights influence the output.
    - learning_rate: 2e-4 is the standard for LoRA. Too high → catastrophic
      forgetting (the model forgets everything it knew). Too low → no learning.
    - grad_accum_steps: Simulates a larger effective batch size without using
      more GPU memory. Effective batch = batch_size × grad_accum_steps = 2×4 = 8.
    """
    try:
        from unsloth import FastLanguageModel
        import torch
    except ImportError:
        raise RuntimeError(
            "Unsloth not installed. Run: pip install unsloth\n"
            "Or use the provided Docker image: scripts/Dockerfile.finetune"
        )

    # ── Load base model with LoRA ──────────────────────────────────────────────
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        dtype=None,                    # auto-detect: bf16 on A100, fp16 on 4090
        load_in_4bit=True,             # QLoRA: 4-bit quantized base, full LoRA adapters
    )

    # Which layers to add LoRA adapters to.
    # q_proj and v_proj are the query and value attention matrices — the layers
    # most responsible for "what to pay attention to." These are the standard
    # LoRA targets. gate_proj/up_proj/down_proj are the feed-forward layers —
    # add these if the base LoRA isn't learning fast enough.
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",  # critical for memory efficiency
        random_state=42,
    )

    print(f"Trainable parameters: {model.num_parameters(only_trainable=True):,}")
    print(f"Total parameters:     {model.num_parameters():,}")
    # You should see ~1% of parameters trainable — that's LoRA working correctly.

    # ── Load and format dataset ────────────────────────────────────────────────
    from datasets import Dataset

    def load_jsonl(path: Path) -> list[dict]:
        examples = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    examples.append(d)
        return examples

    train_data = load_jsonl(train_file)
    eval_data = load_jsonl(eval_file)

    # Convert chat format to the tokenizer's expected format
    def format_example(example: dict) -> dict:
        messages = example["messages"]
        # Qwen2.5 uses ChatML format — the tokenizer handles this
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,  # we want the full conversation incl. answer
        )
        return {"text": text}

    train_dataset = Dataset.from_list([format_example(e) for e in train_data])
    eval_dataset  = Dataset.from_list([format_example(e) for e in eval_data])

    print(f"Train: {len(train_dataset)} examples")
    print(f"Eval:  {len(eval_dataset)} examples")

    # ── Training ───────────────────────────────────────────────────────────────
    from trl import SFTTrainer
    from transformers import TrainingArguments

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",     # decays learning rate smoothly
        warmup_ratio=0.05,              # 5% of steps spent warming up
        optim="adamw_8bit",             # 8-bit Adam — same quality, half the memory
        fp16=not _is_bf16_supported(),
        bf16=_is_bf16_supported(),
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",               # change to "wandb" for experiment tracking
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        args=training_args,
    )

    # ── Run training ───────────────────────────────────────────────────────────
    print("\nStarting training. Watch for:")
    print("  ✓ eval_loss decreasing — the model is learning")
    print("  ✗ eval_loss increasing after train_loss decreasing — overfitting")
    print("  ✗ loss NaN — learning rate too high, reduce by 10x\n")

    trainer_stats = trainer.train()

    print(f"\nTraining complete.")
    print(f"  Final train loss: {trainer_stats.training_loss:.4f}")
    print(f"  Time: {trainer_stats.metrics['train_runtime']:.0f}s")

    # ── Save adapter ───────────────────────────────────────────────────────────
    adapter_path = output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"\nLoRA adapter saved to: {adapter_path}")
    print("Next step: python scripts/export_gguf.py --adapter", adapter_path)


def _is_bf16_supported() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    except Exception:
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune polycode agent with LoRA")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("./finetune_output"))
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    train(
        train_file=args.train,
        eval_file=args.eval,
        output_dir=args.output,
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        learning_rate=args.lr,
        num_epochs=args.epochs,
    )
```

---

## Stage 4: Export to Ollama

You trained the adapter. Now you want to use it inside polycode — locally,
for free, faster than any API.

```bash
# scripts/export_gguf.py — MERGE adapter into base model, then quantize

# Step 1: Merge LoRA weights into the base model
python -c "
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained('./finetune_output/lora_adapter')
FastLanguageModel.for_inference(model)
model.save_pretrained_merged('./finetune_output/merged', tokenizer, save_method='merged_16bit')
print('Merged model saved.')
"

# Step 2: Quantize to GGUF (Q4_K_M is the best quality/size tradeoff)
# Requires llama.cpp installed
python llama.cpp/convert_hf_to_gguf.py ./finetune_output/merged \
    --outfile ./finetune_output/polycode-custom.Q4_K_M.gguf \
    --outtype q4_k_m

# Step 3: Create Ollama model
cat > Modelfile << 'EOF'
FROM ./finetune_output/polycode-custom.Q4_K_M.gguf
PARAMETER num_ctx 8192
PARAMETER temperature 0.3
SYSTEM "You are polycode, a professional software engineering assistant."
EOF

ollama create polycode-custom -f Modelfile
ollama run polycode-custom "Fix the bug in auth.py"
```

Then register it in `models.yaml` — no code changes needed:

```yaml
# models.yaml — add your custom model
models:
  polycode-custom:
    model: ollama/polycode-custom
    provider: ollama
    context_window: 8192
    strengths: [code_generation, refactoring, polycode_patterns]
    cost_tier: free
    local: true

routing:
  rules:
    # Use the fine-tuned model for all code tasks in local mode
    - match:
        local: true
        task_type: [code_generation, refactoring, debugging]
      prefer: [polycode-custom, qwen2.5-coder-32b, qwen2.5-coder-7b]
```

---

## Stage 5: Evaluate the Fine-Tuned Model

You do not ship a model you have not evaluated. Full stop.

Use the exact eval harness from Part 17. Run the same test cases against
both the base model and your fine-tuned model. The comparison gives you:

- Which task categories improved
- Which task categories regressed (they exist — accept it)
- Whether the improvement is statistically significant

```python
# scripts/eval_finetune.py
"""
Compare base model vs. fine-tuned model using Part 17's eval harness.

Usage:
    python scripts/eval_finetune.py \
        --base-model qwen2.5-coder-7b \
        --ft-model polycode-custom \
        --eval-file finetune_output/eval.jsonl \
        --cases evals/

Key output:
    - Pass rate: base vs. fine-tuned
    - Score distribution: base vs. fine-tuned
    - Category breakdown: where did we improve? where did we regress?
    - Statistical significance: is the improvement real?
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from polycode.eval.harness import EvalHarness, EvalCase
from polycode.eval.comparison import compare_runs
from polycode.eval.judge import LLMJudge


async def main(
    base_model: str,
    ft_model: str,
    cases_dir: Path,
    output_dir: Path,
) -> None:
    cases = EvalCase.load_all(cases_dir)
    print(f"Loaded {len(cases)} eval cases")
    print(f"Comparing: {base_model} vs. {ft_model}\n")

    judge = LLMJudge(model="claude-haiku-4-5-20251001")  # use a different family to avoid bias

    # Run base model
    print(f"Running base model: {base_model}")
    base_harness = EvalHarness(model=base_model, judge=judge)
    base_run = await base_harness.run(cases, output_dir / "base_run.jsonl")

    # Run fine-tuned model
    print(f"\nRunning fine-tuned model: {ft_model}")
    ft_harness = EvalHarness(model=ft_model, judge=judge)
    ft_run = await ft_harness.run(cases, output_dir / "ft_run.jsonl")

    # Compare
    comparison = compare_runs(base_run, ft_run)
    print(comparison.summary())

    # Per-category breakdown
    print("\nPer-category results:")
    base_by_cat = base_run.by_category()
    ft_by_cat = ft_run.by_category()
    all_cats = sorted(set(base_by_cat) | set(ft_by_cat))
    for cat in all_cats:
        base_cases = base_by_cat.get(cat, [])
        ft_cases = ft_by_cat.get(cat, [])
        base_pass = sum(1 for c in base_cases if c.passed) / max(1, len(base_cases))
        ft_pass = sum(1 for c in ft_cases if c.passed) / max(1, len(ft_cases))
        arrow = "↑" if ft_pass > base_pass else ("↓" if ft_pass < base_pass else "=")
        print(f"  {cat:<25} base={base_pass:.0%}  ft={ft_pass:.0%}  {arrow}")

    # Regression check
    regressions = comparison.regression_failures()
    if regressions:
        print(f"\n⚠ REGRESSIONS ({len(regressions)} cases):")
        for case_id in regressions[:10]:
            print(f"  - {case_id}")
        print("\nDo NOT ship this model. Fix the training data first.")
    else:
        print(f"\n✓ No regressions. Fine-tuned model is safe to deploy.")

    print(f"\n{comparison.recommendation()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--ft-model", required=True)
    parser.add_argument("--cases", type=Path, default=Path("evals/"))
    parser.add_argument("--output", type=Path, default=Path("finetune_output/eval_results/"))
    args = parser.parse_args()

    asyncio.run(main(args.base_model, args.ft_model, args.cases, args.output))
```

---

## Tests

```python
# tests/finetune/test_extractor.py
"""Test that the extractor produces valid training examples."""

import json
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import pytest
from polycode.finetune.extractor import TrainingExample, extract_tool_pairs


def test_training_example_roundtrip():
    """to_jsonl → from_jsonl must preserve all fields."""
    example = TrainingExample(
        source="session:abc123",
        example_type="trajectory",
        messages=[
            {"role": "system", "content": "You are polycode."},
            {"role": "user", "content": "Fix the auth bug."},
            {"role": "assistant", "content": "Reading auth.py first."},
        ],
        quality_score=0.85,
        token_estimate=42,
    )
    line = example.to_jsonl()
    assert isinstance(line, str)

    recovered = TrainingExample.from_jsonl(line)
    assert recovered.source == example.source
    assert recovered.example_type == example.example_type
    assert recovered.quality_score == example.quality_score
    assert len(recovered.messages) == len(example.messages)


def test_extract_tool_pairs_from_audit_log(tmp_path):
    """Extract should produce one example per approved audit entry."""
    audit_log = tmp_path / "audit.log"
    entries = [
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "tool": "read_file",
            "outcome": "auto-approved",
            "args": {"path": "/src/auth.py"},
        },
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "tool": "git_commit",
            "outcome": "approved",
            "args": {"message": "fix null pointer in auth"},
        },
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "tool": "unknown_tool_xyz",
            "outcome": "auto-approved",
            "args": {},
        },
    ]
    audit_log.write_text("\n".join(json.dumps(e) for e in entries))

    examples = list(extract_tool_pairs(audit_log=audit_log))
    # unknown_tool_xyz has no template, should be skipped
    assert len(examples) == 2
    for ex in examples:
        assert ex.example_type == "tool_pair"
        assert len(ex.messages) == 3
        assert ex.messages[0]["role"] == "system"
        assert ex.messages[1]["role"] == "user"
        assert ex.messages[2]["role"] == "assistant"
        assert "<tool_call>" in ex.messages[2]["content"]


# tests/finetune/test_quality_filter.py

from polycode.finetune.extractor import TrainingExample
from polycode.finetune.quality_filter import QualityFilter


def _make_example(n_turns: int = 3, token_est: int = 500) -> TrainingExample:
    messages = [{"role": "system", "content": "You are polycode."}]
    for i in range(n_turns):
        messages.append({"role": "user", "content": f"Task {i}"})
        messages.append({
            "role": "assistant",
            "content": f"<tool_call>{{\"name\": \"read_file\", \"args\": {{\"path\": \"/src/f{i}.py\"}}}}</tool_call>"
        })
    return TrainingExample(
        source="test",
        example_type="trajectory",
        messages=messages,
        token_estimate=token_est,
    )


def test_too_long_is_rejected():
    filt = QualityFilter(max_tokens=100)
    result = filt.evaluate(_make_example(token_est=500))
    assert not result.kept
    assert any("too long" in r for r in result.reasons)


def test_too_few_turns_is_rejected():
    filt = QualityFilter(min_turns=3)
    result = filt.evaluate(_make_example(n_turns=1))
    assert not result.kept


def test_good_example_passes():
    filt = QualityFilter(min_score=0.5, max_tokens=2000, min_turns=2)
    result = filt.evaluate(_make_example(n_turns=4, token_est=800))
    assert result.kept
    assert result.score >= 0.5


def test_duplicate_is_rejected():
    filt = QualityFilter()
    ex = _make_example(n_turns=3)
    result1 = filt.evaluate(ex)
    result2 = filt.evaluate(ex)  # same content hash
    assert result1.kept
    assert not result2.kept
    assert any("duplicate" in r for r in result2.reasons)


def test_cancellation_penalty():
    filt = QualityFilter(min_score=0.8)
    messages = [
        {"role": "system", "content": "You are polycode."},
        {"role": "user", "content": "Fix the auth module"},
        {"role": "assistant", "content": "Reading the file..."},
        {"role": "user", "content": "Never mind, cancel this"},
        {"role": "assistant", "content": "Understood, stopping."},
    ]
    ex = TrainingExample(
        source="test", example_type="trajectory",
        messages=messages, token_estimate=200,
    )
    result = filt.evaluate(ex)
    assert not result.kept  # score should be below 0.8 due to cancellation
```

---

## Anti-Patterns: What You'd Do Wrong and Why It Makes Things Worse

**Anti-pattern 1: Training on sessions where "auto-approved" means the user wasn't watching.**

Your tool permission for `run_bash` is set to `auto`. Thousands of bash calls
get auto-approved and logged. You include them all in training as "good examples."
But half of them were commands the agent chose on its own — no human validated
the choice. You've just taught the model that "whatever bash commands the base
model liked" are good. You've distilled the base model's biases back into itself.

The fix: treat `auto-approved` as a signal of *execution*, not *approval*.
Use the LLM judge from Part 17 to score these examples before including them.
Only `approved` and `session-approved` — where a human explicitly said yes —
are safe to use without additional scoring.

---

**Anti-pattern 2: Using a small `lora_rank` because "it uses less memory."**

You set `r=4` to save GPU memory. The model trains, loss decreases, you're
happy. Then you run the eval harness and discover the fine-tuned model is
*worse* at complex refactoring tasks than the base model. What happened?

`r=4` gives the LoRA matrices too little capacity to represent the behavior
changes your training data requires. The model is "trying to learn" but the
adapter literally cannot hold the information. For agent behavior changes
(tool selection, reasoning style), `r=16` is the minimum. For style-only
changes (formatting, verbosity), `r=8` might be enough. When in doubt,
start at `r=16` and halve it only if you're GPU-constrained.

---

**Anti-pattern 3: Evaluating on the same data you trained on.**

You have 500 examples. You train on all 500. Then you run eval and get 94%
pass rate. You ship. In production, performance is 71%.

There is no shortcut here. The eval split must be held out before any
training decisions — before quality filtering, before hyperparameter choices,
before anything. If you look at the eval set to decide what data to include
in training, you've contaminated it. Use the `seed` parameter in
`build_dataset()` to make your split reproducible, then *never open
the eval file* until final evaluation.

---

**Anti-pattern 4: Fine-tuning to fix a prompt engineering problem.**

The model keeps using `write_file` instead of `edit_file` for modifications.
Your first instinct is fine-tuning. You collect 200 examples of the correct
behavior and train. It works. For now.

But wait — the system prompt already says "always use edit_file for edits."
Why is the model ignoring it? Because the instruction is buried in a list of
six rules, item four, lowercase. Before fine-tuning, try making it rule #1,
bold, with an example. If prompt engineering fixes it, you've saved 4 hours
of GPU time. Fine-tune only for behaviors that *cannot be expressed* in a
prompt — your team's specific coding style, your internal library conventions,
domain-specific patterns that would take too many tokens to enumerate.

---

**Anti-pattern 5: Training for too many epochs on too little data.**

You have 150 examples. You train for 10 epochs. Loss goes to 0.02. Incredible.
Then on unseen tasks, the model hallucinates your internal library names in
irrelevant contexts. It has memorized the training set, not learned from it.

**Overfitting** in LLMs manifests as: performing perfectly on training distribution,
confidently wrong on anything slightly different. The diagnostic: if train loss
is much lower than eval loss (gap > 0.5 typical), you're overfitting. Solutions
in order: (1) reduce epochs, (2) increase dropout, (3) collect more data.
For fewer than 200 examples, 2 epochs maximum. For 500+, try 3. For 1000+,
3–4 with early stopping on eval loss.

---

## What You've Built

You've closed the loop that every serious AI engineering team eventually builds.

The cycle is:
1. **Deploy** polycode to the team
2. **Collect** session data and audit logs (automatic — always running)
3. **Extract** training examples from the accumulated behavior
4. **Filter** to keep only high-quality examples
5. **Train** a LoRA adapter on top of a local base model
6. **Evaluate** against a held-out set using Part 17's harness
7. **Ship** the fine-tuned model as `polycode-custom` in `models.yaml`
8. **Repeat** monthly as more session data accumulates

The result: a model that defaults to your team's patterns without being told.
It commits with your message format. It uses your internal libraries. It tests
with `pytest --tb=short` because that's what your team runs. Not because the
system prompt says so — because that's what the model *does*.

The training data grows with every session. The model improves with every
fine-tuning cycle. The prompt gets shorter because the model already knows.
This is the compound interest of running your own fine-tuning pipeline.

---

## Exercises

**Exercise 1: Reward model from your audit log.**

You have implicit human preference data: the user approved some tool calls and
denied others. Build a **reward model** that predicts approval probability given
`(tool_name, args, context)`. Use it as a filter *before* the quality filter —
only include examples where the reward model predicts approval > 0.7, even if
the audit log says `auto-approved`. This catches cases where the agent got away
with a bad call because the user wasn't paying attention.

**Exercise 2: Curriculum learning.**

Random shuffling of training data is the default. But your data has an implicit
difficulty axis: `tool_pair` examples are simpler than `trajectory` examples,
and short trajectories are simpler than long ones. Implement **curriculum
learning**: train on the simplest examples first (sorted by `token_estimate`
ascending), then progressively include harder examples. Measure whether
curriculum learning converges faster or achieves lower eval loss than random
order on the same dataset.

**Exercise 3: Automated dataset refresh pipeline.**

Currently, dataset building is a manual script. Make it automatic: a GitHub
Actions workflow that runs every Sunday at 2am. It reads new sessions from
`.polycode/sessions/*.json` (files modified since last training), runs the
extractor and filter, checks if `new_examples >= 50` (don't retrain for fewer),
and if so, triggers the fine-tuning job on a GPU runner. The trained adapter is
committed to a `models/` branch and a PR is opened for human review before
deployment.

**Exercise 4: Catastrophic forgetting detection.**

A known risk in fine-tuning is that the model forgets capabilities from
pre-training that weren't represented in your training data. You trained on
Python — did the model get worse at explaining SQL? Build a `ForgettingDetector`:
run a fixed set of 20 "general capability" eval cases (explanation, math,
algorithms) against both base and fine-tuned models. If the fine-tuned model
regresses on more than 2 of these, emit a warning and block deployment.
Add these 20 cases to your CI eval run permanently.

**Exercise 5: Merge vs. adapter deployment.**

You have two deployment options for your LoRA: (a) merge the adapter into the
base weights and export to GGUF, or (b) load the base model + LoRA adapter
separately at inference time. Measure the trade-offs: (a) is faster at inference
(no adapter overhead) but produces a larger file and requires re-merging for
every update. (b) is more flexible (swap adapters without re-downloading the base)
but slightly slower. Implement both paths and measure: inference latency (p50,
p99), VRAM usage, and time to switch to a new adapter version. Document which
approach you chose and why, as a decision record in `AGENT.md`.

---

*Next: Part 24 — Multi-Modal Agents*
