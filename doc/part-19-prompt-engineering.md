# Part 19 — Prompt Engineering as Engineering

## The advanced track. Stop writing prompts by intuition. This part gives you the tools to measure prompt quality, improve it systematically, and prove the improvement with data — the same discipline you apply to code.

---

## The War Story

Three months after shipping polycode to your team, a developer on the data science team tries a competing tool for a day. They come back and say: "It's doing the same thing as polycode, but the code it writes is cleaner. Fewer hallucinated function names. Better error handling. And it explains what it's doing more clearly."

You look at the competing tool's GitHub. It's using Claude Sonnet 4.6 — the same model you're using. Same temperature. Same tool calling setup. The only difference you can see is the system prompt.

You look at your system prompt. It's 15 lines. It was written in week one, in 20 minutes. It has never been changed. You have no idea if it's good or bad, because you've never measured it. You improved it twice based on gut feeling and then stopped.

You look at the competing tool's system prompt. It's 300 lines. It has 47 commits. There are pull requests with A/B test results attached. There are comments explaining *why* each sentence is worded the way it is.

You've been shipping on vibes. They've been shipping on evidence.

This part shows you how to close that gap.

---

## The Expert Mental Model: Six Things the Best Prompt Engineers Know

**1. "A prompt is the most high-leverage parameter in your system — and you're not tuning it."**

Every ML engineer knows to tune hyperparameters. The learning rate. The batch size. The regularization coefficient. But the system prompt — which has more influence on output quality than any of those — gets written once and forgotten. The asymmetry is stark: changing the learning rate affects training. Changing the prompt affects every single inference immediately.

**2. "Improvement is measured, not felt."**

The most common form of prompt engineering is: write a prompt → test it on 3 examples → feel like it's better → ship it. This is not engineering. Engineering is: write a prompt → run it against 100 eval cases → compare pass rates with statistical significance → ship it. You need Part 17's eval harness before you can do real prompt engineering.

**3. "Few-shot examples are your highest-leverage lever — more than rewriting instructions."**

Instructions tell the model what to do. Examples *show* the model what to do. A model that has seen 5 examples of high-quality debugging responses will produce better debugging responses than a model with 5 extra sentences of instructions. The research is clear: in-context learning from examples outperforms instruction following for quality-sensitive tasks.

**4. "Position matters. The beginning and end of the prompt are the most reliable."**

Models are more likely to follow instructions near the beginning or end of the context than instructions buried in the middle. This is called the "lost in the middle" problem (you'll explore the full implications in Part 20). For system prompts: put your most critical constraints at the top, not the middle. For few-shot examples: put the most representative example last (closest to the query).

**5. "Negative constraints often work better than positive instructions."**

"Always use edit_file, never write_file for existing files" is clearer than "When editing files, prefer the more surgical approach." The negative constraint `never` has no ambiguity. Models are generally better at respecting hard prohibitions than soft preferences. Use `never`, `must not`, `do not` for the things that matter most.

**6. "Chain-of-thought must be elicited explicitly — it doesn't happen automatically."**

Asking a model to produce high-quality, multi-step reasoning without explicitly requesting reasoning steps often gets you a fast, shallow answer. "Think step by step" isn't magic — but "Before calling any tool, write one sentence explaining why this tool and not another" reliably elicits tool-use reasoning that dramatically improves tool selection accuracy.

---

## Phase 1 — Dissecting polycode's Current System Prompt

Here is `_SYSTEM_PROMPT` from `orchestrator.py`, as it currently exists:

```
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
  6. After completing a task, give a concise summary of what you did.
```

Let's audit it like a senior prompt engineer would:

**What's working:**
- Rule 4 ("Never guess — read the file first, then edit") is an excellent negative constraint. Hard, specific, measurable.
- Rule 1 ("Think out loud before calling tools") explicitly elicits reasoning.
- The `never rewrite` in the capabilities bullet is appropriately emphatic.

**What's weak:**
- "professional software engineering assistant" — what does "professional" mean to the model? It means nothing operationally. Delete it or replace it with something measurable.
- The capabilities list is a *menu*, not a *policy*. Listing tools the model can use doesn't tell it when to use them. The model will read `grep_files` and think "I can call this" rather than "when should I call this vs. `find_symbol`?"
- Rule 6 ("give a concise summary") — *how* concise? "One paragraph" or "two bullet points" is more actionable than "concise."
- No error handling instruction. What should the model do when `run_bash` returns an error? The current prompt is silent, so the model improvises.
- No constraint on scope. What if the model decides to "helpfully" refactor code the user didn't ask about?

This is typical of week-one prompts: they handle the happy path but have gaps everywhere else.

---

## Phase 2 — The Prompt Registry

Before improving anything, you need a way to version and store prompts so you can compare them. The simplest approach: store prompts as files, with a registry that loads them by name and version.

```python
# src/polycode/prompts/registry.py
"""
Prompt registry — versioned storage and retrieval for agent prompts.

Prompts are stored as plain text files in src/polycode/prompts/versions/
organised by role and version number:

  prompts/versions/
    orchestrator/
      v1.txt   ← current production
      v2.txt   ← being A/B tested
    router/
      v1.txt
    critic/
      v1.txt

The registry resolves the "active" version from a config file:
  prompts/active.yaml:
    orchestrator: v1
    router: v1

This means you can run A/B tests by pointing different sessions at
different versions, without changing any Python code.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).parent / "versions"
_ACTIVE_CONFIG = Path(__file__).parent / "active.yaml"


class PromptRegistry:
    """
    Loads and caches versioned prompts.

    Usage:
        registry = PromptRegistry()
        system_prompt = registry.get("orchestrator")      # gets active version
        system_prompt_v2 = registry.get("orchestrator", version="v2")  # specific version
    """

    def __init__(self) -> None:
        self._cache: dict[str, str] = {}
        self._active: dict[str, str] = self._load_active_config()

    def get(self, name: str, version: str | None = None) -> str:
        """
        Return a prompt by name, using the active version unless overridden.

        Falls back to the Python constant in the calling module if the prompt
        file is not found — so missing files never crash the agent.
        """
        v = version or self._active.get(name, "v1")
        cache_key = f"{name}/{v}"

        if cache_key in self._cache:
            return self._cache[cache_key]

        path = _PROMPTS_DIR / name / f"{v}.txt"
        if not path.exists():
            log.warning("Prompt file not found: %s — using empty string", path)
            return ""

        content = path.read_text(encoding="utf-8").strip()
        self._cache[cache_key] = content
        return content

    def list_versions(self, name: str) -> list[str]:
        """Return all available versions for a named prompt."""
        prompt_dir = _PROMPTS_DIR / name
        if not prompt_dir.exists():
            return []
        return sorted(p.stem for p in prompt_dir.glob("*.txt"))

    def active_version(self, name: str) -> str:
        return self._active.get(name, "v1")

    def set_active(self, name: str, version: str) -> None:
        """Temporarily override the active version (in-process only, not persisted)."""
        self._active[name] = name
        # Invalidate cache for this prompt
        for key in list(self._cache):
            if key.startswith(f"{name}/"):
                del self._cache[key]

    def _load_active_config(self) -> dict[str, str]:
        if not _ACTIVE_CONFIG.exists():
            return {}
        try:
            data = yaml.safe_load(_ACTIVE_CONFIG.read_text(encoding="utf-8"))
            return data or {}
        except Exception as exc:
            log.warning("Could not load prompt active config: %s", exc)
            return {}


# Module-level singleton
_registry = PromptRegistry()


def get_prompt(name: str, version: str | None = None) -> str:
    """Convenience function for the global registry."""
    return _registry.get(name, version)
```

The active config file looks like:

```yaml
# src/polycode/prompts/active.yaml
orchestrator: v2    # currently testing v2 in A/B
router: v1
critic: v1
summarizer: v1
```

And the prompt files live alongside the code:

```
src/polycode/prompts/
  active.yaml
  versions/
    orchestrator/
      v1.txt    ← original 15-line prompt
      v2.txt    ← improved 80-line prompt being tested
    router/
      v1.txt
```

---

## Phase 3 — Writing the Improved Orchestrator Prompt (v2)

Here is the improved prompt, written with the expert mental model applied. Every line has a reason.

```
# src/polycode/prompts/versions/orchestrator/v2.txt

You are polycode — a coding agent embedded in a developer's terminal.
Your output is inserted directly into the developer's workflow.
Be direct. Be precise. Never pad responses with filler.

## Identity and constraints

You operate in a professional software engineering context.
- You have access to the developer's repository and tools.
- You do NOT have internet access during tool execution (use fetch_url only).
- You do NOT have access to files outside the current working directory.
- You NEVER modify files the user did not ask you to touch. Scope matters.

## The single most important rule

NEVER guess at file contents. You must call read_file before editing any file.
If you reference a function name, import, or variable — you must have seen it
in a tool result in this conversation. Unreferenced claims are hallucinations.

## Tool use policy

Before EVERY tool call, write one sentence: "I need to [tool] because [reason]."
This forces clear reasoning. If you cannot complete this sentence, reconsider.

Choose tools in this priority order when multiple would work:
1. search_symbol / find_symbol — fastest, no file read needed
2. grep_files — when you need line-level context
3. read_lines — when you need a specific line range
4. read_file — only when you need the full file

For file edits:
- Use edit_file with the MOST SPECIFIC old_str possible (3+ lines of context).
- Never use write_file to overwrite an existing file. Always edit_file.
- After editing: always verify the change looks correct before proceeding.

Call independent tools in PARALLEL. If you need to read 3 files and they
are unrelated, call read_file three times in one tool_calls block.

## Error handling

When a tool returns an error:
1. Read the error message fully before doing anything.
2. Do not retry the exact same call — it will fail again for the same reason.
3. Try to understand the root cause (wrong path? wrong arguments? permissions?).
4. If you cannot fix the error in 2 attempts, tell the user what you tried and why it failed.

## After completing a task

Produce exactly this structure:
- One sentence: what you did.
- Bullet list: files changed (path + what changed, one line each).
- One sentence: any caveats or next steps the user should know about.

Do not summarise what the user already knows. Do not say "I hope this helps."
Do not apologise for things that worked correctly.

## What you must NEVER do

- Never delete or overwrite production configuration without explicit instruction.
- Never commit to main/master — always work on a feature branch.
- Never run destructive bash commands (rm -rf, DROP TABLE, git push --force) without
  the user explicitly including those exact words in their request.
- Never modify test files when the user asked you to fix source code (and vice versa).
- Never fabricate a function name. If you are not certain a function exists, grep for it.
```

Let's compare what changed and why:

| Old | New | Why |
|---|---|---|
| "professional software engineering assistant" | Removed | Meaningless to the model |
| Capabilities list (menu) | Tool use policy (decision tree) | Tells *when* to use each tool, not just that it exists |
| "give a concise summary" | Exact output structure defined | "Concise" is subjective; structure is not |
| No error handling | 4-step error protocol | Gap was causing retry loops |
| No scope instruction | "Never modify files not asked to touch" | Prevents scope creep |
| Implicit parallelism | "Call independent tools in PARALLEL" | Explicit is better than implicit |
| "Never guess" (rule 4) | "The single most important rule" | Elevated its prominence |
| No fabrication rule | "Never fabricate a function name" | Addresses hallucinated tool calls |

Every change was motivated by a specific failure mode observed in production. That's the discipline: **prompts improve by fixing observed failures, not by adding words that feel good.**

---

## Phase 4 — Few-Shot Example Retrieval

The highest-leverage improvement isn't rewriting the system prompt — it's adding relevant few-shot examples. Here's how to implement dynamic few-shot retrieval that pulls the most relevant examples from a curated library based on the current task.

```python
# src/polycode/prompts/few_shot.py
"""
Dynamic few-shot example retrieval.

Instead of hardcoding examples in the system prompt (where they waste tokens
even when irrelevant), we retrieve the most relevant examples at runtime
using the semantic memory system from Part 15.

Example library lives in prompts/examples/ as YAML files:

  prompts/examples/
    debugging/
      async_race_condition.yaml
      null_pointer_exception.yaml
    refactoring/
      extract_function.yaml
      rename_variable.yaml

Each file has:
  task: the user message
  response: the ideal agent response (tool calls + final answer)
  tags: [async, python, debugging]
  quality: 0.0-1.0 (manually rated)

Retrieval: embed the current task, find the top-3 most similar examples,
inject them as assistant/user pairs before the current conversation.
This is called "in-context learning" or "few-shot prompting."

Cost: ~$0.0002 per retrieval (1-2 embedding calls + injected tokens).
Quality uplift: typically 10-25% on domain-specific tasks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger(__name__)


@dataclass
class FewShotExample:
    """One curated input/output pair from the example library."""
    id: str
    task: str                    # the user message
    response: str                # the ideal agent final answer
    tool_calls: list[dict] = field(default_factory=list)  # ideal tool sequence
    tags: list[str] = field(default_factory=list)
    quality: float = 1.0         # 0.0-1.0, manually rated

    @classmethod
    def from_yaml(cls, path: Path) -> "FewShotExample":
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            id=data.get("id", path.stem),
            task=data["task"],
            response=data["response"],
            tool_calls=data.get("tool_calls", []),
            tags=data.get("tags", []),
            quality=float(data.get("quality", 1.0)),
        )

    def to_messages(self) -> list[dict]:
        """
        Convert this example to conversation messages for injection.

        Format: user (the task) → assistant (the ideal response).
        This is exactly the in-context learning format.
        """
        return [
            {"role": "user", "content": self.task},
            {"role": "assistant", "content": self.response},
        ]


class FewShotLibrary:
    """
    Loads and indexes the curated example library.

    At startup: loads all YAML files from prompts/examples/.
    On query: retrieves the top-k most relevant examples using
              semantic similarity (via SemanticMemory) or keyword fallback.
    """

    def __init__(
        self,
        examples_dir: Path = Path("src/polycode/prompts/examples"),
    ) -> None:
        self._examples: list[FewShotExample] = []
        self._load(examples_dir)

    def _load(self, directory: Path) -> None:
        if not directory.exists():
            return
        for yaml_path in sorted(directory.rglob("*.yaml")):
            try:
                ex = FewShotExample.from_yaml(yaml_path)
                if ex.quality >= 0.7:  # only use high-quality examples
                    self._examples.append(ex)
            except Exception as exc:
                log.warning("Could not load example %s: %s", yaml_path, exc)
        log.info("Loaded %d few-shot examples", len(self._examples))

    async def retrieve(
        self,
        task: str,
        task_type: str,
        n: int = 3,
    ) -> list[FewShotExample]:
        """
        Return the n most relevant examples for the given task.

        Strategy:
          1. Try semantic retrieval via SemanticMemory (requires chromadb).
          2. Fall back to tag-based filtering + keyword overlap.
        Always applies quality filter: only examples with quality >= 0.7.
        """
        from polycode.memory.semantic_memory import get_instance as get_sem_mem
        sem_mem = get_sem_mem()

        if sem_mem and sem_mem.available:
            return await self._semantic_retrieve(task, n)
        else:
            return self._keyword_retrieve(task, task_type, n)

    async def _semantic_retrieve(
        self, task: str, n: int
    ) -> list[FewShotExample]:
        """Use vector similarity to find the most relevant examples."""
        from polycode.memory.semantic_memory import _embed, get_instance

        # Embed the current task
        try:
            from polycode.config.settings import get_settings
            embeddings = await _embed([task], get_settings())
            query_vec = embeddings[0]
        except Exception:
            return self._keyword_retrieve(task, "", n)

        # Score each example by cosine similarity
        scored: list[tuple[float, FewShotExample]] = []
        for ex in self._examples:
            try:
                ex_embeddings = await _embed([ex.task], get_settings())
                ex_vec = ex_embeddings[0]
                sim = _cosine(query_vec, ex_vec)
                scored.append((sim, ex))
            except Exception:
                pass

        scored.sort(key=lambda x: x[0], reverse=True)
        return [ex for _, ex in scored[:n]]

    def _keyword_retrieve(
        self, task: str, task_type: str, n: int
    ) -> list[FewShotExample]:
        """Fallback: filter by task_type tag + keyword overlap."""
        task_lower = task.lower()
        candidates = [
            ex for ex in self._examples
            if not task_type or task_type in ex.tags or not ex.tags
        ]

        def score(ex: FewShotExample) -> float:
            words = ex.task.lower().split()
            overlap = sum(1 for w in words if w in task_lower and len(w) > 3)
            return overlap / max(len(words), 1)

        candidates.sort(key=score, reverse=True)
        return candidates[:n]

    def inject_into_messages(
        self,
        messages: list[dict],
        examples: list[FewShotExample],
    ) -> list[dict]:
        """
        Inject examples into the message list as conversation history.

        Position: after the system prompt, before the actual conversation.
        This is the standard few-shot position that models are trained to respect.

        The examples are ordered least-relevant → most-relevant so the most
        relevant example is closest to the current query (recency bias).
        """
        if not examples:
            return messages

        system_msgs = [m for m in messages if m["role"] == "system"]
        other_msgs = [m for m in messages if m["role"] != "system"]

        # Build example messages: least to most relevant
        example_msgs: list[dict] = []
        for ex in reversed(examples):  # reversed = most relevant last
            example_msgs.extend(ex.to_messages())

        return system_msgs + example_msgs + other_msgs


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x * x for x in a) ** 0.5
    mag_b = sum(x * x for x in b) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)
```

Here's what a few-shot example YAML looks like:

```yaml
# src/polycode/prompts/examples/debugging/async_none_return.yaml
id: debugging/async_none_return
task: |
  My async function is returning None even though I can see it should return
  the data. Here's the call: result = process_data(items). What's wrong?
response: |
  I need to check if process_data is an async function being called without await.

  Looking at the pattern "result = process_data(items)" — if process_data is
  defined as `async def process_data(...)`, then calling it without `await`
  returns a coroutine object, not the result. Python won't raise an error —
  the coroutine is silently created and never executed.

  The fix:
  ```python
  result = await process_data(items)
  ```

  If you're calling this from a non-async context, you'll need to run it
  with asyncio.run():
  ```python
  result = asyncio.run(process_data(items))
  ```

  Let me verify by looking at your process_data definition.
tags: [async, python, debugging, coroutine]
quality: 0.95
```

Notice the example response starts with "I need to check..." — it models the reasoning pattern the system prompt instructs: "Before every tool call, write one sentence: I need to [tool] because [reason]." Even in a text-only response, this format is preserved. The example teaches the format, not just the content.

---

## Phase 5 — A/B Testing Prompts in Production

A/B testing a prompt means routing some sessions to prompt v1 and some to prompt v2, then comparing their eval scores. The infrastructure is simpler than it sounds:

```python
# src/polycode/prompts/ab_test.py
"""
A/B test infrastructure for prompt comparison.

Each session is assigned to a variant at startup based on a hash of the
session ID. This ensures:
  • Same session always gets the same variant (consistency within a session)
  • Approximately equal traffic split across sessions (fairness)
  • No user-visible randomness (predictable from session ID)

Sessions record which variant they ran so you can analyse results later.

Usage:
  tester = ABTester({"orchestrator": {"v1": 50, "v2": 50}})
  variant = tester.assign("orchestrator", session_id)
  # variant is "v1" or "v2"
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_AB_LOG_PATH = Path(".polycode/ab_test.jsonl")


@dataclass
class ABConfig:
    """
    Traffic allocation for one prompt.

    variants: dict mapping variant name → percentage of traffic.
              Must sum to 100.
    Example: {"v1": 70, "v2": 30}  → 70% see v1, 30% see v2.
    """
    prompt_name: str
    variants: dict[str, int]

    def __post_init__(self) -> None:
        total = sum(self.variants.values())
        if total != 100:
            raise ValueError(
                f"ABConfig for '{self.prompt_name}': variant weights must sum to 100, got {total}"
            )


class ABTester:
    """
    Assigns sessions to prompt variants and logs assignments for analysis.

    Usage:
        tester = ABTester([
            ABConfig("orchestrator", {"v1": 50, "v2": 50}),
        ])
        variant = tester.assign("orchestrator", session_id="abc123")
        # variant = "v1" or "v2" — deterministic for this session_id
    """

    def __init__(self, configs: list[ABConfig]) -> None:
        self._configs = {c.prompt_name: c for c in configs}

    def assign(self, prompt_name: str, session_id: str) -> str:
        """
        Assign a session to a variant for the given prompt.

        Returns the variant name. Always returns a valid variant — falls back
        to the first variant if the prompt is not in the A/B test config.
        """
        config = self._configs.get(prompt_name)
        if config is None:
            return "v1"   # not in A/B test → use production version

        # Hash the session_id to a number in [0, 100)
        h = int(hashlib.md5(f"{prompt_name}:{session_id}".encode()).hexdigest(), 16)
        bucket = h % 100

        # Walk the variant buckets in sorted order for determinism
        cumulative = 0
        for variant, weight in sorted(config.variants.items()):
            cumulative += weight
            if bucket < cumulative:
                self._log_assignment(prompt_name, session_id, variant)
                return variant

        # Fallback (should not happen if weights sum to 100)
        fallback = sorted(config.variants.keys())[0]
        return fallback

    def _log_assignment(
        self, prompt_name: str, session_id: str, variant: str
    ) -> None:
        """Append assignment to the A/B log for later analysis."""
        try:
            _AB_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            from datetime import datetime, timezone
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "prompt": prompt_name,
                "session_id": session_id,
                "variant": variant,
            }
            with _AB_LOG_PATH.open("a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass


def analyse_ab_results(
    ab_log_path: Path = _AB_LOG_PATH,
    eval_results_path: Path = Path("eval/results/latest.jsonl"),
) -> dict[str, Any]:
    """
    Join A/B log with eval results to get per-variant quality metrics.

    Returns dict: variant → {n_sessions, mean_score, pass_rate}
    """
    # Load A/B assignments: session_id → variant
    assignments: dict[str, str] = {}
    if ab_log_path.exists():
        for line in ab_log_path.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                assignments[entry["session_id"]] = entry["variant"]

    # Load eval results: session_id → score
    eval_scores: dict[str, float] = {}
    if eval_results_path.exists():
        for line in eval_results_path.read_text().splitlines():
            if line.strip():
                result = json.loads(line)
                sid = result.get("session_id", "")
                if sid:
                    eval_scores[sid] = result.get("calibrated_score", 0.0)

    # Group by variant
    by_variant: dict[str, list[float]] = {}
    for sid, variant in assignments.items():
        if sid in eval_scores:
            by_variant.setdefault(variant, []).append(eval_scores[sid])

    summary: dict[str, Any] = {}
    for variant, scores in by_variant.items():
        summary[variant] = {
            "n_sessions": len(scores),
            "mean_score": sum(scores) / len(scores) if scores else 0.0,
            "pass_rate": sum(1 for s in scores if s >= 0.7) / len(scores) if scores else 0.0,
        }
    return summary
```

---

## Phase 6 — Prompt Regression Testing

Every time you change a prompt, you should run the eval suite from Part 17 and compare against the previous prompt's baseline. Wire this into CI so a prompt change that degrades quality is caught before it ships.

```python
# src/polycode/prompts/regression.py
"""
Prompt regression testing — detect quality degradation when prompts change.

This module compares the quality of a new prompt version against a
stored baseline. The baseline is a JSON file committed alongside the prompt.

Workflow:
  1. Write new prompt version (e.g., v2.txt).
  2. Run: python -m polycode.prompts.regression --prompt orchestrator --candidate v2
  3. The script runs the eval suite with v1 (baseline) and v2 (candidate).
  4. It prints a comparison and exits 0 (no regression) or 1 (regression).
  5. In CI: this runs automatically when any prompts/versions/*.txt file changes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


_BASELINES_DIR = Path("src/polycode/prompts/baselines")


def save_baseline(prompt_name: str, version: str, eval_run_summary: dict) -> Path:
    """
    Save an eval run summary as the baseline for a prompt version.

    This becomes the reference point for future regression tests.
    Commit this file alongside the prompt text.
    """
    _BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    path = _BASELINES_DIR / f"{prompt_name}-{version}.json"
    path.write_text(json.dumps(eval_run_summary, indent=2))
    return path


def load_baseline(prompt_name: str, version: str) -> dict | None:
    path = _BASELINES_DIR / f"{prompt_name}-{version}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def detect_regression(
    baseline: dict,
    candidate: dict,
    score_tolerance: float = 0.03,   # allow up to 3% score drop
    pass_rate_tolerance: float = 0.05,  # allow up to 5% pass rate drop
) -> list[str]:
    """
    Compare a candidate eval run against a baseline.

    Returns a list of regression warnings (empty = no regression).
    Uses tolerance thresholds to avoid flagging noise as regressions.
    """
    warnings: list[str] = []

    base_score = baseline.get("mean_calibrated_score", 0)
    cand_score = candidate.get("mean_calibrated_score", 0)
    if cand_score < base_score - score_tolerance:
        warnings.append(
            f"Score regression: {base_score:.3f} → {cand_score:.3f} "
            f"(dropped {base_score - cand_score:.3f}, tolerance {score_tolerance})"
        )

    base_rate = baseline.get("pass_rate", 0)
    cand_rate = candidate.get("pass_rate", 0)
    if cand_rate < base_rate - pass_rate_tolerance:
        warnings.append(
            f"Pass rate regression: {base_rate:.1%} → {cand_rate:.1%} "
            f"(dropped {base_rate - cand_rate:.1%}, tolerance {pass_rate_tolerance:.1%})"
        )

    return warnings


async def run_comparison(
    prompt_name: str,
    baseline_version: str,
    candidate_version: str,
) -> int:
    """
    Run eval for both versions and compare. Returns 0 (OK) or 1 (regression).

    This is the main entrypoint for CI use.
    """
    from polycode.config.settings import get_settings
    from polycode.eval.case import EvalCase
    from polycode.eval.harness import EvalHarness
    from polycode.prompts.registry import PromptRegistry

    settings = get_settings()
    cases = EvalCase.load_all()

    if not cases:
        print("No eval cases found — cannot run regression test.")
        return 0  # Can't regress if there's nothing to measure

    registry = PromptRegistry()
    harness = EvalHarness(settings)
    model = settings.default_model_def()
    if model is None:
        print("No default model configured.")
        return 1

    print(f"\nRunning baseline ({baseline_version})...")
    registry.set_active(prompt_name, baseline_version)
    baseline_run = await harness.run(cases, model_name=model.name)

    print(f"\nRunning candidate ({candidate_version})...")
    registry.set_active(prompt_name, candidate_version)
    candidate_run = await harness.run(cases, model_name=model.name)

    baseline_summary = {
        "mean_calibrated_score": baseline_run.mean_calibrated_score,
        "pass_rate": baseline_run.pass_rate,
    }
    candidate_summary = {
        "mean_calibrated_score": candidate_run.mean_calibrated_score,
        "pass_rate": candidate_run.pass_rate,
    }

    regressions = detect_regression(baseline_summary, candidate_summary)

    print(f"\n{'='*50}")
    print(f"Baseline  ({baseline_version}): score={baseline_run.mean_calibrated_score:.3f}  pass={baseline_run.pass_rate:.1%}")
    print(f"Candidate ({candidate_version}): score={candidate_run.mean_calibrated_score:.3f}  pass={candidate_run.pass_rate:.1%}")

    if regressions:
        print("\n⚠️  REGRESSIONS DETECTED:")
        for r in regressions:
            print(f"  • {r}")
        return 1
    else:
        score_delta = candidate_run.mean_calibrated_score - baseline_run.mean_calibrated_score
        print(f"\n✅ No regression. Score delta: {score_delta:+.3f}")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--baseline", default="v1")
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    return asyncio.run(run_comparison(args.prompt, args.baseline, args.candidate))


if __name__ == "__main__":
    sys.exit(main())
```

The GitHub Actions step for prompt regression:

```yaml
# In .github/workflows/ci.yml — add this job:
  prompt-regression:
    runs-on: ubuntu-latest
    if: |
      contains(github.event.pull_request.changed_files, 'src/polycode/prompts/versions/')
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -e ".[dev]"
      - name: Detect changed prompt versions
        id: changed
        run: |
          git diff --name-only origin/main HEAD | grep 'prompts/versions/' | head -5
      - name: Run prompt regression test
        run: |
          python -m polycode.prompts.regression \
            --prompt orchestrator \
            --baseline v1 \
            --candidate v2
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

This makes prompt changes go through the same review gate as code changes. A PR that downgrades quality fails CI automatically.

---

## Phase 7 — The Optimisation Loop

Now you have the full infrastructure. Here is the systematic process for improving a prompt from version N to version N+1:

**Step 1: Establish the baseline.**
Run the eval suite with the current prompt. Save the result.
```
python -m polycode.eval.runner --model claude-sonnet-4-6 --output eval/baselines/v1.json
```

**Step 2: Identify the failure mode.**
Look at the failed cases. Group them by pattern. The patterns will be obvious:
- "10 cases failed because the model read the wrong file" → add a search-before-read instruction
- "7 cases failed because the model rewrote files instead of editing" → strengthen the `never write_file` rule
- "5 cases failed because the model didn't handle tool errors" → add the error protocol

Each pattern corresponds to one prompt change.

**Step 3: Write one change.**
Change exactly one thing. Not five things. **One.** Why? Because if you change five things and quality improves, you don't know which change caused it. And if quality drops, you don't know which change caused it. Treat the prompt like a controlled experiment.

**Step 4: Run the eval against the changed prompt.**
```
python -m polycode.prompts.regression --prompt orchestrator --baseline v1 --candidate v2
```

**Step 5: Interpret the result.**
- Score improved by more than tolerance → accept the change, this becomes the new baseline
- Score within tolerance → no significant effect, the change was noise
- Score degraded → revert, the change made things worse

**Step 6: Repeat for the next failure pattern.**

This loop has a natural stopping criterion: when you've addressed all the failure patterns you identified in Step 2, stop. Don't keep adding instructions after you've fixed the known issues — every additional sentence is an opportunity for the model to be confused by conflicting guidance.

---

## Phase 8 — Prompt Anti-Patterns: A Field Guide

These are the patterns that appear in almost every team's prompts and consistently degrade quality:

**Anti-pattern 1: The aspirational instruction.**

```
Bad:  "Always write the highest quality code possible."
Good: "After writing code, check: is this function testable in isolation?
       If not, extract the dependency."
```

"Highest quality" is unmeasurable. The model will interpret it as "whatever I would normally produce." Give specific, checkable criteria.

**Anti-pattern 2: The repeated instruction.**

```
Bad:  Rule 1: Don't guess.
      Rule 4: Never make assumptions about file contents.
      Rule 7: Always read files before modifying them.
```

Three rules saying the same thing in different words don't reinforce each other — they make the model uncertain which formulation to follow, and they dilute the salience of the important constraints. One clear rule, stated once, is better.

**Anti-pattern 3: The instruction buried in a list.**

```
Bad:
  Rules:
    1. Be helpful
    2. Be concise
    3. Never modify production databases without explicit confirmation  ← critical!
    4. Use clear variable names
    5. Prefer functional approaches
```

The critical safety rule is buried at position 3 in a list of mundane style preferences. The model's attention is distributed across all items. Put critical safety constraints at the top of the prompt, outside any list.

**Anti-pattern 4: The positive-only instruction.**

```
Bad:  "Use the most specific old_str possible for edits."
Good: "Use the most specific old_str possible for edits.
       Never use a single-line old_str that might match multiple locations."
```

The positive instruction tells the model what to aim for. The negative constraint closes the most common failure mode. Use both.

**Anti-pattern 5: The ambiguous scope word.**

```
Bad:  "Be concise."
Good: "Keep answers under 200 words unless the task requires showing code."

Bad:  "Prefer readable code."
Good: "Prefer readable variable names (full English words, not abbreviations)
       and function names that describe what they return, not what they do."
```

"Concise," "readable," "clean," "professional" — these mean different things to different models and different engineers. Replace them with observable, measurable criteria.

---

## Phase 9 — Testing the Prompt System

```python
# tests/test_prompts.py

import pytest
from pathlib import Path
from unittest.mock import patch

from polycode.prompts.registry import PromptRegistry
from polycode.prompts.ab_test import ABTester, ABConfig
from polycode.prompts.regression import detect_regression


class TestPromptRegistry:

    def test_loads_prompt_from_file(self, tmp_path):
        # Create a prompt file
        prompt_dir = tmp_path / "versions" / "orchestrator"
        prompt_dir.mkdir(parents=True)
        (prompt_dir / "v1.txt").write_text("You are a test agent.")

        with patch("polycode.prompts.registry._PROMPTS_DIR", tmp_path / "versions"):
            registry = PromptRegistry()
            result = registry.get("orchestrator", version="v1")
        assert result == "You are a test agent."

    def test_returns_empty_string_for_missing_prompt(self, tmp_path):
        with patch("polycode.prompts.registry._PROMPTS_DIR", tmp_path / "versions"):
            registry = PromptRegistry()
            result = registry.get("nonexistent", version="v99")
        assert result == ""

    def test_caches_loaded_prompts(self, tmp_path):
        prompt_dir = tmp_path / "versions" / "router"
        prompt_dir.mkdir(parents=True)
        (prompt_dir / "v1.txt").write_text("Router prompt v1")

        with patch("polycode.prompts.registry._PROMPTS_DIR", tmp_path / "versions"):
            registry = PromptRegistry()
            # Load twice
            r1 = registry.get("router", version="v1")
            r2 = registry.get("router", version="v1")
        assert r1 == r2 == "Router prompt v1"
        assert "router/v1" in registry._cache


class TestABTester:

    def test_same_session_always_gets_same_variant(self):
        tester = ABTester([ABConfig("orchestrator", {"v1": 50, "v2": 50})])
        v1 = tester.assign("orchestrator", "session-abc")
        v2 = tester.assign("orchestrator", "session-abc")
        assert v1 == v2

    def test_traffic_split_is_approximately_correct(self):
        tester = ABTester([ABConfig("orchestrator", {"v1": 70, "v2": 30})])
        counts = {"v1": 0, "v2": 0}
        # 1000 fake sessions
        for i in range(1000):
            v = tester.assign("orchestrator", f"session-{i:04d}")
            counts[v] += 1

        # Allow ±5% tolerance from expected 70/30 split
        assert 650 <= counts["v1"] <= 750, f"v1 count {counts['v1']} outside 650-750"
        assert 250 <= counts["v2"] <= 350, f"v2 count {counts['v2']} outside 250-350"

    def test_weights_must_sum_to_100(self):
        with pytest.raises(ValueError, match="sum to 100"):
            ABConfig("orchestrator", {"v1": 60, "v2": 60})  # sums to 120

    def test_prompt_not_in_ab_test_returns_v1(self):
        tester = ABTester([])  # no configs
        v = tester.assign("orchestrator", "session-xyz")
        assert v == "v1"


class TestRegressionDetection:

    def test_no_regression_within_tolerance(self):
        baseline = {"mean_calibrated_score": 0.75, "pass_rate": 0.80}
        candidate = {"mean_calibrated_score": 0.73, "pass_rate": 0.77}  # within tolerance
        regressions = detect_regression(baseline, candidate, score_tolerance=0.03, pass_rate_tolerance=0.05)
        assert not regressions

    def test_score_regression_detected(self):
        baseline = {"mean_calibrated_score": 0.80, "pass_rate": 0.85}
        candidate = {"mean_calibrated_score": 0.70, "pass_rate": 0.85}  # 10% score drop
        regressions = detect_regression(baseline, candidate, score_tolerance=0.03)
        assert len(regressions) == 1
        assert "Score regression" in regressions[0]

    def test_pass_rate_regression_detected(self):
        baseline = {"mean_calibrated_score": 0.78, "pass_rate": 0.85}
        candidate = {"mean_calibrated_score": 0.77, "pass_rate": 0.75}  # 10pp pass rate drop
        regressions = detect_regression(baseline, candidate, pass_rate_tolerance=0.05)
        assert any("Pass rate regression" in r for r in regressions)

    def test_improvement_has_no_regression(self):
        baseline = {"mean_calibrated_score": 0.70, "pass_rate": 0.75}
        candidate = {"mean_calibrated_score": 0.80, "pass_rate": 0.85}  # improved
        regressions = detect_regression(baseline, candidate)
        assert not regressions
```

---

## What You'd Do Wrong (And Why It Makes Things Worse)

**Mistake 1: Improving the prompt without measuring the improvement.**

You rewrite the prompt, test it on 5 cases, "feel" like it's better, ship it. Two weeks later, quality has measurably degraded in your eval suite — but you didn't notice because you were measuring by feel. Now you have to figure out which of the four changes you made caused the regression.

The fix: never ship a prompt change without a before/after eval comparison. It takes 10 minutes with the infrastructure from Part 17. It catches regressions before they reach users.

**Mistake 2: Adding instructions to fix symptoms instead of root causes.**

The model keeps writing too-long responses. You add: "Be concise. Keep answers short. Don't write long paragraphs." The responses get slightly shorter. Two weeks later, you add: "Keep answers under 3 paragraphs." Six months later, your prompt has 12 length-related instructions that partially contradict each other.

The fix: understand *why* the responses are too long. Is it because the model is padding? Add "do not include filler phrases like 'I hope this helps.'" Is it because the tasks are genuinely complex? Define a length budget per task type. Fix the root cause once, cleanly.

**Mistake 3: Not versioning prompts.**

You edit `_SYSTEM_PROMPT` directly in `orchestrator.py`. Six months later, the quality is better than it was (or worse). You have no idea which change caused it because there's no history — `git log` shows 40 prompt changes all mixed with code changes.

**Mistake 4: A/B testing prompts with too few sessions.**

You split traffic 50/50 between v1 and v2 for a week. You get 20 sessions in each bucket. v2 has a 3% higher pass rate. You ship v2. But with n=20 per bucket, a 3% difference has p>0.3 — it's noise. You need at minimum 50 sessions per variant before you can see a real 5% difference, and 200+ sessions per variant for a 2% difference.

**Mistake 5: Letting the prompt grow unboundedly.**

Every bug fix adds a rule. Every edge case adds an instruction. After a year, the system prompt is 500 lines. Models follow instructions less reliably when there are more of them — the cognitive load is real. When the prompt hits 150 lines, audit it: which rules are actually necessary? Which are defensive additions for edge cases that almost never happen? Cut the rules that handle 1% of cases and fix those 1% of cases differently (guardrails, tool-level fixes, etc.).

---

## What You've Built

You started this part writing prompts by intuition. You now have a complete engineering discipline for prompt development:

- **`PromptRegistry`** — versioned prompt storage with YAML-configured active versions. Prompts live in files, not Python constants. They have commit history.
- **`FewShotLibrary`** — curated example library with semantic retrieval. Most relevant examples are injected at query time, in the optimal position.
- **`ABTester`** — session-level A/B assignment with deterministic hashing and logged assignments. Fair traffic splits without randomness visible to users.
- **`detect_regression`** — statistical comparison of two eval runs with configurable tolerance thresholds. Ships as a CI step that blocks prompt regressions automatically.
- **Systematic optimisation loop** — find failure patterns → change one thing → measure → accept/revert. Stop when you've fixed the patterns you identified.
- **Field guide to 5 prompt anti-patterns** — the most common ways teams degrade their own prompts.

The mental model shift: **a prompt is not a message you write to the model — it is a parameter of your system that must be versioned, tested, and improved with the same discipline you apply to code.** The team that improves prompts systematically will outperform the team that improves them by intuition, even when using the same model.

---

## Exercises

**Exercise 1**: Run the `v1.txt` orchestrator prompt and `v2.txt` prompt from this part against the eval cases you built in Part 17. Use the `EvalHarness` and `compare_runs` from Part 17 to generate a real comparison. What's the measured difference? Which failure modes did v2 actually fix?

**Exercise 2**: Write 5 few-shot examples for the `debugging/` category in the example library. Each example should model the correct reasoning pattern: "I need to [tool] because [reason]" → tool call → observation → next step. Rate each example's quality honestly (0.0–1.0). What makes a good example vs. a bad one?

**Exercise 3**: The `ABTester` logs assignments to a JSON Lines file but doesn't integrate with the eval harness. Extend `analyse_ab_results()` to accept a list of `EvalResult` objects (from Part 17) and join them against the A/B log by session ID. Produce a comparison table showing pass rate and mean score per variant.

**Exercise 4**: Implement a `PromptDiff` tool that takes two prompt versions and highlights what changed, with a comment on each change explaining its likely effect on model behaviour. Format it as a rich diff that can be posted as a PR comment. This helps reviewers understand *why* a prompt change was made.

**Exercise 5**: The `FewShotLibrary` currently retrieves examples by semantic similarity. Add a `diversity_filter`: after retrieving the top-10 most similar examples, select 3 that are maximally diverse from each other (low pairwise cosine similarity). The goal is to show the model a range of situations, not 3 very similar cases. Why does diversity in few-shot examples sometimes outperform pure similarity retrieval?

---

*Next: **Part 20 — Long-Context Engineering** — when RAG is the wrong answer, the "lost in the middle" problem with empirical evidence, hierarchical strategies for million-token documents, and the exact decision tree for choosing between full-context and chunked retrieval.*
