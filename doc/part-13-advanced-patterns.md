# Part 13 — Advanced Agent Patterns

## Act as a senior technical educator. Write in a progressive, engaging, conversational tone — real-world analogies, junior-developer friendly, end-to-end mentoring. No dry jargon.

---

## Phase 1 — Beyond the Single ReAct Loop

Everything in Parts 1–12 has been about one agent doing one thing at a time: the orchestrator thinks, calls tools, observes, and repeats until it's done. That single-loop architecture handles 90% of real-world coding tasks beautifully. But as your ambitions grow, you'll hit the ceiling.

Here are the ceilings:

**The blind spot problem**: the agent gives you an answer, but you have no idea whether it's correct. If it hallucinates a function name, uses a deprecated API, or writes a test that doesn't actually test what you think it does, you won't find out until you run the code — or worse, ship it.

**The tunnel vision problem**: the agent commits to the first plan it generates. If there were three possible approaches and the first was mediocre, you never knew. It's like asking someone to write you an email, and they hand you the first draft without ever revising it.

**The generalist problem**: you're using one model for everything. But Sonnet is better at code, DeepSeek-R1 is better at math and algorithms, Gemini-Flash handles 1M-token documents. Using one model for all sub-problems is like hiring one person to do architecture, write code, and proofread documentation — even if they're excellent, a specialist team would do better.

**The sequential problem**: you need three independent analyses done. You run them one after another. By the time the third finishes, you've wasted time that could have been parallel.

This part addresses all four ceilings. You'll learn four advanced patterns that build directly on top of polycode's existing infrastructure:

1. **The Critic Pattern** — a second agent reviews the first agent's work before it reaches you
2. **Self-Reflection** — the agent scores its own output against a rubric, then retries if below threshold
3. **Tree of Thought** — parallel exploration of multiple solution paths, then best-branch selection
4. **Mixture of Agents (MoA)** — routing sub-problems to specialist models and aggregating their results

Every pattern uses code you've already seen: `SubagentPool.spawn()`, `get_agent_result()`, `litellm.acompletion()`, and the tool registry. No new dependencies. Just new ways to compose the pieces you already have.

---

## Phase 2 — Pattern 1: The Critic

Think about how senior engineers give code review. They don't just read the code and say "looks good." They ask: "did this actually solve the problem? Did it introduce any regressions? Is there a simpler approach? Does it handle edge cases?" The reviewer brings a fresh perspective the original author can't have.

The Critic pattern adds exactly this to your agent. After the main agent (the **Actor**) produces an answer, a second agent (the **Critic**) reviews it against a rubric before the response reaches the user.

```
User → [Actor Agent] → draft answer → [Critic Agent] → verdict
                                                          ↓
                                              pass: return to user
                                              fail: Actor retries with feedback
```

The Critic doesn't produce a better answer — it produces a structured verdict: pass, revision_needed, or fail, with specific feedback. The Actor reads that feedback and either accepts the result or tries again.

Here's the full implementation:

```python
# src/polycode/agent/critic.py
"""
Critic Agent — reviews the Actor's output before it reaches the user.

The Critic receives:
  • The original user request
  • The Actor's proposed answer
  • A rubric describing what "good" looks like for this task type

It returns a structured verdict:
  • verdict:  "pass" | "revision_needed" | "fail"
  • score:    0.0–1.0
  • issues:   list of specific problems found
  • feedback: one paragraph of actionable guidance for the Actor

If verdict is "pass" or score >= threshold, the answer goes to the user.
If "revision_needed", the Actor retries with the feedback injected.
If "fail" after max_revisions, the best answer so far is returned with a caveat.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

import litellm

from polycode.config.settings import Settings

log = logging.getLogger(__name__)


_CRITIC_SYSTEM = """\
You are a rigorous technical reviewer for a software engineering AI assistant.

You will receive:
  1. The ORIGINAL USER REQUEST
  2. The ACTOR'S PROPOSED ANSWER
  3. A RUBRIC describing what a good answer looks like

Evaluate the answer against the rubric and return ONLY this JSON:
{
  "verdict": "pass" | "revision_needed" | "fail",
  "score": 0.0,
  "issues": ["specific problem 1", "specific problem 2"],
  "feedback": "one paragraph of actionable guidance for the actor to improve"
}

Scoring guide:
  1.0 — fully correct, complete, no issues
  0.8 — mostly correct, minor omissions
  0.6 — partially correct, has a significant gap
  0.4 — mostly wrong, a few correct elements
  0.0 — completely wrong or harmful

Be specific. "The function is missing error handling for empty input" is good feedback.
"The code looks wrong" is not. Return ONLY the JSON, nothing else.
"""


@dataclass
class CriticVerdict:
    verdict: str          # pass | revision_needed | fail
    score: float          # 0.0 – 1.0
    issues: list[str] = field(default_factory=list)
    feedback: str = ""


async def critique(
    user_request: str,
    actor_answer: str,
    rubric: str,
    settings: Settings,
    pass_threshold: float = 0.75,
) -> CriticVerdict:
    """
    Ask the Critic model to review the Actor's answer.

    Args:
        user_request:  The original user message.
        actor_answer:  The Actor's proposed answer.
        rubric:        Criteria for a good answer (task-specific).
        settings:      Loaded settings (for model selection).
        pass_threshold: Minimum score to return verdict="pass".

    Returns:
        CriticVerdict with verdict, score, issues, and feedback.
    """
    # Use a cheap fast model for the Critic — it's classifying, not generating
    critic_model = settings.routing.summarizer_model   # Haiku by default
    model_def = settings.get_model(critic_model)
    if model_def is None:
        # No critic model available — pass everything through
        return CriticVerdict(verdict="pass", score=1.0)

    user_content = (
        f"## ORIGINAL USER REQUEST\n{user_request}\n\n"
        f"## ACTOR'S PROPOSED ANSWER\n{actor_answer}\n\n"
        f"## RUBRIC\n{rubric}"
    )

    try:
        resp = await litellm.acompletion(
            model=model_def.model,
            messages=[
                {"role": "system",  "content": _CRITIC_SYSTEM},
                {"role": "user",    "content": user_content},
            ],
            max_tokens=512,
            temperature=0.0,    # deterministic — we want consistent judgement
            timeout=15,
        )
        raw = (resp.choices[0].message.content or "").strip()
        return _parse_verdict(raw, pass_threshold)
    except Exception as exc:
        log.warning("Critic call failed (%s) — passing answer through", exc)
        return CriticVerdict(verdict="pass", score=1.0)


def _parse_verdict(raw: str, threshold: float) -> CriticVerdict:
    """Parse JSON verdict. Gracefully handle malformed output."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return CriticVerdict(verdict="pass", score=1.0)

    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return CriticVerdict(verdict="pass", score=1.0)

    score = float(data.get("score", 1.0))
    verdict = data.get("verdict", "pass")

    # Override verdict based on threshold in case the model was inconsistent
    if score < threshold and verdict == "pass":
        verdict = "revision_needed"

    return CriticVerdict(
        verdict=verdict,
        score=score,
        issues=data.get("issues", []),
        feedback=data.get("feedback", ""),
    )
```

Now wire the Critic into the orchestrator. Instead of returning `final_answer` immediately, pass it through the Critic loop:

```python
# src/polycode/agent/actor_critic.py
"""
Actor-Critic loop — wraps the Orchestrator with a Critic review cycle.

The Actor (Orchestrator) generates an answer.
The Critic evaluates it.
If the Critic requests revision, the Actor tries again with feedback.
Max revisions: 2 (configurable).
"""

from __future__ import annotations

from polycode.agent.critic import CriticVerdict, critique
from polycode.agent.orchestrator import Orchestrator
from polycode.agent.router import RoutingDecision
from polycode.config.settings import Settings

# Default rubrics per task type — what "good" looks like
_DEFAULT_RUBRICS: dict[str, str] = {
    "code_generation": (
        "1. The code is syntactically correct Python.\n"
        "2. It handles the specific case the user described.\n"
        "3. It does not use deprecated APIs or invented function names.\n"
        "4. It includes at least minimal error handling for obvious failure modes.\n"
        "5. The explanation is accurate and matches the code."
    ),
    "debugging": (
        "1. The identified bug is real and present in the provided code.\n"
        "2. The proposed fix is correct and does not introduce a new bug.\n"
        "3. The explanation correctly describes why the bug occurred.\n"
        "4. Edge cases that could reproduce the bug are mentioned."
    ),
    "refactoring": (
        "1. The refactored code preserves the original behaviour.\n"
        "2. The changes are surgical — only what was asked is changed.\n"
        "3. No functions or variables are renamed without being asked.\n"
        "4. The improvement is genuine, not cosmetic."
    ),
    "explanation": (
        "1. The explanation is factually accurate.\n"
        "2. No invented APIs, non-existent functions, or false claims.\n"
        "3. The level of depth matches what a developer would need.\n"
        "4. The explanation answers the specific question asked."
    ),
}

_DEFAULT_RUBRIC = (
    "1. The answer directly addresses the user's request.\n"
    "2. All technical claims are accurate.\n"
    "3. The answer is complete — nothing important is omitted.\n"
    "4. No invented facts, APIs, or function names."
)


async def run_with_critic(
    user_message: str,
    messages: list,
    decision: RoutingDecision,
    orchestrator: Orchestrator,
    settings: Settings,
    enable_critic: bool = True,
    pass_threshold: float = 0.75,
    max_revisions: int = 2,
) -> tuple[str, list, CriticVerdict | None]:
    """
    Run the Actor, then optionally run the Critic on its output.

    Returns (final_answer, updated_messages, last_verdict).
    last_verdict is None if the Critic was disabled.
    """
    rubric = _DEFAULT_RUBRICS.get(decision.task_type, _DEFAULT_RUBRIC)
    best_answer = ""
    best_score = 0.0
    last_verdict: CriticVerdict | None = None

    for attempt in range(max_revisions + 1):
        # Actor produces an answer
        if attempt == 0:
            answer, messages = await orchestrator.run(
                user_message=user_message,
                messages=messages,
                decision=decision,
            )
        else:
            # Inject Critic feedback as a new user turn
            feedback_msg = (
                f"Your previous answer had issues. Please revise it.\n\n"
                f"**Critic feedback**: {last_verdict.feedback}\n\n"
                f"**Specific issues**:\n"
                + "\n".join(f"  - {issue}" for issue in last_verdict.issues)
            )
            answer, messages = await orchestrator.run(
                user_message=feedback_msg,
                messages=messages,
                decision=decision,
            )

        # Track the best answer so far (highest score)
        if not enable_critic:
            return answer, messages, None

        # Critic evaluates
        verdict = await critique(
            user_request=user_message,
            actor_answer=answer,
            rubric=rubric,
            settings=settings,
            pass_threshold=pass_threshold,
        )
        last_verdict = verdict

        if verdict.score > best_score:
            best_score = verdict.score
            best_answer = answer

        if verdict.verdict == "pass":
            return best_answer, messages, verdict

        # verdict is "revision_needed" or "fail" — try again if we have attempts left
        if attempt == max_revisions:
            # Ran out of revisions — return best answer with caveat
            caveat = (
                f"\n\n---\n*Note: This answer scored {best_score:.0%} on the quality "
                f"rubric. Issues identified: {'; '.join(verdict.issues[:2])}.*"
            )
            return best_answer + caveat, messages, verdict

    return best_answer, messages, last_verdict
```

**How to enable it in the REPL** — add a `/critic on|off` command to `commands.py` that sets `state.critic_enabled = True`, then replace the `orchestrator.run()` call in `_process_turn` with `run_with_critic()`.

The Critic costs roughly one extra Haiku call (~$0.0001) per turn. The ROI: catching a hallucinated function name before it reaches you is worth far more than $0.0001 in developer debugging time.

---

## Phase 3 — Pattern 2: Self-Reflection

The Critic pattern uses a second model as a reviewer. Self-Reflection is cheaper: the *same* model reviews its own output. It's like asking someone to proofread their own work — less effective than an independent reviewer, but much better than no review at all, and free (the extra call uses the same model).

The mechanism is simple: after producing an answer, inject a self-scoring step:

```python
# src/polycode/agent/self_reflect.py
"""
Self-Reflection — the agent rates its own answer, then optionally improves it.

This is simpler than the Critic pattern (same model, one extra call) but
effective for catching obvious errors: incomplete code, wrong assumptions,
missing edge cases the agent itself recognises in hindsight.
"""

from __future__ import annotations

import litellm
from polycode.agent.orchestrator import Orchestrator
from polycode.agent.router import RoutingDecision

_REFLECT_PROMPT = """\
Look at your previous answer to the user's request. Score it from 1–10 and
identify any issues. Be honest — errors you catch here are better than errors
the user catches later.

Rate on these criteria:
  1. Completeness: did you address everything asked?
  2. Accuracy: are all technical claims correct?
  3. Edge cases: did you consider obvious failure modes?

Reply in this exact format:
SCORE: <1-10>
ISSUES: <comma-separated list of issues, or "none">
SHOULD_REVISE: <yes/no>

If SHOULD_REVISE is "yes", immediately follow with your improved answer.
"""


async def run_with_reflection(
    user_message: str,
    messages: list,
    decision: RoutingDecision,
    orchestrator: Orchestrator,
    score_threshold: int = 7,
) -> tuple[str, list]:
    """
    Run the Agent, then ask it to self-reflect and optionally revise.

    Returns (final_answer, updated_messages).
    """
    # Step 1: Actor produces initial answer
    answer, messages = await orchestrator.run(
        user_message=user_message,
        messages=messages,
        decision=decision,
    )

    # Step 2: Self-reflection call (no tools — just reasoning)
    reflect_decision = RoutingDecision(
        model_name=decision.model_name,
        model_id=decision.model_id,
        task_type="quick_response",   # no tools needed for self-scoring
        complexity="low",
        tools=[],
        strategy="direct",
        reasoning="self-reflection",
    )

    reflect_answer, messages = await orchestrator.run(
        user_message=_REFLECT_PROMPT,
        messages=messages,
        decision=reflect_decision,
    )

    # Parse the reflection
    score = _extract_score(reflect_answer)
    should_revise = "SHOULD_REVISE: yes" in reflect_answer.upper()

    if score >= score_threshold or not should_revise:
        # Good enough — the initial answer plus the reflection is already in messages
        # Strip the reflection turn from the final answer; return original
        return answer, messages

    # Step 3: The agent said it should revise — the reflection message already
    # contains the improved answer (everything after SHOULD_REVISE: yes)
    improved = _extract_improved_answer(reflect_answer)
    if improved:
        return improved, messages

    return answer, messages   # fallback: reflection didn't produce a revision


def _extract_score(text: str) -> int:
    import re
    m = re.search(r"SCORE:\s*(\d+)", text, re.IGNORECASE)
    if m:
        return min(10, max(1, int(m.group(1))))
    return 10   # no score found — assume good


def _extract_improved_answer(text: str) -> str:
    """Extract everything after the SHOULD_REVISE: yes line."""
    import re
    m = re.search(r"SHOULD_REVISE:\s*yes\s*\n(.*)", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return ""
```

The self-reflection pattern costs one extra LLM call at the *same* model price. Since the reflection uses `tools=[]`, there's no ReAct loop — it's a single round trip. For a complex `code_generation` turn that cost $0.05 in Actor calls, the reflection adds roughly $0.002. The model catches its own mistakes maybe 30–40% of the time on obvious errors, which is significant for users who can't easily verify AI-generated code.

**When to use each pattern**:

| | Critic | Self-Reflection |
|---|---|---|
| Quality of review | Higher (independent perspective) | Lower (same blind spots) |
| Cost | +1 cheap model call | +1 same model call |
| Latency | +0.5–2s | +0.5–2s |
| Best for | Code generation, debugging (high stakes) | Explanations, documentation (medium stakes) |
| Catches | Hallucinations the Actor never noticed | Incomplete answers the Actor recognises in hindsight |

---

## Phase 4 — Pattern 3: Tree of Thought

Standard ReAct is depth-first: the agent picks a path and follows it to the end. Tree of Thought (ToT) is breadth-first: the agent generates multiple candidate approaches, evaluates each one, then continues down the most promising branch.

The classic analogy: imagine you're solving a maze. A depth-first solver keeps going down one corridor until it hits a dead end, then backtracks. A breadth-first solver explores several corridors simultaneously and focuses resources on the one that looks most promising.

For coding agents, ToT is most valuable when:
- There are genuinely multiple ways to solve the problem (algorithm selection, architecture decisions)
- The cost of going down the wrong path is high (a refactor that touches 20 files)
- The user wants to see alternatives, not just one answer

Here's how to implement it on top of polycode's `SubagentPool`:

```python
# src/polycode/agent/tree_of_thought.py
"""
Tree of Thought — generate multiple solution candidates, score them,
then develop the best one fully.

Phase 1 (Breadth): spawn N subagents, each generating a different approach.
Phase 2 (Score):   a scorer agent evaluates the candidates.
Phase 3 (Depth):   develop the winning approach into a complete solution.

Uses polycode's SubagentPool for parallel Phase 1 execution.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field

import litellm

from polycode.agent.subagents import SubagentPool
from polycode.config.settings import Settings

log = logging.getLogger(__name__)


_APPROACH_PROMPT = """\
Generate approach {n} of {total} for solving this problem. Be distinct from
other approaches — use a different algorithm, different data structure, or
different architecture. Describe your approach in 3–5 sentences. Do NOT
write full code yet — just the approach, its key advantages, and its main trade-off.

Problem: {problem}

Return only your approach description. Label it "Approach {n}:".
"""

_SCORER_PROMPT = """\
You are evaluating candidate approaches for solving a software engineering problem.
Score each approach from 1–10 on:
  - Correctness: will it actually solve the problem?
  - Simplicity: is the implementation reasonably straightforward?
  - Robustness: does it handle edge cases well?
  - Performance: is it reasonably efficient?

Problem: {problem}

Candidates:
{candidates}

Return ONLY this JSON:
{{"scores": [{{"approach": 1, "score": 8.5, "reasoning": "..."}}, ...]}}
"""

_DEVELOP_PROMPT = """\
Develop this approach into a complete, production-quality implementation.

Problem: {problem}

Chosen approach: {approach}

Now write the full implementation with:
  - Complete code (no pseudocode, no "...")
  - Docstrings and type hints
  - Error handling
  - A brief explanation of non-obvious design choices
"""


@dataclass
class ThoughtBranch:
    approach_num: int
    description: str
    score: float = 0.0
    reasoning: str = ""
    full_solution: str = ""


async def tree_of_thought(
    problem: str,
    pool: SubagentPool,
    settings: Settings,
    num_branches: int = 3,
) -> tuple[str, list[ThoughtBranch]]:
    """
    Run Tree of Thought on `problem`.

    Returns (best_solution, all_branches_with_scores).
    """
    # ── Phase 1: Generate N approaches in parallel ────────────────────────────
    log.info("ToT Phase 1: spawning %d approach-generation subagents", num_branches)

    agent_ids = []
    for i in range(1, num_branches + 1):
        task = _APPROACH_PROMPT.format(n=i, total=num_branches, problem=problem)
        agent_id = pool.spawn(description=task, model_name="claude-haiku")
        agent_ids.append(agent_id)

    # Collect all approach descriptions in parallel (wait for all)
    approaches = await asyncio.gather(
        *[pool.wait(aid, timeout=60) for aid in agent_ids]
    )

    branches = [
        ThoughtBranch(approach_num=i + 1, description=desc)
        for i, desc in enumerate(approaches)
        if not desc.startswith("[error") and not desc.startswith("[timeout")
    ]

    if not branches:
        # All approaches failed — fall back to direct answer
        return f"[ToT failed — could not generate approaches for: {problem}]", []

    # ── Phase 2: Score the approaches ─────────────────────────────────────────
    log.info("ToT Phase 2: scoring %d approaches", len(branches))

    candidates_text = "\n\n".join(
        f"Approach {b.approach_num}:\n{b.description}" for b in branches
    )
    scorer_prompt = _SCORER_PROMPT.format(
        problem=problem, candidates=candidates_text
    )

    scores = await _score_approaches(scorer_prompt, settings)

    # Apply scores to branches
    for score_entry in scores:
        idx = score_entry.get("approach", 0) - 1
        if 0 <= idx < len(branches):
            branches[idx].score = score_entry.get("score", 0.0)
            branches[idx].reasoning = score_entry.get("reasoning", "")

    # Sort by score descending
    branches.sort(key=lambda b: b.score, reverse=True)
    winner = branches[0]

    log.info(
        "ToT winner: Approach %d (score %.1f): %s",
        winner.approach_num, winner.score, winner.description[:60]
    )

    # ── Phase 3: Develop the winning approach fully ────────────────────────────
    log.info("ToT Phase 3: developing winning approach %d", winner.approach_num)

    develop_task = _DEVELOP_PROMPT.format(
        problem=problem, approach=winner.description
    )
    develop_id = pool.spawn(description=develop_task)
    full_solution = await pool.wait(develop_id, timeout=180)

    winner.full_solution = full_solution

    # Format output: show the winner plus a summary of alternatives
    output_parts = [full_solution, "\n\n---\n**Approaches considered:**\n"]
    for b in branches:
        marker = "✓ (chosen)" if b.approach_num == winner.approach_num else "✗"
        output_parts.append(
            f"  {marker} Approach {b.approach_num} (score {b.score:.1f}): "
            f"{b.description[:100]}..."
        )

    return "\n".join(output_parts), branches


async def _score_approaches(scorer_prompt: str, settings: Settings) -> list[dict]:
    """Call the scorer model and parse the JSON scores."""
    model_name = settings.routing.summarizer_model
    model_def = settings.get_model(model_name)
    if not model_def:
        return []

    try:
        resp = await litellm.acompletion(
            model=model_def.model,
            messages=[{"role": "user", "content": scorer_prompt}],
            max_tokens=512,
            temperature=0.0,
            timeout=20,
        )
        raw = (resp.choices[0].message.content or "").strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
            return data.get("scores", [])
    except Exception as exc:
        log.warning("ToT scorer failed: %s", exc)
    return []
```

**How to invoke ToT from the orchestrator**: the simplest integration is a `/tot` command in `commands.py`:

```python
async def _cmd_tot(args: list[str], state: REPLState) -> None:
    """
    /tot <problem description>
    Run Tree of Thought on the given problem.
    """
    if not args:
        display.console.print("[warn]Usage: /tot <problem description>[/warn]")
        return

    problem = " ".join(args)
    display.console.print(
        f"[dim]Running Tree of Thought with 3 branches for: {problem[:80]}…[/dim]"
    )

    from polycode.agent.tree_of_thought import tree_of_thought
    from polycode.config.settings import get_settings

    solution, branches = await tree_of_thought(
        problem=problem,
        pool=state.subagent_pool,
        settings=get_settings(),
        num_branches=3,
    )

    display.console.print(solution)
    display.console.print(
        f"\n[dim]ToT complete: {len(branches)} approaches explored.[/dim]"
    )
```

**Token cost of ToT**:

```
3 approach-generation agents:  3 × ~500 tokens × $0.25/MTok = ~$0.0004
1 scorer call:                  1 × ~800 tokens × $0.25/MTok = ~$0.0002
1 full-development agent:       1 × ~3,000 tokens × $3.00/MTok = ~$0.009
Total:                          ~$0.0096

vs. single direct call:         1 × ~3,000 tokens × $3.00/MTok = ~$0.009
```

Tree of Thought for a complex problem costs roughly the same as a single Sonnet call — because the approach-generation and scoring steps use Haiku, and the development step is the same quality regardless. You get the benefit of explored alternatives for essentially no extra cost.

---

## Phase 5 — Pattern 4: Mixture of Agents

The most powerful pattern — and the one that polycode's routing infrastructure is most directly designed to support.

The idea: instead of one model doing everything, decompose the problem into sub-problems, send each to the model best suited for it, then combine the results.

Think of it like a law firm. The senior partner (coordinator) receives the client's brief. They break it into tasks: research goes to the junior associate who's fast at document review, the financial analysis goes to the accountant, the technical questions go to the expert witness. The senior partner synthesises everything into the final brief.

In polycode terms:

```
User → [Coordinator Agent]
           ├── sub-problem 1 (code) → [Sonnet subagent]
           ├── sub-problem 2 (math) → [DeepSeek-R1 subagent]
           ├── sub-problem 3 (docs) → [Haiku subagent]
           └── sub-problem 4 (web research) → [Gemini-Flash subagent]
                    ↓ all complete
              [Aggregator Agent] → combines results → User
```

Here's the implementation:

```python
# src/polycode/agent/mixture.py
"""
Mixture of Agents (MoA) — decompose, delegate to specialists, aggregate.

Phase 1 (Decompose): the coordinator LLM breaks the problem into sub-tasks.
Phase 2 (Delegate):  each sub-task is dispatched to the specialist model.
Phase 3 (Aggregate): results are combined into a coherent final answer.

Model specialisation mapping (overridable via settings):
  code_generation, debugging, refactoring → claude-sonnet
  math, algorithms, reasoning             → deepseek-r1
  documentation, explanation, quick       → claude-haiku
  long_context, web                       → gemini-flash
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field

import litellm

from polycode.agent.subagents import SubagentPool
from polycode.config.settings import Settings

log = logging.getLogger(__name__)


# Maps task categories to preferred model names (from models.yaml)
_SPECIALIST_MAP: dict[str, str] = {
    "code":        "claude-sonnet",
    "math":        "deepseek-r1",
    "reasoning":   "deepseek-r1",
    "docs":        "claude-haiku",
    "explanation": "claude-haiku",
    "web":         "gemini-flash",
    "long_context":"gemini-flash",
}


_DECOMPOSE_PROMPT = """\
You are a task coordinator. Break the following user request into independent
sub-tasks that can be solved in parallel by different specialist agents.

Rules:
  - Maximum 4 sub-tasks. If the problem is simple, use 1–2.
  - Each sub-task must be fully self-contained (no dependency on other sub-tasks).
  - Assign each a specialist type: code | math | docs | explanation | web | reasoning
  - If the task is not decomposable, return a single sub-task.

User request: {request}

Return ONLY this JSON:
{{
  "subtasks": [
    {{
      "id": 1,
      "specialist": "code",
      "task": "full, self-contained description of what this specialist should do"
    }}
  ]
}}
"""

_AGGREGATE_PROMPT = """\
You are a technical writer synthesising the outputs of multiple specialist agents
into one coherent, well-structured answer for the user.

Original user request: {request}

Specialist outputs:
{outputs}

Produce a single, well-organised answer that:
  1. Directly answers the user's request.
  2. Integrates all relevant information from the specialist outputs.
  3. Resolves any contradictions between specialists (prefer the more specific answer).
  4. Uses clear sections and code blocks where appropriate.
  5. Does NOT mention the internal specialist architecture to the user.
"""


@dataclass
class SubTask:
    id: int
    specialist: str       # code | math | docs | explanation | web | reasoning
    task: str
    model_name: str = ""  # filled in after specialist lookup
    agent_id: str = ""    # filled in after spawning
    result: str = ""


async def mixture_of_agents(
    user_request: str,
    pool: SubagentPool,
    settings: Settings,
) -> str:
    """
    Run Mixture of Agents on `user_request`.

    Returns the aggregated final answer.
    """
    # ── Phase 1: Decompose the problem ────────────────────────────────────────
    subtasks = await _decompose(user_request, settings)
    if not subtasks:
        return f"[MoA failed — could not decompose: {user_request[:80]}]"

    log.info("MoA: decomposed into %d sub-tasks", len(subtasks))

    # ── Phase 2: Dispatch to specialists in parallel ──────────────────────────
    for st in subtasks:
        model_name = _SPECIALIST_MAP.get(st.specialist, "claude-haiku")
        # Verify the model exists in settings; fallback to default
        if settings.get_model(model_name) is None:
            model_name = ""   # pool.spawn will use the default model
        st.model_name = model_name

    # Spawn all sub-agents simultaneously (fire-and-forget)
    for st in subtasks:
        st.agent_id = pool.spawn(
            description=st.task,
            model_name=st.model_name,
        )

    # Collect all results in parallel
    results = await asyncio.gather(
        *[pool.wait(st.agent_id, timeout=120) for st in subtasks]
    )
    for st, result in zip(subtasks, results):
        st.result = result

    log.info("MoA: all %d specialists completed", len(subtasks))

    # ── Phase 3: Aggregate ────────────────────────────────────────────────────
    outputs_text = "\n\n".join(
        f"--- Specialist {st.id} ({st.specialist}) ---\n{st.result}"
        for st in subtasks
    )

    aggregated = await _aggregate(user_request, outputs_text, settings)
    return aggregated


async def _decompose(user_request: str, settings: Settings) -> list[SubTask]:
    """Ask a cheap model to break the request into sub-tasks."""
    model_def = settings.get_model(settings.routing.router_model)
    if not model_def:
        # Single sub-task fallback — no decomposition
        return [SubTask(id=1, specialist="code", task=user_request)]

    prompt = _DECOMPOSE_PROMPT.format(request=user_request)
    try:
        resp = await litellm.acompletion(
            model=model_def.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
            timeout=15,
        )
        raw = (resp.choices[0].message.content or "").strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
            return [
                SubTask(
                    id=st["id"],
                    specialist=st.get("specialist", "code"),
                    task=st["task"],
                )
                for st in data.get("subtasks", [])
            ]
    except Exception as exc:
        log.warning("MoA decomposition failed: %s", exc)

    return [SubTask(id=1, specialist="code", task=user_request)]


async def _aggregate(
    user_request: str,
    outputs_text: str,
    settings: Settings,
) -> str:
    """Use the main model to synthesise specialist outputs."""
    model_def = settings.default_model_def()
    if not model_def:
        return outputs_text   # no aggregator — return raw outputs

    prompt = _AGGREGATE_PROMPT.format(
        request=user_request, outputs=outputs_text
    )
    try:
        resp = await litellm.acompletion(
            model=model_def.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.2,
            timeout=60,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        log.warning("MoA aggregation failed: %s", exc)
        return outputs_text
```

**The connection to polycode's existing routing infrastructure**:

Notice that `_SPECIALIST_MAP` uses the exact same model names as `models.yaml`. The MoA pattern is not a new routing system — it's the existing routing system applied at sub-problem granularity instead of request granularity. The router already knows that DeepSeek-R1 is best for math and algorithms, that Gemini-Flash handles long context, that Haiku is fast and cheap for documentation. MoA just uses those preferences for individual pieces of a decomposed problem.

---

## Phase 6 — When to Use Which Pattern

Now that you have four patterns, you need to know when to reach for each one. The wrong pattern at the wrong time makes your agent slower and more expensive without improving quality.

```
┌────────────────────────────────────────────────────────────────────┐
│              PATTERN SELECTION DECISION TREE                       │
│                                                                    │
│  1. Is the answer verifiable against a rubric?                     │
│     YES → Can you afford two model calls?                          │
│            YES, high stakes (code gen, debugging) → CRITIC         │
│            YES, medium stakes (explanation) → SELF-REFLECTION      │
│            NO  → skip review, use single ReAct                     │
│     NO  → proceed to question 2                                    │
│                                                                    │
│  2. Are there genuinely multiple valid approaches?                 │
│     YES → Is the development cost worth exploration?               │
│            YES (complex feature, architecture) → TREE OF THOUGHT   │
│            NO  (simple fix, one-liner) → single ReAct              │
│     NO  → proceed to question 3                                    │
│                                                                    │
│  3. Does the problem have identifiably distinct sub-problems?      │
│     YES → Do different sub-problems benefit from different models? │
│            YES (mixed: code + math + docs) → MIXTURE OF AGENTS     │
│            NO  (all the same type) → parallel subagents            │
│     NO  → single ReAct loop                                        │
└────────────────────────────────────────────────────────────────────┘
```

**Quick reference**:

| Pattern | Best for | Latency overhead | Cost overhead |
|---|---|---|---|
| Single ReAct | Most tasks | 0 | 0 |
| Self-Reflection | Explanations, documentation | +1–2s | +1 same-model call |
| Critic | Code generation, debugging | +0.5–1s | +1 Haiku call |
| Tree of Thought | Architecture, algorithm selection | +5–15s | ~same (Haiku branches) |
| Mixture of Agents | Multi-domain complex problems | +3–10s | varies by specialist |

The most common mistake beginners make: applying ToT or MoA to simple tasks. A user asking "what does this function do?" does not benefit from three parallel approaches and an aggregation pass. Match the pattern complexity to the problem complexity.

---

## Phase 7 — Composing Patterns

The real power appears when you compose patterns. The Critic can review the output of Tree of Thought. Self-Reflection can review the output of a Mixture of Agents run. Here's a combined pipeline that shows how they nest:

```python
# src/polycode/agent/pipeline.py
"""
Pipeline: route the request to the right pattern combination.

Simple tasks   → single ReAct
Medium tasks   → ReAct + Self-Reflection
Complex tasks  → Tree of Thought + Critic
Multi-domain   → Mixture of Agents + Critic
"""

from __future__ import annotations

from polycode.agent.actor_critic import run_with_critic
from polycode.agent.mixture import mixture_of_agents
from polycode.agent.self_reflect import run_with_reflection
from polycode.agent.tree_of_thought import tree_of_thought
from polycode.agent.orchestrator import Orchestrator
from polycode.agent.router import RoutingDecision
from polycode.agent.subagents import SubagentPool
from polycode.config.settings import Settings


async def run_pipeline(
    user_message: str,
    messages: list,
    decision: RoutingDecision,
    orchestrator: Orchestrator,
    pool: SubagentPool,
    settings: Settings,
    pipeline_mode: str = "auto",
) -> tuple[str, list]:
    """
    Select and run the appropriate pattern pipeline.

    pipeline_mode:
      "auto"    — decide based on task_type and complexity
      "react"   — plain ReAct (fastest)
      "reflect" — ReAct + self-reflection
      "critic"  — ReAct + Critic review
      "tot"     — Tree of Thought
      "moa"     — Mixture of Agents
    """
    if pipeline_mode == "auto":
        pipeline_mode = _select_pipeline(decision)

    if pipeline_mode == "reflect":
        answer, messages = await run_with_reflection(
            user_message=user_message,
            messages=messages,
            decision=decision,
            orchestrator=orchestrator,
        )
        return answer, messages

    if pipeline_mode == "critic":
        answer, messages, _ = await run_with_critic(
            user_message=user_message,
            messages=messages,
            decision=decision,
            orchestrator=orchestrator,
            settings=settings,
        )
        return answer, messages

    if pipeline_mode == "tot":
        answer, _ = await tree_of_thought(
            problem=user_message,
            pool=pool,
            settings=settings,
        )
        # Run Critic on the ToT output too
        from polycode.agent.critic import critique
        verdict = await critique(
            user_request=user_message,
            actor_answer=answer,
            rubric="The implementation is complete, correct, and well-explained.",
            settings=settings,
        )
        if verdict.verdict == "fail":
            answer += f"\n\n*Critic note: {verdict.feedback}*"
        return answer, messages

    if pipeline_mode == "moa":
        answer = await mixture_of_agents(
            user_request=user_message,
            pool=pool,
            settings=settings,
        )
        return answer, messages

    # Default: plain ReAct
    answer, messages = await orchestrator.run(
        user_message=user_message,
        messages=messages,
        decision=decision,
    )
    return answer, messages


def _select_pipeline(decision: RoutingDecision) -> str:
    """Choose a pipeline based on the routing decision."""
    # Multi-domain problems → MoA
    if decision.task_type in ("architecture", "system_design") and decision.complexity == "high":
        return "moa"

    # Complex code tasks → ToT (explore alternatives)
    if decision.task_type in ("code_generation", "refactoring") and decision.complexity == "high":
        return "tot"

    # Straightforward code/debugging → Critic (catch errors before user sees them)
    if decision.task_type in ("code_generation", "debugging", "refactoring"):
        return "critic"

    # Explanations and documentation → self-reflection (cheap review)
    if decision.task_type in ("explanation", "documentation"):
        return "reflect"

    # Everything else (quick_response, math, etc.) → plain ReAct
    return "react"
```

Notice how `_select_pipeline` maps exactly to the decision tree in Phase 6. The pipeline selector is essentially the decision tree encoded as code, driven by the same `task_type` and `complexity` fields the Router Agent already produces. You get advanced patterns for free, triggered automatically — no user intervention needed.

---

## Phase 8 — Building the Patterns Into polycode

All four patterns are additive — none of them modify the core orchestrator, router, or tool registry. They wrap around the existing system. Here's a summary of the files to add and the one file to modify:

**New files** (create these):
```
src/polycode/agent/critic.py           ← CriticVerdict, critique()
src/polycode/agent/actor_critic.py     ← run_with_critic()
src/polycode/agent/self_reflect.py     ← run_with_reflection()
src/polycode/agent/tree_of_thought.py  ← ThoughtBranch, tree_of_thought()
src/polycode/agent/mixture.py          ← SubTask, mixture_of_agents()
src/polycode/agent/pipeline.py         ← run_pipeline(), _select_pipeline()
```

**Modified file** (`repl.py`):

Replace the `orchestrator.run()` call in `_process_turn` with `run_pipeline()`:

```python
# repl.py — inside _process_turn()
from polycode.agent.pipeline import run_pipeline

# Was:
_, state.messages = await orchestrator.run(
    user_message=user_message,
    messages=state.messages,
    decision=decision,
    plan_mode=state.plan_mode,
)

# Now:
_, state.messages = await run_pipeline(
    user_message=user_message,
    messages=state.messages,
    decision=decision,
    orchestrator=orchestrator,
    pool=state.subagent_pool,
    settings=settings,
    pipeline_mode=state.pipeline_mode,  # "auto" by default; set by /pipeline command
)
```

Add a `/pipeline` command to `commands.py`:

```python
async def _cmd_pipeline(args: list[str], state: REPLState) -> None:
    """
    /pipeline [auto|react|reflect|critic|tot|moa]
    Select or display the current pipeline mode.
    """
    valid = {"auto", "react", "reflect", "critic", "tot", "moa"}
    if not args:
        display.console.print(
            f"[info]Current pipeline: {state.pipeline_mode}[/info]\n"
            "[dim]Options: auto | react | reflect | critic | tot | moa[/dim]"
        )
        return

    mode = args[0].lower()
    if mode not in valid:
        display.console.print(
            f"[error]Unknown pipeline mode: {mode}[/error]\n"
            f"[dim]Valid: {', '.join(sorted(valid))}[/dim]"
        )
        return

    state.pipeline_mode = mode
    display.console.print(f"[success]Pipeline mode: {mode}[/success]")
```

Add `pipeline_mode: str = "auto"` to `REPLState` in `commands.py`.

---

## Phase 9 — Testing the Patterns

Each pattern has specific failure modes. Here's how to test them:

**Critic tests** — the Critic must catch real errors without being too aggressive:

```python
# tests/integration/test_critic.py
import pytest
from polycode.agent.critic import CriticVerdict, _parse_verdict

def test_parse_verdict_pass():
    raw = '{"verdict": "pass", "score": 0.9, "issues": [], "feedback": ""}'
    v = _parse_verdict(raw, threshold=0.75)
    assert v.verdict == "pass"
    assert v.score == 0.9

def test_parse_verdict_threshold_override():
    # Score is below threshold but model said "pass" — should be overridden
    raw = '{"verdict": "pass", "score": 0.6, "issues": ["incomplete"], "feedback": "Add error handling"}'
    v = _parse_verdict(raw, threshold=0.75)
    assert v.verdict == "revision_needed"  # threshold override
    assert v.score == 0.6

def test_parse_verdict_malformed_json():
    # Malformed output — should default to pass (fail safe)
    v = _parse_verdict("I think this looks good", threshold=0.75)
    assert v.verdict == "pass"
    assert v.score == 1.0

def test_parse_verdict_with_markdown_fence():
    raw = '```json\n{"verdict": "fail", "score": 0.3, "issues": ["wrong"], "feedback": "..."}\n```'
    v = _parse_verdict(raw, threshold=0.75)
    assert v.verdict == "fail"
```

**Tree of Thought tests** — branches should be generated and scored independently:

```python
# tests/unit/test_tree_of_thought.py
from polycode.agent.tree_of_thought import ThoughtBranch

def test_branch_sorting():
    branches = [
        ThoughtBranch(approach_num=1, description="A", score=6.0),
        ThoughtBranch(approach_num=2, description="B", score=9.0),
        ThoughtBranch(approach_num=3, description="C", score=7.5),
    ]
    branches.sort(key=lambda b: b.score, reverse=True)
    assert branches[0].approach_num == 2    # highest score wins
    assert branches[1].approach_num == 3
    assert branches[2].approach_num == 1
```

**Mixture of Agents tests** — decomposition must handle edge cases:

```python
# tests/unit/test_mixture.py
import pytest
from polycode.agent.mixture import SubTask, _decompose
from unittest.mock import AsyncMock, patch

@pytest.mark.asyncio
async def test_decompose_fallback_on_failure(settings):
    # If decompose LLM call fails, we should get a single sub-task fallback
    with patch("litellm.acompletion", side_effect=Exception("network error")):
        subtasks = await _decompose("fix the auth bug", settings)
    assert len(subtasks) == 1
    assert subtasks[0].task == "fix the auth bug"

@pytest.mark.asyncio
async def test_decompose_single_task_no_split(settings):
    # A simple problem should not be force-decomposed
    good_response = '{"subtasks": [{"id": 1, "specialist": "code", "task": "fix auth"}]}'
    mock_resp = AsyncMock()
    mock_resp.choices[0].message.content = good_response
    with patch("litellm.acompletion", return_value=mock_resp):
        subtasks = await _decompose("fix auth", settings)
    assert len(subtasks) == 1
```

**Pipeline selection tests** — the selector must use the correct pattern for each task type:

```python
# tests/unit/test_pipeline.py
from polycode.agent.pipeline import _select_pipeline
from polycode.agent.router import RoutingDecision

def _make_decision(task_type, complexity="medium"):
    return RoutingDecision(
        model_name="claude-sonnet", model_id="claude-sonnet-4-6",
        task_type=task_type, complexity=complexity,
        tools=[], strategy="direct", reasoning="test",
    )

def test_quick_response_uses_react():
    assert _select_pipeline(_make_decision("quick_response")) == "react"

def test_explanation_uses_reflect():
    assert _select_pipeline(_make_decision("explanation")) == "reflect"

def test_code_generation_uses_critic():
    assert _select_pipeline(_make_decision("code_generation")) == "critic"

def test_high_complexity_code_uses_tot():
    assert _select_pipeline(_make_decision("code_generation", "high")) == "tot"

def test_high_complexity_architecture_uses_moa():
    assert _select_pipeline(_make_decision("architecture", "high")) == "moa"
```

---

## Summary

You've learned four patterns that transform polycode from a single-loop agent into a system that can verify its own work, explore multiple approaches, and leverage specialist models for different sub-problems.

The key insight across all four patterns is **composition over replacement**. None of these patterns replace the Orchestrator. They wrap around it, inject new calls before or after, or run multiple instances in parallel. The core `Orchestrator.run()` method is unchanged — it's just called differently.

```
SINGLE REACT (default)
  User → Orchestrator → answer

SELF-REFLECTION
  User → Orchestrator → answer → Orchestrator(reflect) → revised answer

ACTOR-CRITIC
  User → Orchestrator → answer → Critic(haiku) → verdict
                          ↑___ revision feedback ___↓ (if needed)

TREE OF THOUGHT
  User → [Haiku×3 branches] → Scorer(haiku) → Orchestrator(winner) → answer + Critic

MIXTURE OF AGENTS
  User → Decomposer(haiku) → [Specialist×N in parallel] → Aggregator(sonnet) → answer
```

Each pattern costs a different amount of latency and tokens, and each is appropriate for a different level of problem complexity. The pipeline selector maps the Router Agent's `task_type` and `complexity` to the right pattern automatically — so in daily use, you don't have to think about which pattern you're using. The system thinks about it for you.

---

*Part 14 is the capstone: Build a Code Review Agent from Scratch — applying every principle from Parts 0–13 to build a completely new agent end-to-end, from blank directory to deployed service.*
