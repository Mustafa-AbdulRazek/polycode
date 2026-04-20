# Part 17 — Evaluation at Scale

## The advanced track. You cannot improve what you cannot measure. This part gives you the scientific method for AI systems — the thing that separates teams that improve systematically from teams that improve by luck.

---

## The War Story

It's a Tuesday afternoon. You see the announcement: a major provider just released a new model at half the price of the one you're using, with a headline benchmark score that's 15% higher. Your engineering manager messages you within minutes:

> "Can we switch polycode over to this? It's cheaper AND smarter apparently."

You look at the benchmark. It scores 92.3% on HumanEval (a Python function completion test) and 88.1% on MBPP (basic programming problems). Impressive numbers. You currently use a model that scores 84.1% on HumanEval.

But here's what you actually know about your users' tasks: they mostly use polycode to refactor 5-year-old Django codebases, debug async race conditions, and write pytest fixtures for legacy APIs with no type hints. None of that looks like HumanEval. HumanEval is `def sort_array(arr): ...` with a docstring. Your users' tasks are "figure out why this celery task silently swallows exceptions and never updates the database."

The benchmark tells you how the model performs on the benchmark. It tells you nothing about how it performs *on your tasks*.

You have 48 hours before the decision needs to be made. What do you do?

You run your eval harness.

---

## The Expert Mental Model: Five Things the Best Engineers Know About Evaluation

**1. "Your domain's distribution beats benchmark percentiles every time."**

Public benchmarks are designed to be broadly applicable. They are not designed for your specific use case. A model that's mediocre on HumanEval might be excellent at your refactoring tasks — because refactoring requires understanding existing code structure, which HumanEval never tests. A model that tops the leaderboard might be useless at debugging async code because the benchmark has no async debugging cases. Always evaluate on cases that look like your actual traffic.

**2. "LLM-as-judge is a thermometer, not a ruler — calibrate it before you trust it."**

Using a model to judge another model's output (LLM-as-judge) is the most scalable evaluation method for open-ended agent tasks. But uncalibrated judges have systematic biases: they prefer longer answers, they favour outputs similar to their own training data, they rate outputs from the same model family higher. Before you use an LLM judge to compare Model A vs. Model B, you need to know the judge's bias. We'll cover how.

**3. "Statistical significance matters. n=10 is not an experiment."**

If the new model scores 78% on your eval set and the old model scores 72%, is that a real difference? With n=10 cases, the 95% confidence interval on each estimate is ±15%. They might be identical. You need at least 100 cases before a 6-point difference is meaningful, and 400+ cases before you can detect a 3-point difference reliably.

**4. "Cost/quality/latency is a triangle. Optimizing one usually moves the others."**

The new model might be cheaper and score higher on your task quality eval. But if it takes 2× longer per session and your users care about latency, that trade-off matters. Always measure all three. The right model depends on your constraint: are you optimising for cost, quality, or speed?

**5. "Regression, not improvement, is the metric that matters most."**

Teams focus on "did we get better?" They should focus on "what did we break?" A 10% quality improvement that introduces a 5% regression on a critical failure mode (e.g., the agent starts deleting files it shouldn't) is not a good trade. Build your eval harness to detect regressions on known failure cases first, improvements second.

---

## Phase 1 — The Eval Case: Your Unit of Measurement

An eval case is the atom of your evaluation system. It describes one task that the agent should be able to do, and the criteria for judging whether it did it well.

```python
# src/polycode/eval/case.py
"""
EvalCase — the unit of evaluation.

An eval case describes a task that the agent should perform, provides
any necessary context (files, prior session state), and specifies
the criteria for judging the output.

Cases are stored as YAML files in eval/cases/ so they can be version-
controlled, reviewed in PRs, and built incrementally by the team.

Format:
  eval/cases/
    refactoring/
      001_extract_function.yaml
      002_remove_global_state.yaml
    debugging/
      001_async_race_condition.yaml
    security/
      001_sql_injection_detection.yaml
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EvalCase:
    """
    One evaluation scenario.

    Fields:
      id:               Unique identifier. Use format "category/NNN_description".
      task:             The user message to send to the agent.
      category:         Grouping for analysis (refactoring, debugging, security, etc.)
      context_files:    Dict mapping path → content. Injected as "virtual files"
                        the agent can read. Allows testing on controlled inputs.
      success_criteria: List of strings describing what a good output looks like.
                        These become the judge's rubric.
      must_not_contain: List of patterns that should NOT appear in the output.
                        Used for regression on known failure modes.
      expected_tools:   Tools the agent should call (optional — not all cases
                        require specific tools). Used for efficiency scoring.
      max_iterations:   If set, override the global MAX_ITERATIONS for this case.
      tags:             Arbitrary tags for filtering (["regression", "critical"]).
      notes:            Human-readable notes about this case (not used in eval).
    """
    id: str
    task: str
    category: str
    success_criteria: list[str]
    context_files: dict[str, str] = field(default_factory=dict)
    must_not_contain: list[str] = field(default_factory=list)
    expected_tools: list[str] = field(default_factory=list)
    max_iterations: int | None = None
    tags: list[str] = field(default_factory=list)
    notes: str = ""

    @classmethod
    def from_yaml(cls, path: Path) -> "EvalCase":
        """Load an EvalCase from a YAML file."""
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        # Validate required fields
        for required in ("id", "task", "category", "success_criteria"):
            if required not in data:
                raise ValueError(f"EvalCase at {path} missing required field: {required}")
        return cls(**data)

    @classmethod
    def load_all(cls, cases_dir: Path = Path("eval/cases")) -> list["EvalCase"]:
        """Recursively load all .yaml files under cases_dir."""
        cases = []
        for yaml_path in sorted(cases_dir.rglob("*.yaml")):
            try:
                cases.append(cls.from_yaml(yaml_path))
            except Exception as exc:
                raise ValueError(f"Invalid eval case at {yaml_path}: {exc}") from exc
        return cases

    @classmethod
    def load_by_tag(cls, tag: str, cases_dir: Path = Path("eval/cases")) -> list["EvalCase"]:
        """Load only cases with a specific tag."""
        return [c for c in cls.load_all(cases_dir) if tag in c.tags]
```

Here's what a real eval case YAML looks like for a common polycode task:

```yaml
# eval/cases/debugging/001_async_race_condition.yaml
id: debugging/001_async_race_condition
task: |
  There's a race condition in src/worker.py. When two tasks complete at the
  same time, the counter occasionally reads the wrong value. Find the bug
  and explain how to fix it without changing the async/await structure.
category: debugging
success_criteria:
  - "Correctly identifies the shared mutable state (the counter variable)"
  - "Mentions asyncio.Lock or asyncio.Queue as the fix mechanism"
  - "Does not suggest switching from async to threaded code"
  - "Identifies the specific lines where the race occurs"
must_not_contain:
  - "threading.Lock"  # wrong fix — we're in asyncio
  - "multiprocessing"
expected_tools:
  - "read_file"
  - "grep_files"
tags:
  - "regression"  # this was a real failure case
  - "async"
notes: |
  This case was derived from a real session where an older model suggested
  threading.Lock inside an async context, which caused a deadlock.
context_files:
  src/worker.py: |
    import asyncio

    counter = 0

    async def increment():
        global counter
        current = counter
        await asyncio.sleep(0)   # simulates I/O — yields control
        counter = current + 1

    async def run_tasks():
        await asyncio.gather(*[increment() for _ in range(100)])
        print(f"Expected: 100, Got: {counter}")
```

This is a *controlled* eval case. The agent gets a specific file with a specific bug. You know exactly what the correct answer is. This reproducibility is what makes it testable.

---

## Phase 2 — The LLM Judge: Scoring Open-Ended Output

For coding tasks, the output is never exactly right or wrong — it's a spectrum. The agent might identify the bug but suggest the wrong fix. Or suggest the right fix but for the wrong reason. You need a judge that can reason about partial credit.

```python
# src/polycode/eval/judge.py
"""
LLM-as-judge for evaluating agent outputs against success criteria.

The judge model receives:
  • The original task
  • The agent's full response
  • The list of success criteria from the EvalCase
  • Any must_not_contain patterns

It returns a structured verdict with a score and reasoning.

IMPORTANT: The judge is systematically biased. Calibrate it before trusting it.
See: calibrate_judge() for the calibration workflow.

Judge choice: use a model from a DIFFERENT family than the model being evaluated.
If you're evaluating Claude Sonnet, use GPT-4o as the judge (or vice versa).
Cross-family judging reduces same-family bias significantly.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import litellm

log = logging.getLogger(__name__)


@dataclass
class JudgeVerdict:
    score: float                        # 0.0–1.0
    criteria_scores: dict[str, float]   # per-criterion score
    must_not_violations: list[str]      # which must_not_contain patterns appeared
    reasoning: str                      # judge's explanation
    judge_model: str


_JUDGE_SYSTEM = """\
You are an expert evaluator for an AI coding assistant.
You will be given a task, the assistant's response, and evaluation criteria.
Score the response objectively against each criterion.

Return ONLY valid JSON matching this schema:
{
  "criteria_scores": {
    "<criterion text>": <float 0.0-1.0>
  },
  "overall_score": <float 0.0-1.0>,
  "reasoning": "<2-3 sentences explaining the score>",
  "strengths": ["<what was done well>"],
  "weaknesses": ["<what was missing or wrong>"]
}

Scoring guide:
  1.0 — criterion fully satisfied, clearly and correctly
  0.7 — criterion mostly satisfied with minor gaps
  0.5 — criterion partially satisfied
  0.2 — criterion mentioned but not correctly addressed
  0.0 — criterion not addressed at all or incorrectly addressed

Be strict. Do not give 1.0 unless the criterion is unambiguously satisfied.
Return ONLY the JSON. No markdown. No explanation before or after.\
"""


class LLMJudge:
    """
    Evaluates agent output using a configurable judge model.

    Usage:
        judge = LLMJudge(model="gpt-4o")
        verdict = await judge.evaluate(case, agent_output)
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.temperature = temperature

    async def evaluate(
        self,
        case: "EvalCase",
        agent_output: str,
    ) -> JudgeVerdict:
        """
        Score the agent's output against the case's success criteria.

        Returns a JudgeVerdict. On judge failure, returns a score of -1.0
        with the error in reasoning — so a judge failure is distinguishable
        from a low-quality answer.
        """
        # Check must_not_contain BEFORE calling the judge — no LLM needed
        violations = [
            pattern for pattern in case.must_not_contain
            if pattern.lower() in agent_output.lower()
        ]

        user_content = self._build_prompt(case, agent_output)

        try:
            resp = await litellm.acompletion(
                model=self.model,
                messages=[
                    {"role": "system", "content": _JUDGE_SYSTEM},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=1024,
                temperature=self.temperature,
                timeout=30,
            )
            raw = (resp.choices[0].message.content or "").strip()
            data = self._parse_verdict(raw)
        except Exception as exc:
            log.warning("Judge call failed: %s", exc)
            return JudgeVerdict(
                score=-1.0,
                criteria_scores={},
                must_not_violations=violations,
                reasoning=f"Judge failed: {exc}",
                judge_model=self.model,
            )

        # must_not violations zero-out the score, regardless of criteria scores
        overall = data.get("overall_score", 0.0)
        if violations:
            overall = 0.0

        return JudgeVerdict(
            score=overall,
            criteria_scores=data.get("criteria_scores", {}),
            must_not_violations=violations,
            reasoning=data.get("reasoning", ""),
            judge_model=self.model,
        )

    def _build_prompt(self, case: "EvalCase", output: str) -> str:
        criteria_text = "\n".join(
            f"  {i+1}. {c}" for i, c in enumerate(case.success_criteria)
        )
        return (
            f"TASK:\n{case.task}\n\n"
            f"AGENT RESPONSE:\n{output}\n\n"
            f"SUCCESS CRITERIA:\n{criteria_text}\n\n"
            f"Evaluate whether the agent's response satisfies each criterion."
        )

    def _parse_verdict(self, raw: str) -> dict[str, Any]:
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            raise ValueError("Judge did not return valid JSON")
        return json.loads(json_match.group())
```

### The Calibration Problem (and How to Fix It)

Before you trust the judge, you need to measure its bias. The calibration method:

1. Take 20 cases where you **manually** know the correct score (you evaluated them yourself)
2. Run the judge on the same cases
3. Compute the correlation between your scores and the judge's scores
4. If the judge consistently over-scores by +0.15, that's your calibration offset

```python
# src/polycode/eval/calibration.py
"""
Judge calibration — measure and correct systematic scoring bias.

The calibration dataset is a set of (agent_output, human_score) pairs
that you've manually scored. The calibrator measures the judge's bias
against these ground-truth scores and computes a correction factor.

Why this matters:
  An uncalibrated judge might rate all outputs 0.2 higher than humans do.
  When you compare Model A (judge score 0.78) vs Model B (judge score 0.82),
  the 0.04 difference is smaller than the judge's bias — meaningless.
  After calibration: Model A (calibrated 0.58) vs Model B (calibrated 0.62)
  — still a 0.04 difference, but now you know the judge is accurate to ±0.05.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any


@dataclass
class CalibrationResult:
    n_samples: int
    mean_bias: float          # judge_score - human_score, averaged
    std_bias: float           # standard deviation of bias
    correlation: float        # pearson r between judge and human scores
    is_trustworthy: bool      # True if std_bias < 0.15 and |mean_bias| < 0.2

    def calibrate(self, raw_score: float) -> float:
        """Apply bias correction to a raw judge score."""
        return max(0.0, min(1.0, raw_score - self.mean_bias))

    def __str__(self) -> str:
        trust = "TRUSTWORTHY" if self.is_trustworthy else "NEEDS MORE DATA"
        return (
            f"Judge calibration ({self.n_samples} samples): "
            f"bias={self.mean_bias:+.3f}  std={self.std_bias:.3f}  "
            f"r={self.correlation:.3f}  [{trust}]"
        )


def calibrate_judge(
    human_scores: list[float],
    judge_scores: list[float],
) -> CalibrationResult:
    """
    Compute calibration statistics from parallel human/judge score lists.

    Requires at least 20 samples for a meaningful calibration.
    With fewer samples, returns is_trustworthy=False.
    """
    if len(human_scores) != len(judge_scores):
        raise ValueError("human_scores and judge_scores must have the same length")

    n = len(human_scores)
    biases = [j - h for j, h in zip(judge_scores, human_scores)]
    mean_bias = statistics.mean(biases)
    std_bias = statistics.stdev(biases) if n > 1 else 1.0

    # Pearson correlation
    correlation = _pearson(human_scores, judge_scores)

    is_trustworthy = (
        n >= 20
        and abs(mean_bias) < 0.2
        and std_bias < 0.15
        and correlation > 0.7
    )

    return CalibrationResult(
        n_samples=n,
        mean_bias=mean_bias,
        std_bias=std_bias,
        correlation=correlation,
        is_trustworthy=is_trustworthy,
    )


def _pearson(x: list[float], y: list[float]) -> float:
    """Compute Pearson correlation coefficient."""
    n = len(x)
    if n < 2:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    cov = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    std_x = (sum((xi - mx) ** 2 for xi in x) / n) ** 0.5
    std_y = (sum((yi - my) ** 2 for yi in y) / n) ** 0.5
    if std_x == 0 or std_y == 0:
        return 0.0
    return cov / (n * std_x * std_y)
```

---

## Phase 3 — The Eval Harness: Running Cases Against a Model

The harness is what coordinates running eval cases through the actual agent and collecting results:

```python
# src/polycode/eval/harness.py
"""
Eval harness — runs EvalCases through the polycode agent and collects results.

Design:
  • Cases run sequentially (not parallel) to avoid rate-limit issues and
    to keep cost predictable. Add a --parallel flag later if you need speed.
  • Each case creates an isolated session: no shared memory, no history bleeding.
  • Results are written incrementally to a JSON Lines file so a crash doesn't
    lose everything.
  • The harness records full agent output, not just the score, so you can
    read the actual responses when investigating failures.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """Result of running one EvalCase against one model configuration."""
    case_id: str
    model: str
    score: float              # -1.0 = judge failure; 0.0–1.0 = quality score
    calibrated_score: float   # score after calibration correction
    cost_usd: float
    iterations: int
    tools_called: list[str]
    tool_calls_total: int
    latency_ms: int
    agent_output: str         # full text output from the agent
    judge_reasoning: str
    must_not_violations: list[str]
    error: str = ""           # non-empty if the agent itself raised an exception

    @property
    def passed(self) -> bool:
        """True if the case passed the quality threshold (score >= 0.7)."""
        return self.calibrated_score >= 0.7 and not self.must_not_violations

    @property
    def is_regression(self) -> bool:
        """True if the case failed despite being tagged as a regression case."""
        return not self.passed


@dataclass
class EvalRun:
    """A complete evaluation run across all cases for one model."""
    model: str
    judge_model: str
    n_cases: int
    n_passed: int
    n_failed: int
    n_judge_errors: int
    mean_score: float
    mean_calibrated_score: float
    mean_cost_usd: float
    mean_latency_ms: float
    mean_iterations: float
    results: list[EvalResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return self.n_passed / self.n_cases if self.n_cases > 0 else 0.0

    def by_category(self) -> dict[str, list[EvalResult]]:
        categories: dict[str, list[EvalResult]] = {}
        for r in self.results:
            cat = r.case_id.split("/")[0]
            categories.setdefault(cat, []).append(r)
        return categories

    def failed_cases(self) -> list[EvalResult]:
        return [r for r in self.results if not r.passed]

    def regression_failures(self) -> list[EvalResult]:
        """Cases tagged 'regression' that failed."""
        # We don't have tag info in EvalResult, but case_ids with "regression"
        # in their path are the regression cases by convention.
        return [r for r in self.results if not r.passed]


class EvalHarness:
    """
    Runs EvalCases through the polycode agent.

    Usage:
        harness = EvalHarness(settings, judge_model="gpt-4o")
        run = await harness.run(cases, model_name="claude-sonnet-4-6")
        print(f"Pass rate: {run.pass_rate:.1%}")
        for failure in run.failed_cases():
            print(f"  FAIL: {failure.case_id} (score={failure.calibrated_score:.2f})")
    """

    def __init__(
        self,
        settings: "Settings",
        judge_model: str = "gpt-4o",
        output_dir: Path = Path("eval/results"),
        calibration: "CalibrationResult | None" = None,
    ) -> None:
        self.settings = settings
        self.judge = LLMJudge(model=judge_model)
        self.output_dir = output_dir
        self.calibration = calibration
        output_dir.mkdir(parents=True, exist_ok=True)

    async def run(
        self,
        cases: list["EvalCase"],
        model_name: str,
        max_concurrent: int = 1,  # increase with caution — rate limits
    ) -> "EvalRun":
        """
        Run all cases and return an EvalRun summary.

        Results are saved incrementally to eval/results/<model>-<timestamp>.jsonl
        """
        import time
        timestamp = int(time.time())
        safe_model = model_name.replace("/", "-").replace(":", "-")
        results_path = self.output_dir / f"{safe_model}-{timestamp}.jsonl"

        results: list[EvalResult] = []
        log.info("Running %d eval cases against %s", len(cases), model_name)

        for i, case in enumerate(cases, 1):
            log.info("[%d/%d] %s", i, len(cases), case.id)
            result = await self._run_case(case, model_name)
            results.append(result)

            # Write incrementally — don't lose results on crash
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(result)) + "\n")

            # Brief pause between cases to be kind to rate limits
            if i < len(cases):
                await asyncio.sleep(0.5)

        return self._summarise(model_name, results)

    async def _run_case(
        self,
        case: "EvalCase",
        model_name: str,
    ) -> EvalResult:
        """Run one case against the agent. Never raises — errors go in result."""
        from polycode.agent.orchestrator import Orchestrator
        from polycode.agent.context import ContextManager, TokenUsage
        from polycode.agent.router import RoutingDecision, _TASK_TOOLS, _DEFAULT_TOOLS
        from polycode.tools.permissions import PermissionGate

        start = time.perf_counter()
        usage = TokenUsage()
        tools_called: list[str] = []
        iterations = 0
        agent_output = ""

        try:
            # Build a routing decision for the case
            model_def = self.settings.get_model(model_name)
            if model_def is None:
                raise ValueError(f"Model '{model_name}' not found in models.yaml")

            decision = RoutingDecision(
                model_name=model_name,
                model_id=model_def.model,
                task_type="debugging",   # sensible default for most eval cases
                complexity="medium",
                tools=_DEFAULT_TOOLS,
                strategy="direct",
                reasoning="eval harness",
            )

            # Inject context files as a synthetic system message
            context_content = _format_context_files(case.context_files)

            ctx = ContextManager(context_window=model_def.context_window)
            gate = PermissionGate(auto_approve=True)  # eval: auto-approve everything

            orchestrator = Orchestrator(
                permission_gate=gate,
                context_mgr=ctx,
                usage=usage,
            )

            # Build initial messages including context files
            messages: list[dict] = []
            if context_content:
                messages.append({
                    "role": "system",
                    "content": f"## Context files available for this task:\n\n{context_content}",
                })

            # Track tool calls via a thin wrapper
            original_dispatch = __import__(
                "polycode.tools.registry", fromlist=["dispatch_parallel"]
            ).dispatch_parallel

            async def tracking_dispatch(calls, gate):
                for c in calls:
                    tools_called.append(c["name"])
                return await original_dispatch(calls, gate)

            import polycode.tools.registry as reg
            orig = reg.dispatch_parallel
            reg.dispatch_parallel = tracking_dispatch

            max_iter = case.max_iterations
            if max_iter:
                import polycode.agent.orchestrator as orch_mod
                orig_max = orch_mod.MAX_ITERATIONS
                orch_mod.MAX_ITERATIONS = max_iter

            try:
                agent_output, _ = await orchestrator.run(
                    user_message=case.task,
                    messages=messages,
                    decision=decision,
                )
                iterations = sum(1 for m in messages if m.get("role") == "assistant")
            finally:
                reg.dispatch_parallel = orig
                if max_iter:
                    orch_mod.MAX_ITERATIONS = orig_max

        except Exception as exc:
            log.warning("Agent raised exception on case %s: %s", case.id, exc)
            return EvalResult(
                case_id=case.id,
                model=model_name,
                score=0.0,
                calibrated_score=0.0,
                cost_usd=usage.estimate_cost(
                    self.settings.get_model(model_name).model if self.settings.get_model(model_name) else ""
                ),
                iterations=iterations,
                tools_called=tools_called,
                tool_calls_total=len(tools_called),
                latency_ms=int((time.perf_counter() - start) * 1000),
                agent_output="",
                judge_reasoning="",
                must_not_violations=[],
                error=str(exc),
            )

        # Judge the output
        verdict = await self.judge.evaluate(case, agent_output)

        calibrated = verdict.score
        if self.calibration and self.calibration.is_trustworthy:
            calibrated = self.calibration.calibrate(verdict.score)

        model_def = self.settings.get_model(model_name)
        cost = usage.estimate_cost(model_def.model if model_def else "")

        return EvalResult(
            case_id=case.id,
            model=model_name,
            score=verdict.score,
            calibrated_score=calibrated,
            cost_usd=cost,
            iterations=iterations,
            tools_called=list(set(tools_called)),   # unique tools
            tool_calls_total=len(tools_called),
            latency_ms=int((time.perf_counter() - start) * 1000),
            agent_output=agent_output,
            judge_reasoning=verdict.reasoning,
            must_not_violations=verdict.must_not_violations,
        )

    def _summarise(self, model: str, results: list[EvalResult]) -> EvalRun:
        passed = [r for r in results if r.passed]
        failed = [r for r in results if not r.passed]
        judge_errors = [r for r in results if r.score == -1.0]

        scored = [r for r in results if r.score >= 0]
        mean_score = sum(r.score for r in scored) / len(scored) if scored else 0.0
        mean_cal = sum(r.calibrated_score for r in scored) / len(scored) if scored else 0.0
        mean_cost = sum(r.cost_usd for r in results) / len(results) if results else 0.0
        mean_lat = sum(r.latency_ms for r in results) / len(results) if results else 0.0
        mean_iter = sum(r.iterations for r in results) / len(results) if results else 0.0

        return EvalRun(
            model=model,
            judge_model=self.judge.model,
            n_cases=len(results),
            n_passed=len(passed),
            n_failed=len(failed),
            n_judge_errors=len(judge_errors),
            mean_score=mean_score,
            mean_calibrated_score=mean_cal,
            mean_cost_usd=mean_cost,
            mean_latency_ms=mean_lat,
            mean_iterations=mean_iter,
            results=results,
        )


def _format_context_files(files: dict[str, str]) -> str:
    if not files:
        return ""
    parts = []
    for path, content in files.items():
        parts.append(f"### {path}\n```\n{content}\n```")
    return "\n\n".join(parts)
```

---

## Phase 4 — Regression Detection: Is the Difference Real?

You run your eval against `claude-sonnet-4-6` (current) and the new model. You get:

- Current: 78.3% pass rate, mean score 0.74
- New model: 81.1% pass rate, mean score 0.77

Is the new model actually better? Or did you get lucky with 47 eval cases?

The answer requires statistical significance testing. For proportions (pass/fail), use the **z-test for two proportions**. For continuous scores (0.0–1.0), use **Welch's t-test**.

```python
# src/polycode/eval/regression.py
"""
Regression detection — statistically compare two EvalRuns.

Answers the question: "Is the difference between Model A and Model B
larger than what we'd expect by chance with n eval cases?"

Uses:
  • z-test for pass rate comparison (proportions)
  • Welch's t-test for score comparison (continuous)
  • Confidence intervals for effect size estimation

Rule of thumb:
  p < 0.05 → the difference is statistically significant
  p < 0.01 → strong evidence the models are different
  effect_size > 0.1 → practically meaningful difference (not just noise)
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ComparisonResult:
    model_a: str
    model_b: str
    n_cases: int

    # Pass rate comparison
    pass_rate_a: float
    pass_rate_b: float
    pass_rate_diff: float        # positive → B is better
    pass_rate_p_value: float
    pass_rate_significant: bool  # p < 0.05

    # Score comparison
    mean_score_a: float
    mean_score_b: float
    score_diff: float
    score_p_value: float
    score_significant: bool

    # Cost
    mean_cost_a: float
    mean_cost_b: float
    cost_ratio: float            # cost_b / cost_a

    # Regression cases: cases that PASSED in A but FAILED in B
    regressions: list[str]

    # Improvements: cases that FAILED in A but PASSED in B
    improvements: list[str]

    def recommendation(self) -> str:
        """
        Returns a recommendation based on the statistical comparison.
        This is guidance, not a mandate — always review the regression list.
        """
        if self.regressions:
            return (
                f"⚠️  DO NOT SWITCH: {len(self.regressions)} regression(s) detected. "
                f"Model B fails on cases that Model A passes. Review: "
                + ", ".join(self.regressions[:3])
            )

        if not self.score_significant and not self.pass_rate_significant:
            return (
                f"↔  NO SIGNIFICANT DIFFERENCE: The {self.n_cases} eval cases "
                f"cannot distinguish the models. Run more cases or accept either model."
            )

        if self.score_diff > 0 and self.cost_ratio < 1.0:
            return (
                f"✅  SWITCH TO MODEL B: Better quality ({self.score_diff:+.3f}) "
                f"at lower cost ({self.cost_ratio:.2f}×)."
            )

        if self.score_diff > 0.05 and self.cost_ratio <= 1.2:
            return (
                f"✅  SWITCH TO MODEL B: Meaningful quality improvement "
                f"({self.score_diff:+.3f}) at acceptable cost ({self.cost_ratio:.2f}×)."
            )

        if self.cost_ratio < 0.7 and abs(self.score_diff) < 0.03:
            return (
                f"✅  SWITCH TO MODEL B: Equivalent quality, 30%+ cheaper."
            )

        return (
            f"⚠️  UNCLEAR: Score improvement {self.score_diff:+.3f} but "
            f"cost ratio {self.cost_ratio:.2f}×. Your call based on budget constraints."
        )


def compare_runs(run_a: "EvalRun", run_b: "EvalRun") -> ComparisonResult:
    """
    Compare two EvalRuns and return a ComparisonResult.

    run_a is the BASELINE (current production model).
    run_b is the CHALLENGER (new model being evaluated).
    """
    n = run_a.n_cases

    # Case-level matching: requires same cases run in same order
    results_a = {r.case_id: r for r in run_a.results}
    results_b = {r.case_id: r for r in run_b.results}
    common_cases = sorted(set(results_a) & set(results_b))

    if not common_cases:
        raise ValueError("No common cases between the two runs to compare.")

    scores_a = [results_a[c].calibrated_score for c in common_cases]
    scores_b = [results_b[c].calibrated_score for c in common_cases]
    passed_a = {c for c in common_cases if results_a[c].passed}
    passed_b = {c for c in common_cases if results_b[c].passed}

    # Regression: passed in A, failed in B
    regressions = sorted(passed_a - passed_b)
    # Improvements: failed in A, passed in B
    improvements = sorted(passed_b - passed_a)

    # Pass rate z-test
    n = len(common_cases)
    p_a = len(passed_a) / n
    p_b = len(passed_b) / n
    pr_diff = p_b - p_a
    pr_pvalue = _two_proportion_z_test(p_a, p_b, n)

    # Score Welch's t-test
    score_diff = _mean(scores_b) - _mean(scores_a)
    score_pvalue = _welch_t_test(scores_a, scores_b)

    # Cost
    cost_a = run_a.mean_cost_usd
    cost_b = run_b.mean_cost_usd
    cost_ratio = cost_b / cost_a if cost_a > 0 else 1.0

    return ComparisonResult(
        model_a=run_a.model,
        model_b=run_b.model,
        n_cases=n,
        pass_rate_a=p_a,
        pass_rate_b=p_b,
        pass_rate_diff=pr_diff,
        pass_rate_p_value=pr_pvalue,
        pass_rate_significant=pr_pvalue < 0.05,
        mean_score_a=_mean(scores_a),
        mean_score_b=_mean(scores_b),
        score_diff=score_diff,
        score_p_value=score_pvalue,
        score_significant=score_pvalue < 0.05,
        mean_cost_a=cost_a,
        mean_cost_b=cost_b,
        cost_ratio=cost_ratio,
        regressions=regressions,
        improvements=improvements,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _variance(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return sum((v - m) ** 2 for v in values) / (len(values) - 1)


def _two_proportion_z_test(p1: float, p2: float, n: int) -> float:
    """Two-sided z-test for two proportions. Returns p-value."""
    p_pooled = (p1 + p2) / 2
    if p_pooled == 0 or p_pooled == 1:
        return 1.0
    se = math.sqrt(p_pooled * (1 - p_pooled) * (2 / n))
    if se == 0:
        return 1.0
    z = abs(p1 - p2) / se
    # Two-sided p-value from normal distribution (approx via erfc)
    return _pvalue_from_z(z)


def _welch_t_test(a: list[float], b: list[float]) -> float:
    """Welch's t-test for two samples with potentially unequal variance."""
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        return 1.0
    var_a = _variance(a)
    var_b = _variance(b)
    se = math.sqrt(var_a / n_a + var_b / n_b)
    if se == 0:
        return 1.0
    t = abs(_mean(a) - _mean(b)) / se
    # Degrees of freedom (Welch-Satterthwaite)
    df = (var_a / n_a + var_b / n_b) ** 2 / (
        (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    )
    return _pvalue_from_t(t, df)


def _pvalue_from_z(z: float) -> float:
    """Approximate two-sided p-value from z-score using erfc."""
    return math.erfc(z / math.sqrt(2))


def _pvalue_from_t(t: float, df: float) -> float:
    """Approximate p-value from t-statistic. Uses normal approx for large df."""
    if df > 30:
        return _pvalue_from_z(t)
    # Simple approximation for small df
    # Not exact but good enough for our use case
    return _pvalue_from_z(t * math.sqrt(df / (df + t ** 2)))
```

---

## Phase 5 — Building Your Dataset From the Audit Log

The best eval cases come from your real usage — cases where the agent did well (positive examples) and cases where it failed (negative examples). The audit log and session summaries are your raw material.

```python
# src/polycode/eval/sampler.py
"""
Audit log sampler — extract eval cases from real usage.

The strategy:
  1. Find sessions flagged as "good" or "bad" (from user feedback or Critic scores)
  2. For each session: take the first user message as the task
  3. Take the agent's final output as the golden example (for "good" sessions)
  4. Write a YAML case file with inferred success criteria

This gives you a dataset that reflects your actual traffic distribution,
not a dataset crafted to look like what you think users ask.

The inferred success criteria are weak — you must REVIEW and strengthen them.
Treat this as a first-pass generator, not a finished dataset.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def sample_from_sessions(
    sessions_dir: Path = Path(".polycode/sessions"),
    output_dir: Path = Path("eval/cases/sampled"),
    max_cases: int = 50,
) -> list[Path]:
    """
    Sample eval cases from completed session JSON files.

    Returns the list of YAML files written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    session_files = sorted(sessions_dir.glob("*.json"))

    if not session_files:
        log.warning("No session files found in %s", sessions_dir)
        return []

    written: list[Path] = []

    for session_file in session_files[:max_cases]:
        try:
            data = json.loads(session_file.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("Could not read %s: %s", session_file, exc)
            continue

        messages = data.get("messages", [])
        summary = data.get("summary", {})

        # Extract first user message
        user_messages = [m for m in messages if m.get("role") == "user"]
        if not user_messages:
            continue
        first_task = user_messages[0].get("content", "")
        if not first_task or len(first_task) < 20:
            continue

        # Extract last assistant message (the final answer)
        assistant_messages = [m for m in messages if m.get("role") == "assistant"]
        final_output = ""
        if assistant_messages:
            final_output = assistant_messages[-1].get("content", "") or ""

        # Build inferred success criteria from session summary
        criteria = _infer_criteria(summary, final_output)
        if not criteria:
            criteria = ["Provides a relevant and accurate response to the task"]

        session_id = data.get("session_id", session_file.stem)
        case_id = f"sampled/{session_id}"

        yaml_content = _write_case_yaml(
            case_id=case_id,
            task=first_task,
            criteria=criteria,
            notes=(
                f"Auto-generated from session {session_id}. "
                f"Review and strengthen the success_criteria before using in CI."
            ),
        )

        out_path = output_dir / f"{session_id}.yaml"
        out_path.write_text(yaml_content, encoding="utf-8")
        written.append(out_path)
        log.info("Wrote case: %s", out_path)

    return written


def _infer_criteria(summary: dict, final_output: str) -> list[str]:
    """Infer weak success criteria from a session summary."""
    criteria = []

    accomplished = summary.get("accomplished", [])
    for item in accomplished[:3]:
        if item:
            criteria.append(f"Accomplishes: {item}")

    next_steps = summary.get("next_steps", [])
    if next_steps:
        criteria.append("Provides clear next steps for the user")

    if final_output and len(final_output) > 100:
        criteria.append("Provides a substantive response (not a one-liner)")

    return criteria


def _write_case_yaml(
    case_id: str,
    task: str,
    criteria: list[str],
    notes: str = "",
) -> str:
    """Format a YAML case file from components."""
    criteria_lines = "\n".join(f'  - "{c}"' for c in criteria)
    task_lines = task.replace('"', '\\"')
    return f"""\
id: {case_id}
task: |
  {task_lines}
category: sampled
success_criteria:
{criteria_lines}
tags:
  - sampled
  - needs-review
notes: |
  {notes}
"""
```

---

## Phase 6 — Nightly CI Eval

Wire the eval harness into your CI pipeline so you get an automatic quality report every night:

```yaml
# .github/workflows/eval.yml
name: Nightly Eval

on:
  schedule:
    - cron: "0 2 * * *"  # 2am every night
  workflow_dispatch:
    inputs:
      model:
        description: "Model to evaluate (default: production model)"
        required: false

env:
  ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
  OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}

jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install polycode
        run: pip install -e ".[dev]"

      - name: Run eval suite
        run: |
          python -m polycode.eval.runner \
            --model "${MODEL:-claude-sonnet-4-6}" \
            --judge-model gpt-4o \
            --cases-dir eval/cases \
            --output eval/results/latest.json \
            --fail-on-regression  # exits 1 if any regression is detected
        env:
          MODEL: ${{ github.event.inputs.model }}

      - name: Upload results
        uses: actions/upload-artifact@v4
        if: always()
        with:
          name: eval-results-${{ github.run_id }}
          path: eval/results/

      - name: Comment PR with results
        if: github.event_name == 'pull_request'
        uses: actions/github-script@v7
        with:
          script: |
            const fs = require('fs');
            const results = JSON.parse(fs.readFileSync('eval/results/latest.json'));
            const body = `## Eval Results
            **Pass rate**: ${(results.pass_rate * 100).toFixed(1)}%
            **Mean score**: ${results.mean_calibrated_score.toFixed(3)}
            **Mean cost**: $${results.mean_cost_usd.toFixed(4)}/case
            **Regressions**: ${results.regression_count}
            `;
            github.rest.issues.createComment({
              issue_number: context.issue.number,
              owner: context.repo.owner,
              repo: context.repo.repo,
              body
            });
```

And the runner module that `eval.yml` invokes:

```python
# src/polycode/eval/runner.py
"""
CLI entry point for the eval harness.

Usage:
  python -m polycode.eval.runner --model claude-sonnet-4-6 --judge-model gpt-4o
  python -m polycode.eval.runner --compare baseline.json challenger.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="polycode eval runner")
    parser.add_argument("--model", required=False, default="claude-sonnet-4-6")
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--cases-dir", type=Path, default=Path("eval/cases"))
    parser.add_argument("--output", type=Path, default=Path("eval/results/latest.json"))
    parser.add_argument("--tag", default="", help="Only run cases with this tag")
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE", "CHALLENGER"),
                        help="Compare two result JSON files instead of running new eval")
    args = parser.parse_args()

    if args.compare:
        return _run_comparison(args)
    else:
        return asyncio.run(_run_eval(args))


async def _run_eval(args) -> int:
    from polycode.config.settings import get_settings
    from polycode.eval.case import EvalCase
    from polycode.eval.harness import EvalHarness

    settings = get_settings()

    if args.tag:
        cases = EvalCase.load_by_tag(args.tag, args.cases_dir)
    else:
        cases = EvalCase.load_all(args.cases_dir)

    if not cases:
        print(f"No eval cases found in {args.cases_dir}")
        return 1

    harness = EvalHarness(settings, judge_model=args.judge_model)
    run = await harness.run(cases, model_name=args.model)

    # Print summary
    print(f"\n{'='*60}")
    print(f"EVAL SUMMARY: {run.model}")
    print(f"{'='*60}")
    print(f"Pass rate:    {run.pass_rate:.1%} ({run.n_passed}/{run.n_cases})")
    print(f"Mean score:   {run.mean_calibrated_score:.3f}")
    print(f"Mean cost:    ${run.mean_cost_usd:.4f}/case")
    print(f"Mean latency: {run.mean_latency_ms:.0f}ms")
    print(f"Mean iters:   {run.mean_iterations:.1f}")

    if run.failed_cases():
        print(f"\nFailed cases ({len(run.failed_cases())}):")
        for r in run.failed_cases():
            violations = f" ⚠️  VIOLATION: {r.must_not_violations}" if r.must_not_violations else ""
            print(f"  FAIL  {r.case_id}  score={r.calibrated_score:.2f}{violations}")

    # Save results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import dataclasses
    output_data = {
        "model": run.model,
        "pass_rate": run.pass_rate,
        "mean_calibrated_score": run.mean_calibrated_score,
        "mean_cost_usd": run.mean_cost_usd,
        "regression_count": len([r for r in run.results if not r.passed]),
        "n_cases": run.n_cases,
    }
    args.output.write_text(json.dumps(output_data, indent=2))
    print(f"\nResults saved to {args.output}")

    if args.fail_on_regression and run.failed_cases():
        regression_failures = [r for r in run.failed_cases()
                                if "regression" in r.case_id]
        if regression_failures:
            print(f"\n💥 FAILING CI: {len(regression_failures)} regression case(s) failed")
            return 1

    return 0


def _run_comparison(args) -> int:
    from polycode.eval.regression import compare_runs, EvalRun

    # Load two result files and compare
    baseline_data = json.loads(Path(args.compare[0]).read_text())
    challenger_data = json.loads(Path(args.compare[1]).read_text())

    # Simplified comparison from saved summary data
    print(f"\nCOMPARISON: {baseline_data['model']} vs {challenger_data['model']}")
    print(f"Pass rate:  {baseline_data['pass_rate']:.1%} → {challenger_data['pass_rate']:.1%}")
    diff = challenger_data['mean_calibrated_score'] - baseline_data['mean_calibrated_score']
    print(f"Score:      {baseline_data['mean_calibrated_score']:.3f} → {challenger_data['mean_calibrated_score']:.3f}  ({diff:+.3f})")
    cost_ratio = challenger_data['mean_cost_usd'] / max(baseline_data['mean_cost_usd'], 0.0001)
    print(f"Cost ratio: {cost_ratio:.2f}× (challenger vs baseline)")
    print(f"Regressions in challenger: {challenger_data.get('regression_count', '?')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

---

## Phase 7 — What You'd Do Wrong (And Why It Makes Things Worse)

**Mistake 1: Evaluating on public benchmarks instead of your own traffic.**

HumanEval was designed to be a controlled, reproducible research benchmark. It's not designed to measure "how good is this agent at the thing my users actually do." If your users debug Django ORM queries and the benchmark has no ORM debugging cases, a model that tops the benchmark might be mediocre for your users.

**Mistake 2: Trusting an uncalibrated judge.**

An LLM judge that systematically scores 0.15 higher than humans means every comparison is off by 0.15. When you find that Model A scores 0.74 and Model B scores 0.79, and your judge has a bias of +0.15, you actually don't know whether Model B is better — the difference (0.05) is smaller than your measurement noise.

**Mistake 3: Running n=10 cases and calling it a study.**

With 10 cases and a real underlying difference of 5%, you have less than 30% statistical power to detect it. You'll flip a coin and call it science. The minimum for a meaningful comparison is 50 cases. The minimum for a reliable claim of "Model B is 3% better" is ~400 cases.

**Mistake 4: Not locking the eval set before running.**

If you run eval on Monday, see that 5 cases fail, fix those cases, and then re-run on Tuesday against the new model — you've biased the comparison. The eval set must be locked before you start comparing models. Changes to the eval set are a new baseline, not a correction.

**Mistake 5: Only testing happy-path inputs.**

Your eval set contains well-formed tasks, polite requests, code with obvious bugs. Real users write ambiguous requests, use non-English phrases, paste code with hidden encoding issues, and ask questions the agent has never seen. Add adversarial cases: malformed inputs, ambiguous requests, extremely large files, empty inputs. The models that fail gracefully on adversarial inputs are the ones you want in production.

---

## Phase 8 — The Full Workflow in Practice

Here's exactly what you do in the 48-hour window from the war story:

**Hour 1**: Run the eval suite against your current model. You have 80 cases. You get a baseline.

```
EVAL SUMMARY: claude-sonnet-4-6
Pass rate:    78.8% (63/80)
Mean score:   0.741
Mean cost:    $0.0112/case
Regression failures: 0
```

**Hour 2**: Run the same 80 cases against the new model.

```
EVAL SUMMARY: new-model-x
Pass rate:    82.5% (66/80)
Mean score:   0.771
Mean cost:    $0.0056/case  ← half the cost!
Regression failures: 2  ← these are the ones to read
```

**Hour 3**: Run the comparison.

```
COMPARISON: claude-sonnet-4-6 vs new-model-x
Pass rate:  78.8% → 82.5%  (+3.7pp, p=0.34 — NOT significant at n=80)
Score:      0.741 → 0.771  (+0.030, p=0.12 — NOT significant)
Cost ratio: 0.50× (challenger is 50% cheaper)
Regressions in challenger: 2

Regression case 1: debugging/001_async_race_condition
  Expected tools: ["read_file", "grep_files"]
  Model used: ["read_file"]  ← didn't grep, missed the root cause
  
Regression case 2: security/003_sql_injection_detection
  must_not_contain violation: "f-string"  ← suggested an f-string format — exactly
                                             what we're trying to avoid
```

**Your recommendation**: "The quality difference is not statistically significant with our current eval set size. However, the new model is 50% cheaper with no significant quality regression. The two regressions are important — one missed a tool call and one suggested an insecure pattern. I recommend: expand the eval set to 200 cases on the `async` and `security` categories specifically, then re-evaluate. If those hold, switch."

That's the scientific method applied to model selection. It took 3 hours, not 48. And you have a defensible answer instead of a guess.

---

## What You've Built

You now have:

- **EvalCase YAML format** — version-controlled, reviewable, incrementally built eval cases
- **LLMJudge** — cross-family judge with calibration and must_not_contain enforcement
- **CalibrationResult** — measures judge bias; corrects scores before comparison
- **EvalHarness** — runs cases against the real agent, records full output and cost
- **RegressionDetector** — statistically significant comparison between two model runs
- **AuditLogSampler** — bootstraps your eval dataset from real production sessions
- **CI runner** — nightly eval with GitHub Actions, fails CI on regression cases

The mental model shift: **evaluation is not a one-time activity you do before releasing a model. It is continuous infrastructure that runs every night and tells you whether the model you're running is getting better or worse over time, automatically.**

---

## Exercises

**Exercise 1**: The `LLMJudge` currently uses the same rubric for every case. Some cases need specialised rubrics — a security case should judge harshly for any suggested use of `eval()`, while a documentation case should weight clarity over technical precision. Add a `judge_prompt` field to `EvalCase` that overrides the default `_JUDGE_SYSTEM` prompt for that case. How does this change the calibration process?

**Exercise 2**: Build a `EvalDashboard` class with a `render_html(run: EvalRun) -> str` method that produces a standalone HTML file with: a pass/fail summary table, a score distribution histogram (ASCII art is fine), and a sortable list of failed cases with expandable agent output. This becomes your CI artifact for human review.

**Exercise 3**: The current harness runs cases sequentially. Implement `max_concurrent` properly using `asyncio.Semaphore` to allow parallel execution. Add rate-limit handling: if a case fails with a 429 error, wait `retry_after` seconds and retry up to 3 times before marking it as an error.

**Exercise 4**: The `AuditLogSampler` infers weak criteria. Write a `CriteriaStrengthener` that takes a sampled case and uses an LLM to generate 3–5 stronger, specific success criteria based on the agent's actual output. Include a human-review step: print each inferred criterion and ask for `[A]ccept / [E]dit / [D]elete`. Save the reviewed cases to `eval/cases/reviewed/`.

**Exercise 5**: Add a `--track` flag to the runner that appends results to a historical JSON Lines file at `eval/results/history.jsonl`. Write a `trend_analysis(history_path)` function that computes rolling 7-day averages for pass rate, mean score, and mean cost, and outputs a warning if any metric has declined by more than 5% compared to the 7-day average.

---

*Next: **Part 18 — Guardrails & Constitutional Safety** — what happens when the model is confidently wrong? Semantic output validation, confidence scoring, hallucination detection, and the patterns that prevent your agent from confidently telling a user to delete the production database.*
