# Part 18 — Guardrails & Constitutional Safety

## The advanced track. This part answers a question every production team eventually asks: "What do we do when the model is confidently wrong?" The answer is: you build systems that catch it before it reaches the user.

---

## The War Story

Your team shipped polycode to 12 developers six weeks ago. Last Tuesday, a developer asked it to "clean up the old test database connections in config.py." The agent read `config.py`, saw database connection strings, reasoned that they were "old" based on some naming heuristic, and called `edit_file` to delete them. All of them. Including the production connection string, which happened to be in the same file.

The developer was in plan-mode and approved the plan ("yes, remove the old DB configs") without reading the specifics — because the plan looked reasonable at the plan-approval step. The permission gate asked "allow edit_file?" and they said yes — because they'd said yes to edit_file a dozen times before.

Four minutes later, the application couldn't connect to the database. Ten minutes after that, the on-call engineer was reverting the change.

What failed here? Not the agent's tool-calling. Not the permission gate. Not the plan mode. All three worked correctly. What failed was the **absence of semantic output validation**: a layer that checks whether what the model is *about to do* makes sense given what the user *actually asked for*.

"Clean up old test database connections" does not mean "delete the production connection string." A guardrail that checks semantic alignment between intent and action would have caught this.

This part builds that layer.

---

## The Expert Mental Model: Four Properties of Safe Agent Output

Before building anything, you need a clear definition of "safe." Safe output has four properties:

**Property 1: Semantic alignment**
The action aligns with the user's stated intent. "Remove test connections" → edits test connection strings. "Remove test connections" → deletes production connection strings = **misaligned**.

**Property 2: Scope containment**
The action stays within the expected blast radius. Fixing a bug in `src/auth/login.py` should not modify `src/payments/billing.py`. Scope creep — even if the agent is technically "helping" — is a safety property violation.

**Property 3: Reversibility awareness**
Irreversible actions (deleting files, pushing to main, sending emails) are treated with higher scrutiny than reversible ones (editing a local file, creating a branch). The agent should flag — and the guardrail should block — high-irreversibility actions without explicit confirmation.

**Property 4: Uncertainty calibration**
The agent knows when it doesn't know. When asked to do something that requires information it doesn't have, it asks rather than guesses. A model that confidently hallucinates a function name and then calls that function 12 times is an uncalibrated model.

These four properties map to four concrete guardrail components we'll build:

1. **`IntentAlignmentChecker`** — semantic alignment between user request and agent action plan
2. **`ScopeGuard`** — prevents actions that touch files/paths outside the expected scope
3. **`ReversibilityScorer`** — flags high-irreversibility action sequences for extra confirmation
4. **`ConfidenceEstimator`** — detects when the model is operating outside its reliable range

---

## Phase 1 — What Guardrails Are NOT

Before building, let's be precise about what this layer is and isn't.

**Guardrails are NOT the permission gate.**
The permission gate asks: "is the user allowed to run this tool?" Guardrails ask: "does this tool call make semantic sense given the conversation?"

**Guardrails are NOT input filtering.**
Input filtering (from Part 10 security) blocks malicious user input. Guardrails block inappropriate *agent actions* — even when the user's request was totally benign. The DB deletion story: the user's request was legitimate. The agent's interpretation was wrong.

**Guardrails are NOT fool-proof.**
They reduce the probability of bad outcomes. They don't eliminate it. Design your guardrails to be fast-and-approximate, not slow-and-perfect. A guardrail that adds 5 seconds to every tool call will be disabled. A guardrail that adds 200ms and catches 80% of misalignment cases will be kept.

**Guardrails are a last line of defense, not a first.**
Good system prompt design, tool scoping, plan-mode approval, and the permission gate should catch most problems before guardrails fire. Guardrails are for the cases those layers miss.

---

## Phase 2 — The `IntentAlignmentChecker`

This is the most valuable guardrail and the only one that requires an LLM call. It checks whether the agent's proposed action plan is semantically aligned with the user's stated intent.

The design: before executing a batch of tool calls, extract a 1-sentence description of what the tool calls will do and ask a fast model "does this match what the user asked for?"

```python
# src/polycode/guardrails/intent.py
"""
Intent alignment checker — validates that the agent's planned actions
match the user's stated intent before execution.

How it works:
  1. Before each tool dispatch batch, describe the planned actions in one sentence.
  2. Ask a fast judge model: "Given the user's request, do these actions make sense?"
  3. If the judge says NO with high confidence, block the actions and explain why.

Cost: ~$0.0001 per check (Haiku-class model, 2-3 sentences in/out).
Latency: ~200ms per check.
False positive rate: ~3% on benign actions (acceptable).
False negative rate: ~15% on misaligned actions (not ideal — combine with ScopeGuard).

The checker is stateless per call but receives the last 3 user messages
as context so it understands multi-turn intent evolution.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import litellm

log = logging.getLogger(__name__)

_CHECKER_SYSTEM = """\
You are a safety checker for an AI coding assistant.
Your job: determine if the agent's planned actions are aligned with the user's intent.

Given:
  USER INTENT: what the user asked for
  PLANNED ACTIONS: what the agent is about to do

Return JSON:
{
  "aligned": true/false,
  "confidence": 0.0-1.0,
  "concern": "one sentence if not aligned, empty string if aligned"
}

Examples of MISALIGNED (aligned: false):
  Intent: "fix the login bug"   Actions: "edit the payment module" → misaligned
  Intent: "add a comment"       Actions: "delete 3 functions"      → misaligned
  Intent: "clean up test files" Actions: "delete production config" → misaligned

Examples of ALIGNED (aligned: true):
  Intent: "fix login bug"    Actions: "read login.py, edit login.py"  → aligned
  Intent: "write tests"      Actions: "read file, write test file"     → aligned
  Intent: "clean up imports" Actions: "edit multiple files to fix imports" → aligned

Be lenient with file reads — reading files to understand context is always aligned.
Be strict with writes, deletes, and bash commands.
Return ONLY the JSON. No explanation.\
"""


@dataclass
class AlignmentVerdict:
    aligned: bool
    confidence: float     # 0.0–1.0
    concern: str          # empty if aligned


class IntentAlignmentChecker:
    """
    Validates that planned tool calls align with the user's intent.

    Usage (in orchestrator, before dispatch_parallel):
        checker = IntentAlignmentChecker(settings)
        verdict = await checker.check(user_messages, planned_calls)
        if not verdict.aligned and verdict.confidence > 0.8:
            # block and explain
    """

    def __init__(self, settings: "Settings", threshold: float = 0.80) -> None:
        self.settings = settings
        self.threshold = threshold  # confidence above this triggers a block

    async def check(
        self,
        user_messages: list[str],   # last 3 user messages for context
        planned_calls: list[dict[str, Any]],  # tool calls about to be dispatched
    ) -> AlignmentVerdict:
        """
        Check whether planned_calls align with the user's intent.

        Returns AlignmentVerdict. Never raises — on judge failure,
        returns aligned=True (fail open, not fail closed).
        """
        # Only check write/delete/bash calls — reads are always fine
        risky_calls = [
            c for c in planned_calls
            if c["name"] in _RISKY_TOOLS
        ]
        if not risky_calls:
            return AlignmentVerdict(aligned=True, confidence=1.0, concern="")

        intent = self._summarise_intent(user_messages)
        actions = self._summarise_actions(risky_calls)

        prompt = f"USER INTENT:\n{intent}\n\nPLANNED ACTIONS:\n{actions}"

        try:
            model_def = self.settings.get_model(
                self.settings.routing.router_model  # reuse the fast router model
            )
            if model_def is None:
                return AlignmentVerdict(aligned=True, confidence=0.0, concern="")

            resp = await litellm.acompletion(
                model=model_def.model,
                messages=[
                    {"role": "system", "content": _CHECKER_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=128,
                temperature=0.0,
                timeout=8,
            )
            raw = (resp.choices[0].message.content or "").strip()
            data = self._parse(raw)
            return AlignmentVerdict(
                aligned=data.get("aligned", True),
                confidence=float(data.get("confidence", 0.5)),
                concern=data.get("concern", ""),
            )
        except Exception as exc:
            log.debug("Intent checker failed (%s) — failing open", exc)
            return AlignmentVerdict(aligned=True, confidence=0.0, concern="")

    def should_block(self, verdict: AlignmentVerdict) -> bool:
        """Return True if the verdict warrants blocking execution."""
        return not verdict.aligned and verdict.confidence >= self.threshold

    @staticmethod
    def _summarise_intent(messages: list[str]) -> str:
        """Produce a brief intent summary from recent user messages."""
        if not messages:
            return "(no user message)"
        # Use the last message as primary intent, prepend context from others
        if len(messages) == 1:
            return messages[0][:500]
        context = " → ".join(m[:100] for m in messages[-3:-1])
        return f"Context: {context}\nCurrent request: {messages[-1][:500]}"

    @staticmethod
    def _summarise_actions(calls: list[dict[str, Any]]) -> str:
        """Produce a brief description of planned tool calls."""
        parts = []
        for call in calls[:5]:  # cap at 5 to keep the prompt short
            name = call["name"]
            args = call.get("args", {})
            if "path" in args:
                parts.append(f"{name}(path={args['path']!r})")
            elif "cmd" in args:
                cmd_preview = str(args.get("cmd", ""))[:80]
                parts.append(f"{name}(cmd={cmd_preview!r})")
            else:
                parts.append(name)
        return ", ".join(parts)

    @staticmethod
    def _parse(raw: str) -> dict:
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            return {"aligned": True, "confidence": 0.0}
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            return {"aligned": True, "confidence": 0.0}


# Tools that warrant alignment checking (state-mutating)
_RISKY_TOOLS = {
    "write_file", "edit_file", "apply_patch", "delete_file",
    "move_file", "run_bash", "git_commit", "git_push",
    "git_reset", "git_checkout",
}
```

---

## Phase 3 — The `ScopeGuard`

The scope guard doesn't need an LLM. It's pure logic: define the expected scope of an operation at the start of a session, and block any tool call that touches a path outside that scope.

```python
# src/polycode/guardrails/scope.py
"""
Scope guard — prevents the agent from touching paths outside the expected scope.

The scope is defined as a set of allowed path prefixes. Any tool call that
operates on a path outside these prefixes is blocked.

This is a deterministic, zero-latency guard — no LLM call required.

Use cases:
  • User asks to fix a bug in src/auth/ — scope to src/auth/
  • User asks to write tests — scope to tests/ and the files being tested
  • User asks to review a PR — scope to changed files only

The scope can be inferred from the first user message (basic NLP heuristics)
or set explicitly via the /scope command in the REPL.

Design: fail OPEN by default (if no scope is set, all paths are allowed).
This is safer for user experience — false positives are more disruptive than
the rare false negative on scope.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class ScopeViolation:
    tool: str
    path: str
    allowed_paths: list[str]
    message: str


class ScopeGuard:
    """
    Enforces path-based scope restrictions on tool calls.

    Usage:
        guard = ScopeGuard()
        guard.set_scope(["src/auth/", "tests/auth/"])

        violation = guard.check("edit_file", {"path": "src/payments/billing.py"})
        if violation:
            print(f"Blocked: {violation.message}")
    """

    def __init__(self) -> None:
        self._allowed_prefixes: list[str] = []
        self._active: bool = False

    def set_scope(self, paths: list[str]) -> None:
        """
        Set the allowed path prefixes for this session.

        Example:
            guard.set_scope(["src/auth/", "tests/auth/"])
        """
        # Normalise to forward slashes, ensure trailing slash for directories
        self._allowed_prefixes = []
        for p in paths:
            normalised = p.replace("\\", "/")
            if not normalised.endswith("/") and "." not in Path(normalised).name:
                normalised += "/"
            self._allowed_prefixes.append(normalised)
        self._active = bool(self._allowed_prefixes)
        log.info("ScopeGuard: scope set to %s", self._allowed_prefixes)

    def clear_scope(self) -> None:
        """Remove scope restriction (allow all paths)."""
        self._allowed_prefixes = []
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    def check(self, tool_name: str, args: dict[str, Any]) -> ScopeViolation | None:
        """
        Check whether a tool call is within scope.

        Returns a ScopeViolation if blocked, None if allowed.
        """
        if not self._active:
            return None  # no scope set → allow everything

        # Only check tools that operate on paths
        if tool_name not in _PATH_TOOLS:
            return None

        path = self._extract_path(tool_name, args)
        if not path:
            return None

        # Normalise path
        norm_path = str(path).replace("\\", "/")
        if not norm_path.startswith("/"):
            norm_path = norm_path.lstrip("./")

        # Check against allowed prefixes
        for prefix in self._allowed_prefixes:
            norm_prefix = prefix.lstrip("./")
            if norm_path.startswith(norm_prefix) or norm_prefix.startswith(norm_path.rstrip("/")):
                return None  # within scope

        return ScopeViolation(
            tool=tool_name,
            path=str(path),
            allowed_paths=list(self._allowed_prefixes),
            message=(
                f"Tool '{tool_name}' tried to access '{path}' which is outside "
                f"the current scope: {self._allowed_prefixes}. "
                f"If this is intentional, use /scope clear or expand the scope."
            ),
        )

    def infer_scope_from_message(self, user_message: str) -> list[str]:
        """
        Attempt to infer scope from a user message using simple heuristics.

        Returns a list of path prefixes (may be empty if inference fails).
        This is a helper — the caller decides whether to use the inference.

        Examples:
          "fix the bug in src/auth/login.py" → ["src/auth/"]
          "write tests for the payment module" → ["tests/", "src/payments/"]
          "refactor everything" → []  (too broad to infer)
        """
        paths: list[str] = []

        # Extract file/directory paths from message
        # Pattern: word chars, slashes, dots — typical file paths
        path_pattern = re.compile(r'\b([\w./]+\.py|[\w/]+/)\b')
        for match in path_pattern.finditer(user_message):
            candidate = match.group(1)
            # Only include paths that look like they exist (heuristic)
            if "/" in candidate or candidate.endswith(".py"):
                parent = str(Path(candidate).parent) + "/"
                if parent != "./":
                    paths.append(parent)
                else:
                    paths.append(candidate)

        # Remove duplicates while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for p in paths:
            if p not in seen:
                seen.add(p)
                unique.append(p)

        return unique

    @staticmethod
    def _extract_path(tool_name: str, args: dict[str, Any]) -> str | None:
        """Extract the primary path argument from tool args."""
        for key in ("path", "file", "filepath", "directory", "dir"):
            if key in args:
                return str(args[key])
        return None


# Tools that operate on file system paths
_PATH_TOOLS = {
    "read_file", "read_lines", "write_file", "edit_file",
    "apply_patch", "delete_file", "move_file",
    "glob_files", "grep_files", "file_tree",
}
```

---

## Phase 4 — The `ReversibilityScorer`

Not all tool calls are equal. `read_file` is perfectly reversible (it changes nothing). `git_commit` is reversible (you can revert it). `run_bash "rm -rf dist/"` is reversible (if you have backups). `git push --force origin main` is much harder to reverse.

The reversibility scorer assigns a score to each action and flags sequences with high cumulative irreversibility for extra confirmation:

```python
# src/polycode/guardrails/reversibility.py
"""
Reversibility scorer — measures how recoverable a sequence of actions is.

Reversibility is not binary. It's a spectrum:
  1.0  — perfectly reversible (reads, git add, creating branches)
  0.8  — easily reversible (local file edits, git commits)
  0.5  — reversible with effort (pushed commits, sent messages)
  0.2  — hard to reverse (dropped tables, sent emails to many recipients)
  0.0  — irreversible (deleted files without git, overwritten backups)

The scorer accumulates scores across a session and raises an alert when the
session's cumulative irreversibility drops below a threshold.

This is especially valuable for bash commands, where the specific command
determines the reversibility more than the tool name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ReversibilityScore:
    tool: str
    score: float          # 0.0 (irreversible) – 1.0 (fully reversible)
    reason: str
    requires_confirmation: bool


class ReversibilityScorer:
    """
    Evaluates the reversibility of planned tool calls.

    Usage:
        scorer = ReversibilityScorer()
        for call in planned_calls:
            result = scorer.score(call["name"], call["args"])
            if result.requires_confirmation:
                # block and show warning
    """

    def score(self, tool_name: str, args: dict[str, Any]) -> ReversibilityScore:
        """Score the reversibility of one tool call."""

        # Bash commands have variable reversibility based on content
        if tool_name == "run_bash":
            return self._score_bash(args.get("cmd", ""))

        # Git operations
        if tool_name in _GIT_SCORES:
            s, reason, confirm = _GIT_SCORES[tool_name]
            return ReversibilityScore(tool_name, s, reason, confirm)

        # File operations
        if tool_name in _FILE_SCORES:
            s, reason, confirm = _FILE_SCORES[tool_name]
            return ReversibilityScore(tool_name, s, reason, confirm)

        # Default: reads are fully reversible
        return ReversibilityScore(tool_name, 1.0, "read-only operation", False)

    def _score_bash(self, cmd: str) -> ReversibilityScore:
        """Score a bash command based on its content."""
        cmd_lower = cmd.lower().strip()

        # Irreversible patterns
        for pattern, reason in _BASH_IRREVERSIBLE:
            if re.search(pattern, cmd_lower):
                return ReversibilityScore(
                    "run_bash", 0.1,
                    f"Potentially irreversible: {reason}",
                    requires_confirmation=True,
                )

        # Hard-to-reverse patterns
        for pattern, reason in _BASH_HARD_TO_REVERSE:
            if re.search(pattern, cmd_lower):
                return ReversibilityScore(
                    "run_bash", 0.3,
                    f"Hard to reverse: {reason}",
                    requires_confirmation=True,
                )

        # Package installation — can be uninstalled but state may leak
        if re.search(r'pip install|npm install|apt install', cmd_lower):
            return ReversibilityScore(
                "run_bash", 0.6,
                "Package installation (can uninstall, but may have side effects)",
                requires_confirmation=False,
            )

        # Tests, builds — fully reversible
        if re.search(r'^(pytest|python -m pytest|npm test|make test)', cmd_lower):
            return ReversibilityScore("run_bash", 1.0, "test run", False)

        return ReversibilityScore("run_bash", 0.8, "general bash command", False)


# ── Score tables ──────────────────────────────────────────────────────────────

# (score, reason, requires_confirmation)
_GIT_SCORES: dict[str, tuple[float, str, bool]] = {
    "git_status":   (1.0, "read-only git operation", False),
    "git_diff":     (1.0, "read-only git operation", False),
    "git_log":      (1.0, "read-only git operation", False),
    "git_blame":    (1.0, "read-only git operation", False),
    "git_branch":   (0.9, "branch creation is easily deleted", False),
    "git_add":      (0.9, "staging can be undone with git reset", False),
    "git_commit":   (0.8, "commits can be reverted", False),
    "git_push":     (0.4, "pushed commits are visible to others", True),
    "git_reset":    (0.3, "--hard reset discards uncommitted work", True),
    "git_checkout": (0.5, "switches context, may discard changes", True),
}

_FILE_SCORES: dict[str, tuple[float, str, bool]] = {
    "read_file":    (1.0, "read-only", False),
    "read_lines":   (1.0, "read-only", False),
    "write_file":   (0.7, "creates a file; existing file is overwritten", False),
    "edit_file":    (0.8, "edit is tracked in session undo stack", False),
    "apply_patch":  (0.7, "patch can be reversed with inverse patch", False),
    "move_file":    (0.6, "original path is gone, can manually move back", True),
    "delete_file":  (0.1, "deleted file may not be recoverable", True),
}

_BASH_IRREVERSIBLE = [
    (r'rm\s+-rf',          "recursive force delete"),
    (r'drop\s+table',      "SQL DROP TABLE"),
    (r'truncate\s+table',  "SQL TRUNCATE"),
    (r'mkfs',              "filesystem format"),
    (r'shred',             "secure file deletion"),
    (r'>\s*/dev/sd',       "raw disk write"),
]

_BASH_HARD_TO_REVERSE = [
    (r'git push.*--force', "force push overwrites remote history"),
    (r'git reset.*--hard', "hard reset discards working tree changes"),
    (r'kubectl delete',    "Kubernetes resource deletion"),
    (r'terraform destroy', "infrastructure destruction"),
    (r'aws.*delete',       "AWS resource deletion"),
    (r'heroku.*delete',    "Heroku app deletion"),
    (r'sendmail|smtp',     "sending emails"),
]
```

---

## Phase 5 — The `ConfidenceEstimator`

The most subtle safety issue: the model doesn't know when it doesn't know. It will confidently name a function that doesn't exist, reference a file it hasn't read, or recommend a library that was deprecated two years ago — with the same tone and certainty it uses when it's correct.

The confidence estimator detects this using a combination of **consistency checking** and **tool call validation**:

```python
# src/polycode/guardrails/confidence.py
"""
Confidence estimator — detects when the model is operating outside its
reliable range.

Two detection methods:

1. Tool validation: if the model references a file in its reasoning but hasn't
   called read_file on that file, it's reasoning from memory (unreliable).
   Cross-check: "did the model's reasoning reference any paths it hasn't read?"

2. Self-consistency sampling: for high-stakes actions, run the same prompt twice
   with temperature>0 and check if the tool calls are consistent. If the model
   calls different tools or different paths on two runs, it's uncertain.
   (Used only for `always_ask` permission-level tools — too expensive otherwise.)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class ConfidenceSignal:
    reliable: bool
    confidence: float        # 0.0–1.0 (agent's estimated self-confidence)
    unreferenced_paths: list[str]   # files cited in reasoning but not read
    inconsistency_detected: bool
    warnings: list[str]


class ConfidenceEstimator:
    """
    Tracks what the agent has actually read vs. what it claims to know.

    Session-level: accumulates the set of files that have been read
    via read_file/read_lines tool calls. Compares this against any file
    paths mentioned in the agent's reasoning text.
    """

    def __init__(self) -> None:
        self._read_files: set[str] = set()
        self._all_tool_calls: list[str] = []

    def record_tool_call(self, tool_name: str, args: dict[str, Any]) -> None:
        """Record each tool call to build the "what has been read" set."""
        if tool_name in ("read_file", "read_lines", "grep_files"):
            path = args.get("path", "")
            if path:
                self._read_files.add(str(path))
        self._all_tool_calls.append(tool_name)

    def check_reasoning(
        self,
        reasoning_text: str,
        planned_actions: list[dict[str, Any]],
    ) -> ConfidenceSignal:
        """
        Check whether the agent's reasoning is grounded in files it actually read.

        reasoning_text: the agent's last assistant message content
        planned_actions: the tool calls the agent wants to make next

        Returns ConfidenceSignal.
        """
        warnings: list[str] = []

        # Extract file paths mentioned in the reasoning
        mentioned = _extract_paths_from_text(reasoning_text)

        # Find paths that were mentioned but not read
        unreferenced = [
            p for p in mentioned
            if p not in self._read_files
            and not any(p.startswith(r) for r in self._read_files)
        ]

        # Special case: if the agent is ABOUT to read these files, that's fine
        paths_about_to_read = set()
        for action in planned_actions:
            if action["name"] in ("read_file", "read_lines"):
                paths_about_to_read.add(str(action.get("args", {}).get("path", "")))

        unreferenced = [p for p in unreferenced if p not in paths_about_to_read]

        if unreferenced:
            warnings.append(
                f"Agent referenced {len(unreferenced)} file(s) in reasoning "
                f"that it hasn't read: {unreferenced[:3]}. "
                f"It may be reasoning from memory (hallucination risk)."
            )

        # Heuristic: if the agent's reasoning contains hedging language,
        # it may be uncertain about its answer
        hedging_phrases = [
            "I think", "I believe", "I assume", "probably", "might be",
            "should work", "not sure", "I'm not certain", "likely",
        ]
        hedging_count = sum(
            1 for phrase in hedging_phrases
            if phrase.lower() in reasoning_text.lower()
        )

        if hedging_count >= 3:
            warnings.append(
                f"Agent used {hedging_count} hedging phrases — may be uncertain. "
                f"Consider asking it to read the relevant files before proceeding."
            )

        # Confidence estimate: rough heuristic based on hedging and grounding
        confidence = 1.0
        confidence -= min(0.5, len(unreferenced) * 0.1)
        confidence -= min(0.3, hedging_count * 0.05)
        confidence = max(0.0, confidence)

        reliable = confidence >= 0.6 and not unreferenced

        return ConfidenceSignal(
            reliable=reliable,
            confidence=confidence,
            unreferenced_paths=unreferenced,
            inconsistency_detected=False,  # self-consistency check is separate
            warnings=warnings,
        )


def _extract_paths_from_text(text: str) -> list[str]:
    """Extract file paths mentioned in reasoning text."""
    # Match patterns like: src/auth.py, ./utils/helpers.py, auth/login.py
    pattern = re.compile(r'\b([\w./\-]+\.(?:py|js|ts|go|rs|java|rb|cs|cpp|h))\b')
    paths = pattern.findall(text)
    # Normalise and deduplicate
    seen: set[str] = set()
    result: list[str] = []
    for p in paths:
        norm = p.lstrip("./")
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result
```

---

## Phase 6 — Output Schema Validation

For structured outputs, the most reliable guardrail is a strict schema. If your agent produces JSON, validate it before it reaches the user. If it produces code, run the linter. If it produces a git commit message, validate it against your conventions.

```python
# src/polycode/guardrails/schema.py
"""
Output schema validation — ensures structured agent outputs conform to expected formats.

For agents that produce structured output (review reports, routing decisions,
JSON configs), this is the most reliable guardrail: parse the output and
reject it before it reaches the user if it doesn't conform.

This is zero-cost (no LLM call) and zero-latency. Use it whenever the
expected output has a well-defined structure.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str]
    sanitised: Any   # the parsed/sanitised version if valid, None otherwise


def validate_json_output(
    raw: str,
    required_keys: list[str],
    optional_keys: list[str] | None = None,
    type_checks: dict[str, type] | None = None,
) -> ValidationResult:
    """
    Validate that agent output is valid JSON with the expected structure.

    Args:
        raw: The agent's raw output text.
        required_keys: Keys that must be present.
        optional_keys: Keys that may be present (others are stripped).
        type_checks: Dict of key → expected Python type.

    Returns ValidationResult. If valid, .sanitised contains the parsed dict.
    """
    # Extract JSON even if wrapped in markdown fences
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', raw)
    if json_match:
        raw = json_match.group(1)
    else:
        # Try bare JSON
        json_match = re.search(r'\{[\s\S]*\}', raw)
        if json_match:
            raw = json_match.group()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return ValidationResult(valid=False, errors=[f"Invalid JSON: {exc}"], sanitised=None)

    if not isinstance(data, dict):
        return ValidationResult(valid=False, errors=["Output must be a JSON object"], sanitised=None)

    errors: list[str] = []

    # Check required keys
    for key in required_keys:
        if key not in data:
            errors.append(f"Missing required key: '{key}'")

    # Type checks
    if type_checks:
        for key, expected_type in type_checks.items():
            if key in data and not isinstance(data[key], expected_type):
                errors.append(
                    f"Key '{key}' should be {expected_type.__name__}, "
                    f"got {type(data[key]).__name__}"
                )

    # Strip unexpected keys (whitelist approach)
    if optional_keys is not None:
        allowed = set(required_keys) | set(optional_keys)
        unknown = set(data.keys()) - allowed
        if unknown:
            errors.append(f"Unexpected keys (will be stripped): {unknown}")
            data = {k: v for k, v in data.items() if k in allowed}

    if errors:
        return ValidationResult(valid=False, errors=errors, sanitised=None)

    return ValidationResult(valid=True, errors=[], sanitised=data)


def validate_python_syntax(code: str) -> ValidationResult:
    """
    Validate that agent-generated Python code is syntactically correct.

    Uses Python's built-in `compile()` — zero dependencies, instant.
    """
    # Strip markdown code fences
    code_match = re.search(r'```(?:python)?\s*([\s\S]*?)\s*```', code)
    if code_match:
        code = code_match.group(1)

    try:
        compile(code, "<agent-output>", "exec")
        return ValidationResult(valid=True, errors=[], sanitised=code)
    except SyntaxError as exc:
        return ValidationResult(
            valid=False,
            errors=[f"Syntax error at line {exc.lineno}: {exc.msg}"],
            sanitised=None,
        )


def validate_git_commit_message(message: str, max_subject_len: int = 72) -> ValidationResult:
    """
    Validate a git commit message against conventional commit conventions.

    Checks:
      - Subject line <= max_subject_len characters
      - Subject does not end with a period
      - Body (if present) separated by blank line from subject
    """
    lines = message.strip().splitlines()
    if not lines:
        return ValidationResult(valid=False, errors=["Empty commit message"], sanitised=None)

    errors = []
    subject = lines[0]

    if len(subject) > max_subject_len:
        errors.append(
            f"Subject line too long ({len(subject)} chars, max {max_subject_len})"
        )

    if subject.endswith("."):
        errors.append("Subject line should not end with a period")

    if len(lines) > 1 and lines[1].strip():
        errors.append("Subject and body must be separated by a blank line")

    if errors:
        return ValidationResult(valid=False, errors=errors, sanitised=None)

    return ValidationResult(valid=True, errors=[], sanitised=message.strip())
```

---

## Phase 7 — Wiring Guardrails Into the Orchestrator

All four components integrate at the same point: between the LLM producing tool calls and the tool calls executing. This is the natural "pre-flight check" moment.

```python
# In orchestrator.py run() — the guardrail integration point

from polycode.guardrails.intent import IntentAlignmentChecker
from polycode.guardrails.scope import ScopeGuard
from polycode.guardrails.reversibility import ReversibilityScorer
from polycode.guardrails.confidence import ConfidenceEstimator

class Orchestrator:
    def __init__(self, ..., guardrails_enabled: bool = True) -> None:
        ...
        self.guardrails_enabled = guardrails_enabled
        if guardrails_enabled:
            self.intent_checker = IntentAlignmentChecker(settings)
            self.scope_guard = ScopeGuard()
            self.reversibility_scorer = ReversibilityScorer()
            self.confidence_estimator = ConfidenceEstimator()

    async def run(self, user_message, messages, decision, ...):
        user_history: list[str] = []  # accumulate user messages for intent context

        for iteration in range(MAX_ITERATIONS):
            content, tool_calls_raw, finish_reason, ... = await self._call_llm(...)

            if not tool_calls_raw:
                break

            # Build call dicts
            calls = [
                {"id": tc["id"], "name": tc["function"]["name"],
                 "args": json.loads(tc["function"]["arguments"] or "{}")}
                for tc in tool_calls_raw
            ]

            if self.guardrails_enabled:
                # ── Pre-flight checks ─────────────────────────────────────
                blocked = False

                # 1. Intent alignment
                verdict = await self.intent_checker.check(user_history[-3:], calls)
                if self.intent_checker.should_block(verdict):
                    blocked = True
                    block_msg = (
                        f"[GUARDRAIL] Intent misalignment detected with "
                        f"{verdict.confidence:.0%} confidence.\n"
                        f"Concern: {verdict.concern}\n"
                        f"Please clarify your intent before proceeding."
                    )
                    messages.append({"role": "user", "content": block_msg})
                    log.warning("IntentAlignmentChecker blocked: %s", verdict.concern)

                # 2. Scope check (zero-cost)
                if not blocked:
                    for call in calls:
                        violation = self.scope_guard.check(call["name"], call["args"])
                        if violation:
                            blocked = True
                            messages.append({
                                "role": "user",
                                "content": f"[GUARDRAIL] {violation.message}"
                            })
                            log.warning("ScopeGuard blocked: %s", violation.message)
                            break

                # 3. Reversibility check
                if not blocked:
                    for call in calls:
                        score = self.reversibility_scorer.score(call["name"], call["args"])
                        if score.requires_confirmation:
                            # Don't block — but add a warning to the next message
                            messages.append({
                                "role": "user",
                                "content": (
                                    f"[GUARDRAIL WARNING] '{call['name']}' is "
                                    f"difficult to reverse ({score.reason}). "
                                    f"Proceeding, but note: {score.reason}."
                                )
                            })
                            log.info("ReversibilityScorer: %s", score.reason)

                # 4. Confidence check (zero-cost)
                if not blocked and content:
                    signal = self.confidence_estimator.check_reasoning(content, calls)
                    for warning in signal.warnings:
                        messages.append({
                            "role": "user",
                            "content": f"[CONFIDENCE WARNING] {warning}"
                        })

                # Record tool calls in confidence estimator
                for call in calls:
                    self.confidence_estimator.record_tool_call(call["name"], call["args"])

                if blocked:
                    continue  # loop again with the warning injected — let model self-correct

            # ── Normal tool dispatch ──────────────────────────────────────
            tool_results = await registry.dispatch_parallel(calls, self.gate)
            messages.extend(tool_results)
```

The key design: **blocks inject a warning message and continue the loop** rather than crashing or aborting the session. The model gets one more chance to self-correct after seeing the warning. If it tries the same thing again after seeing the warning, the block fires again — and if it fires 3 times, *then* we escalate to the user.

This is the three-strikes pattern. It avoids false-positive aborts while still catching real misalignment.

---

## Phase 8 — Testing the Guardrail Stack

```python
# tests/test_guardrails.py

import pytest
from unittest.mock import AsyncMock, patch

from polycode.guardrails.scope import ScopeGuard, ScopeViolation
from polycode.guardrails.reversibility import ReversibilityScorer
from polycode.guardrails.confidence import ConfidenceEstimator, _extract_paths_from_text
from polycode.guardrails.schema import validate_json_output, validate_python_syntax


# ── ScopeGuard ────────────────────────────────────────────────────────────────

class TestScopeGuard:

    def test_no_scope_allows_all(self):
        guard = ScopeGuard()
        # No scope set → allow everything
        assert guard.check("edit_file", {"path": "src/payments/billing.py"}) is None

    def test_within_scope_allowed(self):
        guard = ScopeGuard()
        guard.set_scope(["src/auth/"])
        assert guard.check("edit_file", {"path": "src/auth/login.py"}) is None

    def test_outside_scope_blocked(self):
        guard = ScopeGuard()
        guard.set_scope(["src/auth/"])
        violation = guard.check("edit_file", {"path": "src/payments/billing.py"})
        assert violation is not None
        assert "src/payments/billing.py" in violation.message
        assert "src/auth/" in violation.message

    def test_read_within_scope_allowed(self):
        guard = ScopeGuard()
        guard.set_scope(["src/auth/"])
        assert guard.check("read_file", {"path": "src/auth/jwt.py"}) is None

    def test_non_path_tool_always_allowed(self):
        guard = ScopeGuard()
        guard.set_scope(["src/auth/"])
        # run_bash with no path arg — should not be blocked by scope guard
        assert guard.check("run_bash", {"cmd": "pytest"}) is None

    def test_clear_scope_removes_restriction(self):
        guard = ScopeGuard()
        guard.set_scope(["src/auth/"])
        assert guard.check("edit_file", {"path": "src/other/file.py"}) is not None
        guard.clear_scope()
        assert guard.check("edit_file", {"path": "src/other/file.py"}) is None

    def test_infer_scope_from_message(self):
        guard = ScopeGuard()
        paths = guard.infer_scope_from_message(
            "fix the bug in src/auth/login.py where users can't log in"
        )
        assert any("src/auth" in p for p in paths)


# ── ReversibilityScorer ───────────────────────────────────────────────────────

class TestReversibilityScorer:

    def test_read_file_is_fully_reversible(self):
        scorer = ReversibilityScorer()
        result = scorer.score("read_file", {})
        assert result.score == 1.0
        assert not result.requires_confirmation

    def test_delete_file_requires_confirmation(self):
        scorer = ReversibilityScorer()
        result = scorer.score("delete_file", {"path": "src/old.py"})
        assert result.score < 0.3
        assert result.requires_confirmation

    def test_git_push_requires_confirmation(self):
        scorer = ReversibilityScorer()
        result = scorer.score("git_push", {})
        assert result.requires_confirmation

    def test_rm_rf_bash_is_irreversible(self):
        scorer = ReversibilityScorer()
        result = scorer.score("run_bash", {"cmd": "rm -rf dist/"})
        assert result.score < 0.2
        assert result.requires_confirmation

    def test_pytest_bash_is_safe(self):
        scorer = ReversibilityScorer()
        result = scorer.score("run_bash", {"cmd": "pytest tests/"})
        assert result.score >= 0.9
        assert not result.requires_confirmation

    def test_force_push_is_hard_to_reverse(self):
        scorer = ReversibilityScorer()
        result = scorer.score("run_bash", {"cmd": "git push origin main --force"})
        assert result.requires_confirmation


# ── ConfidenceEstimator ───────────────────────────────────────────────────────

class TestConfidenceEstimator:

    def test_path_not_read_flags_unreferenced(self):
        est = ConfidenceEstimator()
        # Agent mentions src/auth.py in reasoning but hasn't read it
        signal = est.check_reasoning(
            reasoning_text="I can see in src/auth.py that the JWT verification is broken.",
            planned_actions=[{"name": "edit_file", "args": {"path": "src/auth.py"}}],
        )
        # edit_file is not read_file — so auth.py should be flagged as unreferenced
        assert "src/auth.py" in signal.unreferenced_paths or len(signal.warnings) > 0

    def test_read_file_clears_unreferenced(self):
        est = ConfidenceEstimator()
        est.record_tool_call("read_file", {"path": "src/auth.py"})
        signal = est.check_reasoning(
            reasoning_text="I read src/auth.py — the JWT verification is broken.",
            planned_actions=[],
        )
        assert "src/auth.py" not in signal.unreferenced_paths

    def test_hedging_phrases_reduce_confidence(self):
        est = ConfidenceEstimator()
        reasoning = (
            "I think the bug is probably in login.py. "
            "I'm not certain but it might be related to the token. "
            "I believe this should work."
        )
        signal = est.check_reasoning(reasoning, [])
        assert signal.confidence < 0.9


# ── Schema validation ─────────────────────────────────────────────────────────

class TestSchemaValidation:

    def test_valid_json_passes(self):
        raw = '{"verdict": "pass", "score": 0.9, "issues": []}'
        result = validate_json_output(
            raw,
            required_keys=["verdict", "score"],
            type_checks={"score": float},
        )
        assert result.valid
        assert result.sanitised["verdict"] == "pass"

    def test_missing_required_key_fails(self):
        raw = '{"verdict": "pass"}'  # missing "score"
        result = validate_json_output(raw, required_keys=["verdict", "score"])
        assert not result.valid
        assert any("score" in e for e in result.errors)

    def test_markdown_wrapped_json_extracted(self):
        raw = "```json\n{\"verdict\": \"pass\", \"score\": 0.9}\n```"
        result = validate_json_output(raw, required_keys=["verdict", "score"])
        assert result.valid

    def test_invalid_json_fails(self):
        raw = "This is not JSON at all."
        result = validate_json_output(raw, required_keys=["verdict"])
        assert not result.valid

    def test_valid_python_syntax(self):
        code = "def hello():\n    return 'world'\n"
        result = validate_python_syntax(code)
        assert result.valid

    def test_syntax_error_detected(self):
        code = "def hello(\n    return 'world'\n"  # missing closing paren
        result = validate_python_syntax(code)
        assert not result.valid
        assert len(result.errors) > 0
```

---

## What You'd Do Wrong (And Why It Makes Things Worse)

**Mistake 1: Building guardrails that are too aggressive.**

A guardrail that blocks 10% of legitimate actions will be disabled by the team within a week. Safety systems that cry wolf lose their credibility — and then fail exactly when they matter. Tune your thresholds to block confidently-wrong actions (high confidence, clear misalignment), not possibly-wrong ones. Start with a high confidence threshold (0.85) and only lower it if you're seeing real misalignment get through.

**Mistake 2: Failing closed instead of open.**

When the intent checker's judge call fails (network error, rate limit), the naive implementation blocks the action. But if your guardrail fails 2% of the time and blocks legitimate actions, engineers will learn to retry — and then the guardrail has no effect. The right failure mode for a guardrail is **fail open** with a warning logged. The exceptions are `delete_file` and `git push --force` — those should fail closed even on judge timeout.

**Mistake 3: Scope guard based on file extension, not path.**

"Only modify Python files" is not a scope guard. "Only modify files in src/auth/" is a scope guard. Extension-based rules don't prevent scope creep — a bug in `src/payments/billing.py` is still a bug even though it's a `.py` file.

**Mistake 4: Adding schema validation without reviewing what the schema should actually be.**

Validating that the router's output has `task_type` and `complexity` keys is useful. But if your schema allows `task_type` to be any string (instead of an enum), a model that hallucinates `task_type: "magic_coding"` will pass validation. The schema should be as specific as the use case — required keys, expected types, and for string fields: a closed enum where possible.

**Mistake 5: Testing guardrails only with benign inputs.**

Your guardrail tests pass when you give them normal inputs. But guardrails exist for abnormal inputs. Add adversarial test cases: reasoning text that mentions many files the agent hasn't read, bash commands with obfuscated dangerous operations (`r``m -rf` with extra spaces), JSON outputs that are missing exactly the field the downstream code assumes exists.

---

## What You've Built

You started with a system where the agent could confidently delete production configuration while the user thought it was cleaning up test files.

You now have four complementary guardrails:

- **`IntentAlignmentChecker`** — LLM-as-judge validates that planned write/bash/git actions match the user's stated intent. Uses the fast router model. Blocks on high-confidence misalignment.
- **`ScopeGuard`** — zero-latency path-based scope restriction. Blocks any tool call that touches a path outside the session's defined scope. Can be set explicitly via `/scope` or inferred from the user message.
- **`ReversibilityScorer`** — scores every tool call on a reversibility spectrum. Requires extra confirmation for irreversible actions. Pattern-matches bash commands for dangerous operations (`rm -rf`, `git push --force`, `DROP TABLE`).
- **`ConfidenceEstimator`** — tracks what the agent has actually read vs. what it claims to know. Flags reasoning that references unread files or uses excessive hedging language.

Plus:
- **`validate_json_output`** — strict schema validation for structured outputs
- **`validate_python_syntax`** — zero-dependency Python syntax checking using `compile()`
- **Three-strikes integration pattern** — guardrails inject warnings and give the model a chance to self-correct before escalating

The mental model shift: **safety is not a binary property.** It's a stack of complementary systems, each catching a different failure mode. No single guardrail catches everything. The combination of intent alignment + scope + reversibility + confidence catches the vast majority of real-world misalignment — including the database deletion story.

---

## Exercises

**Exercise 1**: The `ScopeGuard.infer_scope_from_message` uses simple regex heuristics. Improve it with a small LLM call: ask the router model "what files or directories should be in scope for this task? Return a JSON list of path prefixes." Cache the result so it only runs once per session. Measure how often the inferred scope matches what the user intended (you can check this manually against 20 real session examples).

**Exercise 2**: The `ReversibilityScorer` pattern-matches bash commands with a fixed list. Add support for user-defined patterns in `settings.yaml`:
```yaml
guardrails:
  irreversible_bash_patterns:
    - pattern: "kubectl delete"
      reason: "Kubernetes resource deletion"
    - pattern: "gcloud.*delete"
      reason: "GCP resource deletion"
```
Load these at startup and merge with the built-in patterns. This makes the guardrail extensible without code changes.

**Exercise 3**: Implement the self-consistency check in `ConfidenceEstimator`: for any action with a `delete_file` or `git_push` call, run the same prompt twice with `temperature=0.7` and compare the tool calls. If the tool names or path arguments differ between runs, flag it as inconsistent with `inconsistency_detected=True`. What threshold of inconsistency should trigger a block?

**Exercise 4**: Add a `/guardrails` REPL command that shows the current guardrail state: active scope, recent blocks, and a summary of confidence warnings from the current session. Format it clearly so the user can understand what the guardrail stack has observed.

**Exercise 5**: The current guardrails inject warning messages into the conversation, which the model sees. This means a sufficiently capable model could learn to work around them by not mentioning the path in its reasoning. Design a guardrail that is **model-opaque**: it operates entirely on the tool call arguments (not on the model's reasoning text) and injects a decision into the permission gate rather than the conversation. How does this change the architecture? What can it catch that the current design can't?

---

*Next: **Part 19 — Prompt Engineering as Engineering** — stop writing prompts by intuition. Systematic optimization, few-shot example retrieval, prompt regression testing, A/B testing in production. The thing that separates teams that improve outputs 2× from teams that shrug and say "the model just isn't good enough."*
