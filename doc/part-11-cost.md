# Part 11 — Cost Management & Optimisation

## Act as a senior technical educator. Write in a progressive, engaging, conversational tone — real-world analogies, junior-developer friendly, end-to-end mentoring. No dry jargon.

---

## Phase 1 — The Bill Nobody Planned For

Picture this: you build a brilliant AI coding agent. You demo it to your team on Friday. It's fast, smart, and everyone loves it. On Monday morning you open your API dashboard and see a $400 charge for the weekend.

What happened?

Agentic systems are **multiplier systems**. Every user turn triggers:

- A routing call (cheap, ~200 tokens)
- An orchestrator call (medium, ~2–10K tokens)
- Multiple tool calls in the ReAct loop (each one feeds back into context, growing it)
- Possibly a summarizer call (another model invocation)
- Possibly subagent calls (multiply everything above)

A single "explain this codebase" request can easily consume **50,000 tokens** across all those calls. At Opus pricing ($15 / 1M input tokens), that's $0.75 per user turn. If ten developers use it all day, you're burning $7.50 per hour.

Cost management in agents isn't a nice-to-have. It's a survival skill.

In this part you'll learn:
- How polycode tracks spending in real time (the `TokenUsage` and `budget_guard` system)
- The 80% / 95% downgrade strategy — automatic cost brakes
- The single most impactful cost lever: routing cheap tasks to cheap models
- Three token-efficiency patterns that reduce cost without sacrificing quality
- How to add prompt caching for a 50%–90% cost reduction on repeated context

All of this is grounded in code you already own: `context.py`, `router.py`, `models.yaml`, and `budget_guard.py`.

---

## Phase 2 — What Are You Actually Paying For?

Before optimising, understand the cost structure. Every model invoice has two line items: **input tokens** and **output tokens**.

Output tokens cost more — the model has to think to produce them. Input tokens are cheaper because they're mostly just memory lookup.

In agentic sessions, the ratio is surprising:

```
Typical session token breakdown:
  Input tokens:  ~80%   (system prompt + history + tool results)
  Output tokens: ~20%   (model reasoning + tool calls + final answer)
```

The largest input token cost is **context growth**: every tool result gets appended to `messages`, and every subsequent LLM call reads all of it again. A read_file tool returning 500 lines adds ~1,500 tokens that every future iteration in the same session must pay for.

Let's look at how polycode tracks this. The `TokenUsage` dataclass in `context.py` separates the three categories:

```python
# context.py:33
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
```

Notice the three-way split. Most token accounting only tracks `input + output`. polycode also tracks `tool_tokens` — the tokens that tool results consume as context. This third category is often the biggest, and it's the one most systems ignore.

Now look at how costs are estimated:

```python
# context.py:20
_COST_TABLE: dict[str, tuple[float, float]] = {
    "claude-opus-4-6":              (15.0, 75.0),
    "claude-sonnet-4-6":             (3.0,  15.0),
    "claude-haiku-4-5-20251001":     (0.25,  1.25),
    "gpt-4o":                        (5.0,  15.0),
    "gpt-4o-mini":                   (0.15,  0.60),
    "deepseek/deepseek-r1":          (0.55,  2.19),
    "gemini/gemini-2.0-flash":       (0.10,  0.40),
}

def estimate_cost(self, model: str) -> float:
    if model.startswith("ollama/"):
        return 0.0
    rates = _COST_TABLE.get(model, (3.0, 15.0))
    in_cost = (self.input_tokens / 1_000_000) * rates[0]
    out_cost = (self.output_tokens / 1_000_000) * rates[1]
    return in_cost + out_cost
```

The `(input_rate, output_rate)` tuple is the USD cost per 1 million tokens. The `ollama/` prefix check returns `0.0` for local models — they run on your hardware, so there's no per-token charge.

The `/cost` command in the REPL calls `usage.format_summary(model)` to print this in real time:

```
Tokens: 23,400  (in 18,200 / out 2,800 / tool 2,400)  Est. cost: $0.0601
```

You now know exactly where the money is going, every turn.

---

## Phase 3 — The Cost Guard: Automatic Budget Brakes

The `cost_guard` section in `models.yaml` defines three thresholds:

```yaml
# models.yaml:207
cost_guard:
  daily_budget_usd: 10.0
  at_80_percent: downgrade_one_tier   # opus→sonnet, sonnet→haiku
  at_95_percent: local_only           # all requests to Ollama
```

Think of it like a car with two levels of cruise control. When you hit 80% of the fuel budget, the car automatically shifts to a more efficient gear. At 95%, it switches to the electric engine entirely (local models) to guarantee you reach the destination.

The implementation lives in `budget_guard.py` (introduced in Part 10):

```python
# src/polycode/agent/budget_guard.py

import json
from datetime import date
from pathlib import Path

SPEND_FILE = Path(".polycode/daily_spend.json")

def record_spend(amount_usd: float) -> None:
    """Add `amount_usd` to today's running total."""
    data = _load()
    today = str(date.today())
    data[today] = data.get(today, 0.0) + amount_usd
    _save(data)

def get_today_spend() -> float:
    return _load().get(str(date.today()), 0.0)

def check_budget(daily_budget: float) -> dict:
    """
    Returns {"action": "normal"|"downgrade"|"local_only",
             "utilisation": 0.0..1.0}
    """
    spent = get_today_spend()
    utilisation = spent / daily_budget if daily_budget > 0 else 0.0
    if utilisation >= 0.95:
        return {"action": "local_only",   "utilisation": utilisation}
    if utilisation >= 0.80:
        return {"action": "downgrade",    "utilisation": utilisation}
    return         {"action": "normal",   "utilisation": utilisation}
```

The orchestrator checks this at the start of every turn. Notice the return structure: `action` is a string, not an exception. This is intentional — the caller decides what to do with the signal, which keeps budget logic out of the model-selection code.

How the `downgrade` action works:

```python
# Called inside router.py after routing decision is made
budget = check_budget(settings.routing.daily_budget_usd)

if budget["action"] == "local_only":
    force_local = True  # re-run routing with local models
elif budget["action"] == "downgrade":
    decision = _downgrade_one_tier(decision, settings)
```

The `_downgrade_one_tier` function walks a priority ladder:

```python
_TIER_LADDER = ["claude-opus", "claude-sonnet", "claude-haiku", "gpt-4o", "gpt-4o-mini"]

def _downgrade_one_tier(decision: RoutingDecision, settings: Settings) -> RoutingDecision:
    """Replace the selected model with the next cheaper tier."""
    try:
        idx = _TIER_LADDER.index(decision.model_name)
        if idx < len(_TIER_LADDER) - 1:
            new_name = _TIER_LADDER[idx + 1]
            new_def = settings.get_model(new_name)
            if new_def:
                decision.model_name = new_name
                decision.model_id = new_def.model
    except ValueError:
        pass  # model not in ladder — leave as-is
    return decision
```

The result: Opus work silently moves to Sonnet, Sonnet work moves to Haiku, and you never exceed budget. The user gets a slightly less powerful model, but they still get an answer.

---

## Phase 4 — The Single Biggest Lever: Routing Cheap Tasks to Cheap Models

Here is the most important cost insight of this entire part:

**Most agent tasks do not need your most expensive model.**

Look at the task-type distribution in a typical day of coding work:

| Task Type | Frequency | Needs Expensive Model? |
|---|---|---|
| `quick_response` (greetings, clarifications) | ~30% | No |
| `explanation` (how does X work?) | ~20% | No |
| `documentation` (write a docstring) | ~10% | No |
| `debugging` (find the bug) | ~20% | Sometimes |
| `code_generation` (write new feature) | ~10% | Sometimes |
| `architecture` (design a system) | ~5% | Yes |
| `refactoring` (change across files) | ~5% | Sometimes |

If you serve all of these with Claude Opus, you're using a $15/MTok model for "hello" messages and docstring generation. That's like hiring a principal engineer to alphabetise your email inbox.

The Router Agent exists precisely to prevent this. Let's see the routing rules for `quick_response` and `explanation`:

```yaml
# models.yaml:176
- match:
    task_type: [documentation, explanation]
  prefer: [claude-haiku, gemma4, gpt-4o-mini]

- match:
    task_type: [quick_response]
  prefer: [claude-haiku, gemma4, qwen-coder-7b]
```

`claude-haiku` costs $0.25 / $1.25 per MTok (input/output). That's **12x cheaper than Sonnet** and **60x cheaper than Opus**. Routing 50% of your traffic to Haiku pays for itself almost immediately.

The routing decision itself costs almost nothing — the router call is capped at `max_tokens=256` at Haiku rates:

```python
# router.py:222
resp = await litellm.acompletion(
    model=model_def.model,
    messages=[...],
    max_tokens=256,          # tiny — we only need the JSON classification
    temperature=0.0,
    timeout=8,
)
```

A 256-token routing call at Haiku prices costs $0.0000003. Even if you run routing on every single turn, a hundred turns a day costs $0.00003 in routing overhead. Rounding error.

The ROI calculation for intelligent routing:

```
Without routing (all Sonnet, 100 turns/day):
  avg 5,000 tokens/turn × $3.00/MTok = $1.50/day

With routing (50% Haiku, 50% Sonnet):
  50 turns × 5,000 × $0.25/MTok = $0.0625
  50 turns × 5,000 × $3.00/MTok = $0.75
  Total: $0.8125/day
  Saving: 46%
```

Half the cost, same quality — because Haiku is genuinely good at explanations and documentation.

---

## Phase 5 — Minimum Tool Sets as a Token Efficiency Strategy

Tool schemas live in the messages sent to the model. Every tool you include in the `tools` parameter adds ~100–200 tokens of JSON schema to every LLM call in the ReAct loop.

Look at the full default tool set:

```python
# router.py:75
_DEFAULT_TOOLS = [
    "read_file", "read_lines", "write_file", "edit_file",
    "glob_files", "grep_files", "file_tree", "run_bash",
    "git_status", "git_diff", "git_log", "search_symbol",
    "git_commit", "git_branch",
    "get_repo_map", "find_symbol",
]
```

16 tools × ~150 tokens each = **2,400 tokens of pure schema overhead per iteration**. If the ReAct loop runs 5 iterations, that's 12,000 tokens of schema that the model must read every single time.

Now compare to `quick_response`:

```python
# router.py:62
"quick_response": [],   # no tools — answer directly without reading files
"explanation":    [],   # same — conversational answers need no tools
```

Zero tools. Zero schema tokens. A pure conversational turn costs almost nothing in schema overhead.

This is the same principle that appears in `_TASK_TOOLS` throughout router.py:

```python
"research": [
    "read_file", "glob_files", "grep_files", "run_bash",
    "fetch_url", "web_search", "get_repo_map", "find_symbol",
],
"web_search": ["fetch_url", "web_search"],    # ← only 2 tools
```

`web_search` needs exactly two tools. No `write_file`, no `git_commit`, no `run_bash`. Every tool you exclude is ~150 tokens you don't pay for, every iteration, every turn.

**Design principle**: give the model the minimum tool set that can complete the task. The router enforces this automatically. If you're adding tools, ask: "does this task type genuinely need this tool?"

---

## Phase 6 — Context Window Economics

Context growth is the silent cost killer. Let's trace what happens to a long session:

```
Turn 1:   system(500) + user(50)                    = 550 tokens
Turn 2:   system(500) + user(50) + assistant(200)    = 750 tokens
          + user(50) + read_file result(2000)        = 2,800 tokens
Turn 3:   everything above + new user(50)            = 2,850 tokens
Turn 10:  cumulative context                         ≈ 15,000 tokens
Turn 20:  cumulative context                         ≈ 35,000 tokens
```

Every LLM call reads the entire `messages` list. By turn 20, you're paying 35,000 input tokens per call even if you're only asking a one-line question.

polycode has two defences against context explosion.

**Defence 1: Tool Output Trimming**

In `context.py:131`, the `trim_tool_output` function hard-caps any single tool result at 20,000 characters:

```python
def trim_tool_output(
    self, messages: list[dict], max_tool_chars: int = 20_000
) -> list[dict]:
    for msg in messages:
        if msg.get("role") == "tool":
            content = msg.get("content", "")
            if len(content) > max_tool_chars:
                msg["content"] = (
                    content[:max_tool_chars]
                    + f"\n… [truncated — {len(content) - max_tool_chars} chars omitted]"
                )
    return messages
```

This is called at the top of every orchestrator iteration. A tool that returns 200K of raw text (like reading a large log file) won't silently inflate your context window.

**Defence 2: Rolling Summarisation**

When context utilisation hits 70% of the model's context window, the Summarizer Agent compresses the oldest 50% of conversation turns into a ~500-token summary, then replaces them:

```python
# context.py:119
def should_summarise(self, messages: list[dict]) -> bool:
    return self.utilisation(messages) >= self.summarise_threshold  # 0.70

def inject_summary(
    self, messages: list[dict], summary: str, keep_recent: int = 10
) -> list[dict]:
    system_msgs = [m for m in messages if m["role"] == "system"]
    conv_msgs   = [m for m in messages if m["role"] != "system"]

    recent = conv_msgs[-keep_recent:]  # keep the last 10 turns verbatim

    summary_msg = {
        "role": "system",
        "content": "## Previous conversation summary\n\n" + summary + "...",
    }

    return system_msgs + [summary_msg] + recent
```

The summarizer call itself has a cost. But it's a one-time spend that saves you from exponentially growing context costs for the rest of the session. At 70% utilisation, the math usually works out: one Haiku summarization call (~$0.002) saves ten or twenty future Sonnet calls from reading bloated context (~$0.05+ each).

The `utilisation` method gives you visibility into this:

```python
# context.py:114
def utilisation(self, messages: list[dict]) -> float:
    used = self.messages_token_count(messages)
    return used / self.context_window
```

You can surface this in the `/cost` command to show users when they're approaching summarisation threshold.

---

## Phase 7 — Session Resume: The Free Lunch

One of the most underrated cost optimisations in polycode is already built in: **structured session summaries replace replaying full history on resume**.

Without a summarizer, resuming a session means:

```
# Naive resume
messages = load_all_messages()   # 200 turns = 80,000 tokens
# User asks a one-line question
# Model reads 80,000 tokens before answering
```

polycode's resume path injects a ~2,000-token briefing instead:

```python
# session.py:141
def build_resume_context(self) -> str:
    lines = [
        f"## Resuming session {self.session_id}",
        f"Started: {self.created_at[:19]}  |  Branch: {self.git_branch or 'unknown'}",
        "",
    ]
    if self.summary:
        s = self.summary
        if s.narrative:    lines += ["### What happened", s.narrative, ""]
        if s.current_state: lines += ["### Current state", s.current_state, ""]
        if s.next_steps:
            lines.append("### Next steps")
            lines += [f"  {i+1}. {step}" for i, step in enumerate(s.next_steps)]
        # ... files changed, open issues, git diff
    return "\n".join(lines)
```

This 2,000-token context replaces 80,000 tokens of history. For a 200-turn session, that's a **40x token reduction** on the first turn of every resumed session.

The token cost of producing the summary at session end (one Haiku call, ~2,000 tokens in, ~500 tokens out) is recovered within the first resumed message.

---

## Phase 8 — Prompt Caching: 50–90% Cost Reduction

This is the single biggest cost lever for production deployments, and it's available today on both Anthropic and OpenAI APIs.

**The concept**: if you send the same large block of text at the start of every API call (your system prompt, AGENT.md, the repo map), the API can cache it server-side. Cached tokens are charged at ~10% of the normal input rate.

For polycode, the system prompt is sent on every single iteration of the ReAct loop. Look at the orchestrator:

```python
# orchestrator.py:147
if not messages or messages[0].get("role") != "system":
    messages.insert(0, {"role": "system", "content": system_content})
```

The system prompt (`_SYSTEM_PROMPT` + optional `_PLAN_SUFFIX`) is at position 0 in every LLM call. It never changes within a session. This is the **perfect candidate for prompt caching**.

**How to enable Anthropic prompt caching in polycode**:

LiteLLM supports Anthropic's caching API via the `cache_control` field on message content:

```python
# src/polycode/agent/orchestrator.py — enhanced system prompt injection

def _build_system_messages(
    self,
    system_content: str,
    context_prefix: str = "",
) -> list[dict]:
    """
    Build system messages with cache_control markers for Anthropic prompt caching.
    The system prompt and any large context (repo map, AGENT.md) are marked
    as cacheable. Only dynamic content (session summary, user history) is left uncached.
    """
    parts = []

    # Large static context — mark for caching (charged at 10% rate after first call)
    if context_prefix:
        parts.append({
            "type": "text",
            "text": context_prefix,
            "cache_control": {"type": "ephemeral"},  # Anthropic cache directive
        })

    # System prompt — also static per session
    parts.append({
        "type": "text",
        "text": system_content,
        "cache_control": {"type": "ephemeral"},
    })

    return [{"role": "system", "content": parts}]
```

The `cache_control: {"type": "ephemeral"}` field tells Anthropic: "keep this cached for 5 minutes". If the next API call sends the same content with the same cache marker, you pay only ~10% of the normal input cost for those tokens.

**Real numbers on a typical session**:

```
System prompt:  ~500 tokens
AGENT.md:       ~800 tokens
Repo map:       ~3,000 tokens
Total cacheable: ~4,300 tokens per iteration

Without caching (10 iterations):
  4,300 × 10 × $3.00/MTok = $0.129

With caching (1 cache write + 9 reads at 10%):
  4,300 × 1  × $3.75/MTok = $0.016  (cache write is slightly more expensive)
  4,300 × 9  × $0.30/MTok = $0.012
  Total: $0.028
  Saving: 78%
```

78% reduction on the repeating context, just by adding `cache_control` markers.

**OpenAI prompt caching** is simpler — it happens automatically for prompts longer than 1,024 tokens that share the same prefix. You don't need to change any code, but you should ensure your static context always comes first in the messages list (which polycode already does).

---

## Phase 9 — Token-Efficient Tool Design

Tool results are injected into context as `role: tool` messages. Every byte you return from a tool becomes a token you pay for, every subsequent iteration.

Three patterns for token-efficient tools:

### Pattern 1: Return summaries, not full content

Before:
```python
@tool(permission="auto", description="Read a file")
def read_file(path: str) -> str:
    return Path(path).read_text()  # could be 50,000 chars
```

After:
```python
@tool(permission="auto", description="Read a file, optionally limiting line range")
def read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
    lines = Path(path).read_text().splitlines()
    subset = lines[start_line - 1 : end_line]
    suffix = ""
    if end_line < len(lines):
        suffix = f"\n… [{len(lines) - end_line} more lines, use start_line/end_line to read more]"
    return "\n".join(subset) + suffix
```

The model learns to request specific line ranges rather than reading entire files. This turns a potential 50K-token read into a precise 200-line (~600 token) read.

### Pattern 2: Structured output over prose

Before (from a hypothetical `run_tests` tool):
```
Test suite started at 14:32:11
Running test_auth.py ... ✓ (0.23s)
Running test_models.py ... ✗ FAILED
[long traceback]
Running test_views.py ... ✓ (0.11s)
Ran 47 tests in 3.2s. 1 failed.
```

After (structured):
```json
{
  "passed": 46,
  "failed": 1,
  "failures": [
    {
      "test": "test_models.py::test_user_create",
      "error": "AssertionError: expected 'admin' got 'user'",
      "line": 42
    }
  ]
}
```

The structured version is ~60% shorter and more actionable. The model doesn't need prose to understand what failed.

### Pattern 3: Paginated results for large outputs

```python
@tool(
    permission="auto",
    description="Search files for a pattern. Returns up to 50 matches with file:line."
)
def grep_files(
    pattern: str,
    directory: str = ".",
    max_results: int = 50,
) -> str:
    # ... search logic ...
    if len(results) == max_results:
        return "\n".join(results) + f"\n… results capped at {max_results}. Narrow your pattern."
    return "\n".join(results)
```

Cap results at a sensible limit (50 lines for grep, 200 lines for file reads). Include a hint that tells the model how to get more if needed. This keeps tool results predictable in size.

---

## Phase 10 — The Complete Cost Optimisation Stack

Pull all the levers together. Here's the full picture of where polycode saves money:

```
┌────────────────────────────────────────────────────────────────────┐
│                    COST OPTIMISATION STACK                         │
│                                                                    │
│  Layer 1: Routing (biggest impact, already built)                  │
│  ─────────────────────────────────────────────────                 │
│  quick_response / explanation / documentation                      │
│  → routed to Haiku ($0.25/MTok) not Sonnet ($3.00/MTok)           │
│  → 12x cheaper for ~50% of traffic                                 │
│                                                                    │
│  Layer 2: Minimum Tool Sets (saves schema tokens)                  │
│  ─────────────────────────────────────────────────                 │
│  quick_response: 0 tools    → saves ~2,400 tokens/iter             │
│  web_search: 2 tools        → saves ~2,100 tokens/iter             │
│  code_generation: 10 tools  → saves ~900 tokens/iter               │
│                                                                    │
│  Layer 3: Tool Output Trimming (caps context growth)               │
│  ─────────────────────────────────────────────────                 │
│  trim_tool_output: 20K char cap on all tool results                │
│  bash output: 20K cap in bash.py                                   │
│  → prevents runaway context from large file reads / command output │
│                                                                    │
│  Layer 4: Rolling Summarisation (keeps long sessions cheap)        │
│  ─────────────────────────────────────────────────                 │
│  At 70% context utilisation → summarise oldest 50% of turns        │
│  → trades one cheap summariser call for cheaper all future calls   │
│                                                                    │
│  Layer 5: Session Resume (avoids replaying history)                │
│  ─────────────────────────────────────────────────                 │
│  Structured JSON summary → 2K-token briefing replaces full history │
│  → 40x reduction on resumed-session first turn                     │
│                                                                    │
│  Layer 6: Prompt Caching (reduces static context cost 78%)         │
│  ─────────────────────────────────────────────────                 │
│  cache_control on system prompt + AGENT.md + repo map              │
│  → 10% rate after first call in any 5-minute window                │
│                                                                    │
│  Layer 7: Daily Budget Guard (safety net)                          │
│  ─────────────────────────────────────────────────                 │
│  80% utilisation → downgrade one tier                              │
│  95% utilisation → local-only (Ollama, free)                       │
│                                                                    │
│  Layer 8: --local mode (zero cloud spend)                          │
│  ─────────────────────────────────────────────────                 │
│  Full routing to Ollama models                                     │
│  → $0.00/day, hardware cost only                                   │
└────────────────────────────────────────────────────────────────────┘
```

### Realistic Cost Projection

Let's model a team of 5 developers using polycode throughout a work day (100 turns each, 500 turns total):

```
Without any optimisations (all Sonnet, no caching):
  avg 8,000 tokens/turn × 500 × $3.00/MTok = $12.00/day

With all 8 layers active:
  Layer 1 (routing):      ~$5.50  (50% traffic to Haiku)
  Layer 2 (min tools):    savings folded into token count
  Layer 3 (trimming):     ~$4.80  (fewer oversize reads)
  Layer 4 (summarisation):~$3.50  (shorter contexts in long sessions)
  Layer 5 (resume):       ~$3.20  (no full-history reloads)
  Layer 6 (caching):      ~$0.80  (80% of static tokens cached)
  ─────────────────────────────────────────────────────────────────
  Final estimate:          ~$0.80/day
  Total saving:            ~93%
```

From $12 to $0.80 for the same 500 turns. That's not theoretical — each layer has a real, measurable impact on the API invoice.

---

## Phase 11 — Practical Workflow: Monitoring Your Costs

**Step 1: Check the `/cost` command output after a session**

```
$ polycode
> /cost

Session summary:
  Turns: 12
  Tokens: in 45,230 / out 4,800 / tool 8,100 = 58,130 total
  Model: claude-sonnet-4-6
  Est. cost: $0.2086

Daily budget: $10.00
Today's spend: $1.43  (14.3% utilised)
```

This shows you which sessions are expensive and why.

**Step 2: Identify expensive turns in the audit log**

```bash
# Find turns with high tool call counts (more tools = more context growth)
grep '"tool_call"' .polycode/audit.log | \
  python -c "
import json, sys, collections
counts = collections.Counter()
for line in sys.stdin:
    d = json.loads(line)
    counts[d.get('tool', 'unknown')] += 1
for tool, n in counts.most_common(10):
    print(f'{n:4d}  {tool}')
"
```

If `read_file` appears 40 times in one session, the model is re-reading the same files. The fix is either read_lines with specific ranges, or injecting the file into context once and referring to it.

**Step 3: Watch context utilisation in real time**

Add a context utilisation indicator to the REPL status bar. In `repl.py`:

```python
# Add to the prompt prefix
util = context_mgr.utilisation(messages)
bar_fill = int(util * 10)
bar = "█" * bar_fill + "░" * (10 - bar_fill)
ctx_indicator = f"[ctx {bar} {util:.0%}]"
```

Seeing "ctx ████░░░░░░ 40%" lets you know when you're approaching the summarisation trigger.

**Step 4: Audit model selection after suspicious sessions**

If a session was unexpectedly expensive, check which model was used:

```bash
# The session JSON records model_used
cat .polycode/sessions/$(ls -t .polycode/sessions/ | head -1) | \
  python -c "import json,sys; d=json.load(sys.stdin); print(d['model_used'])"
```

If it shows `claude-opus-4-6` for a 50-turn debugging session, something bypassed the router (maybe a `/model` override was left set). The fix is `/model auto` to return control to the Router Agent.

---

## Phase 12 — Adding a New Model on a Budget

You can add a new model without writing any Python. Open `models.yaml` and add an entry:

```yaml
# Add a budget cloud model — great for quick_response routing
gpt-4o-nano:
  model: gpt-4o-mini          # the actual LiteLLM model string
  provider: openai
  context_window: 128000
  strengths: [quick_response, documentation, summarization]
  cost_tier: low              # signals to the budget guard that this is cheap
```

Then add it to the routing rules:

```yaml
- match:
    task_type: [quick_response]
  prefer: [claude-haiku, gpt-4o-nano, qwen-coder-7b]  # ← added here
```

And to the fallback chain:

```yaml
fallback_chain:
  - claude-sonnet
  - gpt-4o-nano    # ← added: if Sonnet fails, try this before the local model
  - qwen-coder-7b
```

That's it. The Router Agent, the budget guard, and the fallback chain all pick it up automatically on the next run. No code changes needed.

---

## Phase 13 — Cost vs Quality Trade-offs (The Honest Truth)

Not all cost savings are free. Here's the honest trade-off table:

| Optimisation | Cost Saving | Quality Impact |
|---|---|---|
| Route `quick_response` to Haiku | High | None — Haiku is great at this |
| Route `explanation` to Haiku | High | Minimal — slightly less depth |
| Route `code_generation` to Haiku | Medium | Noticeable — use Haiku for simple tasks only |
| Route `architecture` to Haiku | High | Significant — don't do this |
| --local mode (Qwen 7B) | Very high | Moderate — local models are capable but slower |
| Trim tool output at 20K chars | Medium | Low — the model rarely needs more |
| Rolling summarisation | Medium | Slight loss of exact conversation details |
| Prompt caching | High | None — identical content, just cached |

The key insight: **quality impact correlates with task complexity**. For simple tasks (greetings, documentation, explanations), cheap models are genuinely good enough. For complex tasks (architecture, multi-file refactors), you want the best model regardless of cost.

The Router Agent knows this. Its routing rules map task type to quality tier, so simple tasks get cheap models and complex tasks get capable ones — automatically, every turn.

---

## Summary

Cost management in agent systems comes down to a simple truth: **most tokens go to waste**. You're paying for the same system prompt over and over. You're paying for tool results nobody read after the first iteration. You're paying for full session history when a 2,000-token summary would do.

polycode addresses all of this in layers:

1. **Route cheap tasks to cheap models** — the biggest lever, 12x cost difference
2. **Use minimum tool sets** — every unused tool schema is overhead
3. **Cap tool output size** — prevent runaway context from large reads
4. **Summarise long sessions** — rolling compression keeps costs flat
5. **Compress session history on resume** — structured summaries replace full replay
6. **Cache the static context** — 78% reduction on repeated prompt tokens
7. **Enforce daily budget limits** — automatic downgrade and local fallback
8. **Local-only mode when zero cost matters** — Ollama runs on your hardware

None of this requires sacrificing quality where it counts. The expensive models still handle architecture, complex debugging, and multi-file refactors. The cheap models handle the 50% of traffic that's just conversation.

That's the art of running AI agents at scale: spend the money where it buys something, and recover it everywhere else.

---

*Part 12 continues with Production Deployment: how to package polycode as a proper service — Docker containers, structured JSON logging, health checks, and the monitoring metrics that tell you when something is wrong before your users notice.*
