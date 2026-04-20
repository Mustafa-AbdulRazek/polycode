# Part 2 — The Brain
## Router Agent, Orchestrator, and the ReAct Loop

> **Head First polycode — Part 2**
> Prerequisites: Read Part 1 first. You should already understand tools, permissions,
> and settings before continuing here.

---

## Chapter 0 — The Problem with Naive AI

Let's start with the worst possible way to build an AI coding assistant.

```python
# The naive approach — DO NOT do this
import litellm

def ask_ai(question):
    resp = litellm.completion(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": question}],
    )
    return resp.choices[0].message.content

answer = ask_ai("Fix the bug in my auth.py file")
print(answer)
```

**What's wrong?**

The model has never seen your `auth.py`. It will hallucinate a fix. It will guess
what the file probably looks like. You will get a confident-sounding answer that
is completely wrong.

Now the naive fix:

```python
# Better — but still naive
with open("auth.py") as f:
    code = f.read()

answer = ask_ai(f"Here is auth.py:\n{code}\n\nFix the bug.")
```

**What's wrong now?**

- What if auth.py is 3,000 lines? You just burned your entire context window.
- What if the bug is in a *different* file that auth.py imports?
- What if the fix requires running the tests to verify?
- What if there is no single bug but five related issues in five files?

The naive approach treats the AI like a magic oracle. It is not. It is a reasoning
engine that needs to **explore, discover, act, and verify** — just like a human
engineer would.

That is the ReAct loop.

---

## Chapter 1 — The ReAct Loop (The Central Idea of Everything)

### What does "ReAct" mean?

**Re**asoning + **Act**ing — the two things that alternate in every iteration.

The paper "ReAct: Synergizing Reasoning and Acting in Language Models" (Yao et al.,
2022) showed that LLMs work dramatically better when they are asked to *reason out
loud before acting* rather than acting immediately.

In polycode, every iteration of the orchestrator loop follows this pattern:

```
┌─────────────────────────────────────────────────────────────┐
│                        THE REACT LOOP                        │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  THINK                                               │   │
│  │  "I need to understand the bug. Let me read         │   │
│  │   auth.py and also check recent git history."       │   │
│  └──────────────────────┬───────────────────────────────┘   │
│                         │                                   │
│  ┌──────────────────────▼───────────────────────────────┐   │
│  │  ACT (in parallel)                                   │   │
│  │  → read_file("src/auth.py")                         │   │
│  │  → git_log(max_count=10)                            │   │
│  └──────────────────────┬───────────────────────────────┘   │
│                         │                                   │
│  ┌──────────────────────▼───────────────────────────────┐   │
│  │  OBSERVE                                             │   │
│  │  The file content + git log are returned             │   │
│  │  and appended to the message history.                │   │
│  └──────────────────────┬───────────────────────────────┘   │
│                         │                                   │
│           ┌─────────────▼──────────────┐                   │
│           │  More tool calls needed?   │                   │
│           └────┬───────────────────────┘                   │
│                │ YES                       NO               │
│                └──→  [loop back to THINK]   └──→ [DONE]    │
└─────────────────────────────────────────────────────────────┘
```

This is the entire genius of an AI agent. The model is not given the answer upfront.
It **discovers** what it needs, one step at a time, asking for more information
until it has enough to respond.

### A full example, step by step

**User types:** `"There's a bug in the login function"`

```
ITERATION 1:
  THINK: "I don't know where login is. Let me search the codebase."
  ACT:   search_symbol("login") + file_tree("src/")
  OBSERVE: "Found login() in src/auth/handlers.py at line 42"

ITERATION 2:
  THINK: "Let me read the function and see what's around it."
  ACT:   read_file("src/auth/handlers.py")
  OBSERVE: [500 lines of auth code returned]

ITERATION 3:
  THINK: "I see the bug — the token expiry check compares timestamps wrong.
          Let me also check if there's a test for this."
  ACT:   grep_files("test_login")
  OBSERVE: "Found tests/test_auth.py::test_login_expiry"

ITERATION 4:
  THINK: "I'll fix the bug with a surgical edit, then run the tests."
  ACT:   edit_file(path, old_str="ts > now", new_str="ts < now")
  ACT:   run_bash("pytest tests/test_auth.py -v")
  OBSERVE: "1 passed, 0 failed"

ITERATION 5:
  THINK: "Tests pass. I'll write a summary."
  ACT:   (no tool calls — just text)
  DONE:  "Fixed the timestamp comparison bug in login()..."
```

Notice what happened: the model **never touched a file until iteration 4**. It
explored first. This is how a senior engineer works.

---

## Chapter 2 — The Router Agent (Dispatch Intelligence)

### Theory: The traffic controller problem

Imagine a hospital. A patient arrives. Before they see a doctor, a **triage nurse**
quickly assesses them:
- Broken bone → Orthopedics
- Chest pain → Cardiology
- Prescription refill → General Practice

This triage does not treat the patient. It routes them to the right specialist,
fast. The specialist then has the patient's full attention.

The Router Agent is the triage nurse of polycode.

```
User message arrives
      ↓
Router Agent (fast, cheap: Haiku / qwen-7b)
  - What type of task is this?        → code_generation
  - How complex?                      → medium
  - Does it need vision?              → no
  - Is it privacy-sensitive?          → no
      ↓
  Decision: { model: claude-sonnet, tools: [...], strategy: direct }
      ↓
Orchestrator (the specialist, full power)
  - Has the routing decision
  - Knows which tools to offer
  - Runs the ReAct loop
```

**Why not just use the big model for routing too?**

```
Without Router:
  User message → claude-opus ($15/M tokens) → thinks about what model to use
  Latency: ~2000ms   Cost: expensive   Added value: none

With Router:
  User message → claude-haiku ($0.25/M tokens) → routing decision in JSON
  Latency: ~150ms    Cost: 60x cheaper   Added value: perfect model fit
```

The routing call costs ~$0.000001. Saving even one unnecessary Opus call per day
pays for a million routing calls.

### The file: `src/polycode/agent/router.py`

**Step 1 — The system prompt sent to the Router LLM:**

```python
_ROUTER_SYSTEM = """\
You are a task router for a professional coding assistant called polycode.
Analyse the user's message and return a JSON routing decision — nothing else.

JSON schema:
{
  "task_type": "<one of the task types>",
  "complexity": "low|medium|high",
  "multimodal": false,
  "privacy_sensitive": false,
  "reasoning": "one sentence"
}

Valid task types: code_generation, refactoring, debugging, tracing,
architecture, system_design, math, algorithms, documentation, explanation,
quick_response, research, web_search, multimodal, testing.

Rules:
- "quick_response" for greetings, one-liners, yes/no questions.
- "debugging" when user mentions error, exception, traceback, bug.
- "architecture" when user asks about design, structure, patterns.
- "privacy_sensitive": true if the message mentions passwords, secrets, keys.
- Return ONLY the JSON object, no markdown, no explanation.\
"""
```

**Why return JSON instead of plain text?**

Because we need to *parse* the decision in code. Plain text would require brittle
string parsing. JSON is structured, typed, and reliable.

```python
# What the Router LLM returns:
'{"task_type": "debugging", "complexity": "medium", "multimodal": false, "privacy_sensitive": false, "reasoning": "User mentions a bug in login function"}'

# What we do with it:
raw_decision = json.loads(response)
task_type = raw_decision["task_type"]    # "debugging"
complexity = raw_decision["complexity"]  # "medium"
```

**Step 2 — Calling the Router LLM:**

```python
async def _call_router(user_message: str, router_model_name: str, settings: Settings) -> dict:
    model_def = settings.get_model(router_model_name)

    try:
        resp = await litellm.acompletion(
            model=model_def.model,
            messages=[
                {"role": "system", "content": _ROUTER_SYSTEM},
                {"role": "user",   "content": user_message[:2000]},  # truncate — router doesn't need full message
            ],
            max_tokens=256,    # routing JSON is tiny
            temperature=0.0,   # deterministic — same input = same routing
            timeout=8,         # fail fast — 8 seconds max
        )
        raw = resp.choices[0].message.content or ""

        # Extract JSON even if the model added ```json ... ``` fences
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())

    except Exception as exc:
        log.debug("Router agent failed (%s), using defaults", exc)

    return {}   # ← empty dict = use safe defaults (code_generation, medium)
```

**Important design choices here:**

| Choice | Why |
|---|---|
| `temperature=0.0` | Routing is not creative — same message should always route the same way |
| `timeout=8` | If the router hangs, the user shouldn't wait more than 8s for a response |
| `max_tokens=256` | JSON routing output is ~50 tokens. 256 is generous. |
| `user_message[:2000]` | Router doesn't need the full message — first 2K chars is enough to classify |
| `try/except → return {}` | If routing fails for any reason, fall back gracefully to defaults |
| `re.search(r"\{.*\}")` | Some models wrap JSON in markdown fences — we extract it either way |

**Step 3 — The routing rules engine:**

This is where the magic happens. The `models.yaml` file defines rules like:

```yaml
rules:
  - match:
      task_type: [code_generation, refactoring]
      local: false
    prefer: [claude-sonnet, qwen-coder-32b, gpt-4o]

  - match:
      task_type: [code_generation, refactoring]
      local: true
    prefer: [qwen-coder-32b, qwen-coder-7b]

  - match:
      task_type: [debugging, tracing]
    prefer: [claude-sonnet, gpt-4o, qwen-coder-32b]
```

And the Python engine walks them:

```python
def _select_model(task_type, complexity, multimodal, local, routing_cfg, settings):
    for rule in routing_cfg.rules:          # walk rules top to bottom
        match_criteria = rule.get("match", {})

        # Does the task_type match?
        if "task_type" in match_criteria:
            if task_type not in match_criteria["task_type"]:
                continue                     # skip this rule

        # Does the local flag match?
        if "local" in match_criteria:
            if match_criteria["local"] != local:
                continue                     # skip this rule

        # Rule matches — try preferred models in order
        for name in rule.get("prefer", []):
            m = settings.get_model(name)
            if m is not None:
                return name, m              # FIRST MATCH WINS

    # No rule matched — use default model
    default = settings.default_model_def()
    return default.name, default
```

**"First match wins"** — this is a standard pattern from CSS cascading rules,
firewall rules, and routing tables. Order matters. Put the most specific rules first.

**Step 4 — The RoutingDecision dataclass:**

```python
@dataclass
class RoutingDecision:
    model_name: str        # "claude-sonnet"         ← short key
    model_id: str          # "claude-sonnet-4-6"      ← LiteLLM string
    task_type: str         # "debugging"
    complexity: str        # "medium"
    tools: list[str]       # ["read_file", "grep_files", "run_bash", ...]
    strategy: str          # "direct" or "plan"
    reasoning: str         # "User mentions a bug in login function"
    fallback_model_id: str # "ollama/qwen2.5-coder:7b"  ← if primary fails
```

This object is the "baton" passed from the Router to the Orchestrator. The
Orchestrator never decides which model to use — it trusts the Router's decision.

**Step 5 — Tool selection per task type:**

```python
_TASK_TOOLS: dict[str, list[str]] = {
    "code_generation": [
        "read_file", "read_lines", "write_file", "edit_file",
        "glob_files", "grep_files", "file_tree", "run_bash",
        "git_status", "git_diff",
    ],
    "debugging": [
        "read_file", "read_lines", "grep_files", "search_symbol",
        "run_bash", "git_diff", "git_log", "git_blame", "file_tree",
    ],
    "documentation": [
        "read_file", "read_lines", "glob_files", "grep_files",
        "write_file", "edit_file",
        # NO run_bash — documentation tasks don't need to execute code
    ],
    ...
}
```

**Why restrict tools per task?**

A model offered 30 tools will sometimes use the wrong one just because it's
available. By giving a debugging task only debugging-relevant tools, we:
1. Reduce model confusion
2. Reduce token count in the prompt (each tool schema is ~100 tokens)
3. Reduce surface area for mistakes

This is the **principle of least privilege** applied to AI tools.

---

### There Are No Dumb Questions — Router Edition

**Q: What if the router misclassifies "debug my sort algorithm" as "algorithms"
instead of "debugging"?**

It falls back gracefully. The `_select_model` function always returns *something*
even if no rule matches — the default model. No crash, no error. Just a slightly
suboptimal model choice.

**Q: What's the `local_router_model` for?**

When you run `polycode --local`, you have no internet/API access. You can't use
`claude-haiku` for routing. So we added:

```yaml
routing:
  router_model: claude-haiku          # used when cloud is available
  local_router_model: qwen-coder-7b   # used when --local flag is set
```

And in the router:
```python
router_model_name = (
    routing_cfg.local_router_model if effective_local
    else routing_cfg.router_model
)
```

**Q: Why does `_call_router` silently return `{}` on failure instead of raising?**

Because routing failure should never kill the session. If Haiku is having an outage,
polycode keeps working with default settings. The user might not even notice. This is
"graceful degradation" — a senior engineering principle: fail small, not catastrophically.

---

### Your Turn — Experiment #4

Write a script that tests the router directly:

```python
# test_router.py
import asyncio, sys
sys.path.insert(0, "src")

from polycode.config.settings import get_settings
from polycode.agent.router import route

async def test():
    settings = get_settings()
    test_messages = [
        "Fix the bug in auth.py",
        "Explain what the Router Agent does",
        "Write unit tests for the login function",
        "What is the architecture of this project?",
        "hello",
    ]
    for msg in test_messages:
        decision = await route(msg, settings, force_local=True)
        print(f"\nInput:     {msg}")
        print(f"Task type: {decision.task_type}")
        print(f"Model:     {decision.model_name}")
        print(f"Strategy:  {decision.strategy}")
        print(f"Reasoning: {decision.reasoning}")

asyncio.run(test())
```

Run with: `py -3 test_router.py`

**What to expect:** Each message routes to a different model and task type. Notice
how "hello" routes to `quick_response` and picks the cheapest/fastest model.

---

## Chapter 3 — The Orchestrator (The Core Brain)

### Theory: What is an "iteration"?

Each time the model responds, that is one iteration. An iteration produces either:
- **Tool calls** → run them, send results back, loop
- **No tool calls** → the model is done, return the answer

```
USER MESSAGE ARRIVES
        │
        ▼
┌───────────────────────────────────────────────────┐
│  ITERATION 1                                      │
│  send: [system, user]                             │
│  receive: "I'll read the file" + [read_file call] │
│  run: read_file → gets content                    │
│  append: assistant msg + tool result to messages  │
└───────────────────────────┬───────────────────────┘
                            │
                            ▼
┌───────────────────────────────────────────────────┐
│  ITERATION 2                                      │
│  send: [system, user, assistant, tool_result]     │
│  receive: "Here's what I found..." (no tools)     │
│  → DONE                                           │
└───────────────────────────────────────────────────┘
```

Each iteration sends the ENTIRE message history to the model. The model sees
everything that happened before. This is how it maintains context.

### The file: `src/polycode/agent/orchestrator.py`

**The system prompt — what the model is told about itself:**

```python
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
```

**Why rule 4 ("Never guess — read the file first") is critical:**

Without this rule, a model might try to edit a file based on what it *thinks*
the file contains. The `edit_file(old_str=..., new_str=...)` tool will then fail
because `old_str` doesn't match. By explicitly telling the model to read first,
we save iterations and prevent errors.

### The `run()` method — full annotated walkthrough

```python
async def run(
    self,
    user_message: str,
    messages: list[dict],
    decision: RoutingDecision,
    plan_mode: bool = False,
) -> tuple[str, list[dict]]:
    # ── Step 1: Add user message to history ─────────────────────────────
    messages.append({"role": "user", "content": user_message})

    # ── Step 2: Set up system prompt ─────────────────────────────────────
    system_content = _SYSTEM_PROMPT
    if plan_mode:
        system_content += _PLAN_SUFFIX   # adds plan instructions

    # System message is ALWAYS first. Update it every turn.
    if not messages or messages[0].get("role") != "system":
        messages.insert(0, {"role": "system", "content": system_content})
    else:
        messages[0]["content"] = system_content

    # ── Step 3: Trim huge tool outputs ───────────────────────────────────
    self.ctx.trim_tool_output(messages)
    # A grep that returns 50,000 chars would eat the context window.
    # We truncate tool results to 20,000 chars max.

    # ── Step 4: Get tool schemas for this routing decision ───────────────
    tool_schemas = registry.get_schemas(decision.tools)
    # These are the JSON schemas the LLM uses to know what tools exist.

    # ── Step 5: The ReAct loop ───────────────────────────────────────────
    for iteration in range(MAX_ITERATIONS):   # MAX_ITERATIONS = 60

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
            # ── No tool calls: model is done ─────────────────────────────
            messages.append({"role": "assistant", "content": content})
            return content, messages

        # ── Tool calls: run them and loop back ───────────────────────────
        messages.append({
            "role": "assistant",
            "content": content or None,
            "tool_calls": tool_calls_raw,
        })

        calls = [
            {"id": tc["id"], "name": tc["function"]["name"],
             "args": json.loads(tc["function"]["arguments"] or "{}")}
            for tc in tool_calls_raw
        ]

        tool_results = await registry.dispatch_parallel(calls, self.gate)
        messages.extend(tool_results)

    # If we got here, MAX_ITERATIONS was reached
    return "[max iterations reached]", messages
```

**The message list evolves like this:**

```
[system]
[user: "fix the bug in auth.py"]
    ↓ after iteration 1:
[system]
[user: "fix the bug in auth.py"]
[assistant: "Let me read auth.py" + tool_call: read_file]
[tool: "def login(...):\n    ..."]
    ↓ after iteration 2:
[system]
[user: "fix the bug in auth.py"]
[assistant: tool_call: read_file]
[tool: file content]
[assistant: "Let me run tests" + tool_call: run_bash]
[tool: "1 passed"]
    ↓ after iteration 3:
[system]
[user: "fix the bug in auth.py"]
... (all prior turns)
[assistant: "I fixed the bug by..."]   ← FINAL ANSWER
```

Every message in this list is sent to the model on every call. The model can see
everything that happened. This is the "conversation memory."

---

## Chapter 4 — Streaming (Seeing Tokens As They Arrive)

### Theory: Why streaming matters

Without streaming, the experience is:

```
You: "Refactor the authentication module"
[10 seconds of silence]
Agent: [entire 500-word response appears at once]
```

With streaming:

```
You: "Refactor the authentication module"
Agent: I'll start by reading the... [token arrives]
       current structure of... [token arrives]
       the authentication... [token arrives]
       module to understand... [token arrives]  ← you see progress in real time
```

Streaming is not just a UX nicety. For long-running tasks (minutes), users need
to see progress or they will assume the tool crashed.

### How LiteLLM streaming works

```python
# Non-streaming (gets everything at once):
response = await litellm.acompletion(
    model="claude-sonnet-4-6",
    messages=[...],
    stream=False,    # ← wait for the entire response
)
text = response.choices[0].message.content

# Streaming (gets tokens as they arrive):
response = await litellm.acompletion(
    model="claude-sonnet-4-6",
    messages=[...],
    stream=True,     # ← returns an async generator
    stream_options={"include_usage": True},  # ← get token counts at the end
)

async for chunk in response:    # ← iterate over chunks as they arrive
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="", flush=True)  # print each token immediately
```

Each `chunk` is a small piece of the response. `delta.content` might be
`"I"`, then `" will"`, then `" read"`, then `" the"`, then `" file"`.

### The streaming pipeline in polycode

```
LiteLLM streams a chunk
        │
        ▼
orchestrator._stream_completion()
   - appends delta.content to content_parts
   - calls self._stream_cb(delta.content)  ← the callback
        │
        ▼
repl.py's stream_token() callback
   - calls rend.feed(delta.content)         ← the StreamRenderer
        │
        ▼
display.py's StreamRenderer
   - uses Rich Live to update the terminal display
   - the user sees the token appear immediately
```

```python
# In orchestrator._stream_completion():
async for chunk in response:
    choice = chunk.choices[0] if chunk.choices else None

    # Track usage (arrives in the final chunk)
    if hasattr(chunk, "usage") and chunk.usage:
        input_tokens = chunk.usage.prompt_tokens
        output_tokens = chunk.usage.completion_tokens

    if choice is None:
        continue

    delta = choice.delta

    # Content token → stream to UI
    if delta.content:
        content_parts.append(delta.content)
        if self._stream_cb:
            await self._stream_cb(delta.content)   # ← non-blocking UI update

    # Tool call chunks → accumulate (explained next)
    if getattr(delta, "tool_calls", None):
        _merge_tool_call_chunk(tool_calls_raw, delta.tool_calls)
```

### The hardest part: streaming tool calls

Here is the part that trips up most people building agents. When the model wants to
call a tool, it does NOT send the tool call as one complete JSON object. It streams
it in pieces, like content:

```
Chunk 1: tool_call index=0, id="call_abc123", function.name="read_"
Chunk 2: tool_call index=0, function.name="file"
Chunk 3: tool_call index=0, function.arguments='{"pa'
Chunk 4: tool_call index=0, function.arguments='th"'
Chunk 5: tool_call index=0, function.arguments=': "src/auth.py"}'
```

We must **accumulate** these chunks into a complete tool call before we can
execute it. That's what `_merge_tool_call_chunk` does:

```python
def _merge_tool_call_chunk(
    accumulator: list[dict],
    chunk_tool_calls: list[Any],
) -> None:
    """
    Merges streaming tool-call delta chunks into a complete tool-call dict.

    The accumulator grows as chunks arrive. At stream end, each entry
    in the accumulator is a complete tool call ready to execute.
    """
    for tc in chunk_tool_calls:
        idx = tc.index   # which tool call (models can request multiple)

        # Ensure the accumulator has a slot for this index
        while len(accumulator) <= idx:
            accumulator.append({
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""}
            })

        acc = accumulator[idx]

        # Append each piece as it arrives (string concatenation)
        if tc.id:
            acc["id"] = tc.id
        if tc.function and tc.function.name:
            acc["function"]["name"] += tc.function.name       # "read_" + "file"
        if tc.function and tc.function.arguments:
            acc["function"]["arguments"] += tc.function.arguments  # '{"pa' + 'th"' + ...
```

After the stream ends, `accumulator` contains:
```python
[{
    "id": "call_abc123",
    "type": "function",
    "function": {
        "name": "read_file",
        "arguments": '{"path": "src/auth.py"}'
    }
}]
```

Now we can `json.loads(tc["function"]["arguments"])` and actually call the tool.

---

### There Are No Dumb Questions — Orchestrator Edition

**Q: What is `MAX_ITERATIONS = 60`?**

Safety net. A buggy model could theoretically call tools forever — read a file,
think, read it again, think, read it again... The limit stops infinite loops.
60 iterations is generous for any reasonable task. If you hit it, something is wrong
with the model's reasoning.

**Q: What happens if `json.loads(tc["function"]["arguments"])` fails?**

```python
try:
    args = json.loads(tc["function"]["arguments"] or "{}")
except json.JSONDecodeError:
    args = {}    # ← empty args, tool gets called with nothing
```

We catch the error and pass empty args. The tool will usually return an error
message ("path is required"), the model reads that, and self-corrects on the
next iteration. Graceful degradation again.

**Q: Why does the orchestrator not know which model to use?**

Because it was deliberately designed not to. The Orchestrator receives a
`RoutingDecision` and calls `decision.model_id`. This is **separation of concerns**:
the Router thinks about models; the Orchestrator thinks about execution.
If you want to change routing logic, you only touch `router.py`.

**Q: What is `fallback_model`?**

```python
async def _call_llm(self, model, messages, tools, fallback_model=""):
    try:
        return await self._stream_completion(model, messages, tools)
    except Exception as exc:
        log.warning("Primary model '%s' failed: %s", model, exc)
        if fallback_model and fallback_model != model:
            return await self._stream_completion(fallback_model, messages, tools)
        raise
```

If the primary model fails (API down, rate limit, timeout), we automatically retry
with the fallback model. The user sees no error — the response just comes from a
different model. This is **automatic resilience**.

---

## Chapter 5 — Context Management (The Goldfish Problem)

### Theory: Context windows and why they matter

Every LLM has a **context window** — the maximum number of tokens it can process
at once. Think of it as working memory.

```
Claude Sonnet:   200,000 tokens ≈ 150,000 words ≈ ~300 pages
GPT-4o:          128,000 tokens ≈ 96,000 words ≈ ~192 pages
qwen-coder-7b:   32,768 tokens  ≈ 24,000 words ≈ ~48 pages
```

Now, every turn of conversation we send the ENTIRE message history to the model.
After 50 turns of a complex coding session:
- Each turn might be 2,000 tokens of messages + tool results
- That's 100,000 tokens just for history
- Plus the new question
- Plus the repo map
- = potentially over the limit

**What happens when you exceed the context window?**

```
If you send 210,000 tokens to a 200,000 token model:
  → API error: "context length exceeded"
  → Session crashes
  → All history is lost
```

The `ContextManager` prevents this.

### The file: `src/polycode/agent/context.py`

**Token estimation:**

```python
@staticmethod
def estimate_tokens(text: str) -> int:
    """Heuristic: ~4 characters per token."""
    return max(1, len(text) // 4)
```

**Why not use the real tokenizer?**

The real tokenizer (like `tiktoken` for GPT models) is accurate but:
- Different tokenizers for different models
- Adds a heavyweight dependency
- Adds latency

The `chars / 4` heuristic is accurate to within ~20%. For the purpose of deciding
"should I summarize yet?" — that's more than good enough.

**The three-tier budget:**

```python
context_window: int = 200_000       # total tokens available
summarise_threshold: float = 0.70   # trigger summarizer at 70% full
response_budget: float = 0.08       # reserve 8% for model's response

def available_tokens(self, messages: list[dict]) -> int:
    used = self.messages_token_count(messages)
    reserved = int(self.context_window * self.response_budget)
    return max(0, self.context_window - used - reserved)
```

```
context_window = 200,000 tokens
                 │
    ┌────────────┴────────────────────────────────────┐
    │  History (grows with each turn)     │ Reserved   │
    │                                     │  8% for    │
    │  [system] [user] [assistant] [tool] │  response  │
    │                                     │  = 16,000  │
    │  At 70% full = 140,000 tokens       │  tokens    │
    │  → trigger rolling summarizer       │            │
    └─────────────────────────────────────────────────┘
```

**`trim_tool_output` — preventing context explosion:**

Imagine this chain:
1. `run_bash("pip list")` returns 10,000 characters of package names
2. `grep_files("TODO")` finds 5,000 matches × 100 chars = 500,000 chars
3. `read_file("big_log.txt")` returns 200,000 chars

Without trimming, one turn could blow the entire context window.

```python
def trim_tool_output(self, messages: list[dict], max_tool_chars: int = 20_000):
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

The model sees the first 20,000 chars plus a note saying there was more. In
practice, the first 20K chars is usually all that matters — if `grep` found 5,000
matches, the model doesn't need all of them.

**`inject_summary` — rolling compression:**

```python
def inject_summary(self, messages: list[dict], summary: str, keep_recent: int = 10):
    system_msgs = [m for m in messages if m["role"] == "system"]
    conv_msgs   = [m for m in messages if m["role"] != "system"]

    # Keep only the most recent 10 conversation turns
    recent = conv_msgs[-keep_recent:]

    summary_msg = {
        "role": "system",
        "content": "## Previous conversation summary\n\n" + summary
    }

    return system_msgs + [summary_msg] + recent
```

Before compression:
```
[system: 500 tokens]
[user turn 1: 200 tokens]
[assistant turn 1: 300 tokens]
[tool result 1: 2000 tokens]
... × 40 more turns = ~100,000 tokens
[user turn 41: 150 tokens]
[assistant turn 41: 200 tokens]
```

After rolling summarization:
```
[system: 500 tokens]
[system: SUMMARY of turns 1-31 in 2,000 tokens]   ← 90,000 tokens → 2,000 tokens
[user turn 32: 200 tokens]   ← keep the 10 most recent turns
... × 9 more recent turns
[user turn 41: 150 tokens]
[assistant turn 41: 200 tokens]
```

**90,000 tokens of history compressed to 2,000.** The model still knows what
happened — it's just in summary form rather than full verbatim history.

### The `TokenUsage` dataclass — your receipt

```python
@dataclass
class TokenUsage:
    input_tokens: int = 0    # tokens WE sent (messages, tool schemas, system prompt)
    output_tokens: int = 0   # tokens the MODEL generated (costs 5-10x more)
    tool_tokens: int = 0     # tokens of tool results (we sent, counted in input)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.tool_tokens

    def estimate_cost(self, model: str) -> float:
        rates = _COST_TABLE.get(model, (3.0, 15.0))  # (input_rate, output_rate)
        in_cost  = (self.input_tokens  / 1_000_000) * rates[0]
        out_cost = (self.output_tokens / 1_000_000) * rates[1]
        return in_cost + out_cost
```

**Why output tokens cost more:**

Generating tokens requires computation. Reading them (input) is cheaper. A model
like Sonnet charges $3/M input but $15/M output — **5x more** for what it writes.
This is why tools like `/summarize` and smart context management save real money.

**The cost table:**

```python
_COST_TABLE: dict[str, tuple[float, float]] = {
    "claude-opus-4-6":           (15.0, 75.0),   # expensive — use for complex tasks
    "claude-sonnet-4-6":          (3.0,  15.0),   # balanced — default workhorse
    "claude-haiku-4-5-20251001":  (0.25,  1.25),  # cheap — router, summarizer
    "gpt-4o":                     (5.0,  15.0),
    "gpt-4o-mini":                (0.15,  0.60),  # very cheap
    "gemini/gemini-2.0-flash":    (0.10,  0.40),  # cheapest cloud option
    # Local models — free (you pay electricity, not API)
}
```

---

## Chapter 6 — Plan Mode (Showing Your Work Before Doing It)

### Theory: Why plan before acting?

Some tasks are risky. If an agent starts editing files immediately, you might not
realize it was going to do something wrong until it's too late. Plan mode adds a
checkpoint:

```
Plan Mode OFF (default):
  You:   "Refactor the auth module"
  Agent: [immediately starts reading + editing files]

Plan Mode ON (/plan):
  You:   "Refactor the auth module"
  Agent: Here's my plan:
         1. Read src/auth/ to understand current structure
         2. Extract token validation into a separate function
         3. Update all callers
         4. Run tests
         ---plan-end---
  You:   [y/n] y
  Agent: [now starts executing]
```

### How plan mode works in the code

**Step 1 — The plan suffix added to the system prompt:**

```python
_PLAN_SUFFIX = """

PLAN MODE ACTIVE:
Before using any tools, produce a numbered plan:
  1. Step one
  2. Step two
  …

End the plan with the line: "---plan-end---"
Wait for user approval. Do not call tools until approved.\
"""
```

The model reads this and obeys. The `---plan-end---` marker is the signal we
detect to know "the plan is complete, wait for user."

**Step 2 — Detection in the ReAct loop:**

```python
# In orchestrator.run(), inside the for loop:
if (plan_mode or decision.strategy == "plan") and "---plan-end---" in content:
    approved = await self._await_plan_approval(content)

    if not approved:
        # User said no — cancel and explain
        final_answer = "Plan was cancelled. Let me know what you'd like to change."
        break

    # User approved — strip plan mode, continue executing
    plan_mode = False
    messages[0]["content"] = _SYSTEM_PROMPT   # remove the plan suffix
```

**Step 3 — The approval prompt:**

```python
async def _await_plan_approval(self, plan_content: str) -> bool:
    plan_text = plan_content.split("---plan-end---")[0].strip()
    print(f"\n{plan_text}\n")
    raw = await asyncio.to_thread(
        input,
        "  Execute this plan? [Y]es / [n]o / [e]dit: ",
    )
    return raw.strip().lower() in ("", "y", "yes")
```

`asyncio.to_thread` runs the blocking `input()` call in a thread so it doesn't
freeze the async event loop.

---

## Chapter 7 — The Full System (Wiring Everything Together)

### From `repl.py` — how all the pieces connect

The REPL (`src/polycode/cli/repl.py`) is the conductor. Here's the essential
sequence it runs on every user turn:

```python
async def _process_turn(raw_input, state, orchestrator, settings):
    # 1. Expand @file mentions
    user_message = _expand_at_mentions(raw_input)
    # "@auth.py" → "\n```\n# auth.py\n...\n```\n"

    # 2. Route — ask the Router Agent
    decision = await route(
        user_message=user_message,
        settings=settings,
        force_model=state.force_model,    # user typed /model X
        force_local=state.local_mode,     # user typed /local
    )
    state.current_decision = decision

    # 3. Update context window size for this specific model
    model_def = settings.get_model(decision.model_name)
    if model_def:
        state.ctx_mgr.context_window = model_def.context_window

    # 4. Show the user what routing decided (the [model | task] header)
    display.show_routing(decision.model_name, decision.task_type, decision.reasoning)

    # 5. Run the Orchestrator
    with display.StreamRenderer(display.console) as rend:
        async def _cb(token: str):
            rend.feed(token)    # stream each token to the terminal
        orchestrator._stream_cb = _cb

        _, state.messages = await orchestrator.run(
            user_message=user_message,
            messages=state.messages,
            decision=decision,
            plan_mode=state.plan_mode,
        )

    # 6. Show cost summary
    display.show_cost_summary(state.usage.format_summary(decision.model_id))
```

**Then back in the main loop:**

```python
# Check if context needs rolling summarization
if ctx_mgr.should_summarise(state.messages):    # >70% full?
    summary_text = await summarizer.rolling_summarise(state.messages, settings)
    state.messages = ctx_mgr.inject_summary(state.messages, summary_text)

# Auto-save every 10 turns
if turn_count % AUTO_SAVE_EVERY == 0:
    await _auto_save(state, settings)
```

**The complete data flow for one turn:**

```
User presses Enter
        ↓
@-file expansion
        ↓
route() → RoutingDecision
        ↓
orchestrator.run()
        ├── _call_llm() → streams tokens → _stream_cb() → terminal
        ├── _merge_tool_call_chunk() → assembles tool calls from stream
        ├── dispatch_parallel() → PermissionGate → tools run
        └── loop until no tool calls
        ↓
show_cost_summary()
        ↓
should_summarise()? → rolling_summarise() → inject_summary()
        ↓
turn_count % 10 == 0? → _auto_save()
        ↓
Next iteration of while True loop
```

---

## Chapter 8 — Complexity Levels: Beginner → Senior

You have now read the entire agent core. Here's how to think about it at increasing
levels of depth:

### Level 1 — Beginner (you understand this now)

```
User types → Router classifies → Orchestrator runs tools in a loop → Answer appears
```

### Level 2 — Intermediate (look for these patterns in the code)

- The `messages` list is the model's memory — it grows with every turn
- `asyncio.gather()` makes tool calls parallel — order doesn't change, speed does
- `@tool` decorator auto-generates JSON schemas — DRY principle
- The undo stack is a LIFO (stack) — pop to undo, push on every edit

### Level 3 — Advanced (ask yourself these questions)

- Why does the Orchestrator update `messages[0]` instead of inserting a new system message?
  (Answer: LLM APIs typically expect exactly one system message, at index 0.)
- Why is `temperature=0.0` for the router but default temperature for the orchestrator?
  (Answer: routing is deterministic; coding requires some creativity.)
- Why does `_merge_tool_call_chunk` concatenate strings instead of replacing?
  (Answer: the model sends tool call data in pieces — each chunk is partial JSON.)
- Why are tool results sent as `role: "tool"` not `role: "user"`?
  (Answer: OpenAI tool-use protocol — models are trained to expect `tool` role for tool results.)

### Level 4 — Senior (architecture trade-offs)

- **Coupling**: the Router and Orchestrator are decoupled by `RoutingDecision`. You could
  replace the entire routing algorithm without touching the orchestrator.
- **Extensibility**: adding a new tool only requires the `@tool` decorator — no changes
  to router, orchestrator, or permissions needed.
- **Resilience**: every external call has `try/except` that degrades gracefully.
  The system never crashes on a single failure.
- **Token economics**: input costs 5x less than output. This drives design decisions:
  give the model a good system prompt (input) so it doesn't need to think out loud as
  much (output).
- **The streaming-vs-batch trade-off**: streaming adds complexity (chunk merging for
  tool calls) but is worth it because latency perception matters more than raw speed.

---

## Chapter 9 — Part 2 Summary

```
router.py        → classifies task, picks model + tools in <200ms
orchestrator.py  → ReAct loop: THINK → ACT (parallel tools) → OBSERVE → repeat
context.py       → token budget, tool output trimming, rolling compression
repl.py          → wires them all together, handles streaming, triggers summarizer
```

### The patterns you can reuse anywhere

| Pattern | Concept | Reuse when... |
|---|---|---|
| `temperature=0.0` for classification | Deterministic LLM calls | Anywhere you need consistent structured output |
| `re.search(r"\{.*\}", raw)` | JSON extraction from LLM output | Any LLM that might wrap JSON in markdown |
| `try/except → return {}` fallback | Graceful degradation | Any external service call |
| `asyncio.gather(*tasks)` | Parallel async | Any set of independent I/O operations |
| String concatenation for streamed chunks | Stream accumulation | Any streaming API (SSE, WebSocket) |
| `while len(accumulator) <= idx: append` | Index-safe accumulation | Streaming data with out-of-order indices |
| `chars / 4` token estimate | Fast heuristic | When exact tokenization is too expensive |
| First-match routing rules | Rule engines | Access control, feature flags, A/B routing |

---

## What's Next — Part 3 Preview

Part 3 covers **Memory** — how polycode remembers what happened across sessions:

- `repomap.py` — the symbol index that gives the model a map of your whole codebase
  (27 files, 196 symbols, injected at startup for ~10K tokens)
- `summarizer.py` — the Summarizer Agent that compresses sessions into structured JSON
- `session.py` — saving, loading, and resuming sessions
- `project_ctx.py` — AGENT.md and .polycodeignore — project-level instructions

---

*Part 2 complete. The agents are alive. Read the code in `src/polycode/agent/` —
it is exactly what was described in these pages.*
