# Part 0.5 — Build Your First Agent: Zero to Working in Eight Steps

> **Read Part -1 before this. Then read this before Part 0.**
>
> Part 0 is about *thinking*. This part is about *doing*.
> You will build a real, working agent from a completely blank directory —
> no frameworks, no boilerplate, no "trust me it works." Every line gets written
> by you. Every concept gets demonstrated by running code that you break on purpose
> and then fix.
>
> By the end, you will have built something that genuinely works. Then Part 0 will
> explain *why* you made the decisions you made. The order matters: hands first,
> theory second.

---

## What You'll Need

```bash
mkdir my-first-agent
cd my-first-agent
pip install litellm httpx
```

Set your API key in the terminal:

```bash
# On Mac/Linux:
export ANTHROPIC_API_KEY="sk-ant-..."

# On Windows (PowerShell):
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

That's it. No project structure yet — you'll start with a single file and build up from there.

---

## Step 1 — Just Talk to an LLM (12 Lines)

Before agents, before tools, before anything — let's just send a message to an LLM and get a reply. Create a file called `step1.py`:

```python
# step1.py
import litellm

response = litellm.completion(
    model="claude-haiku-4-5-20251001",
    messages=[
        {"role": "user", "content": "What is the capital of France?"}
    ],
)

print(response.choices[0].message.content)
```

Run it:

```bash
python step1.py
# → Paris is the capital of France.
```

This is the foundation. Everything else is built on top of this one call.

**Let's understand what we sent:**

`messages` is a list of turns in a conversation. Each turn has two fields: `role` and `content`. Right now we have one user turn. The LLM replies as the `assistant`.

**Break it on purpose.** Change the model name to something fake:

```python
model="not-a-real-model",
```

Run it. You'll see `litellm.exceptions.NotFoundError` or similar. Good — now you know what a bad model name looks like. Change it back.

---

## Step 2 — Keep a Conversation Going (Multi-turn Memory)

An LLM has no memory between calls. Every call starts fresh. If you want it to remember what you said, you have to send the entire conversation history every time. Create `step2.py`:

```python
# step2.py
import litellm

# Start with an empty conversation
messages = []

questions = [
    "My name is Alex. Remember that.",
    "What is 10 + 15?",
    "What is my name?",   # ← can it remember from two turns ago?
]

for question in questions:
    # Add the user's message to history
    messages.append({"role": "user", "content": question})

    response = litellm.completion(
        model="claude-haiku-4-5-20251001",
        messages=messages,    # ← send EVERYTHING every time
    )

    reply = response.choices[0].message.content

    # Add the assistant's reply to history too
    messages.append({"role": "assistant", "content": reply})

    print(f"User: {question}")
    print(f"Bot:  {reply}\n")
```

Run it. The third answer should mention "Alex" — because the conversation history you're sending includes the first turn where you introduced yourself.

**Break it on purpose.** After getting the reply, comment out the line that adds the reply to history:

```python
# messages.append({"role": "assistant", "content": reply})
```

Run again. Ask "What is my name?" — now it won't remember, because the history is broken (it has user turns with no assistant replies, which is malformed). Fix it.

**What you just learned**: the LLM is stateless. *You* are responsible for memory. The `messages` list is your agent's memory. Lose it, and the agent forgets everything.

---

## Step 3 — Give the LLM a Tool (The First Real Agent Behaviour)

Right now the LLM can only answer from training data. It can't read files, run commands, or check the time. Tools change that. Create `step3.py`:

```python
# step3.py
import json
import litellm
from datetime import datetime

# ── Define a tool ──────────────────────────────────────────────────────────────
# A tool has two parts:
#   1. The actual Python function that does the work
#   2. A JSON description so the LLM knows when and how to call it

def get_current_time() -> str:
    """Returns the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# The JSON description — this is what the LLM reads
TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "Get the current date and time.",
        "parameters": {
            "type": "object",
            "properties": {},   # no arguments needed
            "required": [],
        },
    },
}

# ── The agent loop ─────────────────────────────────────────────────────────────
messages = [{"role": "user", "content": "What time is it right now?"}]

response = litellm.completion(
    model="claude-haiku-4-5-20251001",
    messages=messages,
    tools=[TIME_TOOL],      # ← give the LLM the menu of tools
    tool_choice="auto",     # ← let it decide when to use them
)

choice = response.choices[0]
print("LLM response type:", choice.finish_reason)
print("Tool calls:", choice.message.tool_calls)
```

Run it. You'll see something like:

```
LLM response type: tool_calls
Tool calls: [ChatCompletionMessageToolCall(id='...', function=Function(name='get_current_time', arguments='{}'), type='function')]
```

The LLM didn't answer "I don't know". It said "I want to call `get_current_time`." But we haven't *called* it yet. That's our job. Update `step3.py`:

```python
# step3.py — full version with tool dispatch

import json
import litellm
from datetime import datetime

def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "Get the current date and time.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

messages = [{"role": "user", "content": "What time is it right now?"}]

# Round 1: LLM asks to call a tool
response = litellm.completion(
    model="claude-haiku-4-5-20251001",
    messages=messages,
    tools=[TIME_TOOL],
    tool_choice="auto",
)

choice = response.choices[0]

# The LLM wants to call a tool
if choice.finish_reason == "tool_calls":
    tool_call = choice.message.tool_calls[0]
    print(f"LLM wants to call: {tool_call.function.name}")

    # Step 1: Add the LLM's "I want to call a tool" turn to history
    messages.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
        ],
    })

    # Step 2: Actually call our Python function
    args = json.loads(tool_call.function.arguments or "{}")
    result = get_current_time(**args)
    print(f"Tool returned: {result}")

    # Step 3: Add the tool result to history
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,     # must match the id from step 1
        "content": result,
    })

    # Round 2: LLM now has the real time — it gives the final answer
    response2 = litellm.completion(
        model="claude-haiku-4-5-20251001",
        messages=messages,
        tools=[TIME_TOOL],
    )
    print("\nFinal answer:", response2.choices[0].message.content)
```

Run it. You should see the current time in the answer.

**The three-message dance** — memorise this structure:

```
Turn 1 (you → LLM):
  {"role": "user", "content": "What time is it?"}

Turn 2 (LLM → you):
  {"role": "assistant", "content": null, "tool_calls": [{name, args, id}]}

Turn 3 (you → LLM, showing the result):
  {"role": "tool", "tool_call_id": <same id>, "content": "2026-04-18 09:15:00"}

Turn 4 (LLM → you, final answer):
  {"role": "assistant", "content": "It is currently 9:15 AM on April 18th, 2026."}
```

The `tool_call_id` is the handshake — it must match between turn 2 and turn 3, so the LLM knows which tool result corresponds to which request.

**Break it on purpose.** Change the `tool_call_id` in turn 3 to a random string:

```python
"tool_call_id": "wrong_id_here",
```

Run it. You'll get an API error about mismatched IDs. Fix it.

---

## Step 4 — The Loop (Replace the Two Separate Calls with a While Loop)

Step 3 has two hardcoded `litellm.completion` calls. That's fine for one tool call, but what if the LLM needs to call three tools in sequence? You'd need three calls. What if you don't know how many? You need a loop.

Create `step4.py`:

```python
# step4.py — the ReAct loop

import json
import litellm
from datetime import datetime
from pathlib import Path

# ── Tools ──────────────────────────────────────────────────────────────────────

def get_current_time() -> str:
    """Return the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def read_file(path: str) -> str:
    """Read the contents of a file."""
    p = Path(path)
    if not p.exists():
        return f"[error] File not found: {path}"
    return p.read_text(encoding="utf-8", errors="replace")[:1000]

# Map: tool name → Python function
TOOL_FUNCTIONS = {
    "get_current_time": get_current_time,
    "read_file": read_file,
}

# Tool descriptions for the LLM
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file from the filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."}
                },
                "required": ["path"],
            },
        },
    },
]

# ── The loop ───────────────────────────────────────────────────────────────────

def run_agent(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]

    for iteration in range(10):    # safety cap — never loop forever
        print(f"\n[iteration {iteration + 1}]")

        response = litellm.completion(
            model="claude-haiku-4-5-20251001",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        choice = response.choices[0]

        # ── Case 1: LLM is done, return the answer ─────────────────────────────
        if choice.finish_reason != "tool_calls":
            return choice.message.content or ""

        # ── Case 2: LLM wants to call one or more tools ────────────────────────
        tool_calls = choice.message.tool_calls
        print(f"  LLM wants to call {len(tool_calls)} tool(s):")

        # Add the assistant's tool-call turn to history
        messages.append({
            "role": "assistant",
            "content": choice.message.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        })

        # Call each tool and add its result
        for tc in tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            print(f"    → {name}({args})")

            fn = TOOL_FUNCTIONS.get(name)
            if fn is None:
                result = f"[error] Unknown tool: {name}"
            else:
                try:
                    result = fn(**args)
                except Exception as exc:
                    result = f"[error] {type(exc).__name__}: {exc}"

            print(f"    ← {result[:80]}...")

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })

        # Loop back — the LLM will see the tool results and continue

    return "[max iterations reached — something went wrong]"


# ── Try it ─────────────────────────────────────────────────────────────────────

# Test 1: time question (uses get_current_time)
print("=" * 50)
print(run_agent("What time is it?"))

# Test 2: file question (uses read_file)
# Create a test file first
Path("notes.txt").write_text("Meeting at 3pm. Bring the budget report.")
print("=" * 50)
print(run_agent("What does the file notes.txt say?"))

# Test 3: multi-step question (might use both tools)
print("=" * 50)
print(run_agent("What time is it, and what does notes.txt say?"))
```

Run all three tests. Watch iteration numbers — test 3 might take two iterations if the LLM calls both tools before giving the final answer, or one if it calls them together.

**This loop is the heart of every agent ever built.** The while-loop, the tool dispatch, the message history management — polycode's orchestrator is this loop, made production-ready. But the loop itself hasn't changed.

---

## Step 5 — Feel the Loop Breaking (Debugging Practice)

Before moving on, deliberately break the loop in three different ways and observe what happens. This builds debugging intuition you'll need in Part 9.

**Break 1: Forget to add tool results to messages**

In `step4.py`, comment out the block that adds tool results:

```python
# messages.append({
#     "role": "tool",
#     "tool_call_id": tc.id,
#     "content": str(result),
# })
```

Run it. The LLM will keep calling the same tool over and over until you hit the iteration cap — because it never sees the result, so it always thinks it still needs to call the tool. This is called a **tool call loop**. It's one of the most common bugs in agent systems.

**Break 2: Forget to add the assistant's tool-call turn**

Comment out the block that adds the assistant turn (the one with `tool_calls`), but keep the tool result. Run it. You'll get an API error — the API sees a `role: tool` message with no preceding `role: assistant` + `tool_calls` message to match it.

**Break 3: Remove the iteration cap**

Change `range(10)` to `range(1000)` and give it a question where the tool always returns something suspicious (like an empty string). Watch the LLM potentially loop. Then add the cap back — always cap your loops.

Fix all three breaks before continuing.

---

## Step 6 — Make It Async (The Real-World Version)

Everything so far uses synchronous `litellm.completion`. In production, agents wait for slow things: API calls, file reads, shell commands. Synchronous waiting blocks everything. We need async.

This is not a rewrite — it's just adding `async`/`await` in the right places. Create `step6.py`:

```python
# step6.py — async agent with streaming output

import asyncio
import json
import litellm
from datetime import datetime
from pathlib import Path


# ── Tools (unchanged) ──────────────────────────────────────────────────────────

def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def read_file(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return f"[error] File not found: {path}"
    return p.read_text(encoding="utf-8", errors="replace")[:1000]

TOOL_FUNCTIONS = {
    "get_current_time": get_current_time,
    "read_file": read_file,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."}
                },
                "required": ["path"],
            },
        },
    },
]


# ── Async agent loop with streaming ───────────────────────────────────────────

async def run_agent(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]
    final_answer = ""

    for iteration in range(10):
        # Use acompletion (async) + streaming
        content_parts = []
        tool_calls_raw = []
        finish_reason = ""

        response_stream = await litellm.acompletion(
            model="claude-haiku-4-5-20251001",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            stream=True,                              # ← stream tokens as they arrive
        )

        print("  ", end="", flush=True)

        async for chunk in response_stream:
            choice = chunk.choices[0] if chunk.choices else None
            if choice is None:
                continue

            delta = choice.delta
            finish_reason = choice.finish_reason or finish_reason

            # Text token — print it immediately as it arrives
            if delta.content:
                content_parts.append(delta.content)
                print(delta.content, end="", flush=True)

            # Tool call chunk — accumulate (arrives in pieces)
            if getattr(delta, "tool_calls", None):
                for tc in delta.tool_calls:
                    idx = tc.index
                    while len(tool_calls_raw) <= idx:
                        tool_calls_raw.append({
                            "id": "", "type": "function",
                            "function": {"name": "", "arguments": ""},
                        })
                    acc = tool_calls_raw[idx]
                    if tc.id:
                        acc["id"] = tc.id
                    if tc.function and tc.function.name:
                        acc["function"]["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        acc["function"]["arguments"] += tc.function.arguments

        content = "".join(content_parts)

        # No tool calls → final answer
        if not tool_calls_raw:
            print()   # newline after streamed content
            final_answer = content
            break

        # Tool calls → dispatch them
        print(f"\n  [calling {len(tool_calls_raw)} tool(s)]")

        messages.append({
            "role": "assistant",
            "content": content or None,
            "tool_calls": tool_calls_raw,
        })

        for tc in tool_calls_raw:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}

            fn = TOOL_FUNCTIONS.get(name)
            if fn is None:
                result = f"[error] Unknown tool: {name}"
            elif asyncio.iscoroutinefunction(fn):
                result = await fn(**args)
            else:
                # Run sync functions in a thread so they don't block the event loop
                result = await asyncio.to_thread(fn, **args)

            print(f"  [{name}] → {str(result)[:80]}")

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": str(result),
            })

    return final_answer


async def main():
    Path("notes.txt").write_text("Sprint review Friday 3pm. Bring the velocity chart.")

    questions = [
        "What time is it?",
        "What does notes.txt say?",
        "Summarise the time and the contents of notes.txt in one sentence.",
    ]

    for q in questions:
        print(f"\n{'─' * 50}")
        print(f"You: {q}")
        print("Bot: ", end="")
        answer = await run_agent(q)
        print()


asyncio.run(main())
```

Run it. Watch the tokens stream to your terminal in real time — the answer appears character by character as the LLM generates it, just like Claude's web UI.

**The only things that changed from step4:**
- `litellm.completion` → `litellm.acompletion` (async version)
- `for chunk in response_stream` → `async for chunk in response_stream`
- Tool dispatch uses `await asyncio.to_thread(fn, **args)` for synchronous functions

That's the async upgrade. The logic is identical.

---

## Step 7 — Add a System Prompt (Give the Agent a Personality and Rules)

Right now the agent has no instructions beyond "help the user". Real agents have a system prompt that defines their role, their rules, and their output format. Create `step7.py` — add a system message at position 0:

```python
# step7.py — agent with system prompt

import asyncio, json, litellm
from datetime import datetime
from pathlib import Path

SYSTEM_PROMPT = """\
You are NotesBot, a helpful assistant that manages a user's notes.

Your tools:
  - read_file: read the contents of a notes file
  - get_current_time: find out the current time

Rules:
  1. Think out loud before calling tools — one short sentence of reasoning.
  2. After using a tool, briefly explain what you found before giving the final answer.
  3. Keep answers concise — the user is busy.
  4. If a file doesn't exist, say so clearly. Don't make up content.

Output format:
  Start with your reasoning (one sentence).
  Then give the answer.
  End with the source (e.g., "Source: notes.txt, last checked at 09:15")
"""

def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def read_file(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return f"[error] File not found: {path}"
    return p.read_text(encoding="utf-8", errors="replace")[:1000]

TOOL_FUNCTIONS = {"get_current_time": get_current_time, "read_file": read_file}

TOOLS = [
    {"type": "function", "function": {
        "name": "get_current_time", "description": "Get current time.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
]

async def run_agent(user_message: str) -> str:
    # System message comes first — always position 0
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_message},
    ]

    for _ in range(10):
        content_parts, tool_calls_raw, finish_reason = [], [], ""

        stream = await litellm.acompletion(
            model="claude-haiku-4-5-20251001",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            stream=True,
        )

        async for chunk in stream:
            choice = chunk.choices[0] if chunk.choices else None
            if not choice: continue
            delta = choice.delta
            finish_reason = choice.finish_reason or finish_reason
            if delta.content:
                content_parts.append(delta.content)
                print(delta.content, end="", flush=True)
            if getattr(delta, "tool_calls", None):
                for tc in delta.tool_calls:
                    idx = tc.index
                    while len(tool_calls_raw) <= idx:
                        tool_calls_raw.append({"id":"","type":"function","function":{"name":"","arguments":""}})
                    acc = tool_calls_raw[idx]
                    if tc.id: acc["id"] = tc.id
                    if tc.function and tc.function.name: acc["function"]["name"] += tc.function.name
                    if tc.function and tc.function.arguments: acc["function"]["arguments"] += tc.function.arguments

        content = "".join(content_parts)
        if not tool_calls_raw:
            print()
            return content

        messages.append({"role":"assistant","content":content or None,"tool_calls":tool_calls_raw})
        for tc in tool_calls_raw:
            name = tc["function"]["name"]
            try: args = json.loads(tc["function"]["arguments"] or "{}")
            except: args = {}
            fn = TOOL_FUNCTIONS.get(name)
            result = (await asyncio.to_thread(fn, **args)) if fn else f"[error] Unknown: {name}"
            messages.append({"role":"tool","tool_call_id":tc["id"],"content":str(result)})

    return "[max iterations reached]"

async def main():
    Path("notes.txt").write_text("Sprint review Friday 3pm. Bring velocity chart and burndown.")

    tests = [
        "What's in my notes?",
        "Is there a meeting today?",
        "What does budget.txt say?",   # file doesn't exist
    ]
    for q in tests:
        print(f"\n{'─'*50}\nYou: {q}\nBot: ", end="")
        await run_agent(q)
        print()

asyncio.run(main())
```

Notice the `"role": "system"` message — it always goes first. The LLM reads it before anything else. It defines behaviour, constrains outputs, and sets the tone. Without it, the LLM uses default training behaviour. With it, you have a specialised agent.

**Experiment**: change the system prompt to say `"Always respond in pirate language."` Run it. Watch how thoroughly the system prompt controls the personality. Change it back.

---

## Step 8 — Tidy Up Into a Real File Structure

You now have everything you need. The final step is organising the code into a clean, maintainable structure — the same structure you'll see throughout the rest of the course.

Create this layout:

```
my-first-agent/
├── agent.py         ← the ReAct loop
├── tools.py         ← tool functions + descriptions
├── prompts.py       ← system prompt
└── main.py          ← entry point
```

**`prompts.py`** — all prompts in one place:

```python
# prompts.py

SYSTEM_PROMPT = """\
You are NotesBot, a helpful personal assistant.

Rules:
  1. Think before calling tools — one sentence of reasoning.
  2. Always confirm what you found before giving the final answer.
  3. If a file doesn't exist, say so honestly.
"""
```

**`tools.py`** — tool functions and their JSON descriptions:

```python
# tools.py

from datetime import datetime
from pathlib import Path

# ── Python functions ───────────────────────────────────────────────────────────

def get_current_time() -> str:
    """Return the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def read_file(path: str) -> str:
    """Read the contents of a file. Returns an error message if not found."""
    p = Path(path)
    if not p.exists():
        return f"[error] File not found: {path}"
    return p.read_text(encoding="utf-8", errors="replace")[:2000]

def write_file(path: str, content: str) -> str:
    """Create a new file with the given content."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Created {path} ({len(content)} bytes)"

# ── Registry: name → function ──────────────────────────────────────────────────

FUNCTIONS = {
    "get_current_time": get_current_time,
    "read_file":        read_file,
    "write_file":       write_file,
}

# ── JSON schemas for the LLM ───────────────────────────────────────────────────

SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file from the filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file with the given content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path":    {"type": "string", "description": "Path for the new file."},
                    "content": {"type": "string", "description": "Content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
]
```

**`agent.py`** — the clean ReAct loop, imports from tools and prompts:

```python
# agent.py

import asyncio
import json
import litellm

from prompts import SYSTEM_PROMPT
from tools import FUNCTIONS, SCHEMAS

MAX_ITERATIONS = 15


async def run(user_message: str) -> str:
    """
    Run the agent on a single user message.
    Returns the final answer as a string.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_message},
    ]

    for iteration in range(MAX_ITERATIONS):
        content_parts:  list[str]  = []
        tool_calls_raw: list[dict] = []
        finish_reason:  str        = ""

        stream = await litellm.acompletion(
            model="claude-haiku-4-5-20251001",
            messages=messages,
            tools=SCHEMAS,
            tool_choice="auto",
            stream=True,
        )

        async for chunk in stream:
            choice = chunk.choices[0] if chunk.choices else None
            if not choice:
                continue
            delta        = choice.delta
            finish_reason = choice.finish_reason or finish_reason

            if delta.content:
                content_parts.append(delta.content)
                print(delta.content, end="", flush=True)  # stream to terminal

            if getattr(delta, "tool_calls", None):
                for tc in delta.tool_calls:
                    while len(tool_calls_raw) <= tc.index:
                        tool_calls_raw.append({
                            "id": "", "type": "function",
                            "function": {"name": "", "arguments": ""},
                        })
                    acc = tool_calls_raw[tc.index]
                    if tc.id:                             acc["id"]                      += tc.id
                    if tc.function and tc.function.name:      acc["function"]["name"]      += tc.function.name
                    if tc.function and tc.function.arguments: acc["function"]["arguments"] += tc.function.arguments

        content = "".join(content_parts)

        # ── No tool calls → final answer ───────────────────────────────────────
        if not tool_calls_raw:
            print()
            return content

        # ── Tool calls → dispatch ──────────────────────────────────────────────
        messages.append({
            "role": "assistant",
            "content": content or None,
            "tool_calls": tool_calls_raw,
        })

        for tc in tool_calls_raw:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}

            fn = FUNCTIONS.get(name)
            if fn is None:
                result = f"[error] Unknown tool: {name}"
            elif asyncio.iscoroutinefunction(fn):
                result = await fn(**args)
            else:
                result = await asyncio.to_thread(fn, **args)

            print(f"\n  [{name}({', '.join(f'{k}={v!r}' for k,v in args.items())})]",
                  flush=True)

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": str(result),
            })

    return "[max iterations reached]"
```

**`main.py`** — the entry point that starts everything:

```python
# main.py

import asyncio
from pathlib import Path
import agent

# Seed some sample data
Path("notes.txt").write_text(
    "TODO:\n- Review PR #42\n- Meeting with design team, Thursday 2pm\n- Update README"
)

async def main():
    print("NotesBot ready. Type your question (Ctrl+C to quit).\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue

        print("Bot: ", end="", flush=True)
        await agent.run(question)
        print()

asyncio.run(main())
```

Run it:

```bash
python main.py
```

Try these questions:
- `"What's in my notes?"`
- `"Create a file called shopping.txt with: milk, bread, eggs"`
- `"Read shopping.txt and summarise it"`
- `"What time is it and what do I need to do today?"`

You now have a **working, interactive, multi-tool agent** in four files. It streams. It handles errors. It has a system prompt. It loops correctly.

---

## Step 9 — Connecting What You Built to polycode

Look at what you have and what polycode has. They're the same thing at different scales:

```
YOUR AGENT                        POLYCODE EQUIVALENT
─────────────────────────────     ──────────────────────────────────────────
tools.py → FUNCTIONS dict         tools/registry.py → _REGISTRY dict
tools.py → SCHEMAS list           registry._build_schema() auto-generates these
prompts.py → SYSTEM_PROMPT        agent/orchestrator.py → _SYSTEM_PROMPT
agent.py → run()                  agent/orchestrator.py → Orchestrator.run()
main.py → while True: input()     cli/repl.py → run() REPL loop
MAX_ITERATIONS = 15               orchestrator.py → MAX_ITERATIONS = 60
tool_calls_raw accumulator        orchestrator.py → _merge_tool_call_chunk()
asyncio.to_thread(fn, **args)     registry.dispatch() → same pattern
```

The differences between your agent and polycode are not architectural — they're operational:

| Your agent | polycode adds |
|---|---|
| FUNCTIONS dict (manual) | `@tool` decorator (auto-registers) |
| SCHEMAS list (manual) | `_build_schema()` (generates from type hints) |
| No permission prompts | `PermissionGate` (asks before destructive actions) |
| No cost tracking | `TokenUsage.estimate_cost()` |
| No session saving | `session.py` + `summarizer.py` |
| No routing | `router.py` (picks the right model per task) |
| Single model | `models.yaml` (many models, smart selection) |
| Prints to terminal | `display.py` (Rich formatting, streaming renderer) |
| `main.py` input loop | `repl.py` (prompt_toolkit, tab completion, history) |

Every polycode feature exists to solve a problem you'd hit if you kept building your agent further:

- **`@tool` decorator**: you got tired of writing JSON schemas by hand
- **`PermissionGate`**: your agent deleted something it shouldn't have
- **`TokenUsage`**: your monthly API bill surprised you
- **`session.py`**: you had a long conversation and the context window filled up
- **`router.py`**: you realised not every question needs the same (expensive) model

You didn't know you needed those things yet. By the time you reach Part 1, you'll understand *exactly* why each one was added — because you've already felt the friction it solves.

---

## Step 10 — Exercises: Extend Your Agent Before Moving On

These exercises are the real test. Don't skip them. Reading is passive — building is active. Every concept sticks differently when your own hands typed it.

---

### Exercise A — Add a Calculator Tool

Add a `calculate(expression: str) -> str` tool that evaluates a math expression. Add it to `tools.py` (both the function and the JSON schema), add it to `FUNCTIONS`, and test it:

```
You: What is 17 * 23 + 144?
Bot: [calculates] The result is 535.
```

**Gotcha**: `eval()` is dangerous in production — it can execute arbitrary Python code. For now it's fine. But what happens if you ask it to evaluate `"__import__('os').system('echo hacked')"` ? Try it. Then add input validation: reject expressions that contain anything other than digits, operators (`+`, `-`, `*`, `/`, `**`, `(`, `)`), and spaces.

---

### Exercise B — Add a Tool That's Async

Add a `fetch_url(url: str) -> str` tool that fetches a web page using `httpx.AsyncClient`. Make it `async def`. Add it to `FUNCTIONS` and `SCHEMAS`.

```python
import httpx

async def fetch_url(url: str) -> str:
    """Fetch the content of a URL and return it as plain text."""
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            response = await client.get(url)
            # Return just the first 1000 chars — web pages are huge
            return response.text[:1000]
        except httpx.RequestError as exc:
            return f"[error] Could not fetch {url}: {exc}"
```

Test it:
```
You: What does the homepage of python.org say?
```

Notice how the agent now dispatches this tool with `await fn(**args)` instead of `asyncio.to_thread` — because the function is already async. That's the `asyncio.iscoroutinefunction(fn)` check in `agent.py`.

---

### Exercise C — Make the Agent Forget (Then Remember)

Your agent currently rebuilds `messages` from scratch for every question. That means it forgets everything between questions. 

Modify `main.py` to keep the conversation alive:

```python
# Instead of building messages inside run(), pass them in
messages = [{"role": "system", "content": SYSTEM_PROMPT}]

while True:
    question = input("You: ").strip()
    messages.append({"role": "user", "content": question})
    print("Bot: ", end="", flush=True)
    answer, messages = await agent.run_with_history(question, messages)
    print()
```

You'll need to modify `agent.run()` to accept an existing `messages` list and return the updated one. Then try:

```
You: My name is Mustafa.
Bot: Nice to meet you, Mustafa!
You: What is my name?
Bot: Your name is Mustafa.
```

Without this change, the second question would get "I don't know your name." This is how polycode's `session.messages` works — a single list passed from turn to turn.

---

### Exercise D — Add a Formatted Cost Display

After every agent response, print the token usage and estimated cost. Look at the litellm response object:

```python
# Inside the streaming loop, capture the last usage chunk:
if hasattr(chunk, "usage") and chunk.usage:
    input_tokens  = getattr(chunk.usage, "prompt_tokens",     0)
    output_tokens = getattr(chunk.usage, "completion_tokens",  0)
```

Calculate the cost using Haiku's rates: `$0.25 / 1M input tokens`, `$1.25 / 1M output tokens`. Print it after each response:

```
[Tokens: 1,240  (in 1,050 / out 190)  Est. cost: $0.0005]
```

This is exactly what `TokenUsage.format_summary()` does in polycode's `context.py`.

---

### Exercise E — Handle the Edge Case: What If the Model Loops?

Create a question that causes the agent to loop. The easiest way: write a tool that always returns `""` (empty string), and ask a question that forces the agent to use it. Watch it hit `MAX_ITERATIONS`.

Now improve the loop detection: if the same tool is called with the same arguments twice in a row, break the loop early and return a message explaining what happened. Add this check at the top of each iteration:

```python
# Detect if the last tool call was identical to the one before it
if len(messages) >= 4:
    last_two_tool_msgs = [m for m in messages[-4:] if m.get("role") == "tool"]
    if len(last_two_tool_msgs) == 2 and last_two_tool_msgs[0]["content"] == last_two_tool_msgs[1]["content"]:
        return "[loop detected — same tool called twice with same result]"
```

This is a simplified version of the loop detection logic from Part 9's debugging guide.

---

## What You've Built

By the end of these steps and exercises, you've built:

```
my-first-agent/
├── agent.py         ReAct loop with streaming, async dispatch, iteration cap
├── tools.py         5 tools: time, read, write, calculate, fetch_url
├── prompts.py       System prompt with rules and output format
└── main.py          Interactive REPL with persistent conversation history
```

And you've deliberately broken and fixed it six different ways — which means you've already experienced the most common agent bugs before reading about them in Part 9.

More importantly: when you open polycode's `orchestrator.py` in Part 2, you won't feel lost. You'll recognise the loop, the message structure, the tool dispatch pattern, the streaming accumulator. You'll think: "this is my `agent.py`, just with better abstractions."

That's the goal. Now go to Part 0 — the thinking tutorial. It'll make much more sense now that your hands have already been through the implementation.

---

> **What's in your head now that wasn't before:**
> - How `messages` works as the agent's memory
> - Why every tool call produces exactly three messages (assistant + tool_calls, tool + result, then next LLM call)
> - Why the loop needs a cap
> - What streaming actually is (chunks of tokens arriving over time)
> - Why async matters (tools can run while the LLM is thinking)
> - How the tool registry connects function names to actual Python functions
> - What a system prompt does and why it goes first
>
> Everything else in this course is these same ideas, applied more carefully.
