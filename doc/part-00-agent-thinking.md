# Part 0 — How to Think in Agents

> **The Head First polycode Series — Part 0 (Read This First)**
>
> This is not a code walkthrough. This is a thinking walkthrough.
>
> Before we look at a single line of polycode, we need to understand *how AI agents
> work*, *why they exist*, and most importantly — *how to think when you're designing
> one*. Every architectural decision in polycode came from first principles. This
> chapter is about those principles.
>
> Read this before Parts 1–6. Come back to it whenever something in the codebase
> feels arbitrary.

---

## Phase 1: What Is an AI Agent, Really?

Before there were "agents," there were **chatbots**.

A chatbot works like this:

```
User  →  [LLM]  →  Text response
```

You give it words. It gives you words back. That's it.

The LLM is a very sophisticated autocomplete machine. It takes a sequence of tokens
(words, essentially) and predicts what tokens should come next. It's extraordinarily
good at this — good enough to produce code, explain concepts, write essays. But it
cannot *do* anything. It can only *say* things.

Here is the crucial insight that everything else builds on:

> **An agent is a loop that lets an LLM's words become actions.**

Not a different kind of AI. Not a different model. The same LLM, but now embedded in
a loop where its outputs can trigger real operations — reading files, running commands,
searching the web — and the results of those operations come back as inputs.

```
User
  │
  ▼
[LLM] → "I should read auth.py first"
  │
  ▼
read_file("auth.py")        ← a real Python function
  │
  ▼
"def login(user, password):   ← actual file contents
    ..."
  │
  ▼
[LLM] → "I see a bug on line 12..."
  │
  ▼
edit_file(...)               ← another real Python function
  │
  ▼
"File updated."
  │
  ▼
[LLM] → "Done. Here's what I changed."
  │
  ▼
User sees the answer
```

The loop makes all the difference. The LLM is no longer just talking — it's *doing*.

---

## Phase 2: The Simplest Possible Agent (40 Lines)

Let's build the world's simplest agent from scratch. No frameworks. No abstractions.
Just the core idea.

```python
import json
import litellm

# One tool: a calculator
def calculate(expression: str) -> str:
    try:
        return str(eval(expression))   # simplified — don't do this in production
    except Exception as e:
        return f"Error: {e}"

# Describe the tool in the format LLMs understand
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression and return the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The math expression to evaluate, e.g. '2 + 2'"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

def run_agent(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]

    while True:
        # Ask the LLM what to do
        response = litellm.completion(
            model="claude-haiku-4-5-20251001",
            messages=messages,
            tools=TOOLS,
        )

        choice = response.choices[0]

        # Case 1: LLM wants to call a tool
        if choice.finish_reason == "tool_calls":
            tool_call = choice.message.tool_calls[0]
            args = json.loads(tool_call.function.arguments)

            # Execute the tool
            result = calculate(**args)

            # Add both the tool call and result to history
            messages.append(choice.message)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })
            # Loop back — LLM will see the result and continue

        # Case 2: LLM is done, gives a final answer
        else:
            return choice.message.content

# Try it
print(run_agent("What is 1234 * 5678?"))
# → "1234 × 5678 = 7,006,652"
```

Run this. Understand this. Everything else — every framework, every abstraction, every
feature in polycode — is an elaboration of this 40-line loop.

Let's trace what happens when you ask *"What is 1234 * 5678?"*:

**Round 1:**
- LLM receives: user message + tool definitions
- LLM thinks: *"I need to calculate this."*
- LLM outputs: `tool_call → calculate(expression="1234 * 5678")`
- Your code runs `calculate("1234 * 5678")` → `"7006652"`
- You add the result to messages

**Round 2:**
- LLM receives: everything from round 1 + the tool result `"7006652"`
- LLM thinks: *"I have the answer now."*
- LLM outputs: `"1234 × 5678 = 7,006,652"`
- `finish_reason != "tool_calls"` → return the final answer

Two LLM calls. One tool call. One loop iteration. That's it.

---

## Phase 3: How Tool Calling Actually Works

The tool calling mechanism deserves a deeper look because it's not magic — it's a
specific protocol that the LLM has been trained to follow.

When you include `tools=[...]` in your API call, you're giving the LLM a menu of
available actions. The LLM has been trained to respond in a special format when it
decides to use one:

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [
    {
      "id": "tc_abc123",
      "type": "function",
      "function": {
        "name": "calculate",
        "arguments": "{\"expression\": \"1234 * 5678\"}"
      }
    }
  ]
}
```

This is not the LLM "doing" anything. It's the LLM *asking* to do something by
outputting a structured JSON object. The actual execution happens in *your code* —
the agent loop. The LLM is the brain; your code is the body.

Think of it like a surgeon giving instructions: *"Scalpel."* The surgeon doesn't
pick up the scalpel — the assistant does. The surgeon directs. You execute.

This is also why safety is possible. The LLM can *request* to delete a file. Your
code decides whether to actually do it — and can ask the user first.

### The JSON Schema Is the Contract

The `"parameters"` block in the tool definition is a **JSON Schema**. It tells the
LLM:
- What arguments the function accepts
- What type each argument should be
- Which arguments are required
- What each argument means (via `description`)

The LLM has been trained to generate valid JSON matching this schema. That's why your
`json.loads(tool_call.function.arguments)` almost always succeeds — the model is
remarkably good at producing valid, correctly-typed JSON.

This is the contract between the LLM and your code. Describe the tools clearly and
accurately in the schema, and the model will use them correctly. Describe them poorly,
and the model will guess wrong.

---

## Phase 4: The ReAct Pattern — How Agents Think

The loop we built in Phase 2 is powerful, but it's a black box. The model just... 
calls tools. We don't see its reasoning. We don't know *why* it chose `calculate`
over just answering from memory.

In 2022, researchers at Google published a paper called **ReAct** (Reasoning + Acting).
The insight was simple: if you ask the model to *think out loud* before calling tools,
it makes dramatically better decisions.

The ReAct pattern looks like this in the system prompt:

```python
SYSTEM = """
You are a helpful assistant with access to tools.

Before calling any tool, write one sentence explaining your reasoning.
Format: "I need to [reason]. Let me call [tool]."

After receiving tool results, reason about them before continuing.
"""
```

With this prompt, the model's output changes from:

```
→ tool_call: calculate("1234 * 5678")
```

To:

```
I need to multiply these two numbers precisely. Let me use the calculator.
→ tool_call: calculate("1234 * 5678")
```

This seems cosmetic. It's not. The explicit reasoning:

1. **Reduces errors** — writing the reasoning forces the model to commit to a plan
   before acting, catching many "why did I call this?" mistakes
2. **Improves tool selection** — the model considers which tool is most appropriate
   before calling one
3. **Makes the agent debuggable** — you can read the reasoning and understand why
   the agent did what it did

In polycode, the system prompt says:

```python
_SYSTEM_PROMPT = """
Rules:
  1. Think out loud before calling tools — one sentence of reasoning.
  ...
"""
```

Every agent you build should include this rule. It costs nothing and improves quality
noticeably.

---

## Phase 5: The Four Questions to Ask Before Building Any Agent

When I sat down to design polycode, I started with four questions. These apply to
any agent you'll ever build. Internalize them.

### Question 1: What Can the Agent Perceive?

An agent's world is defined by what it can *see*. Without tools, the model only sees
the conversation history. With tools, it can see:
- Files on disk
- Command output
- Database rows
- Web pages
- API responses
- Git history

For polycode, the answer was: **everything a professional engineer needs to see**.
Files, code, tests, git, web, documentation. The agent's world should be as rich as
the engineer's world.

**The design principle:** An agent is only as capable as its perceptions. Be generous
with read access, careful with write access.

### Question 2: What Can the Agent Do?

This is the inverse — what actions are allowed? For every action, ask:
- Is it reversible? (file edits: yes with undo. git push: no)
- What's the blast radius if it goes wrong? (read file: zero. delete database: catastrophic)
- Does the user need to stay in the loop? (rename a variable: probably no. commit code: yes)

For polycode, we mapped every action to a permission level:
- `auto` → safe, fast, read-only
- `ask_once` → potentially consequential, probably what the user wants
- `always_ask` → irreversible or externally visible

**The design principle:** Permission levels are a spectrum, not a binary. Map each
action to the level of human oversight it genuinely needs.

### Question 3: What Is the Agent's Memory?

An LLM has no persistent memory between API calls. Everything it "knows" during a
conversation is in the messages list. When the conversation ends, it forgets everything.

But real tasks require memory:
- *"Earlier you mentioned auth.py was the problem..."* → conversation history
- *"Last session we were refactoring the database layer..."* → session persistence
- *"This project uses Django REST Framework..."* → project context (AGENT.md)
- *"The `authenticate()` function is at line 45..."* → code structure (repo map)

For polycode, we built four memory layers (Part 3). Each layer serves a different
timescale:

| Layer | Timescale | What it stores |
|---|---|---|
| Conversation history | Current turn | What we've said this session |
| Session summary | Multiple sessions | What we accomplished before |
| Project context | All sessions | How this project works |
| Repo map | Real-time | Where every function lives |

**The design principle:** Match memory layers to timescales. Don't try to do
everything with one mechanism.

### Question 4: How Does the Agent Know When It's Done?

Agents can get stuck in loops. They can over-engineer simple tasks. They can stop
too early and leave tasks half-finished. The termination condition is not trivial.

For polycode's ReAct loop, termination is:
- `finish_reason != "tool_calls"` — the model gave a final answer without calling tools
- `iteration >= MAX_ITERATIONS` (60) — safety escape hatch, never loop forever

For most tasks, the model naturally stops when it has completed the task. But the
safety cap prevents pathological cases — a model that keeps calling tools in circles,
burning tokens and never finishing.

**The design principle:** Always have a maximum iteration count. Always have a
fallback answer when you hit it. Trust the model to self-terminate, but verify.

---

## Phase 6: The Mental Model — Agent as Employee

The most useful mental model for agent design is to think of the agent as a **new
employee** you're onboarding.

A new employee needs:

1. **A job description** → the system prompt
2. **Access to tools and resources** → the tool list
3. **Company context** → project docs, AGENT.md, repo map
4. **Clear escalation rules** → permission levels (when to ask before acting)
5. **A way to hand off work to colleagues** → subagents

When you write a system prompt, you're writing a job description. When you give the
agent tools, you're giving it access to systems. When you set permission levels, you're
defining what requires manager approval.

Now here's the powerful question:

> **If you were hiring a human engineer for this task, what would you tell them
> on their first day?**

That is your system prompt. That is your tool list. That is your permission policy.

Let's apply this to polycode's system prompt:

```python
_SYSTEM_PROMPT = """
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
"""
```

Read this as an onboarding document. Rule 4 — *"never guess, read the file first"* —
is exactly what you'd tell a junior engineer before they touch a production codebase.
Rule 3 — *"run tests after making changes"* — is standard engineering discipline.

The system prompt is not a magic incantation. It's professional guidance.

---

## Phase 7: Designing the Tool Set — Less Is More

One of the most common mistakes in agent design is **giving the agent too many tools**.

It seems counterintuitive. More tools = more capability, right?

Wrong. More tools = more confusion. Here's why.

Every tool in the LLM's context takes up tokens in the system prompt (the tool
schemas). More tokens means less space for actual conversation. But more importantly:
**a large tool list makes it harder for the model to choose the right tool**.

Imagine you ask someone to fix a bug. If they have 3 tools (read file, edit file, run
tests), the choice is obvious. If they have 50 tools (read file, read lines, read
binary, read remote file, read zip file, read PDF, ...), they might pick the wrong
one, or spend time reasoning about which one is most appropriate.

The solution polycode uses: **task-specific tool sets**.

```python
# router.py
_TASK_TOOLS: dict[str, list[str]] = {
    "code_generation": [
        "read_file", "read_lines", "write_file", "edit_file",
        "glob_files", "grep_files", "file_tree", "run_bash",
        "git_status", "git_diff",
    ],
    "quick_response": [],    # ← no tools at all!
    "web_search": ["fetch_url", "web_search"],
    "architecture": [
        "read_file", "file_tree", "glob_files", "grep_files",
        "search_symbol", "get_repo_map", "find_symbol", "git_log",
    ],
    ...
}
```

For a greeting ("hello, what can you do?"), the agent gets **zero tools**. There's
nothing to call — it should just answer conversationally. Giving it tools for a
greeting is how you get the model outputting raw JSON tool calls in response to "hi."

For a web search, the agent gets exactly two tools. For code generation, it gets ten.
For architecture analysis, it gets eight (with heavier analysis tools).

**The design principle:** The right tool set is the *minimum* set that lets the model
do the job well. Cut ruthlessly. You can always add tools back if needed.

---

## Phase 8: Multi-Agent Thinking — When One Brain Isn't Enough

Single agents are powerful. But some tasks have a fundamental structure that's better
served by multiple agents working together.

Ask yourself: **can this task be broken into independent subtasks?**

If yes, multiple agents working in parallel will always be faster than one agent
working serially. And often, different subtasks benefit from different models.

For polycode, the multi-agent design has two dimensions:

### Dimension 1: Specialisation (Router Agent)

Different tasks are better suited to different models:
- Greeting / quick answer → fast cheap model (Haiku, gemma-4)
- Complex code generation → powerful model (Claude Sonnet, GPT-4o)
- Research + web → capable model with web tools (Claude Sonnet)
- Local / private → local model (qwen-coder-7b)

The Router Agent is a tiny LLM call that makes this decision automatically. It reads
the user's message and returns a routing decision in under 200ms. The cost of routing
is dwarfed by the savings from using cheaper models for simple tasks.

This is the **specialist pattern**: use the most capable agent for each specific task,
rather than using the most capable agent for everything.

### Dimension 2: Parallelism (SubagentPool)

Some tasks are composed of independent units of work that don't need to run in sequence.
Finding all callers of a function doesn't depend on the result of running tests. Looking
up a CVE doesn't depend on finishing the code change.

The **parallel agent pattern**:

```python
# The LLM calls these in one response (both tool calls simultaneously)
spawn_agent("Find all files that import auth.py")  → agent_1
spawn_agent("Check for CVEs in our dependencies")  → agent_2

# Both agents run concurrently while the parent LLM continues
# Parent LLM does something else in the meantime
# When ready, collect results:
result_1 = get_agent_result(agent_1)
result_2 = get_agent_result(agent_2)
# Synthesize both results into a final answer
```

Without parallelism, these tasks run serially: 30s + 30s = 60s.
With parallelism, they run concurrently: max(30s, 30s) = 30s.

**The design principle:** Identify task independence early. Anything that can run in
parallel should run in parallel. The agent decides when to parallelize — but you
need to design the infrastructure to support it.

---

## Phase 9: Memory Architecture — The Four Timescales

Memory is where most agent designs fall short. Developers either use no memory
(the agent forgets everything when the conversation ends) or try to use a single
memory store for everything (a vector database that becomes a dumping ground).

The right approach is to think in **timescales**.

```
Timescale          │ What changes this fast      │ Storage
───────────────────┼─────────────────────────────┼─────────────────────
Milliseconds       │ Token stream                │ In memory (buffer)
Turn (seconds)     │ Conversation turn           │ Messages list
Session (minutes)  │ What we're working on       │ Messages list
Inter-session      │ What we've accomplished     │ Session JSON files
Project (weeks)    │ How this project works      │ AGENT.md
Codebase (ongoing) │ Where everything lives      │ Repo map
```

For each timescale, ask: *what does the agent need to remember, how long does it
need to remember it, and how much does it cost to keep it in context?*

**Conversation history** (session timescale): Keep everything in the messages list.
When it gets too long (70% of the context window), summarise the oldest half and
replace it. The agent keeps working with full context awareness.

**Session summaries** (inter-session): When the session ends, run a summariser that
writes structured JSON: what was accomplished, what files changed, what decisions were
made, what comes next. On resume, inject this ~2K-token summary instead of replaying
the entire conversation.

**Project context** (all sessions): An `AGENT.md` file the developer writes, injected
into every session. This is the "employee handbook" — how this project works, its
conventions, its quirks.

**Repo map** (real-time): A parsed symbol index of every function and class, rebuilt
at startup if files have changed. Always injected into context. The agent knows
where everything lives without having to `grep_files` for it.

**The design principle:** Don't fight the context window limit — work with it. Layer
your memory by timescale. Keep cheap things in context, compress expensive things,
persist important things.

---

## Phase 10: How polycode Was Actually Designed

Now let me be honest about the design process. It was not a clean forward progression
from vision to implementation. It was a series of problems encountered and solved.

### Problem 1: "Which model should I use?"

The first instinct is to pick one model and use it for everything. But different tasks
have radically different requirements:
- "What's the capital of France?" → 10 tokens needed, $0.000001
- "Refactor this 500-line authentication module" → 50K tokens needed, $0.75

Using Claude Opus for "What's the capital of France?" is like hiring a neurosurgeon
to remove a splinter. The **Router Agent** was the solution — a tiny fast model that
decides which model to use for each task.

The insight: *routing intelligence* is itself a task that can be handled by a cheap,
fast model. The router doesn't need to be smarter than the task model — it just needs
to correctly classify the task.

### Problem 2: "The agent keeps forgetting what we were doing."

After 30 turns of conversation, the context is full. The agent starts losing track of
earlier decisions. Tool outputs from an hour ago get pushed out.

Two solutions emerged:
1. **Rolling summarisation**: when the context hits 70%, compress the oldest 50% into
   a summary message. The agent never hits the hard limit.
2. **Session persistence**: save structured summaries to disk. On resume, inject the
   summary + a git diff of what changed while the session was closed.

The insight: *context management is an agent's most important survival skill*. Every
production agent needs a strategy for handling context limits.

### Problem 3: "I want to verify changes before they're applied."

Early prototypes just called `write_file` and the changes happened. No preview. No
approval. Users were uncomfortable — rightfully so.

The **permission gate** and **diff viewer** solved this. Every destructive action
triggers a preview and a confirmation. The user sees exactly what will change before
approving.

The insight: *the user's comfort with the agent depends on transparency and control*.
Show what's happening. Ask before irreversible actions. Never surprise the user.

### Problem 4: "Some tasks take forever and block everything."

A task like "find all security vulnerabilities in this codebase" could take 10 minutes.
Meanwhile, the user is staring at a blank screen.

The **SubagentPool** solved this. Background agents run concurrently. The main agent
can start multiple investigations and collect results when ready. The user sees
`agents:3` in the toolbar and knows work is happening.

The insight: *perceived speed matters as much as actual speed*. Users tolerate waiting
better when they can see progress. Parallel agents also genuinely reduce wall-clock time.

### Problem 5: "Local models behave differently."

When we added Ollama support for local models, things broke. Local models:
- Have smaller context windows (32K vs 200K)
- Are slower (200ms/token vs 20ms/token)
- Get confused by large tool sets
- Route incorrectly to cloud models in the fallback chain

Each of these required specific solutions:
- Separate routing rules for local vs cloud
- `local_fallback_chain` that only contains local models
- Empty tool sets for `quick_response` (local models get confused by tools on greetings)
- Separate `local_router_model` and `local_summarizer_model`

The insight: *local and cloud are not interchangeable*. Design separate code paths
for meaningfully different execution environments.

---

## Phase 11: From Concept to Code — The Design Checklist

When I design an agent system, I work through this checklist. Use it for your own
projects.

```
AGENT DESIGN CHECKLIST
══════════════════════

1. PERCEPTION
   □ What information does the agent need to do its job?
   □ Which of that information is available via API/tool?
   □ Which requires real-time access vs. pre-loaded context?

2. ACTION
   □ What is the agent allowed to do?
   □ For each action: reversible? blast radius? oversight needed?
   □ Map each action to: auto / ask_once / always_ask / deny

3. MEMORY
   □ What must persist within a conversation?
   □ What must persist between conversations?
   □ What can be re-derived cheaply (vs. must be stored)?
   □ Where does context window pressure arise? How to compress?

4. TOOL DESIGN
   □ Each tool: minimum number of parameters
   □ Each tool: output capped to protect context
   □ Each tool: clear, specific description (the LLM reads this)
   □ Tool set: task-specific subsets, not one giant list

5. TERMINATION
   □ When is the task done? (natural self-termination signal)
   □ What is the maximum iteration count? (safety escape hatch)
   □ What does the fallback answer look like? (never fail silently)

6. FAILURE HANDLING
   □ What if the primary model fails? (fallback model)
   □ What if a tool fails? (error string returned, not exception)
   □ What if the context fills up? (rolling summarisation)
   □ What if the agent loops? (MAX_ITERATIONS guard)

7. MULTI-AGENT
   □ Can this task be decomposed into independent subtasks?
   □ Do different subtasks benefit from different models?
   □ Is there a "coordinator" agent and "worker" agents?
   □ How do results get synthesised?

8. OBSERVABILITY
   □ Can you see what the agent is doing? (streaming output)
   □ Can you audit what happened? (audit log)
   □ Can you understand why the agent made a decision? (ReAct reasoning)
   □ Can you see cost? (token counter, cost estimate)
```

---

## Phase 12: Three Agent Patterns You'll Use Forever

After building many agents, three patterns emerge as universal. Every complex agent
system is some combination of these.

### Pattern 1: The Simple ReAct Agent

The 40-line agent from Phase 2. One LLM, a set of tools, a loop. Use this for:
- Single-domain tasks (coding assistant, data analyst, research assistant)
- Tasks with clear completion signals
- When you need something working quickly

```
User → [LLM ↔ Tools] → Answer
```

**polycode uses this**: the Orchestrator is a ReAct agent.

### Pattern 2: The Router + Worker

A lightweight "router" LLM classifies incoming requests and delegates to specialist
"worker" agents. Use this for:
- Multi-domain tasks (some need web search, some need code execution, some need math)
- Cost optimisation (cheap router, expensive worker only when needed)
- When different task types need different tool sets

```
User → [Router LLM] → classification → [Worker LLM + Tools] → Answer
```

**polycode uses this**: Router Agent → Orchestrator.

### Pattern 3: The Coordinator + Parallel Workers

A "coordinator" LLM breaks a task into independent subtasks, spawns multiple "worker"
agents, and synthesises their results. Use this for:
- Tasks with naturally parallel structure (search + test + verify simultaneously)
- Tasks that benefit from specialisation (one model per domain)
- Reducing wall-clock time on complex multi-step tasks

```
User → [Coordinator LLM]
          ├─ spawn → [Worker 1: search]
          ├─ spawn → [Worker 2: test]
          └─ spawn → [Worker 3: research]
                              ↓ (all run in parallel)
       [Coordinator collects results] → Answer
```

**polycode uses this**: Orchestrator + SubagentPool.

polycode actually uses all three patterns simultaneously:

```
User
  │
  ▼
[Router Agent]          ← Pattern 2: lightweight router
  │
  ▼
[Orchestrator]          ← Pattern 1: ReAct agent
  │
  ├─ spawn subagent 1   ← Pattern 3: parallel workers
  ├─ spawn subagent 2
  └─ collect results
  │
  ▼
Answer
```

This is why polycode can handle a wide range of tasks efficiently — it adapts its
execution pattern to the task at hand.

---

## Phase 13: Building Your First Real Agent — A Step-by-Step Guide

Ready to build something real? Here is the exact progression I would follow.

### Step 1: Start with No Tools

```python
import litellm

def ask(question: str) -> str:
    response = litellm.completion(
        model="claude-haiku-4-5-20251001",
        messages=[{"role": "user", "content": question}]
    )
    return response.choices[0].message.content

print(ask("What is the capital of France?"))
```

Get comfortable with the basic API. Understand the message format. Understand that
`choices[0].message.content` is your answer.

### Step 2: Add One Tool

Pick the single most important tool for your use case. For a coding assistant, it's
`read_file`. For a data analyst, it's `query_database`. For a research assistant,
it's `web_search`.

Add it, wrap it in the ReAct loop from Phase 2, and test it thoroughly before adding
anything else.

```python
@tool(permission="auto")
def read_file(path: str) -> str:
    return Path(path).read_text()
```

### Step 3: Add a System Prompt

Define the agent's job description, its rules of engagement, and the tone it should
use. Start with the ReAct rule: *"think out loud before calling tools."*

### Step 4: Add Error Handling

Tools fail. Network calls fail. Files don't exist. Every tool should return an error
string, never raise an exception:

```python
def read_file(path: str) -> str:
    try:
        return Path(path).read_text()
    except FileNotFoundError:
        return f"[error] File not found: {path}"
    except PermissionError:
        return f"[error] Permission denied: {path}"
```

The LLM receives the error string as a tool result and can adapt its plan. If you
let exceptions propagate, your agent crashes instead of recovering.

### Step 5: Add a Permission Gate

For any tool that modifies state, add a confirmation prompt:

```python
def run_bash(command: str) -> str:
    print(f"\n[AGENT wants to run]: {command}")
    confirm = input("Allow? [y/N]: ")
    if confirm.lower() != "y":
        return "[denied] Command not executed."
    # ... run the command
```

Start simple. You can replace this with polycode's full permission gate later.

### Step 6: Add More Tools, Measure, Cut

Add tools one at a time. After each addition, test on a variety of tasks. If adding
a tool makes the agent *worse* (more confused, wrong tool choices), remove it.

### Step 7: Add Memory

Once the single-session experience is solid, add persistence. Start with a simple
JSON file that stores the conversation history. Graduate to summaries when conversations
get long.

### Step 8: Add Routing (When You Have Multiple Models)

Only add routing when you have a clear reason — e.g., you want to use a cheap model
for simple questions and an expensive model for complex ones. Routing before you need
it is premature optimisation.

### Step 9: Add Parallelism (When Tasks Decompose)

Only add multi-agent parallelism when you have clear, independent subtasks that
represent a significant portion of your agent's workload. Parallelism adds complexity.
Make sure the payoff is worth it.

---

## Summary — The 10 Principles of Agent Design

After building polycode and teaching you how to think about it, here are the ten
principles I'd give to any engineer building their first agent system:

1. **An agent is a loop, not a model.** The LLM is the brain. Your code is the body.
   The loop is the agent.

2. **Tools are the agent's world.** The agent can only perceive and act on what
   tools allow. Design tools before writing any other code.

3. **Make the agent think out loud.** ReAct reasoning before tool calls dramatically
   improves quality. Add it to every system prompt.

4. **Minimum viable tool set.** Fewer tools = clearer decisions. Add tools only when
   the agent demonstrably needs them.

5. **Safety lives in the architecture.** Permission gates, read-only defaults, and
   output caps are structural — not optional add-ons. Build them in from day one.

6. **Memory has timescales.** Match your memory strategy to how long information stays
   relevant: turn → session → project → codebase.

7. **Context windows are finite. Plan for it.** Every agent needs a strategy for
   context overflow. Rolling summarisation is the standard solution.

8. **The system prompt is a job description.** Write it the way you'd onboard a new
   employee. Be specific. Give examples. State the rules clearly.

9. **Routing is cost control.** A $0.001 routing call can save $0.50 by choosing
   the right model. Build routing as soon as you have more than one model.

10. **Parallelism multiplies capability.** Independent tasks should run in parallel.
    Design for it early; retrofit it later and you'll regret it.

---

## What to Read Next

Now that you understand how to think about agents, the rest of the series shows you
how polycode implements these principles in production code:

| Part | What you'll learn |
|---|---|
| **Part 1** | How the project is structured, settings loaded, tools registered |
| **Part 2** | The Router Agent and Orchestrator — the brain |
| **Part 3** | The four memory layers — repo map, summariser, session, context |
| **Part 4** | The terminal UI — streaming, diff viewer, tab completion, the REPL |
| **Part 5** | Subagents — parallel execution and the complete architecture |
| **Part 6** | The tool implementations — bash, git, search, web |

Every decision in those parts traces back to a principle in this one.

---

*"A good agent is not a powerful model given a long list of tools. A good agent is a
clear system prompt, a minimal tool set, and a loop that handles failure gracefully.
Start simple. The complexity will come to you on its own."*
