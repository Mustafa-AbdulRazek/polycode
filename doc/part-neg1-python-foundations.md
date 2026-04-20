# Part -1 — Python Foundations for Agent Engineers

> **Read this before Part 0.**
>
> This is not a generic Python tutorial. It covers exactly the Python features
> that appear throughout this course — the ones that trip up beginners the most.
> Every concept is shown with a tiny, runnable example and a real-world analogy.
> By the end, nothing in the rest of the series will look like magic.
>
> If you already know async/await, decorators, and dataclasses confidently —
> skip ahead to Part 0. If any of those words are fuzzy, read this first.

---

## Phase 1 — The One Problem Everything Here Solves

Imagine you run a coffee shop. You have one barista.

**Bad barista**: starts making an espresso, stands next to the machine staring at it for 30 seconds while it brews, then starts the next order.

**Good barista**: starts the espresso, while it brews they steam milk for the next drink, while that steams they take the next order, then they come back to the espresso just as it finishes.

The bad barista **blocks** — they wait for each task to complete before starting the next one. The good barista **doesn't block** — they start a task, hand it off to a machine, and come back when it's ready.

AI agents are good baristas. Every time the agent calls an LLM or a tool, it's waiting for something slow: a network request, a file read, a subprocess. If your code blocks on every one of those, a user sits staring at a frozen screen. If your code doesn't block, you can run five tool calls at the same time and return results in the time it would have taken to run one.

Python's answer to "how do you write good-barista code" is called **asyncio**. It's the foundation of everything in this course. Let's build it up from zero.

---

## Phase 2 — Regular Functions vs Async Functions

Start with something you already know. A regular Python function:

```python
# regular_function.py — run this: python regular_function.py

import time

def make_espresso(name: str) -> str:
    print(f"  Starting espresso for {name}...")
    time.sleep(2)          # simulate the machine brewing (2 seconds)
    print(f"  Espresso for {name} is ready!")
    return f"espresso:{name}"

# Call it three times in a row
result1 = make_espresso("Alice")
result2 = make_espresso("Bob")
result3 = make_espresso("Carol")
print("All done!")
```

Run that. You'll wait 6 seconds total (2 + 2 + 2). The bad barista — each espresso finishes completely before the next one starts.

Now here's the async version:

```python
# async_function.py — run this: python async_function.py

import asyncio

async def make_espresso(name: str) -> str:        # ← "async def" not "def"
    print(f"  Starting espresso for {name}...")
    await asyncio.sleep(2)    # ← "await" instead of "time.sleep"
    print(f"  Espresso for {name} is ready!")
    return f"espresso:{name}"

async def main():
    # Run all three at the same time
    results = await asyncio.gather(
        make_espresso("Alice"),
        make_espresso("Bob"),
        make_espresso("Carol"),
    )
    print("All done!", results)

asyncio.run(main())    # ← this starts the whole thing
```

Run that. You'll wait 2 seconds total, and all three "ready!" messages appear together. The good barista.

**What changed, exactly?**

| Old | New | What it means |
|---|---|---|
| `def` | `async def` | "This function can pause and let others run" |
| `time.sleep(2)` | `await asyncio.sleep(2)` | "Pause here for 2s — go run something else" |
| Call directly: `make_espresso("Alice")` | `await asyncio.gather(...)` | "Start all these, wait for all to finish" |
| Nothing | `asyncio.run(main())` | "Start the event loop" |

The `await` keyword is the barista saying "this machine will take 30 seconds, I'll come back" — and going to do something else. Without `await`, it just stands there.

---

## Phase 3 — The Event Loop: The Manager in the Background

When you call `asyncio.run(main())`, Python starts an **event loop**. Think of the event loop as the coffee shop manager — they keep a list of all tasks that are waiting, and they decide who gets CPU time next.

```python
# event_loop_demo.py — run this to see the scheduler in action

import asyncio

async def task(name: str, seconds: float) -> str:
    print(f"  [{name}] starting, will take {seconds}s")
    await asyncio.sleep(seconds)
    print(f"  [{name}] done!")
    return name

async def main():
    # asyncio.gather runs them all concurrently
    results = await asyncio.gather(
        task("quick",  0.5),
        task("medium", 1.5),
        task("slow",   2.0),
    )
    print("Finished order:", results)

asyncio.run(main())
```

Expected output:
```
  [quick] starting, will take 0.5s
  [medium] starting, will take 1.5s
  [slow] starting, will take 2.0s
  [quick] done!
  [medium] done!
  [slow] done!
Finished order: ['quick', 'medium', 'slow']
```

All three start almost simultaneously. `quick` finishes first (0.5s), then `medium` (1.5s), then `slow` (2.0s). Total time: ~2 seconds, not 4.

**The important rule**: you can only use `await` inside an `async def` function. And every `async def` function must be called with `await` (or given to `asyncio.gather` / `asyncio.create_task`). If you forget, Python won't run your function — it creates a "coroutine object" and does nothing with it.

```python
# WRONG — this does nothing:
make_espresso("Alice")     # creates a coroutine object, doesn't run it

# RIGHT:
await make_espresso("Alice")                    # runs it, waits for it
asyncio.gather(make_espresso("Alice"), ...)     # runs it alongside others
asyncio.create_task(make_espresso("Alice"))     # runs it in background
```

---

## Phase 4 — `asyncio.create_task`: Fire and Forget

`asyncio.gather` waits for everything. Sometimes you want to start something in the background and come back for it later. That's `create_task`:

```python
# create_task_demo.py — run this

import asyncio

async def background_job(name: str) -> str:
    print(f"  [{name}] background job started")
    await asyncio.sleep(2)
    print(f"  [{name}] background job done")
    return f"result-{name}"

async def main():
    # Start the job — but don't wait for it yet
    task = asyncio.create_task(background_job("search"))
    
    print("Main is doing other work...")
    await asyncio.sleep(0.5)
    print("Main still working...")
    await asyncio.sleep(0.5)
    print("Main done with other work. Now waiting for background job...")
    
    # Now wait for the background task
    result = await task
    print("Background job returned:", result)

asyncio.run(main())
```

Output:
```
  [search] background job started
Main is doing other work...
Main still working...
Main done with other work. Now waiting for background job...
  [search] background job done
Background job returned: result-search
```

This is exactly how polycode's subagent system works — `SubagentPool.spawn()` calls `asyncio.create_task()`, and the parent continues doing its own work while the subagent runs in the background. `await task` (or `pool.wait()`) is how you come back for the result later.

---

## Phase 5 — `async with`: Context Managers That Can Pause

You've probably used `with open(file) as f:` to open files — Python closes the file automatically when the `with` block ends, even if an error occurs. That's a **context manager**. The `async with` version works the same way, but can `await` during setup and teardown:

```python
# async_with_demo.py — run this

import asyncio

class DatabaseConnection:
    """A pretend async database connection."""
    
    async def __aenter__(self):
        print("  Connecting to database...")
        await asyncio.sleep(0.1)  # simulate connection time
        print("  Connected!")
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        print("  Disconnecting from database...")
        await asyncio.sleep(0.05)
        print("  Disconnected!")
    
    async def query(self, sql: str) -> list:
        await asyncio.sleep(0.1)  # simulate query time
        return [{"id": 1, "name": "Alice"}]

async def main():
    async with DatabaseConnection() as db:
        print("  Running query...")
        results = await db.query("SELECT * FROM users")
        print("  Results:", results)
    # Database is automatically disconnected here, even if an error occurred

asyncio.run(main())
```

In this course you'll see `async with` used for:
- The `StreamRenderer` context manager in polycode's `display.py` — starts a Rich Live display on `__enter__`, stops it on `__exit__`
- `asyncio.timeout(seconds)` — raises `TimeoutError` if the block takes too long
- The `MockLLMStream` test helper — patches litellm inside the block, restores it after

---

## Phase 6 — Decorators: Functions That Wrap Functions

This is the second big concept the course uses constantly. A decorator is a function that takes another function and returns a modified version of it.

Start with the simplest possible example:

```python
# decorator_basics.py — run this

def shout(func):
    """A decorator that makes any function print its result in uppercase."""
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        print(result.upper())    # modify the behaviour
        return result
    return wrapper

@shout
def greet(name: str) -> str:
    return f"hello, {name}"

greet("alice")    # prints: HELLO, ALICE
```

The `@shout` line is exactly equivalent to writing `greet = shout(greet)`. Python applies the decorator at import time, replacing `greet` with `wrapper`. From that point on, every call to `greet("alice")` actually calls `wrapper("alice")`.

**Breaking it down**:

```python
def shout(func):              # receives the original function
    def wrapper(*args, **kwargs):  # wraps it
        result = func(*args, **kwargs)  # calls the original
        print(result.upper())           # adds new behaviour
        return result                   # returns original result
    return wrapper                # returns the wrapper
```

`*args` catches any positional arguments. `**kwargs` catches any keyword arguments. Together they make the wrapper transparent — it accepts whatever the original function accepts.

---

## Phase 7 — Decorators with Arguments

The `@shout` decorator above has no configuration — it always shouts. But what if you want `@shout(style="bold")` or `@shout(style="quiet")`? You need a decorator factory — a function that returns a decorator:

```python
# decorator_with_args.py — run this

def shout(style: str = "upper"):
    """Decorator factory — returns a decorator configured with `style`."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)
            if style == "upper":
                print(result.upper())
            elif style == "lower":
                print(result.lower())
            return result
        return wrapper
    return decorator   # returns the actual decorator

@shout(style="upper")
def greet(name: str) -> str:
    return f"Hello, {name}"

@shout(style="lower")
def farewell(name: str) -> str:
    return f"Goodbye, {name}"

greet("Alice")      # HELLO, ALICE
farewell("Bob")     # goodbye, bob
```

There are now three levels of nesting:
1. `shout(style)` — the factory, called when Python reads `@shout(style="upper")`
2. `decorator(func)` — receives the function being decorated
3. `wrapper(*args, **kwargs)` — the replacement that runs on every call

This three-level pattern is exactly what polycode's `@tool` decorator uses:

```python
# From polycode's tools/registry.py — simplified
def tool(permission: str = "auto", description: str | None = None):
    def decorator(func):
        # Register func in the global tool registry
        _REGISTRY[func.__name__] = ToolDef(name=func.__name__, ...)
        return func   # return func unchanged — just register it as a side effect
    return decorator

@tool(permission="auto", description="Read a file")
def read_file(path: str) -> str:
    ...
```

When Python reads `@tool(permission="auto")`, it calls `tool(permission="auto")` which returns `decorator`. Then `decorator(read_file)` is called, which registers the function and returns it. After all imports complete, the registry holds every tool that was decorated.

---

## Phase 8 — Decorators That Work with Async Functions

One subtlety: if the function you're decorating is `async`, the wrapper must also be `async` and must `await` the original:

```python
# async_decorator.py — run this

import asyncio
import time

def measure_time(func):
    """Works with both regular AND async functions."""
    if asyncio.iscoroutinefunction(func):
        # async version of the wrapper
        async def async_wrapper(*args, **kwargs):
            start = time.monotonic()
            result = await func(*args, **kwargs)   # ← must await
            elapsed = time.monotonic() - start
            print(f"  {func.__name__} took {elapsed:.2f}s")
            return result
        return async_wrapper
    else:
        # regular version
        def sync_wrapper(*args, **kwargs):
            start = time.monotonic()
            result = func(*args, **kwargs)
            elapsed = time.monotonic() - start
            print(f"  {func.__name__} took {elapsed:.2f}s")
            return result
        return sync_wrapper

@measure_time
async def fetch_data(url: str) -> str:
    await asyncio.sleep(1.5)   # simulate network request
    return f"data from {url}"

@measure_time
def read_config(path: str) -> dict:
    time.sleep(0.1)   # simulate file read
    return {"model": "gpt-4o"}

async def main():
    data = await fetch_data("https://api.example.com")
    config = read_config("config.yaml")

asyncio.run(main())
```

`asyncio.iscoroutinefunction(func)` returns `True` if `func` is defined with `async def`. polycode's `registry.dispatch()` uses exactly this check to decide whether to `await` a tool or run it in a thread:

```python
# From polycode's registry.py
if asyncio.iscoroutinefunction(td.func):
    result = await td.func(**args)
else:
    result = await asyncio.to_thread(td.func, **args)
```

`asyncio.to_thread` runs a synchronous function in a background thread without blocking the event loop — perfect for CPU-bound or legacy blocking code.

---

## Phase 9 — Dataclasses: Less Boilerplate, More Structure

Dataclasses are classes where Python writes the boring parts for you. Compare:

```python
# Without dataclass — lots of boilerplate
class RoutingDecision:
    def __init__(self, model_name: str, task_type: str, tools: list):
        self.model_name = model_name
        self.task_type = task_type
        self.tools = tools
    
    def __repr__(self):
        return f"RoutingDecision(model={self.model_name}, task={self.task_type})"
    
    def __eq__(self, other):
        return (self.model_name == other.model_name and
                self.task_type == other.task_type)
```

```python
# With @dataclass — Python writes all of the above for you
from dataclasses import dataclass, field

@dataclass
class RoutingDecision:
    model_name: str
    task_type: str
    tools: list[str]
    # field() lets you set defaults for mutable types (lists, dicts)
    tags: list[str] = field(default_factory=list)
    score: float = 0.0
```

Python automatically generates `__init__`, `__repr__`, and `__eq__` based on the field definitions. The `field(default_factory=list)` pattern is important — you can't write `tags: list = []` because Python would share the same list object between all instances (a classic Python trap).

```python
# dataclass_demo.py — run this

from dataclasses import dataclass, field
from typing import Any

@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: str = ""           # default value
    elapsed_ms: int = 0
    tags: list[str] = field(default_factory=list)  # mutable default

# Creating instances
call1 = ToolCall(name="read_file", args={"path": "main.py"})
call2 = ToolCall(name="run_bash",  args={"command": "pytest"}, elapsed_ms=3200)

print(call1)   # ToolCall(name='read_file', args={'path': 'main.py'}, ...)
print(call2)

# Dataclasses support equality comparison automatically
call3 = ToolCall(name="read_file", args={"path": "main.py"})
print(call1 == call3)   # True
print(call1 == call2)   # False
```

polycode uses dataclasses everywhere: `RoutingDecision`, `TokenUsage`, `SubagentTask`, `Session`, `SessionSummary`, `PermissionGate`. Any time you see `@dataclass` in the codebase, you know the class is just a structured data container — no clever methods, no hidden state.

---

## Phase 10 — Type Hints: Documentation That the Editor Can Read

Type hints are annotations that tell you (and your tools) what type a variable holds. Python doesn't enforce them at runtime — they're for humans and type checkers like mypy. But in this course they matter a lot because polycode's `@tool` decorator reads type hints to automatically generate JSON schemas:

```python
# type_hints_demo.py — run this

from typing import Optional

# Without type hints — what does this function accept? Return?
def process(data, mode, limit):
    pass

# With type hints — crystal clear
def process(
    data:  list[str],
    mode:  str,
    limit: int = 100,
) -> dict[str, int]:
    return {item: len(item) for item in data[:limit]}

# Optional means "str or None"
def find_user(name: str) -> Optional[str]:
    if name == "alice":
        return "found: alice"
    return None   # explicitly allowed because return type is Optional[str]
```

The most common types you'll see in this course:

```python
from typing import Any, Callable

# Basic
x: int = 5
y: str = "hello"
z: bool = True
f: float = 3.14

# Collections
names:  list[str]        = ["alice", "bob"]
scores: dict[str, float] = {"alice": 9.5}
pair:   tuple[str, int]  = ("alice", 42)

# Any — opt out of type checking for this variable
data: Any = {"could": "be", "anything": True}

# Callable — a function
transform: Callable[[str], str] = str.upper

# Union (Python 3.10+ shorthand)
result: str | None = None     # same as Optional[str]
value:  int | str  = 42       # either int or str
```

Type hints also power polycode's automatic schema generation in `registry.py`:

```python
# When you write this tool:
@tool(permission="auto")
def read_file(path: str, max_lines: int = 200) -> str:
    ...

# The registry reads the type hints and generates this JSON schema automatically:
{
    "type": "function",
    "function": {
        "name": "read_file",
        "parameters": {
            "type": "object",
            "properties": {
                "path":      {"type": "string"},
                "max_lines": {"type": "integer"},
            },
            "required": ["path"]   # max_lines has a default, so not required
        }
    }
}
```

The LLM reads that JSON schema and knows exactly how to call your tool. Type hints are what make it work automatically.

---

## Phase 11 — `pathlib.Path`: Files Without String Gymnastics

Old-style Python file handling uses string concatenation:

```python
# Old way — fragile
import os
path = "/home/user" + "/" + "project" + "/" + "src" + "/" + "main.py"
parent = os.path.dirname(path)
exists = os.path.exists(path)
```

`pathlib.Path` makes this clean:

```python
# pathlib_demo.py — run this

from pathlib import Path

# Create a path
p = Path("/home/user/project/src/main.py")

# Navigate
print(p.parent)        # /home/user/project/src
print(p.name)          # main.py
print(p.stem)          # main  (no extension)
print(p.suffix)        # .py

# The / operator joins paths (not string concatenation!)
src = Path("/home/user/project") / "src" / "main.py"
print(src)             # /home/user/project/src/main.py

# Check existence
print(src.exists())    # True or False

# Read / write (no open() needed for simple cases)
config = Path("config.yaml")
if config.exists():
    text = config.read_text(encoding="utf-8")
    config.write_text(text.replace("old", "new"))

# Find files matching a pattern (recursive glob)
for py_file in Path(".").rglob("*.py"):
    print(py_file)

# Create directories (parents=True = create intermediate dirs, exist_ok=True = don't fail if exists)
Path("/tmp/myapp/sessions").mkdir(parents=True, exist_ok=True)
```

Every file operation in this course uses `pathlib.Path`. When you see `Path(".polycode/sessions")` or `path.read_text()`, it's just `pathlib` doing clean file handling.

---

## Phase 12 — `inspect` and `get_type_hints`: Reading Code at Runtime

This one is specific to agent engineering. polycode's registry needs to read a function's signature at runtime to generate tool schemas. Python's `inspect` module and `typing.get_type_hints` make this possible:

```python
# inspect_demo.py — run this

import inspect
from typing import get_type_hints

def read_file(path: str, max_lines: int = 200) -> str:
    """Read the contents of a file.

    Args:
        path: Path to the file.
        max_lines: Maximum number of lines to return.
    """
    pass

# Get the function's parameter list
sig = inspect.signature(read_file)
for name, param in sig.parameters.items():
    has_default = param.default is not inspect.Parameter.empty
    print(f"  {name}: default={param.default!r}  required={not has_default}")

# Output:
#   path: default=<class 'inspect._empty'>  required=True
#   max_lines: default=200                  required=False

# Get the type annotations as actual types (not strings)
hints = get_type_hints(read_file)
print(hints)
# {'path': <class 'str'>, 'max_lines': <class 'int'>, 'return': <class 'str'>}

# Get the docstring
doc = inspect.getdoc(read_file)
print(doc)
# Read the contents of a file.
# Args:
#   path: Path to the file.
#   ...
```

This is exactly what `registry._build_schema()` does. When you write `@tool` on a function, the decorator calls `inspect.signature()` and `get_type_hints()` to build the JSON schema automatically. You never write JSON by hand.

---

## Phase 13 — Exception Handling Patterns Used in the Course

The course uses a specific set of exception patterns. Know these:

```python
# exception_patterns.py — run this

import asyncio

# Pattern 1: Try/except with specific exception types
async def safe_fetch(url: str) -> str:
    try:
        # imagine an HTTP request here
        await asyncio.sleep(0.1)
        return "data"
    except asyncio.TimeoutError:
        return "[timeout] Request took too long"
    except Exception as exc:
        return f"[error] {type(exc).__name__}: {exc}"

# Pattern 2: Finally block — runs whether or not there was an error
async def with_cleanup():
    resource = None
    try:
        resource = "opened"
        await asyncio.sleep(0.1)
        return "result"
    except Exception as exc:
        print(f"Error: {exc}")
        raise   # re-raise after logging
    finally:
        resource = None   # cleanup always runs
        print("Cleaned up!")

# Pattern 3: CancelledError must always be re-raised
# (asyncio uses it as a cancellation signal — swallowing it breaks the system)
async def cancellable_task():
    try:
        await asyncio.sleep(100)
    except asyncio.CancelledError:
        print("I was cancelled — cleaning up")
        raise   # MUST re-raise — never swallow CancelledError

# Pattern 4: asyncio.timeout — cancel a coroutine if it takes too long
async def bounded_operation():
    try:
        async with asyncio.timeout(5.0):  # cancel after 5 seconds
            await asyncio.sleep(10)       # this will be cancelled
    except asyncio.TimeoutError:
        print("Operation timed out after 5 seconds")

asyncio.run(bounded_operation())
```

The `CancelledError` rule is critical. When polycode's subagent system cancels a task, it sends `CancelledError` up the call stack. Any `except Exception` in the subagent code re-raises it:

```python
# From polycode's subagents.py:
try:
    async with asyncio.timeout(timeout):
        result, _ = await orchestrator.run(...)
    task_obj.status = "done"
except asyncio.CancelledError:
    task_obj.status = "cancelled"
    raise   # ← must re-raise so asyncio knows the task is cancelled
except Exception as exc:
    task_obj.status = "failed"
```

If you forget `raise` after catching `CancelledError`, asyncio thinks the task finished normally, the cancellation gets lost, and tasks that should have stopped keep running.

---

## Phase 14 — Putting It All Together: A Mini Agent from Scratch

Now combine everything. Here's a minimal working agent — no polycode, no imports from this course — just pure Python applying every concept from this part:

```python
# mini_agent.py — run this (needs: pip install litellm)
# Set ANTHROPIC_API_KEY=sk-ant-... in your environment first

import asyncio
import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import litellm


# ── Tool registry (decorator pattern) ─────────────────────────────────────────

_TOOLS: dict[str, Callable] = {}
_SCHEMAS: list[dict] = []

def tool(func: Callable) -> Callable:
    """Register a function as a tool the agent can call."""
    _TOOLS[func.__name__] = func

    # Build a minimal JSON schema from the function signature
    sig = inspect.signature(func)
    props = {}
    required = []
    for name, param in sig.parameters.items():
        props[name] = {"type": "string"}   # simplified: everything is a string
        if param.default is inspect.Parameter.empty:
            required.append(name)

    _SCHEMAS.append({
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": inspect.getdoc(func) or func.__name__,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
            },
        },
    })
    return func


# ── Tools ──────────────────────────────────────────────────────────────────────

@tool
def read_file(path: str) -> str:
    """Read the contents of a file."""
    p = Path(path)
    if not p.exists():
        return f"[error] File not found: {path}"
    return p.read_text(encoding="utf-8", errors="replace")[:2000]

@tool
def list_files(directory: str = ".") -> str:
    """List Python files in a directory."""
    files = list(Path(directory).rglob("*.py"))
    return "\n".join(str(f) for f in files[:20]) or "No .py files found."


# ── Token usage tracker (dataclass) ───────────────────────────────────────────

@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, inp: int, out: int) -> None:
        self.input_tokens += inp
        self.output_tokens += out

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


# ── The agent (ReAct loop with async) ─────────────────────────────────────────

async def run_agent(user_message: str) -> str:
    """Run a minimal ReAct agent and return its final answer."""
    import json

    usage = Usage()
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a helpful coding assistant. "
                "Think step-by-step before calling tools. "
                "When you have the answer, reply directly — don't call more tools."
            ),
        },
        {"role": "user", "content": user_message},
    ]

    for iteration in range(10):   # safety cap — max 10 iterations
        # Call the LLM (non-streaming for simplicity)
        resp = await litellm.acompletion(
            model="claude-haiku-4-5-20251001",
            messages=messages,
            tools=_SCHEMAS,
            tool_choice="auto",
            max_tokens=1024,
            temperature=0.1,
        )

        msg = resp.choices[0].message
        usage.add(
            inp=resp.usage.prompt_tokens,
            out=resp.usage.completion_tokens,
        )

        # No tool calls → final answer
        if not getattr(msg, "tool_calls", None):
            final = msg.content or ""
            print(f"\n[{usage.total} tokens used]")
            return final

        # Append assistant turn
        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        })

        # Dispatch each tool call
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            print(f"  → calling {name}({args})")

            if name in _TOOLS:
                if asyncio.iscoroutinefunction(_TOOLS[name]):
                    result = await _TOOLS[name](**args)
                else:
                    result = await asyncio.to_thread(_TOOLS[name], **args)
            else:
                result = f"[error] Unknown tool: {name}"

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })

    return "[max iterations reached]"


# ── Entry point ────────────────────────────────────────────────────────────────

async def main():
    print("Mini Agent — type your question, Ctrl+C to quit\n")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        answer = await run_agent(question)
        print(f"\n{answer}\n")

asyncio.run(main())
```

This 120-line file contains:
- A `@tool` decorator that registers functions and builds JSON schemas (`inspect`)
- `dataclass` for the usage tracker
- `async def` everywhere
- `asyncio.to_thread` for non-async tools
- `asyncio.iscoroutinefunction` check
- `pathlib.Path` for file reading
- A real ReAct loop with `litellm`

Run it. Ask it `"what Python files are in the current directory?"` or `"read the contents of mini_agent.py and tell me what it does"`. Watch the tool calls happen. This is a real, working agent.

Once this makes sense — every `async`, every `await`, every decorator — the rest of the course is just this pattern scaled up with better error handling, more tools, security, cost tracking, and proper tests.

---

## Phase 15 — Exercises: Don't Move On Until You Can Do These

Work through these before starting Part 0. They validate that the foundations have clicked, not just been read.

---

### Exercise 1 — Async Basics

**Task**: Write an async function `check_urls(urls: list[str]) -> dict[str, bool]` that checks whether each URL is reachable using `httpx.AsyncClient`. Run all checks concurrently with `asyncio.gather`. Print the results.

**You need**: `pip install httpx`

**Expected output**:
```
https://python.org → True
https://notreal.xyz → False
https://github.com → True
```

**Hint**: Use `asyncio.gather(*[check(url) for url in urls])` and catch `httpx.RequestError` to return `False`.

---

### Exercise 2 — Decorator Factory

**Task**: Build a `@retry(times=3, delay=0.5)` decorator that re-runs any async function up to `times` times if it raises an exception, waiting `delay` seconds between attempts. After all attempts fail, raise the last exception.

**Test it with**:
```python
call_count = 0

@retry(times=3, delay=0.1)
async def flaky_function() -> str:
    global call_count
    call_count += 1
    if call_count < 3:
        raise ValueError("not ready yet")
    return "success"

result = asyncio.run(flaky_function())
print(result)   # should print: success
```

**Hint**: You need three levels — factory, decorator, async wrapper. Use `await asyncio.sleep(delay)` between attempts.

---

### Exercise 3 — Dataclass + Registry

**Task**: Build a mini tool registry using dataclasses and a decorator.

1. Create a `@dataclass` called `ToolRecord` with fields: `name: str`, `description: str`, `func: Callable`, `call_count: int = 0`
2. Create a `_REGISTRY: dict[str, ToolRecord] = {}`
3. Write a `@register` decorator that adds the function to the registry
4. Write a `call_tool(name: str, **kwargs)` function that finds the tool, increments `call_count`, and calls it
5. Register two tools: `add(a: int, b: int) -> int` and `multiply(a: int, b: int) -> int`
6. Call them a few times and print the registry showing call counts

**Expected output**:
```
add: called 3 times
multiply: called 1 time
```

---

### Exercise 4 — The Mini Agent Extended

**Task**: Take `mini_agent.py` from Phase 14 and add two new tools:

1. `write_file(path: str, content: str) -> str` — writes content to a file
2. `run_command(command: str) -> str` — runs a shell command using `asyncio.create_subprocess_shell` and returns stdout

For `run_command`, use the full async subprocess API:
```python
proc = await asyncio.create_subprocess_shell(
    command,
    stdout=asyncio.subprocess.PIPE,
    stderr=asyncio.subprocess.STDOUT,
)
stdout, _ = await proc.communicate()
return stdout.decode()[:2000]
```

Ask the agent: `"create a file called hello.py that prints 'hello world', then run it"`. Watch it use both new tools in sequence.

---

### Exercise 5 — Async Context Manager

**Task**: Write an `async with Timer() as t:` context manager that measures how long a block takes:

```python
async with Timer() as t:
    await asyncio.sleep(1.5)
    await asyncio.sleep(0.5)
print(f"Total: {t.elapsed:.2f}s")   # Total: 2.00s
```

You need `__aenter__` (record start time, return `self`) and `__aexit__` (record elapsed). Use `time.monotonic()`.

---

## Quick Reference Card

Keep this open while reading the rest of the course:

```python
# async/await
async def my_func() -> str: ...         # define async function
result = await my_func()                 # call it, wait for result
results = await asyncio.gather(f(), g()) # call multiple, wait for all
task = asyncio.create_task(f())          # start in background
result = await task                      # collect background result
async with SomeManager() as x: ...      # async context manager
asyncio.run(main())                      # start the event loop

# Decorators
def my_decorator(func):                  # simple decorator
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

def my_factory(option):                  # decorator with arguments
    def decorator(func):
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    return decorator

# Dataclasses
from dataclasses import dataclass, field
@dataclass
class MyData:
    name: str
    score: float = 0.0
    tags: list[str] = field(default_factory=list)

# Type hints
x: int | None = None                     # int or None
items: list[str] = []                    # list of strings
lookup: dict[str, int] = {}              # dict str → int
func: Callable[[str], bool]              # function type

# Pathlib
from pathlib import Path
p = Path("src/main.py")
p.exists()  p.read_text()  p.write_text("...")
p.parent  p.name  p.stem  p.suffix
(p.parent / "other.py")                  # join with /

# Exception patterns
try:
    await risky()
except asyncio.CancelledError:
    raise                                # ALWAYS re-raise
except asyncio.TimeoutError:
    ...                                  # handle timeout
except Exception as exc:
    log.error("...: %s", exc)           # log and handle
```

---

You now have every Python building block the rest of the course assumes. Every `async def` in the orchestrator, every `@tool` decorator in the registry, every `@dataclass` in the agent — you understand exactly what they are and why they work.

Go to Part 0.
