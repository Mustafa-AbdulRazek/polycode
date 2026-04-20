# Part 1 — The Foundation
## Building a Brain, Hands, and Conscience for Your Agent

> **Head First style guide to polycode — for absolute beginners**
> Read this before touching any other file in the project.

---

## Chapter 0 — The Big Idea (Read this first, seriously)

### What problem are we solving?

Imagine you are a surgeon. You are brilliant at surgery. But every time you need to
check a patient's file, someone must hand it to you. Every time you need a tool,
a nurse must place it in your hand. Every time you want to write a note, a secretary
must sit next to you and type it.

Now imagine an AI model (like Claude or GPT-4). It is brilliant at reasoning. But on
its own it **cannot**:

- Read your files
- Run code
- Search the web
- Remember what happened last week
- Ask you "are you sure?" before deleting something

A **coding agent** is the infrastructure around the model that gives it all of that.
polycode is that infrastructure — done right.

```
                 ┌─────────────────────────────────┐
                 │    You type a message             │
                 └──────────────┬──────────────────┘
                                │
                 ┌──────────────▼──────────────────┐
                 │   Router Agent                   │
                 │   "What kind of task is this?    │
                 │    Which model is best for it?"  │
                 └──────────────┬──────────────────┘
                                │
                 ┌──────────────▼──────────────────┐
                 │   Orchestrator Agent             │
                 │   (the main brain)               │
                 │                                  │
                 │   THINK → USE TOOL → OBSERVE     │
                 │   THINK → USE TOOL → OBSERVE     │
                 │   THINK → "I'm done"             │
                 └──────────────┬──────────────────┘
                                │
              ┌─────────────────┼─────────────────┐
              │                 │                 │
        ┌─────▼───┐      ┌──────▼──┐      ┌──────▼──┐
        │  Files  │      │   Git   │      │  Bash   │
        │  Tools  │      │  Tools  │      │  Tools  │
        └─────────┘      └─────────┘      └─────────┘
```

> **Brain Power:** Why does the router exist as a *separate* agent instead of just
> letting the main model decide what model to use?
> Answer: Because running a full powerful model (Claude Opus, $15/million tokens)
> just to figure out "this is a simple question, use Haiku" would be wasteful and
> slow. The router is a tiny, fast, cheap model that makes that decision in <200ms.

---

## Chapter 1 — Python Packaging (How the project is installed)

### Theory: What is a Python package?

Before we look at any agent code, we need to understand how Python finds and runs
polycode. This is handled by `pyproject.toml`.

Think of `pyproject.toml` as the **passport** of your project. It tells Python:
- My name is `polycode`
- My version is `0.1.0`
- I need these libraries to work
- When someone types `polycode` in a terminal, run this function

### The file: `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=42", "wheel"]
build-backend = "setuptools.build_meta"
```

**What this means:**
- `build-system` = "when someone runs `pip install`, use these tools to build me"
- `setuptools` is the most common Python build tool
- `build-backend = "setuptools.build_meta"` — this exact string matters.
  (We once had `setuptools.backends.legacy:build` which broke on Python 3.12 — lesson learned.)

```toml
[project]
name = "polycode"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "litellm>=1.40.0",     # talks to ALL AI models (Claude, GPT, Ollama...)
    "rich>=13.7.0",         # beautiful terminal output
    "prompt-toolkit>=3.0.43", # the interactive prompt (tab completion, history)
    "pydantic>=2.5.0",      # data validation
    "pydantic-settings>=2.1.0", # load settings from .env files
    "pyyaml>=6.0.1",        # read models.yaml
    "python-dotenv>=1.0.0", # read .env file
    "httpx>=0.26.0",        # HTTP requests (web search, fetch URL)
    "pygments>=2.17.0",     # syntax highlighting in the terminal
    "gitpython>=3.1.40",    # git operations
    "click>=8.1.7",         # command-line argument parsing
]
```

**The most important dependency:** `litellm`

LiteLLM is the secret weapon. Instead of writing:
```python
# Without LiteLLM — you'd need different code for every provider:
import anthropic
client = anthropic.Anthropic()
client.messages.create(model="claude-3-opus", ...)

import openai
client = openai.OpenAI()
client.chat.completions.create(model="gpt-4o", ...)

import ollama
ollama.chat(model="qwen2.5-coder", ...)
```

With LiteLLM, one function works for ALL of them:
```python
import litellm
litellm.acompletion(model="claude-opus-4-6",          messages=[...])
litellm.acompletion(model="gpt-4o",                   messages=[...])
litellm.acompletion(model="ollama/qwen2.5-coder:7b",  messages=[...])
```

Same interface. Any model. That is why polycode is "model-agnostic."

```toml
[project.scripts]
polycode = "polycode.main:main"
```

**This line is magic.** It tells pip: "create a file called `polycode.exe` (on
Windows) that, when double-clicked or typed in a terminal, runs the `main` function
inside `polycode/main.py`."

This is why after `pip install -e .` you can type `polycode` from anywhere.

### Installation modes

```bash
# Editable install — changes to your code take effect IMMEDIATELY
# No reinstall needed after editing files
pip install -e .

# Normal install — copies files, edits don't reflect until reinstall
pip install .
```

Always use `-e` during development. It's like putting a shortcut to your source code
instead of copying it.

---

### Your Turn — Experiment #1

Open a terminal and try:

```bash
# See where polycode is installed
py -3 -m pip show polycode

# See the actual .exe file
ls "C:\Users\<YourName>\AppData\Local\Programs\Python\Python312\Scripts" | grep polycode

# See the entry point in action
polycode --help
```

**Build another like this:** Any Python project that needs a terminal command follows
exactly this pattern. The key parts: `[project.scripts]`, `pip install -e .`.

---

## Chapter 2 — The Configuration System

### Theory: Why not just use environment variables directly?

You could write:
```python
import os
api_key = os.environ.get("ANTHROPIC_API_KEY", "")
```

But then:
- No validation — what if it's empty?
- No type conversion — everything is a string
- No defaults
- No documentation of what variables exist
- No layering (env var overrides .env file overrides default)

**pydantic-settings** solves all of this at once.

### The file: `src/polycode/config/settings.py`

```python
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",          # read from .env file
        env_prefix="POLYCODE_",   # POLYCODE_LOCAL_MODE → local_mode
        env_file_encoding="utf-8",
        extra="ignore",           # ignore unknown env vars
        populate_by_name=True,    # allow field name OR alias
    )

    # API keys — note the alias: no POLYCODE_ prefix for standard names
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    ollama_api_base: str = Field(
        default="http://localhost:11434", alias="OLLAMA_API_BASE"
    )

    # polycode-specific settings — these DO get the POLYCODE_ prefix
    daily_budget: float = Field(default=10.0)   # reads POLYCODE_DAILY_BUDGET
    local_mode: bool = Field(default=False)      # reads POLYCODE_LOCAL_MODE
    sandbox_mode: bool = Field(default=False)    # reads POLYCODE_SANDBOX_MODE
    default_model: str = Field(default="")       # reads POLYCODE_DEFAULT_MODEL
```

**How pydantic-settings reads values (priority order):**

```
1. Actual environment variable (highest priority)
   $ export POLYCODE_LOCAL_MODE=true
         ↓ if not set...
2. .env file
   POLYCODE_LOCAL_MODE=false
         ↓ if not set...
3. Default value in code
   local_mode: bool = Field(default=False)   ← lowest priority
```

This means you can always override from the terminal without touching your .env file.

### The Model Registry: `ModelDef`

```python
class ModelDef:
    """One entry in models.yaml — describes a single AI model."""

    def __init__(self, name: str, data: dict) -> None:
        self.name = name               # "qwen-coder-7b"
        self.model = data["model"]     # "ollama/qwen2.5-coder:7b"  ← LiteLLM string
        self.provider = data.get("provider", "unknown")   # "ollama"
        self.context_window = data.get("context_window", 8192)   # max tokens
        self.strengths = data.get("strengths", [])  # ["code_generation", "local"]
        self.cost_tier = data.get("cost_tier", "medium")  # "free", "low", "high"
        self.local = data.get("local", False)   # True = runs on your machine
        self.is_default = data.get("default", False)
```

And the corresponding entry in `models.yaml`:

```yaml
qwen-coder-7b:
  model: ollama/qwen2.5-coder:7b   # ← this is the LiteLLM model string
  provider: ollama
  context_window: 32768             # 32K tokens ≈ ~24,000 words
  strengths: [code_generation, refactoring, local]
  cost_tier: free
  local: true
```

**The key insight:** `models.yaml` is a configuration file, not code. To add a new
AI model, you edit the YAML — no Python changes needed at all.

### The Singleton Pattern

```python
_settings: Settings | None = None   # module-level variable, starts as None

def get_settings() -> Settings:
    global _settings
    if _settings is None:                  # first call: create it
        _settings = Settings()
        _settings.load_models_yaml()
        _settings.export_env_vars()
    return _settings                       # all subsequent calls: return cached
```

**Why a singleton?** Settings are expensive to load (reads files, validates data).
We only want to do it once. Every part of the codebase calls `get_settings()` and
gets the same object back.

```
First call:           Second call:          Hundredth call:
get_settings()        get_settings()        get_settings()
      ↓                     ↓                     ↓
   _settings is None     _settings exists      _settings exists
   → create it           → return it           → return it
   → load yaml
   → return it
```

---

### There Are No Dumb Questions

**Q: What is `export_env_vars()` doing?**

```python
def export_env_vars(self) -> None:
    import os
    mapping = {
        "ANTHROPIC_API_KEY": self.anthropic_api_key,
        "OPENAI_API_KEY": self.openai_api_key,
        "OLLAMA_API_BASE": self.ollama_api_base,
        # ...
    }
    for key, val in mapping.items():
        if val:
            os.environ[key] = val
```

LiteLLM reads API keys from environment variables. But we load them from `.env`
into pydantic. This function copies them back to `os.environ` so LiteLLM can
find them. It's a bridge between two systems.

**Q: Why not just call `load_dotenv()` directly and let LiteLLM read the env?**

We could. But using pydantic-settings gives us type validation, default values,
and a typed Python object to pass around — much cleaner than raw `os.environ.get()`.

---

### Your Turn — Experiment #2

Create a tiny test script to see how settings load:

```python
# test_settings.py  (in the project root)
import sys, os
sys.path.insert(0, "src")

from polycode.config.settings import get_settings

s = get_settings()
print("Models loaded:", list(s.models.keys()))
print("Local mode:", s.local_mode)
print("Default model:", s.default_model_def().name if s.default_model_def() else "none")
print("Ollama base:", s.ollama_api_base)
```

Run it:
```bash
py -3 test_settings.py
```

**Build another like this:** Copy this exact pattern for any Python project with
config: `BaseSettings` class + `.env` file + `get_settings()` singleton.
Works in web apps, CLI tools, data pipelines — anywhere.

---

## Chapter 3 — The Tool Registry (The Hands)

### Theory: How does an AI model "use a tool"?

When you send a message to an AI model, you can also send a list of *available
tools* — each described in JSON. The model doesn't execute the tool itself.
It just says "I want to call this tool with these arguments." Your code then
actually runs the function.

```
YOU:      "Read the file src/main.py"          ← user message
MODEL:    I need to read a file. I'll call     ← model's reasoning (hidden)
          read_file(path="src/main.py")         ← model's tool call request

YOUR CODE: "OK, I see you want read_file."      ← orchestrator sees tool call
           → actually opens the file            ← tool runs
           → sends content back to model        ← tool result

MODEL:    The file contains: [shows content]    ← model continues
```

The JSON schema that describes a tool to the model looks like this:

```json
{
  "name": "read_file",
  "description": "Read the full contents of a file.",
  "parameters": {
    "type": "object",
    "properties": {
      "path": {
        "type": "string",
        "description": "Absolute or relative path to the file."
      }
    },
    "required": ["path"]
  }
}
```

Writing this JSON by hand for every function would be tedious and error-prone.
That is why we have the Tool Registry.

### The file: `src/polycode/tools/registry.py`

The registry uses a **decorator** to automatically generate the JSON schema from
your Python function's type hints.

```python
from polycode.tools.registry import tool

@tool(permission="auto", description="Read a file's contents.")
def read_file(path: str) -> str:
    with open(path) as f:
        return f.read()
```

**What `@tool` does:**

```
1. Reads the function's type hints:  path: str  → "type": "string"
2. Reads the description parameter   → "description": "Read a file's contents."
3. Builds the JSON schema automatically
4. Adds the function to a global registry dictionary
5. Wraps the function (it still works exactly as before)
```

**The decorator in detail:**

```python
# From src/polycode/tools/registry.py

_registry: dict[str, ToolDef] = {}    # global: name → ToolDef

@dataclass
class ToolDef:
    name: str
    fn: Callable               # the actual Python function
    schema: dict               # the JSON schema sent to the model
    permission_level: str      # "auto" | "ask_once" | "always_ask" | "deny"
    description: str
    tags: list[str]

def tool(permission: str = "ask_once", description: str = "", tags: list = []):
    """The @tool decorator factory."""

    def decorator(fn: Callable) -> Callable:
        schema = _build_schema(fn, description)   # inspect → JSON
        td = ToolDef(
            name=fn.__name__,
            fn=fn,
            schema=schema,
            permission_level=permission,
            description=description,
            tags=tags,
        )
        _registry[fn.__name__] = td   # register globally
        return fn                      # return unchanged function

    return decorator
```

**How `_build_schema` works:**

```python
import inspect, typing

def _build_schema(fn: Callable, description: str) -> dict:
    hints = typing.get_type_hints(fn)   # {"path": str, "return": str}
    sig = inspect.signature(fn)          # full signature with defaults

    properties = {}
    required = []

    for param_name, param in sig.parameters.items():
        if param_name == "return":
            continue

        py_type = hints.get(param_name, str)
        json_type = _py_to_json_type(py_type)   # str→"string", int→"integer", etc.

        properties[param_name] = {"type": json_type}
        if param.default is inspect.Parameter.empty:   # no default = required
            required.append(param_name)

    return {
        "name": fn.__name__,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        }
    }
```

**The parallel dispatch — why it matters:**

```python
# From orchestrator: the model asks for TWO tools at once
tool_calls = [
    {"name": "read_file",   "args": {"path": "src/auth.py"}},
    {"name": "grep_files",  "args": {"pattern": "def login"}},
]

# WITHOUT parallel dispatch (slow):
result1 = await read_file("src/auth.py")    # wait 50ms
result2 = await grep_files("def login")     # wait 30ms
# Total: 80ms

# WITH parallel dispatch (fast):
results = await asyncio.gather(
    dispatch("read_file",  {"path": "src/auth.py"}),
    dispatch("grep_files", {"pattern": "def login"}),
)
# Total: 50ms  (the longer one — they run at the same time)
```

```python
async def dispatch_parallel(calls: list[dict]) -> list[str]:
    """Run all tool calls concurrently. Return results in same order."""
    tasks = [dispatch(c["name"], c["args"]) for c in calls]
    return await asyncio.gather(*tasks)
```

---

### There Are No Dumb Questions

**Q: Why is `_registry` a module-level dictionary?**

Because it needs to be accessible from anywhere in the codebase without passing
it around. When `orchestrator.py` needs the list of tools, it calls
`get_registry()`. When `files.py` registers `read_file`, it writes to the same
dictionary. This "global but controlled" pattern is called a **module singleton**.

**Q: Why separate `dispatch` from the actual function?**

Because dispatch does three things the raw function doesn't:
1. Looks up the function by name (string → callable)
2. Checks permissions (calls `PermissionGate.check()`)
3. Runs sync functions in a thread pool so they don't block the async event loop

---

### Your Turn — Experiment #3

Write your own tool from scratch:

```python
# my_tools.py (anywhere in the project)
from polycode.tools.registry import tool

@tool(
    permission="auto",
    description="Count the number of lines in a file."
)
def count_lines(path: str) -> str:
    """Returns the line count of a file as a string."""
    try:
        with open(path, encoding="utf-8") as f:
            count = sum(1 for _ in f)
        return f"{path}: {count} lines"
    except FileNotFoundError:
        return f"Error: file not found: {path}"

# Test it directly (no agent needed):
result = count_lines("src/polycode/main.py")
print(result)
```

Then check it was registered:
```python
from polycode.tools.registry import get_registry
reg = get_registry()
print("count_lines" in reg)           # True
print(reg["count_lines"].schema)      # the JSON schema
```

**Build another like this:** The `@tool` decorator pattern is the same pattern
used by FastAPI for web routes (`@app.get("/path")`), by Click for CLI commands
(`@cli.command()`), and by many test frameworks. Decorators that register things
into a global dictionary are everywhere in Python.

---

## Chapter 4 — The Permission Gate (The Conscience)

### Theory: Why do we need permissions?

An AI model can make mistakes. It might try to delete a file it shouldn't, run a
dangerous bash command, or commit half-finished code. The Permission Gate is the
safety layer that sits between the model's request and the actual execution.

```
MODEL SAYS:              "call delete_file(path='important_data.csv')"
                                          ↓
PERMISSION GATE:         "delete_file has level=always_ask"
                         → shows preview to user
                         → asks: "Allow? [y/n]"
                                          ↓
USER SAYS:               "n"
                                          ↓
RESULT:                  Tool blocked. Model told: "User denied this action."
```

### The four permission levels

```
auto         → Execute silently. Used for safe read-only tools.
              Example: read_file, grep_files, git_status

ask_once     → Ask the first time. If user says yes, remember it for this
              session. Second call: auto-approve. Example: write_file, run_bash

always_ask   → Ask EVERY time, no memory. For scary actions.
              Example: delete_file, git_commit, git_push

deny         → Never execute. Blocked entirely. Example: rm -rf, format_disk
```

### The file: `src/polycode/tools/permissions.py`

```python
@dataclass
class PermissionGate:
    permissions: dict[str, str]        # {"read_file": "auto", "delete_file": "always_ask"}
    path_rules: list[dict[str, str]]   # path-based overrides
    console: Console                   # Rich console for displaying prompts
    _session_grants: dict[str, bool]   # cache: tool → True/False (ask_once memory)
```

**The `check()` method — the core logic:**

```python
async def check(self, td: ToolDef, args: dict) -> bool:
    level = self._resolve_level(td.name, args)

    if level == "deny":
        print(f"✗ {td.name} is blocked by policy.")
        return False          # ← don't run

    if level == "auto":
        return True           # ← run immediately, no prompt

    if level == "ask_once" and td.name in self._session_grants:
        return self._session_grants[td.name]   # ← use cached answer

    # Need to ask the user
    approved = await self._prompt(td, args, level)

    if level == "ask_once":
        self._session_grants[td.name] = approved   # ← remember for session

    return approved
```

**The path-based rules** — more fine-grained control:

```yaml
# In project settings.yaml — protect production config
permission_path_rules:
  - path: "config/production/*"
    edit_file: always_ask
    delete_file: deny
  - path: "tests/*"
    run_bash: auto      # tests directory: auto-approve running tests
```

```python
def _resolve_level(self, tool_name: str, args: dict) -> str:
    # Extract path from tool arguments (whatever it's called)
    path_arg = args.get("path") or args.get("file") or args.get("cwd") or ""

    if path_arg:
        for rule in self.path_rules:
            if Path(str(path_arg)).match(rule.get("path", "")):
                if tool_name in rule:
                    return rule[tool_name]   # path rule wins

    # Fall back to tool-level default
    return self.permissions.get(tool_name, "ask_once")
```

**The diff preview — user experience detail:**

When the model wants to edit a file, instead of showing the raw JSON arguments
(confusing), we show a colored diff:

```python
def _show_preview(self, td: ToolDef, args: dict) -> None:
    if td.name == "edit_file":
        # Show:  old content (red) → new content (green)
        render_edit_diff(args["path"], args["old_str"], args["new_str"], self.console)
        return

    if td.name == "apply_patch":
        render_patch_diff(args["path"], args["unified_diff"], self.console)
        return

    # Generic: show JSON args in a panel
    args_text = json.dumps(args, indent=2)
    self.console.print(Panel(Syntax(args_text, "json"), title=td.name))
```

---

### There Are No Dumb Questions

**Q: Why is `_session_grants` not saved to disk?**

It's intentional. When you start a new polycode session, the permission gate starts
fresh. `ask_once` means "once per session" — not "once forever". If it were saved
to disk, a rogue model could exploit previously granted permissions.

**Q: What if the user's terminal doesn't support async input?**

The prompt uses `asyncio.to_thread(input, "")` — it runs the blocking `input()`
call in a thread pool so it doesn't freeze the async event loop.

---

## Chapter 5 — The File Tools (The Hands in Action)

### Theory: Why not just let the model run `open()` directly?

Because:
1. The model doesn't execute Python. It calls tools.
2. We need undo/redo — if the model edits a file wrong, you can revert.
3. We need audit logging — every change is tracked.
4. Surgical edits (old_str → new_str) are more token-efficient than full rewrites.

### The file: `src/polycode/tools/files.py`

**The undo stack:**

```python
# Module-level — one stack for the whole session
_undo_stack: list[tuple[Path, str]] = []
#                    ^path    ^original content before edit
```

**`edit_file` — the most important tool:**

```python
@tool(permission="ask_once", description="...")
def edit_file(path: str, old_str: str, new_str: str) -> str:
    """
    Replace EXACTLY old_str with new_str in the file.
    Fails if old_str appears 0 or 2+ times (ambiguous).
    """
    p = Path(path)
    original = p.read_text(encoding="utf-8")

    count = original.count(old_str)
    if count == 0:
        return f"Error: old_str not found in {path}"
    if count > 1:
        return f"Error: old_str appears {count} times — make it unique"

    # Save original to undo stack BEFORE modifying
    _undo_stack.append((p, original))

    # Do the replacement
    new_content = original.replace(old_str, new_str, 1)
    p.write_text(new_content, encoding="utf-8")

    return f"Edited {path} — {len(new_content) - len(original):+d} chars"
```

**Why `edit_file` instead of `write_file` for changes?**

```
write_file(path, full_content)
  → model must repeat the ENTIRE file in new_content
  → a 500-line file costs 500 lines of tokens every edit
  → expensive and slow

edit_file(path, old_str, new_str)
  → model only sends the changed section
  → a 3-line change costs 3 lines of tokens
  → 100x more efficient
```

**`undo_last`:**

```python
def undo_last(n: int = 1) -> list[str]:
    results = []
    for _ in range(n):
        if not _undo_stack:
            break
        path, original = _undo_stack.pop()      # take from top of stack
        path.write_text(original, encoding="utf-8")  # restore
        results.append(f"Reverted: {path}")
    return results
```

This is a **stack** data structure — Last In, First Out. The most recent edit
is undone first. Same pattern as Ctrl+Z in any text editor.

**`file_tree` — giving the model a map:**

```python
@tool(permission="auto", description="Show a directory tree.")
def file_tree(directory: str = ".", max_depth: int = 3) -> str:
    """Returns a tree like the `tree` command."""
    result = []
    for root, dirs, files in os.walk(directory):
        # Skip hidden/cache directories
        dirs[:] = [d for d in dirs if not d.startswith((".","__"))]

        depth = root.replace(directory, "").count(os.sep)
        if depth >= max_depth:
            continue

        indent = "  " * depth
        result.append(f"{indent}{os.path.basename(root)}/")
        for file in sorted(files):
            result.append(f"{indent}  {file}")

    return "\n".join(result)
```

---

## Chapter 6 — Putting It All Together (The Full Data Flow)

Here is exactly what happens when you type a message and press Enter:

```
YOU TYPE:  "read the main.py file and explain what it does"
                          │
                          ▼
         ┌─────────────────────────────────┐
         │  _expand_at_mentions(text)       │
         │  (no @-mentions here, pass thru) │
         └──────────────┬──────────────────┘
                        │
                        ▼
         ┌─────────────────────────────────┐
         │  route(user_message, settings)  │
         │                                 │
         │  Router LLM classifies it:      │
         │  task_type = "explanation"      │
         │  complexity = "low"             │
         │  → picks claude-haiku (cheap)   │
         └──────────────┬──────────────────┘
                        │ RoutingDecision
                        ▼
         ┌─────────────────────────────────┐
         │  orchestrator.run(              │
         │    user_message=...,            │
         │    decision=...,               │
         │    messages=[...],             │
         │  )                              │
         │                                 │
         │  ┌───────────────────────────┐  │
         │  │  ITERATION 1              │  │
         │  │                           │  │
         │  │  Model thinks:            │  │
         │  │  "I need to read the      │  │
         │  │   file first"             │  │
         │  │                           │  │
         │  │  Model calls:             │  │
         │  │  read_file("main.py")     │  │
         │  └──────────┬────────────────┘  │
         │             │                   │
         │  PermissionGate.check():        │
         │  read_file → "auto" → OK        │
         │             │                   │
         │  files.read_file("main.py")     │
         │  → returns file contents        │
         │             │                   │
         │  ┌──────────▼────────────────┐  │
         │  │  ITERATION 2              │  │
         │  │                           │  │
         │  │  Model has file content.  │  │
         │  │  Model writes explanation.│  │
         │  │  No more tool calls.      │  │
         │  │  → DONE                   │  │
         │  └───────────────────────────┘  │
         └──────────────┬──────────────────┘
                        │
                        ▼
         ┌─────────────────────────────────┐
         │  StreamRenderer displays output  │
         │  (token by token as it arrives) │
         └─────────────────────────────────┘
```

**The message list that flows through:**

```python
messages = [
    {"role": "system",    "content": "You are polycode, a coding agent..."},
    {"role": "user",      "content": "read the main.py file and explain what it does"},
    # ↑ sent to model
    {"role": "assistant", "content": "", "tool_calls": [
        {"name": "read_file", "args": {"path": "main.py"}}
    ]},
    # ↑ model's response with tool call
    {"role": "tool",      "content": "# main.py\nimport click\n..."},
    # ↑ our tool's result, sent back to model
    {"role": "assistant", "content": "The main.py file sets up the CLI entry point..."},
    # ↑ model's final answer
]
```

Every turn appends to this list. The model always sees the full conversation history.

---

## Chapter 7 — The Entry Point

### The file: `src/polycode/main.py`

```python
import click
from polycode.config.settings import get_settings
from polycode.cli.repl import run

@click.command()
@click.option("--model",   default="", help="Force a specific model name.")
@click.option("--local",   is_flag=True, help="Local models only (Ollama).")
@click.option("--sandbox", is_flag=True, help="Route bash through Docker.")
@click.option("--resume",  default="", help="Resume session ID.")
@click.option("--prompt",  default="", help="One-shot mode: run and exit.")
def main(model, local, sandbox, resume, prompt):
    """polycode — model-agnostic coding agent."""

    settings = get_settings()

    if local:
        settings.local_mode = True
    if sandbox:
        settings.sandbox_mode = True
    if model:
        settings.default_model = model

    import asyncio
    asyncio.run(
        run(settings, resume_id=resume, one_shot=prompt)
    )
```

**Click decorators:**
- `@click.command()` — makes this function a CLI command
- `@click.option(...)` — defines `--flag` arguments
- `is_flag=True` — means `--local` sets a boolean (no value needed)

**`asyncio.run()`** — this is the bridge between sync code (Click) and async code
(everything else). The entire agent system is `async` because:
- LLM API calls are I/O-bound (waiting for network)
- File reads can be slow
- Multiple tools run in parallel with `asyncio.gather()`

All of that requires an async event loop, which `asyncio.run()` creates.

---

## Chapter 8 — Part 1 Summary

You now understand the **complete foundation** of polycode:

```
pyproject.toml          → packaging + entry point (polycode command)
settings.py             → layered config (env → .env → defaults)
models.yaml             → model registry (no-code model adding)
registry.py             → @tool decorator (auto-generates JSON schemas)
permissions.py          → PermissionGate (4 levels + path rules + audit log)
files.py                → file tools with undo stack + surgical edits
main.py                 → Click CLI entry point → asyncio.run() → REPL
```

### The patterns you can reuse in any project

| Pattern | Where | Reuse it when... |
|---|---|---|
| `pip install -e .` + `[project.scripts]` | `pyproject.toml` | Any Python CLI tool |
| `BaseSettings` + `.env` + singleton | `settings.py` | Any app with config |
| `@decorator` that registers to a dict | `registry.py` | Plugin systems, route handlers |
| `_undo_stack: list[tuple[Path, str]]` | `files.py` | Any editor with undo |
| `asyncio.gather()` for parallel I/O | `registry.py` | Any async code with independent tasks |
| `asyncio.to_thread()` for sync in async | `permissions.py` | Running blocking code without freezing |

---

## What's Next — Part 2 Preview

Part 2 covers the **Router Agent** and **Orchestrator** — the actual brains of the
system. You will learn:

- How the ReAct (Reason + Act) loop works
- How to stream tokens from an LLM and display them live
- How the Router Agent classifies tasks and selects models
- How the Orchestrator merges parallel tool call responses
- How context window management works (and why it matters)

---

*Part 1 complete. Questions? Read the code in `src/polycode/config/` and
`src/polycode/tools/` — everything described here is exactly what's there.*
