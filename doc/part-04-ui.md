# Part 4 — The Terminal UI
## From a Blank Screen to a Professional Developer Tool

> **Head First polycode — Part 4**
> Prerequisites: Parts 1–3. You understand tools, the ReAct loop, and memory.
> Now we build everything the user actually *sees and touches*.

---

## Why Does the UI Even Need Its Own Part?

Let me be honest with you. Many developers — even good ones — treat the terminal UI as
an afterthought. They write `print()` statements and call it done.

But here's the thing: **the UI is the product.** The user never sees your Router Agent
algorithm. They never see your mtime cache. They see the terminal. They see whether
the diff is colored or a wall of raw text. They feel whether the response appears
letter-by-letter (alive) or all at once after 10 seconds of silence (broken).

polycode's UI is built across five files, each with a laser-focused job:

```
display.py      → ALL rendering (one place, swappable)
diff_viewer.py  → colored diffs before file edits
completer.py    → tab completion for /commands, @files, models
commands.py     → every /command handler + shared state
repl.py         → the main loop wiring everything together
```

We'll build understanding of each from the ground up.

---

# PHASE 1 — The Problem with `print()`

## Why not just use print()?

Let's start at the very beginning. When you first build a CLI tool, you write this:

```python
print("Agent is thinking...")
print(f"Tool called: read_file(path='auth.py')")
print("Here is the result:")
print(result)
```

It works. But now imagine you want:
- The word "error" to appear in **red**
- A box drawn around the welcome message
- A table of sessions with aligned columns
- Syntax-highlighted code
- Text that updates *in place* as tokens stream in

Now you're writing 200 lines of ANSI escape codes:
```python
print("\033[1;31mERROR\033[0m: Something went wrong")  # red bold
```

This is unreadable, unmaintainable, and breaks on Windows terminals that don't
support ANSI codes.

**The solution is Rich.** Rich is a Python library that handles all terminal
rendering — colors, tables, panels, syntax highlighting, live updates — with a
clean API and cross-platform support.

Think of Rich as the **CSS of terminals.** Just like CSS separates style from
HTML content, Rich separates rendering from logic.

---

## The Shared Console — One Terminal Voice

### Why one console for the whole program?

Imagine a theater production. Every actor on stage doesn't have their own
microphone and sound system. There's one sound system, operated by one person,
that everything goes through. Consistent volume, consistent quality, consistent
control.

The polycode equivalent:

```python
# src/polycode/cli/display.py

from rich.console import Console
from rich.theme import Theme

THEME = Theme({
    "info":    "cyan",
    "warn":    "yellow",
    "error":   "bold red",
    "success": "bold green",
    "dim":     "dim",
    "model":   "bold magenta",
    "tool":    "bold yellow",
    "cost":    "bold cyan",
    "prompt":  "bold white",
})

console = Console(theme=THEME, highlight=True)
```

This `console` object is **the one and only terminal voice** for the entire
application. Every module that needs to print something imports it:

```python
from polycode.cli import display
display.console.print("[error]Something broke[/error]")
display.console.print("[success]File saved![/success]")
display.console.print("[model]claude-sonnet[/model]")
```

**Why a custom theme?** Without it, you'd write the color everywhere:
```python
console.print("[bold red]Error[/bold red]: ...")    # messy
console.print("[error]Error[/error]: ...")           # semantic — theme maps it
```

With the theme, if you ever want to change "error" from bold red to something else,
you change it in **one place**. Not in 50 `print()` calls spread across the codebase.

This is the **Single Responsibility Principle** applied to styling.

---

### Your Turn — Experiment #7: Play with Rich

```python
# test_rich.py
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.theme import Theme

theme = Theme({"special": "bold magenta"})
console = Console(theme=theme)

# Panels
console.print(Panel("Hello from Rich!", border_style="cyan"))

# Custom theme
console.print("[special]This text is bold magenta[/special]")

# Tables
table = Table(title="Models")
table.add_column("Name", style="cyan")
table.add_column("Cost", style="dim")
table.add_row("claude-sonnet", "medium")
table.add_row("qwen-coder-7b", "free")
console.print(table)
```

Run it and experiment. Change the theme colors. Add more table columns.
This exact pattern is used in `_cmd_models` in `commands.py`.

---

# PHASE 2 — Welcoming the User

## The Welcome Banner

When you open polycode, the first thing you see is:

```
╭──────────────────────────────────────────────────────╮
│  polycode v0.1.0  LOCAL                               │
│  Model: qwen-coder-7b   Type /help for commands...   │
╰──────────────────────────────────────────────────────╯
```

That's a `Panel` — Rich's way of drawing a box around content.

```python
def welcome(version: str, model_name: str, local_mode: bool, sandbox: bool) -> None:
    # Build the flags string  →  "LOCAL"  or  "SANDBOX"  or  "LOCAL  SANDBOX"
    flags: list[str] = []
    if local_mode:
        flags.append("[green]LOCAL[/green]")
    if sandbox:
        flags.append("[yellow]SANDBOX[/yellow]")
    flag_str = "  " + " ".join(flags) if flags else ""

    console.print(
        Panel(
            # The content inside the box — f-string with Rich markup
            f"[bold cyan]polycode[/bold cyan] [dim]v{version}[/dim]{flag_str}\n"
            f"Model: [model]{model_name}[/model]   "
            "[dim]Type /help for commands | /model <name> to switch | exit to quit[/dim]",
            border_style="cyan",
            padding=(0, 2),   # ← 0 rows, 2 columns of padding inside the box
        )
    )
```

**Design decision:** The flags are green (LOCAL) or yellow (SANDBOX) because:
- Green = safe, self-contained, no money spent
- Yellow = caution, commands run in Docker, different behavior

These are the same traffic light semantics every developer already understands.

## Turn Separators — Visual Rhythm

After the welcome, every turn gets a header line that shows what's happening:

```python
def turn_header(model_name: str, task_type: str, strategy: str) -> None:
    label = f" {model_name} · {task_type}"
    if strategy == "plan":
        label += " · PLAN MODE"
    console.print(Rule(label, style="dim cyan"))
```

`Rule` draws a horizontal line across the terminal — like an `<hr>` in HTML —
with optional text centered in it:

```
───────────────────  qwen-coder-7b · quick_response  ──────────────────
```

This gives the user a clear visual boundary between each turn. Without it,
responses from different turns blend into each other and the terminal becomes
a wall of text.

**The analogy:** Turn headers are like chapter headings in a book. They tell you
"a new section is starting" so your eye knows where to focus.

---

# PHASE 3 — Streaming: Making the Agent Feel Alive

## The Most Important UX Feature You've Never Thought About

Here's an experiment. Open two tabs. In tab one, a website loads in 3 seconds
but shows nothing until it's done. In tab two, the same website loads in 3 seconds
but you can see the text appearing, the images loading, the layout building.

Tab two *feels* faster even though it isn't.

This is the psychology behind streaming. The AI response might take 8 seconds
to generate fully. Streaming makes it feel like the agent is *thinking* — alive,
working, present — rather than frozen.

## The StreamRenderer — Live Token Display

```python
class StreamRenderer:
    """
    Context manager that renders streaming LLM tokens with Rich Live.

    Usage:
        with StreamRenderer(console) as renderer:
            renderer.feed("Hello")
            renderer.feed(", world")
            renderer.feed("!")
            # Terminal shows: Hello, world!  (updating in real time)
    """

    def __init__(self, con: Console | None = None) -> None:
        self._console = con or console
        self._buffer = ""          # accumulates ALL tokens received so far
        self._live: Live | None = None
```

### Understanding Context Managers

Before we go further, let's understand `with StreamRenderer() as rend:`.

A **context manager** is a Python object that has two special methods:
- `__enter__`: runs when you enter the `with` block — sets things up
- `__exit__`: runs when you leave the `with` block — tears things down

**The analogy:** A context manager is like checking in and checking out of a hotel.
`__enter__` = check in (get the room key, set up your stuff).
`__exit__` = check out (return the key, clean up after yourself).

```python
# What Python actually does:
renderer = StreamRenderer(console)
renderer.__enter__()    # ← check in
try:
    # ... your code here ...
    renderer.feed("Hello")
finally:
    renderer.__exit__()  # ← check out (always runs, even if exception)
```

```python
def __enter__(self) -> "StreamRenderer":
    self._live = Live(
        Markdown(""),           # ← start with empty markdown
        console=self._console,
        refresh_per_second=20,  # ← redraw 20 times per second
        vertical_overflow="visible",  # ← don't clip long responses
    )
    self._live.__enter__()  # start the Live display
    return self             # ← return self so "as renderer" works

def __exit__(self, *args: object) -> None:
    if self._live:
        self._live.__exit__(*args)  # stop the Live display
        self._live = None
```

```python
def feed(self, token: str) -> None:
    """Append a token and refresh the display."""
    self._buffer += token          # ← add the new token to everything received
    if self._live:
        self._live.update(         # ← redraw the entire display
            Markdown(self._buffer) # ← as formatted Markdown
        )
```

**The key insight:** Every time `feed()` is called, we:
1. Append the new token to the buffer
2. Re-render the ENTIRE buffer as Markdown

We don't render just the new token. We render everything. This is why the
output looks polished — headings, bold text, code blocks, and lists all
format correctly as they accumulate.

### How tokens flow from the LLM to your terminal

```
LiteLLM API response stream
  │
  │  chunk: "Hello"
  ▼
orchestrator._stream_completion()
  │
  │  if delta.content:
  │      content_parts.append(delta.content)
  │      await self._stream_cb(delta.content)   ← callback
  ▼
repl.py's stream_token() callback
  │
  │  rend.feed(delta.content)
  ▼
StreamRenderer.feed()
  │
  │  self._buffer += "Hello"
  │  self._live.update(Markdown("Hello"))
  ▼
Rich Live updates the terminal
  │
  ▼
User sees: Hello  (immediately, before the rest arrives)
```

This chain is why a response appears letter by letter. Each token — sometimes
a single character, sometimes a word — travels this entire path in milliseconds.

### The Markdown rendering decision

Why `Markdown(self._buffer)` and not just `Text(self._buffer)`?

Because LLMs naturally produce Markdown. When the model writes:

```
**Fixed:** The timestamp comparison was using `>` instead of `<`.

See `src/auth.py` line 42:
```python
if token_expiry < now:   # was: token_expiry > now
```

If we render as plain text, the asterisks and backticks show up literally.
If we render as Markdown, you get:

> **Fixed:** The timestamp comparison was using `>` instead of `<`.

That's the difference between a professional tool and a toy.

---

# PHASE 4 — The Diff Viewer: Trust Through Transparency

## The Problem: Would You Sign a Contract Without Reading It?

Imagine hiring a contractor to renovate your kitchen. You're in the other room.
They start drilling. You have no idea what they're doing until it's done.

That's what it feels like when an AI agent edits your files without showing you
what it's about to change.

The diff viewer solves this. Before ANY file edit is applied, the user sees
exactly what will change — in color — and approves it.

```
╭─ diff  src/auth/handlers.py  +3 -1 ──────────────────────────────────╮
│  @@ -40,7 +40,9 @@                                                    │
│   def login(user, password):                                           │
│       token = generate_token(user)                                     │
│  -    if token.expiry > now():     # BUG: wrong comparison            │
│  +    if token.expiry < now():     # FIX: token is expired if < now   │
│       return token                                                     │
╰────────────────────────────────────────────────────────────────────────╯
  Allow edit_file? [y]es / [n]o / [a]lways (session) / [N]ever (session)
```

## The file: `src/polycode/cli/diff_viewer.py`

### Understanding `difflib.unified_diff`

Python's standard library has a module called `difflib` that computes the
difference between two sequences of text. We use `unified_diff` — the same
format used by `git diff`.

```python
import difflib

old = ["line A\n", "line B\n", "line C\n"]
new = ["line A\n", "line B modified\n", "line C\n"]

diff = list(difflib.unified_diff(
    old, new,
    fromfile="a/myfile.py",
    tofile="b/myfile.py",
    n=3,          # context lines around changes
    lineterm="",  # don't add extra newlines
))

# diff is a list of strings:
# ["--- a/myfile.py", "+++ b/myfile.py",
#  "@@ -1,3 +1,3 @@",
#  " line A",
#  "-line B",
#  "+line B modified",
#  " line C"]
```

Lines starting with `-` were removed. Lines starting with `+` were added.
Lines with a space are unchanged context. The `@@` line tells you the line numbers.

### The full `render_edit_diff` function

```python
def render_edit_diff(
    path: str,
    old_str: str,       # the exact text being replaced
    new_str: str,       # the new text that replaces it
    console: Console,
    context_lines: int = 3,
) -> None:

    # Step 1: Split strings into lists of lines (difflib needs lists)
    old_lines = old_str.splitlines(keepends=True)   # keepends=True preserves \n
    new_lines = new_str.splitlines(keepends=True)

    # Step 2: Compute the diff
    diff = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=context_lines,
            lineterm="",
        )
    )

    # Step 3: Handle no-change case
    if not diff:
        console.print(Padding("[dim]No textual change.[/dim]", (0, 2)))
        return

    diff_text = "\n".join(diff)

    # Step 4: Cap very long diffs (don't flood the terminal)
    MAX_LINES = 80
    diff_lines = diff_text.splitlines()
    truncated = False
    if len(diff_lines) > MAX_LINES:
        diff_text = "\n".join(diff_lines[:MAX_LINES])
        truncated = True

    # Step 5: Count additions and removals for the summary
    added   = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---"))
    #                                                         ^^^
    # The "+++" and "---" lines are file headers, not actual changes — skip them

    # Step 6: Build the title with file name + change stats
    summary = Text()
    summary.append(f"+{added} ",  style="bold green")
    summary.append(f"-{removed}", style="bold red")

    title = Text()
    title.append("diff  ",  style="dim")
    title.append(path,      style="bold cyan")
    title.append("  ")
    title.append_text(summary)

    # Step 7: Render with Rich syntax highlighting
    console.print(
        Panel(
            Syntax(
                diff_text,
                "diff",              # ← tells Rich: this is a diff, use diff colors
                theme="monokai",     # ← dark theme, looks great on black terminals
                background_color="default",   # ← transparent background
                line_numbers=False,
                word_wrap=False,     # ← diffs break if word-wrapped
            ),
            title=title,
            border_style="cyan",
            padding=(0, 1),
        )
    )
```

**The `"diff"` lexer is the key.** When you pass `"diff"` to `Syntax()`, Rich
knows that lines starting with `+` should be colored green and lines starting
with `-` should be colored red. This is handled by the Pygments library (a
syntax highlighter) that Rich uses internally.

### The `render_patch_diff` variant

`render_patch_diff` is simpler — it receives a pre-computed unified diff string
(used by `apply_patch` tool) rather than computing one from old/new strings.
Same rendering, different input:

```python
def render_patch_diff(path: str, unified_diff: str, console: Console) -> None:
    # Count lines for the summary (same logic as before)
    diff_lines = unified_diff.splitlines()
    added   = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---"))

    console.print(
        Panel(
            Syntax(
                unified_diff[:4000] + ("\n…" if len(unified_diff) > 4000 else ""),
                "diff",
                theme="monokai",
                background_color="default",
            ),
            title=Text.from_markup(f"[bold cyan]patch {path}[/bold cyan]  ") + summary,
            border_style="cyan",
            padding=(0, 1),
        )
    )
```

**Why cap at 4,000 characters?** A patch for a large file could be 50,000 chars.
Displaying all of it would scroll the terminal for minutes. The cap shows enough
to understand what changed while keeping the UX clean.

---

# PHASE 5 — Tab Completion: The Power User's Best Friend

## Why Does Tab Completion Matter?

Open a terminal and type `git che` then press Tab. It completes to `git checkout`.
Press Tab again. It shows you all the subcommands.

Now imagine polycode without tab completion. You'd need to remember every
command name, every model name, every session ID. You'd make typos constantly.

With completion:
- Type `/mo` + Tab → `/model`
- Type `/model cl` + Tab → shows `claude-opus`, `claude-sonnet`, `claude-haiku`
- Type `@src/` + Tab → shows all files in `src/`

This is the difference between a tool and a *good* tool.

## The file: `src/polycode/cli/completer.py`

### The `Completer` interface

`prompt_toolkit` (the library that powers our interactive input) defines a
`Completer` base class with one method you must implement:

```python
from prompt_toolkit.completion import Completer, Completion

class MyCompleter(Completer):
    def get_completions(
        self,
        document: Document,      # contains what the user has typed so far
        complete_event: CompleteEvent,
    ) -> Iterable[Completion]:
        # yield Completion objects
        yield Completion("hello", display="hello", display_meta="a greeting")
```

A `Completion` object has:
- **text**: what gets inserted when the user accepts the completion
- **start_position**: how many characters to go back before inserting (negative = go left)
- **display**: what appears in the completion menu (can differ from text)
- **display_meta**: the gray hint shown next to the completion

### PolycodeCompleter — the three branches

```python
class PolycodeCompleter(Completer):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings   # needs model list for /model completions

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor   # everything left of the cursor

        # Branch 1: @file completion
        if "@" in text:
            at_pos = text.rfind("@")          # find the LAST @ sign
            partial = text[at_pos + 1:]       # "src/po" in "@src/po"
            yield from self._at_completions(partial)
            return

        # Branch 2: /command completion
        if text.startswith("/"):
            parts = text.split(" ", 1)
            cmd = parts[0]          # "/mo"
            arg_partial = parts[1] if len(parts) > 1 else None

            if arg_partial is None:
                # Still typing the command name
                for name, desc in _COMMANDS:
                    if name.startswith(cmd):
                        yield Completion(
                            name[len(cmd):],    # ← only the REMAINING characters
                            display=name,
                            display_meta=desc,
                        )
                return

            # Typing argument after the command
            if cmd == "/model":
                yield from self._model_completions(arg_partial)
            elif cmd == "/resume":
                yield from self._session_completions(arg_partial)
            elif cmd == "/sandbox":
                for val in ("on", "off"):
                    if val.startswith(arg_partial):
                        yield Completion(val[len(arg_partial):], display=val)
            elif cmd == "/agent":
                for val, meta in (
                    ("spawn",  "Start a background subagent"),
                    ("result", "Wait for subagent output"),
                    ("kill",   "Cancel a running subagent"),
                ):
                    if val.startswith(arg_partial):
                        yield Completion(val[len(arg_partial):], display=val, display_meta=meta)
```

**The `name[len(cmd):]` trick:**

If the user typed `/mo` and we're completing `/model`:
- `cmd = "/mo"`  (length 3)
- `name = "/model"` (length 6)
- `name[len(cmd):] = name[3:] = "del"`

We insert only `"del"` — the part the user HASN'T typed yet. This avoids
duplicating the characters already on screen.

### @-file completion — walking the filesystem

```python
def _at_completions(self, partial: str) -> Iterable[Completion]:
    """Complete @partial to matching file paths under the project root."""
    root = Path.cwd()
    count = 0

    for path in sorted(root.rglob("*")):    # walk entire tree
        if count >= 60:
            break     # ← never show more than 60 options

        if not path.is_file():
            continue

        # Skip noise: hidden dirs, caches, package dirs
        if any(p in _SKIP_DIRS for p in path.parts):
            continue

        rel = str(path.relative_to(root))   # "src/polycode/agent/router.py"

        # Match if partial is at the start OR anywhere in the path
        if rel.lower().startswith(partial.lower()):
            suffix = rel[len(partial):]     # the part to insert
            yield Completion(
                suffix,
                start_position=-len(partial),   # go back over what was typed
                display=rel,
                display_meta=_file_meta(path),  # file size hint
            )
            count += 1
```

**Why `start_position=-len(partial)`?**

If the user typed `@src/auth` and we're completing `src/auth.py`:
- `partial = "src/auth"` (8 chars)
- We want to insert `"src/auth.py"` — but the user already typed `"src/auth"`
- `start_position=-8` tells prompt_toolkit: "go back 8 characters, then insert"
- Result: cursor moves left 8 chars, deletes `"src/auth"`, inserts `"src/auth.py"`

It looks seamless to the user — like normal tab completion.

### Model name completion with metadata

```python
def _model_completions(self, partial: str) -> Iterable[Completion]:
    # Always offer "auto" first
    if "auto".startswith(partial):
        yield Completion(
            "auto"[len(partial):],
            display="auto",
            display_meta="Router Agent selects automatically",
        )

    for name, model_def in self._settings.models.items():
        if name.startswith(partial):
            meta = f"{model_def.cost_tier} · {', '.join(model_def.strengths[:2])}"
            if model_def.local:
                meta = "local · " + meta

            yield Completion(
                name[len(partial):],
                display=name,
                display_meta=meta,   # "local · free · code_generation, refactoring"
            )
```

When the user types `/model cl` and presses Tab, they see:

```
claude-opus      high · architecture, complex_reasoning
claude-sonnet    medium · coding, debugging
claude-haiku     low · quick_response, documentation
```

The metadata comes directly from `models.yaml` — no hardcoding.

---

# PHASE 6 — Commands: The User's Control Panel

## The Shared State Problem

Before we look at commands, we need to understand the problem they all share.

Every command handler needs access to the same set of things:
- The current model selection
- The conversation history
- The token usage counter
- The permission gate
- The session being written

How do you share this state between 15 different functions without making each
one take 15 parameters?

The answer is a **state object** — a single dataclass that holds everything.

## The file: `src/polycode/cli/commands.py`

### REPLState — the session's single source of truth

```python
@dataclass
class REPLState:
    """All mutable state shared between the REPL loop and command handlers."""

    settings: Settings          # loaded models.yaml, .env values
    session: Session            # current session (for /save, /resume)
    messages: list[dict]        # the entire conversation history
    usage: TokenUsage           # accumulated token counts
    ctx_mgr: ContextManager     # tracks context window usage
    current_decision: RoutingDecision | None = None  # last routing result
    force_model: str = ""       # "" = use Router Agent, "claude-sonnet" = force it
    plan_mode: bool = False      # /plan toggle
    local_mode: bool = False     # /local toggle
    sandbox_mode: bool = False   # /sandbox toggle
    modified_files: set[str] = field(default_factory=set)  # for /diff
    subagent_pool: SubagentPool | None = None  # for /agents
```

**Why a dataclass instead of a regular class?**

A regular class needs an `__init__` method with all these parameters written out.
A `@dataclass` generates it automatically from the field declarations.
The result is identical at runtime — it's purely a readability and maintenance win.

**Why one state object instead of global variables?**

Global variables are shared across everything and can be modified anywhere.
Bugs become very hard to track. With `REPLState`, every function that modifies
state receives the state object explicitly — you can always see where state
flows.

### The command dispatcher — the routing table pattern

```python
async def handle(raw: str, state: REPLState) -> bool:
    """
    Returns True if the input was a /command (handled or failed).
    Returns False if it's a regular message (should go to the agent).
    """
    stripped = raw.strip()
    if not stripped.startswith("/"):
        return False   # ← not a command — let the REPL handle it

    # Parse into command + args
    parts = shlex.split(stripped[1:])   # shlex handles quoted args: /model "my model"
    cmd  = parts[0].lower() if parts else ""
    args = parts[1:]

    # Routing table: command name → handler function
    handlers = {
        "help":        _cmd_help,
        "model":       _cmd_model,
        "models":      _cmd_models,
        "plan":        _cmd_plan,
        "cost":        _cmd_cost,
        "context":     _cmd_context,
        "undo":        _cmd_undo,
        "diff":        _cmd_diff,
        "clear":       _cmd_clear,
        "save":        _cmd_save,
        "resume":      _cmd_resume,
        "summarize":   _cmd_summarize,
        "summarise":   _cmd_summarize,   # ← British spelling alias
        "sandbox":     _cmd_sandbox,
        "local":       _cmd_local,
        "permissions": _cmd_permissions,
        "agents":      _cmd_agents,
        "agent":       _cmd_agent,
    }

    handler = handlers.get(cmd)
    if handler is None:
        display.console.print(f"[warn]Unknown command: /{cmd}[/warn]")
        return True   # ← still handled (we reported the error)

    await handler(args, state)
    return True
```

**The `shlex.split` detail:**

`shlex.split` is the Python equivalent of how a shell parses arguments. It handles
quotes correctly:

```python
shlex.split('/model my model')         # → ['/model', 'my', 'model']  ← wrong
shlex.split('/model "my model"')       # → ['/model', 'my model']     ← correct
shlex.split('/agent spawn "fix auth"') # → ['/agent', 'spawn', 'fix auth']
```

Without `shlex`, a `/model` command with a model name containing a space would break.

### Key command handlers explained

**`/model` — the model override:**

```python
async def _cmd_model(args: list[str], state: REPLState) -> None:
    if not args:
        # No argument — show current model
        current = state.force_model or "auto (Router Agent)"
        display.console.print(f"Current model: [model]{current}[/model]")
        return

    name = args[0].lower()

    if name == "auto":
        state.force_model = ""   # ← empty string = let Router decide
        display.console.print("[info]Router Agent is now selecting the model.[/info]")
        return

    m = state.settings.get_model(name)
    if m is None:
        available = ", ".join(state.settings.models.keys())
        display.console.print(f"[error]Unknown model: '{name}'[/error]\n[dim]Available: {available}[/dim]")
        return

    state.force_model = name    # ← this gets checked in route() → _manual_decision()
    display.console.print(f"[success]Switched to [model]{name}[/model] ({m.model})[/success]")
```

Setting `state.force_model` is all it takes. The next time `route()` is called in
`_process_turn`, it checks `force_model` first and skips the Router LLM entirely.

**`/diff` — showing what changed this session:**

```python
async def _cmd_diff(_args: list[str], _state: REPLState) -> None:
    from pathlib import Path as _Path
    from polycode.cli.diff_viewer import render_edit_diff

    stack = get_undo_stack()    # ← module-level stack from files.py
    if not stack:
        display.console.print("[dim]No file changes recorded this session.[/dim]")
        return

    # The undo stack has (path, original_content) pairs — oldest first
    # We want: for each file, the OLDEST entry (= original before any edits)
    seen: dict[str, str] = {}
    for path, original in stack:
        key = str(path)
        if key not in seen:
            seen[key] = original   # first time we see this file = its original content

    # Now diff each file's original vs its current content
    for key, original in seen.items():
        try:
            current = _Path(key).read_text(encoding="utf-8", errors="replace")
            render_edit_diff(key, original, current, display.console)
        except OSError:
            display.console.print(f"  [success]modified[/success]  {key}")
```

**The clever part:** The undo stack stores `(path, content_before_edit)` on each
edit. If a file was edited 3 times, it has 3 entries. The first entry has the
content *before any edits* — the original. We use that as the diff base. The
result: `/diff` always shows the net change from when the session started,
not individual edit steps.

**`/resume` — loading a past session:**

```python
async def _cmd_resume(args: list[str], state: REPLState) -> None:
    if not args:
        # Show session list and return
        sessions = session_mod.list_sessions()
        display.show_session_list(sessions)
        return

    sid = args[0]
    loaded = session_mod.load(sid)
    if loaded is None:
        display.console.print(f"[error]Session '{sid}' not found.[/error]")
        return

    resume_ctx = loaded.build_resume_context()  # ← the ~2K token briefing

    # Replace state with the loaded session's data
    state.session = loaded
    state.messages = loaded.messages.copy() if loaded.messages else []

    # Inject the resume context as a system message at position 0
    state.messages.insert(0, {"role": "system", "content": resume_ctx})

    display.console.print(f"[success]Resumed session {loaded.session_id}[/success]")
    if loaded.summary and loaded.summary.next_steps:
        display.console.print(
            f"[dim]Suggested next step: {loaded.summary.next_steps[0]}[/dim]"
        )
```

**Why `insert(0, ...)`?** The resume context needs to be the very first message
the model reads. Appending it at the end would mean it comes after the old
conversation history — the model would see the context after the facts it
summarizes, which makes no sense. Inserting at position 0 means it's first.

---

# PHASE 7 — The REPL Loop: Where Everything Connects

## The Main Loop

The REPL (`src/polycode/cli/repl.py`) is the **conductor** of the entire orchestra.
Every piece built in Parts 1–4 plays here.

### Startup sequence

```python
async def run(settings, resume_id="", one_shot=""):

    # ── 1. Import tools (side effect: registers them) ──────────────────────
    import polycode.tools.files
    import polycode.tools.bash
    import polycode.tools.search
    import polycode.tools.git_tools
    import polycode.tools.web
    import polycode.tools.agent_tools
    import polycode.memory.repomap

    # ── 2. Session + git state ─────────────────────────────────────────────
    session = Session(project_root=str(Path.cwd()))
    session.capture_git_state()

    # ── 3. Repo map (background indexing) ─────────────────────────────────
    rm = RepoMap(Path(session.project_root))
    rm.build()                # ← scans all files, builds symbol index
    set_instance(rm)          # ← store as singleton for tools to use

    # ── 4. System prompt = AGENT.md + repo map + (resume context) ─────────
    system_content = build_system_context(...)   # AGENT.md + .polycodeignore
    system_content += "## Codebase Symbol Map\n\n" + rm.text(max_chars=15_000)

    # ── 5. Infrastructure ──────────────────────────────────────────────────
    usage      = TokenUsage()
    ctx_mgr    = ContextManager(context_window=200_000)
    gate       = PermissionGate(permissions=settings.permissions, ...)
    pool       = SubagentPool(settings=settings, permission_gate=gate, parent_usage=usage)
    set_pool(pool)
    orchestrator = Orchestrator(permission_gate=gate, context_mgr=ctx_mgr, usage=usage, ...)

    # ── 6. Shared state object ─────────────────────────────────────────────
    state = REPLState(settings=settings, session=session, messages=messages,
                      usage=usage, ctx_mgr=ctx_mgr, subagent_pool=pool, ...)
```

Everything is wired together here. The `state` object is the thread that runs
through every command, every turn, every auto-save.

### The prompt_toolkit session

```python
def _make_session(settings: Settings) -> PromptSession:
    history_file = Path(".polycode/history")
    history_file.parent.mkdir(parents=True, exist_ok=True)

    return PromptSession(
        completer=PolycodeCompleter(settings),        # ← our tab completion
        history=FileHistory(str(history_file)),        # ← persisted across sessions
        auto_suggest=AutoSuggestFromHistory(),         # ← gray ghost text suggestions
        style=_PT_STYLE,
        complete_while_typing=True,    # ← completions appear without pressing Tab
        enable_history_search=True,    # ← Ctrl+R for reverse history search
        mouse_support=False,           # ← terminals often misbehave with mouse
    )
```

`FileHistory(str(history_file))` writes every command you type to a file, so
pressing the up arrow brings back commands from previous polycode sessions —
just like your terminal's shell history.

### The bottom toolbar — a live dashboard

The toolbar at the bottom of the terminal shows live state:

```
qwen-coder-7b  |  1,441 tok  $0.0000  |  ctx [##--------] 12%
```

It's implemented as a *function that returns HTML* — called on every keypress:

```python
def _make_toolbar(state_ref: list) -> Any:
    def _toolbar() -> HTML:
        state: REPLState | None = state_ref[0]
        if state is None:
            return HTML("")

        model   = state.force_model or (state.current_decision.model_name if state.current_decision else "auto")
        tokens  = state.usage.total
        cost    = state.usage.estimate_cost(state.current_decision.model_id if state.current_decision else "")
        util    = state.ctx_mgr.utilisation(state.messages)

        # Build a 10-character bar: "##--------" = 20% used
        BAR_WIDTH = 10
        filled    = int(util * BAR_WIDTH)
        ctx_bar   = "#" * filled + "-" * (BAR_WIDTH - filled)
        ctx_color = "ansired" if util > 0.85 else ("ansiyellow" if util > 0.6 else "ansigreen")

        flags = ""
        if state.local_mode:   flags += "  LOCAL"
        if state.sandbox_mode: flags += "  SANDBOX"
        if state.plan_mode:    flags += "  PLAN"

        agents_str = ""
        if state.subagent_pool:
            n = state.subagent_pool.running_count()
            if n > 0:
                agents_str = f"  <ansiyellow>agents:{n}</ansiyellow>"

        return HTML(
            f'<bottom-toolbar>'
            f'  <bottom-toolbar.model>{model}</bottom-toolbar.model>'
            f'  <bottom-toolbar.sep> | </bottom-toolbar.sep>'
            f'  <bottom-toolbar.cost>{tokens:,} tok  ${cost:.4f}</bottom-toolbar.cost>'
            f'  <bottom-toolbar.sep> | </bottom-toolbar.sep>'
            f'  ctx <{ctx_color}>[{ctx_bar}]</{ctx_color}> {util:.0%}'
            f'{agents_str}{flags}'
            f'</bottom-toolbar>'
        )
    return _toolbar
```

**The `state_ref: list` trick — why a list?**

Python closures capture variable *names*, not values. If we wrote:

```python
state = REPLState(...)
def _toolbar():
    return HTML(f"  {state.usage.total}")  # ← captures 'state' by name
```

This works if `state` never gets reassigned. But `/resume` does `state = loaded` —
it creates a brand-new `REPLState` object and assigns it to `state`. The closure
would still point to the OLD object.

The fix: wrap `state` in a one-element list. Reassigning `state_ref[0]` changes
the *contents* of the list, not the list itself. The closure always holds a
reference to the same list, so it always reads the current value:

```python
state_ref = [state]          # ← the list never changes
# ... elsewhere:
state_ref[0] = new_state     # ← contents change, list itself doesn't
```

This is a classic Python pattern called a **mutable container** for shared references.

### The @-file expansion

```python
_AT_FILE_RE = re.compile(r"@(\S+)")    # matches "@" followed by non-whitespace

def _expand_at_mentions(text: str) -> str:
    def _replace(match: re.Match) -> str:
        path = Path(match.group(1))     # "src/auth.py"
        if path.exists() and path.is_file():
            content = path.read_text(encoding="utf-8", errors="replace")
            return f"\n```\n# {path}\n{content}\n```\n"   # fenced code block
        return match.group(0)   # ← file not found, leave the @-mention as-is

    return _AT_FILE_RE.sub(_replace, text)
```

When the user writes: `"explain @src/auth.py and fix the bug"`, this function
replaces `@src/auth.py` with the entire file contents wrapped in a fenced code
block. The model receives the full file inline without needing to call `read_file`.

**When to use `@file` vs letting the agent read it:**
- `@file` — when you KNOW which file is relevant (faster, fewer iterations)
- Let the agent read — when you're not sure what's relevant (agent explores)

### The main `while True` loop

```python
while True:
    state_ref[0] = state    # ← keep toolbar in sync

    raw = await _read_input(pt_session, toolbar_fn)

    raw = raw.strip()
    if not raw:
        continue

    if raw.lower() in ("exit", "quit"):
        await _auto_save(state, settings, force=True)   # ← full summarization
        break

    # /command handling
    handled = await handle(raw, state)
    if handled:
        continue   # ← command was handled, don't send to agent

    # Regular message → process through Router + Orchestrator
    await _process_turn(raw, state, orchestrator, None, settings)

    turn_count += 1

    # Rolling summarization if context is filling up
    if ctx_mgr.should_summarise(state.messages):
        summary_text = await summarizer.rolling_summarise(state.messages, settings)
        if summary_text:
            state.messages = ctx_mgr.inject_summary(state.messages, summary_text)

    # Auto-save every 10 turns (lightweight — no full summarization)
    if turn_count % AUTO_SAVE_EVERY == 0:
        await _auto_save(state, settings, force=False)
```

**The loop is deceptively simple.** Every "clever" thing — routing, streaming,
tool execution, context management, permission gates — happens inside
`_process_turn`. The loop itself is just: read → dispatch → check for housekeeping.

### `_process_turn` — one full turn

```python
async def _process_turn(raw_input, state, orchestrator, renderer, settings):
    # 1. Expand @file mentions inline
    user_message = _expand_at_mentions(raw_input)

    # 2. Route — select model and tools
    decision = await route(
        user_message=user_message,
        settings=settings,
        force_model=state.force_model,
        force_local=state.local_mode,
    )
    state.current_decision = decision

    # 3. Update context window for this specific model
    model_def = settings.get_model(decision.model_name)
    if model_def:
        state.ctx_mgr.context_window = model_def.context_window

    # 4. Show routing decision
    display.show_routing(decision.model_name, decision.task_type, decision.reasoning)
    display.turn_header(decision.model_name, decision.task_type, decision.strategy)

    # 5. Run orchestrator with streaming
    with display.StreamRenderer(display.console) as rend:
        async def _cb(token: str) -> None:
            rend.feed(token)
        orchestrator._stream_cb = _cb

        _, state.messages = await orchestrator.run(
            user_message=user_message,
            messages=state.messages,
            decision=decision,
            plan_mode=state.plan_mode,
        )

    # 6. Show cost
    display.show_cost_summary(state.usage.format_summary(decision.model_id))
```

**Why `orchestrator._stream_cb = _cb` instead of passing it in the constructor?**

Because we create `orchestrator` once at startup, but each turn creates a fresh
`StreamRenderer`. Setting `_stream_cb` directly before each `run()` call
rewires the streaming target to the current renderer. The orchestrator doesn't
need to know about renderers — it just calls whatever callback it's given.

---

# PHASE 8 — Advanced Patterns and Trade-offs

You've now seen the entire UI layer. Here are the architectural decisions that
separate "it works" from "it's well-engineered."

## 1. Centralized Rendering (display.py)

The docstring at the top of `display.py` says:
```python
# Never import Rich directly outside this module.
# This keeps the rendering logic in one place and easy to swap.
```

This is the **Facade pattern**. Instead of:
```python
# In orchestrator.py:
from rich.panel import Panel
from rich.console import Console
console = Console()
console.print(Panel("something"))
```

You write:
```python
# In orchestrator.py:
from polycode.cli import display
display.show_tool_call("read_file", {"path": "auth.py"})
```

If you ever want to change the rendering — use a different library, add logging,
change the format — you change ONE file. Everything else stays the same.

## 2. The Context Manager for Streaming

Why implement `StreamRenderer` as a context manager instead of just a class with
`start()` and `stop()` methods?

Because `with` guarantees cleanup. If an exception happens mid-stream:

```python
# Without context manager:
live = Live(...)
live.start()
# ... something raises an exception here ...
live.stop()   # ← NEVER CALLED. Live display is stuck open.

# With context manager:
with StreamRenderer(console) as rend:
    # ... something raises an exception here ...
# live.stop() is called in __exit__ NO MATTER WHAT
```

The `with` statement is a contract: "I guarantee cleanup." This is why every
resource that needs cleanup (files, network connections, database connections,
live displays) should use context managers.

## 3. Why `refresh_per_second=20`?

The human eye processes motion at roughly 24 fps for smooth video. 20 fps is
close enough to feel fluid without burning CPU on faster updates. A lower value
like 5 would make the streaming look choppy. A higher value like 60 would waste
CPU rendering frames the eye can't distinguish anyway.

## 4. The One-Shot Mode

```python
if one_shot:
    await _process_turn(one_shot, state, orchestrator, _renderer, settings)
    await _auto_save(state, settings, force=True)
    return   # ← exit immediately
```

`polycode --prompt "Explain main.py"` runs exactly ONE turn and exits. No interactive
loop. This makes polycode scriptable — you can use it in shell scripts, CI pipelines,
or run it from another program.

```bash
# In a CI script:
py -3 -m polycode --prompt "Review the recent commits and list any potential issues"
```

The `force=True` in `_auto_save` runs the full Summarizer Agent even on a one-shot.
So the session is saved with a complete structured summary even when you didn't
have an interactive session.

## 5. Complexity Levels for the UI

**Junior:** "The terminal UI is built with Rich. Use `console.print('[bold]text[/bold]')` for styled output."

**Mid-level:** "All rendering is centralized in `display.py`. StreamRenderer uses `Rich Live` to update the terminal in-place as tokens arrive. The context manager pattern guarantees cleanup."

**Senior:** "The `state_ref` list trick solves the Python closure-over-mutable-variable problem without introducing a class. The `_make_toolbar` factory returns a fresh callable that always reads from the current state. `shlex.split` handles quoted arguments correctly for the command parser. `difflib.unified_diff` produces the same format as `git diff`, so users see familiar output."

**Architect:** "The clean separation between `display.py` (rendering), `commands.py` (state mutations), and `repl.py` (control flow) means any of the three can be replaced independently. The `REPLState` dataclass is the bounded context — all state changes go through it, making the system's behavior predictable and testable."

---

# Part 4 Summary

```
display.py      → Rich console, custom theme, StreamRenderer, all visual helpers
diff_viewer.py  → difflib → Rich Syntax(theme="diff") = colored diffs
completer.py    → PolycodeCompleter: @files, /commands, model names, session IDs
commands.py     → REPLState dataclass + dispatcher pattern + 18 command handlers
repl.py         → startup sequence, prompt_toolkit session, toolbar, main loop,
                  @-expansion, _process_turn, auto-save, rolling summarizer
```

### Patterns reusable anywhere

| Pattern | Where | When to use it |
|---|---|---|
| Custom `Theme` + single `console` | `display.py` | Any CLI with colored output |
| Context manager for resources | `StreamRenderer` | Anything needing guaranteed cleanup |
| `state_ref = [state]` list wrapper | `repl.py` toolbar | Closures that need to see reassigned variables |
| Dispatcher dict: `{cmd: handler}` | `commands.py` | Any CLI with multiple subcommands |
| `shlex.split` for arg parsing | `commands.py` | Parsing quoted arguments from user input |
| `difflib.unified_diff` + `Syntax("diff")` | `diff_viewer.py` | Showing any text changes visually |
| `prompt_toolkit` `PromptSession` | `repl.py` | Any interactive CLI needing history + completion |
| `FileHistory` | `repl.py` | Persisting input history across sessions |
| `start_position=-len(partial)` | `completer.py` | Replacing partially-typed text in completions |
| `@file` regex expansion | `repl.py` | Inline file injection in any text-based tool |

---

## What's Next — Part 5 Preview

Part 5 is the final chapter — **Subagents and the Full Picture**:
- `subagents.py` and `agent_tools.py` — how background parallel tasks work
- The complete architecture diagram connecting all five parts
- How to extend polycode: adding models, tools, and commands in under 5 minutes
- The road ahead: what Phases 5 (embeddings), 8 (Docker), and 9 (GitHub) will add

---

*Part 4 complete. The terminal is alive. Every pixel of output in polycode lives
in `src/polycode/cli/` — four files, each with exactly one job.*
