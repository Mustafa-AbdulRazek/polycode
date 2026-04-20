# Part 3 — Memory
## How polycode Remembers Everything (Without Going Broke)

> **Head First polycode — Part 3**
> Prerequisites: Parts 1 and 2. You understand the tool registry, the ReAct loop,
> and the orchestrator. Now we tackle the hardest unsolved problem in AI assistants:
> **memory**.

---

## Chapter 0 — Why Memory Is the Hardest Problem

### The goldfish programmer

Imagine hiring a brilliant contractor. First day: they learn your entire codebase,
your conventions, your decisions, why you chose PostgreSQL over MySQL, why that
weird function in `auth.py` exists. They are brilliant.

Day 2: they show up and remember absolutely nothing.

This is every AI assistant without proper memory. Every session starts from zero.

```
SESSION 1:
  You:   "We're using PostgreSQL, not MySQL. The ORM is SQLAlchemy."
  Agent: "Got it. I'll use PostgreSQL and SQLAlchemy."
  ... 2 hours of productive work ...
  [session ends]

SESSION 2 (next day):
  You:   "Add a user profile endpoint"
  Agent: "I'll set up a MySQL connection with—"
  You:   "NO. We use PostgreSQL. We talked about this."
  Agent: "Oh right! PostgreSQL with—"
  You:   [inner scream]
```

### The three memory problems

```
┌──────────────────────────────────────────────────────────────────┐
│  PROBLEM 1: The Goldfish              (session-to-session)        │
│  Agent forgets everything between sessions.                       │
│  Solution: Session files + Summarizer Agent + resume context      │
├──────────────────────────────────────────────────────────────────┤
│  PROBLEM 2: The Overflowing Brain     (within a long session)     │
│  Context window fills up → crash → history lost.                  │
│  Solution: Rolling summarization at 70% capacity                  │
├──────────────────────────────────────────────────────────────────┤
│  PROBLEM 3: The Blind Coder           (project understanding)     │
│  Agent doesn't know what's in the codebase without reading        │
│  every file (burns all tokens).                                   │
│  Solution: Repo map — symbol index of the whole project           │
└──────────────────────────────────────────────────────────────────┘
```

Part 3 is one chapter per problem.

---

## Chapter 1 — The Repo Map (Solving the Blind Coder)

### Theory: The token economics of understanding code

Let's do the math. A real codebase:

```
polycode project:
  27 Python files
  ~8,000 lines of code
  ~32,000 words
  ~42,000 tokens

Average LLM context window: 32,000 - 200,000 tokens
Cost to read ALL files: 42,000 tokens (21% of a 200K window)

A real production codebase:
  500 files
  100,000 lines of code
  ~800,000 tokens

That's 4x the largest context window available.
You cannot read it all.
```

The repo map is the solution. Instead of reading every file:

```
FULL FILE (expensive):
src/polycode/agent/router.py — 302 lines — ~750 tokens
[entire file content with comments, blank lines, docstrings...]

REPO MAP ENTRY (cheap):
src/polycode/agent/router.py
  RoutingDecision                              [dataclass]
  route(user_message, settings, ...) -> RoutingDecision  [async]
  _call_router(user_message, ...) -> dict      [async]
  _select_model(task_type, ...) -> tuple
```

**One file: 750 tokens → 5 tokens. A 150x compression.**

For 27 files: 27 × 750 = 20,250 tokens full vs ~135 tokens map.
For 500 files: 500 × 750 = 375,000 tokens full vs ~2,500 tokens map.

The model gets *just enough* to know what exists and where. When it needs
details about a specific function, it calls `read_file`. One targeted read is
far cheaper than reading everything upfront.

### The file: `src/polycode/memory/repomap.py`

**The data model — three nested structures:**

```
RepoMap                           ← manages the whole project
  └── _cache: dict[Path, _CacheEntry]
        └── _CacheEntry
              ├── mtime: float      ← last modified time (cache invalidation key)
              └── symbols: list[Symbol]
                    └── Symbol
                          ├── name: str     "RoutingDecision"
                          ├── kind: str     "dataclass"
                          ├── params: str   "(model_name, model_id, ...)"
                          ├── ret: str      "RoutingDecision"
                          └── indent: int   0  (top-level)
```

**Language definitions — the pattern table:**

```python
@dataclass
class LangDef:
    extensions: tuple[str, ...]       # file extensions for this language
    patterns: list[tuple[str, str]]   # (regex_pattern, label)
    comment_prefix: str = "#"

_LANGUAGES: list[LangDef] = [
    # Python
    LangDef(
        extensions=(".py",),
        patterns=[
            # matches:  @dataclass\nclass RoutingDecision
            (r"^(?P<indent>\s*)@dataclass\s*\n\s*class\s+(?P<name>\w+)", "dataclass"),

            # matches:  class Orchestrator(object):
            (r"^(?P<indent>\s*)class\s+(?P<name>\w+)(?P<params>[^:]*):", "class"),

            # matches:  async def route(user_message, settings, ...) -> RoutingDecision:
            (r"^(?P<indent>\s*)async\s+def\s+(?P<name>\w+)(?P<params>\([^)]*\))(?:\s*->\s*(?P<ret>[^:]+))?:", "async"),

            # matches:  def _select_model(task_type, complexity) -> tuple:
            (r"^(?P<indent>\s*)def\s+(?P<name>\w+)(?P<params>\([^)]*\))(?:\s*->\s*(?P<ret>[^:]+))?:", "def"),
        ],
    ),
    # TypeScript, Rust, Go, Java, C/C++, Ruby, PHP, Swift, C# ...
    # 12 languages total — same pattern, different regex
]
```

**Why regex instead of a real parser (like Tree-sitter)?**

| Approach | Accuracy | Dependencies | Speed | Works on any OS |
|---|---|---|---|---|
| Regex (our approach) | ~85% | Zero | Very fast | Yes |
| Tree-sitter | ~99% | C library + bindings | Fast | Mostly |
| AST parsing (ast module, Python only) | 100% | stdlib | Fast | Yes |

For an AI model that just needs to know "what exists where", 85% accuracy is
perfectly fine. We skip getters, private methods, and some edge cases — the
important symbols (classes, public functions, async endpoints) always appear.
And we work on every OS without installing native libraries.

**The named group regex pattern — the key technique:**

Regular expressions can have **named groups**. Instead of:
```python
m = re.match(r"def (\w+)\(([^)]*)\)")
name   = m.group(1)   # positional — fragile
params = m.group(2)   # positional — fragile
```

We use:
```python
m = re.match(r"def (?P<name>\w+)(?P<params>\([^)]*\))")
name   = m.group("name")   # named — clear and robust
params = m.group("params") # named — clear and robust
```

The `(?P<name>...)` syntax names a capture group. Our patterns all use:
- `(?P<indent>\s*)` — leading whitespace → tells us nesting level
- `(?P<name>\w+)` — the symbol name
- `(?P<params>\([^)]*\))` — the parameter list (optional)
- `(?P<ret>[^:]+)` — the return type annotation (optional)

**Symbol extraction — walking every pattern over every line:**

```python
def _extract_symbols(content: str, lang: LangDef) -> list[Symbol]:
    symbols: list[Symbol] = []

    # Pre-compile all patterns for speed (once per file, not once per line)
    compiled = [
        (re.compile(pat, re.MULTILINE), label)
        for pat, label in lang.patterns
    ]

    for rx, label in compiled:
        for m in rx.finditer(content):    # find ALL matches in the file
            name   = m.group("name")
            indent_str = m.group("indent") if "indent" in m.groupdict() else ""
            params = m.group("params") if "params" in m.groupdict() else ""
            ret    = m.group("ret")    if "ret"    in m.groupdict() else ""

            symbols.append(Symbol(
                name=name,
                kind=label,
                params=params or "",
                ret=ret or "",
                indent=len(indent_str),  # number of spaces = nesting level
            ))

    # Remove duplicates (a dataclass matches both @dataclass and class patterns)
    seen: set[tuple[str, int]] = set()
    unique: list[Symbol] = []
    for s in sorted(symbols, key=lambda x: x.indent):   # top-level first
        key = (s.name, s.indent)
        if key not in seen:
            seen.add(key)
            unique.append(s)

    return unique
```

**`re.MULTILINE` — why it matters:**

Without `re.MULTILINE`, `^` matches only the start of the entire string.
With it, `^` matches the start of every line. We need this because we're
scanning through the full file content as one string.

```python
content = """
class Foo:
    def bar(self):
        pass
class Baz:
    pass
"""

# Without re.MULTILINE: only matches "class Foo" (start of string)
# With re.MULTILINE:    matches "class Foo" AND "class Baz"
re.findall(r"^class\s+\w+", content, re.MULTILINE)
# → ["class Foo", "class Baz"]
```

**The mtime cache — smart invalidation:**

```python
@dataclass
class _CacheEntry:
    mtime: float        # file modification time (Unix timestamp)
    symbols: list[Symbol]

def _index_file(self, filepath: Path) -> None:
    mtime = filepath.stat().st_mtime   # when was the file last changed?

    cached = self._cache.get(filepath)
    if cached and cached.mtime == mtime:
        return   # ← file hasn't changed since last parse — skip it!

    # File is new or modified — re-parse
    content = filepath.read_text(encoding="utf-8", errors="ignore")
    symbols = _extract_symbols(content, lang)
    self._cache[filepath] = _CacheEntry(mtime=mtime, symbols=symbols)
```

**mtime = modification time.** Every file on your filesystem has one — it's
updated automatically whenever the file is written to. If the mtime hasn't
changed, the file hasn't changed. No need to re-parse.

```
First call (cold cache):
  file1.py: mtime=1713200000 → parse → cache
  file2.py: mtime=1713200100 → parse → cache
  file3.py: mtime=1713200200 → parse → cache
  → 3 files parsed

You edit file2.py

Second call (refresh):
  file1.py: mtime=1713200000 == cached → SKIP (0ms)
  file2.py: mtime=1713201500 != cached → re-parse
  file3.py: mtime=1713200200 == cached → SKIP (0ms)
  → 1 file parsed (the changed one)
```

This makes `refresh()` nearly instant on large codebases.

**The formatted output — what the model actually sees:**

```python
def format(self) -> str:
    indent_str = "  " * (self.indent // 2 + 1)

    # Truncate very long parameter lists
    params = self.params.strip()
    if len(params) > 60:
        inner = params[1:-1]   # strip ( and )
        parts = [p.strip() for p in inner.split(",")]
        if len(parts) > 2:
            params = f"({parts[0]}, …, {parts[-1]})"   # keep first and last

    ret_str = f" -> {self.ret.strip()}" if self.ret.strip() else ""

    # Don't show [def] label — it's obvious. Show [dataclass], [async], etc.
    label = f"  [{self.kind}]" if self.kind not in ("def", "function", "fn", "func") else ""

    return f"{indent_str}{self.name}{params}{ret_str}{label}"
```

Example output injected into every session:
```
src/polycode/agent/orchestrator.py
  Orchestrator                                [class]
  run(user_message, messages, …, plan_mode) -> tuple  [async]
  _call_llm(model, messages, …, fallback_model) -> tuple  [async]
  _stream_completion(model, messages, tools) -> tuple  [async]
  _await_plan_approval(plan_content) -> bool  [async]
  _merge_tool_call_chunk(accumulator, chunk_tool_calls)
  TurnResult                                  [dataclass]

src/polycode/agent/router.py
  RoutingDecision                             [dataclass]
  route(user_message, settings, …) -> RoutingDecision  [async]
  _call_router(user_message, …) -> dict       [async]
  _select_model(task_type, …) -> tuple
```

The model reads this at startup and immediately knows:
- `Orchestrator.run()` is async, takes `user_message, messages, plan_mode`
- `route()` returns a `RoutingDecision`
- `_merge_tool_call_chunk` exists (not async, no return type)

Without ever reading a single file.

**The two registered tools:**

```python
@tool(permission="auto", tags=["search", "context"])
def get_repo_map(path: str = ".") -> str:
    """Return a compact symbol-level map of the project."""
    rm = _repo_map   # use the singleton built at startup
    if rm is None or str(rm.root) != str(Path(path).resolve()):
        rm = RepoMap(Path(path))   # or build a new one for a different path
        rm.build()
        set_instance(rm)

    stats = rm.stats()
    header = f"# Repo map — {stats['files']} files, {stats['symbols']} symbols\n\n"
    return header + rm.text()


@tool(permission="auto", tags=["search"])
def find_symbol(name: str) -> str:
    """Find a class, function, or type by name across the entire codebase."""
    rm = _repo_map or build_for_cwd()
    results = rm.find(name)   # case-insensitive partial match

    lines = [f"Symbols matching '{name}':\n"]
    for filepath, sym in results[:20]:
        rel = filepath.relative_to(rm.root)
        lines.append(f"  {rel}  →  {sym.format().strip()}")

    return "\n".join(lines)
```

So during a session, the model can:
1. Ask for the full map: `get_repo_map()` — "show me everything"
2. Ask for a specific symbol: `find_symbol("TokenUsage")` — "where is this defined?"

---

### There Are No Dumb Questions — Repo Map Edition

**Q: Why inject the repo map into the system prompt at startup instead of
waiting for the model to ask?**

Because the model doesn't know what it doesn't know. Without the repo map,
the model might not realize that `repomap.py` even exists, and therefore
never think to call `get_repo_map()`. The upfront injection costs ~10K tokens
but saves the model from asking the wrong questions.

**Q: What is `errors="ignore"` in `read_text`?**

```python
content = filepath.read_text(encoding="utf-8", errors="ignore")
```

Some files have non-UTF-8 bytes (compiled outputs, binary files accidentally
included). `errors="ignore"` silently drops those bytes instead of crashing.
Since we're only doing regex matching, a few dropped bytes don't matter.

**Q: Why `_MAX_FILE_BYTES = 300_000`?**

Files larger than 300KB are almost certainly generated output or data files
(lock files, generated CSS, JSON databases), not source code worth indexing.
Skipping them avoids parsing megabytes of machine-generated text.

---

### Your Turn — Experiment #5: Build a Repo Map

```python
# test_repomap.py
import sys
sys.path.insert(0, "src")

from pathlib import Path
from polycode.memory.repomap import RepoMap

# Index the project
rm = RepoMap(Path.cwd())
n_files = rm.build()

stats = rm.stats()
print(f"Indexed: {stats['files']} files, {stats['symbols']} symbols")
print()

# Print the map
print(rm.text(max_chars=3000))
print()

# Find a specific symbol
results = rm.find("route")
print(f"\nSymbols matching 'route':")
for path, sym in results:
    print(f"  {path.name}: {sym.format().strip()}")
```

Run: `py -3 test_repomap.py`

**Build another like this:** Any code navigation tool, IDE plugin, or static
analysis tool uses a similar pattern: scan files, cache by mtime, extract
symbols with regex or AST, serve on demand. This is how ctags, language
servers, and GitHub's code search work at their core.

---

## Chapter 2 — The Summarizer Agent (Solving the Overflowing Brain and the Goldfish)

### Theory: Two completely different summarization problems

Most people think "summarization" is one thing. In polycode it is two completely
different operations with different goals, different prompts, different outputs,
and different triggers.

```
┌──────────────────────────────┬──────────────────────────────────────┐
│  ROLLING SUMMARIZATION       │  FULL SUMMARIZATION                   │
├──────────────────────────────┼──────────────────────────────────────┤
│  Triggered when:             │  Triggered when:                      │
│  context window is 70% full  │  session ends or /summarize           │
├──────────────────────────────┼──────────────────────────────────────┤
│  Input:                      │  Input:                               │
│  Oldest 50% of messages      │  Entire session messages              │
├──────────────────────────────┼──────────────────────────────────────┤
│  Output:                     │  Output:                              │
│  One dense paragraph (≤200w) │  Structured JSON (8 fields)           │
├──────────────────────────────┼──────────────────────────────────────┤
│  Purpose:                    │  Purpose:                             │
│  Free up context space now   │  Handover document for next session   │
├──────────────────────────────┼──────────────────────────────────────┤
│  User sees it:               │  User sees it:                        │
│  No (transparent)            │  On /resume (injected as context)     │
└──────────────────────────────┴──────────────────────────────────────┘
```

### The file: `src/polycode/memory/summarizer.py`

**Rolling summarization — the prompt:**

```python
_ROLLING_SYSTEM = """\
You are a conversation compressor for a coding assistant session.
Summarise the provided conversation turns into a single dense paragraph
(max 200 words) that preserves all technical facts, file names, decisions,
and what was accomplished. Omit pleasantries and filler.
Return ONLY the summary paragraph — no headings, no JSON.\
"""
```

**Why "max 200 words"?** Because we're replacing potentially 50,000 tokens of
history with this paragraph. If the paragraph itself was 2,000 words, we'd
be trading one space problem for another.

**Why "Omit pleasantries and filler"?** LLMs tend to summarize:
- "The user asked about X, and I helpfully responded with Y, which was appreciated."
Instead of:
- "Fixed the timestamp comparison bug in auth.py login() at line 42."

We want the second, not the first.

**Rolling summarization — the function:**

```python
async def rolling_summarise(messages: list[dict], settings: Settings) -> str:
    # Only look at conversation messages (not system messages)
    conv_msgs = [m for m in messages if m["role"] not in ("system",)]

    if len(conv_msgs) < 4:
        return ""   # not enough history to bother summarizing

    # Take the OLDEST half — newest half stays in full form
    oldest_half = conv_msgs[: len(conv_msgs) // 2]
    conversation_text = _format_for_summariser(oldest_half)

    return await _call_summariser(
        system=_ROLLING_SYSTEM,
        user_content=conversation_text,
        model_name=settings.routing.summarizer_model,
        settings=settings,
        max_tokens=300,   # ← 200 words ≈ 270 tokens, 300 is generous
    )
```

**Visualizing the rolling trigger:**

```
Context window = 200,000 tokens
                 ─────────────────────────────────────────────────────
Turns 1-10      ████████████████████░░░░░░░░░░░░░░░░░░░░░░ 45% used
Turns 1-20      █████████████████████████████████████░░░░░ 70% ← TRIGGER
                 ─────────────────────────────────────────────────────

rolling_summarise() is called with turns 1-10 (oldest 50%)
→ returns 200-word paragraph

inject_summary() replaces turns 1-10 with that paragraph:

After compression:
[system: project context]
[system: SUMMARY of turns 1-10 in 300 tokens]   ← was 50,000 tokens
[turn 11 full]
[turn 12 full]
...
[turn 20 full]
                 ─────────────────────────────────────────────────────
                 ██████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 25% used
                 ─────────────────────────────────────────────────────
50,000 tokens → 300 tokens. Room for 10 more turns before next trigger.
```

**Full summarization — the structured JSON prompt:**

```python
_FULL_SYSTEM = """\
You are a technical session analyst for a software engineering AI assistant.
Analyse the conversation and produce a structured JSON summary that serves as
a complete handover document for the next session.

Return ONLY valid JSON matching this exact schema:
{
  "accomplished": ["completed task descriptions"],
  "files_changed": [{
    "path": "string",
    "change_summary": "what changed and why — one sentence",
    "critical_context": "non-obvious facts; empty string if none"
  }],
  "decisions": [{
    "decision": "what was decided",
    "reason": "why",
    "alternatives_rejected": ["other options considered"]
  }],
  "current_state": "one paragraph on where things stand right now",
  "next_steps": ["ordered, specific, actionable steps"],
  "open_issues": ["known problems or TODO items"],
  "key_code_refs": [{
    "file": "path",
    "lines": "42-67",
    "reason": "why this is critical to re-read"
  }],
  "narrative": "200-400 word prose summary of the entire session"
}\
"""
```

**Why this specific structure?** Every field answers a specific question that a
developer resuming work needs answered:

```
accomplished    → "What did we finish?" (don't redo it)
files_changed   → "What did we touch?" (know where the new code is)
critical_context→ "What non-obvious thing do I need to know?" (avoids repeating mistakes)
decisions       → "What choices did we make and why?" (don't re-debate settled questions)
current_state   → "Where do things stand?" (orientation)
next_steps      → "What do I do first?" (action)
open_issues     → "What problems are waiting?" (awareness)
key_code_refs   → "What should I re-read?" (navigation)
narrative       → "Tell me the whole story" (context)
```

A human engineer leaving for vacation would write exactly this in a handover note.

**The transcript formatter — preparing messages for the summarizer:**

```python
def _format_for_summariser(messages: list[dict]) -> str:
    lines: list[str] = []

    for m in messages:
        role = m.get("role", "?")
        content = m.get("content") or ""

        if role == "tool":
            # Tool results can be huge — truncate to 500 chars
            content = str(content)[:500] + ("…" if len(str(content)) > 500 else "")
            lines.append(f"[tool result] {content}")

        elif role == "assistant" and m.get("tool_calls"):
            # Show WHAT tool was called (not the full args)
            for tc in m.get("tool_calls", []):
                name = tc.get("function", {}).get("name", "?")
                args = tc.get("function", {}).get("arguments", "")[:200]
                lines.append(f"[assistant calls {name}({args})]")
            if content:
                lines.append(f"assistant: {content}")

        else:
            lines.append(f"{role}: {content}")

    transcript = "\n".join(lines)

    # Cap at 20K chars total — the summarizer doesn't need everything
    if len(transcript) > 20_000:
        transcript = (
            transcript[:10_000]
            + "\n…[middle omitted]…\n"
            + transcript[-10_000:]
        )
    return transcript
```

**Why truncate tool results to 500 chars?**

```
Without truncation:
  grep_files returned 50,000 chars of matches
  → transcript is 50,000 chars for one turn
  → summarizer gets 50,000 chars of grep output to wade through
  → summarizer spends all its tokens on irrelevant grep results

With truncation:
  [tool result] Found 847 matches for "login" in 12 files. auth/handlers.py:42…
  → 80 chars
  → summarizer understands: something was searched, found many matches in auth
```

The summarizer needs to understand *what happened*, not recreate it. 500 chars
is usually enough.

**The JSON parser — robust extraction:**

```python
def _parse_full_summary(raw: str) -> SessionSummary | None:
    if not raw:
        return None

    # Some models wrap JSON in ```json ... ``` — extract regardless
    json_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not json_match:
        log.warning("Summariser did not return valid JSON.")
        return None

    try:
        data = json.loads(json_match.group())
    except json.JSONDecodeError as exc:
        log.warning("Could not parse summariser JSON: %s", exc)
        return None

    # Convert raw dicts to typed dataclasses
    files     = [FileChange(**f) for f in data.get("files_changed", [])]
    decisions = [Decision(**d)   for d in data.get("decisions", [])]
    refs      = [CodeRef(**r)    for r in data.get("key_code_refs", [])]

    return SessionSummary(
        accomplished  = data.get("accomplished", []),
        files_changed = files,
        decisions     = decisions,
        current_state = data.get("current_state", ""),
        next_steps    = data.get("next_steps", []),
        open_issues   = data.get("open_issues", []),
        key_code_refs = refs,
        narrative     = data.get("narrative", ""),
    )
```

**`FileChange(**f)` — the `**` unpacking trick:**

```python
# The dict from JSON:
f = {
    "path": "src/auth.py",
    "change_summary": "Fixed timestamp comparison",
    "critical_context": "uses UTC not local time"
}

# Instead of writing:
FileChange(
    path=f["path"],
    change_summary=f["change_summary"],
    critical_context=f["critical_context"]
)

# We write:
FileChange(**f)   # ← unpacks dict as keyword arguments
```

This works because `FileChange`'s fields exactly match the JSON keys (by design).

---

### There Are No Dumb Questions — Summarizer Edition

**Q: What if the model returns invalid JSON for the full summary?**

`_parse_full_summary` returns `None`. The caller checks for `None` and skips
saving the structured summary. The session is still saved — just without the
structured summary. The user won't lose their session; they just won't get
the nice handover document.

**Q: Why `temperature=0.1` for the summarizer (not `0.0` like the router)?**

The router does classification — purely deterministic. The summarizer writes
prose and must be accurate but also fluent. A tiny amount of temperature
(`0.1`) gives slightly more natural-sounding output without introducing
hallucinations. This is a tuning choice based on trial and error.

**Q: What's `timeout=60` for the summarizer vs `timeout=8` for the router?**

The router needs to respond in <200ms to feel instant. The summarizer runs at
session end — the user already typed "exit" and is closing their laptop.
A 60-second timeout is fine. Different jobs have different latency requirements.

---

## Chapter 3 — Session Persistence (Solving the Goldfish)

### Theory: What does "saving a session" actually mean?

A session in polycode is three things:
1. **Metadata**: when it started, which git branch, which model, how many turns
2. **Messages**: the full conversation history (every user/assistant/tool message)
3. **Summary**: the Summarizer Agent's structured handover document

All three are serialized to JSON and saved in `.polycode/sessions/<id>.json`.

```
.polycode/
  sessions/
    a3f2b1c9.json    ← session from yesterday
    7e4d9f2a.json    ← session from this morning
    b1c8e3d7.json    ← current session
  audit.log          ← append-only log of every tool call
  history            ← prompt_toolkit input history
```

### The file: `src/polycode/memory/session.py`

**The data model — four nested dataclasses:**

```python
@dataclass
class FileChange:
    path: str
    change_summary: str
    critical_context: str = ""

@dataclass
class Decision:
    decision: str
    reason: str
    alternatives_rejected: list[str] = field(default_factory=list)

@dataclass
class CodeRef:
    file: str
    lines: str      # "42-67" as a string
    reason: str

@dataclass
class SessionSummary:
    accomplished: list[str]
    files_changed: list[FileChange]
    decisions: list[Decision]
    current_state: str
    next_steps: list[str]
    open_issues: list[str]
    key_code_refs: list[CodeRef]
    narrative: str

@dataclass
class Session:
    session_id: str              # "a3f2b1c9"  (first 8 chars of UUID)
    created_at: str              # ISO 8601 timestamp
    updated_at: str              # updated on every save
    project_root: str            # "/home/user/myproject"
    git_branch: str              # "feature/auth-refactor"
    git_commit_start: str        # "abc1234"  (HEAD when session started)
    git_commit_end: str          # "def5678"  (HEAD when session ended)
    model_used: str              # "claude-sonnet"
    total_turns: int             # 47
    messages: list[dict]         # the full conversation
    summary: SessionSummary | None
```

**Session ID generation:**

```python
session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
```

`uuid.uuid4()` generates a cryptographically random 128-bit number formatted as:
`"550e8400-e29b-41d4-a716-446655440000"`

We take the first 8 characters: `"550e8400"`. This gives:
- 16^8 = 4,294,967,296 possible IDs
- Collision probability ≈ 0 for reasonable use
- Short enough to type: `/resume 550e8400`

**Serialization — why `dataclasses.asdict()` is magic:**

```python
from dataclasses import asdict

@dataclass
class Session:
    session_id: str
    total_turns: int
    summary: SessionSummary | None

session = Session(session_id="abc12345", total_turns=5, summary=None)
d = asdict(session)
# → {"session_id": "abc12345", "total_turns": 5, "summary": None}
```

`asdict()` recursively converts nested dataclasses too:
- `Session` → dict
  - `SessionSummary` → dict
    - `FileChange` → dict
    - `Decision` → dict

Then `json.dump(d, f, indent=2)` writes it to disk.

**Deserialization — the `from_dict` class method:**

```python
@classmethod
def from_dict(cls, data: dict) -> "Session":
    # Pull out the nested summary before passing to __init__
    summary_data = data.pop("summary", None)

    # Create Session with remaining fields
    session = cls(**{
        k: v for k, v in data.items()
        if k in cls.__dataclass_fields__    # only known fields
    })

    # Reconstruct nested dataclasses manually
    if summary_data:
        files     = [FileChange(**f) for f in summary_data.get("files_changed", [])]
        decisions = [Decision(**d)   for d in summary_data.get("decisions", [])]
        refs      = [CodeRef(**r)    for r in summary_data.get("key_code_refs", [])]
        session.summary = SessionSummary(
            accomplished  = summary_data.get("accomplished", []),
            files_changed = files,
            decisions     = decisions,
            current_state = summary_data.get("current_state", ""),
            next_steps    = summary_data.get("next_steps", []),
            open_issues   = summary_data.get("open_issues", []),
            key_code_refs = refs,
            narrative     = summary_data.get("narrative", ""),
        )
    return session
```

**Why not `cls(**data)` directly?**

Because `data` contains `"summary"` as a plain dict (from JSON), but `Session.__init__`
expects a `SessionSummary` object. We must convert the dict manually.
Also, if the JSON has extra fields (from a future version), `cls(**data)` would crash
with "unexpected keyword argument". The dict comprehension filter protects against that.

**Git state capture:**

```python
def capture_git_state(self) -> None:
    """Capture current branch and HEAD commit hash."""
    def _git(*args: str) -> str:
        try:
            r = subprocess.run(
                ["git", *args],
                capture_output=True,   # don't print to terminal
                text=True,             # decode output as string
                timeout=5,             # don't hang
            )
            return r.stdout.strip()
        except Exception:
            return ""     # not a git repo, or git not installed — safe default

    self.git_branch      = _git("rev-parse", "--abbrev-ref", "HEAD")  # "main"
    self.git_commit_end  = _git("rev-parse", "--short", "HEAD")        # "abc1234"
```

```
git rev-parse --abbrev-ref HEAD   → "feature/auth-refactor"
git rev-parse --short HEAD        → "abc1234"
git diff --stat abc1234           → list of files changed since that commit
```

**The diff since last session:**

```python
def git_diff_since_start(self) -> str:
    """Return a diff summary of changes since this session started."""
    if not self.git_commit_start:
        return ""
    r = subprocess.run(
        ["git", "diff", "--stat", self.git_commit_start],
        capture_output=True, text=True, timeout=10,
    )
    return r.stdout.strip()
```

`git diff --stat abc1234` shows:
```
 src/auth.py    | 12 +++++------
 tests/test_auth.py | 8 ++++----
 2 files changed, 20 insertions(+), 14 deletions(-)
```

This tells the resuming model: "since the session started, these files changed
outside of the AI's tool calls." This is crucial — maybe the developer manually
edited a file while the AI was working. The resume context shows this.

**The resume context — the handover briefing:**

```python
def build_resume_context(self) -> str:
    """Build the ~2K-token briefing injected at session resume."""
    lines = [
        f"## Resuming session {self.session_id}",
        f"Started: {self.created_at[:19]}  |  Branch: {self.git_branch}",
        "",
    ]

    if self.summary:
        s = self.summary
        if s.narrative:
            lines += ["### What happened", s.narrative, ""]

        if s.current_state:
            lines += ["### Current state", s.current_state, ""]

        if s.next_steps:
            lines.append("### Next steps")
            lines += [f"  {i+1}. {step}" for i, step in enumerate(s.next_steps)]
            lines.append("")

        if s.open_issues:
            lines.append("### Open issues")
            lines += [f"  • {issue}" for issue in s.open_issues]
            lines.append("")

        if s.files_changed:
            lines.append("### Files changed last session")
            for fc in s.files_changed:
                lines.append(f"  • {fc.path}: {fc.change_summary}")
            lines.append("")

    diff = self.git_diff_since_start()
    if diff:
        lines += ["### Git changes since last session", "```", diff, "```", ""]

    return "\n".join(lines)
```

**What the model receives when you run `/resume a3f2b1c9`:**

```markdown
## Resuming session a3f2b1c9
Started: 2026-04-15T09:30:00  |  Branch: feature/auth-refactor

### What happened
Fixed a critical timestamp comparison bug in the login function (auth/handlers.py,
line 42). The bug caused tokens to appear expired immediately. Also refactored token
validation into a separate validate_token() helper function. Added 3 unit tests.
All tests pass.

### Current state
The auth module is working correctly. The session_manager.py still uses the old
inline timestamp comparison pattern and should be updated for consistency.

### Next steps
  1. Update session_manager.py to use the new validate_token() helper
  2. Add integration test for token refresh flow
  3. Update API documentation for the auth endpoints

### Open issues
  • Token refresh flow has no test coverage
  • rate_limiter.py uses hardcoded 60-second window — should be configurable

### Files changed last session
  • src/auth/handlers.py: Added validate_token() helper, fixed timestamp comparison
  • tests/test_auth.py: Added 3 unit tests for validate_token()

### Git changes since last session
```
 src/session_manager.py | 3 ++-
 1 file changed, 2 insertions(+), 1 deletion(-)
```
```

**The model reads this and immediately knows:**
- What was done (don't repeat it)
- What still needs doing (start here)
- What problems exist (be aware)
- What changed since the last session ended (git diff)

**Cost: ~2,000 tokens.** Compare to replaying the full 47-turn session: ~94,000 tokens.
**47x cheaper. With full context.**

---

### Your Turn — Experiment #6: Inspect a Session File

After running polycode even briefly and exiting, a session file is saved. Read it:

```python
# test_session.py
import sys, json
sys.path.insert(0, "src")

from polycode.memory.session import list_sessions, Session

sessions = list_sessions()
if not sessions:
    print("No sessions yet. Run polycode first!")
else:
    s = sessions[0]   # most recent
    print(f"Session: {s.session_id}")
    print(f"Branch:  {s.git_branch}")
    print(f"Turns:   {s.total_turns}")
    print(f"Messages: {len(s.messages)}")
    if s.summary:
        print(f"\nAccomplished:")
        for item in s.summary.accomplished:
            print(f"  • {item}")
        print(f"\nNext steps:")
        for step in s.summary.next_steps:
            print(f"  • {step}")
    print("\n--- Resume context ---")
    print(s.build_resume_context())
```

**Build another like this:** The pattern of `dataclasses + asdict() + json.dump`
for persistence is clean and widely applicable. Any application that needs to
save structured state (game saves, workflow checkpoints, AI agent states) follows
this exact pattern.

---

## Chapter 4 — Project Context (The Background Briefing)

### Theory: The first message every session

Before the model knows anything about your codebase, it reads a background briefing.
This is the equivalent of a new employee's first day orientation document:

```
Without AGENT.md:
  Model's assumption: "I'm in a generic Python project"
  → suggests wrong patterns
  → uses wrong conventions
  → doesn't know about your specific constraints

With AGENT.md:
  Model's assumption: whatever you wrote in AGENT.md
  → follows your conventions immediately
  → knows your constraints
  → acts like a team member, not a generic AI
```

### The file: `src/polycode/memory/project_ctx.py`

**Finding the context file:**

```python
_CONTEXT_FILENAMES = ["AGENT.md", "CLAUDE.md", ".polycode/context.md"]

def load_project_context(root: Path | None = None) -> str:
    search_root = root or Path.cwd()

    for name in _CONTEXT_FILENAMES:     # try each name in order
        candidate = search_root / name
        if candidate.exists() and candidate.is_file():
            return candidate.read_text(encoding="utf-8").strip()

    return ""   # no context file found — that's OK
```

**Why multiple filenames?** Compatibility. Claude Code uses `CLAUDE.md`. Some users
might already have that. We also support `AGENT.md` (our native format) and
`.polycode/context.md` (hidden, for teams that don't want it visible in root).

**The ignore file:**

```python
_IGNORE_FILENAME = ".polycodeignore"

def load_ignore_patterns(root: Path | None = None) -> list[str]:
    ignore_file = (root or Path.cwd()) / _IGNORE_FILENAME

    if not ignore_file.exists():
        return []

    lines = ignore_file.read_text(encoding="utf-8").splitlines()
    # Strip comments (# prefix) and blank lines
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]
```

A `.polycodeignore` file:
```
# Never touch production configs
config/production.yaml
config/secrets.yaml

# Don't edit generated files
src/generated/
migrations/*/auto_*.py

# Company convention: don't edit legacy code
legacy/
```

**Combining both into the system prompt:**

```python
def build_system_context(root: Path | None = None) -> str:
    project_ctx = load_project_context(root)
    ignore_patterns = load_ignore_patterns(root)

    parts: list[str] = []

    if project_ctx:
        parts.append("## Project Context\n\n" + project_ctx)

    if ignore_patterns:
        pattern_list = "\n".join(f"  • {p}" for p in ignore_patterns)
        parts.append(
            "## Off-Limits Paths\n\n"
            "You must NEVER modify or delete files matching these patterns:\n"
            + pattern_list
        )

    return "\n\n".join(parts)
```

**What the model sees at session start (injected before anything else):**

```markdown
## Project Context

# polycode — model-agnostic coding agent
Use `py -3` for Python on this machine.
Always use `edit_file` for surgical edits — never `write_file` for existing files.
...

## Off-Limits Paths

You must NEVER modify or delete files matching these patterns:
  • config/production.yaml
  • migrations/*/auto_*.py
  • legacy/
```

The model reads this at the start of every message and treats these constraints
as hard rules. It will not edit `config/production.yaml` even if you ask it to —
the system prompt takes precedence.

---

## Chapter 5 — The Memory System Wired Together

### How all four pieces load at startup in `repl.py`

```python
async def run(settings, resume_id="", one_shot=""):

    # ── 1. Session setup ───────────────────────────────────────────────
    if resume_id:
        session = session_mod.load(resume_id)   # load from disk
    else:
        session = Session(project_root=str(Path.cwd()))   # new session

    session.capture_git_state()   # snapshot current branch + commit

    # ── 2. Repo map (background indexing) ─────────────────────────────
    rm = RepoMap(Path(session.project_root))
    n_files = rm.build()             # scan all source files
    set_instance(rm)                 # store as singleton for tools to use
    repo_map_text = rm.text(max_chars=15_000)   # format for system prompt

    # ── 3. System prompt assembly ──────────────────────────────────────
    system_content = ""

    # Layer 1: Project instructions (AGENT.md / CLAUDE.md)
    project_ctx = build_system_context(Path(session.project_root))
    if project_ctx:
        system_content = project_ctx + "\n\n"

    # Layer 2: Repo map (symbol index of codebase)
    if repo_map_text:
        system_content += "## Codebase Symbol Map\n\n" + repo_map_text + "\n\n"

    # Layer 3: Resume context (if resuming a past session)
    if resume_id and session.summary:
        resume_ctx = session.build_resume_context()
        system_content += resume_ctx

    if system_content:
        messages = [{"role": "system", "content": system_content}]
    else:
        messages = []
```

**The system prompt at session start has up to 3 layers:**

```
┌────────────────────────────────────────────────────────────────┐
│  LAYER 1: Project context (AGENT.md / CLAUDE.md)               │
│  "Use py -3. Edit, don't rewrite. Don't touch legacy/"         │
│  ~1,000 tokens                                                  │
├────────────────────────────────────────────────────────────────┤
│  LAYER 2: Repo map                                              │
│  "Here are all the classes and functions in the project"       │
│  ~5,000–15,000 tokens                                           │
├────────────────────────────────────────────────────────────────┤
│  LAYER 3: Resume context (ONLY when resuming)                   │
│  "Last session: fixed auth bug. Next: update session_manager"  │
│  ~2,000 tokens                                                  │
└────────────────────────────────────────────────────────────────┘
              Total: ~8,000–18,000 tokens at start
              Remaining for conversation: 182,000–192,000 tokens
```

**Then during the session (in the main loop):**

```python
# After every user turn:
if ctx_mgr.should_summarise(state.messages):    # ← context > 70% full?
    summary_text = await summarizer.rolling_summarise(state.messages, settings)
    if summary_text:
        state.messages = ctx_mgr.inject_summary(state.messages, summary_text)

# Auto-save every 10 turns:
if turn_count % AUTO_SAVE_EVERY == 0:
    await _auto_save(state, settings)

# On exit ("/exit" or EOF):
await _auto_save(state, settings, force=True)
# force=True → runs full_summarise, writes structured JSON summary to session file
```

**The memory lifecycle for one session:**

```
START
  1. Load AGENT.md → inject into system prompt
  2. Build repo map → inject into system prompt
  3. (If resume) Load session file → inject resume context

DURING SESSION
  Every turn:
    - model uses get_repo_map() or find_symbol() on demand
    - context fills up → rolling_summarise() called → history compressed
  Every 10 turns:
    - session saved to disk (metadata + messages, no structured summary yet)

END (user types "exit" or closes terminal)
  4. full_summarise() → structured JSON summary (8 fields)
  5. Session saved with full summary

NEXT SESSION
  6. User runs: polycode --resume a3f2b1c9
  7. build_resume_context() → 2K token briefing from session JSON
  8. inject into system prompt
  9. Model reads it → immediately knows what happened
```

---

## Chapter 6 — Complexity Levels: Memory Edition

### Level 1 — Beginner

```
Repo map   = "a cheat sheet of every function in your codebase"
Summarizer = "a smart notepad that compresses old notes when the page is full"
Sessions   = "saving your game so you can continue tomorrow"
AGENT.md   = "a sticky note telling the AI how this project works"
```

### Level 2 — Intermediate (look for these in the code)

- mtime cache invalidation: only re-parse changed files → O(changed) not O(all)
- `re.MULTILINE` flag: `^` matches start of each line, enabling per-line patterns
- `asdict()` + `json.dump` = simple, reliable serialization without libraries
- `**kwargs` unpacking: `FileChange(**f)` maps dict keys to constructor params
- `get_schemas(decision.tools)`: only the tool schemas for this task type are sent

### Level 3 — Advanced (ask yourself these)

- Why does the rolling summarizer take the *oldest* 50% and not the *newest* 50%?
  (Answer: recent context is most relevant to the current task. Summarize the far
  past, keep the near past in full detail.)

- Why does `build_resume_context()` include a `git diff --stat` since session start?
  (Answer: the developer may have manually edited files outside of the AI's tool
  calls. The diff reveals changes the AI didn't make — important for situational
  awareness.)

- Why is `git diff --stat` instead of full `git diff`?
  (Answer: `--stat` is compact — just filenames and line counts. Full diff could be
  thousands of lines and blow the context budget. The model can call `git_diff`
  itself if it needs specifics.)

- Why are sessions stored as `.json` files in a local folder instead of a database?
  (Answer: portability. The project directory can be moved, backed up, or pushed to
  git. No infrastructure dependency. No migration needed. Plain JSON is readable by
  any tool. YAGNI — You Aren't Gonna Need It [a database].)

### Level 4 — Senior (architecture trade-offs)

**The caching tension:** The repo map uses mtime for cache invalidation. This is
correct but has a known edge case: if a file is modified and restored to the exact
same content within the same second, mtime might not change. A content-hash cache
(SHA-256) would be more correct but slower. For the use case (detecting edited
source files), mtime is the right trade-off.

**The summarization timing:** Full summarization blocks on session exit (before
auto-save). This means typing "exit" has a 5-30 second delay while the summarizer
runs. A better design would run the summarizer asynchronously throughout the session
(e.g., every 5 turns) and cache the result. This is a known improvement left for
a future phase.

**The transcript truncation strategy:** We take first 10K + last 10K chars when
the transcript is too long. This preserves the session start (project setup, initial
decisions) and the recent end (what was just happening). The middle is omitted. For
most sessions this is fine. For sessions with all-important middle content (a long
debug investigation), this could lose critical context. A smarter approach would
extract semantic highlights from the middle.

**The JSON schema as contract:** The `_FULL_SYSTEM` prompt defines an exact JSON
schema. The model must return that exact structure. If the schema changes (new field),
old session files won't have it. `data.get("new_field", default)` handles this — the
`from_dict` method is forward and backward compatible.

---

## Chapter 7 — Part 3 Summary

```
repomap.py      → regex symbol indexer, mtime cache, 12 languages, 150x compression
summarizer.py   → rolling (paragraph at 70%) + full (structured JSON on exit)
session.py      → dataclass hierarchy, asdict() serialization, git diff on resume
project_ctx.py  → AGENT.md + .polycodeignore → injected into every system prompt
```

### Patterns you can reuse anywhere

| Pattern | Where | Reuse when... |
|---|---|---|
| mtime-based file cache | `repomap.py` | Any expensive-to-compute file transformation |
| `re.compile(pat, re.MULTILINE)` + `finditer` | `repomap.py` | Scanning structured text for patterns |
| Named regex groups `(?P<name>...)` | `repomap.py` | Extracting multiple fields from one pattern |
| `re.search(r"\{.*\}", raw, re.DOTALL)` | `summarizer.py` | Extracting JSON from LLM responses (essential) |
| `dataclasses.asdict()` + `json.dump` | `session.py` | Serializing structured data without a schema library |
| `cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})` | `session.py` | Forward/backward compatible deserialization |
| `FileChange(**f)` dict-to-dataclass | `session.py` | Converting JSON arrays to typed objects |
| Layered system prompt (context + map + resume) | `repl.py` | Any AI app with multiple information sources |
| `oldest_half = conv_msgs[:len(conv_msgs)//2]` | `summarizer.py` | Sliding-window compression on any sequence |

---

## What's Next — Part 4 Preview

Part 4 covers the **Terminal UI** — everything the user actually sees and touches:

- `display.py` — Rich rendering, the `StreamRenderer` that shows tokens live,
  `show_routing()`, `show_cost_summary()`, `show_help()`
- `completer.py` — Tab completion for /commands, @files, model names, session IDs
- `diff_viewer.py` — Colored diff panels before file edits
- `repl.py` — The main loop stitched together, `@file` expansion, bottom toolbar
- `commands.py` — Every `/command` handler explained

And the REPL is where all four parts — Foundation, Brain, Memory, and UI — meet.

---

*Part 3 complete. The project never forgets. Read `src/polycode/memory/` — every
line described in this chapter is in those four files.*
