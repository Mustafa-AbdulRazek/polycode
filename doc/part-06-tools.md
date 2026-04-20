# Part 6 — The Tools: How polycode Interacts with the World

> **The Head First polycode Series — Part 6**
>
> Parts 1–5 covered the brain, memory, UI, and parallelism.
> This part covers the **hands** — the tools that let the agent actually do things:
> run commands, read git history, search code, fetch web pages, and navigate the
> file system. Every line the agent writes, every test it runs, every CVE it looks
> up — it all flows through the five tool files we examine here.

---

## Phase 1: The Big Picture — Tools Are the Agent's Hands

Here is a useful mental model. The LLM — Claude, GPT-4o, or qwen-coder — is the
**brain**. It thinks, reasons, and plans. But a brain without a body can't do anything.

The tools are the **body**.

Without tools, the agent can only talk. It might say:
> *"I would read auth.py, check if the function handles None inputs, then add a guard clause."*

With tools, it actually *does* it — reads the file, spots the bug, writes the fix,
runs the tests, commits the change.

Tools in polycode are simple Python functions decorated with `@tool`. We've seen this
decorator before. In this part, we go deep on *what the tools actually do* — the
interesting engineering in each one.

The five tool files we'll cover:

| File | What it gives the agent |
|---|---|
| `tools/bash.py` | Run any shell command — async, streamed, sandboxed |
| `tools/git_tools.py` | Full git workflow — read history, commit, branch, stash |
| `tools/search.py` | Find code — grep with ripgrep fallback, glob, symbol search |
| `tools/web.py` | Browse the internet — fetch pages, search DuckDuckGo |
| `main.py` | The CLI entry point that wires everything together |

---

## Phase 2: `main.py` — The Front Door

Before we get into the tools themselves, let's understand how polycode starts. Every
journey begins at `main.py`. Open it and you'll find a Click command:

```python
@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("prompt", required=False, default="")
@click.option("--prompt", "-p", "prompt_flag", default="", ...)
@click.option("--model", "-m", default="", ...)
@click.option("--local", is_flag=True, ...)
@click.option("--sandbox", is_flag=True, ...)
@click.option("--resume", "-r", default=None, is_flag=False, flag_value="__latest__", ...)
@click.option("--no-router", is_flag=True, ...)
@click.option("--models-file", default="models.yaml", ...)
@click.version_option(package_name="polycode")
def main(prompt, prompt_flag, model, local, sandbox, resume, no_router, models_file):
    ...
```

**Click** is Python's CLI framework — it turns function parameters into command-line
flags automatically. Think of it as the receptionist at the front desk: it validates
what the user typed, translates flags into Python values, and hands control to the
real function.

### The Startup Sequence

The body of `main()` is a clean linear sequence:

```python
# 1. Load settings from .env + models.yaml
settings = get_settings()
settings.load_models_yaml(Path(models_file))
settings.export_env_vars()

# 2. CLI flags override settings
if local:
    settings.local_mode = True
if sandbox:
    settings.sandbox_mode = True
if model:
    settings.default_model = model

# 3. Guard: fail fast if no models configured
if not settings.models:
    click.echo("Error: No models found.", err=True)
    sys.exit(1)

# 4. Resolve one-shot prompt
one_shot = prompt_flag or prompt   # --prompt flag takes precedence over positional arg

# 5. Resolve session resume
resume_id = ""
if resume is not None:
    if resume == "__latest__":
        latest = load_latest()          # find most recent .polycode/sessions/*.json
        resume_id = latest.session_id
    else:
        resume_id = resume              # user provided an explicit ID

# 6. Start the async REPL
asyncio.run(
    run(settings=settings, resume_id=resume_id, one_shot=one_shot)
)
```

### The `--resume` Flag Trick

Notice this line in the option definition:

```python
@click.option("--resume", "-r", default=None, is_flag=False, flag_value="__latest__")
```

`is_flag=False, flag_value="__latest__"` makes `--resume` *dual-mode*:

- `polycode --resume` → `resume = "__latest__"` (use most recent session)
- `polycode --resume abc123` → `resume = "abc123"` (use specific session ID)
- `polycode` (no flag) → `resume = None` (fresh session)

This is a Click idiom for "optional value with a default when the flag is present."
Without it, you'd need two separate flags (`--resume` and `--resume-id`).

### Why `asyncio.run()` at the very bottom?

Everything in polycode is async — streaming LLM responses, async subprocess output,
concurrent tool dispatch, background subagents. But Click is synchronous. So `main()`
is a regular `def` — and the very last thing it does is hand control to the event
loop via `asyncio.run()`.

This is the standard pattern for bridging sync code (CLI, web frameworks) with async
code (network I/O, parallel tasks). Everything above `asyncio.run()` is configuration
and validation. Everything below it is the async world.

---

## Phase 3: `bash.py` — Running Shell Commands Safely

Of all the tools, `run_bash` is the most powerful and the most dangerous. It literally
executes arbitrary shell commands on your machine. The design has to be careful.

```python
@tool(permission="run_bash")
async def run_bash(command: str, cwd: str = ".", timeout: int = 60) -> str:
    """Execute a shell command and return its combined stdout + stderr output."""
    work_dir = Path(cwd).expanduser().resolve()
    if not work_dir.exists():
        return f"[error] Working directory not found: {cwd}"

    from polycode.config.settings import get_settings
    settings = get_settings()
    if settings.sandbox_mode:
        return await _run_sandboxed(command, work_dir, timeout)

    return await _run_host(command, work_dir, timeout)
```

The function does one thing: check the mode, then delegate to either `_run_host` or
`_run_sandboxed`. This is the *strategy pattern* — same interface, two different
implementations. Swapping between them is a single boolean flag.

### `_run_host` — Real-Time Async Subprocess

```python
async def _run_host(command: str, cwd: Path, timeout: int) -> str:
    # Platform-aware shell selection
    if sys.platform == "win32":
        shell_args = ["cmd", "/c", command]
    else:
        shell_args = ["bash", "-c", command]

    proc = await asyncio.create_subprocess_exec(
        *shell_args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,  # ← merge stderr into stdout
        cwd=str(cwd),
        env={**os.environ},
    )

    output_parts: list[str] = []
    total_chars = 0
    truncated = False

    async with asyncio.timeout(timeout):
        async for raw_line in proc.stdout:
            line = raw_line.decode("utf-8", errors="replace")
            remaining = MAX_OUTPUT_CHARS - total_chars   # 20,000 chars
            if remaining <= 0:
                truncated = True
                proc.kill()   # ← stop the process, don't wait for it to finish
                break
            chunk = line[:remaining]
            output_parts.append(chunk)
            total_chars += len(chunk)

    await proc.wait()
    result = "".join(output_parts)
    if truncated:
        result += f"\n[truncated] Output capped at {MAX_OUTPUT_CHARS} characters."
    exit_note = f"\n[exit {proc.returncode}]" if proc.returncode else ""
    return result + exit_note
```

There are four design decisions packed into this function:

**1. `asyncio.create_subprocess_exec` over `subprocess.run`**

`subprocess.run` is blocking — it freezes the entire event loop while the command runs.
That means no streaming, no concurrent tool calls, no background agents. 
`asyncio.create_subprocess_exec` is non-blocking — the event loop can do other things
while the command runs. The `async for raw_line in proc.stdout` loop is the key: each
line arrives as it's produced, not in one big batch at the end.

Think of it like the difference between waiting on hold (blocking) vs. getting a
callback when the line is free (async).

**2. `stderr=asyncio.subprocess.STDOUT` — merge streams**

When you run `pytest`, errors appear on stderr. When you run `echo hello`, output
appears on stdout. The agent shouldn't have to sort these — merge them into one stream
with `STDOUT`. The model will see them all in order, just like you would in a terminal.

**3. Output capping at 20,000 characters**

Imagine a command like `find / -name "*.py"` on a large system. It could produce
millions of characters of output. If you pass all that to the LLM, you'll hit the
context window limit and waste tokens. So polycode caps at 20,000 characters and
*kills the process* when the limit is reached — not just truncates the output in memory.

**4. `errors="replace"` in decoding**

`raw_line.decode("utf-8", errors="replace")` replaces any bytes that aren't valid
UTF-8 with `?`. Without this, one corrupted byte from a binary file would crash
the entire tool call with a `UnicodeDecodeError`. Defensive decoding is always
the right choice when reading arbitrary process output.

### `_run_sandboxed` — Docker Isolation

When `--sandbox` is active, every bash command runs inside a throwaway Docker
container:

```python
docker_cmd = [
    "docker", "run", "--rm",         # remove container when done
    "--network=none",                 # no internet access
    "--memory=512m",                  # 512MB RAM limit
    "--cpus=1",                       # 1 CPU limit
    f"-v{cwd}:/workspace:ro",        # mount project read-only
    "-w", "/workspace",              # set working directory
    _SANDBOX_IMAGE,                  # python:3.11-slim
    "bash", "-c", command,
]
```

Four security properties in one command:

| Flag | What it prevents |
|---|---|
| `--network=none` | The agent can't exfiltrate code or call external services |
| `--memory=512m` | A runaway process can't eat all your RAM |
| `--cpus=1` | Can't monopolise your CPU |
| `:ro` (read-only mount) | Running code can't modify your project files |

The sandbox is intentionally restrictive. Some commands will fail — anything that
needs to write to disk, install packages, or access the network. That's by design.
The sandbox is for running *tests and build commands*, not for general-purpose
command execution.

---

## Phase 4: `git_tools.py` — The Permission Split

The git tools file has a simple but important architectural decision: tools are split
into **read-only** (auto-approved) and **write** (always ask).

### The `_git()` Helper

```python
def _git(*args: str, cwd: str = ".") -> str:
    """Run a git command and return combined stdout + stderr."""
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            cwd=cwd or ".",
            timeout=30,
        )
        output = result.stdout + result.stderr
        return output.strip() or "(no output)"
    except FileNotFoundError:
        return "[error] git is not installed or not in PATH."
    except subprocess.TimeoutExpired:
        return "[error] git command timed out."
```

This is the *helper function pattern* — a private utility that handles all the boilerplate
(subprocess setup, error handling, output combination) so every individual git tool is
just one line:

```python
def git_status(cwd: str = ".") -> str:
    return _git("status", "--short", "--branch", cwd=cwd)
```

Without `_git()`, every tool would have 15 lines of subprocess boilerplate. With it,
adding a new git tool takes 5 lines.

Notice this is *synchronous* (`subprocess.run`, not `asyncio.create_subprocess_exec`).
Git commands are fast — they're local disk operations, not network calls. The overhead
of making them async would be larger than the benefit.

### The Permission Split

```python
# ── Read-only tools (auto-approved) ──────────────────────────────────────────
@tool(permission="auto")
def git_status(...): ...

@tool(permission="auto")
def git_diff(...): ...

@tool(permission="auto")
def git_log(...): ...

@tool(permission="auto")
def git_blame(...): ...

@tool(permission="auto")
def git_show(...): ...

# ── Write tools (always ask) ──────────────────────────────────────────────────
@tool(permission="git_commit")     # maps to "always_ask" in settings
def git_commit(...): ...

@tool(permission="git_branch")     # maps to "ask_once"
def git_branch(...): ...

@tool(permission="git_branch")     # same permission category
def git_stash(...): ...
```

The principle: **reading history is always safe, writing history is irreversible**.
`git log` can tell you what happened. `git commit` *creates history*. If the agent
commits with the wrong message or wrong files staged, that's hard to undo gracefully
in a shared repo.

So read operations are `"auto"` — the agent can call them a hundred times per session
without interrupting you. Write operations are `"git_commit"` which maps to
`"always_ask"` in `settings.py`:

```python
permissions: dict[str, str] = Field(
    default={
        "git_commit": "always_ask",
        "git_push":   "always_ask",
        "git_branch": "ask_once",
        ...
    }
)
```

The user sees a confirmation prompt every time the agent tries to commit. They can
review exactly what's being staged and what the message says.

### `git_diff` — The Double Call

```python
@tool(permission="auto")
def git_diff(ref1: str = "", ref2: str = "", path: str = "", cwd: str = ".") -> str:
    # First call: stat summary (what changed)
    args = ["diff", "--stat"]
    ...
    stat = _git(*args, cwd=cwd)

    # Second call: full diff
    full_args = ["diff"]
    ...
    full = _git(*full_args, cwd=cwd)

    combined = stat + "\n\n" + full
    if len(combined) > 12_000:
        combined = combined[:12_000] + "\n… (diff truncated)"
    return combined
```

`git diff --stat` gives a compact summary like:
```
 src/auth.py | 12 +++++++---
 src/tests.py | 5 +++++
 2 files changed, 14 insertions(+), 3 deletions(-)
```

Then the full diff follows. This gives the LLM two levels of granularity — it can
skim the summary to understand scope, then dive into the details. If the diff is
enormous, it gets the full summary but a truncated full diff — the most useful
possible truncation.

### `git_commit` — Selective Staging

```python
@tool(permission="git_commit")
def git_commit(message: str, files: list[str] | None = None, cwd: str = ".") -> str:
    if files:
        stage_result = _git("add", "--", *files, cwd=cwd)   # stage specific files
    else:
        stage_result = _git("add", "-u", cwd=cwd)           # stage all tracked changes

    commit_result = _git("commit", "-m", message, cwd=cwd)
    return f"Stage: {stage_result}\nCommit: {commit_result}"
```

`git add -u` stages all *tracked* modified files — it won't accidentally stage untracked
files (like your `.env` or build artifacts). If the agent wants to commit specific files
only, it passes `files=["src/auth.py", "tests/test_auth.py"]`.

---

## Phase 5: `search.py` — The Ripgrep Fallback Pattern

The search tools are used constantly — the agent calls `grep_files` before almost
every code edit. Speed matters. The design uses a clever two-tier approach.

### `grep_files` — Try Fast, Fall Back to Correct

```python
@tool(permission="auto")
def grep_files(pattern, path=".", include="", case_sensitive=True, context_lines=2) -> str:
    root = Path(path).expanduser()

    # Try ripgrep first (much faster)
    try:
        return _rg_search(pattern, root, include, case_sensitive, context_lines)
    except FileNotFoundError:
        pass  # rg not installed, fall back to Python

    return _py_search(pattern, root, include, case_sensitive, context_lines)
```

**ripgrep** (`rg`) is written in Rust and typically 10–100x faster than Python's `re`
module for large codebases. But it requires a separate installation. Not every machine
has it.

So the pattern is: try the fast path, catch `FileNotFoundError` (which means `rg` isn't
installed), fall back to the pure Python implementation. Users with ripgrep get speed.
Users without it get correctness. No configuration needed.

### `_rg_search` — Delegating to a Specialist

```python
def _rg_search(pattern, root, include, case_sensitive, context_lines) -> str:
    cmd = ["rg", "--color=never", f"-C{context_lines}", pattern, str(root)]
    if not case_sensitive:
        cmd.insert(1, "-i")
    if include:
        cmd += ["--glob", include]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    output = result.stdout.strip()
    if not output:
        return f"No matches for '{pattern}' in {root}"
    if len(output) > 15_000:
        output = output[:15_000] + "\n… (output truncated)"
    return output
```

`--color=never` prevents ANSI escape sequences from polluting the output that goes to
the LLM. `f"-C{context_lines}"` adds N lines of context around each match — the same
as `grep -C`. The tool maps its parameters directly to `rg` flags, then passes the
output straight through (with a cap).

### `_py_search` — Pure Python Fallback

The Python fallback re-implements the same behaviour:

```python
def _py_search(pattern, root, include, case_sensitive, context_lines) -> str:
    flags = 0 if case_sensitive else re.IGNORECASE
    rx = re.compile(pattern, flags)

    results: list[str] = []
    char_count = 0
    MAX = 15_000

    glob_pat = include or "**/*"
    files = list(search_root.glob(glob_pat))

    for filepath in sorted(files):
        lines = filepath.read_text(encoding="utf-8", errors="replace").splitlines()
        for i, line in enumerate(lines):
            if rx.search(line):
                start = max(0, i - context_lines)
                end = min(len(lines), i + context_lines + 1)
                block = [f"{filepath}:{j+1}: {lines[j]}" for j in range(start, end)]
                block_str = "\n".join(block) + "\n---\n"
                results.append(block_str)
                char_count += len(block_str)
                if char_count > MAX:
                    results.append("… (output truncated)")
                    return "\n".join(results)   # ← early return, no wasted work
```

`errors="replace"` appears again — binary files won't crash the search, they'll just
show `?` for unreadable bytes. The `max(0, i - context_lines)` and `min(len(lines), ...)` 
clamp the context window so it doesn't go out of bounds at the start or end of a file.
The early return at `char_count > MAX` stops processing files once the output cap is
reached — no wasted work.

### `glob_files` — Filtered Pathlib

```python
@tool(permission="auto")
def glob_files(pattern: str, path: str = ".") -> str:
    root = Path(path).expanduser()
    matches = sorted(root.glob(pattern))

    # Filter out common noise
    skip = {".git", "__pycache__", "node_modules", ".venv"}
    matches = [m for m in matches if not any(p in skip for p in m.parts)]

    lines = [str(m.relative_to(root)) for m in matches[:500]]
    suffix = f"\n… and {len(matches) - 500} more" if len(matches) > 500 else ""
    return "\n".join(lines) + suffix
```

The `skip` set filters out directories that are almost never what the agent is looking
for. Without it, `glob_files("**/*.py")` on a Django project would include thousands of
files from `venv/lib/python3.12/site-packages/`. The `:500` cap prevents overwhelming
the context window when a project has thousands of matching files.

### `search_symbol` — Definition-Only Grep

```python
@tool(permission="auto")
def search_symbol(name: str, path: str = ".") -> str:
    patterns = [
        rf"^\s*(def|async def|class|function|const|let|var|type|interface|struct|fn)\s+{re.escape(name)}\b",
        rf"^\s*{re.escape(name)}\s*[=:]",
    ]
    combined = "|".join(patterns)
    return grep_files(combined, path=path, case_sensitive=True, context_lines=1)
```

This is the highest-signal search tool. Instead of finding every *use* of a name, it
finds only the *definition*. The regex anchors to definition keywords (`def`, `class`,
`function`, `const`, etc.) and uses `\b` (word boundary) to avoid partial matches.

`re.escape(name)` is essential — if someone searches for `add_item`, the `.` in `add.item`
(a typo) shouldn't match. `re.escape` treats the name as a literal string.

The whole thing delegates back to `grep_files` — no code duplication. `search_symbol`
is just a pre-configured call to `grep_files` with a carefully crafted regex.

---

## Phase 6: `web.py` — The Internet Without an API Key

Web access is essential for a coding agent. Looking up documentation, checking CVEs,
reading library changelogs, fetching Stack Overflow answers — these all require HTTP.
But most search APIs require sign-up, billing, or rate limits.

polycode uses two zero-cost approaches.

### `fetch_url` — Async HTTP with HTML Stripping

```python
@tool(permission="auto")
async def fetch_url(url: str, max_chars: int = 8000) -> str:
    async with httpx.AsyncClient(
        headers=_HEADERS, timeout=_TIMEOUT, follow_redirects=True
    ) as client:
        resp = await client.get(url)
        resp.raise_for_status()

    ct = resp.headers.get("content-type", "")
    if "html" in ct:
        text = _strip_html(resp.text)
    else:
        text = resp.text   # JSON, plain text, etc.

    cap = min(max_chars, _MAX_CHARS)   # user can't exceed the global cap
    if len(text) > cap:
        text = text[:cap] + f"\n… [truncated — {len(text) - cap} chars omitted]"

    return text or "(empty response)"
```

**httpx** is used instead of `requests` because httpx supports async natively.
`requests.get()` is blocking — it would freeze the event loop. `httpx.AsyncClient.get()`
is non-blocking — other coroutines can run while the HTTP request is in flight.

`follow_redirects=True` handles the common case where a URL redirects (e.g., `http://`
→ `https://`, or shortened URLs). `resp.raise_for_status()` converts 4xx/5xx HTTP
responses into exceptions, which are caught and returned as `[error] HTTP 404: ...`
strings.

### `_strip_html` — Regex-Based HTML → Text

```python
def _strip_html(html: str) -> str:
    # Remove entire script and style blocks (not just tags)
    text = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)

    # Strip remaining tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Decode HTML entities
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&amp;", "&", text)

    # Normalise whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
```

The order of operations matters:

1. Remove `<style>` and `<script>` blocks *with their content* first. If you stripped
   tags first, you'd get raw CSS and JavaScript mixed in with the text — completely
   unreadable.
2. Strip remaining HTML tags (replace with a space so words don't run together).
3. Decode common HTML entities (`&amp;` → `&`, etc.).
4. Normalise whitespace — collapse multiple spaces into one, reduce 3+ blank lines to 2.

This avoids a dependency on BeautifulSoup. For the use case of getting clean readable
text for an LLM, regex-based stripping is good enough and has no install overhead.

### `web_search` — DuckDuckGo Without an API Key

```python
@tool(permission="auto")
async def web_search(query: str, num_results: int = 5) -> str:
    num_results = min(num_results, 10)

    search_url = "https://html.duckduckgo.com/html/"
    params = {"q": query, "kl": "us-en"}

    async with httpx.AsyncClient(...) as client:
        resp = await client.post(search_url, data=params)   # ← POST, not GET

    # Extract results with regex (no BeautifulSoup needed)
    result_blocks = re.findall(
        r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
        r'.*?<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
        resp.text,
        re.DOTALL,
    )

    for url, title, snippet in result_blocks[:num_results]:
        title_clean = _strip_html(title).strip()
        snippet_clean = _strip_html(snippet).strip()
        # DDG wraps real URLs in redirect URLs — extract the real URL
        real_url = re.sub(r"//duckduckgo\.com/l/\?[^&]+&uddg=", "", url)
        results.append(f"**{title_clean}**\n{real_url}\n{snippet_clean}")
```

**DuckDuckGo's HTML endpoint** (`html.duckduckgo.com/html/`) is a no-JavaScript, no-API-key
search endpoint that DuckDuckGo maintains for accessibility. It returns clean HTML that
can be parsed with simple regex.

Three things to note:

1. **POST, not GET** — DuckDuckGo's HTML endpoint uses `POST` with form data. A `GET`
   request to their search URL would return a JavaScript-heavy page that's hard to parse.

2. **Regex on HTML** — Normally, parsing HTML with regex is a bad idea (HTML is not
   a regular language). But we're doing something specific: finding elements with known
   CSS classes in a stable, well-structured page. DDG's HTML output has been stable
   for years. This is pragmatic, not reckless.

3. **Redirect URL unwrapping** — DuckDuckGo wraps every result URL in a redirect:
   `//duckduckgo.com/l/?uddg=https%3A%2F%2Fpython.org`. The regex strips the wrapper
   to give the LLM the real URL.

The output for a query like `"Python asyncio tutorial"` looks like:

```
Search results for: Python asyncio tutorial

**Asyncio — Python 3.12 Documentation**
https://docs.python.org/3/library/asyncio.html
asyncio is a library to write concurrent code using the async/await syntax.

---

**Real Python: Async IO in Python**
https://realpython.com/async-io-python/
A complete walkthrough of Python's asyncio library...
```

This is exactly what the LLM needs — structured, scannable, no raw HTML.

---

## Phase 7: Putting It All Together — A Tool Call Traced

Let's trace exactly what happens when the LLM calls `grep_files` during a debugging session.

**1. LLM emits a tool call in the stream:**

```json
{
  "id": "tc_abc123",
  "type": "function",
  "function": {
    "name": "grep_files",
    "arguments": "{\"pattern\": \"def handle_login\", \"path\": \"src/\"}"
  }
}
```

**2. Orchestrator calls `registry.dispatch_parallel([{...}], gate)`:**

```python
# registry.py
async def dispatch_parallel(calls, gate):
    return await asyncio.gather(*[
        dispatch_one(call, gate) for call in calls
    ])
```

**3. `dispatch_one` checks the permission gate:**

```python
# permissions.py
if not gate.check("grep_files", path="src/"):
    return {"role": "tool", "content": "[denied]", ...}
```

`grep_files` has `permission="auto"` — the gate approves immediately.

**4. The tool function executes:**

```python
# search.py
grep_files(pattern="def handle_login", path="src/")
# → tries _rg_search() → succeeds (rg installed)
# → returns "src/auth/views.py:45:    def handle_login(request):\n..."
```

**5. Result injected back into messages:**

```python
messages.append({
    "role": "tool",
    "tool_call_id": "tc_abc123",
    "content": "src/auth/views.py:45:    def handle_login(request):\n...",
})
```

**6. LLM reads the tool result and continues reasoning:**

> *"Found `handle_login` at line 45 of auth/views.py. Let me read the full function."*
> → calls `read_file("src/auth/views.py")`

The entire path from LLM output to tool result and back takes under 100ms for a fast
local search. The LLM never knows whether it hit ripgrep or the Python fallback — the
interface is identical.

---

## Phase 8: The Output Cap Pattern

Every tool in polycode follows the same output cap pattern. Let's understand why.

**The problem**: LLM context windows are finite. Claude Sonnet has 200K tokens.
qwen-coder-7b has 32K. If a tool returns 500K characters, the model hits its limit
and the conversation dies.

**The solution**: Every tool that produces variable-length output has a cap:

| Tool | Cap | What happens when exceeded |
|---|---|---|
| `run_bash` | 20,000 chars | Process killed, truncation notice appended |
| `grep_files` | 15,000 chars | Search stops early, truncation notice |
| `git_diff` | 12,000 chars | Diff string sliced, notice appended |
| `fetch_url` | 8,000 chars | Response sliced, bytes-omitted count shown |
| `git_blame` | 10,000 chars | Output sliced |

The caps are not arbitrary — they're calibrated to be:
- Large enough to contain useful information (a full diff, a full function, search results)
- Small enough that even with 10 tool calls per turn, context usage stays manageable

The truncation notice always tells the model *how much was omitted*, so it can decide
whether to ask for a more targeted query instead of getting the full output.

---

## Phase 9: Safety by Design — What Tools Cannot Do

The safety of polycode comes not from restrictions on what the agent *thinks*, but from
the architecture of what it can *do*. Here's the complete picture:

```
┌────────────────────────────────────────────────────────────┐
│                    AGENT (the brain)                        │
│                                                             │
│  Can think anything. Can reason about anything.            │
│  Has no direct access to disk, network, or processes.      │
└──────────────────────────┬─────────────────────────────────┘
                           │ tool call
┌──────────────────────────▼─────────────────────────────────┐
│                  PERMISSION GATE                            │
│                                                             │
│  auto        → execute silently                            │
│  ask_once    → ask user once, remember answer              │
│  always_ask  → ask every single time, no memory            │
│  deny        → never allowed                               │
└──────────────────────────┬─────────────────────────────────┘
                           │ approved
┌──────────────────────────▼─────────────────────────────────┐
│                    TOOL FUNCTION                            │
│                                                             │
│  read_file       → auto (read-only)                        │
│  grep_files      → auto (read-only)                        │
│  git_status      → auto (read-only)                        │
│  run_bash        → ask_once (powerful)                     │
│  edit_file       → ask_once (reversible)                   │
│  git_commit      → always_ask (irreversible)               │
│  git_push        → always_ask (visible to others)          │
│  delete_file     → always_ask (destructive)                │
│  spawn_agent     → auto (sandboxed internally)             │
└────────────────────────────────────────────────────────────┘
```

And in sandbox mode, `run_bash` gets an additional layer:

```
run_bash → ask_once → PermissionGate → Docker container (no network, read-only)
```

The agent cannot bypass this. Even if the LLM tried to call `delete_file` in a loop,
the gate would ask the user every time. The user is always in control of the irreversible
actions.

---

## Summary — The Tools in One Sentence Each

| Tool | One sentence |
|---|---|
| `run_bash` | Async subprocess with real-time streaming, 20K cap, and Docker sandbox option |
| `git_status/diff/log/blame/show` | Auto-approved read-only git history (no risk, always available) |
| `git_commit/branch/stash` | User-gated write operations with selective staging |
| `grep_files` | Regex search with ripgrep fast path, Python fallback, and 15K cap |
| `glob_files` | Pattern-based file discovery with noise filtering |
| `search_symbol` | Definition-only grep — finds where things are declared, not where they're used |
| `fetch_url` | Async httpx GET with HTML stripping and 8K cap |
| `web_search` | DuckDuckGo HTML endpoint — no API key, zero cost, structured output |

Together, these eight tool categories give the agent complete read access to your
codebase, selective write access (always user-approved), and internet access — all
within a safe, auditable framework.

Every tool call is logged to `.polycode/audit.log`. Every destructive action asks
first. Every output is capped to protect the context window. The tools are powerful
precisely *because* they're constrained.

---

*This completes Part 6. The Head First polycode series now covers the entire implemented codebase:*
*foundation, brain, memory, UI, subagents, and tools — all six layers, end to end.*
