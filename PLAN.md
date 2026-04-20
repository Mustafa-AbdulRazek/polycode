# polycode — Definitive Build Plan

A terminal-native, model-agnostic coding agent built for professional software engineers.
Beats Claude Code on model flexibility, context intelligence, multi-agent orchestration,
and session continuity.

---

## Vision

One tool. Any model. No compromises.

Claude Code is locked to Anthropic. Aider has no subagents. OpenHands is slow and
browser-heavy. Qwen Code is a thin clone. This tool replaces all of them by doing
what each does best — and adding what none of them do:

- An intelligent Router Agent that picks the best model for each task automatically
- A Summarizer Agent that compresses sessions so you resume with full context for near-zero tokens
- Full multi-agent orchestration with parallel subagents
- Every integration a professional engineer needs: git, docker, databases, GitHub, LSP, web

---

## Competitive Benchmark

| Capability                          | Claude Code | Aider | OpenHands | polycode |
|-------------------------------------|-------------|-------|-----------|----------|
| Multi-model support                 | No          | Yes   | Partial   | Yes      |
| Fully local (no API key)            | No          | Yes   | Yes       | Yes      |
| Intelligent model routing           | No          | No    | No        | **Yes**  |
| Session summarization agent         | No          | No    | No        | **Yes**  |
| Parallel subagents                  | Partial     | No    | Yes       | **Yes**  |
| Repo map (symbol-level context)     | No          | Yes   | No        | **Yes**  |
| LSP integration                     | No          | No    | No        | **Yes**  |
| Docker sandbox                      | No          | No    | Yes       | **Yes**  |
| Database tools                      | No          | No    | No        | **Yes**  |
| GitHub PR agent                     | Partial     | No    | No        | **Yes**  |
| Plugin system                       | MCP only    | No    | No        | **Yes**  |
| MCP compatible                      | Yes         | No    | No        | **Yes**  |
| Undo stack                          | Yes         | Yes   | No        | **Yes**  |
| Diff preview before every edit      | Yes         | Yes   | No        | **Yes**  |
| Permission gates                    | Yes         | No    | No        | **Yes**  |
| Streaming output                    | Yes         | Yes   | No        | **Yes**  |
| Token + cost meter                  | Yes         | Yes   | No        | **Yes**  |

---

## Full Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                        TUI / CLI Interface                              │
│   Textual + Rich — REPL, diff viewer, file tree, token meter, logs     │
│   @-mentions, /commands, tab-complete, keyboard shortcuts               │
└───────────────────────────┬────────────────────────────────────────────┘
                            │ user message
┌───────────────────────────▼────────────────────────────────────────────┐
│                       Router Agent  (lightweight, fast)                 │
│                                                                         │
│  • Classifies task type (code, debug, arch, research, math, quick...)  │
│  • Reads context size, privacy flags, cost budget                       │
│  • Selects optimal model from routing rules in models.yaml              │
│  • Selects minimal required toolset for this task                       │
│  • Output: { model, tools, strategy } in <200ms                        │
└───────────────────────────┬────────────────────────────────────────────┘
                            │ routing decision
┌───────────────────────────▼────────────────────────────────────────────┐
│                     Orchestrator Agent  (the brain)                     │
│                                                                         │
│  ReAct loop:                                                            │
│    1. Reason about what to do next                                      │
│    2. Call tools (in parallel when independent)                         │
│    3. Observe results                                                   │
│    4. Repeat until task is complete                                     │
│                                                                         │
│  Modes:                                                                 │
│    • Direct   — just do it (simple tasks)                              │
│    • Plan     — show plan, get approval, then execute                  │
│    • Parallel — spawn subagents for independent subtasks               │
│    • Critic   — have a second model review the plan before running     │
└──────────────┬────────────────────────────────────┬────────────────────┘
               │                                    │
┌──────────────▼────────────┐      ┌────────────────▼───────────────────┐
│      Tool Registry        │      │         Subagent Pool               │
│                           │      │                                      │
│  files      git           │      │  Each subagent is a full            │
│  bash       web           │      │  Orchestrator instance with its     │
│  search     lsp           │      │  own context, tools, and model.     │
│  docker     github        │      │  They run in parallel threads       │
│  database   http_client   │      │  and report back to parent.         │
│  image      mcp           │      │                                      │
│  patch      diff_viewer   │      │  Examples:                          │
│                           │      │  • "find all callers of foo()"      │
│  Permission gate in front │      │  • "run tests, return failures"     │
│  of every destructive op  │      │  • "research how JWT RS256 works"   │
└───────────────────────────┘      └─────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────┐
│                     LiteLLM Unified Interface                           │
│                                                                         │
│  claude-opus/sonnet/haiku    qwen2.5-coder:7b/32b  gemma3:4b/12b      │
│  gpt-4o / gpt-4o-mini        deepseek-r1 / deepseek-coder              │
│  mistral / codestral         llama3.3 / phi-4                          │
│  gemini-2.0-flash            glm-4 / yi-coder                          │
│  any ollama model            any openai-compatible endpoint             │
└────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────┐
│                     Summarizer Agent  (background, async)               │
│                                                                         │
│  Triggers:                                                              │
│    • Context window hits 70% capacity → rolling summarize              │
│    • Session ends → full session summary                               │
│    • /summarize command → on-demand                                    │
│                                                                         │
│  Produces:                                                              │
│    • structured JSON (accomplished, files changed, decisions, state,   │
│      next steps, open issues, key code pointers)                        │
│    • compact Markdown narrative                                         │
│    • git snapshot reference (branch + commit hash)                     │
│                                                                         │
│  On resume:                                                             │
│    • Injects summary as system context (~2K tokens) instead of full    │
│      history (potentially 100K+ tokens)                                │
│    • Reads changed files since last session via git diff               │
│    • Reconstructs full situational awareness in one shot               │
└────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────┐
│                         Memory & Context System                         │
│                                                                         │
│  Layer 1 — always loaded:                                              │
│    AGENT.md (project instructions, like CLAUDE.md)                     │
│    Repo map (tree-sitter symbol index of entire codebase)              │
│                                                                         │
│  Layer 2 — session start:                                              │
│    Session summary from Summarizer Agent (if resuming)                 │
│    Git diff since last session (what changed while you were away)      │
│                                                                         │
│  Layer 3 — dynamic, injected on demand:                                │
│    File contents (when referenced or needed)                           │
│    Semantic search results (embeddings-based code search)              │
│    Web search results                                                   │
│    Tool outputs                                                         │
│                                                                         │
│  Layer 4 — managed with rolling window:                                │
│    Conversation history (summarized when window fills)                 │
└────────────────────────────────────────────────────────────────────────┘
```

---

## Agent Specifications

### 1. Router Agent

**Purpose:** Pick the right model and strategy for each user message before the
Orchestrator sees it. This one decision saves tokens and latency on every turn.

**Model:** Fastest available small model (Claude Haiku, Gemma 2B, Qwen2.5-Coder 0.5B).
Must respond in under 200ms.

**Input:** User message + project context (language, size, sensitivity) + session metadata

**Output:**
```json
{
  "task_type": "debugging",
  "complexity": "high",
  "requires_tools": ["read_file", "bash", "lsp"],
  "privacy_sensitive": false,
  "selected_model": "claude-sonnet-4-6",
  "fallback_model": "qwen2.5-coder:7b",
  "strategy": "plan_then_execute",
  "reasoning": "Multi-file debugging with LSP diagnostics — needs strong reasoning"
}
```

**Routing rules** (configured in `models.yaml`, overridable by user):

| Task Type | Primary Model | Why |
|---|---|---|
| Complex architecture / design | claude-opus, deepseek-r1 | Strongest reasoning |
| Code generation (API available) | claude-sonnet, qwen2.5-coder:32b | Best code quality |
| Code generation (local only) | qwen2.5-coder:7b, codestral | Best local coders |
| Debugging, tracing | claude-sonnet, gpt-4o | Strong step-by-step |
| Math / algorithms | deepseek-r1, o1 | Chain-of-thought |
| Documentation / explanation | claude-haiku, gemma3:4b | Fast and fluent |
| Quick one-liner questions | gemma3:4b, qwen2.5-coder:0.5b | Minimal cost |
| Multimodal (image input) | claude-sonnet, gpt-4o | Vision capable |
| Large context (>100K tokens) | gemini-2.0-flash, claude-opus | Longest windows |
| Privacy mode (no external API) | ollama/* | Local only |

**Special routing logic:**
- If `--local` flag is set → route exclusively to Ollama models
- If daily cost budget is >80% used → downgrade to cheaper model tier
- If primary model fails → auto-fallback to `fallback_model` with no user interruption
- If user explicitly names a model → skip routing, respect user choice

---

### 2. Orchestrator Agent

**Purpose:** Execute the task. This is the main ReAct loop. Thinks, calls tools,
observes results, decides next step.

**Model:** Selected by Router Agent.

**Tool dispatch:** If the model returns multiple independent tool calls in one response,
dispatch them in parallel threads. Do not serialize what can run concurrently.

**Plan mode** (`/plan` or router strategy = "plan_then_execute"):
```
Step 1 — Architect call (fast model):
  Produce numbered plan: "1. Read X. 2. Check Y. 3. Edit Z."
  Show plan to user with [A]pprove / [E]dit / [C]ancel prompt.

Step 2 — Engineer call (best model):
  Execute approved plan step by step, calling tools.
  After each step, confirm completion before moving to next.
```

**Critic mode** (for high-risk operations):
  Before executing any plan that involves >3 file edits or any destructive bash:
  Send the plan to a second model and ask "what could go wrong?".
  Surface the critique to the user before proceeding.

---

### 3. Summarizer Agent

**Purpose:** Compress conversation history into a structured, minimal-token
representation that gives the next session full situational awareness.

**Model:** Medium capability (Claude Sonnet, Qwen2.5-Coder 7B). Accuracy matters more
than speed here.

**Trigger conditions:**
- Context window ≥ 70% full → rolling summary (summarize oldest 50% of turns)
- Session ends (exit / /save) → full session summary written to disk
- `/summarize` command → immediate on-demand summary

**Output schema** (written to `.polycode/sessions/<session_id>.json`):
```json
{
  "session_id": "string",
  "timestamp": "ISO-8601",
  "project_root": "string",
  "git_branch": "string",
  "git_commit_at_start": "string",
  "git_commit_at_end": "string",

  "accomplished": ["string — completed task descriptions"],
  "files_changed": [
    {
      "path": "string",
      "change_summary": "string — what changed and why",
      "critical_context": "string — non-obvious facts about the change"
    }
  ],
  "decisions": [
    {
      "decision": "string",
      "reason": "string",
      "alternatives_rejected": ["string"]
    }
  ],
  "current_state": "string — where things stand right now",
  "next_steps": ["string — ordered list of what to do next"],
  "open_issues": ["string — known problems or TODO items"],
  "key_code_refs": [
    {
      "file": "string",
      "lines": "string",
      "reason": "string — why this is critical to re-read on resume"
    }
  ],
  "narrative": "string — 200-400 word prose summary of the entire session"
}
```

**On session resume:**
```
1. Load summary JSON
2. Run: git diff <git_commit_at_end>..HEAD  (what changed since last session)
3. Build resume context:
   "Previous session summary:\n{narrative}\n\nFiles changed since:\n{git_diff_summary}"
4. Inject as first assistant message — model has full awareness instantly
5. Ask: "Ready to continue. Shall I pick up from: {next_steps[0]}?"
```

**Rolling summary** (mid-session, when context fills):
- Take the oldest 50% of conversation turns
- Summarize them into a compact paragraph
- Replace those turns in the message list with a single system message
- Continue with fresh window — model loses no material context

---

### 4. Subagents

**Purpose:** Parallelize independent subtasks. Orchestrator spawns them, they run
concurrently, they report back.

**Usage:**
```
# User asks:
"Find all places we check user permissions, check if any have race conditions,
and also pull the GitHub issue for context."

# Orchestrator spawns 3 subagents in parallel:
[Agent A] search codebase for permission check patterns
[Agent B] analyze each for race condition indicators
[Agent C] fetch GitHub issue body via API

# Results merged into orchestrator context, synthesized into one answer.
```

**Implementation:** Each subagent runs in its own async task. Has its own message
history, its own tool access (can be restricted), and its own model (orchestrator
can assign a cheaper model to simple subtasks). Results returned as tool call
responses to the orchestrator.

**Commands:**
- `/agents` — list running subagents with status and cost
- `/agent kill <id>` — stop a subagent
- `/agent inspect <id>` — see subagent's conversation so far

---

## Complete Tool Registry

Every tool has: a JSON schema (for function calling), a permission level, and a
human-readable description shown in the permission prompt.

### File System Tools
| Tool | Description | Permission |
|---|---|---|
| `read_file(path)` | Read file contents | Auto |
| `read_lines(path, start, end)` | Read specific line range | Auto |
| `write_file(path, content)` | Create new file | Ask once |
| `edit_file(path, old, new)` | Surgical diff-based edit | Show diff → Ask |
| `apply_patch(path, unified_diff)` | Apply unified diff | Show diff → Ask |
| `delete_file(path)` | Delete file | Always ask |
| `glob(pattern)` | Find files by pattern | Auto |
| `file_tree(path, depth)` | Directory tree | Auto |
| `move_file(src, dst)` | Rename / move | Ask once |

### Search & Analysis Tools
| Tool | Description | Permission |
|---|---|---|
| `grep(pattern, path, flags)` | ripgrep search | Auto |
| `search_symbol(name)` | Find definition/usages via repo map | Auto |
| `search_semantic(query)` | Embedding-based semantic code search | Auto |
| `ast_query(lang, query, path)` | Tree-sitter structural search | Auto |

### Shell Tools
| Tool | Description | Permission |
|---|---|---|
| `run_bash(cmd, cwd, timeout)` | Execute shell command, stream output | Ask (configurable) |
| `run_in_sandbox(cmd)` | Execute in throwaway Docker container | Auto if sandbox mode |
| `read_process_output(pid)` | Read output of a background process | Auto |

### Git Tools
| Tool | Description | Permission |
|---|---|---|
| `git_status()` | Working tree status | Auto |
| `git_diff(ref1, ref2, path)` | Show diff | Auto |
| `git_log(n, path)` | Recent commits | Auto |
| `git_commit(message, files)` | Stage and commit | Always ask |
| `git_branch(name)` | Create/switch branch | Ask once |
| `git_stash(op)` | Stash/pop changes | Ask once |
| `git_blame(file, line)` | Who wrote this line | Auto |
| `git_cherry_pick(hash)` | Cherry-pick commit | Always ask |

### Language Server Tools (LSP)
| Tool | Description | Permission |
|---|---|---|
| `lsp_goto_definition(file, line, col)` | Jump to symbol definition | Auto |
| `lsp_find_references(file, line, col)` | Find all usages | Auto |
| `lsp_diagnostics(file)` | Errors and warnings | Auto |
| `lsp_hover(file, line, col)` | Type info / docs | Auto |
| `lsp_rename(file, line, col, new_name)` | Rename symbol project-wide | Show plan → Ask |
| `lsp_completions(file, line, col)` | Code completions | Auto |

### Web Tools
| Tool | Description | Permission |
|---|---|---|
| `fetch_url(url, render_js)` | Fetch URL content (raw or rendered) | Auto |
| `web_search(query, engine)` | Search the web | Auto |
| `screenshot(url)` | Screenshot page → multimodal input | Auto |
| `http_request(method, url, headers, body)` | Make HTTP request (API testing) | Ask once |

### Docker Tools
| Tool | Description | Permission |
|---|---|---|
| `docker_run(image, cmd, volumes, env)` | Run container | Ask once |
| `docker_exec(container, cmd)` | Exec into running container | Ask once |
| `docker_logs(container, tail)` | Read container logs | Auto |
| `docker_build(path, tag)` | Build image | Ask once |
| `docker_list()` | List containers/images | Auto |

### Database Tools
| Tool | Description | Permission |
|---|---|---|
| `db_connect(dsn)` | Connect to database (Postgres/MySQL/SQLite) | Ask once |
| `db_query(sql)` | Execute SELECT query | Auto |
| `db_execute(sql)` | Execute write query | Always ask |
| `db_schema(table)` | Inspect table schema | Auto |
| `db_list_tables()` | List all tables | Auto |

### GitHub / GitLab Tools
| Tool | Description | Permission |
|---|---|---|
| `gh_list_issues(repo, filters)` | List issues | Auto |
| `gh_read_issue(repo, number)` | Read issue body + comments | Auto |
| `gh_create_issue(repo, title, body)` | Create issue | Always ask |
| `gh_list_prs(repo, filters)` | List pull requests | Auto |
| `gh_read_pr(repo, number)` | Read PR diff + comments | Auto |
| `gh_post_review(repo, pr, comments)` | Post PR review | Always ask |
| `gh_create_pr(repo, base, head, title, body)` | Open pull request | Always ask |
| `gh_get_actions(repo, run_id)` | Read CI results | Auto |
| `gh_trigger_workflow(repo, workflow, ref)` | Trigger CI workflow | Always ask |

### Memory / Context Tools
| Tool | Description | Permission |
|---|---|---|
| `remember(key, value)` | Store key-value in session memory | Auto |
| `recall(key)` | Retrieve from session memory | Auto |
| `search_sessions(query)` | Search past session summaries | Auto |
| `load_session(id)` | Load a past session summary | Auto |

### MCP Tools
| Tool | Description | Permission |
|---|---|---|
| `mcp_call(server, tool, args)` | Call any connected MCP server tool | Inherits tool's level |

---

## Permission Engine

Three levels, configurable per tool category:

| Level | Meaning |
|---|---|
| `auto` | Execute silently, log it |
| `ask_once` | Ask once per session, remember answer |
| `always_ask` | Ask every single time, no memory |
| `deny` | Never allowed |

**User sets defaults in settings:**
```yaml
permissions:
  read_file: auto
  write_file: ask_once
  edit_file: ask_once        # shows diff preview before the prompt
  delete_file: always_ask
  run_bash: ask_once
  git_commit: always_ask
  docker_run: ask_once
  db_execute: always_ask
  gh_create_pr: always_ask
```

**Path-based overrides:**
```yaml
permissions:
  path_rules:
    - path: "src/**"
      write_file: auto       # trust the src directory
    - path: "*.env"
      read_file: always_ask  # sensitive files always prompt
    - path: "/etc/**"
      run_bash: deny         # never touch system dirs
```

**Sandbox mode** (`--sandbox` flag): all bash commands are routed through a
throwaway Docker container. Files are bind-mounted read-only unless explicitly
unlocked. Safest way to let the agent run freely.

**Audit log:** Every tool call (approved or denied) is appended to
`.polycode/audit.log` with timestamp, model, tool name, args summary, and outcome.

---

## Context & Memory Architecture

### Repo Map (token-efficient codebase understanding)

Instead of dumping raw files into context, the repo map gives the model a
symbol-level index of the entire codebase — classes, functions, signatures,
file locations — without the implementation bodies.

Built with `tree-sitter` (zero runtime dependency, supports 50+ languages).
Updated automatically when files change.

Example repo map entry:
```
src/auth/jwt.py
  class JWTManager:
    def generate_token(user_id: str, expires_in: int = 3600) -> str
    def verify_token(token: str) -> dict | None
    def refresh_token(token: str) -> str
  ALGORITHM: str = "RS256"
```

Size: ~50-200 tokens per file. A 500-file codebase → ~10K tokens for full map.
Model understands project structure without ever reading a file.

### Semantic Code Search (local embeddings)

Embed every function/class docstring + signature using a local embedding model
(sentence-transformers `all-MiniLM-L6-v2` — 80MB, fully offline).

Store in a local vector DB (ChromaDB, zero-config, file-based).

Tool: `search_semantic("how do we validate user permissions?")`
Returns: top-5 most relevant code chunks with file + line references.

This lets the model find relevant code without knowing exact function names,
even across languages and conventions.

### Token Budget Management

Every context window is managed with explicit budgets:

```
Total window: 200K tokens (Claude Sonnet)

Allocation:
  System prompt + AGENT.md:    ~2K  (fixed)
  Repo map:                    ~10K (fixed)
  Session resume summary:      ~2K  (fixed, if resuming)
  Active conversation:         ~150K (rolling, summarized when full)
  Tool outputs (current turn): ~20K (capped, truncated with notice)
  Response budget:             ~16K (reserved)
```

When the conversation window reaches 70% capacity:
1. Summarizer Agent runs on oldest 50% of turns
2. Replaces them with a compact summary message
3. Full context recovered — session continues seamlessly

---

## Project Structure

```
polycode/
├── src/polycode/
│   ├── main.py                    # CLI entry point, arg parsing, startup
│   │
│   ├── cli/
│   │   ├── repl.py                # main REPL loop (Textual async app)
│   │   ├── commands.py            # /plan, /model, /agents, /cost, /undo, /save...
│   │   ├── display.py             # Rich rendering, diff viewer, syntax highlight
│   │   ├── completer.py           # tab-complete @files, /cmds, model names
│   │   └── keybindings.py         # keyboard shortcut definitions
│   │
│   ├── agent/
│   │   ├── router.py              # Router Agent — classify + select model
│   │   ├── orchestrator.py        # main ReAct loop — reason/act/observe
│   │   ├── planner.py             # plan mode — architect then engineer
│   │   ├── subagents.py           # spawn/manage/join parallel subagents
│   │   ├── critic.py              # critic pass before high-risk operations
│   │   └── context.py             # token budget, message window management
│   │
│   ├── memory/
│   │   ├── summarizer.py          # Summarizer Agent — compress + structure sessions
│   │   ├── session.py             # save/load sessions (.polycode/sessions/)
│   │   ├── repomap.py             # tree-sitter symbol index
│   │   ├── embeddings.py          # local vector search (ChromaDB)
│   │   └── project_ctx.py         # AGENT.md loader, .polycodeignore
│   │
│   ├── tools/
│   │   ├── registry.py            # tool registration, schema → OpenAI function defs
│   │   ├── permissions.py         # permission gate, audit log
│   │   ├── files.py               # read, write, edit, glob, tree, patch
│   │   ├── bash.py                # shell exec, stream, timeout, sandbox routing
│   │   ├── search.py              # grep, symbol search, semantic search, AST query
│   │   ├── git.py                 # all git operations
│   │   ├── lsp.py                 # LSP client (pylsp, tsserver, clangd, etc.)
│   │   ├── web.py                 # fetch, search, screenshot
│   │   ├── docker.py              # docker run/exec/build/logs
│   │   ├── database.py            # db connect/query/schema
│   │   ├── github.py              # GitHub API (issues, PRs, Actions)
│   │   ├── gitlab.py              # GitLab API
│   │   └── http_client.py         # API testing tool
│   │
│   ├── integrations/
│   │   ├── mcp.py                 # MCP server client (stdio + HTTP transports)
│   │   ├── hooks.py               # pre/post-tool shell hooks
│   │   └── plugins.py             # auto-load .py files from plugins/ directory
│   │
│   └── config/
│       ├── models.yaml            # model registry + routing rules
│       ├── settings.py            # layered settings: global → project → CLI flags
│       └── schema.py              # pydantic config validation
│
├── plugins/                       # drop .py files here, tools auto-registered
├── tests/
│   ├── unit/
│   └── integration/
├── AGENT.md                       # project instructions (like CLAUDE.md)
├── .env.example
├── pyproject.toml
└── README.md
```

---

## `models.yaml` — Full Spec

```yaml
models:

  # --- Cloud API Models ---

  claude-opus:
    model: claude-opus-4-6
    provider: anthropic
    context_window: 200000
    strengths: [architecture, complex_reasoning, long_context]
    cost_tier: high

  claude-sonnet:
    model: claude-sonnet-4-6
    provider: anthropic
    context_window: 200000
    strengths: [coding, debugging, balanced]
    cost_tier: medium
    default: true

  claude-haiku:
    model: claude-haiku-4-5-20251001
    provider: anthropic
    context_window: 200000
    strengths: [quick_responses, documentation, routing]
    cost_tier: low

  gpt-4o:
    model: gpt-4o
    provider: openai
    context_window: 128000
    strengths: [coding, multimodal, debugging]
    cost_tier: high

  deepseek-r1:
    model: deepseek/deepseek-r1
    provider: deepseek
    context_window: 65536
    strengths: [math, algorithms, reasoning]
    cost_tier: low

  gemini-flash:
    model: gemini/gemini-2.0-flash
    provider: google
    context_window: 1000000
    strengths: [long_context, fast]
    cost_tier: low

  # --- Local Ollama Models ---

  qwen-code-7b:
    model: ollama/qwen2.5-coder:7b
    provider: ollama
    context_window: 32768
    strengths: [code_generation, local]
    cost_tier: free
    local: true

  qwen-code-32b:
    model: ollama/qwen2.5-coder:32b
    provider: ollama
    context_window: 32768
    strengths: [code_generation, local, high_quality]
    cost_tier: free
    local: true

  gemma4:
    model: ollama/gemma3:4b
    provider: ollama
    context_window: 8192
    strengths: [quick_responses, local]
    cost_tier: free
    local: true

  deepseek-coder-local:
    model: ollama/deepseek-coder-v2:16b
    provider: ollama
    context_window: 32768
    strengths: [code_generation, local]
    cost_tier: free
    local: true

# --- Routing Rules ---
# Router Agent uses these rules to select a model.
# Rules are evaluated top-to-bottom; first match wins.

routing:
  router_model: claude-haiku    # model used by the Router Agent itself
  summarizer_model: claude-sonnet  # model used by the Summarizer Agent

  rules:
    - match:
        task_type: [architecture, system_design]
      prefer: [claude-opus, deepseek-r1, gpt-4o]

    - match:
        task_type: [code_generation, refactoring]
        local: false
      prefer: [claude-sonnet, qwen-code-32b, gpt-4o]

    - match:
        task_type: [code_generation, refactoring]
        local: true
      prefer: [qwen-code-32b, qwen-code-7b, deepseek-coder-local]

    - match:
        task_type: [debugging, tracing]
      prefer: [claude-sonnet, gpt-4o, qwen-code-32b]

    - match:
        task_type: [math, algorithms]
      prefer: [deepseek-r1, claude-opus]

    - match:
        task_type: [documentation, explanation]
      prefer: [claude-haiku, gemma4]

    - match:
        task_type: [quick_response]
      prefer: [claude-haiku, gemma4, qwen-code-7b]

    - match:
        context_tokens: { gt: 100000 }
      prefer: [gemini-flash, claude-sonnet]

    - match:
        multimodal: true
      prefer: [claude-sonnet, gpt-4o]

    - match:
        local: true     # --local flag or privacy_mode in settings
      prefer: [qwen-code-32b, qwen-code-7b, deepseek-coder-local, gemma4]

  fallback_chain:
    - claude-sonnet
    - qwen-code-7b
    - gemma4

  cost_guard:
    daily_budget_usd: 10.0
    at_80_percent: downgrade_one_tier   # e.g. opus → sonnet
    at_95_percent: local_only           # route all to Ollama
```

---

## CLI Commands Reference

| Command | Description |
|---|---|
| `/model <name>` | Override Router Agent, use this model |
| `/models` | List all configured models with strengths and cost |
| `/model auto` | Return control to Router Agent |
| `/plan` | Enter plan mode: see and approve plan before execution |
| `/direct` | Enter direct mode: skip planning, execute immediately |
| `/agents` | List running subagents with status, cost, model |
| `/agent spawn <task>` | Manually spawn a subagent for a specific task |
| `/agent kill <id>` | Stop a subagent |
| `/summarize` | Trigger Summarizer Agent now |
| `/resume` | List past sessions, pick one to resume |
| `/resume <id>` | Resume a specific session |
| `/save` | Save session summary and current state |
| `/cost` | Show token usage and cost breakdown for this session |
| `/undo` | Revert last file edit |
| `/undo <n>` | Revert last n file edits |
| `/diff` | Show all file changes made this session |
| `/clear` | Reset conversation (keep project context + repo map) |
| `/context` | Show what is currently in the context window |
| `/sandbox on\|off` | Toggle Docker sandbox for bash commands |
| `/local` | Switch to local-only model routing |
| `/permissions` | View and edit permission settings |
| `/plugins` | List loaded plugins |
| `/mcp <server>` | Connect to an MCP server |
| `/settings` | Open settings editor |
| `@<filename>` | Inject file contents into your message |
| `exit` / `quit` | Save session and exit |

---

## Build Phases

### Phase 0 — Skeleton (2 days)
- `pyproject.toml` with all deps
- `models.yaml` with all models and routing rules
- `settings.py` with pydantic config schema
- `.env.example` with all supported keys
- `main.py` entry point with arg parsing: `--model`, `--local`, `--sandbox`,
  `--resume`, `--prompt` (one-shot), `--no-router`

### Phase 1 — Core Agent + Basic Tools (3 days)
- `orchestrator.py`: ReAct loop, parallel tool dispatch
- `tools/files.py`: read, write, edit (diff-based), glob, grep, tree
- `tools/bash.py`: exec with stdout streaming, timeout, cwd tracking
- `tools/permissions.py`: approval gate, audit log, category + path rules
- `tools/registry.py`: tool registration, JSON schema generation

### Phase 2 — Router Agent (2 days)
- `agent/router.py`: task classifier using a fast model
- Integration into main flow: every user message → router → orchestrator
- `/model auto` / `/model <name>` switching
- Cost guard: daily budget tracking, downgrade logic
- Fallback chain: auto-retry with next model on failure

### Phase 3 — TUI (3 days)
- `cli/repl.py`: full Textual async app
- Streaming output token-by-token with syntax highlighting
- Diff viewer for every edit (side-by-side or inline, user config)
- Token meter + cost tracker in status bar
- Tab completion for @files, /commands, model names
- `cli/commands.py`: all /commands

### Phase 4 — Code Intelligence (3 days)
- `memory/repomap.py`: tree-sitter symbol index for 15+ languages
- `tools/search.py`: ripgrep + AST search + symbol lookup via repo map
- `tools/git.py`: full git tool suite
- `tools/lsp.py`: LSP client, connect to pylsp / tsserver / clangd
- Undo stack: in-memory list of (file, old_content) tuples, `/undo` command

### Phase 5 — Summarizer Agent + Memory (3 days)
- `memory/summarizer.py`: rolling + full-session summarization
- `memory/session.py`: save/load JSON, session browser (`/resume`)
- `memory/embeddings.py`: ChromaDB + sentence-transformers, `search_semantic` tool
- `memory/project_ctx.py`: AGENT.md loader, .polycodeignore
- Context budget manager: auto-trigger rolling summary at 70% capacity
- Session resume flow: inject summary + git diff on startup

### Phase 6 — Plan Mode + Subagents (3 days)
- `agent/planner.py`: architect → user approval → engineer execution
- `agent/subagents.py`: spawn async agents, join results, `/agents` management
- `agent/critic.py`: second-model review before high-risk operations
- Parallel tool dispatch in orchestrator (asyncio)

### Phase 7 — Web + Integrations (2 days)
- `tools/web.py`: fetch_url (httpx + Playwright), web_search, screenshot
- `tools/http_client.py`: http_request for API testing
- `integrations/mcp.py`: MCP server client (stdio + HTTP transports)
- `integrations/hooks.py`: pre/post-tool shell hooks (like Claude Code)
- `integrations/plugins.py`: auto-scan and load plugins/ directory

### Phase 8 — Docker + Database (2 days)
- `tools/docker.py`: run, exec, build, logs, list
- Sandbox mode: route bash through Docker, bind-mount repo read-only
- `tools/database.py`: Postgres, MySQL, SQLite — connect, query, schema

### Phase 9 — GitHub / GitLab Agent (2 days)
- `tools/github.py`: issues, PRs, Actions, reviews
- `/pr` workflow: read PR → analyze → post inline review comments
- `/issue <id>` workflow: read → plan → branch → implement → PR
- `/ci` workflow: trigger Actions, stream logs, surface failures

### Phase 10 — Polish + Distribution (2 days)
- `polycode --install-completion` (shell tab completion for bash/zsh/fish)
- `pipx install polycode` packaging
- First-run setup wizard (API keys, default model, permission defaults)
- Plugin repository registry (list community plugins)
- Performance: lazy-load all tools, cold start < 300ms

---

## Tech Stack

| Layer | Choice | Reason |
|---|---|---|
| Model interface | `litellm >= 1.40` | 100+ providers, streaming, tool use, embeddings |
| TUI | `textual >= 0.60` | Full async TUI, mouse support, layout engine |
| Rendering | `rich >= 13` | Markdown, syntax highlight, tables, progress |
| Code parsing | `tree-sitter + grammars` | 50+ languages, no runtime, fast, reliable |
| Config | `pydantic-settings v2` | Layered: env → YAML → CLI, strict validation |
| Local embeddings | `sentence-transformers` | Offline, 80MB, fast, no API key |
| Vector DB | `chromadb` | Zero-config, file-based, local-first |
| Web automation | `playwright` | Screenshots, JS-rendered pages |
| HTTP client | `httpx` | Async, HTTP/2, streaming |
| Shell execution | `asyncio.subprocess` | Non-blocking, proper streaming |
| LSP | `pygls` (client mode) | Standard LSP client implementation |
| Testing | `pytest + pytest-asyncio` | Async-safe test suite |
| Packaging | `pyproject.toml + pipx` | `pipx install polycode` — isolated, clean |

---

## What "Not Limited" Means

| Category | Concrete meaning |
|---|---|
| Models | Any model including fully local (Ollama, LM Studio) — no API key ever required |
| Files | No workspace restrictions — any file the OS allows you to read |
| Shell | Full shell access — with your permission, not hidden |
| Network | Fetch any URL, call any API, search the web |
| Git | Any operation including force-push (with explicit confirmation) |
| Docker | Run any image, mount any volume, build any Dockerfile |
| Databases | Connect to any Postgres/MySQL/SQLite on any host |
| GitHub | Read/write any repo you have token access to |
| Extensions | Drop a .py file in plugins/ — tool is live immediately |
| MCP | Any community MCP server works out of the box |
| Privacy | `--local` flag routes everything to Ollama — zero data leaves your machine |

---

## Design Principles

1. **Never rewrite a file — always diff.** Every edit shows a diff preview before
   applying. Token-efficient, reversible, auditable.

2. **Parallel by default.** Independent tool calls in one agent turn run concurrently.
   Independent agent tasks run as parallel subagents.

3. **Router Agent is the first call, not the last resort.** Model selection is
   automated, intelligent, and fast. User override always available.

4. **Summarizer Agent is the contract for session continuity.** A session summary
   is the canonical handover document — structured, versioned, git-anchored.

5. **Context is budgeted, not assumed.** Every layer of context has a size target.
   Rolling summaries prevent window exhaustion. Token usage is always visible.

6. **Repo map over raw files.** The model understands project structure at symbol
   level without burning tokens on implementations it doesn't need.

7. **Local-first option.** Every feature must work with local Ollama models. No
   feature may require an external API key if `--local` is set.

8. **Permission gates are architectural, not bolted on.** Every tool registration
   specifies a permission level. The gate runs before every destructive action,
   not as an afterthought.

9. **Plugins are first-class.** The plugin system uses the same tool registry
   as built-in tools. No distinction between internal and external tools.

10. **Cold start under 300ms.** Lazy-load everything. The REPL must be ready before
    the user finishes typing their first message.
