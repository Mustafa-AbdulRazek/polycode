# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

`polycode` — a terminal-native, model-agnostic coding agent for professional software engineers.
Beats Claude Code, Aider, and OpenHands by adding intelligent model routing, structured session
summarization, parallel subagents, and a full integration stack (LSP, Docker, databases, GitHub).

Full spec: `PLAN.md`

## Running the CLI

```bash
# Install dependencies
pip install -e ".[dev]"

# Copy and configure environment variables
cp .env.example .env

# Pull local Ollama models (optional, for --local mode)
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5-coder:32b
ollama pull gemma3:4b

# Start (Router Agent picks the model automatically)
python -m polycode

# One-shot mode
python -m polycode --prompt "Explain src/auth.py"

# Force local models only (no external API)
python -m polycode --local

# Docker sandbox for bash commands
python -m polycode --sandbox

# Resume last session
python -m polycode --resume
```

## Environment Variables (`.env`)

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Claude models |
| `OPENAI_API_KEY` | GPT-4o |
| `TOGETHER_API_KEY` | Together.ai models (DeepSeek, GLM, etc.) |
| `DEEPSEEK_API_KEY` | DeepSeek API |
| `GOOGLE_API_KEY` | Gemini models |
| `GITHUB_TOKEN` | GitHub integration tools |
| `OLLAMA_API_BASE` | Ollama base URL (default: `http://localhost:11434`) |
| `POLYCODE_DAILY_BUDGET` | Daily spend cap in USD |

## Architecture (5 Key Components)

### 1. Router Agent (`src/polycode/agent/router.py`)
Runs before every user message. Uses a cheap fast model (Haiku, Gemma 2B) to classify
the task and select the optimal model + toolset from routing rules in `models.yaml`.
Output: `{ task_type, selected_model, fallback_model, tools, strategy }`.
Responds in <200ms. User can override with `/model <name>`.

### 2. Orchestrator Agent (`src/polycode/agent/orchestrator.py`)
Main ReAct loop. Thinks → calls tools (in parallel when independent) → observes →
repeats until done. Supports three modes: Direct (just execute), Plan (show plan,
get approval, then execute), Parallel (spawn subagents for independent subtasks).

### 3. Summarizer Agent (`src/polycode/memory/summarizer.py`)
Background agent that compresses sessions. Triggers at 70% context capacity (rolling
summary of oldest 50% of turns) and at session end (full structured JSON summary).
On resume, injects ~2K-token summary + git diff since last session instead of
replaying full history. Session files stored in `.polycode/sessions/<id>.json`.

### 4. Tool Registry (`src/polycode/tools/registry.py`)
All tools self-register with a JSON schema and a permission level. Permission gate
runs before every destructive action. Categories: files, bash, git, LSP, web,
Docker, database, GitHub/GitLab, MCP, memory. Audit log at `.polycode/audit.log`.

### 5. Memory System (`src/polycode/memory/`)
Four-layer context: (1) AGENT.md + repo map always loaded; (2) session summary on
resume; (3) file contents + semantic search results injected on demand; (4) rolling
conversation window, auto-summarized to stay within token budget.

## Key Files

| Path | Purpose |
|---|---|
| `models.yaml` | Model registry + routing rules (all routing logic lives here) |
| `AGENT.md` | Project instructions injected into every session (like CLAUDE.md) |
| `.polycode/sessions/` | Session summary JSONs written by Summarizer Agent |
| `.polycode/audit.log` | Append-only log of every tool action |
| `plugins/` | Drop a `.py` file here — tools auto-registered, no config needed |

## Edit Protocol (Critical)

**Never rewrite whole files.** Always use `edit_file(path, old_str, new_str)` for
surgical edits. This shows a diff preview before applying, supports undo, and is
token-efficient. `write_file` is only for creating new files.

Every file edit is appended to the in-session undo stack. `/undo` reverts the last
edit. `/diff` shows all changes made this session.

## Adding a New Model

Add to `models.yaml` under `models:`, then optionally add routing rules:

```yaml
models:
  my-model:
    model: ollama/my-model:tag
    provider: ollama
    context_window: 32768
    strengths: [code_generation, local]
    cost_tier: free
    local: true
```

No code changes needed — the Router Agent picks it up from routing rules.

## Adding a New Tool

Create a function in `src/polycode/tools/` and decorate it:

```python
from polycode.tools.registry import tool

@tool(permission="ask_once", description="Run a linter on the given file")
def run_linter(path: str, fix: bool = False) -> str:
    ...
```

The decorator registers the tool, generates its JSON schema, and wires the
permission gate. Available to all agents immediately.

Or drop a `.py` file with the same pattern into `plugins/` — auto-loaded on startup.

## Session Summarization — Resume Contract

The Summarizer Agent writes structured JSON (see `PLAN.md` for full schema).
Key fields: `accomplished`, `files_changed`, `decisions`, `current_state`,
`next_steps`, `open_issues`, `key_code_refs`, `narrative`, `git_commit_at_end`.

On resume, the orchestrator reads this + runs `git diff <old_commit>..HEAD` to
detect changes made outside the tool, then injects a combined ~2K-token briefing.
The model resumes with complete situational awareness at minimal token cost.

## Permission Levels

| Level | Meaning |
|---|---|
| `auto` | Execute silently, log it |
| `ask_once` | Ask once per session, remember answer |
| `always_ask` | Ask every time, no memory |
| `deny` | Never allowed |

Defaults set in `config/settings.py`. Path-based overrides in project `settings.yaml`.
`--sandbox` flag routes all bash through a Docker container.

## CLI Commands

| Command | Action |
|---|---|
| `/model <name>` | Override router, use this model for this turn |
| `/model auto` | Return control to Router Agent |
| `/plan` | Plan mode: approve plan before execution |
| `/agents` | List running subagents |
| `/summarize` | Run Summarizer Agent now |
| `/resume [id]` | Resume a past session |
| `/cost` | Token + cost breakdown |
| `/undo [n]` | Revert last n file edits |
| `/diff` | All file changes this session |
| `/sandbox on\|off` | Toggle Docker sandbox for bash |
| `/local` | Switch to local-only model routing |
| `@<file>` | Inject file contents into message |
