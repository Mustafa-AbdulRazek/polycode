# polycode

**A terminal-native, model-agnostic coding agent for professional software engineers.**

polycode routes every task to the best model automatically, compresses sessions so
you resume with full context for near-zero tokens, and runs independent subtasks in
parallel. It works with any LLM — cloud or fully local via Ollama — and never locks
you to one provider.

---

## Why polycode

| Capability | Claude Code | Aider | OpenHands | polycode |
|---|---|---|---|---|
| Multi-model support | No | Yes | Partial | **Yes** |
| Fully local (no API key) | No | Yes | Yes | **Yes** |
| Intelligent model routing | No | No | No | **Yes** |
| Session summarization agent | No | No | No | **Yes** |
| Parallel subagents | Partial | No | Yes | **Yes** |
| Repo map (symbol-level context) | No | Yes | No | **Yes** |
| LSP integration | No | No | No | **Yes** |
| Docker sandbox | No | No | Yes | **Yes** |
| Database tools | No | No | No | **Yes** |
| GitHub PR agent | Partial | No | No | **Yes** |
| Plugin system | MCP only | No | No | **Yes** |
| MCP compatible | Yes | No | No | **Yes** |
| Diff preview before every edit | Yes | Yes | No | **Yes** |
| Daily cost budget + auto-downgrade | No | No | No | **Yes** |

---

## Installation

**Requirements:** Python 3.11+

```bash
# Clone the repo
git clone https://github.com/MustafaAbdulRazek/multi-model-cli.git
cd multi-model-cli

# Install (add [all] for embeddings, LSP, and web automation support)
pip install -e ".[dev]"

# Configure API keys
cp .env.example .env
# Edit .env and add the keys for the providers you want to use
```

**Optional: pull local Ollama models** (for `--local` mode, no API key required)

```bash
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5-coder:32b
ollama pull gemma3:4b
```

---

## Environment Variables

Create a `.env` file (copy from `.env.example`). You only need keys for the
providers you intend to use.

| Variable | Provider |
|---|---|
| `ANTHROPIC_API_KEY` | Claude (Opus, Sonnet, Haiku) |
| `OPENAI_API_KEY` | GPT-4o |
| `DEEPSEEK_API_KEY` | DeepSeek R1 / Coder |
| `TOGETHER_API_KEY` | Together.ai (DeepSeek, GLM, …) |
| `GOOGLE_API_KEY` | Gemini 2.0 Flash |
| `GITHUB_TOKEN` | GitHub tools (issues, PRs, Actions) |
| `OLLAMA_API_BASE` | Ollama base URL (default: `http://localhost:11434`) |
| `POLYCODE_DAILY_BUDGET` | Daily spend cap in USD |

---

## Usage

```bash
# Interactive REPL (Router Agent picks the model for each turn)
python -m polycode

# One-shot mode
python -m polycode --prompt "Refactor src/auth.py to use async/await"

# Force local models only — no API key required
python -m polycode --local

# Docker sandbox — all bash commands run in a throwaway container
python -m polycode --sandbox

# Resume the last session (full context restored from summary)
python -m polycode --resume
```

### REPL commands

| Command | Action |
|---|---|
| `/model <name>` | Override routing, use this model for this turn |
| `/model auto` | Return control to the Router Agent |
| `/models` | List all configured models with strengths and cost tier |
| `/plan` | Show and approve a plan before execution |
| `/agents` | List running subagents |
| `/cost` | Token usage and cost breakdown |
| `/undo [n]` | Revert last n file edits |
| `/diff` | All file changes made this session |
| `/summarize` | Run the Summarizer Agent now |
| `/resume [id]` | Resume a past session |
| `/sandbox on\|off` | Toggle Docker sandbox |
| `/local` | Switch to local-only model routing |
| `@<file>` | Inject file contents into your message |
| `exit` | Save session summary and exit |

---

## Architecture

```
User message
    │
    ▼
Router Agent          ← fast/cheap model; classifies task, selects best model
    │
    ▼
Orchestrator Agent    ← ReAct loop: reason → call tools (parallel) → observe → repeat
    │            │
    ▼            ▼
Tool Registry   Subagent Pool    ← parallel agents for independent subtasks
    │
    ▼
LiteLLM           ← unified interface to every provider
    │
    ├── Anthropic  (Claude Opus / Sonnet / Haiku)
    ├── OpenAI     (GPT-4o)
    ├── DeepSeek   (R1, Coder)
    ├── Google     (Gemini 2.0 Flash)
    └── Ollama     (Qwen 2.5 Coder, Gemma 3, DeepSeek Coder, …)

Summarizer Agent  ← background; compresses sessions; enables instant resume
```

### Five key components

**Router Agent** (`src/polycode/agent/router.py`)
Runs before every user message. Classifies the task, reads context size and cost
budget, selects the best model and toolset from `models.yaml`. Responds in <200ms.
Override any time with `/model <name>`.

**Orchestrator Agent** (`src/polycode/agent/orchestrator.py`)
Main ReAct loop. Thinks, calls tools (in parallel when independent), observes
results, repeats until done. Supports Direct, Plan, Parallel, and Critic modes.

**Summarizer Agent** (`src/polycode/memory/summarizer.py`)
Background agent that compresses sessions to structured JSON. Triggers at 70%
context capacity and at session end. On resume, injects a ~2K-token briefing
instead of replaying full history.

**Tool Registry** (`src/polycode/tools/registry.py`)
All tools self-register with a JSON schema and a permission level. A permission
gate runs before every destructive action. Audit log at `.polycode/audit.log`.

**Memory System** (`src/polycode/memory/`)
Four-layer context: project instructions + repo map always loaded; session summary
on resume; file contents + semantic search on demand; rolling conversation window
auto-summarized to stay within the token budget.

---

## Supported Models

Configure in `models.yaml`. All routing logic lives there — no code changes needed.

**Cloud**

| Key | Model | Best for |
|---|---|---|
| `claude-opus` | claude-opus-4-6 | Architecture, complex reasoning |
| `claude-sonnet` | claude-sonnet-4-6 | Coding, debugging (default) |
| `claude-haiku` | claude-haiku-4-5 | Routing, quick responses |
| `gpt-4o` | gpt-4o | Coding, multimodal |
| `deepseek-r1` | deepseek-r1 | Math, algorithms |
| `gemini-flash` | gemini-2.0-flash | Long context (1M tokens) |

**Local via Ollama (free, no API key)**

| Key | Model | Best for |
|---|---|---|
| `qwen-coder-7b` | qwen2.5-coder:7b | Fast local coding |
| `qwen-coder-32b` | qwen2.5-coder:32b | High-quality local coding |
| `gemma4` | gemma3:4b | Quick responses |
| `deepseek-coder-local` | deepseek-coder-v2:16b | Local code generation |

### Adding a model

Add an entry to `models.yaml` under `models:` — the Router Agent picks it up on
the next start. No code changes required.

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

---

## Adding a Tool

Decorate any function with `@tool` and it is registered, schema-generated, and
available to all agents immediately:

```python
from polycode.tools.registry import tool

@tool(permission="ask_once", description="Run a linter on the given file")
def run_linter(path: str, fix: bool = False) -> str:
    ...
```

Or drop a `.py` file with the same pattern into `plugins/` — it is auto-loaded on
startup without any configuration.

### Permission levels

| Level | Meaning |
|---|---|
| `auto` | Execute silently, log it |
| `ask_once` | Prompt once per session, remember the answer |
| `always_ask` | Prompt every time |
| `deny` | Never allowed |

---

## Tutorials

The `doc/` directory contains a complete, hands-on guide to building a production
AI coding agent from scratch. The guide is also served as a full documentation site
via MkDocs Material.

**Build and serve the docs locally:**

```bash
pip install mkdocs-material
mkdocs serve
# Open http://127.0.0.1:8000
```

**Tutorial contents**

| Part | Topic |
|---|---|
| −1 | Python Foundations |
| 0 | How Agents Think |
| 0.5 | Build Your First Agent |
| 1 | The Foundation — project skeleton, config, CLI |
| 2 | The Brain — Router Agent + Orchestrator |
| 3 | Memory — session summaries, repo map, embeddings |
| 4 | The UI — REPL, diff viewer, token meter |
| 5 | Subagents — parallel task execution |
| 6 | Tools — file system, bash, git, LSP, web |
| 7 | Prompt Engineering |
| 8 | Testing |
| 9 | Debugging |
| 10 | Security |
| 11 | Cost Management |
| 12 | Deployment |
| 13 | Advanced Patterns |
| 14 | Capstone Project |
| 15–26 | Vector memory, observability, evaluation, guardrails, fine-tuning, multimodal, distributed agents, and more |

---

## Project Layout

```
polycode/
├── src/polycode/
│   ├── main.py                 # entry point
│   ├── agent/
│   │   ├── router.py           # Router Agent
│   │   ├── orchestrator.py     # main ReAct loop
│   │   ├── subagents.py        # parallel subagent pool
│   │   └── context.py          # token budget management
│   ├── memory/
│   │   ├── summarizer.py       # Summarizer Agent
│   │   ├── session.py          # save/load sessions
│   │   └── repomap.py          # tree-sitter symbol index
│   ├── tools/
│   │   ├── registry.py         # tool registration + permission gate
│   │   ├── files.py            # read, write, edit, glob
│   │   ├── bash.py             # shell execution + sandbox routing
│   │   ├── git_tools.py        # git operations
│   │   └── web.py              # fetch, search
│   └── config/
│       └── settings.py         # layered config (env → YAML → CLI)
├── models.yaml                 # model registry + routing rules
├── plugins/                    # drop .py files here — tools auto-registered
├── doc/                        # tutorial documentation (MkDocs)
├── tests/
├── AGENT.md                    # per-project agent instructions
└── .env.example
```

---

## Tech Stack

| Layer | Library |
|---|---|
| LLM interface | litellm ≥ 1.40 |
| Terminal UI | rich + prompt-toolkit |
| Config | pydantic-settings v2 |
| Code parsing | tree-sitter |
| Local embeddings | sentence-transformers |
| Vector DB | chromadb |
| HTTP | httpx |
| Web automation | playwright |
| Testing | pytest + pytest-asyncio |

---

## License

MIT — see `LICENSE`.

---

*Built by Mustafa AbdulRazek*
