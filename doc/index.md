# polycode — Build a Production AI Coding Agent

> **A complete, Head First-style guide for software engineers who want to understand how coding agents actually work — and build one that beats the commercial tools.**

---

## What you will build

By the end of this course you will have built **polycode**: a terminal-native, model-agnostic coding agent that routes tasks to the right model, manages context automatically, runs tools in parallel, and can spawn subagents for complex work.

```
You type a message
       │
       ▼
  Router Agent          ← cheap fast model, classifies task in <200ms
  "What kind of task?
   Which model is best?"
       │
       ▼
  Orchestrator          ← ReAct loop: Think → Tool → Observe → Repeat
  (main model)
       │
  ┌────┴─────────────────────────────────────┐
  │  Tools                                   │
  │  read_file · edit_file · run_bash        │
  │  git_diff · grep_files · web_search …   │
  └──────────────────────────────────────────┘
       │
       ▼
  Memory System         ← session summaries, repo map, semantic search
       │
       ▼
  Answer to you
```

---

## Who this is for

- Software engineers who know Python but are new to LLM agents
- Developers who have used Claude Code / Aider and want to understand the internals
- MSc/PhD students building agent systems for research
- Anyone who wants to go from "I use AI tools" to "I build AI tools"

**You do not need to know anything about LLMs to start.** Part -1 covers all the Python you need.

---

## Course structure

| Section | What you learn |
|---|---|
| Parts -1 → 0.5 | Python prereqs, how agents think, first working agent |
| Parts 1 → 6 | Core architecture: router, orchestrator, tools, memory, UI |
| Parts 7 → 14 | Production skills: prompt engineering, testing, debugging, security, deployment |
| Parts 15 → 26 | Advanced topics: vector memory, observability, fine-tuning, distributed agents |

---

## How to use this course

Each part is **self-contained** but builds on the previous. Read the text, run the code, answer the questions at the end. The capstone (Part 14) ties everything together into a working system.

Start with [Part -1: Python Foundations](part-neg1-python-foundations.md) if you are new to async Python, type hints, or dataclasses. Otherwise jump to [Part 0: How Agents Think](part-00-agent-thinking.md).
