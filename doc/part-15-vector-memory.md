# Part 15 — Vector Memory & Semantic Search

## Act as a senior technical educator. Write in a progressive, engaging, conversational tone — real-world analogies, junior-developer friendly, end-to-end mentoring. No dry jargon.

---

## Phase 1 — The Problem With "grep"

You've spent fourteen parts building a sophisticated coding agent. It has a session summarizer that writes structured JSON when a session ends. It has a repo map that gives the model a bird's-eye view of every function in your codebase. It has a context manager that auto-trims when the window gets full.

And yet — there's a quiet problem lurking in all of it.

Every retrieval mechanism polycode currently uses is **keyword-based**. The repo map finds symbols by name. `grep` finds code by literal string. The session resumption system injects the most recent session, but not the session from three weeks ago where you solved the exact same problem you're facing today.

Ask a keyword system "find sessions where I debugged authentication" and it finds sessions containing the word "authentication". Ask it "find sessions where I dealt with login failures" and it comes up empty — even if those sessions are *identical in meaning*.

This is the **vocabulary mismatch problem**, and it's the gap between a memory system that stores things and a memory system that actually *understands* things.

The fix is **semantic search with vector embeddings**. This part teaches you what that means, how it works, and how to wire it directly into polycode's existing memory and context layers.

Here's the journey:

1. **What embeddings are** — the mental model
2. **ChromaDB** — a vector store you can run in process, no server needed
3. **What to embed** — tool results, session summaries, file chunks
4. **`semantic_memory.py`** — the full implementation
5. **The `semantic_search` tool** — so agents can retrieve their own memory
6. **Hybrid search** — combining vector + keyword for best-of-both
7. **pgvector** — when you outgrow ChromaDB
8. **Testing vector retrieval** — making sure the right things come back

---

## Phase 2 — Embeddings: GPS Coordinates for Meaning

Before writing any code, you need the mental model firmly in place.

### The analogy

Imagine every sentence in the world plotted on a map. Not a literal map — a *meaning map*. Sentences with similar meaning are placed close together. Sentences with unrelated meaning are far apart.

```
     "login failed"   ← close to →   "authentication error"
            ↓                                  ↓
     "user cannot sign in"  ←  close to  →  "JWT token invalid"

     ← FAR AWAY from →

     "docker container started"   "refactoring the parser"
```

An **embedding** is a list of numbers — a coordinate in this meaning space. Typically 768, 1536, or 3072 numbers, depending on the embedding model.

```
"login failed"     → [0.12, -0.87, 0.34, 0.91, ..., -0.22]  # 1536 numbers
"auth error"       → [0.14, -0.83, 0.31, 0.89, ..., -0.19]  # very similar!
"docker container" → [0.67,  0.22, 0.88, -0.41, ...,  0.71]  # very different
```

To find which stored text is *most similar* to a query, you:
1. Embed the query → get a coordinate
2. Compare it to every stored coordinate using **cosine similarity**
3. Return the nearest neighbours

Cosine similarity between two vectors `a` and `b`:

```
similarity = (a · b) / (|a| × |b|)
```

Where `·` is dot product and `|x|` is the vector's magnitude. The result is between -1 (opposite meaning) and +1 (identical meaning), with 0 meaning unrelated.

You don't implement this yourself — the vector store does it. But understanding it tells you *why* semantic search works and when it fails (it fails when the query and the stored text use completely different vocabulary about unrelated things, which is rare for relevant content).

### The embedding model choice

For polycode, there are two sensible options:

| Provider | Model | Dimensions | Cost | Notes |
|---|---|---|---|---|
| OpenAI | `text-embedding-3-small` | 1536 | $0.02 / 1M tokens | Fast, cheap, high quality |
| OpenAI | `text-embedding-3-large` | 3072 | $0.13 / 1M tokens | Best quality, overkill for most uses |
| Ollama | `nomic-embed-text` | 768 | Free | Local, surprisingly good |
| Ollama | `mxbai-embed-large` | 1024 | Free | Better local option |

The rule of thumb: use `text-embedding-3-small` in production (it's cheap and fast enough), use `nomic-embed-text` for `--local` mode.

---

## Phase 3 — ChromaDB: A Vector Store That Lives in Your Process

ChromaDB is the SQLite of vector databases. It runs in-process, stores to disk, and needs zero configuration. You `pip install chromadb` and you're done.

Here's what it looks like from the outside:

```python
import chromadb

# Open a persistent database at a path
client = chromadb.PersistentClient(path=".polycode/memory/chroma")

# Create or reuse a collection (like a table)
collection = client.get_or_create_collection("sessions")

# Store an embedding with its text and metadata
collection.add(
    ids=["session-abc123-chunk-0"],
    documents=["Fixed the async deadlock in router.py by changing gather() to create_task()"],
    metadatas=[{"session_id": "abc123", "type": "decision", "timestamp": "2025-06-01"}],
)

# Later — semantic search
results = collection.query(
    query_texts=["deadlock in concurrent code"],
    n_results=5,
)
# Returns: {"documents": [[...]], "distances": [[...]], "metadatas": [[...]]}
```

ChromaDB handles the embedding call for you if you configure an embedding function. But for polycode we'll call the embedding model ourselves — that gives us control over which model is used and lets us respect the `--local` flag.

The collection is your unit of storage:
- One collection for **session summaries** (what happened in past sessions)
- One collection for **tool results** (file contents, grep outputs, etc. the agent has read)
- One collection for **code chunks** (pre-indexed file sections for fast RAG)

We'll focus on the first two — they give you the most value with the least complexity.

---

## Phase 4 — Architecture: Where Vector Memory Fits In

Before jumping to code, look at how this new layer integrates with what's already built:

```
polycode memory stack (updated)

Layer 0:  AGENT.md + repo map                    ← always in context
Layer 1:  Session summary on resume              ← recent session
Layer 2:  Semantic search results                ← [NEW] relevant past sessions
Layer 3:  File contents on demand                ← agent reads files as needed
Layer 4:  Rolling conversation window            ← trimmed to fit token budget
```

The new layer 2 slot is filled at session start: when you resume (or start fresh), the memory system queries ChromaDB with the current working context and injects the top-3 semantically relevant past events. The agent gets relevant history it couldn't have found by keyword.

The second integration point is a new **tool**: `semantic_search`. The agent can call it mid-conversation when it wants to find relevant past decisions, file contents it read before, or debugging notes from previous sessions.

```
User: "I think I fixed a similar async issue before. Can you find it?"
                      ↓
Agent calls: semantic_search("async task cancellation fix")
                      ↓
ChromaDB returns: session abc123, chunk about asyncio.CancelledError
                      ↓
Agent: "You fixed a similar issue on June 1st — you changed gather() to
        create_task() in router.py. Here's the note from that session: ..."
```

That is the payoff. The agent's long-term memory is now **searchable by meaning**.

---

## Phase 5 — Building `semantic_memory.py`

Let's build the full module. It lives at `src/polycode/memory/semantic_memory.py`.

```python
# src/polycode/memory/semantic_memory.py
"""
Semantic memory — vector-based storage and retrieval for past sessions
and agent observations.

Storage collections:
  • sessions   — structured summaries + decisions from past sessions
  • observations — tool results, file reads, grep outputs stored mid-session

Retrieval:
  • query_sessions(text, n) → top-n semantically similar past session chunks
  • query_observations(text, n) → top-n relevant tool results from this session
  • store_session_summary(session) → index all structured chunks from a SessionSummary
  • store_observation(text, metadata) → index a single tool result

Embedding models:
  • Remote: openai/text-embedding-3-small (default)
  • Local:  ollama/nomic-embed-text (when settings.local_only is True)
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Lazy import — chromadb is optional. If not installed, SemanticMemory degrades
# gracefully to no-ops so the rest of polycode still works.
try:
    import chromadb
    _CHROMA_AVAILABLE = True
except ImportError:
    _CHROMA_AVAILABLE = False
    log.info("chromadb not installed — semantic memory disabled. pip install chromadb")


# ── Embedding ─────────────────────────────────────────────────────────────────

async def _embed(texts: list[str], settings: "Settings") -> list[list[float]]:
    """
    Call the configured embedding model and return one vector per text.

    Uses litellm.aembedding() which supports OpenAI, Ollama, and other providers
    with a unified interface — exactly like litellm.acompletion() does for chat.
    """
    import litellm

    if settings.local_only:
        model = "ollama/nomic-embed-text"
    else:
        model = "text-embedding-3-small"

    try:
        resp = await litellm.aembedding(model=model, input=texts)
        return [item["embedding"] for item in resp.data]
    except Exception as exc:
        log.warning("Embedding call failed (%s). Using zero vectors.", exc)
        # Zero vectors → cosine similarity is undefined, but at least we don't crash.
        # The caller treats empty results gracefully.
        return [[0.0] * 1536 for _ in texts]


def _chunk_id(text: str, prefix: str = "") -> str:
    """Stable, short ID derived from content hash."""
    h = hashlib.sha256(text.encode()).hexdigest()[:12]
    return f"{prefix}{h}" if prefix else h


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class MemoryChunk:
    """A retrieved memory chunk with its source metadata."""
    text: str
    score: float            # cosine similarity, 0.0–1.0 (higher = more similar)
    session_id: str = ""
    chunk_type: str = ""    # "narrative", "decision", "next_step", "observation"
    timestamp: str = ""

    def format(self) -> str:
        parts = [f"[score={self.score:.2f}]"]
        if self.session_id:
            parts.append(f"[session {self.session_id}]")
        if self.chunk_type:
            parts.append(f"[{self.chunk_type}]")
        if self.timestamp:
            parts.append(f"[{self.timestamp[:10]}]")
        return " ".join(parts) + "\n" + self.text


# ── SemanticMemory ────────────────────────────────────────────────────────────

class SemanticMemory:
    """
    Manages two ChromaDB collections: sessions and observations.

    Lifetime: one per polycode process. Created at startup, closed on exit.
    Safe to use with --local (uses Ollama embeddings) or cloud (uses OpenAI).
    """

    MEMORY_DIR = Path(".polycode/memory/chroma")

    def __init__(self, settings: "Settings") -> None:
        self.settings = settings
        self._client: Any = None
        self._sessions_col: Any = None
        self._obs_col: Any = None

        if not _CHROMA_AVAILABLE:
            return

        self.MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.MEMORY_DIR))

        # get_or_create so we never fail on a fresh install
        self._sessions_col = self._client.get_or_create_collection(
            name="sessions",
            metadata={"hnsw:space": "cosine"},  # use cosine distance, not L2
        )
        self._obs_col = self._client.get_or_create_collection(
            name="observations",
            metadata={"hnsw:space": "cosine"},
        )
        log.info(
            "Semantic memory initialised — %d session chunks, %d observations",
            self._sessions_col.count(),
            self._obs_col.count(),
        )

    @property
    def available(self) -> bool:
        return _CHROMA_AVAILABLE and self._client is not None

    # ── Storing sessions ──────────────────────────────────────────────────────

    async def store_session_summary(self, session: "Session") -> int:
        """
        Index all useful chunks from a completed session's summary.

        Called by the Summarizer Agent after full_summarise() completes.
        Returns the number of chunks stored.
        """
        if not self.available or session.summary is None:
            return 0

        s = session.summary
        chunks: list[tuple[str, dict[str, str]]] = []

        # The narrative is the richest single chunk — it's 200-400 words
        # describing exactly what happened. High retrieval value.
        if s.narrative:
            chunks.append((s.narrative, {"type": "narrative"}))

        # Current state is the "where things stand" summary
        if s.current_state:
            chunks.append((s.current_state, {"type": "current_state"}))

        # Each decision is a separate chunk — they're usually 1-3 sentences
        # and very dense with retrieval signal ("chose X because Y, rejected Z")
        for d in s.decisions:
            text = f"Decision: {d.decision}. Reason: {d.reason}."
            if d.alternatives_rejected:
                text += f" Alternatives rejected: {', '.join(d.alternatives_rejected)}."
            chunks.append((text, {"type": "decision"}))

        # Next steps — useful for "what were we about to do?" queries
        for step in s.next_steps:
            chunks.append((step, {"type": "next_step"}))

        # Open issues — "did I note any bugs or TODOs last time?"
        for issue in s.open_issues:
            chunks.append((issue, {"type": "open_issue"}))

        if not chunks:
            return 0

        texts = [c[0] for c in chunks]
        metas = [c[1] for c in chunks]

        # Add common metadata fields to every chunk
        base_meta = {
            "session_id": session.session_id,
            "timestamp": session.updated_at[:19],
            "project": session.project_root or "",
        }
        for m in metas:
            m.update(base_meta)

        # Generate IDs — stable hash of (session_id + text)
        ids = [_chunk_id(f"{session.session_id}:{t}") for t in texts]

        # Get embeddings for all chunks in one batch call
        embeddings = await _embed(texts, self.settings)

        # Upsert — safe to re-index the same session multiple times
        self._sessions_col.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metas,
        )

        log.debug("Stored %d chunks for session %s", len(chunks), session.session_id)
        return len(chunks)

    # ── Storing observations ──────────────────────────────────────────────────

    async def store_observation(
        self,
        text: str,
        metadata: dict[str, str] | None = None,
    ) -> None:
        """
        Index a tool result or agent observation.

        Called by the orchestrator after each tool execution. The agent can
        later recall this with semantic_search("...").
        Only stores observations longer than 100 chars — short results
        (like "OK" or "1 file changed") aren't worth embedding.
        """
        if not self.available or len(text) < 100:
            return

        meta = metadata or {}
        meta.setdefault("type", "observation")

        chunk_id = _chunk_id(text, prefix="obs:")
        embeddings = await _embed([text], self.settings)

        self._obs_col.upsert(
            ids=[chunk_id],
            documents=[text],
            embeddings=embeddings,
            metadatas=[meta],
        )

    # ── Querying ──────────────────────────────────────────────────────────────

    async def query_sessions(
        self,
        query: str,
        n: int = 5,
        min_score: float = 0.6,
    ) -> list[MemoryChunk]:
        """
        Find the n most semantically similar past session chunks.

        min_score filters out low-confidence results. Cosine similarity
        above 0.6 means "meaningfully related" in practice.
        """
        if not self.available or self._sessions_col.count() == 0:
            return []

        embeddings = await _embed([query], self.settings)

        results = self._sessions_col.query(
            query_embeddings=embeddings,
            n_results=min(n, self._sessions_col.count()),
            include=["documents", "distances", "metadatas"],
        )

        return _parse_results(results, min_score)

    async def query_observations(
        self,
        query: str,
        n: int = 5,
        min_score: float = 0.55,
    ) -> list[MemoryChunk]:
        """Find the n most semantically similar past tool results."""
        if not self.available or self._obs_col.count() == 0:
            return []

        embeddings = await _embed([query], self.settings)

        results = self._obs_col.query(
            query_embeddings=embeddings,
            n_results=min(n, self._obs_col.count()),
            include=["documents", "distances", "metadatas"],
        )

        return _parse_results(results, min_score)

    def stats(self) -> dict[str, int]:
        if not self.available:
            return {"sessions": 0, "observations": 0, "available": 0}
        return {
            "sessions": self._sessions_col.count(),
            "observations": self._obs_col.count(),
            "available": 1,
        }


# ── Result parsing ────────────────────────────────────────────────────────────

def _parse_results(
    raw: dict[str, Any],
    min_score: float,
) -> list[MemoryChunk]:
    """
    Convert ChromaDB query results to MemoryChunk objects.

    ChromaDB returns distances, not similarities. For cosine space:
        similarity = 1 - distance
    A distance of 0 means identical. A distance of 2 means opposite.
    """
    chunks: list[MemoryChunk] = []

    docs = raw.get("documents", [[]])[0]
    distances = raw.get("distances", [[]])[0]
    metas = raw.get("metadatas", [[]])[0]

    for doc, dist, meta in zip(docs, distances, metas):
        similarity = 1.0 - float(dist)  # chromadb cosine → similarity
        if similarity < min_score:
            continue
        chunks.append(MemoryChunk(
            text=doc,
            score=similarity,
            session_id=meta.get("session_id", ""),
            chunk_type=meta.get("type", ""),
            timestamp=meta.get("timestamp", ""),
        ))

    return sorted(chunks, key=lambda c: c.score, reverse=True)


# ── Module-level singleton ────────────────────────────────────────────────────

_instance: SemanticMemory | None = None


def get_instance() -> SemanticMemory | None:
    return _instance


def init(settings: "Settings") -> SemanticMemory:
    global _instance
    _instance = SemanticMemory(settings)
    return _instance
```

There's a lot going on. Let's break down the key design decisions.

---

## Phase 6 — The Decisions Behind the Code

### Decision 1: Graceful degradation via lazy import

```python
try:
    import chromadb
    _CHROMA_AVAILABLE = True
except ImportError:
    _CHROMA_AVAILABLE = False
```

ChromaDB is an optional dependency. If someone runs polycode without installing it, the `available` property returns `False` and every method no-ops cleanly. The agent still works — it just doesn't have semantic memory. This is the same philosophy as the `--local` flag: prefer graceful degradation to hard failures.

### Decision 2: Cosine similarity, not L2 distance

```python
self._sessions_col = self._client.get_or_create_collection(
    name="sessions",
    metadata={"hnsw:space": "cosine"},
)
```

ChromaDB defaults to L2 (Euclidean) distance. But for text embeddings, **cosine similarity is almost always better**. L2 distance is sensitive to vector magnitude — a longer document might produce a vector with higher magnitude, which would make it seem "farther" from a short query even if the meaning is identical. Cosine similarity normalises for magnitude and only measures *angle* — that is, directional similarity in meaning-space.

The `{"hnsw:space": "cosine"}` metadata flag sets this at collection creation time. You can't change it later, so it's important to set it right the first time.

### Decision 3: Upsert, not insert

```python
self._sessions_col.upsert(
    ids=ids,
    documents=texts,
    embeddings=embeddings,
    metadatas=metas,
)
```

`upsert` = "insert if new, update if exists". Since the chunk IDs are stable hashes of `session_id + text`, re-indexing the same session is idempotent. The Summarizer can safely re-run without creating duplicates. This matters especially when sessions get amended after the initial summary.

### Decision 4: Chunking at the right granularity

Each decision is stored as a separate chunk. Each narrative is one chunk. Why not store the entire summary as one big chunk?

Because **retrieval works better on smaller, focused chunks**. A query like "async deadlock" should match the specific decision "chose create_task over gather to avoid deadlock" with high cosine similarity. If that decision is buried in a 400-word narrative blob, the similarity is diluted by all the unrelated content around it.

The general rule: embed at the granularity you want to *retrieve at*. If you want to retrieve individual decisions, embed individual decisions.

### Decision 5: Score threshold filtering

```python
if similarity < min_score:
    continue
```

Not every query should return results. If the closest match in memory has a cosine similarity of 0.42, it means "vaguely in the same domain, not particularly relevant." Returning that to the agent would add noise. The `min_score` parameter acts as a confidence gate — only bring in memory when it's meaningfully related.

Sensible thresholds in practice:
- `> 0.85` — nearly identical text (exact match territory)
- `0.70–0.85` — strongly related (same topic, same codebase)
- `0.55–0.70` — related but different angle (use with care)
- `< 0.55` — probably noise, don't include

---

## Phase 7 — The `semantic_search` Tool

Now that `SemanticMemory` is built, we expose it to the agent as a tool. The agent should be able to call this proactively when it thinks relevant history exists.

```python
# src/polycode/tools/memory_tools.py
"""
Memory tools — let the agent query its own long-term memory.
"""
from __future__ import annotations

import asyncio
from polycode.memory.semantic_memory import get_instance
from polycode.tools.registry import tool


@tool(permission="auto", tags=["memory", "search"])
async def semantic_search(query: str, n: int = 5) -> str:
    """Search past sessions and observations for semantically relevant content.

    Use this when you need to find relevant decisions, past debugging notes,
    or file content you encountered before — searching by meaning, not keywords.

    Args:
        query: Natural-language description of what you're looking for.
        n: Maximum number of results to return (default 5, max 10).
    """
    mem = get_instance()
    if mem is None or not mem.available:
        return "[semantic_search] Vector memory not available. Install chromadb."

    n = min(n, 10)

    # Search both collections concurrently
    session_results, obs_results = await asyncio.gather(
        mem.query_sessions(query, n=n),
        mem.query_observations(query, n=n),
    )

    if not session_results and not obs_results:
        return f"[semantic_search] No relevant memory found for: {query!r}"

    lines: list[str] = [f"# Semantic search: {query!r}\n"]

    if session_results:
        lines.append("## From past sessions:")
        for chunk in session_results[:n]:
            lines.append(chunk.format())
            lines.append("")

    if obs_results:
        lines.append("## From current session observations:")
        for chunk in obs_results[:n]:
            lines.append(chunk.format())
            lines.append("")

    return "\n".join(lines)


@tool(permission="auto", tags=["memory"])
def memory_stats() -> str:
    """Return statistics about the semantic memory store.

    Shows how many session chunks and observations are indexed.
    """
    mem = get_instance()
    if mem is None:
        return "Semantic memory not initialised."

    stats = mem.stats()
    if not stats.get("available"):
        return "Semantic memory not available (chromadb not installed)."

    return (
        f"Semantic memory: "
        f"{stats['sessions']} session chunks, "
        f"{stats['observations']} observations indexed."
    )
```

The key design choice here: `semantic_search` queries *both* collections simultaneously using `asyncio.gather`. Session results and observation results come back in parallel — the total latency is the max of the two individual queries, not the sum. That's the same pattern as `dispatch_parallel` in the tool registry.

---

## Phase 8 — Wiring It Into the Orchestrator

The memory system has two integration points in the orchestrator:

### Integration 1: Proactive context injection at session start

When a session starts, we query semantic memory with the user's first message and inject the top results:

```python
# src/polycode/agent/orchestrator.py (additions to run_turn())
async def _build_context_prefix(
    self,
    user_message: str,
    mem: SemanticMemory | None,
) -> str:
    """
    Build the semantic memory prefix for a new session.

    Queries past sessions with the first user message and injects
    the top results above the conversation history. This gives the
    model "long-term memory" without replaying full past sessions.
    """
    if mem is None or not mem.available:
        return ""

    results = await mem.query_sessions(user_message, n=3)
    if not results:
        return ""

    lines = ["## Relevant past sessions\n"]
    for chunk in results:
        lines.append(chunk.format())
        lines.append("")

    lines.append("---\n")
    return "\n".join(lines)
```

This prefix is prepended to the system prompt for the first turn only. The ~500-token overhead is worth it for the retrieval quality.

### Integration 2: Storing tool results as observations

After every tool call, the orchestrator stores the result in the observations collection:

```python
# In the ReAct loop, after each tool result is collected:
async def _handle_tool_result(
    self,
    tool_name: str,
    result: str,
    mem: SemanticMemory | None,
) -> None:
    """Store significant tool results as memory observations."""
    if mem is None:
        return

    # Don't embed short results — they're not meaningful enough
    # Don't embed error messages — they're not useful for retrieval
    if len(result) < 100 or result.startswith("[tool error]"):
        return

    await mem.store_observation(
        text=result,
        metadata={
            "tool": tool_name,
            "type": "observation",
        },
    )
```

This means: every time the agent reads a file, runs grep, or gets a git diff — that content is indexed. Next time you ask "did I look at that auth module before?", the answer is `semantic_search("auth module contents")` and you get back exactly what the agent read.

### Integration 3: Storing sessions on end

In `summarizer.py`, after `full_summarise()` returns, add:

```python
# In summarizer.py full_summarise() caller (orchestrator or REPL):
summary = await full_summarise(session, settings)
if summary:
    session.summary = summary
    save(session)

    # Index the new session summary into semantic memory
    from polycode.memory.semantic_memory import get_instance as get_sem_mem
    sem_mem = get_sem_mem()
    if sem_mem:
        stored = await sem_mem.store_session_summary(session)
        log.info("Indexed %d chunks from session %s", stored, session.session_id)
```

Three lines. The session gets written to disk as JSON (as before) *and* its key chunks get indexed into ChromaDB. Both happen. One is for exact replay (`/resume`), the other is for semantic retrieval.

---

## Phase 9 — Hybrid Search: Best of Both Worlds

Vector search is great for meaning. Keyword search is great for exact matches. If you search for "UserAuthenticator class", vector search might return semantically similar results about "authentication" but miss the exact class name. Keyword search finds it instantly.

The pattern is: run both, merge results, deduplicate, rank.

```python
# src/polycode/memory/hybrid_search.py
"""
Hybrid search — combine semantic vector results with BM25 keyword results.

Strategy: Reciprocal Rank Fusion (RRF).

RRF score for a result = sum of (1 / (k + rank)) across all result lists
where k is a smoothing constant (typically 60).

This rewards results that appear near the top in any list,
without requiring calibration of score scales.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from polycode.memory.semantic_memory import MemoryChunk, SemanticMemory


@dataclass
class HybridResult:
    text: str
    rrf_score: float
    sources: list[str]   # which search types matched: "vector", "keyword"
    chunk: MemoryChunk | None = None


def _bm25_score(query_terms: list[str], doc: str) -> float:
    """
    Simplified BM25-style keyword score.

    Not a full BM25 implementation (that requires corpus-level IDF stats).
    This is a fast approximation: count matching terms, weight by position.
    Good enough for re-ranking a small candidate set.
    """
    doc_lower = doc.lower()
    score = 0.0
    for term in query_terms:
        count = doc_lower.count(term.lower())
        if count > 0:
            # Diminishing returns for repeated terms (like BM25 saturation)
            score += count / (count + 1.5)
    return score


async def hybrid_search(
    query: str,
    mem: SemanticMemory,
    n_vector: int = 10,
    n_final: int = 5,
) -> list[HybridResult]:
    """
    Run vector search, re-rank with keyword signals, return top results.

    Args:
        query: The user's search query.
        mem: SemanticMemory instance.
        n_vector: How many vector results to fetch before re-ranking.
        n_final: How many results to return after re-ranking.
    """
    # Step 1: Get more vector results than we need (wider net)
    vector_chunks = await mem.query_sessions(query, n=n_vector, min_score=0.5)

    if not vector_chunks:
        return []

    # Step 2: Tokenise query for keyword scoring
    # Simple tokeniser: split on non-alphanumeric, keep tokens > 2 chars
    query_terms = [t for t in re.split(r'\W+', query) if len(t) > 2]

    # Step 3: Score each chunk with both vector rank and keyword signal
    results: list[tuple[float, MemoryChunk]] = []

    for rank, chunk in enumerate(vector_chunks):
        # Vector contribution: reciprocal rank (1/(60+rank))
        rrf_vector = 1.0 / (60 + rank + 1)

        # Keyword contribution: BM25-ish score normalised to 0-1
        kw_raw = _bm25_score(query_terms, chunk.text)
        rrf_keyword = kw_raw / (kw_raw + 60) if kw_raw > 0 else 0.0

        # Cosine similarity bonus (from the vector search itself)
        similarity_bonus = chunk.score * 0.3

        combined = rrf_vector + rrf_keyword + similarity_bonus
        results.append((combined, chunk))

    # Step 4: Sort by combined score, return top-n
    results.sort(key=lambda x: x[0], reverse=True)

    return [
        HybridResult(
            text=chunk.text,
            rrf_score=score,
            sources=["vector"] + (["keyword"] if _bm25_score(query_terms, chunk.text) > 0 else []),
            chunk=chunk,
        )
        for score, chunk in results[:n_final]
    ]
```

The key concept here is **Reciprocal Rank Fusion (RRF)**, which you'll see referenced in nearly every production RAG system. The formula `1 / (k + rank)` rewards appearing near the top of any ranked list. A document that appears #1 in the vector list gets score `1/61 ≈ 0.016`. A document that appears #1 in both lists gets `~0.033`. A document that appears #15 in the vector list and is also a strong keyword match gets outranked by the one that appeared #3 in the vector list but had no keyword match.

The constant `k=60` is the standard recommendation from the original RRF paper. It prevents very high ranks from completely dominating lower-ranked results.

---

## Phase 10 — pgvector: When ChromaDB Isn't Enough

ChromaDB works brilliantly up to about 1 million vectors. For a polycode instance used by 5-10 developers over a year, you might accumulate ~100K session chunks and ~500K observation chunks — well within ChromaDB's comfortable range.

But if you're running polycode as a shared service for a larger team, you'll eventually want **pgvector**: the PostgreSQL extension that adds vector similarity search to a database you're probably already running.

The switch is mostly at the storage layer:

```sql
-- One-time setup in PostgreSQL
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE session_chunks (
    id          TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    chunk_type  TEXT NOT NULL,
    timestamp   TIMESTAMPTZ DEFAULT now(),
    text        TEXT NOT NULL,
    embedding   vector(1536)    -- matches text-embedding-3-small dimensions
);

-- HNSW index for approximate nearest neighbour (fast at scale)
CREATE INDEX session_chunks_embedding_idx
    ON session_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

The query looks like:

```sql
-- Find top-5 most similar chunks
SELECT id, session_id, chunk_type, text,
       1 - (embedding <=> $1::vector) AS similarity
FROM session_chunks
WHERE 1 - (embedding <=> $1::vector) > 0.6
ORDER BY embedding <=> $1 ASC   -- <=> is cosine distance operator
LIMIT 5;
```

The `<=>` operator is pgvector's cosine distance operator. Smaller distance = more similar. The `1 - distance` converts it to similarity for the threshold check.

Why pgvector over ChromaDB in production?

- **Transactional safety**: session chunk writes are in the same transaction as the session JSON record. If the write fails halfway, you don't end up with orphaned vectors.
- **Unified backup**: your existing Postgres backup strategy covers the vectors too.
- **Rich filtering**: you can filter by `session_id`, `timestamp`, `project`, etc. in the same query — no need for a separate metadata store.
- **Scale**: pgvector with HNSW indexes handles 10M+ vectors comfortably.

The interface in `semantic_memory.py` is intentionally kept behind an abstraction. Swapping from ChromaDB to pgvector is a backend change — the callers (`semantic_search`, the orchestrator, the summarizer) don't change at all.

---

## Phase 11 — Testing Vector Retrieval

Testing semantic search is trickier than testing `read_file`. You can't assert exact output — the results depend on embedding model weights. Instead, you test **ordering** and **threshold behaviour**.

```python
# tests/test_semantic_memory.py
"""Tests for semantic memory storage and retrieval."""

import asyncio
import shutil
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from polycode.memory.semantic_memory import (
    MemoryChunk,
    SemanticMemory,
    _chunk_id,
    _parse_results,
)
from polycode.memory.session import Decision, Session, SessionSummary


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_memory_dir(tmp_path: Path, monkeypatch):
    """Redirect memory storage to a temp directory."""
    monkeypatch.setattr(
        "polycode.memory.semantic_memory.SemanticMemory.MEMORY_DIR",
        tmp_path / "chroma",
    )
    yield tmp_path
    # Cleanup is automatic via tmp_path fixture


@pytest.fixture
def mock_settings(mocker):
    settings = mocker.MagicMock()
    settings.local_only = False
    return settings


@pytest.fixture
def mock_embed(mocker):
    """
    Replace the real embedding call with a deterministic fake.

    The fake embedder maps text → a predictable vector based on the
    presence of keyword signals. This lets us write assertions about
    retrieval ordering without calling any real embedding API.

    Three "topics":
      topic A (auth):   vector heavily weighted in dimensions 0-99
      topic B (async):  vector heavily weighted in dimensions 100-199
      topic C (docker):  vector heavily weighted in dimensions 200-299
    """
    async def fake_embed(texts: list[str], settings) -> list[list[float]]:
        vectors = []
        for text in texts:
            v = [0.0] * 300
            text_lower = text.lower()
            if any(w in text_lower for w in ["auth", "login", "jwt", "token"]):
                for i in range(100):
                    v[i] = 1.0
            elif any(w in text_lower for w in ["async", "await", "coroutine", "task"]):
                for i in range(100, 200):
                    v[i] = 1.0
            elif any(w in text_lower for w in ["docker", "container", "image"]):
                for i in range(200, 300):
                    v[i] = 1.0
            # Normalise to unit vector so cosine similarity works correctly
            magnitude = sum(x**2 for x in v) ** 0.5
            if magnitude > 0:
                v = [x / magnitude for x in v]
            vectors.append(v)
        return vectors

    return mocker.patch(
        "polycode.memory.semantic_memory._embed",
        side_effect=fake_embed,
    )


# ── Unit tests ────────────────────────────────────────────────────────────────

def test_chunk_id_is_stable():
    """Same input always produces the same ID."""
    assert _chunk_id("hello world") == _chunk_id("hello world")
    assert _chunk_id("hello world") != _chunk_id("hello WORLD")


def test_chunk_id_with_prefix():
    cid = _chunk_id("text", prefix="obs:")
    assert cid.startswith("obs:")


def test_parse_results_filters_by_score():
    """Results below min_score should be excluded."""
    raw = {
        "documents": [["doc A", "doc B", "doc C"]],
        # ChromaDB cosine distances: distance = 1 - similarity
        # distance 0.2 → similarity 0.8  ✓ passes 0.7 threshold
        # distance 0.5 → similarity 0.5  ✗ fails  0.7 threshold
        # distance 0.1 → similarity 0.9  ✓ passes
        "distances": [[0.2, 0.5, 0.1]],
        "metadatas": [
            [
                {"session_id": "s1", "type": "decision", "timestamp": ""},
                {"session_id": "s2", "type": "narrative", "timestamp": ""},
                {"session_id": "s3", "type": "decision", "timestamp": ""},
            ]
        ],
    }
    results = _parse_results(raw, min_score=0.7)
    assert len(results) == 2
    assert results[0].text == "doc C"   # score 0.9, sorted first
    assert results[1].text == "doc A"   # score 0.8


def test_parse_results_sorted_by_score():
    """Results should come back highest score first."""
    raw = {
        "documents": [["low", "high", "mid"]],
        "distances": [[0.4, 0.1, 0.25]],
        "metadatas": [[
            {"session_id": "s1", "type": "n", "timestamp": ""},
            {"session_id": "s2", "type": "n", "timestamp": ""},
            {"session_id": "s3", "type": "n", "timestamp": ""},
        ]],
    }
    results = _parse_results(raw, min_score=0.0)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


# ── Integration tests (use real ChromaDB + fake embeddings) ──────────────────

@pytest.mark.asyncio
async def test_store_and_retrieve_session(
    tmp_memory_dir, mock_settings, mock_embed
):
    """Stored session chunks should be retrievable by semantic query."""
    mem = SemanticMemory(mock_settings)
    if not mem.available:
        pytest.skip("chromadb not installed")

    # Create a session with auth-related decisions
    session = Session(session_id="test-001")
    session.summary = SessionSummary(
        narrative="Implemented JWT authentication middleware.",
        decisions=[
            Decision(
                decision="Used RS256 for JWT signing",
                reason="Asymmetric keys allow verification without the private key",
                alternatives_rejected=["HS256 — shared secret is riskier"],
            )
        ],
        current_state="Auth middleware complete.",
        next_steps=["Write integration tests for the JWT flow"],
    )

    stored = await mem.store_session_summary(session)
    assert stored > 0

    # Query with auth-related terms — should retrieve the session
    results = await mem.query_sessions("JWT authentication problem", n=5, min_score=0.5)
    assert len(results) > 0

    # The top result should be from our session
    assert results[0].session_id == "test-001"

    # Query with completely unrelated terms — should get nothing
    unrelated = await mem.query_sessions("docker container networking", n=5, min_score=0.7)
    # Unrelated topic should not retrieve auth session
    assert all(r.session_id != "test-001" for r in unrelated)


@pytest.mark.asyncio
async def test_upsert_is_idempotent(tmp_memory_dir, mock_settings, mock_embed):
    """Storing the same session twice should not create duplicates."""
    mem = SemanticMemory(mock_settings)
    if not mem.available:
        pytest.skip("chromadb not installed")

    session = Session(session_id="test-002")
    session.summary = SessionSummary(
        narrative="Fixed async deadlock in the event loop."
    )

    await mem.store_session_summary(session)
    count_after_first = mem.stats()["sessions"]

    await mem.store_session_summary(session)   # same session again
    count_after_second = mem.stats()["sessions"]

    assert count_after_first == count_after_second, (
        "Upsert should not create duplicate entries"
    )


@pytest.mark.asyncio
async def test_observations_stored_and_retrieved(
    tmp_memory_dir, mock_settings, mock_embed
):
    """Tool results stored as observations should be retrievable."""
    mem = SemanticMemory(mock_settings)
    if not mem.available:
        pytest.skip("chromadb not installed")

    # Short observations should be silently ignored
    await mem.store_observation("OK")
    assert mem.stats()["observations"] == 0

    # Long auth-related observation should be stored
    long_text = (
        "JWT token validation failed for user user@example.com. "
        "The token was signed with RS256 but the public key in the "
        "keystore had been rotated 3 hours ago. Updating the key "
        "reference in auth_middleware.py fixed the issue. " * 3
    )
    await mem.store_observation(long_text, metadata={"tool": "grep"})
    assert mem.stats()["observations"] == 1

    results = await mem.query_observations("JWT key rotation auth", n=3)
    assert len(results) > 0
    assert "JWT" in results[0].text or "token" in results[0].text.lower()
```

The most important test pattern here is the **fake embedder**. Instead of calling a real embedding API (expensive, slow, requires API key in CI), you create a deterministic fake that maps text to predictable vectors. Auth-related text gets a vector in dimensions 0-99. Async-related text gets a vector in dimensions 100-199. Then you can assert that an auth-related query retrieves auth-related stored chunks — not because the math is correct, but because the fake makes the math predictable.

This is the right way to test semantic retrieval: define the expected *behaviour* (relevant content comes back, irrelevant content doesn't), and create a fake that makes that behaviour testable without external dependencies.

---

## Phase 12 — The `/memory` REPL Command

Add a command so users can inspect and search memory interactively:

```python
# In src/polycode/ui/repl.py (additions to _handle_command())

elif cmd == "/memory":
    from polycode.memory.semantic_memory import get_instance as get_mem
    mem = get_mem()
    if mem is None or not mem.available:
        print("[memory] Semantic memory not available. Install chromadb.")
        return

    stats = mem.stats()
    print(f"[memory] {stats['sessions']} session chunks, "
          f"{stats['observations']} observations indexed")
    print()

    # If a search query was provided: /memory <query>
    if args:
        query = " ".join(args)
        import asyncio
        results = asyncio.run(mem.query_sessions(query, n=5))
        if not results:
            print(f"[memory] No relevant sessions found for: {query!r}")
        else:
            for i, chunk in enumerate(results, 1):
                print(f"--- Result {i} ---")
                print(chunk.format())
                print()
    else:
        print("Usage: /memory <search query>")
        print("Example: /memory 'async deadlock fix'")
```

Now users can type `/memory JWT authentication` to see what past sessions are relevant before the agent even starts working.

---

## Phase 13 — Putting It All Together

Here's the complete picture of how information flows through the semantic memory system in a typical session:

```
SESSION N (historical, already indexed)
  ↓
  SessionSummary written to .polycode/sessions/abc123.json
  ↓
  store_session_summary() called → chunks embedded → written to ChromaDB
  ↓
  (Session ends. ChromaDB persists to .polycode/memory/chroma/)

─────────────────────────────────────────────────────────

SESSION N+1 (new session starting now)
  ↓
  User types: "I want to fix the JWT key rotation bug"
  ↓
  _build_context_prefix() queries ChromaDB with user message
  ↓
  Returns: session abc123 chunk — "JWT token validation failed, RS256 key rotated"
  ↓
  Injected into system prompt as "## Relevant past sessions"
  ↓
  Orchestrator's ReAct loop starts with that context already present
  ↓
  Agent reads src/auth_middleware.py (tool result → store_observation())
  ↓
  Agent finds the bug, applies fix
  ↓
  Session ends → full_summarise() → store_session_summary() → ChromaDB updated
```

Every session enriches the memory. Every session benefits from all previous sessions. The more polycode is used, the smarter its long-term recall becomes — not because the model is retrained, but because the retrieval system keeps getting richer.

---

## Phase 14 — Costs and Sizing

At this point, you're probably wondering: does embedding everything cost money?

With `text-embedding-3-small` at $0.02/1M tokens:

| Content | Average size | Embedding cost |
|---|---|---|
| Session narrative (200 words) | ~300 tokens | $0.000006 |
| One decision chunk (30 words) | ~45 tokens | $0.0000009 |
| Full session (10 chunks) | ~800 tokens total | $0.000016 |
| Tool result (1K chars) | ~250 tokens | $0.000005 |
| 1 month of sessions (100 sessions) | ~80K tokens | $0.0016 |

Embedding costs are essentially negligible. The $12/day API spend from Part 11 won't be meaningfully affected by adding semantic memory. Even if you're embedding 10,000 tool results a day, the embedding cost is less than one cent.

Storage is also negligible. A 1536-dimensional float32 vector is 6KB. 100,000 vectors is 600MB — fits on any laptop, queries in milliseconds.

The only cost to watch is **embedding latency**: each embed call takes 100-300ms. For storing observations mid-session, this should be a background `asyncio.create_task()` call, not something that blocks the main ReAct loop. Retrieval at session start (2-3 queries to ChromaDB) is ~300-900ms total — acceptable for session startup.

---

## Phase 15 — What You've Built

You started this part with a memory system that only knew about the current session and the most recent completed session.

You now have:

- **Semantic storage**: every session summary is chunked and indexed as embeddings in ChromaDB
- **Tool result indexing**: significant tool results are stored as observations, searchable later
- **Proactive retrieval**: at session start, the top-3 most relevant past events are automatically injected
- **`semantic_search` tool**: the agent can search its own memory mid-conversation, by meaning not by keyword
- **Hybrid search**: vector results re-ranked with keyword signal via Reciprocal Rank Fusion
- **Graceful degradation**: `chromadb` is optional; nothing breaks if it's not installed
- **Production path**: schema and query patterns for pgvector when you need SQL-grade durability

The mental model shift this part gave you: **retrieval as a first-class design concern**. It's not enough to store information — you have to think about how to chunk it (at the granularity you want to retrieve), how to score relevance (cosine similarity with a threshold), and how to combine signals (hybrid search for precision). These are the same questions every production RAG system answers.

The patterns here — chunk-and-embed, threshold filtering, Reciprocal Rank Fusion, fake embedders in tests — apply directly to any retrieval system you build, whether it's over code, documentation, support tickets, or legal contracts. The architecture is the same. Only the content changes.

---

## Exercises

**Exercise 1**: The current `store_observation` is called with full tool results, including file contents up to 20K characters. Write a `chunk_text(text: str, max_chunk_size: int = 500, overlap: int = 50) -> list[str]` function that splits long texts into overlapping chunks. Modify `store_observation` to store each chunk separately. Why does overlap help retrieval at chunk boundaries?

**Exercise 2**: Add a `/memory forget <session_id>` command that deletes all ChromaDB chunks associated with a given session ID. ChromaDB's collection has a `.delete(where={"session_id": "..."})` method. Make sure it also keeps the `.json` file on disk — forgetting from vector memory doesn't mean losing the session record.

**Exercise 3**: The `_build_context_prefix` function queries only session summaries. Extend it to also query observations, but cap the total injected context at 1000 tokens (estimate: 1 token ≈ 4 chars). How do you decide which results to include when both collections return hits?

**Exercise 4**: Write a `RetrievalEvaluator` class with a method `evaluate(queries: list[dict]) -> dict` where each query dict has `"query"` and `"expected_session_id"`. It should report precision@1 (did the top result match the expected session?), precision@3, and recall@5. This is the foundation of an offline eval harness for your retrieval system.

**Exercise 5**: The current implementation embeds one query at a time during retrieval. If three tools call `semantic_search` in parallel (via `dispatch_parallel`), you'll make three separate embedding API calls. Implement a `BatchEmbedder` class with a 50ms collection window: calls that arrive within 50ms are batched into a single API call. Use `asyncio.Queue` and a background task.

---

*Next: **Part 16 — Evaluation at Scale** — building an eval harness, running LLM-as-judge pipelines, detecting regressions across model versions, and wiring nightly eval runs into CI so you always know which model is performing best on your actual tasks.*
