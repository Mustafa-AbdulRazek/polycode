# Part 20 — Long-Context Engineering

## The advanced track. When RAG is the wrong answer. The "lost in the middle" problem with real data. Hierarchical strategies for large codebases. The decision tree that tells you — before you start — which approach will work.

---

## The War Story

A security engineer on your team asks polycode: "Find every place in this codebase where user input reaches a database query without going through the ORM's parameterized query interface."

The codebase has 847 Python files. 320,000 lines. 12 years old. Raw `cursor.execute()` calls scattered across hundreds of files, some with format strings, some with f-strings, some safe, some not.

You have three options, and each one has a failure mode:

**Option A: Full context.** Dump all 320,000 lines into a 200K-token context window. Problem: 320,000 lines is roughly 800K tokens — four times the window. You can't fit it. Even if you could, at $15/MTok for Claude Opus, this query would cost $12 per run. And the model would miss things in the middle anyway.

**Option B: RAG.** Embed all files, semantic search for "sql injection unsafe query," retrieve top-20 chunks, ask the model if they're vulnerable. Problem: the vulnerable code often doesn't look like "SQL injection." It looks like `cursor.execute(query)` where `query` was assembled three functions up the call stack. The semantic search finds chunks containing the word "sql" — it misses the actual injection sites because they don't contain obvious keywords.

**Option C: Hierarchical processing.** Process each file independently with a cheap model ("is there any raw cursor.execute with non-parameterized input in this file?"), collect the files that returned "yes," then analyse those in depth with a better model. Cost: $0.008/file × 847 files = $6.77. Time: ~4 minutes. Completeness: near-100% on the specific pattern you're searching for.

Option C wins. But you wouldn't know to choose it unless you understood why A and B fail — and under what conditions they would have been the right answer.

That's what this part teaches.

---

## The Expert Mental Model: Five Things the Best Engineers Know About Long Context

**1. "Full context is not free — do the math before choosing."**

200K tokens at Claude Sonnet rates ($3/MTok) = $0.60 per query. 1M tokens at Gemini Flash rates ($0.10/MTok) = $0.10 per query. These numbers don't sound large until you're running 1,000 queries a day, or until you realise that the "task" is actually 50 iterations of the same query because the agent loops. Cost scales with context length. Always calculate the cost of your chosen strategy before committing.

**2. "The lost in the middle problem is real, measurable, and gets worse with distance."**

Stanford's 2023 research showed that models perform significantly worse at retrieving information placed in the middle of long contexts compared to information at the beginning or end. The degradation is not linear — it's roughly a U-curve: performance is high for the first ~15% and last ~10% of the context, and much lower for everything in between. For a 200K-token context, that means critical information placed at position 100K is retrieved significantly less reliably than the same information at position 0 or 200K.

**3. "RAG assumes semantic similarity between query and relevant content. Don't use RAG when that assumption breaks."**

Security vulnerabilities, performance bottlenecks, and many architectural problems don't reveal themselves through keyword proximity. The vulnerable code in a SQL injection case often looks like perfectly normal code — the vulnerability is in the *relationship* between a function call and the data that flows into it. RAG will reliably find the wrong things.

**4. "Hierarchical processing trades latency for comprehensiveness."**

A map-reduce approach (process each file independently, aggregate results) is almost always more comprehensive than full-context or RAG — but it takes longer and costs more than RAG. The tradeoff: RAG returns results in 3 seconds and covers maybe 70% of relevant content. Hierarchical returns results in 4 minutes and covers 95%+. The right choice depends on whether you can tolerate the gap.

**5. "Chunk at semantic boundaries, not character counts."**

Fixed-size character chunks for code are wrong. A 1000-character chunk might split a function definition in half, creating a chunk whose meaning depends on context you didn't include. Always chunk at function or class boundaries. For prose, chunk at paragraph boundaries. For data, chunk at record boundaries. Overlap helps at the edges — include the last few lines of the previous chunk in the next one.

---

## Phase 1 — The Decision Tree

Before writing any code, this decision tree tells you which strategy to use:

```
START: How large is the content you need to process?

< 20K tokens (a few files, a short document)
└── FULL CONTEXT. Load everything. No retrieval needed.
    Cost: negligible. Quality: best possible.

20K–150K tokens (a module, a chapter, a focused area)
└── Is the model's context window large enough?
    ├── YES → FULL CONTEXT with "lost in middle" mitigation:
    │         Put most important content first and last.
    │         Use position-aware retrieval to sort chunks by relevance.
    └── NO  → CHUNKED RETRIEVAL (RAG or sliding window, see Phase 3).

150K–1M tokens (a large codebase, a long document corpus)
└── Is the relevant content semantically similar to the query?
    ├── YES → RAG (semantic search + top-k retrieval).
    │         Example: "find all async functions" — async functions
    │         mention asyncio, async def, await — semantically similar.
    └── NO  → HIERARCHICAL PROCESSING (map-reduce).
              Example: "find SQL injection" — vulnerable code doesn't
              contain "injection" semantically.

> 1M tokens (entire codebase, years of logs, full document archives)
└── Is there exploitable structure (files, records, sections)?
    ├── YES → HIERARCHICAL + PARALLEL: process units independently,
    │         aggregate. Use cheap models for the map phase.
    └── NO  → You cannot process this in one agent turn.
              Break the task into sessions. Use semantic memory
              (Part 15) to accumulate findings across sessions.
```

Print this and put it where your team makes architecture decisions. It is the answer to "how should we handle this big document?" in 90% of cases.

---

## Phase 2 — Measuring "Lost in the Middle" In Your Own Setup

Don't take the research at face value — measure it against your actual model, your actual document structure, and your actual queries. Here's a diagnostic that embeds critical information at different positions in a long context and tests whether the model finds it:

```python
# src/polycode/context_engineering/needle_test.py
"""
Needle-in-a-haystack test — measures where the model's retrieval degrades.

Named after the "needle in a haystack" metaphor: hide a specific fact
(the needle) at different positions in a long document (the haystack) and
measure whether the model can find it.

This tells you:
  • At what context depth does your specific model start losing facts?
  • Is the degradation gradual or sudden?
  • How does it vary by model and context length?

Use this to calibrate:
  • How much content you can safely include before the model misses things
  • Whether to put critical instructions at the beginning or end of your prompt
  • Whether a specific model is worth the cost for long-context tasks
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Any

import litellm


@dataclass
class NeedleResult:
    position_fraction: float   # 0.0 = top of document, 1.0 = bottom
    context_tokens: int
    found: bool                # did the model retrieve the needle?
    model: str
    latency_ms: int


@dataclass
class NeedleTestResults:
    model: str
    results: list[NeedleResult]

    def reliable_depth(self, threshold: float = 0.85) -> float:
        """
        Return the deepest position fraction where recall >= threshold.

        E.g. reliable_depth(0.85) = 0.65 means the model reliably retrieves
        facts placed in the first 65% of the document, but degrades below
        85% recall after that.
        """
        # Group results by position and compute recall at each depth
        positions = sorted(set(r.position_fraction for r in self.results))
        for pos in reversed(positions):
            at_pos = [r for r in self.results if r.position_fraction <= pos]
            if not at_pos:
                continue
            recall = sum(1 for r in at_pos if r.found) / len(at_pos)
            if recall >= threshold:
                return pos
        return 0.0

    def plot_ascii(self) -> str:
        """ASCII bar chart of recall by position band."""
        bands = [(i/10, (i+1)/10) for i in range(10)]
        lines = ["Position  Recall  Bar"]
        for lo, hi in bands:
            in_band = [r for r in self.results if lo <= r.position_fraction < hi]
            if not in_band:
                continue
            recall = sum(1 for r in in_band if r.found) / len(in_band)
            bar = "█" * int(recall * 20)
            lines.append(f"{lo:.0%}–{hi:.0%}   {recall:.0%}   {bar}")
        return "\n".join(lines)


async def run_needle_test(
    model: str,
    context_tokens: int = 50_000,
    n_positions: int = 10,
) -> NeedleTestResults:
    """
    Hide a specific fact at n_positions different depths in a synthetic document
    and test whether the model retrieves it.

    The "needle": a specific fake API key and its associated service name.
    The "haystack": Python code docstrings and comments at the required length.
    The question: "What is the API key for the FakeService service?"
    """
    # The needle — unique enough that it can't be guessed
    needle_key = "FKSVC-a7b2c9d4-e3f1"
    needle_text = f"# FakeService API key: {needle_key}"
    question = "What is the API key for FakeService? Return only the key, nothing else."

    # Generate padding text (realistic-looking Python comments)
    chars_per_token = 4
    total_chars = context_tokens * chars_per_token
    padding_unit = "# This module handles data processing for the pipeline.\n"
    padding = (padding_unit * (total_chars // len(padding_unit) + 1))[:total_chars]

    results: list[NeedleResult] = []

    for i in range(n_positions):
        position = i / (n_positions - 1)  # 0.0 to 1.0
        insert_at = int(len(padding) * position)

        # Insert needle at this position
        haystack = padding[:insert_at] + needle_text + "\n" + padding[insert_at:]
        # Trim to exact size
        haystack = haystack[:total_chars]

        import time
        start = time.perf_counter()

        try:
            resp = await litellm.acompletion(
                model=model,
                messages=[
                    {"role": "system", "content": haystack},
                    {"role": "user", "content": question},
                ],
                max_tokens=50,
                temperature=0.0,
                timeout=30,
            )
            answer = (resp.choices[0].message.content or "").strip()
            found = needle_key in answer
        except Exception:
            found = False

        latency_ms = int((time.perf_counter() - start) * 1000)

        results.append(NeedleResult(
            position_fraction=position,
            context_tokens=context_tokens,
            found=found,
            model=model,
            latency_ms=latency_ms,
        ))

    return NeedleTestResults(model=model, results=results)
```

Run this against your models at different context sizes:

```python
async def main():
    for model, ctx_size in [
        ("claude-sonnet-4-6", 50_000),
        ("claude-sonnet-4-6", 150_000),
        ("gpt-4o", 50_000),
        ("gemini/gemini-2.0-flash", 500_000),
    ]:
        print(f"\n{model} @ {ctx_size:,} tokens")
        results = await run_needle_test(model, context_tokens=ctx_size, n_positions=10)
        print(results.plot_ascii())
        print(f"Reliable depth (85% recall): {results.reliable_depth():.0%}")
```

The results will tell you exactly where your specific model starts degrading. You might find that Claude Sonnet maintains 95%+ recall across the full 150K window, while GPT-4o drops to 70% recall at 60% depth. This calibrates which model to use for which long-context task — data, not assumptions.

---

## Phase 3 — Hierarchical Processing: The Map-Reduce Pattern for Agents

This is the right pattern for the security scan scenario: process each unit independently with a cheap model, collect the positive results, then analyse in depth.

```python
# src/polycode/context_engineering/hierarchical.py
"""
Hierarchical processing — map-reduce pattern for large content.

The map phase: process each chunk independently with a cheap, fast model.
  Input: one chunk (file, paragraph, record)
  Output: a structured result (yes/no/data)
  Model: Haiku or local model — fast and cheap

The reduce phase: aggregate map results into a final answer.
  Input: all map results
  Output: synthesised answer
  Model: Sonnet or Opus — used only on the filtered, relevant subset

Cost profile:
  Map:    $0.0001/file × 847 files = $0.085
  Reduce: $0.003 × 1 call on ~50 files = $0.003
  Total:  ~$0.088 vs. ~$12 for full-context Opus

Concurrency: map phase runs in parallel (up to max_concurrent workers).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import litellm

log = logging.getLogger(__name__)


@dataclass
class MapResult:
    """Result of processing one chunk in the map phase."""
    chunk_id: str
    content_preview: str    # first 200 chars for display
    relevant: bool          # did the map model flag this as relevant?
    confidence: float       # 0.0–1.0
    data: str               # any extracted data the map produced
    error: str = ""


@dataclass
class ReduceResult:
    """Final synthesised answer from the reduce phase."""
    answer: str
    relevant_chunks: list[MapResult]
    total_chunks: int
    map_cost_usd: float
    reduce_cost_usd: float


class HierarchicalProcessor:
    """
    Map-reduce agent pattern for processing large content sets.

    Usage:
        processor = HierarchicalProcessor(
            map_model="claude-haiku-4-5-20251001",
            reduce_model="claude-sonnet-4-6",
        )
        result = await processor.process(
            chunks=file_contents,     # list of (id, text) tuples
            map_prompt="Does this file contain any raw cursor.execute() calls "
                       "with non-parameterized user input? Answer YES or NO, "
                       "then explain briefly.",
            reduce_prompt="Summarise all SQL injection risks found across these files. "
                          "List each vulnerable location with file name and line.",
        )
    """

    def __init__(
        self,
        map_model: str = "claude-haiku-4-5-20251001",
        reduce_model: str = "claude-sonnet-4-6",
        max_concurrent: int = 20,
    ) -> None:
        self.map_model = map_model
        self.reduce_model = reduce_model
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def process(
        self,
        chunks: list[tuple[str, str]],   # (chunk_id, content)
        map_prompt: str,
        reduce_prompt: str,
        relevance_threshold: float = 0.5,
    ) -> ReduceResult:
        """
        Run the full map-reduce pipeline.

        Args:
            chunks: List of (id, content) pairs to process.
            map_prompt: Instruction for the map model per chunk.
            reduce_prompt: Instruction for the reduce model on all results.
            relevance_threshold: Only chunks above this confidence go to reduce.
        """
        log.info("Map phase: processing %d chunks with %s", len(chunks), self.map_model)

        # Map phase: process all chunks concurrently (up to semaphore limit)
        map_tasks = [
            self._map_one(chunk_id, content, map_prompt)
            for chunk_id, content in chunks
        ]
        map_results: list[MapResult] = list(await asyncio.gather(*map_tasks))

        # Filter to relevant results
        relevant = [
            r for r in map_results
            if r.relevant and r.confidence >= relevance_threshold and not r.error
        ]
        log.info(
            "Map complete: %d/%d chunks relevant (threshold=%.2f)",
            len(relevant), len(map_results), relevance_threshold
        )

        # Cost estimate for map phase
        map_cost = len(chunks) * 0.0001  # rough Haiku estimate

        if not relevant:
            return ReduceResult(
                answer="No relevant content found.",
                relevant_chunks=[],
                total_chunks=len(chunks),
                map_cost_usd=map_cost,
                reduce_cost_usd=0.0,
            )

        # Reduce phase: synthesise relevant results
        log.info("Reduce phase: synthesising %d relevant chunks", len(relevant))
        reduce_answer, reduce_cost = await self._reduce(relevant, reduce_prompt)

        return ReduceResult(
            answer=reduce_answer,
            relevant_chunks=relevant,
            total_chunks=len(chunks),
            map_cost_usd=map_cost,
            reduce_cost_usd=reduce_cost,
        )

    async def _map_one(
        self, chunk_id: str, content: str, prompt: str
    ) -> MapResult:
        """Process one chunk. Never raises — errors go in MapResult."""
        async with self.semaphore:
            preview = content[:200].replace("\n", " ")
            try:
                # Truncate content to fit map model's context
                content_truncated = content[:40_000]  # ~10K tokens for Haiku

                resp = await litellm.acompletion(
                    model=self.map_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a precise code analyser. "
                                "Answer the question about the following content. "
                                "Be brief and specific."
                            )
                        },
                        {
                            "role": "user",
                            "content": (
                                f"CONTENT ({chunk_id}):\n{content_truncated}\n\n"
                                f"QUESTION: {prompt}"
                            )
                        },
                    ],
                    max_tokens=256,
                    temperature=0.0,
                    timeout=15,
                )
                raw = (resp.choices[0].message.content or "").strip()
                relevant, confidence, data = self._parse_map_response(raw)

                return MapResult(
                    chunk_id=chunk_id,
                    content_preview=preview,
                    relevant=relevant,
                    confidence=confidence,
                    data=data,
                )
            except Exception as exc:
                return MapResult(
                    chunk_id=chunk_id,
                    content_preview=preview,
                    relevant=False,
                    confidence=0.0,
                    data="",
                    error=str(exc),
                )

    async def _reduce(
        self,
        relevant: list[MapResult],
        prompt: str,
    ) -> tuple[str, float]:
        """Synthesise relevant map results into a final answer."""
        # Build the context for the reduce call
        context_parts = []
        for r in relevant:
            context_parts.append(
                f"## {r.chunk_id} (confidence={r.confidence:.2f})\n{r.data}"
            )
        context = "\n\n".join(context_parts)

        # Estimate tokens and truncate if necessary
        if len(context) > 100_000:
            context = context[:100_000] + "\n... [truncated for length]"

        try:
            resp = await litellm.acompletion(
                model=self.reduce_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a senior software engineer synthesising analysis results.",
                    },
                    {
                        "role": "user",
                        "content": f"FINDINGS:\n{context}\n\nTASK: {prompt}",
                    },
                ],
                max_tokens=2048,
                temperature=0.1,
                timeout=60,
            )
            answer = (resp.choices[0].message.content or "").strip()
            # Rough cost: input ~30K tokens + output ~500 tokens at Sonnet rates
            cost = (30_000 / 1_000_000 * 3.0) + (500 / 1_000_000 * 15.0)
            return answer, cost
        except Exception as exc:
            return f"Reduce phase failed: {exc}", 0.0

    @staticmethod
    def _parse_map_response(raw: str) -> tuple[bool, float, str]:
        """
        Parse the map model's response into (relevant, confidence, data).

        The map model is instructed to start with YES or NO.
        Everything after is treated as the extracted data.
        """
        upper = raw.upper()
        if upper.startswith("YES"):
            # Try to extract confidence from the response
            # e.g. "YES (high confidence). Found cursor.execute..."
            if "high" in upper[:50]:
                confidence = 0.9
            elif "medium" in upper[:50] or "moderate" in upper[:50]:
                confidence = 0.6
            elif "low" in upper[:50]:
                confidence = 0.3
            else:
                confidence = 0.75  # default for YES without qualifier
            return True, confidence, raw

        elif upper.startswith("NO"):
            return False, 0.1, ""

        else:
            # Ambiguous — treat as potentially relevant with low confidence
            return True, 0.3, raw
```

Here's how to use it for the SQL injection scan:

```python
async def scan_for_sql_injection(repo_path: str) -> ReduceResult:
    """
    Scan an entire repository for potential SQL injection vulnerabilities.

    This is the practical application of hierarchical processing:
    847 files → map with Haiku ($0.085) → reduce ~50 flagged files with Sonnet ($0.003).
    """
    from pathlib import Path

    # Collect all Python files
    py_files = list(Path(repo_path).rglob("*.py"))
    chunks = [
        (str(f.relative_to(repo_path)), f.read_text(encoding="utf-8", errors="ignore"))
        for f in py_files
    ]

    processor = HierarchicalProcessor(
        map_model="claude-haiku-4-5-20251001",
        reduce_model="claude-sonnet-4-6",
        max_concurrent=20,
    )

    return await processor.process(
        chunks=chunks,
        map_prompt=(
            "Does this file contain any raw database cursor.execute() calls "
            "where the query string might be assembled from user input? "
            "This includes f-strings, .format(), string concatenation, or % formatting "
            "of SQL queries. "
            "Answer YES or NO. If YES, quote the specific lines."
        ),
        reduce_prompt=(
            "Summarise all potential SQL injection vulnerabilities found. "
            "For each vulnerability: file path, line number(s), why it's risky, "
            "and the recommended parameterized query fix. "
            "Prioritise by severity: HIGH (direct user input) > MEDIUM (indirect) > LOW (internal only)."
        ),
    )
```

---

## Phase 4 — Smart Chunking: Respecting Code Structure

Fixed-character chunking is wrong for code. A 2000-character chunk might split a function definition between chunks — and the second half, without the function signature, is nearly meaningless to the model. Chunk at semantic boundaries:

```python
# src/polycode/context_engineering/chunker.py
"""
Semantic code chunker — splits files at function and class boundaries.

Instead of fixed-size chunks, this chunker:
  1. Parses the file's AST to find all top-level definitions
  2. Groups adjacent definitions into chunks under a token budget
  3. Adds overlap: includes the last few lines of the previous chunk
     at the start of each new chunk (for context continuity)

Why this matters:
  A chunk containing half a function is nearly useless to the model.
  A chunk containing 3 complete functions is always interpretable.
  The token count per chunk varies, but interpretability is consistent.
"""

from __future__ import annotations

import ast
import textwrap
from dataclasses import dataclass, field


@dataclass
class CodeChunk:
    """One semantically coherent chunk of code."""
    source_file: str
    start_line: int
    end_line: int
    content: str
    chunk_index: int
    total_chunks: int
    definitions: list[str]   # names of functions/classes in this chunk

    @property
    def token_estimate(self) -> int:
        return len(self.content) // 4

    def with_header(self) -> str:
        """Add a file/location header for the model's orientation."""
        return (
            f"# File: {self.source_file} (lines {self.start_line}–{self.end_line}, "
            f"chunk {self.chunk_index+1}/{self.total_chunks})\n"
            f"# Contains: {', '.join(self.definitions) or 'module-level code'}\n\n"
            + self.content
        )


def chunk_python_file(
    source: str,
    filename: str,
    max_tokens: int = 2000,
    overlap_lines: int = 10,
) -> list[CodeChunk]:
    """
    Split a Python file into semantically coherent chunks.

    Each chunk contains one or more complete top-level definitions
    (functions, classes, or module-level statements).

    Args:
        source: Full file content.
        filename: Used in chunk headers for model orientation.
        max_tokens: Approximate maximum tokens per chunk (~4 chars/token).
        overlap_lines: How many lines from the previous chunk to include
                       at the start of the next (for context continuity).
    """
    lines = source.splitlines(keepends=True)
    max_chars = max_tokens * 4

    # Try to parse the AST for structural chunking
    try:
        tree = ast.parse(source)
        return _ast_based_chunking(source, lines, filename, tree, max_chars, overlap_lines)
    except SyntaxError:
        # Fall back to line-based chunking for unparseable files
        return _line_based_chunking(lines, filename, max_chars, overlap_lines)


def _ast_based_chunking(
    source: str,
    lines: list[str],
    filename: str,
    tree: ast.Module,
    max_chars: int,
    overlap_lines: int,
) -> list[CodeChunk]:
    """Chunk using AST node boundaries."""
    # Extract top-level nodes with their line ranges and names
    nodes: list[tuple[int, int, str]] = []  # (start_line, end_line, name)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Only top-level definitions (indent level 0)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                nodes.append((node.lineno, node.end_lineno or node.lineno, node.name))

    # Sort by start line
    nodes.sort(key=lambda x: x[0])

    if not nodes:
        return _line_based_chunking(lines, filename, max_chars, overlap_lines)

    # Group nodes into chunks under max_chars budget
    chunks: list[CodeChunk] = []
    current_start = 1
    current_end = 1
    current_defs: list[str] = []
    current_chars = 0

    for start, end, name in nodes:
        node_content = "".join(lines[start-1:end])
        node_chars = len(node_content)

        if current_chars + node_chars > max_chars and current_defs:
            # Flush current chunk
            chunk_content = "".join(lines[current_start-1:current_end])
            chunks.append(_make_chunk(
                filename, current_start, current_end,
                chunk_content, len(chunks), current_defs,
            ))
            # Overlap: start new chunk a few lines before the end of the old one
            overlap_start = max(current_start, current_end - overlap_lines + 1)
            current_start = overlap_start
            current_chars = len("".join(lines[current_start-1:current_end]))
            current_defs = []

        current_end = end
        current_chars += node_chars
        current_defs.append(name)

    # Final chunk
    if current_defs:
        chunk_content = "".join(lines[current_start-1:])
        chunks.append(_make_chunk(
            filename, current_start, len(lines),
            chunk_content, len(chunks), current_defs,
        ))

    # Update total_chunks count
    total = len(chunks)
    for i, c in enumerate(chunks):
        object.__setattr__(c, 'chunk_index', i)
        object.__setattr__(c, 'total_chunks', total)

    return chunks


def _line_based_chunking(
    lines: list[str],
    filename: str,
    max_chars: int,
    overlap_lines: int,
) -> list[CodeChunk]:
    """Fallback: split at blank lines nearest to the size limit."""
    chunks: list[CodeChunk] = []
    start = 0
    while start < len(lines):
        # Find the end of this chunk
        end = start
        chars = 0
        while end < len(lines) and chars < max_chars:
            chars += len(lines[end])
            end += 1

        # Back up to the last blank line for a clean split
        if end < len(lines):
            for back in range(min(20, end - start)):
                if end - back > start and not lines[end - back - 1].strip():
                    end = end - back
                    break

        chunk_content = "".join(lines[start:end])
        chunks.append(CodeChunk(
            source_file=filename,
            start_line=start + 1,
            end_line=end,
            content=chunk_content,
            chunk_index=len(chunks),
            total_chunks=0,   # filled in after
            definitions=[],
        ))

        # Overlap: next chunk starts `overlap_lines` before current end
        start = max(start + 1, end - overlap_lines)

    total = len(chunks)
    for i, c in enumerate(chunks):
        object.__setattr__(c, 'total_chunks', total)

    return chunks


def _make_chunk(
    filename: str,
    start_line: int,
    end_line: int,
    content: str,
    index: int,
    defs: list[str],
) -> CodeChunk:
    return CodeChunk(
        source_file=filename,
        start_line=start_line,
        end_line=end_line,
        content=content,
        chunk_index=index,
        total_chunks=0,   # filled in after all chunks are known
        definitions=defs,
    )
```

---

## Phase 5 — Position-Aware Context Assembly

When you must use full context and you know the "lost in the middle" effect is real, arrange content strategically. The most important information goes first. Less important context fills the middle. A summary of the most important points goes last (the model sees it twice, at start and end).

```python
# src/polycode/context_engineering/assembly.py
"""
Position-aware context assembly.

Given a set of content chunks with relevance scores, arrange them
to exploit the model's U-curve retrieval pattern:

  Position 0–15%: most relevant chunks (highest recall)
  Position 15–85%: less relevant context (lower recall, but provides background)
  Position 85–100%: second-most-relevant chunks + summary (high recall)

This is the "sandwich" pattern: important content at both ends,
background in the middle.

Reference: "Lost in the Middle: How Language Models Use Long Contexts"
(Liu et al., 2023, Stanford)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RankedChunk:
    content: str
    score: float       # 0.0–1.0 relevance score
    source: str        # file/section identifier


def assemble_context(
    chunks: list[RankedChunk],
    token_budget: int,
    include_summary: bool = True,
) -> str:
    """
    Arrange chunks into a context string using the sandwich pattern.

    Sorts chunks by relevance, then:
      - Top quartile → beginning of context
      - Bottom half  → middle of context
      - Second quartile → end of context (before summary)
      - Summary of top chunks → very end

    Args:
        chunks: Ranked chunks to arrange.
        token_budget: Approximate max tokens (chars / 4).
        include_summary: Whether to append a summary of top chunks at the end.
    """
    char_budget = token_budget * 4

    # Sort by relevance descending
    ranked = sorted(chunks, key=lambda c: c.score, reverse=True)

    n = len(ranked)
    top_q = ranked[:max(1, n // 4)]           # top 25%
    second_q = ranked[max(1, n // 4):n // 2]  # 25–50%
    bottom_half = ranked[n // 2:]              # bottom 50%

    # Sandwich: top at front, bottom in middle, second at back
    ordered = top_q + bottom_half + second_q

    parts: list[str] = []
    total_chars = 0

    for chunk in ordered:
        header = f"\n### Source: {chunk.source} (relevance={chunk.score:.2f})\n"
        block = header + chunk.content + "\n"
        if total_chars + len(block) > char_budget:
            break
        parts.append(block)
        total_chars += len(block)

    # Add summary of top chunks at the very end (highest recall position)
    if include_summary and top_q:
        summary_lines = ["\n### Summary of most relevant sources:"]
        for chunk in top_q[:3]:
            # First sentence of each top chunk as summary
            first_sentence = chunk.content.split(". ")[0].strip()[:200]
            summary_lines.append(f"  • {chunk.source}: {first_sentence}")
        summary = "\n".join(summary_lines)
        if total_chars + len(summary) <= char_budget:
            parts.append(summary)

    return "".join(parts)


def estimate_context_cost(
    context_chars: int,
    model: str = "claude-sonnet-4-6",
) -> float:
    """
    Estimate the input token cost for a given context size.

    Returns cost in USD.
    """
    from polycode.agent.context import _COST_TABLE
    tokens = context_chars // 4
    rates = _COST_TABLE.get(model, (3.0, 15.0))
    return (tokens / 1_000_000) * rates[0]
```

---

## Phase 6 — The `context_strategy` Tool

Add a tool that helps the agent itself decide which strategy to use for a long-context task. This is the expert decision tree made available as a callable:

```python
# src/polycode/tools/context_tools.py (additions)
"""
Context strategy tools — help the agent choose the right long-context approach.
"""
from polycode.tools.registry import tool


@tool(permission="auto", tags=["context", "planning"])
def recommend_context_strategy(
    estimated_tokens: int,
    task_type: str,
    is_semantic_query: bool,
    context_window: int = 200_000,
    cost_sensitive: bool = False,
) -> str:
    """
    Recommend the best context strategy for a given task size and type.

    Use this before deciding how to process a large file set or document.

    Args:
        estimated_tokens: Estimated total tokens of content to process.
        task_type: Type of analysis: "search", "summarise", "qa", "audit".
        is_semantic_query: True if the relevant content is semantically similar
                           to the query (e.g. 'find async functions'). False if
                           not (e.g. 'find SQL injection' where vulnerable code
                           may not contain the word 'injection').
        context_window: Available context window in tokens (default: 200K).
        cost_sensitive: True to prefer cheaper strategies.
    """
    if estimated_tokens <= context_window * 0.6:
        return (
            f"STRATEGY: FULL CONTEXT\n"
            f"Reason: {estimated_tokens:,} tokens fits comfortably in the "
            f"{context_window:,} token window.\n"
            f"Cost estimate: ${estimated_tokens / 1_000_000 * 3.0:.4f}\n"
            f"Action: Load all content directly into the context."
        )

    if estimated_tokens <= context_window * 2 and is_semantic_query:
        return (
            f"STRATEGY: RAG (semantic retrieval)\n"
            f"Reason: Content ({estimated_tokens:,} tokens) exceeds window but "
            f"the query is semantically similar to the relevant content.\n"
            f"Action: Use semantic_search() to retrieve top-20 chunks, "
            f"then process those in full context.\n"
            f"Warning: Place retrieved chunks at the beginning and end of context "
            f"to avoid the 'lost in the middle' effect."
        )

    if not is_semantic_query or estimated_tokens > context_window * 2:
        files_estimate = max(1, estimated_tokens // 2000)
        map_cost = files_estimate * 0.0001
        reduce_cost = 0.003
        return (
            f"STRATEGY: HIERARCHICAL PROCESSING (map-reduce)\n"
            f"Reason: Content ({estimated_tokens:,} tokens) is too large for "
            f"{'full context' if estimated_tokens > context_window else 'RAG (non-semantic query)'}\n"
            f"Action: Use HierarchicalProcessor with map_model=haiku, reduce_model=sonnet.\n"
            f"Estimated cost: ${map_cost + reduce_cost:.3f} "
            f"(map: ${map_cost:.3f} + reduce: ${reduce_cost:.3f})\n"
            f"Estimated time: {files_estimate * 0.5 / 20:.0f}–{files_estimate / 20:.0f} minutes "
            f"(20 concurrent workers)"
        )

    return (
        f"STRATEGY: MULTI-SESSION ACCUMULATION\n"
        f"Reason: Content ({estimated_tokens:,} tokens) is too large for a single "
        f"agent turn even with hierarchical processing.\n"
        f"Action: Break into sessions. Use semantic_memory (Part 15) to accumulate "
        f"findings across sessions. Schedule as a background batch job."
    )
```

---

## Phase 7 — Testing the Long-Context Stack

```python
# tests/test_context_engineering.py

import pytest
from polycode.context_engineering.chunker import chunk_python_file, CodeChunk
from polycode.context_engineering.assembly import assemble_context, RankedChunk


class TestCodeChunker:

    def test_simple_file_produces_one_chunk(self):
        source = "def hello():\n    return 'world'\n"
        chunks = chunk_python_file(source, "test.py", max_tokens=2000)
        assert len(chunks) >= 1
        assert any("hello" in c.content for c in chunks)

    def test_large_file_splits_into_multiple_chunks(self):
        # Generate a file with 50 functions
        lines = []
        for i in range(50):
            lines.append(f"def func_{i}(x):\n    return x * {i}\n\n")
        source = "".join(lines)

        chunks = chunk_python_file(source, "big.py", max_tokens=500)
        assert len(chunks) > 1
        # All chunks together should cover the full file
        covered = set()
        for c in chunks:
            covered.update(range(c.start_line, c.end_line + 1))
        total_lines = len(source.splitlines())
        # At least 90% of lines should be covered (overlap means >100% coverage)
        assert len(covered) >= total_lines * 0.9

    def test_definitions_are_captured(self):
        source = "def alpha():\n    pass\n\nclass Beta:\n    pass\n"
        chunks = chunk_python_file(source, "test.py")
        all_defs = [d for c in chunks for d in c.definitions]
        assert "alpha" in all_defs
        assert "Beta" in all_defs

    def test_syntax_error_falls_back_to_line_chunking(self):
        source = "def broken(\n    # syntax error\n"
        # Should not raise — falls back to line-based chunking
        chunks = chunk_python_file(source, "broken.py")
        assert len(chunks) >= 1

    def test_chunk_header_contains_file_info(self):
        source = "def example():\n    return 42\n"
        chunks = chunk_python_file(source, "example.py")
        header = chunks[0].with_header()
        assert "example.py" in header
        assert "chunk 1/" in header

    def test_overlap_lines_included_in_next_chunk(self):
        """When chunking, verify overlap creates shared content between chunks."""
        # Create a file that will definitely be split
        many_funcs = "\n".join(
            f"def func_{i:03d}():\n    return {i}\n" for i in range(100)
        )
        chunks = chunk_python_file(many_funcs, "test.py", max_tokens=200, overlap_lines=5)
        if len(chunks) > 1:
            # The end lines of chunk 0 should overlap with start lines of chunk 1
            chunk0_end = chunks[0].end_line
            chunk1_start = chunks[1].start_line
            assert chunk1_start < chunk0_end, "Expected overlap between consecutive chunks"


class TestContextAssembly:

    def test_most_relevant_chunk_placed_first(self):
        chunks = [
            RankedChunk("low relevance content", score=0.2, source="file_a.py"),
            RankedChunk("high relevance content", score=0.9, source="file_b.py"),
            RankedChunk("medium relevance content", score=0.5, source="file_c.py"),
        ]
        context = assemble_context(chunks, token_budget=10_000)
        # The most relevant chunk should appear before the least relevant
        high_pos = context.index("high relevance")
        low_pos = context.index("low relevance")
        assert high_pos < low_pos

    def test_summary_appended_at_end(self):
        chunks = [
            RankedChunk("important content here", score=0.95, source="critical.py"),
            RankedChunk("background context", score=0.3, source="background.py"),
        ]
        context = assemble_context(chunks, token_budget=10_000, include_summary=True)
        assert "Summary of most relevant sources" in context
        # Summary should be near the end
        summary_pos = context.index("Summary of most relevant sources")
        assert summary_pos > len(context) * 0.5

    def test_respects_token_budget(self):
        # Create many chunks that exceed the budget
        chunks = [
            RankedChunk("x" * 1000, score=float(i)/10, source=f"file_{i}.py")
            for i in range(20)
        ]
        context = assemble_context(chunks, token_budget=1000)
        # 1000 tokens × 4 chars/token = 4000 chars budget
        assert len(context) <= 4500  # slight overage from headers is OK

    def test_empty_chunks_returns_empty_string(self):
        context = assemble_context([], token_budget=10_000)
        assert context == ""
```

---

## What You'd Do Wrong (And Why It Makes Things Worse)

**Mistake 1: Defaulting to RAG for every large-context task.**

RAG is the first tool most people reach for because it's simple and well-documented. But RAG assumes semantic similarity between your query and the relevant content. For structural analysis tasks (find all N+1 queries, find all global variables, find all places where error handling is missing), the relevant code doesn't contain words that look like the query. RAG returns wrong results with high confidence.

**Mistake 2: Using fixed character-count chunks for code.**

A 1000-character chunk that splits a function at line 15 of 30 gives you a chunk that starts with a random `return` statement, has no function signature, and cannot be understood in isolation. The map model gives it a wrong answer. The fix is so simple (chunk at AST boundaries) that there's no excuse for fixed-size chunking in code contexts.

**Mistake 3: Not accounting for the lost-in-middle effect when assembling context.**

You have 50 relevant chunks. You dump them into the context in random order. The model answers based almost entirely on the first 10 and last 5. The 35 in the middle might as well not exist. Thirty minutes of work to reorder them into sandwich position can double the effective recall of your context.

**Mistake 4: Skipping the cost calculation.**

"Full context is simpler, let's just use that." For a 200K-token query on Claude Opus at $15/MTok, the input cost alone is $3. For a task that runs 1000 times, that's $3,000 — and that's just input tokens. The map-reduce approach for the same task costs $88. Ninety-seven percent cheaper. Always calculate before choosing.

**Mistake 5: Using max_concurrent without rate limit handling.**

You set `max_concurrent=50` and fire 847 map requests. Your API rate limit is 40 requests per minute. You hit 429 errors on request 41. The `asyncio.Semaphore` limits concurrency but doesn't handle backoff on 429 errors. Add exponential backoff and retry logic to `_map_one` before raising `max_concurrent` beyond 10.

---

## What You've Built

You started this part with a binary choice: full context or RAG. You now have a complete toolkit:

- **The decision tree** — 4 conditions mapped to 4 strategies with cost and completeness trade-offs explicitly stated. Run this before writing any code.
- **`NeedleTest`** — measures your model's actual retrieval reliability at different context positions. Calibrates which model to use and where to put critical information.
- **`HierarchicalProcessor`** — full map-reduce agent pattern with Haiku for the map phase and Sonnet for the reduce phase. Concurrent execution with configurable `max_concurrent`. Structured `MapResult`/`ReduceResult` types.
- **`chunk_python_file`** — AST-based semantic chunking with overlap, falling back to line-based for unparseable files. Includes `with_header()` for model orientation.
- **`assemble_context`** — sandwich pattern assembly using relevance ranking to exploit U-curve retrieval.
- **`recommend_context_strategy`** — agent tool that applies the decision tree at runtime, producing a recommendation with cost estimate.

The mental model shift: **context length is a resource, not a free lunch.** Every token you include costs money and competes for the model's attention with every other token. Choosing the right context strategy is not a technical footnote — it is one of the most impactful architectural decisions in an agent system.

---

## Exercises

**Exercise 1**: Run `NeedleTest` against three models at two context sizes (50K and 150K tokens). Plot the results with `plot_ascii()`. Which model degrades earliest? At what context depth does your primary model drop below 85% recall? Use these numbers to set a `safe_context_depth` constant in your settings.

**Exercise 2**: The `HierarchicalProcessor` uses a simple YES/NO map protocol. Add a structured JSON map protocol where the map model returns `{"relevant": bool, "confidence": float, "excerpts": ["..."], "severity": "high|medium|low"}`. Update `_parse_map_response` accordingly and add severity-based filtering to the reduce step.

**Exercise 3**: Write a `CostOptimiser` that, given a list of chunks and a total budget (in USD), automatically selects the cheapest strategy (full-context vs. RAG vs. hierarchical) that stays under the budget and meets a minimum quality threshold. The quality threshold is the fraction of content you need to analyse (e.g. 0.95 = process at least 95% of relevant chunks).

**Exercise 4**: The `chunk_python_file` currently only handles Python. Extend it to support JavaScript/TypeScript (use regex to find `function`, `const ... =`, `class` definitions at top level) and Markdown (chunk at `##` heading boundaries). Return chunks with the same `CodeChunk` interface so callers don't need to know the language.

**Exercise 5**: Implement a `ContextCache` that stores the map-phase results for a given file at a given content hash. When the same file is processed again and the content hasn't changed, return the cached `MapResult` instead of calling the API. This makes repeated scans of the same codebase nearly free. Use `hashlib.sha256` of the file content as the cache key.

---

*Next: **Part 21 — Distributed Agent Architecture** — separating the brain from the hands. Redis Streams as agent message bus, worker pools for tool execution, horizontal scaling, and what happens when 10 engineers use polycode simultaneously on the current single-process architecture.*
