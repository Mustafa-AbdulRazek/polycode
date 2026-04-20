"""
Repo Map — symbol-level index of an entire codebase.

Gives the model a compact, structured view of every class, function,
and type in the project — without reading full file contents.
A 500-file Python repo produces ~8-15K tokens of repo map vs hundreds
of thousands of tokens if every file were read in full.

Design:
  • Regex-based extraction — no compiled grammars, works everywhere.
  • Supports 12 languages out of the box.
  • mtime-based per-file cache — only re-parses changed files.
  • Output is plain text, one block per file, easy for LLMs to read.
  • Registered as a tool so the agent can re-fetch on demand.

Output format example:
  src/polycode/agent/router.py
    RoutingDecision                               [dataclass]
    route(user_message, settings, ...) → RoutingDecision  [async]
    _call_router(user_message, ...) → dict        [async]
    _select_model(task_type, ...) → tuple
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from polycode.tools.registry import tool

# ── Language definitions ──────────────────────────────────────────────────────

@dataclass
class LangDef:
    extensions: tuple[str, ...]
    patterns: list[tuple[str, str]]   # (regex_pattern, label)
    comment_prefix: str = "#"


# Each pattern must have a named group "name". Optional "params" and "ret".
_LANGUAGES: list[LangDef] = [
    # Python
    LangDef(
        extensions=(".py",),
        patterns=[
            (r"^(?P<indent>\s*)@dataclass\s*\n\s*class\s+(?P<name>\w+)", "dataclass"),
            (r"^(?P<indent>\s*)class\s+(?P<name>\w+)(?P<params>[^:]*):", "class"),
            (r"^(?P<indent>\s*)async\s+def\s+(?P<name>\w+)(?P<params>\([^)]*\))(?:\s*->\s*(?P<ret>[^:]+))?:", "async"),
            (r"^(?P<indent>\s*)def\s+(?P<name>\w+)(?P<params>\([^)]*\))(?:\s*->\s*(?P<ret>[^:]+))?:", "def"),
        ],
    ),
    # TypeScript / JavaScript
    LangDef(
        extensions=(".ts", ".tsx", ".js", ".jsx", ".mjs"),
        patterns=[
            (r"^(?P<indent>\s*)(?:export\s+)?(?:abstract\s+)?class\s+(?P<name>\w+)(?P<params>[^{]*)?\{", "class"),
            (r"^(?P<indent>\s*)(?:export\s+)?interface\s+(?P<name>\w+)", "interface"),
            (r"^(?P<indent>\s*)(?:export\s+)?type\s+(?P<name>\w+)\s*=", "type"),
            (r"^(?P<indent>\s*)(?:export\s+)?(?:async\s+)?function\s+(?P<name>\w+)(?P<params>\([^)]*\))(?:\s*:\s*(?P<ret>[^{]+))?", "function"),
            (r"^(?P<indent>\s*)(?:export\s+)?const\s+(?P<name>\w+)\s*(?::\s*\w+\s*)?\s*=\s*(?:async\s+)?(?:function|\()", "const fn"),
        ],
        comment_prefix="//",
    ),
    # Rust
    LangDef(
        extensions=(".rs",),
        patterns=[
            (r"^(?P<indent>\s*)(?:pub(?:\(\w+\))?\s+)?struct\s+(?P<name>\w+)", "struct"),
            (r"^(?P<indent>\s*)(?:pub(?:\(\w+\))?\s+)?enum\s+(?P<name>\w+)", "enum"),
            (r"^(?P<indent>\s*)(?:pub(?:\(\w+\))?\s+)?trait\s+(?P<name>\w+)", "trait"),
            (r"^(?P<indent>\s*)impl(?:<[^>]+>)?\s+(?P<name>\w+)", "impl"),
            (r"^(?P<indent>\s*)(?:pub(?:\(\w+\))?\s+)?(?:async\s+)?fn\s+(?P<name>\w+)(?P<params>\([^)]*\))(?:\s*->\s*(?P<ret>[^{]+))?", "fn"),
        ],
        comment_prefix="//",
    ),
    # Go
    LangDef(
        extensions=(".go",),
        patterns=[
            (r"^(?P<indent>\s*)type\s+(?P<name>\w+)\s+struct\s*\{", "struct"),
            (r"^(?P<indent>\s*)type\s+(?P<name>\w+)\s+interface\s*\{", "interface"),
            (r"^(?P<indent>\s*)type\s+(?P<name>\w+)\s+", "type"),
            (r"^(?P<indent>\s*)func\s+(?:\([^)]+\)\s+)?(?P<name>\w+)(?P<params>\([^)]*\))(?P<ret>[^{]*)", "func"),
        ],
        comment_prefix="//",
    ),
    # Java / Kotlin
    LangDef(
        extensions=(".java", ".kt"),
        patterns=[
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|protected\s+)?(?:abstract\s+)?(?:final\s+)?class\s+(?P<name>\w+)", "class"),
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|protected\s+)?interface\s+(?P<name>\w+)", "interface"),
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|protected\s+)?(?:static\s+)?(?:final\s+)?(?:\w+\s+)+(?P<name>\w+)\s*(?P<params>\([^)]*\))", "method"),
        ],
        comment_prefix="//",
    ),
    # C / C++
    LangDef(
        extensions=(".c", ".cpp", ".cc", ".cxx", ".h", ".hpp"),
        patterns=[
            (r"^(?P<indent>\s*)(?:class|struct)\s+(?P<name>\w+)", "class/struct"),
            (r"^(?P<indent>\s*)(?:\w[\w\s\*&]+)\s+(?P<name>\w+)\s*(?P<params>\([^)]*\))\s*(?:const\s*)?\{", "function"),
        ],
        comment_prefix="//",
    ),
    # Ruby
    LangDef(
        extensions=(".rb",),
        patterns=[
            (r"^(?P<indent>\s*)class\s+(?P<name>\w+)", "class"),
            (r"^(?P<indent>\s*)module\s+(?P<name>\w+)", "module"),
            (r"^(?P<indent>\s*)def\s+(?P<name>\w+)(?P<params>[^\n]*)", "def"),
        ],
    ),
    # PHP
    LangDef(
        extensions=(".php",),
        patterns=[
            (r"^(?P<indent>\s*)(?:abstract\s+)?class\s+(?P<name>\w+)", "class"),
            (r"^(?P<indent>\s*)interface\s+(?P<name>\w+)", "interface"),
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|protected\s+)?(?:static\s+)?function\s+(?P<name>\w+)(?P<params>\([^)]*\))", "function"),
        ],
        comment_prefix="//",
    ),
    # Swift
    LangDef(
        extensions=(".swift",),
        patterns=[
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|internal\s+)?(?:final\s+)?class\s+(?P<name>\w+)", "class"),
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|internal\s+)?struct\s+(?P<name>\w+)", "struct"),
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|internal\s+)?protocol\s+(?P<name>\w+)", "protocol"),
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|internal\s+)?(?:override\s+)?func\s+(?P<name>\w+)(?P<params>\([^)]*\))(?:\s*->\s*(?P<ret>[^{]+))?", "func"),
        ],
        comment_prefix="//",
    ),
    # C#
    LangDef(
        extensions=(".cs",),
        patterns=[
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|protected\s+|internal\s+)*(?:abstract\s+|sealed\s+|static\s+)*class\s+(?P<name>\w+)", "class"),
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|protected\s+)*interface\s+(?P<name>\w+)", "interface"),
            (r"^(?P<indent>\s*)(?:public\s+|private\s+|protected\s+|internal\s+)*(?:static\s+|async\s+|virtual\s+|override\s+)*\w+\s+(?P<name>\w+)\s*(?P<params>\([^)]*\))", "method"),
        ],
        comment_prefix="//",
    ),
]

# Build extension → LangDef lookup
_EXT_MAP: dict[str, LangDef] = {}
for _lang in _LANGUAGES:
    for _ext in _lang.extensions:
        _EXT_MAP[_ext] = _lang

# Directories to always skip
_SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env",
    ".mypy_cache", ".ruff_cache", ".pytest_cache", "dist", "build",
    ".tox", "coverage", "htmlcov", ".next", "target", "vendor",
}

# Files larger than this are skipped (not worth indexing)
_MAX_FILE_BYTES = 300_000


# ── Symbol extraction ─────────────────────────────────────────────────────────

@dataclass
class Symbol:
    name: str
    kind: str           # class, def, async, function, struct, …
    params: str = ""    # signature fragment
    ret: str = ""       # return type annotation
    indent: int = 0     # indentation level (0 = top-level)

    def format(self) -> str:
        """One-line representation for the repo map."""
        indent_str = "  " * (self.indent // 2 + 1)

        # Build params string — truncate if too long
        params = self.params.strip()
        if len(params) > 60:
            # Keep first arg and last arg
            inner = params[1:-1] if params.startswith("(") else params
            parts = [p.strip() for p in inner.split(",")]
            if len(parts) > 2:
                params = f"({parts[0]}, …, {parts[-1]})"
            else:
                params = f"({', '.join(parts[:2])})"

        ret_str = f" -> {self.ret.strip()}" if self.ret.strip() else ""
        label = f"  [{self.kind}]" if self.kind not in ("def", "function", "fn", "func") else ""

        return f"{indent_str}{self.name}{params}{ret_str}{label}"


def _extract_symbols(content: str, lang: LangDef) -> list[Symbol]:
    """Extract symbols from source code using regex patterns."""
    symbols: list[Symbol] = []
    compiled = [(re.compile(pat, re.MULTILINE), label) for pat, label in lang.patterns]

    for rx, label in compiled:
        for m in rx.finditer(content):
            name = m.group("name")
            if not name or name.startswith("_") and name.startswith("__") and name.endswith("__"):
                # Skip dunder methods except __init__ and __call__
                dunder_name = name
                if dunder_name not in ("__init__", "__call__", "__new__", "__main__"):
                    pass  # still include them

            indent_str = m.group("indent") if "indent" in m.groupdict() else ""
            params = ""
            ret = ""
            try:
                params = m.group("params") or ""
            except IndexError:
                pass
            try:
                ret = m.group("ret") or ""
            except IndexError:
                pass

            symbols.append(Symbol(
                name=name,
                kind=label,
                params=params,
                ret=ret,
                indent=len(indent_str),
            ))

    # Deduplicate by name+line (same symbol may match multiple patterns)
    seen: set[tuple[str, int]] = set()
    unique: list[Symbol] = []
    for s in sorted(symbols, key=lambda x: x.indent):
        key = (s.name, s.indent)
        if key not in seen:
            seen.add(key)
            unique.append(s)

    return unique


# ── Per-file cache ────────────────────────────────────────────────────────────

@dataclass
class _CacheEntry:
    mtime: float
    symbols: list[Symbol]


class RepoMap:
    """
    Builds and maintains a symbol index for a project directory.

    Instantiate once per session. Call `build()` at startup and `text()`
    to get the formatted repo map string.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or Path.cwd()).resolve()
        self._cache: dict[Path, _CacheEntry] = {}
        self._built_at: float = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def build(self, max_files: int = 1000) -> int:
        """
        Scan the project and (re)build the symbol index.
        Returns the number of files indexed.
        """
        count = 0
        for filepath in self._iter_source_files():
            if count >= max_files:
                break
            self._index_file(filepath)
            count += 1
        self._built_at = time.time()
        return count

    def refresh(self) -> int:
        """Re-index only files that have changed since last build."""
        changed = 0
        for filepath in self._iter_source_files():
            try:
                mtime = filepath.stat().st_mtime
            except OSError:
                continue
            cached = self._cache.get(filepath)
            if cached is None or cached.mtime != mtime:
                self._index_file(filepath)
                changed += 1
        return changed

    def text(self, max_chars: int = 20_000) -> str:
        """
        Return the full repo map as a compact text string.

        Format:
            path/to/file.py
              ClassName                    [class]
              method(arg1, arg2) → str
        """
        lines: list[str] = []
        char_count = 0

        for filepath in sorted(self._cache.keys()):
            entry = self._cache[filepath]
            if not entry.symbols:
                continue

            rel = filepath.relative_to(self.root)
            header = str(rel)
            symbol_lines = [s.format() for s in entry.symbols]
            block = header + "\n" + "\n".join(symbol_lines) + "\n"

            if char_count + len(block) > max_chars:
                lines.append(f"… [{len(self._cache) - len(lines)} more files omitted]")
                break

            lines.append(block)
            char_count += len(block)

        return "\n".join(lines)

    def find(self, name: str) -> list[tuple[Path, Symbol]]:
        """Find all symbols matching the given name across the repo."""
        results: list[tuple[Path, Symbol]] = []
        name_lower = name.lower()
        for filepath, entry in self._cache.items():
            for sym in entry.symbols:
                if sym.name.lower() == name_lower or name_lower in sym.name.lower():
                    results.append((filepath, sym))
        return results

    def file_symbols(self, filepath: Path) -> list[Symbol]:
        """Return symbols for a specific file, re-indexing if stale."""
        self._index_file(filepath)
        entry = self._cache.get(filepath.resolve())
        return entry.symbols if entry else []

    def stats(self) -> dict[str, int]:
        total_syms = sum(len(e.symbols) for e in self._cache.values())
        return {
            "files": len(self._cache),
            "symbols": total_syms,
        }

    # ── Private ───────────────────────────────────────────────────────────────

    def _iter_source_files(self) -> Iterator[Path]:
        for path in self.root.rglob("*"):
            if path.is_file() and path.suffix in _EXT_MAP:
                if not any(part in _SKIP_DIRS for part in path.parts):
                    try:
                        if path.stat().st_size <= _MAX_FILE_BYTES:
                            yield path
                    except OSError:
                        pass

    def _index_file(self, filepath: Path) -> None:
        filepath = filepath.resolve()
        try:
            mtime = filepath.stat().st_mtime
        except OSError:
            return

        cached = self._cache.get(filepath)
        if cached and cached.mtime == mtime:
            return  # up to date

        lang = _EXT_MAP.get(filepath.suffix)
        if lang is None:
            return

        try:
            content = filepath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return

        symbols = _extract_symbols(content, lang)
        self._cache[filepath] = _CacheEntry(mtime=mtime, symbols=symbols)


# ── Module-level singleton (one per session, set by repl.py) ─────────────────

_repo_map: RepoMap | None = None


def get_instance() -> RepoMap | None:
    return _repo_map


def set_instance(rm: RepoMap) -> None:
    global _repo_map
    _repo_map = rm


def build_for_cwd() -> RepoMap:
    """Build a RepoMap for the current working directory and cache it."""
    rm = RepoMap(Path.cwd())
    rm.build()
    set_instance(rm)
    return rm


# ── Tool registration ─────────────────────────────────────────────────────────

@tool(permission="auto", tags=["search", "context"])
def get_repo_map(path: str = ".") -> str:
    """Return a compact symbol-level map of the project (classes, functions, types).

    Shows every file with its top-level and class-level symbols so you can
    understand project structure without reading individual files.

    Args:
        path: Root directory to map (default: current directory).
    """
    rm = _repo_map
    if rm is None or str(rm.root) != str(Path(path).resolve()):
        rm = RepoMap(Path(path))
        rm.build()
        set_instance(rm)

    stats = rm.stats()
    header = f"# Repo map — {stats['files']} files, {stats['symbols']} symbols\n\n"
    return header + rm.text()


@tool(permission="auto", tags=["search"])
def find_symbol(name: str) -> str:
    """Find a class, function, or type by name across the entire codebase.

    Returns the file path, line context, and symbol signature for each match.

    Args:
        name: Symbol name to search for (partial match supported).
    """
    rm = _repo_map
    if rm is None:
        rm = build_for_cwd()

    results = rm.find(name)
    if not results:
        return f"Symbol '{name}' not found in repo map."

    lines: list[str] = [f"Symbols matching '{name}':\n"]
    for filepath, sym in results[:20]:
        rel = filepath.relative_to(rm.root) if filepath.is_relative_to(rm.root) else filepath
        lines.append(f"  {rel}  →  {sym.format().strip()}")

    if len(results) > 20:
        lines.append(f"  … and {len(results) - 20} more")

    return "\n".join(lines)
