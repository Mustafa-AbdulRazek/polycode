"""
Tool registry — the backbone of polycode's tool system.

Usage:
    @tool(permission="ask_once")
    def my_tool(path: str, flag: bool = False) -> str:
        "One-line description used as the tool's description for the LLM."
        ...

The decorator:
  • Auto-generates an OpenAI-compatible function schema from type hints.
  • Registers the tool under its function name.
  • Wraps sync functions so they run in a thread (asyncio-safe).
  • Attaches a permission level used by the PermissionGate.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Union, get_args, get_origin, get_type_hints

log = logging.getLogger(__name__)


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class ToolDef:
    name: str
    description: str
    permission_level: str          # auto | ask_once | always_ask | deny
    func: Callable[..., Any]
    schema: dict[str, Any]         # OpenAI function-calling schema
    tags: list[str] = field(default_factory=list)


# ── Global registry ───────────────────────────────────────────────────────────

_REGISTRY: dict[str, ToolDef] = {}


def get_registry() -> dict[str, ToolDef]:
    return _REGISTRY


# ── Schema generation ─────────────────────────────────────────────────────────

_PY_TO_JSON: dict[Any, dict[str, Any]] = {
    str:   {"type": "string"},
    int:   {"type": "integer"},
    float: {"type": "number"},
    bool:  {"type": "boolean"},
}


def _annotation_to_schema(annotation: Any) -> dict[str, Any]:
    """Convert a Python type annotation to a JSON Schema dict."""
    if annotation in _PY_TO_JSON:
        return dict(_PY_TO_JSON[annotation])

    origin = get_origin(annotation)
    args = get_args(annotation)

    # Optional[X] → same schema as X (None handled by "required" absence)
    if origin is Union:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _annotation_to_schema(non_none[0])
        return {"type": "string"}  # complex union → string fallback

    # list[X]
    if origin is list:
        items = _annotation_to_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": items}

    # dict[str, X]
    if origin is dict:
        return {"type": "object"}

    return {"type": "string"}  # fallback for anything else


def _build_schema(func: Callable[..., Any], description: str) -> dict[str, Any]:
    """Build an OpenAI function-calling schema from a Python function signature."""
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    sig = inspect.signature(func)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue

        annotation = hints.get(name, str)
        prop = _annotation_to_schema(annotation)

        # Pull param description from docstring (Google/Numpy style "name: desc")
        doc = inspect.getdoc(func) or ""
        for line in doc.splitlines():
            stripped = line.strip()
            if stripped.startswith(f"{name}:") or stripped.startswith(f"{name} ("):
                prop["description"] = stripped.split(":", 1)[-1].strip()
                break

        properties[name] = prop

        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


# ── Decorator ─────────────────────────────────────────────────────────────────

def tool(
    permission: str = "auto",
    description: str | None = None,
    tags: list[str] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Decorator that registers a function as a polycode tool.

    Args:
        permission: auto | ask_once | always_ask | deny
        description: override the function's docstring summary
        tags: optional category tags for tool-set filtering
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        doc = inspect.getdoc(func) or ""
        desc = description or (doc.splitlines()[0] if doc else func.__name__)
        schema = _build_schema(func, desc)

        _REGISTRY[func.__name__] = ToolDef(
            name=func.__name__,
            description=desc,
            permission_level=permission,
            func=func,
            schema=schema,
            tags=tags or [],
        )
        return func

    return decorator


# ── Public API ────────────────────────────────────────────────────────────────

def get_schemas(names: list[str] | None = None) -> list[dict[str, Any]]:
    """Return OpenAI-compatible tool schemas, optionally filtered by name."""
    if names is None:
        return [td.schema for td in _REGISTRY.values()]
    return [_REGISTRY[n].schema for n in names if n in _REGISTRY]


def all_tool_names() -> list[str]:
    return list(_REGISTRY.keys())


async def dispatch(
    name: str,
    args: dict[str, Any],
    permission_gate: Any | None = None,
) -> str:
    """
    Execute a registered tool by name.

    Runs sync functions in a thread pool to keep the event loop unblocked.
    Returns a string result (or a descriptive error string on failure).
    """
    if name not in _REGISTRY:
        return f"[tool error] Unknown tool: '{name}'. Available: {', '.join(_REGISTRY)}"

    td = _REGISTRY[name]

    # Permission check
    if permission_gate is not None:
        allowed = await permission_gate.check(td, args)
        if not allowed:
            return f"[permission denied] Tool '{name}' was not approved."

    try:
        if asyncio.iscoroutinefunction(td.func):
            result = await td.func(**args)
        else:
            result = await asyncio.to_thread(td.func, **args)
        return str(result) if result is not None else ""
    except TypeError as exc:
        return f"[tool error] Wrong arguments for '{name}': {exc}"
    except Exception as exc:
        log.exception("Tool '%s' raised an exception", name)
        return f"[tool error] {type(exc).__name__}: {exc}"


async def dispatch_parallel(
    calls: list[dict[str, Any]],
    permission_gate: Any | None = None,
) -> list[dict[str, Any]]:
    """
    Execute multiple tool calls concurrently.

    Each call dict must have: {"id": str, "name": str, "args": dict}
    Returns list of {"tool_call_id": str, "role": "tool", "content": str}
    """
    async def _run(call: dict[str, Any]) -> dict[str, Any]:
        result = await dispatch(call["name"], call["args"], permission_gate)
        return {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": result,
        }

    return list(await asyncio.gather(*[_run(c) for c in calls]))
