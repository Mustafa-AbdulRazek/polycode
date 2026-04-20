"""
Router Agent — classifies each user message and selects the optimal model.

This runs BEFORE the Orchestrator on every user turn. It uses a fast, cheap
model to analyse the request and return a routing decision. If routing fails
or takes too long, a safe default is returned with no interruption to the user.

The routing decision determines:
  • Which LiteLLM model string to use
  • Which tool names to expose in this turn
  • Whether to use plan mode or direct execution
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

import litellm

from polycode.config.settings import ModelDef, RoutingConfig, Settings

log = logging.getLogger(__name__)

_TASK_TYPES = {
    "code_generation", "refactoring", "debugging", "tracing",
    "architecture", "system_design", "math", "algorithms",
    "documentation", "explanation", "quick_response",
    "research", "web_search", "multimodal", "testing",
}

# Tools exposed per task type (subset of full registry)
_TASK_TOOLS: dict[str, list[str]] = {
    "code_generation": [
        "read_file", "read_lines", "write_file", "edit_file",
        "glob_files", "grep_files", "file_tree", "run_bash",
        "git_status", "git_diff",
    ],
    "refactoring": [
        "read_file", "read_lines", "edit_file", "apply_patch",
        "glob_files", "grep_files", "search_symbol",
        "git_status", "git_diff", "run_bash",
    ],
    "debugging": [
        "read_file", "read_lines", "grep_files", "search_symbol",
        "run_bash", "git_diff", "git_log", "git_blame", "file_tree",
    ],
    "architecture": [
        "read_file", "file_tree", "glob_files", "grep_files",
        "search_symbol", "get_repo_map", "find_symbol", "git_log",
    ],
    "documentation": [
        "read_file", "read_lines", "glob_files", "grep_files",
        "write_file", "edit_file",
    ],
    "testing": [
        "read_file", "write_file", "edit_file", "run_bash",
        "glob_files", "grep_files", "git_status",
    ],
    "quick_response": [],   # no tools — answer directly without reading files
    "explanation": [],      # same — conversational answers need no tools
    "research": [
        "read_file", "glob_files", "grep_files", "run_bash",
        "fetch_url", "web_search", "get_repo_map", "find_symbol",
    ],
    "web_search": ["fetch_url", "web_search"],
    "math": [],
    "algorithms": ["read_file", "write_file", "run_bash"],
    "multimodal": ["read_file"],
}

# Default tool set if task type is unknown
_DEFAULT_TOOLS = [
    "read_file", "read_lines", "write_file", "edit_file",
    "glob_files", "grep_files", "file_tree", "run_bash",
    "git_status", "git_diff", "git_log", "search_symbol",
    "git_commit", "git_branch",
    "get_repo_map", "find_symbol",
]

_ROUTER_SYSTEM = """\
You are a task router for a professional coding assistant called polycode.
Analyse the user's message and return a JSON routing decision — nothing else.

JSON schema:
{
  "task_type": "<one of the task types>",
  "complexity": "low|medium|high",
  "multimodal": false,
  "privacy_sensitive": false,
  "reasoning": "one sentence"
}

Valid task types: code_generation, refactoring, debugging, tracing,
architecture, system_design, math, algorithms, documentation, explanation,
quick_response, research, web_search, multimodal, testing.

Rules:
- "quick_response" for: greetings (hello, hi, hey), questions about the
  assistant itself (who are you, what is your role, what can you do),
  one-liners, yes/no questions, chitchat, thanks, goodbye.
- "explanation" for: explaining a concept, how something works, comparisons.
- "debugging" when user mentions error, exception, traceback, crash, bug, fix.
- "architecture" when user asks about design, structure, patterns, diagram.
- "code_generation" only when user explicitly wants new code written or changed.
- "privacy_sensitive": true if the message mentions passwords, secrets, API keys.
- complexity "low" for single-file or single-concept tasks.
- complexity "high" for multi-file refactors, new features, or system design.
- Return ONLY the JSON object, no markdown, no explanation.

Examples:
  "hello" → {"task_type":"quick_response","complexity":"low","multimodal":false,"privacy_sensitive":false,"reasoning":"Greeting"}
  "what is your role?" → {"task_type":"quick_response","complexity":"low","multimodal":false,"privacy_sensitive":false,"reasoning":"Question about assistant identity"}
  "explain how async works" → {"task_type":"explanation","complexity":"low","multimodal":false,"privacy_sensitive":false,"reasoning":"Concept explanation"}
  "fix the bug in auth.py" → {"task_type":"debugging","complexity":"medium","multimodal":false,"privacy_sensitive":false,"reasoning":"Bug fix request"}\
"""


@dataclass
class RoutingDecision:
    model_name: str           # key in models.yaml
    model_id: str             # litellm model string
    task_type: str
    complexity: str
    tools: list[str]
    strategy: str             # direct | plan
    reasoning: str
    fallback_model_id: str = ""


async def route(
    user_message: str,
    settings: Settings,
    force_model: str = "",
    force_local: bool = False,
) -> RoutingDecision:
    """
    Classify `user_message` and return a RoutingDecision.

    Args:
        user_message: The raw user input for this turn.
        settings: Loaded application settings.
        force_model: If set, skip routing and use this model name directly.
        force_local: Override to route only to local models.
    """
    # Manual override — user typed /model <name>
    if force_model:
        return _manual_decision(force_model, settings)

    # Local-only mode
    effective_local = force_local or settings.local_mode

    routing_cfg = settings.routing

    # Pick which model to use for routing itself
    router_model_name = (
        routing_cfg.local_router_model if effective_local
        else routing_cfg.router_model
    )

    # Ask the Router Agent
    raw_decision = await _call_router(
        user_message, router_model_name, settings
    )

    task_type = raw_decision.get("task_type", "code_generation")
    if task_type not in _TASK_TYPES:
        task_type = "code_generation"

    complexity = raw_decision.get("complexity", "medium")
    multimodal = raw_decision.get("multimodal", False)
    privacy_sensitive = raw_decision.get("privacy_sensitive", False)
    reasoning = raw_decision.get("reasoning", "")

    # Force local if privacy-sensitive or --local flag
    if privacy_sensitive or effective_local:
        effective_local = True

    # Pick model from routing rules
    model_name, model_def = _select_model(
        task_type=task_type,
        complexity=complexity,
        multimodal=bool(multimodal),
        local=effective_local,
        routing_cfg=routing_cfg,
        settings=settings,
    )

    # Pick fallback — use local chain in local mode so we never try a cloud model
    fallback_id = _get_fallback(routing_cfg, settings, model_name, local=effective_local)

    # Tool selection
    tools = _TASK_TOOLS.get(task_type, _DEFAULT_TOOLS)

    # Strategy: complex tasks get plan mode
    strategy = "plan" if complexity == "high" else "direct"

    return RoutingDecision(
        model_name=model_name,
        model_id=model_def.model,
        task_type=task_type,
        complexity=complexity,
        tools=tools,
        strategy=strategy,
        reasoning=reasoning,
        fallback_model_id=fallback_id,
    )


async def _call_router(
    user_message: str, router_model_name: str, settings: Settings
) -> dict:
    """Call the Router Agent LLM. Returns empty dict on any failure."""
    model_def = settings.get_model(router_model_name)
    if model_def is None:
        log.warning("Router model '%s' not found in models.yaml", router_model_name)
        return {}

    try:
        resp = await litellm.acompletion(
            model=model_def.model,
            messages=[
                {"role": "system", "content": _ROUTER_SYSTEM},
                {"role": "user", "content": user_message[:2000]},
            ],
            max_tokens=256,
            temperature=0.0,
            timeout=8,
        )
        raw = resp.choices[0].message.content or ""
        # Extract JSON even if the model added markdown fences
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
    except Exception as exc:
        log.debug("Router agent failed (%s), using defaults", exc)
    return {}


def _select_model(
    task_type: str,
    complexity: str,
    multimodal: bool,
    local: bool,
    routing_cfg: RoutingConfig,
    settings: Settings,
) -> tuple[str, ModelDef]:
    """Walk routing rules and return the first available matching model."""
    for rule in routing_cfg.rules:
        match_criteria = rule.get("match", {})

        # task_type filter
        if "task_type" in match_criteria:
            if task_type not in match_criteria["task_type"]:
                continue

        # local filter
        if "local" in match_criteria:
            if match_criteria["local"] != local:
                continue

        # multimodal filter
        if "multimodal" in match_criteria:
            if match_criteria["multimodal"] != multimodal:
                continue

        # Try each preferred model in order
        for name in rule.get("prefer", []):
            m = settings.get_model(name)
            if m is not None:
                return name, m

    # Fallback: default model
    default = settings.default_model_def()
    if default:
        return default.name, default

    # Last resort: first available model
    for name, m in settings.models.items():
        return name, m

    raise RuntimeError("No models configured in models.yaml")


def _get_fallback(
    routing_cfg: RoutingConfig,
    settings: Settings,
    skip_name: str,
    local: bool = False,
) -> str:
    chain = routing_cfg.local_fallback_chain if local else routing_cfg.fallback_chain
    for name in chain:
        if name != skip_name:
            m = settings.get_model(name)
            if m:
                return m.model
    return ""


def _manual_decision(model_name: str, settings: Settings) -> RoutingDecision:
    m = settings.get_model(model_name)
    if m is None:
        # Try treating it as a raw litellm string
        return RoutingDecision(
            model_name=model_name,
            model_id=model_name,
            task_type="code_generation",
            complexity="medium",
            tools=_DEFAULT_TOOLS,
            strategy="direct",
            reasoning="Manual model override.",
        )
    return RoutingDecision(
        model_name=m.name,
        model_id=m.model,
        task_type="code_generation",
        complexity="medium",
        tools=_DEFAULT_TOOLS,
        strategy="direct",
        reasoning="Manual model override.",
    )
