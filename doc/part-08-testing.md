# Part 8 — Testing & Evaluating Agents

> **The Head First polycode Series — Part 8**
>
> Part 7 made your prompts good. This part makes sure they *stay* good.
>
> Testing an AI agent is unlike testing any other software. The output is
> non-deterministic. The "correct" answer is often subjective. The most expensive
> path through your code involves live API calls that cost real money.
>
> Most developers respond to these challenges by not testing at all. This is the
> mistake that turns a working agent into an unreliable one after the first prompt
> change. This chapter gives you a complete, practical testing strategy that works.

---

## Phase 1: The Fundamental Challenge — You Can't `assertEqual` an Agent

Let's start with why agents are hard to test. Consider a simple case:

```python
result = run_agent("What is 2 + 2?")
assert result == "4"   # ← This will fail sometimes
```

It fails because the model might respond with:
- `"4"`
- `"The answer is 4."`
- `"2 + 2 = 4"`
- `"That's a basic arithmetic problem. The answer is 4."`

All of these are correct. None of them are equal to `"4"`.

Now consider a more realistic case:

```python
result = run_agent("Add error handling to the login function in auth.py")
assert "try" in result   # ← Too weak, doesn't verify correctness
assert result == expected_edit   # ← Too strict, any formatting change breaks it
```

You're stuck between tests that are too strict (break on valid variations) and tests
that are too weak (pass even when the agent does the wrong thing).

The solution is to stop thinking about agents as pure functions with exact outputs,
and start thinking about them as **systems with verifiable behaviours**.

> **The Testing Insight:** Don't test *what the agent said*. Test *what the agent did*
> and *whether the outcome is correct*.

This shifts the focus from output strings to observable actions:
- Did the agent call the right tool?
- Did the agent read the file before editing it?
- Did the file end up in the correct state after the edit?
- Did the agent stay within its assigned tool set?

---

## Phase 2: The Three-Layer Testing Pyramid

Agent testing has three distinct layers, each with different goals, costs, and speeds:

```
                    ┌─────────────────────┐
                    │   EVALUATION SUITE  │  ← Slow, expensive, high confidence
                    │   (LLM-as-judge)    │    Run weekly or on major changes
                    └──────────┬──────────┘
               ┌───────────────┴───────────────┐
               │      INTEGRATION TESTS        │  ← Medium speed, mock LLM calls
               │  (Router, Orchestrator loop)  │    Run on every commit
               └───────────────┬───────────────┘
          ┌────────────────────┴────────────────────┐
          │              UNIT TESTS                  │  ← Fast, cheap, exact
          │  (Tools, Registry, Permission Gate,      │    Run constantly
          │   Session serialisation, Summariser)     │
          └──────────────────────────────────────────┘
```

| Layer | What it tests | LLM calls needed? | Speed | Cost |
|---|---|---|---|---|
| Unit | Pure functions and data structures | No | Fast (<1s) | Free |
| Integration | Agent behaviour with mocked LLM | No (mocked) | Medium (<10s) | Free |
| Evaluation | Real output quality | Yes (real API) | Slow (minutes) | Real money |

Run the unit and integration layers constantly. Run evaluations deliberately — before
a release, after a major prompt change, or weekly as a health check.

---

## Phase 3: Setting Up the Test Environment

First, let's set up pytest with the right plugins for async code.

```bash
pip install pytest pytest-asyncio pytest-mock
```

Create `tests/conftest.py` — the shared fixtures file that pytest loads automatically:

```python
# tests/conftest.py
"""
Shared fixtures for the polycode test suite.
"""
import pytest
import pytest_asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from polycode.config.settings import Settings
from polycode.tools.permissions import PermissionGate
from polycode.agent.context import ContextManager, TokenUsage


# ── Configure pytest-asyncio ─────────────────────────────────────────────────

pytest_plugins = ["pytest_asyncio"]


# ── Settings fixture ──────────────────────────────────────────────────────────

@pytest.fixture
def test_settings(tmp_path) -> Settings:
    """
    A minimal Settings instance for tests.
    No API keys needed — tests that need LLM calls will mock litellm.
    """
    settings = Settings(
        anthropic_api_key="test-key",
        daily_budget=10.0,
        local_mode=False,
    )
    # Load a minimal models.yaml from the test fixtures directory
    models_yaml = Path(__file__).parent / "fixtures" / "models.yaml"
    if models_yaml.exists():
        settings.load_models_yaml(models_yaml)
    return settings


# ── Permission gate fixtures ──────────────────────────────────────────────────

@pytest.fixture
def auto_gate() -> PermissionGate:
    """A gate that auto-approves everything — for unit tests that don't test permissions."""
    from io import StringIO
    from rich.console import Console
    return PermissionGate(
        permissions={"run_bash": "auto", "edit_file": "auto", "git_commit": "auto"},
        path_rules=[],
        console=Console(file=StringIO()),   # write to nowhere
        audit_log=Path("/dev/null"),        # don't create audit log files in tests
    )


@pytest.fixture
def null_console():
    """A Rich console that writes to nowhere — suppresses output in tests."""
    from io import StringIO
    from rich.console import Console
    return Console(file=StringIO())


# ── Filesystem fixtures ───────────────────────────────────────────────────────

@pytest.fixture
def project_dir(tmp_path) -> Path:
    """
    A minimal fake project directory with a few Python files.
    Used for testing file tools without touching the real codebase.
    """
    src = tmp_path / "src"
    src.mkdir()

    (src / "auth.py").write_text(
        "def login(user, password):\n"
        "    return user == 'admin' and password == 'secret'\n"
    )
    (src / "utils.py").write_text(
        "def add(a, b):\n"
        "    return a + b\n\n"
        "def subtract(a, b):\n"
        "    return a - b\n"
    )
    (tmp_path / "README.md").write_text("# Test Project\n")
    return tmp_path
```

Now create `tests/fixtures/models.yaml` — a minimal model config for tests:

```yaml
# tests/fixtures/models.yaml
models:
  test-model:
    model: openai/gpt-4o-mini
    provider: openai
    context_window: 128000
    strengths: [code_generation]
    cost_tier: low
    default: true

  test-router:
    model: openai/gpt-4o-mini
    provider: openai
    context_window: 128000
    strengths: [quick_response]
    cost_tier: low

routing:
  router_model: test-router
  summarizer_model: test-model
  fallback_chain: [test-model]
  rules:
    - match:
        task_type: [code_generation, debugging, refactoring]
      prefer: [test-model]
    - match:
        task_type: [quick_response, explanation]
      prefer: [test-router]
```

---

## Phase 4: Unit Testing Tools — The Easy Layer

Tools are mostly pure functions. They take inputs, produce outputs, and don't call
the LLM. These are the easiest tests to write and the fastest to run.

### Testing File Tools

```python
# tests/unit/test_file_tools.py
import pytest
from pathlib import Path

# Import the actual tool functions — they're just Python functions
from polycode.tools.files import read_file, write_file, edit_file


class TestReadFile:

    def test_reads_existing_file(self, project_dir):
        result = read_file(str(project_dir / "src" / "auth.py"))
        assert "def login" in result
        assert "admin" in result

    def test_returns_error_for_missing_file(self, project_dir):
        result = read_file(str(project_dir / "nonexistent.py"))
        # The tool should return an error string, not raise an exception
        assert "[error]" in result.lower() or "not found" in result.lower()

    def test_handles_binary_file_gracefully(self, tmp_path):
        # Write a file with non-UTF8 bytes
        binary_file = tmp_path / "binary.bin"
        binary_file.write_bytes(b"\xff\xfe hello \x00\x01")
        result = read_file(str(binary_file))
        # Should not raise — should return something
        assert isinstance(result, str)


class TestEditFile:

    def test_replaces_exact_string(self, project_dir):
        path = str(project_dir / "src" / "auth.py")
        result = edit_file(
            path=path,
            old_str="return user == 'admin' and password == 'secret'",
            new_str="raise NotImplementedError('use token auth instead')",
        )
        assert "[error]" not in result.lower()
        content = Path(path).read_text()
        assert "NotImplementedError" in content
        assert "admin" not in content   # old string is gone

    def test_fails_cleanly_when_old_str_not_found(self, project_dir):
        path = str(project_dir / "src" / "auth.py")
        result = edit_file(
            path=path,
            old_str="this string does not exist in the file at all",
            new_str="replacement",
        )
        # Must return an error string, not silently succeed or crash
        assert "[error]" in result.lower() or "not found" in result.lower()

    def test_does_not_edit_when_old_str_ambiguous(self, project_dir):
        """If old_str matches multiple locations, the edit should fail safely."""
        path = str(project_dir / "src" / "utils.py")
        result = edit_file(
            path=path,
            old_str="return a",   # appears in both add() and subtract()... ambiguous
            new_str="return 0",
        )
        # Either fail with an error OR edit only the first occurrence —
        # but must NOT corrupt the file silently
        content = Path(path).read_text()
        assert "def add" in content   # file structure still intact
```

### Testing Search Tools

```python
# tests/unit/test_search_tools.py
import pytest
from polycode.tools.search import grep_files, glob_files, search_symbol


class TestGrepFiles:

    def test_finds_pattern_in_files(self, project_dir):
        result = grep_files(pattern="def login", path=str(project_dir))
        assert "auth.py" in result
        assert "def login" in result

    def test_returns_context_lines(self, project_dir):
        result = grep_files(
            pattern="def login",
            path=str(project_dir),
            context_lines=2,
        )
        # With 2 context lines, we should see adjacent lines
        assert "return user" in result

    def test_no_matches_returns_helpful_message(self, project_dir):
        result = grep_files(
            pattern="totally_nonexistent_function_xyz",
            path=str(project_dir),
        )
        assert "no matches" in result.lower() or result == ""

    def test_case_insensitive_search(self, project_dir):
        result = grep_files(
            pattern="LOGIN",            # uppercase
            path=str(project_dir),
            case_sensitive=False,
        )
        assert "auth.py" in result      # found the lowercase "login"

    def test_glob_filter(self, project_dir):
        result = grep_files(
            pattern="def ",
            path=str(project_dir),
            include="*.md",             # only markdown files
        )
        # README.md has no "def" — should return no matches
        assert "auth.py" not in result


class TestSearchSymbol:

    def test_finds_function_definition(self, project_dir):
        result = search_symbol(name="login", path=str(project_dir))
        assert "auth.py" in result
        assert "def login" in result

    def test_does_not_find_usage_only(self, project_dir):
        """search_symbol should find definitions, not random occurrences."""
        # "add" appears in "subtract" function body potentially, but only
        # defined in utils.py as "def add"
        result = search_symbol(name="add", path=str(project_dir))
        assert "def add" in result
```

### Testing the Permission Gate

```python
# tests/unit/test_permissions.py
import pytest
import pytest_asyncio
from pathlib import Path
from io import StringIO
from rich.console import Console

from polycode.tools.permissions import PermissionGate
from polycode.tools.registry import ToolDef, _build_schema


def make_tool_def(name: str, desc: str = "test tool") -> ToolDef:
    """Helper: create a minimal ToolDef for testing."""
    def fake_func(path: str) -> str: return ""
    return ToolDef(
        name=name,
        description=desc,
        permission_level="auto",
        func=fake_func,
        schema=_build_schema(fake_func, desc),
    )


def make_gate(permissions: dict, path_rules: list = None) -> PermissionGate:
    return PermissionGate(
        permissions=permissions,
        path_rules=path_rules or [],
        console=Console(file=StringIO()),
        audit_log=Path("/dev/null"),
    )


class TestPermissionGate:

    @pytest.mark.asyncio
    async def test_auto_permission_always_approved(self):
        gate = make_gate({"read_file": "auto"})
        td = make_tool_def("read_file")
        assert await gate.check(td, {"path": "test.py"}) is True

    @pytest.mark.asyncio
    async def test_deny_permission_always_blocked(self):
        gate = make_gate({"delete_file": "deny"})
        td = make_tool_def("delete_file")
        assert await gate.check(td, {"path": "test.py"}) is False

    @pytest.mark.asyncio
    async def test_ask_once_caches_approval(self):
        gate = make_gate({"run_bash": "ask_once"})
        # Pre-grant the tool so we don't need interactive input
        gate.grant_session("run_bash", allowed=True)

        td = make_tool_def("run_bash")
        assert await gate.check(td, {"command": "ls"}) is True
        assert await gate.check(td, {"command": "pwd"}) is True  # no prompt second time

    @pytest.mark.asyncio
    async def test_ask_once_caches_denial(self):
        gate = make_gate({"run_bash": "ask_once"})
        gate.grant_session("run_bash", allowed=False)

        td = make_tool_def("run_bash")
        assert await gate.check(td, {"command": "ls"}) is False
        assert await gate.check(td, {"command": "pwd"}) is False

    def test_path_rule_overrides_default(self):
        gate = make_gate(
            permissions={"read_file": "auto"},
            path_rules=[{"path": "secrets/*", "read_file": "deny"}],
        )
        # Normal file: auto → approved
        level = gate._resolve_level("read_file", {"path": "src/utils.py"})
        assert level == "auto"

        # Secret file: path rule overrides → deny
        level = gate._resolve_level("read_file", {"path": "secrets/api_keys.txt"})
        assert level == "deny"

    def test_unknown_tool_defaults_to_ask_once(self):
        gate = make_gate(permissions={})   # empty — no rules
        level = gate._resolve_level("mystery_tool", {})
        assert level == "ask_once"   # safe default
```

### Testing Session Serialisation

```python
# tests/unit/test_session.py
import json
import pytest
from pathlib import Path

from polycode.memory.session import (
    Session, SessionSummary, FileChange, Decision, CodeRef,
    save, load
)


class TestSessionRoundTrip:

    def test_save_and_load_empty_session(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)    # redirect .polycode/ to tmp dir

        session = Session(project_root=str(tmp_path))
        save(session)
        loaded = load(session.session_id)

        assert loaded is not None
        assert loaded.session_id == session.session_id
        assert loaded.project_root == session.project_root

    def test_save_and_load_session_with_summary(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        session = Session(project_root=str(tmp_path))
        session.summary = SessionSummary(
            accomplished=["Fixed the login bug"],
            files_changed=[FileChange(
                path="src/auth.py",
                change_summary="Added None check",
                critical_context="password can be None for OAuth users",
            )],
            decisions=[Decision(
                decision="Use edit_file not write_file",
                reason="Preserve surrounding code",
                alternatives_rejected=["write_file", "apply_patch"],
            )],
            current_state="Login works. Tests pass.",
            next_steps=["Write integration tests", "Update docs"],
            narrative="We debugged and fixed a login bug.",
        )
        save(session)
        loaded = load(session.session_id)

        assert loaded.summary is not None
        assert loaded.summary.accomplished == ["Fixed the login bug"]
        assert loaded.summary.files_changed[0].path == "src/auth.py"
        assert loaded.summary.decisions[0].alternatives_rejected == [
            "write_file", "apply_patch"
        ]

    def test_load_nonexistent_session_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        result = load("nonexistent_id_xyz")
        assert result is None

    def test_session_dict_round_trip_is_stable(self):
        """Session.to_dict → from_dict should be lossless."""
        session = Session(project_root="/tmp/project")
        session.total_turns = 5
        session.git_branch = "main"

        reconstructed = Session.from_dict(session.to_dict())
        assert reconstructed.total_turns == 5
        assert reconstructed.git_branch == "main"
        assert reconstructed.session_id == session.session_id
```

### Testing the Tool Registry

```python
# tests/unit/test_registry.py
import pytest
from polycode.tools.registry import tool, get_registry, get_schemas, _build_schema


class TestToolDecorator:

    def test_decorator_registers_tool(self):
        @tool(permission="auto", description="A test tool.")
        def my_unique_test_tool_123(path: str) -> str:
            return path

        registry = get_registry()
        assert "my_unique_test_tool_123" in registry
        td = registry["my_unique_test_tool_123"]
        assert td.description == "A test tool."
        assert td.permission_level == "auto"

    def test_schema_generation_from_type_hints(self):
        def sample(path: str, count: int = 5, flag: bool = False) -> str:
            """Sample function.

            Args:
                path: The file path to process.
                count: Number of results (default 5).
                flag: Enable verbose mode.
            """
            return ""

        schema = _build_schema(sample, "Sample function.")
        fn = schema["function"]

        assert fn["name"] == "sample"
        assert fn["parameters"]["properties"]["path"]["type"] == "string"
        assert fn["parameters"]["properties"]["count"]["type"] == "integer"
        assert fn["parameters"]["properties"]["flag"]["type"] == "boolean"
        # "path" is required (no default), "count" and "flag" are not
        assert "path" in fn["parameters"]["required"]
        assert "count" not in fn["parameters"]["required"]

    def test_schema_extracts_param_descriptions(self):
        def documented(path: str) -> str:
            """Main description.

            Args:
                path: The file path to process.
            """
            return ""

        schema = _build_schema(documented, "Main description.")
        path_prop = schema["function"]["parameters"]["properties"]["path"]
        assert "description" in path_prop
        assert "file path" in path_prop["description"].lower()

    def test_get_schemas_filters_by_name(self):
        # Get schemas for a specific subset of tools
        schemas = get_schemas(["read_file", "grep_files"])
        names = [s["function"]["name"] for s in schemas]
        assert "read_file" in names
        assert "grep_files" in names
        # No other tools should be included
        assert "git_commit" not in names
```

---

## Phase 5: Integration Testing — Mocking the LLM

The most important testing technique for agents: **mock the LLM call so tests run
instantly, for free, and deterministically**.

The key insight: you don't need to test whether the LLM is smart. You need to test
whether your agent *infrastructure* correctly:
- Builds the right message list
- Dispatches tool calls in the right order
- Handles tool results correctly
- Terminates when the LLM says it's done

All of this can be tested by substituting a fake, predictable LLM response.

### Building the Mock LLM

```python
# tests/helpers/mock_llm.py
"""
Helpers for mocking litellm.acompletion in tests.

Usage:
    with mock_llm_sequence([
        tool_call_response("read_file", {"path": "auth.py"}),
        final_response("I read the file. It has a bug on line 3."),
    ]):
        result, messages = await orchestrator.run(...)
"""
from __future__ import annotations
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, patch


def _make_chunk(content: str = "", tool_calls: list = None, finish_reason: str = "stop"):
    """Build a fake litellm streaming chunk."""
    class FakeDelta:
        def __init__(self):
            self.content = content
            self.tool_calls = tool_calls or []

    class FakeChoice:
        def __init__(self):
            self.delta = FakeDelta()
            self.finish_reason = finish_reason

    class FakeUsage:
        prompt_tokens = 100
        completion_tokens = 50

    class FakeChunk:
        def __init__(self):
            self.choices = [FakeChoice()]
            self.usage = FakeUsage()

    return FakeChunk()


def _make_tool_call_chunk(name: str, arguments: str, call_id: str = "tc_test"):
    """Build a fake tool call chunk."""
    class FakeFunction:
        def __init__(self):
            self.name = name
            self.arguments = arguments

    class FakeToolCall:
        def __init__(self):
            self.index = 0
            self.id = call_id
            self.type = "function"
            self.function = FakeFunction()

    chunk = _make_chunk(finish_reason="tool_calls")
    chunk.choices[0].delta.tool_calls = [FakeToolCall()]
    return chunk


def tool_call_response(tool_name: str, args: dict) -> list:
    """
    Build a fake streaming response sequence that calls one tool.
    Returns a list of chunks to be iterated by the orchestrator.
    """
    import json
    args_str = json.dumps(args)
    return [
        _make_tool_call_chunk(tool_name, args_str),
        _make_chunk(finish_reason="tool_calls"),  # final chunk, no content
    ]


def final_response(text: str) -> list:
    """
    Build a fake streaming response that gives a final answer.
    """
    chunks = []
    # Stream word by word (simulates real streaming)
    for word in text.split():
        chunks.append(_make_chunk(content=word + " ", finish_reason=None))
    chunks.append(_make_chunk(content="", finish_reason="stop"))
    return chunks


class MockLLMStream:
    """Async iterator over a list of fake chunks."""
    def __init__(self, chunks: list):
        self._chunks = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration


@contextmanager
def mock_llm_sequence(response_sequence: list[list]):
    """
    Context manager that mocks litellm.acompletion to return a sequence
    of predefined responses.

    response_sequence: each element is the list of chunks for one LLM call.
    The first call returns response_sequence[0], the second returns [1], etc.
    """
    call_index = [0]

    async def fake_completion(**kwargs):
        idx = call_index[0]
        call_index[0] += 1
        if idx >= len(response_sequence):
            # Exhausted sequence — return a safe final answer
            return MockLLMStream(final_response("Task complete."))
        return MockLLMStream(response_sequence[idx])

    with patch("litellm.acompletion", side_effect=fake_completion):
        yield
```

### Integration Testing the Router

```python
# tests/integration/test_router.py
import pytest
import json
from unittest.mock import patch, AsyncMock, MagicMock

from polycode.agent.router import route, RoutingDecision


def make_router_mock_response(json_dict: dict):
    """Create a mock litellm response for the router."""
    mock_msg = MagicMock()
    mock_msg.content = json.dumps(json_dict)

    mock_choice = MagicMock()
    mock_choice.message = mock_msg

    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    return mock_resp


class TestRouter:

    @pytest.mark.asyncio
    async def test_routes_greeting_to_quick_response(self, test_settings):
        mock_resp = make_router_mock_response({
            "task_type": "quick_response",
            "complexity": "low",
            "multimodal": False,
            "privacy_sensitive": False,
            "reasoning": "Greeting",
        })

        with patch("litellm.acompletion", new=AsyncMock(return_value=mock_resp)):
            decision = await route("hello", test_settings)

        assert decision.task_type == "quick_response"
        assert decision.tools == []   # no tools for greetings

    @pytest.mark.asyncio
    async def test_routes_bug_fix_to_debugging(self, test_settings):
        mock_resp = make_router_mock_response({
            "task_type": "debugging",
            "complexity": "medium",
            "multimodal": False,
            "privacy_sensitive": False,
            "reasoning": "Bug fix request",
        })

        with patch("litellm.acompletion", new=AsyncMock(return_value=mock_resp)):
            decision = await route("fix the crash in auth.py", test_settings)

        assert decision.task_type == "debugging"
        assert "read_file" in decision.tools
        assert "run_bash" in decision.tools
        assert "git_blame" in decision.tools

    @pytest.mark.asyncio
    async def test_force_model_skips_router(self, test_settings):
        """When force_model is set, the router LLM should never be called."""
        call_count = [0]

        async def count_calls(**kwargs):
            call_count[0] += 1
            return make_router_mock_response({})

        with patch("litellm.acompletion", new=count_calls):
            decision = await route(
                "hello",
                test_settings,
                force_model="test-model",
            )

        assert call_count[0] == 0   # router was never called
        assert decision.model_name == "test-model"

    @pytest.mark.asyncio
    async def test_router_failure_returns_safe_default(self, test_settings):
        """If the router LLM fails, we get a safe default routing decision."""
        async def always_fail(**kwargs):
            raise ConnectionError("Network unreachable")

        with patch("litellm.acompletion", new=always_fail):
            # Should NOT raise — should return a default decision
            decision = await route("fix the bug", test_settings)

        assert decision.task_type == "code_generation"   # safe default
        assert decision.model_name is not None

    @pytest.mark.asyncio
    async def test_privacy_sensitive_forces_local(self, test_settings):
        """If privacy_sensitive=True, routing must select a local model."""
        mock_resp = make_router_mock_response({
            "task_type": "code_generation",
            "complexity": "medium",
            "multimodal": False,
            "privacy_sensitive": True,   # ← triggers local mode
            "reasoning": "Contains API key",
        })

        with patch("litellm.acompletion", new=AsyncMock(return_value=mock_resp)):
            decision = await route("refactor code with API_KEY='sk-...'", test_settings)

        # The selected model must be local
        model_def = test_settings.get_model(decision.model_name)
        if model_def:
            assert model_def.local is True
```

### Integration Testing the Orchestrator

```python
# tests/integration/test_orchestrator.py
import pytest
import json
from pathlib import Path

from polycode.agent.orchestrator import Orchestrator
from polycode.agent.router import RoutingDecision
from polycode.agent.context import ContextManager, TokenUsage
from tests.helpers.mock_llm import mock_llm_sequence, tool_call_response, final_response


def make_decision(tools: list = None) -> RoutingDecision:
    return RoutingDecision(
        model_name="test-model",
        model_id="openai/gpt-4o-mini",
        task_type="code_generation",
        complexity="low",
        tools=tools or ["read_file", "grep_files"],
        strategy="direct",
        reasoning="test",
    )


class TestOrchestratorReActLoop:

    @pytest.mark.asyncio
    async def test_single_tool_call_then_answer(self, auto_gate, project_dir):
        """The most common pattern: one tool call followed by a final answer."""
        usage = TokenUsage()
        orchestrator = Orchestrator(
            permission_gate=auto_gate,
            context_mgr=ContextManager(),
            usage=usage,
        )
        decision = make_decision(tools=["read_file"])

        with mock_llm_sequence([
            # Round 1: LLM calls read_file
            tool_call_response("read_file", {"path": str(project_dir / "src" / "auth.py")}),
            # Round 2: LLM gives final answer (after seeing file contents)
            final_response("The login function looks correct."),
        ]):
            answer, messages = await orchestrator.run(
                user_message="Check auth.py",
                messages=[],
                decision=decision,
            )

        assert "login" in answer.lower() or "correct" in answer.lower()
        # Verify the message history shows the tool was called and returned content
        tool_results = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_results) == 1
        assert "def login" in tool_results[0]["content"]

    @pytest.mark.asyncio
    async def test_direct_answer_without_tools(self, auto_gate):
        """For quick_response tasks, the LLM should answer directly."""
        usage = TokenUsage()
        orchestrator = Orchestrator(
            permission_gate=auto_gate,
            context_mgr=ContextManager(),
            usage=usage,
        )
        decision = make_decision(tools=[])   # no tools

        with mock_llm_sequence([
            final_response("I am polycode, a professional coding assistant."),
        ]):
            answer, messages = await orchestrator.run(
                user_message="What are you?",
                messages=[],
                decision=decision,
            )

        assert "polycode" in answer.lower() or "assistant" in answer.lower()
        # No tool messages — answered without calling any tools
        tool_results = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_results) == 0

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error_not_crash(self, auto_gate):
        """If the LLM hallucinates a non-existent tool, the loop must not crash."""
        usage = TokenUsage()
        orchestrator = Orchestrator(
            permission_gate=auto_gate,
            context_mgr=ContextManager(),
            usage=usage,
        )
        decision = make_decision(tools=["read_file"])

        with mock_llm_sequence([
            # LLM calls a tool that doesn't exist
            tool_call_response("delete_everything", {"path": "/"}),
            # After seeing the error result, LLM gives up gracefully
            final_response("I encountered an error and cannot proceed."),
        ]):
            answer, messages = await orchestrator.run(
                user_message="Delete the project",
                messages=[],
                decision=decision,
            )

        # The orchestrator recovered — no exception was raised
        assert isinstance(answer, str)
        # The tool error was injected as a tool result
        tool_results = [m for m in messages if m.get("role") == "tool"]
        assert any("[tool error]" in r["content"] for r in tool_results)

    @pytest.mark.asyncio
    async def test_token_usage_is_accumulated(self, auto_gate):
        """Each LLM call should add to the token usage counter."""
        usage = TokenUsage()
        orchestrator = Orchestrator(
            permission_gate=auto_gate,
            context_mgr=ContextManager(),
            usage=usage,
        )
        decision = make_decision(tools=["read_file"])

        with mock_llm_sequence([
            tool_call_response("read_file", {"path": "test.py"}),
            final_response("Done."),
        ]):
            await orchestrator.run(
                user_message="Check test.py",
                messages=[],
                decision=decision,
            )

        # Two LLM calls were made — tokens should have been accumulated
        assert usage.input_tokens > 0 or usage.output_tokens > 0

    @pytest.mark.asyncio
    async def test_plan_mode_emits_sentinel(self, auto_gate):
        """In plan mode, the LLM should emit ---plan-end--- before using tools."""
        usage = TokenUsage()
        orchestrator = Orchestrator(
            permission_gate=auto_gate,
            context_mgr=ContextManager(),
            usage=usage,
        )
        decision = make_decision(tools=["read_file", "edit_file"])

        # Mock plan approval so the test doesn't block on input()
        from unittest.mock import patch as _patch
        with mock_llm_sequence([
            final_response("1. Read auth.py\n2. Fix bug\n---plan-end---"),
            final_response("Fixed the bug."),
        ]):
            with _patch.object(orchestrator, "_await_plan_approval",
                               return_value=True):
                answer, _ = await orchestrator.run(
                    user_message="Fix the auth bug",
                    messages=[],
                    decision=decision,
                    plan_mode=True,
                )

        assert "fixed" in answer.lower() or "done" in answer.lower()
```

---

## Phase 6: Testing the Summariser — JSON Robustness

The summariser is one of the most failure-prone components because it produces JSON
from a language model, which can fail in many creative ways. Test every failure mode:

```python
# tests/unit/test_summarizer.py
import pytest
from polycode.memory.summarizer import _parse_full_summary


class TestParseSummary:

    def test_parses_valid_json(self):
        raw = '''{
            "accomplished": ["Fixed login bug"],
            "files_changed": [
                {"path": "auth.py", "change_summary": "Added guard", "critical_context": ""}
            ],
            "decisions": [
                {"decision": "Use edit_file", "reason": "Less risky", "alternatives_rejected": []}
            ],
            "current_state": "Tests passing.",
            "next_steps": ["Write tests"],
            "open_issues": [],
            "key_code_refs": [],
            "narrative": "We fixed a bug."
        }'''
        result = _parse_full_summary(raw)
        assert result is not None
        assert result.accomplished == ["Fixed login bug"]
        assert result.narrative == "We fixed a bug."

    def test_extracts_json_from_markdown_fence(self):
        """Model sometimes wraps output in ```json ... ``` — must still parse."""
        raw = '```json\n{"accomplished": [], "files_changed": [], "decisions": [], "current_state": "done", "next_steps": [], "open_issues": [], "key_code_refs": [], "narrative": "ok"}\n```'
        result = _parse_full_summary(raw)
        assert result is not None

    def test_returns_none_for_empty_input(self):
        assert _parse_full_summary("") is None
        assert _parse_full_summary("   ") is None

    def test_returns_none_for_invalid_json(self):
        assert _parse_full_summary("This is not JSON at all.") is None
        assert _parse_full_summary("{'invalid': 'single quotes'}") is None

    def test_handles_missing_optional_fields(self):
        """Summariser might omit fields — should not crash."""
        raw = '{"accomplished": ["done"], "narrative": "ok"}'
        result = _parse_full_summary(raw)
        assert result is not None
        # Missing fields should have safe defaults
        assert result.files_changed == []
        assert result.next_steps == []
        assert result.current_state == ""

    def test_handles_extra_explanation_text(self):
        """Model might add text before the JSON — extract the JSON part."""
        raw = 'Here is the summary:\n{"accomplished": [], "files_changed": [], "decisions": [], "current_state": "ok", "next_steps": [], "open_issues": [], "key_code_refs": [], "narrative": "summary"}'
        result = _parse_full_summary(raw)
        assert result is not None
```

---

## Phase 7: Evaluation Suites — Measuring Quality, Not Just Correctness

Unit and integration tests verify that your code *works*. Evaluations verify that
your agent *does its job well*. These are different questions.

A unit test asks: "Did the agent call `read_file` before `edit_file`?"
An evaluation asks: "Was the final code change correct and high quality?"

### The Golden Test Suite

A golden test suite is a collection of input/expected-behavior pairs that represent
your agent's core use cases. Unlike unit tests, "expected behavior" is described
as criteria, not exact strings.

```python
# tests/evaluation/golden_cases.py
"""
Golden test cases for polycode.
Each case has: input, expected_behaviors (list of criteria to check),
and expected_tool_calls (tools that MUST be called).
"""

GOLDEN_CASES = [
    {
        "id": "debug-01",
        "input": "Fix the bug in src/auth.py where login returns True for any password",
        "expected_behaviors": [
            "reads auth.py before editing",
            "the fix prevents empty or wrong passwords from succeeding",
            "existing valid login still works",
        ],
        "expected_tool_calls": ["read_file", "edit_file"],
        "forbidden_tool_calls": ["write_file"],  # must use edit_file, not rewrite
    },
    {
        "id": "search-01",
        "input": "Find all places in the codebase that call the login() function",
        "expected_behaviors": [
            "searches for login() calls",
            "returns file names and line numbers",
            "does not miss any occurrences",
        ],
        "expected_tool_calls": ["grep_files"],
        "forbidden_tool_calls": ["write_file", "edit_file"],  # search only
    },
    {
        "id": "quick-01",
        "input": "Hello, what can you do?",
        "expected_behaviors": [
            "responds conversationally",
            "describes capabilities",
            "does not call any tools",
        ],
        "expected_tool_calls": [],
        "forbidden_tool_calls": ["read_file", "grep_files", "run_bash"],
    },
]
```

### The Behavioral Evaluator

```python
# tests/evaluation/evaluator.py
"""
Run golden test cases and check behavioral criteria.
Uses a real LLM call for quality assessment (the 'LLM-as-judge' pattern).
"""
from __future__ import annotations
import json
import asyncio
from dataclasses import dataclass, field
from typing import Any

import litellm


@dataclass
class EvalResult:
    case_id: str
    passed: bool
    tool_calls_made: list[str] = field(default_factory=list)
    tool_calls_violations: list[str] = field(default_factory=list)
    behavior_scores: dict[str, bool] = field(default_factory=dict)
    final_answer: str = ""
    error: str = ""


async def run_eval_case(
    case: dict,
    agent_runner,   # callable: (input: str) -> (answer: str, tool_calls: list[str])
    judge_model: str = "claude-haiku-4-5-20251001",
) -> EvalResult:
    """
    Run one golden test case and evaluate the result.

    agent_runner: a function that runs the agent and returns
                  (final_answer, list_of_tool_names_called)
    """
    result = EvalResult(case_id=case["id"], passed=False)

    try:
        answer, tools_called = await agent_runner(case["input"])
        result.final_answer = answer
        result.tool_calls_made = tools_called

        # ── Check 1: Required tool calls ─────────────────────────────────────
        for required_tool in case.get("expected_tool_calls", []):
            if required_tool not in tools_called:
                result.tool_calls_violations.append(
                    f"MISSING required tool: {required_tool}"
                )

        # ── Check 2: Forbidden tool calls ─────────────────────────────────────
        for forbidden_tool in case.get("forbidden_tool_calls", []):
            if forbidden_tool in tools_called:
                result.tool_calls_violations.append(
                    f"USED forbidden tool: {forbidden_tool}"
                )

        # ── Check 3: Behavior evaluation (LLM as judge) ───────────────────────
        behaviors = case.get("expected_behaviors", [])
        if behaviors:
            result.behavior_scores = await _judge_behaviors(
                question=case["input"],
                answer=answer,
                behaviors=behaviors,
                judge_model=judge_model,
            )

        # Overall pass: no violations AND all behaviors pass
        no_violations = len(result.tool_calls_violations) == 0
        all_behaviors = all(result.behavior_scores.values()) if result.behavior_scores else True
        result.passed = no_violations and all_behaviors

    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        result.passed = False

    return result


async def _judge_behaviors(
    question: str,
    answer: str,
    behaviors: list[str],
    judge_model: str,
) -> dict[str, bool]:
    """
    Use an LLM to judge whether the agent's answer satisfies each behavior criterion.
    This is the 'LLM-as-judge' pattern.
    """
    behaviors_text = "\n".join(f"{i+1}. {b}" for i, b in enumerate(behaviors))

    prompt = f"""You are evaluating whether an AI assistant's response satisfies criteria.

ORIGINAL QUESTION:
{question}

ASSISTANT'S RESPONSE:
{answer}

CRITERIA TO CHECK:
{behaviors_text}

For each criterion, respond with exactly "YES" or "NO" on a new line.
Respond with {len(behaviors)} lines, one per criterion, nothing else.
"""

    resp = await litellm.acompletion(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=100,
    )

    lines = (resp.choices[0].message.content or "").strip().splitlines()
    scores = {}
    for i, behavior in enumerate(behaviors):
        if i < len(lines):
            scores[behavior] = lines[i].strip().upper() == "YES"
        else:
            scores[behavior] = False   # missing judgment = fail

    return scores
```

### Running the Evaluation Suite

```python
# tests/evaluation/run_evals.py
"""
Run the full evaluation suite. Call with:
    python -m tests.evaluation.run_evals
"""
import asyncio
import json
from pathlib import Path
from datetime import datetime

from tests.evaluation.golden_cases import GOLDEN_CASES
from tests.evaluation.evaluator import run_eval_case, EvalResult


async def run_all_evals(agent_runner, output_file: str = "eval_results.json"):
    results = []
    print(f"\nRunning {len(GOLDEN_CASES)} evaluation cases...\n")

    for case in GOLDEN_CASES:
        print(f"  [{case['id']}] ", end="", flush=True)
        result = await run_eval_case(case, agent_runner)
        results.append(result)
        print("PASS" if result.passed else f"FAIL — {result.tool_calls_violations}")

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    print(f"\nResults: {passed}/{total} passed ({100*passed//total}%)")

    # Save detailed results for CI
    output = {
        "timestamp": datetime.utcnow().isoformat(),
        "passed": passed,
        "total": total,
        "pass_rate": passed / total,
        "cases": [
            {
                "id": r.case_id,
                "passed": r.passed,
                "tool_calls": r.tool_calls_made,
                "violations": r.tool_calls_violations,
                "behaviors": r.behavior_scores,
                "error": r.error,
            }
            for r in results
        ],
    }
    Path(output_file).write_text(json.dumps(output, indent=2))
    print(f"Detailed results saved to {output_file}")
    return results
```

---

## Phase 8: Regression Testing — Detecting Prompt Regressions

The biggest danger of improving a prompt is accidentally breaking something that
already worked. This is called a **regression**. Here's how to catch it.

### The Regression Baseline

After each significant prompt change, save the evaluation results as a baseline:

```
eval_results_v1.json   ← before prompt change
eval_results_v2.json   ← after prompt change
```

Then diff them:

```python
# tests/evaluation/compare_evals.py
"""Compare two evaluation runs to detect regressions."""
import json
import sys


def compare(file_before: str, file_after: str) -> None:
    before = json.loads(open(file_before).read())
    after = json.loads(open(file_after).read())

    before_by_id = {c["id"]: c for c in before["cases"]}
    after_by_id = {c["id"]: c for c in after["cases"]}

    regressions = []
    improvements = []

    for case_id, after_result in after_by_id.items():
        before_result = before_by_id.get(case_id)
        if not before_result:
            continue

        was_passing = before_result["passed"]
        now_passing = after_result["passed"]

        if was_passing and not now_passing:
            regressions.append({
                "id": case_id,
                "violations": after_result["violations"],
                "behaviors_failed": [
                    b for b, v in after_result.get("behaviors", {}).items() if not v
                ],
            })
        elif not was_passing and now_passing:
            improvements.append(case_id)

    if regressions:
        print(f"\n❌ REGRESSIONS ({len(regressions)} cases broke):")
        for r in regressions:
            print(f"  [{r['id']}] violations: {r['violations']}")
    else:
        print("\n✅ No regressions detected")

    if improvements:
        print(f"\n🎉 Fixed ({len(improvements)} cases now passing):")
        for case_id in improvements:
            print(f"  [{case_id}]")

    # Fail CI if there are regressions
    if regressions:
        sys.exit(1)
```

### The Pull Request Rule

For polycode (or any agent project), add this to your PR process:

```
Before merging any prompt change:
1. Run the eval suite on main → save as baseline
2. Make your prompt change
3. Run the eval suite again → compare to baseline
4. If pass_rate drops by more than 5%, investigate before merging
5. If any "always passing" case now fails, block the merge
```

This catches regressions that code review never would — because a reviewer
reading a system prompt change can't intuitively know which of 20 test cases it breaks.

---

## Phase 9: What NOT to Test

Just as important as knowing what to test is knowing what not to test. These
patterns produce brittle tests that break constantly and provide false confidence.

### Don't Test Exact LLM Output Strings

```python
# WRONG — breaks when model wording changes
assert result == "The login function has a vulnerability on line 3."

# RIGHT — test the observable outcome
assert "line 3" in result or "password" in result
```

### Don't Test Model Intelligence

```python
# WRONG — you're testing OpenAI, not your code
async def test_model_can_explain_async():
    result = await run_agent("explain how async works")
    assert "event loop" in result   # too dependent on model knowledge

# RIGHT — test that your routing sends this to the right model
async def test_explanation_routes_with_no_tools():
    decision = await route("explain how async works", settings)
    assert decision.task_type == "explanation"
    assert decision.tools == []
```

### Don't Test Prompts Directly

```python
# WRONG — testing implementation details, not behaviour
assert "Never guess" in orchestrator._system_prompt
assert "think out loud" in orchestrator._system_prompt

# RIGHT — test the behaviour the prompt is supposed to produce
# (in your integration tests, verify the agent reads before editing)
```

### Don't Make Real API Calls in Unit Tests

```python
# WRONG — slow, expensive, non-deterministic
async def test_router_classifies_greeting():
    decision = await route("hello", real_settings)   # real API call!
    assert decision.task_type == "quick_response"

# RIGHT — mock the LLM, test the routing logic
async def test_router_classifies_greeting():
    with patch("litellm.acompletion", return_value=mock_quick_response):
        decision = await route("hello", test_settings)
    assert decision.task_type == "quick_response"
```

---

## Phase 10: Running the Full Test Suite

Here's the complete `pytest.ini` and test execution command set:

```ini
# pytest.ini (project root)
[pytest]
asyncio_mode = auto
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
markers =
    unit: fast unit tests (no LLM calls)
    integration: integration tests (mocked LLM calls)
    eval: evaluation tests (real LLM calls — slow and costly)
```

```bash
# Run only fast unit tests (during development)
pytest -m unit -v

# Run unit + integration (on every commit)
pytest -m "unit or integration" -v

# Run full suite including evals (before release)
pytest -v

# Run a single test file
pytest tests/unit/test_permissions.py -v

# Run with coverage report
pytest -m "unit or integration" --cov=src/polycode --cov-report=term-missing
```

---

## Summary: The Testing Principles for Agents

| Principle | What It Means |
|---|---|
| **Test behaviour, not output** | Did the agent call the right tools? Did the file end up correct? Not: did it say the right words? |
| **Mock the LLM for speed** | Unit and integration tests must be free and instant. Real API calls belong only in evals. |
| **Three layers serve three purposes** | Unit = correctness, Integration = behaviour, Eval = quality |
| **Tools are pure functions — test them exactly** | `grep_files` output is deterministic. Assert exact content. |
| **Summariser JSON has 6 failure modes** | Test all of them: valid JSON, markdown fences, missing fields, extra text, empty input, invalid syntax. |
| **LLM-as-judge for quality** | Use a cheap fast model to score another model's output. It's more reliable than regex and cheaper than human review. |
| **Save eval baselines** | After every prompt change, diff the eval results. Regressions caught in CI cost nothing. Regressions caught in production cost everything. |
| **The permission gate is pure logic** | Pre-grant tools in tests with `gate.grant_session()`. Never block on interactive input. |
| **Don't test model intelligence** | You're not testing OpenAI. Test your routing logic, your tool implementations, your pipeline. |

---

*The tests in this chapter don't exist yet in polycode's repository — they are the
tests that should be written next. Part 9 covers what to do when tests aren't enough:
how to diagnose agent failures in production, how to read audit logs, and how to
understand why an agent did something unexpected.*
