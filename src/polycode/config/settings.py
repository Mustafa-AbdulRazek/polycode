"""
Layered settings: environment variables → .env file → defaults.
All polycode configuration flows through this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ── Per-model definition ──────────────────────────────────────────────────────

class ModelDef:
    """Parsed entry from models.yaml."""

    def __init__(self, name: str, data: dict[str, Any]) -> None:
        self.name = name
        self.model: str = data["model"]
        self.provider: str = data.get("provider", "unknown")
        self.context_window: int = data.get("context_window", 8192)
        self.strengths: list[str] = data.get("strengths", [])
        self.cost_tier: str = data.get("cost_tier", "medium")
        self.local: bool = data.get("local", False)
        self.is_default: bool = data.get("default", False)


# ── Routing config ────────────────────────────────────────────────────────────

class RoutingConfig:
    def __init__(self, data: dict[str, Any]) -> None:
        self.router_model: str = data.get("router_model", "claude-haiku")
        self.local_router_model: str = data.get("local_router_model", "qwen-coder-7b")
        self.summarizer_model: str = data.get("summarizer_model", "claude-haiku")
        self.local_summarizer_model: str = data.get("local_summarizer_model", "qwen-coder-7b")
        self.rules: list[dict[str, Any]] = data.get("rules", [])
        self.fallback_chain: list[str] = data.get("fallback_chain", [])
        self.local_fallback_chain: list[str] = data.get("local_fallback_chain", ["qwen-coder-7b", "gemma4"])
        cost_guard = data.get("cost_guard", {})
        self.daily_budget_usd: float = cost_guard.get("daily_budget_usd", 10.0)
        self.at_80_percent: str = cost_guard.get("at_80_percent", "downgrade_one_tier")
        self.at_95_percent: str = cost_guard.get("at_95_percent", "local_only")


# ── Main settings ─────────────────────────────────────────────────────────────

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="POLYCODE_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API keys (no POLYCODE_ prefix — standard env var names)
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    together_api_key: str = Field(default="", alias="TOGETHER_API_KEY")
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    github_token: str = Field(default="", alias="GITHUB_TOKEN")
    gitlab_token: str = Field(default="", alias="GITLAB_TOKEN")
    ollama_api_base: str = Field(
        default="http://localhost:11434", alias="OLLAMA_API_BASE"
    )
    ollama_models: str = Field(default="", alias="OLLAMA_MODELS")

    # polycode behaviour (POLYCODE_ prefix via env_prefix)
    daily_budget: float = Field(default=10.0)
    local_mode: bool = Field(default=False)
    sandbox_mode: bool = Field(default=False)
    default_model: str = Field(default="")

    # Permission defaults per tool category
    permissions: dict[str, str] = Field(
        default={
            "read_file": "auto",
            "read_lines": "auto",
            "write_file": "ask_once",
            "edit_file": "ask_once",
            "apply_patch": "ask_once",
            "delete_file": "always_ask",
            "move_file": "ask_once",
            "run_bash": "ask_once",
            "run_in_sandbox": "auto",
            "git_commit": "always_ask",
            "git_push": "always_ask",
            "git_branch": "ask_once",
            "docker_run": "ask_once",
            "docker_build": "ask_once",
            "db_execute": "always_ask",
            "gh_create_pr": "always_ask",
            "gh_post_review": "always_ask",
            "gh_create_issue": "always_ask",
            "http_request": "ask_once",
        }
    )

    # Path-based permission overrides (ordered, first match wins)
    permission_path_rules: list[dict[str, str]] = Field(default=[])

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="POLYCODE_",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # ── Derived (loaded after init) ───────────────────────────────────────────
    _models: dict[str, ModelDef] = {}
    _routing: RoutingConfig | None = None
    _models_yaml_path: Path = Path("models.yaml")

    def load_models_yaml(self, path: Path | None = None) -> None:
        """Load and parse models.yaml. Called once at startup."""
        yaml_path = path or self._models_yaml_path
        if not yaml_path.exists():
            yaml_path = Path(__file__).parent.parent.parent.parent / "models.yaml"
        if not yaml_path.exists():
            return

        with yaml_path.open() as f:
            data = yaml.safe_load(f)

        for name, cfg in (data.get("models") or {}).items():
            self._models[name] = ModelDef(name, cfg)

        if "routing" in data:
            self._routing = RoutingConfig(data["routing"])

    @property
    def models(self) -> dict[str, ModelDef]:
        return self._models

    @property
    def routing(self) -> RoutingConfig:
        if self._routing is None:
            return RoutingConfig({})
        return self._routing

    def get_model(self, name: str) -> ModelDef | None:
        return self._models.get(name)

    def default_model_def(self) -> ModelDef | None:
        """Return the default model, preferring explicit default flag."""
        if self.default_model and self.default_model in self._models:
            return self._models[self.default_model]
        for m in self._models.values():
            if m.is_default:
                return m
        # Fallback: first non-local model
        for m in self._models.values():
            if not m.local:
                return m
        # Fallback: first model
        return next(iter(self._models.values()), None)

    def local_model_names(self) -> list[str]:
        return [n for n, m in self._models.items() if m.local]

    def export_env_vars(self) -> None:
        """Set API keys as environment variables for LiteLLM."""
        import os

        # Silence LiteLLM's feedback URL banners and info messages
        os.environ.setdefault("LITELLM_LOG", "ERROR")
        try:
            import litellm as _ll
            _ll.suppress_debug_messages = True
            _ll.set_verbose = False
        except Exception:
            pass

        mapping = {
            "ANTHROPIC_API_KEY": self.anthropic_api_key,
            "OPENAI_API_KEY": self.openai_api_key,
            "TOGETHER_API_KEY": self.together_api_key,
            "DEEPSEEK_API_KEY": self.deepseek_api_key,
            "GOOGLE_API_KEY": self.google_api_key,
            "GITHUB_TOKEN": self.github_token,
            "GITLAB_TOKEN": self.gitlab_token,
            "OLLAMA_API_BASE": self.ollama_api_base,
            "OLLAMA_MODELS": self.ollama_models,
        }
        for key, val in mapping.items():
            if val:
                os.environ[key] = val


# ── Singleton ─────────────────────────────────────────────────────────────────

_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.load_models_yaml()
        _settings.export_env_vars()
    return _settings
