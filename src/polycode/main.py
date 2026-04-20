"""
polycode — entry point.

Usage:
    polycode [OPTIONS] [PROMPT]

Examples:
    polycode                          # interactive REPL
    polycode --resume                 # resume most recent session
    polycode --resume abc123          # resume specific session
    polycode --model qwen-coder-7b    # force a specific model
    polycode --local                  # local models only (no API)
    polycode --sandbox                # route bash through Docker
    polycode "Fix the bug in auth.py" # one-shot non-interactive
    polycode --prompt "..."           # explicit one-shot flag
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import click


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("prompt", required=False, default="")
@click.option("--prompt", "-p", "prompt_flag", default="", help="One-shot prompt (non-interactive).")
@click.option("--model", "-m", default="", help="Model name from models.yaml.")
@click.option("--local", is_flag=True, default=False, help="Use local Ollama models only.")
@click.option("--sandbox", is_flag=True, default=False, help="Route bash through Docker sandbox.")
@click.option("--resume", "-r", default=None, is_flag=False, flag_value="__latest__",
              help="Resume last session, or provide a session ID.")
@click.option("--no-router", is_flag=True, default=False,
              help="Skip Router Agent — use --model directly.")
@click.option("--models-file", default="models.yaml",
              help="Path to models.yaml (default: models.yaml in cwd).")
@click.version_option(package_name="polycode")
def main(
    prompt: str,
    prompt_flag: str,
    model: str,
    local: bool,
    sandbox: bool,
    resume: str | None,
    no_router: bool,
    models_file: str,
) -> None:
    """polycode — model-agnostic coding agent for professional software engineers."""

    # ── Load settings ─────────────────────────────────────────────────────────
    from polycode.config.settings import get_settings

    settings = get_settings()
    settings.load_models_yaml(Path(models_file))
    settings.export_env_vars()

    # CLI flags override settings
    if local:
        settings.local_mode = True
    if sandbox:
        settings.sandbox_mode = True
    if model:
        settings.default_model = model

    # ── Validate at least one model is available ──────────────────────────────
    if not settings.models:
        click.echo(
            "Error: No models found. Check models.yaml or --models-file path.",
            err=True,
        )
        sys.exit(1)

    # ── Determine one-shot prompt ─────────────────────────────────────────────
    one_shot = prompt_flag or prompt  # --prompt flag takes precedence

    # ── Determine resume session ID ───────────────────────────────────────────
    resume_id = ""
    if resume is not None:
        if resume == "__latest__":
            from polycode.memory.session import load_latest
            latest = load_latest()
            if latest:
                resume_id = latest.session_id
            else:
                click.echo("No saved sessions found.", err=True)
        else:
            resume_id = resume

    # ── Start REPL ────────────────────────────────────────────────────────────
    from polycode.cli.repl import run

    try:
        asyncio.run(
            run(
                settings=settings,
                resume_id=resume_id,
                one_shot=one_shot,
            )
        )
    except KeyboardInterrupt:
        click.echo("\nExiting.")
    except Exception as exc:
        click.echo(f"Fatal error: {exc}", err=True)
        if "--debug" in sys.argv:
            raise
        sys.exit(1)


if __name__ == "__main__":
    main()
