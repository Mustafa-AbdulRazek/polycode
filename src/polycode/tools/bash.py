"""
Bash execution tool with real-time output streaming.

Safety:
  • Every call goes through the permission gate (ask_once by default).
  • Sandbox mode routes calls through a Docker container instead of the host.
  • Output is capped at MAX_OUTPUT_CHARS to avoid flooding the context window.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from polycode.tools.registry import tool

MAX_OUTPUT_CHARS = 20_000
_SANDBOX_IMAGE = "python:3.11-slim"  # Docker image used in sandbox mode


@tool(permission="run_bash")
async def run_bash(command: str, cwd: str = ".", timeout: int = 60) -> str:
    """Execute a shell command and return its combined stdout + stderr output.

    Streams output in real time and returns the full result as a string.
    Output is capped at 20 000 characters; a truncation notice is appended
    if the limit is reached.

    Args:
        command: The shell command to execute.
        cwd: Working directory (default: current directory).
        timeout: Maximum seconds to wait before killing the process.
    """
    work_dir = Path(cwd).expanduser().resolve()
    if not work_dir.exists():
        return f"[error] Working directory not found: {cwd}"

    # Check for sandbox mode
    from polycode.config.settings import get_settings
    settings = get_settings()
    if settings.sandbox_mode:
        return await _run_sandboxed(command, work_dir, timeout)

    return await _run_host(command, work_dir, timeout)


async def _run_host(command: str, cwd: Path, timeout: int) -> str:
    """Run the command directly on the host."""
    # On Windows, use cmd.exe; elsewhere use bash
    if sys.platform == "win32":
        shell_args = ["cmd", "/c", command]
    else:
        shell_args = ["bash", "-c", command]

    try:
        proc = await asyncio.create_subprocess_exec(
            *shell_args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=str(cwd),
            env={**os.environ},
        )
    except FileNotFoundError as exc:
        return f"[error] Shell not found: {exc}"

    output_parts: list[str] = []
    total_chars = 0
    truncated = False

    assert proc.stdout is not None

    try:
        async with asyncio.timeout(timeout):
            async for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace")
                remaining = MAX_OUTPUT_CHARS - total_chars
                if remaining <= 0:
                    truncated = True
                    proc.kill()
                    break
                chunk = line[:remaining]
                output_parts.append(chunk)
                total_chars += len(chunk)
    except TimeoutError:
        proc.kill()
        output_parts.append(f"\n[timeout] Command exceeded {timeout}s and was killed.")
    except asyncio.CancelledError:
        proc.kill()
        raise

    await proc.wait()
    result = "".join(output_parts)

    if truncated:
        result += f"\n[truncated] Output capped at {MAX_OUTPUT_CHARS} characters."

    exit_note = f"\n[exit {proc.returncode}]" if proc.returncode else ""
    return result + exit_note


async def _run_sandboxed(command: str, cwd: Path, timeout: int) -> str:
    """Run the command inside a throwaway Docker container."""
    docker_cmd = [
        "docker", "run", "--rm",
        "--network=none",            # no network by default in sandbox
        "--memory=512m",
        "--cpus=1",
        f"-v{cwd}:/workspace:ro",   # mount repo read-only
        "-w", "/workspace",
        _SANDBOX_IMAGE,
        "bash", "-c", command,
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *docker_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except FileNotFoundError:
        return "[error] Docker is not installed or not in PATH."

    output_parts: list[str] = []
    total_chars = 0

    assert proc.stdout is not None

    try:
        async with asyncio.timeout(timeout):
            async for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace")
                remaining = MAX_OUTPUT_CHARS - total_chars
                if remaining <= 0:
                    proc.kill()
                    output_parts.append("\n[truncated]")
                    break
                output_parts.append(line[:remaining])
                total_chars += len(line)
    except TimeoutError:
        proc.kill()
        output_parts.append(f"\n[timeout] Command exceeded {timeout}s.")

    await proc.wait()
    return "".join(output_parts)
