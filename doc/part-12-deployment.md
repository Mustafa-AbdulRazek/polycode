# Part 12 — Production Deployment

## Act as a senior technical educator. Write in a progressive, engaging, conversational tone — real-world analogies, junior-developer friendly, end-to-end mentoring. No dry jargon.

---

## Phase 1 — The Gap Between "It Works on My Machine" and "It Works in Production"

You've built polycode. It runs beautifully on your laptop. You've tested it, you've been using it yourself, and you're proud of what it does. Now your team wants to use it. Or your client wants it running on a server. Or you want to spin it up on a cloud VM so it's always available.

And that's when you discover the gap.

On your laptop:
- Your API keys are in a `.env` file next to the code
- You run it with `python -m polycode`
- Log output goes to your terminal, you read it live
- If it crashes, you notice immediately and restart it
- "Monitoring" is you, watching the screen

In production:
- There's no `.env` file to edit — secrets come from the cloud's secret manager
- Nobody is watching the terminal — the process must restart itself
- Log output needs to go somewhere structured so you can search it later
- You need to know the system is healthy without SSHing into the server
- Multiple people might run it simultaneously

None of this changes the core agent logic. But all of it changes how you wrap, ship, and operate the system. This is the work of production deployment, and it's just as important as the code itself.

In this part you'll learn:
- How to containerise polycode with Docker (reproducible environments everywhere)
- How to manage secrets properly (not with `.env` files)
- How to structure logs so they're searchable, not just readable
- How to add health checks that prove the system is alive
- How to run polycode as a persistent service that survives crashes and reboots
- How to expose the key metrics that tell you when something is wrong

---

## Phase 2 — Containerisation: The Magic of "It Works the Same Everywhere"

A Docker container is like a shipping container for software. Before shipping containers, every cargo ship had to be loaded differently — different shapes, different stacking rules, different port equipment. After shipping containers, you load the box the same way every time, at every port, on every ship.

Docker does the same for software. The application, its Python version, its dependencies, its configuration — all packed into one box. Run that box on your laptop, your CI server, your cloud VM, or your colleague's machine — it behaves identically.

Let's build the `Dockerfile` for polycode, layer by layer.

```dockerfile
# Dockerfile

# ── Stage 1: builder — install dependencies into a clean layer ─────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Copy only the files needed for pip install first.
# This layer is cached — it only rebuilds if pyproject.toml changes.
COPY pyproject.toml ./
COPY src/ ./src/

# Install in editable mode into /install so we can copy it to runtime stage
RUN pip install --no-cache-dir --prefix=/install -e .


# ── Stage 2: runtime — small final image ─────────────────────────────────────
FROM python:3.11-slim

# Create a non-root user — never run services as root
RUN useradd --create-home --shell /bin/bash polycode

WORKDIR /app

# Copy the installed packages from the builder stage
COPY --from=builder /install /usr/local

# Copy the source code
COPY --from=builder /app/src ./src

# Copy the models registry (not secrets — just routing config)
COPY models.yaml ./

# Create the data directory with correct ownership
RUN mkdir -p /data/.polycode && chown -R polycode:polycode /data

# Switch to non-root user
USER polycode

# The working directory for sessions and data
ENV POLYCODE_DATA_DIR=/data

# Entrypoint: polycode CLI
ENTRYPOINT ["python", "-m", "polycode"]
CMD []
```

**Why a two-stage build?**

The builder stage installs all the build tools and compiles any C extensions (some Python packages need a C compiler at install time). The runtime stage just copies the compiled result. This keeps the final image small — typically 200–300 MB instead of 1–2 GB.

**Why a non-root user?**

If someone finds a way to exploit the agent (say, through a prompt injection that triggers a bash command), they'd be running as `polycode` with limited system access, not as `root` with full access. This is the principle of least privilege applied to the container itself.

Build and run:

```bash
docker build -t polycode:latest .

docker run -it --rm \
  -e ANTHROPIC_API_KEY="sk-ant-..." \
  -e OPENAI_API_KEY="sk-..." \
  -v $(pwd):/workspace \
  -w /workspace \
  polycode:latest
```

The `-v $(pwd):/workspace -w /workspace` flags mount your current directory into the container and set it as the working directory. polycode sees your actual project files, exactly as it would on your local machine.

---

## Phase 3 — Secrets Management: The `.env` File Problem

The `.env` file is convenient for development. You create it once, add it to `.gitignore`, and it works. But in production, it's a liability:

- It's a file on disk that someone could read if they get access to the filesystem
- When you rotate an API key, you have to SSH into the server and edit the file
- If your Docker image accidentally bakes in the `.env` file, secrets are inside the image
- Multiple servers mean multiple copies of secrets to keep in sync

The right approach in production is to inject secrets from the environment directly — never touch disk. Cloud platforms all support this natively:

**AWS**: Secrets Manager / Parameter Store → inject as env vars in ECS/Lambda task definitions  
**GCP**: Secret Manager → inject as env vars in Cloud Run service definitions  
**Azure**: Key Vault → inject as env vars in App Service / AKS secrets  
**Kubernetes**: `Secret` objects → mounted as env vars in pod specs  
**Docker Compose (staging)**: `environment:` block with `${VARNAME}` expansion from shell

polycode's `Settings` class is already designed for this. Look at `settings.py`:

```python
# settings.py:51
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="POLYCODE_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    openai_api_key:    str = Field(default="", alias="OPENAI_API_KEY")
    # ... more keys
```

`pydantic-settings` reads from environment variables first, then falls back to the `.env` file. In production, you never create a `.env` file — you just set the environment variables directly. The code doesn't change.

**Docker Compose example for staging**:

```yaml
# docker-compose.staging.yml
version: "3.9"

services:
  polycode:
    image: polycode:latest
    environment:
      # Injected from the shell environment — never hardcoded here
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - POLYCODE_DAILY_BUDGET=25.0
      - POLYCODE_SANDBOX_MODE=true
    volumes:
      - polycode_data:/data
      - ./workspace:/workspace:ro   # read-only — don't let the agent modify staging source
    working_dir: /workspace
    restart: unless-stopped

volumes:
  polycode_data:
```

You start it with:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."   # set in your shell or CI secrets
export OPENAI_API_KEY="sk-..."
docker-compose -f docker-compose.staging.yml up -d
```

The `${ANTHROPIC_API_KEY}` in the compose file pulls from the shell. The secret never touches disk inside the container.

**For Kubernetes**, the pattern is:

```yaml
# k8s-secret.yaml — apply this once, never commit to git
apiVersion: v1
kind: Secret
metadata:
  name: polycode-secrets
type: Opaque
stringData:
  ANTHROPIC_API_KEY: "sk-ant-..."
  OPENAI_API_KEY: "sk-..."
---
# k8s-deployment.yaml
apiVersion: apps/v1
kind: Deployment
spec:
  template:
    spec:
      containers:
        - name: polycode
          image: polycode:latest
          envFrom:
            - secretRef:
                name: polycode-secrets   # inject all keys from the secret
```

The `Secret` object is stored in etcd (Kubernetes' database) with encryption at rest. It never lives in your YAML files or git history.

---

## Phase 4 — Structured Logging: Making Logs Searchable

On your terminal, reading log output is fine. Colourful Rich output, streaming tokens — it's a good experience. In production, nobody is watching the terminal. Logs go to a log aggregator (Datadog, CloudWatch, Loki, Elasticsearch) where they're stored, indexed, and queried.

Those tools expect **structured logs** — one JSON object per line, with consistent fields. Not human-readable prose, but machine-parseable JSON that you can filter, aggregate, and alert on.

Here's the difference:

```
# Human-readable log (what you see in dev)
Router → claude-haiku  quick_response  Greeting
⚡ run_bash  {"command": "pytest tests/"}
↳ ...passed in 3.2s

# Structured log (what log aggregators need)
{"ts": "2026-04-18T09:12:33Z", "level": "INFO",  "event": "router_decision", "model": "claude-haiku", "task_type": "quick_response"}
{"ts": "2026-04-18T09:12:34Z", "level": "INFO",  "event": "tool_call", "tool": "run_bash", "session_id": "abc123"}
{"ts": "2026-04-18T09:12:37Z", "level": "INFO",  "event": "tool_result", "tool": "run_bash", "elapsed_ms": 3200}
```

With structured logs, you can query: "show me all router decisions that chose claude-opus in the last hour" or "alert me when any tool call takes more than 10 seconds".

Here's how to add structured logging to polycode:

```python
# src/polycode/logging_config.py

import logging
import json
import sys
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    """
    Emit each log record as a single JSON line.

    Downstream: pipe to Datadog, Loki, CloudWatch Logs Insights, etc.
    """

    def format(self, record: logging.LogRecord) -> str:
        log_object: dict = {
            "ts":      datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level":   record.levelname,
            "logger":  record.name,
            "event":   record.getMessage(),
        }

        # Attach any extra fields passed via logger.info("msg", extra={...})
        for key, value in record.__dict__.items():
            if key not in (
                "name", "msg", "args", "levelname", "levelno", "pathname",
                "filename", "module", "exc_info", "exc_text", "stack_info",
                "lineno", "funcName", "created", "msecs", "relativeCreated",
                "thread", "threadName", "processName", "process", "message",
                "taskName",
            ):
                try:
                    json.dumps(value)   # only include JSON-serialisable values
                    log_object[key] = value
                except (TypeError, ValueError):
                    log_object[key] = str(value)

        if record.exc_info:
            log_object["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_object)


def configure_logging(json_mode: bool = False, level: str = "INFO") -> None:
    """
    Configure root logger for polycode.

    Args:
        json_mode: True in production (structured JSON), False in dev (human readable).
        level: Minimum log level ("DEBUG", "INFO", "WARNING", "ERROR").
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove any existing handlers (e.g., from LiteLLM's auto-configuration)
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)

    if json_mode:
        handler.setFormatter(JsonFormatter())
    else:
        # Human-readable format for development
        handler.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-8s  %(name)s  %(message)s")
        )

    root.addHandler(handler)

    # Suppress noisy third-party loggers
    for noisy in ("httpx", "httpcore", "litellm", "urllib3", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
```

Enable it at startup in `main.py`:

```python
# main.py — add near the top of main()
import os
from polycode.logging_config import configure_logging

json_logs = os.getenv("POLYCODE_JSON_LOGS", "").lower() in ("1", "true", "yes")
log_level = os.getenv("POLYCODE_LOG_LEVEL", "INFO")
configure_logging(json_mode=json_logs, level=log_level)
```

In development: `POLYCODE_JSON_LOGS=false` (readable)  
In production: `POLYCODE_JSON_LOGS=true` (structured JSON)

Now add structured events at the key points in the system. In `router.py`:

```python
log.info(
    "Router decision",
    extra={
        "event":      "router_decision",
        "task_type":  task_type,
        "model":      model_name,
        "complexity": complexity,
        "local":      effective_local,
    }
)
```

In `orchestrator.py` at the start of each ReAct iteration:

```python
log.debug(
    "ReAct iteration",
    extra={
        "event":       "react_iteration",
        "iteration":   iteration,
        "model":       decision.model_id,
        "input_tok":   in_tok,
        "output_tok":  out_tok,
        "tool_calls":  len(tool_calls_raw),
    }
)
```

In `registry.py` before and after every tool dispatch:

```python
log.info(
    "Tool call",
    extra={
        "event":      "tool_call",
        "tool":       name,
        "session_id": session_id,
    }
)
# ... dispatch ...
log.info(
    "Tool result",
    extra={
        "event":      "tool_result",
        "tool":       name,
        "elapsed_ms": elapsed_ms,
        "result_len": len(result),
    }
)
```

Now when polycode runs in production, every routing decision, every tool call, and every error is a structured JSON line that your log aggregator can index and you can query later.

---

## Phase 5 — Health Checks: Proving the System is Alive

When a container runs in Docker, Kubernetes, or any cloud platform, the orchestrator periodically asks: "are you healthy?" If you don't answer correctly, it restarts you.

For a CLI tool like polycode, there's no HTTP server to answer health queries. The standard approach is a **health check script** — a small program that verifies the system is in working order and exits with code 0 (healthy) or 1 (unhealthy).

```python
# src/polycode/healthcheck.py
"""
Health check for container orchestrators.

Exit 0: healthy
Exit 1: unhealthy (with error message on stderr)

Checks:
  1. models.yaml is readable and has at least one model
  2. Required API keys are present (not just set, but non-empty)
  3. .polycode/ data directory is writable
  4. Ollama is reachable (if in --local mode)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def check_models_yaml() -> str | None:
    """Returns error message or None if healthy."""
    import yaml
    for candidate in [Path("models.yaml"), Path("/app/models.yaml")]:
        if candidate.exists():
            try:
                with candidate.open() as f:
                    data = yaml.safe_load(f)
                models = data.get("models", {})
                if not models:
                    return "models.yaml has no models defined"
                return None
            except Exception as e:
                return f"models.yaml parse error: {e}"
    return "models.yaml not found"


def check_api_keys() -> str | None:
    """Returns error message or None if at least one API key is set."""
    keys = [
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "TOGETHER_API_KEY",
        "DEEPSEEK_API_KEY",
        "GOOGLE_API_KEY",
    ]
    # In local mode, no API keys are required
    if os.getenv("POLYCODE_LOCAL_MODE", "").lower() in ("1", "true", "yes"):
        return None

    for key in keys:
        if os.getenv(key, "").strip():
            return None  # at least one key is set — healthy

    return "No API keys found. Set at least one of: " + ", ".join(keys)


def check_data_dir() -> str | None:
    """Returns error message or None if data dir is writable."""
    data_dir = Path(os.getenv("POLYCODE_DATA_DIR", "/data"))
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        test_file = data_dir / ".healthcheck"
        test_file.write_text("ok")
        test_file.unlink()
        return None
    except OSError as e:
        return f"Data directory not writable: {data_dir}: {e}"


def check_ollama() -> str | None:
    """Returns error message or None if Ollama is reachable (when in local mode)."""
    if not os.getenv("POLYCODE_LOCAL_MODE", "").lower() in ("1", "true", "yes"):
        return None  # Not in local mode — Ollama check not needed

    import urllib.request
    base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=3) as resp:
            if resp.status == 200:
                return None
            return f"Ollama returned HTTP {resp.status}"
    except Exception as e:
        return f"Ollama unreachable at {base}: {e}"


def main() -> None:
    checks = [
        ("models_yaml", check_models_yaml),
        ("api_keys",    check_api_keys),
        ("data_dir",    check_data_dir),
        ("ollama",      check_ollama),
    ]

    failures: list[str] = []
    for name, fn in checks:
        error = fn()
        if error:
            failures.append(f"[{name}] {error}")

    if failures:
        for f in failures:
            print(f, file=sys.stderr)
        sys.exit(1)

    print("OK")
    sys.exit(0)


if __name__ == "__main__":
    main()
```

Register it as a script in `pyproject.toml`:

```toml
[project.scripts]
polycode          = "polycode.main:main"
polycode-health   = "polycode.healthcheck:main"  # ← add this line
```

Now wire it into the Dockerfile:

```dockerfile
# Add to the runtime stage in Dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD polycode-health || exit 1
```

And in Docker Compose:

```yaml
services:
  polycode:
    image: polycode:latest
    healthcheck:
      test: ["CMD", "polycode-health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 15s
```

The `--start-period=15s` gives the container 15 seconds to start before health checks begin — useful because polycode builds the repo map at startup which takes a few seconds.

Now when you run `docker ps`, the HEALTH column shows `healthy` or `unhealthy`, and a Kubernetes readiness probe can stop routing traffic to a pod that fails its health check.

---

## Phase 6 — Running as a Persistent Service

When you run `python -m polycode` in a terminal and close the terminal, the process dies. In production, you want the process to:

1. Start automatically when the server boots
2. Restart automatically if it crashes
3. Have its logs collected by the system
4. Be controllable (start, stop, restart, status) without SSH

There are two common approaches: **systemd** (for VMs and bare metal) and **Docker with restart policies** (for containerised deployments).

### Approach 1: systemd (for VM deployments)

Create a service unit file:

```ini
# /etc/systemd/system/polycode.service

[Unit]
Description=polycode — model-agnostic coding agent
After=network.target
Wants=network-online.target

[Service]
Type=simple
User=polycode
Group=polycode
WorkingDirectory=/home/polycode/workspace

# Load secrets from a protected file (chmod 600, owned by polycode)
EnvironmentFile=/etc/polycode/secrets.env

# The command to run
ExecStart=/home/polycode/.venv/bin/python -m polycode

# Restart policy: restart on failure, up to 5 times in 2 minutes
Restart=on-failure
RestartSec=5s
StartLimitIntervalSec=120
StartLimitBurst=5

# Logging: goes to journald, collected by the OS log system
StandardOutput=journal
StandardError=journal
SyslogIdentifier=polycode

# Resource limits
MemoryMax=2G
CPUQuota=200%   # 2 CPU cores max

[Install]
WantedBy=multi-user.target
```

The secrets file at `/etc/polycode/secrets.env`:

```bash
# /etc/polycode/secrets.env
# chmod 600 /etc/polycode/secrets.env
# chown polycode:polycode /etc/polycode/secrets.env
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
POLYCODE_DAILY_BUDGET=25.0
POLYCODE_JSON_LOGS=true
```

Enable and start the service:

```bash
sudo systemctl daemon-reload
sudo systemctl enable polycode   # start on boot
sudo systemctl start polycode
sudo systemctl status polycode
journalctl -u polycode -f        # follow logs
```

### Approach 2: Docker with restart policies (for containerised deployments)

The simplest production Docker invocation:

```bash
docker run -d \
  --name polycode \
  --restart unless-stopped \
  --env-file /etc/polycode/secrets.env \
  --volume /home/polycode/workspace:/workspace \
  --volume polycode_data:/data \
  --working-dir /workspace \
  --memory 2g \
  --cpus 2 \
  polycode:latest
```

`--restart unless-stopped` means Docker restarts the container automatically on any crash or server reboot, unless you explicitly ran `docker stop polycode`.

For Docker Compose (the most common pattern for staging):

```yaml
# docker-compose.yml
version: "3.9"

services:
  polycode:
    image: polycode:latest
    restart: unless-stopped
    env_file:
      - /etc/polycode/secrets.env
    environment:
      - POLYCODE_JSON_LOGS=true
      - POLYCODE_LOG_LEVEL=INFO
    volumes:
      - ./workspace:/workspace
      - polycode_data:/data
    working_dir: /workspace
    deploy:
      resources:
        limits:
          memory: 2G
          cpus: '2'

  # Optional: Prometheus metrics exporter
  # (covered in Phase 8)

volumes:
  polycode_data:
```

Start with `docker-compose up -d`. Stop with `docker-compose down`. Logs with `docker-compose logs -f`.

---

## Phase 7 — The `.polycode/` Data Directory

polycode writes three types of persistent data at runtime:

```
.polycode/
├── sessions/           ← session JSON files (one per session)
│   ├── abc12345.json
│   └── def67890.json
├── history             ← prompt_toolkit command history
├── audit.log           ← append-only audit trail of all tool actions
└── daily_spend.json    ← today's accumulated API spend
```

In the containerised deployment, all of this needs to go to the `/data` volume mount — not inside the container's filesystem (which is ephemeral and disappears on container restart).

Add one environment variable to tell polycode where its data directory is:

```python
# src/polycode/memory/session.py — replace the hardcoded path
import os
from pathlib import Path

_DATA_DIR = Path(os.getenv("POLYCODE_DATA_DIR", ".polycode"))
SESSIONS_DIR = _DATA_DIR / "sessions"
```

And in `tools/permissions.py` for the audit log:

```python
import os
from pathlib import Path

_DATA_DIR = Path(os.getenv("POLYCODE_DATA_DIR", ".polycode"))
AUDIT_LOG = _DATA_DIR / "audit.log"
```

Now when `POLYCODE_DATA_DIR=/data` is set (as in the Dockerfile), all persistent data goes to the Docker volume. Sessions survive container restarts. The audit log accumulates across deployments.

**Backup strategy**: because all persistent state is in `/data`, backing up polycode means backing up one volume:

```bash
# Backup
docker run --rm \
  -v polycode_data:/data \
  -v $(pwd)/backups:/backup \
  alpine tar czf /backup/polycode-$(date +%Y%m%d).tar.gz /data

# Restore
docker run --rm \
  -v polycode_data:/data \
  -v $(pwd)/backups:/backup \
  alpine tar xzf /backup/polycode-20260418.tar.gz -C /
```

---

## Phase 8 — Monitoring Metrics

Logs tell you what happened. Metrics tell you how the system is performing right now, and how it has been trending over time. The key metrics for an AI agent:

| Metric | Why it matters |
|---|---|
| `turn_latency_seconds` | Are responses getting slower? |
| `tool_call_count` | Is the agent calling tools efficiently or looping? |
| `tokens_per_turn` | Is context growing unbounded? |
| `cost_per_turn` | Is this session unusually expensive? |
| `error_rate` | Are LLM calls or tool calls failing? |
| `router_model_distribution` | Which models are being selected most? |
| `daily_budget_utilisation` | How much of the budget has been spent? |

The lightest way to expose metrics from a Python process is a simple JSON endpoint or a Prometheus-format text file. Here's a metrics module that both the health check and an optional HTTP server can read:

```python
# src/polycode/metrics.py
"""
In-process metrics collection and export.

Lightweight — no external dependencies beyond the standard library.
Prometheus-compatible text format for scraping.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import os


@dataclass
class Metrics:
    """Thread-safe in-process metrics store."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # Counters (monotonically increasing)
    turns_total: int = 0
    tool_calls_total: int = 0
    errors_total: int = 0
    tokens_input_total: int = 0
    tokens_output_total: int = 0

    # Histograms (lists of recent observations)
    turn_latencies: list[float] = field(default_factory=list)
    tokens_per_turn: list[int] = field(default_factory=list)

    # Gauges (current state)
    daily_budget_utilisation: float = 0.0
    active_sessions: int = 0
    running_subagents: int = 0

    # Distributions
    model_selection_counts: dict[str, int] = field(
        default_factory=lambda: defaultdict(int)
    )
    task_type_counts: dict[str, int] = field(
        default_factory=lambda: defaultdict(int)
    )

    def record_turn(
        self,
        latency_s: float,
        tokens: int,
        model: str,
        task_type: str,
        error: bool = False,
    ) -> None:
        with self._lock:
            self.turns_total += 1
            if error:
                self.errors_total += 1
            self.turn_latencies = (self.turn_latencies + [latency_s])[-100:]  # keep last 100
            self.tokens_per_turn = (self.tokens_per_turn + [tokens])[-100:]
            self.model_selection_counts[model] += 1
            self.task_type_counts[task_type] += 1

    def record_tool_call(self) -> None:
        with self._lock:
            self.tool_calls_total += 1

    def record_error(self) -> None:
        with self._lock:
            self.errors_total += 1

    def record_tokens(self, input_tok: int, output_tok: int) -> None:
        with self._lock:
            self.tokens_input_total += input_tok
            self.tokens_output_total += output_tok

    def to_prometheus(self) -> str:
        """Render metrics in Prometheus text format."""
        with self._lock:
            lines = [
                "# HELP polycode_turns_total Total completed turns",
                "# TYPE polycode_turns_total counter",
                f"polycode_turns_total {self.turns_total}",

                "# HELP polycode_tool_calls_total Total tool calls dispatched",
                "# TYPE polycode_tool_calls_total counter",
                f"polycode_tool_calls_total {self.tool_calls_total}",

                "# HELP polycode_errors_total Total errors (LLM + tool failures)",
                "# TYPE polycode_errors_total counter",
                f"polycode_errors_total {self.errors_total}",

                "# HELP polycode_tokens_input_total Cumulative input tokens",
                "# TYPE polycode_tokens_input_total counter",
                f"polycode_tokens_input_total {self.tokens_input_total}",

                "# HELP polycode_budget_utilisation Daily budget utilisation (0–1)",
                "# TYPE polycode_budget_utilisation gauge",
                f"polycode_budget_utilisation {self.daily_budget_utilisation:.4f}",
            ]

            if self.turn_latencies:
                avg = sum(self.turn_latencies) / len(self.turn_latencies)
                p95 = sorted(self.turn_latencies)[int(len(self.turn_latencies) * 0.95)]
                lines += [
                    "# HELP polycode_turn_latency_avg_seconds Average turn latency",
                    "# TYPE polycode_turn_latency_avg_seconds gauge",
                    f"polycode_turn_latency_avg_seconds {avg:.3f}",
                    "# HELP polycode_turn_latency_p95_seconds P95 turn latency",
                    "# TYPE polycode_turn_latency_p95_seconds gauge",
                    f"polycode_turn_latency_p95_seconds {p95:.3f}",
                ]

            for model, count in self.model_selection_counts.items():
                lines.append(
                    f'polycode_model_selections_total{{model="{model}"}} {count}'
                )

            return "\n".join(lines) + "\n"

    def write_to_file(self) -> None:
        """Write Prometheus metrics to a file for node_exporter textfile collector."""
        metrics_dir = Path(os.getenv("POLYCODE_DATA_DIR", ".polycode"))
        metrics_file = metrics_dir / "metrics.prom"
        try:
            metrics_dir.mkdir(parents=True, exist_ok=True)
            metrics_file.write_text(self.to_prometheus())
        except OSError:
            pass


# Global singleton — imported by orchestrator, router, tools/registry
_metrics: Metrics | None = None


def get_metrics() -> Metrics:
    global _metrics
    if _metrics is None:
        _metrics = Metrics()
    return _metrics
```

**Wiring metrics into the orchestrator**:

```python
# orchestrator.py — inside the run() method
from polycode.metrics import get_metrics

t_start = time.monotonic()
# ... existing ReAct loop ...
elapsed = time.monotonic() - t_start
total_tokens = self.usage.input_tokens + self.usage.output_tokens

get_metrics().record_turn(
    latency_s=elapsed,
    tokens=total_tokens,
    model=decision.model_name,
    task_type=decision.task_type,
    error=(final_answer.startswith("[max iterations")),
)
```

**Exposing metrics via a minimal HTTP server** (optional, for Prometheus scraping):

```python
# src/polycode/metrics_server.py
"""
Minimal HTTP server that exposes /metrics in Prometheus format.
Runs in a background daemon thread — does not block the main REPL.
"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from polycode.metrics import get_metrics


class _MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/metrics":
            body = get_metrics().to_prometheus().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"OK")
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args: object) -> None:
        pass   # suppress default HTTP access logs


def start_metrics_server(port: int = 9090) -> None:
    """Start a Prometheus metrics HTTP server in a background thread."""
    server = HTTPServer(("0.0.0.0", port), _MetricsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
```

Start it in `main.py` when the env variable is set:

```python
# main.py — add near the end of startup
metrics_port = int(os.getenv("POLYCODE_METRICS_PORT", "0"))
if metrics_port:
    from polycode.metrics_server import start_metrics_server
    start_metrics_server(metrics_port)
    log.info("Metrics server started on port %d", metrics_port)
```

Set `POLYCODE_METRICS_PORT=9090` in production, and Prometheus can scrape `http://localhost:9090/metrics` every 15 seconds.

---

## Phase 9 — The Complete Production docker-compose.yml

Bring it all together. This is a production-grade compose file that uses every concept from this part:

```yaml
# docker-compose.production.yml
version: "3.9"

services:
  polycode:
    image: polycode:latest
    restart: unless-stopped

    # Secrets from protected file (never in this file or git)
    env_file:
      - /etc/polycode/secrets.env

    environment:
      # Logging: JSON in production
      POLYCODE_JSON_LOGS: "true"
      POLYCODE_LOG_LEVEL: "INFO"

      # Data persistence
      POLYCODE_DATA_DIR: /data

      # Budget guard
      POLYCODE_DAILY_BUDGET: "25.0"

      # Metrics
      POLYCODE_METRICS_PORT: "9090"

      # Sandbox: all bash commands inside a nested Docker container
      POLYCODE_SANDBOX_MODE: "true"

    volumes:
      # Working directory — the codebase the agent operates on
      - /home/polycode/workspace:/workspace

      # Persistent data (sessions, audit log, spend tracker)
      - polycode_data:/data

      # Docker socket — needed if sandbox mode spawns containers
      # WARNING: this grants significant privileges; use carefully
      - /var/run/docker.sock:/var/run/docker.sock:ro

    working_dir: /workspace

    # Expose metrics port (not public-facing — only to internal network)
    ports:
      - "127.0.0.1:9090:9090"   # Prometheus scrape — local only

    # Health check
    healthcheck:
      test: ["CMD", "polycode-health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 20s

    # Resource limits
    deploy:
      resources:
        limits:
          memory: 3G
          cpus: '3'

    # Logging: send to system journal or Docker log driver
    logging:
      driver: "json-file"
      options:
        max-size: "100m"
        max-file: "5"

  # Optional: Prometheus instance for metrics storage
  prometheus:
    image: prom/prometheus:latest
    restart: unless-stopped
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus_data:/prometheus
    ports:
      - "127.0.0.1:9091:9090"
    profiles:
      - monitoring   # only start with --profile monitoring

volumes:
  polycode_data:
  prometheus_data:
```

The `prometheus.yml` scrape config:

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: polycode
    static_configs:
      - targets: ["polycode:9090"]
```

Start everything:

```bash
# Production only
docker-compose -f docker-compose.production.yml up -d

# Production + monitoring
docker-compose -f docker-compose.production.yml --profile monitoring up -d
```

---

## Phase 10 — CI/CD: Automating the Build and Deploy

You don't want to build Docker images by hand and push them manually. A CI/CD pipeline should do it on every merge to `main`. Here's a GitHub Actions workflow:

```yaml
# .github/workflows/deploy.yml
name: Build and Deploy

on:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -e ".[dev]"
      - run: pytest tests/unit tests/integration -x --tb=short

  build-and-push:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Log in to Docker Hub
        uses: docker/login-action@v3
        with:
          username: ${{ secrets.DOCKER_USERNAME }}
          password: ${{ secrets.DOCKER_PASSWORD }}

      - name: Build and push
        uses: docker/build-push-action@v5
        with:
          context: .
          push: true
          tags: |
            yourorg/polycode:latest
            yourorg/polycode:${{ github.sha }}
          # Cache layers for faster builds
          cache-from: type=gha
          cache-to:   type=gha,mode=max

  deploy:
    needs: build-and-push
    runs-on: ubuntu-latest
    environment: production
    steps:
      - name: Deploy to server
        uses: appleboy/ssh-action@v1
        with:
          host: ${{ secrets.DEPLOY_HOST }}
          username: deploy
          key: ${{ secrets.DEPLOY_SSH_KEY }}
          script: |
            docker pull yourorg/polycode:latest
            docker-compose -f /etc/polycode/docker-compose.production.yml up -d
            docker image prune -f
```

The flow:
1. Push to `main` → tests run
2. Tests pass → Docker image is built and pushed to Docker Hub with two tags: `latest` and the git commit SHA (for rollbacks)
3. Image pushed → SSH into production server, pull the new image, restart the service

The commit SHA tag is critical for rollbacks. If the latest image breaks something, you can roll back:

```bash
docker-compose -f docker-compose.production.yml stop polycode
# Edit docker-compose.yml: image: yourorg/polycode:<previous-sha>
docker-compose -f docker-compose.production.yml up -d polycode
```

---

## Phase 11 — Operating Checklist

Before going to production, run through this checklist:

### Secrets
- [ ] API keys are not in any committed file (`.env`, `docker-compose.yml`, `Dockerfile`)
- [ ] `/etc/polycode/secrets.env` has permissions `600` and is owned by the service user
- [ ] CI secrets are stored in GitHub Actions secrets, not in workflow YAML

### Logging
- [ ] `POLYCODE_JSON_LOGS=true` is set in production
- [ ] Logs are being collected (Docker log driver, journald, or log shipper)
- [ ] Noisy third-party loggers are suppressed (httpx, litellm, urllib3)

### Health
- [ ] `polycode-health` exits 0 when running normally
- [ ] Container health check is wired in Docker / Kubernetes
- [ ] Health check covers: models.yaml, API keys, data dir writable

### Monitoring
- [ ] `POLYCODE_METRICS_PORT` is set
- [ ] Prometheus can scrape the metrics endpoint
- [ ] Alerts are configured for: high error rate, P95 latency > 30s, budget > 80%

### Reliability
- [ ] Container restart policy is `unless-stopped`
- [ ] Memory limit prevents OOM killing other processes
- [ ] Data volume is backed up on a schedule

### Deployment
- [ ] CI pipeline builds the image on merge to `main`
- [ ] Both `:latest` and `:<commit-sha>` tags are pushed (for rollbacks)
- [ ] Rollback procedure is documented and has been tested

---

## Summary

Running polycode in production isn't just about copying the code to a server. It's about wrapping it in the operational layer that makes it trustworthy, observable, and maintainable over time.

The changes from this part are all additive — they don't touch the core agent logic. You're just adding the professional wrapper:

- **Docker**: makes deployment reproducible across environments
- **Secrets management**: keeps credentials off disk and out of git
- **Structured logging**: turns terminal output into queryable, searchable records
- **Health checks**: lets the infrastructure know whether to restart or route traffic
- **Service management**: systemd or Docker restart policies keep the process alive
- **Metrics**: give you visibility into performance, cost, and error rates
- **CI/CD**: automates the build/deploy cycle and enables safe rollbacks

None of this makes polycode smarter. But it makes polycode something you can run at 3 AM without being woken up by a crash, read its behaviour from last Tuesday, and roll back in five minutes if a deployment goes wrong. That's the difference between a demo and a service.

---

*Part 13 continues with Advanced Agent Patterns: the Critic pattern (an agent that reviews its own output), Tree of Thought (exploring multiple solution paths), and Mixture of Agents (routing sub-problems to specialist models and aggregating results).*
