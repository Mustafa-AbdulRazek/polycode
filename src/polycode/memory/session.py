"""
Session persistence — save and resume conversation sessions.

Each session is stored as a JSON file under .polycode/sessions/<session_id>.json.
The Summarizer Agent writes a structured summary into each session file on exit.
On resume, the summary is injected as context without replaying full history.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SESSIONS_DIR = Path(".polycode/sessions")


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class FileChange:
    path: str
    change_summary: str
    critical_context: str = ""


@dataclass
class Decision:
    decision: str
    reason: str
    alternatives_rejected: list[str] = field(default_factory=list)


@dataclass
class CodeRef:
    file: str
    lines: str
    reason: str


@dataclass
class SessionSummary:
    """Structured handover document produced by the Summarizer Agent."""
    accomplished: list[str] = field(default_factory=list)
    files_changed: list[FileChange] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    current_state: str = ""
    next_steps: list[str] = field(default_factory=list)
    open_issues: list[str] = field(default_factory=list)
    key_code_refs: list[CodeRef] = field(default_factory=list)
    narrative: str = ""


@dataclass
class Session:
    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    project_root: str = ""
    git_branch: str = ""
    git_commit_start: str = ""
    git_commit_end: str = ""
    model_used: str = ""
    total_turns: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    summary: SessionSummary | None = None

    # ── Serialisation ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Session":
        summary_data = data.pop("summary", None)
        session = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        if summary_data:
            files = [FileChange(**f) for f in summary_data.get("files_changed", [])]
            decisions = [Decision(**d) for d in summary_data.get("decisions", [])]
            refs = [CodeRef(**r) for r in summary_data.get("key_code_refs", [])]
            session.summary = SessionSummary(
                accomplished=summary_data.get("accomplished", []),
                files_changed=files,
                decisions=decisions,
                current_state=summary_data.get("current_state", ""),
                next_steps=summary_data.get("next_steps", []),
                open_issues=summary_data.get("open_issues", []),
                key_code_refs=refs,
                narrative=summary_data.get("narrative", ""),
            )
        return session

    # ── Git helpers ───────────────────────────────────────────────────────────

    def capture_git_state(self) -> None:
        """Capture current branch and HEAD commit hash."""
        import subprocess

        def _git(*args: str) -> str:
            try:
                r = subprocess.run(
                    ["git", *args], capture_output=True, text=True, timeout=5
                )
                return r.stdout.strip()
            except Exception:
                return ""

        self.git_branch = _git("rev-parse", "--abbrev-ref", "HEAD")
        self.git_commit_end = _git("rev-parse", "--short", "HEAD")

    def git_diff_since_start(self) -> str:
        """Return a diff summary of changes since this session started."""
        if not self.git_commit_start:
            return ""
        import subprocess

        try:
            r = subprocess.run(
                ["git", "diff", "--stat", self.git_commit_start],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return r.stdout.strip()
        except Exception:
            return ""

    # ── Resume context ────────────────────────────────────────────────────────

    def build_resume_context(self) -> str:
        """Build the ~2K-token briefing injected at the start of a resumed session."""
        lines: list[str] = [
            f"## Resuming session {self.session_id}",
            f"Started: {self.created_at[:19]}  |  Branch: {self.git_branch or 'unknown'}",
            "",
        ]

        if self.summary:
            s = self.summary
            if s.narrative:
                lines += ["### What happened", s.narrative, ""]
            if s.current_state:
                lines += ["### Current state", s.current_state, ""]
            if s.next_steps:
                lines.append("### Next steps")
                lines += [f"  {i+1}. {step}" for i, step in enumerate(s.next_steps)]
                lines.append("")
            if s.open_issues:
                lines.append("### Open issues")
                lines += [f"  • {issue}" for issue in s.open_issues]
                lines.append("")
            if s.files_changed:
                lines.append("### Files changed last session")
                for fc in s.files_changed:
                    lines.append(f"  • {fc.path}: {fc.change_summary}")
                lines.append("")

        diff = self.git_diff_since_start()
        if diff:
            lines += ["### Git changes since last session", "```", diff, "```", ""]

        return "\n".join(lines)


# ── Storage API ───────────────────────────────────────────────────────────────

def save(session: Session) -> Path:
    """Persist the session to disk. Returns the path written."""
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    session.updated_at = datetime.now(timezone.utc).isoformat()
    session.capture_git_state()

    path = SESSIONS_DIR / f"{session.session_id}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(session.to_dict(), f, indent=2, default=str)

    log.info("Session saved to %s", path)
    return path


def load(session_id: str) -> Session | None:
    """Load a session by its short ID. Returns None if not found."""
    path = SESSIONS_DIR / f"{session_id}.json"
    if not path.exists():
        # Try prefix match
        matches = list(SESSIONS_DIR.glob(f"{session_id}*.json"))
        if not matches:
            return None
        path = matches[0]

    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        return Session.from_dict(data)
    except Exception as exc:
        log.error("Could not load session %s: %s", session_id, exc)
        return None


def list_sessions(limit: int = 20) -> list[Session]:
    """Return the most recent sessions, newest first."""
    if not SESSIONS_DIR.exists():
        return []

    paths = sorted(SESSIONS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    sessions: list[Session] = []
    for p in paths[:limit]:
        try:
            with p.open(encoding="utf-8") as f:
                data = json.load(f)
            sessions.append(Session.from_dict(data))
        except Exception:
            pass
    return sessions


def load_latest() -> Session | None:
    """Load the most recently modified session."""
    sessions = list_sessions(limit=1)
    return sessions[0] if sessions else None
