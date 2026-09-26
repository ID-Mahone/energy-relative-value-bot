"""Code-version drift detection for long-running processes (scheduler, dashboard).

All containers bind-mount the repository (``.:/app``). After a ``git pull`` the
files on disk change immediately, but a running Python process keeps the module
versions it imported at start-up (``sys.modules``). Streamlit re-executes
``app.py`` on every interaction while re-using already imported ``src.*``
modules, so a pull can leave the dashboard with new ``app.py`` code and old
modules (→ ImportError for names that exist on disk), and the scheduler keeps
trading the old code until it is restarted.

This module records the commit checked out when the process imported it and
compares it with the commit currently checked out. It reads ``.git`` directly
(no ``git`` binary in the slim image) and never raises.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Final

logger = logging.getLogger(__name__)

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
_SHORT: Final[int] = 7


def _git_dir(repo_root: Path) -> Path | None:
    """Resolve ``.git`` (directory, or ``gitdir:`` file of a worktree/submodule)."""
    dot_git = repo_root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        content = dot_git.read_text(encoding="utf-8").strip()
        if content.startswith("gitdir:"):
            target = Path(content.split(":", 1)[1].strip())
            return target if target.is_absolute() else (repo_root / target).resolve()
    return None


def read_git_commit(repo_root: Path = REPO_ROOT) -> str | None:
    """Commit SHA currently checked out in ``repo_root``; ``None`` if not determinable."""
    try:
        git_dir = _git_dir(repo_root)
        if git_dir is None:
            return None
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head or None  # detached HEAD
        ref = head.split(":", 1)[1].strip()
        ref_file = git_dir / ref
        if ref_file.is_file():
            return ref_file.read_text(encoding="utf-8").strip() or None
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line and not line.startswith(("#", "^")) and line.endswith(f" {ref}"):
                    return line.split(" ", 1)[0]
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("⚠️  Git-Commit nicht lesbar (%s): %s", repo_root, exc)
    return None


# Evaluated once per process: the module object stays cached in sys.modules.
PROCESS_START_COMMIT: Final[str | None] = read_git_commit()


@dataclass(frozen=True, slots=True)
class CodeVersionStatus:
    """Commit the running process started with vs. commit currently on disk."""

    process_commit: str | None
    disk_commit: str | None

    @property
    def drifted(self) -> bool:
        """True if both commits are known and differ (process runs outdated code)."""
        return (self.process_commit is not None and self.disk_commit is not None
                and self.process_commit != self.disk_commit)

    @property
    def process_short(self) -> str:
        return self.process_commit[:_SHORT] if self.process_commit else "unbekannt"

    @property
    def disk_short(self) -> str:
        return self.disk_commit[:_SHORT] if self.disk_commit else "unbekannt"

    def describe(self) -> str:
        """One-line human-readable status."""
        if self.drifted:
            return (f"Prozess läuft mit {self.process_short}, auf Disk ist {self.disk_short} "
                    "ausgecheckt - Container neu starten")
        return f"Code-Stand {self.process_short}"


def code_version_status(repo_root: Path = REPO_ROOT,
                        process_commit: str | None = PROCESS_START_COMMIT) -> CodeVersionStatus:
    """Compare the process start commit with the commit currently checked out."""
    return CodeVersionStatus(process_commit=process_commit, disk_commit=read_git_commit(repo_root))
