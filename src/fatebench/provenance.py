"""Where a result came from: commit, CI run, machine, package versions, timing."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import UTC, datetime


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def _version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def collect(started: float | None = None) -> dict:
    import time

    run_id = os.environ.get("GITHUB_RUN_ID")
    repo = os.environ.get("GITHUB_REPOSITORY")
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    status = _git("status", "--porcelain", "--", "src", "configs")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "code_changes_not_committed": bool(status),
        "ci_run_url": f"{server}/{repo}/actions/runs/{run_id}" if run_id and repo else None,
        "ci_run_number": os.environ.get("GITHUB_RUN_NUMBER"),
        "runner": os.environ.get("RUNNER_NAME"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": {p: _version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn", "torch")},
        "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round(time.time() - started, 1) if started else None,
    }
