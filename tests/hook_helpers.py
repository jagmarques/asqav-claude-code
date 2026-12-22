"""Shared helpers for the hook tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "scripts", "asqav_hook.py")
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))


def run_hook(
    event: dict, env_overrides: dict | None = None, args: tuple[str, ...] = ()
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop("ASQAV_HARNESS", None)
    env.update(env_overrides or {})
    return subprocess.run(
        [sys.executable, SCRIPT, *args],
        input=json.dumps(event).encode("utf-8"),
        capture_output=True,
        env=env,
        timeout=60,
    )


def git_repo(tmp_path):
    repo = tmp_path / "repo"
    if not repo.exists():
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
        (repo / "a.txt").write_text("hello\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    return repo
