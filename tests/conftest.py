"""Shared fixtures and helpers for the hook tests."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "scripts", "asqav_hook.py")
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

asqav_hook = importlib.import_module("asqav_hook")


@pytest.fixture(autouse=True)
def isolated_buffer(tmp_path, monkeypatch):
    monkeypatch.setenv("ASQAV_BUFFER_DIR", str(tmp_path / "buffers"))
    monkeypatch.delenv("ASQAV_HARNESS", raising=False)
    yield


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


def mock_signing(monkeypatch, *args: str) -> dict[str, dict]:
    """Sign in-process with ``args`` as the hook's argv; returns request bodies by session id."""
    bodies: dict[str, dict] = {}

    def no_sdk(*a, **k):
        raise RuntimeError("no sdk")

    def fake_https(body, *, api_key, agent_id):
        bodies[body["session_id"]] = body
        return {
            "signature_id": "sig_mock",
            "verification_url": "https://asqav.com/verify/sig_mock",
        }

    monkeypatch.setattr(sys, "argv", ["asqav_hook.py", *args])
    monkeypatch.setenv("ASQAV_API_KEY", "sk_test")
    monkeypatch.setenv("ASQAV_AGENT_ID", "agt_test")
    monkeypatch.setattr(asqav_hook, "sign_via_sdk", no_sdk)
    monkeypatch.setattr(asqav_hook, "sign_via_https", fake_https)
    return bodies
