"""Unit tests for the Asqav Claude Code hook: buffer, receipt assembly, fail-open.

Run with plain pytest from the repo root: ``pytest tests/ -q``.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys

import pytest

from conftest import SCRIPT, asqav_hook, git_repo, mock_signing, run_hook


# ---------------------------------------------------------------------------
# Buffer
# ---------------------------------------------------------------------------


def test_pre_and_post_buffer_file_hashes(tmp_path):
    repo = git_repo(tmp_path)
    target = repo / "a.txt"
    sid = "sess-buffer-1"
    pre = {
        "session_id": sid,
        "hook_event_name": "PreToolUse",
        "tool_name": "Edit",
        "cwd": str(repo),
        "tool_input": {"file_path": str(target), "old_string": "hello", "new_string": "bye"},
    }
    assert run_hook(pre).returncode == 0
    target.write_text("bye\n")
    post = dict(pre, hook_event_name="PostToolUse", tool_response={"success": True})
    assert run_hook(post).returncode == 0

    records = asqav_hook.load_records(sid)
    assert len(records) == 2
    assert records[0]["pre_sha256"] == hashlib.sha256(b"hello\n").hexdigest()
    assert records[1]["post_sha256"] == hashlib.sha256(b"bye\n").hexdigest()
    assert records[0]["git_head"]


def test_bash_records_hash_never_the_command_line(tmp_path):
    sid = "sess-bash-1"
    secret_cmd = "curl -H 'Authorization: Bearer sk_live_SECRET' https://example.com"
    event = {
        "session_id": sid,
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "cwd": str(tmp_path),
        "tool_input": {"command": secret_cmd},
        "tool_response": {"stdout": "ok", "stderr": "", "exit_code": 0},
    }
    assert run_hook(event).returncode == 0
    records = asqav_hook.load_records(sid)
    assert len(records) == 1
    rec = records[0]
    assert rec["command_sha256"] == hashlib.sha256(secret_cmd.encode()).hexdigest()
    assert rec["program"] == "curl"
    raw = json.dumps(records)
    assert "SECRET" not in raw
    assert "Authorization" not in raw


# ---------------------------------------------------------------------------
# Receipt assembly
# ---------------------------------------------------------------------------


def test_sign_request_matches_code_authorship_wire_surface(tmp_path, monkeypatch):
    monkeypatch.setenv("ASQAV_HARNESS", "claude-code")
    repo = git_repo(tmp_path)
    sid = "sess-wire-1"
    records = [
        {"event": "pre", "file_path": "a.txt", "pre_sha256": "x" * 64, "git_head": "f" * 40},
        {"event": "post", "file_path": "a.txt", "post_sha256": "y" * 64},
        {"event": "post", "command_sha256": "z" * 64, "program": "pytest"},
    ]
    summary = asqav_hook.build_session_summary(sid, records)
    body = asqav_hook.build_sign_request(
        summary=summary, agent_id="agt_test", cwd=str(repo), session_id=sid
    )
    assert body is not None
    # Cloud guards for protectmcp:lifecycle:code_authorship (verified against
    # the live /.well-known/governance.json wire_vocabulary.guards):
    assert body["receipt_type"] == "protectmcp:lifecycle:code_authorship"
    assert body["compliance_mode"] is True
    assert body["policy_decision"] == "none"
    assert body["repo_ref"]
    assert len(body["commit_sha"]) == 40
    # change_digest wire form: sha256:<64 lowercase hex>
    assert body["change_digest"].startswith("sha256:")
    hex_part = body["change_digest"][len("sha256:"):]
    assert len(hex_part) == 64 and all(c in "0123456789abcdef" for c in hex_part)
    # hash-only compliance sign needs hash + payload_size
    assert body["hash"] == body["change_digest"]
    assert body["payload_size"] > 0
    # authored_by must carry attestation_source so the model attribution is
    # never read as Asqav-verified.
    assert body["authored_by"]["attestation_source"] == "claude-code-hooks"
    assert body["authored_by"]["attribution_status"] == "complete"
    assert body["change_class"] == "write"
    # change_digest is re-derivable from the canonical summary bytes
    canonical = json.dumps(summary, sort_keys=True, separators=(",", ":")).encode()
    assert hex_part == hashlib.sha256(canonical).hexdigest()


def test_negctl_sign_request_without_harness_is_not_claude_code(tmp_path, monkeypatch):
    # NEGCTL: the same request with no harness claim must not carry the claude-code source.
    monkeypatch.setattr(sys, "argv", ["asqav_hook.py"])
    body = asqav_hook.build_sign_request(
        summary=asqav_hook.build_session_summary("sess-wire-2", []),
        agent_id="agt_test",
        cwd=str(git_repo(tmp_path)),
        session_id="sess-wire-2",
    )
    assert body["authored_by"]["attestation_source"] == "unknown-hooks"
    assert body["authored_by"]["attribution_status"] == "incomplete"


FAKE_LOGIN = "someone:not-a-real-token"


@pytest.mark.parametrize("source", ["origin", "env"])
@pytest.mark.parametrize(
    ("url", "sent"),
    [
        (f"https://{FAKE_LOGIN}@example.invalid/a/b.git", "https://example.invalid/a/b.git"),
        ("https://not-a-real-token@example.invalid/a/b.git", "https://example.invalid/a/b.git"),
        (f"https://{FAKE_LOGIN}@x@example.invalid:8443/a/b", "https://example.invalid:8443/a/b"),
        (f"ssh://{FAKE_LOGIN}@example.invalid/a/b.git", "ssh://example.invalid/a/b.git"),
        (f"https://{'x' * 300}@example.invalid/a/b.git", "https://example.invalid/a/b.git"),
        (f"file://{FAKE_LOGIN}@h.invalid/srv/a/b.git", "file://h.invalid/srv/a/b.git"),
        (f"file://{FAKE_LOGIN}@x@h.invalid/srv/a/b.git", "file://h.invalid/srv/a/b.git"),
        (
            f"https://git.invalid/redirect/https://{FAKE_LOGIN}@inner.invalid/a/b.git",
            "https://git.invalid/redirect/https://inner.invalid/a/b.git",
        ),
    ],
)
def test_repo_ref_drops_the_user_info_of_a_url(tmp_path, monkeypatch, source, url, sent):
    repo = git_repo(tmp_path)
    _name_repo(monkeypatch, repo, source, url)
    assert asqav_hook.repo_ref(str(repo)) == sent


@pytest.mark.parametrize("source", ["origin", "env"])
@pytest.mark.parametrize(
    ("url", "sent"),
    [
        (
            "https://example.invalid/a/b.git?token=not-a-real-token",
            "https://example.invalid/a/b.git",
        ),
        (
            "https://example.invalid/a/b.git?access_token=not-a-real-token&scope=repo",
            "https://example.invalid/a/b.git",
        ),
        (
            "https://example.invalid/a/b.git#token=not-a-real-token",
            "https://example.invalid/a/b.git",
        ),
        (
            f"https://{FAKE_LOGIN}@example.invalid/a/b.git?token=not-a-real-token#frag",
            "https://example.invalid/a/b.git",
        ),
        (
            f"ssh://{FAKE_LOGIN}@example.invalid/a/b.git?token=not-a-real-token#frag",
            "ssh://example.invalid/a/b.git",
        ),
        (
            "oauth2:not-a-real-token@example.invalid:a/b.git",
            "example.invalid:a/b.git",
        ),
        (
            f"oauth2:{FAKE_LOGIN}@example.invalid:a/b.git",
            "example.invalid:a/b.git",
        ),
        (
            "git@h.invalid:a/b.git?private_token=not-a-real-token",
            "git@h.invalid:a/b.git",
        ),
        (
            "git@h.invalid:a/b.git#token=not-a-real-token",
            "git@h.invalid:a/b.git",
        ),
        (
            "oauth2:not-a-real-token@h.invalid:a/b.git?private_token=not-a-real-token",
            "h.invalid:a/b.git",
        ),
        (
            "h.invalid/a/b.git?token=not-a-real-token",
            "h.invalid/a/b.git",
        ),
        (
            "oauth2:not-a-real-token@not-a-real-token@h.invalid:a/b.git",
            "h.invalid:a/b.git",
        ),
        (
            "oauth2:not-a-real-token/not-a-real-token@h.invalid:a/b.git",
            "h.invalid:a/b.git",
        ),
        (
            "oauth2:not-a-real-token\\not-a-real-token@h.invalid:a/b.git",
            "h.invalid:a/b.git",
        ),
        (
            "https://u:not-a-real-token/not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://h.invalid?token=not-a-real-token@not-a-real-token",
            "https://h.invalid",
        ),
        (
            "https://not-a-real-token?part@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://not-a-real-token#part@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://jane:1234#not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://jane:#not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://jane:1//0gnot-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://jane:/not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "jane@corp.invalid:not-a-real-token@h.invalid:a/b.git",
            "h.invalid:a/b.git",
        ),
        (
            "jane@corp.invalid:not-a-real-token@h.invalid/a/b.git",
            "h.invalid/a/b.git",
        ),
        (
            "codecommit::us-east-1://not-a-real-token@my-repo",
            "codecommit::us-east-1://my-repo",
        ),
        (
            "oauth2:not-a-real-token@h.invalid/a/b.git",
            "h.invalid/a/b.git",
        ),
        (
            "https://not-a-real-token#not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://not-a-real-token?not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://not-a-real-token?x=not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://first.last?x=not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://jane:123#not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://jane:123?not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "/srv/m/https://jane:not-a-real-token@h.invalid/a",
            "/srv/m/https://h.invalid/a",
        ),
        (
            "C:/m/https://jane:not-a-real-token@h.invalid/a",
            "C:/m/https://h.invalid/a",
        ),
        (
            "file:///srv/https://jane:not-a-real-token@h.invalid/a",
            "file:///srv/https://h.invalid/a",
        ),
        (
            "file://h.invalid?a=not-a-real-token@gitserver/a",
            "file://gitserver/a",
        ),
        (
            "h.invalid/https://jane:not-a-real-token@gitserver/a.git",
            "h.invalid/https://gitserver/a.git",
        ),
        (
            "h.invalid/https://not-a-real-token@gitserver/a.git",
            "h.invalid/https://gitserver/a.git",
        ),
        (
            "https://gitserver/https://jane:not-a-real-token@h.invalid/a",
            "https://gitserver/https://h.invalid/a",
        ),
        (
            "foo::https://jane:not-a-real-token@h.invalid/a",
            "foo::https://h.invalid/a",
        ),
        (
            "foo::https://not-a-real-token@gitserver/a",
            "foo::https://gitserver/a",
        ),
        (
            "not-a-real-token::not-a-real-token@h.invalid:a/b.git",
            "h.invalid:a/b.git",
        ),
        (
            "not-a-real-token@h.invalid:a/b.git",
            "h.invalid:a/b.git",
        ),
        (
            "not-a-real-token@gitserver:a/b.git",
            "gitserver:a/b.git",
        ),
        (
            "not-a-real-token@h.invalid/a/b.git",
            "h.invalid/a/b.git",
        ),
        (
            "oauth2%3Anot-a-real-token@h.invalid:a/b.git",
            "h.invalid:a/b.git",
        ),
        (
            "git@not-a-real-token@h.invalid:a/b.git",
            "h.invalid:a/b.git",
        ),
        (
            "first.last:not-a-real-token@h.invalid",
            "h.invalid",
        ),
        (
            "first.last:not-a-real-token@h.invalid/a/b.git",
            "h.invalid/a/b.git",
        ),
        (
            "first.last:not-a-real-token@gitserver:a/b.git",
            "gitserver:a/b.git",
        ),
        (
            "jane@corp.invalid:not-a-real-token@gitserver:a/b.git",
            "gitserver:a/b.git",
        ),
        (
            "//jane:not-a-real-token@h.invalid/a",
            "//h.invalid/a",
        ),
        (
            "x:/not-a-real-token@h.invalid:a/b.git",
            "h.invalid:a/b.git",
        ),
        (
            "https://jane:not-a-real-token@not-a-real-token/not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://jane:not-a-real-token/not-a-real-token@not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://jane:not-a-real-token/not-a-real-token@h.invalid/@scope/b.git",
            "https://h.invalid/@scope/b.git",
        ),
        (
            "https://jane:not-a-real-token/not-a-real-token@gitserver/a",
            "https://gitserver/a",
        ),
        (
            "https://jane:not-a-real-token://not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://not-a-real-token/not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "file://jane:not-a-real-token/not-a-real-token@h.invalid/a",
            "file://h.invalid/a",
        ),
        (
            "oauth2:not-a-real-token@not-a-real-token:not-a-real-token@h.invalid:a/b.git",
            "h.invalid:a/b.git",
        ),
        (
            "oauth2:not-a-real-token/not-a-real-token@gitserver:a/b.git",
            "gitserver:a/b.git",
        ),
        (
            "https:\\\\jane:not-a-real-token@h.invalid\\a",
            "h.invalid\\a",
        ),
        (
            "https://h.invalid/a.git%3Ftoken=not-a-real-token",
            "https://h.invalid/a.git",
        ),
        (
            "https://h.invalid/a.git;token=not-a-real-token",
            "https://h.invalid/a.git",
        ),
        (
            "https://h.invalid?user=jane@corp.invalid&token=not-a-real-token",
            "https://h.invalid",
        ),
        (
            "https://gitserver/a/b.git?token=not-a-real-token@h.invalid/not-a-real-token",
            "https://gitserver/a/b.git",
        ),
        (
            "gitserver:a/b?user=jane@corp&token=not-a-real-token",
            "gitserver:a/b",
        ),
        (
            "git@h.invalid:a/b.git\nnot-a-real-token",
            "git@h.invalid:a/b.git",
        ),
        (
            "https://jane:not-a-real-token@192.0.2.7:8443/a@b/c.git",
            "https://192.0.2.7:8443/a@b/c.git",
        ),
        (
            "https://jane:not-a-real-token@[2001:db8::1]/a@b/c.git",
            "https://[2001:db8::1]/a@b/c.git",
        ),
        (
            "not-a-real-token@gitserver/@s/b.git",
            "gitserver/@s/b.git",
        ),
        (
            "not-a-real-token?not-a-real-token@gitserver/@s/b.git",
            "gitserver/@s/b.git",
        ),
        (
            "jane@not-a-real-token@gitserver/@s/b.git",
            "gitserver/@s/b.git",
        ),
        (
            "https://not-a-real-token://not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "foo::https://not-a-real-token://not-a-real-token@h.invalid/a",
            "foo::https://h.invalid/a",
        ),
        (
            "file://not-a-real-token://not-a-real-token@gitserver/a",
            "file://gitserver/a",
        ),
        (
            "https://first.last:not-a-real-token/x@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://gitserver?note:x/not-a-real-token@server/a",
            "https://server/a",
        ),
        (
            "https://gitserver:8443?x=a/not-a-real-token@server/a",
            "https://gitserver:8443",
        ),
        (
            "https://gitserver?u=https://not-a-real-token@h.invalid/a",
            "https://gitserver",
        ),
        (
            "https://jane@not-a-real-token://not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "not-a-real-token@[2001:db8::1]/@s/b.git",
            "[2001:db8::1]/@s/b.git",
        ),
        (
            "not-a-real-token@gitserver?x=y",
            "gitserver",
        ),
        (
            "not-a-real-token@gitserver\\a.git",
            "gitserver\\a.git",
        ),
        (
            "foo::/jane:not-a-real-token@h.invalid/a",
            "h.invalid/a",
        ),
        (
            "https://first.last?not-a-real-token@gitserver/a",
            "https://gitserver/a",
        ),
        (
            "https://h.invalid#x=jane@corp/not-a-real-token",
            "https://h.invalid",
        ),
        (
            "https://h.invalid/a%23x=not-a-real-token",
            "https://h.invalid/a",
        ),
        (
            "https://h.invalid/a%3Fx%3Dnot-a-real-token",
            "https://h.invalid/a",
        ),
        (
            "https://h.invalid/a&x=not-a-real-token",
            "https://h.invalid/a",
        ),
        (
            "first.last?not-a-real-token@gitserver",
            "gitserver",
        ),
        (
            "https://first.last?name=not-a-real-token@h.invalid:8443/a",
            "https://h.invalid:8443/a",
        ),
        (
            f"https://h.invalid/{'a' * 300}",
            f"https://h.invalid/{'a' * 238}",
        ),
        (
            "https://user:123/not-a-real-token@server/a",
            "https://server/a",
        ),
        (
            "https://not-a-real-token/not-a-real-token@server/a",
            "https://server/a",
        ),
        (
            "https://first.last/not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://first.last:123/not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "first.last/not-a-real-token@h.invalid/a",
            "h.invalid/a",
        ),
        (
            "not-a-real-token/not-a-real-token@server/a",
            "server/a",
        ),
        (
            "jane@first.last:not-a-real-token@server/a/b.git",
            "server/a/b.git",
        ),
        (
            "https://not-a-real-token://not-a-real-token://not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "foo::https://not-a-real-token/not-a-real-token@server/a",
            "foo::https://server/a",
        ),
        (
            "p.invalid/https://user:123/not-a-real-token@server/a",
            "p.invalid/https://server/a",
        ),
        (
            "first.last:not-a-real-token@server/a/b.git",
            "server/a/b.git",
        ),
        (
            "user:not-a-real-token@name.git",
            "name.git",
        ),
        (
            "x:/not-a-real-token@h.invalid/a",
            "h.invalid/a",
        ),
        (
            "https://not-a-real-token:1/not-a-real-token@server/a",
            "https://server/a",
        ),
        (
            "file://jane/not-a-real-token@server/a",
            "file://server/a",
        ),
        (
            "/srv/https://jane/not-a-real-token@server/a",
            "/srv/https://server/a",
        ),
        (
            "https://first.last/not-a-real-token@server/@scope/b.git",
            "https://server/@scope/b.git",
        ),
        (
            "not-a-real-token/not-a-real-token://not-a-real-token@h.invalid/a",
            "h.invalid/a",
        ),
        (
            "jane:not-a-real-token/not-a-real-token://not-a-real-token@server/a",
            "server/a",
        ),
        (
            "jane:not-a-real-token/not-a-real-token?a=not-a-real-token@server/a",
            "server/a",
        ),
        (
            "not-a-real-token/not-a-real-token?a=not-a-real-token@h.invalid/a",
            "h.invalid/a",
        ),
        (
            "https://not-a-real-token/not-a-real-token?a=not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://not-a-real-token?not-a-real-token://not-a-real-token@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "https://jane:not-a-real-token/not-a-real-token?a=not-a-real-token@server/a",
            "https://server/a",
        ),
        (
            "jane:not-a-real-token/@h.invalid/a",
            "h.invalid/a",
        ),
        (
            "jane:not-a-real-token/@server/a",
            "server/a",
        ),
        (
            "https://jane:not-a-real-token/@server/a",
            "https://server/a",
        ),
        (
            "https://not-a-real-token/@h.invalid/a",
            "https://h.invalid/a",
        ),
        (
            "jane_x://not-a-real-token@h.invalid/a",
            "h.invalid/a",
        ),
        (
            "h.invalid/a?x=jane@not-a-real-token/b",
            "h.invalid/a",
        ),
        (
            "https://h.invalid/a?x=jane@corp/not-a-real-token",
            "https://h.invalid/a",
        ),
        (
            "https://h.invalid/a;x=jane@corp/not-a-real-token",
            "https://h.invalid/a",
        ),
        (
            "https://h.invalid/a%3Fx%3Djane@corp/not-a-real-token",
            "https://h.invalid/a",
        ),
        (
            "https://h.invalid/a%23x=jane@corp/not-a-real-token",
            "https://h.invalid/a",
        ),
    ],
)
def test_repo_ref_drops_query_fragment_and_scp_credentials(
    tmp_path, monkeypatch, source, url, sent
):
    repo = git_repo(tmp_path)
    _name_repo(monkeypatch, repo, source, url)
    ref = asqav_hook.repo_ref(str(repo))
    assert ref == sent
    assert "not-a-real-token" not in ref


@pytest.mark.parametrize("source", ["origin", "env"])
@pytest.mark.parametrize(
    "ref",
    [
        "git@example.invalid:a/b.git",
        "https://example.invalid/a/b.git",
        "https://example.invalid/@scope/b.git",
        "/srv/git/a@b/c.git",
        "/srv/git/a?b#c.git",
        "file:///srv/git/a/b.git",
        "file:///srv/git/a@b/c.git",
        "file:///srv/git/C#/repo.git",
        "file:///srv/git/a?b#c.git",
        "ssh://example.invalid/a/b.git",
        "[2001:db8::1]:team@x/r.git",
        "https://[2001:db8::1]/@scope/b.git",
        "https://[2001:db8::1]:22/srv/r@v2.git",
        "https://example.invalid:8443/@scope/b.git",
        "FILE:///srv/git/a?b#c.git",
        "https://[2001:db8::1]:8443/a@b/c.git",
        "https://localhost/a@b.invalid/c.git",
        "https://gitserver:8443/@scope/b.git",
        "hg::/srv/git/a@b/c",
        "gcrypt::git@h.invalid:a/b.git",
        "[2001:db8::1]:team@x.y/r.git",
        "git@gitserver:a/b.git",
        "gitserver/@scope/b.git",
        "git@gitserver/@scope/b.git",
        "https://LOCALHOST/a@b.invalid/c.git",
        "https://192.0.2.7/a@b.invalid/c.git",
        "file:///srv/git/a@b.invalid/c.git",
        "\\\\server\\share\\a#b.git",
        "./a#b.git",
        "../a#b.git",
        ".\\a#b.git",
        "~/a#b.git",
        "192.0.2.7/a@b/c.git",
        "localhost/a@b/c.git",
        "git@192.0.2.7:a@b/c.git",
        "https://localhost:8443/a@b/c.git",
        "git@h.invalid:a/@scope/b.git",
        "h.invalid/@x.y/b.git",
        "https://h.invalid/@x.y/b.git",
        "https://gitserver/@scope.git",
        "file://gitserver/a?b#c.git",
    ],
)
def test_negctl_repo_ref_without_user_info_is_sent_unchanged(tmp_path, monkeypatch, source, ref):
    repo = git_repo(tmp_path)
    _name_repo(monkeypatch, repo, source, ref)
    assert asqav_hook.repo_ref(str(repo)) == ref


@pytest.mark.parametrize("source", ["origin", "env"])
def test_ssh_ref_still_drops_query_fragment_as_token_carriers(tmp_path, monkeypatch, source):
    # Decision: git takes "?" and "#" in an ssh:// path as path characters, but
    # a token pasted there would be sent, so ssh:// loses them; file:// keeps them.
    repo = git_repo(tmp_path)
    _name_repo(monkeypatch, repo, source, "ssh://git@h.invalid/srv/C#/repo.git")
    assert asqav_hook.repo_ref(str(repo)) == "ssh://h.invalid/srv/C"


@pytest.mark.parametrize("source", ["origin", "env"])
@pytest.mark.parametrize(
    ("ref", "sent"),
    [
        ("h.invalid:team@x.y/repo.git", "x.y/repo.git"),
        ("h.invalid:team@x:y/repo.git", "x:y/repo.git"),
        ("gitserver:team@x/repo.git", "x/repo.git"),
        ("gitserver:8443/@scope/b.git", "scope/b.git"),
        ("jane@h.invalid:a/b.git", "h.invalid:a/b.git"),
        ("https://gitserver/a@x.y/c.git", "https://x.y/c.git"),
        ("C#/repo.git", "C"),
        ("codecommit::us-east-1://profile@repo", "codecommit::us-east-1://repo"),
        ("h.invalid:team@x/repo.git", "x/repo.git"),
        ("h.invalid:repo@v2.git", "v2.git"),
        ("git@h.invalid:a@b/c.git", "b/c.git"),
        ("https://example.invalid/a@b/c.git", "https://b/c.git"),
        ("https://example.invalid:8443/srv/r@v2.git", "https://v2.git"),
        ("C:/srv/git/repo@v2.git", "v2.git"),
        ("hg::https://h.invalid/a@b/c", "hg::https://b/c"),
        ("https://gitserver/a@b/c.git", "https://b/c.git"),
        ("https://gitserver/a@v2.0/c.git", "https://v2.0/c.git"),
        ("https://gitserver/a@v2.git", "https://v2.git"),
        ("gitserver:team/repo@v2.git", "v2.git"),
        ("h.invalid:team@v2.0/repo.git", "v2.0/repo.git"),
        ("h.invalid/a@b.invalid/c.git", "b.invalid/c.git"),
        ("pkgs/lib@2/c.git", "2/c.git"),
        ("C:\\srv\\a@b\\r.git", "b\\r.git"),
        ("https://https://h.invalid/a@v2/b.git", "https://https://v2/b.git"),
        ("https://h.invalid./a@b.invalid/c.git", "https://b.invalid/c.git"),
        ("https://h.invalid/a//b@v2/c.git", "https://v2/c.git"),
        ("gitserver:team@/repo.git", "/repo.git"),
        ("gitserver:team@:x/repo.git", ":x/repo.git"),
        ("gitserver:team@@/repo.git", "/repo.git"),
    ],
)
def test_ambiguous_ref_loses_what_could_be_a_credential(tmp_path, monkeypatch, source, ref, sent):
    repo = git_repo(tmp_path)
    _name_repo(monkeypatch, repo, source, ref)
    assert asqav_hook.repo_ref(str(repo)) == sent


@pytest.mark.parametrize("source", ["origin", "env"])
@pytest.mark.parametrize(
    ("ref", "sent"),
    [
        ("https://TOKEN/@server/a", "https://TOKEN/@server/a"),
        ("https://user:123/@server/a", "https://user:123/@server/a"),
        ("TOKEN/@server/a", "TOKEN/@server/a"),
        ("first.last:TOKEN/@server/a", "first.last:TOKEN/@server/a"),
        ("foo::https://TOKEN/@server/a", "foo::https://TOKEN/@server/a"),
        ("https://first.last?name=TOKEN@server/a", "https://first.last"),
        ("https://TOKEN/TOKEN?name=TOKEN@server/a", "https://TOKEN/TOKEN"),
        ("https://first.last/TOKEN?name=TOKEN@h.invalid/a", "https://first.last/TOKEN"),
        ("TOKEN://TOKEN@h.invalid/a", "TOKEN://h.invalid/a"),
        ("https://TOKEN/TOKEN://TOKEN@h.invalid/a", "https://TOKEN/TOKEN://h.invalid/a"),
        ("/TOKEN@h.invalid/a", "/TOKEN@h.invalid/a"),
    ],
)
def test_documented_ref_that_reads_as_a_clean_one_is_still_sent(
    tmp_path, monkeypatch, source, ref, sent
):
    repo = git_repo(tmp_path)
    _name_repo(monkeypatch, repo, source, ref)
    assert asqav_hook.repo_ref(str(repo)) == sent


def test_env_ref_with_leading_space_loses_its_user_info(tmp_path, monkeypatch):
    repo = git_repo(tmp_path)
    _name_repo(monkeypatch, repo, "env", f"  https://{FAKE_LOGIN}@h.invalid/a/b.git")
    assert asqav_hook.repo_ref(str(repo)) == "  https://h.invalid/a/b.git"


@pytest.mark.parametrize("source", ["origin", "env"])
@pytest.mark.parametrize("ref", ["?token=not-a-real-token", "jane:not-a-real-token@?x=y"])
def test_ref_without_host_or_path_names_no_repository(tmp_path, monkeypatch, source, ref):
    repo = git_repo(tmp_path)
    _name_repo(monkeypatch, repo, source, ref)
    assert asqav_hook.repo_ref(str(repo)) is None


def _name_repo(monkeypatch, repo, source: str, ref: str) -> None:
    monkeypatch.delenv("ASQAV_REPO_REF", raising=False)
    if source == "env":
        monkeypatch.setenv("ASQAV_REPO_REF", ref)
    else:
        subprocess.run(["git", "remote", "add", "origin", ref], cwd=repo, check=True)


def test_read_only_turn_signs_no_origin_token(tmp_path, monkeypatch):
    repo = git_repo(tmp_path)
    _name_repo(monkeypatch, repo, "origin", f"https://{FAKE_LOGIN}@example.invalid/a/b.git")
    sid = "sess-read-only-origin"
    event = {"session_id": sid, "tool_name": "Read", "cwd": str(repo), "tool_input": {}}
    for name in ("PreToolUse", "PostToolUse"):
        assert run_hook(dict(event, hook_event_name=name)).returncode == 0
    bodies = mock_signing(monkeypatch, "--harness", "claude-code")
    asqav_hook.handle_stop(dict(event, hook_event_name="Stop"))
    assert bodies[sid]["change_class"] == "read"
    assert bodies[sid]["repo_ref"] == "https://example.invalid/a/b.git"
    assert "not-a-real-token" not in json.dumps(bodies[sid])


@pytest.mark.parametrize(
    ("origin", "sent"),
    [
        (
            "https://example.invalid/a/b.git?token=not-a-real-token",
            "https://example.invalid/a/b.git",
        ),
        (
            "https://example.invalid/a/b.git#token=not-a-real-token",
            "https://example.invalid/a/b.git",
        ),
        (
            "oauth2:not-a-real-token@example.invalid:a/b.git",
            "example.invalid:a/b.git",
        ),
        (
            "oauth2:not-a-real-token@not-a-real-token@example.invalid:a/b.git",
            "example.invalid:a/b.git",
        ),
        (
            "https://u:not-a-real-token/not-a-real-token@example.invalid/a",
            "https://example.invalid/a",
        ),
        (
            "https://not-a-real-token?part@example.invalid/a",
            "https://example.invalid/a",
        ),
        (
            "https://jane:1//0gnot-a-real-token@example.invalid/a",
            "https://example.invalid/a",
        ),
        (
            "jane@corp.invalid:not-a-real-token@example.invalid:a/b.git",
            "example.invalid:a/b.git",
        ),
        (
            "codecommit::us-east-1://not-a-real-token@my-repo",
            "codecommit::us-east-1://my-repo",
        ),
        (
            "https://not-a-real-token#not-a-real-token@example.invalid/a",
            "https://example.invalid/a",
        ),
        (
            "/srv/m/https://jane:not-a-real-token@example.invalid/a",
            "/srv/m/https://example.invalid/a",
        ),
        (
            "first.last:not-a-real-token@example.invalid",
            "example.invalid",
        ),
    ],
)
def test_read_only_turn_signs_no_origin_query_fragment_or_scp_token(
    tmp_path, monkeypatch, origin, sent
):
    repo = git_repo(tmp_path)
    _name_repo(monkeypatch, repo, "origin", origin)
    sid = "sess-read-only-origin-2"
    event = {"session_id": sid, "tool_name": "Read", "cwd": str(repo), "tool_input": {}}
    for name in ("PreToolUse", "PostToolUse"):
        assert run_hook(dict(event, hook_event_name=name)).returncode == 0
    bodies = mock_signing(monkeypatch, "--harness", "claude-code")
    asqav_hook.handle_stop(dict(event, hook_event_name="Stop"))
    assert bodies[sid]["change_class"] == "read"
    assert bodies[sid]["repo_ref"] == sent
    assert "not-a-real-token" not in json.dumps(bodies[sid])


def test_sign_request_none_outside_git_repo(tmp_path):
    bare = tmp_path / "no-repo"
    bare.mkdir()
    summary = asqav_hook.build_session_summary("s", [])
    body = asqav_hook.build_sign_request(
        summary=summary, agent_id="agt_test", cwd=str(bare), session_id="s"
    )
    assert body is None


def test_change_class_execute_for_bash_only():
    summary = asqav_hook.build_session_summary(
        "s", [{"event": "post", "command_sha256": "a" * 64, "program": "ls"}]
    )
    assert asqav_hook.change_class_for(summary) == "execute"


# ---------------------------------------------------------------------------
# Fail-open
# ---------------------------------------------------------------------------


def test_fail_open_when_api_down(tmp_path):
    """Asqav API unreachable: the Stop hook must warn and exit 0."""
    repo = git_repo(tmp_path)
    sid = "sess-failopen-1"
    pre = {
        "session_id": sid,
        "hook_event_name": "PostToolUse",
        "tool_name": "Write",
        "cwd": str(repo),
        "tool_input": {"file_path": str(repo / "a.txt"), "content": "x"},
        "tool_response": {"success": True},
    }
    assert run_hook(pre).returncode == 0
    stop = {"session_id": sid, "hook_event_name": "Stop", "cwd": str(repo)}
    result = run_hook(
        stop,
        {
            "ASQAV_API_KEY": "sk_test_unreachable",
            "ASQAV_AGENT_ID": "agt_unreachable",
            # Closed local port: connection refused instantly, no real call.
            "ASQAV_API_URL": "http://127.0.0.1:1",
        },
    )
    assert result.returncode == 0
    assert b"warning" in result.stderr
    assert b"session is unaffected" in result.stderr


def test_fail_open_on_garbage_stdin():
    result = subprocess.run(
        [sys.executable, SCRIPT], input=b"not json {{{", capture_output=True, timeout=30
    )
    assert result.returncode == 0
    assert b"warning" in result.stderr


def test_enforcement_mode_is_observe_only_fail_open(tmp_path):
    """795: the hook is evidence, never a gate. Every event kind exits 0 and
    emits no blocking decision, and the source never uses exit code 2."""
    import pathlib
    import re

    source = pathlib.Path(SCRIPT).read_text()
    assert not re.search(r"\b_?exit\s*\(\s*2\s*[,)]", source), "blocking exit code in use"
    assert not re.search(r"return\s+2\b", source), "blocking return code in use"
    assert not re.search(r"SystemExit\s*\(\s*2\b", source), "blocking SystemExit in use"
    sid = "sess-mode-1"
    for event_name in ("PreToolUse", "PostToolUse", "Stop", "SessionEnd"):
        event = {
            "session_id": sid,
            "hook_event_name": event_name,
            "tool_name": "Write",
            "cwd": str(tmp_path),
            "tool_input": {"file_path": str(tmp_path / "a.txt"), "content": "x"},
        }
        result = run_hook(event)
        assert result.returncode == 0, event_name
        assert b"decision" not in result.stdout, event_name


def test_stop_without_api_key_warns_and_exits_zero(tmp_path):
    repo = git_repo(tmp_path)
    sid = "sess-nokey-1"
    event = {
        "session_id": sid,
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "cwd": str(repo),
        "tool_input": {"command": "echo hi"},
        "tool_response": {"stdout": "hi", "stderr": "", "exit_code": 0},
    }
    assert run_hook(event).returncode == 0
    env = {k: "" for k in ("ASQAV_API_KEY", "ASQAV_AGENT_ID")}
    result = run_hook({"session_id": sid, "hook_event_name": "Stop", "cwd": str(repo)}, env)
    assert result.returncode == 0
    assert b"ASQAV_API_KEY" in result.stderr


def test_stop_with_empty_buffer_is_silent(tmp_path):
    result = run_hook({"session_id": "sess-empty", "hook_event_name": "Stop", "cwd": str(tmp_path)})
    assert result.returncode == 0
    assert result.stderr == b""


def test_buffer_rotation_prevents_double_sign(tmp_path, monkeypatch):
    """After a successful sign the buffer rotates; a second Stop signs nothing."""
    sid = "sess-rotate-1"
    asqav_hook.append_record(sid, {"event": "post", "command_sha256": "a" * 64, "program": "ls"})
    assert asqav_hook.load_records(sid)
    asqav_hook.rotate_buffer(sid)
    assert asqav_hook.load_records(sid) == []


# ---------------------------------------------------------------------------
# User-visible output (hook JSON systemMessage)
# ---------------------------------------------------------------------------


def test_stop_success_emits_system_message_json(tmp_path, monkeypatch, capsys):
    """The receipt line reaches the user via the documented systemMessage field.

    Plain stdout from a Stop hook never reaches the user, so the success
    path must print exactly one JSON object with systemMessage.
    """
    repo = git_repo(tmp_path)
    sid = "sess-sysmsg-1"
    asqav_hook.append_record(sid, {"event": "post", "command_sha256": "a" * 64, "program": "ls"})
    monkeypatch.setenv("ASQAV_API_KEY", "sk_test_fake")
    monkeypatch.setenv("ASQAV_AGENT_ID", "agt_fake")
    fake = {
        "signature_id": "sig_TESTONLY",
        "verification_url": "https://asqav.com/verify/sig_TESTONLY",
    }
    monkeypatch.setattr(asqav_hook, "sign_via_sdk", lambda *a, **k: fake)
    monkeypatch.setattr(asqav_hook, "sign_via_https", lambda *a, **k: fake)
    asqav_hook.handle_stop({"session_id": sid, "hook_event_name": "Stop", "cwd": str(repo)})
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)  # entire stdout is one parseable JSON object
    assert "sig_TESTONLY" in payload["systemMessage"]
    assert "https://asqav.com/verify/sig_TESTONLY" in payload["systemMessage"]


def test_stop_without_api_key_emits_system_message(tmp_path):
    """The missing-key warning is user-visible, not only a stderr line."""
    repo = git_repo(tmp_path)
    sid = "sess-nokey-2"
    event = {
        "session_id": sid,
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "cwd": str(repo),
        "tool_input": {"command": "echo hi"},
        "tool_response": {"stdout": "hi", "stderr": "", "exit_code": 0},
    }
    assert run_hook(event).returncode == 0
    env = {k: "" for k in ("ASQAV_API_KEY", "ASQAV_AGENT_ID")}
    result = run_hook({"session_id": sid, "hook_event_name": "Stop", "cwd": str(repo)}, env)
    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert "ASQAV_API_KEY" in payload["systemMessage"]


# ---------------------------------------------------------------------------
# Buffer permissions
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_buffer_dir_and_files_are_private(tmp_path):
    """Fresh buffer dir is 0700 and buffer files are 0600 (temp dir is shared on Linux)."""
    sid = "sess-perms-1"
    asqav_hook.append_record(sid, {"event": "post", "command_sha256": "a" * 64, "program": "ls"})
    dir_mode = stat.S_IMODE(os.stat(asqav_hook.buffer_dir()).st_mode)
    file_mode = stat.S_IMODE(os.stat(asqav_hook.buffer_path(sid)).st_mode)
    assert dir_mode == 0o700
    assert file_mode == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_buffer_dir_reclaims_loose_permissions(tmp_path, monkeypatch):
    """A pre-existing world-readable buffer dir is tightened to 0700."""
    loose = tmp_path / "loose-buffers"
    loose.mkdir(mode=0o755)
    monkeypatch.setenv("ASQAV_BUFFER_DIR", str(loose))
    asqav_hook.buffer_dir()
    assert stat.S_IMODE(os.stat(loose).st_mode) == 0o700


def test_broken_sdk_falls_back_to_https(monkeypatch, capsys):
    """A broken asqav module (AttributeError) must still sign via HTTPS."""
    import json as _json

    import scripts.asqav_hook as h

    def boom(*a, **k):
        raise AttributeError("module 'asqav' has no attribute 'init'")

    captured = {}

    def fake_https(body, *, api_key, agent_id):
        captured["used"] = True
        return {"signature_id": "sig_test", "verify_url": "https://asqav.com/verify/sig_test"}

    monkeypatch.setattr(h, "sign_via_sdk", boom)
    monkeypatch.setattr(h, "sign_via_https", fake_https)
    monkeypatch.setenv("ASQAV_API_KEY", "sk_test_x")
    monkeypatch.setenv("ASQAV_AGENT_ID", "agt_x")
    h.rotate_buffer("t-fallback")
    h.handle_post_tool_use(
        {
            "session_id": "t-fallback",
            "tool_name": "Edit",
            "tool_input": {"file_path": "scripts/asqav_hook.py"},
            "tool_response": {},
        }
    )
    capsys.readouterr()
    h.handle_stop({"session_id": "t-fallback", "cwd": "."})
    out = capsys.readouterr().out
    assert captured.get("used") is True, "HTTPS fallback was not used"
    msg = _json.loads(out)
    assert "sig_test" in msg.get("systemMessage", "")


# ---------------------------------------------------------------------------
# OpenAI Codex: same hook protocol, apply_patch edits, argv shell commands
# ---------------------------------------------------------------------------

CODEX = ("--harness", "codex")


def test_codex_apply_patch_hashes_every_touched_file(tmp_path):
    repo = git_repo(tmp_path)
    sid = "codex-patch-1"
    patch = (
        "*** Begin Patch\n"
        "*** Update File: a.txt\n@@\n-hello\n+bye\n"
        "*** Add File: b.txt\n+new\n"
        "*** End Patch\n"
    )
    pre = {
        "session_id": sid,
        "hook_event_name": "PreToolUse",
        "tool_name": "apply_patch",
        "turn_id": "t1",
        "cwd": str(repo),
        "tool_input": {"command": patch},
    }
    assert run_hook(pre, args=CODEX).returncode == 0
    (repo / "a.txt").write_text("bye\n")
    (repo / "b.txt").write_text("new\n")
    assert run_hook(dict(pre, hook_event_name="PostToolUse", tool_response="ok"), args=CODEX).returncode == 0

    summary = asqav_hook.build_session_summary(sid, asqav_hook.load_records(sid))
    files = {os.path.basename(p): v for p, v in summary["files"].items()}
    assert files["a.txt"]["pre_sha256"] == hashlib.sha256(b"hello\n").hexdigest()
    assert files["a.txt"]["post_sha256"] == hashlib.sha256(b"bye\n").hexdigest()
    assert files["b.txt"]["pre_sha256"] is None
    assert files["b.txt"]["post_sha256"] == hashlib.sha256(b"new\n").hexdigest()


def test_codex_patch_under_edit_alias_still_parsed(tmp_path):
    paths = asqav_hook.file_paths_from_input(
        "Edit", {"command": "*** Begin Patch\n*** Delete File: old.py\n*** End Patch\n"}, "/r"
    )
    assert paths == ["/r/old.py"]


def test_codex_shell_argv_is_hashed_never_stored(tmp_path):
    sid = "codex-shell-1"
    event = {
        "session_id": sid,
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "cwd": str(tmp_path),
        "tool_input": {"command": ["bash", "-lc", "curl -H 'token: s3cret' x"]},
        "tool_response": "done",
    }
    assert run_hook(event, args=CODEX).returncode == 0
    raw = open(asqav_hook.buffer_path(sid), encoding="utf-8").read()
    assert "s3cret" not in raw
    record = asqav_hook.load_records(sid)[0]
    assert record["program"] == "bash"
    assert record["command_sha256"] == asqav_hook.sha256_text("bash -lc curl -H 'token: s3cret' x")


def test_codex_receipt_names_codex_as_the_producer(tmp_path, monkeypatch):
    repo = git_repo(tmp_path)
    monkeypatch.setattr(sys, "argv", ["asqav_hook.py", *CODEX])
    summary = asqav_hook.build_session_summary("codex-wire", [{"event": "post", "file_path": "a.txt", "post_sha256": "y" * 64}])
    body = asqav_hook.build_sign_request(summary=summary, agent_id="agt_test", cwd=str(repo), session_id="codex-wire")
    assert body["authored_by"]["tool"] == "codex"
    assert body["authored_by"]["attestation_source"] == "codex-hooks"
    assert body["change_ref"] == "codex:session:codex-wire"


def test_harness_env_selects_codex(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["asqav_hook.py"])
    monkeypatch.setenv("ASQAV_HARNESS", "codex")
    assert asqav_hook.harness()["tool"] == "codex"
    monkeypatch.delenv("ASQAV_HARNESS")
    missing = asqav_hook.harness()
    assert missing["tool"] == "unknown"
    assert missing["attestation_source"] == "unknown-hooks"
    assert missing["attribution_status"] == "incomplete"
    assert missing["attribution_reason"] == "missing-harness-identity"


def test_api_base_rejects_remote_http(monkeypatch):
    monkeypatch.setenv("ASQAV_API_URL", "http://api.example.com")
    with pytest.raises(ValueError, match="must use https"):
        asqav_hook.api_base()


def test_api_base_accepts_loopback_http(monkeypatch):
    monkeypatch.setenv("ASQAV_API_URL", "http://127.0.0.1:8765")
    assert asqav_hook.api_base() == "http://127.0.0.1:8765/api/v1"
    monkeypatch.setenv("ASQAV_API_URL", "https://api.example.com")
    assert asqav_hook.api_base() == "https://api.example.com/api/v1"


def test_sign_via_https_quotes_agent_id(monkeypatch):
    monkeypatch.setenv("ASQAV_API_URL", "https://api.example.com")
    seen = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"ok": true}'

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        return FakeResp()

    monkeypatch.setattr(asqav_hook.urllib.request, "urlopen", fake_urlopen)
    out = asqav_hook.sign_via_https({"x": 1}, api_key="sk", agent_id="a/b?c=d")
    assert out == {"ok": True}
    assert seen["url"] == "https://api.example.com/api/v1/agents/a%2Fb%3Fc%3Dd/sign"


def test_open_private_refuses_symlink(tmp_path):
    if not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("no O_NOFOLLOW")
    target = tmp_path / "target.txt"
    target.write_text("orig")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    with pytest.raises(OSError):
        asqav_hook.open_private(str(link))
    assert target.read_text() == "orig"
