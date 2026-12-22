"""Tests for explicit harness attribution and coverage-gap recording.

Covers: absent/recognized/conflicting/new-client harness identity, unknown vs
irrelevant hook events, other tool classes, denial and failure handling,
observation-only enforcement, configs and a side-by-side Claude+Codex e2e.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import REPO_ROOT, SCRIPT, asqav_hook, git_repo, mock_signing, run_hook


def _buffer_text(sid: str) -> str:
    path = asqav_hook.buffer_path(sid)
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def capture_body(
    tmp_path,
    monkeypatch,
    sid: str,
    *,
    args: tuple[str, ...] = (),
    env_harness: str | None = None,
    records: list[dict] | None = None,
) -> dict:
    """Run handle_stop in-process with mocked signing and return the request body."""
    repo = git_repo(tmp_path)
    bodies = mock_signing(monkeypatch, *args)
    if env_harness is None:
        monkeypatch.delenv("ASQAV_HARNESS", raising=False)
    else:
        monkeypatch.setenv("ASQAV_HARNESS", env_harness)
    for record in records if records is not None else [
        {"event": "post", "command_sha256": "a" * 64, "program": "ls"}
    ]:
        asqav_hook.append_record(sid, record)
    asqav_hook.handle_stop(
        {"session_id": sid, "hook_event_name": "Stop", "cwd": str(repo)}
    )
    return bodies[sid]


# ---------------------------------------------------------------------------
# 1. Harness identity variants
# ---------------------------------------------------------------------------


def test_identity_absent_is_unknown_incomplete(tmp_path, monkeypatch):
    body = capture_body(tmp_path, monkeypatch, "id-absent")
    ab = body["authored_by"]
    assert ab["tool"] == "unknown"
    assert ab["attestation_source"] == "unknown-hooks"
    assert ab["attribution_status"] == "incomplete"
    assert ab["attribution_reason"] == "missing-harness-identity"
    assert body["change_ref"].startswith("unknown:session:")


def test_identity_recognized_via_arg_and_env(tmp_path, monkeypatch):
    body = capture_body(
        tmp_path, monkeypatch, "id-claude", args=("--harness", "claude-code")
    )
    ab = body["authored_by"]
    assert ab["tool"] == "claude-code"
    assert ab["attestation_source"] == "claude-code-hooks"
    assert ab["attribution_status"] == "complete"
    assert "attribution_reason" not in ab
    assert body["change_ref"].startswith("claude-code:session:")

    body = capture_body(tmp_path, monkeypatch, "id-codex", env_harness="codex")
    ab = body["authored_by"]
    assert ab["tool"] == "codex"
    assert ab["attestation_source"] == "codex-hooks"
    assert ab["attribution_status"] == "complete"
    assert "attribution_reason" not in ab
    assert body["change_ref"].startswith("codex:session:")

    body = capture_body(
        tmp_path, monkeypatch, "id-eq", args=("--harness=claude-code",)
    )
    assert body["authored_by"]["tool"] == "claude-code"


def test_identity_conflict_is_unknown_incomplete(tmp_path, monkeypatch):
    body = capture_body(
        tmp_path,
        monkeypatch,
        "id-conflict-env",
        args=("--harness", "codex"),
        env_harness="claude-code",
    )
    ab = body["authored_by"]
    assert ab["tool"] == "unknown"
    assert ab["attestation_source"] == "unknown-hooks"
    assert ab["attribution_status"] == "incomplete"
    assert ab["attribution_reason"] == "conflicting-harness-identity"

    body = capture_body(
        tmp_path,
        monkeypatch,
        "id-conflict-args",
        args=("--harness", "codex", "--harness", "claude-code"),
    )
    assert body["authored_by"]["tool"] == "unknown"
    assert body["authored_by"]["attribution_reason"] == "conflicting-harness-identity"


def test_identity_new_client_is_unknown_never_claude_code(tmp_path, monkeypatch):
    for sid, args, env_harness in [
        ("id-cursor", ("--harness", "cursor"), None),
        ("id-opencode", (), "opencode"),
    ]:
        body = capture_body(tmp_path, monkeypatch, sid, args=args, env_harness=env_harness)
        ab = body["authored_by"]
        assert ab["tool"] == "unknown"
        assert ab["attestation_source"] == "unknown-hooks"
        assert ab["attribution_status"] == "unknown"
        assert ab["attribution_reason"] == "unrecognized-harness-identity"
        assert body["change_ref"].startswith("unknown:session:")


def test_identity_never_inferred_from_tool_name(tmp_path, monkeypatch):
    repo = git_repo(tmp_path)
    patch = (
        "*** Begin Patch\n*** Update File: a.txt\n@@\n-hello\n+bye\n*** End Patch\n"
    )
    sid_patch, sid_edit = "infer-patch", "infer-edit"
    for sid, pre, post in [
        (
            sid_patch,
            {
                "session_id": sid_patch,
                "hook_event_name": "PreToolUse",
                "tool_name": "apply_patch",
                "cwd": str(repo),
                "tool_input": {"command": patch},
            },
            {
                "session_id": sid_patch,
                "hook_event_name": "PostToolUse",
                "tool_name": "apply_patch",
                "cwd": str(repo),
                "tool_input": {"command": patch},
                "tool_response": "ok",
            },
        ),
        (
            sid_edit,
            {
                "session_id": sid_edit,
                "hook_event_name": "PreToolUse",
                "tool_name": "Edit",
                "cwd": str(repo),
                "tool_input": {"file_path": str(repo / "a.txt")},
            },
            {
                "session_id": sid_edit,
                "hook_event_name": "PostToolUse",
                "tool_name": "Edit",
                "cwd": str(repo),
                "tool_input": {"file_path": str(repo / "a.txt")},
                "tool_response": {"ok": True},
            },
        ),
    ]:
        assert run_hook(pre).returncode == 0
        assert run_hook(post).returncode == 0
        # Same repo is now mutated; still a confirmed post record for both sessions.
    # Build the sign bodies in-process with NO harness identity: tool names in
    # the records must not leak into attribution.
    monkeypatch.delenv("ASQAV_HARNESS", raising=False)
    bodies = mock_signing(monkeypatch)
    for sid in (sid_patch, sid_edit):
        asqav_hook.handle_stop(
            {"session_id": sid, "hook_event_name": "Stop", "cwd": str(repo)}
        )
    for sid in (sid_patch, sid_edit):
        ab = bodies[sid]["authored_by"]
        assert ab["tool"] == "unknown"
        assert ab["attestation_source"] == "unknown-hooks"
        assert ab["attribution_status"] == "incomplete"


# ---------------------------------------------------------------------------
# 2. Unknown hook events
# ---------------------------------------------------------------------------


def test_unknown_event_warns_records_gap_without_payloads():
    sid = "sess-future-1"
    event = {
        "session_id": sid,
        "hook_event_name": "FutureHook",
        "tool_input": {"password": "SECRET_INPUT_VALUE"},
        "tool_response": {"output": "SECRET_RESPONSE_VALUE"},
        "prompt": "SECRET_PROMPT_VALUE",
    }
    result = run_hook(event)
    assert result.returncode == 0
    assert b"permissionDecision" not in result.stdout
    assert b'"decision"' not in result.stdout
    assert b"unhandled hook event" in result.stderr
    records = asqav_hook.load_records(sid)
    assert len(records) == 1
    rec = records[0]
    assert rec["event"] == "gap"
    assert rec["gap"] == "unhandled_event"
    assert rec["hook_event_name"] == "FutureHook"
    raw = _buffer_text(sid)
    assert "SECRET" not in raw
    assert "SECRET" not in json.dumps(records)
    summary = asqav_hook.build_session_summary(sid, records)
    assert "SECRET" not in json.dumps(summary)
    assert summary["coverage"]["delivered_events_gap_free"] is False
    assert summary["coverage"]["gaps"] == {"unhandled_event": 1}
    assert summary["coverage"]["unhandled_event_names"] == ["FutureHook"]
    assert asqav_hook.change_class_for(summary) == "read"


def test_unknown_event_without_session_id_still_warns_and_exits_zero(tmp_path):
    result = run_hook({"hook_event_name": "FutureHook", "prompt": "SECRET"})
    assert result.returncode == 0
    assert b"unhandled hook event" in result.stderr
    buf_dir = tmp_path / "buffers"
    if buf_dir.exists():
        assert list(buf_dir.glob("session_*.jsonl")) == []


# ---------------------------------------------------------------------------
# 3. Irrelevant lifecycle events are silently ignored
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["UserPromptSubmit", "Notification", "SessionStart", "PermissionRequest", "SubagentStop"],
)
def test_irrelevant_events_are_silent_and_unbuffered(name):
    sid = f"irr-{name}"
    event = {
        "session_id": sid,
        "hook_event_name": name,
        "prompt": "SECRET_PROMPT",
        "tool_input": {"content": "SECRET_INPUT"},
        "tool_response": "SECRET_RESPONSE",
    }
    result = run_hook(event)
    assert result.returncode == 0
    assert result.stdout == b""
    assert result.stderr == b""
    assert asqav_hook.load_records(sid) == []
    assert not os.path.exists(asqav_hook.buffer_path(sid))
    assert b"unhandled hook event" in run_hook({**event, "hook_event_name": "FutureHook"}).stderr
    assert [r["hook_event_name"] for r in asqav_hook.load_records(sid)] == ["FutureHook"]


# ---------------------------------------------------------------------------
# 4. Other tool classes become sanitized gaps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool", ["Read", "mcp__srv__tool"])
def test_other_tool_classes_record_gap_only(tool):
    sid = f"other-{tool}"
    event = {
        "session_id": sid,
        "hook_event_name": "PostToolUse",
        "tool_name": tool,
        "tool_input": {"file_path": "/etc/SECRET_PATH", "content": "SECRET_INPUT"},
        "tool_response": {"content": "SECRET_RESPONSE"},
    }
    result = run_hook(event)
    assert result.returncode == 0
    assert result.stdout == b""
    records = asqav_hook.load_records(sid)
    assert len(records) == 1
    rec = records[0]
    assert rec["event"] == "gap"
    assert rec["gap"] == "unrecorded_tool"
    assert rec["tool_name"] == tool
    assert "SECRET" not in _buffer_text(sid)
    assert "SECRET" not in json.dumps(records)
    summary = asqav_hook.build_session_summary(sid, records)
    assert summary["files"] == {}
    assert summary["bash_calls"] == []
    assert summary["coverage"]["delivered_events_gap_free"] is False
    assert summary["coverage"]["gaps"] == {"unrecorded_tool": 1}
    assert asqav_hook.change_class_for(summary) == "read"


# ---------------------------------------------------------------------------
# 5. Denial: pre-only never reports a write
# ---------------------------------------------------------------------------


def test_denied_write_never_reports_action_ran(tmp_path, monkeypatch, capsys):
    repo = git_repo(tmp_path)
    target = repo / "new.txt"
    sid = "sess-deny-1"
    pre = {
        "session_id": sid,
        "hook_event_name": "PreToolUse",
        "tool_name": "Write",
        "cwd": str(repo),
        "tool_input": {"file_path": str(target), "content": "SECRET_CONTENT_PRE"},
    }
    denied = {
        "session_id": sid,
        "hook_event_name": "PermissionDenied",
        "tool_name": "Write",
        "tool_input": {"file_path": str(target), "content": "SECRET_CONTENT_DENIED"},
        "reason": "SECRET_DENIAL_REASON",
    }
    assert run_hook(pre).returncode == 0
    result = run_hook(denied)
    assert result.returncode == 0
    assert b"permissionDecision" not in result.stdout
    assert b'"decision"' not in result.stdout
    records = asqav_hook.load_records(sid)
    assert [r["event"] for r in records] == ["pre", "gap"]
    assert records[1]["gap"] == "denied_tool"
    assert records[1]["tool_name"] == "Write"
    raw = _buffer_text(sid)
    assert "SECRET" not in raw
    summary = asqav_hook.build_session_summary(sid, records)
    assert summary["files"] == {}
    assert summary["tool_call_count"] == 0
    assert asqav_hook.change_class_for(summary) == "read"
    assert summary["coverage"]["delivered_events_gap_free"] is False
    assert summary["coverage"]["gaps"] == {"denied_tool": 1, "unconfirmed_pre": 1}
    assert summary["coverage"]["unconfirmed_files"] == [str(target)]

    # Signed STOP surfaces the coverage gap in one systemMessage line.
    bodies = mock_signing(monkeypatch, "--harness", "claude-code")
    asqav_hook.handle_stop(
        {"session_id": sid, "hook_event_name": "Stop", "cwd": str(repo)}
    )
    out = capsys.readouterr().out.strip()
    assert len(out.splitlines()) == 1
    payload = json.loads(out)
    msg = payload["systemMessage"]
    assert "record coverage incomplete" in msg
    assert "denied_tool=1" in msg
    assert "no completed file or shell action recorded" in msg
    assert "write" not in msg.lower()
    assert bodies[sid]["change_class"] == "read"
    assert bodies[sid]["hash"] == bodies[sid]["change_digest"]


def test_pre_only_without_denial_event_is_unconfirmed(tmp_path):
    repo = git_repo(tmp_path)
    target = repo / "never-written.txt"
    sid = "sess-pre-only-1"
    pre = {
        "session_id": sid,
        "hook_event_name": "PreToolUse",
        "tool_name": "Write",
        "cwd": str(repo),
        "tool_input": {"file_path": str(target), "content": "SECRET_CONTENT"},
    }
    assert run_hook(pre).returncode == 0
    records = asqav_hook.load_records(sid)
    summary = asqav_hook.build_session_summary(sid, records)
    assert summary["files"] == {}
    assert asqav_hook.change_class_for(summary) == "read"
    assert summary["coverage"]["delivered_events_gap_free"] is False
    assert summary["coverage"]["gaps"] == {"unconfirmed_pre": 1}
    assert summary["coverage"]["unconfirmed_files"] == [str(target)]


def _run_tool(sid: str, repo, tool: str, tool_input: dict, *events: str) -> None:
    for name in events:
        event = {
            "session_id": sid,
            "hook_event_name": name,
            "tool_name": tool,
            "cwd": str(repo),
            "tool_input": tool_input,
        }
        assert run_hook(event).returncode == 0


def _summary(sid: str) -> dict:
    return asqav_hook.build_session_summary(sid, asqav_hook.load_records(sid))


def test_multi_file_patch_counts_as_one_call(tmp_path):
    repo = git_repo(tmp_path)
    names = ["a.txt", "b.txt", "c.txt"]
    patch = "*** Begin Patch\n" + "".join(
        f"*** Update File: {name}\n@@\n-x\n+y\n" for name in names
    ) + "*** End Patch"
    sid = "sess-multi-1"
    _run_tool(sid, repo, "apply_patch", {"command": patch}, "PreToolUse", "PostToolUse")
    summary = _summary(sid)
    assert sorted(summary["files"]) == [str(repo / name) for name in names]
    assert summary["tool_call_count"] == 1
    assert summary["coverage"] == {"delivered_events_gap_free": True, "gaps": {}}

    edit = {"file_path": str(repo / "a.txt")}
    _run_tool(sid, repo, "Edit", edit, "PreToolUse", "PostToolUse")
    _run_tool(sid, repo, "Edit", edit, "PreToolUse", "PostToolUse")
    _run_tool(sid, repo, "Bash", {"command": "ls"}, "PostToolUse")
    assert _summary(sid)["tool_call_count"] == 4


@pytest.mark.parametrize(
    "events",
    [("PreToolUse", "PostToolUse", "PreToolUse"), ("PreToolUse", "PreToolUse", "PostToolUse")],
)
def test_edit_without_outcome_is_a_gap_on_a_changed_file(tmp_path, events):
    repo = git_repo(tmp_path)
    target = str(repo / "a.txt")
    sid = "sess-lost-edit-1"
    _run_tool(sid, repo, "Edit", {"file_path": target}, *events)
    summary = _summary(sid)
    assert list(summary["files"]) == [target]
    assert summary["tool_call_count"] == 1
    assert summary["coverage"] == {
        "delivered_events_gap_free": False,
        "gaps": {"unconfirmed_pre": 1},
        "unconfirmed_files": [target],
    }


def test_negctl_post_without_pre_does_not_hide_a_lost_edit(tmp_path):
    # NEGCTL: a post with no pre must not pay for the edit that is lost after it.
    repo = git_repo(tmp_path)
    target = str(repo / "a.txt")
    sid = "sess-lost-edit-2"
    _run_tool(sid, repo, "Edit", {"file_path": target}, "PostToolUse", "PreToolUse")
    coverage = _summary(sid)["coverage"]
    assert coverage["delivered_events_gap_free"] is False
    assert coverage["unconfirmed_files"] == [target]


# ---------------------------------------------------------------------------
# 6. Failures and error responses
# ---------------------------------------------------------------------------


def test_post_tool_use_failure_records_failed_gap_only(tmp_path):
    repo = git_repo(tmp_path)
    for sid, tool, tool_input in [
        ("fail-write", "Write", {"file_path": str(repo / "f.txt"), "content": "SECRET"}),
        ("fail-bash", "Bash", {"command": "echo SECRET_COMMAND"}),
    ]:
        event = {
            "session_id": sid,
            "hook_event_name": "PostToolUseFailure",
            "tool_name": tool,
            "cwd": str(repo),
            "tool_input": tool_input,
            "error": "SECRET_ERROR_TEXT",
            "is_interrupt": False,
        }
        result = run_hook(event)
        assert result.returncode == 0
        assert result.stdout == b""
        records = asqav_hook.load_records(sid)
        assert len(records) == 1
        assert records[0]["event"] == "gap"
        assert records[0]["gap"] == "failed_tool"
        assert records[0]["tool_name"] == tool
        assert "SECRET" not in _buffer_text(sid)
        summary = asqav_hook.build_session_summary(sid, records)
        assert summary["files"] == {}
        assert summary["bash_calls"] == []
        assert summary["tool_call_count"] == 0
        assert asqav_hook.change_class_for(summary) == "read"
        assert summary["coverage"]["gaps"] == {"failed_tool": 1}


def test_post_tool_use_error_response_is_failed_gap(tmp_path):
    repo = git_repo(tmp_path)
    sid = "fail-bash-resp"
    event = {
        "session_id": sid,
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "cwd": str(repo),
        "tool_input": {"command": "ls"},
        "tool_response": {"is_error": True, "error": "denied SECRET_ERROR"},
    }
    assert run_hook(event).returncode == 0
    records = asqav_hook.load_records(sid)
    assert len(records) == 1
    assert records[0]["gap"] == "failed_tool"
    assert "command_sha256" not in records[0]
    assert "SECRET" not in _buffer_text(sid)
    summary = asqav_hook.build_session_summary(sid, records)
    assert summary["bash_calls"] == []
    assert asqav_hook.change_class_for(summary) == "read"
    assert summary["coverage"]["gaps"] == {"failed_tool": 1}


def test_post_tool_use_denied_response_is_denied_gap(tmp_path):
    repo = git_repo(tmp_path)
    sid = "deny-edit-resp"
    event = {
        "session_id": sid,
        "hook_event_name": "PostToolUse",
        "tool_name": "Edit",
        "cwd": str(repo),
        "tool_input": {"file_path": str(repo / "a.txt"), "new_string": "SECRET"},
        "tool_response": {"denied": True, "reason": "SECRET_REASON"},
    }
    assert run_hook(event).returncode == 0
    records = asqav_hook.load_records(sid)
    assert len(records) == 1
    assert records[0]["event"] == "gap"
    assert records[0]["gap"] == "denied_tool"
    assert "SECRET" not in _buffer_text(sid)
    summary = asqav_hook.build_session_summary(sid, records)
    assert summary["files"] == {}
    assert summary["coverage"]["gaps"] == {"denied_tool": 1}


# ---------------------------------------------------------------------------
# 7. Observation only: never emit an enforcement decision
# ---------------------------------------------------------------------------


def test_hook_never_emits_enforcement_decisions(tmp_path):
    repo = git_repo(tmp_path)
    target = str(repo / "new.txt")
    events = [
        {
            "session_id": "obs-1",
            "hook_event_name": "PreToolUse",
            "tool_name": "Write",
            "cwd": str(repo),
            "tool_input": {"file_path": target, "content": "x"},
        },
        {
            "session_id": "obs-2",
            "hook_event_name": "PermissionRequest",
            "tool_name": "Write",
            "tool_input": {"file_path": target},
        },
        {
            "session_id": "obs-3",
            "hook_event_name": "PermissionDenied",
            "tool_name": "Write",
            "tool_input": {"file_path": target},
            "reason": "no",
        },
        {
            "session_id": "obs-4",
            "hook_event_name": "PostToolUseFailure",
            "tool_name": "Bash",
            "tool_input": {"command": "ls"},
            "error": "boom",
        },
        {"session_id": "obs-5", "hook_event_name": "MysteryEvent", "prompt": "x"},
        {
            "session_id": "obs-6",
            "hook_event_name": "PostToolUse",
            "tool_name": "Read",
            "tool_input": {"file_path": target},
            "tool_response": "x",
        },
    ]
    for event in events:
        result = run_hook(event)
        assert result.returncode == 0
        assert b"permissionDecision" not in result.stdout
        assert b'"decision"' not in result.stdout
        assert b"hookSpecificOutput" not in result.stdout
    gaps = [r["gap"] for n in range(3, 7) for r in asqav_hook.load_records(f"obs-{n}")]
    assert gaps == ["denied_tool", "failed_tool", "unhandled_event", "unrecorded_tool"]


# ---------------------------------------------------------------------------
# 8. Configs and side-by-side Claude + Codex end to end
# ---------------------------------------------------------------------------


CLAUDE_CONFIGS = ["hooks/hooks.json", "examples/settings-snippet.json"]
CODEX_CONFIG = "examples/codex-config.toml"


def _hooks(config: str) -> dict:
    with open(os.path.join(REPO_ROOT, config), "rb") as fh:
        return (tomllib if config.endswith(".toml") else json).load(fh)["hooks"]


def _commands(hooks: dict) -> list[str]:
    return [
        hook["command"] for entries in hooks.values() for entry in entries for hook in entry["hooks"]
    ]


def _argv_from_command(command: str) -> list[str]:
    argv = shlex.split(command)
    assert argv[0] == "python3", command
    argv[0] = sys.executable
    return [SCRIPT if token.endswith("scripts/asqav_hook.py") else token for token in argv]


def _identities(monkeypatch, hooks: dict) -> list[tuple]:
    """The harness and attribution status the hook reports for each registered command."""
    found = []
    for command in _commands(hooks):
        monkeypatch.setattr(sys, "argv", _argv_from_command(command)[1:])
        source = asqav_hook.harness()
        found.append((source["tool"], source.get("attribution_status")))
    return found


@pytest.mark.parametrize(
    ("config", "harness"),
    [*((config, "claude-code") for config in CLAUDE_CONFIGS), (CODEX_CONFIG, "codex")],
)
def test_configs_declare_explicit_harness_everywhere(monkeypatch, config, harness):
    assert set(_identities(monkeypatch, _hooks(config))) == {(harness, "complete")}


def test_negctl_codex_command_without_harness_has_no_identity(monkeypatch):
    # NEGCTL: a double-quoted command with no --harness must be seen and must not count as a known harness.
    planted = tomllib.loads('[[hooks.Stop]]\n[[hooks.Stop.hooks]]\ncommand = "python3 scripts/asqav_hook.py"\n')
    assert _identities(monkeypatch, planted["hooks"]) == [("unknown", "incomplete")]


def _deliver(config: str, sid: str, name: str, tool: str, **fields) -> None:
    """Run the commands ``config`` registers for one tool event, as the harness would."""
    event = {"session_id": sid, "hook_event_name": name, "tool_name": tool, **fields}
    for entry in _hooks(config).get(name, []):
        matcher = entry["matcher"]
        if matcher == "*" or re.fullmatch(matcher, tool):
            for hook in entry["hooks"]:
                argv = _argv_from_command(hook["command"])
                result = subprocess.run(argv, input=json.dumps(event).encode(), timeout=60)
                assert result.returncode == 0


@pytest.mark.parametrize(
    ("config", "name", "gap"),
    [
        (config, name, gap)
        for config in CLAUDE_CONFIGS
        for name, gap in [
            ("PostToolUse", "unrecorded_tool"),
            ("PostToolUseFailure", "failed_tool"),
            ("PermissionDenied", "denied_tool"),
        ]
    ]
    + [(CODEX_CONFIG, "PostToolUse", "unrecorded_tool")],
)
@pytest.mark.parametrize("tool", ["Read", "PowerShell", "mcp__srv__tool"])
def test_configs_deliver_every_tool_class(config, name, gap, tool):
    _deliver(config, "sess-config-1", "PreToolUse", tool, tool_use_id="t1")
    _deliver(config, "sess-config-1", name, tool, tool_use_id="t1")
    assert _summary("sess-config-1")["coverage"] == {
        "delivered_events_gap_free": False,
        "gaps": {gap: 1},
    }


@pytest.mark.parametrize("config", [*CLAUDE_CONFIGS, CODEX_CONFIG])
@pytest.mark.parametrize("tool", ["Bash", "mcp__srv__tool"])
def test_refused_call_with_no_outcome_event_is_a_gap(config, tool):
    _deliver(config, "sess-refused-1", "PreToolUse", tool, tool_use_id="t1")
    assert _summary("sess-refused-1")["coverage"] == {
        "delivered_events_gap_free": False,
        "gaps": {"unconfirmed_call": 1},
    }


@pytest.mark.parametrize("config", [*CLAUDE_CONFIGS, CODEX_CONFIG])
def test_shell_calls_pair_with_their_own_outcome(config):
    sid = "sess-pair-1"
    ls = {"tool_input": {"command": "ls"}}
    _deliver(config, sid, "PreToolUse", "Bash", tool_use_id="t1", **ls)
    _deliver(config, sid, "PostToolUse", "Bash", tool_use_id="t1", **ls)
    summary = _summary(sid)
    assert summary["tool_call_count"] == 1
    assert summary["coverage"] == {"delivered_events_gap_free": True, "gaps": {}}

    # The outcome of t3 must not pay for t2, which was refused.
    _deliver(config, sid, "PreToolUse", "Bash", tool_use_id="t2", **ls)
    _deliver(config, sid, "PostToolUse", "Bash", tool_use_id="t3", **ls)
    assert _summary(sid)["coverage"]["gaps"] == {"unconfirmed_call": 1}


def test_claude_and_codex_side_by_side_both_install_orders(tmp_path):
    repo = git_repo(tmp_path)
    claude_sources = dict(zip(("plugin", "snippet"), CLAUDE_CONFIGS))
    codex_cmd = _commands(_hooks(CODEX_CONFIG))[0]
    codex_argv = _argv_from_command(codex_cmd)

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "asqav.py").write_text('raise ImportError("stub asqav")\n')

    captured: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append(body)
            payload = json.dumps(
                {
                    "signature_id": "sig_mock",
                    "verification_url": "https://asqav.com/verify/sig_mock",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        for source_name, claude_config in claude_sources.items():
            for order in ("claude-first", "codex-first"):
                buffer_dir = tmp_path / f"buf-{source_name}-{order}"
                env = os.environ.copy()
                env.pop("ASQAV_HARNESS", None)
                env.update(
                    {
                        "ASQAV_API_URL": f"http://127.0.0.1:{port}",
                        "ASQAV_API_KEY": "sk_test",
                        "ASQAV_AGENT_ID": "agt_test",
                        "ASQAV_BUFFER_DIR": str(buffer_dir),
                        "PYTHONPATH": str(stub_dir),
                    }
                )
                claude_cmds = _commands(_hooks(claude_config))
                claude_argv = _argv_from_command(claude_cmds[0])
                claude_sid = f"sess-claude-{source_name}-{order}"
                claude_events = [
                    {
                        "session_id": claude_sid,
                        "hook_event_name": "PreToolUse",
                        "tool_name": "Edit",
                        "cwd": str(repo),
                        "tool_input": {"file_path": str(repo / "a.txt")},
                    },
                    {
                        "session_id": claude_sid,
                        "hook_event_name": "PostToolUse",
                        "tool_name": "Edit",
                        "cwd": str(repo),
                        "tool_input": {"file_path": str(repo / "a.txt")},
                        "tool_response": {"ok": True},
                    },
                    {
                        "session_id": claude_sid,
                        "hook_event_name": "Stop",
                        "cwd": str(repo),
                    },
                ]
                patch = (
                    "*** Begin Patch\n*** Update File: a.txt\n@@\n-hello\n+bye\n"
                    "*** End Patch\n"
                )
                codex_sid = f"sess-codex-{source_name}-{order}"
                codex_events = [
                    {
                        "session_id": codex_sid,
                        "hook_event_name": "PreToolUse",
                        "tool_name": "apply_patch",
                        "cwd": str(repo),
                        "tool_input": {"command": patch},
                    },
                    {
                        "session_id": codex_sid,
                        "hook_event_name": "PostToolUse",
                        "tool_name": "apply_patch",
                        "cwd": str(repo),
                        "tool_input": {"command": patch},
                        "tool_response": "ok",
                    },
                    {
                        "session_id": codex_sid,
                        "hook_event_name": "Stop",
                        "cwd": str(repo),
                    },
                ]

                def run_seq(argv, events):
                    for event in events:
                        result = subprocess.run(
                            argv,
                            input=json.dumps(event).encode("utf-8"),
                            capture_output=True,
                            env=env,
                            cwd=str(repo),
                            timeout=60,
                        )
                        assert result.returncode == 0, result.stderr
                    return result

                start = len(captured)
                if order == "claude-first":
                    run_seq(claude_argv, claude_events)
                    (repo / "a.txt").write_text("bye\n")
                    run_seq(codex_argv, codex_events)
                else:
                    run_seq(codex_argv, codex_events)
                    (repo / "a.txt").write_text("claude\n")
                    run_seq(claude_argv, claude_events)
                new_bodies = captured[start:]
                by_sid = {body["session_id"]: body for body in new_bodies}
                assert claude_sid in by_sid and codex_sid in by_sid
                claude_ab = by_sid[claude_sid]["authored_by"]
                codex_ab = by_sid[codex_sid]["authored_by"]
                assert claude_ab["tool"] == "claude-code"
                assert claude_ab["attestation_source"] == "claude-code-hooks"
                assert claude_ab["attribution_status"] == "complete"
                assert codex_ab["tool"] == "codex"
                assert codex_ab["attestation_source"] == "codex-hooks"
                assert codex_ab["attribution_status"] == "complete"
                assert by_sid[claude_sid]["change_class"] == "write"
                assert by_sid[codex_sid]["change_class"] == "write"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
