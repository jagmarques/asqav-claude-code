#!/usr/bin/env python3
"""Asqav receipts for Claude Code and OpenAI Codex.

One script handles every hook event for both harnesses, which share the hook
protocol. The harness pipes the hook event JSON on stdin; the script
dispatches on ``hook_event_name``. Pass ``--harness claude-code`` or
``--harness codex`` explicitly (or set the matching ``ASQAV_HARNESS``) when
the harness runs it. Identity is never inferred from a tool name: a missing,
conflicting, or unrecognized harness identity is recorded as explicitly
unknown/incomplete rather than defaulted.

- ``PreToolUse``: hash the pre-state of each file an edit tool touches; for any
  other tool, note that a call started.
- ``PostToolUse``: hash each touched file's post-state, or the shell command and
  its response.
- ``Stop`` / ``SessionEnd``: aggregate the buffered tool activity and sign one
  Asqav ``protectmcp:lifecycle:code_authorship`` receipt for it, then rotate
  the buffer so nothing is ever signed twice.

Honest scope: the receipt binds what the hooks observed (file paths, content
hashes, command hashes, the git HEAD before and after) plus the Asqav agent
key. Everything is producer-asserted and recorded, never verified by Asqav.
Model attribution is sent under the per-harness
``authored_by.attestation_source`` (``claude-code-hooks`` for Claude Code,
``codex-hooks`` for Codex) so it can never be read as an Asqav-verified
attribution.

Coverage gaps (denied calls, failed calls, calls with no outcome, other tool
classes, unknown hook events) are recorded as sanitized metadata only: a gap
kind plus a safe tool name, call id or event name, never raw payloads. The
shipped configs match every tool. A call the harness does not send to hooks, or
that a narrower matcher drops, is invisible here, so the summary only says
whether the delivered events are free of gaps, never that coverage is complete.

Privacy: the buffer stores SHA-256 hashes, file paths, and the first token of
Bash commands (the program name). It never stores file contents, full command
lines, or command output, so secrets in either never leave the machine. The
receipt names the repository by its origin URL (or ``ASQAV_REPO_REF``) without
credentials. Removed are URL user info (also nested in a path, and with a raw
``/``, ``?``, ``#`` or ``@`` in it), every scp-like or scheme-less user info but a
plain ``git@`` (``jane@host:a/b.git`` loses ``jane``, because a bare token there
looks the same as a name), and the query string and fragment (also from
``ssh://`` and relative paths, so ``C#/repo.git`` becomes ``C``). Local paths and
``file:///`` paths keep ``?``, ``#`` and ``@``.

A password with a raw ``/`` looks the same as a path with an ``@`` in it, so all
text up to the last ``@`` that does not open a folder name is dropped, from clean
refs too: ``https://host.name/lib@1.2/b.git`` becomes ``https://1.2/b.git``,
``host:team/repo@v2.git`` becomes ``v2.git`` and ``C:/src/a@b/c.git`` becomes
``b/c.git``. The path is kept behind an IP address or localhost, which is no user
name. A folder such as ``@scope`` is kept, unless a dotted name follows its ``@``
or ``server:`` without a scheme stands in front: ``server:8443/@scope/b.git``
becomes ``scope/b.git``. Still sent, also inside another URL or path, because a
clean ref looks the same:

- ``https://TOKEN/@server/a``, ``https://user:123/@server/a``,
  ``TOKEN/@server/a`` and ``first.last:TOKEN/@server/a``, where the server is not
  a dotted name (reads as a host and an ``@server`` folder);
- ``https://first.last?name=TOKEN@server/a``: ``first.last`` (reads as the host);
- ``https://TOKEN/TOKEN?name=TOKEN@server/a``, and before any host when the first
  one is a dotted name: the text before the ``?`` (reads as a path and its query);
- ``TOKEN://TOKEN@host/a``: the first one (reads as a scheme);
- ``https://TOKEN/TOKEN://TOKEN@host/a``: the first two (read as the host and
  scheme of a nested URL);
- ``/TOKEN@host/a`` (reads as a local path) and a token that is itself a host or
  part of a path.

FAIL OPEN: this hook is evidence, not a gate. Any failure (no API key, API
down, malformed input) prints a one-line warning and exits 0 so the Claude
Code session is never blocked. Exit code 2 (the blocking code) is never used.

User-facing output uses the documented hook JSON ``systemMessage`` field:
plain stdout from a Stop hook on exit 0 goes to Claude and the debug log,
never to the user, so the receipt line and Stop-time warnings are emitted
as ``{"systemMessage": ...}`` on stdout.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

__version__ = "0.2.0"

RECEIPT_TYPE = "protectmcp:lifecycle:code_authorship"
ACTION_TYPE = "code:authorship"
# Per harness: the tool name recorded in authored_by, and the attestation source
# that marks model attribution as producer-asserted, never Asqav-verified.
HARNESSES = {
    "claude-code": {"tool": "claude-code", "attestation_source": "claude-code-hooks"},
    "codex": {"tool": "codex", "attestation_source": "codex-hooks"},
}
UNKNOWN_HARNESS = {"tool": "unknown", "attestation_source": "unknown-hooks"}
# IP address or localhost.
ADDRESS = r"(?:\[[\w:.%]*\]|(?i:localhost)|\d+(?:\.\d+){3})"
# Address or dotted name (last label not a number).
NAMED_HOST = rf"(?:{ADDRESS}|(?:[\w-]+\.)+[^\W\d][\w-]*\.?)"
# What follows a host; a last "name.git" is a repository, not a host.
NAMED_HOST_RE = re.compile(NAMED_HOST + r"(?:[/:?#\\]|\Z(?<!\.git))")
NAMED_HOST_PATH_RE = re.compile(NAMED_HOST + r"[/:]")
URL_AUTHORITY_RE = re.compile(NAMED_HOST + r"(?::\d*)?(?=[?#]|\Z)")
URL_ADDRESS_RE = re.compile(ADDRESS + r"(?::\d*)?(?=[/?#]|\Z)")
SCP_ADDRESS_RE = re.compile(ADDRESS + r"[/:]")
SCHEMELESS_HOST_RE = re.compile(NAMED_HOST + "/")
NAMED_SCP_HOST_RE = re.compile(NAMED_HOST + ":")
NOT_A_PORT_RE = re.compile(r"[^?#:]*:(?!\d*(?:[?#]|\Z))")
# Up to the last "@" that does not open a folder name such as "@scope".
USER_INFO_RE = re.compile(r".*[^/]@", re.S)
# "https://name://user@host": the name reads as a scheme, but can be a token.
USER_BEFORE_URL_RE = re.compile(r"(?:(?:[^/?#]|[?#](?![\w.-]+=))+://)+(?=[^/]*@)")
URL_START_RE = re.compile(r"(?:\A|:)//")
URL_SCHEME_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*)://")
# Git remote helper (codecommit::, gcrypt::) before a URL, git@ or a path.
REMOTE_HELPER_RE = re.compile(
    r"[A-Za-z][\w+.-]*::(?=[A-Za-z][\w+.-]*://|git@|[./~][^:]*\Z)"
)
LOCAL_PATH_RE = re.compile(r"[/\\]|\.\.?[/\\]|~/|[A-Za-z]:[/\\][^:@]*(?:\Z|://)")
QUERY_PARAM_RE = re.compile(r"[?#][\w.-]+=")
QUERY_START = r"[\r\n]|(?:[?#;&]|%3[Ff]|%23)[\w.-]*(?:=|%3[Dd])"
QUERY_START_RE = re.compile(QUERY_START)
QUERY_CHAR_RE = re.compile(r"[?#&\r\n]")
# Where the path of a ref ends: at a nested URL or a query.
PATH_END_RE = re.compile("://|" + QUERY_START)
REPO_BEFORE_QUERY_RE = re.compile(r"/[^/?#]+\.git(?=[?#])")
QUERY_RE = re.compile(r"[?#\r\n]|(?:%3[Ff]|%23|[;&])[\w.-]*(?:=|%3[Dd])")
# The api.asqav.com edge rejects bare Python-urllib UAs (Cloudflare error
# 1010), so identify with a real product token like the asqav SDK does.
USER_AGENT = f"asqav-claude-code/{__version__} (+https://www.asqav.com)"
DEFAULT_API_URL = "https://api.asqav.com"

FILE_TOOLS = {"Edit", "MultiEdit", "Write", "NotebookEdit"}
# Codex edits files through apply_patch and runs commands through its shell tools
PATCH_TOOLS = {"apply_patch"}
SHELL_TOOLS = {"Bash", "shell", "exec_command", "local_shell"}
# Known hook events that produce no receipt action and are silently ignored.
# Events missing from this set surface as coverage gaps until classified.
IRRELEVANT_EVENTS = {
    "SessionStart",
    "SubagentStart",
    "SubagentStop",
    "UserPromptSubmit",
    "UserPromptExpansion",
    "Notification",
    "MessageDisplay",
    "PreCompact",
    "PostCompact",
    "Setup",
    "StopFailure",
    "Interrupt",
    "TaskCreated",
    "TaskCompleted",
    "TeammateIdle",
    "InstructionsLoaded",
    "ConfigChange",
    "CwdChanged",
    "DirectoryAdded",
    "FileChanged",
    "WorktreeCreate",
    "WorktreeRemove",
    "PreModelSwitch",
    "PostModelSwitch",
    "Elicitation",
    "ElicitationResult",
    "PermissionRequest",
}
_NAME_SAFE = re.compile(r"[^A-Za-z0-9_.:-]")
_PATCH_PATH = re.compile(r"^\*\*\* (?:Add|Update|Delete) File: (.+?)\s*$|^\*\*\* Move to: (.+?)\s*$", re.M)
_SESSION_ID_SAFE = re.compile(r"[^A-Za-z0-9_-]")


def _safe_name(value: Any) -> str:
    """Sanitize an untrusted tool or event name for gap metadata."""
    return _NAME_SAFE.sub("_", str(value))[:64] if value else ""


# ---------------------------------------------------------------------------
# Buffer
# ---------------------------------------------------------------------------


def buffer_dir() -> str:
    """Session buffers live OUTSIDE the project tree (never committed).

    The directory is owner-only (0700): on Linux the system temp dir is
    shared, so a 0755 directory would expose file paths and program names
    to every local user. The chmod also reclaims a directory left behind
    by an earlier version with looser permissions.
    """
    base = os.environ.get("ASQAV_BUFFER_DIR") or os.path.join(
        tempfile.gettempdir(), "asqav-claude-code"
    )
    os.makedirs(base, mode=0o700, exist_ok=True)
    if os.name == "posix":
        os.chmod(base, 0o700)
    return base


def open_private(path: str, *, append: bool = False):
    """Open ``path`` for writing with owner-only permissions (0600).

    ``os.open`` applies the mode at creation, before any bytes land, so the
    file is never observable with broader permissions. The mode argument is
    a no-op on Windows, which has no POSIX permission bits.
    """
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_TRUNC)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    return os.fdopen(fd, "a" if append else "w", encoding="utf-8")


def buffer_path(session_id: str) -> str:
    safe = _SESSION_ID_SAFE.sub("_", session_id or "unknown")[:80]
    return os.path.join(buffer_dir(), f"session_{safe}.jsonl")


def append_record(session_id: str, record: dict[str, Any]) -> None:
    with open_private(buffer_path(session_id), append=True) as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def append_gap(session_id: str, kind: str, **detail: Any) -> None:
    """Record a coverage gap as sanitized metadata only, never raw payloads."""
    record: dict[str, Any] = {"ts": time.time(), "event": "gap", "gap": kind}
    record.update(detail)
    append_record(session_id, record)


def load_records(session_id: str) -> list[dict[str, Any]]:
    path = buffer_path(session_id)
    if not os.path.exists(path):
        return []
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    return records


def rotate_buffer(session_id: str) -> None:
    """Mark the buffer signed so a later Stop never signs the same activity twice."""
    path = buffer_path(session_id)
    if os.path.exists(path):
        os.replace(path, f"{path}.signed-{int(time.time())}")


# ---------------------------------------------------------------------------
# Hashing and git facts
# ---------------------------------------------------------------------------


def sha256_file(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _git(cwd: str, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", cwd, *args],
            capture_output=True,
            timeout=10,
            check=True,
        )
        value = out.stdout.decode("utf-8", errors="replace").strip()
        return value or None
    except (OSError, subprocess.SubprocessError):
        return None


def git_head(cwd: str) -> str | None:
    return _git(cwd, "rev-parse", "HEAD")


def _end_before(stop_re: re.Pattern[str], text: str, pos: int = 0) -> int:
    stop = stop_re.search(text, pos)
    return stop.start() if stop else len(text)


def _drop_user_info(text: str, end: int) -> str:
    user = USER_INFO_RE.match(text, 0, end)
    return text[user.end():] if user else text


def _after_named_at(text: str) -> int:
    """Index after the last "@" that a named host follows, or 0."""
    at = text.rfind("@")
    while at != -1 and not NAMED_HOST_RE.match(text, at + 1):
        at = text.rfind("@", 0, at)
    return at + 1


def _strip_authority(rest: str, *, has_query: bool) -> str:
    """Drop the user info at the start of what follows "//" in a URL."""
    user = USER_BEFORE_URL_RE.match(rest)
    if user:
        rest = rest[user.end():]
    head = rest.split("/", 1)[0]
    if not head:
        return rest
    host = URL_AUTHORITY_RE.match(head)
    at = head.rfind("@")
    if host and has_query and QUERY_PARAM_RE.match(head, host.end()):
        if not NAMED_HOST_PATH_RE.match(rest, at + 1):
            return rest
    rest = rest[at + 1:]
    if URL_ADDRESS_RE.match(rest):
        return rest
    password = NOT_A_PORT_RE.match(rest.split("/", 1)[0])
    rest = _drop_user_info(rest, len(rest) if password else _end_before(PATH_END_RE, rest))
    head = rest.split("/", 1)[0]
    if URL_AUTHORITY_RE.match(head):
        return rest
    start = _after_named_at(rest.split("://", 1)[0])
    if not start and NOT_A_PORT_RE.match(head):
        start = rest.rfind("@") + 1
    return rest[start:]


def _strip_urls(text: str, *, has_query: bool) -> str:
    """Drop the user info of every URL in text, nested ones included."""
    url = URL_START_RE.search(text)
    while url:
        start = url.end()
        text = text[:start] + _strip_authority(text[start:], has_query=has_query)
        url = URL_START_RE.search(text, start)
    return text


def _strip_scp_user_info(ref: str) -> str:
    """Drop every scp-like or scheme-less user info but a plain "git@"."""
    body = ref.removeprefix("git@")
    if SCP_ADDRESS_RE.match(body):
        return ref
    user = USER_BEFORE_URL_RE.match(body)
    rest = body[user.end():] if user else body
    head = rest.split("/", 1)[0]
    stop = PATH_END_RE if SCHEMELESS_HOST_RE.match(rest) else QUERY_START_RE
    end = _end_before(stop, rest, len(head))
    if ":" in head and not QUERY_CHAR_RE.search(rest, rest.rfind("@") + 1):
        end = len(rest)
    rest = _drop_user_info(rest, end)
    if not (SCHEMELESS_HOST_RE.match(body) or SCP_ADDRESS_RE.match(rest)):
        start = _after_named_at(rest)
        if not start and not NAMED_SCP_HOST_RE.match(rest):
            at = rest.rfind("@", 0, _end_before(PATH_END_RE, rest))
            if ":" in rest[: at + 1]:
                start = at + 1
        rest = rest[start:]
    return ref if rest == body else rest


def sanitize_repo_ref(ref: str) -> str:
    """Strip the credentials the module docstring names from a git remote."""
    body = ref.lstrip()
    helper = REMOTE_HELPER_RE.match(body)
    if helper:
        body = body[helper.end():]
    prefix = ref[: len(ref) - len(body)]
    scheme = URL_SCHEME_RE.match(body)
    if LOCAL_PATH_RE.match(body) or (scheme and scheme.group(1).lower() == "file"):
        return prefix + _strip_urls(body, has_query=False)
    repo = REPO_BEFORE_QUERY_RE.search(body)
    if repo:
        body = body[: repo.end()]
    if not scheme:
        body = _strip_scp_user_info(body)
    return prefix + QUERY_RE.split(_strip_urls(body, has_query=True), maxsplit=1)[0]


def repo_ref(cwd: str) -> str | None:
    """The repository the receipt names, without any credential in it."""
    ref = os.environ.get("ASQAV_REPO_REF") or _git(cwd, "remote", "get-url", "origin")
    if not ref:
        ref = _git(cwd, "rev-parse", "--show-toplevel")
    return sanitize_repo_ref(ref)[:256] or None if ref else None


def _harness_claims() -> list[str]:
    """Every harness identity claim: ASQAV_HARNESS plus ``--harness`` arguments."""
    claims: list[str] = []
    env = os.environ.get("ASQAV_HARNESS", "")
    if env:
        claims.append(env)
    args = sys.argv[1:]
    for index, arg in enumerate(args):
        if arg == "--harness" and index + 1 < len(args):
            value = args[index + 1]
            if value:
                claims.append(value)
        elif arg.startswith("--harness="):
            value = arg.split("=", 1)[1]
            if value:
                claims.append(value)
    return claims


def harness() -> dict[str, str]:
    """The harness running the hook, from ``--harness`` and ``ASQAV_HARNESS``.

    Identity is never inferred from a tool name. Missing, conflicting, or
    unrecognized claims are recorded explicitly as unknown/incomplete.
    """
    claims = _harness_claims()
    if not claims:
        return {
            **UNKNOWN_HARNESS,
            "attribution_status": "incomplete",
            "attribution_reason": "missing-harness-identity",
        }
    if len(set(claims)) > 1:
        return {
            **UNKNOWN_HARNESS,
            "attribution_status": "incomplete",
            "attribution_reason": "conflicting-harness-identity",
        }
    name = claims[0]
    if name not in HARNESSES:
        return {
            **UNKNOWN_HARNESS,
            "attribution_status": "unknown",
            "attribution_reason": "unrecognized-harness-identity",
        }
    return {**HARNESSES[name], "attribution_status": "complete"}


def command_text(tool_input: dict[str, Any]) -> str:
    """The shell or patch text; Codex may pass the command as an argv list."""
    command = tool_input.get("command") or tool_input.get("cmd") or ""
    if isinstance(command, list):
        return " ".join(str(part) for part in command)
    return str(command)


def patch_paths(patch: str, cwd: str | None) -> list[str]:
    """Files an apply_patch envelope adds, updates, deletes, or moves to."""
    paths = []
    for added, moved in _PATCH_PATH.findall(patch):
        path = added or moved
        if cwd and not os.path.isabs(path):
            path = os.path.join(cwd, path)
        if path not in paths:
            paths.append(path)
    return paths


def file_paths_from_input(
    tool_name: str, tool_input: dict[str, Any], cwd: str | None = None
) -> list[str]:
    # Codex may report apply_patch under its Edit/Write aliases, so the
    # patch envelope itself decides
    if tool_name in PATCH_TOOLS or "*** Begin Patch" in command_text(tool_input):
        return patch_paths(command_text(tool_input), cwd)
    if tool_name == "NotebookEdit":
        path = tool_input.get("notebook_path") or tool_input.get("file_path")
    else:
        path = tool_input.get("file_path")
    return [path] if path else []


# ---------------------------------------------------------------------------
# User-visible output
# ---------------------------------------------------------------------------


def emit_system_message(message: str) -> None:
    """Show ``message`` to the user via the documented hook JSON output.

    Plain stdout from a Stop hook on exit 0 is shown to Claude and written
    to the debug log, never to the user. The ``systemMessage`` field of the
    hook JSON output is the documented way to put a line in front of the
    user, so anything they must see goes through here.
    """
    print(json.dumps({"systemMessage": message}))


def warn_user(message: str) -> None:
    """Warn on stderr (debug log) and as a user-visible system message."""
    line = f"asqav: warning: {message}"
    print(line, file=sys.stderr)
    emit_system_message(line)


# ---------------------------------------------------------------------------
# Event handlers
# ---------------------------------------------------------------------------


def _is_denied(event: dict[str, Any], response: Any) -> bool:
    if event.get("denied") is True:
        return True
    for key in ("decision", "permission_decision"):
        value = event.get(key)
        if isinstance(value, str) and value.lower() in {"deny", "denied"}:
            return True
    if isinstance(response, dict):
        if response.get("denied") is True or response.get("permission_denied") is True:
            return True
    return False


def _is_failed(event: dict[str, Any], response: Any) -> bool:
    if event.get("is_error") is True or event.get("is_interrupt") is True:
        return True
    if event.get("error"):
        return True
    if isinstance(response, dict):
        if (
            response.get("is_error") is True
            or response.get("is_interrupt") is True
            or response.get("interrupted") is True
        ):
            return True
        if response.get("error"):
            return True
    return False


def _tool_input(event: dict[str, Any]) -> dict[str, Any]:
    value = event.get("tool_input")
    return value if isinstance(value, dict) else {}


def _call(event: dict[str, Any]) -> dict[str, str]:
    """The sanitized names that pair a started call with its outcome."""
    return {
        "tool_name": _safe_name(event.get("tool_name")),
        "call_id": _safe_name(event.get("tool_use_id")),
    }


def _tool_gap(event: dict[str, Any], kind: str) -> None:
    append_gap(event.get("session_id", ""), kind, **_call(event))


def handle_pre_tool_use(event: dict[str, Any]) -> None:
    tool_name = event.get("tool_name", "")
    if _is_denied(event, None):
        _tool_gap(event, "denied_tool")
        return
    cwd = event.get("cwd")
    paths = []
    if tool_name in FILE_TOOLS | PATCH_TOOLS:
        paths = file_paths_from_input(tool_name, _tool_input(event), cwd)
    if not paths:
        append_record(
            event.get("session_id", ""), {"ts": time.time(), "event": "pre", **_call(event)}
        )
        return
    head = git_head(cwd or os.getcwd())
    for path in paths:
        append_record(
            event.get("session_id", ""),
            {
                "ts": time.time(),
                "event": "pre",
                "tool_name": tool_name,
                "file_path": path,
                "pre_sha256": sha256_file(path),
                "cwd": cwd,
                "git_head": head,
            },
        )


def handle_post_tool_use(event: dict[str, Any]) -> None:
    tool_name = event.get("tool_name", "")
    tool_input = _tool_input(event)
    response = event.get("tool_response")
    session_id = event.get("session_id", "")
    if _is_denied(event, response):
        _tool_gap(event, "denied_tool")
        return
    if _is_failed(event, response):
        _tool_gap(event, "failed_tool")
        return
    record: dict[str, Any] = {
        "ts": time.time(),
        "event": "post",
        **_call(event),
        "cwd": event.get("cwd"),
    }
    if tool_name in FILE_TOOLS | PATCH_TOOLS:
        paths = file_paths_from_input(tool_name, tool_input, event.get("cwd"))
        if not paths:
            _tool_gap(event, "unrecorded_tool")
            return
        for part, path in enumerate(paths):
            append_record(
                session_id,
                {**record, "part": part, "file_path": path, "post_sha256": sha256_file(path)},
            )
        return
    if tool_name in SHELL_TOOLS:
        command = command_text(tool_input)
        # Never store the command line itself: only its hash and the program
        # name (first token), so secrets in arguments stay on the machine.
        record["command_sha256"] = sha256_text(command)
        record["program"] = command.strip().split(" ", 1)[0][:64] if command.strip() else ""
        if response is not None:
            record["response_sha256"] = sha256_text(
                json.dumps(response, sort_keys=True, default=str)
            )
        append_record(session_id, record)
        return
    # Other tool classes (Read, WebFetch, MCP tools, ...) are counted as a
    # coverage gap with a sanitized name only, never with their payloads.
    _tool_gap(event, "unrecorded_tool")


UNDONE_GAPS = {"PermissionDenied": "denied_tool", "PostToolUseFailure": "failed_tool"}


def handle_undone_tool(event: dict[str, Any]) -> None:
    _tool_gap(event, UNDONE_GAPS[event["hook_event_name"]])


def build_session_summary(
    session_id: str, records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Aggregate buffered records into the canonical session summary.

    The summary is the producer-declared canonical representation of the
    session's change set; ``change_digest`` is the SHA-256 over its canonical
    JSON bytes, so anyone holding the summary file can re-derive the digest.

    ``files`` holds only paths with an observed post-state. A pre-state with
    no post-state of its own (for example a denied edit) is an unconfirmed
    coverage gap, also when another call changed the same path. A call that
    touches several files counts once. Any other call that started and has no
    outcome (for example a refused shell command) is an ``unconfirmed_call``.
    ``coverage`` counts sanitized gap records so incomplete observation is
    visible without storing raw payloads.
    """
    files: dict[str, dict[str, Any]] = {}
    bash_calls: list[dict[str, Any]] = []
    gaps: dict[str, int] = {}
    open_calls: dict[str, int] = {}
    unhandled_names: list[str] = []
    tool_call_count = 0
    for rec in records:
        event = rec.get("event")
        call = rec.get("call_id") or rec.get("tool_name") or ""
        if event != "pre":
            open_calls[call] = max(0, open_calls.get(call, 0) - 1)
        if event == "gap":
            kind = rec.get("gap")
            if isinstance(kind, str) and kind:
                gaps[kind] = gaps.get(kind, 0) + 1
                if kind == "unhandled_event":
                    name = rec.get("hook_event_name")
                    if isinstance(name, str) and name and name not in unhandled_names:
                        unhandled_names.append(name)
            continue
        path = rec.get("file_path")
        if path:
            entry = files.setdefault(
                path,
                {"pre_sha256": None, "post_sha256": None, "post_observed": False, "open": 0},
            )
            if event == "pre":
                entry["open"] += 1
                if entry["pre_sha256"] is None:
                    entry["pre_sha256"] = rec.get("pre_sha256")
            if event == "post":
                entry["post_observed"] = True
                entry["open"] = max(0, entry["open"] - 1)
                if rec.get("post_sha256") is not None:
                    entry["post_sha256"] = rec.get("post_sha256")
                if not rec.get("part"):
                    tool_call_count += 1
        elif event == "pre":
            open_calls[call] = open_calls.get(call, 0) + 1
        elif rec.get("command_sha256"):
            bash_calls.append(
                {
                    "command_sha256": rec["command_sha256"],
                    "program": rec.get("program", ""),
                    "response_sha256": rec.get("response_sha256"),
                }
            )
            if event == "post":
                tool_call_count += 1
    confirmed = {
        path: {"pre_sha256": entry["pre_sha256"], "post_sha256": entry["post_sha256"]}
        for path, entry in files.items()
        if entry["post_observed"]
    }
    unconfirmed = sorted(path for path, entry in files.items() if entry["open"])
    if unconfirmed:
        gaps["unconfirmed_pre"] = len(unconfirmed)
    unconfirmed_calls = sum(open_calls.values())
    if unconfirmed_calls:
        gaps["unconfirmed_call"] = unconfirmed_calls
    coverage: dict[str, Any] = {"delivered_events_gap_free": not gaps, "gaps": gaps}
    if unconfirmed:
        coverage["unconfirmed_files"] = unconfirmed[:20]
    if unhandled_names:
        coverage["unhandled_event_names"] = sorted(unhandled_names)[:20]
    return {
        "producer": USER_AGENT,
        "session_id": session_id,
        "files": confirmed,
        "bash_calls": bash_calls,
        "tool_call_count": tool_call_count,
        "coverage": coverage,
    }


def change_class_for(summary: dict[str, Any]) -> str:
    if summary["files"]:
        return "write"
    if summary["bash_calls"]:
        return "execute"
    return "read"


def build_sign_request(
    *,
    summary: dict[str, Any],
    agent_id: str,
    cwd: str,
    session_id: str,
) -> dict[str, Any] | None:
    """Build the SignRequest body for the code_authorship receipt.

    Returns None when the required git facts (repo_ref + commit_sha) are
    unavailable; the cloud requires both on this receipt type.
    """
    head = git_head(cwd)
    ref = repo_ref(cwd)
    if not head or not ref:
        return None
    canonical = json.dumps(summary, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    source = harness()
    authored_by: dict[str, Any] = {
        "agent_id": agent_id,
        "tool": source["tool"],
        "attestation_source": source["attestation_source"],
        "attribution_status": source["attribution_status"],
    }
    if source.get("attribution_reason"):
        authored_by["attribution_reason"] = source["attribution_reason"]
    model_id = os.environ.get("ASQAV_MODEL_ID")
    if model_id:
        authored_by["model_id"] = model_id
    body: dict[str, Any] = {
        "action_type": ACTION_TYPE,
        "hash": f"sha256:{digest}",
        "hash_algo": "sha256",
        "payload_size": len(canonical),
        "metadata": {
            "agent_id": agent_id,
            "action_type": ACTION_TYPE,
            "session_id": session_id,
        },
        "session_id": session_id,
        "receipt_type": RECEIPT_TYPE,
        "compliance_mode": True,
        "policy_decision": "none",
        "repo_ref": ref,
        "commit_sha": head,
        "change_digest": f"sha256:{digest}",
        "change_ref": f"{source['tool']}:session:{session_id}"[:256],
        "change_class": change_class_for(summary),
        "authored_by": authored_by,
    }
    return body


def _base_sha_from_records(records: list[dict[str, Any]]) -> str | None:
    for rec in records:
        head = rec.get("git_head")
        if head:
            return head
    return None


def api_base() -> str:
    base = (os.environ.get("ASQAV_API_URL") or DEFAULT_API_URL).rstrip("/")
    parsed = urllib.parse.urlparse(base)
    loopback = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and loopback):
        raise ValueError(
            f"ASQAV_API_URL must use https (http only for loopback): {base!r}"
        )
    if not base.endswith("/api/v1"):
        base = f"{base}/api/v1"
    return base


def sign_via_https(body: dict[str, Any], *, api_key: str, agent_id: str) -> dict[str, Any]:
    """Raw HTTPS fallback when the asqav SDK is not installed (stdlib only)."""
    url = f"{api_base()}/agents/{urllib.parse.quote(agent_id, safe='')}/sign"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "X-API-Key": api_key,
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sign_via_sdk(body: dict[str, Any], *, api_key: str, agent_id: str) -> dict[str, Any]:
    """Sign through the asqav Python SDK when it is importable.

    base_url is passed explicitly: the SDK reads ASQAV_API_URL as a full base
    that already includes /api/v1, while this plugin documents the bare-host
    form (https://api.asqav.com). api_base() normalizes both.
    """
    import asqav

    asqav.init(api_key=api_key, base_url=api_base())
    agent = asqav.Agent.get(agent_id)
    response = agent.sign(
        body["action_type"],
        context={"change_digest": body["change_digest"], "session_id": body["session_id"]},
        receipt_type=RECEIPT_TYPE,
        compliance_mode=True,
        policy_decision="none",
        repo_ref=body["repo_ref"],
        commit_sha=body["commit_sha"],
        base_sha=body.get("base_sha"),
        change_digest=body["change_digest"],
        change_ref=body.get("change_ref"),
        change_class=body["change_class"],
        authored_by=body["authored_by"],
    )
    return {
        "signature_id": response.signature_id,
        "verification_url": response.verification_url,
    }


def coverage_note(summary: dict[str, Any]) -> str:
    """User-visible note when the receipt covers only part of the session."""
    coverage = summary.get("coverage") or {}
    if coverage.get("delivered_events_gap_free", True):
        return ""
    gaps = coverage.get("gaps") or {}
    note = "record coverage incomplete (" + ", ".join(
        f"{key}={value}" for key, value in sorted(gaps.items())
    ) + ")"
    names = coverage.get("unhandled_event_names") or []
    if names:
        note += "; unhandled events: " + ", ".join(names[:5])
    if not summary["files"] and not summary["bash_calls"]:
        note += "; no completed file or shell action recorded"
    return note


def attribution_note(source: dict[str, str]) -> str:
    """User-visible note when the harness identity is not a known harness."""
    status = source.get("attribution_status")
    if status == "complete":
        return ""
    reason = source.get("attribution_reason", "")
    return f"attribution {status} ({reason})"


def _append_notes(message: str, notes: list[str]) -> str:
    notes = [note for note in notes if note]
    if not notes:
        return message
    return message.rstrip(".") + ". " + "; ".join(notes) + "."


def handle_stop(event: dict[str, Any]) -> None:
    session_id = event.get("session_id", "")
    records = load_records(session_id)
    if not records:
        return  # nothing buffered, nothing to sign
    summary = build_session_summary(session_id, records)
    notes = [attribution_note(harness()), coverage_note(summary)]
    api_key = os.environ.get("ASQAV_API_KEY")
    if not api_key:
        warn_user(_append_notes(
            "ASQAV_API_KEY not set; session activity buffered, no receipt signed.",
            notes,
        ))
        return
    agent_id = os.environ.get("ASQAV_AGENT_ID")
    if not agent_id:
        warn_user(_append_notes(
            "ASQAV_AGENT_ID not set; create an agent at "
            "https://www.asqav.com/dashboard (or POST /api/v1/agents/create) "
            "and export it.",
            notes,
        ))
        return
    cwd = event.get("cwd") or os.getcwd()
    body = build_sign_request(
        summary=summary, agent_id=agent_id, cwd=cwd, session_id=session_id
    )
    if body is None:
        warn_user(_append_notes(
            "not inside a git repository (repo_ref/commit_sha "
            "unavailable); no code_authorship receipt signed.",
            notes,
        ))
        return
    base = _base_sha_from_records(records)
    if base and base != body["commit_sha"]:
        body["base_sha"] = base

    # Persist the canonical summary next to the buffer so the change_digest
    # stays re-derivable after signing.
    summary_path = buffer_path(session_id).replace(".jsonl", ".summary.json")
    with open_private(summary_path) as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    try:
        try:
            import asqav  # noqa: F401

            result = sign_via_sdk(body, api_key=api_key, agent_id=agent_id)
        except Exception:  # noqa: BLE001 - any broken or partial SDK install
            # The stdlib HTTPS path covers a missing, old, or broken asqav module.
            result = sign_via_https(body, api_key=api_key, agent_id=agent_id)
    except Exception as exc:  # noqa: BLE001 - fail open, never block the session
        detail = ""
        if isinstance(exc, urllib.error.HTTPError):
            try:
                detail = f" {exc.read().decode('utf-8', errors='replace')[:200]}"
            except Exception:  # noqa: BLE001
                detail = ""
        warn_user(_append_notes(
            f"receipt signing failed ({exc}{detail}); your session is unaffected.",
            notes,
        ))
        return

    rotate_buffer(session_id)
    receipt_path = buffer_path(session_id).replace(".jsonl", ".receipt.json")
    with open_private(receipt_path) as fh:
        json.dump(result, fh, indent=2, sort_keys=True, default=str)
    sig_id = result.get("signature_id", "")
    verify_url = result.get("verification_url", "")
    message = f"asqav: signed code_authorship receipt {sig_id}"
    if verify_url:
        message += f" verify at {verify_url}"
    emit_system_message(_append_notes(message, notes))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


HANDLERS = {
    "PreToolUse": handle_pre_tool_use,
    "PostToolUse": handle_post_tool_use,
    "PostToolUseFailure": handle_undone_tool,
    "PermissionDenied": handle_undone_tool,
    "Stop": handle_stop,
    "SessionEnd": handle_stop,
}


def main() -> int:
    """Always returns 0: the receipt is evidence, not a gate."""
    try:
        raw = sys.stdin.read()
        event = json.loads(raw)
        if not isinstance(event, dict):
            raise ValueError("hook event payload is not a JSON object")
        name = event.get("hook_event_name")
        handler = HANDLERS.get(name) if isinstance(name, str) else None
        if handler is not None:
            handler(event)
        elif isinstance(name, str) and name in IRRELEVANT_EVENTS:
            return 0
        else:
            print(
                f"asqav: warning: unhandled hook event {_safe_name(name)!r}; "
                "receipt coverage incomplete.",
                file=sys.stderr,
            )
            session_id = event.get("session_id")
            if isinstance(session_id, str) and session_id:
                append_gap(
                    session_id,
                    "unhandled_event",
                    hook_event_name=_safe_name(name),
                )
    except Exception as exc:  # noqa: BLE001 - fail open by contract
        print(f"asqav: warning: hook error ({exc}); your session is unaffected.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
