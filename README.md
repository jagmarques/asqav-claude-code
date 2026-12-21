# asqav-claude-code (retired)

This plugin was retired on 2026-11-10.

It signed a receipt on the user's machine over that machine's own hooks. A receipt made that way is producer-asserted: the party that ran the session also produced and signed the record of it.

The signed trail now comes from the asondy relay through asqav: [asqav.com](https://asqav.com).

Harness identity and event coverage, as the code keeps them:

- A receipt is labelled from `--harness <name>` or `ASQAV_HARNESS`: `claude-code` -> `attestation_source: "claude-code-hooks"`, `codex` -> `"codex-hooks"`. With neither, the plain Claude Code hook command is assumed. Any other name is unattributed: the user is warned and no receipt is signed.
- Covered hook events are PreToolUse, PostToolUse, Stop and SessionEnd. Any other `hook_event_name` is recorded as uncovered, listed under `uncovered_hook_events` in the session summary, and surfaced to the user instead of being dropped.
