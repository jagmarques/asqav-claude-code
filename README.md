# asqav-claude-code (retired)

This plugin was retired on 2026-11-10.

It signed a receipt on the user's machine over that machine's own hooks. A receipt made that way is producer-asserted: the party that ran the session also produced and signed the record of it.

The signed trail now comes from the asondy relay through asqav: [asqav.com](https://asqav.com).

Attribution note (reconciles pre-retirement README lines 51 and 71): the attestation source is recorded per harness, `claude-code-hooks` for Claude Code and `codex-hooks` for Codex; the earlier claim that every receipt used `claude-code-hooks` was wrong. Missing or conflicting harness identity is recorded as `unknown-hooks` with `attribution_status: incomplete`, an unrecognized one as `unknown-hooks` with `attribution_status: unknown`; it is never defaulted to Claude Code and never inferred from a tool name. Either way the attribution is producer-asserted, never Asqav-verified.
