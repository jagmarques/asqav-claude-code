"""The retirement notice in the README and the plugin manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
MANIFEST = REPO_ROOT / ".claude-plugin" / "plugin.json"
README_LINE_LIMIT = 15

PRE_CHANGE_README = (
    "Signed evidence of what your coding agent did. A log file you can edit is weak "
    "evidence; a signed receipt is strong evidence for EU AI Act record-keeping."
)
PRE_CHANGE_DESCRIPTION = "Sign sessions with Asqav code_authorship receipts."


def problems(readme: str, description: str) -> list[str]:
    """Every way the README text or manifest description misses the retirement notice."""
    text = readme.lower()
    found = []
    if "retired" not in text:
        found.append("retired")
    if "asondy relay" not in text:
        found.append("asondy relay")
    if "producer-asserted" not in text:
        found.append("producer-asserted")
    if "strong" in text:
        found.append("strong")
    if "ai act" in text:
        found.append("AI Act")
    if len(readme.splitlines()) >= README_LINE_LIMIT:
        found.append(f"{README_LINE_LIMIT} lines")
    if not description.startswith("Retired"):
        found.append("Retired")
    return found


def test_readme_and_manifest_announce_retirement():
    description = json.loads(MANIFEST.read_text(encoding="utf-8"))["description"]
    assert problems(README.read_text(encoding="utf-8"), description) == []


def test_problems_rejects_producer_asserted_notice():
    found = problems(PRE_CHANGE_README, PRE_CHANGE_DESCRIPTION)
    assert "strong" in found
    assert "AI Act" in found
    assert "Retired" in found


def test_negctl_problems_flags_every_missing_notice_part():
    # NEGCTL: plant a bad README and description, run them through the same problems() the real test asserts on.
    found = problems("Plain readme.", "Sign sessions.")
    assert found != []
    assert "retired" in found
    assert "asondy relay" in found
    assert "producer-asserted" in found
    assert "Retired" in found


ATTRIBUTION_NEEDLES = (
    "claude-code-hooks",
    "codex-hooks",
    "unknown-hooks",
    "attribution_status: incomplete",
    "attribution_status: unknown",
)


def attribution_problems(readme: str) -> list[str]:
    text = readme.lower()
    found = [n for n in ATTRIBUTION_NEEDLES if n not in text]
    return found + [n for n in ("always carries",) if n in text]


def test_readme_reconciles_attribution_claims():
    assert attribution_problems(README.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("needle", ATTRIBUTION_NEEDLES)
def test_negctl_attribution_problems_flags_each_missing_part(needle):
    # NEGCTL: the shipped README, less one part and with an unconditional claim, must fail the check above.
    readme = README.read_text(encoding="utf-8").replace(needle, "")
    assert attribution_problems(readme + "It always carries one source.") == [needle, "always carries"]
