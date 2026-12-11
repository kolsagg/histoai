"""Skill (.claude/skills/histoai) belgesi CLI ile uyumlu mu: anlatılan her komut var, learnings.md biçimli ve verisiz."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from histoai.cli import app

SKILL_DIR = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "histoai"
ENTRY = re.compile(r"^- (\d{4}-\d{2}-\d{2}) \| (analyze_run_\d{8}T\d{6}Z) \| (.+)$")
# yol, dosya uzantısı ya da ölçüm değeri gibi görünen her şey sızıntı sayılır
LEAK = re.compile(r"[\\/]|\.\w{2,5}\b|\d+[.,]\d+")


def _commands() -> list[list[str]]:
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    out = []
    for span in re.findall(r"`(histoai [^`]+)`", text):
        # baştaki küçük harfli sözcükler komut yoludur; ilk büyük harfli ya da -- ile başlayan sözcük argümandır
        words: list[str] = []
        for w in span.split()[1:]:
            if not re.fullmatch(r"[a-z][a-z-]*", w):
                break
            words.append(w)
        out.append(words)
    return out


def test_skill_names_commands() -> None:
    assert len(_commands()) >= 8


@pytest.mark.parametrize("words", _commands(), ids=lambda w: " ".join(w))
def test_every_skill_command_exists(words: list[str]) -> None:
    assert words
    res = CliRunner().invoke(app, [*words, "--help"])
    assert res.exit_code == 0, res.output


def _entries() -> list[str]:
    text = (SKILL_DIR / "learnings.md").read_text(encoding="utf-8")
    return [ln for ln in text.split("## Girdiler", 1)[1].splitlines() if ln.strip()]


def test_learnings_entries_match_format_and_hold_no_data() -> None:
    entries = _entries()
    assert entries
    for ln in entries:
        m = ENTRY.match(ln)
        assert m, ln
        assert not LEAK.search(m.group(3)), ln
