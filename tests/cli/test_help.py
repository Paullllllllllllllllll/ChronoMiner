"""Help of the console script and of every subcommand.

``test_help_snapshots.py`` pins the texts at one width.
"""

from __future__ import annotations

import re

import pytest

from chronominer import __main__ as entry

COMMANDS: tuple[tuple[str, ...], ...] = (
    ("extract",),
    ("ranges", "generate"),
    ("ranges", "adjust"),
    ("batch", "check"),
    ("batch", "cancel"),
    ("repair",),
    ("render",),
    ("drop",),
    ("classify", "chunks"),
    ("classify", "entries"),
    ("classify", "documents"),
    ("ui",),
)


def _help(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit) as exc:
        entry.main([*argv, "--help"])
    assert exc.value.code == 0
    return capsys.readouterr().out


def test_the_bare_command_prints_help_and_exits_0(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert entry.main([]) == 0
    bare = capsys.readouterr().out
    assert "usage: chronominer" in bare
    names = ("extract", "ranges", "batch", "repair", "render", "drop", "classify")
    names += ("ui",)
    for name in names:
        assert name in bare
    assert "guided run in an interactive terminal" in bare
    assert _help(capsys) == bare


def test_every_subcommand_has_help_that_fits_a_narrow_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    for command in COMMANDS:
        out = _help(capsys, *command)
        assert out.startswith(f"usage: chronominer {' '.join(command)}")
        for line in out.splitlines():
            assert len(line) <= 80, line
            assert not re.search(r"[\w-]-$", line), line


@pytest.mark.parametrize(
    ("group", "commands"),
    [
        ("batch", ("check", "cancel")),
        ("ranges", ("generate", "adjust")),
        ("classify", ("chunks", "entries", "documents")),
    ],
)
def test_a_group_without_a_subcommand_prints_its_help(
    group: str, commands: tuple[str, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    assert entry.main([group]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"usage: chronominer {group}")
    for name in commands:
        assert name in out
