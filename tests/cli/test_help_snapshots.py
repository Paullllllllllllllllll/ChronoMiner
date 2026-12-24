"""Golden snapshots of the help of every command at a fixed width.

The files in ``golden/help/`` are the reference the documentation follows.
They hold the public option table only: the extension arguments are
replaced by a no-op, so the snapshots do not depend on the ext.py build.
``CM_UPDATE_GOLDEN=1`` rewrites them instead of comparing.
"""

from __future__ import annotations

import argparse
import difflib
import os
from pathlib import Path

import pytest

from chronominer import __main__ as entry
from chronominer import ext
from chronominer.common.testing import WriteGuard

GOLDEN_DIR = Path(__file__).resolve().parent / "golden" / "help"
UPDATE_ENV = "CM_UPDATE_GOLDEN"
COLUMNS = 100

CASES = {
    "chronominer": (),
    "extract": ("extract",),
    "ranges": ("ranges",),
    "ranges-generate": ("ranges", "generate"),
    "ranges-adjust": ("ranges", "adjust"),
    "batch": ("batch",),
    "batch-check": ("batch", "check"),
    "batch-cancel": ("batch", "cancel"),
    "repair": ("repair",),
    "render": ("render",),
    "drop": ("drop",),
    "classify": ("classify",),
    "classify-chunks": ("classify", "chunks"),
    "classify-entries": ("classify", "entries"),
    "classify-documents": ("classify", "documents"),
    "ui": ("ui",),
}


def _no_extension_args(parser: argparse.ArgumentParser) -> None:
    return None


def _help(capsys: pytest.CaptureFixture[str], argv: tuple[str, ...]) -> str:
    with pytest.raises(SystemExit) as exc:
        entry.main([*argv, "--help"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    return captured.out


def test_help_matches_the_golden(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    write_guard: WriteGuard,
) -> None:
    monkeypatch.setenv("COLUMNS", str(COLUMNS))
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setattr(ext, "register_args", _no_extension_args)
    actual = {f"{name}.txt": _help(capsys, argv) for name, argv in CASES.items()}
    if os.environ.get(UPDATE_ENV) == "1":
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        for name, text in actual.items():
            (GOLDEN_DIR / name).write_text(text, encoding="utf-8", newline="\n")
        write_guard.consume(GOLDEN_DIR.parent)
        return
    expected = {
        path.name: path.read_bytes().decode("utf-8") for path in GOLDEN_DIR.iterdir()
    }
    diff = "".join(
        line
        for name in sorted({*actual, *expected})
        for line in difflib.unified_diff(
            expected.get(name, "").splitlines(keepends=True),
            actual.get(name, "").splitlines(keepends=True),
            fromfile=f"golden/help/{name}",
            tofile="help",
        )
    )
    if actual != expected:
        pytest.fail(f"The help changed (set {UPDATE_ENV}=1 to accept):\n{diff}")
