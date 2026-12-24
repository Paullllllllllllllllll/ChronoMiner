"""Tests for the hermetic harness of tests/conftest.py."""

from __future__ import annotations

import asyncio
import importlib
import os
import socket
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest

from chronominer.common.testing import WriteGuard
from chronominer.common.wizard import copy_to_clipboard
from tests.common.harness import (
    CLIPBOARD_PROGRAMS,
    ClipboardLaunchRefusedError,
    NetworkBlockedError,
    ToolLaunchRefusedError,
    launches_clipboard,
)
from tests.conftest import HARNESS, PROJECT_ROOT


def test_every_per_user_path_lies_in_the_tests_folder(tmp_path: Path) -> None:
    module = importlib.import_module(f"{HARNESS.package}.settings")
    settings = module.Settings()
    paths = [
        Path.home(),
        os.path.expanduser("~"),
        tempfile.gettempdir(),
        module.DEFAULT_SETTINGS_PATH,
    ]
    for name in ("log_file", "state_directory", "state_folder"):
        path = getattr(settings, name, lambda: None)()
        if path is not None:
            paths.append(path)
    root = tmp_path.resolve()
    assert [p for p in paths if not Path(p).resolve().is_relative_to(root)] == []


def test_the_settings_file_of_the_repository_is_never_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module(f"{HARNESS.package}.settings")
    opened: list[Path] = []
    read_text = Path.read_text

    def spy(path: Path, *args: Any, **kwargs: Any) -> str:
        opened.append(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    loaded = module.load()

    assert PROJECT_ROOT / "config" / "settings.yaml" not in opened
    assert loaded.source in (None, module.EXAMPLE_SETTINGS_PATH)


def test_no_key_variable_reaches_a_test() -> None:
    assert [name for name in os.environ if HARNESS.is_secret(name)] == []


class TestNetwork:
    def test_a_connection_to_another_host_raises(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            with pytest.raises(NetworkBlockedError):
                sock.connect(("192.0.2.1", 443))
            with pytest.raises(NetworkBlockedError):
                sock.connect_ex(("192.0.2.1", 443))

    def test_resolving_another_host_raises(self) -> None:
        with pytest.raises(NetworkBlockedError):
            socket.getaddrinfo("api.openai.com", 443)

    def test_an_async_client_is_blocked(self) -> None:
        """The Windows proactor loop bypasses socket.connect; resolution does not."""

        async def fetch() -> None:
            async with httpx.AsyncClient() as client:
                await client.get("https://api.openai.com/v1/models")

        with pytest.raises(NetworkBlockedError):
            asyncio.run(fetch())

    def test_loopback_works(self) -> None:
        left, right = socket.socketpair()
        with left, right:
            left.sendall(b"ping")
            assert right.recv(4) == b"ping"


def test_a_write_to_the_repository_is_recorded(write_guard: WriteGuard) -> None:
    probe = PROJECT_ROOT / f".hermetic-probe-{uuid.uuid4().hex}.txt"
    try:
        probe.write_text("probe", encoding="utf-8")
    finally:
        probe.unlink(missing_ok=True)

    assert os.path.normcase(str(probe)) in write_guard.consume(probe)
    assert write_guard.violations == []


class TestLaunches:
    def test_the_tool_is_refused(self) -> None:
        script = PROJECT_ROOT / HARNESS.package / "__main__.py"
        with pytest.raises(ToolLaunchRefusedError):
            subprocess.run([sys.executable, str(script), "--help"], check=False)

    def test_every_form_of_the_tool_is_recognized(self) -> None:
        name = HARNESS.package
        forms: list[Any] = [
            [name, "run"],
            [f"{name}.exe", "--help"],
            [sys.executable, "-m", name],
            [sys.executable, f"-m{name}"],
            [sys.executable, f"{name}\\__main__.py"],
            f"python -m {name} --help",
            [sys.executable, "-c", f"runpy.run_path('{name}/__main__.py')"],
        ]
        assert [form for form in forms if not HARNESS.launches_tool(form)] == []
        assert HARNESS.launches_tool(["uv", "run", name], name)
        module = str(PROJECT_ROOT / name / "llm" / "x.py")
        assert not HARNESS.launches_tool([sys.executable, module])
        assert not HARNESS.launches_tool([sys.executable, "-c", "print(1)"])

    @pytest.mark.parametrize("platform", ["win32", "darwin"])
    def test_copying_to_the_clipboard_starts_nothing(
        self, platform: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started: list[Any] = []
        monkeypatch.setattr(
            subprocess.Popen,
            "_execute_child",
            lambda _self, args, *_rest: started.append(args),
        )
        with pytest.raises(ClipboardLaunchRefusedError):
            subprocess.run(["clip"], input=b"x", check=False)
        assert copy_to_clipboard("x", platform=platform) is False
        assert started == []

    def test_clipboard_programs_are_recognized(self) -> None:
        assert all(launches_clipboard([program]) for program in CLIPBOARD_PROGRAMS)
        assert launches_clipboard(["C:\\Windows\\System32\\clip.exe"])
        assert launches_clipboard("xclip -selection clipboard")
        assert launches_clipboard(["anything"], "/usr/bin/wl-copy")
        assert not launches_clipboard(["ffmpeg", "-i", "clip.wav"])
