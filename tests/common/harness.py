"""The hermetic harness every tool's ``tests/conftest.py`` installs.

At session start it strips provider keys from the environment and points the
home directories at a temp folder. Around each test it redirects the home, temp,
settings and log paths into the test's temp folder, blocks non-loopback
connections and launches of the tool or of a clipboard program, fails a test
that writes outside the pytest base temp folder, and removes the log handlers
the test installed.
"""

from __future__ import annotations

import importlib
import logging
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from chronominer.common import sqlite as common_sqlite
from chronominer.common.images import RENDER_WORKERS
from chronominer.common.testing import (
    XDG_VARS,
    LaunchEntry,
    WriteGuard,
    home_env,
    is_loopback_address,
    is_secret_env_var,
    launches_entry,
    reuse_ssl_contexts,
)

CLIPBOARD_PROGRAMS = frozenset({"clip", "pbcopy", "xclip", "xsel", "wl-copy"})
"""Programs that would overwrite the user's clipboard."""

LoggerState = dict[str, tuple[list[logging.Handler], int]]


class NetworkBlockedError(RuntimeError):
    """Raised when a test connects to a non-loopback address."""


class ToolLaunchRefusedError(RuntimeError):
    """Raised when a test launches the tool as a subprocess."""


class ClipboardLaunchRefusedError(RuntimeError):
    """Raised when a test starts a clipboard program."""


def _program_name(program: Any) -> str:
    return Path(os.fsdecode(program)).name.lower().removesuffix(".exe")


def launches_clipboard(args: Any, executable: Any = None) -> bool:
    """Return True when a Popen argv would start a clipboard program."""
    if isinstance(args, str | bytes | os.PathLike):
        words = os.fsdecode(args).split()
        first: Any = words[0].strip("\"'") if words else ""
    else:
        first = next(iter(args), "")
    programs = [first] if executable is None else [first, executable]
    return any(_program_name(program) in CLIPBOARD_PROGRAMS for program in programs)


def _loggers(package: str) -> dict[str, logging.Logger]:
    loggers = {
        name: logger
        for name, logger in logging.Logger.manager.loggerDict.items()
        if isinstance(logger, logging.Logger)
    }
    for name in ("", package):
        loggers[name] = logging.getLogger(name)
    return loggers


def _restore_loggers(package: str, state: LoggerState) -> None:
    """Close and drop the handlers a test added; reset the base levels.

    Pytest swaps its own capture handlers per test phase, so they stay. An open
    log file would block the removal of the temp folder on Windows.
    """
    for name, logger in _loggers(package).items():
        handlers, level = state.get(name, ([], logger.level))
        for handler in list(logger.handlers):
            if handler in handlers or type(handler).__module__.startswith("_pytest"):
                continue
            logger.removeHandler(handler)
            handler.close()
        if name in ("", package):
            logger.setLevel(level)


def commit_without_the_disk(patch: pytest.MonkeyPatch) -> None:
    """Let SQLite writers commit without a disk flush or a journal file.

    Transactions, file locks and rollback work as in a real run. Only a process
    or power failure in the middle of a commit could show the difference, and a
    child process keeps the real settings.
    """
    configure = common_sqlite.configure

    def in_memory(connection: sqlite3.Connection, busy_timeout: float) -> None:
        configure(connection, busy_timeout)
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute("PRAGMA journal_mode = MEMORY")

    patch.setattr(common_sqlite, "configure", in_memory)


class Harness:
    """The isolation of one tool's test session.

    Args:
        package: The tool's import name, which is also its console script.
        secret_prefixes: Prefixes of key variables without ``API_KEY`` in the name.
        seed_tiktoken: Copy the local tiktoken cache, so that the encodings the
            tool counts with are never downloaded.
    """

    def __init__(
        self,
        package: str,
        *,
        secret_prefixes: tuple[str, ...] = (),
        seed_tiktoken: bool = False,
    ) -> None:
        self.package = package
        self.secret_prefixes = secret_prefixes
        self.seed_tiktoken = seed_tiktoken
        self.entry = LaunchEntry(
            programs=(package,),
            scripts=(f"{package}/__main__.py",),
            modules=(package,),
        )
        self.guard = WriteGuard()
        self._hooked = False
        self._environment: dict[str, str | None] = {}

    def launches_tool(self, args: Any, executable: Any = None) -> bool:
        """Return True when a Popen argv would start the tool.

        A render helper is no launch of the tool: it only builds page images.
        """
        if isinstance(args, list) and f"{self.package}.common.render_child" in args:
            return False
        return launches_entry(args, executable, self.entry)

    def is_secret(self, name: str) -> bool:
        """Return True for a variable that may hold a key of the tool."""
        return is_secret_env_var(name, self.secret_prefixes)

    def _set(self, name: str, value: str | None) -> None:
        self._environment.setdefault(name, os.environ.get(name))
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    def _folder(self, config: pytest.Config, name: str) -> Path:
        factory: pytest.TempPathFactory | None = getattr(
            config, "_tmp_path_factory", None
        )
        if factory is not None:
            return factory.mktemp(name)
        return Path(tempfile.mkdtemp(prefix=f"{self.package}-{name}-"))

    def _copy_tiktoken_cache(self, config: pytest.Config) -> None:
        sources = [
            os.environ.get("TIKTOKEN_CACHE_DIR"),
            os.environ.get("DATA_GYM_CACHE_DIR"),
            os.path.join(tempfile.gettempdir(), "data-gym-cache"),
        ]
        cache = self._folder(config, "tiktoken-cache")
        for source in sources:
            if not source or not Path(source).is_dir():
                continue
            for entry in Path(source).iterdir():
                target = cache / entry.name
                if entry.is_file() and not target.exists():
                    shutil.copyfile(entry, target)
        self._set("TIKTOKEN_CACHE_DIR", str(cache))
        self._set("DATA_GYM_CACHE_DIR", None)

    def configure(self, config: pytest.Config) -> None:
        """Isolate the session: keys, home folders, caches and the write hook."""
        for name in [name for name in os.environ if self.is_secret(name)]:
            self._set(name, None)
        self._set("CHRONO_HEARTBEAT_FILE", None)
        if self.seed_tiktoken:
            self._copy_tiktoken_cache(config)
        home = self._folder(config, "session-home")
        xdg = {*XDG_VARS, *(name for name in os.environ if name.startswith("XDG_"))}
        for name, value in {**home_env(home), **dict.fromkeys(xdg, str(home))}.items():
            self._set(name, value)
        reuse_ssl_contexts()
        if not self._hooked:
            sys.addaudithook(self.guard.audit)
            self._hooked = True

    def unconfigure(self) -> None:
        """Restore the environment :meth:`configure` changed."""
        for name, value in self._environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._environment.clear()

    def _block(self, patch: pytest.MonkeyPatch) -> None:
        real_connect = socket.socket.connect
        real_connect_ex = socket.socket.connect_ex
        real_getaddrinfo = socket.getaddrinfo
        real_popen_init = subprocess.Popen.__init__

        def check(address: Any) -> None:
            if not is_loopback_address(address):
                raise NetworkBlockedError(f"Network access blocked in tests: {address}")

        def getaddrinfo(host: Any, port: Any, *a: Any, **kw: Any) -> Any:
            # asyncio's Windows proactor loop connects through ConnectEx, which
            # bypasses socket.connect; every connection still resolves its host here.
            name = host.decode() if isinstance(host, bytes) else host
            if name not in (None, "localhost"):
                check((name, 0))
            return real_getaddrinfo(host, port, *a, **kw)

        def connect(sock: socket.socket, address: Any) -> None:
            check(address)
            real_connect(sock, address)

        def connect_ex(sock: socket.socket, address: Any) -> int:
            check(address)
            return real_connect_ex(sock, address)

        def popen(self_: subprocess.Popen[Any], args: Any, *a: Any, **kw: Any) -> None:
            executable = kw.get("executable", a[1] if len(a) > 1 else None)
            if self.launches_tool(args, executable):
                raise ToolLaunchRefusedError(f"Tests must not launch it: {args!r}")
            if launches_clipboard(args, executable):
                raise ClipboardLaunchRefusedError(f"Tests must not launch it: {args!r}")
            real_popen_init(self_, args, *a, **kw)

        patch.setattr(socket.socket, "connect", connect)
        patch.setattr(socket.socket, "connect_ex", connect_ex)
        patch.setattr(socket, "getaddrinfo", getaddrinfo)
        patch.setattr(subprocess.Popen, "__init__", popen)

    @contextmanager
    def isolate(
        self, tmp_path: Path, base: Path, patch: pytest.MonkeyPatch
    ) -> Iterator[WriteGuard]:
        """Isolate one test in *tmp_path*; writes outside *base* fail it."""
        home = tmp_path / "home"
        home.mkdir()
        for name, value in home_env(home).items():
            patch.setenv(name, value)
        for name in (*XDG_VARS, "TEMP", "TMP", "TMPDIR"):
            patch.setenv(name, str(home))
        patch.setattr(tempfile, "tempdir", str(home))
        settings = importlib.import_module(f"{self.package}.settings")
        real_settings = tmp_path / "config" / "settings.yaml"
        patch.setattr(settings, "DEFAULT_SETTINGS_PATH", real_settings)
        if hasattr(settings, "DEFAULT_LOGS_DIR"):
            patch.setattr(settings, "DEFAULT_LOGS_DIR", tmp_path / "logs")
        patch.setattr(RENDER_WORKERS, "limit", 0)
        self._block(patch)
        loggers = {
            name: (list(logger.handlers), logger.level)
            for name, logger in _loggers(self.package).items()
        }
        self.guard.start([base])
        try:
            yield self.guard
        finally:
            leaked = self.guard.stop()
            _restore_loggers(self.package, loggers)
        if leaked:
            listing = "\n  ".join(leaked)
            pytest.fail(
                f"Test wrote outside the pytest temp directory:\n  {listing}",
                pytrace=False,
            )
