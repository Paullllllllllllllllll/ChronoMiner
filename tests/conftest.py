"""Fixtures and builders of the ChronoMiner tests.

``tests/common/harness.py`` isolates the session and every test; the autouse
``_hermetic`` fixture installs it.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import pytest

from chronominer.common.testing import WriteGuard
from chronominer.settings import Settings
from chronominer.spec import RunSpec, resolve_spec
from tests.common.harness import Harness, commit_without_the_disk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HARNESS = Harness("chronominer", seed_tiktoken=True)


DEFAULT_TEST_SCHEMA = "WageRecords"
"""The schema of :func:`make_spec` unless a test names another."""


__all__ = [
    "HARNESS",
    "DEFAULT_TEST_SCHEMA",
    "PROJECT_ROOT",
    "WriteGuard",
    "make_job",
    "make_settings",
    "make_spec",
]


def make_spec(input_path: Path | str = "doc.pdf", **flags: Any) -> RunSpec:
    """Return an extract spec from option values keyed by option name.

    The schema is :data:`DEFAULT_TEST_SCHEMA` unless *flags* name one; a
    folder's items are all selected (``--all``) unless *flags* select some.
    """
    flags.setdefault("schema", DEFAULT_TEST_SCHEMA)
    if not {"select", "files", "all"} & set(flags):
        flags["all"] = True
    return resolve_spec({"input": Path(input_path), **flags}).spec


def make_settings(**changes: Any) -> Settings:
    """Return the code-default settings with *changes* applied."""
    return dataclasses.replace(Settings(), **changes)


def make_job(
    spec: RunSpec,
    *,
    output_dir: Path | None,
    input_root: Path,
    settings: Settings | None = None,
    events: Any = None,
    **changes: Any,
) -> Any:
    """Return the extraction job of *spec*; *changes* set further job fields."""
    from chronominer.events import NullEvents
    from chronominer.llm.caller import CallEnv

    job = importlib.import_module("chronominer.extract").Job
    values = settings if settings is not None else Settings()
    return job(
        spec=spec,
        settings=values,
        events=events if events is not None else NullEvents(),
        env=CallEnv.create(values),
        output_dir=output_dir,
        input_root=input_root,
        **changes,
    )


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    """Isolate the session from the machine it runs on."""
    HARNESS.configure(config)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore the environment changed in ``pytest_configure``."""
    HARNESS.unconfigure()


@pytest.fixture(autouse=True)
def _hermetic(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[WriteGuard]:
    """Isolate the test and fail it when it writes outside the temp folder."""
    with HARNESS.isolate(
        tmp_path, tmp_path_factory.getbasetemp(), monkeypatch
    ) as guard:
        yield guard


@pytest.fixture(autouse=True)
def _fast_commits(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skip the disk in commits; ``tests/common`` tests the real settings."""
    if "common" not in request.path.parts:
        commit_without_the_disk(monkeypatch)


@pytest.fixture
def write_guard(_hermetic: WriteGuard) -> WriteGuard:
    """Return the write guard so a test can consume expected violations."""
    return _hermetic


@pytest.fixture
def temp_dir(tmp_path: Path) -> Generator[Path]:
    """Return a directory under ``tmp_path`` for test outputs."""
    out_dir = tmp_path / "temp_dir"
    out_dir.mkdir()
    yield out_dir
