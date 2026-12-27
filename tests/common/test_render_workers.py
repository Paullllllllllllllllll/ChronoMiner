"""Helper processes for page images: when they start, and what they return."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import PIL
import pymupdf
import pytest
from PIL import Image

from chronominer.common import images, render_workers
from chronominer.common.images import (
    RENDER_WORKERS,
    FolderPageSource,
    PageError,
    PagePayload,
    PdfPageSource,
    stream_payloads,
)
from chronominer.common.render_workers import RenderWorkers

SETTINGS: dict[str, Any] = {
    "target_dpi": 100,
    "payload_format": "jpeg",
    "resize_profile": "none",
}


def _streak(workers: RenderWorkers, seconds: float, pause: float = 0.0) -> None:
    for number in range(2 * render_workers.STREAK):
        start = number * (seconds + pause)
        workers.built(start, start + seconds, seconds, pages=1000)


def _until_ready(workers: RenderWorkers, count: int) -> None:
    deadline = time.monotonic() + 30
    while workers.ready < count:
        assert time.monotonic() < deadline, "the helpers did not start"
        time.sleep(0.02)


@pytest.fixture
def helpers(monkeypatch: pytest.MonkeyPatch) -> Iterator[RenderWorkers]:
    """Two running helpers behind the page sources."""
    monkeypatch.setattr(RENDER_WORKERS, "limit", 2)
    _streak(RENDER_WORKERS, 1.0)
    _until_ready(RENDER_WORKERS, 2)
    yield RENDER_WORKERS
    RENDER_WORKERS.close()


def _pdf(path: Path, pages: int) -> Path:
    document = pymupdf.open()
    for number in range(pages):
        document.new_page(width=200, height=300).insert_text((40, 80), f"Page {number}")
    document.save(path)
    document.close()
    return path


def _built_here(source: images.PageSource, index: int) -> PagePayload:
    return source._build(index)


async def _collect(source: images.PageSource) -> list[PagePayload | PageError]:
    return [payload async for payload in stream_payloads(source)]


def test_helpers_return_the_pages_this_process_would_build(
    tmp_path: Path, helpers: RenderWorkers, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("p_2.png", "p_10.png"):
        Image.new("RGB", (40, 60), "red").save(tmp_path / name)
    pdf = _pdf(tmp_path / "doc.pdf", 6)
    with (
        PdfPageSource(
            pdf, SETTINGS, "custom", section="s", payload_sha256_key="sha"
        ) as pages,
        FolderPageSource(tmp_path, SETTINGS, "custom") as folder,
    ):
        sources: list[images.PageSource] = [pages, folder]
        expected = [[_built_here(s, i) for i in range(len(s))] for s in sources]

        def refuse(*_: object) -> None:
            raise AssertionError("built in this process")

        monkeypatch.setattr(PdfPageSource, "_build", refuse)
        monkeypatch.setattr(FolderPageSource, "_build", refuse)
        assert [asyncio.run(_collect(source)) for source in sources] == expected


def test_a_helper_imports_nothing_from_the_working_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pickle.py").write_text("open('planted', 'w').close()", "utf-8")
    monkeypatch.chdir(tmp_path)
    worker = render_workers._Worker()
    try:
        assert worker.process.stdin is not None
        worker.process.stdin.close()
        worker.process.wait(timeout=60)
    finally:
        worker.stop()
    assert not (tmp_path / "planted").exists()


def test_a_source_that_cannot_be_copied_builds_here(
    tmp_path: Path, helpers: RenderWorkers
) -> None:
    class Local(PdfPageSource):
        name_template = "scan_{number}.jpg"

    with Local(_pdf(tmp_path / "doc.pdf", 1), SETTINGS, "custom") as source:
        assert source.build_payload(0).image_name == "scan_1.jpg"
    assert helpers.ready == 2


def test_a_broken_page_raises_its_own_error(
    tmp_path: Path, helpers: RenderWorkers
) -> None:
    (tmp_path / "a.png").write_bytes(b"no image")
    with (
        FolderPageSource(tmp_path, SETTINGS, "custom") as source,
        pytest.raises(PIL.UnidentifiedImageError),
    ):
        source.build_payload(0)
    assert helpers.ready == 2


def test_pages_are_built_here_when_the_helpers_end(
    tmp_path: Path, helpers: RenderWorkers
) -> None:
    for worker in helpers._workers:
        worker.process.kill()
    with PdfPageSource(_pdf(tmp_path / "doc.pdf", 4), SETTINGS, "custom") as source:
        pages = asyncio.run(_collect(source))
    assert [page.index for page in pages] == [0, 1, 2, 3]
    assert all(isinstance(page, PagePayload) for page in pages)
    assert helpers.ready == 0


@pytest.mark.parametrize(
    ("seconds", "pause", "limit", "starts"),
    [
        pytest.param(0.1, 0.0, 3, 3, id="large-pages-without-a-pause"),
        pytest.param(0.01, 0.0, 3, 0, id="small-pages"),
        pytest.param(0.1, 0.2, 3, 0, id="the-provider-is-slower"),
        pytest.param(0.1, 0.0, 0, 0, id="switched-off"),
    ],
)
def test_helpers_start_only_while_rendering_is_the_bottleneck(
    monkeypatch: pytest.MonkeyPatch,
    seconds: float,
    pause: float,
    limit: int,
    starts: int,
) -> None:
    started: list[int] = []
    monkeypatch.setattr(RenderWorkers, "_start", lambda self: started.append(1))
    monkeypatch.setattr(threading, "Thread", _Inline)
    workers = RenderWorkers()
    workers.limit = limit
    _streak(workers, seconds, pause)
    assert len(started) == starts


@pytest.mark.parametrize(("duration", "starts"), [(0.1, 0), (0.15, 2)])
def test_short_sources_need_overlapping_builds(
    monkeypatch: pytest.MonkeyPatch, duration: float, starts: int
) -> None:
    started: list[int] = []
    monkeypatch.setattr(RenderWorkers, "_start", lambda self: started.append(1))
    monkeypatch.setattr(threading, "Thread", _Inline)
    workers = RenderWorkers()
    workers.limit = 2
    for number in range(20):
        start = 0.11 * number
        workers.built(start, start + duration, 0.1, pages=2)
    assert len(started) == starts


def test_builds_that_wait_for_each_other_start_no_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[int] = []
    monkeypatch.setattr(RenderWorkers, "_start", lambda self: started.append(1))
    workers = RenderWorkers()
    workers.limit = 2
    for number in range(20):
        workers.built(number * 0.01, number * 0.01 + 0.2, 0.01, pages=1000)
    assert started == []


class _Inline:
    """A thread that runs its target at once."""

    def __init__(self, target: Any, daemon: bool) -> None:
        self.start = target
