"""Helper processes that build page payloads while rendering is the bottleneck.

PyMuPDF renders one page at a time per process, and Pillow holds the
interpreter lock while it encodes. When large pages are wanted faster than
this process builds them (a batch submission, the first requests of a run, a
fast model), :class:`RenderWorkers` starts up to :data:`MAX_WORKERS` helper
processes (:mod:`.render_child`) that run the page code of :mod:`.images`, so a
payload is the same wherever it is built.

The page sources report each build of their own (:meth:`RenderWorkers.built`)
and ask for a helper first (:meth:`RenderWorkers.build`). A helper that is not
ready, fails or reports an error returns nothing, and the source builds the
page itself, which also raises the error of a broken page. A helper ends when
its input closes, thus also with this process.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import pickle
import queue
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

logger = logging.getLogger(__name__)

MAX_WORKERS = 4
MIN_CPUS = 6
"""Fewer logical processors render in this process only."""

STREAK = 6
"""The successive builds that decide whether rendering is the bottleneck."""

MIN_BUILD_SECONDS = 0.04
"""The mean processor time of a build below which a helper would not repay its start."""

MIN_BUSY_SHARE = 0.7
"""The share of the streak's time that must have gone into building."""

_LENGTH_BYTES = 8
_STOP_TIMEOUT = 2.0


@dataclass(frozen=True)
class RenderJob:
    """One page: a PDF page by its 0-based *index*, or an image file.

    *index* is None for an image file. The other fields are those of
    :class:`.images.PageSource`.
    """

    path: Path
    index: int | None
    img_cfg: dict[str, Any]
    model_type: str
    section: str
    payload_sha256_key: str | None


class _Worker:
    """One helper process; a caller uses it alone."""

    def __init__(self) -> None:
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        self.process = subprocess.Popen(
            [sys.executable, "-m", f"{__package__}.render_child"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            # An interrupt of the console reaches this process only.
            creationflags=flags,
            start_new_session=os.name != "nt",
        )

    def ask(self, message: object) -> Any:
        """Send *message* and return the answer; ``OSError`` when it ended."""
        assert self.process.stdin is not None and self.process.stdout is not None
        send(self.process.stdin, message)
        return receive(self.process.stdout)

    def stop(self) -> None:
        """End the process."""
        with contextlib.suppress(OSError):
            if self.process.stdin is not None:
                self.process.stdin.close()
        try:
            self.process.wait(_STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            self.process.kill()


class RenderWorkers:
    """Decides when helpers are worth it, starts them and hands out pages."""

    def __init__(self, limit: int = MAX_WORKERS) -> None:
        self.limit = limit if (os.cpu_count() or 1) >= MIN_CPUS else 0
        self._lock = threading.Lock()
        self._builds: deque[tuple[float, float]] = deque(maxlen=STREAK)
        self._workers: list[_Worker] = []
        self._idle: queue.SimpleQueue[_Worker] = queue.SimpleQueue()
        self._started = False

    @property
    def ready(self) -> int:
        """Return the number of helpers that take pages."""
        return len(self._workers)

    def built(self, start: float, end: float, work: float) -> None:
        """Note a page built in this process; start the helpers when due.

        *start* and *end* are ``time.perf_counter`` readings. *work* is the
        processor time of the build in seconds, which leaves out its waits for
        the pages other threads build.
        """
        with self._lock:
            if self._started or not self.limit:
                return
            self._builds.append((start, work))
            if len(self._builds) < STREAK:
                return
            busy = sum(work for _, work in self._builds)
            wall = end - min(begun for begun, _ in self._builds)
            if busy < STREAK * MIN_BUILD_SECONDS or busy < wall * MIN_BUSY_SHARE:
                return
            self._started = True
        atexit.register(self.close)
        logger.debug("Rendering is the bottleneck; starting %d helpers", self.limit)
        for _ in range(self.limit):
            threading.Thread(target=self._start, daemon=True).start()

    def _start(self) -> None:
        try:
            worker = _Worker()
        except OSError as exc:
            logger.debug("No render helper: %s", exc)
            return
        try:
            worker.ask(None)
        except (OSError, EOFError, pickle.PickleError) as exc:
            logger.debug("A render helper did not start: %s", exc)
            worker.stop()
            return
        with self._lock:
            if self._started:
                self._workers.append(worker)
                self._idle.put(worker)
                return
        worker.stop()

    def build(self, job: RenderJob) -> Any:
        """Return the page payload a helper built, or None to build it here.

        Waits for a free helper once one is ready.
        """
        worker: _Worker | None = None
        while worker is None:
            if not self._workers:
                return None
            with contextlib.suppress(queue.Empty):
                worker = self._idle.get(timeout=0.5)
        try:
            payload = worker.ask(job)
        except (OSError, EOFError, pickle.PickleError) as exc:
            logger.debug("A render helper ended: %s", exc)
            with self._lock, contextlib.suppress(ValueError):
                self._workers.remove(worker)
            worker.stop()
            return None
        self._idle.put(worker)
        return payload

    def close(self) -> None:
        """End the helpers; a later streak may start new ones."""
        with self._lock:
            workers, self._workers = self._workers, []
            self._idle = queue.SimpleQueue()
            self._builds.clear()
            self._started = False
        for worker in workers:
            worker.stop()


def send(stream: IO[bytes], message: object) -> None:
    """Write one pickled message."""
    data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(len(data).to_bytes(_LENGTH_BYTES, "big"))
    stream.write(data)
    stream.flush()


def receive(stream: IO[bytes]) -> Any:
    """Return the next message; ``EOFError`` at the end of the stream."""
    head = stream.read(_LENGTH_BYTES)
    if len(head) < _LENGTH_BYTES:
        raise EOFError("the stream ended")
    return pickle.loads(stream.read(int.from_bytes(head, "big")))  # noqa: S301
