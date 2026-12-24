"""Entry point of a render helper process (:mod:`.render_workers`)."""

from __future__ import annotations

import contextlib
import os
import pickle
import sys

from .images import RENDER_WORKERS, build_page
from .render_workers import receive, send


def main() -> None:
    """Build the pages asked for on standard input until it closes."""
    RENDER_WORKERS.limit = 0
    # Libraries may print; the answers need the stream for themselves.
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    with contextlib.suppress(EOFError):
        while True:
            job = receive(sys.stdin.buffer)
            try:
                payload = build_page(*job) if job is not None else None
            except Exception:  # noqa: BLE001 - the asking process raises it
                payload = None
            send(answers, pickle.dumps(payload))


if __name__ == "__main__":
    main()
