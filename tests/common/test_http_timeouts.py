"""Tests for common/http_timeouts.py: the per-phase httpx timeout builder."""

from __future__ import annotations

from typing import Any

import pytest

from chronominer.common.http_timeouts import (
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_POOL_TIMEOUT,
    DEFAULT_WRITE_TIMEOUT,
    build_httpx_timeout,
)


class TestBuildHttpxTimeout:
    """Tests for build_httpx_timeout."""

    @pytest.mark.parametrize("bad", [0, -1, "nonsense", None, True, False, [5]])
    def test_invalid_phase_values_fall_back_to_defaults(self, bad: Any) -> None:
        """Zero, negative, non-numeric and bool values are ignored."""
        timeout = build_httpx_timeout(900, connect=bad, write=bad, pool=bad)

        assert timeout is not None
        assert timeout.read == 900
        assert timeout.connect == DEFAULT_CONNECT_TIMEOUT
        assert timeout.write == DEFAULT_WRITE_TIMEOUT
        assert timeout.pool == DEFAULT_POOL_TIMEOUT
