"""Classification of raw transport errors and message-only server errors."""

from __future__ import annotations

import ssl

import httpx2 as httpx
import pytest

from chronominer.common.retry import (
    ErrorKind,
    classify_error,
    is_server_error_message,
)

TRANSPORT_ERRORS: list[type[Exception]] = [
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.CloseError,
    httpx.RemoteProtocolError,
    httpx.ProxyError,
    ssl.SSLError,
]


def _wrapped(cause: BaseException) -> Exception:
    """Return a provider-style wrapper raised from ``cause``."""
    try:
        try:
            raise cause
        except BaseException as inner:
            raise RuntimeError("request failed") from inner
    except RuntimeError as wrapper:
        return wrapper


@pytest.mark.parametrize("error_type", TRANSPORT_ERRORS)
def test_wrapped_transport_error_is_connection(error_type: type[Exception]) -> None:
    wrapper = _wrapped(error_type("peer went away"))
    assert wrapper.__cause__ is not None
    assert classify_error(wrapper) is ErrorKind.CONNECTION


def test_openai_message_only_500_is_server_error() -> None:
    message = "The server had an error while processing your request."
    assert is_server_error_message(message)
    assert classify_error(Exception(message)) is ErrorKind.SERVER_ERROR
