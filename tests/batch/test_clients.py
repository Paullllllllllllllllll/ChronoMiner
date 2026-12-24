"""The tool's batch clients: real SDK requests through the capture hooks.

An ``httpx.MockTransport`` answers in place of the provider.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx2 as httpx
import openai
import pytest

import chronominer.batch.clients as clients_module
from chronominer.batch.clients import BatchClients, status_of
from chronominer.common.batch import BatchHandle, BatchStatus, create_client
from chronominer.settings import Settings

BODY = (
    b'{"id":  "batch_1", "object": "batch", "endpoint": "/v1/responses",'
    b' "input_file_id": "file-1", "completion_window": "24h",'
    b' "created_at": 1767225600, "status": "in_progress",'
    b' "note": "Z\xc3\xbcrich"}'
)


def _transport(seen: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url.path}")
        return httpx.Response(
            200, content=BODY, headers={"content-type": "application/json"}
        )

    return httpx.MockTransport(handler)


def test_call_captures_the_provider_body(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def build(provider: str, api_key: str, **kwargs: Any) -> Any:
        http = httpx.Client(transport=_transport(seen))
        return create_client(provider, api_key, http_client=http, **kwargs)

    monkeypatch.setattr(clients_module, "create_client", build)
    clients = BatchClients(Settings(), "extract")
    scopes: list[Any] = []
    info = asyncio.run(
        clients.call(
            "openai",
            status_of(BatchHandle("openai", "batch_1")),
            retry=False,
            on_capture=scopes.append,
        )
    )
    assert info.status is BatchStatus.IN_PROGRESS
    assert seen == ["GET /v1/batches/batch_1"]
    assert len(scopes) == 1
    assert [response.body for response in scopes[0].responses] == [BODY]


def test_call_reports_the_scope_of_a_failed_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    refusal = b'{"error": {"message": "no such batch", "type": "invalid"}}'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, content=refusal)

    def build(provider: str, api_key: str, **kwargs: Any) -> Any:
        http = httpx.Client(transport=httpx.MockTransport(handler))
        return create_client(provider, api_key, http_client=http, **kwargs)

    monkeypatch.setattr(clients_module, "create_client", build)
    scopes: list[Any] = []
    with pytest.raises(openai.NotFoundError):
        asyncio.run(
            BatchClients(Settings(), "extract").call(
                "openai",
                status_of(BatchHandle("openai", "gone")),
                retry=False,
                on_capture=scopes.append,
            )
        )
    assert [response.body for response in scopes[0].responses] == [refusal]
