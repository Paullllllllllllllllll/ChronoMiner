"""Shared batch types, request splitting, the factory and client constructors."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx2 as httpx
import pytest

from chronominer.common import batch as batch_module
from chronominer.common.batch import (
    BatchBackend,
    BatchHandle,
    BatchPart,
    BatchRequest,
    BatchResultItem,
    BatchStatus,
    BatchStatusInfo,
    BatchSummary,
    PartUpload,
    as_plain_dict,
    create_backend,
    create_client,
    supports_batch,
)
from chronominer.common.batch_anthropic import AnthropicBatchBackend
from chronominer.common.batch_google import GoogleBatchBackend
from chronominer.common.batch_openai import OpenAIBatchBackend


class ScriptedBackend(BatchBackend):
    """Backend whose parts, records and status come from the test."""

    provider_name = "scripted"
    default_max_requests = 10
    default_max_bytes = 10_000

    def __init__(self, client: Any = None, **kwargs: Any) -> None:
        super().__init__(client, **kwargs)
        self.records: list[BatchResultItem] = []
        self.batch_error: str | None = None
        self.cancel_error: Exception | None = None
        self.info = BatchStatusInfo(status=BatchStatus.FAILED)

    def _wrap(self, request: BatchRequest, body: dict[str, Any]) -> dict[str, Any]:
        return {"id": request.custom_id, "body": body}

    def _create_part(
        self,
        part: BatchPart,
        upload: PartUpload,
        *,
        submission_id: str,
        label: str,
    ) -> BatchHandle:
        return BatchHandle(self.provider_name, label, custom_ids=part.custom_ids)

    def status(self, handle: BatchHandle) -> BatchStatusInfo:
        return self.info

    def list_active(self, *, page_size: int = 100) -> list[BatchSummary]:
        return []

    def _fetch_results(
        self, handle: BatchHandle
    ) -> tuple[list[BatchResultItem], str | None]:
        return list(self.records), self.batch_error

    def _cancel(self, handle: BatchHandle) -> None:
        if self.cancel_error is not None:
            raise self.cancel_error


def _requests(n: int, text: str = "x") -> list[BatchRequest]:
    return [BatchRequest(custom_id=f"r{i}", text=text) for i in range(1, n + 1)]


class TestTypes:
    def test_summary_handle(self) -> None:
        summary = BatchSummary("google", "batches/1", BatchStatus.PENDING)
        assert summary.handle() == BatchHandle(provider="google", batch_id="batches/1")

    def test_request_is_visual(self) -> None:
        assert BatchRequest(custom_id="a", text="t").is_visual is False
        image = BatchRequest(custom_id="b", image_base64="AA", mime_type="image/png")
        assert image.is_visual is True

    @pytest.mark.parametrize(
        ("status", "terminal"),
        [
            (BatchStatus.PENDING, False),
            (BatchStatus.IN_PROGRESS, False),
            (BatchStatus.UNKNOWN, False),
            (BatchStatus.COMPLETED, True),
            (BatchStatus.FAILED, True),
            (BatchStatus.CANCELLED, True),
            (BatchStatus.EXPIRED, True),
        ],
    )
    def test_status_info_terminal(self, status: BatchStatus, terminal: bool) -> None:
        assert BatchStatusInfo(status=status).is_terminal is terminal


class TestAsPlainDict:
    def test_mapping_and_to_dict(self) -> None:
        assert as_plain_dict({"a": 1}) == {"a": 1}
        assert as_plain_dict(SimpleNamespace(to_dict=lambda: {"b": 2})) == {"b": 2}

    def test_unknown_object_falls_back_to_repr(self) -> None:
        assert as_plain_dict(object())["repr"].startswith("<object")


class TestPartsAndResults:
    def test_results_dedupe_and_fill_missing_ids(self) -> None:
        backend = ScriptedBackend()
        backend.records = [
            BatchResultItem(custom_id="a", success=True, text="one"),
            BatchResultItem(custom_id="a", error="later", origin="error_file"),
            BatchResultItem(custom_id="", success=True, text="orphan"),
        ]
        handle = BatchHandle("scripted", "b1", custom_ids=["a", "b"])
        items = backend.results(handle)
        assert [(i.custom_id, i.success, i.origin) for i in items] == [
            ("a", True, "output"),
            ("b", False, "missing"),
        ]
        assert items[1].error == batch_module.MISSING_RESULT_ERROR
        assert items[1].error_code == "missing"

    def test_missing_items_carry_the_batch_error(self) -> None:
        backend = ScriptedBackend()
        backend.batch_error = "batch expired"
        items = backend.results(BatchHandle("scripted", "b1", custom_ids=["a"]))
        assert items[0].error == "batch expired"


class TestFactory:
    @pytest.mark.parametrize("provider", ["openrouter", "custom", ""])
    def test_unsupported_provider(self, provider: str) -> None:
        assert supports_batch(provider) is False
        with pytest.raises(ValueError, match="no batch API"):
            create_backend(provider, object())

    @pytest.mark.parametrize(
        ("provider", "backend_class"),
        [
            ("openai", OpenAIBatchBackend),
            ("Anthropic", AnthropicBatchBackend),
            (" google ", GoogleBatchBackend),
        ],
    )
    def test_create_backend(
        self, provider: str, backend_class: type[BatchBackend]
    ) -> None:
        client = object()
        backend = create_backend(provider, client, max_requests=7, max_bytes=99)
        assert isinstance(backend, backend_class)
        assert backend.client is client
        assert (backend.max_requests, backend.max_bytes) == (7, 99)
        assert supports_batch(provider) is True


class TestClients:
    def test_openai_client(self) -> None:
        client = create_client("openai", "sk-test", timeout=90, connect_timeout=5)
        assert client.api_key == "sk-test"
        assert isinstance(client.timeout, httpx.Timeout)
        assert (client.timeout.read, client.timeout.connect) == (90, 5)

    def test_anthropic_client(self) -> None:
        client = create_client("anthropic", "ak-test", timeout=60)
        assert client.api_key == "ak-test"
        assert client.timeout.read == 60
        assert client.default_headers["anthropic-version"] == "2023-06-01"

    def test_google_client(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from google import genai

        calls: list[dict[str, Any]] = []
        monkeypatch.setattr(genai, "Client", lambda **kwargs: calls.append(kwargs))
        monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
        monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx2")
        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
        monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
        create_client("google", "gk-test", timeout=2.5)
        create_client("google", "gk-test")
        http = httpx.Client()
        create_client("google", "gk-test", http_client=http)
        monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1")
        create_client("google", "gk-test")
        beta = {"api_version": "v1beta"}
        key = {"vertexai": False, "api_key": "gk-test"}
        assert calls == [
            {**key, "http_options": {**beta, "timeout": 2500}},
            {**key, "http_options": beta},
            {**key, "http_options": {**beta, "httpx_client": http}},
            key,
        ]

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("GOOGLE_GENAI_HTTP_CLIENT", " HTTPX "),
            ("GOOGLE_GENAI_USE_VERTEXAI", "true"),
            ("GOOGLE_GENAI_USE_ENTERPRISE", "1"),
        ],
    )
    def test_google_client_refuses_an_unsupported_setup(
        self, monkeypatch: pytest.MonkeyPatch, name: str, value: str
    ) -> None:
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=f"Unset {name}"):
            create_client("google", "gk-test")

    def test_hooks_on_a_stand_in_client_change_nothing(self) -> None:
        assert batch_module.add_event_hooks(object(), {"response": [print]}) is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, datetime(1970, 1, 1, tzinfo=UTC)),
        ("2026-10-07T08:30:00Z", datetime(2026, 10, 7, 8, 30, tzinfo=UTC)),
        (datetime(2026, 10, 7, 8, 30), datetime(2026, 10, 7, 8, 30, tzinfo=UTC)),
        ("not a time", None),
        (None, None),
        (True, None),
    ],
)
def test_as_datetime(value: Any, expected: datetime | None) -> None:
    assert batch_module.as_datetime(value) == expected


@pytest.mark.parametrize(
    ("error", "status", "definite"),
    [
        (SimpleNamespace(status_code=404), 404, True),
        (SimpleNamespace(code=503), 503, False),
        (SimpleNamespace(code="INVALID"), None, False),
        (SimpleNamespace(response=SimpleNamespace(status_code=429)), 429, True),
        (RuntimeError("lost"), None, False),
        (SimpleNamespace(status_code=400), 400, True),
        (SimpleNamespace(status_code=422), 422, True),
        (SimpleNamespace(status_code=408), 408, False),
    ],
)
def test_status_code_and_definite_refusal(
    error: Any, status: int | None, definite: bool
) -> None:
    """A 4xx answer refuses the request for good; a timeout (408) or 5xx does not."""
    assert batch_module.status_code_of(error) == status
    assert batch_module.is_definite_refusal(error) is definite
